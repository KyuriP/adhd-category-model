"""Estimate the chain model's population moments with response noise integrated out.

Learning remains simulated. Conditional on the learned boundaries, the response
probabilities, prevalence variance and adjacent-response covariances are known.
Integrating these response variables reduces Monte Carlo noise without changing
the learning or observation model. Shared-source readers are independent, so
their population lag correlations are exactly zero. The constant-source model
also has one common distribution after the first generation, estimated by
pooling those latent draws. The resulting standard deviations and correlations
estimate population quantities. They are not exact expectations of finite-sample
standard deviations or Pearson correlations.
"""

import numpy as np
from scipy.special import ndtr, ndtri

from chain_model import N_GEN, PHI_DSM, lag1


VARIANTS = frozenset(("balanced", "positive", "base", "register", "register_trend"))


def _pooled_lag(values, marginal_variances):
    """Pool centred adjacent covariances and their two marginal variances."""
    if values.shape[1] < 2:
        return 0.0
    centred = values - values.mean(axis=0, keepdims=True)
    covariance = np.mean(centred[:, :-1] * centred[:, 1:])
    source_variance = np.mean(marginal_variances[:-1])
    destination_variance = np.mean(marginal_variances[1:])
    denominator = np.sqrt(source_variance * destination_variance)
    return 0.0 if denominator == 0 else float(covariance / denominator)


def response_moments(b, phi, p):
    """Return population response moments conditional on sampled boundaries.

    Rows are independent chains and columns are generations. Response errors and
    self traits are independent across people and questions, as in chain_model.
    """
    b = np.asarray(b, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if b.ndim != 2 or b.shape != phi.shape or not all(b.shape):
        raise ValueError("Boundary arrays must have matching non-empty two-dimensional shapes")
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or len(p) < 7 or not np.isfinite(p).all():
        raise ValueError("Parameters must be a finite vector with at least seven entries")
    sig_p, v, sig_r, c_s = p[3:7]
    if sig_p < 0 or sig_r <= 0:
        raise ValueError("Response standard deviations must be non-negative, with sig_r positive")

    # Keep the same clipping as the original prevalence-response model.
    prevalence = np.clip(1.0 - ndtr(b), 1e-4, 1.0 - 1e-4)
    log_odds = np.log(prevalence / (1.0 - prevalence))
    prevalence_variance = log_odds.var(axis=0) + sig_p**2

    vincent_probability = ndtr((v * (np.cos(phi) + np.sin(phi)) - b) / sig_r)
    self_probability = ndtr((c_s - b) / np.sqrt(1.0 + sig_r**2))
    result = {
        "P_mean": log_odds.mean(axis=0),
        "P_sd": np.sqrt(prevalence_variance),
        "P_lag1": _pooled_lag(log_odds, prevalence_variance),
        "b_mean": b.mean(axis=0),
        "b_lag1": lag1(b) if b.shape[1] > 1 else 0.0,
    }
    for key, probability in (("V", vincent_probability), ("S", self_probability)):
        means = probability.mean(axis=0)
        # A binary response has variance mu*(1-mu), not Var(probability).
        variances = means * (1.0 - means)
        result[key + "_mean"] = means
        result[key + "_lag1"] = _pooled_lag(probability, variances)
    return result


def population_moments(b, phi, p, variant):
    """Apply the population identities of the specified learning model.

    Constant-source generations after the first have the same distribution.
    Pool their latent draws before computing nonlinear response moments, then
    repeat the resulting moments at each later generation. Both shared-source
    models have independent readers and hence zero lag covariance after centring
    by generation. The changing-source estimator stays unpooled even at zero
    trend, avoiding a special estimator switch at that parameter value.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown chain variant {variant!r}")
    result = response_moments(b, phi, p)
    if variant not in ("register", "register_trend"):
        return result

    b = np.asarray(b, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if variant == "register" and b.shape[1] > 1:
        pooled = response_moments(b[:, 1:].reshape(-1, 1),
                                  phi[:, 1:].reshape(-1, 1), p)
        for key in ("V_mean", "S_mean", "P_mean", "P_sd", "b_mean"):
            result[key][1:] = pooled[key][0]
    for key in ("V_lag1", "S_lag1", "P_lag1", "b_lag1"):
        result[key] = 0.0
    return result


class MomentSimulator:
    """A deterministic simulation objective with a fixed tape of random draws.

    The tape follows the original simulator's draw order, including unused
    response draws, so the same seed gives the same learned boundaries. Only the
    latest boundary calculation is cached. Returned boundary arrays are read-only.
    """

    def __init__(self, chains=3000, seed=7, generations=N_GEN, variant="balanced",
                 diagnostic_prev=0.05, n=10):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown chain variant {variant!r}")
        if not 0 < diagnostic_prev < 1:
            raise ValueError("diagnostic_prev must lie strictly between zero and one")
        for name, value in (("chains", chains), ("generations", generations), ("n", n)):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.chains = int(chains)
        self.seed = seed
        self.generations = int(generations)
        self.variant = variant
        self.diagnostic_prev = float(diagnostic_prev)
        self.n = int(n)
        self._reference_cutoff = float(ndtri(1.0 - self.diagnostic_prev))
        rng = np.random.default_rng(seed)
        self._tape = []
        for generation in range(self.generations):
            prior_phi = rng.standard_normal(self.chains)
            prior_b = rng.standard_normal(self.chains)
            label_uniforms = (rng.random((self.chains, self.n))
                              if variant == "base" and generation > 0 else None)
            case_uniforms = rng.random((self.chains, self.n))
            perpendicular = rng.standard_normal((self.chains, self.n))
            self._tape.append((prior_phi, prior_b, label_uniforms, case_uniforms, perpendicular))
            # Preserve the original draw order before the next reader enters.
            rng.standard_normal(self.chains)       # Prevalence response error.
            rng.standard_normal(self.chains)       # Vincent response error.
            rng.standard_normal((self.chains, 2))  # Self traits.
            rng.standard_normal(self.chains)       # Self response error.
        self._balanced_labels = np.arange(self.n)[None, :] < self.n // 2
        self._cache_key = None
        self._cache_boundaries = None

    def boundaries(self, p):
        """Return learned cutoffs and angles, each shaped (chains, generations)."""
        p = np.asarray(p, dtype=float)
        required = 9 if self.variant == "register_trend" else 8 if self.variant == "register" else 7
        if p.ndim != 1 or len(p) < required or not np.isfinite(p).all():
            raise ValueError(f"Variant {self.variant!r} requires at least {required} finite parameters")
        mu_b, s_b, eta = p[:3]
        if s_b < 0 or not 0 <= eta <= 1:
            raise ValueError("s_b must be non-negative and eta must lie between zero and one")
        shared = self.variant in ("register", "register_trend")
        b_lay = p[7] if shared else 0.0
        trend = p[8] if self.variant == "register_trend" else 0.0
        key = (float(mu_b), float(s_b), float(eta), float(b_lay), float(trend))
        if key == self._cache_key:
            return self._cache_boundaries

        source_phi = np.full(self.chains, PHI_DSM)
        source_b = np.full(self.chains, self._reference_cutoff)
        all_b = np.empty((self.chains, self.generations))
        all_phi = np.empty_like(all_b)
        for generation, tape in enumerate(self._tape):
            prior_phi, prior_b, label_uniforms, case_uniforms, perpendicular = tape
            phi = PHI_DSM + np.deg2rad(15) * prior_phi
            b = mu_b + s_b * prior_b
            if shared and generation > 0:
                source_phi = np.full(self.chains, PHI_DSM)
                source_b = np.full(self.chains, b_lay + trend * (generation - 1))
            positive_only = self.variant == "positive" and generation > 0
            source_cdf = ndtr(source_b)[:, None]
            if label_uniforms is not None:
                labels = label_uniforms < 1.0 - source_cdf
            elif positive_only:
                labels = np.ones((1, self.n), dtype=bool)
            else:
                labels = self._balanced_labels
            probabilities = np.where(
                labels,
                source_cdf + case_uniforms * (1.0 - source_cdf),
                case_uniforms * source_cdf,
            )
            score = np.clip(ndtri(probabilities), -8, 8)
            source_cos = np.cos(source_phi)
            source_sin = np.sin(source_phi)
            # Match the original operation order when constructing feature scores.
            feature_x = score * source_cos[:, None] + perpendicular * (-source_sin[:, None])
            feature_y = score * source_sin[:, None] + perpendicular * source_cos[:, None]
            for example in range(self.n):
                weighted_score = (feature_x[:, example] * np.cos(phi)
                                  + feature_y[:, example] * np.sin(phi))
                mine = weighted_score > b
                disagreement = mine != labels[:, example]
                phi = np.where(disagreement, phi + eta * (source_phi - phi), phi)
                b = np.where(disagreement, b + eta * (source_b - b), b)
            all_b[:, generation] = b
            all_phi[:, generation] = phi
            source_phi, source_b = phi, b
        all_b.flags.writeable = False
        all_phi.flags.writeable = False
        self._cache_key = key
        self._cache_boundaries = (all_b, all_phi)
        return self._cache_boundaries

    def summarise(self, p):
        """Return the same summary keys as chain_model.summarise."""
        b, phi = self.boundaries(p)
        return population_moments(b, phi, p, self.variant)
