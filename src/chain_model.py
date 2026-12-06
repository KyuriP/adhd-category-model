"""Boundary learning along transmission chains.

An agent labels a point x as ADHD when u(phi).x > b. The two dimensions
represent inattention and hyperactivity. With x ~ N(0, I) and a unit normal
u, the fraction labelled ADHD is 1 - Phi(b).

Each learner starts from its own prior and reads n examples from the previous
generation. On disagreement, its angle and offset move a fraction eta towards
the teacher's boundary. This rule assumes access to the teacher's boundary,
not just its labels. The first teacher is the diagnostic reference boundary.

Balanced texts contain n // 2 positive examples. The 'positive' and 'base'
variants use only positive cases or population-rate sampling after generation
1. With positive-only texts, a learner whose category contains all the
teacher's positive cases receives no corrective feedback. The 'register'
variant replaces the preceding learner with a shared lay boundary; in
'register_trend', that shared boundary changes across generations.

Prevalence reports are on the logit scale with Gaussian noise of SD sig_p.
Vincent and self-diagnosis are binary outcomes corresponding to ratings >= 4,
with Gaussian decision noise of SD sig_r. Vincent is at (v, v); self traits
are drawn from N(0, I), with c_s added to the self-diagnosis score.
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import norm

B_DSM = norm.ppf(0.95)          # Model reference: 5% of the trait population
PHI_DSM = np.pi / 4
S_PHI = np.deg2rad(15)
N_GEN = 7


def prior_angle(z, spread=S_PHI):
    """Map standard normal draws z to angles from a normal around PHI_DSM
    with SD spread, truncated to [0, pi/2].

    The map is the truncated normal quantile of Phi(z), so each z gives one
    angle and the random number streams stay the same as with an untruncated
    prior. Both feature weights, cos(phi) and sin(phi), are then nonnegative.
    """
    z = np.asarray(z, dtype=float)
    if spread <= 0:
        return np.full(z.shape, PHI_DSM)
    lo = ndtr((0.0 - PHI_DSM) / spread)
    hi = ndtr((np.pi / 2 - PHI_DSM) / spread)
    u = lo + ndtr(z) * (hi - lo)
    return np.clip(PHI_DSM + spread * ndtri(u), 0.0, np.pi / 2)


def _examples(rng, phi_t, b_t, n, positive_only):
    """Sample labelled examples: x has shape (C, n, 2), labels (C, n)."""
    C = phi_t.shape[0]
    u = np.stack([np.cos(phi_t), np.sin(phi_t)], -1)          # (C,2)
    w = np.stack([-np.sin(phi_t), np.cos(phi_t)], -1)
    if positive_only:
        lab = np.ones((C, n), bool)
    else:
        lab = np.zeros((C, n), bool)
        lab[:, : n // 2] = True
    U = rng.random((C, n))
    # Sample above or below the teacher's boundary along its normal.
    pb = norm.cdf(b_t)[:, None]
    t = np.where(lab, norm.ppf(pb + U * (1 - pb)), norm.ppf(U * pb))
    t = np.clip(t, -8, 8)
    s = rng.standard_normal((C, n))
    x = t[..., None] * u[:, None, :] + s[..., None] * w[:, None, :]
    return x, lab


def simulate(p, variant="balanced", n=10, chains=4000, seed=1, generations=N_GEN,
             diagnostic_prev=0.05):
    """Simulate independent chains from a diagnostic reference.

    p = (mu_b, s_b, eta, sig_p, v, sig_r, c_s), with b_lay and trend appended
    for the shared-source variants. P contains logits; V and S are binary.
    """
    if not 0 < diagnostic_prev < 1:
        raise ValueError("diagnostic_prev must lie strictly between zero and one")
    mu_b, s_b, eta, sig_p, v, sig_r, c_s = p[:7]
    b_lay = p[7] if len(p) > 7 else 0.0
    trend = p[8] if variant == 'register_trend' else 0.0
    rng = np.random.default_rng(seed)
    C = chains
    out = {k: np.zeros((C, generations)) for k in ("b", "V", "S", "P")}
    phi_t = np.full(C, PHI_DSM)
    b_t = np.full(C, norm.ppf(1 - diagnostic_prev))
    xV = np.array([v, v])
    for g in range(generations):
        phi = prior_angle(rng.standard_normal(C))
        b = mu_b + s_b * rng.standard_normal(C)
        if variant in ("register", "register_trend") and g > 0:
            phi_t = np.full(C, PHI_DSM)
            b_t = np.full(C, b_lay + trend * (g - 1))
        pos_only = variant == "positive" and g > 0
        if variant == "base" and g > 0:      # Lay examples follow the population base rate.
            from network_model import examples
            x, lab = examples(rng, phi_t, b_t, n, "base")
        else:
            x, lab = _examples(rng, phi_t, b_t, n, pos_only)
        for j in range(n):                  # Update after each example.
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            mine = (x[:, j] * u).sum(-1) > b
            dis = mine != lab[:, j]
            phi = np.where(dis, phi + eta * (phi_t - phi), phi)
            b = np.where(dis, b + eta * (b_t - b), b)
        u = np.stack([np.cos(phi), np.sin(phi)], -1)
        prev = np.clip(1 - norm.cdf(b), 1e-4, 1 - 1e-4)
        out["b"][:, g] = b
        out["P"][:, g] = np.log(prev / (1 - prev)) + sig_p * rng.standard_normal(C)
        out["V"][:, g] = ((u @ xV) - b + sig_r * rng.standard_normal(C)) > 0
        xs = rng.standard_normal((C, 2))
        out["S"][:, g] = ((u * xs).sum(-1) - b + c_s + sig_r * rng.standard_normal(C)) > 0
        phi_t, b_t = phi, b
    return out


def lag1(a):
    """Adjacent-generation correlation after removing generation means."""
    a = a - a.mean(0, keepdims=True)
    x, y = a[:, :-1].ravel(), a[:, 1:].ravel()
    sx, sy = x.std(), y.std()
    return 0.0 if sx == 0 or sy == 0 else float((x * y).mean() / (sx * sy))


def summarise(out):
    s = {}
    for k in "VSP":
        s[k + "_mean"] = out[k].mean(0)
        s[k + "_lag1"] = lag1(out[k])
    s["P_sd"] = out["P"].std(0)
    s["b_lag1"] = lag1(out["b"])
    s["b_mean"] = out["b"].mean(0)
    return s
