"""Check that conditional response moments preserve the original chain model."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chain_model import PHI_DSM, prior_angle, simulate, summarise
from conditional_moments import MomentSimulator, population_moments, response_moments


PARAMETERS = [0.83, 0.28, 0.31, 1.15, 0.50, 0.49, -0.27]


def parameters(variant):
    return PARAMETERS + ([1.4] if variant in ("register", "register_trend") else []) + (
        [-0.05] if variant == "register_trend" else [])


def vector(summary):
    return np.concatenate([summary[key + "_mean"] for key in "VSP"]
                          + [summary["P_sd"], [summary[key + "_lag1"] for key in "VSP"]])


class ConditionalMomentChecks(unittest.TestCase):
    def test_prior_angles_keep_both_weights_nonnegative(self):
        z = np.random.default_rng(3).standard_normal(200000)
        z[:4] = [-40.0, -6.0, 6.0, 40.0]
        phi = prior_angle(z)
        self.assertTrue(np.all((phi >= 0) & (phi <= np.pi / 2)))
        self.assertTrue(np.all(np.diff(phi[np.argsort(z)]) >= 0))
        self.assertAlmostEqual(float(prior_angle(0.0)), PHI_DSM)
        self.assertAlmostEqual(float(np.median(phi)), PHI_DSM, places=2)
        np.testing.assert_array_equal(prior_angle(z, 0.0), np.full(z.shape, PHI_DSM))

    def test_exact_latent_cutoffs_across_variants_and_references(self):
        for variant in ("balanced", "positive", "base", "register", "register_trend"):
            for reference in (0.025, 0.05, 0.1):
                with self.subTest(variant=variant, reference=reference):
                    p = parameters(variant)
                    old = simulate(p, variant, chains=160, seed=39, diagnostic_prev=reference)
                    engine = MomentSimulator(chains=160, seed=39, variant=variant,
                                             diagnostic_prev=reference)
                    b, phi = engine.boundaries(p)
                    np.testing.assert_array_equal(b, old["b"])
                    self.assertEqual(phi.shape, b.shape)
                    self.assertFalse(b.flags.writeable)
                    self.assertFalse(phi.flags.writeable)

    def test_no_learning_and_extra_generation(self):
        p = PARAMETERS.copy()
        p[2] = 0.0
        a = MomentSimulator(chains=200, seed=83, generations=7)
        b = MomentSimulator(chains=200, seed=83, generations=8)
        for left, right in zip(a.boundaries(p), b.boundaries(p)):
            np.testing.assert_array_equal(left, right[:, :7])
        expected = simulate(p, chains=200, seed=83)["b"]
        np.testing.assert_array_equal(a.boundaries(p)[0], expected)

    def test_extreme_parameters_preserve_latents_and_finite_moments(self):
        cases = (
            [-1.0, 2.0, 0.0, 0.01, -1.0, 0.05, -3.0],
            [3.0, 2.0, 1.0, 3.0, 3.0, 0.05, 3.0],
            [3.0, 2.0, 0.02, 0.01, -1.0, 3.0, -3.0],
            [-1.0, 0.01, 0.99, 3.0, 3.0, 3.0, 3.0],
        )
        for variant in ("balanced", "positive", "base", "register", "register_trend"):
            for case_index, base in enumerate(cases):
                source = 3.0 if case_index % 2 else -1.0
                trend = 0.5 if case_index % 2 else -0.5
                p = base + ([source] if variant in ("register", "register_trend") else []) + (
                    [trend] if variant == "register_trend" else [])
                with self.subTest(variant=variant, case=case_index):
                    engine = MomentSimulator(chains=500, seed=909, variant=variant,
                                             diagnostic_prev=0.025)
                    old = simulate(p, variant, chains=500, seed=909, diagnostic_prev=0.025)
                    np.testing.assert_array_equal(engine.boundaries(p)[0], old["b"])
                    result = engine.summarise(p)
                    self.assertTrue(np.isfinite(vector(result)).all())
                    for key in "VS":
                        self.assertTrue(np.all((result[key + "_mean"] >= 0)
                                               & (result[key + "_mean"] <= 1)))
                    for key in "VSP":
                        self.assertLessEqual(abs(result[key + "_lag1"]), 1.0 + 1e-12)

    def test_zero_source_trend_and_response_only_cache(self):
        p = parameters("register")
        constant = MomentSimulator(chains=200, seed=8, variant="register")
        changing = MomentSimulator(chains=200, seed=8, variant="register_trend")
        for left, right in zip(constant.boundaries(p), changing.boundaries(p + [0.0])):
            np.testing.assert_array_equal(left, right)
        before = constant.boundaries(p)
        changed = p.copy()
        changed[3:7] = [1.4, 0.6, 0.7, -0.1]
        after = constant.boundaries(changed)
        self.assertIs(before, after)
        self.assertFalse(np.array_equal(constant.summarise(p)["V_mean"],
                                       constant.summarise(changed)["V_mean"]))

    def test_population_moments_and_bernoulli_lag_denominators(self):
        b = np.array([[-0.4, 0.0, 0.5], [0.2, 0.3, 0.9], [0.8, 1.0, 1.6], [1.3, 1.8, 2.0]])
        phi = np.full_like(b, PHI_DSM)
        p = PARAMETERS
        result = response_moments(b, phi, p)
        for key, probability in (
            ("V", ndtr((np.sqrt(2.0) * p[4] - b) / p[5])),
            ("S", ndtr((p[6] - b) / np.sqrt(1.0 + p[5]**2))),
        ):
            means = probability.mean(axis=0)
            centred = probability - means
            covariance = (centred[:, :-1] * centred[:, 1:]).mean()
            variances = means * (1.0 - means)
            expected = covariance / np.sqrt(variances[:-1].mean() * variances[1:].mean())
            np.testing.assert_allclose(result[key + "_mean"], means, rtol=1e-14)
            self.assertAlmostEqual(result[key + "_lag1"], expected, places=14)
            self.assertLess(result[key + "_lag1"], 0.95)
        prevalence = np.clip(1.0 - ndtr(b), 1e-4, 1.0 - 1e-4)
        h = np.log(prevalence / (1.0 - prevalence))
        np.testing.assert_allclose(result["P_mean"], h.mean(axis=0))
        np.testing.assert_allclose(result["P_sd"]**2, h.var(axis=0) + p[3]**2)
        more_noise = list(p)
        more_noise[3] *= 2
        noisy = response_moments(b, phi, more_noise)
        self.assertLess(noisy["P_lag1"], result["P_lag1"])
        np.testing.assert_array_equal(noisy["P_mean"], result["P_mean"])

    def test_identical_boundaries_have_zero_response_lag(self):
        b = np.tile([0.6, 0.7, 0.8], (100, 1))
        phi = np.full_like(b, PHI_DSM)
        result = response_moments(b, phi, PARAMETERS)
        for key in "VSP":
            self.assertAlmostEqual(result[key + "_lag1"], 0.0, places=12)
        np.testing.assert_allclose(result["P_sd"], PARAMETERS[3])

    def test_copying_summaries_are_bitwise_unchanged(self):
        for variant in ("balanced", "positive", "base"):
            engine = MomentSimulator(chains=200, seed=18, variant=variant)
            b, phi = engine.boundaries(PARAMETERS)
            original = response_moments(b, phi, PARAMETERS)
            current = engine.summarise(PARAMETERS)
            for key in original:
                with self.subTest(variant=variant, moment=key):
                    np.testing.assert_array_equal(current[key], original[key])

    def test_constant_source_pools_latents_before_computing_sd(self):
        # Each late column has zero within-column variation, but their pooled
        # latent sample has two different scores. Averaging the column SDs
        # would therefore omit the between-column part of the pooled variance.
        b = np.array([[-.2, 0., 1.], [.8, 0., 1.], [1.5, 0., 1.]])
        phi = np.full_like(b, PHI_DSM)
        raw = response_moments(b, phi, PARAMETERS)
        result = population_moments(b, phi, PARAMETERS, "register")
        h1 = np.log((1 - ndtr(1.0)) / ndtr(1.0))
        expected_sd = np.sqrt(PARAMETERS[3]**2 + h1**2 / 4)
        expected_v = np.mean(ndtr((np.sqrt(2)*PARAMETERS[4] - np.array([0., 1.])) / PARAMETERS[5]))
        expected_s = np.mean(ndtr((PARAMETERS[6] - np.array([0., 1.])) / np.sqrt(1 + PARAMETERS[5]**2)))
        for key, expected in (("P_mean", h1/2), ("P_sd", expected_sd),
                              ("V_mean", expected_v), ("S_mean", expected_s), ("b_mean", .5)):
            self.assertEqual(result[key][0], raw[key][0])
            np.testing.assert_allclose(result[key][1:], expected, rtol=1e-14)
        self.assertGreater(result["P_sd"][1], raw["P_sd"][1:].mean())
        for key in ("V_lag1", "S_lag1", "P_lag1", "b_lag1"):
            self.assertEqual(result[key], 0.)

    def test_shared_source_lags_are_exactly_zero(self):
        for variant in ("register", "register_trend"):
            engine = MomentSimulator(chains=200, seed=23, variant=variant)
            result = engine.summarise(parameters(variant))
            for key in ("V_lag1", "S_lag1", "P_lag1", "b_lag1"):
                self.assertEqual(result[key], 0.)

    def test_zero_trend_has_equivalent_boundaries_without_an_estimator_switch(self):
        p = parameters("register")
        constant = MomentSimulator(chains=300, seed=8, variant="register")
        changing = MomentSimulator(chains=300, seed=8, variant="register_trend")
        fixed_b, fixed_phi = constant.boundaries(p)
        changing_b, changing_phi = changing.boundaries(p + [0.])
        np.testing.assert_array_equal(fixed_b, changing_b)
        np.testing.assert_array_equal(fixed_phi, changing_phi)
        pooled = constant.summarise(p)
        unpooled = changing.summarise(p + [0.])
        raw = response_moments(changing_b, changing_phi, p + [0.])
        for key in ("V_mean", "S_mean", "P_mean", "P_sd", "b_mean"):
            np.testing.assert_array_equal(unpooled[key], raw[key])
        for key in ("V_mean", "S_mean", "P_mean", "b_mean"):
            np.testing.assert_allclose(pooled[key][1:], unpooled[key][1:].mean(), rtol=1e-14)
        # Both estimate the same population SD. Their finite-sample difference
        # follows the law of total variance across the late columns.
        expected_variance = np.mean(unpooled["P_sd"][1:]**2) + np.var(unpooled["P_mean"][1:])
        np.testing.assert_allclose(pooled["P_sd"][1:]**2, expected_variance, rtol=1e-14)
        for trend in (-1e-10, 1e-10):
            nearby = changing.summarise(p + [trend])
            for key in unpooled:
                np.testing.assert_allclose(nearby[key], unpooled[key], rtol=1e-7, atol=1e-9)

    def test_high_monte_carlo_agreement_with_legacy_summaries(self):
        # Paired seeds compare response integration and the shared-source
        # identities with sampled-response summaries. A six-MCSE bound covers
        # all 31 comparisons without treating MCSE as data uncertainty.
        for variant in ("balanced", "positive", "base", "register", "register_trend"):
            p = parameters(variant)
            differences = []
            for seed in range(110, 118):
                engine = MomentSimulator(chains=12000, seed=seed, variant=variant)
                old = summarise(simulate(p, variant, chains=12000, seed=seed))
                new = engine.summarise(p)
                self.assertEqual(set(new), set(old))
                differences.append(vector(old) - vector(new))
            differences = np.asarray(differences)
            mean_difference = differences.mean(axis=0)
            mcse = differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
            with self.subTest(variant=variant):
                self.assertTrue(np.all(np.abs(mean_difference) <= 6.0 * mcse + 5e-5),
                                (mean_difference / np.maximum(mcse, 1e-12)).tolist())


if __name__ == "__main__":
    unittest.main()
