import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from selection_awareness import posterior_cutoff
from theory_sims import BASE, selection_weights


class SelectionAwareness(unittest.TestCase):
    def test_equal_average_weight_and_bounded_updates(self):
        cutoffs = np.array([-3.0, -0.5, 0.85, 3.0])
        for q in (0.05, 0.2, 0.5, 0.9):
            for a in (0, 0.5, 1):
                yes, no = selection_weights(cutoffs, q, a)
                control, _ = selection_weights(cutoffs, q, a, rate_only=True)
                np.testing.assert_allclose(q * yes + (1 - q) * no, control)
                self.assertTrue(np.all((yes >= 0) & (yes <= 1)))
                self.assertTrue(np.all((no >= 0) & (no <= 1)))

    def test_exact_paired_mean_cutoff_drift(self):
        b1, b2 = 0.6, 0.9
        gap = norm.cdf(b2) - norm.cdf(b1)
        prefactor = BASE["eta"] * (b2 - b1) * gap / 4
        for q in (0.05, 0.5, 0.9):
            uncorrected = prefactor * ((1 - q) / norm.cdf(b2) - q / norm.sf(b1))
            for a in (0, 0.5, 1):
                yes, no = selection_weights(np.array([b1, b2]), q, a)
                c, _ = selection_weights(b1, q, a, rate_only=True)
                drift = prefactor * ((1 - q) * no[1] / norm.cdf(b2)
                                     - q * yes[0] / norm.sf(b1))
                self.assertAlmostEqual(drift, c * (1 - a) * uncorrected, places=14)

    def test_posterior_matches_independent_quadrature(self):
        scores = np.array([[0.7, 1.4], [1.4, 1.5], [0.2, 0.6]])
        labels = np.array([[False, True], [True, True], [False, False]])
        mu, sd = BASE["mu_b"], BASE["s_b"]
        for a in (0, 0.5, 1):
            q = 0.8
            actual = posterior_cutoff(scores, labels, q, a)
            for i, lab in enumerate(labels):
                def density(b):
                    pos = (1 - a) + a * q / norm.sf(b)
                    neg = (1 - a) + a * (1 - q) / norm.cdf(b)
                    return norm.pdf(b, mu, sd) * pos**lab.sum() * neg**(~lab).sum()
                lo = max(mu - 8 * sd, max(scores[i, ~lab], default=-np.inf))
                hi = min(mu + 8 * sd, min(scores[i, lab], default=np.inf))
                expected = quad(lambda b: b * density(b), lo, hi)[0] / quad(density, lo, hi)[0]
                self.assertAlmostEqual(actual[i], expected, places=10)


if __name__ == "__main__":
    unittest.main()
