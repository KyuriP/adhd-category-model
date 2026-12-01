"""Check derivative and covariance calculations without using empirical fits."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from param_se import (ESTIMATOR, canonical_target_hash, finite_difference_jacobian,
                      load_selected_fit, moment_vector, sandwich_covariance,
                      target_arrays)


def toy_target():
    se = np.arange(1, 12, dtype=float) / 10
    covariance = np.diag(se**2)
    covariance[0, 1] = covariance[1, 0] = 0.005
    return {"V_mean": [1, 2], "S_mean": [3, 4], "P_mean": [5, 6],
            "P_sd": [7, 8], "V_lag1": 9, "S_lag1": 10, "P_lag1": 11,
            "V_se": [.1, .2], "S_se": [.3, .4], "P_se": [.5, .6],
            "P_sd_se": [.7, .8], "V_lag1_se": .9,
            "S_lag1_se": 1., "P_lag1_se": 1.1,
            "moment_cov": covariance.tolist()}


class LocalUncertaintyChecks(unittest.TestCase):
    def test_target_order_and_joint_covariance_are_preserved(self):
        target = toy_target()
        np.testing.assert_array_equal(moment_vector(target), np.arange(1, 12))
        generations, order, se, covariance = target_arrays(target)
        self.assertEqual(generations, 2)
        self.assertEqual(order, ["V_mean[1]", "V_mean[2]", "S_mean[1]", "S_mean[2]",
                                 "P_mean[1]", "P_mean[2]", "P_sd[1]", "P_sd[2]",
                                 "V_lag1", "S_lag1", "P_lag1"])
        np.testing.assert_allclose(se, np.arange(1, 12) / 10)
        np.testing.assert_array_equal(covariance, target["moment_cov"])
        target["V_se"][0] *= 2
        with self.assertRaisesRegex(ValueError, "covariance diagonal"):
            target_arrays(target)

    def test_quadratic_derivatives_at_three_steps_and_bounds(self):
        for eta in (.0, .31, 1.):
            seen = []

            def evaluate(p):
                seen.append(p.copy())
                return np.array([p[0]**2 + 3*p[1], 2*p[0] + p[1]**2])

            for step in (.02, .04, .08):
                jacobian, details = finite_difference_jacobian(
                    evaluate, np.array([.8, eta]), ["mu_b", "eta"], step)
                np.testing.assert_allclose(jacobian, [[1.6, 3.], [2., 2*eta]], atol=2e-13)
                self.assertEqual(details["eta"]["scheme"],
                                 "forward_second_order" if eta == 0 else
                                 "backward_second_order" if eta == 1 else "central")
            self.assertTrue(all(0 <= p[1] <= 1 for p in seen))

    def test_joint_uncertainty_survives_diagonal_fitting_weights(self):
        # With moments theta_1 and 2*theta_2, the covariance has a known rescaling.
        omega = np.array([[4., 1.5], [1.5, 9.]])
        covariance, diagnostics = sandwich_covariance(
            np.diag([1., 2.]), np.sqrt(np.diag(omega)), omega)
        np.testing.assert_allclose(covariance, [[4., .75], [.75, 2.25]], atol=1e-14)
        self.assertTrue(diagnostics["full_column_rank"])
        self.assertEqual(diagnostics["rank"], 2)

    def test_unidentified_direction_is_flagged(self):
        _, diagnostics = sandwich_covariance(np.array([[1., 0.], [2., 0.]]),
                                               np.ones(2), np.eye(2))
        self.assertFalse(diagnostics["full_column_rank"])
        self.assertEqual(diagnostics["rank"], 1)
        self.assertIsNone(diagnostics["condition_number"])

    def test_historical_and_mismatched_fits_are_rejected(self):
        target = toy_target()
        fit = {"study": "3adj", "variant": "balanced", "use_lag": True,
               "objective": {"estimator": ESTIMATOR},
               "target_sha256": canonical_target_hash(target)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fit.json"
            path.write_text(json.dumps(fit))
            loaded, checksum = load_selected_fit(path, target, "3adj", "balanced")
            self.assertEqual(loaded, fit)
            self.assertEqual(len(checksum), 64)
            changed = toy_target()
            changed["V_mean"][0] += 1
            with self.assertRaisesRegex(ValueError, "different target snapshot"):
                load_selected_fit(path, changed, "3adj", "balanced")
            fit.pop("objective")
            path.write_text(json.dumps(fit))
            with self.assertRaisesRegex(ValueError, "not a selected conditional-moment fit"):
                load_selected_fit(path, target, "3adj", "balanced")


if __name__ == "__main__":
    unittest.main()
