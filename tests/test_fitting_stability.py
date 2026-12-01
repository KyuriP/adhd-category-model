"""Check objective reconstruction and the separate numerical safeguards."""
import copy
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fit as F
import fitting_stability as S
from conditional_moments import MomentSimulator


class FittingChecks(unittest.TestCase):
    def setUp(self):
        self.parameters = [.83, .28, .31, 1.15, .5, .49, -.27]
        self.target = copy.deepcopy(F.T["3adj"])

    @contextmanager
    def temporary_case(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root = Path(temporary)
            directory = root / "case"
            directory.mkdir()
            stack.enter_context(patch.object(S, "ROOT", root))
            stack.enter_context(patch.object(F, "RESULTS", root / "results"))
            stack.enter_context(patch.object(S, "case_directory", return_value=directory))
            stack.enter_context(patch.object(S, "source_hash", return_value="test-source"))
            yield directory

    def search_record(self, seed, *, eta=.31, chains=3000, simulation_seed=7):
        parameters = dict(zip(F.NAMES, self.parameters))
        parameters["eta"] = eta
        return dict(
            specification=dict(study="3adj", variant="balanced", diagnostic_prev=.05,
                               optimizer_seed=seed, simulation_seed=simulation_seed, chains=chains,
                               maxiter=300, popsize=12, tol=1e-6, estimator=F.ESTIMATOR,
                               target_sha256=F.target_hash(self.target), code_sha256="test-source"),
            initial_params=None, params=parameters, loss=1.,
            optimizer=dict(nit=20, nfev=100, converged=True, message="test result"),
            software=dict(numpy=np.__version__, scipy=S.scipy.__version__))

    def save_record(self, directory, name, record):
        path = directory / name
        path.write_text(json.dumps(record))
        return path

    def coarse_records(self, directory):
        return [self.save_record(directory, f"search_{seed}.json", self.search_record(seed))
                for seed in S.SEARCH_SEEDS]

    def controlled_evaluate(self, parameters, target, variant, reference, seeds, chains):
        # Isolate gate logic from optimization and Monte Carlo variation.
        summary = {key + "_mean": np.array(target[key + "_mean"]) for key in "VSP"}
        summary.update({key + "_lag1": target[key + "_lag1"] for key in "VSP"})
        summary.update(P_sd=np.array(target["P_sd"]), b_mean=np.zeros(7), b_lag1=0.)
        if parameters[2] > .5:
            summary["V_mean"][0] += .6 * target["V_se"][0]
        loss = F.moment_loss(summary, target)
        return summary, [loss] * len(seeds), np.zeros(len(F.moment_vector(summary)))

    def controlled_assessment(self):
        with patch.object(S, "evaluate", side_effect=self.controlled_evaluate):
            return S.assess(("3adj", "balanced", .05, 25000))

    def test_recorded_settings_reconstruct_objective(self):
        first = F.MomentObjective(self.target, "balanced", chains=120, seed=13)
        record = json.loads(json.dumps(dict(params=self.parameters, chains=120,
                            seed=13, target_sha256=F.target_hash(self.target))))
        reconstructed = F.MomentObjective(self.target, "balanced",
                                          chains=record["chains"], seed=record["seed"])
        self.assertEqual(first(self.parameters), reconstructed(record["params"]))
        self.assertEqual(first(self.parameters), F.moment_loss(
            MomentSimulator(chains=120, seed=13).summarise(self.parameters), self.target))

    def test_hash_ignores_key_order_but_not_target_changes(self):
        reverse = dict(reversed(list(self.target.items())))
        self.assertEqual(F.target_hash(self.target), F.target_hash(reverse))
        reverse["V_mean"] = list(reverse["V_mean"])
        reverse["V_mean"][0] += .001
        self.assertNotEqual(F.target_hash(self.target), F.target_hash(reverse))

    def test_moment_order_matches_bootstrap_covariance(self):
        expected = np.concatenate([self.target[k + "_mean"] for k in "VSP"]
                   + [self.target["P_sd"], [self.target[k + "_lag1"] for k in "VSP"]])
        np.testing.assert_array_equal(F.moment_vector(self.target), expected)
        self.assertEqual(len(expected), len(self.target["moment_cov"]))
        self.assertEqual(len(F.moment_vector(self.target, False)), 28)

    def test_fresh_draws_change_latent_estimates(self):
        first = F.MomentObjective(self.target, "balanced", chains=120, seed=13)
        second = F.MomentObjective(self.target, "balanced", chains=120, seed=17)
        self.assertNotEqual(first(self.parameters), second(self.parameters))

    def test_precision_evaluation_pools_latents_before_nonlinear_moments(self):
        seeds = [11, 13, 17]
        pooled, losses, mcse = S.evaluate(self.parameters, self.target, "balanced", .05, seeds, 80)
        log_odds, summaries = [], []
        for seed in seeds:
            engine = MomentSimulator(chains=80, seed=seed)
            b, _ = engine.boundaries(self.parameters)
            prevalence = np.clip(1 - ndtr(b), 1e-4, 1 - 1e-4)
            log_odds.append(np.log(prevalence / (1 - prevalence)))
            summaries.append(engine.summarise(self.parameters))
        expected_sd = np.sqrt(np.vstack(log_odds).var(axis=0) + self.parameters[3]**2)
        np.testing.assert_array_equal(pooled["P_sd"], expected_sd)
        self.assertFalse(np.array_equal(pooled["P_sd"], np.mean([row["P_sd"] for row in summaries], axis=0)))
        vectors = np.array([F.moment_vector(row) for row in summaries])
        np.testing.assert_array_equal(mcse, vectors.std(axis=0, ddof=1) / np.sqrt(len(seeds)))
        self.assertEqual(losses, [F.moment_loss(row, self.target) for row in summaries])

    def test_publish_refuses_failed_checks_and_changed_targets(self):
        with self.temporary_case() as directory:
            self.coarse_records(directory)
            row = self.controlled_assessment()
            row["adequate_search_agreement"] = False
            (directory / "assessment.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Numerical checks not met"):
                S.publish(("3adj", "balanced", .05))
            row["target_sha256"] = "different-targets"
            (directory / "assessment.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Targets changed"):
                S.publish(("3adj", "balanced", .05))

    def test_assessment_rejects_mixed_inputs_before_evaluation(self):
        changes = dict(study="2", variant="positive", diagnostic_prev=.1,
                       estimator="legacy_sampled_responses", target_sha256="old-target",
                       code_sha256="old-source", simulation_seed=101)
        for key, value in changes.items():
            with self.subTest(key=key), self.temporary_case() as directory:
                record = self.search_record(3)
                record["specification"][key] = value
                self.save_record(directory, "search_3.json", record)
                with patch.object(S, "evaluate") as evaluate:
                    with self.assertRaises(ValueError):
                        S.assess(("3adj", "balanced", .05, 25000))
                    evaluate.assert_not_called()

    def revalidated_record(self):
        record = self.search_record(3, chains=120, simulation_seed=13)
        parameters = [record["params"][key] for key in F.NAMES]
        record["loss"] = F.MomentObjective(self.target, "balanced", chains=120, seed=13)(parameters)
        record["specification"]["code_sha256"] = "historical-source"
        record["objective_revalidation"] = dict(
            code_sha256="test-source", target_sha256=F.target_hash(self.target),
            estimator=F.ESTIMATOR, reconstructed_loss=record["loss"])
        return record

    def test_explicit_revalidation_preserves_original_source_hash(self):
        with self.temporary_case() as directory:
            original = self.revalidated_record()
            path = self.save_record(directory, "search_3.json", original)
            loaded, checksum = S.read_search_record(path, "3adj", "balanced", .05,
                                                    F.target_hash(self.target), "test-source")
            self.assertEqual(loaded, original)
            self.assertEqual(loaded["specification"]["code_sha256"], "historical-source")
            self.assertEqual(checksum, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_missing_or_tampered_revalidation_is_rejected(self):
        changes = dict(missing=None, code_sha256="different-source", target_sha256="different-target",
                       estimator="different-estimator", reconstructed_loss=0.)
        for key, value in changes.items():
            with self.subTest(key=key), self.temporary_case() as directory:
                record = self.revalidated_record()
                if key == "missing":
                    record.pop("objective_revalidation")
                elif key == "reconstructed_loss":
                    record["objective_revalidation"][key] += 1e-8
                else:
                    record["objective_revalidation"][key] = value
                path = self.save_record(directory, "search_3.json", record)
                with self.assertRaisesRegex(ValueError, "revalidation"):
                    S.read_search_record(path, "3adj", "balanced", .05, F.target_hash(self.target), "test-source")

    def test_revalidation_recomputes_loss_and_cannot_exempt_shared_sources(self):
        with self.temporary_case() as directory:
            record = self.revalidated_record()
            record["params"]["eta"] = .95
            path = self.save_record(directory, "search_3.json", record)
            with self.assertRaisesRegex(ValueError, "does not reconstruct"):
                S.read_search_record(path, "3adj", "balanced", .05, F.target_hash(self.target), "test-source")
            record = self.revalidated_record()
            record["specification"]["variant"] = "register"
            record["params"]["b_lay"] = 1.4
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "code_sha256 mismatch"):
                S.read_search_record(path, "3adj", "register", .05, F.target_hash(self.target), "test-source")

    def test_publish_binds_all_assessed_records_and_selected_parameters(self):
        for changed_seed in (3, 29):
            with self.subTest(seed=changed_seed), self.temporary_case() as directory:
                self.coarse_records(directory)
                assessment = self.controlled_assessment()
                selected = S.ROOT / assessment["selected_search"]
                self.assertEqual(assessment["selected_search_sha256"], hashlib.sha256(selected.read_bytes()).hexdigest())
                changed = directory / f"search_{changed_seed}.json"
                record = json.loads(changed.read_text())
                record["params"]["eta"] = .95
                changed.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "Search record changed since assessment"):
                    S.publish(("3adj", "balanced", .05))
                self.assertFalse((F.RESULTS / "fit_s3adj_balanced_lag.json").exists())

    def test_publish_rejects_new_completed_search_after_assessment(self):
        with self.temporary_case() as directory:
            self.coarse_records(directory)
            self.controlled_assessment()
            self.save_record(directory, "search_3_chains12000_sim17.json",
                             self.search_record(3, eta=.8, chains=12000, simulation_seed=17))
            with self.assertRaisesRegex(ValueError, "Completed searches changed"):
                S.publish(("3adj", "balanced", .05))

    def test_missing_fine_search_requires_explicit_flag(self):
        with self.temporary_case() as directory:
            self.coarse_records(directory)
            assessment = self.controlled_assessment()
            self.assertFalse(assessment["fine_simulation_check"]["present"])
            path = Path(S.publish(("3adj", "balanced", .05)))
            output = json.loads(path.read_text())
            self.assertEqual(output["objective"]["seed"], 7)
            self.assertEqual(output["simulation_check"]["pooled_loss"], 0.)
            self.assertEqual(output["numerical_checks"]["comparison"]["seeds"], [101])
            with self.assertRaisesRegex(ValueError, "Fine simulation check missing or discrepant"):
                S.publish(("3adj", "balanced", .05, True))

    def test_selected_fine_fit_retains_its_objective_settings_and_predictions(self):
        with self.temporary_case() as directory:
            for seed in S.SEARCH_SEEDS:
                self.save_record(directory, f"search_{seed}.json", self.search_record(seed, eta=.8))
            fine_record = self.search_record(3, chains=12000, simulation_seed=17)
            fine_record["specification"]["maxiter"] = 150
            self.save_record(directory, "search_3_chains12000_sim17.json", fine_record)

            def close_coarse_predictions(parameters, target, variant, reference, seeds, chains):
                summary, _, mcse = self.controlled_evaluate(parameters, target, variant, reference, seeds, chains)
                if parameters[2] > .5:
                    summary["V_mean"][0] -= .5 * target["V_se"][0]
                return summary, [F.moment_loss(summary, target)] * len(seeds), mcse

            with patch.object(S, "evaluate", side_effect=close_coarse_predictions):
                assessment = S.assess(("3adj", "balanced", .05, 25000))
            self.assertTrue(assessment["selected_search"].endswith("search_3_chains12000_sim17.json"))
            output = json.loads(Path(S.publish(("3adj", "balanced", .05, True))).read_text())
            self.assertEqual(output["objective"]["chains"], 12000)
            self.assertEqual(output["objective"]["seed"], 17)
            self.assertEqual(output["optimizer"]["maxiter"], 150)
            self.assertEqual(output["params"], fine_record["params"])
            self.assertEqual(output["pred"], assessment["independent_check"]["pred"])

    def test_discrepant_fine_search_cannot_be_masked_by_coarse_agreement(self):
        with self.temporary_case() as directory:
            self.coarse_records(directory)
            self.save_record(directory, "search_3_chains12000_sim17.json",
                             self.search_record(3, eta=.8, chains=12000, simulation_seed=17))
            assessment = self.controlled_assessment()
            self.assertTrue(assessment["adequate_search_agreement"])
            self.assertTrue(assessment["adequate_monte_carlo_precision"])
            self.assertFalse(assessment["fine_simulation_check"]["adequate_agreement"])
            with self.assertRaisesRegex(ValueError, "Fine simulation check missing or discrepant"):
                S.publish(("3adj", "balanced", .05))

    def test_fine_gate_uses_latest_completed_continuation_in_both_directions(self):
        for early_eta, latest_eta, expected in ((.8, .31, True), (.31, .8, False)):
            with self.subTest(expected=expected), self.temporary_case() as directory:
                self.coarse_records(directory)
                self.save_record(directory, "search_3_chains12000_sim17.json",
                                 self.search_record(3, eta=early_eta, chains=12000, simulation_seed=17))
                self.save_record(directory, "search_3_chains12000_sim17_extended1.json",
                                 self.search_record(3, eta=latest_eta, chains=12000, simulation_seed=17))
                # An unfinished later search must not replace the completed one.
                (directory / "search_3_chains12000_sim17_extended2_progress.json").write_text("{}")
                assessment = self.controlled_assessment()
                fine = assessment["fine_simulation_check"]
                self.assertEqual(fine["adequate_agreement"], expected)
                active = [row for row in fine["candidates"] if row["active"]]
                self.assertEqual(len(active), 1)
                self.assertTrue(active[0]["path"].endswith("_extended1.json"))
                old = [row for row in fine["candidates"] if not row["active"]][0]
                self.assertEqual(old["superseded_by"], active[0]["path"])
                if expected:
                    S.publish(("3adj", "balanced", .05, True))
                else:
                    with self.assertRaisesRegex(ValueError, "Fine simulation check missing or discrepant"):
                        S.publish(("3adj", "balanced", .05, True))


if __name__ == "__main__":
    unittest.main()
