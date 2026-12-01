"""Refresh fitted table entries while preserving captions and surrounding prose."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fit as F
from fitting_stability import constant_source_lower_bound
from calibration_sensitivity import SETTINGS as CALIBRATION_SETTINGS
from reference_sensitivity import NETWORK_SETTINGS, REFERENCES

MODELS = ["balanced", "positive", "base", "register", "register_trend"]
LABELS = ["Half positive", "Positive only", "Base rate", "Shared source, constant", "Shared source, changing"]


def read_json(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_path(study, variant, results, reference=.05):
    if reference == .05:
        return results / f"fit_s{study}_{variant}_lag.json"
    return results / "fitting_stability" / study / f"{variant}_reference{reference:g}" / "fit.json"


def checked_fit(study, variant, results, reference=.05):
    path = fit_path(study, variant, results, reference)
    value = read_json(path)
    target = read_json(results / "targets.json")[study]
    target_sha = F.target_hash(target)
    expected = dict(study=study, variant=variant, diagnostic_prev=reference,
                    use_lag=True, generations=len(target["V_mean"]), target_sha256=target_sha)
    if (any(value.get(key) != wanted for key, wanted in expected.items())
            or value.get("objective", {}).get("estimator") != F.ESTIMATOR
            or value.get("objective", {}).get("target_sha256") != target_sha
            or value.get("simulation_check", {}).get("estimator") != F.ESTIMATOR):
        raise ValueError(f"Stale or incompatible fit: {path}")
    label = variant if reference == .05 else f"{variant}_reference{reference:g}"
    directory = results / "fitting_stability" / study / label
    assessment_path = directory / "assessment.json"
    assessment = read_json(assessment_path)
    checks = value.get("numerical_checks", {})
    if (not assessment.get("adequate_search_agreement")
            or not assessment.get("adequate_monte_carlo_precision")
            or checks.get("agreeing_independent_searches", 0) < 2):
        raise ValueError(f"Unchecked fit: {path}")
    identity = dict(study=study, variant=variant, diagnostic_prev=reference,
                    target_sha256=target_sha, estimator=F.ESTIMATOR)
    if (any(assessment.get(key) != wanted for key, wanted in identity.items())
            or checks.get("assessment_sha256") != file_hash(assessment_path)
            or checks.get("agreeing_independent_searches") != assessment.get("agreeing_independent_searches")):
        raise ValueError(f"Fit differs from its current numerical assessment: {path}")
    selected_path = directory / Path(assessment["selected_search"]).name
    selected = read_json(selected_path)
    selected_sha = file_hash(selected_path)
    if (selected_sha != assessment.get("selected_search_sha256")
            or selected_sha != checks.get("selected_search_sha256")
            or value["params"] != selected.get("params")
            or value.get("source_sha256") != selected["specification"].get("code_sha256")
            or value.get("pred") != assessment["independent_check"].get("pred")
            or value["simulation_check"].get("pooled_loss") != assessment["independent_check"].get("pooled_loss")):
        raise ValueError(f"Fit no longer matches the assessed parameters or predictions: {path}")
    fine = assessment.get("fine_simulation_check", {})
    if study == "3adj" and reference == .05 and not (fine.get("present") and fine.get("adequate_agreement")):
        raise ValueError(f"Main fit has no satisfactory fine simulation check: {path}")
    return value


def precise_loss(fit):
    return fit["simulation_check"]["pooled_loss"]


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def replace_rows(text, label, rows):
    marker = r"\label{" + label + "}"
    if text.count(marker) != 1:
        raise ValueError(f"Expected one table labelled {label}")
    anchor = text.index(marker)
    start = text.index(r"\midrule", anchor) + len(r"\midrule")
    end = text.index(r"\bottomrule", start)
    if r"\end{table}" in text[start:end]:
        raise ValueError(f"Table boundary mismatch at {label}")
    return text[:start] + "\n" + "\n".join(rows) + "\n" + text[end:]


def update(text, results):
    results = Path(results)
    fits = {v: checked_fit("3adj", v, results) for v in MODELS}
    target_sha = fits["balanced"]["target_sha256"]
    rows = []
    for v, label in zip(MODELS, LABELS):
        p = fits[v]["params"]
        rows.append(row(label, f"{precise_loss(fits[v]):.2f}",
                        f"{p['eta']:.2f}" if v in MODELS[:3] else "--",
                        f"{100*norm.sf(p['mu_b']):.1f}" if v in MODELS[:3] else "--"))
    text = replace_rows(text, "tab:fit", rows)

    uncertainty = read_json(results / "param_se.json")
    metadata = uncertainty.get("_meta", {})
    if (metadata.get("estimator") != F.ESTIMATOR or metadata.get("study") != "3adj"
            or metadata.get("target_sha256") != target_sha or metadata.get("diagnostic_prev") != .05):
        raise ValueError("Parameter uncertainty has incompatible targets or model settings")
    for v in MODELS[:3]:
        if (uncertainty[v]["fit_sha256"] != file_hash(fit_path("3adj", v, results))
                or uncertainty[v].get("est") != fits[v]["params"]):
            raise ValueError("Parameter uncertainty belongs to a different selected fit")
        if not np.isclose(uncertainty[v]["prior_prev"], norm.sf(fits[v]["params"]["mu_b"]), rtol=0, atol=1e-12):
            raise ValueError("Prior breadth must be evaluated at the mean prior cutoff")
    names = [(r"Mean initial cutoff $\mu_b$", "mu_b"),
             (r"Spread of starting cutoffs $s_b$", "s_b"),
             (r"Learning rate $\eta$", "eta"),
             (r"Noise in prevalence reports $\sigma_p$", "sig_p"),
             (r"Vignette score on each feature $v$", "v"),
             (r"Noise in diagnosis judgements $\sigma_r$", "sig_r"),
             (r"Self-rating adjustment $c_s$", "c_s")]
    rows = []
    for label, key in names:
        values = []
        for v in MODELS[:3]:
            estimate, se = fits[v]["params"][key], uncertainty[v]["se"][key]
            values.append(f"{estimate:.2f} ({se:.2f})" if se is not None else f"{estimate:.2f} (not identified)")
        rows.append(row(label, *values))
    prior_cells = []
    for v in MODELS[:3]:
        estimate, se = uncertainty[v]["prior_prev"], uncertainty[v]["prior_prev_se"]
        prior_cells.append(f"{100*estimate:.1f} ({100*se:.1f})" if se is not None
                           else f"{100*estimate:.1f} (not identified)")
    rows.append(row(r"Breadth at mean prior cutoff (\%)", *prior_cells))
    text = replace_rows(text, "tab:params", rows)

    rows = [row(label, *[f"{fits[v]['params'][key]:.3f}" for v in MODELS[3:]]) for label, key in names]
    rows.append(row(r"Initial common-source cutoff $b_L$", *[f"{fits[v]['params']['b_lay']:.3f}" for v in MODELS[3:]]))
    rows.append(row(r"Source change per generation $\delta$", "--", f"{fits['register_trend']['params']['trend']:.3f}"))
    text = replace_rows(text, "tab:alternative", rows)

    rows = []
    cases = [("3adj", "Study 3, adjusted means"), ("3", "Study 3, unadjusted means"),
             ("3clean", "Study 3, adjusted, AI-flagged removed"), ("2", "Study 2, unadjusted means"),
             ("3adj_gens5", "Study 3, generations 1 to 5")]
    targets = read_json(results / "targets.json")
    for study, label in cases:
        available = ["balanced"] if study.endswith("gens5") else MODELS[:3]
        values = {v: checked_fit(study, v, results) for v in available}
        lower_bound = constant_source_lower_bound(targets[study])["loss"]
        rows.append(row(label, *[f"{precise_loss(values[v]):.2f}" if v in values else "--" for v in MODELS[:3]],
                        f"{lower_bound:.2f}",
                        f"{values['balanced']['params']['eta']:.2f}"))
    text = replace_rows(text, "tab:losses", rows)

    references = read_json(results / "reference_sensitivity.json")
    settings = references.get("settings", {})
    if (settings.get("estimator") != F.ESTIMATOR or settings.get("target_sha256") != target_sha
            or settings.get("references") != list(REFERENCES) or settings.get("network") != NETWORK_SETTINGS):
        raise ValueError("Reference scenarios have incompatible targets or simulation settings")
    expected_cases = {(reference, v) for reference in REFERENCES for v in ("balanced", "register_trend")}
    actual_cases = [(value["reference"], value["variant"]) for value in references["fits"]]
    if len(actual_cases) != len(expected_cases) or set(actual_cases) != expected_cases:
        raise ValueError("Reference summaries must contain each expected fitted case once")
    reference_fits = {}
    rows = []
    for reference in REFERENCES:
        for v, label in [("balanced", "Copying"), ("register_trend", "Changing source")]:
            value = next(r for r in references["fits"] if r["reference"] == reference and r["variant"] == v)
            fitted = checked_fit("3adj", v, results, reference)
            if (value.get("fit_sha256") != file_hash(fit_path("3adj", v, results, reference))
                    or value.get("target_sha256") != target_sha or value.get("params") != fitted["params"]
                    or value.get("simulation_check") != fitted["simulation_check"]):
                raise ValueError(f"Reference summary belongs to a different selected fit: {reference:g}, {v}")
            reference_fits[reference, v] = value
            rows.append(row(f"{100*reference:g}", label, f"{value['simulation_check']['pooled_loss']:.2f}",
                            f"{100*norm.sf(value['params']['mu_b']):.2f}", f"{value['params']['eta']:.3f}"))
    text = replace_rows(text, "tab:reference", rows)

    conditions = read_json(results / "conditions.json")
    if (conditions.get("settings", {}).get("prediction_estimator") != F.ESTIMATOR
            or conditions["settings"].get("text_generation") != 7
            or conditions["settings"].get("reader_generation") != 8):
        raise ValueError("Condition predictions have incompatible response or generation settings")
    rows = []
    for label, values, ndigits in [
        ("Study 2, slope difference", {k: conditions["study2"][k]["diff"] for k in "VSP"}, [1, 1, 3]),
        ("Study 4, observed difference", conditions["study4"]["observed"], [1, 1, 2])]:
        cells = []
        for key, digits in zip("VSP", ndigits):
            a, lo, hi = np.array(values[key][:3])*(1 if key == "P" else 100)
            cells.append(f"{a:.{digits}f} ({lo:.{digits}f}, {hi:.{digits}f})")
        rows.append(row(label, *cells))
    for study, label in [("2", "Study 2 fit, predicted difference"), ("3adj", "Study 3 fit, predicted difference")]:
        if conditions["prediction_provenance"][study]["fit_sha256"] != file_hash(results/f"fit_s{study}_balanced_lag.json"):
            raise ValueError("Same-day predictions belong to a different selected fit")
        value = conditions["study4"]["predicted"][study]
        rows.append(row(label, *[f"{value[k]*(1 if k=='P' else 100):.2f}" for k in "VSP"]))
    text = replace_rows(text, "tab:conditions", rows)

    calibration = read_json(results / "calibration_sensitivity.json")
    if (calibration.get("fit_sha256") != file_hash(fit_path("3adj", "balanced", results))
            or calibration.get("target_sha256") != target_sha or calibration.get("estimator") != F.ESTIMATOR
            or calibration.get("settings") != CALIBRATION_SETTINGS
            or calibration.get("params") != {key: fits["balanced"]["params"][key] for key in ("mu_b", "s_b", "eta")}):
        raise ValueError("Calibration scenarios belong to a different selected fit or settings")
    placements = ("none", "hubs2", "random10", "hubs5")
    for name in placements:
        case = calibration["cases"][name]
        samples = np.asarray(case["replicate_values"], dtype=float)
        if (samples.shape != (CALIBRATION_SETTINGS["R"],) or not np.isfinite(samples).all()
                or np.any((samples < 0) | (samples > 1))
                or not np.isclose(case["mean"], samples.mean(), rtol=0, atol=1e-12)):
            raise ValueError(f"Calibration breadth must match its simulated proportions: {name}")
    rows = [row("Baseline parameters", "22.32", "19.23", "19.77", "17.12"),
            row("Main chain fit", *[f"{100*calibration['cases'][k]['mean']:.2f}" for k in ("none", "hubs2", "random10", "hubs5")])]
    text = replace_rows(text, "tab:calibration", rows)
    if (len(references["networks"]) != len(REFERENCES)
            or {value["reference"] for value in references["networks"]} != set(REFERENCES)):
        raise ValueError("Reference network summaries must contain each expected reference once")
    rows = []
    for value in sorted(references["networks"], key=lambda r: r["reference"]):
        source = reference_fits[value["reference"], "balanced"]
        if (value.get("fit_sha256") != source["fit_sha256"] or value.get("target_sha256") != target_sha
                or value.get("settings") != NETWORK_SETTINGS):
            raise ValueError("Reference network scenarios belong to a different selected fit or settings")
        samples = np.asarray([value["cases"][key] for key in placements], dtype=float)
        if (samples.shape != (len(placements), NETWORK_SETTINGS["R"]) or not np.isfinite(samples).all()
                or np.any((samples < 0) | (samples > 1))):
            raise ValueError("Reference network breadth must contain simulated proportions")
        difference = samples[2] - samples[1]
        mean = difference.mean()
        se = difference.std(ddof=1) / np.sqrt(len(difference))
        expected = 100 * np.array([mean, mean - 1.96*se, mean + 1.96*se])
        if not np.allclose(value["hubs2_advantage_pp"], expected, rtol=1e-12, atol=1e-12):
            raise ValueError("Reference placement advantage must be the paired difference in percentage points")
        means = 100 * samples.mean(axis=1)
        m, lo, hi = value["hubs2_advantage_pp"]
        rows.append(row(f"{100*value['reference']:g}", *[f"{mean:.2f}" for mean in means], f"{m:.2f} ({lo:.2f}, {hi:.2f})"))
    text = replace_rows(text, "tab:reference_network", rows)

    rows = []
    for v, label in zip(MODELS, LABELS):
        assessment = read_json(results/"fitting_stability"/"3adj"/v/"assessment.json")
        global_candidates = [r for r in assessment["candidates"]
                             if r["specification"].get("method", "differential_evolution") == "differential_evolution"]
        starts = len({r["specification"]["optimizer_seed"] for r in global_candidates})
        fine = [r for r in assessment["fine_simulation_check"]["candidates"] if r["active"]]
        maximum = max(r["difference_from_best"]["max_observed_se"] for r in fine)
        rows.append(row(label, f"{assessment['agreeing_independent_searches']}/{starts}", f"{maximum:.3f}",
                        f"{assessment['independent_check']['max_mcse_observed_se']:.3f}"))
    return replace_rows(text, "tab:numerical_stability", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results")
    parser.add_argument("--supp", type=Path, default=ROOT/"paper"/"supp.tex")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original = args.supp.read_text()
    revised = update(original, args.results)
    if args.check:
        raise SystemExit(0 if original == revised else 1)
    temporary = args.supp.with_suffix(".tmp")
    temporary.write_text(revised)
    temporary.replace(args.supp)
    print("Refreshed fitted table entries. Captions and narrative were preserved.")


if __name__ == "__main__":
    main()

