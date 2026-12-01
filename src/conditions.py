"""Compare same-day conditions and predict responses to a generation-7 text.

For Study 2, estimate generational slopes under the examples and words
instructions, and their difference, with standard errors clustered by chain.
For Study 4, compare responses to the criteria and a generation-7 Study 2 text
with predictions from the Study 2 and Study 3 fits. With --predictions-only,
retain the saved observed estimates without reading any participant data.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from conditional_moments import MomentSimulator
from figure_data import ESTIMATOR, PARAMETERS, RESULTS, load_checked_fit, write_json


def agreement(s):
    from load import LIK

    values = s.map(LIK)
    return values.ge(4).astype(float).where(values.notna())


def frame(study):
    """Read participant data only for an explicitly requested observed analysis."""
    import pandas as pd
    from preprocess import study_data
    from targets import logit

    data = study_data(study)
    self_column = "Self.Diagnosis.Qs_1" if study == 1 else "Self.Diagnosis.Q_1"
    x = pd.DataFrame({
        "chain": data.chain if "chain" in data else data["Assigned_Chain"],
        "gen": data.gen.astype(int),
        "V": agreement(data["Other.Diagnosis.Qs_1"]),
        "S": agreement(data[self_column]),
        "P": logit(pd.to_numeric(data["Q_Prevalence.Rate"], errors="coerce")),
    })
    if study in (1, 2):
        x["cond"] = data["prompt"]
    if "Progress" in data:
        x = x[data["Progress"].values == 100]
    return x


def observed_results():
    """Recompute the original estimates when the participant data are available."""
    import pandas as pd
    import statsmodels.formula.api as smf
    from preprocess import study_data
    from targets import logit

    out = {"study2": {}, "study4": {}}
    x2 = frame(2)
    x2["ex"] = (x2.cond == "examples").astype(float)
    for outcome in "VSP":
        valid = x2.dropna(subset=[outcome])
        model = smf.ols(f"{outcome} ~ C(gen) + ex + ex:gen", valid).fit(
            cov_type="cluster", cov_kwds={"groups": valid.chain})
        result = {
            "diff": [float(model.params["ex:gen"]), *map(float, model.conf_int().loc["ex:gen"])],
            "p": float(model.pvalues["ex:gen"]),
        }
        for condition in ("words", "examples"):
            group = valid[valid.cond == condition]
            slope = smf.ols(f"{outcome} ~ gen", group).fit(
                cov_type="cluster", cov_kwds={"groups": group.chain})
            result[condition] = [float(slope.params["gen"]), *map(float, slope.conf_int().loc["gen"])]
        out["study2"][outcome] = result
    # Descriptive signs only. Outcomes are correlated, so this is not a sign test.
    out["study2"]["all_three_positive"] = all(out["study2"][key]["diff"][0] > 0 for key in "VSP")

    data4 = study_data(4)
    x4 = pd.DataFrame({
        "gen": data4.gen.astype(int), "prog": data4.Progress,
        "V": agreement(data4["Other.Diagnosis.Qs_1"]),
        "S": agreement(data4["Self.Diagnosis.Q_1"]),
        "P": logit(pd.to_numeric(data4["Q_Prevalence.Rate"], errors="coerce")),
    })
    x4 = x4[x4.prog == 100]
    observed = {}
    for outcome in "VSP":
        first = x4[x4.gen == 1][outcome].dropna()
        last = x4[x4.gen == 7][outcome].dropna()
        difference = last.mean() - first.mean()
        se = np.sqrt(first.var() / len(first) + last.var() / len(last))
        observed[outcome] = [float(difference), float(difference - 1.96 * se),
                             float(difference + 1.96 * se), int(len(first)), int(len(last))]
    out["study4"]["observed"] = observed
    out["settings"] = {"study2_chains": int(x2.chain.nunique()), "study2_n": len(x2)}
    return out


def refresh_predictions(observed, results_dir=RESULTS):
    """Update model predictions while preserving all supplied observed values."""
    if "study2" not in observed or "observed" not in observed.get("study4", {}):
        raise ValueError("Saved conditions.json must contain the Study 2 and Study 4 observed estimates")
    # Validate both fits before running either prediction.
    fits = {key: load_checked_fit(key, results_dir) for key in ("2", "3adj")}
    out = copy.deepcopy(observed)
    predicted, provenance = {}, {}
    simulator = MomentSimulator(chains=40000, seed=5, generations=8,
                                variant="balanced", diagnostic_prev=0.05, n=10)
    for key, (fit, source) in fits.items():
        parameters = [fit["params"][name] for name in PARAMETERS]
        moments = simulator.summarise(parameters)
        # A new reader of the generation-7 text receives an eighth reading.
        predicted[key] = {
            outcome: float(moments[outcome + "_mean"][7] - moments[outcome + "_mean"][0])
            for outcome in "VSP"
        }
        predicted[key]["eta"] = fit["params"]["eta"]
        provenance[key] = source
    out["study4"]["predicted"] = predicted
    out.setdefault("settings", {}).update({
        "prediction_chains": 40000, "prediction_seed": 5,
        "prediction_estimator": ESTIMATOR, "prediction_n": 10,
        "diagnostic_prev": 0.05, "text_generation": 7, "reader_generation": 8,
        "parameter_uncertainty_included": False,
    })
    out["prediction_provenance"] = provenance
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--predictions-only", action="store_true",
                        help="reuse saved observed estimates without reading participant data")
    args = parser.parse_args(argv)
    path = args.results_dir / "conditions.json"
    if args.predictions_only:
        observed = json.loads(path.read_text())
    else:
        observed = observed_results()
    out = refresh_predictions(observed, args.results_dir)
    write_json(path, out)
    print(f"Saved {path}")
    print(json.dumps(out["study4"]["predicted"], indent=2))


if __name__ == "__main__":
    main()
