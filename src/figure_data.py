"""Generate fitted chain predictions while retaining the network scenarios.

The chain summaries use a checked Study 3 fit against the current adjusted
targets. They contain 20,000 simulated boundaries and response bands from
400 experiments of 220 chains. The bands include sampled response noise but
do not include parameter uncertainty. Network locality results are retained
unless --refresh-locality is requested explicitly.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde, norm

from chain_model import simulate
from conditional_moments import MomentSimulator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ESTIMATOR = "conditional_population_moments_v1"
PARAMETERS = ("mu_b", "s_b", "eta", "sig_p", "v", "sig_r", "c_s")


def load_checked_fit(study, results_dir=RESULTS):
    """Read a balanced fit only when its estimator and targets are current."""
    results_dir = Path(results_dir)
    path = results_dir / f"fit_s{study}_balanced_lag.json"
    raw = path.read_bytes()
    fit = json.loads(raw)
    objective = fit.get("objective", {})
    if objective.get("estimator") != ESTIMATOR:
        raise ValueError(f"{path} does not use {ESTIMATOR}; save the checked fit before refreshing predictions")
    target = json.loads((results_dir / "targets.json").read_text())[str(study)]
    target_sha = hashlib.sha256(json.dumps(
        target, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    if objective.get("target_sha256") != target_sha or fit.get("target_sha256") != target_sha:
        raise ValueError(f"{path} was not fitted to the current targets for Study {study}")
    if (str(fit.get("study")) != str(study) or fit.get("variant") != "balanced"
            or fit.get("use_lag") is not True or fit.get("diagnostic_prev") != 0.05
            or fit.get("generations") != len(target["V_mean"])):
        raise ValueError(f"{path} has incompatible study, model, reference or generation settings")
    if len(target["V_mean"]) != 7:
        raise ValueError("These figure and condition predictions require seven fitted generations")
    parameters = [fit["params"][key] for key in PARAMETERS]
    if not np.isfinite(parameters).all():
        raise ValueError(f"{path} contains non-finite parameters")
    provenance = {
        "fit_file": path.name,
        "fit_sha256": hashlib.sha256(raw).hexdigest(),
        "fit_estimator": ESTIMATOR,
        "target_file": "targets.json",
        "target_sha256": target_sha,
        "study": str(study),
        "variant": "balanced",
        "diagnostic_prev": 0.05,
        "params": fit["params"],
    }
    return fit, provenance


def write_json(path, value):
    """Replace a complete output after all its calculations have succeeded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def chain_predictions(fit):
    """Return the fitted boundary distribution and sampled experiment bands."""
    p = [fit["params"][key] for key in PARAMETERS]
    b, _ = MomentSimulator(chains=20000, seed=11, generations=7,
                          variant="balanced", diagnostic_prev=0.05, n=10).boundaries(p)
    prevalence = 1 - norm.cdf(b)
    grid = np.linspace(0, 0.5, 101)
    prior = 1 - norm.cdf(fit["params"]["mu_b"] + fit["params"]["s_b"]
                         * np.random.default_rng(5).standard_normal(20000))
    ridge = {
        "x": grid.tolist(),
        "dens": [gaussian_kde(prevalence[:, g], bw_method=0.12)(grid).tolist()
                 for g in range(7)],
        "prior": gaussian_kde(prior, bw_method=0.12)(grid).tolist(),
        "median": np.median(prevalence, axis=0).tolist(),
        "mean": prevalence.mean(axis=0).tolist(),
        "mean_cutoff": b.mean(axis=0).tolist(),
    }
    reps = {key: [] for key in "VSP"}
    for r in range(400):
        sampled = simulate(p, "balanced", chains=220, seed=1000 + r,
                           generations=7, diagnostic_prev=0.05, n=10)
        for key in "VSP":
            reps[key].append(sampled[key].mean(axis=0))
    band = {
        key: {q: np.quantile(values, float(q) / 100, axis=0).tolist()
              for q in ("5", "25", "50", "75", "95")}
        for key, values in reps.items()
    }
    return ridge, band


def network_locality():
    """Regenerate the original network scenario only when explicitly asked."""
    import networkx as nx
    import network_model as nm

    locality = {}
    for placement in ("hubs", "random"):
        result = nm.run("scalefree", N=200, R=20, T=200, f=0.05,
                        placement=placement, lam=0.1, pos_frac=0.5,
                        seed=3, return_state=True)
        distances, values = [], []
        for k, graph in enumerate(result["graphs"]):
            experts = set(np.flatnonzero(result["expert"][k]).tolist())
            distance = nx.multi_source_dijkstra_path_length(graph, experts)
            for i in range(graph.number_of_nodes()):
                if i not in experts:
                    distances.append(min(distance.get(i, 99), 4))
                    values.append(float(result["prev"][k, i]))
        distances, values = np.asarray(distances), np.asarray(values)
        locality[placement] = {}
        for d in (1, 2, 3, 4):
            group = values[distances == d]
            locality[placement][str(d)] = {
                "n": int(len(group)),
                "q": np.quantile(group, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() if len(group) else None,
                "sample": np.random.default_rng(d).choice(
                    group, size=min(120, len(group)), replace=False
                ).tolist() if len(group) else [],
            }
    baseline = nm.run("scalefree", N=200, R=20, T=200, f=0.0,
                      lam=0.1, pos_frac=0.5, seed=3, return_state=True)
    locality["none"] = float(np.nanmean(baseline["prev"]))
    return locality


def generate(results_dir=RESULTS, refresh_locality=False):
    """Build figure data without overwriting existing output on a failed check."""
    results_dir = Path(results_dir)
    fit, provenance = load_checked_fit("3adj", results_dir)
    path = results_dir / "figure_data.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    if not refresh_locality and "locality" not in out:
        raise ValueError("No existing locality data to retain; use --refresh-locality to generate it")
    out["ridge"], out["band"] = chain_predictions(fit)
    if refresh_locality:
        out["locality"] = network_locality()
    out["prediction_provenance"] = {
        **provenance,
        "boundary_distribution": {"chains": 20000, "seed": 11, "generations": 7, "n": 10,
                                  "quantity": "unclipped 1 - Phi(b)", "kde_bandwidth": 0.12},
        "prior_distribution": {"chains": 20000, "seed": 5},
        "simulation_bands": {"experiments": 400, "chains_per_experiment": 220,
                             "seed_first": 1000, "seed_last": 1399,
                             "generations": 7, "n": 10, "sampled_responses": True,
                             "quantiles": [5, 25, 50, 75, 95],
                             "parameter_uncertainty_included": False},
    }
    write_json(path, out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--refresh-locality", action="store_true",
                        help="also regenerate the independent network scenarios")
    args = parser.parse_args(argv)
    out = generate(args.results_dir, args.refresh_locality)
    print(f"Saved {args.results_dir / 'figure_data.json'}")
    print("mean breadth", [round(value, 4) for value in out["ridge"]["mean"]])
    print("median breadth", [round(value, 4) for value in out["ridge"]["median"]])


if __name__ == "__main__":
    main()
