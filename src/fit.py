"""Fit the chain model to observed response moments.

Learning is simulated using fixed random draws. Response moments conditional on
the learned boundaries are integrated analytically. Independent searches and
fresh simulation draws are checked by fitting_stability.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from chain_model import simulate, summarise
from conditional_moments import MomentSimulator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
T = json.loads((RESULTS / "targets.json").read_text())
BOUNDS = [(-1, 3), (.01, 2), (0, 1), (.01, 3), (-1, 3), (.05, 3), (-3, 3)]
NAMES = ["mu_b", "s_b", "eta", "sig_p", "v", "sig_r", "c_s"]
ESTIMATOR = "conditional_population_moments_v1"


def parameter_names(variant):
    return NAMES + (["b_lay"] if variant in ("register", "register_trend") else []) + (["trend"] if variant == "register_trend" else [])


def parameter_bounds(variant):
    return BOUNDS + ([(-1, 3)] if variant in ("register", "register_trend") else []) + ([(-.5, .5)] if variant == "register_trend" else [])


def target_hash(target):
    return hashlib.sha256(json.dumps(target, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def moment_vector(summary, use_lag=True):
    values = [np.asarray(summary[k + "_mean"]) for k in "VSP"]
    values.append(np.asarray(summary["P_sd"]))
    if use_lag:
        values.append(np.array([summary[k + "_lag1"] for k in "VSP"]))
    return np.concatenate(values)


def moment_errors(target, use_lag=True):
    values = [np.asarray(target[k + "_se"]) for k in "VSP"]
    values.append(np.asarray(target["P_sd_se"]))
    if use_lag:
        values.append(np.array([target[k + "_lag1_se"] for k in "VSP"]))
    errors = np.concatenate(values)
    if not np.all(np.isfinite(errors) & (errors > 0)):
        raise ValueError("Every fitted moment needs a finite positive standard error")
    return errors


def moment_loss(summary, target, use_lag=True):
    residuals = (moment_vector(summary, use_lag) - moment_vector(target, use_lag)) / moment_errors(target, use_lag)
    return float(residuals @ residuals)


def loss(p, t, variant, use_lag, chains=3000, seed=7, diagnostic_prev=.05):
    """Legacy sampled-response loss, retained for independent cross-checks."""
    out = simulate(p, variant, chains=chains, seed=seed, generations=len(t["V_mean"]), diagnostic_prev=diagnostic_prev)
    return moment_loss(summarise(out), t, use_lag)


class MomentObjective:
    def __init__(self, target, variant, use_lag=True, chains=3000, seed=7, diagnostic_prev=.05):
        self.simulator = MomentSimulator(chains=chains, seed=seed, generations=len(target["V_mean"]), variant=variant, diagnostic_prev=diagnostic_prev)
        self.target = moment_vector(target, use_lag)
        self.errors = moment_errors(target, use_lag)
        self.use_lag = use_lag

    def residuals(self, p):
        return (moment_vector(self.simulator.summarise(p), self.use_lag) - self.target) / self.errors

    def __call__(self, p):
        residuals = self.residuals(p)
        return float(residuals @ residuals)


def saved_start(study, variant, use_lag=True):
    path = RESULTS / f"fit_s{study}_{variant}_{'lag' if use_lag else 'nolag'}.json"
    if path.exists():
        previous = json.loads(path.read_text())["params"]
        return [previous[k] for k in parameter_names(variant)]
    starts = ROOT / "fit_start_values.json"
    previous = json.loads(starts.read_text()).get(f"{study}:{variant}") if starts.exists() else None
    return [previous[k] for k in parameter_names(variant)] if previous else None


def fit(study, variant, use_lag, *, chains=3000, simulation_seed=7,
        optimizer_seed=3, maxiter=300, popsize=12, diagnostic_prev=.05,
        x0=None, init="latinhypercube", callback=None):
    """One search, with a final smooth update of response parameters only.

    An iteration-limit flag is retained. It is not replaced by a claim of search
    stability, which requires independent starts and fresh simulation checks.
    """
    target = T[str(study)]
    objective = MomentObjective(target, variant, use_lag, chains, simulation_seed, diagnostic_prev)
    bounds = parameter_bounds(variant)
    start = time.monotonic()
    result = differential_evolution(objective, bounds, seed=optimizer_seed,
        maxiter=maxiter, popsize=popsize, tol=1e-6, atol=0, polish=False,
        x0=x0, init=init, callback=callback)
    before = float(result.fun)
    parameters = result.x.copy()
    def response_residuals(response):
        candidate = parameters.copy()
        candidate[3:7] = response
        return objective.residuals(candidate)
    lower, upper = np.asarray(bounds[3:7]).T
    polished = least_squares(response_residuals, parameters[3:7], bounds=(lower, upper),
                             max_nfev=200, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    parameters[3:7] = polished.x
    if objective(parameters) < result.fun:
        result.x, result.fun = parameters, objective(parameters)
    result.response_polish = {"loss_before": before, "loss_after": float(result.fun), "nfev": int(polished.nfev)}
    result.elapsed = time.monotonic() - start
    return result


def serialise_summary(summary):
    return {k: v.tolist() if hasattr(v, "tolist") else float(v) for k, v in summary.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("variant", choices=["balanced", "positive", "base", "register", "register_trend"])
    parser.add_argument("lag", choices=["lag", "nolag"])
    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--chains", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--simulation-seed", type=int, default=7)
    args = parser.parse_args()
    result = fit(args.study, args.variant, args.lag == "lag", chains=args.chains,
                 simulation_seed=args.simulation_seed, optimizer_seed=args.seed, maxiter=args.maxiter,
                 x0=saved_start(args.study, args.variant, args.lag == "lag"))
    print(json.dumps({"loss": float(result.fun), "params": dict(zip(parameter_names(args.variant), result.x)),
                      "converged": bool(result.success), "message": str(result.message), "seconds": result.elapsed}, indent=2))
    print("This is one search. Use fitting_stability.py to compare searches and save a checked fit.")

