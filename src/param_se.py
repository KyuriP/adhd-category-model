"""Check local parameter uncertainty at the selected conditional-moment fits.

Central differences use one fixed simulation tape. Three step sizes show how
much the local sandwich standard errors depend on the numerical derivative.
The observed moments, their ordering, diagonal fit weights and joint bootstrap
covariance are unchanged. These calculations do not establish identification or
include simulation, optimisation or model-selection uncertainty.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from conditional_moments import MomentSimulator, VARIANTS


ROOT = Path(__file__).resolve().parents[1]
ESTIMATOR = "conditional_population_moments_v1"
NAMES = ("mu_b", "s_b", "eta", "sig_p", "v", "sig_r", "c_s")
BOUNDS = {
    "mu_b": (-1.0, 3.0), "s_b": (0.01, 2.0), "eta": (0.0, 1.0),
    "sig_p": (0.01, 3.0), "v": (-1.0, 3.0), "sig_r": (0.05, 3.0),
    "c_s": (-3.0, 3.0), "b_lay": (-1.0, 3.0), "trend": (-0.5, 0.5),
}


def canonical_target_hash(target):
    encoded = json.dumps(target, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def moment_vector(summary):
    """Use the ordering written by targets.estimate, including all lag terms."""
    return np.concatenate([np.asarray(summary[key + "_mean"]) for key in "VSP"]
                          + [np.asarray(summary["P_sd"]),
                             np.asarray([summary[key + "_lag1"] for key in "VSP"])])


def target_arrays(target):
    generations = len(target["V_mean"])
    order = [f"{key}_mean[{g}]" for key in "VSP"
             for g in range(1, generations + 1)]
    order += [f"P_sd[{g}]" for g in range(1, generations + 1)]
    order += [key + "_lag1" for key in "VSP"]
    se = np.concatenate([np.asarray(target[key + "_se"]) for key in "VSP"]
                        + [np.asarray(target["P_sd_se"]),
                           np.asarray([target[key + "_lag1_se"] for key in "VSP"])])
    omega = np.asarray(target["moment_cov"], dtype=float)
    size = 4 * generations + 3
    if moment_vector(target).shape != (size,) or se.shape != (size,):
        raise ValueError("The target moments do not have a consistent generation count")
    if omega.shape != (size, size) or not np.isfinite(omega).all():
        raise ValueError("The joint bootstrap covariance has the wrong shape or non-finite values")
    if not np.isfinite(se).all() or np.any(se <= 0):
        raise ValueError("Every target standard error must be finite and positive")
    if not np.allclose(omega, omega.T, rtol=1e-10, atol=1e-12):
        raise ValueError("The joint bootstrap covariance must be symmetric")
    if not np.allclose(np.diag(omega), se**2, rtol=1e-8, atol=1e-12):
        raise ValueError("Target standard errors disagree with the covariance diagonal")
    if np.linalg.eigvalsh(omega).min() < -1e-10 * np.diag(omega).max():
        raise ValueError("The joint bootstrap covariance is not positive semidefinite")
    return generations, order, se, omega


def parameter_names(variant):
    return list(NAMES) + (["b_lay"] if variant in ("register", "register_trend") else []) + (
        ["trend"] if variant == "register_trend" else [])


def load_selected_fit(path, target, study, variant):
    """Reject historical or mismatched fits before doing any calculations."""
    raw = Path(path).read_bytes()
    fit = json.loads(raw)
    objective = fit.get("objective", {})
    if objective.get("estimator") != ESTIMATOR:
        raise ValueError(f"{path} is not a selected conditional-moment fit")
    fitted_target = fit.get("target_sha256", objective.get("target_sha256"))
    if fitted_target != canonical_target_hash(target):
        raise ValueError(f"{path} was fitted to a different target snapshot")
    if str(fit.get("study")) != str(study) or fit.get("variant") != variant:
        raise ValueError(f"{path} has different study or variant metadata")
    if fit.get("use_lag") is not True:
        raise ValueError(f"{path} does not include the lag-correlation targets")
    return fit, hashlib.sha256(raw).hexdigest()


def finite_difference_jacobian(evaluate, p, names, eta_step):
    """Use symmetric differences where possible and report boundary stencils.

    Eta uses the requested step. The other steps retain the original 0.05/0.04
    ratio. A second-order one-sided difference is used when a central difference
    would leave a search bound. Such cases are recorded, not silently clipped.
    """
    p = np.asarray(p, dtype=float)
    centre = np.asarray(evaluate(p), dtype=float)
    jacobian = np.empty((len(centre), len(p)))
    details = {}
    for column, name in enumerate(names):
        lower, upper = BOUNDS[name]
        if not lower <= p[column] <= upper:
            raise ValueError(f"{name} lies outside the recorded search bounds")
        requested = eta_step if name == "eta" else eta_step * 0.05 / 0.04
        h = min(requested, (upper - lower) / 2.0)
        left, right = p.copy(), p.copy()
        if p[column] - h >= lower and p[column] + h <= upper:
            left[column] -= h
            right[column] += h
            derivative = (evaluate(right) - evaluate(left)) / (2.0 * h)
            scheme = "central"
        elif upper - p[column] >= p[column] - lower:
            h = min(h, (upper - p[column]) / 2.0)
            left[column] += h
            right[column] += 2.0 * h
            derivative = (-3.0 * centre + 4.0 * evaluate(left) - evaluate(right)) / (2.0 * h)
            scheme = "forward_second_order"
        else:
            h = min(h, (p[column] - lower) / 2.0)
            left[column] -= h
            right[column] -= 2.0 * h
            derivative = (3.0 * centre - 4.0 * evaluate(left) + evaluate(right)) / (2.0 * h)
            scheme = "backward_second_order"
        jacobian[:, column] = derivative
        details[name] = {"requested_step": float(requested), "used_step": float(h),
                         "scheme": scheme}
    if not np.isfinite(jacobian).all():
        raise ValueError("Non-finite derivative in the simulated-moment Jacobian")
    return jacobian, details


def sandwich_covariance(jacobian, se, omega, rcond=1e-10):
    """Retain the full observed covariance while using diagonal fit weights."""
    weighted_jacobian = jacobian / se[:, None]
    singular_values = np.linalg.svd(weighted_jacobian, compute_uv=False)
    cutoff = rcond * singular_values[0] if singular_values.size else 0.0
    rank = int(np.sum(singular_values > cutoff))
    influence = np.linalg.pinv(weighted_jacobian, rcond=rcond) / se[None, :]
    covariance = influence @ omega @ influence.T
    covariance = (covariance + covariance.T) / 2.0
    full_rank = rank == jacobian.shape[1]
    condition = float(singular_values[0] / singular_values[-1]) if full_rank else None
    diagnostics = {"rank": rank, "full_column_rank": full_rank,
                   "condition_number": condition,
                   "singular_values": singular_values.tolist(), "pinv_rcond": rcond}
    return covariance, diagnostics


def estimate_uncertainty(fit, target, chains, seed, eta_steps, selected_step,
                         diagnostic_prev=0.05):
    generations, order, se, omega = target_arrays(target)
    variant = fit["variant"]
    names = parameter_names(variant)
    if not np.isclose(fit.get("diagnostic_prev", 0.05), diagnostic_prev):
        raise ValueError("The requested diagnostic reference differs from the selected fit")
    recorded_bounds = fit.get("objective", {}).get("bounds")
    if recorded_bounds is not None and not np.array_equal(
            np.asarray(recorded_bounds), np.asarray([BOUNDS[name] for name in names])):
        raise ValueError("The selected fit uses different search bounds from this derivative calculation")
    p = np.asarray([fit["params"][name] for name in names], dtype=float)
    engine = MomentSimulator(chains=chains, seed=seed, generations=generations,
                             variant=variant, diagnostic_prev=diagnostic_prev)
    evaluate = lambda value: moment_vector(engine.summarise(value))
    diagnostics = []
    for step in eta_steps:
        jacobian, stencils = finite_difference_jacobian(evaluate, p, names, step)
        covariance, rank = sandwich_covariance(jacobian, se, omega)
        sd = np.sqrt(np.maximum(0.0, np.diag(covariance)))
        # A pseudoinverse can assign zero uncertainty to an unidentified direction.
        # Keep its values only as diagnostics when the Jacobian lacks full rank.
        usable_sd = dict(zip(names, map(float, sd))) if rank["full_column_rank"] else None
        diagnostics.append({"eta_step": float(step), "steps": stencils,
                            "jacobian": jacobian.tolist(), "covariance": covariance.tolist(),
                            "se": usable_sd, "pseudoinverse_se": dict(zip(names, map(float, sd))),
                            **rank})
    chosen = next(row for row in diagnostics if np.isclose(row["eta_step"], selected_step))
    warnings = []
    if any(not row["full_column_rank"] for row in diagnostics):
        warnings.append("At least one Jacobian is rank deficient. Its pseudoinverse errors are not parameter uncertainty estimates.")
    if any(value["scheme"] != "central" for row in diagnostics for value in row["steps"].values()):
        warnings.append("Some derivatives use one-sided stencils near search bounds. The interior sandwich approximation may not apply.")
    sensitivity = {}
    for name in names:
        values = [row["se"][name] for row in diagnostics if row["se"] is not None]
        if len(values) == len(diagnostics):
            central = chosen["se"][name]
            sensitivity[name] = {"minimum": min(values), "maximum": max(values),
                                 "range_over_selected_se": (max(values) - min(values)) / central
                                 if central > 0 else None}
    selected_se = chosen["se"] or dict.fromkeys(names)
    prior = float(norm.sf(p[0]))
    prior_se = float(norm.pdf(p[0]) * selected_se["mu_b"]) if selected_se["mu_b"] is not None else None
    return {"est": dict(zip(names, map(float, p))), "se": selected_se,
            "loss": fit["loss"], "prior_prev": prior, "prior_prev_se": prior_se,
            "moment_order": order, "selected_eta_step": float(selected_step),
            "step_diagnostics": diagnostics, "se_step_sensitivity": sensitivity,
            "warnings": warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--targets", type=Path, default=ROOT / "results" / "targets.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--study", default="3adj")
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANTS),
                        default=["balanced", "positive", "base"])
    parser.add_argument("--chains", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--eta-steps", type=float, nargs="+", default=[0.02, 0.04, 0.08])
    parser.add_argument("--selected-eta-step", type=float, default=0.04)
    parser.add_argument("--diagnostic-prev", type=float, default=0.05)
    args = parser.parse_args(argv)
    if any(not np.isfinite(step) or step <= 0 for step in args.eta_steps):
        parser.error("Difference steps must be finite and positive")
    if not any(np.isclose(step, args.selected_eta_step) for step in args.eta_steps):
        parser.error("The selected step must be one of --eta-steps")
    target = json.loads(args.targets.read_text())[args.study]
    target_arrays(target)
    # Validate all inputs before calculating any derivatives or replacing output.
    inputs = {}
    for variant in args.variants:
        path = args.fit_dir / f"fit_s{args.study}_{variant}_lag.json"
        inputs[variant] = (*load_selected_fit(path, target, args.study, variant), path)
    output = {"_meta": {"estimator": ESTIMATOR, "study": args.study,
                         "target_sha256": canonical_target_hash(target),
                         "chains": args.chains, "seed": args.seed,
                         "diagnostic_prev": args.diagnostic_prev,
                         "scope": "Local approximate uncertainty, excluding simulation, optimisation and model-selection uncertainty."}}
    for variant, (fit, checksum, path) in inputs.items():
        result = estimate_uncertainty(fit, target, args.chains, args.seed,
                                      args.eta_steps, args.selected_eta_step,
                                      args.diagnostic_prev)
        result["fit_sha256"] = checksum
        result["fit_file"] = str(path.resolve())
        output[variant] = result
        print(variant, {"se": result["se"], "step_sensitivity": result["se_step_sensitivity"],
                        "warnings": result["warnings"]}, flush=True)
    path = args.output or args.fit_dir / "param_se.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
