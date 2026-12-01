"""Repeat the chain-model search and check its numerical precision.

Searches use independent starting populations. Fresh latent simulation draws
are used first to compare candidates and then, separately, to assess precision.
These checks reuse the same observed targets and are not out-of-sample tests.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import minimize, least_squares
from scipy.stats import qmc

import fit as F
from conditional_moments import MomentSimulator, population_moments

ROOT = F.ROOT
OUT = F.RESULTS / "fitting_stability"
VARIANTS = ["balanced", "positive", "base", "register", "register_trend"]
SEARCH_SEEDS = [3, 29, 71]
CHECK_SEEDS = [1009, 2003, 3001, 4001, 5003, 6007, 7001, 8009]
COMPARISON_SEEDS = [101]
COMPARISON_CHAINS = 40000
FINE_CHAINS = 12000
FINE_SIMULATION_SEED = 17
ASSESSMENT_VERSION = 2


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_hash():
    digest = hashlib.sha256()
    for name in ("fit.py", "conditional_moments.py", "chain_model.py"):
        digest.update((ROOT / "src" / name).read_bytes())
    return digest.hexdigest()


def case_directory(study, variant, reference):
    label = variant if reference == .05 else f"{variant}_reference{reference:g}"
    return OUT / str(study) / label


def search(job):
    study, variant, seed, maxiter, chains, reference, continuation, simulation_seed = job[:8]
    initialization = job[8] if len(job) > 8 else "latin-hypercube"
    directory = case_directory(study, variant, reference)
    directory.mkdir(parents=True, exist_ok=True)
    base_suffix = f"search_{seed}" + (f"_chains{chains}_sim{simulation_seed}" if chains != 3000 or simulation_seed != 7 else "")
    suffix = base_suffix + (f"_extended{continuation}" if continuation else "")
    target = F.T[str(study)]
    target_sha = F.target_hash(target)
    result_path = directory / (suffix + ".json")
    specification = dict(study=str(study), variant=variant, diagnostic_prev=reference,
                         optimizer_seed=seed, simulation_seed=simulation_seed, chains=chains,
                         maxiter=maxiter, popsize=12, tol=1e-6, estimator=F.ESTIMATOR,
                         target_sha256=target_sha, code_sha256=source_hash())
    if initialization != "latin-hypercube":
        specification["initial_population"] = initialization
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["specification"] != specification:
            raise ValueError(f"Existing search has a different specification: {result_path}")
        return str(result_path)
    history = []
    x0 = F.saved_start(study, variant) if seed == SEARCH_SEEDS[0] else None
    initialisation = "saved estimate in an otherwise independent population" if x0 is not None else "independent Latin hypercube"
    warm_path = directory / "warm_start.json"
    if seed == SEARCH_SEEDS[0] and warm_path.exists() and not continuation:
        warm = json.loads(warm_path.read_text())
        x0 = [warm["params"][key] for key in F.parameter_names(variant)]
        initialisation = str(warm_path.relative_to(ROOT))
    init = "latinhypercube"
    initial_population = None
    if initialization == "mixed-small-rate":
        if continuation:
            raise ValueError("Continue the saved population without a new initialisation")
        bounds = np.asarray(F.parameter_bounds(variant))
        unit = qmc.LatinHypercube(d=len(bounds), seed=seed).random(12*len(bounds))
        init = qmc.scale(unit, bounds[:, 0], bounds[:, 1])
        half = len(init)//2
        init[:half, 1] = .01 + .19*unit[:half, 1]
        init[:half, 2] = .15*unit[:half, 2]
        initial_population = init.copy()
        initialisation = "Half the initial population covers the full bounds; half covers small starting-cutoff spreads (0.01 to 0.20) and learning rates (0 to 0.15), with all other bounds unchanged. The search uses the full bounds."
    if continuation:
        predecessor = directory / (base_suffix + (f"_extended{continuation-1}" if continuation > 1 else "") + ".json")
        old = json.loads(predecessor.read_text())
        if old["specification"]["target_sha256"] != target_sha:
            raise ValueError("Cannot continue a search against different targets")
        if old["specification"]["chains"] != chains:
            raise ValueError("Continuation must use the same latent simulation count")
        init = np.load(predecessor.with_suffix(".npz"))["population"]
        x0 = [old["params"][name] for name in F.parameter_names(variant)]
        initialisation = str(predecessor.relative_to(ROOT))
    start = time.monotonic()
    def report(intermediate_result):
        iteration = int(intermediate_result.nit)
        if iteration == 1 or iteration % 25 == 0:
            row = dict(iteration=iteration, loss=float(intermediate_result.fun),
                       elapsed_seconds=time.monotonic()-start)
            history.append(row)
            write_json(directory / (suffix + "_progress.json"), dict(specification=specification, history=history))
    result = F.fit(study, variant, True, chains=chains, optimizer_seed=seed,
                   simulation_seed=simulation_seed,
                   maxiter=maxiter, diagnostic_prev=reference, x0=x0, init=init, callback=report)
    arrays = dict(population=result.population, population_energies=result.population_energies)
    if initial_population is not None:
        arrays["initial_population"] = initial_population
    np.savez_compressed(result_path.with_suffix(".npz"), **arrays)
    record = dict(specification=specification, initialisation=initialisation,
                  initial_params=x0, loss=float(result.fun),
                  params=dict(zip(F.parameter_names(variant), map(float, result.x))),
                  optimizer=dict(nit=int(result.nit), nfev=int(result.nfev),
                                 converged=bool(result.success), message=str(result.message)),
                  response_polish=result.response_polish, elapsed_seconds=result.elapsed,
                  history=history, software=dict(numpy=np.__version__, scipy=scipy.__version__))
    write_json(result_path, record)
    print(f"Finished {study} {variant} ref={reference:g} start={seed} loss={result.fun:.4f} iterations={result.nit} converged={result.success}", flush=True)
    return str(result_path)


def evaluate(parameters, target, variant, reference, seeds, chains):
    boundaries, angles, vectors, losses = [], [], [], []
    for seed in seeds:
        simulator = MomentSimulator(chains=chains, seed=seed, generations=len(target["V_mean"]),
                                    variant=variant, diagnostic_prev=reference)
        b, phi = simulator.boundaries(parameters)
        summary = population_moments(b, phi, parameters, variant)
        boundaries.append(b)
        angles.append(phi)
        vectors.append(F.moment_vector(summary))
        losses.append(F.moment_loss(summary, target))
    pooled = population_moments(np.vstack(boundaries), np.vstack(angles), parameters, variant)
    vectors = np.array(vectors)
    mcse = vectors.std(axis=0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else np.full(vectors.shape[1], np.nan)
    return pooled, losses, mcse


def assessment_criteria():
    return dict(loss_units=1., rms_prediction_observed_se=.10,
                max_prediction_observed_se=.25, max_mcse_observed_se=.05,
                required_independent_searches=2)


def constant_source_lower_bound(target):
    """Relax the constant-source model to free first and common later moments."""
    loss = 0.
    common = {}
    for key in ("V_mean", "S_mean", "P_mean", "P_sd"):
        se_key = key.replace("_mean", "_se") if key.endswith("_mean") else "P_sd_se"
        values = np.asarray(target[key], dtype=float)[1:]
        errors = np.asarray(target[se_key], dtype=float)[1:]
        weights = 1. / errors**2
        optimum = float(np.average(values, weights=weights))
        common[key] = optimum
        loss += float(np.sum(((values-optimum) / errors)**2))
    loss += sum((target[key+"_lag1"] / target[key+"_lag1_se"])**2 for key in "VSP")
    return dict(loss=float(loss), common_later_moments=common,
                interpretation="Lower bound with free first-generation moments, common later moments and zero lag correlations; not a fitted model or statistical test")


def read_search_record(path, study, variant, reference, target_sha, code_sha):
    """Bind a search to its objective and retain a checksum of the exact record."""
    raw = path.read_bytes()
    record = json.loads(raw)
    specification = record["specification"]
    expected = dict(study=str(study), variant=variant, diagnostic_prev=reference,
                    estimator=F.ESTIMATOR, target_sha256=target_sha)
    for key, value in expected.items():
        actual = str(specification.get(key)) if key == "study" else specification.get(key)
        if actual != value:
            raise ValueError(f"Search {key} mismatch in {path}")
    if specification.get("simulation_seed") in COMPARISON_SEEDS + CHECK_SEEDS:
        raise ValueError(f"Search uses a comparison or precision seed in {path}")
    names = F.parameter_names(variant)
    if set(record["params"]) != set(names):
        raise ValueError(f"Search parameter names mismatch in {path}")
    parameters = np.asarray([record["params"][name] for name in names], dtype=float)
    bounds = np.asarray(F.parameter_bounds(variant))
    if (not np.isfinite(parameters).all() or np.any(parameters < bounds[:, 0])
            or np.any(parameters > bounds[:, 1])):
        raise ValueError(f"Search parameters outside the fitted bounds in {path}")
    original_code_sha = specification.get("code_sha256")
    if original_code_sha != code_sha:
        revalidation = record.get("objective_revalidation", {})
        allowed = variant in ("balanced", "positive", "base")
        expected_revalidation = dict(code_sha256=code_sha, target_sha256=target_sha, estimator=F.ESTIMATOR)
        if (not original_code_sha or not allowed or not isinstance(revalidation, dict)
                or any(revalidation.get(key) != value for key, value in expected_revalidation.items())):
            raise ValueError(f"Search code_sha256 mismatch without valid copying-objective revalidation in {path}")
        objective = F.MomentObjective(F.T[str(study)], variant, True,
                                      chains=specification["chains"], seed=specification["simulation_seed"],
                                      diagnostic_prev=reference)
        reconstructed_loss = objective(parameters)
        reported_reconstruction = float(revalidation.get("reconstructed_loss", np.nan))
        original_loss = float(record["loss"])
        if (not np.isfinite([reconstructed_loss, reported_reconstruction, original_loss]).all()
                or abs(reconstructed_loss - original_loss) > 1e-10
                or abs(reported_reconstruction - reconstructed_loss) > 1e-10):
            raise ValueError(f"Copying-objective revalidation does not reconstruct the recorded loss in {path}")
    return record, hashlib.sha256(raw).hexdigest()


def agrees_with_best(candidate, criteria):
    difference = candidate["difference_from_best"]
    return (difference["loss"] <= criteria["loss_units"]
            and difference["rms_observed_se"] <= criteria["rms_prediction_observed_se"]
            and difference["max_observed_se"] <= criteria["max_prediction_observed_se"])


def continuation_index(path):
    """Order completed continuations within a fixed search specification."""
    _, separator, number = Path(path).stem.rpartition("_extended")
    return int(number) if separator and number.isdigit() else 0


def fine_simulation_check(candidates, study, reference, criteria):
    """Check the latest completed fine search, retaining earlier results in view."""
    fine = [candidate for candidate in candidates
            if candidate["specification"]["chains"] >= FINE_CHAINS
            and candidate["specification"]["simulation_seed"] == FINE_SIMULATION_SEED]
    latest = {}
    for candidate in fine:
        specification = candidate["specification"]
        group = (specification["optimizer_seed"], specification["simulation_seed"], specification["chains"])
        if (group not in latest or continuation_index(candidate["path"])
                > continuation_index(latest[group]["path"])):
            latest[group] = candidate
    rows = []
    for candidate in fine:
        specification = candidate["specification"]
        group = (specification["optimizer_seed"], specification["simulation_seed"], specification["chains"])
        active = latest[group]["path"] == candidate["path"]
        rows.append(dict(path=candidate["path"], record_sha256=candidate["record_sha256"],
                         optimizer_seed=specification["optimizer_seed"],
                         simulation_seed=specification["simulation_seed"], chains=specification["chains"],
                         continuation=continuation_index(candidate["path"]), active=active,
                         superseded_by=None if active else latest[group]["path"],
                         optimizer=candidate["optimizer"],
                         difference_from_best=candidate["difference_from_best"],
                         adequate_agreement=bool(agrees_with_best(candidate, criteria))))
    return dict(present=bool(fine), required_for_case=bool(str(study) == "3adj" and reference == .05 and fine),
                criteria=dict(minimum_chains=FINE_CHAINS, simulation_seed=FINE_SIMULATION_SEED,
                              loss_units=criteria["loss_units"],
                              rms_prediction_observed_se=criteria["rms_prediction_observed_se"],
                              max_prediction_observed_se=criteria["max_prediction_observed_se"]),
                adequate_agreement=bool(latest) and all(agrees_with_best(row, criteria) for row in latest.values()),
                candidates=rows)


def assess(job):
    study, variant, reference, check_chains = job
    directory = case_directory(study, variant, reference)
    target = F.T[str(study)]
    target_sha = F.target_hash(target)
    code_sha = source_hash()
    criteria = assessment_criteria()
    names = F.parameter_names(variant)
    candidates = []
    for path in sorted(directory.glob("search_*.json")):
        if path.name.endswith("_progress.json"):
            continue
        record, record_sha = read_search_record(path, study, variant, reference, target_sha, code_sha)
        parameters = [record["params"][key] for key in names]
        prediction, _, _ = evaluate(parameters, target, variant, reference, COMPARISON_SEEDS, COMPARISON_CHAINS)
        candidates.append(dict(path=str(path.relative_to(ROOT)), record_sha256=record_sha, params=record["params"],
                               search_loss=record["loss"], comparison_loss=F.moment_loss(prediction, target),
                               comparison_moments=F.moment_vector(prediction).tolist(),
                               optimizer=record["optimizer"], specification=record["specification"]))
    if not candidates:
        raise ValueError(f"No searches for {study} {variant}")
    candidates.sort(key=lambda candidate: candidate["comparison_loss"])
    best = candidates[0]
    parameters = [best["params"][key] for key in names]
    pooled, losses, mcse = evaluate(parameters, target, variant, reference, CHECK_SEEDS, check_chains)
    errors = F.moment_errors(target)
    best_vector = np.array(best["comparison_moments"])
    for candidate in candidates:
        difference = (np.array(candidate["comparison_moments"]) - best_vector) / errors
        candidate["difference_from_best"] = dict(loss=candidate["comparison_loss"]-best["comparison_loss"],
                   rms_observed_se=float(np.sqrt(np.mean(difference**2))),
                   max_observed_se=float(np.max(np.abs(difference))))
    close = [candidate for candidate in candidates if agrees_with_best(candidate, criteria)]
    independent = len({candidate["specification"]["optimizer_seed"] for candidate in close
                       if candidate["specification"].get("method", "differential_evolution") == "differential_evolution"})
    scaled_mcse = mcse / errors
    bounds = np.array(F.parameter_bounds(variant))
    fractional = (np.array(parameters) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    result = dict(protocol_version=ASSESSMENT_VERSION, study=str(study), variant=variant, diagnostic_prev=reference,
                  target_sha256=target_sha, estimator=F.ESTIMATOR, source_sha256=code_sha,
                  assessment_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  software=dict(numpy=np.__version__, scipy=scipy.__version__),
                  criteria=criteria,
                  comparison=dict(estimator=F.ESTIMATOR, chains_per_seed=COMPARISON_CHAINS, seeds=COMPARISON_SEEDS,
                                  purpose="Candidate comparison against the same observed targets"),
                  selected_search=best["path"], selected_search_sha256=best["record_sha256"], candidates=candidates,
                  adequate_search_agreement=independent >= criteria["required_independent_searches"],
                  agreeing_independent_searches=independent,
                  adequate_monte_carlo_precision=bool(np.all(scaled_mcse <= criteria["max_mcse_observed_se"])),
                  fine_simulation_check=fine_simulation_check(candidates, study, reference, criteria),
                  near_bound_parameters=[name for name, frac in zip(names, fractional) if frac < .01 or frac > .99],
                  prediction_equivalent_parameter_ranges={name: [min(row["params"][name] for row in close), max(row["params"][name] for row in close)] for name in names},
                  independent_check=dict(chains_per_seed=check_chains, seeds=CHECK_SEEDS,
                     pooled_loss=F.moment_loss(pooled, target), separate_losses=losses,
                     max_mcse_observed_se=float(scaled_mcse.max()), mcse_observed_se=scaled_mcse.tolist(),
                     pred=F.serialise_summary(pooled)))
    original = directory / "search_3.json"
    if variant == "register":
        result["structural_lower_bound"] = constant_source_lower_bound(target)
    if original.exists():
        old_parameters = json.loads(original.read_text())["initial_params"]
        if old_parameters is not None:
            old_summary, _, _ = evaluate(old_parameters, target, variant, reference, CHECK_SEEDS, check_chains)
            result["previous_estimate_check"] = dict(params=dict(zip(names, old_parameters)),
                pooled_loss=F.moment_loss(old_summary, target), seeds=CHECK_SEEDS,
                chains_per_seed=check_chains, estimator=F.ESTIMATOR)
    write_json(directory / "assessment.json", result)
    print(f"Checked {study} {variant} ref={reference:g}: loss={result['independent_check']['pooled_loss']:.3f}, agreeing starts={independent}, max MCSE/SE={scaled_mcse.max():.4f}", flush=True)
    return result


def publish(job):
    if len(job) == 3:
        study, variant, reference = job
        require_fine = False
    else:
        study, variant, reference, require_fine = job
    directory = case_directory(study, variant, reference)
    raw_assessment = (directory / "assessment.json").read_bytes()
    assessment = json.loads(raw_assessment)
    target_sha = F.target_hash(F.T[str(study)])
    if assessment["target_sha256"] != target_sha:
        raise ValueError("Targets changed after the numerical checks")
    code_sha = source_hash()
    expected = dict(protocol_version=ASSESSMENT_VERSION, study=str(study), variant=variant,
                    diagnostic_prev=reference, estimator=F.ESTIMATOR, source_sha256=code_sha,
                    criteria=assessment_criteria())
    for key, value in expected.items():
        if assessment.get(key) != value:
            raise ValueError(f"Assessment {key} mismatch; reassess before publication")
    if not (assessment["adequate_search_agreement"] and assessment["adequate_monte_carlo_precision"]):
        raise ValueError(f"Numerical checks not met for {study} {variant} reference {reference}")
    completed_paths = {str(path.relative_to(ROOT)) for path in directory.glob("search_*.json")
                       if not path.name.endswith("_progress.json")}
    assessed_paths = {candidate["path"] for candidate in assessment["candidates"]}
    if completed_paths != assessed_paths:
        raise ValueError("Completed searches changed since assessment; reassess before publication")
    selected = None
    for candidate in assessment["candidates"]:
        record, record_sha = read_search_record(ROOT / candidate["path"], study, variant, reference, target_sha, code_sha)
        if record_sha != candidate["record_sha256"]:
            raise ValueError(f"Search record changed since assessment: {candidate['path']}")
        if record["params"] != candidate["params"] or record["specification"] != candidate["specification"]:
            raise ValueError(f"Search snapshot mismatch in assessment: {candidate['path']}")
        if candidate["path"] == assessment["selected_search"]:
            if record_sha != assessment["selected_search_sha256"]:
                raise ValueError("Selected search checksum mismatch; reassess before publication")
            selected = record
    if selected is None:
        raise ValueError("The selected search is absent from the assessed candidates")
    fine_check = fine_simulation_check(assessment["candidates"], study, reference, assessment["criteria"])
    if fine_check != assessment["fine_simulation_check"]:
        raise ValueError("Fine simulation check changed; reassess before publication")
    if (require_fine or fine_check["required_for_case"]) and not fine_check["adequate_agreement"]:
        raise ValueError(f"Fine simulation check missing or discrepant for {study} {variant} reference {reference}")
    check = assessment["independent_check"]
    output = dict(study=str(study), variant=variant, use_lag=True,
        generations=len(F.T[str(study)]["V_mean"]), diagnostic_prev=reference,
        loss=selected["loss"], params=selected["params"], pred=check["pred"],
        optimizer={**selected["optimizer"], **{key: selected["specification"][key] for key in ("optimizer_seed", "maxiter", "popsize", "tol")}},
        objective=dict(estimator=F.ESTIMATOR, chains=selected["specification"]["chains"],
                       seed=selected["specification"]["simulation_seed"], target_sha256=assessment["target_sha256"], bounds=F.parameter_bounds(variant)),
        target_sha256=assessment["target_sha256"],
        simulation_check=dict(estimator=F.ESTIMATOR, chains_per_seed=check["chains_per_seed"],
            seeds=check["seeds"], losses=check["separate_losses"], mean_loss=check["pooled_loss"],
            pooled_loss=check["pooled_loss"],
            software=assessment["software"],
            pooling="Moments computed after pooling all latent chains; loss calculated once"),
        numerical_checks=dict(assessment=str((directory / "assessment.json").relative_to(ROOT)),
            assessment_sha256=hashlib.sha256(raw_assessment).hexdigest(),
            assessment_script_sha256=assessment["assessment_script_sha256"],
            selected_search_sha256=assessment["selected_search_sha256"],
            agreeing_independent_searches=assessment["agreeing_independent_searches"],
            max_mcse_observed_se=check["max_mcse_observed_se"],
            near_bound_parameters=assessment["near_bound_parameters"],
            criteria=assessment["criteria"], comparison=assessment["comparison"],
            fine_simulation_check=fine_check, require_fine=bool(require_fine)),
        source_sha256=selected["specification"]["code_sha256"], software=selected.get("software", {}))
    path = (F.RESULTS / f"fit_s{study}_{variant}_lag.json" if reference == .05
            else directory / "fit.json")
    write_json(path, output)
    print(f"Saved checked fit {path.relative_to(ROOT)}", flush=True)
    return str(path)


def refine(job):
    """Check the selected solution with more latent draws and an independent tape.

    This is a local resolution check, not another independent global search.
    """
    study, variant, reference, chains, simulation_seed, maxiter, continuation = job
    directory = case_directory(study, variant, reference)
    target = F.T[str(study)]
    suffix = f"search_3_chains{chains}_sim{simulation_seed}"
    previous_suffix = suffix + (f"_extended{continuation-1}" if continuation > 1 else "")
    suffix += f"_extended{continuation}" if continuation else ""
    path = directory / (suffix + ".json")
    specification = dict(study=str(study), variant=variant, diagnostic_prev=reference,
        optimizer_seed=3, simulation_seed=simulation_seed, chains=chains,
        maxiter=maxiter, maxfev=1600, popsize=None, tol=1e-4,
        method="Nelder-Mead", purpose="Local refinement with a larger independent latent sample",
        estimator=F.ESTIMATOR, target_sha256=F.target_hash(target), code_sha256=source_hash())
    if path.exists():
        if json.loads(path.read_text())["specification"] != specification:
            raise ValueError(f"Existing refinement has different settings: {path}")
        return str(path)
    if continuation:
        starting_record = directory / (previous_suffix + ".json")
        initial = json.loads(starting_record.read_text())["params"]
    else:
        assessment = json.loads((directory / "assessment.json").read_text())
        if assessment["target_sha256"] != specification["target_sha256"]:
            raise ValueError("Targets changed since the coarse comparison")
        starting_record = ROOT / assessment["selected_search"]
        initial = json.loads(starting_record.read_text())["params"]
    names = F.parameter_names(variant)
    x0 = np.array([initial[key] for key in names])
    bounds = np.array(F.parameter_bounds(variant))
    steps = np.array([.02, .03, .025, .03, .02, .03, .03, .03, .005])[:len(x0)]
    simplex = np.tile(x0, (len(x0)+1, 1))
    for index, step in enumerate(steps):
        direction = 1 if x0[index] + step <= bounds[index, 1] else -1
        simplex[index+1, index] = np.clip(x0[index] + direction*step, *bounds[index])
    objective = F.MomentObjective(target, variant, True, chains, simulation_seed, reference)
    start = time.monotonic()
    initial_loss = objective(x0)
    history = [dict(iteration=0, loss=initial_loss, elapsed_seconds=0.)]
    count = 0
    def report(intermediate_result):
        nonlocal count
        count += 1
        if count % 25 == 0:
            history.append(dict(iteration=count, loss=float(intermediate_result.fun),
                                elapsed_seconds=time.monotonic()-start))
            write_json(directory / (suffix + "_progress.json"), dict(specification=specification, history=history))
    result = minimize(objective, x0, method="Nelder-Mead", bounds=bounds,
        options=dict(maxiter=maxiter, maxfev=1600, xatol=1e-4, fatol=1e-4,
                     initial_simplex=simplex, adaptive=True), callback=report)
    parameters = result.x.copy()
    before = float(result.fun)
    def residuals(response):
        candidate = parameters.copy()
        candidate[3:7] = response
        return objective.residuals(candidate)
    polished = least_squares(residuals, parameters[3:7], bounds=bounds[3:7].T,
                            max_nfev=200, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    parameters[3:7] = polished.x
    if objective(parameters) < result.fun:
        result.x, result.fun = parameters, objective(parameters)
    write_json(path, dict(specification=specification, initialisation=str(starting_record.relative_to(ROOT)),
        initial_params=x0.tolist(), initial_loss=initial_loss, loss=float(result.fun),
        params=dict(zip(names, map(float, result.x))),
        optimizer=dict(method="Nelder-Mead", nit=int(result.nit), nfev=int(result.nfev),
                       converged=bool(result.success), message=str(result.message)),
        response_polish=dict(loss_before=before, loss_after=float(result.fun), nfev=int(polished.nfev)),
        elapsed_seconds=time.monotonic()-start, history=history,
        software=dict(numpy=np.__version__, scipy=scipy.__version__)))
    print(f"Refined {study} {variant}: {initial_loss:.4f} to {result.fun:.4f}, evaluations={result.nfev}, converged={result.success}", flush=True)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["search", "assess", "publish", "refine"])
    parser.add_argument("--studies", nargs="+", default=["3adj"])
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEARCH_SEEDS)
    parser.add_argument("--references", nargs="+", type=float, default=[.05])
    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--chains", type=int, default=3000)
    parser.add_argument("--simulation-seed", type=int, default=7)
    parser.add_argument("--check-chains", type=int, default=25000)
    parser.add_argument("--extend", type=int, default=0)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--require-fine", action="store_true")
    parser.add_argument("--initialization", choices=["latin-hypercube", "mixed-small-rate"], default="latin-hypercube")
    args = parser.parse_args()
    cases = [(study, variant, reference) for study in args.studies for variant in args.variants for reference in args.references]
    if args.action == "search":
        jobs = [(study, variant, seed, args.maxiter, args.chains, reference, args.extend, args.simulation_seed, args.initialization)
                for study, variant, reference in cases for seed in args.seeds]
        function = search
    elif args.action == "assess":
        jobs = [(study, variant, reference, args.check_chains) for study, variant, reference in cases]
        function = assess
    elif args.action == "refine":
        jobs = [(study, variant, reference, args.chains, args.simulation_seed, args.maxiter, args.extend)
                for study, variant, reference in cases]
        function = refine
    else:
        jobs = [(*case, args.require_fine) for case in cases]
        function = publish
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()

