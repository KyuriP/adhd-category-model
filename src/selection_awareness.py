"""Sensitivity to how listeners interpret the speaker's choice of examples.

Run from the repository root with: bash reproduce.sh selection-awareness
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre
from scipy.stats import t

from network_model import examples
from theory_sims import BASE, RES, simulate


Q_VALUES = (0.05, 0.5, 0.9)
AWARENESS = (0.0, 0.5, 1.0)
POPULATIONS = 20
PAIRS = 100_000
GROUP_SEED = 11                       # same starting people as Fig. 4
PAIR_SEED = 817


def estimate(values):
    """Mean and Monte Carlo 95% interval across independent sampling units."""
    values = np.asarray(values)
    mean = float(values.mean())
    margin = float(t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size))
    return dict(mean=mean, low=mean - margin, high=mean + margin)


def group_run(condition):
    q, awareness, rate_only = condition
    record = simulate(q=q, R=POPULATIONS, seed=GROUP_SEED,
                      selection_awareness=awareness, rate_only=rate_only, population_details=True)
    return dict(q=q, awareness=awareness, rate_only=rate_only,
                breadth=record["change_by_population"], cutoff=record["cutoff_change_by_population"],
                breadth_at_mean_cutoff=record["breadth_at_mean_cutoff_change_by_population"])


def summarise_groups(raw):
    rows = []
    for run in raw:
        row = dict(run)
        row["breadth_points"] = estimate(np.asarray(run["breadth"]) * 100)
        row["mean_cutoff_change"] = estimate(run["cutoff"])
        row["breadth_at_mean_cutoff_points"] = estimate(100 * np.asarray(run["breadth_at_mean_cutoff"]))
        row["change_in_curvature_gap_points"] = estimate(
            100 * (np.asarray(run["breadth"]) - run["breadth_at_mean_cutoff"]))
        if run["awareness"] and not run["rate_only"]:
            control = next(r for r in raw if r["q"] == run["q"] and
                           r["awareness"] == run["awareness"] and r["rate_only"])
            row["breadth_points_vs_rate_control"] = estimate(
                100 * (np.asarray(run["breadth"]) - control["breadth"]))
            row["cutoff_vs_rate_control"] = estimate(np.asarray(run["cutoff"]) - control["cutoff"])
        rows.append(row)
    return rows


def posterior_cutoff(scores, labels, q, awareness, nodes=48):
    """Posterior mean of a single source's cutoff, from its labelled scores.

    The recipient knows the common score distribution and source prior.
    With subjective probability awareness a case is deliberately sampled
    by label, otherwise it is drawn from the population and then labelled.
    Integrate only over cutoffs consistent with all observed labels.
    """
    mu, sd = BASE["mu_b"], BASE["s_b"]
    lo = np.maximum(mu - 8 * sd, np.max(np.where(labels, -np.inf, scores), axis=1))
    hi = np.minimum(mu + 8 * sd, np.min(np.where(labels, scores, np.inf), axis=1))
    if np.any(hi <= lo):
        raise ValueError("No cutoff in prior support is consistent with the examples")
    points, weights = roots_legendre(nodes)
    grid = (hi + lo)[:, None] / 2 + (hi - lo)[:, None] * points / 2
    log_density = -0.5 * ((grid - mu) / sd) ** 2
    if awareness:
        n_pos = labels.sum(axis=1, keepdims=True)
        log_density += n_pos * np.log(1 - awareness + awareness * q / ndtr(-grid))
        log_density += (labels.shape[1] - n_pos) * np.log(
            1 - awareness + awareness * (1 - q) / ndtr(grid))
    mass = weights * np.exp(log_density - log_density.max(axis=1, keepdims=True))
    return np.sum(mass * grid, axis=1) / mass.sum(axis=1)


def pair_results():
    # The source and listener are independent draws from the same known prior.
    # All listeners under comparison see exactly the same examples at each q.
    rng = np.random.default_rng(PAIR_SEED)
    draws = ndtri(rng.uniform(ndtr(-8.0), ndtr(8.0), size=(2, PAIRS)))
    source, listener = BASE["mu_b"] + BASE["s_b"] * draws
    rows = []
    for q in Q_VALUES:
        cases, labels = examples(np.random.default_rng(PAIR_SEED + 1), np.zeros(PAIRS),
                                 source, BASE["n"], q)
        weak_move = None
        for awareness in AWARENESS:
            inferred = np.concatenate([
                posterior_cutoff(cases[i:i+2000, :, 0], labels[i:i+2000], q, awareness)
                for i in range(0, PAIRS, 2000)
            ])
            move = BASE["eta"] * (inferred - listener)
            if awareness == 0:
                weak_move = move
            row = dict(q=q, awareness=awareness, source_estimation_bias=estimate(inferred - source),
                       listener_cutoff_change=estimate(move),
                       cutoff_change_vs_unaware=estimate(move - weak_move),
                       listener_breadth_points=estimate(100 * (ndtr(-listener - move) - ndtr(-listener))))
            rows.append(row)
    return rows


def main():
    conditions = [(q, a, control) for q in Q_VALUES for a in AWARENESS
                  for control in ((False, True) if a else (False,))]
    with ProcessPoolExecutor(max_workers=2) as pool:
        raw = list(pool.map(group_run, conditions))
    result = dict(settings=dict(q=Q_VALUES, awareness=AWARENESS, agents=200,
                                populations=POPULATIONS, rounds=300, final_rounds=60,
                                lam=0.02, group_seed=GROUP_SEED, pairs=PAIRS,
                                pair_seed=PAIR_SEED, prior_sd_limit=8, quadrature_nodes=48, **BASE),
                  groups=summarise_groups(raw), bayesian_pairs=pair_results())
    path = Path(RES) / "selection_awareness.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
