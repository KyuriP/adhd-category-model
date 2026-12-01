# Saved results

These files contain the observed summaries used for fitting and the results of the simulations. They are saved as JSON so the analysis scripts can read them directly.

## The main files

| File | Contents |
| --- | --- |
| `targets.json` | The observed responses by generation, differences between readers' prevalence estimates, correlations between successive readers, and their uncertainty. |
| `fit_s*.json` | The checked parameter estimates for each study and model. |
| `figure_data.json` | Predicted responses and distributions of category breadth from the fitted model, plus the network-locality comparison. |
| `conditions.json` | Observed comparisons between writing conditions and the corresponding model predictions. |
| `param_se.json` | Local parameter-uncertainty estimates and checks of their numerical calculation. |
| `reference_sensitivity.json`, `calibration_sensitivity.json`, `sb_sensitivity.json` | How the results change under other reference definitions, fitted parameters and spreads of starting views. |
| `drift.json`, `drift_size.json`, `drift_rules.json`, `repeated_sensitivity.json` | General simulations of category change under different case selection and learning rules. |
| `network.json`, `robust.json`, `netci.json`, `net_snapshot.json`, `asymmetry_b.json` | Network comparisons and the influence of sources with fixed definitions. |
| `adjusted_means.json`, `day_effects.json`, `ai_sensitivity.json`, `text_examples.json` | Supporting analyses of the participant data. The AI analysis concerns participants' reported use of AI when writing their explanations. |

## Reading a fitted result

For example, `fit_s3adj_balanced_lag.json` contains the fit to adjusted Study 3 responses when each reader receives five included and five excluded cases. The `lag` suffix means correlations between successive readers are included in the fitting observations. The [fitting guide](../docs/fitting.md) explains the other study and model names.

`params` gives the estimated parameters. `objective` describes the calculation used to fit them. `numerical_checks` links the fit to the completed checks of the searches and simulation error. The current checked fits use `conditional_population_moments_v1` as their estimator.

`loss` is the fitting discrepancy on the search's simulation sample. `simulation_check.pooled_loss` evaluates the selected parameters using a larger sample pooled across independent simulation runs. The older field name `mean_loss` refers to this same pooled calculation. Neither value measures prediction in new participants or provides a likelihood-based model comparison.

## Records of the searches

`fitting_checks.zip` contains the detailed search records. From the repository root, extract it with

```sh
python3 -m zipfile -e results/fitting_checks.zip .
```

This restores `results/fitting_stability/`. Extract once, and back up any new runs before extracting again.

Within each study and model directory, `search_<seed>.json` records a completed search and `search_<seed>.npz` stores the population needed to continue it. Files ending in `_extended<n>` are completed continuations. A `_progress.json` file records progress and may belong to a run that did not finish. `assessment.json` compares the completed searches and estimates simulation error. Alternative-reference fits are stored as `fit.json` inside their case directories.

The archive includes unsuccessful and unfinished attempts. In particular, the constant-source searches for the cleaned Study 3 sample did not agree. Those records are retained, but they are not accepted fits. The cross-sample constant-source comparison instead uses an exact lower bound calculated from the observed summaries by `constant_source_lower_bound` in `src/fitting_stability.py`. That bound is not a fitted optimum or a statistical test.

## What the checks establish

The checks ask whether independent searches give sufficiently similar predictions and whether simulation error is small relative to uncertainty in the observed responses. The [fitting guide](../docs/fitting.md) gives the numerical thresholds. Passing these checks does not establish unique parameter estimates or identify the mechanism behind the observed responses.

Searches and assessments record the inputs, software versions and checksums needed to trace each fit. Some copying searches predate a change to the shared-source calculation. Their `objective_revalidation` records show that the original copying loss was reproduced within `1e-10` under the current code. This exception applies only to `balanced`, `positive` and `base`. It preserves the original source hash and cannot be used for shared-source fits. Keep these records intact when continuing a search.

The starting estimates in the root-level `fit_start_values.json` help initialize searches. They are not checked results. Earlier exploratory analyses and superseded outputs remain in Git history.
