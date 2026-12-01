# Saved results

Results from the general category-learning simulations and the exploratory ADHD application. Participant CSVs are not included. The observed summaries saved here are enough to refit the models and run numerical checks.

## Observed inputs

`targets.json` contains generation means, prevalence-report standard deviations, adjacent-generation correlations, their standard errors and the bootstrap covariance. The fitting objective uses standard-error-weighted moment discrepancies. The covariance is also used for local parameter-uncertainty calculations.

`conditions.json` contains the observed same-day comparisons and their denominators. `day_effects.json`, `ai_sensitivity.json`, `adjusted_means.json` and `text_examples.json` contain the other observed analyses. Updating predictions leaves the observed sections of `conditions.json` in place. Recalculating observed estimates is an optional stage that needs the participant CSVs.

## Current fitting records

`fitting_checks.zip` contains the completed search records, optimizer populations, numerical checks and progress from unfinished runs. Extract it from the repository root with `python3 -m zipfile -e results/fitting_checks.zip .`. This restores `results/fitting_stability/`, which Git ignores. Back up any new records before extracting again.

The primary records are then under `fitting_stability/<study>/<case>/`. A case is a model name, with `_reference0.025` or `_reference0.1` appended for the alternative diagnostic references.

| Record | Contents |
| --- | --- |
| `search_<seed>.json` | Completed global search, including parameters, starting values, objective specification, optimizer status and software versions. |
| `search_<seed>.npz` | Global-search population and objective values for a continuation, plus the explicit starting population for mixed-initialization runs. |
| `search_3_chains12000_sim17.json` | Larger-sample local refinement. Its `specification.method` distinguishes it from a global search. |
| `*_extended<n>.json` | A completed extension. Earlier records remain available. |
| `*_progress.json` | Progress from an unfinished or completed run. It is not a completed search record. |
| `assessment.json` | Candidate comparison, independent Monte Carlo precision, fine-simulation agreement, selection and provenance. |
| `fit.json` | Published checked fit for a non-default diagnostic reference. |

At the 5% reference, the `publish` command writes `fit_s<study>_<variant>_lag.json` at this directory's top level. Check the contents when distinguishing these fits from earlier files with similar names. Current fits have `objective.estimator = conditional_population_moments_v1`, matching target hashes and `numerical_checks` linked to the assessment.

Study keys `2` and `3` use the corresponding unadjusted summaries. `3adj` uses adjusted Study 3 means. `3clean` uses adjusted summaries after removing flagged participants and downstream readers. `3adj_gens5` uses the first five generations. The `balanced`, `positive` and `base` variants differ in case sampling. `register` uses a fixed shared source after the first reading. `register_trend` uses a shared source that changes across generations. Historical `nolag` files omit the correlation targets.

The cross-sample table uses checked `balanced`, `positive` and `base` fits for `2`, `3` and `3clean`, and a checked `balanced` fit for `3adj_gens5`. Every row in its constant-source column, including `3adj`, reports an exact lower bound calculated from the current targets. First-generation moments are free, later generations share common moments, and adjacent-generation correlations are zero. Relaxing the model's constraints this way cannot increase the minimum loss, so an actual constant-source fit cannot achieve a lower value. The bound is neither an estimated optimum nor a statistical test. The main five-model table reports the checked constant-source fit itself.

The `3clean/register` searches reached different solutions even after the two that hit the iteration limit were continued to convergence. They failed the agreement check. These records and the stopped supplementary constant-source searches remain as diagnostics. The current tables do not need supplementary constant-source fits. Older files with matching study and model names cannot substitute for checked results.

## What the numerical checks establish

Global starts are compared using the same 40,000-chain simulation bank. The selected candidate is then evaluated with eight separate 25,000-chain banks by default. Latent states are pooled before nonlinear moments such as standard deviations and correlations are calculated. The separate banks estimate Monte Carlo uncertainty. All these calculations reuse the observed targets.

Publication requires agreement from at least two independent global starts and a maximum Monte Carlo standard error no larger than 0.05 of the corresponding observed standard error. Agreement requires a loss difference at most 1, an RMS prediction difference at most 0.10 observed standard errors and a maximum prediction difference at most 0.25 observed standard errors. These are numerical tolerances, not significance thresholds.

The main fits also need a local check with at least 12,000 chains and seed 17. Local refinements do not count as additional independent global starts. Assessment uses the latest completed continuation for each optimizer seed, simulation seed and chain count, even if an earlier result agreed more closely. `publish --require-fine` requires this check to pass. Once a fine candidate exists for a main adjusted Study 3 case at the 5% reference, publication requires its agreement even without the flag.

Start with at least three global searches. Difficult cases can need new starting populations or longer searches. Main shared-source searches have an initial budget of 500 iterations. For the main constant-source model, seeds 107 and 179 added new random starting populations. A mixed-population attempt under seed 257 was stopped before completion. It has progress diagnostics but no completed search or saved population archive. The mixed scheme starts some candidates at small spread and learning rate while allowing all candidates to search the full bounds. Only completed and assessed searches count towards agreement.

`loss` in a search or published fit is calculated on that search's simulation bank. The reported discrepancy at the selected parameters is `simulation_check.pooled_loss`, calculated with the larger pooled sample. `simulation_check.mean_loss` is an older name for this same value. It is not the average of separate seed losses. Candidate ranking losses are recorded in `assessment.json`. These losses do not measure prediction in held-out participants and are not likelihood-based model-selection scores.

## Provenance and estimators

Search specifications retain the target hash, simulation seed and chain count, optimizer settings and original numerical-source hash. Assessments record exact search-file checksums. Publication rejects changed search records, newly completed unassessed records, incompatible targets or estimators, and failed numerical checks. The published output records the assessment and selected-search checksums. Runtime versions are stored with searches and assessments.

Some copying searches retain an earlier source hash because the subsequent code changes affected only shared-source moment calculations. Reusing these searches requires an `objective_revalidation` record with the current source hash, target hash, estimator and reconstructed loss. When reading the record, the code recomputes the objective at the original parameters and simulation settings and requires agreement within `1e-10`. This applies only to `balanced`, `positive` and `base`. The original source hash stays in the record. Shared-source fits cannot use this exception.

Conditional fitting integrates observation noise while simulating latent learning. Shared-source readers are independent, so their population lag correlations are exactly zero. The constant-source estimator pools latent draws from generations after the first to estimate their common distribution. Sampled-response simulations remain available for experiment bands and checks against the observation model.

## Derived predictions and scenarios

| File | Current role and dependencies |
| --- | --- |
| `figure_data.json` | Fitted boundary densities and response-sampling bands, with the source fit hash. Its independent network-locality results are retained unless explicitly refreshed. |
| `conditions.json` | Preserved observed estimates plus refreshed Study 2 and Study 3 fitted predictions, with both fit hashes. |
| `param_se.json` | Local uncertainty for the copying variants, with target and fit hashes, derivative-step sensitivity and rank diagnostics. |
| `reference_sensitivity.json` | Checked reference fits and conditional network scenarios. Matching cached network cases can be reused. |
| `calibration_sensitivity.json` | Network scenarios evaluated at the checked main copying estimate. |
| `sb_sensitivity.json` | Scenarios varying the spread of starting cutoffs using matching local uncertainty, including derivative diagnostics. |
| `drift*.json`, `repeated_sensitivity.json` | General learning-rule and repeated-exchange scenarios at their recorded settings. |
| `network.json`, `robust.json`, `netci.json`, `net_snapshot.json`, `asymmetry*.json` | Fixed-setting network scenarios, source comparisons and an example network. |

`paper/refresh_fitted_figures.py` and `paper/refresh_fitted_tables.py` update numerical entries and leave figure layouts, captions and surrounding prose in place. The top-level README lists the required inputs and stage order. `reproduce.sh` does not run the older scripts that regenerate whole TeX files.

## Superseded outputs

`recovery.json` used the earlier fitting procedure. It is kept as part of the analysis history and cannot establish recovery, identification or uncertainty coverage for the revised procedure. The manuscript reports the current numerical-stability assessments.

`profile_s3.json`, the earlier `simulation_check.json`, unchecked fit files and `../results-original/` also belong to earlier analyses unless they have been explicitly revalidated in a current assessment. `fit_start_values.json` and saved estimates can supply starting points, but do not validate a new fit. Exploratory `text_coding.json`, `step2_text.json` and `step2_threshold.json` are not inputs to the fitted-figure refresher.
