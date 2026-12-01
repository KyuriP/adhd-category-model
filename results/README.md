# Saved results

These files contain general category-learning simulations and an exploratory application to ADHD transmission data. The raw participant CSVs are not included in this checkout. The saved observed summaries permit fitting and numerical checks without reading participant data.

## Observed inputs

`targets.json` contains generation means, prevalence-report standard deviations, adjacent-generation correlations, their standard errors and the bootstrap covariance. The fitting objective uses standard-error-weighted moment discrepancies. The covariance is also used for local parameter-uncertainty calculations.

`conditions.json` retains the observed same-day comparisons and their denominators. `day_effects.json`, `ai_sensitivity.json`, `adjusted_means.json` and `text_examples.json` contain other derived observed analyses. Prediction-only refreshes preserve the observed sections of `conditions.json`. Regenerating observed estimates requires the raw data and is an explicit optional stage.

## Current fitting records

The full fitting audit is distributed in `fitting_checks.zip`, including completed records, saved optimizer populations and retained unfinished diagnostics. From the repository root, extract it with `python3 -m zipfile -e results/fitting_checks.zip .`. This restores `results/fitting_stability/`, whose unpacked contents are ignored by Git. Preserve newly generated records before extracting the archive again.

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

At the 5% reference, publication writes `fit_s<study>_<variant>_lag.json` at this directory's top level. A filename alone does not establish that a fit uses the revised procedure. Current checked fits contain `objective.estimator = conditional_population_moments_v1`, matching target hashes and `numerical_checks` linked to the assessment.

Study keys `2` and `3` use the corresponding unadjusted summaries. `3adj` uses adjusted Study 3 means. `3clean` uses adjusted summaries after removing flagged participants and downstream readers. `3adj_gens5` uses the first five generations. The `balanced`, `positive` and `base` variants differ in case sampling. `register` uses a fixed shared source after the first reading. `register_trend` uses a shared source that changes across generations. Historical `nolag` files omit the correlation targets.

The cross-sample table requires checked `balanced`, `positive` and `base` fits for `2`, `3` and `3clean`, and a checked `balanced` fit for `3adj_gens5`. Its constant-source column is an exact lower bound computed from the current targets for every row, including `3adj`. The bound permits free first-generation moments, common later-generation moments and zero adjacent-generation correlations. Relaxing to these constraints cannot increase the minimum loss. It therefore supplies a lower bound for the actual constant-source model, not an estimated optimum or a statistical test. The main five-model table continues to report its checked constant-source fit.

The `3clean/register` searches remained split after continuations of the two capped searches converged. Their agreement assessment failed and they are not published as a checked fit. Those records, and any stopped supplementary constant-source attempts, are retained as numerical diagnostics. Supplementary constant-source publication is not a prerequisite for the current tables, and an older file with a matching study/model name is not accepted evidence.

## What the numerical checks establish

Global starts are compared using the same 40,000-chain simulation bank. The selected candidate is then evaluated with eight separate 25,000-chain banks by default. Latent states are pooled before nonlinear moments such as standard deviations and correlations are calculated. The separate banks estimate Monte Carlo uncertainty. All these calculations reuse the observed targets.

Publication requires agreement from at least two independent global starts and a maximum Monte Carlo standard error no larger than 0.05 of the corresponding observed standard error. Agreement requires a loss difference at most 1, an RMS prediction difference at most 0.10 observed standard errors and a maximum prediction difference at most 0.25 observed standard errors. These are numerical tolerances, not significance thresholds.

The protocol requires the main fits to have a local resolution check using at least 12,000 chains and seed 17. Local refinements do not increase the count of independent global starts. The fine check uses the latest completed continuation for each optimizer seed, simulation seed and chain count. A discrepant latest continuation cannot be bypassed by choosing an earlier favourable result. `publish --require-fine` requires this check to be present and satisfactory. Once a fine candidate is present for a main adjusted Study 3 case at the 5% reference, the publication gate requires its agreement even without that flag.

At least three global starts are planned initially. Difficult cases can add independent populations or extend a search. Main shared-source searches use a 500-iteration budget. The main constant-source case added cold starts under seeds 107 and 179. An independent mixed-population attempt under seed 257 was stopped before completion; its progress diagnostics are retained, but it has no completed search or saved population archive. The mixed scheme concentrates some initial candidates at small spread and learning rate while retaining the full search bounds. An attempted start is not evidence that an agreement gate passed.

`loss` in a search or published fit is the objective on that search's simulation bank. Use `simulation_check.pooled_loss` for the precise reported discrepancy at the selected parameters. The retained `simulation_check.mean_loss` field is an alias of this pooled loss, rather than an average of the separate seed losses. Candidate ranking losses are recorded separately in `assessment.json`. None of these quantities is held-out participant validation or a likelihood-based model-selection score.

## Provenance and estimators

Search specifications retain the target hash, simulation seed and chain count, optimizer settings and original numerical-source hash. Assessments record exact search-file checksums. Publication rejects changed search records, newly completed unassessed records, incompatible targets or estimators, and failed numerical checks. The published output records the assessment and selected-search checksums. Runtime versions are stored with searches and assessments.

Some copying searches retain an earlier source hash because later code changes only affected shared-source moment calculations. Such reuse requires an explicit `objective_revalidation` record with the current source hash, target hash, estimator and reconstructed loss. The reader recomputes the original objective at the recorded parameters and simulation settings and requires agreement within an absolute tolerance of `1e-10`. This exemption is limited to `balanced`, `positive` and `base`. It does not change the original source hash or apply to shared-source fits.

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

The restricted `paper/refresh_fitted_figures.py` and `paper/refresh_fitted_tables.py` readers update designated numerical entries while retaining authored figure structure, captions and surrounding prose. The top-level README lists their full prerequisites and stage order. Legacy whole-file generators are excluded from `reproduce.sh`.

## Superseded outputs

`recovery.json` and its historical runs used the earlier fitting procedure. They are retained for the analysis history and provide no recovery, identification or uncertainty-coverage evidence for the revised procedure. The manuscript uses the numerical-stability assessments instead.

`profile_s3.json`, the earlier `simulation_check.json`, unchecked fit files and files under `../results-original/` also belong to earlier analyses unless explicitly revalidated and incorporated into a current assessment. Their filenames or numerical values do not establish current status. `fit_start_values.json` and saved estimates may supply starting points without becoming validation evidence. Exploratory `text_coding.json`, `step2_text.json` and `step2_threshold.json` are not inputs to the restricted fitted-figure refresh.
