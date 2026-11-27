# Saved results

These JSON files hold fitted parameters, uncertainty estimates and simulation summaries. The plotting scripts read them directly. They are included so the paper can be rebuilt without repeating every fit.

## Chain fits

Files named `fit_s<study>_<variant>_<lag>.json` contain the fit, predictions and run information.

- `s2` and `s3` use Studies 2 and 3. `s3adj` uses the adjusted Study 3 means; `s3clean` excludes flagged participants and their downstream readers. `s3adj_gens5` uses the first five generations.
- `balanced`, `positive` and `base` differ in how examples are sampled. `register` uses a shared source after the first reading; `register_trend` lets that source change across generations.
- `lag` includes the lag-one correlations in the fitting loss; `nolag` leaves them out.

`targets.json` contains the observed summaries and their bootstrap covariance. `param_se.json`, `profile_s3.json`, `simulation_check.json` and `recovery.json` contain the uncertainty and recovery checks.

## Other analyses

| Files | Contents |
| --- | --- |
| `conditions.json`, `day_effects.json`, `ai_sensitivity.json` | Same-day comparisons, demographic checks and the participant-exclusion sensitivity analysis. |
| `drift*.json` | Direction and size of change after an exchange, including alternative learning rules. |
| `repeated_sensitivity.json` | All 97 settings of the 600-round learning-rule comparisons. |
| `reference_sensitivity.json` | Refits and network comparisons at alternative diagnostic references. |
| `network.json`, `robust.json`, `netci.json`, `net_snapshot.json` | Network scenarios, uncertainty and an example network. |
| `asymmetry_b.json`, `calibration_sensitivity.json`, `sb_sensitivity.json` | Source comparisons and sensitivity to the fitted parameters. |
| `figure_data.json` | Simulation summaries used by the figure scripts. |
| `text_examples.json` | Descriptive coding of positive and limiting statements in the texts read by participants. |

`text_coding.json`, `step2_text.json`, `step2_threshold.json` and `asymmetry.json` are exploratory results. They are not inputs to the manuscript figures.

The earlier outputs in `../results-original/` are kept separately. Some supply starting values for `src/fit.py`, together with `../fit_start_values.json`.
