# Social learning and category breadth

Code for *When do categories creep? An agent-based model of social learning, applied to ADHD*, by Kyuri Park and Tanay Katiyar. The manuscript is in [paper/main.tex](paper/main.tex).

We study how learning from disagreement can broaden or narrow an existing category. Each agent has a category boundary and partly adjusts it when they disagree with another person's judgement of a case. The general analysis examines how the cases selected for discussion affect category change and whether the effect persists under different ways of learning.

ADHD transmission data provide an exploratory application of the same model. This application examines how new readers' starting views could affect the definitions they pass on. It does not experimentally test the prediction about case selection.

## Start with the saved targets

The raw participant CSVs are not included in this checkout. The frozen summaries, standard errors and bootstrap covariance in [results/targets.json](results/targets.json) are sufficient to refit the models and check numerical stability. Saved observed estimates in `results/conditions.json` can also be retained while its model predictions are refreshed.

Use Python 3.12.14 and the direct dependencies recorded for the revised fitting and refresh stages.

```sh
python3 -m pip install -r requirements-fitting.txt
python3 -m zipfile -e results/fitting_checks.zip .
bash reproduce.sh
bash reproduce.sh check
```

The archive contains the full fitting audit, saved optimizer populations and retained unfinished diagnostics. Extract it from the repository root to restore `results/fitting_stability/`, whose unpacked contents are ignored by Git. Extract once before inspecting the checks or continuing the saved searches. Preserve any new work before extracting the archive again.

Running `bash reproduce.sh` without a stage prints help and changes no files. The `check` stage runs the numerical tests that need no participant CSVs. `requirements-fitting.txt` records the fitting and simulation packages, together with the packages needed for optional raw-data analyses. The historical `requirements-lock.txt` belongs to the earlier environment and is retained for those outputs. Search and assessment records also store their NumPy and SciPy versions.

Use `--dry-run` to inspect a stage without running it. Set `REPRO_PYTHON` to select another Python executable.

```sh
bash reproduce.sh --dry-run refine --variants balanced --workers 2
```

## Checked fitting workflow

[src/fitting_stability.py](src/fitting_stability.py) saves searches, compares them, checks Monte Carlo precision and publishes checked fits. Its default case set is the five main models for adjusted Study 3 at the 5% diagnostic reference. The following commands show the stages and initial budgets for a new run. Publication remains conditional on the recorded checks.

```sh
bash reproduce.sh search --variants balanced positive base --maxiter 300 --workers 2
bash reproduce.sh search --variants register register_trend --maxiter 500 --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh refine --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh publish --require-fine --workers 2
```

The protocol starts with at least three independent optimizer seeds, initially 3, 29 and 71, with 3,000 latent chains and simulation seed 7. The first search can include a saved estimate in its starting population. Candidate comparison uses 40,000 chains with seed 101. A separate set of eight seeds, each with 25,000 chains by default, assesses precision after pooling the simulated latent states.

The `refine` stage defaults to 12,000 chains and simulation seed 17. It performs bounded local Nelder–Mead refinement from the selected coarse solution, followed by an update of the smooth response parameters. This checks sensitivity to simulation resolution and draws. Local refinements do not count as additional independent global starts. Reassess after refinement so the published record includes its agreement checks. `--require-fine` prevents main publication without a satisfactory fine check.

These are initial search budgets. Inspect the optimizer status and agreement diagnostics in each `assessment.json`. To extend a particular completed search, use the matching case and `--extend 1`, then reassess. For example,

```sh
bash reproduce.sh search --variants balanced --seeds 71 --extend 1 --maxiter 300 --workers 1
bash reproduce.sh refine --variants balanced --extend 1 --maxiter 300 --workers 1
```

Global extensions reuse the saved population. Local extensions restart from the preceding fine estimate. The fine gate uses the latest completed continuation, while retaining earlier results in the report. An incomplete progress file is not a completed search.

Difficult cases can require additional independent starts. The main constant-source case added cold seeds 107 and 179. A further mixed-population attempt under seed 257 was stopped before completion and is retained only as progress diagnostics. These commands illustrate the available additional search stages.

```sh
bash reproduce.sh search --variants register --seeds 107 179 --maxiter 500 --workers 2
bash reproduce.sh search --variants register --seeds 257 --maxiter 500 \
  --initialization mixed-small-rate --workers 1
```

The mixed initialization puts half the starting population across the full bounds and half at small initial spread and learning rate. Both initialization schemes use the same full search bounds. A completed mixed run saves its explicit starting population and search settings. The aborted seed-257 attempt has no completed population archive and does not count towards agreement. Additional completed results must be assessed before publication. The number of attempted starts alone does not establish agreement.

If completed searches are already present, start with `assess` to verify those records. A search command reuses a saved run only when its specification matches. It rejects conflicting settings instead of overwriting them. For a completely new optimization experiment, preserve the existing `results/fitting_stability/` directory separately and start with an empty directory at that path. Do not edit recorded hashes to force reuse. Explicit objective revalidation is supported for unchanged copying calculations, with the original source hash retained and the original loss reconstructed under the current code.

All numerical checks use the same observed targets. They assess optimization and simulation precision. They do not establish parameter recovery, identification or prediction in new participant data. The weighted losses are descriptive discrepancies between moments. [results/README.md](results/README.md) explains the gates, provenance fields and loss definitions. Calling `src/fit.py` directly only prints a single exploratory search and does not publish a checked fit.

### Supporting studies and reference assumptions

The supplementary tables also need checked copying fits for the other study summaries and checked fits under alternative diagnostic references. Run each set through search, assessment and publication.

```sh
for action in search assess publish; do
  bash reproduce.sh "$action" --studies 2 3 3clean \
    --variants balanced positive base --workers 2
done
for action in search assess publish; do
  bash reproduce.sh "$action" --studies 3adj_gens5 \
    --variants balanced --workers 2
done
for action in search assess publish; do
  bash reproduce.sh "$action" --studies 3adj --references 0.025 0.1 \
    --variants balanced register_trend --workers 2
done
```

Apply additional searches or refinement where the recorded checks require them. `src/reference_sensitivity.py` now reads the checked reference fits and refreshes conditional network scenarios. It does not fit the models itself.

The cross-sample table compares these copying fits with an exact lower bound on constant-source loss for each set of targets. The bound allows free first-generation moments and common later-generation moments, with zero adjacent-generation correlations. These are relaxed constraints on the constant-source model, so its attainable fitted loss cannot be lower. The table refresher computes the bounds directly from `targets.json`; supplementary constant-source fits are not required. The main five-model table retains the checked constant-source fitted loss.

The cleaned-sample constant-source searches reached distinct solutions even after both capped searches were continued to convergence. Their failed agreement assessment and continuation records are retained as diagnostics, not accepted fits. The bound supports the cross-sample comparison without treating that unresolved optimum as stable. Neither the bound nor the fitted discrepancies provide a statistical model-selection test.

## Refresh predictions and manuscript numbers

After the required fits have been published, the following stages update derived results.

```sh
bash reproduce.sh predictions
bash reproduce.sh uncertainty
bash reproduce.sh fitted-scenarios
bash reproduce.sh paper-check
bash reproduce.sh paper-refresh
bash reproduce.sh compile
```

`predictions` regenerates the fitted boundary distribution and sampled-response bands in `figure_data.json`. It also refreshes Study 2 and Study 3 predictions in `conditions.json` using `--predictions-only`, preserving the saved observed estimates. Conditional fitting integrates response noise analytically. The figure bands explicitly simulate responses across repeated experiments so they include response-sampling variation.

`uncertainty` computes local parameter uncertainty for the three copying variants, retaining derivative-step and rank diagnostics. `fitted-scenarios` updates reference, calibration and spread-of-starting-views scenarios. It requires the checked reference fits and the matching uncertainty output. Matching scenario results can be reused. Set `REPRO_WORKERS` to change the number of workers used by the scenario stages.

`paper-check` runs both [paper/refresh_fitted_figures.py](paper/refresh_fitted_figures.py) and [paper/refresh_fitted_tables.py](paper/refresh_fitted_tables.py) with `--check`. A nonzero exit means inputs need attention or numerical entries need updating. `paper-refresh` uses those same restricted refreshers to replace designated figure data and table rows while retaining authored captions and surrounding prose. They require matching current fit hashes in the derived results. The table refresh additionally needs all supporting study fits, reference summaries, condition predictions, uncertainty, calibration scenarios and main numerical assessments listed above.

The wrapper never runs the legacy `paper/make_figs.py` or `paper/make_supp.py` generators. Those generators contain older figure and supplement text and should not be used to update the authored manuscript. `compile` invokes `latexmk` on the existing TeX source. It needs a LaTeX installation. Inspect the compiled figures and tables after a numerical refresh, and review numerical claims in the narrative separately.

## Optional reconstruction from participant data

Download `Study1_Data.csv`, `Study2_Data.csv`, `Study3_Data.csv` and `Study4_Data.csv` from the authors' [Zenodo record](https://doi.org/10.5281/zenodo.23073308) and place them in `data/` at the repository root. The cleaning removes Study 2 chain 119 and corrects the Study 3 age entry of 300 to 30. It leaves the CSV files unchanged.

```sh
bash reproduce.sh raw-targets
# Refit and publish models against the resulting targets before the next stage.
bash reproduce.sh raw-observed
```

`raw-targets` explicitly replaces `targets.json` and the adjusted-mean summaries, including the five-generation targets. It needs the Study 2 and Study 3 CSVs. `raw-observed` recomputes supporting observed analyses and the condition comparison after matching fits are available. It needs the Study 2, Study 3 and Study 4 CSVs. Full test discovery includes raw-data checks and should only be used when the required CSVs are present.

```sh
python3 -m unittest discover -s tests
```

## General model scenarios and interpretation

`bash reproduce.sh scenarios` reruns the fixed-setting drift, network and repeated-learning analyses. These are separate from fitting the ADHD summaries. The repeated-learning script resumes saved completed cases by default. To regenerate network-locality data inside `figure_data.json` as well, run `python3 src/figure_data.py --refresh-locality` after publishing the main fit.

Included and excluded cases are defined by the person presenting them. These labels do not imply that either person's judgement is correct. The diagnostic reference specifies category breadth in the ADHD application. It is not an estimate of clinical prevalence. The chain data do not identify the share of included examples or the strength of returning to earlier views during repeated discussion. Those quantities are varied as scenario assumptions.

The baseline network model uses fixed rounded parameters from an earlier fit. Calibration and reference scenarios examine sensitivity to fitted parameters and reference assumptions. Comparisons across learning rules examine the direction of category change and the relative influence of sources with broad or narrow categories. Simulation intervals describe variation between populations at fixed settings. Local parameter intervals exclude simulation, optimization and model-selection uncertainty.

Historical `recovery.json`, `profile_s3.json` and related earlier fitting outputs are retained as superseded analyses. The recovery runs used the earlier fitting procedure and are not evidence for the revised procedure's recovery, identification or uncertainty coverage. They are not rerun by `reproduce.sh`.

## License

GPL-3.0. See [LICENSE](LICENSE).
