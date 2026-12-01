# Social learning and category breadth

Code for *When do categories creep? An agent-based model of social learning, applied to ADHD*, by Kyuri Park and Tanay Katiyar. The manuscript is in [paper/main.tex](paper/main.tex).

We study how social learning can broaden or narrow a category. Each person has a boundary between the cases they include and exclude. When two people disagree about a case, the learner moves their boundary part of the way towards the other person's boundary. We ask how the choice of cases affects the direction of change, then compare this copying rule with rules that learn from a case and its label.

ADHD transmission data provide an exploratory application of the same model. This application examines how new readers' starting views could affect the definitions they pass on. It does not experimentally test the prediction about case selection.

## Start with the saved targets

Participant CSVs are not included. The saved summaries, standard errors and bootstrap covariance in [results/targets.json](results/targets.json) are enough to refit the models and check numerical stability. Updating model predictions in `results/conditions.json` also leaves its saved observed estimates in place.

The current fits were produced with Python 3.12.14 and the packages listed in `requirements-fitting.txt`.

```sh
python3 -m pip install -r requirements-fitting.txt
python3 -m zipfile -e results/fitting_checks.zip .
bash reproduce.sh
bash reproduce.sh check
```

Extract the archive from the repository root. It restores `results/fitting_stability/`, including the search records, optimizer populations and numerical checks. Git ignores this unpacked directory. Extract once before inspecting or continuing the saved runs, and back up any new results before extracting again.

Running `bash reproduce.sh` without a stage prints help and changes no files. `check` runs numerical tests using the saved targets. The dependency list also covers the optional raw-data analyses. `requirements-lock.txt` records the earlier environment, and each search and assessment records its NumPy and SciPy versions.

Use `--dry-run` to inspect a stage without running it. Set `REPRO_PYTHON` to select another Python executable.

```sh
bash reproduce.sh --dry-run refine --variants balanced --workers 2
```

## Fit the models

[src/fitting_stability.py](src/fitting_stability.py) runs several searches from different starting points, compares their predictions and checks simulation precision. By default it fits the five main models to adjusted Study 3 summaries at the 5% diagnostic reference. Start a new run with the following stages. `publish` saves a fit only after it passes the numerical checks.

```sh
bash reproduce.sh search --variants balanced positive base --maxiter 300 --workers 2
bash reproduce.sh search --variants register register_trend --maxiter 500 --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh refine --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh publish --require-fine --workers 2
```

The initial searches use optimizer seeds 3, 29 and 71, each with 3,000 latent chains and simulation seed 7. The first can include a saved estimate in its starting population. `assess` compares candidates using 40,000 chains, then checks precision using eight new simulation seeds with 25,000 chains each. Latent states are pooled before calculating the response moments.

`refine` uses 12,000 chains and simulation seed 17 to check whether a larger simulation changes the result. It starts a bounded local Nelder–Mead search from the selected estimate, then updates the smooth response parameters. This is a local check and does not count as another independent global search. Run `assess` again afterwards. `publish --require-fine` requires satisfactory agreement with this larger simulation.

These are starting budgets. Check the optimizer status and agreement measures in each `assessment.json`. To continue a completed search, select the same case and add `--extend 1`, then reassess.

```sh
bash reproduce.sh search --variants balanced --seeds 71 --extend 1 --maxiter 300 --workers 1
bash reproduce.sh refine --variants balanced --extend 1 --maxiter 300 --workers 1
```

Global extensions reuse the saved population. Local extensions restart from the preceding fine estimate. Assessment uses the latest completed continuation and keeps earlier results for comparison. An unfinished run's progress file does not count as a completed search.

Some cases need more independent starts. For the main constant-source model, we added seeds 107 and 179 with new random starting populations. A further attempt under seed 257 was stopped before completion. The commands for these additional searches were

```sh
bash reproduce.sh search --variants register --seeds 107 179 --maxiter 500 --workers 2
bash reproduce.sh search --variants register --seeds 257 --maxiter 500 \
  --initialization mixed-small-rate --workers 1
```

The mixed initialization puts half the candidates across the full bounds and half at small initial spread and learning rate. All candidates can still search the full bounds. Completed mixed runs save their starting population and settings. The stopped seed-257 attempt has only progress diagnostics and does not count towards agreement. Assess any additional completed searches before publication.

If the searches are already saved, start with `assess`. Search commands reuse a record only when its settings match and reject conflicting settings. For a separate optimization experiment, back up `results/fitting_stability/` and start with an empty directory at that path. Keep recorded hashes intact. Reusing an earlier copying search after a source change requires explicit objective revalidation, as described in [results/README.md](results/README.md).

These checks use the same observed targets throughout. They assess optimization and simulation precision, not parameter recovery, identification or prediction in new participant data. The weighted losses describe discrepancies between moments. [results/README.md](results/README.md) gives the agreement thresholds, record formats and loss definitions. Running `src/fit.py` directly prints one exploratory search without publishing a checked fit.

### Other studies and diagnostic references

The supplementary tables also use fits to other study summaries and alternative diagnostic references. Run each set through search, assessment and publication.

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

Add searches or refinement where the checks require them. `src/reference_sensitivity.py` reads these checked fits to update the network scenarios. It does not fit the models itself.

The cross-sample table compares the copying fits with an exact lower bound on constant-source loss. To calculate the bound, first-generation moments are free, later generations share common moments, and adjacent-generation correlations are zero. This relaxes the model's constraints, so an actual constant-source fit cannot achieve a lower loss. The table refresher calculates the bounds from `targets.json`. It does not need supplementary constant-source fits. The main five-model table uses the checked constant-source fitted loss.

For the cleaned sample, constant-source searches reached different solutions even after the two searches that hit the iteration limit were continued to convergence. Those records remain as diagnostics. Using the bound lets us make the cross-sample comparison without relying on that unresolved fit. Neither the bound nor the fitted losses are statistical model-selection tests.

## Refresh predictions and manuscript numbers

After publishing the required fits, update predictions, uncertainty, scenarios and manuscript numbers in this order.

```sh
bash reproduce.sh predictions
bash reproduce.sh uncertainty
bash reproduce.sh fitted-scenarios
bash reproduce.sh paper-check
bash reproduce.sh paper-refresh
bash reproduce.sh compile
```

`predictions` updates the fitted boundary distribution and response bands in `figure_data.json`, plus Study 2 and Study 3 predictions in `conditions.json`. It uses `--predictions-only` to keep the saved observed estimates. Fitting integrates response noise analytically, while the figure bands simulate responses across repeated experiments to show response-sampling variation.

`uncertainty` calculates local parameter uncertainty for the three copying variants and records derivative-step and rank diagnostics. `fitted-scenarios` updates scenarios for the diagnostic reference, fitted parameters and spread of starting views. It needs the checked reference fits and matching uncertainty output. It reuses saved scenarios when their inputs match. Set `REPRO_WORKERS` to change the number of scenario workers.

`paper-check` runs [paper/refresh_fitted_figures.py](paper/refresh_fitted_figures.py) and [paper/refresh_fitted_tables.py](paper/refresh_fitted_tables.py) with `--check`. A nonzero exit means an input needs attention or a numerical entry needs updating. `paper-refresh` uses the same scripts to update figure data and table rows, leaving captions and surrounding prose in place. Both scripts check that derived results match the current fits. Table updates also need the supporting study fits, reference summaries, condition predictions, uncertainty, calibration scenarios and main assessments listed above.

The older `paper/make_figs.py` and `paper/make_supp.py` generators contain earlier manuscript text. Running them would replace the revised figures and supplement, so `reproduce.sh` leaves them out. `compile` runs `latexmk` on the existing TeX files and needs a LaTeX installation. After refreshing numbers, inspect the compiled figures and tables and check any numerical claims in the prose.

## Optional reconstruction from participant data

Download `Study1_Data.csv`, `Study2_Data.csv`, `Study3_Data.csv` and `Study4_Data.csv` from the authors' [Zenodo record](https://doi.org/10.5281/zenodo.23073308) and place them in `data/` at the repository root. The cleaning removes Study 2 chain 119 and corrects the Study 3 age entry of 300 to 30. It leaves the CSV files unchanged.

```sh
bash reproduce.sh raw-targets
# Refit and publish models against the resulting targets before the next stage.
bash reproduce.sh raw-observed
```

`raw-targets` replaces `targets.json` and the adjusted-mean summaries, including the five-generation targets. It needs the Study 2 and Study 3 CSVs. After refitting, `raw-observed` recomputes the supporting observed analyses and condition comparison using the Study 2, Study 3 and Study 4 CSVs. Full test discovery also needs these participant files.

```sh
python3 -m unittest discover -s tests
```

## General model scenarios and interpretation

`bash reproduce.sh scenarios` reruns the drift, network and repeated-learning analyses at their fixed settings. These are separate from fitting the ADHD summaries. The repeated-learning script resumes from saved completed cases. To update the network-locality data in `figure_data.json` as well, run `python3 src/figure_data.py --refresh-locality` after publishing the main fit.

Included and excluded cases are defined by the person presenting them. These labels do not imply that either person's judgement is correct. The diagnostic reference specifies category breadth in the ADHD application. It is not an estimate of clinical prevalence. The chain data do not identify the share of included examples or the strength of returning to earlier views during repeated discussion. Those quantities are varied as scenario assumptions.

The baseline network model uses fixed rounded parameters from an earlier fit. Calibration and reference scenarios examine sensitivity to fitted parameters and reference assumptions. Comparisons across learning rules examine the direction of category change and the relative influence of sources with broad or narrow categories. Simulation intervals describe variation between populations at fixed settings. Local parameter intervals exclude simulation, optimization and model-selection uncertainty.

Historical `recovery.json`, `profile_s3.json` and related earlier fitting outputs are retained as superseded analyses. The recovery runs used the earlier fitting procedure and are not evidence for the revised procedure's recovery, identification or uncertainty coverage. They are not rerun by `reproduce.sh`.

## License

GPL-3.0. See [LICENSE](LICENSE).
