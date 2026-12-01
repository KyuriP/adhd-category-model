# Fitting the ADHD transmission model

This guide covers the exploratory ADHD application. The model is fitted to three responses collected after each reader received an explanation. These are whether Vincent has ADHD, whether the reader thinks they have ADHD, and their estimate of ADHD prevalence. The fit also uses differences between readers' prevalence estimates and correlations between successive readers' answers.

Fitting is much slower than the small simulation in the README. The commands below run several searches and larger simulations to check their results. Runtime depends on the model and available processors.

## Set up

Run commands from the repository root. The recorded fits used Python 3.12.14.

```sh
python3 -m pip install -r requirements.txt
bash reproduce.sh check
```

The saved observations in `results/targets.json` are sufficient for fitting. Participant CSVs are only needed to reconstruct those observations.

To inspect or continue the recorded searches, first extract their archive.

```sh
python3 -m zipfile -e results/fitting_checks.zip .
```

This restores `results/fitting_stability/`. Extract it once and back up any new work before extracting again. For a separate fitting run, keep the existing directory elsewhere and start with an empty directory at that path.

## Choose the model and observations

The default fits all five models to `3adj`, using a diagnostic reference that includes 5% of hypothetical model cases. This percentage specifies the reference boundary, rather than clinical prevalence.

| Model argument | What later readers receive |
| --- | --- |
| `balanced` | Five cases the preceding reader includes, followed by five they exclude. |
| `positive` | Ten cases the preceding reader includes. |
| `base` | Cases sampled from the full model population, then classified by the preceding reader. |
| `register` | Cases from a shared definition that stays fixed across generations. |
| `register_trend` | Cases from a shared definition that changes across generations. |

Every first reader receives five included then five excluded cases from the diagnostic reference. The shared-source versions keep this sequence for later readers. Included and excluded refer to the source's judgements.

| Study argument | Observations used |
| --- | --- |
| `2`, `3` | Unadjusted summaries from Study 2 or Study 3. |
| `3adj` | Study 3 summaries adjusted for measured participant differences. |
| `2clean`, `3clean` | Adjusted summaries after removing flagged participants and downstream readers. |
| `3adj_gens5` | Adjusted Study 3 summaries for the first five generations. |

## Run and check the fits

```sh
bash reproduce.sh search --variants balanced positive base --maxiter 300 --workers 2
bash reproduce.sh search --variants register register_trend --maxiter 500 --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh refine --workers 2
bash reproduce.sh assess --workers 2
bash reproduce.sh publish --require-fine --workers 2
```

`search` estimates parameters from three starting populations, using seeds 3, 29 and 71. Each search uses 3,000 simulated chains. `assess` compares the resulting predictions on 40,000 chains, then estimates simulation error using eight new sets of 25,000 chains.

`refine` repeats local optimization with 12,000 chains and a different simulation seed. Run `assess` again afterward to include this result. `publish` saves the checked fits locally. At the default reference, these are `results/fit_s<study>_<variant>_lag.json`.

Saving a fit requires two independent global searches to agree. Each must differ from the best candidate by at most 1 loss unit, 0.10 observed standard errors in root-mean-square prediction difference, and 0.25 observed standard errors in the largest prediction difference. The Monte Carlo standard error for each summary must be no more than 0.05 of its observed standard error. `--require-fine` also requires the larger-simulation refinement to agree. A local refinement does not count as another independent global search.

These are numerical checks. Agreement does not establish unique parameter estimates, identify how participants learned, or test predictions in new participants.

## Continue a difficult fit

Read `assessment.json` in the relevant study and model directory before deciding what to run next. The iteration budgets above are starting points.

```sh
bash reproduce.sh search --variants balanced --seeds 71 --extend 1 --maxiter 300 --workers 1
bash reproduce.sh refine --variants balanced --extend 1 --maxiter 300 --workers 1
bash reproduce.sh search --variants register --seeds 107 179 --maxiter 500 --workers 2
```

Extensions resume a saved search or refinement. New seeds add independent global starts. The optional `--initialization mixed-small-rate` starts half the candidates with small initial spread and learning rate while retaining the full search bounds. Reassess after any additional completed run, then publish only if the checks pass. Progress files from unfinished runs do not count as completed searches.

Keep the recorded source and target hashes intact. Reusing an earlier copying search after a source change requires explicit objective revalidation. See [the results guide](../results/README.md) for the requirements.

## Other observations and reference assumptions

To fit other observations or reference boundaries, run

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

Add searches or refinements if the recorded checks fail. Alternative-reference fits are saved inside their case directories.

## Update predictions

After the required main, supporting-study and alternative-reference fits pass their checks, run

```sh
bash reproduce.sh predictions
bash reproduce.sh uncertainty
bash reproduce.sh fitted-scenarios
```

These stages update predicted responses, local parameter uncertainty and sensitivity simulations. `predictions` preserves the saved observed estimates. The uncertainty calculation does not include uncertainty from optimization or model choice.

Use `bash reproduce.sh --dry-run <stage>` to inspect a command. Set `REPRO_PYTHON` to select the interpreter and `REPRO_WORKERS` to choose the number of workers for sensitivity simulations.

## Reconstruct the observations

With the participant CSVs described in the [README](../README.md) under `data/`, `bash reproduce.sh raw-targets` replaces the saved fitting observations. Refit and check the models against those new observations before running `bash reproduce.sh raw-observed` to update the supporting observed analyses. The CSV files themselves are left unchanged.
