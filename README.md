# Social learning and ADHD category breadth

Code for *When do categories creep? A computational model of social learning, applied to ADHD*, by Kyuri Park and Tanay Katiyar. The manuscript is in [paper/main.tex](paper/main.tex).

We ask how learning from other people changes who is thought to have ADHD. Each agent has a category boundary and partly adjusts it when they disagree with another person's judgement of an example. We fit the model to the transmission-chain experiments of Katiyar et al., then examine repeated discussion on networks and compare alternative learning rules.

## Data

Download `Study1_Data.csv`, `Study2_Data.csv`, `Study3_Data.csv` and `Study4_Data.csv` from the authors' [Zenodo record](https://doi.org/10.5281/zenodo.23073308) and place them in a folder called `data/` at the repository root. The raw data are not included here.

The cleaning follows the original authors' scripts: remove chain 119 from Study 2 and correct the age entry of 300 to 30 in Study 3. The raw CSV files are left unchanged.

## Running the analyses

The analyses use Python 3.12. From the repository root:

```sh
python3 -m pip install -r requirements-lock.txt
./reproduce.sh
```

This reruns data preparation, fitting, simulation checks and figure generation. The fits and recovery runs take most of the time. To reuse the saved fits, learning-rate profile and recovery results:

```sh
FAST=1 ./reproduce.sh
```

Both modes need the raw study files and write their outputs to `results/`. The fast run still reruns the predictions and repeated-learning simulations. Set `RECOVERY_WORKERS` and `SENSITIVITY_WORKERS` to change the number of parallel processes. The reference and repeated-learning sensitivity scripts can resume saved runs when called separately without `--restart`.

To run a single analysis, work from `src/`, for example:

```sh
cd src
python3 conditions.py
```

The figure scripts read the saved results and write `paper/figures.tex` and `paper/supp.tex`. Once those are generated, compile the paper from `paper/` with `latexmk -pdf main.tex`. LaTeX is needed only for this step.

The tests run from the repository root and use the raw study files:

```sh
python3 -m unittest discover -s tests
```

## Where to start

| File | What it does |
| --- | --- |
| [src/chain_model.py](src/chain_model.py) | Simulates readers passing an explanation down a chain. |
| [src/fit.py](src/fit.py) | Fits model variants to the observed chain summaries. |
| [src/targets.py](src/targets.py) | Computes the fit targets and uncertainty by resampling whole chains. |
| [src/network_model.py](src/network_model.py) | Runs repeated discussion between neighbours on a network. |
| [src/repeated_learning.py](src/repeated_learning.py) | Compares copying with two rules that learn from labels alone. |
| [src/repeated_sensitivity.py](src/repeated_sensitivity.py) | Runs the 600-round comparisons across learning rules, source placements and update strengths. |
| [src/reference_sensitivity.py](src/reference_sensitivity.py) | Refits at diagnostic references of 2.5%, 5% and 10%. |
| [paper/make_figs.py](paper/make_figs.py), [paper/make_supp.py](paper/make_supp.py) | Builds the figures and supplementary material from saved results. |

The other scripts in `src/` cover the same-day comparisons, demographic adjustments, text coding and simulation checks. Each starts with a short description. [results/README.md](results/README.md) explains the saved files and fit names.

## Interpreting the model

The diagnostic reference sets category breadth in the model; it is not an estimate of clinical prevalence. The chain data do not identify the share of positive examples or how strongly people return to their initial views during repeated discussion. We vary those quantities as scenario assumptions.

The network model uses rounded parameters from an earlier fit. `calibration_sensitivity.py` repeats the expert-placement comparison with the main fitted parameters. Refitting at different diagnostic references gives similar initial category breadth but different learning rates.

Broadening with many positive examples occurs under all three tested learning rules. The relative influence of broad and strict sources is more dependent on the rule: a fixed-step learner can remove or reverse the advantage of broad sources. The chain data also cannot establish that copying caused the observed changes; a changing shared source fits at least as well.

The 600-round comparisons summarise rounds 481–600, without assuming equilibrium. Simulation intervals describe variation between populations at fixed settings. Fitted parameter intervals use a local approximation and exclude simulation and model-selection uncertainty.

## License

GPL-3.0. See [LICENSE](LICENSE).
