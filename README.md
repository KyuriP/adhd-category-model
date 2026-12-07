# adhd-category-model

Code for *When do categories creep? An agent-based model of social learning, applied to ADHD* by Kyuri Park and Tanay Katiyar.

The model looks at how a category changes when people learn it from each other. Each person has their own rule for which cases belong to the category. When two people disagree about a case, the learner moves their rule partway towards the other person's rule. We ask whether the category then becomes broader or narrower, and how this depends on which cases people talk about.

## Model

A person's rule gives weights to two features, adds them up and compares the total with a cutoff. In each interaction, one person (the source) picks a case they include or a case they exclude and says how they classify it. The learner classifies the same case with their own rule. If they agree, nothing happens. If they disagree, the learner moves their weights and cutoff a fraction of the way towards the source's.

This assumes the source also explains their reasoning, since a single labelled case does not show someone's whole rule. We also look at two learning rules that only use the case and its label.

We call the share of all possible cases that a person includes their **category breadth**. People can come to agree more while their categories get broader or narrower, so we track breadth separately from agreement.

We simulate two settings. In repeated discussion, the same people keep learning from each other. In a transmission chain, each person starts from their own view, learns once and passes their updated rule on to the next person.

## Quick example

The code uses Python 3.12. From the repository root, install the requirements with

```sh
python3 -m pip install -r requirements.txt
```

The example below runs five populations of 50 people for 100 rounds, for three values of how often the source shows a case they include.

```sh
PYTHONPATH=src python3 - <<'PYTHON'
from network_model import run

for included_share in (0.05, 0.5, 0.9):
    result = run(
        N=50, R=5, T=100,
        pos_frac=included_share,
        lam=0.1,
        seed=1,
    )
    breadth = result["mean_prev_t"]
    print(
        f"{included_share:.0%} included examples   "
        f"{breadth[0]:.1%} -> {breadth[-1]:.1%} category breadth"
    )
PYTHON
```

It prints

```text
5% included examples   21.5% -> 18.6% category breadth
50% included examples   21.5% -> 23.1% category breadth
90% included examples   21.5% -> 26.8% category breadth
```

The first number is how often included cases are shown. The other two are the mean category breadth before and after learning. When included cases are shown only 5% of the time the category gets narrower, and when they are shown 50% or 90% of the time it gets broader.

The main settings are

| Argument | Meaning |
| --- | --- |
| `pos_frac` | How often the source picks a case they include. This is not the same as the share of all cases in their category. |
| `eta` | How much of the difference between the two rules the learner closes after a disagreement. |
| `lam` | How far each person moves back towards their own starting rule after a round. Zero turns this off. |

## ADHD application

We fit the chain model to an experiment in which participants passed written explanations of ADHD along chains of readers. We use their judgements about a fictional person called Vincent, whether they think they have ADHD themselves, and their estimates of ADHD prevalence. The question is whether readers' own starting views could explain why these judgements broaden along the chains. The fit is exploratory. Other accounts can produce the same trend, so a good fit does not show how participants actually learned.

## Theory paper

The theory paper uses `src/theory_sims.py` for the simulations and `src/theory_figs.py` for the figures. To rerun both,

```sh
bash reproduce.sh theory
```

This saves `results/theory_sims.json`, `results/theory_checks.json` and `results/theory_snapshots.json` and draws the five figures in `figures/theory/`. Figure 3c also needs `results/repeated_sensitivity.json` from the `scenarios` stage.

## Files

| File or folder | Contents |
| --- | --- |
| [src/network_model.py](src/network_model.py) | Repeated discussion, used in the example above. |
| [src/repeated_learning.py](src/repeated_learning.py) | The two learning rules that use only the case and its label. |
| [src/chain_model.py](src/chain_model.py) | Transmission chains. |
| [src/fitting_stability.py](src/fitting_stability.py) | Fitting and checks that separate searches agree. |
| [src/theory_sims.py](src/theory_sims.py) | Simulations for the theory paper. |
| [src/theory_figs.py](src/theory_figs.py) | Figures for the theory paper. |
| [results/](results/) | Saved observations, fitted parameters and simulation outputs, described in the [results guide](results/README.md). |
| [tests/](tests/) | Tests of the learning rules, calculations and fitting. |

The manuscript is not part of this repository.

## Reproducing the analyses

`reproduce.sh` runs the analyses in stages. Running it without an argument lists them.

```sh
bash reproduce.sh
bash reproduce.sh check
```

The `check` stage runs the tests on the saved observations. `bash reproduce.sh scenarios` reruns the larger simulations. For the ADHD fits, see [the fitting guide](docs/fitting.md), which goes through the model variants, commands and checks in order. The fits take much longer than the example.

## Data

The participant data are in the original study's [Zenodo record](https://doi.org/10.5281/zenodo.23073308). To rebuild the observed summaries, put `Study2_Data.csv`, `Study3_Data.csv` and `Study4_Data.csv` in a `data/` folder in the repository root. The saved summaries in `results/targets.json` are enough to refit the models, so the raw files are only needed to redo the participant-data analyses.

## License

[GPL-3.0](LICENSE).
