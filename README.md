# How social learning changes categories

Research code by Kyuri Park and Tanay Katiyar for *When do categories creep? An agent-based model of social learning, applied to ADHD*.

Imagine two people deciding which boxes count as large. One reserves the word for the largest boxes, while the other includes a wider range. If they learn from each other, do they end up calling more boxes large, or fewer? We study how the cases they discuss affect that change.

## What the model does

Each person has a rule for judging cases. For the box example, the rule gives weights to height and width, adds the weighted values and compares the total with a cutoff. Different weights or cutoffs can give different judgements of the same box.

An interaction works as follows.

1. One person selects a case from the cases they include or the cases they exclude, and tells the other person their judgement.
2. The learner judges the same case using their own rule.
3. If they agree, nothing changes. If they disagree, the learner moves their rule partway towards the other person's rule.

This copying rule assumes the person also explains their criteria. A single box labelled “large” would not reveal their full rule. We also compare two alternatives that learn from the case and its label alone.

We measure **category breadth** as the share of the same population of possible cases that a person includes. This lets us distinguish agreement from broadening. People can become more similar while coming to include more cases or fewer.

The simulations follow two situations. In repeated discussion, the same people keep learning from one another. In a transmission chain, each new person starts with their own understanding, learns once and passes their revised understanding to the next person.

## Try a small simulation

Use Python 3.12 and run these commands from the repository root.

```sh
python3 -m pip install -r requirements.txt
```

This example follows five populations of 50 people for 100 rounds. It compares three chances of selecting a case that the person presenting it includes.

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

With these settings, the output is

```text
5% included examples   21.5% -> 18.6% category breadth
50% included examples   21.5% -> 23.1% category breadth
90% included examples   21.5% -> 26.8% category breadth
```

The first percentage describes how cases are chosen for discussion. The next two show mean category breadth before and after learning. When included cases are selected only 5% of the time, the category narrows. Selecting them 50% or 90% of the time leads to broadening. The example uses generated cases and writes no files.

Three settings control this process.

| Argument | Meaning |
| --- | --- |
| `pos_frac` | The chance of choosing a case the source includes. It is separate from the share of all cases that belong to their category. |
| `eta` | The fraction of the difference between two rules that the learner closes after a disagreement. |
| `lam` | The fraction of the distance a person moves back towards their own starting rule after a round. Set it to zero to remove this return. |

## The ADHD application

We fit the chain model to an experiment in which participants passed written explanations of ADHD from one reader to the next. The observations are their judgements about a fictional person called Vincent, whether they think they themselves have ADHD, and their estimates of ADHD prevalence.

The application asks whether readers' starting views could explain the broadening observed along the chains. The fit is exploratory. Other explanations can reproduce the response trend, so matching it does not establish how participants learned.

## Where to look

| File or folder | What it contains |
| --- | --- |
| [src/network_model.py](src/network_model.py) | The repeated-discussion model used in the example above. |
| [src/repeated_learning.py](src/repeated_learning.py) | The comparison with learning from cases and labels alone. |
| [src/chain_model.py](src/chain_model.py) | The transmission-chain model. |
| [src/fitting_stability.py](src/fitting_stability.py) | Parameter fitting and checks that separate searches give consistent results. |
| [results/](results/) | Saved observations, fitted parameters and simulation outputs. The [results guide](results/README.md) explains the files. |
| [tests/](tests/) | Checks of the learning rules, calculations and fitting procedure. |

The manuscript is maintained separately.

## Reproduce the analyses

`reproduce.sh` collects the analysis commands. Running it without an argument lists the available stages.

```sh
bash reproduce.sh
bash reproduce.sh check
```

The `check` stage runs numerical tests using the saved observations. To rerun the full general-model simulations, use `bash reproduce.sh scenarios`. This runs the larger comparisons, rather than the small example above.

For the ADHD fits, follow [the fitting guide](docs/fitting.md). It explains the model variants, commands and checks in the order they are needed. Fitting is much slower than the example above.

## Data

The participant data are available from the original study's [Zenodo record](https://doi.org/10.5281/zenodo.23073308). To rebuild the observed summaries, put `Study2_Data.csv`, `Study3_Data.csv` and `Study4_Data.csv` in a `data/` folder at the repository root.

The saved summaries in `results/targets.json` are sufficient to refit the models. The raw CSVs are needed only to repeat the participant-data analyses. The fitting guide explains those steps.

## License

[GPL-3.0](LICENSE).
