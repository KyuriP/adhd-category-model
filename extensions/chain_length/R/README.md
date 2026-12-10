# R version of the chain-length / mixed-population / subgroup simulations

Run every script from this `R/` folder. Packages: jsonlite, sandwich, lmtest, ggplot2, patchwork.

| Script | What it does | Run time |
|---|---|---|
| `chain_model.R` | The boundary-learning chain model (sourced by the others) and the power formula | - |
| `q1_chain_length.R <results-dir> <out-dir>` | Q1: 60-generation chains, power by generation and fixed budget | ~30 s |
| `q2_mixed_population.R <results-dir> <out-dir>` | Q2: carers/non-carers, random chain lengths, fixed designs | ~15 s |
| `q3a_divergence.R <Tanay-Data-dir> <out-dir> [embeddings.csv]` | Q3a: 1 - cosine(text read, text written) by subgroup, chain-clustered SEs | ~2 s (+ reading the 700 MB .rds) |
| `q3b_subgroups.R <results-dir> <out-dir>` | Q3b: subgroup eta / mu_b / c_s calibration, pure vs mixed chains (needs q3a output in out-dir) | ~7 min |
| `figures.R <out-dir> <results-dir> [<fig-dir>]` | The three figures (PDF + PNG; Alegreya font) | ~10 s |

Example, from `extensions/chain_length/R/`:

```
Rscript q1_chain_length.R ../../../results out
Rscript q2_mixed_population.R ../../../results out
Rscript q3a_divergence.R "../../../Tanay Data" out
Rscript q3b_subgroups.R ../../../results out
Rscript figures.R out ../../../results figures
```

`out/` and `figures/` hold the outputs of the run used in the write-up. The numbers agree with the earlier Python version up to simulation noise (Q3a exactly).
