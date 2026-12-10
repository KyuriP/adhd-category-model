# Chain-length and mixed-population extensions

Exploratory simulations with the fitted chain model in `src/chain_model.py` (main fit: `results/fit_s3adj_balanced_lag.json`; Study 2 fit `fit_s2_balanced_lag.json` as a comparison). These are model predictions, not new data.

Run from a folder containing `chain_model.py`, `network_model.py` and the fit/target JSONs:
`python3 q1_chain_length.py <path-to-src>`, `python3 q2_mixed_population.py <path-to-src>`, `python3 figures.py`.

## Q1. Longer chains
- In the fitted model the drift is a one-off move from the DSM reference (5%) toward readers' own lay views. It reaches 90% of its long-run level by generation 3 and plateaus. "Vincent has ADHD" goes 27% -> 43%, category breadth 16% -> 21.5% (Study 3 fit). Study 2: 30% -> 36%.
- Longer chains therefore add no further effect in this model. Each new reader brings a fresh prior, which pins the chain at a balance point.
- Power (gen 1 vs gen g, paired within chain, alpha .05): with 220 chains, Vincent and prevalence reach 80% power by generation 3. Self-diagnosis never reaches 80% (Study 3: 44% power even with 1,540 readers).
- With a fixed number of readers, the best chain length is about 3. Power falls quickly beyond about 10 because the number of first readers (chains) is what limits the test.
- Caveat: the observed Study 3 means still rise at generations 6–7 (prevalence especially), above the model's plateau. The real chains may keep drifting in a way this model can't produce. A variant with a trending shared lay boundary (`register_trend`) would extrapolate very differently.

## Q2. Chains that stop at non-carers
- Each reader passes the text on with probability q (carer share), so chain lengths are geometric. Carers and non-carers have the same learning parameters, because no variable in the data identifies them yet.
- The population-average outcome rises with q, mostly through the share of readers at generation 3 or later (about q²): breadth 16% (q=0) -> 18% (q=.5) -> 21% (q=.9).
- For 1,000 readers: 143 chains of 7 give 94% power to detect drift on Vincent, while 10 chains of 100 give 19%. Both reach similar average outcomes, but 10 long chains are almost all plateau readers, with too few chains to compare against generation 1. Mixed lengths with a mean of 7 give 82%.

## Q3. Subgroups (age, past mental-health diagnosis), calibrated with text divergence
Data: `Tanay Data/data/Study2_Data.csv`, `Study3_Data.csv`, and Tanay's bge-small-en-v1.5 text embeddings (`Tanay Data/Mega-Analysis/participant_embeddings.rds`). These were extracted to `bge_text_embeddings.npy` with `tools/read_rds_embeddings.py`, because R isn't available here.
Run: `python3 q3a_divergence.py <src> <data>`, then `python3 q3b_subgroups.py <src>`, then `python3 figures_q3.py`. Here `<data>` holds the Study CSVs, the four `meta_analysis_*` CSVs and the `.npy` file.

- **Divergence** is 1 − cosine(text read, text written). What a reader wrote is the next reader's stimulus, so this covers positions 1–6. At position 1, everyone rewrites the DSM text and diverges by about 0.28. From position 2 on, it is about 0.17.
- **Subgroups diverge the same amount.** Studies 2+3, OLS with chain-clustered SEs, controlling for position and condition: 18–34 vs 35–49 gives +0.004 (p = .25), 50+ gives +0.001 (p = .77), and past diagnosis gives −0.005 (p = .25). At position 1 alone, all differences are under 0.007 and none is significant. TF-IDF cosine agrees.
- **Calibration** (Study 3). Divergence sets each subgroup's learning rate, which comes out at 0.26–0.32 against 0.28 by default, so almost no difference. Each subgroup's starting view (prior cutoff `mu_b`) and self-diagnosis shift (`c_s`) are fitted to its own by-generation means, with subgroup readers placed in the default chains. The subgroups really differ in their starting views:
  - Implied starting breadth: 23% for 18–34, 20% for 35–49, 17% for 50+.
  - Self-diagnosis shift: −0.10 for 18–34, −1.10 for 50+.
  - Past diagnosis (n = 136): narrower view (17%) but higher self-diagnosis (`c_s` +0.07 against −0.29).
- **Pure vs mixed chains** (plateau, generations 20–30):
  - Breadth: 24% all-young, 21% all-35–49, 18% all-50+. The mixed chains (observed shares) give 21.7%, the same as the default fit.
  - Self-diagnosis: 23% all-young against 3% all-50+.
  - Mixed chains sit near the middle-aged group and settle at a weighted average. Chains don't amplify differences between subgroups.
- Caveats:
  - Cosine shows *how much* a text changes, not *in which direction*. Equal divergence doesn't mean equal content.
  - The past-diagnosis item is about a *former* condition. People currently diagnosed were screened out.
  - The link from divergence to learning rate is an assumption. Here it hardly matters, because the divergences are equal.
