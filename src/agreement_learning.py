"""Peer exchange when people also learn after agreeing.

Two versions of learning after agreement, run on the same populations as
Fig. 4 (20 populations of 200 people, lambda = 0.02, 300 rounds):

  step        after an agreement the learner moves a fraction eta_agree
              towards the source, as it does by eta after a disagreement,
  confidence  each agreement makes the learner more sure of its own view, so
              its step after a disagreement is eta / (1 + kappa * agreements).

With eta_agree = 0 and kappa = 0 this is the peer model in theory_sims.

Run from the repository root with: bash reproduce.sh agreement
"""
import json

import numpy as np
from scipy.stats import norm

from chain_model import prior_angle
from network_model import build, examples
from theory_sims import BASE, RES, WINDOW, switch_point

QS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
STEPS = [0.0, 0.005, 0.01, 0.02, 0.05]
KAPPAS = [0.01, 0.05]


def run(q, eta_agree=0.0, kappa=0.0, N=200, R=20, T=300, lam=0.02, seed=11):
    p = BASE
    rng = np.random.default_rng(seed)
    M = R * N
    prior_b = p["mu_b"] + p["s_b"] * rng.standard_normal(M)
    prior_phi = prior_angle(rng.standard_normal(M), p["s_phi"])
    b, phi = prior_b.copy(), prior_phi.copy()
    graphs, deg, nb = build("complete", N, R, seed)
    degf = deg.ravel()
    agreed = np.zeros(M)

    start = (1 - norm.cdf(b)).reshape(R, N).mean(1)
    start_cut = b.reshape(R, N).mean(1)
    tail, tail_cut = np.zeros(R), np.zeros(R)
    for t in range(T + 1):
        if t > T - WINDOW:
            tail += (1 - norm.cdf(b)).reshape(R, N).mean(1)
            tail_cut += b.reshape(R, N).mean(1)
        if t == T:
            break
        teacher = nb[np.arange(M), (rng.random(M) * degf).astype(np.int64)]
        bt, pt = b[teacher], phi[teacher]
        x, lab = examples(rng, pt, bt, p["n"], q)
        for j in range(p["n"]):
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            dis = ((x[:, j] * u).sum(-1) > b) != lab[:, j]
            step = np.where(dis, p["eta"] / (1 + kappa * agreed), eta_agree)
            phi = phi + step * (pt - phi)
            b = b + step * (bt - b)
            agreed += ~dis
        phi = phi + lam * (prior_phi - phi)
        b = b + lam * (prior_b - b)
    k = min(WINDOW, T + 1)
    d = tail / k - start
    return dict(change=float(d.mean()), ci=float(1.96 * d.std(ddof=1) / np.sqrt(R)),
                cutoff_change=float((tail_cut / k - start_cut).mean()))


def main():
    settings = [("step", s, dict(eta_agree=s)) for s in STEPS] + \
               [("confidence", k, dict(kappa=k)) for k in KAPPAS]
    out = dict(q=QS, eta=BASE["eta"], populations=20, rounds=300, lam=0.02, seed=11, runs=[])
    for kind, value, kw in settings:
        recs = [run(q, **kw) for q in QS]
        cut = [r["cutoff_change"] for r in recs]
        out["runs"].append(dict(kind=kind, value=value,
                                change=[r["change"] for r in recs], ci=[r["ci"] for r in recs],
                                cutoff_change=cut, switch_cutoff=switch_point(QS, [-c for c in cut])))
        print(kind, value, [round(100 * r["change"], 2) for r in recs], flush=True)
    (RES / "agreement_learning.json").write_text(json.dumps(out, indent=1))
    print("Saved", RES / "agreement_learning.json")


if __name__ == "__main__":
    main()
