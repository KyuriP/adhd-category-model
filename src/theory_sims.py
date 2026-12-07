"""Simulations for the theory paper.

Five analyses, all with linear two-feature boundaries and x ~ N(0, I).

1. Accounts. Change in mean category breadth against q under three ways of
   learning. Peer exchange uses partial copying from a random neighbour, as in
   network_model.py. A common teacher supplies every example from one fixed
   reference boundary. Prevalence tracking has no teacher. Each agent sees cases
   drawn with probability q from inside the reference category and moves its
   cutoff to keep its own rate of positive judgements at the rate it would have
   under random sampling of cases. This is a simple stand-in for
   range-frequency accounts of prevalence-induced concept change. The rangefreq
   mode replaces it with Parducci's range-frequency judgement, the account
   Levari (2022) used for prevalence-induced concept change. Each agent judges
   a case by w*R + (1-w)*F relative to the last K cases it has seen, and keeps
   the criterion it had under random sampling.
2. Disagreement. Change in breadth under peer exchange as the spread of
   initial cutoffs (s_b) varies.
3. Convergence. Mean breadth and disagreement over time on complete, ring and
   scale-free networks. Disagreement is the probability that two agents judge
   a random case differently, for random pairs and for neighbouring pairs.

4. Robustness. The value of q at which peer exchange switches from narrowing
   to broadening, across the spread of cutoffs, the spread of angles, eta and
   the starting breadth.
5. Selection within a set. Sources show random, typical or borderline cases
   from the set they chose.

Writes ../results/theory_sims.json and ../results/theory_checks.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from chain_model import PHI_DSM, S_PHI, prior_angle
from network_model import build, examples

BASE = dict(mu_b=0.85, s_b=0.31, eta=0.28, n=10, s_phi=S_PHI, kappa=0.05)
OUT = Path(__file__).resolve().parent.parent / "results" / "theory_sims.json"


def examples_sel(rng, phi_t, b_t, n, q, select="random", k=3):
    """Like network_model.examples, but the source can prefer typical cases
    (far from its boundary) or borderline cases (close to it). Each case is the
    most or least extreme of k draws from the chosen side."""
    if select == "random":
        return examples(rng, phi_t, b_t, n, q)
    C = phi_t.shape[0]
    u = np.stack([np.cos(phi_t), np.sin(phi_t)], -1)
    w = np.stack([-np.sin(phi_t), np.cos(phi_t)], -1)
    pb = norm.cdf(b_t)[:, None, None]
    lab = rng.random((C, n)) < q
    U = rng.random((C, n, k))
    t = np.clip(np.where(lab[..., None], norm.ppf(pb + U * (1 - pb)), norm.ppf(U * pb)), -8, 8)
    d = np.abs(t - b_t[:, None, None])
    pick = d.argmax(-1) if select == "typical" else d.argmin(-1)
    t = np.take_along_axis(t, pick[..., None], -1)[..., 0]
    s = rng.standard_normal((C, n))
    return t[..., None] * u[:, None, :] + s[..., None] * w[:, None, :], lab


def rf_threshold(win, c, w=0.5, iters=40):
    """Score z at which w*R(z) + (1-w)*F(z) equals c, for each row of win."""
    lo_w, hi_w = win.min(1), win.max(1)
    a, b = np.full(len(c), -6.0), np.full(len(c), 6.0)
    for _ in range(iters):
        m = (a + b) / 2
        J = w * (m - lo_w) / (hi_w - lo_w) + (1 - w) * (win < m[:, None]).mean(1)
        a, b = np.where(J < c, m, a), np.where(J < c, b, m)
    return (a + b) / 2


def disagreement(b, phi, pairs, cases):
    """Mean share of cases on which the agents in each pair disagree."""
    u = np.stack([np.cos(phi), np.sin(phi)], -1)
    yes = (u @ cases.T) > b[:, None]                       # (agents, cases)
    return float((yes[pairs[:, 0]] != yes[pairs[:, 1]]).mean())


def simulate(mode="peer", kind="complete", N=200, R=20, T=300, q=0.5, lam=0.02,
             seed=0, record_every=10, track_disagreement=False, select="random",
             K=200, w_rf=0.5, **over):
    p = dict(BASE, **over)
    rng = np.random.default_rng(seed)
    M = R * N
    prior_b = p["mu_b"] + p["s_b"] * rng.standard_normal(M)
    prior_phi = prior_angle(rng.standard_normal(M), p["s_phi"])
    b, phi = prior_b.copy(), prior_phi.copy()
    ref_b, ref_phi = np.full(M, p["mu_b"]), np.full(M, PHI_DSM)

    if mode == "peer":
        graphs, deg, nb = build(kind, N, R, seed)
        degf = deg.ravel()
    if track_disagreement:
        cases = rng.standard_normal((2000, 2))
        offs = np.repeat(np.arange(R) * N, 500)
        rand_pairs = np.stack([rng.integers(0, N, R * 500) + offs,
                               rng.integers(0, N, R * 500) + offs], 1)
        if mode == "peer":
            edges = np.array([(r * N + i, r * N + j) for r, g in enumerate(graphs)
                              for i, j in g.edges()])
            edge_pairs = edges[rng.choice(len(edges), min(len(edges), R * 500), replace=False)]

    # Prevalence tracking keeps each agent's positive rate at the rate it would
    # have if cases were drawn at random from the whole population.
    target = 1 - norm.cdf(prior_b)
    if mode == "rangefreq":
        # Context of recent scores, starting from random sampling of cases.
        win = rng.standard_normal((M, K))
        lo_w, hi_w = win.min(1), win.max(1)
        crit = w_rf * (prior_b - lo_w) / (hi_w - lo_w) + (1 - w_rf) * (win < prior_b[:, None]).mean(1)
        pos = 0

    rec = dict(t=[], breadth=[], dis_random=[], dis_local=[])
    for t in range(T + 1):
        if t % record_every == 0 or t == T:
            rec["t"].append(t)
            rec["breadth"].append(float(np.mean(1 - norm.cdf(b))))
            if track_disagreement:
                rec["dis_random"].append(disagreement(b, phi, rand_pairs, cases))
                if mode == "peer":
                    rec["dis_local"].append(disagreement(b, phi, edge_pairs, cases))
        if t == T:
            break
        if mode == "rangefreq":
            x, _ = examples(rng, ref_phi, ref_b, p["n"], q)
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            sc = np.einsum("mnk,mk->mn", x, u)
            idx = (pos + np.arange(p["n"])) % K
            win[:, idx] = sc
            pos = (pos + p["n"]) % K
            b = rf_threshold(win, crit, w_rf)
            continue
        if mode == "prevalence":
            x, _ = examples(rng, ref_phi, ref_b, p["n"], q)
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            yes = (np.einsum("mnk,mk->mn", x, u) > b[:, None]).mean(1)
            b = b + p["kappa"] * (yes - target)
        else:
            if mode == "peer":
                teacher = nb[np.arange(M), (rng.random(M) * degf).astype(np.int64)]
                bt, pt = b[teacher], phi[teacher]
            else:                                           # common teacher
                bt, pt = ref_b, ref_phi
            x, lab = examples_sel(rng, pt, bt, p["n"], q, select)
            for j in range(p["n"]):
                u = np.stack([np.cos(phi), np.sin(phi)], -1)
                dis = ((x[:, j] * u).sum(-1) > b) != lab[:, j]
                phi = np.where(dis, phi + p["eta"] * (pt - phi), phi)
                b = np.where(dis, b + p["eta"] * (bt - b), b)
            phi = phi + lam * (prior_phi - phi)
        b = b + lam * (prior_b - b)
    rec["final_by_replicate"] = (1 - norm.cdf(b)).reshape(R, N).mean(1).tolist()
    return rec


def snapshot(kind="complete", N=200, T=400, q=0.5, lam=0.0, seed=21, keep=60, every=1):
    """One population, recording individual breadth over time and the final state.

    The same seed gives the same starting agents for every q, so populations
    that differ only in the selection of cases can be compared directly.
    """
    p = dict(BASE)
    rng = np.random.default_rng(seed)
    prior_b = p["mu_b"] + p["s_b"] * rng.standard_normal(N)
    prior_phi = prior_angle(rng.standard_normal(N), p["s_phi"])
    graphs, deg, nb = build(kind, N, 1, seed)
    degf = deg.ravel()
    b, phi = prior_b.copy(), prior_phi.copy()
    show = np.linspace(0, N - 1, keep).astype(int)
    paths = []
    sim = np.random.default_rng(seed + 1)
    for t in range(T + 1):
        if t % every == 0:
            paths.append((1 - norm.cdf(b[show])).tolist())
        if t == T:
            break
        teacher = nb[np.arange(N), (sim.random(N) * degf).astype(np.int64)]
        bt, pt = b[teacher], phi[teacher]
        x, lab = examples(sim, pt, bt, p["n"], q)
        for j in range(p["n"]):
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            dis = ((x[:, j] * u).sum(-1) > b) != lab[:, j]
            phi = np.where(dis, phi + p["eta"] * (pt - phi), phi)
            b = np.where(dis, b + p["eta"] * (bt - b), b)
        phi = phi + lam * (prior_phi - phi)
        b = b + lam * (prior_b - b)
    return dict(kind=kind, q=q, paths=paths, every=every,
                start=(1 - norm.cdf(prior_b)).tolist(), final=(1 - norm.cdf(b)).tolist(),
                edges=[[int(i), int(j)] for i, j in graphs[0].edges()])


def switch_point(qs, ch):
    """Interpolated q at which the change in breadth crosses zero."""
    for i in range(len(qs) - 1):
        if ch[i] <= 0 < ch[i + 1]:
            return qs[i] + (qs[i + 1] - qs[i]) * (-ch[i]) / (ch[i + 1] - ch[i])
    return None


def checks():
    out = {"robustness": [], "selection": [], "rangefreq": []}
    qs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 0.9]
    settings = [("baseline", {}),
                ("spread of cutoffs 0.1", dict(s_b=0.1)), ("spread of cutoffs 0.2", dict(s_b=0.2)),
                ("spread of cutoffs 0.45", dict(s_b=0.45)),
                ("no angle spread", dict(s_phi=0.0)), ("angle spread 30 degrees", dict(s_phi=np.deg2rad(30))),
                ("small differences", dict(s_b=0.1, s_phi=0.0)),
                ("eta 0.1", dict(eta=0.1)), ("eta 0.5", dict(eta=0.5)),
                ("narrow start", dict(mu_b=1.28)), ("broad start", dict(mu_b=0.385))]
    for name, over in settings:
        ch, start = [], None
        for q in qs:
            rec = simulate("peer", q=q, R=10, seed=31, **over)
            ch.append(change(rec)); start = rec["breadth"][0]
        mu = over.get("mu_b", BASE["mu_b"])
        row = dict(name=name, over={k: float(v) for k, v in over.items()}, q=qs, change=ch,
                   start=start, breadth_at_mean_cutoff=float(1 - norm.cdf(mu)),
                   switch=switch_point(qs, ch))
        out["robustness"].append(row)
        print(name, round(start, 3), round(row["breadth_at_mean_cutoff"], 3), row["switch"], flush=True)
    for select in ("random", "typical", "borderline"):
        for q in (0.05, 0.2, 0.5, 0.9):
            rec = simulate("peer", q=q, seed=32, select=select)
            out["selection"].append(dict(select=select, q=q, change=change(rec), ci=ci(rec)))
            print(select, q, round(100 * out["selection"][-1]["change"], 2), flush=True)
    for q in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        rec = simulate("rangefreq", q=q, seed=11)
        out["rangefreq"].append(dict(q=q, start=rec["breadth"][0], change=change(rec), ci=ci(rec)))
        print("rangefreq", q, round(100 * out["rangefreq"][-1]["change"], 2), flush=True)
    path = OUT.with_name("theory_checks.json")
    path.write_text(json.dumps(out, indent=1))
    print("Saved", path)


def snapshots():
    out = {"paths": {}, "networks": {}}
    for q in (0.05, 0.5, 0.9):
        s = snapshot("complete", T=150, q=q)
        out["paths"][str(q)] = dict(paths=s["paths"], start=s["start"], final=s["final"])
    for kind in ("complete", "scalefree", "ring"):
        s = snapshot(kind, T=400, q=0.5, keep=2)
        out["networks"][kind] = dict(final=s["final"], start=s["start"], edges=s["edges"])
    path = OUT.with_name("theory_snapshots.json")
    path.write_text(json.dumps(out))
    print("Saved", path)


def change(rec, last=6):
    """Change in mean breadth, averaging the last recorded points (last 60 rounds)."""
    return float(np.mean(rec["breadth"][-last:]) - rec["breadth"][0])


def ci(rec):
    v = np.array(rec["final_by_replicate"]) - rec["breadth"][0]
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def main():
    out = dict(settings=dict(BASE, N=200, R=20, T=300, lam=0.02,
                             note="breadth is the mean included share of x ~ N(0, I)"))
    qs = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    out["accounts"] = {}
    for mode in ("peer", "teacher", "prevalence"):
        rows = []
        for q in qs:
            rec = simulate(mode, q=q, seed=11)
            rows.append(dict(q=q, start=rec["breadth"][0], change=change(rec), ci=ci(rec)))
            print(mode, q, round(rows[-1]["change"], 4), flush=True)
        out["accounts"][mode] = rows
    out["reference_breadth"] = float(1 - norm.cdf(BASE["mu_b"]))

    out["spread"] = []
    for s_b in [0.0, 0.1, 0.2, 0.31, 0.45]:
        for q in (0.05, 0.5, 0.9):
            rec = simulate("peer", q=q, seed=12, s_b=s_b)
            out["spread"].append(dict(s_b=s_b, q=q, start=rec["breadth"][0],
                                      change=change(rec), ci=ci(rec)))
            print("spread", s_b, q, round(out["spread"][-1]["change"], 4), flush=True)

    out["convergence"] = {}
    for kind in ("complete", "ring", "scalefree"):
        for q in (0.05, 0.5, 0.9):
            rec = simulate("peer", kind=kind, q=q, lam=0.0, T=400, R=10, seed=13,
                           record_every=5, track_disagreement=True)
            rec.pop("final_by_replicate")
            out["convergence"][f"{kind}|{q}"] = rec
            print("convergence", kind, q, round(rec["breadth"][-1], 4),
                  round(rec["dis_random"][0], 4), round(rec["dis_random"][-1], 4),
                  round(rec["dis_local"][-1], 4), flush=True)

    OUT.write_text(json.dumps(out, indent=1))
    print("Saved", OUT)


if __name__ == "__main__":
    import sys
    if "--snapshots" in sys.argv:
        snapshots()
    elif "--checks" in sys.argv:
        checks()
    else:
        main()
