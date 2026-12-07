"""Simulations for the theory paper.

Agents have linear boundaries on two features and cases are x ~ N(0, I), so an
agent with cutoff b includes a share 1 - Phi(b) of cases (its breadth).

    python theory_sims.py               results/theory_sims.json
    python theory_sims.py --checks      results/theory_checks.json
    python theory_sims.py --snapshots   results/theory_snapshots.json

Changes in breadth compare the mean over the last 60 rounds with the start.
Intervals are 95% normal intervals across populations.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

from chain_model import PHI_DSM as REF_ANGLE, S_PHI, prior_angle
from network_model import build, examples
import network_model as nm

# REF_ANGLE is pi/4 (equal weights) and S_PHI is 15 degrees.
BASE = dict(mu_b=0.85, s_b=0.31, eta=0.28, n=10, s_phi=S_PHI)
assert abs(REF_ANGLE - np.pi / 4) < 1e-12 and abs(S_PHI - np.deg2rad(15)) < 1e-12
# fixed_views uses network_model.run, which reads FIT
assert all(nm.FIT[k] == BASE[k] for k in BASE)
RES = Path(__file__).resolve().parent.parent / "results"
WINDOW = 60          # rounds averaged at the end of each run


def examples_sel(rng, phi_t, b_t, n, q, select="random", k=3):
    """Cases shown by each source, as in network_model.examples.

    With select='typical' or 'borderline' the source draws k candidates from
    the side it chose and shows the one farthest from or closest to its own
    boundary.
    """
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


def rf_judgement(win, z, w=0.5):
    """Range-frequency judgement of score z against each row of recent scores."""
    lo, hi = win.min(1), win.max(1)
    return w * (z - lo) / (hi - lo) + (1 - w) * (win < z[:, None]).mean(1)


def rf_threshold(win, c, w=0.5):
    """Smallest score z with J(z) >= c, for each row.

    J(z) = w (z - min) / (max - min) + (1 - w) F(z), F(z) the share of recent
    scores below z. J is linear between sorted scores and jumps at each one, so
    solve on each piece and take the first solution that stays inside it.
    """
    S = np.sort(win, 1)
    M, K = S.shape
    lo, hi = S[:, 0], S[:, -1]
    k = np.arange(K + 1)
    z = lo[:, None] + (hi - lo)[:, None] * (c[:, None] - (1 - w) * k / K) / w
    left = np.concatenate([np.full((M, 1), -np.inf), S], 1)       # S_{k-1}
    right = np.concatenate([S, np.full((M, 1), np.inf)], 1)       # S_k
    first = (z <= right).argmax(1)
    rows = np.arange(M)
    return np.maximum(z[rows, first], left[rows, first])


def distinct_pairs(rng, N, R, n):
    """n random pairs of different agents within each of R populations."""
    offs = np.repeat(np.arange(R) * N, n)
    i = rng.integers(0, N, R * n)
    j = (i + rng.integers(1, N, R * n)) % N
    return np.stack([i + offs, j + offs], 1)


def disagreement(b, phi, pairs, cases):
    """Mean share of cases on which the agents in each pair disagree."""
    u = np.stack([np.cos(phi), np.sin(phi)], -1)
    yes = (u @ cases.T) > b[:, None]                       # (agents, cases)
    return float((yes[pairs[:, 0]] != yes[pairs[:, 1]]).mean())


def selection_weights(source_cutoff, q, awareness, rate_only=False):
    """Multipliers on copying for included and excluded cases.

    Interpolate between unit weights and population/sampling probabilities.
    A common factor bounds the step by the original copying rate. The
    rate-only control uses the same mean multiplier for both labels.
    """
    if not 0 < q < 1 or not 0 <= awareness <= 1:
        raise ValueError("Selection correction needs 0 < q < 1 and 0 <= awareness <= 1")
    scale = 1 / (1 - awareness + awareness / min(q, 1 - q))
    if rate_only:
        return scale, scale
    included = norm.sf(source_cutoff)
    return (scale * (1 - awareness + awareness * included / q),
            scale * (1 - awareness + awareness * (1 - included) / (1 - q)))


def simulate(mode="peer", kind="complete", N=200, R=20, T=300, q=0.5, lam=0.02,
             seed=0, record_every=10, track_disagreement=False, select="random",
             K=200, w_rf=0.5, selection_awareness=0.0, rate_only=False,
             population_details=False, **over):
    """Run R populations of N agents for T rounds.

    mode='peer'      each agent learns from a random neighbour,
    mode='teacher'   every source holds the fixed rule (pi/4, mu_b),
    mode='rangefreq' no source; each agent judges cases by Parducci's
                     range-frequency rule against its last K scores.
    """
    if selection_awareness and (mode != "peer" or select != "random"):
        raise ValueError("Selection weights assume peers sample randomly within each label")
    p = dict(BASE, **over)
    rng = np.random.default_rng(seed)
    M = R * N
    prior_b = p["mu_b"] + p["s_b"] * rng.standard_normal(M)
    prior_phi = prior_angle(rng.standard_normal(M), p["s_phi"])
    b, phi = prior_b.copy(), prior_phi.copy()
    ref_b, ref_phi = np.full(M, p["mu_b"]), np.full(M, REF_ANGLE)

    if mode == "peer":
        graphs, deg, nb = build(kind, N, R, seed)
        degf = deg.ravel()
    if track_disagreement:
        cases = rng.standard_normal((2000, 2))
        rand_pairs = distinct_pairs(rng, N, R, 500)
        if mode == "peer":
            edges = np.array([(r * N + i, r * N + j) for r, g in enumerate(graphs)
                              for i, j in g.edges()])
            edge_pairs = edges[rng.choice(len(edges), min(len(edges), R * 500), replace=False)]
    if mode == "rangefreq":
        # Recent scores start as a random sample of cases, and the criterion is
        # the judgement of the agent's starting cutoff against them.
        win = rng.standard_normal((M, K))
        crit = rf_judgement(win, prior_b, w_rf)
        pos = 0

    start_rep = (1 - norm.cdf(b)).reshape(R, N).mean(1)
    start_cut = b.reshape(R, N).mean(1)
    tail, tail_cut = np.zeros(R), np.zeros(R)
    if population_details:
        breadth_at_mean_cutoff = np.zeros(R)
    rec = dict(t=[], breadth=[], dis_random=[], dis_local=[])
    for t in range(T + 1):
        if t % record_every == 0 or t == T:
            rec["t"].append(t)
            rec["breadth"].append(float(np.mean(1 - norm.cdf(b))))
            if track_disagreement:
                rec["dis_random"].append(disagreement(b, phi, rand_pairs, cases))
                if mode == "peer":
                    rec["dis_local"].append(disagreement(b, phi, edge_pairs, cases))
        if t > T - WINDOW:
            tail += (1 - norm.cdf(b)).reshape(R, N).mean(1)
            mean_cutoff = b.reshape(R, N).mean(1)
            tail_cut += mean_cutoff
            if population_details:
                breadth_at_mean_cutoff += norm.sf(mean_cutoff)
        if t == T:
            break
        if mode == "rangefreq":
            x, _ = examples(rng, ref_phi, ref_b, p["n"], q)
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            idx = (pos + np.arange(p["n"])) % K
            win[:, idx] = np.einsum("mnk,mk->mn", x, u)
            pos = (pos + p["n"]) % K
            b = rf_threshold(win, crit, w_rf)
            continue
        if mode == "peer":
            teacher = nb[np.arange(M), (rng.random(M) * degf).astype(np.int64)]
            bt, pt = b[teacher], phi[teacher]
        else:
            bt, pt = ref_b, ref_phi
        x, lab = examples_sel(rng, pt, bt, p["n"], q, select)
        if selection_awareness:
            pos, neg = selection_weights(bt, q, selection_awareness, rate_only)
        for j in range(p["n"]):
            u = np.stack([np.cos(phi), np.sin(phi)], -1)
            dis = ((x[:, j] * u).sum(-1) > b) != lab[:, j]
            step = p["eta"]
            if selection_awareness:
                step = step * np.where(lab[:, j], pos, neg)
            phi = np.where(dis, phi + step * (pt - phi), phi)
            b = np.where(dis, b + step * (bt - b), b)
        phi = phi + lam * (prior_phi - phi)
        b = b + lam * (prior_b - b)
    d = tail / min(WINDOW, T + 1) - start_rep
    rec["start"] = float(start_rep.mean())
    rec["change"] = float(d.mean())
    rec["ci"] = float(1.96 * d.std(ddof=1) / np.sqrt(R))
    rec["change_by_population"] = d.tolist()
    cutoff_change = tail_cut / min(WINDOW, T + 1) - start_cut
    rec["cutoff_change"] = float(cutoff_change.mean())
    if population_details:
        at_mean_change = breadth_at_mean_cutoff / min(WINDOW, T + 1) - norm.sf(start_cut)
        rec["cutoff_change_by_population"] = cutoff_change.tolist()
        rec["breadth_at_mean_cutoff_change_by_population"] = at_mean_change.tolist()
    return rec


def pairwise_switch(mu_b, s_b, n=400_000, seed=0):
    """q at which the two-person drift, averaged over pairs of cutoffs, is zero.

    For cutoffs b1 < b2 the expected change in their mean cutoff per case is
    eta (b2 - b1) G / 4 [(1 - q) / Phi(b2) - q / (1 - Phi(b1))], with
    G = Phi(b2) - Phi(b1). It is linear in q, so averaging over pairs drawn from
    N(mu_b, s_b^2) gives q* = E[A] / (E[A] + E[B]) with A and B the two terms.
    """
    rng = np.random.default_rng(seed)
    x, y = mu_b + s_b * rng.standard_normal((2, n))
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    g = (hi - lo) * (norm.cdf(hi) - norm.cdf(lo))
    A, B = (g / norm.cdf(hi)).mean(), (g / (1 - norm.cdf(lo))).mean()
    return float(A / (A + B))


def switch_point(qs, ch):
    """Interpolated q at which the change in breadth crosses zero."""
    for i in range(len(qs) - 1):
        if ch[i] <= 0 < ch[i + 1]:
            return qs[i] + (qs[i + 1] - qs[i]) * (-ch[i]) / (ch[i + 1] - ch[i])
    return None


def short(rec):
    return {k: rec[k] for k in ("start", "change", "ci")}


def one_round_grid(M=40_000):
    """Change in mean breadth after one round, across starting breadth and q.

    Each of M agents learns from another agent chosen at random. Starting
    cutoffs are spread by s_b around the cutoff that gives the starting breadth.
    """
    pis = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
    qs = list(pis)
    change, cutoff = [], []
    agree = agree_cut = total = 0
    for q in qs:
        row, crow = [], []
        for pi in pis:
            rng = np.random.default_rng(0)
            b = norm.ppf(1 - pi) + BASE["s_b"] * rng.standard_normal(M)
            phi = prior_angle(rng.standard_normal(M), BASE["s_phi"])
            src = (np.arange(M) + rng.integers(1, M, M)) % M
            bt, pt = b[src], phi[src]
            x, lab = examples(rng, pt, bt, BASE["n"], q)
            b2, phi2 = b.copy(), phi.copy()
            for j in range(BASE["n"]):
                u = np.stack([np.cos(phi2), np.sin(phi2)], -1)
                dis = ((x[:, j] * u).sum(-1) > b2) != lab[:, j]
                phi2 = np.where(dis, phi2 + BASE["eta"] * (pt - phi2), phi2)
                b2 = np.where(dis, b2 + BASE["eta"] * (bt - b2), b2)
            d = float(np.mean(norm.cdf(b) - norm.cdf(b2)))      # change in breadth
            dc = float(np.mean(b2 - b))                         # change in cutoff
            row.append(d)
            crow.append(dc)
            if q != pi:
                total += 1
                agree += int(np.sign(d) == np.sign(q - pi))
                agree_cut += int(np.sign(-dc) == np.sign(q - pi))
        change.append(row)
        cutoff.append(crow)
    print("one round sign agreement, breadth", agree, total, "cutoff", agree_cut, flush=True)
    return dict(pi=pis, q=qs, change=change, cutoff_change=cutoff,
                sign_agreement=[agree, total], sign_agreement_cutoff=[agree_cut, total])


def fixed_views():
    """Fixed narrow views (5% breadth) on scale-free networks, q = 0.5, lambda = 0.1.

    Same 40 networks and same starting learners in every condition, breadth
    averaged over rounds 241-300. Comparisons only use people who are learners
    in both runs being compared.
    """
    def per_person(f=0.0, placement="random"):
        r = nm.run("scalefree", N=200, R=40, T=300, lam=0.1, pos_frac=0.5, seed=31,
                   f=f, placement=placement, place_seed=10031, return_state=True)
        return r["prev"]                      # (networks, people), NaN for fixed views

    def ci(v):
        v = 100 * np.asarray(v)
        h = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]

    def mean_over(x, mask):
        return np.where(mask, x, 0).sum(1) / mask.sum(1)

    none = per_person()
    out = dict(f=[0.01, 0.02, 0.05, 0.1, 0.2], none=ci(none.mean(1)), hubs=[], random=[],
               reduction_hubs=[], reduction_random=[])
    runs = {}
    for pl in ("hubs", "random"):
        for f in out["f"]:
            v = per_person(f, pl)
            lay = ~np.isnan(v)
            runs[(pl, f)] = v
            out[pl].append(ci(mean_over(v, lay)))
            out["reduction_" + pl].append(ci(mean_over(none - np.nan_to_num(v), lay)))
            print("fixed", pl, f, round(out[pl][-1][0], 2), round(out["reduction_" + pl][-1][0], 2), flush=True)
    h2, r10 = runs[("hubs", 0.02)], runs[("random", 0.1)]
    both = ~np.isnan(h2) & ~np.isnan(r10)
    out["hubs2_minus_random10"] = ci(mean_over(np.nan_to_num(r10) - np.nan_to_num(h2), both))
    out["note"] = ("Curves average the learners in each run. Reductions compare each run with "
                   "the run without fixed views on the same learners.")
    return out


def main():
    out = dict(settings=dict(BASE, N=200, R=20, T=300, lam=0.02, window=WINDOW,
                             note="breadth is the mean included share of x ~ N(0, I)"))
    qs = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    out["accounts"] = {}
    for mode in ("peer", "teacher", "rangefreq"):
        rows = []
        for q in qs:
            rec = simulate(mode, q=q, seed=11)
            rows.append(dict(q=q, **short(rec)))
            print(mode, q, round(100 * rec["change"], 2), flush=True)
        out["accounts"][mode] = rows
    out["reference_breadth"] = float(1 - norm.cdf(BASE["mu_b"]))
    out["peer_return_0.1"] = []
    for q in qs:
        rec = simulate("peer", q=q, seed=11, lam=0.1)
        out["peer_return_0.1"].append(dict(q=q, **short(rec)))
        print("peer lam 0.1", q, round(100 * rec["change"], 2), flush=True)
    out["one_round"] = one_round_grid()

    out["spread"] = []
    for s_b in [0.0, 0.1, 0.2, 0.31, 0.45]:
        for q in (0.05, 0.5, 0.9):
            rec = simulate("peer", q=q, seed=12, s_b=s_b)
            out["spread"].append(dict(s_b=s_b, q=q, **short(rec)))
            print("spread", s_b, q, round(100 * rec["change"], 2), flush=True)

    out["convergence"] = {}
    for kind in ("complete", "ring", "scalefree"):
        for q in (0.05, 0.5, 0.9):
            rec = simulate("peer", kind=kind, q=q, lam=0.0, T=400, R=10, seed=13,
                           record_every=5, track_disagreement=True)
            rec.pop("change_by_population")
            out["convergence"][f"{kind}|{q}"] = rec
            print("convergence", kind, q, round(rec["breadth"][-1], 4),
                  round(rec["dis_random"][0], 4), round(rec["dis_random"][-1], 4),
                  round(rec["dis_local"][-1], 4), flush=True)

    out["fixed"] = fixed_views()
    (RES / "theory_sims.json").write_text(json.dumps(out, indent=1))
    print("Saved", RES / "theory_sims.json")


def checks():
    out = {"robustness": [], "selection": []}
    qs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 0.9]
    settings = [("baseline", {}),
                ("spread of cutoffs 0.1", dict(s_b=0.1)), ("spread of cutoffs 0.2", dict(s_b=0.2)),
                ("spread of cutoffs 0.45", dict(s_b=0.45)),
                ("no angle spread", dict(s_phi=0.0)), ("angle spread 30 degrees", dict(s_phi=np.deg2rad(30))),
                ("small differences", dict(s_b=0.1, s_phi=0.0)),
                ("eta 0.1", dict(eta=0.1)), ("eta 0.5", dict(eta=0.5)),
                ("narrow start", dict(mu_b=1.28)), ("broad start", dict(mu_b=0.385)),
                ("majority category", dict(mu_b=-0.5))]
    wide = [0.05, 0.2, 0.35, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]
    for name, over in settings:
        grid = wide if name == "majority category" else qs
        recs = [simulate("peer", q=q, R=10, seed=31, **over) for q in grid]
        ch = [r["change"] for r in recs]
        p = dict(BASE, **over)
        row = dict(name=name, over={k: float(v) for k, v in over.items()}, q=grid, change=ch,
                   ci=[r["ci"] for r in recs], start=recs[0]["start"],
                   breadth_at_mean_cutoff=float(1 - norm.cdf(p["mu_b"])),
                   switch=switch_point(grid, ch), predicted_switch=pairwise_switch(p["mu_b"], p["s_b"]),
                   cutoff_change=[r["cutoff_change"] for r in recs],
                   switch_cutoff=switch_point(grid, [-r["cutoff_change"] for r in recs]))
        out["robustness"].append(row)
        print(name, round(row["start"], 3), row["switch"], row["predicted_switch"], flush=True)
    for select in ("random", "typical", "borderline"):
        for q in (0.05, 0.2, 0.5, 0.9):
            rec = simulate("peer", q=q, seed=32, select=select)
            out["selection"].append(dict(select=select, q=q, **short(rec)))
            print(select, q, round(100 * rec["change"], 2), flush=True)
    (RES / "theory_checks.json").write_text(json.dumps(out, indent=1))
    print("Saved", RES / "theory_checks.json")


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


def snapshots():
    out = {"paths": {}, "networks": {}}
    for q in (0.05, 0.5, 0.9):
        s = snapshot("complete", T=150, q=q)
        out["paths"][str(q)] = dict(paths=s["paths"], start=s["start"], final=s["final"])
    for kind in ("complete", "scalefree", "ring"):
        s = snapshot(kind, T=400, q=0.5, keep=2)
        out["networks"][kind] = dict(final=s["final"], start=s["start"], edges=s["edges"])
    (RES / "theory_snapshots.json").write_text(json.dumps(out))
    print("Saved", RES / "theory_snapshots.json")


if __name__ == "__main__":
    if "--snapshots" in sys.argv:
        snapshots()
    elif "--checks" in sys.argv:
        checks()
    else:
        main()
