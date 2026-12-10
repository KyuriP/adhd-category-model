"""Q2: chains that stop when they reach someone who does not care.

Each reader is a 'carer' with probability q and passes a text on only if they
care, so a chain of seed s has length L with P(L >= g) = q**(g-1), capped at
G_MAX. Carers and non-carers share the same fitted learning parameters here
(no variable in the data identifies them), so q only changes chain lengths.
A reader's view depends only on earlier readers, so we simulate full chains
once and truncate them at L.
"""
import json, sys
import numpy as np
from scipy.stats import norm
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.')
from chain_model import simulate

G_MAX = 100; POOL = 40000; Z = norm.ppf(.975)
p = list(json.load(open('fit_s3adj_balanced_lag.json'))['params'].values())
o = simulate(p, 'balanced', chains=POOL, generations=G_MAX, seed=21)
o['breadth'] = 1 - norm.cdf(o['b'])
gidx = np.arange(G_MAX)[None, :]

def summary(L):
    """People-weighted outcomes and chain-level power for lengths L (one per pool chain)."""
    alive = gidx < L[:, None]
    n = alive.sum()
    out = {'people': int(n), 'chains': int(len(L)), 'mean_len': float(L.mean()),
           'share_gen3plus': float((alive[:, 2:]).sum() / n)}
    for k in ('V', 'S', 'P', 'breadth'):
        out[k] = float((o[k] * alive).sum() / n)
    return out

def chain_diff(k, L):
    alive = (gidx < L[:, None])
    later = (o[k] * alive)[:, 1:].sum(1) / np.maximum(alive[:, 1:].sum(1), 1)
    keep = L >= 2
    return later[keep] - o[k][keep, 0], keep.mean()

def power_for_budget(k, L_fn, N):
    """Power of 'later readers vs first reader' for a budget of N readers."""
    rng = np.random.default_rng(5); L = L_fn(rng)
    d, frac2 = chain_diff(k, L)
    seeds = N / L.mean()                    # expected seeds to reach N readers
    C = seeds * frac2                       # chains with at least two readers
    if C < 2: return 0.0
    zz = abs(d.mean()) / (d.std(ddof=1) / np.sqrt(C))
    return float(norm.cdf(zz - Z) + norm.cdf(-zz - Z))

def geom(q):
    def f(rng):
        if q >= 1: return np.full(POOL, G_MAX)
        return np.minimum(rng.geometric(1 - q, POOL), G_MAX)
    return f
fixed = lambda L: (lambda rng: np.full(POOL, L))

res = {'carer_share': {}, 'designs': {}}
base = summary(np.ones(POOL, int))
res['first_reader_only'] = base
for q in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
    s = summary(geom(q)(np.random.default_rng(1)))
    s['power_V_N1000'] = power_for_budget('V', geom(q), 1000)
    s['power_P_N1000'] = power_for_budget('P', geom(q), 1000)
    res['carer_share'][str(q)] = s
for label, fn in [('143x7', fixed(7)), ('10x100', fixed(100)), ('333x3', fixed(3)),
                  ('mixed q=0.86 (mean len 7)', geom(6/7)), ('mixed q=0.99 (mean len ~63)', geom(0.99))]:
    s = summary(fn(np.random.default_rng(1)))
    s['power_V_N1000'] = power_for_budget('V', fn, 1000)
    s['power_P_N1000'] = power_for_budget('P', fn, 1000)
    # Between-chain spread of chain-average breadth: how much a few long chains vary.
    L = fn(np.random.default_rng(1)); alive = gidx < L[:, None]
    cm = (o['breadth'] * alive).sum(1) / alive.sum(1)
    s['sd_chain_mean_breadth'] = float(cm.std())
    res['designs'][label] = s
json.dump(res, open('q2_results.json', 'w'), indent=1)
print('first reader only', {k: round(v, 3) for k, v in base.items() if isinstance(v, float)})
for q, s in res['carer_share'].items():
    print('q', q, {k: round(v, 3) for k, v in s.items()})
for l, s in res['designs'].items():
    print(l, {k: round(v, 3) for k, v in s.items()})
