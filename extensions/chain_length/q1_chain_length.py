"""Q1: how chain length changes the drift and the power to detect it.

Uses the fitted chain model (src/chain_model.py) with saved parameters.
Chains are independent, so one large pool of simulated chains gives the
per-chain distribution of any statistic; power for C chains then follows
from the normal approximation to a one-sample test of the chain-level
difference (two-sided, alpha = .05). A Monte Carlo check confirms it.
"""
import json, sys
import numpy as np
from scipy.stats import norm
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.')
from chain_model import simulate

FITS = {'study3adj': ('fit_s3adj_balanced_lag.json', 'balanced'),
        'study2': ('fit_s2_balanced_lag.json', 'balanced')}
G = 60; POOL = 40000; Z = norm.ppf(0.975)

def power(d, C):
    m, s = d.mean(), d.std(ddof=1)
    z = abs(m) / (s / np.sqrt(C))
    return float(norm.cdf(z - Z) + norm.cdf(-z - Z))

res = {}
for name, (f, var) in FITS.items():
    p = list(json.load(open(f))['params'].values())
    o = simulate(p, var, chains=POOL, generations=G, seed=11)
    breadth = 1 - norm.cdf(o['b'])
    r = {'breadth_mean': breadth.mean(0).tolist()}
    for k in 'VSP':
        y = o[k]; m = y.mean(0)
        r[k + '_mean'] = m.tolist()
        plateau = m[30:].mean(); total = plateau - m[0]
        r[k + '_plateau'] = float(plateau)
        r[k + '_gen_to_90pct'] = int(np.argmax((m - m[0]) >= 0.9 * total)) + 1
        # Power: generation 1 vs generation g, paired within chain.
        r[k + '_power_vs_gen'] = {str(C): [power(y[:, g] - y[:, 0], C) if g else 0.0
                                            for g in range(G)] for C in (50, 100, 220, 500)}
        # Smallest generation reaching 80% power, by number of chains.
        r[k + '_first_gen_80'] = {}
        for C in (25, 50, 100, 220, 500):
            pw = [power(y[:, g] - y[:, 0], C) for g in range(1, G)]
            hit = [g + 2 for g, v in enumerate(pw) if v >= .8]
            r[k + '_first_gen_80'][str(C)] = hit[0] if hit else None
        # Fixed participant budgets: C = N // L chains of length L.
        r[k + '_budget'] = {}
        for N in (700, 1000, 1540):
            rows = []
            for L in range(2, G + 1):
                C = N // L
                if C < 3: break
                d_last = y[:, L - 1] - y[:, 0]
                d_late = y[:, 1:L].mean(1) - y[:, 0]
                rows.append({'L': L, 'C': C, 'power_last': power(d_last, C),
                             'power_mean_later': power(d_late, C)})
            r[k + '_budget'][str(N)] = rows
    # Monte Carlo check of one cell: V, C = 220, gen 7.
    rng = np.random.default_rng(3); hits = 0; R = 2000
    for _ in range(R):
        idx = rng.choice(POOL, 220, replace=False)
        d = o['V'][idx, 6] - o['V'][idx, 0]
        hits += abs(d.mean()) / (d.std(ddof=1) / np.sqrt(220)) > Z
    r['mc_check_V_C220_gen7'] = {'monte_carlo': hits / R, 'normal_approx': r['V_power_vs_gen']['220'][6]}
    res[name] = r
json.dump(res, open('q1_results.json', 'w'))
for name, r in res.items():
    print(name, 'MC check', r['mc_check_V_C220_gen7'])
    for k in 'VSP':
        print(f" {k}: g1={r[k+'_mean'][0]:.3f} plateau={r[k+'_plateau']:.3f} 90% by gen {r[k+'_gen_to_90pct']}; first gen with 80% power:", r[k+'_first_gen_80'])
        for N in ('700', '1540'):
            b = r[k+'_budget'][N]
            bl = max(b, key=lambda x: x['power_last']); bm = max(b, key=lambda x: x['power_mean_later'])
            print(f"   N={N}: best last-vs-first L={bl['L']} (C={bl['C']}, pow={bl['power_last']:.2f}); best later-mean L={bm['L']} (pow={bm['power_mean_later']:.2f}); L=7 pow={b[5]['power_last']:.2f}/{b[5]['power_mean_later']:.2f}; L=100-ish:", b[-1])
