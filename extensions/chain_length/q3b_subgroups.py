"""Q3b: subgroup learners calibrated with text divergence, then pure vs mixed chains.

Calibration (Study 3, balanced fit fit_s3adj_balanced_lag as the default):
  * Learning rate eta: from semantic divergence (1 - cosine between the text a
    reader received and the text they wrote, bge embeddings). We assume a
    subgroup whose divergence is k times the average keeps k times as much of
    its own view, i.e. (1 - retention_sub) = k * (1 - retention_default), where
    retention is the model share of the prior-to-teacher gap a reader closes.
    eta_sub is solved by bisection.
  * Starting view: mu_b (prior cutoff, sets breadth) and c_s (self-diagnosis
    shift) are fitted per subgroup to that subgroup's observed by-generation
    means of Vincent>=4, self>=4 and logit prevalence. Subgroup readers are
    simulated as 'shadow' learners who read the same default chains as everyone
    else, which is how they took part in the experiment.
Other parameters (s_b, sig_p, v, sig_r) stay at the default fit.
Then: pure chains (everyone from one subgroup) vs mixed chains (positions drawn
from the observed subgroup shares) vs the default fit.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'src')
from chain_model import prior_angle, _examples, PHI_DSM
P = json.load(open('fit_s3adj_balanced_lag.json'))['params']
B_REF = norm.ppf(0.95)

def learn(rng, phi_t, b_t, mu_b, eta, n=10):
    C = len(phi_t)
    phi0 = prior_angle(rng.standard_normal(C)); b0 = mu_b + P['s_b'] * rng.standard_normal(C)
    phi, b = phi0.copy(), b0.copy()
    x, lab = _examples(rng, phi_t, b_t, n, False)
    for j in range(n):
        u = np.stack([np.cos(phi), np.sin(phi)], -1)
        dis = ((x[:, j] * u).sum(-1) > b) != lab[:, j]
        phi = np.where(dis, phi + eta * (phi_t - phi), phi); b = np.where(dis, b + eta * (b_t - b), b)
    return phi, b, b0

def respond(rng, phi, b, c_s):
    C = len(b); u = np.stack([np.cos(phi), np.sin(phi)], -1)
    prev = np.clip(1 - norm.cdf(b), 1e-4, 1 - 1e-4)
    Pv = np.log(prev / (1 - prev)) + P['sig_p'] * rng.standard_normal(C)
    V = (u @ np.array([P['v'], P['v']]) - b + P['sig_r'] * rng.standard_normal(C)) > 0
    S = ((u * rng.standard_normal((C, 2))).sum(-1) - b + c_s + P['sig_r'] * rng.standard_normal(C)) > 0
    return V, S, Pv, prev

def chains(groups, params, G=7, C=20000, seed=1, shadow=None):
    """groups: (C,G) int array of subgroup per position; params: list of (mu_b, eta, c_s).
    shadow: optional (mu_b, eta, c_s) for non-transmitting readers of the same chains."""
    rng = np.random.default_rng(seed)
    out = {k: np.zeros((C, G)) for k in ('V', 'S', 'P', 'breadth')}
    sh = {k: np.zeros((C, G)) for k in ('V', 'S', 'P')}
    phi_t = np.full(C, PHI_DSM); b_t = np.full(C, B_REF)
    mu = np.array([p[0] for p in params]); et = np.array([p[1] for p in params]); cs = np.array([p[2] for p in params])
    for g in range(G):
        k = groups[:, g]
        if shadow is not None:
            ph2, b2, _ = learn(rng, phi_t, b_t, shadow[0], shadow[1])
            sh['V'][:, g], sh['S'][:, g], sh['P'][:, g], _ = respond(rng, ph2, b2, shadow[2])
        phi, b, _ = learn(rng, phi_t, b_t, mu[k], et[k])
        out['V'][:, g], out['S'][:, g], out['P'][:, g], out['breadth'][:, g] = respond(rng, phi, b, cs[k])
        phi_t, b_t = phi, b
    return out, sh

def retention(eta, mu_b, seed=3, C=40000):
    """Mean share of the prior-to-teacher cutoff gap closed, for a generation-2 reader."""
    rng = np.random.default_rng(seed)
    o, _ = chains(np.zeros((C, 1), int), [(P['mu_b'], P['eta'], P['c_s'])], G=1, C=C, seed=seed)
    phi_t = np.full(C, PHI_DSM); b_t = np.full(C, B_REF)
    _, b, b0 = learn(rng, phi_t, b_t, mu_b, eta)
    gap = b_t - b0
    return float(np.mean((b - b0) / np.where(np.abs(gap) < 1e-9, 1e-9, gap)))

def eta_for_ratio(k, mu_b):
    r0 = retention(P['eta'], mu_b); target = 1 - k * (1 - r0)
    lo, hi = 1e-4, 0.999
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if retention(mid, mu_b) < target else (lo, mid)
    return (lo + hi) / 2, r0, target

def logit(p): p = np.clip(p, .5, 99.5) / 100; return np.log(p / (1 - p))

if __name__ == '__main__':
    x = pd.read_csv('q3_divergence_by_reader.csv')
    x = x[x.study == 3].copy()
    x['S4'] = x.S.isin(['Strongly agree', 'Somewhat agree']).astype(float)
    x['V4'] = x.V.isin(['Strongly agree', 'Somewhat agree']).astype(float)
    x['Pl'] = logit(x.P)
    defs = {'age 18-34': x.age_group == '18-34', 'age 35-49': x.age_group == '35-49', 'age 50+': x.age_group == '50+',
            'past dx: yes': x.past_dx == 1, 'past dx: no': x.past_dx == 0}
    k_all = x['div'].mean()
    res = {'default': {'mu_b': P['mu_b'], 'eta': P['eta'], 'c_s': P['c_s']}, 'groups': {}}
    for name, m in defs.items():
        sub = x[m]; k = sub['div'].mean() / k_all
        eta_s, r0, tgt = eta_for_ratio(k, P['mu_b'])
        obs = sub.groupby('gen')[['V4', 'S4', 'Pl']].mean().to_numpy()
        se = np.column_stack([np.sqrt(np.clip(obs[:, 0] * (1 - obs[:, 0]), .01, None) / sub.groupby('gen').size()),
                              np.sqrt(np.clip(obs[:, 1] * (1 - obs[:, 1]), .01, None) / sub.groupby('gen').size()),
                              sub.groupby('gen').Pl.std() / np.sqrt(sub.groupby('gen').size())])
        G = np.zeros((20000, 7), int); base = [(P['mu_b'], P['eta'], P['c_s'])]
        def loss(th):
            _, sh = chains(G, base, shadow=(th[0], eta_s, th[1]), seed=7)
            pred = np.column_stack([sh['V'].mean(0), sh['S'].mean(0), sh['P'].mean(0)])
            return float((((pred - obs) / se) ** 2).sum())
        best = min((minimize(loss, x0, method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-2, 'maxiter': 120})
                    for x0 in ([P['mu_b'], P['c_s']], [P['mu_b'] - .2, P['c_s'] + .3])), key=lambda r: r.fun)
        res['groups'][name] = {'n': int(len(sub)), 'share': float(m.mean()), 'divergence': float(sub['div'].mean()),
                               'divergence_ratio': float(k), 'eta': float(eta_s), 'mu_b': float(best.x[0]),
                               'c_s': float(best.x[1]), 'fit_chi2_21': float(best.fun),
                               'implied_prior_breadth': float(1 - norm.cdf(best.x[0]))}
        print(name, {a: round(b, 3) if isinstance(b, float) else b for a, b in res['groups'][name].items()}, flush=True)
    # Pure vs mixed vs default chains, long horizon.
    sims = {}
    Gl = 30; C = 20000; rng = np.random.default_rng(9)
    for dim, names in [('age', ['age 18-34', 'age 35-49', 'age 50+']), ('past_dx', ['past dx: yes', 'past dx: no'])]:
        prm = [(res['groups'][n]['mu_b'], res['groups'][n]['eta'], res['groups'][n]['c_s']) for n in names]
        shares = np.array([res['groups'][n]['share'] for n in names]); shares /= shares.sum()
        for i, n in enumerate(names):
            o, _ = chains(np.full((C, Gl), i), prm, G=Gl, C=C, seed=11)
            sims[f'pure {n}'] = {k: o[k].mean(0).tolist() for k in o}
        o, _ = chains(rng.choice(len(names), size=(C, Gl), p=shares), prm, G=Gl, C=C, seed=11)
        sims[f'mixed ({dim})'] = {k: o[k].mean(0).tolist() for k in o}
    o, _ = chains(np.zeros((C, Gl), int), [(P['mu_b'], P['eta'], P['c_s'])], G=Gl, C=C, seed=11)
    sims['default fit'] = {k: o[k].mean(0).tolist() for k in o}
    res['simulations'] = sims
    res['observed_study3'] = {n: x[m].groupby('gen')[['V4', 'S4', 'Pl']].mean().round(4).to_dict('list') for n, m in defs.items()}
    json.dump(res, open('q3b_subgroups.json', 'w'), indent=1)
    for k, s in sims.items():
        print(f"{k:22s} gen1 V={s['V'][0]:.3f} S={s['S'][0]:.3f} breadth={s['breadth'][0]:.3f} | gen30 V={np.mean(s['V'][20:]):.3f} S={np.mean(s['S'][20:]):.3f} breadth={np.mean(s['breadth'][20:]):.3f}")
