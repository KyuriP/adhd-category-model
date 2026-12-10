"""Figures for Q1 and Q2 (model simulations; observed points from targets.json)."""
import json
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker
import matplotlib.pyplot as plt
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .6,
                     'axes.edgecolor': '#999', 'axes.titlesize': 10, 'axes.titleweight': 'bold'})
q1 = json.load(open('q1_results.json')); q2 = json.load(open('q2_results.json'))
t = json.load(open('targets.json'))
fig, ax = plt.subplots(2, 2, figsize=(9, 6.6))
G = 30; g = np.arange(1, G + 1)
for a, k, lab in [(ax[0, 0], 'V', 'Share saying Vincent has ADHD'), (ax[0, 1], 'P', 'Prevalence estimate (logit)')]:
    for i, (name, tk, nice) in enumerate([('study3adj', '3adj', 'Study 3'), ('study2', '2', 'Study 2')]):
        a.plot(g, q1[name][k + '_mean'][:G], color=C[i], lw=2, label=f'{nice} model (simulated)')
        m, se = np.array(t[tk][k + '_mean']), np.array(t[tk][k + '_se'])
        a.errorbar(np.arange(1, 8), m, yerr=1.96 * se, fmt='o', ms=4, color=C[i], mfc='white', lw=1, capsize=0, label=f'{nice} observed ±95% CI')
    a.axvline(7, color='#bbb', ls=':', lw=1); a.text(7.3, a.get_ylim()[0], ' experiment ends', color='#777', fontsize=7, va='bottom')
    a.set_title(lab); a.set_xlabel('Chain position (generation)')
ax[0, 0].legend(fontsize=7, frameon=False, loc='lower right')
a = ax[1, 0]
for i, C_ in enumerate(['50', '100', '220', '500']):
    pw = q1['study3adj']['V_power_vs_gen'][C_][:15]
    a.plot(np.arange(1, 16)[1:], pw[1:], color=C[i], lw=2, marker='o', ms=3, label=f'{C_} chains')
a.axhline(.8, color='#999', ls='--', lw=1); a.set_ylim(0, 1.02)
a.set_title('Power: generation 1 vs generation g (Vincent, Study 3 fit)'); a.set_xlabel('Generation compared with generation 1'); a.set_ylabel('Power (α = .05)')
a.legend(fontsize=7, frameon=False, loc='lower right')
a = ax[1, 1]
for i, N in enumerate(['700', '1000', '1540']):
    b = q1['study3adj']['V_budget'][N]
    a.plot([r['L'] for r in b], [r['power_mean_later'] for r in b], color=C[i], lw=2, label=f'{N} participants')
a.axhline(.8, color='#999', ls='--', lw=1); a.set_xscale('log'); a.set_ylim(0, 1.02)
a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xticks([2, 3, 5, 7, 10, 20, 50]); a.set_xticklabels([2, 3, 5, 7, 10, 20, 50])
a.set_title('Fixed budget: power vs chain length (Vincent)'); a.set_xlabel('Chain length (chains = budget ÷ length)'); a.set_ylabel('Power, later readers vs first')
a.legend(fontsize=7, frameon=False)
fig.suptitle('Q1. Longer chains in the fitted model: drift plateaus by generation 3–5 (model lines are simulated)', fontsize=10)
fig.tight_layout(); fig.savefig('fig_q1_chain_length.png', dpi=200)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
qs = sorted(q2['carer_share'], key=float); x = [float(q) for q in qs]
a = ax[0]
a.plot(x, [q2['carer_share'][q]['breadth'] * 100 for q in qs], color=C[0], lw=2, marker='o', ms=4, label='Category breadth, % (all readers)')
a.plot(x, [q2['carer_share'][q]['V'] * 100 for q in qs], color=C[1], lw=2, marker='o', ms=4, label='% saying Vincent has ADHD')
a.set_xlabel('Share of readers who pass the text on (carers)'); a.set_ylabel('Percent, averaged over everyone reached')
a.set_title('Population outcome vs carer share'); a.legend(fontsize=7, frameon=False)
a = ax[1]
labs = ['333x3', '143x7', 'mixed q=0.86 (mean len 7)', '10x100']
nice = ['333 × 3', '143 × 7', 'mixed, mean 7', '10 × 100']
pv = [q2['designs'][l]['power_V_N1000'] for l in labs]
a.barh(nice[::-1], pv[::-1], color=C[0], height=.55)
for i, v in enumerate(pv[::-1]): a.text(v + .02, i, f'{v:.2f}', va='center', fontsize=8)
a.axvline(.8, color='#999', ls='--', lw=1); a.set_xlim(0, 1.15)
a.set_title('1,000 readers: power to detect drift (Vincent)'); a.set_xlabel('Power, later readers vs first reader')
fig.suptitle('Q2. Chains that stop at non-carers (simulated, Study 3 fit)', fontsize=10)
fig.tight_layout(); fig.savefig('fig_q2_mixed_population.png', dpi=200)
