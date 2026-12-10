"""Figure for Q3: divergence by subgroup (observed) and pure vs mixed chains (simulated)."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.edgecolor': '#999',
                     'axes.titlesize': 10, 'axes.titleweight': 'bold'})
x = pd.read_csv('q3_divergence_by_reader.csv').dropna(subset=['div'])
r = json.load(open('q3b_subgroups.json'))
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1, 1.2, 1.2]})
a = ax[0]
groups = [('all', x), ('18-34', x[x.age_group == '18-34']), ('35-49', x[x.age_group == '35-49']),
          ('50+', x[x.age_group == '50+']), ('past dx', x[x.past_dx == 1]), ('no past dx', x[x.past_dx == 0])]
for j, gen1 in enumerate([True, False]):
    for i, (lab, d) in enumerate(groups):
        dd = d[d.gen == 1] if gen1 else d[d.gen > 1]
        m = dd['div'].mean(); se = dd['div'].std() / np.sqrt(len(dd))
        a.errorbar(m, i + (0.15 if gen1 else -0.15), xerr=1.96 * se, fmt='o', ms=5, color=C[j], mfc='white' if gen1 else C[j],
                   label=('position 1 (read the DSM text)' if gen1 else 'positions 2-6') if i == 0 else None, capsize=0)
a.set_yticks(range(len(groups))); a.set_yticklabels([g[0] for g in groups]); a.invert_yaxis()
a.set_xlabel('Divergence = 1 − cosine(read, written)'); a.set_title('Observed text divergence')
a.legend(fontsize=7, frameon=False, loc='lower right')
for a, dim, names in [(ax[1], 'age', ['age 18-34', 'age 35-49', 'age 50+']), (ax[2], 'past_dx', ['past dx: yes', 'past dx: no'])]:
    g = np.arange(1, 31)
    for i, n in enumerate(names):
        a.plot(g, np.array(r['simulations'][f'pure {n}']['breadth']) * 100, color=C[i], lw=2, label=f'pure: {n}')
        a.text(30.5, r['simulations'][f'pure {n}']['breadth'][-1] * 100, n.replace('past dx: ', 'dx ').replace('age ', ''), fontsize=7, va='center')
    a.plot(g, np.array(r['simulations'][f'mixed ({dim})']['breadth']) * 100, color='#555', lw=2, ls='--', label='mixed (observed shares)')
    a.plot(g, np.array(r['simulations']['default fit']['breadth']) * 100, color='#aaa', lw=1, ls=':', label='default fit')
    a.set_xlabel('Chain position'); a.set_ylabel('Category breadth, % (simulated)'); a.set_xlim(0, 34)
    a.set_title('Pure vs mixed chains: ' + ('age' if dim == 'age' else 'past diagnosis'))
    a.legend(fontsize=7, frameon=False, loc='lower right')
fig.suptitle('Q3. Subgroups read and rewrite equally faithfully; they differ in starting views (Study 3; right panels simulated)', fontsize=10)
fig.tight_layout(); fig.savefig('fig_q3_subgroups.png', dpi=200)
