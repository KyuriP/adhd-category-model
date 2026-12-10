"""Q3a: how far each reader's written text diverges from the text they read.

The text a reader writes is the stimulus of the next reader in the same chain,
so divergence is defined for generations 1-6. Similarity is the cosine
between BAAI/bge-small-en-v1.5 text embeddings, the same embeddings Tanay saved
in Mega-Analysis/participant_embeddings.rds (extracted with
tools/read_rds_embeddings.py; rows follow rbind of the four meta_analysis CSVs).
TF-IDF cosine is kept as a lexical cross-check (sim_tfidf).
"""
import re, sys, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else 'src')
from preprocess import study_data
DATA = sys.argv[2] if len(sys.argv) > 2 else 'data'

def clean(s):
    s = re.sub(r"(</p>|</li>)", ". ", str(s)); s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()

rows = []
for st in (2, 3):
    d = study_data(st)
    rows.append(pd.DataFrame({
        'study': st, 'chain': d.chain.astype(str).radd(f's{st}_'), 'gen': d.gen.astype(int),
        'cond': (d['prompt'] if st == 2 else d['motivation']).astype(str),
        'text_in': d.stimulus.map(clean),
        'age': pd.to_numeric(d['Age.Screener'], errors='coerce'),
        'past_dx': (d.Past_MH_diagnosis == 'Yes').astype(int),
        'follows_nd': (d.Prior_Know3 == 'Yes').astype(int),
        'V': d['Other.Diagnosis.Qs_1'], 'S': d['Self.Diagnosis.Q_1'],
        'P': pd.to_numeric(d['Q_Prevalence.Rate'], errors='coerce')}))
x = pd.concat(rows, ignore_index=True)
nxt = x[['chain', 'gen', 'text_in']].assign(gen=lambda z: z.gen - 1).rename(columns={'text_in': 'text_out'})
x = x.merge(nxt, on=['chain', 'gen'], how='left')
x['age_group'] = pd.cut(x.age, [0, 34, 49, 200], labels=['18-34', '35-49', '50+'])
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2)
vec.fit(pd.concat([x.text_in, x.text_out.dropna()]).unique())
A = vec.transform(x.text_in.fillna('')); B = vec.transform(x.text_out.fillna(''))
x['sim'] = np.where(x.text_out.notna(), np.asarray(A.multiply(B).sum(1)).ravel(), np.nan)
dsm = vec.transform([x.loc[x.gen == 1, 'text_in'].iloc[0]])
x['sim_dsm_out'] = np.where(x.text_out.notna(), (B @ dsm.T).toarray().ravel(), np.nan)
x = x.rename(columns={'sim': 'sim_tfidf'})
meta = pd.concat([pd.read_csv(f'{DATA}/meta_analysis_{f}data.csv') for f in ('study1', 'study2', 'study3', 'Study4')], ignore_index=True)
E = np.load(f'{DATA}/bge_text_embeddings.npy').astype(float); E /= np.linalg.norm(E, axis=1, keepdims=True)
meta['row'] = np.arange(len(meta)); meta = meta[meta.study_num.isin(['exp2', 'exp3'])]
meta['key'] = 's' + meta.study_num.str[-1] + '_' + meta.chain.astype(int).astype(str) + '_' + meta.chain_position.astype(str)
row = dict(zip(meta.key, meta.row))
key_in = x.chain + '_' + x.gen.astype(str); key_out = x.chain + '_' + (x.gen + 1).astype(str)
ri = key_in.map(row); ro = key_out.map(row)
assert ri.notna().all(), 'embedding rows missing'
emb_in = E[ri.astype(int)]
ok = ro.notna().to_numpy()
x['sim'] = np.nan; x.loc[ok, 'sim'] = (emb_in[ok] * E[ro[ok].astype(int)]).sum(1)
dsm_row = meta.loc[(meta.chain_position == 1)].row.iloc[0]
x['sim_dsm_in'] = emb_in @ E[dsm_row]
x['div'] = 1 - x.sim
x.drop(columns=['text_in', 'text_out']).to_csv('q3_divergence_by_reader.csv', index=False)

out = {}
w = x.dropna(subset=['div'])
out['overall'] = {'n': int(len(w)), 'mean_div': float(w['div'].mean()),
                  'by_gen': w.groupby('gen')['div'].mean().round(4).to_dict()}
def fit(formula, data):
    m = smf.ols(formula, data).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(data.chain)[0]})
    return m
res = {}
for label, data in [('all_gens', w), ('gen1', w[w.gen == 1])]:
    f_gen = '' if label == 'gen1' else ' + C(gen)'
    m = fit(f"div ~ C(age_group, Treatment('35-49')) + past_dx + C(study):C(cond){f_gen}", data)
    res[label] = {k: {'coef': float(m.params[k]), 'se': float(m.bse[k]), 'p': float(m.pvalues[k])}
                  for k in m.params.index if 'age_group' in k or k == 'past_dx'}
    res[label]['n'] = int(m.nobs)
    res[label]['group_means'] = {
        **{f'age {g}': float(data.loc[data.age_group == g, 'div'].mean()) for g in ['18-34', '35-49', '50+']},
        'past_dx yes': float(data.loc[data.past_dx == 1, 'div'].mean()),
        'past_dx no': float(data.loc[data.past_dx == 0, 'div'].mean()),
        'all': float(data['div'].mean())}
    res[label]['group_n'] = {**data.age_group.value_counts().to_dict(), 'past_dx yes': int(data.past_dx.sum())}
out['regressions'] = res
# Self-diagnosis by subgroup (the motivating fact), ratings >= 4.
x['S4'] = x.S.map({'Strongly agree': 1, 'Somewhat agree': 1}).fillna(0)
x['V4'] = x.V.map({'Strongly agree': 1, 'Somewhat agree': 1}).fillna(0)
out['outcomes_by_group'] = {
    'age': x.groupby('age_group', observed=True)[['S4', 'V4', 'P']].mean().round(3).to_dict('index'),
    'past_dx': x.groupby('past_dx')[['S4', 'V4', 'P']].mean().round(3).to_dict('index'),
    'gen1_age': x[x.gen == 1].groupby('age_group', observed=True)[['S4', 'V4', 'P']].mean().round(3).to_dict('index'),
    'gen1_past_dx': x[x.gen == 1].groupby('past_dx')[['S4', 'V4', 'P']].mean().round(3).to_dict('index')}
json.dump(out, open('q3a_divergence.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
