"""Refresh reference sensitivity from checked fits, without fitting again.

The 5% results come from the selected main fits. The other references come
from fitting_stability. Network results are reused only while their source-fit
hash and simulation settings match. They remain conditional model scenarios.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import numpy as np
from scipy.stats import norm

from chain_model import simulate, summarise
from param_se import ESTIMATOR, canonical_target_hash, load_selected_fit
import network_model as nm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
REFERENCES = (.025, .05, .1)
NETWORK_SETTINGS = dict(N=200, R=20, T=600, last_rounds=120,
                        q=.5, reversion=.1, seed=53)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_checked_fit(reference, variant, results_dir=RES, target=None):
    """Verify the selected fit against its targets and numerical assessment."""
    results_dir = Path(results_dir).resolve()
    if target is None:
        target = json.loads((results_dir / 'targets.json').read_text())['3adj']
    label = variant if reference == .05 else f'{variant}_reference{reference:g}'
    directory = results_dir / 'fitting_stability' / '3adj' / label
    path = (results_dir / f'fit_s3adj_{variant}_lag.json'
            if reference == .05 else directory / 'fit.json')
    fit, checksum = load_selected_fit(path, target, '3adj', variant)
    if fit.get('diagnostic_prev') != reference:
        raise ValueError(f'{path} uses a different diagnostic reference')
    if not fit.get('numerical_checks'):
        raise ValueError(f'{path} has no numerical assessment')
    assessment = json.loads((directory / 'assessment.json').read_text())
    if not (assessment.get('adequate_search_agreement') is True
            and assessment.get('adequate_monte_carlo_precision') is True):
        raise ValueError(f'{path} has not passed the recorded numerical checks')
    if (assessment.get('estimator') != ESTIMATOR
            or assessment.get('target_sha256') != canonical_target_hash(target)
            or str(assessment.get('study')) != '3adj'
            or assessment.get('variant') != variant
            or assessment.get('diagnostic_prev') != reference):
        raise ValueError(f'{path} has a mismatched numerical assessment')
    selected_name = Path(assessment['selected_search']).name
    selected = json.loads((directory / selected_name).read_text())
    if fit['params'] != selected['params']:
        raise ValueError(f'{path} no longer contains the assessed parameter estimates')
    if fit.get('source_sha256') != selected['specification'].get('code_sha256'):
        raise ValueError(f'{path} has different source provenance from its assessed search')
    return fit, checksum, path


def loss(p, target, variant, reference, chains=3000, seed=7):
    """Retain the legacy sampled-response check for external callers.

    Refreshed tables use the checked conditional-moment losses instead.
    """
    s = summarise(simulate(p, variant, chains=chains, seed=seed,
                          diagnostic_prev=reference))
    value = 0.
    for k in 'VSP':
        value += np.sum(((s[k+'_mean']-target[k+'_mean']) / target[k+'_se'])**2)
        value += ((s[k+'_lag1']-target[k+'_lag1']) / target[k+'_lag1_se'])**2
    value += np.sum(((s['P_sd']-target['P_sd']) / target['P_sd_se'])**2)
    return float(value)


def fit_case(reference, variant, results_dir=RES, target=None):
    """Return a table row from an already checked fit. No search is run."""
    fit, checksum, path = load_checked_fit(reference, variant, results_dir, target)
    p = fit['params']
    return dict(reference=reference, variant=variant, params=p, loss=fit['loss'],
                optimizer=fit['optimizer'], objective=fit['objective'],
                simulation_check=fit['simulation_check'], numerical_checks=fit['numerical_checks'],
                fit_sha256=checksum, target_sha256=fit['target_sha256'],
                fit_file=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                prior_at_mean=float(norm.sf(p['mu_b'])),
                mean_prior=float(norm.sf(p['mu_b']/np.sqrt(1+p['s_b']**2))))


def network_case(row):
    old = dict(nm.FIT)
    nm.FIT.update({k:row['params'][k] for k in ('mu_b','s_b','eta')})
    try:
        cases = {}
        for name, f, place in [('none',0,'random'),('hubs2',.02,'hubs'),
                                ('random10',.1,'random'),('hubs5',.05,'hubs')]:
            r = nm.run('scalefree', N=200, R=20, T=600, f=f, placement=place,
                       pos_frac=.5, lam=.1, seed=53, src_b=norm.isf(row['reference']))
            cases[name] = r['final_prev'].tolist()
        difference = np.array(cases['random10'])-cases['hubs2']
        se = difference.std(ddof=1)/np.sqrt(len(difference))
        return dict(reference=row['reference'], cases=cases,
                    fit_sha256=row['fit_sha256'], target_sha256=row['target_sha256'],
                    settings=dict(NETWORK_SETTINGS),
                    hubs2_advantage_pp=[float(100*v) for v in
                      (difference.mean(),difference.mean()-1.96*se,difference.mean()+1.96*se)])
    finally:
        nm.FIT.update(old)


def reusable_network(cached, row):
    return (cached.get('reference') == row['reference']
            and cached.get('fit_sha256') == row['fit_sha256']
            and cached.get('settings') == NETWORK_SETTINGS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir', type=Path, default=RES)
    ap.add_argument('--targets', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error('--workers must be positive')
    target_path = args.targets or args.results_dir / 'targets.json'
    target = json.loads(target_path.read_text())['3adj']
    # Check every fit before replacing summaries or starting network simulations.
    rows = [fit_case(ref, variant, args.results_dir, target)
            for ref in REFERENCES for variant in ('balanced', 'register_trend')]
    path = args.output or args.results_dir / 'reference_sensitivity.json'
    saved = json.loads(path.read_text()) if path.exists() else {}
    cache = {row['reference']: row for row in saved.get('networks', [])}
    out = dict(fits=rows, networks=[], settings=dict(
        references=list(REFERENCES), network=dict(NETWORK_SETTINGS),
        estimator=ESTIMATOR, target_sha256=canonical_target_hash(target)))
    pending = []
    for row in rows:
        if row['variant'] != 'balanced':
            continue
        previous = cache.get(row['reference'], {})
        if reusable_network(previous, row):
            out['networks'].append(previous)
        else:
            pending.append(row)
    write_json(path, out)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(network_case, row) for row in pending]
            for job in as_completed(jobs):
                result = job.result()
                out['networks'].append(result)
                out['networks'].sort(key=lambda row: row['reference'])
                write_json(path, out)
                print('network', result['reference'], result['hubs2_advantage_pp'], flush=True)
    print(f'Refreshed six checked fits; reused {3-len(pending)} network comparisons', flush=True)


if __name__=='__main__':main()
