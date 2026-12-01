"""Refresh the spread-of-starting-views scenario using checked local uncertainty.

The fit and uncertainty must refer to the same selected estimates and observed
targets. Invalid or rank-deficient standard errors are rejected. Derivative-step
sensitivity is carried into the output for review, without an invented cutoff.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import network_model as nm
from param_se import ESTIMATOR
from reference_sensitivity import RES, load_checked_fit, write_json


SETTINGS = dict(N=200, R=10, T=300, **{'lambda': .02}, seed=41,
                q=[.05, .5, .9], s_b_lower_bound=.01)


def load_uncertainty(path, fit, fit_hash):
    raw = Path(path).read_bytes()
    uncertainty = json.loads(raw)
    metadata = uncertainty.get('_meta', {})
    row = uncertainty.get('balanced', {})
    if (metadata.get('estimator') != ESTIMATOR
            or metadata.get('target_sha256') != fit['target_sha256']
            or row.get('fit_sha256') != fit_hash
            or row.get('est') != fit['params']):
        raise ValueError('The uncertainty output does not match the checked balanced fit')
    se = row.get('se', {}).get('s_b')
    if isinstance(se, bool) or not isinstance(se, (int, float)) or not np.isfinite(se) or se <= 0:
        raise ValueError('A finite positive local standard error for s_b is required')
    diagnostics = row.get('step_diagnostics', [])
    if len(diagnostics) < 3:
        raise ValueError('The three derivative-step checks are required before varying s_b')
    values = []
    selected = None
    for check in diagnostics:
        if (check.get('full_column_rank') is not True
                or check.get('rank') != len(fit['params'])):
            raise ValueError('A rank-deficient Jacobian cannot supply the s_b uncertainty scenario')
        value = (check.get('se') or {}).get('s_b')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError('Every derivative-step check needs a finite positive s_b standard error')
        values.append(float(value))
        if np.isclose(check['eta_step'], row['selected_eta_step']):
            selected = value
    if selected is None or not np.isclose(selected, se, rtol=1e-12, atol=0):
        raise ValueError('The reported s_b standard error differs from its selected derivative step')
    report = dict(selected_eta_step=row['selected_eta_step'], minimum=min(values),
                  maximum=max(values), range_over_selected_se=(max(values)-min(values))/se,
                  warnings=row.get('warnings', []),
                  stencils=[dict(eta_step=check['eta_step'], s_b=check['steps']['s_b'])
                            for check in diagnostics])
    return float(se), hashlib.sha256(raw).hexdigest(), report


def refresh(results_dir=RES, targets=None, uncertainty_path=None, output=None):
    results_dir = Path(results_dir)
    target_path = Path(targets) if targets is not None else results_dir / 'targets.json'
    target = json.loads(target_path.read_text())['3adj']
    fit, checksum, fit_path = load_checked_fit(.05, 'balanced', results_dir, target)
    uncertainty_path = (Path(uncertainty_path) if uncertainty_path is not None
                        else results_dir / 'param_se.json')
    se, uncertainty_hash, diagnostics = load_uncertainty(uncertainty_path, fit, checksum)
    path = Path(output) if output is not None else results_dir / 'sb_sensitivity.json'
    saved = json.loads(path.read_text()) if path.exists() else {}
    p = fit['params']
    spreads = [max(.01, p['s_b']-se), p['s_b'], p['s_b']+se]
    provenance = dict(fit_sha256=checksum, target_sha256=fit['target_sha256'],
                      uncertainty_sha256=uncertainty_hash, se_diagnostics=diagnostics,
                      estimator=ESTIMATOR, fit_file=str(fit_path),
                      s_b_values=spreads, lower_value_truncated=bool(p['s_b']-se < .01))
    if (saved.get('fit_sha256') == checksum and saved.get('s_b_se') == se
            and saved.get('settings') == SETTINGS
            and all(str(spread) in saved.get('results', {}) for spread in spreads)):
        saved.update(provenance)
        write_json(path, saved)
        print('Reused spread-sensitivity simulations for the same fit and SE', flush=True)
        return saved
    out = dict(params=p, s_b_se=se, results={}, settings=dict(SETTINGS), **provenance,
               scope='Conditional scenarios varying s_b by one local approximate SE, not a population confidence interval.')
    previous = dict(nm.FIT)
    try:
        nm.FIT.update({key: p[key] for key in ('mu_b', 's_b', 'eta')})
        for spread in spreads:
            nm.FIT['s_b'] = spread
            out['results'][str(spread)] = {
                str(q): float(nm.run('complete', N=200, R=10, T=300, f=0.,
                                    lam=.02, pos_frac=q, seed=41)['final_prev'].mean())
                for q in (.05, .5, .9)}
            print(spread, out['results'][str(spread)], flush=True)
    finally:
        nm.FIT.update(previous)
    write_json(path, out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RES)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--uncertainty', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    refresh(args.results_dir, args.targets, args.uncertainty, args.output)


if __name__ == '__main__':
    main()
