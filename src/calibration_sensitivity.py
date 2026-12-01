"""Refresh the placement scenario from the checked main chain estimates.

Existing network results are reused when their fit hash and settings match.
This compares conditional simulations, not measured network interventions.
"""

import argparse
import json
from pathlib import Path

import network_model as nm
from reference_sensitivity import RES, load_checked_fit, write_json


SETTINGS = dict(N=200, R=20, T=300, q=.5, **{'lambda': .1}, seed=3)
PLACEMENTS = (('none', 0, 'random'), ('hubs2', .02, 'hubs'),
              ('random10', .1, 'random'), ('hubs5', .05, 'hubs'))


def refresh(results_dir=RES, targets=None, output=None):
    results_dir = Path(results_dir)
    target_path = Path(targets) if targets is not None else results_dir / 'targets.json'
    target = json.loads(target_path.read_text())['3adj']
    fit, checksum, fit_path = load_checked_fit(.05, 'balanced', results_dir, target)
    path = Path(output) if output is not None else results_dir / 'calibration_sensitivity.json'
    saved = json.loads(path.read_text()) if path.exists() else {}
    if (saved.get('fit_sha256') == checksum and saved.get('settings') == SETTINGS
            and all(name in saved.get('cases', {}) for name, _, _ in PLACEMENTS)):
        print('Reused placement results for the same checked fit', flush=True)
        return saved
    p = fit['params']
    out = dict(params={key: p[key] for key in ('mu_b', 's_b', 'eta')},
               settings=dict(SETTINGS), cases={}, fit_sha256=checksum,
               target_sha256=fit['target_sha256'], estimator=fit['objective']['estimator'],
               fit_file=str(fit_path),
               scope='Conditional network scenario at the selected point estimates.')
    previous = dict(nm.FIT)
    try:
        nm.FIT.update(out['params'])
        for name, fraction, placement in PLACEMENTS:
            result = nm.run('scalefree', N=200, R=20, T=300, f=fraction,
                            placement=placement, lam=.1, pos_frac=.5, seed=3)
            values = result['final_prev']
            out['cases'][name] = dict(mean=float(values.mean()),
                                      replicate_values=values.tolist())
            print(name, float(values.mean()), flush=True)
    finally:
        nm.FIT.update(previous)
    write_json(path, out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RES)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    refresh(args.results_dir, args.targets, args.output)


if __name__ == '__main__':
    main()
