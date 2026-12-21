"""Read pre-snapshot data files, never the generated Python or pickles."""
import csv
import json
import warnings

import h5py
import numpy as np

from .reporting import CHAIN_SUMMARY_COLUMNS, STATISTIC_LABELS


def _rows(path):
    if path.is_file():
        with path.open(encoding='utf8') as stream:
            for row in csv.reader(stream, delimiter='\t'):
                if row:
                    yield [cell.strip() for cell in row]


def _number(text):
    try:
        return float(text)
    except ValueError:
        return text


def _statistics(path):
    keys = {v['data'].strip(): k for k, v in STATISTIC_LABELS.items() if 'data' in v}
    stats = {}
    for row in _rows(path):
        if len(row) < 2:
            continue
        name, value = row[:2]
        if '+-' in value:
            value = [_number(part) for part in value.split('+-')]
        elif value.startswith('['):
            value = [_number(part) for part in value.strip('[]').split()]
        else:
            value = _number(value)
        stats[keys.get(name, name)] = value
    return stats


def _rv(folder, k):
    path = folder / 'restore' / 'residuals.dat'
    if not path.is_file():
        return {}
    times, residuals, errors, flags = np.loadtxt(path, ndmin=2)[:4]
    rv = dict(BJD=times, residuals=residuals, eRV=errors, Flag=flags)
    raw = folder.parent / 'temp' / f'temp_data_k{k}.csv'
    if raw.is_file():
        import pandas as pd
        table = pd.read_csv(raw)
        if ('RV' in table and len(table) == len(times) and
                all(key in table and np.allclose(table[key], rv[key], rtol=1e-12, atol=1e-10)
                    for key in ('BJD', 'eRV', 'Flag'))):
            rv['RV'] = table['RV'].to_numpy()
            rv['model'] = rv['RV'] - residuals
    return rv


def legacy_metadata(folder, k):
    """Read compact reports only, including for population summaries."""
    tables = folder / 'tables'
    restore = folder / 'restore'
    report = restore / 'joint_astrometry.json'
    joint = json.loads(report.read_text()) if report.is_file() else {}
    columns = {label.strip(): key for key, label in CHAIN_SUMMARY_COLUMNS}
    rows = _rows(tables / 'chain_summary.dat')
    fields = [columns.get(label, label) for label in next(rows, [])]
    parameters = [dict(zip(fields, [row[0], *map(_number, row[1:])])) for row in rows]
    best = {row[0]: _number(row[1]) for row in _rows(folder / 'best_fit.dat') if len(row) > 1}
    if not parameters:
        parameters = joint.get('parameters') or [dict(name=n, value=v) for n, v in best.items()]
    free = [p['name'] for p in joint.get('parameters', []) if not p['fixed']]
    if not free:
        free = [p['name'] for p in parameters if p['name'] in best
                and np.isfinite(p.get('sigma', np.nan))]
    meta = dict(storage='legacy', k=k, target=folder.parent.parent.name,
                parameters=parameters, free_names=free, fit=best, discard=0, thin=1,
                statistics=_statistics(tables / 'stats.dat'), epoch=joint.get('phase_epoch_jd'),
                instruments=joint.get('datasets', {}).get('RV', {}).get('instrument_names'),
                settings={'astrometry_mode': joint.get('mode')})
    # Direct coordinates can be reconstructed exactly from the joint report.
    # Never infer a phase or transformed parameterisation from rounded tables.
    values = {p['name']: p['value'] for p in joint.get('parameters', [])}
    keys = ('Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude')
    if all(f'{key} {i}' in values for i in range(1, k + 1) for key in keys):
        meta['orbits'] = [[values[f'{key} {i}'] for key in keys] for i in range(1, k + 1)]
    if joint.get('log_evidence') is not None:
        meta['statistics'].setdefault('evidence', joint['log_evidence'])
    if 'log_likelihood' in joint:
        meta['statistics']['likelihood_components'] = joint['log_likelihood']
    return meta


def read_legacy(folder, k):
    meta = legacy_metadata(folder, k)
    history = {}
    backends = folder / 'restore' / 'backends'
    candidates = list(backends.glob('*_0.h5'))
    if len(candidates) == 1:
        prefix = candidates[0].name[:-5]
        betas = []
        ntemps = 0
        while (path := backends / f'{prefix}_{ntemps}.h5').is_file():
            with h5py.File(path, 'r') as f:
                group = f['mcmc']
                if 'beta_history' in group:
                    betas.append(group['beta_history'][:group.attrs['iteration']])
            ntemps += 1
        meta.update(backend=prefix, ntemps=ntemps, engine='reddemcee')
        if len(betas) == ntemps and len(set(map(len, betas))) == 1:
            history['betas'] = np.stack(betas)
        parent = backends / (prefix + '.h5')
        if parent.is_file():
            with h5py.File(parent, 'r') as f:
                for key in ('tsw', 'smd'):
                    if key + '_history' in f['mcmc']:
                        history[key] = f['mcmc'][key + '_history'][:f['mcmc'].attrs['iteration']]
        warnings.warn('Legacy chain: burn-in and thinning unknown; all stored steps are '
                      'included until you set burnin and thin.', UserWarning, stacklevel=3)
    return meta, _rv(folder, k), history
