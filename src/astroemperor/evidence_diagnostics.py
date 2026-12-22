"""Compact evidence diagnostics. No changes to the sampler or reported evidence."""
from pathlib import Path

import h5py
import numpy as np
from scipy.special import logsumexp

from .postprocess import stage


def reduce_temperatures(folder, backend, betas, *, evidence=True, production=None, sim=None):
    """Stream walker likelihoods once. Rows run cold to hot, columns are steps.

    The bridge quantities are log means over walkers, NOT means of log weights.
    Retaining both directions permits changing the window after deleting hot chains.
    """
    nt, n = betas.shape
    medians = np.empty_like(betas, dtype=float)
    if evidence:
        means = np.empty_like(betas, dtype=float)
        forward = np.empty((nt-1, n))
        reverse = np.empty_like(forward)
        half = np.diff(-betas, axis=0) / 2
    for i in range(nt):
        with h5py.File(Path(folder) / f'{backend}_{i}.h5', 'r') as f:
            group = f['mcmc']
            likelihood = group['log_like']
            if int(group.attrs.get('iteration', len(likelihood))) != n or len(likelihood) < n:
                raise ValueError('Likelihood and temperature histories have different lengths')
            walkers = likelihood.shape[1]
            chunk = max(1, 500_000 // walkers)
            split = n if production is None else n - production.shape[1]
            start = 0
            while start < n:
                if start < split:
                    sl = slice(start, min(split, start + chunk))
                    with stage(sim, 'diagnostic_read'):
                        rows = likelihood[sl].astype(float, copy=False)
                else:
                    sl = slice(start, min(n, start + chunk))
                    # median partitions its input; never modify the estimator's array.
                    rows = production[i, start-split:sl.stop-split].astype(float, copy=True)
                start = sl.stop
                if evidence:
                    means[i, sl] = rows.mean(axis=1)
                    if i:
                        forward[i-1, sl] = logsumexp(half[i-1, sl, None]*rows, axis=1) - np.log(walkers)
                    if i < nt-1:
                        reverse[i, sl] = logsumexp(-half[i, sl, None]*rows, axis=1) - np.log(walkers)
                # Partition the disposable HDF read buffer only after all other reductions.
                medians[i, sl] = np.median(rows, axis=1, overwrite_input=True)
    result = dict(median_log_like=medians)
    if evidence:
        result.update(means=means, forward=forward, reverse=reverse)
    return result


def save_evidence_series(sim, out, betas, *, evidence=None):
    """Keep sufficient statistics, not another copy of the temperature chains."""
    if len(betas) < 2 or not getattr(sim, 'report_config', {}).get('diagnostics', True):
        return
    if evidence is None:
        evidence = sim.switch_evidence
    reduced = reduce_temperatures(sim._backend_path('.h5').parent, sim.backend_name, betas,
                                  evidence=evidence, sim=sim,
                                  production=getattr(sim, '_post_cache', {}).get('production'))
    out.require_group('history').create_dataset('median_log_like', data=reduced.pop('median_log_like'),
                                                compression='lzf', shuffle=True)
    if not evidence:
        return
    group = out.create_group('evidence_series')
    for key, values in reduced.items():
        group.create_dataset(key, data=values, compression='lzf', shuffle=True)


def _ti_intervals(betas, means):
    """Exact cubic Hermite integrals, with PCHIP slopes per ladder column.

    Vectorise across steps even for changing ladders. The PCHIP endpoint
    limiter and weighted harmonic interior slopes match scipy's interpolator.
    """
    x, y = betas[::-1], means[::-1]
    h = np.diff(x, axis=0)
    sec = np.diff(y, axis=0) / h
    area = h * (y[:-1] + y[1:]) / 2
    if len(h) == 1:
        return area[::-1]

    def endpoint(a, b, u, v):
        slope = ((2*a+b)*u - a*v)/(a+b)
        opposite = np.sign(u) != np.sign(v)
        limited = np.where(opposite & (abs(slope) > 3*abs(u)), 3*u, slope)
        return np.where(np.sign(slope) == np.sign(u), limited, 0.)

    slopes = np.zeros_like(y)
    slopes[0] = endpoint(h[0], h[1], sec[0], sec[1])
    slopes[-1] = endpoint(h[-1], h[-2], sec[-1], sec[-2])
    w1, w2 = 2*h[1:]+h[:-1], h[1:]+2*h[:-1]
    valid = (np.sign(sec[:-1]) == np.sign(sec[1:])) & (sec[1:] != 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        slopes[1:-1] = np.where(valid, (w1+w2)/(w1/sec[:-1] + w2/sec[1:]), 0.)
    return (area + h*h*(slopes[:-1]-slopes[1:])/12)[::-1]


def _mcse(series, batch=None):
    """Overlapping batch means for an estimator's per-step influence series."""
    n = len(series)
    b = min(n-1, max(2, int(np.sqrt(n)) if batch is None else batch))
    sums = np.r_[0., np.cumsum(series)]
    diff = (sums[b:] - sums[:-b])/b - series.mean()
    return np.sqrt(b * np.mean(diff**2) / n)


def _estimates(forward, reverse, area):
    n = forward.shape[1]
    a, b = logsumexp(forward, axis=1), logsumexp(reverse, axis=1)
    return np.sum(a - b), np.sum(area, axis=0).mean()


def evidence_summary(betas, series, selection):
    """SS bridge and PCHIP TI paths for the same unfiltered, retained steps."""
    means, a, b = (series[k] for k in ('means', 'forward', 'reverse'))
    n = betas.shape[1]
    nt = len(betas)
    if means.shape != betas.shape or a.shape != (nt-1, n) or b.shape != a.shape:
        raise ValueError('Inconsistent evidence series dimensions')
    steps = np.arange(n)[selection]
    start = selection.start + 1 - selection.step
    if len(steps) < 3:
        return dict(reason='At least three retained steps are needed for evidence diagnostics.')
    valid = (np.isfinite(betas).all(axis=0) & (np.diff(betas, axis=0) < 0).all(axis=0)
             & (betas[0] == 1) & (betas[-1] >= 0))
    if not valid[start:].all():
        return dict(reason='Invalid post-burn-in ladder. Evidence curves suppressed.')
    finite = np.isfinite(means).all(axis=0) & np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
    if not finite[steps].all():
        return dict(reason='Non-finite retained likelihoods. Evidence curves suppressed.')
    if np.ptp(betas[-1, start:]) != 0:
        return dict(reason='Changing hot endpoint: evidence windows span different β ranges.')
    usable = valid & finite
    area = np.full_like(a, np.nan)
    area[:, usable] = _ti_intervals(betas[:, usable], means[:, usable])
    aa, bb, parts = a[:, steps], b[:, steps], area[:, steps]
    x = betas[:, steps]
    size = len(steps)
    ss_parts = logsumexp(aa, axis=1) - logsumexp(bb, axis=1)
    ti_parts = parts.mean(axis=1)
    fixed = not np.any(betas[:, start:] != betas[:, start, None])
    complete = betas[-1, -1] == 0.
    # Delta-method projection of the bridge log ratios before batch means.
    influence = (np.exp(aa-logsumexp(aa, axis=1, keepdims=True)) -
                 np.exp(bb-logsumexp(bb, axis=1, keepdims=True))).sum(axis=0) * size
    ss_error = _mcse(influence) if fixed else None
    ti_error = None
    if fixed:
        coarse = np.arange(nt-1, -1, -2)
        if coarse[-1] != 0:
            coarse = np.r_[coarse, 0]
        coarse = coarse[::-1]
        reduced = _ti_intervals(x[coarse], means[coarse][:, steps]).sum(axis=0)
        ti_error = np.hypot(_mcse(parts.sum(axis=0), int(np.sqrt(nt))),
                            reduced.mean() - ti_parts.sum())
    cuts = np.unique(np.linspace(max(3, size//32), size, 32, dtype=int))
    path = []
    for stop in cuts:
        ss, ti = _estimates(aa[:, :stop], bb[:, :stop], parts[:, :stop])
        path.append([int(steps[stop-1]+1), ss, ti])
    sensitivity = []
    for percent in (0, 10, 20, 30, 40, 50, 60, 70, 80):
        discard = n * percent // 100
        sl = slice(discard+selection.step-1, n, selection.step)
        if (not usable[sl].all() or len(range(*sl.indices(n))) < 3
                or np.ptp(betas[-1, discard:]) != 0):
            continue
        ss, ti = _estimates(a[:, sl], b[:, sl], area[:, sl])
        moving = np.any(betas[:, discard:] != betas[:, discard, None])
        sensitivity.append([percent, ss, ti, bool(moving)])
    notes = []
    if fixed and complete:
        if abs(ss_parts.sum()-ti_parts.sum()) > 3*np.hypot(ss_error, ti_error):
            notes.append('SS and TI differ by more than 3 combined error estimates.')
        for name, col, uncertainty in [('SS', 1, ss_error), ('TI', 2, ti_error)]:
            if len(path) >= 4 and abs(path[-1][col]-path[len(path)//2][col]) > 3*uncertainty:
                notes.append(f'{name} drift since halfway exceeds 3 final error estimates.')
    return dict(path=path, sensitivity=sensitivity, mean_like=means[:, steps].mean(axis=1),
                beta=x.mean(axis=1), ss_intervals=ss_parts, ti_intervals=ti_parts,
                ss=ss_parts.sum(), ti=ti_parts.sum(), ss_error=ss_error, ti_error=ti_error,
                fixed=fixed, complete=complete, warnings=notes)


def temperature_series(result, *, evidence=True):
    """Use saved products or stream old full/legacy backends once, if retained."""
    beta = result.history['betas']
    reduced = {}
    if 'median_log_like' in result.history:
        reduced['median_log_like'] = result.history['median_log_like']
    if evidence and result._snapshot.is_file():
        with h5py.File(result._snapshot, 'r') as f:
            if 'evidence_series' in f:
                reduced.update({k: v[()] for k, v in f['evidence_series'].items()})
    name = result.metadata.get('backend')
    need_evidence = evidence and 'means' not in reduced
    if name and result.metadata.get('ntemps') == len(beta) and (
            'median_log_like' not in reduced or need_evidence):
        reduced.update(reduce_temperatures(result.saveplace / 'restore' / 'backends',
                                            name, beta, evidence=need_evidence))
    return reduced
