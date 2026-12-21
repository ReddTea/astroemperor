"""Read-only, time-ordered diagnostics for reddemcee parallel ensembles."""
import h5py
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from .evidence_diagnostics import evidence_summary, temperature_series
from .math_utils import ensemble_autocorr_time


def _indices(n, maximum):
    return np.linspace(0, n-1, min(n, maximum), dtype=int)


def _ladder(history, n, discard, notes):
    beta = history.get('betas')
    if beta is None or beta.ndim != 2 or beta.shape[1] != n or len(beta) < 2:
        return None
    invalid = ((~np.isfinite(beta)).any(axis=0) | (beta[0] != 1) | (beta[-1] < 0)
               | (np.diff(beta, axis=0) >= 0).any(axis=0))
    if invalid.any():
        notes.append(f'Invalid ladder at {invalid.sum()} stored steps; first at step {invalid.argmax()+1}.')
    if beta[-1, -1] > 0:
        notes.append('No β = 0 prior endpoint. Integrals span only the sampled β range.')
    changed = np.flatnonzero(np.any(np.diff(beta, axis=1) != 0, axis=0)) + 2
    last_change = int(changed[-1]) if len(changed) else None
    if last_change and last_change > discard+1:
        notes.append('Ladder changed during production. Evidence estimates are exploratory.')
    drift = None
    tail = beta[1:-1, discard:]
    half = tail.shape[1]//2
    if half and len(tail) and not invalid[discard:].any():
        early = np.median(tail[:, :half], axis=1)
        late = np.median(tail[:, -half:], axis=1)
        drift = np.max(abs(np.log(late) - np.log(early)))
    # A zero beta is a real endpoint; avoid converting it into a finite temperature.
    with np.errstate(divide='ignore', invalid='ignore'):
        log_gap = np.log(beta[:-1] - beta[1:])
        change = np.abs(np.diff(log_gap, axis=1, prepend=log_gap[:, :1]))
    change[~np.isfinite(change)] = np.nan
    # Keep the largest adjustment in every display bin, even if it was transient.
    every = 1 if n <= 4096 else int(np.ceil(n/1600))
    ends = np.arange(0, n, every)
    samples = np.minimum(ends+every-1, n-1)
    display = dict(steps=samples+1, beta=beta[:, samples],
                   adjustment=np.fmax.reduceat(change, ends, axis=1),
                   last_change=last_change, invalid=int(invalid.sum()), drift=drift,
                   swap_mean=None, swap_sd=None, tsw=None, smd=None, stride=every)
    for key in ('tsw', 'smd'):
        values = history.get(key)
        if values is None or not values.size:
            continue
        if (values.ndim != 2 or values.shape[1] != len(beta)-1 or n % len(values)
                or not np.isfinite(values).all()):
            notes.append(f'Inconsistent {key.upper()} history; plot omitted.')
            continue
        spacing = n//len(values)
        # A sweep ending before the first complete production sweep is excluded.
        production = values[(discard+spacing-1)//spacing:]
        if key == 'tsw' and len(production):
            rates = production.mean(axis=0)
            display.update(swap_mean=rates.mean(), swap_sd=rates.std(), rates=rates)
        stride = 1 if len(values) <= 4096 else int(np.ceil(len(values)/1600))
        starts = np.arange(0, len(values), stride)
        widths = np.minimum(stride, len(values)-starts)
        display[key] = dict(steps=(starts+widths)*spacing, stride=stride,
                            values=(np.add.reduceat(values, starts, axis=0)/widths[:, None]).T)
    return display


def _tau(samples, thin):
    if len(samples) < 4:
        return np.full(samples.shape[2], np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        estimates = ensemble_autocorr_time(samples, thin, warn=False)
    return np.where(np.isfinite(estimates) & (estimates > 0), estimates, np.nan)


def _history_summary(chain, selected, walkers, thin, saved_tau, *, original_count=None):
    """Full-step traces from representative walkers; bounded quantile work."""
    count, used, ndim = chain.shape
    stops = np.unique(np.linspace(1, count, min(32, count), dtype=int))
    prefix = []
    for stop in stops:
        # Approximate prefix quantiles using at most 16k chronological draws.
        values = chain[:stop].reshape(-1, ndim)
        prefix.append(np.quantile(values[_indices(len(values), 16384)], [.16, .5, .84], axis=0))
    half = count//2
    tau_steps, taus, ess = [], [], []
    # Irregularly spaced samples are suitable for traces and histograms, not
    # ACF estimates. Only show the original, pre-subsampling estimate if saved.
    sparse = original_count is not None
    checkpoints = [count] if sparse else np.unique(
        np.linspace(min(count, max(4, count//5)), count, min(5, count), dtype=int))
    for stop in checkpoints:
        final = stop == count and saved_tau is not None
        if final:
            tau = np.asarray(saved_tau, float)
        else:
            tau = np.full(ndim, np.nan) if sparse else _tau(chain[:stop], thin)
        tau = np.where(np.isfinite(tau) & (tau > 0), tau, np.nan)
        tau_steps.append(selected[stop-1]+1)
        taus.append(tau)
        ess.append((original_count if sparse else stop)*thin*walkers/tau)
    indices = _indices(count, 500)
    traces = chain[indices, :min(used, 6)]
    params = []
    for j in range(ndim):
        tau = taus[-1][j]
        before = chain[:half, :, j].ravel()
        after = chain[count-half:, :, j].ravel()
        split = None
        shift = None
        if half:
            edges = np.histogram_bin_edges(chain[:, :, j], bins=36)
            split = dict(centers=(edges[1:]+edges[:-1])/2, width=edges[1]-edges[0],
                         early=np.histogram(before, edges)[0]/len(before),
                         late=np.histogram(after, edges)[0]/len(after))
            std = chain[:, :, j].std()
            if std > 0:
                shift = abs(np.median(after)-np.median(before))/std
        params.append(dict(tau=tau, ess=ess[-1][j], shift=shift, split=split,
                           short=bool(not np.isfinite(tau) or (original_count or count)*thin < 50*tau),
                           traces=traces[:, :, j].T, quantiles=np.asarray(prefix)[:, :, j].T,
                           taus=np.asarray(taus)[:, j], effective=np.asarray(ess)[:, j]))
    return dict(params=params, walkers=walkers, diagnostic_walkers=used, retained=count, sparse=sparse,
                trace_steps=selected[indices]+1, prefix_steps=selected[stops-1]+1,
                tau_steps=tau_steps, saved_tau=saved_tau is not None)


def _cold(result, group, n, sl, notes, replicas):
    dataset = group['chain']
    selected = np.arange(n)[sl]
    walkers, ndim = dataset.shape[1:]
    # Keep the entire time axis for the ACF. Read sparse walker slots in
    # contiguous slabs rather than asking h5py for a multi-GB fancy selection.
    used = min(walkers, 16, max(1, 5_000_000//(len(selected)*ndim)))
    slots = _indices(walkers, used)
    chain = np.empty((len(selected), used, ndim))
    block = max(1, 500_000//(walkers*ndim))
    for start in range(0, len(selected), block):
        rows = selected[start:start+block]
        chain[start:start+len(rows)] = dataset[rows[0]:rows[-1]+1:sl.step][:, slots]
    if not np.isfinite(chain).all():
        notes.append('Non-finite cold samples. Chain summaries omitted.')
        return None
    saved = result.history.get('autocorr_time')
    if (saved is not None and saved.ndim == 2 and saved.shape[1] == ndim
            and sl.step == result.metadata['thin']
            and sl.start+1-sl.step == result.metadata['discard']):
        saved = saved[0]
    else:
        saved = None
    info = result.storage_info
    steps = group['steps'][:] if info else None
    sparse = info and info['saved_draws'] < info['available_draws']
    out = _history_summary(chain, steps[selected]-1 if info else selected, walkers,
                           sl.step * (info['original_thin'] if info else 1), saved,
                           original_count=info['available_draws']//walkers if sparse else None)
    if replicas:
        out['_replicas'] = chain[:, :4].copy()
    out['slots'] = slots[:6]
    if 'log_like' in group:
        likelihood = group['log_like']
        if len(likelihood) >= n:
            indices = _indices(n, 600)
            values = np.stack([likelihood[i] for i in indices])
            if np.isfinite(values).all():
                out['likelihood'] = dict(steps=steps[indices] if info else indices+1, quantiles=np.quantile(
                    values, [.16, .5, .84], axis=1))
            else:
                notes.append('Non-finite cold log likelihoods. Trend omitted.')
    short = sum(p['short'] for p in out['params'])
    if short:
        notes.append(f'{short} of {ndim} parameters have undefined τ or less than 50τ of production.')
    if any(p['shift'] is not None and p['shift'] > .5 for p in out['params']):
        notes.append('A first-to-last half median shift exceeds 0.5 pooled standard deviations.')
    return out


def sampling_diagnostics(result, *, burnin=None, thin=None, replicas=False):
    """Summarise unfiltered cold samples, swap history and stored evidence series."""
    if result.metadata.get('engine') != 'reddemcee' or not result.has_chain:
        return dict(reason='Sampling diagnostics require a saved reddemcee chain.')
    notes = []
    backend = result.metadata.get('backend')
    source = (result.saveplace / 'restore' / 'backends' / f'{backend}_0.h5'
              if backend else result._snapshot)
    with h5py.File(source, 'r') as f:
        group = f['mcmc' if backend else 'cold']
        n = int(group.attrs.get('iteration', len(group['chain'])))
        selection = result._selection(n, burnin, thin)
        discard = selection.start + 1 - selection.step
        if result.metadata['storage'] == 'legacy' and not discard:
            notes.append('Legacy burn-in unknown. Diagnostics include all stored steps.')
        cold = _cold(result, group, n, selection, notes, replicas)
    if result.storage_info:
        info = result.storage_info
        if discard or selection.step != 1:
            notes.append('Additional selection applies to the compact cold sample only. '
                         'Temperature diagnostics use the original production window.')
        n, discard = info['original_steps'], info['original_discard']
        stride = info['original_thin']
        selection = slice(discard + stride - 1, n, stride)
        if info['omitted_history']:
            notes.append('Some temperature diagnostics were omitted to fit the storage budget.')
    ladder = _ladder(result.history, n, discard, notes)
    evidence = None
    if ladder:
        beta = result.history['betas']
        try:
            reduced = temperature_series(result)
            medians = reduced.get('median_log_like')
            if medians is not None and medians.shape == beta.shape:
                ladder['median_log_like'] = medians[:, ladder['steps']-1]
            if 'means' in reduced:
                evidence = evidence_summary(beta, reduced, selection)
            else:
                evidence = dict(reason='No saved hot likelihoods or compact evidence series.')
        except (OSError, KeyError, ValueError) as exc:
            evidence = dict(reason='Hot likelihoods unavailable or inconsistent: '+type(exc).__name__)
    if evidence:
        notes.extend(evidence.get('warnings', []))
        if 'reason' in evidence:
            notes.append(evidence['reason'])
    freeze = result.metadata.get('freeze_step')
    if freeze is not None and freeze > discard:
        notes.append('Configured adaptation extends beyond the selected burn-in.')
    reported = result.statistics.get('evidence')
    method = result.metadata.get('evidence_estimator')
    if evidence and evidence.get('path') and isinstance(reported, (list, tuple)) and len(reported) == 2:
        if method in ('ss', 'ti', 'TI+') and reported[1] is not None and np.isfinite(reported[1]):
            col = 1 if method == 'ss' else 2
            path = evidence['path']
            if len(path) >= 4 and abs(path[-1][col]-path[len(path)//2][col]) > reported[1]:
                notes.append('Second-half diagnostic drift exceeds the saved evidence uncertainty.')
    out = dict(steps=n, discard=discard, thin=selection.step, freeze=freeze, names=list(result.free_names),
               ladder=ladder, cold=cold, evidence=evidence, warnings=notes)
    if replicas and cold:
        out['_replicas'] = cold.pop('_replicas')
    return out


def rank_split_rhat(chains):
    """Rank-normalised split R-hat (bulk and folded) for independent runs.

    Compare corresponding walker slots across runs, NOT walkers in an ensemble
    against each other. Return one estimate per slot and parameter.
    """
    n = min(len(chain) for chain in chains)//2
    if len(chains) < 2 or n < 2:
        raise ValueError('Need at least two independent runs with four retained steps')
    split = np.stack([half for chain in chains for half in (chain[-2*n:-n], chain[-n:])])
    def estimate(values):
        flat = values.reshape(-1, *values.shape[2:])
        ranks = rankdata(flat, axis=0)
        z = ndtri((ranks-.375)/(len(flat)+.25)).reshape(values.shape)
        within = z.var(axis=1, ddof=1).mean(axis=0)
        between = z.mean(axis=1).var(axis=0, ddof=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.sqrt((n-1)/n + between/within)
    return np.fmax(estimate(split), estimate(abs(split-np.median(split, axis=(0,1)))))


def compare_replicates(entries, independent_runs):
    """Only compare runs the caller explicitly identifies as independent."""
    ids = {f'run_{int(i)}' for i in independent_runs}
    runs = [r for r in entries if r['name'] in ids]
    if len(ids) < 2 or len(runs) != len(ids):
        raise ValueError('independent_runs must identify at least two distinct runs in this report')
    for k in set.intersection(*[{m['k'] for m in run['models']} for run in runs]):
        models = [next(m for m in r['models'] if m['k'] == k) for r in runs]
        diagnostics = [m['sampling'] for m in models]
        if not all(d.get('cold') for d in diagnostics):
            continue
        if any(d['cold'].get('sparse') for d in diagnostics):
            for d in diagnostics:
                d['warnings'].append('Replicate R-hat omitted for subsampled chains.')
            continue
        def signature(m):
            priors = [[p.get(key) for key in ('name','prior','limits','prargs','fixed')]
                      for p in m['parameters'] if not p.get('derived')]
            return (m['target'], m['mode'], m['epoch'], m['mass'], (m['rv'] or {}).get('shared'),
                    (m['astro'] or {}).get('signature'), m['sampling']['names'], priors)
        seeds = [m['seed'] for m in models if m['seed'] is not None]
        if len(set(seeds)) != len(seeds) or any(signature(m) != signature(models[0]) for m in models[1:]):
            for d in diagnostics:
                d['warnings'].append('Replicate R-hat omitted: repeated seed or mismatched model, data or priors.')
            continue
        # Each row is a matched slot across separate sampler runs. Time order
        # and the original retained step spacing are preserved.
        slots = min(d['_replicas'].shape[1] for d in diagnostics)
        if min(len(d['_replicas']) for d in diagnostics) < 4:
            continue
        values = rank_split_rhat([d['_replicas'][:, :slots] for d in diagnostics])
        for d in diagnostics:
            d['replicates'] = sorted(ids)
            for p, column in zip(d['cold']['params'], values.T):
                p['rhat'] = np.max(column)
            if np.any(values > 1.01) or not np.isfinite(values).all():
                d['warnings'].append('Independent-run rank split R-hat exceeds 1.01 or is undefined.')
    for run in entries:
        for model in run['models']:
            model['sampling'].pop('_replicas', None)
