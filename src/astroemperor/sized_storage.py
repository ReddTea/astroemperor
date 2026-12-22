"""Budgeted posterior snapshots. Keep complete ensembles, not flattened fragments."""
import math
from numbers import Real
import re

import numpy as np

MB = 1_000_000


def size_budget(sim):
    """Return a byte cap, or None for an automatically sized posterior."""
    level = sim.result_storage
    if level == 'auto':
        return None
    if level == 'size':
        value = sim.result_storage_size
    else:
        match = re.fullmatch(r'\s*(\d+(?:\.\d*)?|\.\d+)\s*MB\s*', str(level), re.I)
        if not match:
            raise ValueError("result_storage must be light, standard, full, none, 'auto', "
                             "'size' or a budget such as '100 MB'")
        value = float(match[1])
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value * MB) or value * MB < 1):
        raise ValueError('result_storage_size must be a positive, finite number of MB')
    return int(value * MB)


def target_rows(n, walkers):
    # Raw draws are not ESS. Keep temporal coverage even for wide ensembles.
    return min(n, max(256, math.ceil(100_000 / walkers)))


def stratified_rows(n, count):
    """One reproducible uniform choice per equal-mass stratum, in time order."""
    if count == n:
        return np.arange(n)
    # Rotate the origin so rounding stratum widths cannot favour particular
    # rows. Disjoint integer strata guarantee sampling without replacement.
    edges = np.arange(count + 1, dtype=np.int64) * n // count
    rng = np.random.default_rng(0)
    return np.sort((rng.integers(edges[:-1], edges[1:]) + rng.integers(n)) % n)


def history_plan(sim, out, meta, histories, budget, reserve):
    """Reserve space for the posterior before selecting *complete* diagnostics."""
    beta = histories['betas']
    temperatures, steps = beta.shape
    costs = {name: values.nbytes + 2048 for name, values in histories.items()}
    if temperatures > 1 and sim.report_config.get('diagnostics', True):
        costs['median_log_like'] = beta.size * 8 + 4096
        if sim.switch_evidence:
            costs['evidence_series'] = (3 * temperatures - 2) * steps * 8 + 16384
    out.flush()
    fixed = out.id.get_filesize() + reserve
    suggested_overhead = fixed + sum(costs.values())
    keep = set(costs)
    if budget is not None:
        walkers = sim.engine_config['setup'][1]
        production = (steps - meta['discard']) // meta['thin']
        row = 8 * (1 + walkers * (2 + len(meta['free_names'])))
        available = budget - fixed
        # Protect at least a third for samples, up to the recommended count.
        available -= min(target_rows(production, walkers) * row, max(row, available // 3))
        for name, cost in costs.items():
            if cost > available or 'betas' not in keep:
                keep.remove(name)
            else:
                available -= cost
    return keep, sorted(costs.keys() - keep), suggested_overhead


def _median_check(meta, chain, rows):
    """Compare saved marginal medians to the original production summaries."""
    if meta['engine'] != 'reddemcee' or meta['settings'].get('cherry', {}).get('cherry'):
        return {}
    params = {p['name']: p for p in meta['parameters'] if not p.get('derived')}
    shifts = {}
    for j, name in enumerate(meta['free_names']):
        p = params[name]
        sigma, median = p.get('sigma'), p.get('value_median')
        if median is None or sigma is None or not np.isfinite(sigma) or sigma <= 0:
            continue
        # Advanced indexing creates a private one-column buffer, not a
        # second copy of the posterior. Never partition the live chain.
        kept = median if len(rows) == len(chain) else np.median(chain[rows, :, j], overwrite_input=True)
        shifts[name] = float(abs(kept - median) / sigma)
    if not shifts:
        return {}
    worst = max(shifts, key=shifts.get)
    return dict(max_median_shift_sigma=shifts[worst], worst_parameter=worst)


def save_posterior(out, meta, arrays, iterations, budget, reserve, omitted=(), suggested_overhead=0,
                   *, raw_backend=False, preselected=False):
    """Write unfiltered ensembles from the production arrays or a raw checkpoint."""
    thin, discard = int(meta['thin']), int(meta['discard'])
    n = (iterations - discard) // thin
    walkers = arrays['chain'].shape[1]
    required = iterations if raw_backend else n
    if preselected:
        if budget is not None or raw_backend or not meta['settings']['cherry']['cherry']:
            raise ValueError('Preselected rows require an automatic unfiltered snapshot')
        required = target_rows(n, walkers)
    if n < 1 or not walkers or any(a.shape[1] != walkers or len(a) < required
                                   for a in arrays.values()):
        raise ValueError('Cannot retain an empty or misaligned posterior')
    row_bytes = 8 + sum(a.dtype.itemsize * math.prod(a.shape[1:]) for a in arrays.values())
    out.flush()
    overhead = out.id.get_filesize() + reserve
    target = target_rows(n, walkers)
    suggested = math.ceil((max(overhead, suggested_overhead) + target * row_bytes) / MB)
    count = target if budget is None else min(n, (budget - overhead) // row_bytes)
    if count < 1:
        raise ValueError('result_storage_size cannot fit the model and one posterior ensemble; '
                         f'try {suggested} MB or result_storage="auto".')
    rows = stratified_rows(n, count)
    cold = out.create_group('cold')
    cold.attrs['iteration'] = count
    # One-based sampler steps. The stored arrays have already been windowed.
    steps = discard + (rows + 1) * thin
    cold['steps'] = steps
    indices = steps - 1 if raw_backend else rows
    if preselected:
        indices = np.arange(count)
    block = max(1, 8 * MB // row_bytes)
    for name, values in arrays.items():
        saved = cold.create_dataset(name, (count, *values.shape[1:]), dtype=values.dtype)
        i = 0
        while i < count:
            if raw_backend:
                # Coalesce reads into contiguous bounded HDF slabs, including
                # when thinning skipped most of a checkpoint's rows.
                start = indices[i]
                end = np.searchsorted(indices, start + block)
                slab = values[start:indices[end-1]+1]
                saved[i:end] = slab[indices[i:end]-start]
            else:
                end = min(i + block, count)
                saved[i:end] = values[indices[i:end]]
            i = end
    meta.update(discard=0, thin=1, retention=dict(
        budget_bytes=budget, suggested_mb=suggested, target_draws=target * walkers,
        available_draws=n * walkers, saved_draws=count * walkers, walkers=walkers,
        original_steps=iterations, original_discard=discard, original_thin=thin,
        method='stratified ensembles', seed=0, omitted_history=list(omitted),
        **_median_check(meta, arrays['chain'], rows)))
