"""Optional numerical stellar-activity screening; NumPy is the only dependency.

Independent instrument intercepts are fitted at every GLS frequency. Analytical
FAPs are conditional white-noise screening statistics, never probabilities of
planetary origin. No catalogue requests, plotting imports, or sampler calls occur.
"""

from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

DEFAULT_CONFIG = {
    'period_min': 1.1,
    'period_max': 20000.0,
    'samples_per_peak': 5.0,
    'max_frequencies': 20000,
    'significance_threshold': 0.01,
    'seed': 0,
    'max_candidates': 8,
    'min_points': 5,
    'window_max_frequency': 2.1,
    'window_min_resolution_multiple': 1.0,
    'max_window_peaks': 5,
    'max_window_frequencies': 20000,
    'rotation_harmonics': [1, 2, 3, 4],
    'match_resolution_factor': 1.0,
    'match_uncertainty_factor': 1.0,
    'partial_cycle_fraction': 0.8,
    'alias_max_candidates': 3,
    'alias_max_window_peaks': 3,
    'alias_max_comparisons': 24,
    'alias_pattern_max_peaks': 8,
    'season_gap_days': 120.0,
    'season_boundaries': None,
    'correlation_min_points': 5,
    'correlation_bootstraps': 0,
    'correlation_block_length': None,
    'max_bootstraps': 1000,
    'lag_enabled': False,
    'lag_centers_days': [-20.0, -10.0, 0.0, 10.0, 20.0],
    'lag_bin_width_days': 2.0,
    'lag_min_pairs': 20,
    'lag_max_pairs': 20000,
}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _config(config):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    if not (0 < float(cfg['period_min']) < float(cfg['period_max']) < np.inf):
        raise ValueError('period bounds must be positive, finite and increasing')
    if float(cfg['samples_per_peak']) <= 0 or int(cfg['max_frequencies']) < 3:
        raise ValueError('samples_per_peak must be positive and max_frequencies >= 3')
    if not 0 < float(cfg['significance_threshold']) < 1:
        raise ValueError('significance_threshold must lie between zero and one')
    for key in (
        'max_candidates',
        'max_window_peaks',
        'max_window_frequencies',
        'min_points',
        'alias_max_candidates',
        'alias_max_window_peaks',
        'alias_max_comparisons',
        'alias_pattern_max_peaks',
        'correlation_min_points',
        'correlation_bootstraps',
        'max_bootstraps',
        'lag_min_pairs',
        'lag_max_pairs',
    ):
        if int(cfg[key]) < 0:
            raise ValueError(key + ' must be nonnegative')
    if cfg['window_max_frequency'] < 2.0:
        raise ValueError('window_max_frequency must cover daily sampling (>=2/day)')
    if int(cfg['max_window_frequencies']) < 5:
        raise ValueError(
            'max_window_frequencies must be >=5 to retain search endpoints and daily anchors'
        )
    if (
        not np.isfinite(cfg['window_min_resolution_multiple'])
        or cfg['window_min_resolution_multiple'] < 0
    ):
        raise ValueError('window_min_resolution_multiple must be finite and nonnegative')
    for key in (
        'match_resolution_factor',
        'match_uncertainty_factor',
        'season_gap_days',
        'lag_bin_width_days',
    ):
        if float(cfg[key]) <= 0:
            raise ValueError(key + ' must be positive')
    return cfg


def _arrays(time, values, errors=None, instruments=None, available=None):
    t = np.asarray(time, float)
    y = np.asarray(values, float)
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError('times and values must be equal-length one-dimensional arrays')
    g = np.zeros(len(t), int) if instruments is None else np.asarray(instruments)
    if g.shape != t.shape:
        raise ValueError('instrument labels must match observations')
    valid = np.isfinite(t) & np.isfinite(y)
    if available is not None:
        valid &= np.asarray(available, bool)
    e = None if errors is None else np.asarray(errors, float)
    if e is not None and e.shape != t.shape:
        raise ValueError('errors must match observations')
    weighted = e is not None and bool(np.any(np.isfinite(e) & (e > 0) & valid))
    # Partial errors select available weighted observations; absent errors do not
    # become fabricated physical errors. Completely absent errors use unit weights.
    if weighted:
        valid &= np.isfinite(e) & (e > 0)
    return (
        t[valid],
        y[valid],
        e[valid] if weighted else np.ones(valid.sum()),
        g[valid],
        valid,
        weighted,
    )


def frequency_grid(time, config=None, maximum_frequency=None, maximum_count=None):
    """Uniform frequency sampling at 1/(baseline*samples_per_peak), with work cap."""
    cfg = _config(config)
    t = np.asarray(time, float)
    t = t[np.isfinite(t)]
    baseline = float(np.ptp(t)) if len(t) else 0.0
    lo = 1.0 / cfg['period_max']
    hi = float(maximum_frequency or 1.0 / cfg['period_min'])
    desired = max(3, int(np.ceil((hi - lo) * baseline * cfg['samples_per_peak'])) + 1)
    count = min(desired, int(maximum_count or cfg['max_frequencies']))
    if count < 3:
        raise ValueError('frequency grid requires at least three evaluations')
    frequencies = np.linspace(lo, hi, count)
    return frequencies, {
        'baseline_days': baseline,
        'desired_frequency_count': desired,
        'frequency_count': count,
        'grid_capped': desired > count,
        'frequency_step': float(frequencies[1] - frequencies[0]),
        'searched_frequency_range': [lo, hi],
    }


def _demean_groups(values, weights, groups):
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    out = values.copy()
    for group in np.unique(groups):
        mask = groups == group
        out[mask] -= np.sum(weights[mask, None] * out[mask], axis=0) / weights[mask].sum()
    return out


def _gls_power(t, y, error, groups, frequencies):
    """Frisch-Waugh-Lovell GLS; nuisance means are refitted, not merely subtracted."""
    scale = np.max(1.0 / error**2)
    w = (1.0 / error**2) / scale
    centered = _demean_groups(y, w, groups)[:, 0]
    chi0 = float(np.sum(w * centered**2))
    powers, delta, rank_ok = [], [], []
    for start in range(0, len(frequencies), 128):
        fs = frequencies[start : start + 128]
        angle = 2.0 * np.pi * np.outer(t - t.min(), fs)
        s = _demean_groups(np.sin(angle), w, groups)
        c = _demean_groups(np.cos(angle), w, groups)
        ss = np.sum(w[:, None] * s * s, axis=0)
        cc = np.sum(w[:, None] * c * c, axis=0)
        sc = np.sum(w[:, None] * s * c, axis=0)
        ys = np.sum((w * centered)[:, None] * s, axis=0)
        yc = np.sum((w * centered)[:, None] * c, axis=0)
        det = ss * cc - sc * sc
        ok = det > np.maximum(ss * cc, np.finfo(float).tiny) * 1.0e-12
        improvement = np.zeros(len(fs))
        improvement[ok] = (
            cc[ok] * ys[ok] ** 2 + ss[ok] * yc[ok] ** 2 - 2.0 * sc[ok] * ys[ok] * yc[ok]
        ) / det[ok]
        improvement = np.clip(improvement, 0.0, chi0)
        powers.extend((improvement / chi0 if chi0 > 0 else improvement).tolist())
        delta.extend((improvement * scale).tolist())
        rank_ok.extend(ok.tolist())
    return np.asarray(powers), np.asarray(delta), np.asarray(rank_ok)


def _peak_positions(power, maximum):
    power = np.asarray(power)
    if len(power) < 3 or maximum <= 0:
        return []
    peaks = np.flatnonzero((power[1:-1] >= power[:-2]) & (power[1:-1] > power[2:])) + 1
    ends = ([0] if power[0] > power[1] else []) + (
        [len(power) - 1] if power[-1] > power[-2] else []
    )
    peaks = np.concatenate((peaks, np.asarray(ends, int)))
    return sorted(peaks.tolist(), key=lambda i: (-power[i], i))[: int(maximum)]


def periodogram(
    time,
    values,
    errors=None,
    instruments=None,
    config=None,
    series_id='rv',
    kind='rv',
    instrument='combined',
    index_id=None,
    available=None,
    frequencies=None,
):
    """Compute floating-offset GLS without plotting.

    FAP=min(1,M*exp(-delta_chi2/2)) is a conservative union bound over M fixed
    evaluated frequencies. At a fixed frequency the two extra linear sinusoid
    coefficients have chi-square(2) likelihood improvement under independent
    Gaussian noise with known errors and instrument means. Correlated noise,
    estimated jitter, and fitted-model uncertainty are not calibrated.
    """
    cfg = _config(config)
    t, y, e, g, mask, weighted = _arrays(time, values, errors, instruments, available)
    baseline = float(np.ptp(t)) if len(t) else 0.0
    result = {
        'id': series_id,
        'kind': kind,
        'instrument': instrument,
        'index_id': index_id,
        'observation_count': int(len(t)),
        'input_count': len(mask),
        'excluded_count': int((~mask).sum()),
        'availability_mask': mask.tolist(),
        'uncertainty_treatment': 'supplied_positive_errors' if weighted else 'unweighted',
        'baseline_days': baseline,
        'frequencies': [],
        'periods': [],
        'powers': [],
        'candidates': [],
        'fap_method': None,
        'fap_null_assumptions': None,
        'limitations': [],
        'skipped_reason': None,
    }
    if len(t) < max(int(cfg['min_points']), len(np.unique(g)) + 3):
        result['skipped_reason'] = 'insufficient_valid_observations'
        return result
    if baseline <= 0:
        result['skipped_reason'] = 'zero_observing_baseline'
        return result
    centered = _demean_groups(y, np.ones(len(y)), g)[:, 0]
    if np.ptp(centered) <= 10.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(y)))):
        result['skipped_reason'] = 'constant_within_instruments'
        return result
    if frequencies is None:
        frequencies, metadata = frequency_grid(t, cfg)
        result.update(metadata)
    else:
        frequencies = np.asarray(frequencies, float)
        if not len(frequencies) or not np.all(np.isfinite(frequencies) & (frequencies > 0)):
            raise ValueError('frequencies must be finite and positive')
        result.update(
            {
                'frequency_count': len(frequencies),
                'grid_capped': False,
                'searched_frequency_range': [float(min(frequencies)), float(max(frequencies))],
            }
        )
    powers, delta, rank_ok = _gls_power(t, y, e, g, frequencies)
    faps = np.minimum(1.0, len(frequencies) * np.exp(-0.5 * delta)) if weighted else None
    if weighted:
        result['fap_method'] = 'known_gaussian_errors_chi2_2_bonferroni_grid'
        result['fap_null_assumptions'] = (
            'Independent white Gaussian observations; known supplied errors; constant independent instrument means; fixed frequency grid. Conditional screening union bound, never probability of planetary origin.'
        )
    else:
        result['limitations'].append(
            'FAP unavailable: no usable measurement uncertainties supplied.'
        )
    if kind == 'residual':
        result['limitations'].append(
            'Residual screening conditions on the fitted model; fitted-parameter and GP uncertainty are not calibrated.'
        )
    if result['grid_capped']:
        result['limitations'].append(
            'Work cap coarsened the baseline-resolving grid; narrow peaks may be missed.'
        )
    if np.any(~rank_ok):
        result['limitations'].append(
            'Rank-deficient sinusoid frequencies assigned zero power and no FAP.'
        )
    result.update(
        {
            'frequencies': frequencies.tolist(),
            'periods': (1.0 / frequencies).tolist(),
            'powers': powers.tolist(),
            'faps': (
                [float(value) if good else None for value, good in zip(faps, rank_ok)]
                if faps is not None
                else None
            ),
        }
    )
    for rank, position in enumerate(_peak_positions(powers, cfg['max_candidates']), 1):
        f = float(frequencies[position])
        p = 1.0 / f
        fap = float(faps[position]) if faps is not None and rank_ok[position] else None
        poor = bool(p >= cfg['partial_cycle_fraction'] * baseline)
        result['candidates'].append(
            {
                'id': '%s:peak%d' % (series_id, rank),
                'rank': rank,
                'period': p,
                'frequency': f,
                'power': float(powers[position]),
                'fap': fap,
                'significant': fap is not None and fap <= cfg['significance_threshold'],
                'period_uncertainty': None,
                'frequency_uncertainty': None,
                'frequency_resolution': 1.0 / baseline,
                'poorly_resolved': poor,
                'at_search_boundary': position in (0, len(powers) - 1),
                'resolution_limitation': 'partial_cycle_or_baseline_comparable' if poor else None,
            }
        )
    return result


def sinusoidal_fit(time, values, errors, period, instruments=None):
    """Fit y=offset+A*sin(2*pi*(t-reference_time)/period+phase); period in days.

    Amplitude inherits values' units, m/s for RV. Returns independent offsets and
    predicted values for valid rows only, with the original-row availability mask.
    """
    if not np.isfinite(period) or period <= 0:
        raise ValueError('sinusoid period must be positive and finite')
    t, y, e, g, mask, weighted = _arrays(time, values, errors, instruments)
    unique = np.unique(g)
    if len(t) < len(unique) + 3:
        return {'skipped_reason': 'insufficient_valid_observations'}
    reference = float(t.min())
    angle = 2.0 * np.pi * (t - reference) / float(period)
    design = np.column_stack(
        [np.sin(angle), np.cos(angle)] + [(g == value).astype(float) for value in unique]
    )
    fit, _, rank, _ = np.linalg.lstsq(design / e[:, None], y / e, rcond=None)
    if rank < design.shape[1]:
        return {'skipped_reason': 'rank_deficient_sinusoid'}
    predicted = design @ fit
    return _json_safe(
        {
            'period': float(period),
            'amplitude': float(np.hypot(fit[0], fit[1])),
            'phase': float(np.arctan2(fit[1], fit[0])),
            'reference_time': reference,
            'sin_coefficient': float(fit[0]),
            'cos_coefficient': float(fit[1]),
            'offsets': {str(value): float(offset) for value, offset in zip(unique, fit[2:])},
            'predicted': predicted,
            'availability_mask': mask,
            'chi_squared': float(np.sum(((y - predicted) / e) ** 2)),
            'uncertainty_treatment': 'supplied_positive_errors' if weighted else 'unweighted',
            'skipped_reason': None,
        }
    )


def spectral_window(time, config=None, series_id='window', instrument='combined'):
    """Unweighted |mean(exp(2*pi*i*f*t))|^2; daily frequencies included explicitly."""
    cfg = _config(config)
    t = np.asarray(time, float)
    t = t[np.isfinite(t)]
    result = {
        'id': series_id,
        'instrument': instrument,
        'frequencies': [],
        'periods': [],
        'powers': [],
        'candidates': [],
        'observation_count': len(t),
        'fap_method': None,
        'limitations': [],
        'skipped_reason': None,
    }
    if len(t) < 3 or np.ptp(t) <= 0:
        result['skipped_reason'] = 'insufficient_distinct_timestamps'
        return result
    # Reserve two work slots for exact daily anchors while preserving the search
    # endpoints. A narrow daily peak cannot disappear because a capped grid
    # missed its center, and the configured evaluation cap remains strict.
    f, metadata = frequency_grid(
        t, cfg, cfg['window_max_frequency'], cfg['max_window_frequencies'] - 2
    )
    result.update(metadata)
    f = np.sort(np.unique(np.r_[f, 1.0, 2.0]))
    result['frequency_count'] = len(f)
    powers = []
    for start in range(0, len(f), 128):
        a = 2.0 * np.pi * np.outer(t - t.min(), f[start : start + 128])
        powers.extend((np.mean(np.cos(a), axis=0) ** 2 + np.mean(np.sin(a), axis=0) ** 2).tolist())
    powers = np.asarray(powers)
    result.update(
        {'frequencies': f.tolist(), 'periods': (1.0 / f).tolist(), 'powers': powers.tolist()}
    )
    for rank, position in enumerate(_peak_positions(powers, cfg['max_window_peaks']), 1):
        main_lobe = bool(f[position] < cfg['window_min_resolution_multiple'] / np.ptp(t))
        result['candidates'].append(
            {
                'id': '%s:peak%d' % (series_id, rank),
                'period': float(1.0 / f[position]),
                'frequency': float(f[position]),
                'power': float(powers[position]),
                'fap': None,
                'frequency_uncertainty': None,
                'frequency_resolution': float(1.0 / np.ptp(t)),
                'main_lobe': main_lobe,
                'poorly_resolved': main_lobe,
                'alias_eligible': not main_lobe,
                'resolution_limitation': (
                    'Window main-lobe or unresolved frequency below configured multiple of 1/baseline; excluded as an alias parent.'
                    if main_lobe
                    else None
                ),
            }
        )
    if metadata['grid_capped']:
        result['limitations'].append(
            'Window grid coarsened by work cap; very narrow sampling peaks may be missed.'
        )
    return result


def _window_alias_peaks(window, cfg):
    """Ranked resolved window peaks; the DC main lobe is never a useful alias."""
    eligible = []
    for peak in window['candidates']:
        baseline = window.get('baseline_days')
        resolution = (
            1.0 / baseline
            if baseline is not None and baseline > 0
            else peak.get('frequency_resolution', 0.0)
        )
        if peak['frequency'] >= cfg['window_min_resolution_multiple'] * resolution:
            eligible.append(peak)
    return eligible[: cfg['alias_max_window_peaks']]


def _stellar_quantity(stellar, names):
    stellar = (stellar or {}).get('fields', stellar or {})
    for name in names:
        entry = (stellar or {}).get(name)
        value = entry.get('value') if isinstance(entry, dict) else entry
        uncertainty = entry.get('uncertainty') if isinstance(entry, dict) else None
        try:
            value = float(value)
            if np.isfinite(value) and value > 0:
                error = float(uncertainty) if uncertainty is not None else None
                return value, (
                    error if error is not None and np.isfinite(error) and error >= 0 else None
                )
        except (ValueError, TypeError):
            pass
    return None, None


def _frequency_match(a, b, baseline, cfg):
    def uncertainty(candidate):
        if candidate.get('frequency_uncertainty') is not None:
            return abs(float(candidate['frequency_uncertainty']))
        p = candidate.get('period', candidate.get('Period'))
        e = candidate.get('period_uncertainty')
        return abs(float(e) / float(p) ** 2) if e is not None and p else 0.0

    # A short instrument's peaks remain less resolved than the combined data.
    # Use the coarser Fourier resolution of the actual two series; the overall
    # baseline is only a fallback for independent catalogue quantities.
    resolutions = [1.0 / baseline]
    for candidate in (a, b):
        resolution = candidate.get('frequency_resolution')
        if resolution is not None and np.isfinite(resolution) and resolution > 0:
            resolutions.append(float(resolution))
    tolerance = cfg['match_resolution_factor'] * max(resolutions) + cfg[
        'match_uncertainty_factor'
    ] * np.hypot(uncertainty(a), uncertainty(b))
    distance = abs(float(a['frequency']) - float(b['frequency']))
    return distance <= tolerance, float(tolerance), float(distance)


def suspect_periods(periodograms, windows, stellar=None, config=None):
    cfg = _config(config)
    ordered = sorted(periodograms, key=lambda pg: pg['instrument'] != 'combined')
    rvs = [(pg, p) for pg in ordered if pg['kind'] in ('rv', 'residual') for p in pg['candidates']]
    baseline = max([pg.get('baseline_days', 0.0) for pg in periodograms] + [0.0])
    if baseline <= 0:
        return []
    rows = []
    rotation, rotation_err = _stellar_quantity(
        stellar, ('rotation_period', 'rotation_period_days', 'prot', 'P_rot')
    )
    cycle, cycle_err = _stellar_quantity(
        stellar, ('magnetic_cycle_period', 'magnetic_cycle_period_days', 'cycle_period', 'pcycle')
    )

    def append(
        period,
        origin,
        identifier,
        instrument=None,
        index_id=None,
        fap=None,
        power=None,
        error=None,
        classification='unknown',
        parent=None,
        window_frequency=None,
        parent_period=None,
        fundamental_period=None,
        frequency_resolution=None,
    ):
        row = {
            'Period': float(period),
            'Origin': origin,
            'FAP': fap,
            'Matches RV': False,
            'id': identifier,
            'instrument': instrument,
            'index_id': index_id,
            'frequency': float(1.0 / period),
            'power': power,
            'period_uncertainty': error,
            'frequency_uncertainty': error / period**2 if error is not None else None,
            'frequency_resolution': frequency_resolution,
            'matched_rv_candidate_ids': [],
            'classification': classification,
            'parent_signal_id': parent,
            'parent_period': parent_period,
            'fundamental_period': fundamental_period,
            'window_frequency': window_frequency,
            'match_reason': None,
            'resolution_limitations': [],
            'matches': [],
        }
        for pg, rv in rvs:
            if instrument not in (None, 'combined') and pg['instrument'] not in (
                instrument,
                'combined',
            ):
                continue
            matched, tolerance, separation = _frequency_match(row, rv, baseline, cfg)
            if matched:
                row['matched_rv_candidate_ids'].append(rv['id'])
                row['matches'].append(
                    {
                        'rv_candidate_id': rv['id'],
                        'frequency_tolerance': tolerance,
                        'frequency_separation': separation,
                    }
                )
                if rv.get('poorly_resolved'):
                    row['resolution_limitations'].append(
                        'Matched RV candidate is baseline-comparable or partial-cycle.'
                    )
        row['Matches RV'] = bool(row['matched_rv_candidate_ids'])
        if row['Matches RV']:
            row['match_reason'] = (
                'Frequency separation within resolution_factor*coarser_relevant_Fourier_resolution + uncertainty_factor*quadrature_frequency_uncertainty.'
            )
        rows.append(row)
        return row

    for window in windows:
        for peak in window['candidates']:
            row = append(
                peak['period'],
                'sampling_window',
                peak['id'],
                window['instrument'],
                power=peak['power'],
                frequency_resolution=peak.get('frequency_resolution'),
            )
            row['main_lobe'] = bool(peak.get('main_lobe', False))
            row['poorly_resolved'] = bool(peak.get('poorly_resolved', False))
            row['alias_eligible'] = bool(peak.get('alias_eligible', True))
            if peak.get('resolution_limitation'):
                row['resolution_limitations'].append(peak['resolution_limitation'])
    if rotation:
        for harmonic in cfg['rotation_harmonics']:
            if float(harmonic) > 0:
                append(
                    rotation / float(harmonic),
                    'stellar_rotation_harmonic_%s' % harmonic,
                    'stellar:rotation:%s' % harmonic,
                    error=rotation_err / float(harmonic) if rotation_err is not None else None,
                    classification='possible_rotation',
                    fundamental_period=rotation,
                )
    if cycle:
        append(
            cycle,
            'stellar_magnetic_cycle',
            'stellar:magnetic_cycle',
            error=cycle_err,
            classification='possible_magnetic_cycle',
            fundamental_period=cycle,
        )
    for pg in periodograms:
        if pg['kind'] != 'activity':
            continue
        for peak in pg['candidates']:
            if not peak['significant']:
                continue
            associations = [
                row['classification']
                for row in rows
                if row['classification'] != 'unknown'
                and row['Origin'].startswith('stellar_')
                and _frequency_match(peak, row, baseline, cfg)[0]
            ]
            label = associations[0] if len(set(associations)) == 1 else 'unknown'
            append(
                peak['period'],
                'activity_index',
                peak['id'],
                pg['instrument'],
                pg['index_id'],
                peak['fap'],
                peak['power'],
                peak.get('period_uncertainty'),
                label,
                frequency_resolution=peak.get('frequency_resolution'),
                fundamental_period=(
                    rotation
                    if label == 'possible_rotation'
                    else cycle if label == 'possible_magnetic_cycle' else None
                ),
            )
    count = 0
    for pg, peak in rvs:
        if peak['rank'] > cfg['alias_max_candidates']:
            continue
        for window in (w for w in windows if w['instrument'] == pg['instrument']):
            for wp in _window_alias_peaks(window, cfg):
                for sign in (-1.0, 1.0):
                    f = abs(peak['frequency'] + sign * wp['frequency'])
                    if f > 0 and count < cfg['alias_max_comparisons']:
                        append(
                            1.0 / f,
                            'sampling_alias',
                            'alias:%s:%s:%s' % (peak['id'], wp['id'], int(sign)),
                            pg['instrument'],
                            parent=peak['id'],
                            window_frequency=wp['frequency'],
                            parent_period=peak['period'],
                            frequency_resolution=max(
                                peak.get('frequency_resolution', 1.0 / baseline),
                                wp.get('frequency_resolution', 1.0 / baseline),
                            ),
                        )
                        count += 1
    return rows


def _seasons(time, cfg):
    order = np.argsort(time, kind='stable')
    if cfg.get('season_boundaries') is not None:
        return np.digitize(time, np.asarray(cfg['season_boundaries'], float))
    seasons = np.zeros(len(time), int)
    if len(order):
        seasons[order] = np.cumsum(np.r_[False, np.diff(time[order]) > cfg['season_gap_days']])
    return seasons


def _pearson(x, y):
    if len(x) < 3 or np.std(x) <= np.finfo(float).eps or np.std(y) <= np.finfo(float).eps:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _linear_adjust(t, y, errors):
    x = np.column_stack([np.ones(len(t)), t - np.mean(t)])
    w = np.ones(len(t)) if errors is None else 1.0 / errors
    return y - x @ np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]


def _block_null_pvalue(x, y, seasons, observed, cfg, rng):
    count = min(int(cfg['correlation_bootstraps']), int(cfg['max_bootstraps']))
    length = int(cfg['correlation_block_length'] or max(2, np.ceil(np.sqrt(len(x)))))
    groups = [np.flatnonzero(seasons == value) for value in np.unique(seasons)]
    if count <= 0 or any(len(g) < max(4, 2 * length) for g in groups):
        return None, {
            'replicates': 0,
            'block_length': length,
            'skipped_reason': 'disabled_or_insufficient_within_season_blocks',
        }
    exceed = 0
    valid = 0
    for _ in range(count):
        simulated = np.empty(len(y))
        for g in groups:
            starts = rng.integers(0, len(g), int(np.ceil(len(g) / length)))
            positions = np.concatenate([(start + np.arange(length)) % len(g) for start in starts])[
                : len(g)
            ]
            simulated[g] = y[g[positions]]
        coefficient = _pearson(x, simulated)
        if coefficient is not None:
            valid += 1
            exceed += abs(coefficient) >= abs(observed)
    return ((exceed + 1.0) / (valid + 1.0) if valid else None), {
        'replicates': valid,
        'block_length': length,
        'null_assumptions': 'Independent RV/index association; locally stationary index within season; circular moving-block resampling. Approximate screening sensitive to block length.',
    }


def correlations(instruments, config=None, rv_override=None, stage='pre'):
    """Descriptive paired Pearson before/after separate common linear-time fits.

    Complete positive errors weight separate trend fits, not Pearson coefficients.
    Optional p values use bounded within-season moving-block index null resampling.
    """
    cfg = _config(config)
    rng = np.random.default_rng(cfg['seed'])
    rows = []
    lags = []
    for record in instruments:
        ident = record['instrument']
        t = np.asarray(record['time'], float)
        rv = np.asarray((rv_override or {}).get(ident, record['rv']), float)
        re = np.asarray(record['rv_error'], float)
        for index in record.get('indices', []):
            y = np.asarray(index['values'], float)
            valid = np.isfinite(t) & np.isfinite(rv) & np.isfinite(y)
            if record.get('rv_available') is not None:
                valid &= np.asarray(record['rv_available'], bool)
            if index.get('available') is not None:
                valid &= np.asarray(index['available'], bool)
            order = np.flatnonzero(valid)
            order = order[np.argsort(t[order], kind='stable')]
            tv, xv, yv = t[order], rv[order], y[order]
            seasons = _seasons(tv, cfg)
            ie = (
                np.asarray(index['errors'], float)[order]
                if index.get('errors') is not None
                else None
            )
            er = re[order]
            er = er if np.all(np.isfinite(er) & (er > 0)) else None
            ei = ie if ie is not None and np.all(np.isfinite(ie) & (ie > 0)) else None
            subsets = [('all', np.ones(len(tv), bool))] + [
                ('season_%s' % s, seasons == s) for s in np.unique(seasons)
            ]
            for season, mask in subsets:
                for adjustment in ('raw', 'linear_time_detrended'):
                    a, b = xv[mask], yv[mask]
                    row = {
                        'instrument': ident,
                        'index_id': index['id'],
                        'stage': stage,
                        'season': season,
                        'adjustment': adjustment,
                        'sample_count': int(mask.sum()),
                        'method': 'Pearson',
                        'coefficient': None,
                        'pvalue': None,
                        'significance_method': 'descriptive_only',
                        'uncertainty_treatment': 'Unweighted paired Pearson; complete positive errors weight separate linear-time trend fits.',
                        'skipped_reason': None,
                    }
                    if len(a) < cfg['correlation_min_points']:
                        row['skipped_reason'] = 'insufficient_paired_observations'
                        rows.append(row)
                        continue
                    if adjustment != 'raw':
                        a = _linear_adjust(tv[mask], a, er[mask] if er is not None else None)
                        b = _linear_adjust(tv[mask], b, ei[mask] if ei is not None else None)
                    coefficient = _pearson(a, b)
                    row['coefficient'] = coefficient
                    if coefficient is None:
                        row['skipped_reason'] = 'constant_or_invalid_paired_series'
                    else:
                        pvalue, details = _block_null_pvalue(
                            a, b, seasons[mask], coefficient, cfg, rng
                        )
                        row['pvalue'] = pvalue
                        row['resampling'] = details
                        if pvalue is not None:
                            row['significance_method'] = 'within_season_circular_moving_block_null'
                    rows.append(row)
            if cfg['lag_enabled']:
                for lag in cfg['lag_centers_days']:
                    aa, bb, differences = [], [], []
                    truncated = False
                    for season in np.unique(seasons):
                        ids = np.flatnonzero(seasons == season)
                        tt = tv[ids]
                        for i in ids:
                            lo = np.searchsorted(
                                tt, tv[i] + lag - cfg['lag_bin_width_days'] / 2, side='left'
                            )
                            hi = np.searchsorted(
                                tt, tv[i] + lag + cfg['lag_bin_width_days'] / 2, side='right'
                            )
                            js = ids[lo:hi]
                            remaining = cfg['lag_max_pairs'] - len(aa)
                            if len(js) > remaining:
                                js = js[:remaining]
                                truncated = True
                            aa.extend([xv[i]] * len(js))
                            bb.extend(yv[js])
                            differences.extend(tv[js] - tv[i])
                            if len(aa) >= cfg['lag_max_pairs']:
                                truncated = True
                                break
                        if truncated:
                            break
                    enough = len(aa) >= cfg['lag_min_pairs']
                    lags.append(
                        {
                            'instrument': ident,
                            'index_id': index['id'],
                            'stage': stage,
                            'lag_center_days': lag,
                            'bin_width_days': cfg['lag_bin_width_days'],
                            'lag_sign_convention': 'positive means activity measured after RV',
                            'pair_count': len(aa),
                            'coefficient': _pearson(aa, bb) if enough else None,
                            'actual_mean_time_difference_days': (
                                float(np.mean(differences)) if differences else None
                            ),
                            'pvalue': None,
                            'method': 'descriptive_actual_time_pairs_within_instrument_and_season',
                            'truncated': truncated,
                            'skipped_reason': None if enough else 'insufficient_time_pairs',
                            'limitations': 'Repeated pairs are dependent; best lag has no calibrated significance. No interpolation.',
                        }
                    )
    return rows, lags


def _alias_diagnostics(periodograms, windows, series_inputs, cfg):
    comparisons = []
    for pg in sorted(periodograms, key=lambda p: p['instrument'] != 'combined'):
        if pg['kind'] not in ('rv', 'residual') or pg['skipped_reason']:
            continue
        t, y, e, g = series_inputs[pg['id']]
        observed = pg['candidates'][: cfg['alias_pattern_max_peaks']]
        if not observed:
            continue
        target_f = np.asarray([p['frequency'] for p in observed])
        for parent in pg['candidates'][: cfg['alias_max_candidates']]:
            fit = sinusoidal_fit(t, y, e, parent['period'], g)
            if fit.get('skipped_reason'):
                continue
            mask = np.asarray(fit['availability_mask'], bool)
            predicted = np.asarray(fit['predicted'], float)
            synthetic = periodogram(
                np.asarray(t)[mask],
                predicted,
                np.asarray(e)[mask],
                np.asarray(g)[mask],
                cfg,
                frequencies=target_f,
            )
            op = np.asarray([p['power'] for p in observed])
            sp = np.asarray(synthetic['powers'])
            if len(sp) != len(op):
                continue
            denominator = np.linalg.norm(op) * np.linalg.norm(sp)
            similarity = float(np.dot(op, sp) / denominator) if denominator else None
            for window in (w for w in windows if w['instrument'] == pg['instrument']):
                for wp in _window_alias_peaks(window, cfg):
                    for sign in (-1, 1):
                        if len(comparisons) >= cfg['alias_max_comparisons']:
                            return comparisons
                        af = abs(parent['frequency'] + sign * wp['frequency'])
                        if af <= 0 or af < min(pg['frequencies']) or af > max(pg['frequencies']):
                            continue
                        actual = sinusoidal_fit(t, y, e, 1.0 / af, g)
                        synthetic_fit = sinusoidal_fit(
                            np.asarray(t)[mask],
                            predicted,
                            np.asarray(e)[mask],
                            1.0 / af,
                            np.asarray(g)[mask],
                        )
                        difference = None
                        if not actual.get('skipped_reason') and not synthetic_fit.get(
                            'skipped_reason'
                        ):
                            difference = float(
                                abs(
                                    np.angle(
                                        np.exp(1j * (actual['phase'] - synthetic_fit['phase']))
                                    )
                                )
                            )
                        comparisons.append(
                            {
                                'parent_candidate_id': parent['id'],
                                'instrument': pg['instrument'],
                                'window_candidate_id': wp['id'],
                                'window_frequency': wp['frequency'],
                                'alias_frequency': af,
                                'alias_period': 1.0 / af,
                                'parent_sinusoidal_fit': {
                                    k: v
                                    for k, v in fit.items()
                                    if k not in ('predicted', 'availability_mask')
                                },
                                'compared_candidate_ids': [p['id'] for p in observed],
                                'observed_powers': op.tolist(),
                                'predicted_powers': sp.tolist(),
                                'pattern_cosine_similarity': similarity,
                                'phase_difference_radians': difference,
                                'method': 'Fit amplitude, phase and offsets at parent frequency at actual times; compare synthetic GLS peak pattern and alias phase.',
                                'status': 'ambiguous_alternative_retained',
                                'limitations': 'Bounded descriptive comparison; no calibrated rejection or model evidence. Eccentric signals approximated as sinusoids.',
                            }
                        )
    return comparisons


def analyze(instruments, stellar=None, config=None, rv_override=None, stage='pre'):
    """Analyze raw preserved instrument records; overrides retain original row order.

    Instrument records: instrument,label,time,rv,rv_error,indices. Index records:
    id,canonical_name,original_label,values,errors,available. No NaN is physical zero.
    """
    cfg = _config(config)
    instruments = list(instruments)
    periodograms = []
    windows = []
    series_inputs = {}
    combined_time, combined_rv, combined_errors, combined_groups, combined_available = (
        [],
        [],
        [],
        [],
        [],
    )
    canonical_groups = {}
    kind = 'rv' if stage == 'pre' else 'residual'
    for record in instruments:
        instrument_id = record['instrument']
        time = np.asarray(record['time'], float)
        radial_velocity = np.asarray((rv_override or {}).get(instrument_id, record['rv']), float)
        errors = np.asarray(record['rv_error'], float)
        instrument_groups = np.repeat(instrument_id, len(time))
        available = np.asarray(record.get('rv_available', np.ones(len(time), bool)), bool)
        if len(radial_velocity) != len(time):
            raise ValueError('RV override must retain original row order and length')
        series_id = '%s:instrument:%s' % (stage, instrument_id)
        periodograms.append(
            periodogram(
                time,
                radial_velocity,
                errors,
                instrument_groups,
                cfg,
                series_id,
                kind,
                instrument_id,
                available=available,
            )
        )
        series_inputs[series_id] = (
            time,
            np.where(available, radial_velocity, np.nan),
            errors,
            instrument_groups,
        )
        periodograms[-1]['residual_type'] = stage if kind == 'residual' else None
        windows.append(
            spectral_window(
                time[available], cfg, 'window:instrument:%s' % instrument_id, instrument_id
            )
        )
        combined_time.extend(time)
        combined_rv.extend(radial_velocity)
        combined_errors.extend(errors)
        combined_groups.extend(instrument_groups)
        combined_available.extend(available)
        for index in record.get('indices', []):
            series_id = '%s:activity:%s:%s' % (stage, instrument_id, index['id'])
            index_periodogram = periodogram(
                time,
                index['values'],
                index.get('errors'),
                instrument_groups,
                cfg,
                series_id,
                'activity',
                instrument_id,
                index['id'],
                index.get('available'),
            )
            index_periodogram['canonical_name'] = index.get('canonical_name', 'unknown')
            index_periodogram['original_label'] = index.get('original_label', 'unknown')
            if index.get('skipped_reason') and index_periodogram['skipped_reason']:
                index_periodogram['input_skipped_reason'] = index['skipped_reason']
            periodograms.append(index_periodogram)
            name = index.get('canonical_name', 'unknown')
            if name != 'unknown':
                canonical_groups.setdefault(name, []).append((record, index))
    if instruments:
        series_id = '%s:combined' % stage
        periodograms.append(
            periodogram(
                combined_time,
                combined_rv,
                combined_errors,
                combined_groups,
                cfg,
                series_id,
                kind,
                available=combined_available,
            )
        )
        series_inputs[series_id] = (
            np.asarray(combined_time),
            np.where(combined_available, combined_rv, np.nan),
            np.asarray(combined_errors),
            np.asarray(combined_groups),
        )
        periodograms[-1]['residual_type'] = stage if kind == 'residual' else None
        windows.append(
            spectral_window(
                np.asarray(combined_time)[np.asarray(combined_available, bool)],
                cfg,
                'window:combined',
            )
        )
        for name, records in canonical_groups.items():
            if len(records) < 2:
                continue
            index_times, index_values, index_errors, index_groups, available = [], [], [], [], []
            for record, index in records:
                n = len(record['time'])
                index_times.extend(record['time'])
                index_values.extend(index['values'])
                index_errors.extend(
                    index['errors'] if index.get('errors') is not None else [np.nan] * n
                )
                index_groups.extend([record['instrument']] * n)
                available.extend(index.get('available', np.isfinite(index['values'])))
            index_periodogram = periodogram(
                index_times,
                index_values,
                index_errors,
                index_groups,
                cfg,
                '%s:activity:combined:%s' % (stage, name),
                'activity',
                'combined',
                name,
                available,
            )
            index_periodogram['canonical_name'] = name
            index_periodogram['original_label'] = [i['original_label'] for _, i in records]
            index_periodogram['limitations'].append(
                'Combined index assumes common amplitude and phase with independent instrument means; calibrations can differ.'
            )
            periodograms.append(index_periodogram)
    correlation_results, lag_results = correlations(instruments, cfg, rv_override, stage)
    return _json_safe(
        {
            'schema_version': 1,
            'stage': stage,
            'config': cfg,
            'seed': cfg['seed'],
            'inputs': instruments,
            'rv_override': rv_override or {},
            'stellar': stellar or {},
            'periodograms': periodograms,
            'windows': windows,
            'suspects': suspect_periods(periodograms, windows, stellar, cfg),
            'correlations': correlation_results,
            'lag_diagnostics': lag_results,
            'alias_diagnostics': _alias_diagnostics(periodograms, windows, series_inputs, cfg),
            'matching_method': 'Frequency tolerance = match_resolution_factor * coarser relevant series Fourier resolution (1/baseline) + match_uncertainty_factor * quadrature available frequency uncertainties. Global baseline is a fallback for catalogue-only quantities. Defaults are one resolution element, without universal sigma interpretation.',
            'limitations': [
                'Advisory screening only; activity or sampling association does not confirm or reject a planet.',
                'Absence of RV/activity correlation does not clear a signal of activity.',
                'Spectral type and v sin i alone do not establish a rotation period.',
                'GP peak removal alone is not evidence against a planet.',
            ],
            'skipped_analyses': [
                {'id': p['id'], 'reason': p['skipped_reason']}
                for p in periodograms
                if p['skipped_reason']
            ],
        }
    )


def _write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                    if k in fields
                }
            )


def save_results(results, path):
    """Write diagnostics.json and numerical CSV products independently of plots."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    results = _json_safe(results)
    paths = {'diagnostics': str(path / 'diagnostics.json')}
    with open(paths['diagnostics'], 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    products = {
        'suspect_periods': results['suspects'],
        'correlations': results['correlations'],
        'lag_diagnostics': results.get('lag_diagnostics', []),
        'alias_diagnostics': results.get('alias_diagnostics', []),
        'candidates': [
            dict(
                p,
                series_id=pg['id'],
                kind=pg['kind'],
                instrument=pg['instrument'],
                index_id=pg['index_id'],
            )
            for pg in results['periodograms']
            for p in pg['candidates']
        ],
        'periodograms': [
            dict(series_id=pg['id'], frequency=f, period=p, power=z)
            for pg in results['periodograms']
            for f, p, z in zip(pg['frequencies'], pg['periods'], pg['powers'])
        ],
        'sampling_windows': [
            dict(series_id=w['id'], frequency=f, period=p, power=z)
            for w in results['windows']
            for f, p, z in zip(w['frequencies'], w['periods'], w['powers'])
        ],
    }
    for name, rows in products.items():
        target = path / (name + '.csv')
        fields = None
        if name == 'suspect_periods':
            fields = ['Period', 'Origin', 'FAP', 'Matches RV'] + list(
                dict.fromkeys(
                    k
                    for row in rows
                    for k in row
                    if k not in ('Period', 'Origin', 'FAP', 'Matches RV')
                )
            )
        _write_csv(target, rows, fields)
        paths[name] = str(target)
    return paths


def plot_periodograms(results, output_dir=None):
    """Plot already computed arrays. Matplotlib is imported only on request."""
    import matplotlib.pyplot as plt

    figures = []
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    for number, pg in enumerate(results['periodograms']):
        if not pg['periods']:
            continue
        fig, ax = plt.subplots()
        ax.plot(pg['periods'], pg['powers'])
        ax.set_xscale('log')
        ax.set(xlabel='Period [days]', ylabel='GLS power', title=pg['id'])
        for peak in pg['candidates']:
            ax.plot(peak['period'], peak['power'], 'o' if peak['significant'] else 'x')
        fig.tight_layout()
        figures.append(fig)
        if output_dir is not None:
            fig.savefig(Path(output_dir) / ('periodogram_%03d.png' % number), dpi=150)
    return figures


def plot_correlograms(results, output_dir=None):
    """Plot stored coefficients without rerunning their numerical calculation."""
    import matplotlib.pyplot as plt

    rows = [r for r in results['correlations'] if r['coefficient'] is not None]
    fig, ax = plt.subplots(figsize=(8, max(3, len(rows) * 0.18)))
    ax.barh(np.arange(len(rows)), [r['coefficient'] for r in rows])
    ax.set_yticks(
        np.arange(len(rows)),
        [
            '%s/%s/%s/%s' % (r['instrument'], r['index_id'], r['season'], r['adjustment'])
            for r in rows
        ],
    )
    ax.set(xlabel='Descriptive Pearson r', xlim=(-1, 1))
    fig.tight_layout()
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(output_dir) / 'correlations.png', dpi=150)
    return fig
