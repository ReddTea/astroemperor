"""CLOAK model suggestions and an explicitly opt-in, finite search driver.

This module consumes ``activity_fit_result.json`` and numerical diagnostic JSON.
Importing it never constructs a Simulation, accesses an archive, or runs a sampler.
Suggestions contain ordinary Emperor configuration and exact ``add_condition``
calls; initial positions are kept separately from evidence-comparison priors.
"""

from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from .run_defaults import complete_suggestion, run_configuration, rv_kmax


DEFAULT_CONFIG = {
    'max_suggestions': 24,
    'max_planets': 5,
    'max_signals': 5,
    'period_limits': [1.1, 20000.0],
    'amplitude_limits': [0.5, 1000.0],
    'new_planet_priors': {},
    'rotation_priors': {
        'period': [1.1, 20000.0], 'sigma': [1e-6, 1000.0],
        'Q0': [0.05, 100.0], 'dQ': [0.05, 100.0], 'f': [0.01, 0.99]},
    'rotation_initial': {'Q0': 1.0, 'dQ': 1.0, 'f': 0.5},
    'cycle_priors': {'period': [1.1, 20000.0], 'amplitude': [1e-6, 1000.0]},
    'initial_fraction': 0.01,
    'frequency_resolution_factor': 1.0,
    'independent_period_priors': {},
    'data_dependent_priors': False,
}

DEFAULT_BUDGET = {
    'max_models': 20, 'max_planets': 5, 'max_signals': 5, 'max_depth': 16,
    'time_budget_seconds': None, 'minimum_log_bayes_factor': 3.0,
    'evidence_uncertainty_multiplier': 0.0,
    'expand_inconclusive': False,
}


def _merge(base, changes):
    result = deepcopy(base)
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _search_configuration(fit, changes):
    result = _merge(DEFAULT_CONFIG, changes)
    if 'amplitude_limits' not in (changes or {}):
        result['amplitude_limits'] = [0.5, rv_kmax(fit.get('observations', {}).get('rv', []))]
    return result


def _load(value):
    if isinstance(value, (str, Path)):
        with open(value) as stream:
            return json.load(stream)
    return deepcopy(value)


def _save(value, output):
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, allow_nan=False))
    return value


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def _parameters(block):
    params = block.get('parameters', [])
    return list(params.values()) if isinstance(params, dict) else params


def _block_type(block):
    return block.get('type', block.get('type_'))


def _block_number(block):
    return block.get('number', block.get('number_', 0))


def _initial(value, limits, fraction):
    """A small finite initial interval strictly inside the unchanged support."""
    if not _finite(value) or len(limits or []) != 2 or not all(map(_finite, limits)):
        return None
    low, high = map(float, limits)
    value = float(value)
    if not low < value < high:
        return None
    width = max(abs(value) * fraction, (high - low) * 1e-7)
    return [max(low + (high - low) * 1e-10, value - width),
            min(high - (high - low) * 1e-10, value + width)]


def _period_parameter(parameters):
    matches = [p for p in parameters if re.fullmatch(r'(?:lPeriod|Period) \d+', p['name'])]
    if len(matches) != 1:
        raise ValueError('Expected exactly one Period or lPeriod in a Keplerian block')
    return matches[0]


def _base_name(name):
    return re.sub(r' \d+$', '', name)


def _original_prior(fit, parameter):
    saved = fit.get('comparison_priors', {}).get(parameter['name'], parameter)
    return {key: deepcopy(saved[key]) for key in ('limits', 'prior', 'prargs', 'fixed')
            if key in saved}


def _base_suggestion(fit, config, *, removed=None, family='keplerian'):
    blocks = fit.get('blocks', [])
    kep = [b for b in blocks if _block_type(b) == 'Keplerian']
    count = len(fit.get('planets', [])) or len(kep)
    retained = [i for i in range(1, count + 1) if i != removed]
    renumber = {old: new for new, old in enumerate(retained, 1)}
    priors, initials = {}, {}
    source_configuration = deepcopy(fit.get('configuration', {}))
    if ('astrometry_mode' not in source_configuration
            and fit.get('data', {}).get('include_data') == ['RV']):
        source_configuration['astrometry_mode'] = None
    cfg = run_configuration(source_configuration)
    # A one-model run cannot invoke same-data prior narrowing for the next run.
    cfg['constrain'] = _merge(cfg.get('constrain', {}), {'method': 'None'})
    for block in blocks:
        if _block_type(block) == 'Keplerian' and _block_number(block) == removed:
            continue
        for parameter in _parameters(block):
            old_name = parameter['name']
            name = old_name
            if _block_type(block) == 'Keplerian':
                old_number = _block_number(block)
                name = _base_name(old_name) + ' ' + str(renumber[old_number])
            priors[name] = _original_prior(fit, parameter)
            if priors[name].get('fixed') is not None:
                continue
            interval = None
            posterior_interval = parameter.get('value_range')
            limits = priors[name].get('limits')
            if (isinstance(posterior_interval, (list, tuple)) and len(posterior_interval) == 2
                    and all(map(_finite, posterior_interval))
                    and float(posterior_interval[0]) < float(posterior_interval[1])
                    and isinstance(limits, (list, tuple)) and len(limits) == 2
                    and all(map(_finite, limits)) and float(limits[0]) < float(limits[1])):
                low = max(float(posterior_interval[0]), float(limits[0]))
                high = min(float(posterior_interval[1]), float(limits[1]))
                if low < high:
                    interval = [low, high]
            if interval is None:
                interval = _initial(parameter.get('value'), limits, config['initial_fraction'])
            if interval is None:
                # An unfitted EMPRESS template has explicit engineering starts,
                # not posterior point values. Preserve those starts separately
                # from the unchanged scientific support.
                initial = parameter.get('init_pos')
                limits = priors[name].get('limits')
                if (isinstance(initial, (list, tuple)) and len(initial) == 2
                        and all(map(_finite, initial)) and limits is not None
                        and len(limits) == 2 and all(map(_finite, limits))
                        and limits[0] <= initial[0] < initial[1] <= limits[1]):
                    interval = list(initial)
            if interval is not None:
                initials[name] = interval
    parent_status = fit.get('evidence_comparison_status', 'not_compared')
    exploratory = config['data_dependent_priors'] or parent_status.startswith('exploratory')
    stellar = deepcopy(fit.get('stellar', {}))
    mass = stellar.get('fields', {}).get('stellar_mass', {})
    assignment_provenance = fit.get('stellar_assignment_provenance', {
        'starmass_explicit': bool(mass.get('explicit', False)),
        'starmass_err_explicit': bool(mass.get('explicit', False)) and mass.get('uncertainty') is not None})
    residual_summary = {}
    for stage, result in fit.get('residual_diagnostics', {}).items():
        result = _load(result)
        residual_summary[stage] = {
            'candidates': [dict(candidate, series_id=pg.get('id'))
                           for pg in result.get('periodograms', [])
                           if pg.get('kind') == 'residual'
                           for candidate in pg.get('candidates', [])],
            'correlations': result.get('correlations', []),
            'skipped': result.get('skipped', []),
        }
    return {
        'parent_run': fit.get('run_id', fit.get('starname', 'unknown')),
        'parent_evidence': deepcopy(fit.get('evidence', {})),
        'model': {'family': family, 'n_keplerians': len(retained),
                  'retained_planets': retained, 'removed_planet': removed},
        'candidate': None, 'reasons': [],
        'residual_diagnostics': residual_summary,
        'configuration': cfg, 'data': deepcopy(fit.get('data', {})),
        'observation_fingerprint': fit.get('observation_fingerprint'),
        'stellar': stellar, 'stellar_assignment_provenance': deepcopy(assignment_provenance),
        'prior_conditions': priors, 'initial_positions': initials,
        'limitations': [
            'A replacement is a hypothesis to test, not an accepted stellar explanation.',
            'Activity correlation or GP peak removal cannot establish or exclude a planet.'] +
            (['The configured Hill criterion is inherited from Emperor; no additional physical validation is implied.']
             if cfg.get('switch_dynamics') else []),
        'evidence_comparison': {
            'status': 'exploratory' if exploratory else 'not_run',
            'same_observations_required': True,
            'shared_nuisance_priors': 'restored from comparison_priors when available',
            'parent_comparison_eligible': (not parent_status.startswith('exploratory')
                                           and bool(fit.get('observation_fingerprint'))),
            'observation_validation': ('fingerprint_required' if fit.get('observation_fingerprint')
                                       else 'unavailable'),
            'same_data_prior_narrowing': False},
        'branch_depth': 0,
    }


def _conditions(suggestion):
    configuration = suggestion['configuration']
    terms = _activity_terms(configuration)
    suggestion['model']['n_signals'] = suggestion['model']['n_keplerians'] + len(terms)
    suggestion['model']['family'] = '+'.join(dict.fromkeys(terms)) or 'keplerian'
    calls = []
    for name, attrs in suggestion['prior_conditions'].items():
        for attribute in ('limits', 'prior', 'prargs', 'fixed'):
            if attribute in attrs:
                calls.append([name, attribute, attrs[attribute]])
    calls.extend([name, 'init_pos', value]
                 for name, value in suggestion['initial_positions'].items())
    suggestion['add_condition_calls'] = calls
    fingerprint = json.dumps({key: suggestion[key] for key in
                              ('model', 'configuration', 'prior_conditions', 'initial_positions')},
                             sort_keys=True)
    suggestion['id'] = sha256(fingerprint.encode()).hexdigest()[:16]
    return suggestion


def _activity_terms(configuration):
    """Each Keplerian, cycle sinusoid and rotation GP counts as one signal."""
    terms = []
    if configuration.get('switch_celerite'):
        terms.extend('rotation' for term in (configuration.get('my_kernel') or {}).get('terms', [])
                     if term == 'RotationTerm')
    if configuration.get('sinusoid'):
        terms.append('magnetic_cycle')
    return terms


def _signal_count(suggestion):
    return suggestion['model']['n_keplerians'] + len(_activity_terms(suggestion['configuration']))


def _statistical_configuration(configuration):
    """Exclude sampler state that changes after fitting the same model."""
    configuration = deepcopy(configuration)
    # Figure paths and elapsed rendering times change after plotting. They do
    # not change the evidence model or split a successive planet-count family.
    for key in list(configuration):
        if key.startswith('plot_'):
            configuration.pop(key)
    # Simulation records the adapted temperature ladder on sampler reload.
    # It is retained in exported run configuration, but is not a model/prior
    # change and must not split a successive planet-count family.
    engine = configuration.get('engine_config')
    if isinstance(engine, dict):
        engine.pop('betas', None)
    return configuration


def _equivalent_configuration(suggestion):
    """Evidence-model identity ignores initialization and sampler ladder state."""
    data = deepcopy(suggestion['data'])
    for key in ('output_dir', 'stellar_file'):
        data.get('pre_analysis_config', {}).pop(key, None)
    payload = {'family': suggestion['model']['family'],
               'n_keplerians': suggestion['model']['n_keplerians'],
               'configuration': _statistical_configuration(suggestion['configuration']), 'data': data,
               'prior_conditions': suggestion['prior_conditions']}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _activity_family_signature(suggestion):
    """Match shared nuisance assumptions for successive counts in a family."""
    data = deepcopy(suggestion['data'])
    for key in ('output_dir', 'stellar_file'):
        data.get('pre_analysis_config', {}).pop(key, None)
    orbital = r'(?:lPeriod|Period|Amplitude|Amp_sin|Amp_cos|Phase|Eccentricity|Ecc_sin|Ecc_cos|Longitude|T_0|M0|Inclination|Omega) \d+'
    nuisance = {name: attrs for name, attrs in suggestion['prior_conditions'].items()
                if not re.fullmatch(orbital, name)}
    payload = {'family': suggestion['model']['family'],
               'configuration': _statistical_configuration(suggestion['configuration']),
               'data': data, 'shared_nuisance_priors': nuisance}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _family_baseline(suggestion):
    """Start an activity-family count scan at 0K, preserving its nuisance model.

    This is a search baseline, not a claim that all fitted planets are activity.
    The original replacement/addition suggestions remain in suggestions.json.
    """
    baseline = deepcopy(suggestion)
    orbital = r'(?:lPeriod|Period|Amplitude|Amp_sin|Amp_cos|Phase|Eccentricity|Ecc_sin|Ecc_cos|Longitude|T_0|M0|Inclination|Omega) \d+'
    for key in ('prior_conditions', 'initial_positions'):
        baseline[key] = {name: value for name, value in baseline[key].items()
                         if not re.fullmatch(orbital, name)}
    baseline['model'].update(n_keplerians=0, retained_planets=[], removed_planet=None,
                             purpose='activity_family_baseline')
    baseline['limitations'].append(
        'This 0K activity-family baseline restarts a bounded count scan; it does not establish that the other fitted planets are absent.')
    baseline.pop('successive_family_count', None)
    return _conditions(baseline)


def plan_model_search(fit_result, config=None, output=None):
    """Plan 0K -> 1K -> ... followed by supported activity-family count scans.

    Supply an unfitted, constructed 0K ``Simulation.activity_fit_result()``.
    No sampling occurs here. Pass the bundle to ``execute_suggestions`` with
    execute=True to run it. Residual peaks guide each subsequent Keplerian.
    Newly supported rotation/cycle families are queued at 0K, after the current
    family's successive counts. Unknown activity origin never creates a term.
    """
    fit = _load(fit_result)
    if fit.get('planets') or any(_block_type(block) == 'Keplerian' for block in fit.get('blocks', [])):
        raise ValueError('A model search must start from a constructed 0K fit template')
    cfg = _search_configuration(fit, config)
    for key in ('max_suggestions', 'max_planets', 'max_signals'):
        if not isinstance(cfg[key], int) or cfg[key] < 0:
            raise ValueError(key + ' must be a nonnegative integer')
    baseline = _base_suggestion(fit, cfg, family='keplerian')
    baseline['model']['purpose'] = 'search_baseline'
    baseline['reasons'] = [{'origin': 'start bounded planet-count search at 0K'}]
    baseline['evidence_comparison']['status'] = 'baseline_not_run'
    return _save({'schema_version': 1, 'mode': 'model_search',
                  'parent_run': fit.get('run_id'), 'configuration': cfg,
                  'suggestions': [_conditions(baseline)], 'flags': [],
                  'status': 'planned; no fits executed',
                  'strategy': 'successive counts in current family first; supported activity families restart at 0K'}, output)


def _candidate_lookup(diagnostics, kinds):
    return [(periodogram, candidate)
            for periodogram in diagnostics.get('periodograms', [])
            if periodogram.get('kind') in kinds
            for candidate in periodogram.get('candidates', [])]


def _baseline(fit, diagnostics):
    times = fit.get('observations', {}).get('time', [])
    valid = [float(t) for t in times if _finite(t)]
    if len(valid) > 1:
        return max(valid) - min(valid)
    return diagnostics.get('baseline', diagnostics.get('observing_baseline', 0)) or 0


def _matched_planet(fit, diagnostics, suspect, config):
    planets = fit.get('planets', [])
    ids = suspect.get('matched_rv_candidate_ids', [])
    targets = [c for _, c in _candidate_lookup(diagnostics, ('rv', 'residual'))
               if c.get('id') in ids]
    if 'alias' in suspect.get('Origin', '').lower() and suspect.get('parent_signal_id'):
        parents = [c for _, c in _candidate_lookup(diagnostics, ('rv', 'residual'))
                   if c.get('id') == suspect['parent_signal_id']]
        targets = parents + targets
    if not targets and suspect.get('Matches RV') and _finite(suspect.get('Period')):
        targets = [{'period': suspect['Period']}]
    baseline = _baseline(fit, diagnostics)
    tolerance = config['frequency_resolution_factor'] / baseline if baseline > 0 else 0
    best = None
    for target in targets:
        for planet in planets:
            if not _finite(planet.get('period')) or not _finite(target.get('period')):
                continue
            separation = abs(1 / float(planet['period']) - 1 / float(target['period']))
            if separation <= tolerance and (best is None or separation < best[0]):
                best = (separation, planet, target)
    return best[1:] if best else (None, None)


def _prior(bounds):
    if len(bounds) != 2 or not all(map(_finite, bounds)) or not bounds[0] < bounds[1]:
        raise ValueError('Controller priors require two finite increasing bounds')
    return {'limits': list(map(float, bounds)), 'prior': 'Uniform', 'prargs': None, 'fixed': None}


def _rotation(suggestion, period, amplitude, config):
    kernel = deepcopy(suggestion['configuration'].get('my_kernel') or {'terms': [], 'params': []})
    if not suggestion['configuration'].get('switch_celerite'):
        kernel = {'terms': [], 'params': []}
    if 'RotationTerm' in kernel['terms']:
        raise ValueError('A rotation GP already exists in this activity family')
    old_count = len(kernel['terms'])
    if old_count == 1:
        # CeleriteBlock numbers every term when a second term is introduced.
        for mapping_name in ('prior_conditions', 'initial_positions'):
            mapping = suggestion[mapping_name]
            for name in list(mapping):
                if ' Term ' in name and not re.search(r' \d+$', name):
                    mapping[name + ' 1'] = mapping.pop(name)
    kernel['terms'].append('RotationTerm')
    # CeleriteBlock uses this exact order; the generator follows dict insertion order.
    kernel['params'].append(dict.fromkeys(('period', 'sigma', 'Q0', 'dQ', 'f')))
    suggestion['configuration'].update(switch_celerite=True, my_kernel=kernel)
    suffix = ' ' + str(old_count + 1) if old_count else ''
    independent = config['independent_period_priors'].get('rotation')
    limits = _merge(config['rotation_priors'], {'period': independent}) if independent else config['rotation_priors']
    seeds = dict(config['rotation_initial'], period=period, sigma=amplitude / math.sqrt(2))
    for key in ('period', 'sigma', 'Q0', 'dQ', 'f'):
        bounds = limits[key]
        if bounds[0] <= 0 or (key == 'f' and bounds[1] >= 1):
            raise ValueError('Rotation priors must be positive, with 0 < f < 1')
        name = 'Rotation Term ' + key + suffix
        suggestion['prior_conditions'][name] = _prior(bounds)
        interval = _initial(seeds[key], bounds, config['initial_fraction'])
        if interval is None:
            interval = _initial(math.sqrt(bounds[0] * bounds[1]), bounds, config['initial_fraction'])
        suggestion['initial_positions'][name] = interval
    suggestion['limitations'].extend([
        'RotationTerm period is in days; sigma is in m/s with no logarithmic transform.',
        'K/sqrt(2) only seeds sigma for an approximately circular sinusoid.',
        'Q0 and dQ control coherence; f is the secondary mode contribution. Their proper uniform priors are configurable and are not inferred from Keplerian intervals.',
        'RotationTerm has no global phase parameter.'])


def fit_cycle_sinusoid(observations, period):
    """Fit A*cos(2*pi*t/P + phase), plus independent instrument intercepts.

    The phase uses the *model timestamps* supplied by the fit snapshot. No
    interpolation, Keplerian phase transfer, or residual-as-data fit is used.
    """
    t = np.asarray(observations.get('time', []), dtype=float)
    y = np.asarray(observations.get('rv', []), dtype=float)
    error = np.asarray(observations.get('error', []), dtype=float)
    ins = np.asarray(observations.get('instrument', np.zeros(len(t))))
    if not (t.shape == y.shape == error.shape == ins.shape):
        raise ValueError('Sinusoidal initialization requires matching observation arrays')
    mask = np.isfinite(t) & np.isfinite(y) & np.isfinite(error) & (error > 0)
    t, y, error, ins = t[mask], y[mask], error[mask], ins[mask]
    labels = np.unique(ins)
    if len(t) < len(labels) + 3 or not _finite(period) or period <= 0:
        return {'status': 'unavailable', 'reason': 'insufficient valid observations'}
    angular = 2 * np.pi * t / period
    matrix = np.column_stack([np.cos(angular), np.sin(angular)] +
                             [(ins == label).astype(float) for label in labels])
    coeffs, _, rank, _ = np.linalg.lstsq(matrix / error[:, None], y / error, rcond=None)
    if rank != matrix.shape[1]:
        return {'status': 'unavailable', 'reason': 'rank deficient sinusoidal fit'}
    return {'status': 'ok', 'period': float(period),
            'amplitude': float(np.hypot(*coeffs[:2])),
            'phase': float(np.arctan2(-coeffs[1], coeffs[0]) % (2 * np.pi)),
            'n_observations': len(t), 'method': 'weighted sinusoid with instrument intercepts'}


def _cycle(suggestion, fit, period, config, planet=None):
    if suggestion['configuration'].get('sinusoid'):
        raise ValueError('The existing sinusoid option supports one block; a cycle already exists')
    planet = planet or {}
    diagnostic_period = period
    fitted_period = planet.get('period')
    use_fitted_period = _finite(fitted_period) and float(fitted_period) > 0
    period = float(fitted_period) if use_fitted_period else period
    result = fit_cycle_sinusoid(fit.get('observations', {}), period)
    if result['status'] != 'ok':
        raise ValueError('Cycle initialization unavailable: ' + result['reason'])
    fitted_amplitude = planet.get('amplitude')
    use_fitted_amplitude = _finite(fitted_amplitude) and float(fitted_amplitude) > 0
    phase_fit_amplitude = result['amplitude']
    if use_fitted_amplitude:
        result['amplitude'] = float(fitted_amplitude)
    result.update(source_planet=planet.get('number'), diagnostic_period=diagnostic_period,
                  period_source='flagged_keplerian' if use_fitted_period else 'diagnostic_period',
                  amplitude_source='flagged_keplerian' if use_fitted_amplitude else 'weighted_sinusoid',
                  phase_source='weighted_sinusoid_at_mapped_period',
                  phase_fit_amplitude=phase_fit_amplitude, phase_fit_method=result['method'],
                  method='mapped period/amplitude with weighted sinusoidal phase')
    # bool True produces the distinct exact names "Period True", etc. Numeric
    # 1 would collide with "Period 1" of the retained first Keplerian.
    suggestion['configuration']['sinusoid'] = True
    limits = config['cycle_priors']
    independent = config['independent_period_priors'].get('magnetic_cycle')
    for label, value, bounds in (
            ('Period', period, independent or limits['period']),
            ('Amplitude', result['amplitude'], limits['amplitude']),
            ('Phase', result['phase'], [0.0, 2 * math.pi])):
        name = label + ' True'
        suggestion['prior_conditions'][name] = _prior(bounds)
        interval = _initial(value, bounds, config['initial_fraction'])
        if label == 'Phase' and interval is None and _finite(value):
            # Zero and 2*pi are the same valid cosine phase. Seed just inside
            # its support instead of discarding the entire activity model.
            value = float(value) % (2 * math.pi)
            width = (bounds[1] - bounds[0]) * max(config['initial_fraction'], 1e-7)
            margin = (bounds[1] - bounds[0]) * 1e-10
            interval = [max(bounds[0] + margin, value - width),
                        min(bounds[1] - margin, value + width)]
        if interval is None:
            raise ValueError('Cycle initialization seed lies outside the configured ' + label + ' support')
        suggestion['initial_positions'][name] = interval
    suggestion['cycle_initialization'] = result
    suggestion['limitations'].append(
        'The cycle phase seed is a weighted sinusoidal fit to original RVs at the mapped period; other retained signals can bias this phase.')


def _seed_period(suggestion, number, period, config):
    matches = [name for name in suggestion['prior_conditions']
               if name in ('Period ' + str(number), 'lPeriod ' + str(number))]
    if len(matches) != 1:
        raise ValueError('Could not uniquely resolve period initialization for planet ' + str(number))
    name = matches[0]
    prior = suggestion['prior_conditions'][name]
    if prior.get('fixed') is not None:
        return False
    value = math.log(period) if name.startswith('lPeriod ') else period
    interval = _initial(value, prior.get('limits'), config['initial_fraction'])
    if interval is None:
        return False
    suggestion['initial_positions'][name] = interval
    return True


def _add_residual_planet(suggestion, fit, candidate, config):
    from ..block_repo import KeplerianBlock
    number = suggestion['model']['n_keplerians'] + 1
    parameterisation = suggestion['configuration'].get('keplerian_parameterisation', 0)
    template = KeplerianBlock(parameterisation, number,
                              suggestion['configuration'].get('astrometry_mode') not in (None, 'GOST'))
    for parameter in template:
        base = _base_name(parameter.name)
        bounds = {'Period': config['period_limits'],
                  'lPeriod': np.log(config['period_limits']).tolist(),
                  'Amplitude': config['amplitude_limits'],
                  'Amp_sin': [-math.sqrt(config['amplitude_limits'][1] / 2), math.sqrt(config['amplitude_limits'][1] / 2)],
                  'Amp_cos': [-math.sqrt(config['amplitude_limits'][1] / 2), math.sqrt(config['amplitude_limits'][1] / 2)],
                  'Eccentricity': suggestion['configuration'].get('eccentricity_limits', [0.0, 1.0]),
                  'Ecc_sin': [-1.0, 1.0], 'Ecc_cos': [-1.0, 1.0],
                  'Phase': [0.0, 2 * math.pi], 'Longitude': [0.0, 2 * math.pi],
                  'T_0': [-1000.0, 1000.0], 'M0': [0.0, 2 * math.pi],
                  'Inclination': [0.0, math.pi], 'Omega': [0.0, 2 * math.pi]}[base]
        prior = _prior(bounds)
        if base == 'Eccentricity':
            prior.update(prior='Normal', prargs=suggestion['configuration'].get('eccentricity_prargs', [0.0, 0.1]))
        elif base == 'Inclination':
            prior['prior'] = 'Isotropic'
        override = config['new_planet_priors'].get(parameter.name,
                                                   config['new_planet_priors'].get(base))
        if override is not None:
            prior = _merge(prior, override) if isinstance(override, dict) else _prior(override)
        suggestion['prior_conditions'][parameter.name] = prior
    suggestion['limitations'].append(
        'The new Keplerian uses configurable new-planet priors; another planet\'s individual period or fixed-value conditions are not inherited.')
    suggestion['model']['n_keplerians'] = number
    seeded = (_seed_period(suggestion, number, float(candidate['period']), config)
              if candidate is not None else False)
    from .empress_seeds import apply_empress_seeds
    apply_empress_seeds(suggestion)
    return candidate is None or seeded or any(name in suggestion['initial_positions']
                         for name in ('Period ' + str(number), 'lPeriod ' + str(number)))


def _next_count_without_peak(fit, config):
    """Evidence controls count growth; a periodogram supplies optional starts."""
    cfg = _search_configuration(fit, config)
    suggestion = _base_suggestion(fit, cfg, family=fit.get('activity_family', 'keplerian'))
    if (suggestion['model']['n_keplerians'] >= cfg['max_planets']
            or _signal_count(suggestion) >= cfg['max_signals']):
        return None
    _add_residual_planet(suggestion, fit, None, cfg)
    suggestion['reasons'] = [{'origin': 'evidence-guided count expansion',
                              'initialization': 'verified EMPRESS starts when available; otherwise native prior-wide initialization'}]
    return _conditions(suggestion)


def suggest_models(fit_result, diagnostics=None, config=None, output=None):
    """Return serializable model suggestions; this function never runs a fit.

    Independent measurement period supports may be supplied as
    ``independent_period_priors={rotation: [lo, hi], magnetic_cycle: [lo, hi]}``.
    RV-derived intervals affect initialization only. Setting
    ``data_dependent_priors=True`` labels all comparisons exploratory.
    """
    fit = _load(fit_result)
    if diagnostics is None:
        diagnostics = fit.get('diagnostics')
        if diagnostics is None and fit.get('diagnostics_path'):
            diagnostics = _load(fit['diagnostics_path'])
    diagnostics = _load(diagnostics or {})
    # Post-fit deterministic residuals are independently saved stages. Their
    # updated associations supplement the pre-fit table, while their residual
    # peaks guide additional Keplerians. Conditional GP residuals remain visible
    # as reasons but are not evidence against a planet or new-planet seeds.
    residual_stages = fit.get('residual_diagnostics', {})
    for suspect in diagnostics.get('suspects', []):
        suspect.setdefault('diagnostic_stage', diagnostics.get('stage', 'pre'))
    deterministic = residual_stages.get('deterministic_residual', {})
    if deterministic:
        deterministic = _load(deterministic)
        diagnostics['periodograms'] = (diagnostics.get('periodograms', []) +
                                       deterministic.get('periodograms', []))
        suspects = diagnostics.get('suspects', [])
        for suspect in deterministic.get('suspects', []):
            suspect.setdefault('diagnostic_stage', 'deterministic_residual')
            key = (suspect.get('id'), tuple(suspect.get('matched_rv_candidate_ids', [])))
            if not any((item.get('id'), tuple(item.get('matched_rv_candidate_ids', []))) == key
                       for item in suspects):
                suspects.append(suspect)
        diagnostics['suspects'] = suspects
    cfg = _search_configuration(fit, config)
    for key in ('max_suggestions', 'max_planets', 'max_signals'):
        if not isinstance(cfg[key], int) or cfg[key] < 0:
            raise ValueError(key + ' must be a nonnegative integer')
    suggestions, flags = [], []
    for suspect in diagnostics.get('suspects', []):
        predicted_alias = ('alias' in suspect.get('Origin', '').lower()
                           and bool(suspect.get('parent_signal_id')))
        if not suspect.get('Matches RV') and not predicted_alias:
            continue
        planet, candidate = _matched_planet(fit, diagnostics, suspect, cfg)
        if planet is None:
            flags.append({'suspect': suspect.get('id'), 'reason': 'no resolved fitted-planet match',
                          'diagnostic': suspect})
            continue
        origin = suspect.get('Origin', '').lower()
        classification = suspect.get('classification', 'unknown')
        if 'rotation' in origin:
            classification = 'possible_rotation'
        elif 'magnetic' in origin:
            classification = 'possible_magnetic_cycle'
        alias = 'alias' in origin or 'window' in origin
        reason = {'suspect': suspect.get('id'), 'origin': suspect.get('Origin'),
                  'classification': classification, 'match_reason': suspect.get('match_reason'),
                  'diagnostic_stage': suspect.get('diagnostic_stage'),
                  'diagnostic': deepcopy(suspect)}
        if alias:
            reason['observed_alias_peak'] = bool(suspect.get('Matches RV'))
            reason['alias_interpretation'] = ('observed alias peak association' if suspect.get('Matches RV')
                                               else 'predicted sampling alias of a fitted parent signal')
            flags.append({'candidate': candidate, 'reason': 'possible sampling alias', 'diagnostic': suspect})
            period = suspect.get('Period')
            # Prefer the derived alias of a fitted parent. If the fitted signal
            # itself is the alias, test the parent period instead.
            if (_finite(period) and abs(float(period) - float(planet['period'])) < 1e-8
                    and _finite(suspect.get('parent_period'))):
                period = suspect['parent_period']
            if _finite(period) and period > 0:
                suggestion = _base_suggestion(fit, cfg)
                suggestion['candidate'] = candidate
                suggestion['reasons'] = [reason]
                if _seed_period(suggestion, planet['number'], float(period), cfg):
                    suggestion['limitations'].append('A window association flags a possible alias; it is not automatic rejection.')
                    suggestions.append(_conditions(suggestion))
        if classification not in ('possible_rotation', 'possible_magnetic_cycle'):
            if not alias:
                flags.append({'candidate': candidate, 'reason': 'possible stellar activity; physical origin unknown',
                              'diagnostic': suspect})
            continue
        family = 'rotation' if classification == 'possible_rotation' else 'magnetic_cycle'
        if family in _activity_terms(fit.get('configuration', {})):
            continue
        period = suspect.get('fundamental_period') or suspect.get('Period')
        if not _finite(period) or period <= 0:
            continue
        for removed in (planet['number'], None):
            suggestion = _base_suggestion(fit, cfg, removed=removed, family=family)
            suggestion['candidate'] = candidate
            suggestion['reasons'] = [reason]
            try:
                if family == 'rotation':
                    fitted_period = planet.get('period')
                    rotation_period = float(fitted_period) if _finite(fitted_period) else float(period)
                    # A matched rotation harmonic maps the fitted orbital
                    # period back to the rotation fundamental (P, 2P, ...).
                    matched_period = suspect.get('Period')
                    if (suspect.get('fundamental_period') and _finite(matched_period)
                            and float(matched_period) > 0):
                        rotation_period *= float(period) / float(matched_period)
                    amplitude = float(planet.get('amplitude') or 1.0)
                    _rotation(suggestion, rotation_period, amplitude, cfg)
                    suggestion['rotation_initialization'] = {
                        'source_planet': planet['number'], 'period': rotation_period,
                        'sigma': amplitude / math.sqrt(2),
                        'method': 'flagged Keplerian period (mapped to rotation fundamental) and K/sqrt(2)'}
                else:
                    _cycle(suggestion, fit, float(period), cfg, planet=planet)
                suggestions.append(_conditions(suggestion))
            except ValueError as exc:
                flags.append({'candidate': candidate, 'reason': str(exc), 'family': family})
    # Combined residuals guide count expansion. Rank them before the work cap
    # rather than letting an instrument-file ordering consume all suggestions.
    residual_candidates = sorted(_candidate_lookup(diagnostics, ('residual',)),
                                 key=lambda item: (item[0].get('instrument') != 'combined',
                                                   -float(item[1].get('power') or 0.)))
    # Residual peaks guide count expansion. A verified EMPRESS seed bank can
    # supply the first starts; otherwise use the residual candidate itself.
    for periodogram, candidate in residual_candidates:
        if not candidate.get('significant') or candidate.get('poorly_resolved'):
            continue
        if ('conditional_gp' in str(diagnostics.get('stage', '')) or
                periodogram.get('residual_type') in ('conditional_gp', 'gp_conditional', 'conditional_gp_residual')):
            continue
        suggestion = _base_suggestion(fit, cfg, family=fit.get('activity_family', 'keplerian'))
        if (suggestion['model']['n_keplerians'] >= cfg['max_planets']
                or _signal_count(suggestion) >= cfg['max_signals']):
            break
        suggestion['candidate'] = candidate
        suggestion['reasons'] = [{'origin': 'significant residual peak',
                                  'periodogram': periodogram.get('id'), 'diagnostic': candidate}]
        if _add_residual_planet(suggestion, fit, candidate, cfg):
            suggestions.append(_conditions(suggestion))
        else:
            flags.append({'candidate': candidate, 'reason': 'residual seed outside unchanged prior support'})
    unique = {}
    for suggestion in suggestions:
        if (suggestion['model']['n_keplerians'] > cfg['max_planets']
                or _signal_count(suggestion) > cfg['max_signals']):
            continue
        if suggestion['id'] in unique:
            for reason in suggestion['reasons']:
                if reason not in unique[suggestion['id']]['reasons']:
                    unique[suggestion['id']]['reasons'].append(reason)
        else:
            unique[suggestion['id']] = suggestion
    ordered = list(unique.values())
    # Reserve one slot for the strongest eligible combined residual. Keep the
    # existing activity-family and alias priorities in the remaining slots.
    combined = next((item for item in ordered if any(
        reason.get('origin') == 'significant residual peak' and
        str(reason.get('periodogram', '')).endswith(':combined')
        for reason in item['reasons'])), None)
    if combined is not None:
        ordered = [combined] + [item for item in ordered if item['id'] != combined['id']]
    return _save({'schema_version': 1, 'parent_run': fit.get('run_id'),
                  'configuration': cfg, 'suggestions': ordered[:cfg['max_suggestions']],
                  'flags': flags, 'status': 'advisory; no fits executed'}, output)


def validate_conditions(simulation, suggestion):
    """Fail on unmatched/ambiguous names and initial positions outside support."""
    parameters = [p for b in simulation.blocks__ for p in b]
    names = {}
    for parameter in parameters:
        names.setdefault(parameter.name, []).append(parameter)
    for call in suggestion['add_condition_calls']:
        name, attribute, value = call
        if len(names.get(name, [])) != 1:
            raise ValueError('Condition must resolve exactly once: ' + name +
                             ' (matches=' + str(len(names.get(name, []))) + ')')
        if attribute not in ('limits', 'prior', 'prargs', 'fixed', 'init_pos'):
            raise ValueError('Unsupported condition attribute: ' + attribute)
        if attribute == 'init_pos':
            prior = suggestion['prior_conditions'].get(name, {})
            limits = prior.get('limits', getattr(names[name][0], 'limits', None))
            fixed = prior.get('fixed', getattr(names[name][0], 'fixed', None))
            if fixed is not None:
                raise ValueError('Cannot initialize fixed parameter ' + name)
            if not (len(value) == 2 and all(map(_finite, value)) and value[0] < value[1]
                    and limits is not None and all(map(_finite, limits))
                    and limits[0] <= value[0] < value[1] <= limits[1]):
                raise ValueError('Initial positions outside prior support: ' + name)
    return True


def prepare_suggestion(suggestion, simulation_factory=None, output_directory=None):
    """Construct a separate, executable Simulation without launching its sampler.

    Call ``simulation.run(); simulation.postprocess()`` to run this one model.
    ``autorun`` is intentionally not used: it narrows next-run priors and grows
    planet counts internally. The optional driver below owns those decisions.
    """
    if simulation_factory is None:
        from ..emp import Simulation
        simulation_factory = Simulation
    binding = suggestion.get('data', {}).get('empress')
    if binding is not None:
        from .empress import verify_empress_source
        verify_empress_source(binding)
    simulation = simulation_factory()
    simulation._cloak_managed_run = True
    if binding is not None:
        simulation._empress_input = deepcopy(binding)
    supplied_configuration = suggestion['configuration']
    if ('astrometry_mode' not in supplied_configuration
            and suggestion.get('data', {}).get('include_data') == ['RV']):
        supplied_configuration = dict(supplied_configuration, astrometry_mode=None)
    configuration = run_configuration(supplied_configuration)
    default_keys = set(run_configuration())
    if configuration.get('engine'):
        simulation.set_engine(configuration['engine'])
    for key, value in configuration.items():
        if key == 'engine':
            continue
        if (not hasattr(simulation, key) and key not in ('my_kernel',)
                and key not in default_keys):
            raise ValueError('Unknown Emperor configuration field: ' + key)
        if isinstance(value, dict) and isinstance(getattr(simulation, key, None), dict):
            value = _merge(getattr(simulation, key), value)
        setattr(simulation, key, deepcopy(value))
    data = suggestion['data']
    for key in ('read_loc', 'include_data', 'pre_analysis_config'):
        if key in data:
            setattr(simulation, key, deepcopy(data[key]))
    provenance = suggestion.get('stellar_assignment_provenance', {})
    for attribute, key in (('_explicit_starmass', 'starmass_explicit'),
                           ('_explicit_starmass_err', 'starmass_err_explicit')):
        if hasattr(simulation, attribute):
            setattr(simulation, attribute, bool(provenance.get(key, False)))
    simulation.pre_analysis = True
    simulation.constrain['method'] = 'None'
    if output_directory is not None:
        directory = Path(output_directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        simulation.save_loc = str(directory) + '/'
        simulation.pre_analysis_config = dict(simulation.pre_analysis_config,
                                             output_dir=str(directory / 'diagnostics' / 'pre'))
        stellar_file = directory / 'stellar_info.json'
        stellar = suggestion.get('stellar')
        if not stellar:
            original = simulation.pre_analysis_config.get('stellar_file')
            if original is None and data.get('target'):
                original = Path(data.get('read_loc', '')) / 'datafiles' / data['target'] / 'stellar_info.json'
            if original is not None and Path(original).is_file():
                stellar = _load(original)
        if stellar:
            _save(stellar, stellar_file)
        simulation.pre_analysis_config['stellar_file'] = str(stellar_file)
    target = data.get('target')
    if not target:
        raise ValueError('Suggestion has no original observation target')
    for source in data.get('input_files', []):
        source_path = Path(source['path'])
        if not source_path.is_file():
            raise ValueError('Original observation file unavailable: ' + str(source_path))
        if sha256(source_path.read_bytes()).hexdigest() != source.get('sha256'):
            raise ValueError('Original observation file changed: input hash mismatch for ' + str(source_path))
    simulation.load_data(target)
    if hasattr(simulation, 'data_wrapper'):
        from .run_inputs import apply_run_inputs
        apply_run_inputs(simulation)
        configuration.update(instrument_names_RV=deepcopy(simulation.instrument_names_RV),
                             starmass=simulation.starmass, starmass_err=simulation.starmass_err)
    expected = suggestion.get('observation_fingerprint')
    if expected:
        from .activity_workflow import observation_fingerprint
        observations = {key: np.asarray(simulation.my_data[column], dtype=float)
                        for key, column in (('time', 'BJD'), ('rv', 'RV'),
                                            ('error', 'eRV'), ('instrument', 'Flag'))}
        actual = observation_fingerprint(observations)
        if actual != expected:
            raise ValueError('Original observations changed: observation fingerprint mismatch')
        simulation._activity_parent_observations_verified = True
    simulation.k_start = suggestion['model']['n_keplerians']
    simulation.k_end = simulation.k_start
    dynamics = bool(getattr(simulation, 'switch_dynamics', False))
    if dynamics and getattr(simulation, '_joint_settings', None):
        raise ValueError('Joint Gaia DR4 modelling uses independent Keplerians; disable switch_dynamics')
    # The legacy SmartSetter dynamics setup references an undefined local and
    # can accumulate count-specific Hill priors. Reconstruct its existing Hill
    # criterion here, outside the disabled/core path, for this single model.
    try:
        if dynamics:
            simulation.switch_dynamics = False
        simulation._autorun_add_blocks()
    finally:
        if dynamics:
            simulation.switch_dynamics = True
    if dynamics and simulation.k_start > 1:
        from ..emp_model import Parameter
        from ..param_repo import make_parameter
        hill = Parameter(make_parameter({
            'name': 'Hill', 'mininame': 'Hill', 'texname': 'Hill',
            'display_name': 'Dynamical Criteria', 'prior': 'Hill',
            'limits': [None, None], 'prargs': [simulation.k_start, simulation.starmass],
            'has_prior': True, 'has_posterior': False, 'unit': None, 'fixed': None}))
        planets = [block for block in simulation.blocks__ if block.type_ == 'Keplerian']
        planets[-1].add_additional_parameters(hill)
    validate_conditions(simulation, suggestion)
    suggestion = complete_suggestion(simulation, suggestion)
    suggestion['configuration'] = configuration
    if hasattr(simulation, '_cloak_run_inputs'):
        suggestion['data']['cloak_run_inputs'] = deepcopy(simulation._cloak_run_inputs)
    suggestion = _conditions(suggestion)
    validate_conditions(simulation, suggestion)
    for call in suggestion['add_condition_calls']:
        simulation.add_condition(deepcopy(call))
    simulation._cloak_suggestion = deepcopy(suggestion)
    # Leave conditions queued so Simulation captures the actual priors during
    # its normal prepare_run path, before any model normalization.
    return simulation


def _usable_evidence(evidence):
    status = str(evidence.get('status', '')).lower()
    bad_status = any(word in status for word in
                     ('fail', 'error', 'inconclusive', 'unconverged', 'not_converged', 'timeout', 'unfitted'))
    return evidence.get('converged') is True and _finite(evidence.get('logZ')) and not bad_status


def compare_evidence(child, parent, minimum=3.0, uncertainty_multiplier=0.0):
    """Compare log evidences, retaining failed/inconclusive convergence states."""
    if not _finite(minimum) or not _finite(uncertainty_multiplier) or uncertainty_multiplier < 0:
        raise ValueError('Evidence threshold must be finite and uncertainty multiplier nonnegative')
    if not all(_usable_evidence(x) for x in (child, parent)):
        return {'status': 'inconclusive', 'reason': 'failed or unverified convergence',
                'log_bayes_factor': None, 'uncertainty': None}
    delta = float(child['logZ']) - float(parent['logZ'])
    if not all(_finite(x.get('error')) and float(x['error']) >= 0 for x in (child, parent)):
        return {'status': 'inconclusive', 'reason': 'evidence uncertainty unavailable',
                'log_bayes_factor': delta, 'uncertainty': None}
    error = math.hypot(float(child['error']), float(parent['error']))
    band = uncertainty_multiplier * error
    status = ('passes' if delta - band >= minimum else
              'fails' if delta + band < minimum else 'inconclusive')
    return {'status': status, 'log_bayes_factor': delta, 'uncertainty': error,
            'minimum_log_bayes_factor': minimum,
            'uncertainty_multiplier': uncertainty_multiplier,
            'method': 'child logZ minus parent logZ; independent evidence-error quadrature'}


def execute_suggestions(bundle, *, execute=False, config=None, simulation_factory=None,
                        runner=None, output_directory=None, output=None):
    """Process a bounded queue only when ``execute=True`` is explicitly passed.

    ``runner(simulation, suggestion)`` may return a fit-result mapping for an
    external scheduler or tests. By default the existing ``run/postprocess``
    sampling machinery is used. A time budget is checked between runs; it cannot
    interrupt an in-progress sampler. Every model sees the original observations.
    """
    bundle = _load(bundle)
    budget = _merge(DEFAULT_BUDGET, config)
    for key in ('max_models', 'max_planets', 'max_signals', 'max_depth'):
        if not isinstance(budget[key], int) or budget[key] < 0:
            raise ValueError(key + ' must be a nonnegative integer')
    for key in ('max_planets', 'max_signals'):
        planned_limit = bundle.get('configuration', {}).get(key, budget[key])
        if not isinstance(planned_limit, int) or planned_limit < 0:
            raise ValueError(key + ' must be a nonnegative integer')
        budget[key] = min(budget[key], planned_limit)
    if (budget['time_budget_seconds'] is not None and
            (not _finite(budget['time_budget_seconds']) or budget['time_budget_seconds'] < 0)):
        raise ValueError('time_budget_seconds must be nonnegative')
    if (not _finite(budget['minimum_log_bayes_factor']) or
            not _finite(budget['evidence_uncertainty_multiplier']) or
            budget['evidence_uncertainty_multiplier'] < 0):
        raise ValueError('Evidence threshold must be finite and uncertainty multiplier nonnegative')
    if not isinstance(budget['expand_inconclusive'], bool):
        raise ValueError('expand_inconclusive must be a boolean')
    search_mode = bundle.get('mode') == 'model_search'
    report = {'schema_version': 1, 'executed': False, 'budget': budget,
              'mode': 'model_search' if search_mode else 'suggestions',
              'runs': [], 'skipped': [], 'termination': 'suggestions_only'}
    if not execute:
        report['suggestions'] = bundle.get('suggestions', [])
        return _save(report, output)
    if output_directory is None:
        raise ValueError('Execution requires an output_directory for separate run outputs')
    directory = Path(output_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    report['executed'] = True
    queue = deque(deepcopy(bundle.get('suggestions', [])))
    seen = set()
    family_results = {}
    queued_families = {_activity_family_signature(item) for item in queue}
    start = time.monotonic()
    report['termination'] = 'queue_exhausted'
    while queue:
        if len(report['runs']) >= budget['max_models']:
            report['termination'] = 'max_models'
            break
        if (budget['time_budget_seconds'] is not None
                and time.monotonic() - start >= budget['time_budget_seconds']):
            report['termination'] = 'time_budget'
            break
        suggestion = queue.popleft()
        identifier = _conditions(suggestion)['id']
        equivalent = _equivalent_configuration(suggestion)
        if equivalent in seen:
            report['skipped'].append({'id': identifier, 'reason': 'equivalent configuration'})
            continue
        seen.add(equivalent)
        depth = suggestion.get('branch_depth', 0)
        if _signal_count(suggestion) > budget['max_signals']:
            report['skipped'].append({'id': identifier, 'reason': 'signal budget'})
            continue
        if suggestion['model']['n_keplerians'] > budget['max_planets'] or depth > budget['max_depth']:
            report['skipped'].append({'id': identifier, 'reason': 'planet/depth budget'})
            continue
        run_directory = directory / ('model_' + str(len(report['runs']) + 1).zfill(3) + '_' + identifier)
        record = {'id': identifier, 'model': suggestion['model'], 'depth': depth,
                  'output_directory': str(run_directory), 'parent_run': suggestion['parent_run']}
        if search_mode:
            print('CLOAK search: starting %sK [%s]' %
                  (suggestion['model']['n_keplerians'], suggestion['model']['family']))
        try:
            simulation = prepare_suggestion(suggestion, simulation_factory, run_directory)
            suggestion = simulation._cloak_suggestion
            record['prepared_id'] = suggestion['id']
            _save(suggestion, run_directory / 'suggestion.json')
            if runner is None:
                simulation.run()
                simulation.postprocess()
                result = simulation.activity_fit_result()
            else:
                result = runner(simulation, suggestion)
            if not isinstance(result, dict):
                raise ValueError('Runner must return a fit-result mapping')
            result['activity_family'] = suggestion['model']['family']
            if suggestion.get('evidence_comparison', {}).get('status') == 'exploratory':
                result['evidence_comparison_status'] = 'exploratory_data_dependent_priors'
            record['status'] = result.get('evidence', {}).get('status', 'completed')
            record['evidence'] = result.get('evidence', {})
            original_comparison = compare_evidence(record['evidence'], suggestion.get('parent_evidence', {}),
                                                   budget['minimum_log_bayes_factor'],
                                                   budget['evidence_uncertainty_multiplier'])
            family = _activity_family_signature(suggestion)
            count = suggestion['model']['n_keplerians']
            lower = family_results.get((family, count - 1))
            same_family_step = suggestion.get('successive_family_count', False) or lower is not None
            comparison = (compare_evidence(record['evidence'], lower['evidence'],
                                           budget['minimum_log_bayes_factor'],
                                           budget['evidence_uncertainty_multiplier'])
                          if lower is not None else deepcopy(original_comparison))
            record['comparison_against_parent'] = original_comparison
            record['comparison_parent_run'] = lower['run_id'] if lower else suggestion['parent_run']
            record['within_activity_family'] = same_family_step
            if suggestion.get('evidence_comparison', {}).get('observation_validation') == 'unavailable':
                comparison.update(status='inconclusive', log_bayes_factor=None, uncertainty=None,
                                  reason='parent observation fingerprint unavailable')
                record['comparison_against_parent'] = deepcopy(comparison)
            elif (not suggestion.get('evidence_comparison', {}).get('parent_comparison_eligible', True)
                    or suggestion.get('evidence_comparison', {}).get('status') == 'exploratory'):
                comparison['status'] = 'exploratory'
                comparison['reason'] = 'parent used data-dependent prior narrowing'
            record['comparison'] = comparison
            if search_mode and count == 0:
                record['comparison'] = {'status': 'baseline', 'log_bayes_factor': None,
                                         'uncertainty': None,
                                         'reason': '0K baseline for this activity family; cross-family comparison recorded separately'}
            family_results[(family, count)] = {'evidence': record['evidence'],
                                               'run_id': result.get('run_id', identifier)}
            _save(result, run_directory / 'fit_result.json')
            # Each new activity family first needs its own N baseline. Only
            # successive counts within that family use the expansion criterion.
            converged = _usable_evidence(record['evidence'])
            completed = (_finite(record['evidence'].get('logZ')) and
                         str(record['evidence'].get('status', '')).lower() not in
                         ('failed', 'error', 'unfitted', 'cancelled', 'inconclusive'))
            exploratory_expansion = (budget['expand_inconclusive'] and completed and
                                     (not same_family_step or comparison['status'] in ('inconclusive', 'exploratory')))
            can_expand = ((converged or exploratory_expansion) and depth < budget['max_depth'] and
                          suggestion['model']['n_keplerians'] < budget['max_planets'] and
                          _signal_count(suggestion) < budget['max_signals'] and
                          (not same_family_step or comparison['status'] == 'passes' or exploratory_expansion))
            proposal = (suggest_models(result, config=bundle.get('configuration'))
                        if can_expand or (search_mode and completed) else {'suggestions': [], 'flags': []})
            record['suggestions_path'] = str(run_directory / 'suggestions.json')
            record['diagnostic_flags'] = proposal['flags']
            descendants = proposal['suggestions']
            next_counts = []
            if can_expand:
                for child in descendants:
                    if (child['model']['family'] == suggestion['model']['family']
                            and child['model']['n_keplerians'] == count + 1
                            and _activity_family_signature(child) == family):
                        child['branch_depth'] = depth + 1
                        child['successive_family_count'] = True
                        next_counts.append(child)
                if search_mode and not next_counts:
                    child = _next_count_without_peak(result, bundle.get('configuration'))
                    if child is not None:
                        child['branch_depth'] = depth + 1
                        child['successive_family_count'] = True
                        next_counts.append(child)
                        proposal['suggestions'].append(child)
            _save(proposal, run_directory / 'suggestions.json')
            record['queued_activity_families'] = []
            if search_mode:
                # Prefer the combined, highest-power residual candidate. Preserve
                # proposals in suggestions.json, without cloning equivalent models.
                next_counts.sort(key=lambda child: (
                    not any(str(reason.get('periodogram', '')).endswith(':combined')
                            for reason in child['reasons']),
                    -float((child.get('candidate') or {}).get('power') or 0)))
                if next_counts:
                    queue.appendleft(next_counts[0])
                # A new activity family starts its own 0K baseline. It remains
                # queued behind the current family's successive count scan,
                # including when this count fails the expansion criterion.
                if completed:
                    for child in descendants:
                        if child['model']['family'] == suggestion['model']['family']:
                            continue
                        activity = _family_baseline(child)
                        activity['branch_depth'] = depth + 1
                        activity_family = _activity_family_signature(activity)
                        if (activity_family not in queued_families and depth + 1 <= budget['max_depth']
                                and _signal_count(activity) <= budget['max_signals']):
                            queued_families.add(activity_family)
                            queue.append(activity)
                            record['queued_activity_families'].append(activity['model']['family'])
                record['branch_expanded'] = bool(next_counts)
                inconclusive_expansion = bool(next_counts) and (
                    not converged or comparison['status'] in ('inconclusive', 'exploratory'))
                record['expansion_status'] = ('exploratory_inconclusive' if inconclusive_expansion
                                               else 'supported' if next_counts else 'stopped')
                if not next_counts:
                    record['branch_stop_reason'] = (
                        'maximum signal count' if _signal_count(suggestion) >= budget['max_signals'] else
                        'maximum planet count' if count >= budget['max_planets'] else
                        'maximum branch depth' if depth >= budget['max_depth'] else
                        'evidence criterion failed' if same_family_step and comparison['status'] == 'fails' else
                        'convergence or evidence inconclusive; expansion disabled' if not can_expand else
                        'no next model within configured limits')
                print('CLOAK search: finished %sK [%s]; %s' %
                      (count, suggestion['model']['family'], record['expansion_status']))
            else:
                queue.extend(next_counts)
                record['branch_expanded'] = can_expand
        except Exception as exc:
            record.update(status='failed', error=type(exc).__name__ + ': ' + str(exc),
                          comparison={'status': 'inconclusive', 'reason': 'fit failed'})
        report['runs'].append(record)
        report['queued_remaining'] = len(queue)
        report['queue'] = [{'family': item['model']['family'],
                            'n_keplerians': item['model']['n_keplerians'],
                            'n_signals': _signal_count(item),
                            'depth': item.get('branch_depth', 0)} for item in queue]
        report['elapsed_seconds'] = time.monotonic() - start
        _save(report, output)
    report['queued_remaining'] = len(queue)
    report['elapsed_seconds'] = time.monotonic() - start
    report['limitations'] = ['The overall time budget is enforced between models, not inside a sampler.',
                             'Evidence errors are combined in quadrature, assuming independent estimates.',
                             'expand_inconclusive permits bounded exploration without accepting an evidence comparison; failed fits never count as evidence rejections.']
    return _save(report, output)
