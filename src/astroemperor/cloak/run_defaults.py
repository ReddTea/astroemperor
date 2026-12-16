"""Shared EMPEROR defaults for CLOAK preparation and saved suggestions.

These defaults belong to the controller; constructing a bare Simulation retains
the library's existing configuration. Explicit run and scientific settings in a
saved suggestion take precedence, so a search keeps its comparison priors.
"""
from copy import deepcopy
import re

import numpy as np

from ..block_repo import physical_astrometry_offset_limits


def _merge(base, changes):
    result = deepcopy(base)
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def rv_kmax(rv):
    """Use the original, instrument-centered fitting RVs, in m/s."""
    values = np.asarray(rv, dtype=float)
    if values.size and not np.isfinite(values).all():
        raise ValueError('CLOAK RV amplitudes require finite observations')
    return max(1000.0, 3.0 * float(np.std(values))) if values.size else 1000.0


def run_configuration(configuration=None):
    """Return independent copies of the default run profile and any overrides."""
    configuration = deepcopy(configuration or {})
    if configuration.get('engine', 'reddemcee') == 'reddemcee':
        engine = configuration.get('engine_config', {})
        # Normalize saved overrides before merging, including explicit False.
        # An explicitly supplied canonical key takes precedence.
        for legacy_key in ('vectorised', 'vectorize'):
            if legacy_key in engine:
                engine.setdefault('vectorise', engine.pop(legacy_key))
    betas = np.geomspace(1.0, 0.001, 12).tolist()
    betas[-1] = 0.0
    defaults = {
        'engine': 'reddemcee', 'multiprocess_method': 1, 'backend_bool': False,
        'gaussian_mixtures_fit': False, 'acceleration': 0,
        'delete_chains_after_run': True,
        'jitter_prargs': [0, 15], 'eccentricity_prargs': [0, 0.1],
        'astrometry_mode': 'GDR4_ONLY',
        'astrometric_noise': {'gaia': {
            'fit_jitter': True, 'jitter_prior': {
                'prior': 'Uniform', 'limits': [0.0, 5.0]},
            'fit_error_scale': False, 'error_scale': 1.0}},
        'engine_config': {
            'setup': [12, 256, 40_000, 1], 'ntemps': 12, 'vectorise': True,
            'tsw_history': True, 'smd_history': True, 'adapt_tau': 100,
            'adapt_nu': 1.0, 'adapt_mode': 'SAR', 'betas': betas},
        'run_config': {'burnin': 0.5},
        'plot_all': {'format': 'png'},
        'plot_keplerian_model': {'format': 'pdf'},
        'plot_astrometric_model': {'format': 'pdf'},
        'plot_hipparcos': {'format': 'pdf'},
        'plot_gdr4': {'format': 'pdf'},
        'plot_posteriors': {'temps': [0], 'format': 'png'},
        'plot_gaussian_mixtures': {'plot': False, 'format': 'png'},
        'plot_histograms': {'plot': False, 'format': 'png'},
        'plot_betas': {'format': 'png'},
        'plot_rates': {'format': 'png'},
        'plot_beta_density': {'format': 'png'},
        'plot_trace': {'format': 'png'},
        'plot_corner_dfm': {'format': 'png'},
        'plot_periodogram': {'format': 'png'},
    }
    result = _merge(defaults, configuration)
    # A caller selecting another engine owns its engine-specific options.
    if result['engine'] != 'reddemcee':
        result['engine_config'] = deepcopy((configuration or {}).get('engine_config', {}))
        result['run_config'] = deepcopy((configuration or {}).get('run_config', {}))
    else:
        engine = result['engine_config']
        # Older scalar profiles predate the batched Simulation default.
        if not engine['vectorise']:
            engine.setdefault('batch_temperatures', False)
        ntemps = int(engine['setup'][0])
        engine['ntemps'] = ntemps
        if 'betas' not in (configuration or {}).get('engine_config', {}) and ntemps != 12:
            engine['betas'] = np.geomspace(1.0, 0.001, ntemps).tolist()
            engine['betas'][-1] = 0.0
    # Legacy/RV snapshots explicitly select no joint mode. Their native loader
    # does not accept joint noise configuration.
    if result['astrometry_mode'] in (None, 'GOST'):
        result['astrometric_noise'] = deepcopy((configuration or {}).get('astrometric_noise', {}))
    return result


def empress_configuration(kmax, configuration=None):
    """Independent RV family supports plus explicit engineering start widths."""
    def prior(limits, name='Uniform', prargs=None):
        return {'prior': name, 'limits': limits, 'prargs': prargs}

    defaults = {
        'mode': 'GDR4_ONLY',
        'priors': {
            'Offset': prior([-kmax, kmax]),
            'Jitter': prior([1e-4, kmax], 'Normal', [0, 15]),
            'Period': prior([1.1, 20_000.0]),
            'Amplitude': prior([0.5, kmax]),
            'Phase': prior([0.0, 2 * np.pi]),
            'Eccentricity': prior([0.0, 1.0], 'Normal', [0, 0.1]),
            'Longitude': prior([0.0, 2 * np.pi]),
        },
        'initial_half_widths': {
            'Offset': 1.0, 'Period': 0.1, 'Amplitude': 0.5,
            'Phase': 0.1, 'Eccentricity': 0.05, 'Longitude': 0.1},
    }
    return _merge(defaults, configuration)


def parameter_defaults(simulation, kmax=None):
    """Return prior/start defaults using the actual, fully numbered block names."""
    if kmax is None:
        kmax = rv_kmax(simulation.my_data['RV'])
    priors, initials = {}, {}
    for block in simulation.blocks__:
        for parameter in block:
            name = parameter.name
            family = re.sub(r' \d+$', '', name)
            limits = None
            prior, prargs = 'Uniform', None
            if re.fullmatch(r'Offset \d+', name):
                limits = [-kmax, kmax]
            elif re.fullmatch(r'Jitter \d+', name):
                limits, prior, prargs = [1e-4, kmax], 'Normal', list(getattr(simulation, 'jitter_prargs', [0, 15]))
            elif family == 'Period':
                limits = [1.1, 20_000.0]
            elif family == 'lPeriod':
                limits = np.log([1.1, 20_000.0]).tolist()
            elif family == 'Amplitude':
                limits = [0.5, kmax]
            elif family == 'Eccentricity':
                limits = list(getattr(simulation, 'eccentricity_limits', [0, 1]))
                prior, prargs = 'Normal', list(getattr(simulation, 'eccentricity_prargs', [0, 0.1]))
                initials[name] = [0.0, 0.1]
            elif family == 'Inclination':
                limits, prior = [0.0, np.pi], 'Isotropic'
                initials[name] = [np.pi / 2 - 0.1, np.pi / 2 + 0.1]
            elif family == 'Omega':
                limits = [0.0, 2 * np.pi]
                initials[name] = [np.pi - 0.1, np.pi + 0.1]
            elif name in ('Offset RA*', 'Offset DE', 'Offset PLX', 'Offset pm RA*', 'Offset pm DE'):
                reference = ((getattr(simulation, 'data_AM', None) or {}).get('fit_reference')
                             or getattr(simulation, 'astrometry_reference', None))
                offset_names = ('Offset RA*', 'Offset DE', 'Offset PLX', 'Offset pm RA*', 'Offset pm DE')
                limits = physical_astrometry_offset_limits(
                    [[-100., 100.] for _ in offset_names], reference,
                    extend_default=True)[offset_names.index(name)]
                initials[name] = [-0.1, 0.1]
            elif getattr(parameter, 'noise_kind', None) == 'jitter':
                limits = [0.0, 5.0]
            if limits is not None:
                priors[name] = {'limits': limits, 'prior': prior, 'prargs': prargs,
                                'fixed': parameter.fixed}
            if parameter.fixed is not None:
                initials.pop(name, None)
    return priors, initials


def complete_suggestion(simulation, suggestion):
    """Fill new native coordinates without changing saved comparison priors."""
    result = deepcopy(suggestion)
    priors, initials = parameter_defaults(simulation)
    # Include native joint coordinates (for example systemic RV and a fixed
    # unit error scale) in the reviewable run declaration as well.
    for block in simulation.blocks__:
        for parameter in block:
            priors.setdefault(parameter.name, {
                key: deepcopy(getattr(parameter, key, None))
                for key in ('limits', 'prior', 'prargs', 'fixed')})
    declarations = (result.get('data', {}).get('empress', {}).get('preparation', {})
                    .get('independent_configuration', {}).get('priors', {}))
    for name, attrs in priors.items():
        declaration = declarations.get(name, declarations.get(re.sub(r' \d+$', '', name), {}))
        attrs = _merge(attrs, declaration)
        result['prior_conditions'].setdefault(name, attrs)
    # An unfitted handoff is an initial template, not an evidence comparison.
    # Make its physical truncation explicit. A previously fitted prior must not
    # be silently changed, as its evidence has a different normalization.
    reference = ((getattr(simulation, 'data_AM', None) or {}).get('fit_reference')
                 or getattr(simulation, 'astrometry_reference', None))
    if reference is not None:
        names = ('Offset RA*', 'Offset DE', 'Offset PLX', 'Offset pm RA*', 'Offset pm DE')
        for index in (1, 2):
            name = names[index]
            prior = result['prior_conditions'].get(name)
            if not prior or prior.get('limits') is None:
                continue
            bounds = [[-np.inf, np.inf] for _ in names]
            bounds[index] = list(prior['limits'])
            physical = physical_astrometry_offset_limits(bounds, reference)[index]
            if physical != list(prior['limits']):
                if result.get('parent_evidence', {}).get('status') != 'unfitted':
                    raise ValueError(f'{name} saved prior crosses a physical boundary; '
                                     'refit a baseline with a physical prior before comparing evidence')
                fixed = prior.get('fixed')
                if fixed is not None and not physical[0] <= fixed <= physical[1]:
                    raise ValueError(f'{name} fixed value is outside physical support')
                original = list(prior['limits'])
                prior['limits'] = physical
                if prior.get('prior') == 'Uniform':
                    prior['prargs'] = float(np.log(1. / (physical[1] - physical[0])))
                result.setdefault('physical_prior_adjustments', []).append(
                    {'parameter': name, 'original_limits': original, 'limits': physical,
                     'reason': 'unfitted template intersected with physical astrometry support'})
                interval = result['initial_positions'].get(name)
                if interval is not None:
                    interval = [max(interval[0], physical[0]), min(interval[1], physical[1])]
                    if interval[0] < interval[1]:
                        result['initial_positions'][name] = interval
                    else:
                        result['initial_positions'].pop(name)
    for name, interval in initials.items():
        prior = result['prior_conditions'].get(name, {})
        limits = prior.get('limits')
        if (prior.get('fixed') is None and limits is not None
                and limits[0] <= interval[0] < interval[1] <= limits[1]):
            result['initial_positions'].setdefault(name, interval)
    return result
