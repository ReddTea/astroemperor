"""Opt-in integration of advisory activity diagnostics with Simulation.

Numerics and the external model controller live in separate modules. Importing
this mixin does not import a catalogue client, periodogram or plotting package.
"""
import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def json_value(value):
    """Convert diagnostics to strict JSON, representing unavailable numbers as null."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(result), indent=2, allow_nan=False) + '\n')
    return str(path)


def _prior_signature(entry):
    prior = entry.get('prior')
    arguments = entry.get('prargs')
    # Ignore normalization constants recomputed by ReddModel.refresh__.
    if prior in ('Uniform', 'Jeffreys', 'LogUniform', 'Fixed', 'Isotropic'):
        arguments = None
    elif prior == 'Normal' and arguments is not None:
        arguments = list(arguments)[:2]
    return json.dumps(json_value({'prior': prior, 'limits': entry.get('limits'),
                                 'fixed': entry.get('fixed'), 'prargs': arguments}), sort_keys=True)


def observation_fingerprint(observations):
    """Identity of the original fitting observations, never residual guidance."""
    canonical = {key: np.asarray(observations[key], dtype=float).tolist()
                 for key in ('time', 'rv', 'error', 'instrument')}
    encoded = json.dumps(json_value(canonical), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(encoded.encode('utf-8')).hexdigest()


class ActivityWorkflow:
    # Properties distinguish a user assignment of 1 Msun from the library's
    # historical 1 Msun default, including assignments made while disabled.
    @property
    def starmass(self):
        return self._starmass

    @starmass.setter
    def starmass(self, value):
        self._starmass = value
        if getattr(self, '_stellar_defaults_ready', False):
            self._explicit_starmass = True

    @property
    def starmass_err(self):
        return self._starmass_err

    @starmass_err.setter
    def starmass_err(self, value):
        self._starmass_err = value
        if getattr(self, '_stellar_defaults_ready', False):
            self._explicit_starmass_err = True

    def _init_activity_config(self):
        self.pre_analysis = False
        self.pre_analysis_config = {'stellar_catalogue': False, 'simbad': False}
        self.stellar_information = {}
        self.activity_diagnostics = None
        self.activity_post_diagnostics = {}
        self.activity_convergence = None
        self._stellar_defaults_ready = True
        self._explicit_starmass = False
        self._explicit_starmass_err = False
        self._activity_comparison_priors = {}
        self._activity_run_priors = {}
        self._activity_seeded_stages = set()
        self._activity_fitted_planets = set()
        self._empress_input = None
        self._cloak_managed_run = False

    def _activity_stellar_info(self):
        from .activity_inputs import stellar_information, _normal_stellar

        config = self.pre_analysis_config
        explicit = _normal_stellar(copy.deepcopy(config.get('stellar', {})))
        for name, entry in _normal_stellar(copy.deepcopy(self.stellar_information)).items():
            if 'value' in entry:
                explicit[name] = entry
            else:
                explicit.setdefault(name, {}).update(entry)
        for source in (config.get('stellar', {}), self.stellar_information):
            if 'instrument_offsets' in source:
                explicit.setdefault('instrument_offsets', {}).update(copy.deepcopy(source['instrument_offsets']))
        mass_entry = explicit.get('stellar_mass', {})
        if self._explicit_starmass and 'value' not in mass_entry:
            explicit['stellar_mass'] = {'value': self.starmass, 'source': 'Simulation.starmass', **mass_entry}
            if self._explicit_starmass_err and 'uncertainty' not in mass_entry:
                explicit['stellar_mass']['uncertainty'] = self.starmass_err
                explicit['stellar_mass']['uncertainty_source'] = 'Simulation.starmass_err'
        elif self._explicit_starmass_err and 'value' not in mass_entry:
            explicit.setdefault('stellar_mass', {})['uncertainty'] = self.starmass_err
        if self.rotation_period and 'rotation_period' not in explicit:
            explicit['rotation_period'] = {'value': self.rotation_period,
                                            'source': 'Simulation.rotation_period'}
            if getattr(self, 'rotation_period_err', None) is not None:
                explicit['rotation_period']['uncertainty'] = self.rotation_period_err
        # Astrometric reference solutions contain coordinates, not stellar
        # mass, spectral type, or a rotation measurement.
        reference = self.astrometry_reference
        local = {}
        if isinstance(reference, dict) and 'ra' in reference and 'dec' in reference:
            local['coordinates'] = {'value': {'ra': reference['ra'], 'dec': reference['dec']},
                                    'source': 'loaded astrometry_reference', 'unit': 'deg'}
        target = Path(self.read_loc) / 'datafiles' / self.starname
        path = Path(config.get('stellar_file', target / 'stellar_info.json'))
        self.stellar_info_path = str(path)
        if config.get('stellar_catalogue', False) or config.get('simbad', False):
            from .stellar_enrichment import enrich_stellar_information
            self.stellar_info = enrich_stellar_information(
                path, self.starname, target / 'AM', explicit=explicit,
                local_metadata=local, config=config)
        else:
            self.stellar_info = stellar_information(path, explicit=explicit, local_metadata=local)
        return self.stellar_info

    def run_pre_analysis(self, output=None, plots=False):
        """Compute and save diagnostics without constructing a model or sampler.

        Set ``pre_analysis=True`` before ``load_data``. Loading automatically
        calls this method; subsequent calls allow numerical configuration changes.
        """
        if not self.pre_analysis:
            return None
        from .activity import analyze, save_results, plot_periodograms

        observations = self.data_wrapper['RV'].get('diagnostics')
        if observations is None:
            raise ValueError('Set pre_analysis=True before load_data; reload the observations')
        paths = {Path(mode['PATH']) / filename for mode in self.data_wrapper if mode['use']
                 for filename in mode['filenames']}
        self.activity_input_files = [
            {'path': str(path.resolve()), 'sha256': sha256(path.read_bytes()).hexdigest()}
            for path in sorted(paths)]
        stellar = self._activity_stellar_info()
        result = analyze(observations, stellar=stellar, config=self.pre_analysis_config)
        result['workflow_configuration'] = json_value(self.pre_analysis_config)
        result['stellar_file'] = self.stellar_info_path
        result['initialization'] = []
        self.activity_diagnostics = result
        self.activity_post_diagnostics = {}
        self._activity_seeded_stages = set()
        self._activity_fitted_planets = set()
        destination = Path(output or self.pre_analysis_config.get('output_dir') or
                           Path(self.save_loc or '.') / 'activity' / self.starname / 'pre_analysis')
        self.activity_output_directory = str(destination)
        self.activity_output_paths = save_results(result, destination)
        if plots:
            figures = plot_periodograms(result, destination / 'plots')
            import matplotlib.pyplot as plt
            for figure in figures:
                plt.close(figure)
        return result

    def _activity_prepare_initialization(self):
        if not self.pre_analysis or not self.activity_diagnostics:
            return
        if not self.pre_analysis_config.get('initialize', True):
            return
        residual = self.activity_post_diagnostics.get('deterministic_residual')
        diagnostic = residual or self.activity_diagnostics
        stage = ('residual', len(self._activity_fitted_planets)) if residual else ('pre', 0)
        if stage in self._activity_seeded_stages:
            return
        candidates = [candidate for series in diagnostic.get('periodograms', [])
                      if series.get('kind') in ('rv', 'residual') and
                      series.get('instrument') == 'combined'
                      for candidate in series.get('candidates', [])
                      if candidate.get('significant') and not candidate.get('poorly_resolved')]
        candidates.sort(key=lambda candidate: candidate['power'], reverse=True)
        records = self.activity_diagnostics.setdefault('initialization', [])
        all_times = np.concatenate([np.asarray(item['time'], dtype=float)
                                    for item in self.data_wrapper['RV']['diagnostics']])
        finite_times = all_times[np.isfinite(all_times)]
        baseline = float(np.ptp(finite_times)) if finite_times.size else 0.
        for block in self.blocks__:
            if block.type_ != 'Keplerian' or block.number_ in self._activity_fitted_planets:
                continue
            periods = [p for p in block if p.name.split()[0] in ('Period', 'lPeriod')]
            if len(periods) != 1:
                records.append({'block': block.name_, 'skipped': 'ambiguous period parameter'})
                continue
            parameter = periods[0]
            if parameter.fixed is not None or any(v is not None for v in parameter.init_pos):
                continue
            low, high = parameter.limits
            if low is None or high is None or not np.isfinite([low, high]).all() or low >= high:
                continue
            for candidate in candidates:
                period = float(candidate['period'])
                value = np.log(period) if parameter.name.startswith('lPeriod ') else period
                if not low < value < high:
                    continue
                df = self.pre_analysis_config.get('initialization_width_resolution', 0.1) / max(baseline, 1.)
                f = 1. / period
                bounds = np.array([1. / (f + df), 1. / max(f - df, f * 0.5)])
                if parameter.name.startswith('lPeriod '):
                    bounds = np.log(bounds)
                bounds = [max(low, float(bounds[0])), min(high, float(bounds[1]))]
                if bounds[0] < bounds[1]:
                    parameter.init_pos = bounds
                    records.append({'parameter': parameter.name, 'candidate_id': candidate['id'],
                                    'stage': stage[0], 'init_pos': bounds,
                                    'limits': list(parameter.limits), 'prior_changed': False})
                    self._activity_seeded_stages.add(stage)
                    # Only one newly introduced signal per residual analysis.
                    return

    def _activity_capture_priors(self):
        if not self.pre_analysis:
            return
        attrs = ('name', 'limits', 'prior', 'prargs', 'fixed', 'init_pos', 'unit')
        self._activity_run_priors = {}
        for block in self.blocks__:
            for parameter in block:
                entry = {name: copy.deepcopy(getattr(parameter, name, None)) for name in attrs}
                self._activity_run_priors[parameter.name] = entry
                self._activity_comparison_priors.setdefault(parameter.name, copy.deepcopy(entry))

    def _activity_postprocess(self):
        """Keep deterministic and conditional GP residual diagnostics distinct."""
        if not self.pre_analysis or not self.switch_RV:
            return
        from .activity import analyze, save_results

        module = self._temp_model_module
        support = getattr(module, 'my_model_support', self.temp_model_func)
        theta = np.asarray(self.ajuste).copy()
        # Legacy my_model_support expects the expanded vector, while its GP
        # wrapper inserts fixed parameters before calling it.
        if self.switch_celerite and not self._joint_settings and len(theta) != len(self.model.mod_fixed):
            for index in self.model.A_:
                theta = np.insert(theta, index, self.model.mod_fixed[index])
        deterministic, _ = support(theta)
        conditional = None
        if self.switch_celerite:
            conditional, _ = self.temp_model_func(np.asarray(self.ajuste).copy())
        observations = self.data_wrapper['RV']['diagnostics']
        flags = self.my_data['Flag'].to_numpy()
        for stage, prediction in [('deterministic_residual', deterministic),
                                  ('conditional_gp_residual', conditional)]:
            if prediction is None:
                continue
            residual = self.my_data['RV'].to_numpy() - prediction
            overrides = {}
            for item in observations:
                instrument = item['instrument']
                mask = flags == instrument
                original_rows = self.my_data.index.to_numpy()[mask].astype(int)
                values = np.full(len(item['time']), np.nan)
                values[original_rows] = residual[mask]
                overrides[instrument] = values
            result = analyze(observations, stellar=self.stellar_info,
                             config=self.pre_analysis_config, rv_override=overrides, stage=stage)
            result['residual_definition'] = stage
            if conditional is not None:
                result.setdefault('limitations', []).append(
                    'A peak removed by conditional GP prediction does not establish a nonplanetary origin.')
            self.activity_post_diagnostics[stage] = result
            save_results(result, Path(self.saveplace) / 'diagnostics' / stage)
        self._activity_fitted_planets = {b.number_ for b in self.blocks__ if b.type_ == 'Keplerian'}
        offsets = {}
        for block in self.blocks__:
            if block.type_ == 'Offset':
                for parameter in block:
                    number = int(parameter.name.rsplit(' ', 1)[-1])
                    original = observations[number - 1]
                    # Input RV centering is historical and unweighted. Retain
                    # both fitted model-frame offset and original RV zero point.
                    centering = original.get('input_centering', float(np.nanmean(original['rv'])))
                    offsets[str(number)] = {'label': original['label'], 'unit': 'm/s',
                                            'model_offset': parameter.value,
                                            'input_centering': centering,
                                            'value': parameter.value + centering,
                                            'uncertainty': json_value(getattr(parameter, 'std', None)),
                                            'uncertainty_source': 'fitted posterior standard deviation'
                                                if getattr(parameter, 'std', None) is not None else None,
                                            'source': str(self.saveplace)}
        self.stellar_info['instrument_offsets'] = offsets
        write_json(self.stellar_info_path, self.stellar_info)
        save_results(self.activity_diagnostics, Path(self.saveplace) / 'diagnostics' / 'pre_analysis')
        self.activity_fit_result(Path(self.saveplace) / 'diagnostics' / 'fit_result.json')

    def activity_fit_result(self, output=None):
        """Export a controller input; this also works for an unfitted prepared model.

        Unfitted exports have unavailable evidence and must not be used as an
        accepted evidence comparison. Posterior values only seed initialization.
        """
        if not self.pre_analysis:
            raise ValueError('activity_fit_result requires pre_analysis=True')
        config_names = ('keplerian_parameterisation', 'switch_SA', 'switch_SA_pro',
                        'switch_celerite', 'switch_jitter', 'switch_dynamics', 'acceleration', 'accel_unit',
                        'moav', 'sinusoid', 'magnetic_cycle', 'use_c', 'starmass', 'starmass_err',
                        'jitter_limits', 'jitter_prargs', 'eccentricity_limits', 'eccentricity_prargs',
                        'my_kernel', 'astrometry_data', 'astrometry_reference', 'astrometry_solutions',
                        'astrometry_iad_options', 'astrometry_mode', 'hipparcos', 'joint_astrometry_inputs', 'astrometric_noise',
                        'rv_time_scale', 'astrometry_orbit_limits', 'instrument_names_RV',
                        'multiprocess_method', 'backend_bool', 'gaussian_mixtures_fit',
                        'delete_chains_after_run')
        configuration = {name: copy.deepcopy(getattr(self, name)) for name in config_names if hasattr(self, name)}
        for name in ('plot_all', 'plot_keplerian_model', 'plot_astrometric_model',
                     'plot_hipparcos', 'plot_gdr4', 'plot_posteriors',
                     'plot_gaussian_mixtures', 'plot_histograms', 'plot_betas',
                     'plot_rates', 'plot_beta_density', 'plot_trace',
                     'plot_corner_dfm', 'plot_periodogram'):
            configuration[name] = {key: copy.deepcopy(value) for key, value in getattr(self, name).items()
                                   if not callable(value)}
        if configuration.get('joint_astrometry_inputs'):
            from ..astrometry.astrometry_inputs import encode_joint_inputs
            configuration['joint_astrometry_inputs'] = encode_joint_inputs(self.joint_astrometry_inputs)
        configuration['constrain'] = dict(copy.deepcopy(self.constrain), method='None')
        engine = getattr(self, 'engine__', None)
        if engine:
            configuration['engine'] = engine.__name__
            configuration['engine_config'] = copy.deepcopy(self.engine_config)
            configuration['run_config'] = copy.deepcopy(self.run_config)
        blocks, planets = [], []
        for block in self.blocks__:
            parameters = []
            for parameter in block:
                prior = self._activity_run_priors.get(parameter.name)
                if prior is None:
                    prior = {key: copy.deepcopy(getattr(parameter, key, None)) for key in
                             ('name', 'limits', 'prior', 'prargs', 'fixed', 'init_pos', 'unit')}
                entry = dict(prior, value=parameter.value,
                             value_range=copy.deepcopy(getattr(parameter, 'value_range', None)))
                parameters.append(entry)
            record = {'type': block.type_, 'name': block.name_, 'number': getattr(block, 'number_', None),
                      'parameterisation': block.parameterisation, 'parameters': parameters}
            blocks.append(record)
            if block.type_ == 'Keplerian':
                values = {p.name.split()[0]: p.fixed if p.fixed is not None else p.value for p in block}
                period = values.get('Period')
                if period is None and np.isfinite(values.get('lPeriod', np.nan)):
                    period = float(np.exp(values['lPeriod']))
                amplitude = values.get('Amplitude')
                if amplitude is None and 'Amp_sin' in values:
                    amplitude = values['Amp_sin']**2 + values['Amp_cos']**2
                planets.append({'number': block.number_, 'period': period, 'amplitude': amplitude,
                                'parameters': parameters})
        narrowed = any(_prior_signature(self._activity_comparison_priors.get(name, prior)) != _prior_signature(prior)
                       for name, prior in self._activity_run_priors.items())
        convergence = getattr(self, 'activity_convergence', None)
        if convergence is None and getattr(self, 'autocorr_time_warn', None):
            convergence = False
        observations = {'time': self.my_data['BJD'].to_numpy(), 'rv': self.my_data['RV'].to_numpy(),
                        'error': self.my_data['eRV'].to_numpy(), 'instrument': self.my_data['Flag'].to_numpy()}
        result = {'schema_version': 1, 'run_id': str(Path(self.saveplace).resolve()) if self.saveplace else 'unfitted',
                  'data': {'target': self.starname, 'read_loc': str(Path(self.read_loc or '.').resolve()) + '/',
                           'include_data': [mode['KEY'] for mode in self.data_wrapper if mode['use']],
                           'input_files': self.activity_input_files,
                           'pre_analysis_config': self.pre_analysis_config},
                  'stellar_assignment_provenance': {
                      'starmass_explicit': self._explicit_starmass,
                      'starmass_err_explicit': self._explicit_starmass_err},
                  'configuration': configuration, 'blocks': blocks, 'planets': planets,
                  'comparison_priors': self._activity_comparison_priors,
                  'evidence_comparison_status': 'exploratory_data_dependent_priors' if narrowed else 'unassessed',
                  'evidence': {'logZ': self.evidence[0], 'error': self.evidence[1],
                               'converged': convergence,
                               'status': 'available' if np.isfinite(self.evidence[0]) else 'unfitted'},
                  'observations': observations,
                  'observation_fingerprint': observation_fingerprint(observations),
                  'stellar': self.stellar_info, 'diagnostics': self.activity_diagnostics,
                  'residual_diagnostics': self.activity_post_diagnostics}
        result = json_value(result)
        if getattr(self, '_empress_input', None) is not None:
            result['data']['empress'] = json_value(copy.deepcopy(self._empress_input))
        if getattr(self, '_cloak_run_inputs', None) is not None:
            result['data']['cloak_run_inputs'] = json_value(copy.deepcopy(self._cloak_run_inputs))
        if output is not None:
            write_json(output, result)
        return result
