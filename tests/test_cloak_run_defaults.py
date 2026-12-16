"""CLOAK run profiles and native model handoffs, without launching a sampler."""

import contextlib
from copy import deepcopy
import io
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from astroemperor import Simulation
from astroemperor.cloak.activity_workflow import json_value
from astroemperor.cloak.run_defaults import (
    complete_suggestion, empress_configuration, parameter_defaults,
    run_configuration, rv_kmax,
)
from astroemperor.cloak.search import (
    DEFAULT_CONFIG, _base_suggestion, _conditions, prepare_suggestion,
)
from test_joint_astrometry import ANCHOR, scans


PLOT_FORMATS = {
    'plot_keplerian_model': 'pdf', 'plot_astrometric_model': 'pdf',
    'plot_hipparcos': 'pdf', 'plot_gdr4': 'pdf',
    'plot_all': 'png', 'plot_posteriors': 'png', 'plot_histograms': 'png',
    'plot_betas': 'png', 'plot_rates': 'png', 'plot_beta_density': 'png',
    'plot_trace': 'png', 'plot_corner_dfm': 'png', 'plot_periodogram': 'png',
    'plot_gaussian_mixtures': 'png',
}


class CloakRunProfileTests(unittest.TestCase):
    def test_default_sampling_and_plot_profile(self):
        config = run_configuration()
        self.assertEqual(config['engine'], 'reddemcee')
        self.assertEqual(config['multiprocess_method'], 1)
        self.assertFalse(config['backend_bool'])
        self.assertTrue(config['delete_chains_after_run'])
        self.assertFalse(config['gaussian_mixtures_fit'])
        self.assertEqual(config['astrometry_mode'], 'GDR4_ONLY')
        self.assertEqual(config['acceleration'], 0)
        self.assertEqual(config['jitter_prargs'], [0, 15])
        self.assertEqual(config['eccentricity_prargs'], [0, 0.1])
        engine = config['engine_config']
        self.assertEqual(engine['setup'], [12, 256, 40_000, 1])
        self.assertEqual(engine['ntemps'], 12)
        self.assertTrue(engine['vectorise'])
        self.assertTrue(engine['tsw_history'])
        self.assertTrue(engine['smd_history'])
        self.assertEqual(engine['adapt_tau'], 100)
        self.assertEqual(engine['adapt_nu'], 1.0)
        self.assertEqual(engine['adapt_mode'], 'SAR')
        expected_betas = np.geomspace(1, 0.001, 12)
        expected_betas[-1] = 0
        np.testing.assert_allclose(engine['betas'], expected_betas)
        self.assertEqual(config['run_config']['burnin'], 0.5)
        self.assertEqual(config['plot_posteriors']['temps'], [0])
        self.assertFalse(config['plot_gaussian_mixtures']['plot'])
        self.assertFalse(config['plot_histograms']['plot'])
        noise = config['astrometric_noise']['gaia']
        self.assertTrue(noise['fit_jitter'])
        self.assertEqual(noise['jitter_prior'], {'prior': 'Uniform', 'limits': [0., 5.]})
        self.assertFalse(noise['fit_error_scale'])
        self.assertEqual(noise['error_scale'], 1.)

    def test_model_plots_default_to_pdf_and_every_other_plot_defaults_to_png(self):
        config = run_configuration()
        with contextlib.redirect_stdout(io.StringIO()):
            simulation = Simulation()
        plots = {name for name, options in vars(simulation).items()
                 if name.startswith('plot_') and isinstance(options, dict)}
        self.assertEqual(set(PLOT_FORMATS), plots)
        for name, expected in PLOT_FORMATS.items():
            with self.subTest(plot=name):
                self.assertEqual(config[name]['format'], expected)

    def test_explicit_overrides_remain_independent_and_ladder_matches_setup(self):
        overrides = {'engine_config': {'setup': [3, 20, 60, 2], 'adapt_tau': 25},
                     'run_config': {'burnin': 0.2},
                     'plot_posteriors': {'temps': [0, 1]}}
        original = deepcopy(overrides)
        config = run_configuration(overrides)
        self.assertEqual(overrides, original)
        self.assertEqual(config['engine_config']['ntemps'], 3)
        self.assertEqual(config['engine_config']['betas'], [1., np.sqrt(0.001), 0.])
        self.assertEqual(config['engine_config']['adapt_tau'], 25)
        self.assertTrue(config['engine_config']['vectorise'])
        self.assertEqual(config['run_config']['burnin'], 0.2)
        self.assertEqual(config['plot_posteriors']['temps'], [0, 1])
        config['engine_config']['setup'][0] = 5
        config['astrometric_noise']['gaia']['jitter_prior']['limits'][1] = 2.
        self.assertEqual(overrides, original)
        self.assertEqual(run_configuration()['engine_config']['setup'][0], 12)
        self.assertEqual(run_configuration()['astrometric_noise']['gaia']['jitter_prior']['limits'], [0., 5.])
        explicit = run_configuration({'engine_config': {'setup': [3, 20, 60, 2],
                                                        'betas': [1., .2, 0.]}})
        self.assertEqual(explicit['engine_config']['betas'], [1., .2, 0.])

    def test_saved_vectorisation_keys_migrate_before_default_merge(self):
        for legacy_key in ('vectorised', 'vectorize'):
            for value in (False, True):
                with self.subTest(key=legacy_key, value=value):
                    overrides = {'engine_config': {legacy_key: value}}
                    original = deepcopy(overrides)
                    engine = run_configuration(overrides)['engine_config']
                    self.assertIs(engine['vectorise'], value)
                    if not value:
                        self.assertFalse(engine['batch_temperatures'])
                    self.assertNotIn(legacy_key, engine)
                    self.assertEqual(overrides, original)

    def test_canonical_vectorise_overrides_legacy_saved_value(self):
        for value in (False, True):
            engine = run_configuration({'engine_config': {
                'vectorise': value, 'vectorised': not value,
                'vectorize': not value}})['engine_config']
            self.assertIs(engine['vectorise'], value)
            self.assertNotIn('vectorised', engine)
            self.assertNotIn('vectorize', engine)

    def test_other_engine_keeps_its_own_engine_options(self):
        config = run_configuration({'engine': 'dynesty',
                                    'engine_config': {'nlive': 300},
                                    'run_config': {'maxiter': 50},
                                    'astrometry_mode': None})
        self.assertEqual(config['engine_config'], {'nlive': 300})
        self.assertEqual(config['run_config'], {'maxiter': 50})
        self.assertEqual(config['astrometric_noise'], {})

    def test_rv_amplitude_support_uses_floor_or_full_observed_spread(self):
        self.assertEqual(rv_kmax([]), 1000.)
        self.assertEqual(rv_kmax([-2., 0., 2.]), 1000.)
        self.assertEqual(rv_kmax([-1000., 1000.]), 3000.)
        self.assertEqual(rv_kmax([50_000., 52_000.]), 3000.)
        with self.assertRaisesRegex(ValueError, 'finite'):
            rv_kmax([0., np.nan])

    def test_empress_defaults_keep_number_specific_declarations(self):
        explicit = {'mode': 'RV_ONLY', 'priors': {
            'Amplitude 2': {'prior': 'Normal', 'limits': [2., 15.], 'prargs': [7., 1.]}}}
        original = deepcopy(explicit)
        config = empress_configuration(3000., explicit)
        self.assertEqual(explicit, original)
        self.assertEqual(config['mode'], 'RV_ONLY')
        self.assertEqual(config['priors']['Offset']['limits'], [-3000., 3000.])
        self.assertEqual(config['priors']['Jitter']['limits'], [1e-4, 3000.])
        self.assertEqual(config['priors']['Jitter']['prargs'], [0, 15])
        self.assertEqual(config['priors']['Period']['limits'], [1.1, 20_000.])
        self.assertEqual(config['priors']['Amplitude']['limits'], [.5, 3000.])
        self.assertEqual(config['priors']['Eccentricity']['prargs'], [0, .1])
        self.assertEqual(config['priors']['Amplitude 2'], explicit['priors']['Amplitude 2'])
        self.assertGreater(config['initial_half_widths']['Period'], 0.)


class CloakNativeRunDefaultsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        rv = self.root / 'datafiles' / 'target' / 'RV'
        rv.mkdir(parents=True)
        # Reverse creation order catches accidental dependence on directory order.
        for number, filename in ((1, 'z_LICK.vels'), (0, 'a_KECK04.vels')):
            time = 2457000. + np.arange(30) * 2.3 + number * .2
            velocity = (2 * np.arange(30) % 7 - 3) * 800. + number * 50_000.
            np.savetxt(rv / filename, np.column_stack((time, velocity, np.full(30, 3.))))
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        for method in ('run', 'autorun'):
            guard = patch.object(Simulation, method, side_effect=AssertionError('Preparation launched sampling'))
            guard.start()
            self.addCleanup(guard.stop)

    def suggestion(self, planets=2):
        return {'configuration': {'astrometry_mode': None},
                'model': {'family': 'keplerian', 'n_keplerians': planets},
                'data': {'target': 'target', 'read_loc': str(self.root) + '/',
                         'include_data': ['RV'], 'pre_analysis_config': {
                             'max_frequencies': 64, 'window_max_frequencies': 64,
                             'alias_max_comparisons': 1}},
                'prior_conditions': {}, 'initial_positions': {}, 'add_condition_calls': []}

    def prepare(self, suggestion=None, output='prepared'):
        simulation = prepare_suggestion(suggestion or self.suggestion(),
                                        output_directory=self.root / output)
        simulation.apply_conditions()
        return simulation

    def test_preparation_applies_profile_and_every_instrument_and_planet(self):
        sim = self.prepare()
        self.assertEqual(sim.engine__.__name__, 'reddemcee')
        self.assertEqual(list(sim.engine_config['setup']), [12, 256, 40_000, 1])
        self.assertTrue(sim.engine_config['vectorise'])
        self.assertEqual(sim.run_config['burnin'], .5)
        self.assertEqual(sim.multiprocess_method, 1)
        self.assertFalse(sim.backend_bool)
        self.assertTrue(sim.delete_chains_after_run)
        self.assertTrue(sim._cloak_managed_run)
        self.assertFalse(sim.gaussian_mixtures_fit)
        self.assertEqual(sim.acceleration, 0)
        for name, expected in PLOT_FORMATS.items():
            with self.subTest(plot=name):
                self.assertEqual(getattr(sim, name)['format'], expected)
        parameters = {p.name: p for block in sim.blocks__ for p in block}
        kmax = max(1000., 3 * np.std(sim.my_data['RV']))
        self.assertGreater(kmax, 1000.)
        for number in (1, 2):
            self.assertEqual(parameters[f'Offset {number}'].limits, [-kmax, kmax])
            self.assertEqual(parameters[f'Jitter {number}'].limits, [1e-4, kmax])
            self.assertEqual(parameters[f'Jitter {number}'].prargs, [0, 15])
            self.assertEqual(parameters[f'Period {number}'].limits, [1.1, 20_000.])
            self.assertEqual(parameters[f'Amplitude {number}'].limits, [.5, kmax])
            self.assertEqual(parameters[f'Eccentricity {number}'].init_pos, [0., .1])

    def test_saved_snapshot_roundtrip_keeps_execution_and_plot_settings(self):
        sim = self.prepare()
        snapshot = sim.activity_fit_result()
        encoded = json.loads(json.dumps(snapshot, allow_nan=False))
        for name in ('multiprocess_method', 'backend_bool', 'gaussian_mixtures_fit',
                     'delete_chains_after_run',
                     'plot_posteriors', 'plot_gaussian_mixtures', 'plot_histograms'):
            self.assertIn(name, encoded['configuration'])
        for name, expected in PLOT_FORMATS.items():
            with self.subTest(saved_plot=name):
                self.assertEqual(encoded['configuration'][name]['format'], expected)
                self.assertNotIn('function', encoded['configuration'][name])
        suggestion = _conditions(_base_suggestion(encoded, DEFAULT_CONFIG))
        restored = self.prepare(suggestion, output='reloaded')
        self.assertEqual(restored.engine_config, sim.engine_config)
        self.assertEqual(restored.run_config, sim.run_config)
        self.assertTrue(encoded['configuration']['delete_chains_after_run'])
        self.assertTrue(restored.delete_chains_after_run)
        self.assertTrue(restored._cloak_managed_run)
        self.assertEqual(restored.plot_posteriors['temps'], [0])
        self.assertFalse(restored.plot_gaussian_mixtures['plot'])
        self.assertFalse(restored.plot_histograms['plot'])
        for name, expected in PLOT_FORMATS.items():
            with self.subTest(restored_plot=name):
                self.assertEqual(getattr(restored, name)['format'], expected)
                original_options = getattr(sim, name)
                restored_options = getattr(restored, name)
                original_saved = {key: value for key, value in original_options.items()
                                  if not callable(value)}
                restored_saved = {key: value for key, value in restored_options.items()
                                  if not callable(value)}
                self.assertEqual(json_value(restored_saved), json_value(original_saved))
                if 'function' in original_options:
                    self.assertTrue(callable(restored_options['function']))
                    self.assertIs(restored_options['function'], original_options['function'])
        original = {p.name: p for block in sim.blocks__ for p in block}
        for block in restored.blocks__:
            for parameter in block:
                self.assertEqual(parameter.limits, original[parameter.name].limits)
                self.assertEqual(parameter.fixed, original[parameter.name].fixed)

    def test_explicit_plot_format_overrides_survive_preparation_and_saved_reload(self):
        suggestion = self.suggestion()
        suggestion['configuration'].update(
            plot_keplerian_model={'format': 'svg', 'errors': False},
            plot_betas={'format': 'pdf'})
        sim = self.prepare(suggestion)
        snapshot = json.loads(json.dumps(sim.activity_fit_result(), allow_nan=False))
        restored = self.prepare(_conditions(_base_suggestion(snapshot, DEFAULT_CONFIG)),
                                output='reloaded')
        for simulation in (sim, restored):
            self.assertEqual(simulation.plot_keplerian_model['format'], 'svg')
            self.assertFalse(simulation.plot_keplerian_model['errors'])
            self.assertEqual(simulation.plot_betas['format'], 'pdf')
            self.assertEqual(simulation.plot_gdr4['format'], 'pdf')
            self.assertEqual(simulation.plot_histograms['format'], 'png')

    def test_explicit_saved_priors_fixed_parameters_and_starts_survive(self):
        suggestion = self.suggestion()
        suggestion['prior_conditions'] = {
            'Period 2': {'limits': [10., 20.], 'prior': 'Uniform', 'fixed': None},
            'Eccentricity 1': {'limits': [0., 1.], 'prior': 'Uniform', 'fixed': 0.}}
        suggestion['initial_positions'] = {'Period 2': [12.9, 13.1],
                                           'Eccentricity 2': [.02, .04]}
        suggestion = _conditions(suggestion)
        original = deepcopy(suggestion)
        sim = self.prepare(suggestion)
        self.assertEqual(suggestion, original)
        parameters = {p.name: p for block in sim.blocks__ for p in block}
        self.assertEqual(parameters['Period 2'].limits, [10., 20.])
        self.assertEqual(parameters['Period 2'].init_pos, [12.9, 13.1])
        self.assertEqual(parameters['Eccentricity 1'].fixed, 0.)
        self.assertEqual(parameters['Eccentricity 1'].init_pos, [None, None])
        self.assertEqual(parameters['Eccentricity 2'].init_pos, [.02, .04])

    def test_joint_coordinates_start_near_reference_with_only_additive_jitter(self):
        sim = Simulation()
        sim.read_loc = sim.save_loc = str(self.root) + '/'
        profile = run_configuration()
        sim.astrometry_mode = profile['astrometry_mode']
        sim.astrometric_noise = profile['astrometric_noise']
        sim.jitter_prargs = profile['jitter_prargs']
        sim.eccentricity_prargs = profile['eccentricity_prargs']
        sim.astrometry_reference = ANCHOR.copy()
        sim.joint_astrometry_inputs = {'gaia': scans(ANCHOR['ref_epoch'], 'DR4')[0]}
        sim.load_data('target')
        sim.prepare_joint_model(2)
        priors, initials = parameter_defaults(sim)
        for number in (1, 2):
            np.testing.assert_allclose(initials[f'Inclination {number}'],
                                       [np.pi / 2 - .1, np.pi / 2 + .1])
            np.testing.assert_allclose(initials[f'Omega {number}'], [np.pi - .1, np.pi + .1])
        for name in ('Offset RA*', 'Offset DE', 'Offset PLX', 'Offset pm RA*', 'Offset pm DE'):
            expected = [-100., np.nextafter(ANCHOR['parallax'], -np.inf)] if name == 'Offset PLX' else [-100., 100.]
            self.assertEqual(priors[name]['limits'], expected)
            self.assertEqual(initials[name], [-.1, .1])
        self.assertEqual(priors['Jitter Gaia']['limits'], [0., 5.])
        parameters = {p.name: p for block in sim.blocks__ for p in block}
        self.assertEqual(parameters['Jitter Scalar Gaia'].fixed, 1.)
        self.assertNotIn('Jitter Scalar Gaia', priors)
        completed = complete_suggestion(sim, {'prior_conditions': {}, 'initial_positions': {}})
        wide = {'prior_conditions': {'Offset PLX': {'limits': [-100., 100.], 'prior': 'Uniform',
                                                   'prargs': np.log(1. / 200.), 'fixed': None}},
                'initial_positions': {'Offset PLX': [50., 80.]},
                'parent_evidence': {'status': 'unfitted'}}
        constrained = complete_suggestion(sim, wide)
        self.assertEqual(constrained['prior_conditions']['Offset PLX']['limits'],
                         [-100., np.nextafter(ANCHOR['parallax'], -np.inf)])
        self.assertAlmostEqual(constrained['prior_conditions']['Offset PLX']['prargs'],
                               np.log(1. / (100. + np.nextafter(ANCHOR['parallax'], -np.inf))))
        self.assertEqual(constrained['initial_positions']['Offset PLX'],
                         [50., np.nextafter(ANCHOR['parallax'], -np.inf)])
        self.assertEqual(constrained['physical_prior_adjustments'][0]['original_limits'], [-100., 100.])
        self.assertEqual(wide['prior_conditions']['Offset PLX']['limits'], [-100., 100.])
        no_overlap = deepcopy(wide)
        no_overlap['prior_conditions']['Offset PLX']['limits'] = [70., 100.]
        with self.assertRaisesRegex(ValueError, 'no physical overlap'):
            complete_suggestion(sim, no_overlap)
        wide['parent_evidence']['status'] = 'converged'
        with self.assertRaisesRegex(ValueError, 'refit a baseline'):
            complete_suggestion(sim, wide)
        self.assertEqual(completed['initial_positions']['Eccentricity 2'], [0., .1])
        np.testing.assert_allclose(completed['initial_positions']['Inclination 2'],
                                   [np.pi / 2 - .1, np.pi / 2 + .1])
        np.testing.assert_allclose(completed['initial_positions']['Omega 2'],
                                   [np.pi - .1, np.pi + .1])

    def test_default_empress_handoff_rebuilds_complete_gdr4_model(self):
        try:
            branches = importlib.import_module('empress.branch_handoff')
            importlib.import_module('empress.automated_emperor_v2')
        except ModuleNotFoundError as exc:
            if exc.name == 'empress':
                self.skipTest('Optional EMPRESS package is unavailable')
            raise
        from astroemperor.cloak.empress import prepare_empress_target
        from test_empress_handoff import FOLDER, TARGET, digest, make_export, snapshot

        export = self.root / 'frozen-export'
        _, manifest = make_export(export, branches)
        mass = export / 'datafiles' / FOLDER / 'AM' / 'gaia_dr4_stellar.csv'
        mass.parent.mkdir(parents=True)
        mass.write_text('catalog,mass_flame,mass_flame_error\nGDR4,0.9,0.03\n',
                        encoding='utf-8')
        record = manifest['targets'][TARGET]
        record['am_files'] = [{'path': str(mass.relative_to(export)), 'sha256': digest(mass)}]
        record['rv_datasets'].reverse()
        (export / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        before = snapshot(export)
        gaia = scans(ANCHOR['ref_epoch'], 'DR4')[0]

        def resolve(directory, mode, supplied, *args):
            self.assertEqual(mode, 'GDR4_ONLY')
            self.assertEqual(Path(directory).resolve(), mass.parent.resolve())
            return {'Gaia DR4': gaia}, {'gaia': gaia}, {'gaia': gaia}, ANCHOR.copy()

        # Synthetic, validated Gaia scans isolate reconstruction from archive
        # formats; RV/manifest verification and catalogue mass loading stay real.
        with patch('astroemperor.emp.resolve_joint_inputs', side_effect=resolve) as resolver:
            result = prepare_empress_target(
                export, TARGET, {}, output_directory=self.root / 'empress-prepared',
                pre_analysis_config={'max_frequencies': 64, 'window_max_frequencies': 64,
                                     'alias_max_comparisons': 1})
        self.assertGreaterEqual(resolver.call_count, 2)
        self.assertEqual(snapshot(export), before)
        sim, audit = result['simulation'], result['audit']
        self.assertIsNotNone(sim, audit)
        self.assertEqual(sim.astrometry_mode, 'GDR4_ONLY')
        self.assertEqual(sim.kplanets__, 1)
        self.assertEqual((sim.starmass, sim.starmass_err), (.9, .03))
        self.assertEqual(sim.data_wrapper['RV']['filenames'], ['a_H1.vels', 'z_COR98.vels'])
        self.assertEqual(sim.instrument_names_RV, ['H1', 'COR98'])
        self.assertEqual(sim.engine_config['setup'], [12, 256, 40_000, 1])
        self.assertFalse(audit['sampling_started'])
        parameters = {p.name: p for block in sim.blocks__ for p in block}
        orbit = ('Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude',
                 'Inclination', 'Omega')
        self.assertTrue(all(f'{name} 1' in parameters for name in orbit))
        centers = {entry['name']: entry['center']
                   for entry in audit['initialization']['parameters']}
        native_starts = {entry['name']: entry['init_pos'] for entry in audit['parameters']}
        for family in ('Period', 'Amplitude', 'Phase', 'Longitude'):
            self.assertEqual(parameters[f'{family} 1'].init_pos, native_starts[f'{family} 1'])
        for name in ('Period 1', 'Amplitude 1', 'Phase 1', 'Offset 1', 'Offset 2'):
            self.assertAlmostEqual(np.mean(parameters[name].init_pos), centers[name])
        self.assertEqual(parameters['Eccentricity 1'].init_pos, [0., .1])
        np.testing.assert_allclose(parameters['Inclination 1'].init_pos,
                                   [np.pi / 2 - .1, np.pi / 2 + .1])
        np.testing.assert_allclose(parameters['Omega 1'].init_pos, [np.pi - .1, np.pi + .1])
        for name in ('Offset RA*', 'Offset DE', 'Offset PLX', 'Offset pm RA*', 'Offset pm DE'):
            expected = [-100., np.nextafter(ANCHOR['parallax'], -np.inf)] if name == 'Offset PLX' else [-100., 100.]
            self.assertEqual(parameters[name].limits, expected)
            self.assertEqual(parameters[name].init_pos, [-.1, .1])
        self.assertEqual(parameters['Jitter Gaia'].limits, [0., 5.])
        self.assertIsNone(parameters['Jitter Gaia'].fixed)
        self.assertEqual(parameters['Jitter Scalar Gaia'].fixed, 1.)
        json.dumps(sim.activity_fit_result(), allow_nan=False)


if __name__ == '__main__':
    unittest.main()
