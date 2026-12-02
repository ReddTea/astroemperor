"""Focused Simulation integration checks, requiring no sampler or archive."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from astroemperor import Simulation
from astroemperor.cloak.search import suggest_models


class ActivityWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        rv = self.base / 'datafiles' / 'test' / 'RV'
        rv.mkdir(parents=True)
        rng = np.random.default_rng(12)
        self.times = 2457000 + np.sort(rng.uniform(0, 300, 70))
        self.rv = 8 * np.cos(2 * np.pi * self.times / 19.3)
        self.index = np.cos(2 * np.pi * self.times / 19.3)
        np.savetxt(rv / 'a.vels', np.column_stack([
            self.times, self.rv, np.ones(70), self.index, np.full(70, 0.1)]),
            header='BJD RV eRV CRX e_CRX')

    def simulation(self, enabled=True):
        sim = Simulation()
        sim.read_loc = str(self.base) + '/'
        sim.include_data = ['RV']
        sim.pre_analysis = enabled
        sim.pre_analysis_config = {'period_min': 2, 'period_max': 500,
                                   'max_frequencies': 1000, 'alias_max_comparisons': 2,
                                   'output_dir': str(self.base / 'diagnostics')}
        return sim

    def test_disabled_keeps_legacy_columns_and_does_not_analyze_or_write(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation(False)
            sim.switch_SA = True
            with patch('astroemperor.cloak.activity.analyze', side_effect=AssertionError('disabled')):
                sim.load_data('test')
                self.assertIsNone(sim.run_pre_analysis())
        self.assertEqual(sim.cornums, [2])
        self.assertEqual(list(sim.my_data), ['BJD', 'RV', 'eRV', 'Flag', 'Staract 1 0', 'Staract 1 1'])
        self.assertIsNone(sim.activity_diagnostics)
        self.assertFalse((self.base / 'diagnostics').exists())
        self.assertFalse((self.base / 'datafiles' / 'test' / 'stellar_info.json').exists())

    def test_enabled_preserves_diagnostics_with_activity_model_disabled(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
        self.assertEqual(list(sim.my_data), ['BJD', 'RV', 'eRV', 'Flag'])
        self.assertEqual(sim.cornums, [0])
        raw = sim.data_wrapper['RV']['diagnostics'][0]
        np.testing.assert_allclose(raw['time'], self.times)
        np.testing.assert_allclose(raw['rv'], self.rv)
        self.assertEqual(raw['indices'][0]['canonical_name'], 'CRX')
        self.assertEqual(len(raw['indices']), 1)
        np.testing.assert_allclose(raw['indices'][0]['errors'], 0.1)
        self.assertTrue((self.base / 'diagnostics' / 'diagnostics.json').exists())
        self.assertEqual(sim.blocks__, [])

    def test_disabled_preanalysis_ignores_metadata_lookup_flags(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation(False)
            sim.pre_analysis_config.update(stellar_catalogue=True, simbad=True)
            with patch('astroemperor.cloak.stellar_enrichment.enrich_stellar_information') as enrich:
                sim.load_data('test')
        enrich.assert_not_called()

    def test_catalogue_lookup_works_with_rv_only_and_no_astrometry_activation(self):
        am = self.base / 'datafiles' / 'test' / 'AM'
        am.mkdir()
        (am / 'test_gaia_dr3.csv').write_text('source_id,teff_gspphot,lum_flame,radius_flame\n123,5700,1.2,1.1\n')
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.pre_analysis_config['stellar_catalogue'] = True
            sim.load_data('test')
        self.assertFalse(sim.switch_AM)
        self.assertEqual(sim.stellar_info['fields']['teff']['value'], 5700.)
        self.assertEqual(sim.stellar_info['fields']['luminosity']['value'], 1.2)
        self.assertIn('citation', sim.stellar_info['fields']['stellar_radius'])

    def test_library_mass_default_is_unavailable_but_explicit_one_is_retained(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            self.assertIsNone(sim.stellar_info['fields']['stellar_mass']['value'])
            sim.starmass = 1.
            sim.run_pre_analysis()
        self.assertEqual(sim.stellar_info['fields']['stellar_mass']['value'], 1.)
        self.assertIsNone(sim.stellar_info['fields']['stellar_mass']['uncertainty'])

    def test_initialization_respects_log_period_prior_fixed_and_explicit_positions(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.keplerian_parameterisation = 2
            sim.load_data('test')
            sim.add_keplerian()
        sim.activity_diagnostics['periodograms'] = [{
            'kind': 'rv', 'instrument': 'combined', 'candidates': [
                {'id': 'out', 'period': 800, 'power': 0.99, 'significant': True},
                {'id': 'in', 'period': 19.3, 'power': 0.9, 'significant': True}]}]
        p = sim.blocks__[0][0]
        original_limits = list(p.limits)
        sim._activity_prepare_initialization()
        self.assertLess(p.init_pos[0], np.log(19.3))
        self.assertGreater(p.init_pos[1], np.log(19.3))
        self.assertEqual(original_limits, p.limits)
        for initial, fixed in [([2., 3.], None), ([None, None], np.log(20.))]:
            sim._activity_seeded_stages.clear()
            p.init_pos, p.fixed = list(initial), fixed
            sim._activity_prepare_initialization()
            self.assertEqual(p.init_pos, initial)

    def test_explicit_mapping_aliases_override_simulation_values_without_stale_error(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.starmass = 1.
            sim.starmass_err = .1
            sim.rotation_period = 50.
            sim.stellar_information = {'mstar': .8, 'prot': 30.}
            sim.load_data('test')
        fields = sim.stellar_info['fields']
        self.assertEqual(fields['stellar_mass']['value'], .8)
        self.assertIsNone(fields['stellar_mass']['uncertainty'])
        self.assertEqual(fields['rotation_period']['value'], 30.)

    def test_separate_explicit_uncertainty_keeps_configuration_value(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.pre_analysis_config['stellar'] = {'stellar_mass': .8}
            sim.stellar_information = {'starmass_err': .03}
            sim.load_data('test')
        mass = sim.stellar_info['fields']['stellar_mass']
        self.assertEqual(mass['value'], .8)
        self.assertEqual(mass['uncertainty'], .03)

    def test_next_planet_uses_deterministic_residual_candidates(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            sim.add_keplerian()
            sim.add_keplerian()
        sim._activity_fitted_planets = {1}
        sim.activity_post_diagnostics['deterministic_residual'] = {'periodograms': [{
            'kind': 'residual', 'instrument': 'combined', 'candidates': [
                {'id': 'residual:44', 'period': 44., 'power': 0.9, 'significant': True}]}]}
        sim._activity_prepare_initialization()
        self.assertEqual(sim.blocks__[0][0].init_pos, [None, None])
        self.assertLess(sim.blocks__[1][0].init_pos[0], 44.)
        self.assertGreater(sim.blocks__[1][0].init_pos[1], 44.)

    def test_fit_snapshot_preserves_dynamical_prior_setting_and_default_mass_provenance(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            sim.add_keplerian()
            sim.switch_dynamics = True
        result = sim.activity_fit_result()
        self.assertTrue(result['configuration']['switch_dynamics'])
        self.assertFalse(result['stellar_assignment_provenance']['starmass_explicit'])

    def test_snapshot_posterior_interval_survives_next_count_handoff(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            sim.add_keplerian()
        parameter = sim.blocks__[0][0]
        parameter.value, parameter.value_range = 19.3, [19.1, 19.5]
        snapshot = sim.activity_fit_result()
        snapshot['diagnostics'] = {'periodograms': [], 'suspects': []}
        snapshot['residual_diagnostics'] = {'deterministic_residual': {
            'periodograms': [{'id': 'residual:combined', 'kind': 'residual',
                              'instrument': 'combined', 'candidates': [
                                  {'period': 44., 'significant': True, 'power': .8}]}]}}
        bundle = suggest_models(snapshot)
        added = next(s for s in bundle['suggestions'] if s['model']['n_keplerians'] == 2)
        self.assertEqual(added['initial_positions'][parameter.name], [19.1, 19.5])
        self.assertEqual(added['prior_conditions'][parameter.name]['limits'], parameter.limits)

    def test_same_support_posterior_prior_change_is_exploratory(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            sim.add_keplerian()
        sim._activity_capture_priors()
        sim._activity_run_priors['Period 1'].update(prior='Normal', prargs=[30., 1.])
        self.assertEqual(sim.activity_fit_result()['evidence_comparison_status'],
                         'exploratory_data_dependent_priors')

    def test_postprocess_distinguishes_gp_residuals_and_saves_offsets(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = self.simulation()
            sim.load_data('test')
            sim.add_offset()
            sim.blocks__[0][0].value = 2.
        sim.saveplace = str(self.base / 'fit')
        sim.ajuste = np.array([2.])
        sim.model = SimpleNamespace(mod_fixed=np.array([None]), A_=[])
        sim.switch_celerite = True
        sim._temp_model_module = SimpleNamespace(my_model_support=lambda theta: (np.full(70, 2.), np.ones(70)))
        sim.temp_model_func = lambda theta: (np.full(70, 3.), np.ones(70))
        sim._activity_postprocess()
        stages = sim.activity_post_diagnostics
        self.assertEqual(set(stages), {'deterministic_residual', 'conditional_gp_residual'})
        result_path = self.base / 'fit' / 'diagnostics' / 'fit_result.json'
        saved = json.loads(result_path.read_text())
        self.assertIsNone(saved['evidence']['logZ'])
        offsets = sim.stellar_info['instrument_offsets']['1']
        self.assertAlmostEqual(offsets['value'], 2. + self.rv.mean())
        self.assertEqual(offsets['unit'], 'm/s')


if __name__ == '__main__':
    unittest.main()
