"""Offline controller checks; no sampler or optional GP dependency is needed."""

from copy import deepcopy
import contextlib
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from astroemperor.cloak.search import (
    compare_evidence, execute_suggestions, fit_cycle_sinusoid,
    prepare_suggestion, suggest_models, validate_conditions)
from astroemperor.block_repo import (
    CeleriteBlock, KeplerianBlock, OffsetBlock, SinusoidBlock)
from astroemperor.cloak.activity_workflow import observation_fingerprint


def fixture(parameterisation=0):
    rng = np.random.default_rng(241)
    times = np.sort(rng.uniform(0, 1000, 120))
    ins = np.arange(len(times)) % 2
    rv = 10 * np.cos(2 * np.pi * times / 30 + 1.2) + np.where(ins == 0, 3, -7)
    fit = {
        'run_id': 'parent', 'starname': 'HD55693',
        'data': {'target': 'HD55693', 'read_loc': 'original/', 'include_data': ['RV']},
        'configuration': {'keplerian_parameterisation': parameterisation,
                          'switch_celerite': False, 'sinusoid': 0,
                          'switch_SA': False, 'constrain': {'method': 'range'}},
        'blocks': [], 'planets': [],
        'observations': {'time': times.tolist(), 'rv': rv.tolist(),
                         'error': np.ones(len(times)).tolist(), 'instrument': ins.tolist()},
        'evidence': {'logZ': 100.0, 'error': 0.3, 'converged': True, 'status': 'complete'},
    }
    for number, period in ((1, 30.0), (2, 150.0)):
        block = KeplerianBlock(parameterisation, number, False)
        params = []
        for parameter in block:
            base = parameter.name.rsplit(' ', 1)[0]
            bounds = {'Period': [1.1, 1000.0], 'lPeriod': np.log([1.1, 1000.0]).tolist(),
                      'Amplitude': [0.01, 100.0], 'Phase': [0, 2 * math.pi],
                      'Eccentricity': [0, 1], 'Longitude': [0, 2 * math.pi]}[base]
            value = {'Period': period, 'lPeriod': math.log(period), 'Amplitude': 10.0,
                     'Phase': 4.0, 'Eccentricity': 0.05, 'Longitude': 0.5}[base]
            params.append({'name': parameter.name, 'limits': bounds, 'value': value,
                           'prior': 'Uniform', 'prargs': None, 'fixed': None})
        fit['blocks'].append({'type': 'Keplerian', 'number': number, 'parameters': params})
        fit['planets'].append({'number': number, 'period': period, 'amplitude': 10.0})
    fit['blocks'].append({'type': 'Offset', 'parameters': [
        {'name': 'Offset 1', 'limits': [-100, 100], 'value': 3.0, 'prior': 'Uniform', 'fixed': None},
        {'name': 'Offset 2', 'limits': [-100, 100], 'value': -7.0, 'prior': 'Uniform', 'fixed': None}]})
    diagnostics = {'periodograms': [{'id': 'rv', 'kind': 'rv', 'instrument': 'combined',
                                    'candidates': [{'id': 'rv30', 'period': 30.0, 'frequency': 1 / 30,
                                                    'power': 0.8, 'significant': True}]}],
                   'suspects': [{'id': 'rot30', 'Period': 30.0, 'Origin': 'stellar rotation',
                                 'FAP': None, 'Matches RV': True,
                                 'matched_rv_candidate_ids': ['rv30']}]}
    fit['observation_fingerprint'] = observation_fingerprint(fit['observations'])
    return fit, diagnostics


class FakeSimulation:
    """Real block names, with no data IO or generated kernel-file side effects."""
    def __init__(self):
        self.keplerian_parameterisation = 0
        self.switch_celerite = False
        self.sinusoid = 0
        self.switch_SA = False
        self.constrain = {'method': 'range'}
        self.pre_analysis_config = {}
        self.blocks__ = []
        self.conds = []

    def set_engine(self, engine):
        self.engine = engine
        self.engine_config = {}
        self.run_config = {}

    def load_data(self, target):
        self.target = target
        observations = fixture()[0]['observations']
        self.my_data = pd.DataFrame({column: observations[key]
                                    for key, column in (('time', 'BJD'), ('rv', 'RV'),
                                                        ('error', 'eRV'), ('instrument', 'Flag'))})

    def _autorun_add_blocks(self):
        self.blocks__ = [KeplerianBlock(self.keplerian_parameterisation, n, False)
                         for n in range(1, self.k_start + 1)]
        self.blocks__.append(OffsetBlock(2))
        if self.switch_celerite:
            self.blocks__.append(CeleriteBlock(2, self.my_kernel))
        if self.sinusoid:
            self.blocks__.append(SinusoidBlock(self.sinusoid))

    def add_condition(self, call):
        self.conds.append(call)


class ActivityControllerTests(unittest.TestCase):
    def test_combined_residual_survives_cap_and_keeps_activity_and_alias_options(self):
        fit, diagnostics = fixture()
        cycle = deepcopy(diagnostics['suspects'][0])
        cycle.update(id='cycle30', Origin='stellar magnetic cycle')
        alias = deepcopy(diagnostics['suspects'][0])
        alias.update(id='alias31', Origin='sampling_window', Period=31.)
        diagnostics['suspects'].extend([cycle, alias])
        individual = {'id': 'deterministic_residual:instrument:1', 'kind': 'residual',
                      'instrument': 1, 'candidates': [
                          {'id': 'individual_%s' % number, 'period': 40. + number,
                           'power': .9, 'significant': True, 'poorly_resolved': False}
                          for number in range(32)]}
        combined = {'id': 'deterministic_residual:combined', 'kind': 'residual',
                    'instrument': 'combined', 'candidates': [
                        {'id': 'combined_weaker', 'period': 90., 'power': .3,
                         'significant': True, 'poorly_resolved': False},
                        {'id': 'combined_strongest', 'period': 67.566, 'power': .8,
                         'significant': True, 'poorly_resolved': False}]}
        fit['residual_diagnostics'] = {'deterministic_residual': {
            'periodograms': [individual, combined], 'suspects': []}}
        bundle = suggest_models(fit, diagnostics, config={'max_suggestions': 6})
        selected = bundle['suggestions']
        self.assertEqual(len(selected), 6)
        self.assertEqual(selected[0]['candidate']['id'], 'combined_strongest')
        self.assertEqual(np.mean(selected[0]['initial_positions']['Period 3']), 67.566)
        self.assertTrue({'rotation', 'magnetic_cycle'}.issubset(
            {item['model']['family'] for item in selected}))
        self.assertTrue(any(reason.get('origin') == 'sampling_window'
                            for item in selected for reason in item['reasons']))

    def test_equivalent_models_ignore_adapted_sampler_ladder(self):
        fit, diagnostics = fixture()
        bundle = suggest_models(fit, diagnostics)
        first = bundle['suggestions'][0]
        first['configuration'].update(engine='reddemcee',
                                      engine_config={'setup': [3, 16, 50, 1],
                                                     'ntemps': 3, 'betas': None})
        second = deepcopy(first)
        second['configuration']['engine_config']['betas'] = [1., .4, 0.]
        bundle['suggestions'] = [first, second]

        def runner(simulation, suggestion):
            result = deepcopy(fit)
            result['configuration'] = deepcopy(suggestion['configuration'])
            result['diagnostics'] = {'periodograms': [], 'suspects': []}
            result['residual_diagnostics'] = {}
            return result

        with tempfile.TemporaryDirectory() as directory:
            report = execute_suggestions(bundle, execute=True, runner=runner,
                                         simulation_factory=FakeSimulation,
                                         output_directory=directory, config={'max_depth': 0})
        self.assertEqual(len(report['runs']), 1)
        self.assertEqual(report['skipped'][0]['reason'], 'equivalent configuration')

    def test_rotation_alternatives_retain_other_planets_and_physical_parameters(self):
        fit, diagnostics = fixture()
        bundle = suggest_models(fit, diagnostics)
        self.assertEqual(len(bundle['suggestions']), 2)
        replacement, supplement = bundle['suggestions']
        self.assertEqual(replacement['model']['retained_planets'], [2])
        self.assertEqual(replacement['model']['n_keplerians'], 1)
        self.assertAlmostEqual(np.mean(replacement['initial_positions']['Period 1']), 150)
        self.assertEqual(supplement['model']['n_keplerians'], 2)
        self.assertEqual(list(replacement['configuration']['my_kernel']['params'][0]),
                         ['period', 'sigma', 'Q0', 'dQ', 'f'])
        self.assertAlmostEqual(np.mean(replacement['initial_positions']['Rotation Term sigma']),
                               10 / math.sqrt(2))
        self.assertFalse(any('phase' in name.lower() for name in replacement['prior_conditions']
                             if name.startswith('Rotation Term')))
        for suggestion in bundle['suggestions']:
            sim = prepare_suggestion(suggestion, FakeSimulation)
            self.assertEqual(sim.constrain['method'], 'None')
            self.assertEqual(sim.target, 'HD55693')
            self.assertEqual(sim.read_loc, 'original/')
        json.dumps(bundle, allow_nan=False)

    def test_cycle_uses_observation_fit_and_unique_constructed_names(self):
        fit, diagnostics = fixture()
        diagnostics['suspects'][0]['Origin'] = 'magnetic cycle'
        bundle = suggest_models(fit, diagnostics)
        self.assertEqual(len(bundle['suggestions']), 2)
        for suggestion in bundle['suggestions']:
            self.assertAlmostEqual(suggestion['cycle_initialization']['phase'], 1.2, places=10)
            self.assertAlmostEqual(suggestion['cycle_initialization']['amplitude'], 10, places=10)
            self.assertTrue(suggestion['configuration']['sinusoid'])
            self.assertIn('Phase True', suggestion['initial_positions'])
            prepare_suggestion(suggestion, FakeSimulation)

    def test_rotation_maps_fitted_period_and_harmonic_to_fundamental(self):
        for fundamental, expected_period in ((None, 30.5), (60.0, 61.0)):
            with self.subTest(fundamental=fundamental):
                fit, diagnostics = fixture()
                fit['planets'][0].update(period=30.5, amplitude=18.0)
                diagnostics['suspects'][0]['fundamental_period'] = fundamental
                bundle = suggest_models(fit, diagnostics)
                self.assertEqual(len(bundle['suggestions']), 2)
                for suggestion in bundle['suggestions']:
                    self.assertAlmostEqual(np.mean(suggestion['initial_positions']['Rotation Term period']),
                                           expected_period)
                    self.assertAlmostEqual(np.mean(suggestion['initial_positions']['Rotation Term sigma']),
                                           18.0 / math.sqrt(2))
                    self.assertEqual(suggestion['rotation_initialization']['source_planet'], 1)
                    self.assertEqual(suggestion['prior_conditions']['Rotation Term period']['limits'],
                                     [1.1, 20000.0])

    def test_retained_warm_starts_use_posterior_intervals_with_original_support(self):
        fit, diagnostics = fixture()
        retained = {parameter['name']: parameter for parameter in fit['blocks'][1]['parameters']}
        retained['Period 2']['value_range'] = [140.0, 170.0]
        retained['Amplitude 2'].update(limits=[5.0, 20.0], value_range=[-5.0, 200.0])
        retained['Phase 2']['value_range'] = [float('nan'), float('inf')]
        retained['Eccentricity 2'].update(fixed=0.05, value_range=[0.01, 0.1])
        fit['comparison_priors'] = {'Amplitude 2': {
            'limits': [0.01, 100.0], 'prior': 'Uniform', 'prargs': None, 'fixed': None}}
        original = deepcopy(fit['comparison_priors']['Amplitude 2'])

        replacement = suggest_models(fit, diagnostics)['suggestions'][0]

        self.assertEqual(replacement['initial_positions']['Period 1'], [140.0, 170.0])
        self.assertEqual(replacement['initial_positions']['Amplitude 1'], [0.01, 100.0])
        self.assertEqual(replacement['prior_conditions']['Amplitude 1'], original)
        self.assertEqual(replacement['initial_positions']['Phase 1'], [3.96, 4.04])
        self.assertNotIn('Eccentricity 1', replacement['initial_positions'])
        self.assertEqual(replacement['prior_conditions']['Eccentricity 1']['fixed'], 0.05)
        prepare_suggestion(replacement, FakeSimulation)

    def test_retained_warm_starts_fall_back_for_disjoint_or_old_intervals(self):
        fit, diagnostics = fixture()
        retained = {parameter['name']: parameter for parameter in fit['blocks'][1]['parameters']}
        retained['Period 2']['value_range'] = [2000.0, 3000.0]
        replacement = suggest_models(fit, diagnostics)['suggestions'][0]
        self.assertEqual(replacement['initial_positions']['Period 1'], [148.5, 151.5])
        self.assertEqual(replacement['initial_positions']['Amplitude 1'], [9.9, 10.1])

    def test_cycle_maps_flagged_period_and_amplitude_but_refits_phase(self):
        fit, diagnostics = fixture()
        diagnostics['suspects'][0].update(Origin='magnetic cycle', fundamental_period=60.0)
        fit['planets'][0]['amplitude'] = 23.0
        config = {'cycle_priors': {'period': [2.0, 500.0], 'amplitude': [0.1, 50.0]}}

        bundle = suggest_models(fit, diagnostics, config=config)

        self.assertEqual(len(bundle['suggestions']), 2)
        for suggestion in bundle['suggestions']:
            initialization = suggestion['cycle_initialization']
            self.assertAlmostEqual(np.mean(suggestion['initial_positions']['Period True']), 30.0)
            self.assertAlmostEqual(np.mean(suggestion['initial_positions']['Amplitude True']), 23.0)
            self.assertAlmostEqual(initialization['phase'], 1.2, places=10)
            self.assertEqual(initialization['source_planet'], 1)
            self.assertEqual(initialization['diagnostic_period'], 60.0)
            self.assertEqual(initialization['period_source'], 'flagged_keplerian')
            self.assertEqual(initialization['amplitude_source'], 'flagged_keplerian')
            self.assertAlmostEqual(initialization['phase_fit_amplitude'], 10.0, places=10)
            self.assertEqual(suggestion['prior_conditions']['Period True']['limits'], [2.0, 500.0])
            self.assertEqual(suggestion['prior_conditions']['Amplitude True']['limits'], [0.1, 50.0])
            prepare_suggestion(suggestion, FakeSimulation)

    def test_cycle_keeps_valid_phase_at_circular_boundary(self):
        fit, diagnostics = fixture()
        diagnostics['suspects'][0]['Origin'] = 'magnetic cycle'
        for phase in (0., 2 * math.pi):
            with self.subTest(phase=phase), patch(
                    'astroemperor.cloak.search.fit_cycle_sinusoid', return_value={
                        'status': 'ok', 'period': 30., 'amplitude': 10., 'phase': phase,
                        'method': 'weighted sinusoid with instrument intercepts'}):
                bundle = suggest_models(fit, diagnostics)
            self.assertEqual(len(bundle['suggestions']), 2)
            for suggestion in bundle['suggestions']:
                low, high = suggestion['initial_positions']['Phase True']
                self.assertTrue(0. <= low < high <= 2 * math.pi)
                prepare_suggestion(suggestion, FakeSimulation)

    def test_alias_alternative_preserves_prior_and_transform(self):
        fit, diagnostics = fixture(6)
        diagnostics['suspects'][0].update(Origin='sampling alias', Period=45.0, parent_period=30.0,
                                         parent_signal_id='rv30', **{'Matches RV': False,
                                                                    'matched_rv_candidate_ids': []})
        original = deepcopy(fit['blocks'][0]['parameters'][0]['limits'])
        bundle = suggest_models(fit, diagnostics)
        self.assertEqual(len(bundle['suggestions']), 1)
        suggestion = bundle['suggestions'][0]
        self.assertEqual(suggestion['prior_conditions']['lPeriod 1']['limits'], original)
        self.assertAlmostEqual(np.mean(suggestion['initial_positions']['lPeriod 1']), math.log(45))
        self.assertFalse(suggestion['reasons'][0]['observed_alias_peak'])
        prepare_suggestion(suggestion, FakeSimulation)
        fit['blocks'][0]['parameters'][0]['fixed'] = math.log(30)
        self.assertEqual(suggest_models(fit, diagnostics)['suggestions'], [])

    def test_residual_candidates_used_and_gp_conditional_stage_not_seeded(self):
        fit, diagnostics = fixture(6)
        residual = {'periodograms': [{'id': 'res11', 'kind': 'residual', 'candidates': [
            {'id': 'res11a', 'period': 11.0, 'significant': True, 'poorly_resolved': False}]}]}
        fit['residual_diagnostics'] = {'deterministic_residual': residual,
                                       'conditional_gp_residual': {'periodograms': [
                                           {'kind': 'residual', 'candidates': [
                                               {'id': 'gp9', 'period': 9.0, 'significant': True}]}]}}
        bundle = suggest_models(fit, diagnostics)
        new = [s for s in bundle['suggestions'] if s['model']['n_keplerians'] == 3]
        self.assertEqual(len(new), 1)
        self.assertAlmostEqual(np.mean(new[0]['initial_positions']['lPeriod 3']), math.log(11))
        self.assertEqual(new[0]['candidate']['id'], 'res11a')

    def test_original_comparison_priors_and_exploratory_status(self):
        fit, diagnostics = fixture()
        fit['comparison_priors'] = {'Period 1': {'limits': [1.1, 2000], 'prior': 'Uniform',
                                                'prargs': None, 'fixed': None}}
        fit['evidence_comparison_status'] = 'exploratory_data_dependent_priors'
        supplement = suggest_models(fit, diagnostics)['suggestions'][1]
        self.assertEqual(supplement['prior_conditions']['Period 1']['limits'], [1.1, 2000])
        self.assertEqual(supplement['evidence_comparison']['status'], 'exploratory')
        self.assertFalse(supplement['evidence_comparison']['parent_comparison_eligible'])

    def test_new_planet_does_not_inherit_an_existing_planets_individual_prior(self):
        fit, diagnostics = fixture()
        fit['blocks'][0]['parameters'][0]['limits'] = [2000, 3000]
        fit['blocks'][0]['parameters'][0]['fixed'] = 2500
        fit['residual_diagnostics'] = {'deterministic_residual': {'periodograms': [
            {'kind': 'residual', 'candidates': [
                {'id': 'short', 'period': 11, 'significant': True, 'poorly_resolved': False}]}]}}
        result = suggest_models(fit, diagnostics, config={'period_limits': [2, 100],
                                                        'new_planet_priors': {'Amplitude': [0.1, 50]}})
        added = next(s for s in result['suggestions'] if s['model']['n_keplerians'] == 3)
        self.assertEqual(added['prior_conditions']['Period 1']['fixed'], 2500)
        self.assertEqual(added['prior_conditions']['Period 3']['limits'], [2, 100])
        self.assertIsNone(added['prior_conditions']['Period 3']['fixed'])
        self.assertEqual(added['prior_conditions']['Amplitude 3']['limits'], [0.1, 50])

    def test_exact_parameter_resolution_and_prior_support_fail_clearly(self):
        fit, diagnostics = fixture()
        suggestion = suggest_models(fit, diagnostics)['suggestions'][1]
        sim = prepare_suggestion(suggestion, FakeSimulation)
        sim.blocks__.append([sim.blocks__[0][0]])
        with self.assertRaisesRegex(ValueError, 'resolve exactly once'):
            validate_conditions(sim, suggestion)
        sim.blocks__.pop()
        bad = deepcopy(suggestion)
        bad['add_condition_calls'].append(['missing', 'init_pos', [2, 3]])
        with self.assertRaisesRegex(ValueError, 'missing'):
            validate_conditions(sim, bad)
        bad = deepcopy(suggestion)
        bad['add_condition_calls'].append(['Rotation Term f', 'init_pos', [2, 3]])
        with self.assertRaisesRegex(ValueError, 'outside prior support'):
            validate_conditions(sim, bad)

    def test_evidence_is_intermodel_log_evidence_difference(self):
        parent = {'logZ': 100, 'error': 0.3, 'converged': True, 'BayesFactor': 99}
        child = {'logZ': 110, 'error': 0.4, 'converged': True, 'BayesFactor': -99}
        result = compare_evidence(child, parent)
        self.assertEqual(result['log_bayes_factor'], 10)
        self.assertEqual(result['uncertainty'], 0.5)
        self.assertEqual(result['status'], 'passes')
        child['logZ'] = 105
        self.assertEqual(compare_evidence(child, parent)['status'], 'passes')
        self.assertEqual(compare_evidence(child, parent, minimum=5.,
                                          uncertainty_multiplier=1.)['status'], 'inconclusive')
        child['converged'] = None
        self.assertEqual(compare_evidence(child, parent)['status'], 'inconclusive')
        child.update(converged=True, status='failed', logZ=120)
        self.assertEqual(compare_evidence(child, parent)['status'], 'inconclusive')
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            compare_evidence(child, parent, uncertainty_multiplier=-1)

    def test_default_execution_is_advisory_and_queue_is_bounded(self):
        fit, diagnostics = fixture()
        bundle = suggest_models(fit, diagnostics)
        bundle['suggestions'].append(deepcopy(bundle['suggestions'][0]))
        self.assertFalse(execute_suggestions(bundle)['executed'])
        called = []

        def runner(sim, suggestion):
            called.append((sim, suggestion))
            result = deepcopy(fit)
            result['run_id'] = str(len(called))
            result['evidence'] = dict(logZ=120 + len(called), error=.5, converged=True)
            result['diagnostics'] = {'periodograms': []}
            return result

        with tempfile.TemporaryDirectory() as directory:
            report = execute_suggestions(bundle, execute=True,
                                         config={'max_models': 5, 'max_depth': 0},
                                         simulation_factory=FakeSimulation, runner=runner,
                                         output_directory=directory)
            self.assertEqual(len(called), 2)
            self.assertIsNot(called[0][0], called[1][0])
            self.assertNotEqual(called[0][0].save_loc, called[1][0].save_loc)
            self.assertEqual(report['skipped'][0]['reason'], 'equivalent configuration')
            self.assertEqual(report['termination'], 'queue_exhausted')
            self.assertTrue(report['runs'][1]['within_activity_family'])
            self.assertEqual(report['runs'][1]['comparison']['log_bayes_factor'], 1)
            self.assertEqual(report['runs'][1]['comparison_parent_run'], '1')
            self.assertEqual(len(list(Path(directory).glob('model_*/suggestion.json'))), 2)
            limited = execute_suggestions(bundle, execute=True,
                                          config={'max_models': 1}, simulation_factory=FakeSimulation,
                                          runner=runner, output_directory=directory)
            self.assertEqual(len(limited['runs']), 1)
            self.assertEqual(limited['termination'], 'max_models')

    def test_failed_fits_are_inconclusive_and_time_budget_terminates(self):
        fit, diagnostics = fixture()
        bundle = suggest_models(fit, diagnostics)

        def fail(sim, suggestion):
            raise RuntimeError('sampler did not converge')

        with tempfile.TemporaryDirectory() as directory:
            report = execute_suggestions(bundle, execute=True, simulation_factory=FakeSimulation,
                                         runner=fail, output_directory=directory)
            self.assertTrue(all(r['comparison']['status'] == 'inconclusive' for r in report['runs']))
            report = execute_suggestions(bundle, execute=True, config={'time_budget_seconds': 0},
                                         simulation_factory=FakeSimulation, runner=fail,
                                         output_directory=directory)
            self.assertEqual(report['runs'], [])
            self.assertEqual(report['termination'], 'time_budget')

    def test_successive_family_branch_stops_when_evidence_criterion_fails(self):
        fit, diagnostics = fixture()
        bundle = suggest_models(fit, diagnostics)
        bundle['suggestions'] = bundle['suggestions'][:1]

        def runner(sim, suggestion):
            count = suggestion['model']['n_keplerians']
            result = deepcopy(fit)
            result['run_id'] = 'rotation_' + str(count)
            result['configuration'] = deepcopy(suggestion['configuration'])
            result['blocks'] = []
            result['planets'] = []
            for block in sim.blocks__:
                parameters = []
                for parameter in block:
                    prior = deepcopy(suggestion['prior_conditions'][parameter.name])
                    interval = suggestion['initial_positions'].get(parameter.name)
                    parameters.append(dict(prior, name=parameter.name,
                                           value=float(np.mean(interval)) if interval else 1.0))
                result['blocks'].append({'type': block.type_, 'number': block.number_,
                                         'parameters': parameters})
                if block.type_ == 'Keplerian':
                    result['planets'].append({'number': block.number_,
                                              'period': parameters[0]['value'], 'amplitude': 10})
            result['evidence'] = dict(logZ=100 + count, error=.1, converged=True)
            result['diagnostics'] = {'periodograms': []}
            result['residual_diagnostics'] = {'deterministic_residual': {
                'periodograms': [{'id': 'residual', 'kind': 'residual', 'candidates': [
                    {'id': 'next11', 'period': 11, 'significant': True, 'poorly_resolved': False}]}]}}
            return result

        with tempfile.TemporaryDirectory() as directory:
            report = execute_suggestions(bundle, execute=True,
                                         config={'max_models': 8, 'max_depth': 5},
                                         simulation_factory=FakeSimulation, runner=runner,
                                         output_directory=directory)
        self.assertEqual(len(report['runs']), 2)
        self.assertEqual([run['model']['n_keplerians'] for run in report['runs']], [1, 2])
        self.assertEqual(report['runs'][1]['comparison']['status'], 'fails')
        self.assertFalse(report['runs'][1]['branch_expanded'])
        self.assertEqual(report['termination'], 'queue_exhausted')

    def test_engine_is_selected_before_saved_engine_configuration(self):
        fit, diagnostics = fixture()
        fit['configuration'].update(engine='reddemcee', engine_config={'setup': [1, 4, 2, 10]})
        sim = prepare_suggestion(suggest_models(fit, diagnostics)['suggestions'][0], FakeSimulation)
        self.assertEqual(sim.engine, 'reddemcee')
        self.assertEqual(sim.engine_config['setup'], [1, 4, 2, 10])

    def test_real_simulation_prepares_rotation_cycle_and_alias_without_sampler(self):
        from astroemperor import Simulation

        fit, diagnostics = fixture()
        fit['configuration'].update(starmass=1.0, starmass_err=None)
        fit['stellar_assignment_provenance'] = {'starmass_explicit': False, 'starmass_err_explicit': False}
        # This integration fixture writes raw timestamps/values; the loader
        # centers those into the model frame. It predates a fitted fingerprint.
        fit.pop('observation_fingerprint')
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            rv_directory = base / 'datafiles' / 'HD55693' / 'RV'
            rv_directory.mkdir(parents=True)
            observations = fit['observations']
            for instrument in (0, 1):
                mask = np.asarray(observations['instrument']) == instrument
                np.savetxt(rv_directory / ('instrument_' + str(instrument) + '.vels'),
                           np.column_stack([np.asarray(observations[key])[mask]
                                            for key in ('time', 'rv', 'error')]))
            fit['data']['read_loc'] = str(base) + '/'
            fit['data']['pre_analysis_config'] = {
                'period_min': 2, 'period_max': 500, 'max_frequencies': 120,
                'window_max_frequencies': 120, 'alias_max_comparisons': 2}
            variants = []
            variants.extend(suggest_models(fit, diagnostics)['suggestions'])
            cycle_diagnostics = deepcopy(diagnostics)
            cycle_diagnostics['suspects'][0].update(Origin='magnetic cycle', fundamental_period=None)
            variants.extend(suggest_models(fit, cycle_diagnostics)['suggestions'])
            alias_diagnostics = deepcopy(diagnostics)
            alias_diagnostics['suspects'][0].update(Origin='sampling alias', Period=45,
                                                    parent_period=30, parent_signal_id='rv30')
            variants.extend(suggest_models(fit, alias_diagnostics)['suggestions'])
            original_directory = os.getcwd()
            try:
                os.chdir(directory)  # Existing GP generation writes temporary kernel files.
                for index, suggestion in enumerate(variants):
                    with self.subTest(model=suggestion['model']):
                        with contextlib.redirect_stdout(io.StringIO()):
                            sim = prepare_suggestion(suggestion, Simulation, base / ('run_' + str(index)))
                            sim.engine__ = SimpleNamespace(__name__='controller_test')
                            sim._prepare_run_controller_test = lambda: None
                            sim._prepare_run()
                        self.assertEqual(sim.conds, [])
                        self.assertEqual(sim.kplanets__, suggestion['model']['n_keplerians'])
                        self.assertEqual(sim.constrain['method'], 'None')
                        self.assertIn('known_methods', sim.constrain)
                        self.assertTrue(str(sim.pre_analysis_config['output_dir']).startswith(str(base.resolve())))
                        self.assertTrue(str(sim.stellar_info_path).startswith(str(base.resolve())))
                        self.assertIsNone(sim.stellar_info['fields']['stellar_mass']['value'])
                        self.assertEqual(len([b for b in sim.model if b.type_ == 'Offset']), 1)
            finally:
                os.chdir(original_directory)

    def test_prefit_association_survives_removed_residual_peak(self):
        fit, diagnostics = fixture()
        residual_suspect = deepcopy(diagnostics['suspects'][0])
        residual_suspect.update({'Matches RV': False, 'matched_rv_candidate_ids': []})
        fit['residual_diagnostics'] = {'deterministic_residual': {
            'periodograms': [], 'suspects': [residual_suspect]}}
        bundle = suggest_models(fit, diagnostics)
        self.assertEqual(len(bundle['suggestions']), 2)
        for suggestion in bundle['suggestions']:
            self.assertEqual(suggestion['model']['family'], 'rotation')
            self.assertEqual(suggestion['reasons'][0]['diagnostic_stage'], 'pre')

    def test_changed_observations_fail_before_sampling_and_old_snapshots_are_ineligible(self):
        fit, diagnostics = fixture()
        suggestion = suggest_models(fit, diagnostics)['suggestions'][0]
        suggestion['observation_fingerprint'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            prepare_suggestion(suggestion, FakeSimulation)
        fit.pop('observation_fingerprint')
        old = suggest_models(fit, diagnostics)['suggestions'][0]
        self.assertFalse(old['evidence_comparison']['parent_comparison_eligible'])
        self.assertEqual(old['evidence_comparison']['observation_validation'], 'unavailable')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'rv.vels'
            source.write_text('1 2 3\n')
            fit['data']['input_files'] = [{'path': str(source),
                                          'sha256': sha256(source.read_bytes()).hexdigest()}]
            checked = suggest_models(fit, diagnostics)['suggestions'][0]
            prepare_suggestion(checked, FakeSimulation)
            source.write_text('1 200 3\n')
            with self.assertRaisesRegex(ValueError, 'input hash mismatch'):
                prepare_suggestion(checked, FakeSimulation)

    def test_real_simulation_reconstructs_dynamics_for_actual_child_planet_count(self):
        from astroemperor import Simulation

        fit, diagnostics = fixture()
        fit.pop('observation_fingerprint')
        fit['configuration']['switch_dynamics'] = True
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            rv_directory = base / 'datafiles' / 'HD55693' / 'RV'
            rv_directory.mkdir(parents=True)
            observations = fit['observations']
            for instrument in (0, 1):
                mask = np.asarray(observations['instrument']) == instrument
                np.savetxt(rv_directory / ('instrument_' + str(instrument) + '.vels'),
                           np.column_stack([np.asarray(observations[key])[mask]
                                            for key in ('time', 'rv', 'error')]))
            fit['data'].update(read_loc=str(base) + '/', pre_analysis_config={
                'max_frequencies': 80, 'window_max_frequencies': 80, 'alias_max_comparisons': 1})
            variants = suggest_models(fit, diagnostics)['suggestions']
            original_directory = os.getcwd()
            try:
                os.chdir(directory)
                for index, suggestion in enumerate(variants):
                    with contextlib.redirect_stdout(io.StringIO()):
                        sim = prepare_suggestion(suggestion, Simulation, base / ('run_' + str(index)))
                        sim.apply_conditions()
                        sim.update_model()
                    self.assertTrue(sim.switch_dynamics)
                    additional = [p for b in sim.blocks__ for p in b.additional_parameters]
                    hill = [p for p in additional
                            if (p.get('name') if isinstance(p, dict) else p.name) == 'Hill']
                    self.assertEqual(len(hill), int(suggestion['model']['n_keplerians'] > 1))
                    if hill:
                        value = hill[0].get('prargs') if isinstance(hill[0], dict) else hill[0].prargs
                        self.assertEqual(value[0], suggestion['model']['n_keplerians'])
            finally:
                os.chdir(original_directory)


if __name__ == '__main__':
    unittest.main()
