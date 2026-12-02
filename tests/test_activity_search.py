"""Bounded count/family search checks using controlled fits, never a sampler."""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astroemperor.cloak.search import compare_evidence, execute_suggestions, plan_model_search
from test_activity_controller import FakeSimulation, fixture


def zero_template():
    fit, diagnostics = fixture()
    fit['blocks'] = [block for block in fit['blocks'] if block['type'] != 'Keplerian']
    fit['planets'] = []
    fit['diagnostics'] = diagnostics
    fit['evidence'] = {'logZ': None, 'error': None, 'converged': None, 'status': 'unfitted'}
    fit['run_id'] = 'unfitted_0K'
    return fit


def fitted_result(simulation, suggestion, *, converged=True, association_at=2):
    count = suggestion['model']['n_keplerians']
    family = suggestion['model']['family']
    result = zero_template()
    result['run_id'] = '%s_%sK' % (family, count)
    result['configuration'] = deepcopy(suggestion['configuration'])
    result['blocks'], result['planets'] = [], []
    for block in simulation.blocks__:
        parameters = []
        for parameter in block:
            prior = deepcopy(suggestion['prior_conditions'][parameter.name])
            interval = suggestion['initial_positions'].get(parameter.name)
            value = float(np.mean(interval)) if interval else float(np.mean(prior['limits']))
            parameters.append(dict(prior, name=parameter.name, value=value))
        result['blocks'].append({'type': block.type_, 'number': block.number_, 'parameters': parameters})
        if block.type_ == 'Keplerian':
            period = parameters[0]['value']
            result['planets'].append({'number': block.number_, 'period': period, 'amplitude': 10.})
    result['diagnostics']['suspects'] = (result['diagnostics']['suspects']
                                         if family == 'keplerian' and count >= association_at else [])
    next_period = [30., 150., 250., 400.][min(count, 3)]
    result['residual_diagnostics'] = {'deterministic_residual': {
        'periodograms': [{'id': 'deterministic_residual:combined', 'kind': 'residual',
                          'instrument': 'combined', 'candidates': [
                              {'id': 'residual_%s' % count, 'period': next_period,
                               'frequency': 1 / next_period, 'power': .9,
                               'significant': True, 'poorly_resolved': False}]}],
        'suspects': [],
    }}
    evidence = ([100., 110., 120., 121.] if family == 'keplerian' else [130., 140., 142., 150.])[min(count, 3)]
    result['evidence'] = {'logZ': evidence, 'error': .1, 'converged': converged, 'status': 'complete'}
    return result


class ActivitySearchTests(unittest.TestCase):
    def execute(self, runner, budget=None, template=None, search_config=None):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            bundle = plan_model_search(template if template is not None else zero_template(),
                                       config={'max_planets': 3, **(search_config or {})})
            report = execute_suggestions(
                bundle, execute=True, simulation_factory=FakeSimulation, runner=runner,
                output_directory=directory, output=Path(directory) / 'report.json',
                config={'max_models': 12, 'max_planets': 3, 'max_depth': 8, **(budget or {})})
            self.assertTrue((Path(directory) / 'report.json').is_file())
        return report

    def test_plans_only_zero_keplerian_and_default_is_advisory(self):
        bundle = plan_model_search(zero_template())
        self.assertEqual(bundle['mode'], 'model_search')
        self.assertEqual([s['model']['n_keplerians'] for s in bundle['suggestions']], [0])
        self.assertFalse(execute_suggestions(bundle)['executed'])
        with self.assertRaisesRegex(ValueError, '0K'):
            plan_model_search(fixture()[0])

    def test_counts_first_then_activity_baseline_and_successive_counts(self):
        report = self.execute(fitted_result)
        sequence = [(r['model']['family'], r['model']['n_keplerians']) for r in report['runs']]
        self.assertEqual(sequence, [('keplerian', 0), ('keplerian', 1), ('keplerian', 2),
                                    ('keplerian', 3), ('rotation', 0), ('rotation', 1), ('rotation', 2)])
        self.assertEqual(report['runs'][3]['comparison']['status'], 'fails')
        self.assertEqual(report['runs'][-1]['comparison']['status'], 'fails')
        self.assertEqual(report['runs'][4]['comparison']['status'], 'baseline')
        self.assertEqual(report['runs'][5]['comparison_parent_run'], 'rotation_0K')
        self.assertEqual(report['runs'][2]['queued_activity_families'], ['rotation'])
        self.assertEqual(report['termination'], 'queue_exhausted')

    def test_adapted_sampler_ladder_does_not_stop_successive_counts(self):
        template = zero_template()
        template['configuration'].update(
            engine='reddemcee', engine_config={'setup': [3, 16, 50, 1],
                                               'ntemps': 3, 'betas': None})
        seen_ladders = []

        def runner(simulation, suggestion):
            result = fitted_result(simulation, suggestion, association_at=99)
            seen_ladders.append(deepcopy(suggestion['configuration']['engine_config']['betas']))
            count = suggestion['model']['n_keplerians']
            result['configuration']['engine_config']['betas'] = [1., .4 + count * .02, 0.]
            return result

        report = self.execute(runner, {'max_models': 3}, template=template)
        self.assertEqual([run['model']['n_keplerians'] for run in report['runs']], [0, 1, 2])
        self.assertIsNone(seen_ladders[0])
        np.testing.assert_allclose(seen_ladders[1:], [[1., .4, 0.], [1., .42, 0.]])
        self.assertTrue(report['runs'][1]['within_activity_family'])
        self.assertEqual(report['runs'][1]['comparison']['status'], 'passes')
        self.assertEqual(report['runs'][1]['comparison_parent_run'], 'keplerian_0K')

    def test_activity_discovered_at_failed_count_still_runs(self):
        def runner(simulation, suggestion):
            result = fitted_result(simulation, suggestion)
            if suggestion['model']['family'] == 'keplerian' and len(result['planets']) == 2:
                result['evidence']['logZ'] = 111.
            return result
        report = self.execute(runner)
        sequence = [(r['model']['family'], r['model']['n_keplerians']) for r in report['runs']]
        self.assertEqual(sequence[:4], [('keplerian', 0), ('keplerian', 1), ('keplerian', 2), ('rotation', 0)])
        self.assertEqual(report['runs'][2]['comparison']['status'], 'fails')

    def test_magnetic_cycle_family_also_restarts_at_zero(self):
        def runner(simulation, suggestion):
            result = fitted_result(simulation, suggestion)
            for suspect in result['diagnostics']['suspects']:
                suspect.update(Origin='stellar_magnetic_cycle', classification='possible_magnetic_cycle')
            return result
        report = self.execute(runner)
        sequence = [(r['model']['family'], r['model']['n_keplerians']) for r in report['runs']]
        self.assertEqual(sequence[4:], [('magnetic_cycle', 0), ('magnetic_cycle', 1), ('magnetic_cycle', 2)])

    def test_depth_limit_stops_growth_and_preserves_reason(self):
        report = self.execute(fitted_result, {'max_depth': 1})
        self.assertEqual([r['model']['n_keplerians'] for r in report['runs']], [0, 1])
        self.assertEqual(report['runs'][-1]['branch_stop_reason'], 'maximum branch depth')

    def test_inconclusive_expansion_is_explicit_and_never_an_evidence_pass(self):
        def runner(simulation, suggestion):
            return fitted_result(simulation, suggestion, converged=None, association_at=99)
        strict = self.execute(runner)
        self.assertEqual(len(strict['runs']), 1)
        report = self.execute(runner, {'expand_inconclusive': True, 'max_models': 3})
        self.assertEqual([r['model']['n_keplerians'] for r in report['runs']], [0, 1, 2])
        self.assertEqual(report['runs'][1]['comparison']['status'], 'inconclusive')
        self.assertEqual(report['runs'][1]['expansion_status'], 'exploratory_inconclusive')
        self.assertEqual(report['termination'], 'max_models')
        self.assertFalse(any(r['comparison']['status'] in ('passes', 'fails') for r in report['runs']))

    def test_failure_does_not_discard_already_queued_activity_family(self):
        def runner(simulation, suggestion):
            if suggestion['model']['family'] == 'keplerian' and suggestion['model']['n_keplerians'] == 2:
                raise RuntimeError('fit failed')
            return fitted_result(simulation, suggestion, association_at=1)
        report = self.execute(runner)
        self.assertEqual(report['runs'][2]['status'], 'failed')
        self.assertEqual(report['runs'][2]['comparison']['status'], 'inconclusive')
        self.assertEqual(report['runs'][3]['model']['family'], 'rotation')

    def test_unknown_activity_never_forces_rotation_and_residuals_seed_new_planets(self):
        periods = []
        def runner(simulation, suggestion):
            periods.append([np.mean(interval) for name, interval in suggestion['initial_positions'].items()
                            if name.startswith('Period ')])
            return fitted_result(simulation, suggestion, association_at=99)
        report = self.execute(runner)
        self.assertEqual([r['model']['n_keplerians'] for r in report['runs']], [0, 1, 2, 3])
        self.assertEqual(periods[:3], [[], [30.], [30., 150.]])

    def test_default_evidence_threshold_uses_three_and_accepts_equality(self):
        parent = {'logZ': 100., 'error': .4, 'converged': True, 'status': 'complete'}
        child = dict(parent, logZ=103.)
        comparison = compare_evidence(child, parent)
        self.assertEqual(comparison['minimum_log_bayes_factor'], 3.)
        self.assertEqual(comparison['uncertainty_multiplier'], 0.)
        self.assertEqual(comparison['status'], 'passes')
        self.assertEqual(compare_evidence(dict(child, logZ=102.999), parent)['status'], 'fails')

    def test_evidence_drives_counts_without_any_residual_peak(self):
        new_planet_starts = []

        def runner(simulation, suggestion):
            count = suggestion['model']['n_keplerians']
            if count:
                new_planet_starts.append(suggestion['initial_positions'].get('Period ' + str(count)))
            result = fitted_result(simulation, suggestion, association_at=99)
            result['diagnostics'] = {'periodograms': [], 'suspects': []}
            result['residual_diagnostics'] = {}
            return result

        report = self.execute(runner, {'max_planets': 5}, search_config={'max_planets': 5})
        self.assertEqual([r['model']['n_keplerians'] for r in report['runs']], [0, 1, 2, 3])
        self.assertEqual(new_planet_starts, [None, None, None])
        self.assertEqual(report['runs'][-1]['branch_stop_reason'], 'evidence criterion failed')

    def test_weak_or_unresolved_peaks_do_not_stop_counts_or_narrow_new_period(self):
        for candidate_changes in ({'significant': False}, {'poorly_resolved': True}):
            with self.subTest(candidate_changes=candidate_changes):
                new_planet_starts = []

                def runner(simulation, suggestion):
                    count = suggestion['model']['n_keplerians']
                    if count:
                        new_planet_starts.append(suggestion['initial_positions'].get('Period ' + str(count)))
                    result = fitted_result(simulation, suggestion, association_at=99)
                    candidate = result['residual_diagnostics']['deterministic_residual']['periodograms'][0]['candidates'][0]
                    candidate.update(candidate_changes)
                    return result

                report = self.execute(runner, {'max_planets': 5}, search_config={'max_planets': 5})
                self.assertEqual([r['model']['n_keplerians'] for r in report['runs']], [0, 1, 2, 3])
                self.assertEqual(new_planet_starts, [None, None, None])
                self.assertEqual(report['runs'][-1]['comparison']['status'], 'fails')

    def test_default_signal_cap_counts_keplerians_cycle_and_rotation_together(self):
        fitted_components = []

        def runner(simulation, suggestion):
            count = suggestion['model']['n_keplerians']
            configuration = suggestion['configuration']
            terms = (configuration.get('my_kernel') or {}).get('terms', [])
            rotation_count = terms.count('RotationTerm') if configuration.get('switch_celerite') else 0
            cycle_count = int(bool(configuration.get('sinusoid')))
            fitted_components.append((count, cycle_count, rotation_count))
            result = fitted_result(simulation, suggestion, association_at=99)
            result['evidence']['logZ'] = 100. + 10. * count
            if count:
                rotation = deepcopy(fixture()[1]['suspects'][0])
                cycle = dict(rotation, id='cycle30', Origin='stellar magnetic cycle',
                             classification='possible_magnetic_cycle')
                result['diagnostics']['suspects'] = [rotation, cycle]
            return result

        report = self.execute(runner, {'max_models': 32, 'max_planets': 8, 'max_depth': 16},
                              search_config={'max_planets': 8})
        self.assertEqual(report['budget']['max_signals'], 5)
        self.assertTrue(all(sum(components) <= 5 for components in fitted_components))
        self.assertTrue(all(rotation_count <= 1 for _, _, rotation_count in fitted_components))
        self.assertTrue({(5, 0, 0), (4, 1, 0), (4, 0, 1), (3, 1, 1)}.issubset(fitted_components))
        combined = [r for r in report['runs'] if r['model']['family'] == 'rotation+magnetic_cycle']
        self.assertEqual([r['model']['n_keplerians'] for r in combined], [0, 1, 2, 3])
        self.assertEqual(report['termination'], 'queue_exhausted')


if __name__ == '__main__':
    unittest.main()
