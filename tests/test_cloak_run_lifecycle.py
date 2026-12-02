"""Successful CLOAK output precedes chain cleanup; retries never reread deleted chains."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from astroemperor.emp import emp_counsil
from astroemperor.cloak.run_lifecycle import finish_cloak_run
from astroemperor.cloak.search import (
    _activity_family_signature, _equivalent_configuration, suggest_models)


class CloakRunLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.events = []
        self.simulation = SimpleNamespace(
            saveplace=str(self.root), backend_name='target_run_1',
            delete_chains_after_run=True,
            run_plot_routines=self.plot, activity_fit_result=self.snapshot)

    def plot(self):
        self.events.append('plots')

    def snapshot(self, destination):
        self.events.append('snapshot')
        self.assertEqual(destination, self.root / 'diagnostics' / 'fit_result.json')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text('{"fit": "saved"}\n')
        return {'fit': 'saved'}

    def cleanup(self, simulation):
        self.assertIs(simulation, self.simulation)
        self.events.append('cleanup')
        self.assertTrue((self.root / 'diagnostics' / 'fit_result.json').is_file())
        return {'status': 'cleaned', 'deleted': ['owned_chain.h5']}

    def test_plots_and_snapshot_are_saved_before_cleanup_and_receipt(self):
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains', side_effect=self.cleanup):
            receipt = finish_cloak_run(self.simulation)
        self.assertEqual(self.events, ['plots', 'snapshot', 'cleanup'])
        path = self.root / 'diagnostics' / 'chain_cleanup.json'
        self.assertEqual(json.loads(path.read_text()), receipt)

    def test_plot_failure_preserves_chain_and_does_not_save_final_snapshot(self):
        self.simulation.run_plot_routines = lambda: (_ for _ in ()).throw(RuntimeError('plot failed'))
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains') as cleanup:
            with self.assertRaisesRegex(RuntimeError, 'plot failed'):
                finish_cloak_run(self.simulation)
        cleanup.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertFalse((self.root / 'diagnostics' / 'chain_cleanup.json').exists())

    def test_snapshot_failure_preserves_chain(self):
        self.simulation.activity_fit_result = lambda destination: (_ for _ in ()).throw(OSError('snapshot failed'))
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains') as cleanup:
            with self.assertRaisesRegex(OSError, 'snapshot failed'):
                finish_cloak_run(self.simulation)
        cleanup.assert_not_called()
        self.assertEqual(self.events, ['plots'])

    def test_cleanup_disabled_still_saves_plots_and_final_snapshot(self):
        self.simulation.delete_chains_after_run = False
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains') as cleanup:
            self.assertIsNone(finish_cloak_run(self.simulation))
        cleanup.assert_not_called()
        self.assertEqual(self.events, ['plots', 'snapshot'])
        self.assertFalse((self.root / 'diagnostics' / 'chain_cleanup.json').exists())

    def test_second_call_for_same_run_is_idempotent(self):
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains', side_effect=self.cleanup):
            first = finish_cloak_run(self.simulation)
            second = finish_cloak_run(self.simulation)
        self.assertEqual(first, second)
        self.assertEqual(self.events, ['plots', 'snapshot', 'cleanup'])

    def test_new_backend_in_same_directory_is_finished_separately(self):
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains', side_effect=self.cleanup):
            finish_cloak_run(self.simulation)
            self.simulation.backend_name = 'target_run_2'
            finish_cloak_run(self.simulation)
        self.assertEqual(self.events, ['plots', 'snapshot', 'cleanup'] * 2)

    def test_failed_cleanup_does_not_write_success_receipt(self):
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains', side_effect=OSError('cleanup failed')):
            with self.assertRaisesRegex(OSError, 'cleanup failed'):
                finish_cloak_run(self.simulation)
        self.assertFalse((self.root / 'diagnostics' / 'chain_cleanup.json').exists())

    def test_receipt_retry_does_not_replot_or_repeat_cleanup(self):
        with patch('astroemperor.cloak.run_cleanup.cleanup_run_chains', side_effect=self.cleanup) as cleanup:
            with patch('astroemperor.cloak.run_lifecycle.write_json', side_effect=OSError('receipt failed')):
                with self.assertRaisesRegex(OSError, 'receipt failed'):
                    finish_cloak_run(self.simulation)
            finish_cloak_run(self.simulation)
        self.assertEqual(self.events, ['plots', 'snapshot', 'cleanup'])
        cleanup.assert_called_once()
        self.assertTrue((self.root / 'diagnostics' / 'chain_cleanup.json').is_file())

    def postprocess_stub(self, managed):
        simulation = emp_counsil()
        simulation.time_init = 0.
        simulation.debug = lambda message: None
        simulation.logger = lambda message: self.events.append('log')
        simulation.pre_analysis = True
        simulation._joint_settings = {'mode': 'GDR4_ONLY'}
        simulation._cloak_managed_run = managed
        simulation.saveplace = str(self.root)
        simulation.ajuste = []
        (self.root / 'restore').mkdir()
        for name in ('_postprocess_setup', '_postprocess_set_samples', '_get_fit',
                     '_calculate_statistics', '_set_p_values', '_set_additional_parameters',
                     '_set_posteriors', '_print_posteriors', '_print_postproc_log',
                     '_save_chain_summary', '_save_latex', '_activity_postprocess'):
            setattr(simulation, name, lambda name=name: self.events.append(name))

        def report(theta):
            self.events.append('joint_report')
            return {'log_likelihood': {'Gaia DR4': -2.}}

        simulation.joint_astrometry_report = report
        return simulation

    def test_managed_postprocess_finalizes_after_diagnostics_and_joint_report(self):
        simulation = self.postprocess_stub(True)

        def finish(completed):
            self.assertIs(completed, simulation)
            self.assertTrue((self.root / 'restore' / 'joint_astrometry.json').is_file())
            self.assertGreaterEqual(completed.time_postprocess, 0.)
            self.events.append('finish')

        with patch('astroemperor.cloak.run_lifecycle.finish_cloak_run', side_effect=finish) as finalizer:
            simulation.postprocess()
        finalizer.assert_called_once_with(simulation)
        self.assertLess(self.events.index('_activity_postprocess'), self.events.index('joint_report'))
        self.assertEqual(self.events[-1], 'finish')

    def test_unmanaged_postprocess_preserves_legacy_lifecycle(self):
        simulation = self.postprocess_stub(False)
        with patch('astroemperor.cloak.run_lifecycle.finish_cloak_run') as finalizer:
            simulation.postprocess()
        finalizer.assert_not_called()
        self.assertTrue((self.root / 'restore' / 'joint_astrometry.json').is_file())

    def plot_variant_suggestions(self):
        from test_activity_controller import fixture
        fit, diagnostics = fixture()
        first = suggest_models(fit, diagnostics)['suggestions'][0]
        first['configuration'].update({
            'plot_all': {'format': 'png', 'saveloc': str(self.root / 'run_1'), 'time_to_plot': 0.},
            'plot_keplerian_model': {'format': 'pdf', 'saveloc': str(self.root / 'run_1'),
                                     'time_to_plot': .2},
            'plot_posteriors': {'format': 'png', 'temps': [0], 'time_to_plot': 1.2},
        })
        second = deepcopy(first)
        for name, options in second['configuration'].items():
            if name.startswith('plot_'):
                options.update(format='svg', saveloc=str(self.root / 'run_2'), time_to_plot=9.7)
        return first, second

    def test_plot_formats_runtime_paths_and_times_do_not_split_search_families(self):
        first, second = self.plot_variant_suggestions()
        self.assertEqual(_activity_family_signature(first), _activity_family_signature(second))
        self.assertEqual(_equivalent_configuration(first), _equivalent_configuration(second))

    def test_actual_nuisance_prior_change_still_splits_search_families(self):
        first, second = self.plot_variant_suggestions()
        second['prior_conditions']['Offset 1']['limits'] = [-101., 101.]
        self.assertNotEqual(_activity_family_signature(first), _activity_family_signature(second))
        self.assertNotEqual(_equivalent_configuration(first), _equivalent_configuration(second))


if __name__ == '__main__':
    unittest.main()
