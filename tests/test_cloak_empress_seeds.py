"""EMPRESS engineering starts for new planets, without inference or source writes."""
from copy import deepcopy
import importlib
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astroemperor.cloak.empress_seeds import apply_empress_seeds, build_seed_bank


class ApplyEmpressSeedTests(unittest.TestCase):
    def suggestion(self):
        return {
            'model': {'n_keplerians': 2},
            'data': {'empress': {'initial_positions_by_count': {'2': {
                'Period 1': [29., 31.], 'Period 2': [149., 151.],
                'Amplitude 2': [4.5, 5.5], 'Eccentricity 2': [0., .1]}}}},
            'prior_conditions': {
                'Period 1': {'limits': [1.1, 20000.]},
                'Period 2': {'limits': [1.1, 20000.]},
                'Amplitude 2': {'limits': [.5, 1000.]},
                'Eccentricity 2': {'limits': [0., 1.], 'prior': 'Normal', 'prargs': [0., .1]}},
            'initial_positions': {'Period 1': [30.1, 30.2], 'Period 2': [249., 251.]},
        }

    def test_only_new_planet_uses_saved_starts_and_priors_are_unchanged(self):
        suggestion = self.suggestion()
        priors = deepcopy(suggestion['prior_conditions'])
        model = deepcopy(suggestion['model'])
        self.assertIs(apply_empress_seeds(suggestion), suggestion)
        self.assertEqual(suggestion['initial_positions']['Period 1'], [30.1, 30.2])
        self.assertEqual(suggestion['initial_positions']['Period 2'], [149., 151.])
        self.assertEqual(suggestion['initial_positions']['Eccentricity 2'], [0., .1])
        self.assertEqual(suggestion['prior_conditions'], priors)
        self.assertEqual(suggestion['model'], model)

    def test_missing_count_retains_residual_start(self):
        suggestion = self.suggestion()
        suggestion['data']['empress']['initial_positions_by_count'] = {}
        before = deepcopy(suggestion)
        self.assertEqual(apply_empress_seeds(suggestion), before)

    def test_fixed_parameters_and_changed_support_keep_existing_start(self):
        suggestion = self.suggestion()
        suggestion['prior_conditions']['Period 2']['fixed'] = 250.
        suggestion['prior_conditions']['Amplitude 2']['limits'] = [10., 100.]
        apply_empress_seeds(suggestion)
        self.assertEqual(suggestion['initial_positions']['Period 2'], [249., 251.])
        self.assertNotIn('Amplitude 2', suggestion['initial_positions'])


class NativeEmpressSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.branches = importlib.import_module('empress.branch_handoff')
            importlib.import_module('empress.automated_emperor')
        except ModuleNotFoundError as exc:
            if exc.name == 'empress':
                raise unittest.SkipTest('Optional EMPRESS package unavailable') from exc
            raise

    def setUp(self):
        from test_empress_handoff import make_export, TARGET
        self.target = TARGET
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        make_export(self.root, self.branches)

    def test_baseline_search_uses_leader_and_native_phase_epoch(self):
        from test_empress_handoff import snapshot
        before = snapshot(self.root)
        bank = build_seed_bank(self.root, self.target, {'branch_path': 'baseline', 'component_count': 0})
        self.assertEqual(set(bank), {'1'})
        self.assertAlmostEqual(np.mean(bank['1']['Period 1']), 13.171)
        self.assertAlmostEqual(np.mean(bank['1']['Amplitude 1']), 5.)
        phase = (math.atan2(4., 3.) + 2 * math.pi * 7. / 13.171) % (2 * math.pi)
        self.assertAlmostEqual(np.mean(bank['1']['Phase 1']), phase)
        self.assertEqual(bank['1']['Eccentricity 1'], [0., .1])
        self.assertFalse(any(name.startswith(('Offset ', 'Jitter ')) for name in bank['1']))
        self.assertEqual(snapshot(self.root), before)

    def test_explicit_seed_branch_selects_only_that_saved_branch(self):
        bank = build_seed_bank(self.root, self.target, {'seed_branch_path': 'baseline'})
        self.assertEqual(bank, {})
        bank = build_seed_bank(self.root, self.target, {'seed_branch_path': 'A'})
        self.assertEqual(set(bank), {'1'})

    def test_saved_signal_outside_independent_support_is_not_used(self):
        bank = build_seed_bank(self.root, self.target, {
            'priors': {'Amplitude': {'limits': [10., 100.]}}})
        self.assertEqual(bank, {})

    def test_changed_native_input_is_rejected(self):
        path = next((self.root / 'datafiles').rglob('*.vels'))
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            build_seed_bank(self.root, self.target, {})


if __name__ == '__main__':
    unittest.main()
