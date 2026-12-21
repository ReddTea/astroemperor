"""Budgeted posterior snapshots, including real backend cleanup and restoration."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

import astroemperor as emp
from astroemperor.result_storage import _save_sampler, storage_level
from astroemperor.sized_storage import size_budget, stratified_rows, target_rows
from test_vectorised import peg_simulation


class SizedStorageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_options(self):
        sim = emp.Simulation()
        for level in ('100 MB', '100mb', 'size'):
            sim.result_storage = level
            self.assertEqual(storage_level(sim), 'size')
            self.assertEqual(size_budget(sim), 100_000_000)
        for value in (-1, 0, True, None, '1', np.nan, np.inf):
            sim.result_storage_size = value
            with self.assertRaisesRegex(ValueError, 'result_storage_size'):
                storage_level(sim)
        sim.result_storage = 'auto'
        self.assertIsNone(size_budget(sim))
        self.assertEqual(target_rows(20_000, 512), 256)
        self.assertEqual(target_rows(20_000, 256), 391)
        self.assertEqual(target_rows(50, 256), 50)

    def test_temporal_coverage_and_reproducibility(self):
        rows = stratified_rows(10001, 1000)
        np.testing.assert_array_equal(rows, stratified_rows(10001, 1000))
        self.assertGreater(np.diff(rows).min(), 0)
        self.assertLessEqual(np.diff(rows).max(), 22)
        self.assertLess(rows[0], 22)
        self.assertGreater(rows[-1], 9978)

    def test_real_backend_size_snapshot(self):
        sim = peg_simulation()
        sim.save_loc = str(self.root) + '/'
        sim.engine_config.update(setup=[3, 32, 400, 1], seed=1234, betas=[1., .3, 0.],
                                 tsw_history=True, smd_history=True)
        sim.run_config.update(burnin=.25, thin=2)
        sim.cores__ = 1
        sim.switch_evidence = True
        sim.evidence_method = 'ss'
        sim.posterior_fit_method = None
        sim.result_storage = '0.2 MB'
        sim.run()
        with self.assertWarnsRegex(UserWarning, 'Suggested budget'):
            sim.postprocess()
        path = Path(sim.saveplace) / 'restore/results.h5'
        before = path.read_bytes()
        self.assertLessEqual(len(before), 200_000)
        saved = emp.restore(path)
        info = saved.storage_info
        self.assertEqual(info, sim.result_storage_info)
        self.assertEqual(info['size_bytes'], len(before))
        self.assertLess(info['saved_draws'], 150*32)
        self.assertEqual(info['available_draws'], 150*32)
        self.assertEqual(info['original_discard'], 100)
        self.assertEqual(info['original_thin'], 2)
        shifts = abs(np.median(saved.get_chain(), axis=0) - sim.fit_median) / sim.sigmas
        self.assertAlmostEqual(info['max_median_shift_sigma'], shifts.max())
        self.assertEqual(info['worst_parameter'], saved.free_names[shifts.argmax()])
        steps = saved.get_steps()
        self.assertTrue(np.all((steps > 100) & (steps <= 400) & (steps % 2 == 0)))
        indices = (steps-100)//2-1
        for data, restored in [(sim.chain[0], saved.get_chain), (sim.likes[0], saved.get_log_like),
                               (sim.posts[0], saved.get_log_prob)]:
            grouped = data.reshape(150, 32, *data.shape[1:])
            np.testing.assert_array_equal(grouped[indices], restored(flat=False))
        sim.result_storage = 'size'
        sim.result_storage_size = .0001
        with self.assertRaisesRegex(ValueError, 'cannot fit'):
            sim.save_results()
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(sim._backend_path('_0.h5').exists())
        sim.result_storage = 'auto'
        sim.save_results()
        auto = emp.restore(path)
        np.testing.assert_array_equal(auto.get_chain(), sim.chain[0])
        self.assertLessEqual(path.stat().st_size, auto.storage_info['suggested_mb'] * 1_000_000)
        diag = auto.sampling_diagnostics()
        sim.result_storage = 'size'
        sim.result_storage_size = .2
        sim.cherry.update(cherry=True, median=True)
        with self.assertWarns(UserWarning):
            sim.save_results()
        filtered = emp.restore(path)
        np.testing.assert_array_equal(filtered.get_chain(flat=False),
                                      sim.chain[0].reshape(150, 32, -1)[indices])
        self.assertEqual(len(filtered.get_chain()), info['saved_draws']//2)
        sim.cherry.update(cherry=False, median=False)
        with self.assertWarns(UserWarning):
            sim.save_results()
        sim._delete_backends()
        self.assertFalse(sim._backend_path('_0.h5').exists())
        saved = emp.restore(path)
        np.testing.assert_array_equal(saved.get_steps(), steps)
        self.assertEqual(saved.get_chain().shape, (len(steps)*32, len(saved.free_names)))
        np.testing.assert_array_equal(saved.get_steps(burnin=2, thin=2), steps[3::2])
        with patch('astroemperor.sampling_diagnostics._tau', side_effect=AssertionError):
            compact = saved.sampling_diagnostics()
            self.assertTrue(compact['cold']['sparse'])
            np.testing.assert_array_equal(compact['cold']['trace_steps'], steps)
            np.testing.assert_allclose([p['ess'] for p in compact['cold']['params']],
                                       [p['ess'] for p in diag['cold']['params']])
            self.assertEqual(compact['evidence']['ss'], diag['evidence']['ss'])
            self.assertEqual(compact['steps'], 400)
            self.assertFalse(saved.sampling_diagnostics(thin=2)['cold']['saved_tau'])
        figure = saved.plot('trace', dpi=35)
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), steps)
        saved.plot('histograms', dpi=35)
        saved.plot('corner', parameters=saved.free_names[:2], dpi=35)
        saved.plot('rates', dpi=35)
        saved.predict([2451234., 2451235.], samples=30)
        self.assertIn('Posterior snapshots', saved.report().read_text())

    def test_memory_sampler_with_tight_budget_and_multiple_steps(self):
        sim = peg_simulation()
        sim.save_loc = str(self.root) + '/'
        sim.engine_config.update(setup=[3, 32, 400, 2], seed=1234, betas=[1., .3, 0.],
                                 tsw_history=True, smd_history=True)
        sim.run_config.update(burnin=.5, thin=3)
        sim.backend_bool = False
        sim.posterior_fit_method = None
        sim.switch_evidence = False
        sim.result_storage = '0.08 MB'
        sim.run()
        with self.assertWarns(UserWarning):
            sim.postprocess()
        sim._delete_backends()
        result = emp.restore(sim.saveplace)
        self.assertLessEqual(result.storage_info['size_bytes'], 80_000)
        self.assertTrue(result.storage_info['omitted_history'])
        self.assertTrue(result.has_chain)
        self.assertEqual(result.sampling_diagnostics()['steps'], 800)
        index = (result.get_steps()-400)//3 - 1
        np.testing.assert_array_equal(result.get_chain(flat=False),
                                      sim.chain[0].reshape(-1, 32, len(result.free_names))[index])

    def test_nested_posterior_is_subsampled_after_resampling(self):
        n = 20_000
        values = np.arange(n, dtype=float)
        sim = SimpleNamespace(result_storage='0.1 MB', _joint_settings=None,
                              sampler=dict(logwt=np.full(n, -np.log(n)), logz=[0.],
                                           samples=values[:, None], logl=-values))
        meta = dict(engine='dynesty', storage='size')
        with h5py.File(self.root / 'nested.h5', 'w') as out:
            _save_sampler(sim, out, meta)
            self.assertLess(len(out['cold/chain']), n)
            self.assertNotIn('cold/log_prob', out)
            np.testing.assert_array_equal(out['cold/chain'][:, 0, 0], -out['cold/log_like'][:, 0])
            self.assertNotIn('history', out)
