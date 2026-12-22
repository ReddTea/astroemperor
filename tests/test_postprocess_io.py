"""Profiled streamed runs: same samples and diagnostics, fewer backend reads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from emcee.autocorr import integrated_time
from reddemcee.hdf import PTHDFBackend

import astroemperor as emp
from astroemperor.evidence_diagnostics import reduce_temperatures
from astroemperor.math_utils import ensemble_autocorr_time
from astroemperor.postprocess import prepare_backend, scratch_directory
from test_vectorised import peg_simulation


class PostprocessIOTests(unittest.TestCase):
    def test_parallel_fft_parity_including_non_power_of_two(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(735, 113, 8)).cumsum(axis=0)
        expected = integrated_time(x, quiet=True)
        for workers in (1, 2, 4):
            np.testing.assert_allclose(ensemble_autocorr_time(x, workers=workers), expected,
                                       rtol=1e-12, atol=1e-12)

    def test_whole_row_layout_only_before_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            b = PTHDFBackend(Path(directory) / 'backend.h5')
            b.reset(2, 512, 22)
            prepare_backend(b)
            with b[0].open('a') as f:
                self.assertEqual(f['mcmc/chain'].chunks, (64, 512, 22))
                self.assertEqual(f['mcmc/log_like'].chunks, (64, 512))
                f['mcmc'].attrs['iteration'] = 1
            with self.assertRaisesRegex(ValueError, 'populated'):
                prepare_backend(b)

    def test_retained_backends_always_live_with_model(self):
        sim = peg_simulation()
        sim.backend_scratch = '/not/a/directory'
        sim.result_storage = 'full'
        self.assertIsNone(scratch_directory(sim))
        sim.result_storage = 'auto'
        sim.save_backends = True
        self.assertIsNone(scratch_directory(sim))
        sim.save_backends = False
        with self.assertRaises(FileNotFoundError):
            scratch_directory(sim)

    def test_streamed_ss_auto_and_cherry_use_exact_unfiltered_samples(self):
        with tempfile.TemporaryDirectory() as output, tempfile.TemporaryDirectory() as scratch:
            sim = peg_simulation()
            sim.engine_config.update(setup=[3, 128, 1240, 2], seed=47, betas=[1., .3, 0.])
            sim.save_loc = output + '/'
            sim.backend_scratch = scratch
            sim.posterior_fit_method = None
            sim.run_config.update(burnin=19, thin=3)
            sim.result_storage = 'auto'
            sim.switch_evidence = True
            sim.evidence_method = 'ss'
            sim.cherry.update(cherry=True, median=True)
            sim.run()
            directory = sim._scratch_directory
            self.assertEqual(directory.parent, Path(scratch).resolve())
            self.assertTrue(sim._backend_path('_0.h5').is_file())
            raw = sim.sampler.get_chain()
            likes = sim.sampler.get_log_like()
            posts = sim.sampler.get_log_prob()
            expected_z = sim.sampler.get_evidence_ss(discard=19)
            reduced = reduce_temperatures(directory, sim.backend_name, sim.sampler.get_betas())
            # Even when thinning, the native evidence must see all post-burn rows.
            with patch.object(sim.sampler.backend[0], 'get_log_like',
                              side_effect=AssertionError('duplicate cold likelihood read')):
                sim.postprocess()
            np.testing.assert_array_equal(sim.evidence, expected_z)
            self.assertNotIn('_post_cache', vars(sim))
            self.assertIsNone(sim.sampler.backend._capture)
            for t in range(3):
                window = posts[t, 21::3]
                mask = window > np.median(window)
                np.testing.assert_array_equal(sim.chain[t], raw[t, 21::3][mask])
                self.assertEqual(sim._mean_log_likes[t], likes[t, 21::3][mask].mean())
            folder = Path(sim.saveplace) / 'restore'
            timing = json.loads((folder / 'postprocess_timings.json').read_text())
            self.assertTrue(timing['scratch'])
            self.assertEqual(timing['stages'], sim.postprocess_timings)
            self.assertLessEqual(sum(row['wall_s'] for row in timing['stages'].values()),
                                 timing['total_wall_s'] + .001)
            self.assertTrue({'evidence', 'autocorrelation', 'chain_read', 'log_prob_read',
                             'likelihood_diagnostics', 'posterior_storage'} <= timing['stages'].keys())
            sim._delete_backends()
            self.assertFalse(directory.exists())
            result = emp.restore(sim.saveplace)
            steps = result.get_steps() - 1
            self.assertEqual(len(steps), 782)
            self.assertTrue(np.all((steps - 21) % 3 == 0))
            with h5py.File(folder / 'results.h5') as f:
                for key, arr in [('chain', raw), ('log_like', likes), ('log_prob', posts)]:
                    np.testing.assert_array_equal(f['cold'][key][:], arr[0, steps])
                for key, arr in reduced.items():
                    group = 'history' if key == 'median_log_like' else 'evidence_series'
                    np.testing.assert_array_equal(f[group][key][:], arr)
