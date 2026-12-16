"""Compare batched diagnostics and summaries with their single-series definitions."""

import unittest
from unittest.mock import Mock

import numpy as np
from emcee.autocorr import integrated_time
from reddemcee import PTSampler

from astroemperor.configuration import SamplerSetup
from astroemperor.emp import emp_counsil
from astroemperor.math_utils import ensemble_autocorr_time, hdi_of_chain, median_and_intervals
from astroemperor.reporting import CONFIDENCE_MASSES


class PostprocessParityTests(unittest.TestCase):
    def test_batched_autocorrelation_preserves_walker_weights_and_thinning(self):
        rng = np.random.default_rng(42)
        chain = rng.normal(size=(513, 53, 4))
        # Force several FFT batches. Walkers with long memory and very
        # different amplitudes must still have equal weight in the average ACF.
        chain[:, ::2] = 100 * np.cumsum(chain[:, ::2], axis=0)
        before = chain.copy()
        for steps in (127, 256, 513):
            with self.subTest(steps=steps):
                expected = 3 * integrated_time(chain[:steps], quiet=True)
                np.testing.assert_allclose(ensemble_autocorr_time(chain[:steps], 3),
                                           expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(before, chain)
        chain[:, 0, 2] = 0
        with np.errstate(invalid='ignore'):
            np.testing.assert_allclose(ensemble_autocorr_time(chain),
                                       integrated_time(chain, quiet=True), equal_nan=True)

    def test_retained_samples_read_once_before_cherry_selection(self):
        rng = np.random.default_rng(142)
        raw = rng.normal(size=(2, 81, 8, 2))
        posts = rng.normal(size=(2, 81 * 8))
        likes = rng.normal(size=posts.shape)
        result = emp_counsil()
        result.sampler_setup = SamplerSetup(2, 8, 166, 1)
        result.reddemcee_discard, result.reddemcee_thin = 4, 2
        result.cherry = {'cherry': True, 'median': True}
        result.switch_evidence = False
        sampler = result.sampler = Mock(spec=PTSampler)
        sampler.get_chain.return_value = raw
        sampler.get_log_prob.return_value = posts
        sampler.get_log_like.return_value = likes
        result._postprocess_setup_reddemcee()
        result._postprocess_set_samples_reddemcee()
        sampler.get_chain.assert_called_once_with(discard=4, thin=2)
        for i, series in enumerate(raw):
            mask = posts[i] > np.median(posts[i])
            np.testing.assert_array_equal(result.chain[i], series.reshape(-1, 2)[mask])
            np.testing.assert_array_equal(result.likes[i], likes[i, mask])
            np.testing.assert_array_equal(result.posts[i], posts[i, mask])
            np.testing.assert_allclose(result.autocorr_time[i], 2 * integrated_time(series, quiet=True))

    def test_hdf_cold_and_lazy_hot_rows_match_eager_with_and_without_cherry(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from reddemcee.hdf import PTHDFBackend
        from astroemperor.posterior_samples import TemperatureSamples

        with tempfile.TemporaryDirectory() as tmp:
            backend = PTHDFBackend(Path(tmp)/'chain.h5')
            sampler = PTSampler(12, 2, lambda x: -.5*np.sum(x*x, axis=-1),
                                lambda x: 0., betas=[1., .5, 0.], vectorise=True,
                                batch_temperatures=True, seed=42, backend=backend)
            sampler.run_mcmc(np.random.default_rng(23).normal(size=(3, 12, 2)), 37)
            raw = sampler.get_chain(discard=5, thin=2)
            likes = sampler.get_log_like(discard=5, thin=2, flat=True)
            posts = sampler.get_log_prob(discard=5, thin=2, flat=True)
            for cherry in ({'cherry':False}, {'cherry':True, 'median':True},
                           {'cherry':True, 'median':False, 'diff':.75}):
                result = emp_counsil()
                result.sampler = sampler
                result.sampler_setup = SamplerSetup(3, 12, 37, 1)
                result.reddemcee_discard, result.reddemcee_thin = 5, 2
                result.switch_evidence = False
                result.cherry = cherry
                with patch.object(backend, 'get_value', side_effect=AssertionError('full stack')):
                    result._postprocess_setup_reddemcee()
                    result._postprocess_set_samples_reddemcee()
                self.assertIsInstance(result.chain, TemperatureSamples)
                with patch.object(backend[0], 'get_value', side_effect=AssertionError('cold reread')):
                    for t in range(3):
                        mask = slice(None)
                        if cherry['cherry']:
                            mask = (posts[t] > np.median(posts[t]) if cherry['median']
                                    else np.max(posts[t])-posts[t] <= cherry['diff'])
                        np.testing.assert_array_equal(result.chain[t], raw[t].reshape(-1, 2)[mask])
                        np.testing.assert_array_equal(result.likes[t], likes[t, mask])
                        np.testing.assert_array_equal(result.posts[t], posts[t, mask])
                        self.assertEqual(result.chain.sample_count(t), len(posts[t, mask]))
                        np.testing.assert_allclose(result.autocorr_time[t], ensemble_autocorr_time(raw[t], 2))
                if not cherry['cherry']:
                    np.testing.assert_array_equal(np.asarray(result.chain), raw.reshape(3,-1,2))
                    np.testing.assert_array_equal(result.chain[-1, :, 1], raw[-1,:,:,1].ravel())
                    with patch.object(backend[2], 'get_value', side_effect=AssertionError('unrequested')):
                        np.testing.assert_array_equal(result.chain[:2, :, 0], raw[:2].reshape(2,-1,2)[:,:,0])
            result.run_config = {'stream_postprocess':False}
            result.cherry = {'cherry':False}
            result._postprocess_setup_reddemcee()
            result._postprocess_set_samples_reddemcee()
            self.assertIsInstance(result.chain, np.ndarray)
            np.testing.assert_array_equal(result.chain, raw.reshape(3,-1,2))

    def test_shared_sort_preserves_median_and_shortest_intervals(self):
        for n in (1, 12, 101, 1024):
            chain = np.random.default_rng(n).normal(size=(n, 5))
            chain[:, 1] = 1.
            chain[:, 2] = np.arange(n) % 4
            before = chain.copy()
            median, intervals = median_and_intervals(chain, CONFIDENCE_MASSES)
            np.testing.assert_array_equal(median, np.median(chain, axis=0))
            for level, mass in enumerate(CONFIDENCE_MASSES):
                np.testing.assert_array_equal(intervals[level], hdi_of_chain(chain, mass).T)
            np.testing.assert_array_equal(before, chain)
