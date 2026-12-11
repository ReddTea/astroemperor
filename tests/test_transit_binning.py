"""Weighted Gaia transit data, propagated noise, and one-time load integration."""

import contextlib
from copy import deepcopy
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from astroemperor.astrometry.joint_astrometry import EpochAstrometry, FrameCalibration, _AstrometricTerm
from astroemperor.astrometry.transit_binning import bin_gdr4_transits
import test_joint_astrometry as fixture
from test_vectorised import generate


class TransitBinningTests(unittest.TestCase):
    def epochs(self, dense=False):
        variance = np.array([1., 4., 9., 16.])
        covariance = np.diag(variance) + .2 if dense else variance
        return EpochAstrometry(
            times=2457936.875 + np.array([0., 1., .0002, 1.0002]),
            scan_ra=np.ones(4), scan_dec=np.zeros(4), parallax_factor=np.array([1., 2., 3., 4.]),
            observed=np.array([10., 20., 30., 40.]), covariance=covariance,
            tangent_point=(70., -30.), provenance={'release': 'DR4'},
            fixed_signal=np.arange(4.), reference_al=np.arange(4.) * .1,
            transit_id=2**60 + np.array([0, 1, 0, 1]),
            calibration=FrameCalibration(np.arange(8.).reshape(4, 2), np.array([.1, .2]),
                                         np.eye(2), {'source': 'test', 'release': 'DR4', 'frame': 'ICRS'}),
            metadata={'sentinel': np.array([1, 2, 3, 4])})

    def test_weights_covariance_calibration_and_jitter_are_propagated(self):
        for dense in (False, True):
            with self.subTest(dense=dense):
                source = self.epochs(dense)
                snapshot = deepcopy(source)
                result = bin_gdr4_transits(source)
                transform = np.array([[.9, 0., .1, 0.], [0., .8, 0., .2]])
                np.testing.assert_allclose(result.observed, transform @ source.observed)
                np.testing.assert_allclose(result.parallax_factor, transform @ source.parallax_factor)
                np.testing.assert_allclose(result.fixed_signal, transform @ source.fixed_signal)
                np.testing.assert_allclose(result.reference_al, transform @ source.reference_al)
                np.testing.assert_allclose(result.calibration.design, transform @ source.calibration.design)
                cov = source.covariance if dense else np.diag(source.covariance)
                effective = result.covariance if dense else np.diag(result.covariance)
                np.testing.assert_allclose(effective, transform @ cov @ transform.T)
                term = _AstrometricTerm(result)
                kernel = term.jitter_kernel if dense else np.diag(term.jitter_kernel)
                np.testing.assert_allclose(kernel, transform @ transform.T)
                np.testing.assert_array_equal(result.transit_id, 2**60 + np.arange(2))
                np.testing.assert_array_equal(result.metadata['transit_binning']['counts'], [2, 2])
                for name in ('times', 'transit_id', 'observed', 'covariance', 'scan_ra', 'scan_dec'):
                    np.testing.assert_array_equal(getattr(source, name), getattr(snapshot, name))
                    self.assertFalse(np.shares_memory(getattr(result, name), getattr(source, name)))
                result.metadata['sentinel'][0] = 10
                self.assertEqual(source.metadata['sentinel'][0], 1)

    def test_dense_calibrated_binned_likelihood_matches_scalar(self):
        from test_vectorised_astrometry import VectorisedJointAstrometryTests
        epochs = bin_gdr4_transits(self.epochs(dense=True))
        model, theta, _ = VectorisedJointAstrometryTests().make_model({'Gaia DR4': epochs})
        points = np.array([theta, theta * 1.00001, theta * .99999])
        self.assertTrue(np.isfinite(model(points)).all())
        np.testing.assert_allclose(model(points), [model.scalar(p) for p in points],
                                   rtol=1e-10, atol=1e-7)

    def test_direction_normalisation_and_missing_ids(self):
        source = self.epochs()
        angles = np.array([0., .02, .001, .021])
        source.scan_ra, source.scan_dec = np.cos(angles), np.sin(angles)
        result = bin_gdr4_transits(source)
        transform = result.metadata['transit_binning']['transform']
        np.testing.assert_allclose(result.scan_ra, transform @ source.scan_ra)
        np.testing.assert_allclose(result.scan_dec, transform @ source.scan_dec)
        np.testing.assert_allclose(np.hypot(result.scan_ra, result.scan_dec), 1.)
        np.testing.assert_allclose(result.covariance, np.sum(transform**2 * source.covariance, axis=1))
        for ids in (None, np.array([1, 1, None, 2], dtype=object)):
            source.transit_id = ids
            with self.assertRaisesRegex(ValueError, 'ID|IDs'):
                bin_gdr4_transits(source)

    def test_loaded_data_binned_once_and_generated_scalar_batch_parity(self):
        case = fixture.JointSimulationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.gaia.transit_id = np.arange(len(case.gaia.times)) // 3
        original = deepcopy(case.gaia)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = case.simulation('GDR4_ONLY')
            self.assertFalse(sim.gdr4_transit_binning)
            sim.gdr4_transit_binning = True
            sim.gdr4_transit_acceleration = True  # binning takes precedence
            sim.load_data('target')
            binned = sim._joint_settings['datasets']['Gaia DR4']
            self.assertEqual(len(binned.times), len(np.unique(case.gaia.transit_id)))
            self.assertNotIn('gdr4_transit_grid', sim._joint_settings)
            self.assertIs(sim.joint_astrometry_inputs['gaia'], case.gaia)
            sim.set_engine('reddemcee')
            sim.engine_config['vectorised'] = True
            sim.prepare_joint_model(0)
            with patch('astroemperor.astrometry.transit_binning.bin_gdr4_transits',
                       side_effect=AssertionError('rebinned')):
                for planets in (0, 1, 2):
                    if planets:
                        sim.add_keplerian()
                        sim.apply_conditions()
                        sim.update_model()
                    self.assertIs(sim._joint_settings['datasets']['Gaia DR4'], binned)
                    theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                                      for block in sim.model for p in block[block.C_]])
                    with tempfile.TemporaryDirectory() as directory:
                        runtime = generate(sim, directory)
                        points = np.array([theta, theta * 1.00001])
                        self.assertTrue(np.isfinite(runtime['my_likelihood'](points)).all())
                        np.testing.assert_allclose(runtime['my_likelihood'](points),
                                                   [runtime['my_likelihood'](p) for p in points],
                                                   rtol=1e-10, atol=1e-6)
                        term = runtime['joint_astrometry'].terms['Gaia DR4']
                        np.testing.assert_allclose(term.jitter_kernel,
                                                   binned.metadata['transit_binning']['jitter_variance_factors'])
        for name in ('times', 'observed', 'covariance', 'transit_id'):
            np.testing.assert_array_equal(getattr(case.gaia, name), getattr(original, name))


if __name__ == '__main__':
    unittest.main()
