"""Examples and checks for Gaia DR4 epoch likelihood inputs."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.table import MaskedColumn, Table
import numpy as np
import pandas as pd

from astroemperor.astrometry.joint_astrometry import (
    EpochAstrometry, FrameCalibration, JointAstrometry, _AstrometricTerm, _gaussian, predict_al,
)
from astroemperor.astrometry.joint_gaia import load_gaia_dr4, reproduce_gaia_source
from astroemperor.support.vectorised.joint_astrometry import JointAstrometryModel


SOURCE_ID = 3937211745905473024
LATE_TRANSIT = 51726035219400196
EARLY_TRANSIT = LATE_TRANSIT - 512
TIME_NS = 201509206066116322
DAY_NS = 86400000000000
HIP64426 = Path(__file__).parent / 'datafiles/HIP64426/AM/HIP64426_gdr4.csv'


class GaiaJointInputsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.rows = [
            {'source_id': SOURCE_ID, 'transit_id': LATE_TRANSIT,
             'ra0': 198.0, 'dec0': 17.5, 'obs_time_tcb': [TIME_NS, TIME_NS + 5 * 10**9],
             'obs_time_bary_corr': 293_055_660_032.0, 'scan_pos_angle': [0.0, 90.0],
             'parallax_factor_al': 0.4, 'centroid_pos_al': [14.0, 18.0],
             'centroid_pos_error_al': [0.2, 0.3], 'used_by_agis_al': [True, True],
             'ccd_proc_flags': [4, -32768], 'agis_source_excess_noise': 1.2,
             'colour_factor_al': [2.0, -3.0], 'nu_eff_used_in_astrometry': 1.55},
            {'source_id': SOURCE_ID, 'transit_id': EARLY_TRANSIT,
             'ra0': 198.0, 'dec0': 17.5, 'obs_time_tcb': [TIME_NS - DAY_NS, TIME_NS - DAY_NS + 5 * 10**9],
             'obs_time_bary_corr': -180_000_000_000.0, 'scan_pos_angle': [45.0, 30.0],
             'parallax_factor_al': -0.2, 'centroid_pos_al': [None, -7.0],
             'centroid_pos_error_al': [0.7, 0.4], 'used_by_agis_al': [False, True],
             'ccd_proc_flags': [6, 0], 'agis_source_excess_noise': 1.2,
             'colour_factor_al': [1.0, 4.0], 'nu_eff_used_in_astrometry': 1.55},
        ]
        self.csv = self.directory / 'gaia.csv'
        serialized = [{k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()}
                      for row in self.rows]
        pd.DataFrame(serialized).to_csv(self.csv, index=False)

    def test_native_lpc_time_flags_and_exact_ids(self):
        epochs = load_gaia_dr4(self.csv, expected_source_id=SOURCE_ID, data_release='DR4 prerelease')
        np.testing.assert_array_equal(epochs.observed, [-7.0, 14.0, 18.0])
        np.testing.assert_allclose(epochs.scan_ra, [0.5, 0., 1.], atol=1e-15)
        np.testing.assert_allclose(epochs.scan_dec, [np.sqrt(3)/2, 1., 0.], atol=1e-15)
        np.testing.assert_array_equal(epochs.parallax_factor, [-0.2, 0.4, 0.4])
        raw_times = np.array([TIME_NS - DAY_NS + 5 * 10**9, TIME_NS, TIME_NS + 5 * 10**9],
                             dtype=np.int64)
        bary = np.array([-180_000_000_000, 293_055_660_032, 293_055_660_032], dtype=np.int64)
        np.testing.assert_allclose(epochs.times, 2455197.5 + (raw_times + bary)/DAY_NS,
                                   rtol=0, atol=5e-10)
        np.testing.assert_allclose(epochs.parallax_factor_radial, -bary / (1e9 * 499.004783836156))
        np.testing.assert_array_equal(epochs.transit_id, [EARLY_TRANSIT, LATE_TRANSIT, LATE_TRANSIT])
        accepted = epochs.metadata['accepted_ccds']
        np.testing.assert_array_equal(accepted['obs_time_tcb'].to_numpy(dtype=np.int64), raw_times)
        np.testing.assert_array_equal(accepted['ccd_index'], [1, 0, 1])
        np.testing.assert_array_equal(accepted['ccd_proc_flags'], [0, 4, -32768])
        self.assertEqual(epochs.provenance['native_reference_epoch_jd_tcb'], 2457936.875)
        self.assertEqual(epochs.provenance['source_id'], SOURCE_ID)
        self.assertEqual(epochs.provenance['data_release'], 'DR4 prerelease')
        self.assertIsNone(epochs.reference_al)
        self.assertEqual(epochs.tangent_point, (198., 17.5))
        filtered = load_gaia_dr4(self.csv, options={'reject_ccd_flags': 4})
        np.testing.assert_array_equal(filtered.observed, [-7.0, 18.0])
        high_bit = load_gaia_dr4(self.csv, options={'reject_ccd_flags': 0x8000})
        np.testing.assert_array_equal(high_bit.observed, [-7.0, 14.0])
        with self.assertRaisesRegex(ValueError, 'source_id'):
            load_gaia_dr4(self.csv, expected_source_id=SOURCE_ID + 1)

    def test_excess_noise_is_opt_in_and_fixed_transit_scatter_is_correlated(self):
        epochs = load_gaia_dr4(self.csv)
        np.testing.assert_allclose(epochs.covariance, np.square([0.4, 0.2, 0.3]))
        provided = np.diag(epochs.covariance)
        provided[0, 1] = provided[1, 0] = 0.015
        correlated = load_gaia_dr4(self.csv, covariance=provided, excess_noise='baseline',
                                   transit_jitter=0.5)
        expected = provided + 1.2**2 * np.eye(3)
        expected += 0.5**2 * np.array([[1, 0, 0], [0, 1, 1], [0, 1, 1]])
        np.testing.assert_allclose(correlated.covariance, expected)
        self.assertEqual(correlated.provenance['agis_excess_noise_policy'], 'baseline')
        self.assertIsNone(_AstrometricTerm(correlated).transit_covariance)

    def test_transit_whitening_preserves_dense_covariance_and_diagnostics(self):
        epochs = load_gaia_dr4(self.csv, transit_jitter=.5, colour_model='constrained')
        term = _AstrometricTerm(epochs)
        self.assertIsNotNone(term.transit_covariance)
        np.testing.assert_array_equal(term.transit_covariance.diagonal, np.square([.4, .2, .3]))
        state = (*epochs.tangent_point, 30., -10., 20., 5., 2457936.875)
        jitter, scale = .3, 1.7
        diagnostic = term.evaluate(state, [], 0., jitter, scale, True)
        covariance = scale**2 * epochs.covariance + jitter**2 * np.eye(3)
        residual = epochs.observed - predict_al(epochs, state) - term.calibration_mean
        expected, chi2 = _gaussian(residual, covariance, term.calibration_factor)
        self.assertAlmostEqual(term.evaluate(state, [], 0., jitter, scale, False), expected, places=10)
        self.assertAlmostEqual(diagnostic['chi2'], chi2, places=10)
        np.testing.assert_allclose(diagnostic['covariance'],
                                   covariance + term.calibration_factor @ term.calibration_factor.T)
        np.testing.assert_array_equal(epochs.covariance, load_gaia_dr4(self.csv, transit_jitter=.5).covariance)
        # Portable inputs omit the optional loader metadata, while historical
        # model pickles may lack the prepared helper entirely.
        restored = _AstrometricTerm(replace(epochs, metadata={}))
        self.assertIsNotNone(restored.transit_covariance)
        del term.transit_covariance
        self.assertAlmostEqual(term.evaluate(state, [], 0., jitter, scale, False), expected, places=10)

    def test_changed_transit_covariance_hints_use_dense_fallback(self):
        epochs = load_gaia_dr4(self.csv, transit_jitter=.5)
        covariance = epochs.covariance.copy()
        covariance[0, 1] = covariance[1, 0] = .01
        self.assertIsNone(_AstrometricTerm(replace(epochs, covariance=covariance)).transit_covariance)
        self.assertIsNone(_AstrometricTerm(replace(epochs, transit_id=np.arange(3))).transit_covariance)
        metadata = dict(epochs.metadata, transit_covariance_diagonal=np.ones(3))
        self.assertIsNone(_AstrometricTerm(replace(epochs, metadata=metadata)).transit_covariance)
        transit_id = epochs.transit_id.astype(float)
        transit_id[0] = np.nan
        covariance = epochs.covariance.copy()
        covariance[0, 0] = epochs.metadata['transit_covariance_diagonal'][0]
        self.assertIsNone(_AstrometricTerm(replace(epochs, covariance=covariance,
                                                   transit_id=transit_id)).transit_covariance)

    def test_uneven_unsorted_transits_match_dense_gaussian_with_calibration(self):
        rng = np.random.default_rng(2017)
        transit_id = np.array([9, 2, 9, 5, 2, 5, 9])
        diagonal = rng.uniform(.1, 2., len(transit_id))
        residual = rng.normal(size=(4, len(transit_id)))
        jitters, scales = np.array([0., .2, 2., .01]), np.array([.2, .7, 2., 10.])
        for scatter in (.5, 1e-10):
            covariance = np.diag(diagonal) + scatter**2 * (transit_id[:, None] == transit_id[None, :])
            epochs = EpochAstrometry(
                times=np.arange(len(transit_id)), scan_ra=np.ones(len(transit_id)),
                scan_dec=np.zeros(len(transit_id)), parallax_factor=np.zeros(len(transit_id)),
                tangent_point=(198., 17.5), observed=residual[0], covariance=covariance,
                provenance={'fixed_transit_jitter_mas': scatter}, transit_id=transit_id,
                metadata={'transit_covariance_diagonal': diagonal})
            helper = _AstrometricTerm(epochs).transit_covariance
            self.assertIsNotNone(helper)
            effective = scales[:, None]**2 * diagonal + jitters[:, None]**2
            for rank, width in ((0, 1.), (1, .2), (3, 1e3)):
                calibration = width * rng.normal(size=(len(transit_id), rank))
                whitened, factor, logdet = helper.whiten(residual, effective, calibration, scales)
                for index, (jitter, scale) in enumerate(zip(jitters, scales)):
                    dense = scale**2 * covariance + jitter**2 * np.eye(len(transit_id))
                    expected = _gaussian(residual[index], dense, calibration)
                    actual = _gaussian(residual[index], effective[index], calibration, helper, scale)
                    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
                    # Batched and scalar whitening use the same ordering and
                    # leave the independent calibration factor unscaled.
                    single = helper.whiten(residual[index], effective[index], calibration, scale)
                    for batch_value, single_value in zip((whitened, factor, logdet), single):
                        np.testing.assert_allclose(batch_value[index], single_value, rtol=1e-14, atol=1e-14)

    def test_loaded_transit_likelihood_matches_dense_pipeline_across_chunks(self):
        calibration = FrameCalibration(np.ones((3, 1)), [.1], [[.3**2]],
                                        {'source': 'external', 'release': 'example', 'frame': 'ICRS'})
        epochs = load_gaia_dr4(self.csv, transit_jitter=.5, colour_model='constrained',
                               colour_offset=.2, colour_sigma=.05, calibration=calibration)
        reference = np.array([*epochs.tangent_point, 30., -10., 20., 5., 2457936.875])
        def make_model(dense=False):
            joint = JointAstrometry({'Gaia DR4': epochs}, reference, reference[-1],
                                     slice(7, 12), 12, {'Gaia DR4': (13, 14)}, [slice(0, 7)])
            if dense:
                joint.terms['Gaia DR4'].transit_covariance = None
            runtime = dict(loglike_AM=lambda theta: sum(joint.components(theta).values()),
                           joint_astrometry=joint, mod_fixed_=np.full(15, None, dtype=object))
            return JointAstrometryModel(runtime), joint
        model, joint = make_model()
        dense_model, _ = make_model(dense=True)
        theta = np.array([470., 5., .9, .3, .7, .8, 1.2, .2, -.1, .03, .1, -.1, 5., .2, 1.3])
        points = np.tile(theta, (9, 1))
        points[:4, 13:] = [[0., .2], [.2, .7], [1., 2.], [0., 10.]]
        points[4, 13] = -.1
        points[5, 14] = 0.
        points[6, 14] = np.nan
        points[7, 9] = reference[2] + 1.
        expected = np.array([dense_model(point) for point in points])
        self.assertTrue(np.isfinite(expected[[0, 1, 2, 3, 8]]).all())
        np.testing.assert_array_equal(expected[4:8], -np.inf)
        np.testing.assert_allclose([model(point) for point in points], expected, rtol=1e-11, atol=1e-8)
        helper = joint.terms['Gaia DR4'].transit_covariance
        for chunk_size in (1, 2, 4, 100):
            with self.subTest(chunk_size=chunk_size):
                model.chunk_size = dense_model.chunk_size = chunk_size
                with patch.object(helper, 'whiten', wraps=helper.whiten) as whitening:
                    actual = model(points)
                    self.assertTrue(whitening.called)
                    self.assertTrue(all(call.args[1].ndim == 2 for call in whitening.call_args_list))
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-8)
                np.testing.assert_allclose(actual, dense_model(points), rtol=1e-11, atol=1e-8)
                np.testing.assert_allclose(model.components(points)['Gaia DR4'], expected,
                                           rtol=1e-11, atol=1e-8)
                self.assertEqual(model(points[:0]).shape, (0,))
                self.assertEqual(model.components(points[:0])['Gaia DR4'].shape, (0,))

    def test_multiple_processing_solutions_and_duplicate_ccds_are_rejected(self):
        raw = pd.read_csv(self.csv, dtype=str)
        raw['solution_id'] = ['2888461026632663040', '2888461026632663041']
        raw.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, 'single archive solution_id'):
            load_gaia_dr4(self.csv)
        duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        duplicate['solution_id'] = '2888461026632663040'
        duplicate.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, 'Duplicate Gaia CCD'):
            load_gaia_dr4(self.csv)

    def test_colour_correction_and_independent_gaussian_calibration(self):
        basis = np.array([-4., -2., 3.])
        fixed = load_gaia_dr4(self.csv, colour_offset=0.2)
        np.testing.assert_allclose(fixed.fixed_signal, basis * 0.2)
        frame = FrameCalibration(np.ones((3, 1)), [0.1], [[0.3**2]],
                                 {'source': 'external', 'release': 'example', 'frame': 'ICRS'})
        constrained = load_gaia_dr4(self.csv, colour_model='constrained', colour_offset=0.2,
                                    colour_sigma=0.05, calibration=frame)
        mean, factor = constrained.calibration_terms()
        np.testing.assert_allclose(mean, 0.1 + basis * 0.2)
        np.testing.assert_allclose(factor @ factor.T, 0.3**2 + 0.05**2 * np.outer(basis, basis))
        np.testing.assert_array_equal(constrained.covariance, fixed.covariance)
        self.assertEqual(constrained.calibration.provenance['source'], 'external')
        self.assertEqual(constrained.provenance['colour']['adopted_wavenumber_per_micron'], 1.55)

    def test_space_motion_matches_esa_local_plane_perspective_model(self):
        epochs = load_gaia_dr4(self.csv)
        ccd = epochs.metadata['accepted_ccds']
        reference_jd = 2457936.875
        parallax, pmra, pmdec, velocity = 550., -5000., 9000., -110.
        state = (*epochs.tangent_point, parallax, pmra, pmdec, velocity, reference_jd)
        bary_correction = ccd['obs_time_bary_corr'].to_numpy(dtype=np.longdouble)
        native_days = (ccd['obs_time_tcb'].to_numpy(dtype=np.longdouble) + bary_correction) / DAY_NS
        native_years = np.asarray((2455197.5 - reference_jd + native_days) / 365.25, dtype=float)
        theta = np.deg2rad(ccd['scan_pos_angle'].to_numpy(dtype=float))
        pm_al = np.sin(theta) * pmra + np.cos(theta) * pmdec
        f_al = ccd['parallax_factor_al'].to_numpy(dtype=float)
        f_radial = np.asarray(-bary_correction / 1e9 / 499.004783836156, dtype=float)
        mu_radial = velocity * parallax * (365.25 * 86400) / 149597870.7
        radians_per_mas = np.pi / (180 * 3600000)
        for lookback in (0., 26.):
            with self.subTest(years_before_dr4=lookback):
                geometry = replace(epochs, times=epochs.times - lookback * 365.25)
                years = native_years - lookback
                # The source starts at the tangent point. ESA's LPC equation
                # projects the transverse motion and parallax with a common
                # distance denominator (GAIA-C3-TN-LU-LL-061, Appendix E).
                denominator = 1 + (years * mu_radial + f_radial * parallax) * radians_per_mas
                expected = (years * pm_al + f_al * parallax) / denominator
                actual = predict_al(geometry, state)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
                if lookback:
                    no_observer = replace(geometry, parallax_factor_radial=None)
                    self.assertGreater(np.max(np.abs(actual - predict_al(no_observer, state))), 0.1)

    def test_votable_preserves_masks_in_archive_array_fields(self):
        table = Table()
        for key in self.rows[0]:
            if key != 'centroid_pos_al':
                table[key] = np.asarray([row[key] for row in self.rows])
        table['centroid_pos_al'] = MaskedColumn([[14., 18.], [0., -7.]],
                                               mask=[[False, False], [True, False]])
        path = self.directory / 'gaia.xml'
        table.write(path, format='votable', tabledata_format='binary2')
        votable = load_gaia_dr4(path)
        csv = load_gaia_dr4(self.csv)
        np.testing.assert_array_equal(votable.observed, csv.observed)
        np.testing.assert_array_equal(votable.times, csv.times)
        np.testing.assert_array_equal(votable.transit_id, csv.transit_id)
        self.assertEqual(votable.provenance['input_format'], 'votable')
        self.assertEqual(votable.metadata['ccd_data']['centroid_pos_al_masked'].sum(), 1)

    @unittest.skipUnless(importlib.util.find_spec('gaiasupdate') and HIP64426.is_file(),
                         'ESA gaiasupdate and the HIP64426 Gaia pre-release data are required')
    def test_local_epochs_match_esa_source_update_design(self):
        epochs = load_gaia_dr4(HIP64426, expected_source_id=SOURCE_ID,
                               colour_model='constrained', excess_noise='baseline')
        elapsed = (epochs.times - epochs.provenance['native_reference_epoch_jd_tcb']) / 365.25
        design = np.column_stack((epochs.scan_ra, epochs.scan_dec, epochs.parallax_factor,
                                  epochs.scan_ra * elapsed, epochs.scan_dec * elapsed))
        for model, n in (('5p_single_source', 5), ('6p_constrained_colour', 6)):
            with self.subTest(model=model):
                esa = reproduce_gaia_source(HIP64426, source_id=SOURCE_ID, model=model)
                self.assertEqual(esa['n_data_total'], 558)
                self.assertEqual(esa['n_parameters'], n)
                np.testing.assert_allclose(epochs.covariance, esa['total_variance'], rtol=1e-6)
                weight = esa['weights'] / epochs.covariance
                matrix = design
                if n == 6:
                    matrix = np.column_stack((design, epochs.calibration.design))
                normal = matrix.T @ (weight[:, None] * matrix)
                if n == 6:
                    normal[-1, -1] += 1 / 0.085**2
                expected = np.linalg.solve(normal, matrix.T @ (weight * epochs.observed))
                published_convention = esa['parameters'].copy()
                if n == 6:
                    published_convention[-1] *= 1000  # inverse nanometres to inverse microns
                np.testing.assert_allclose(expected, published_convention, rtol=3e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
