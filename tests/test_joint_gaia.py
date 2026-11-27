"""Examples and checks for Gaia DR4 epoch likelihood inputs."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from astropy.table import MaskedColumn, Table
import numpy as np
import pandas as pd

from astroemperor.astrometry.joint_astrometry import FrameCalibration, predict_al
from astroemperor.astrometry.joint_gaia import load_gaia_dr4, reproduce_gaia_source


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
