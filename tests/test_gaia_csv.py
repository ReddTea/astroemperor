"""Raw Gaia epoch input preserves CCD provenance and uses the absolute AL model."""

import json
from pathlib import Path
import tempfile
import unittest

import kepler
import numpy as np
import pandas as pd

from astroemperor.block_repo import AstrometryJitterBlock, AstrometryOffsetBlock
from astroemperor.emp_model import ReddModel
from astroemperor.astrometry.gaia_iad import read_gaia_epoch_csv, export_gaia_iad
from astroemperor.qol_utils import DataWrapper


SOURCE_ID = 3937211745905473024
TRANSIT_ID = 9007199254740993
TIME_NS = 201509206066116322


def transit_row(transit_id=TRANSIT_ID, **changes):
    row = {
        'solution_id': 2888461026632663040, 'source_id': SOURCE_ID,
        'transit_id': transit_id, 'ra0': 70.0, 'dec0': -30.0,
        'agis_source_excess_noise': 0.7,
        'obs_time_tcb': [TIME_NS + i * 1_000_000_000 for i in range(4)],
        'obs_time_bary_corr': 293_055_660_000.0,
        'scan_pos_angle': [0.0, 90.0, 180.0, None],
        'parallax_factor_al': 0.25,
        'centroid_pos_al': [1.0, 2.0, 3.0, None],
        'centroid_pos_error_al': [0.2, 0.3, 0.4, None],
        'used_by_agis_al': [True, False, True, False],
        'ccd_proc_flags': [0, 8192, 4, 6],
        'transit_proc_flags': 1, 'transit_acq_flags': 8640,
        'multipeak': False, 'blended': False,
        'centroid_pos_ac': [], 'gates': [12, 4, 4, 0],
    }
    row.update(changes)
    return row


def source_rows():
    return [transit_row(), transit_row(
        TRANSIT_ID + 2,
        obs_time_tcb=[TIME_NS + 86_400_000_000_000 + i * 1_000_000_000
                      for i in range(4)],
        centroid_pos_al=[-1.0, -2.0, -3.0, None],
        centroid_pos_error_al=[0.4, 0.5, 0.6, None],
        used_by_agis_al=[True, True, True, False],
        ccd_proc_flags=[0, 0, 0, 6], transit_proc_flags=2,
        agis_source_excess_noise=1.2,
    )]


def fit_reference(source_id=SOURCE_ID):
    return {
        'ref_epoch': 2457389.0, 'ra': 70.0, 'dec': -30.0,
        'parallax': 20.0, 'pmra': 0.0, 'pmdec': 0.0,
        'radial_velocity': 0.0, 'ID': source_id,
        'gdr4_source_id': str(source_id),
    }


class RawGaiaCSVTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.am_path = self.base / 'datafiles' / 'target' / 'AM'
        self.am_path.mkdir(parents=True)
        self.path = self.am_path / 'gaia4_gdr4.csv'

    def write_csv(self, rows=None):
        rows = source_rows() if rows is None else rows
        encoded = [{key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()} for row in rows]
        pd.DataFrame(encoded).to_csv(self.path, index=False)
        return self.path

    def load_wrapper(self, options=None, reference=None, selection=None):
        return DataWrapper(
            'target', read_loc=str(self.base) + '/', include=['AM'],
            astrometry_data=selection, astrometry_reference='GDR3',
            astrometry_solutions={'GDR3': fit_reference() if reference is None else reference},
            astrometry_iad_options={'GDR4': options or {}},
        )

    def test_physical_conversion_preserves_positions_ids_masks_and_raw_cells(self):
        self.write_csv()
        original = self.path.read_bytes()
        result = read_gaia_epoch_csv(self.path)
        data = result['data']
        self.assertEqual(result['observation_kind'], 'along_scan_position')
        self.assertEqual(result['tangent_reference'], {'ra': 70.0, 'dec': -30.0})
        self.assertEqual(result['source_id'], SOURCE_ID)
        self.assertEqual(result['display_binning'], 'transit')
        self.assertEqual(result['time_scale'], 'tcb')
        self.assertEqual(len(data), 5)  # AGIS rejected CCDs and nulls excluded.
        np.testing.assert_array_equal(data['RES'], [1.0, 3.0, -1.0, -2.0, -3.0])
        np.testing.assert_allclose(data['CPSI'], [0., 0., 0., 1., 0.], atol=1e-14)
        np.testing.assert_allclose(data['SPSI'], [1., -1., 1., 0., -1.], atol=1e-14)
        self.assertEqual(int(data['IORB'].iloc[0]), TRANSIT_ID)
        self.assertEqual(int(data['IORB'].iloc[-1]), TRANSIT_ID + 2)
        self.assertEqual(int(data['source_id'].iloc[0]), SOURCE_ID)
        expected_jd = float(np.longdouble('2455197.5') +
                            (np.longdouble(TIME_NS) + 293_055_660_000) /
                            np.longdouble('86400000000000'))
        self.assertAlmostEqual(float(data['BJD'].iloc[0]), expected_jd, delta=5e-10)
        np.testing.assert_allclose(
            data['BJD'] - data['EPOCH'] * 365.25,
            result['epoch_origin'], atol=1e-8, rtol=0)
        all_ccds = result['ccd_data']
        self.assertEqual(len(all_ccds), 8)
        self.assertEqual(int(all_ccds['accepted'].sum()), 5)
        self.assertEqual(int(all_ccds['centroid_pos_al_masked'].sum()), 2)
        self.assertEqual(int(all_ccds['obs_time_tcb'].iloc[0]), TIME_NS)
        self.assertEqual(result['raw']['source_id'].iloc[0], str(SOURCE_ID))
        self.assertIn('null', result['raw']['centroid_pos_al'].iloc[0])
        self.assertEqual(self.path.read_bytes(), original)

    def test_quality_options_select_ccds_without_discarding_provenance(self):
        self.write_csv()
        unfiltered = read_gaia_epoch_csv(self.path, {'used_by_agis_only': False})
        self.assertEqual(len(unfiltered['data']), 6)
        flagged = read_gaia_epoch_csv(self.path, {'reject_ccd_flags': 4})
        self.assertEqual(len(flagged['data']), 4)
        self.assertEqual(len(flagged['ccd_data']), 8)
        transit_flagged = read_gaia_epoch_csv(self.path, {'reject_transit_flags': 1})
        self.assertEqual(len(transit_flagged['data']), 3)
        self.assertEqual(set(transit_flagged['data']['IORB']), {TRANSIT_ID + 2})
        rows = source_rows()
        rows[0]['multipeak'] = True
        rows[1]['blended'] = True
        self.write_csv(rows)
        self.assertEqual(len(read_gaia_epoch_csv(self.path)['data']), 5)
        self.assertEqual(len(read_gaia_epoch_csv(
            self.path, {'reject_multipeak': True})['data']), 3)
        self.assertEqual(len(read_gaia_epoch_csv(
            self.path, {'reject_blended': True})['data']), 2)

    def test_signed_transit_flags_use_the_archive_bit_pattern(self):
        rows = source_rows()
        rows[0]['transit_proc_flags'] = -24016  # int16 bit pattern 0xa230
        self.write_csv(rows)
        low_bit = read_gaia_epoch_csv(self.path, {'reject_transit_flags': 1})
        self.assertEqual(len(low_bit['data']), 5)
        self.assertEqual(low_bit['ccd_data']['transit_proc_flags'].iloc[0], -24016)
        high_bit = read_gaia_epoch_csv(self.path, {'reject_transit_flags': 0x8000})
        self.assertEqual(len(high_bit['data']), 3)
        self.assertEqual(set(high_bit['data']['IORB']), {TRANSIT_ID + 2})
        rows[0]['transit_proc_flags'] = 0xa230
        self.write_csv(rows)
        unsigned = read_gaia_epoch_csv(self.path, {'reject_transit_flags': 0x8000})
        pd.testing.assert_frame_equal(high_bit['data'], unsigned['data'])

    def test_excess_noise_is_opt_in_and_does_not_replace_formal_errors(self):
        self.write_csv()
        ordinary = read_gaia_epoch_csv(self.path)['data']
        enabled = read_gaia_epoch_csv(self.path, {'excess_noise': True})['data']
        np.testing.assert_array_equal(ordinary['EXCESS_NOISE'], np.zeros(5))
        np.testing.assert_array_equal(enabled['SRES'], ordinary['SRES'])
        np.testing.assert_allclose(enabled['EXCESS_NOISE'], [.7, .7, 1.2, 1.2, 1.2])

    def test_multiple_sources_require_selection_and_keep_selected_tangent_point(self):
        rows = source_rows()
        rows[1].update(source_id=SOURCE_ID + 128, ra0=71.0)
        self.write_csv(rows)
        with self.assertRaisesRegex(ValueError, 'source'):
            read_gaia_epoch_csv(self.path)
        selected = read_gaia_epoch_csv(self.path, {'source_id': SOURCE_ID + 128})
        self.assertEqual(selected['source_id'], SOURCE_ID + 128)
        self.assertEqual(selected['tangent_reference']['ra'], 71.0)
        self.assertEqual(len(selected['data']), 3)

    def test_malformed_array_lengths_and_inconsistent_tangent_are_rejected(self):
        for changes in ({'scan_pos_angle': [0., 90.]}, {'ra0': 71.0}):
            with self.subTest(changes=changes):
                rows = source_rows()
                rows[1].update(changes)
                self.write_csv(rows)
                with self.assertRaises(ValueError):
                    read_gaia_epoch_csv(self.path)

    def test_no_usable_ccds_and_invalid_user_metadata_are_rejected(self):
        self.write_csv([transit_row(used_by_agis_al=[False] * 4)])
        with self.assertRaises(ValueError):
            read_gaia_epoch_csv(self.path)
        self.write_csv()
        for options in ({'observation_kind': 'residual'}, {'ra0': 71., 'dec0': -30.},
                        {'time_scale': 'utc'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                read_gaia_epoch_csv(self.path, options)

    def test_raw_auto_detection_requires_no_gdr4_reduction_solution(self):
        self.write_csv()
        am = self.load_wrapper()['AM']
        self.assertEqual(set(am['iad_sources']), {'GDR4'})
        self.assertFalse(am['AM_cata'])
        source = am['iad_sources']['GDR4']
        self.assertEqual(source['observation_kind'], 'along_scan_position')
        self.assertIsNone(source['reduction_reference'])
        self.assertEqual(source['tangent_reference'], {'ra': 70., 'dec': -30.})
        self.assertEqual(len(source['data']), 5)
        self.assertEqual(len(source['raw']), 2)
        self.assertEqual(len(source['ccd_data']), 8)
        self.assertEqual(source['display_binning'], 'transit')

    def test_raw_is_preferred_over_legacy_export_without_double_counting(self):
        self.write_csv()
        (self.am_path / 'target_gdr4.abs').write_text('invalid legacy file\n')
        self.assertEqual(len(self.load_wrapper()['AM']['iad_sources']['GDR4']['data']), 5)

    def test_hipp_and_raw_gaia_are_selected_together_without_reading_gost(self):
        self.write_csv()
        hip_reference = dict(fit_reference(), ref_epoch=2448348.75)
        years = np.linspace(-0.8, 0.8, 9)
        angles = np.linspace(0.1, 2.8, 9)
        pd.DataFrame({
            'BJD': 2448348.75 + 365.25 * years, 'EPOCH': years,
            'PARF': np.cos(2 * angles), 'CPSI': np.cos(angles), 'SPSI': np.sin(angles),
            'RES': np.full(9, .1), 'SRES': np.full(9, .4),
        }).to_csv(self.am_path / 'target_hip2.abs', sep=' ', index=False)
        (self.am_path / 'target_gost.csv').write_text('invalid unused GOST\n')
        am = DataWrapper(
            'target', read_loc=str(self.base) + '/', include=['AM'],
            astrometry_iad_options={'HIPP2': {'input_state': 'original', 'time_scale': 'tcb',
                                             'source': 'original synthetic Hip2 scans'}},
            astrometry_reference='GDR3', astrometry_solutions={
                'HIPP2': hip_reference, 'GDR3': fit_reference()},
        )['AM']
        self.assertEqual(set(am['iad_sources']), {'HIPP2', 'GDR4'})
        self.assertEqual(len(am['iad_sources']['HIPP2']['data']), 9)
        self.assertEqual(len(am['iad_sources']['GDR4']['data']), 5)
        self.assertEqual(am['iad_sources']['HIPP2']['observation_kind'], 'residual')
        self.assertEqual(am['iad_sources']['GDR4']['observation_kind'], 'along_scan_position')
        self.assertFalse(am['AM_cata'])
        self.assertFalse(am['AM_gost'])

    def test_explicit_abs_input_selection_overrides_csv_precedence(self):
        self.write_csv()
        prepared = read_gaia_epoch_csv(self.path)
        prepared['data'].loc[0, 'RES'] = 123.0
        export_gaia_iad(prepared, self.am_path / 'target_gdr4.abs')
        source = self.load_wrapper({'input_format': 'abs'})['AM']['iad_sources']['GDR4']
        self.assertEqual(float(source['data']['RES'].iloc[0]), 123.0)
        self.assertEqual(source['observation_kind'], 'along_scan_position')

    def test_reference_source_mismatch_is_rejected_before_modelling(self):
        self.write_csv()
        with self.assertRaisesRegex(ValueError, 'source|Source|ID'):
            self.load_wrapper(reference=fit_reference(SOURCE_ID + 128))

    def test_hg123_ids_stay_exact_when_a_hipparcos_id_is_missing(self):
        # A missing value would normally make pandas infer float64 for ID,
        # rounding SOURCE_ID+1 onto a different Gaia source before comparison.
        selected_id = SOURCE_ID + 1
        rows = source_rows()
        for row in rows:
            row['source_id'] = selected_id
        self.write_csv(rows)
        hip_reference = dict(fit_reference(), ref_epoch=2448348.75, catalog='HIPP2')
        hip_reference.pop('ID')
        gaia_reference = dict(fit_reference(selected_id), ID=str(selected_id), catalog='GDR3')
        catalogue = pd.DataFrame([hip_reference, gaia_reference])
        catalogue_path = self.am_path / 'target_hipgaia.hg123'
        catalogue.to_csv(catalogue_path, sep=' ', index=False, na_rep='nan')
        wrapper = DataWrapper(
            'target', read_loc=str(self.base) + '/', include=['AM'],
            astrometry_reference='GDR3',
        )
        self.assertEqual(int(wrapper['AM']['fit_reference']['ID']), selected_id)
        self.assertEqual(wrapper['AM']['iad_sources']['GDR4']['source_id'], selected_id)
        catalogue.loc[catalogue['catalog'] == 'GDR3', 'gdr4_source_id'] = str(selected_id + 1)
        catalogue.to_csv(catalogue_path, sep=' ', index=False, na_rep='nan')
        with self.assertRaisesRegex(ValueError, 'source|Source|ID'):
            DataWrapper('target', read_loc=str(self.base) + '/', include=['AM'],
                        astrometry_reference='GDR3')

    def test_equal_dr3_id_does_not_establish_dr4_identity(self):
        self.write_csv()
        reference = fit_reference()
        reference.pop('gdr4_source_id')
        am = self.load_wrapper(reference=reference)['AM']
        self.assertEqual(am['gaia_reference_identity'], 'unresolved')

    def test_reactivation_clears_preparation_when_gdr4_is_disabled(self):
        self.write_csv()
        wrapper = self.load_wrapper()
        self.assertIsNotNone(wrapper['AM']['gdr4_preparation'])
        wrapper.astrometry_data = DataWrapper._am_selection({})
        wrapper.activate()
        self.assertIsNone(wrapper['AM']['gdr4_preparation'])
        self.assertEqual(wrapper['AM']['iad_sources'], {})

    def test_compatibility_export_round_trips_absolute_kind_and_integer_ids(self):
        self.write_csv()
        result = read_gaia_epoch_csv(self.path, {'excess_noise': True})
        destination = self.am_path / 'target_gdr4.abs'
        self.load_wrapper({'excess_noise': True}).export_gdr4_iad(destination)
        self.assertTrue(Path(str(destination) + '.meta.json').is_file())
        self.path.unlink()
        source = self.load_wrapper()['AM']['iad_sources']['GDR4']
        self.assertEqual(source['observation_kind'], 'along_scan_position')
        self.assertEqual(source['tangent_reference'], result['tangent_reference'])
        np.testing.assert_allclose(source['data']['RES'], result['data']['RES'])
        np.testing.assert_allclose(source['data']['EXCESS_NOISE'], result['data']['EXCESS_NOISE'])
        self.assertEqual(int(source['data']['IORB'].iloc[0]), TRANSIT_ID)

    def test_generated_likelihood_uses_each_ccd_and_adds_noise_terms_once(self):
        self.write_csv()
        am = self.load_wrapper({'excess_noise': True})['AM']
        blocks = [AstrometryOffsetBlock(5), AstrometryJitterBlock(sources=('GDR4',))]
        start = 0
        for block in blocks:
            block.slice = slice(start, start + len(block))
            start += len(block)
        model = ReddModel(blocks, data_AM=am)
        model.nins__ = 0
        model.cornums = np.zeros(0, dtype=int)
        model.switch_AM = True
        location = self.base / 'generated'
        (location / 'temp').mkdir(parents=True)
        script = Path(model.write_model(loc=str(location)))
        namespace = {'np': np, 'pd': pd, 'kepler': kepler,
                     'A_': np.zeros(0, dtype=int), 'mod_fixed_': model.mod_fixed}
        exec(compile(script.read_text(), str(script), 'exec'), namespace)
        theta = np.array([0., 0., 0., 0., 0., .1])
        report = namespace['loglike_AM_components'](theta, return_diagnostics=True)['GDR4']
        data = am['iad_sources']['GDR4']['data']
        residuals = data['RES'].to_numpy() - 20. * data['PARF'].to_numpy()
        variance = data['SRES'].to_numpy() ** 2 + data['EXCESS_NOISE'].to_numpy() ** 2 + .1 ** 2
        self.assertEqual(report['ndata'], 5)
        np.testing.assert_allclose(report['residuals'], residuals, atol=2e-7)
        np.testing.assert_allclose(report['variance'], variance, atol=1e-14)
        expected = -.5 * np.sum(residuals ** 2 / variance + np.log(2 * np.pi * variance))
        self.assertAlmostEqual(float(report['loglike']), float(expected), delta=1e-5)
        self.assertEqual(int(namespace['IAD_SOURCES']['GDR4']['data']['IORB'].iloc[0]), TRANSIT_ID)

    def test_supplied_raw_fixture_is_gaia4_and_keeps_ccd_measurements(self):
        path = Path(__file__).parent / 'datafiles' / 'gaia4_gdr4.csv'
        if not path.exists():
            self.skipTest('Optional supplied raw CSV is unavailable')
        result = read_gaia_epoch_csv(path)
        self.assertEqual(result['source_id'], 1457486023639239296)
        self.assertGreater(len(result['data']), len(result['raw']))
        self.assertEqual(result['observation_kind'], 'along_scan_position')
        self.assertEqual(result['display_binning'], 'transit')


class GaiaDisplayBinningTests(unittest.TestCase):
    def source_and_report(self):
        source = {'display_binning': 'transit', 'data': pd.DataFrame({
            'BJD': [1., 2., 3., 4.],
            'IORB': [TRANSIT_ID, TRANSIT_ID + 1, TRANSIT_ID, TRANSIT_ID + 1],
            'CPSI': [1., 0., 0., 1.], 'SPSI': [0., 1., 1., 0.],
            'SRES': [.1, .2, .3, .4],
        })}
        report = {'residuals': np.array([1., 2., 3., 6.]),
                  'variance': np.array([.04, .09, .16, .36])}
        return source, report, np.zeros((2, 4))

    def test_transit_means_use_likelihood_weights_and_preserve_integer_groups(self):
        from astroemperor.canvas import _iad_plot_data

        source, report, orbital = self.source_and_report()
        frame_before = source['data'].copy(deep=True)
        residual_before = report['residuals'].copy()
        variance_before = report['variance'].copy()
        result = _iad_plot_data(source, report, orbital, binning='transit')
        self.assertEqual(len(result['times']), 2)
        np.testing.assert_array_equal(result['counts'], [2, 2])
        np.testing.assert_allclose(result['times'], [1.4, 2.4])
        np.testing.assert_allclose(result['residuals'], [1.4, 2.8])
        np.testing.assert_allclose(result['sigma'] ** 2, [.032, .072])
        np.testing.assert_allclose(result['raw_sigma'] ** 2, [.01, .032])
        # Each scan measures a different direction: aggregate projected points
        # rather than treating them as two independent sky coordinates.
        np.testing.assert_allclose(result['observations'], [[.8, .6], [1.2, 1.6]])
        self.assertEqual(result['sky_total_segments'].shape, (2, 2, 2, 2))
        pd.testing.assert_frame_equal(source['data'], frame_before)
        np.testing.assert_array_equal(report['residuals'], residual_before)
        np.testing.assert_array_equal(report['variance'], variance_before)
        np.testing.assert_array_equal(orbital, np.zeros((2, 4)))

    def test_ccd_override_displays_every_likelihood_measurement(self):
        from astroemperor.canvas import _iad_plot_data

        source, report, orbital = self.source_and_report()
        for binning in ('ccd', None):
            with self.subTest(binning=binning):
                result = _iad_plot_data(source, report, orbital, binning=binning)
                self.assertEqual(len(result['times']), 4)
                np.testing.assert_array_equal(result['counts'], np.ones(4))
                np.testing.assert_array_equal(result['residuals'], report['residuals'])
                np.testing.assert_allclose(result['sigma'] ** 2, report['variance'])

    def test_transit_plotting_requires_real_transit_identifiers(self):
        from astroemperor.canvas import _iad_plot_data

        source, report, orbital = self.source_and_report()
        source['data'].drop(columns='IORB', inplace=True)
        with self.assertRaisesRegex(ValueError, 'IORB|transit'):
            _iad_plot_data(source, report, orbital, binning='transit')


if __name__ == '__main__':
    unittest.main()
