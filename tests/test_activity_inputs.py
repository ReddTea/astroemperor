"""Opt-in ingestion and local stellar metadata, without archives or samplers."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astroemperor.controller.activity_inputs import (canonical_index, read_activity_rv,
                                          stellar_information)
from astroemperor.qol_utils import DataWrapper


class ActivityInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.directory = self.base / 'datafiles' / 'target' / 'RV'
        self.directory.mkdir(parents=True)

    def write(self, content, name='a.vels'):
        path = self.directory / name
        path.write_text(content)
        return path

    def test_named_indices_errors_and_metadata_are_separate(self):
        path = self.write('# BJD RV eRV CRX e_CRX Contrast BIS_err Instrument e_missing\n'
                          '1 3 1 10 .1 7 .2 8 .8\n'
                          '2 4 1 12 .1 8 .2 8 .8\n'
                          '3 5 1 14 .1 9 .2 8 .8\n'
                          '4 6 1 16 .1 10 .2 8 .8\n')
        diagnostic, regressors = read_activity_rv(path, 1)
        self.assertEqual([x['canonical_name'] for x in diagnostic['indices']], ['CRX', 'CON'])
        self.assertEqual([x['original_label'] for x in regressors], ['CRX', 'Contrast'])
        np.testing.assert_allclose(diagnostic['indices'][0]['errors'], .1)
        self.assertTrue(diagnostic['indices'][0]['error_available'].all())
        self.assertFalse(diagnostic['indices'][1]['error_available'].any())
        self.assertIn('BIS_err', diagnostic['raw_columns'])
        self.assertIn('e_missing', diagnostic['raw_columns'])
        with self.assertRaisesRegex(ValueError, 'cannot be activity regressors'):
            read_activity_rv(path, 1, {'columns': {'indices': [{'column': 'e_missing'}]}})

    def test_headerless_unknowns_are_distinct_and_explicit_mapping_is_zero_based(self):
        path = self.write('1 2 .5 5 .1 9\n2 3 .5 6 .2 8\n'
                          '3 4 .5 7 .3 7\n4 5 .5 8 .4 6\n')
        diagnostic, _ = read_activity_rv(path, 2)
        self.assertEqual([x['canonical_name'] for x in diagnostic['indices']], ['unknown'] * 3)
        self.assertEqual(len(set(x['id'] for x in diagnostic['indices'])), 3)
        diagnostic, regressors = read_activity_rv(path, 2, {'columns': {
            'indices': [{'column': 3, 'error': 4, 'name': 'CRX', 'label': 'chromatic'}]}})
        self.assertEqual(len(regressors), 1)
        self.assertEqual(regressors[0]['canonical_name'], 'CRX')
        self.assertEqual(regressors[0]['original_label'], 'chromatic')
        np.testing.assert_allclose(regressors[0]['errors'], [.1, .2, .3, .4])

    def test_missing_constant_and_sparse_indices_stay_diagnostic_only(self):
        path = self.write('BJD,RV,eRV,CRX,dLW,Halpha\n'
                          '1,2,.5,10,3,NaN\n2,3,.5,NaN,3,NaN\n'
                          '3,4,.5,12,3,1\n4,5,.5,13,3,NaN\n'
                          '5,6,.5,14,3,2\n')
        diagnostic, regressors = read_activity_rv(path, 1)
        self.assertFalse(regressors)
        crx, dlw, halpha = diagnostic['indices']
        self.assertIsNone(crx['skipped_reason'])
        self.assertEqual(crx['model_exclusion_reason'], 'missing_measurements_diagnostic_only')
        self.assertTrue(np.isnan(crx['values'][1]))
        self.assertFalse(crx['available'][1])
        self.assertEqual(dlw['skipped_reason'], 'constant_series')
        self.assertEqual(halpha['skipped_reason'], 'insufficient_points')

    def test_enabled_model_keeps_original_indices_and_raw_data(self):
        self.write('# BJD RV eRV CRX e_CRX\n1 5 1 1 .1\n2 9 -1 3 .2\n'
                   '3 7 1 5 .3\n4 8 1 6 .4\n5 9 1 7 .5\n')
        wrapper = DataWrapper('target', read_loc=str(self.base) + '/',
                              include=['RV'], activity_config={})
        frame = wrapper['RV']['data'][0]
        self.assertEqual(list(frame.index), [0, 2, 3, 4])
        self.assertEqual(list(frame.columns), ['BJD', 'RV', 'eRV', 'Flag', 'Staract 1 0'])
        diagnostic = wrapper['RV']['diagnostics'][0]
        self.assertEqual(diagnostic['input_centering'], 7.25)
        np.testing.assert_allclose(diagnostic['rv'], [5, 9, 7, 8, 9])
        self.assertEqual(diagnostic['exclusions']['invalid_rv_rows'], 1)

    def test_rve_header_resolves_reordered_columns(self):
        path = self.write('# RVe CRX BJD RV\n1 2 3 4\n1 3 4 5\n'
                          '1 4 5 6\n1 5 6 7\n')
        diagnostic, _ = read_activity_rv(path, 1)
        np.testing.assert_allclose(diagnostic['time'], [3, 4, 5, 6])
        np.testing.assert_allclose(diagnostic['rv_error'], 1)

    def test_string_metadata_and_declared_custom_metadata_are_preserved(self):
        path = self.write('BJD RV eRV CRX Instrument pipeline\n'
                          '1 2 1 3 HARPS v1\n2 3 1 4 HARPS v1\n'
                          '3 4 1 5 HARPS v2\n4 5 1 6 HARPS v2\n')
        diagnostic, regressors = read_activity_rv(path, 1, {
            'columns': {'metadata': ['pipeline']}})
        self.assertEqual(len(regressors), 1)
        self.assertEqual(diagnostic['raw_columns']['Instrument'].tolist(), ['HARPS'] * 4)
        self.assertEqual(diagnostic['raw_columns']['pipeline'].tolist(), ['v1', 'v1', 'v2', 'v2'])

    def test_canonical_names(self):
        names = ['CRX', 'dLW', 'Halpha', 'NaD1', 'FWHM', 'BIS', 'CON', 'RHKp', 'S-index', 'unknown']
        self.assertEqual([canonical_index(name) for name in names], names)


class StellarInformationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'stellar_info.json'

    def test_fieldwise_user_precedence_clears_stale_uncertainty(self):
        stellar_information(self.path, local_metadata={
            'stellar_mass': {'value': .8, 'uncertainty': .02, 'source': 'loaded catalogue'},
            'spectral_type': {'value': 'K1V', 'source': 'local catalogue'},
            'rotation_period': {'value': 30, 'uncertainty': 2}})
        result = stellar_information(self.path, explicit={'starmass': .9})
        mass = result['fields']['stellar_mass']
        self.assertEqual(mass['value'], .9)
        self.assertIsNone(mass['uncertainty'])
        self.assertIsNone(mass['uncertainty_source'])
        self.assertTrue(mass['explicit'])
        self.assertEqual(mass['source'], 'user')
        self.assertEqual(result['fields']['spectral_type']['value'], 'K1V')
        self.assertEqual(result['fields']['rotation_period']['uncertainty'], 2)

    def test_missing_information_remains_unavailable_and_offsets_survive(self):
        result = stellar_information(self.path, local_metadata={'ra': 12, 'dec': -3, 'parallax': 9},
                                     explicit={'instrument_offsets': {'1': {'value': 3, 'unit': 'm/s'}}})
        self.assertIsNone(result['fields']['stellar_mass']['value'])
        self.assertIsNone(result['fields']['rotation_period']['value'])
        self.assertEqual(result['fields']['coordinates']['value'], {'ra': 12, 'dec': -3})
        self.assertEqual(stellar_information(self.path)['instrument_offsets']['1']['value'], 3)
        self.assertEqual(json.loads(self.path.read_text())['schema_version'], 1)

    def test_explicit_uncertainty_source_and_nan_missing_values(self):
        result = stellar_information(self.path, explicit={
            'starmass': 1.1, 'starmass_err': .04,
            'rotation_period': {'value': 28, 'uncertainty': 2,
                                'source': 'photometry', 'uncertainty_source': 'period fit'},
            'magnetic_cycle_period': np.nan})
        self.assertEqual(result['fields']['stellar_mass']['uncertainty'], .04)
        self.assertEqual(result['fields']['rotation_period']['uncertainty_source'], 'period fit')
        self.assertIsNone(result['fields']['magnetic_cycle_period']['value'])
        self.assertNotIn('NaN', self.path.read_text())

    def test_incompatible_units_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'must use day'):
            stellar_information(self.path, explicit={'rotation_period': {'value': 2, 'unit': 'year'}})

    def test_supporting_fields_and_citations_survive_reload(self):
        entries = {
            'Prot': {'value': 30., 'unit': 'day', 'citation': 'rotation paper', 'bibcode': 'rotation-ref'},
            'Pmag': {'value': 3000., 'unit': 'day', 'source': 'local cycle catalogue'},
            'Stellar type': {'value': 'G2V', 'citation': 'spectral paper'},
            'Luminosity': {'value': 1.2, 'unit': 'Lsun'},
            'B-V': {'value': -.1, 'unit': 'mag'},
            'vsini*': {'value': 3., 'unit': 'km/s'},
            'Radius': {'value': 1.1, 'unit': 'solRad',
                       'uncertainty_lower_bound': 1., 'uncertainty_upper_bound': 1.2,
                       'provenance': {'column': 'radius_flame'}},
            'Teff': {'value': 5800., 'unit': 'K'},
            "R'HK": {'value': 1e-5, 'unit': ''},
            "logR'HK": {'value': -5., 'unit': 'dex'},
        }
        result = stellar_information(self.path, explicit=entries)
        restored = stellar_information(self.path)
        self.assertEqual(restored['fields'], result['fields'])
        self.assertEqual(restored['fields']['rotation_period']['citation'], 'rotation paper')
        self.assertEqual(restored['fields']['magnetic_cycle_period']['value'], 3000.)
        self.assertEqual(restored['fields']['rhk_prime']['value'], 1e-5)
        self.assertEqual(restored['fields']['log_rhk_prime']['value'], -5.)
        self.assertEqual(restored['fields']['stellar_radius']['uncertainty_upper_bound'], 1.2)
        self.assertIsNone(restored['fields']['stellar_radius']['uncertainty'])

    def test_override_clears_measurement_citation_and_archived_uncertainty(self):
        stellar_information(self.path, local_metadata={'rotation_period': {
            'value': 20., 'uncertainty': 1., 'citation': 'older paper', 'bibcode': 'older-reference'}})
        result = stellar_information(self.path, explicit={'rotation_period': 25.})
        field = result['fields']['rotation_period']
        self.assertIsNone(field['uncertainty'])
        self.assertNotIn('citation', field)
        self.assertNotIn('bibcode', field)

    def test_validation_only_does_not_create_file(self):
        result = stellar_information(self.path, explicit={'teff': 5700.}, save=False)
        self.assertFalse(self.path.exists())
        self.assertEqual(result['fields']['teff']['value'], 5700.)

    def test_nonphysical_values_and_uncertainties_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'must be positive'):
            stellar_information(self.path, explicit={'stellar_mass': -1})
        with self.assertRaisesRegex(ValueError, 'must be nonnegative'):
            stellar_information(self.path, explicit={'stellar_mass': {'value': 1, 'uncertainty': -.1}})


if __name__ == '__main__':
    unittest.main()
