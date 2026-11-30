"""Offline, bounded local catalogue metadata; no archive or sampler required."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astroemperor.controller.stellar_catalogues import read_local_stellar_metadata


class LocalStellarCatalogueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / 'AM'
        self.directory.mkdir()

    def write(self, name, content):
        path = self.directory / name
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return path

    def read(self, target='HIP54597', **changes):
        return read_local_stellar_metadata(self.directory, target, {'enabled': True, **changes})

    def test_disabled_does_not_even_inventory_directory(self):
        with patch.object(Path, 'is_dir', side_effect=AssertionError('disabled filesystem access')):
            result = read_local_stellar_metadata('/does/not/exist')
        self.assertFalse(result['fields'])
        self.assertEqual(result['attempts'][0]['reason'], 'disabled')

    def test_astrometry_only_hg123_supplies_only_coordinates_and_identifiers(self):
        self.write('HIP54597_hipgaia.hg123',
                   'ref_epoch ra ra_error dec dec_error parallax pmra pmdec ID\n'
                   '2448348.75 167.61 .9 -29.41 .8 25.5 -10 -74 5452634262730082176\n'
                   '2457206 167.62 .03 -29.42 .04 25.1 -10 -74 5452634262730082176\n'
                   '2457388.5 167.63 .01 -29.43 .02 25.3 -10 -74 5452634262730082176\n')
        result = self.read()
        self.assertEqual(set(result['fields']), {'coordinates', 'identifiers'})
        coordinate = result['fields']['coordinates']
        self.assertEqual(coordinate['value'], {'ra': 167.63, 'dec': -29.43})
        self.assertEqual(coordinate['provenance']['catalogue'], 'Gaia DR3')
        self.assertEqual(coordinate['provenance']['coordinate_uncertainties']['ra']['unit'], 'mas')
        self.assertEqual(result['fields']['identifiers']['value']['designation'], '5452634262730082176')

    def test_explicit_hg123_physical_values_retain_interval_not_invented_sigma(self):
        path = self.write('HIP54597_hipgaia.hg123',
                          'ref_epoch ra dec mass mass.lower mass.upper mass_reference ID\n'
                          '2448348.75 167.61 -29.41 .73 .68 .79 FLAME_DR3 5452634262730082176\n'
                          '2457388.5 167.63 -29.43 .73 .68 .79 FLAME_DR3 5452634262730082176\n')
        result = self.read(identifiers={'source_id': '5452634262730082176'})
        mass = result['fields']['stellar_mass']
        self.assertEqual(mass['value'], .73)
        self.assertIsNone(mass['uncertainty'])
        self.assertEqual(mass['uncertainty_lower_bound'], .68)
        self.assertEqual(mass['uncertainty_upper_bound'], .79)
        self.assertEqual(mass['unit'], 'solMass')
        self.assertEqual(mass['source'], 'FLAME_DR3')
        self.assertEqual(mass['provenance']['catalogue'], 'Gaia DR3')
        self.assertIn('mass.lower', mass['provenance']['columns'])
        self.assertEqual(mass['citation'], str(path.resolve()))

    def test_hg234_prefers_dr4_without_assuming_release_ids_match(self):
        self.write('HIP54597_catalogue.hg234',
                   'catalog source_catalog ref_epoch ra dec source_id ID\n'
                   'GDR3 Gaia_DR3 2457388.5 167.63 -29.43 5452634262730082176 5452634262730082176\n'
                   'GDR4 Gaia_DR4 2457936.875 167.64 -29.44 5452634262730082177 5452634262730082177\n')
        result = self.read()
        self.assertEqual(result['fields']['coordinates']['value'], {'ra': 167.64, 'dec': -29.44})
        self.assertEqual(result['fields']['coordinates']['provenance']['catalogue'], 'Gaia DR4')
        self.assertEqual(result['fields']['identifiers']['value']['source_id'], '5452634262730082177')

    def test_multiobject_csv_needs_match_and_preserves_large_string_ids(self):
        self.write('gaia_dr3.csv', 'source_id,mass_flame,teff_gspphot\n'
                   '9007199254740992,1.0,5600\n9007199254740993,.8,5100\n')
        ambiguous = self.read()
        self.assertFalse(ambiguous['fields'])
        self.assertEqual(ambiguous['attempts'][0]['reason'], 'ambiguous_multiobject_catalogue')
        result = self.read(identifiers={'source_id': '9007199254740993'})
        self.assertEqual(result['fields']['stellar_mass']['value'], .8)
        self.assertEqual(result['fields']['identifiers']['value']['source_id'], '9007199254740993')

    def test_named_target_and_explicit_mismatch_are_not_confused(self):
        self.write('hipparcos.csv', 'HIP,B-V,SpType\n54596,.2,F5V\n54597,.8,K1V\n')
        result = self.read()
        self.assertEqual(result['fields']['b_v']['value'], .8)
        self.assertEqual(result['fields']['spectral_type']['value'], 'K1V')
        mismatch = self.read(identifiers={'hip': '999'})
        self.assertFalse(mismatch['fields'])
        self.assertEqual(mismatch['attempts'][0]['reason'], 'explicit_identifier_not_found')

    def test_single_comparable_hip_identifier_mismatch_is_skipped(self):
        self.write('hipparcos.csv', 'HIP,SpType\n123,K1V\n')
        self.assertEqual(self.read()['attempts'][0]['reason'], 'target_identifier_mismatch')

    def test_explicit_different_name_or_same_catalogue_designation_is_skipped(self):
        self.write('local.csv', 'Target,mass\nHD123,.8\n')
        self.assertEqual(self.read(target='HD55693')['attempts'][0]['reason'], 'target_identifier_mismatch')
        self.assertEqual(self.read(target='HIP54597')['attempts'][0]['reason'], 'target_name_mismatch')

    def test_identifiers_from_older_sources_are_retained_with_new_gaia_id(self):
        self.write('hipparcos.csv', 'HIP,SpType\n54597,K1V\n')
        self.write('HIP54597_hipgaia.hg123', 'ref_epoch ra dec ID\n'
                   '2457388.5 167.6 -29.4 5452634262730082176\n')
        ids = self.read()['fields']['identifiers']
        self.assertEqual(ids['value']['hip'], '54597')
        self.assertEqual(ids['value']['source_id'], '5452634262730082176')
        self.assertIn('ID', ids['provenance']['columns'])
        self.assertTrue(ids['provenance']['additional_identifier_sources'])

    def test_new_gaia_values_do_not_inherit_old_uncertainty(self):
        self.write('gaia_dr2.csv', 'source_id,mass,e_mass,SpType\n123,1.0,.1,G1V\n')
        self.write('gaia_dr3.csv', 'source_id,mass\n123,1.1\n')
        result = self.read()
        mass = result['fields']['stellar_mass']
        self.assertEqual(mass['value'], 1.1)
        self.assertIsNone(mass['uncertainty'])
        self.assertIsNone(mass['uncertainty_source'])
        self.assertEqual(result['fields']['spectral_type']['value'], 'G1V')

    def test_gaia_colour_variability_period_and_angular_size_are_not_relabelled(self):
        self.write('gaia_dr3.csv',
                   'source_id,bp_rp,period,angular_diameter,radius_flame,lum_flame,teff_gspphot\n'
                   '123,.9,19,.03,.8,.6,5100\n')
        result = self.read()
        self.assertNotIn('b_v', result['fields'])
        self.assertNotIn('rotation_period', result['fields'])
        self.assertEqual(result['fields']['stellar_radius']['value'], .8)
        self.assertEqual(result['fields']['luminosity']['unit'], 'solLum')
        self.assertEqual(result['fields']['teff']['unit'], 'K')

    def test_linear_and_log_chromospheric_measurements_stay_distinct(self):
        self.write('gaia_dr3.json', {'RHKp': 1.5e-5, 'logRHKp': -4.8,
                                   'Prot': 25., 'Pmag': 2500., 'B-V': .7})
        fields = self.read()['fields']
        self.assertEqual(fields['rhk_prime']['value'], 1.5e-5)
        self.assertEqual(fields['rhk_prime']['unit'], '')
        self.assertEqual(fields['log_rhk_prime']['value'], -4.8)
        self.assertEqual(fields['log_rhk_prime']['unit'], 'dex')
        self.assertEqual(fields['rotation_period']['value'], 25.)
        self.assertEqual(fields['magnetic_cycle_period']['value'], 2500.)

    def test_custom_columns_and_declared_units_convert_consistently(self):
        self.write('local.csv', 'P,EP,V,EV\n48,12,2000,200\n')
        result = self.read(columns={
            'rotation_period': {'value': 'P', 'uncertainty': 'EP', 'unit': 'hours'},
            'vsini': {'value': 'V', 'uncertainty': 'EV', 'unit': 'm/s'},
        })
        self.assertEqual(result['fields']['rotation_period']['value'], 2.)
        self.assertEqual(result['fields']['rotation_period']['uncertainty'], .5)
        self.assertEqual(result['fields']['vsini']['value'], 2.)
        self.assertEqual(result['fields']['vsini']['uncertainty'], .2)

    def test_json_fields_have_source_citation_and_missing_values_are_not_fabricated(self):
        self.write('gaia_dr3.json', {'fields': {
            'stellar_mass': {'value': .9, 'uncertainty': .03, 'unit': 'solMass',
                             'source': 'FLAME DR3', 'citation': '2023A&A...674A..26C'},
            'rotation_period': {'value': None},
            'spectral_type': {'value': 'K0V'},
        }})
        fields = self.read()['fields']
        self.assertEqual(fields['stellar_mass']['citation'], '2023A&A...674A..26C')
        self.assertEqual(fields['stellar_mass']['source'], 'FLAME DR3')
        self.assertFalse(fields['stellar_mass']['explicit'])
        self.assertNotIn('rotation_period', fields)

    def test_json_target_records_are_selected_without_averaging(self):
        self.write('catalogue.json', {'HIP123': {'mass': 1.2}, 'HIP54597': {'mass': .7}})
        self.assertEqual(self.read()['fields']['stellar_mass']['value'], .7)

    def test_invalid_fields_are_excluded_with_reasons_and_other_fields_survive(self):
        self.write('gaia_dr3.json', {'mass': -1, 'radius': {'value': .1, 'unit': 'mas'},
                                   'teff': 5100, 'logRHKp': 4.8})
        result = self.read()
        self.assertEqual(set(result['fields']), {'teff'})
        reasons = result['attempts'][0]['exclusions']
        self.assertTrue(any('stellar_mass:nonphysical' in reason for reason in reasons))
        self.assertTrue(any('stellar_radius:incompatible_unit' in reason for reason in reasons))

    def test_conflicting_same_priority_measurements_are_not_averaged(self):
        self.write('gaia_dr3.json', [{'source_id': '123', 'mass': .7},
                                    {'source_id': '123', 'mass': .9}])
        result = self.read()
        self.assertNotIn('stellar_mass', result['fields'])
        self.assertTrue(any('Conflicting' in text for text in result['limitations']))

    def test_unknown_asymmetric_uncertainty_is_retained_without_sigma(self):
        self.write('catalogue.json', {'mass': {'value': 1., 'uncertainty': {'minus': .1, 'plus': .2}}})
        mass = self.read()['fields']['stellar_mass']
        self.assertIsNone(mass['uncertainty'])
        self.assertEqual(mass['provenance']['raw_uncertainty'], {'minus': .1, 'plus': .2})

    def test_file_row_and_byte_limits_and_unavailable_directory_are_nonfatal(self):
        self.write('gaia_dr3.csv', 'source_id,mass\n1,.7\n2,.8\n')
        rows = self.read(max_rows=1)
        self.assertEqual(rows['attempts'][0]['reason'], 'row_limit_exceeded')
        bytes_result = self.read(max_bytes_per_file=2)
        self.assertEqual(bytes_result['attempts'][0]['reason'], 'file_byte_limit')
        total = self.read(max_total_bytes=2)
        self.assertEqual(total['attempts'][0]['reason'], 'total_byte_limit')
        count = self.read(max_files=0)
        self.assertEqual(count['attempts'][0]['reason'], 'file_count_limit')
        missing = read_local_stellar_metadata(self.directory / 'absent', config={'enabled': True})
        self.assertEqual(missing['attempts'][0]['reason'], 'directory_unavailable')

    def test_headerless_observations_are_not_misread_as_stellar_fields(self):
        self.write('HIP54597_hip2.abs', '2447882.9 107 -1.2 .6 .2 -.9 .5 6.1\n')
        result = self.read()
        self.assertFalse(result['fields'])
        self.assertEqual(result['attempts'][0]['reason'], 'named_columns_required')

    def test_commented_catalogue_header_is_supported(self):
        self.write('HIP54597_catalogue.abs', '# source_id mass SpType\n'
                   '5452634262730082176 .8 K1V\n')
        self.assertEqual(self.read()['fields']['stellar_mass']['value'], .8)

    def test_commented_header_with_string_target_preserves_first_measurement(self):
        self.write('HIP54597_catalogue.abs', '# Target mass SpType\nHIP54597 .8 K1V\n')
        self.assertEqual(self.read()['fields']['stellar_mass']['value'], .8)


if __name__ == '__main__':
    unittest.main()
