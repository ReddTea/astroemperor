"""Mocked SIMBAD TAP tests: no archive or real target request is performed."""

import io
import json
import math
import re
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs

from astroemperor.controller.stellar_simbad import ENDPOINTS, query_simbad_metadata


def tap(rows):
    names = list(rows[0]) if rows else []
    return {'metadata': [{'name': name} for name in names],
            'data': [[row[name] for name in names] for row in rows]}


def schema():
    columns = {
        'basic': {'oid': None, 'main_id': None, 'sp_type': None, 'sp_bibcode': None},
        'ident': {'oidref': None, 'id': None},
        'mesRot': {'oidref': None, 'vsini': 'km.s-1', 'vsini_err': 'km.s-1',
                   'upVsini': None, 'bibcode': None},
        'mesFe_h': {'oidref': None, 'teff': 'K', 'bibcode': None},
        'flux': {'oidref': None, 'filter': None, 'flux': None, 'flux_err': None, 'bibcode': None},
        'filter': {'filtername': None, 'unit': None},
    }
    return [{'table_name': table, 'column_name': column, 'unit': unit,
             'ucd': '', 'description': ''}
            for table, entries in columns.items() for column, unit in entries.items()]


class MockArchive:
    def __init__(self):
        self.calls = []
        self.schema_rows = schema()
        self.objects = [{'object_id': 123, 'main_id': 'HD  55693',
                         'spectral_type': 'G1.5V', 'spectral_bibcode': '2006AJ....132..161G'}]
        self.rotation = [{'value': 5.0, 'error': .5, 'bibcode': '2023A&A...123A...1A', 'upper_limit': ''},
                         {'value': 3.0, 'error': .2, 'bibcode': '2010A&A...123A...1B', 'upper_limit': ''}]
        self.temperature = [{'value': 5800., 'bibcode': '2024A&A...111A...1C'}]
        self.photometry = [{'band': 'B', 'magnitude': 7.83, 'error': .02,
                            'bibcode': '2000A&A...355L..27H', 'photometric_unit': 'mag'},
                           {'band': 'V', 'magnitude': 7.16, 'error': .01,
                            'bibcode': '2000A&A...355L..27H', 'photometric_unit': 'mag'}]
        self.fail_primary = False
        self.fail_rotation_primary = False
        self.fail_all = False

    def __call__(self, request, timeout=None):
        parameters = parse_qs(request.data.decode())
        query = parameters['QUERY'][0]
        self.calls.append({'endpoint': request.full_url, 'query': query,
                           'timeout': timeout, 'parameters': parameters})
        primary = request.full_url == ENDPOINTS[0]
        if self.fail_all or (primary and self.fail_primary):
            raise URLError('offline')
        if primary and self.fail_rotation_primary and 'FROM "mesRot"' in query:
            raise URLError('measurement query failed')
        if 'TAP_SCHEMA.columns' in query:
            rows = self.schema_rows
        elif 'AS object_id' in query:
            rows = self.objects
        elif 'FROM "mesRot"' in query:
            rows = self.rotation
        elif 'FROM "mesFe_h"' in query:
            rows = self.temperature
        elif 'FROM "flux"' in query:
            rows = self.photometry
        else:
            raise AssertionError('unexpected query: ' + query)
        return io.BytesIO(json.dumps(tap(rows)).encode())


class SimbadMetadataTests(unittest.TestCase):
    def test_measurement_aliases_are_valid_on_strict_adql_service(self):
        archive = MockArchive()

        def strict_archive(request, timeout=None):
            query = parse_qs(request.data.decode())['QUERY'][0]
            if re.search(r'\bAS\s+value\b', query, flags=re.IGNORECASE):
                raise HTTPError(request.full_url, 400, 'Incorrect ADQL query', {},
                                io.BytesIO(b'VALUE is a reserved ADQL word; quote result aliases.'))
            return archive(request, timeout)

        with patch('astroemperor.controller.stellar_simbad.urlopen', strict_archive):
            result = query_simbad_metadata('HD55693', ['vsini', 'teff'], {'enabled': True})
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['fields']['vsini']['value'], 5.)
        self.assertEqual(result['fields']['teff']['value'], 5800.)
        measurements = [call['query'] for call in archive.calls
                        if any(table in call['query'] for table in ('FROM "mesRot"', 'FROM "mesFe_h"'))]
        self.assertEqual(len(measurements), 2)
        self.assertTrue(all(' AS "value"' in query for query in measurements))

    def test_http_error_diagnostic_body_is_bounded_and_nonfatal(self):
        def bad_query(request, timeout=None):
            raise HTTPError(request.full_url, 400, 'Incorrect ADQL query', {},
                            io.BytesIO(b'VALUE is reserved. ' * 1000))

        with patch('astroemperor.controller.stellar_simbad.urlopen', bad_query):
            result = query_simbad_metadata('HD55693', ['vsini'],
                                           {'enabled': True, 'max_response_bytes': 128})
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(result['attempts']), 2)
        for attempt in result['attempts']:
            self.assertEqual(attempt['http_status'], 400)
            self.assertEqual(len(attempt['response_body_excerpt'].encode()), 128)
            self.assertIn('VALUE is reserved', attempt['response_body_excerpt'])

    def test_colour_query_orders_by_selected_alias_on_strict_adql_service(self):
        archive = MockArchive()

        def strict_archive(request, timeout=None):
            query = parse_qs(request.data.decode())['QUERY'][0]
            if re.search(r'ORDER BY\s+f\.', query, flags=re.IGNORECASE):
                raise HTTPError(request.full_url, 400, 'Incorrect ADQL query', {},
                                io.BytesIO(b'Qualified column not supported in ORDER BY.'))
            return archive(request, timeout)

        with patch('astroemperor.controller.stellar_simbad.urlopen', strict_archive):
            result = query_simbad_metadata('HD55693', ['b_v'], {'enabled': True})
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['fields']['b_v']['value'], .67)
        self.assertIn('ORDER BY "bibcode" DESC', archive.calls[-1]['query'])

    def test_live_schema_temperature_unit_label_is_kelvin(self):
        archive = MockArchive()
        for row in archive.schema_rows:
            if row['table_name'] == 'mesFe_h' and row['column_name'] == 'teff':
                row['unit'] = 'unit-degK'
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', ['teff'], {'enabled': True})
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['fields']['teff']['value'], 5800.)
        self.assertEqual(result['fields']['teff']['unit'], 'K')
        self.assertIsNone(result['fields']['teff']['uncertainty'])

    def test_disabled_by_default_makes_no_request(self):
        with patch('astroemperor.controller.stellar_simbad.urlopen', side_effect=AssertionError('disabled')):
            result = query_simbad_metadata('HD55693')
        self.assertEqual(result['status'], 'disabled')
        self.assertEqual(result['attempts'], [])
        self.assertTrue(all(entry['value'] is None for entry in result['fields'].values()))

    def test_supported_fields_units_references_and_b_minus_v_uncertainty(self):
        archive = MockArchive()
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', config={'enabled': True})
        fields = result['fields']
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(fields['spectral_type']['value'], 'G1.5V')
        self.assertEqual(fields['spectral_type']['bibcode'], '2006AJ....132..161G')
        self.assertEqual(fields['vsini']['value'], 5)
        self.assertEqual(fields['vsini']['unit'], 'km/s')
        self.assertEqual(fields['vsini']['uncertainty'], .5)
        self.assertEqual(len(fields['vsini']['alternatives']), 1)
        self.assertEqual(fields['teff']['value'], 5800)
        self.assertIsNone(fields['teff']['uncertainty'])
        self.assertIsNone(fields['teff']['uncertainty_source'])
        self.assertAlmostEqual(fields['b_v']['value'], .67)
        self.assertAlmostEqual(fields['b_v']['uncertainty'], math.hypot(.02, .01))
        self.assertEqual(fields['b_v']['components']['B']['bibcode'], '2000A&A...355L..27H')
        for field in ('spectral_type', 'vsini', 'teff', 'b_v'):
            self.assertTrue(fields[field]['references'])
            self.assertIn('/sim-id?', fields[field]['source_url'])
            self.assertFalse(fields[field]['explicit'])
        self.assertEqual(len(archive.calls), 5)
        self.assertTrue(all(call['endpoint'] == ENDPOINTS[0] for call in archive.calls))
        lookup = archive.calls[1]['query']
        self.assertIn("'HD55693'", lookup)
        self.assertIn("'HD 55693'", lookup)
        self.assertNotIn('LIKE', lookup)
        json.dumps(result, allow_nan=False)

    def test_france_failure_uses_harvard_and_missing_measurements_do_not(self):
        archive = MockArchive()
        archive.fail_primary = True
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HIP54597', ['vsini'], {'enabled': True})
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['attempts'][0]['status'], 'failed')
        self.assertEqual(archive.calls[1]['endpoint'], ENDPOINTS[1])
        self.assertEqual(result['fields']['vsini']['endpoint'], ENDPOINTS[1])
        archive = MockArchive()
        archive.rotation = []
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', ['vsini'], {'enabled': True})
        self.assertEqual(result['status'], 'partial')
        self.assertIsNone(result['fields']['vsini']['value'])
        self.assertTrue(all(call['endpoint'] == ENDPOINTS[0] for call in archive.calls))

    def test_partial_french_values_survive_later_failure_and_mirror_lookup(self):
        archive = MockArchive()
        archive.fail_rotation_primary = True
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', ['spectral_type', 'vsini'], {'enabled': True})
        self.assertEqual(result['fields']['spectral_type']['endpoint'], ENDPOINTS[0])
        self.assertEqual(result['fields']['vsini']['endpoint'], ENDPOINTS[1])
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(len([call for call in archive.calls if 'TAP_SCHEMA.columns' in call['query']]), 2)

    def test_unsupported_periods_radius_luminosity_and_activity_are_unavailable(self):
        fields = ['rotation_period', 'magnetic_cycle_period', 'stellar_radius', 'luminosity',
                  'rhk_prime', 'log_rhk_prime']
        with patch('astroemperor.controller.stellar_simbad.urlopen', side_effect=AssertionError('unsupported')):
            result = query_simbad_metadata('HD55693', fields, {'enabled': True})
        self.assertEqual(result['attempts'], [])
        self.assertTrue(all(result['fields'][name]['value'] is None for name in fields))
        self.assertTrue(any('mesVar' in reason for reason in result['limitations']))
        self.assertTrue(any('angular' in reason for reason in result['limitations']))

    def test_network_error_both_sites_nonfatal_and_request_count_bounded(self):
        archive = MockArchive()
        archive.fail_all = True
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', config={'enabled': True})
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(result['attempts']), 2)
        archive = MockArchive()
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', config={'enabled': True, 'max_requests': 1})
        self.assertEqual(result['status'], 'request_budget_exhausted')
        self.assertEqual(len(archive.calls), 1)

    def test_absent_or_ambiguous_identifier_never_assigns_values_or_falls_back(self):
        for objects, status in (([], 'not_found'),
                                ([{'object_id': 1, 'main_id': 'A'}, {'object_id': 2, 'main_id': 'B'}],
                                 'unavailable')):
            archive = MockArchive()
            archive.objects = objects
            with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
                result = query_simbad_metadata('HD55693', config={'enabled': True})
            self.assertEqual(result['status'], status)
            self.assertEqual(len(archive.calls), 2)
            self.assertTrue(all(entry['value'] is None for entry in result['fields'].values()))

    def test_upper_limits_missing_errors_and_invalid_values_not_invented(self):
        archive = MockArchive()
        archive.rotation = [{'value': 2, 'upper_limit': '<', 'error': .1, 'bibcode': '2024X'},
                            {'value': 3, 'upper_limit': '', 'error': None, 'bibcode': '2023X'}]
        archive.photometry[0]['error'] = None
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', ['vsini', 'b_v'], {'enabled': True})
        self.assertEqual(result['fields']['vsini']['value'], 3)
        self.assertIsNone(result['fields']['vsini']['uncertainty'])
        self.assertIsNone(result['fields']['b_v']['uncertainty'])
        self.assertTrue(any('limit' in reason for reason in result['limitations']))

    def test_schema_missing_columns_skips_unsupported_measurement_and_schema_cached(self):
        archive = MockArchive()
        archive.schema_rows = [row for row in archive.schema_rows
                               if not (row['table_name'] == 'mesRot' and row['column_name'] == 'vsini')]
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata('HD55693', ['vsini', 'teff'], {'enabled': True})
        self.assertIsNone(result['fields']['vsini']['value'])
        self.assertEqual(result['fields']['teff']['value'], 5800)
        self.assertEqual(len([call for call in archive.calls if 'TAP_SCHEMA.columns' in call['query']]), 1)

    def test_response_bytes_rows_timeout_and_query_escaping_are_bounded(self):
        archive = MockArchive()
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = query_simbad_metadata("HD'55693", ['vsini'], {'enabled': True, 'timeout': 1.25})
        self.assertIn("'HD''55693'", archive.calls[1]['query'])
        self.assertTrue(all(call['timeout'] == 1.25 for call in archive.calls))
        with patch('astroemperor.controller.stellar_simbad.urlopen', return_value=io.BytesIO(b'X' * 1025)):
            result = query_simbad_metadata('HD55693', config={'enabled': True, 'max_response_bytes': 1024})
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(result['attempts']), 2)
        with patch('astroemperor.controller.stellar_simbad.urlopen', side_effect=AssertionError('invalid config')):
            result = query_simbad_metadata('HD55693', config={'enabled': True, 'max_requests': 0})
        self.assertEqual(result['status'], 'skipped_invalid_configuration')


if __name__ == '__main__':
    unittest.main()
