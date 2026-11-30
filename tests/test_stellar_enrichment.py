"""Optional source ordering and provenance checks; all network calls mocked."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astroemperor.controller.activity_inputs import stellar_information
from astroemperor.controller.stellar_enrichment import enrich_stellar_information


class StellarEnrichmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / 'stellar_info.json'

    def enrich(self, **kwargs):
        return enrich_stellar_information(self.path, 'HD55693', self.root / 'AM', **kwargs)

    def test_both_sources_disabled_by_default(self):
        with patch('astroemperor.controller.stellar_catalogues.read_local_stellar_metadata') as local, \
             patch('astroemperor.controller.stellar_simbad.query_simbad_metadata') as remote:
            result = self.enrich()
        local.assert_not_called()
        remote.assert_not_called()
        self.assertIsNone(result['fields']['teff']['value'])

    def test_local_then_simbad_fill_only_missing_values_and_keep_citations(self):
        order = []
        def local(*args, **kwargs):
            order.append('local')
            return {'fields': {'teff': {'value': 5800., 'unit': 'K', 'citation': 'Gaia reference'}}}
        def remote(*args, **kwargs):
            order.append('simbad')
            self.assertNotIn('teff', kwargs['fields'])
            return {'status': 'ok', 'fields': {
                'spectral_type': {'value': 'G2V', 'citation': 'spectral paper', 'bibcode': 'bib'},
                'teff': {'value': 5000., 'unit': 'K', 'citation': 'remote ignored'},
            }}
        with patch('astroemperor.controller.stellar_catalogues.read_local_stellar_metadata', side_effect=local), \
             patch('astroemperor.controller.stellar_simbad.query_simbad_metadata', side_effect=remote):
            result = self.enrich(config={'stellar_catalogue': True, 'simbad': True})
        self.assertEqual(order, ['local', 'simbad'])
        self.assertEqual(result['fields']['teff']['value'], 5800.)
        self.assertEqual(result['fields']['teff']['citation'], 'Gaia reference')
        self.assertEqual(result['fields']['spectral_type']['bibcode'], 'bib')

    def test_saved_and_explicit_fields_precede_sources(self):
        stellar_information(self.path, explicit={'rotation_period': {'value': 20., 'citation': 'saved'}})
        with patch('astroemperor.controller.stellar_simbad.query_simbad_metadata', return_value={
                'fields': {'rotation_period': {'value': 40., 'uncertainty': 5.},
                           'teff': {'value': 4000., 'unit': 'K'}}}) as remote:
            result = self.enrich(explicit={'rotation_period': {'value': 25., 'citation': 'user'},
                                          'teff': None}, config={'simbad': True})
        self.assertNotIn('rotation_period', remote.call_args.kwargs['fields'])
        self.assertNotIn('teff', remote.call_args.kwargs['fields'])
        self.assertEqual(result['fields']['rotation_period']['value'], 25.)
        self.assertIsNone(result['fields']['rotation_period']['uncertainty'])
        self.assertEqual(result['fields']['rotation_period']['citation'], 'user')
        self.assertIsNone(result['fields']['teff']['value'])

    def test_network_failure_does_not_prevent_analysis_and_is_cached(self):
        with patch('astroemperor.controller.stellar_simbad.query_simbad_metadata', side_effect=OSError('offline')) as remote:
            first = self.enrich(config={'simbad': True})
            second = self.enrich(config={'simbad': True})
            self.assertEqual(remote.call_count, 1)
            self.assertEqual(first['metadata_retrieval']['simbad']['result']['status'], 'failed')
            self.assertEqual(second['metadata_retrieval']['simbad']['last_use'], 'cached')
            self.enrich(config={'simbad': True, 'simbad_config': {'refresh': True}})
            self.assertEqual(remote.call_count, 2)

    def test_invalid_source_field_skipped_individually(self):
        with patch('astroemperor.controller.stellar_simbad.query_simbad_metadata', return_value={
                'status': 'ok', 'fields': {'teff': {'value': -10., 'unit': 'K'},
                                         'vsini': {'value': 2., 'unit': 'km/s'}}}):
            result = self.enrich(config={'simbad': True})
        self.assertIsNone(result['fields']['teff']['value'])
        self.assertEqual(result['fields']['vsini']['value'], 2.)
        self.assertIn('Skipped invalid teff', result['metadata_retrieval']['simbad']['result']['limitations'][0])

    def test_simbad_primary_references_and_colour_components_survive_save(self):
        from test_stellar_simbad import MockArchive
        archive = MockArchive()
        with patch('astroemperor.controller.stellar_simbad.urlopen', archive):
            result = self.enrich(config={'simbad': True})
        restored = stellar_information(self.path)
        colour = restored['fields']['b_v']
        self.assertEqual(colour, result['fields']['b_v'])
        self.assertTrue(colour['references'])
        self.assertEqual(colour['components']['V']['bibcode'], '2000A&A...355L..27H')
        self.assertTrue(colour['citations'])
        self.assertIn('primary measurement', [item['source'] for item in restored['fields']['vsini']['citations']])

    def test_request_limit_change_invalidates_failed_cache(self):
        with patch('astroemperor.controller.stellar_simbad.query_simbad_metadata', return_value={
                'status': 'request_budget_exhausted', 'fields': {}}) as remote:
            self.enrich(config={'simbad': True, 'simbad_config': {'max_requests': 1}})
            self.enrich(config={'simbad': True, 'simbad_config': {'max_requests': 12}})
        self.assertEqual(remote.call_count, 2)


if __name__ == '__main__':
    unittest.main()
