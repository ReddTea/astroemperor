"""Provisional acquisition keeps ambiguous targets and exact source evidence."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.gaia_manager import candidates


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CandidateTests(unittest.TestCase):
    def test_exact_ids_never_round_floats(self):
        self.assertEqual(candidates.exact_id(9007199254740993), '9007199254740993')
        for value in (9007199254740992., True, '1e18', '0', str(2**63)):
            self.assertRaises(ValueError, candidates.exact_id, value)

    def test_dr3_is_only_a_prerequisite_not_an_implicit_dr4_candidate(self):
        collector = candidates.Collector(['A'])
        collector.record('A', {'gaia_dr3_id': '111', 'aliases': ['Gaia DR3 333']},
                         {'sha256': 'evidence'}, '/identity')
        self.assertEqual(set(collector.targets['A']['dr3_ids']), {'111', '333'})
        self.assertEqual(collector.targets['A']['candidates'], {})

    def test_every_neighbourhood_alternative_survives_probable_flags(self):
        collector = candidates.Collector(['A'])
        rows = [{'dr3_source_id': '111', 'source_id': '222', 'probable_match': False},
                {'dr3_source_id': '111', 'source_id': '223', 'probable_match': True}]
        collector.record('A', {'association': {'forward_alternatives': rows}}, {'sha256': 'evidence'})
        self.assertEqual(set(collector.targets['A']['candidates']), {'222', '223'})
        self.assertTrue(all(not proof['scientific_identity_accepted'] for records in
                            collector.targets['A']['candidates'].values() for proof in records))

    def test_new_dr4_payloads_do_not_expand_the_locator_sky_region(self):
        collector = candidates.Collector(['A'])
        collector.record('A', {'source_id': '222', 'ra': 12., 'dec': -34.},
                         {'sha256': 'evidence'}, release='DR4')
        self.assertIn('222', collector.targets['A']['candidates'])
        self.assertEqual(collector.targets['A']['coordinates'], {})

    def test_cone_union_does_not_assign_every_source_to_every_target(self):
        batch = {'type': 'dr4_cone', 'cones': [
            {'ra_deg': 359.9999, 'dec_deg': 0., 'radius_arcsec': 3., 'targets': ['A', 'A_alias']},
            {'ra_deg': 100., 'dec_deg': 10., 'radius_arcsec': 3., 'targets': ['B']}]}
        assigned = candidates.assign_rows(batch, [{'source_id': '222', 'ra': .0001, 'dec': 0.},
                                                   {'source_id': '333', 'ra': 100., 'dec': 10.}])
        self.assertEqual(assigned, {'A': ['222'], 'A_alias': ['222'], 'B': ['333']})

    def test_neighbourhood_response_cannot_widen_requested_dr3_scope(self):
        batch = {'type': 'dr3_neighbourhood', 'dr3_targets': {'111': ['A']}}
        self.assertRaises(ValueError, candidates.assign_rows, batch,
                          [{'dr3_source_id': '999', 'source_id': '222'}])

    def test_eso_commanded_coordinates_are_decoded_without_identity_acceptance(self):
        raw = b"OBJECT = 'A'\nRA = 18.455018 / deg\nDEC = -0.89609 / deg\nHIERARCH ESO TEL TARG ALPHA = 11349.020\nHIERARCH ESO TEL TARG DELTA = -5346.200\nHIERARCH ESO TEL TARG EPOCH = 2000.000\n"
        fields, coordinates = candidates.parse_eso_header(raw)
        self.assertEqual(fields['OBJECT'], 'A')
        self.assertEqual(len(coordinates), 2)
        self.assertAlmostEqual(coordinates[1]['ra_deg'], 18.45425)
        self.assertAlmostEqual(coordinates[1]['dec_deg'], -.8961666666666667)
        self.assertFalse(coordinates[1]['clock_reconciled'])
        self.assertRaises(ValueError, candidates._packed_angle, '126000', ra=True)

    def test_query_jobs_deduplicate_aliases_but_keep_all_targets(self):
        plan = {'candidate_queries': [
            {'type': 'dr3_neighbourhood', 'target': 'A', 'dr3_ids': ['111']},
            {'type': 'dr3_neighbourhood', 'target': 'B', 'dr3_ids': ['111']} ] + [
            {'type': 'dr4_cone', 'target': target, 'radius_arcsec': 30.,
             'coordinate': {'ra_deg': 10., 'dec_deg': 20.}} for target in ('A', 'B')]}
        jobs = candidates.query_batches(plan)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0]['dr3_targets']['111'], ['A', 'B'])
        self.assertEqual(len(jobs[1]['cones']), 1)
        self.assertEqual(jobs[1]['cones'][0]['targets'], ['A', 'B'])

    def fixture(self, root):
        canonical = root / 'canonical.json'
        write(canonical, {'target_order': ['A', 'B', 'C'], 'targets': {
            'A': {'selected_source_id': None}, 'B': {'selected_source_id': None},
            'C': {'selected_source_id': '999'}}})
        evidence = root / 'evidence.json'
        write(evidence, {'targets': {'A': {'gaia_dr3_id': '111'}, 'B': {}}})
        return {'campaign_plan': str(canonical), 'repo_root': str(root), 'bank_root': str(root / 'bank'),
                'state_root': str(root / 'state'), 'candidate_expected_count': 2,
                'candidate_evidence_paths': [str(evidence)]}

    def test_scope_save_preserves_canonical_and_all_unlocated_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.fixture(root)
            before = Path(config['campaign_plan']).read_bytes()
            plan = candidates.build_plan(config)
            self.assertEqual(plan['target_order'], ['A', 'B'])
            self.assertEqual(plan['targets']['A']['candidate_source_ids'], [])
            self.assertEqual(plan['targets']['B']['status'], 'locator_evidence_pending')
            self.assertEqual(len(plan['targets']['B']['requested_products']), 15)
            saved = candidates.save_plan(config, plan)
            value = candidates.read(saved['path'])
            self.assertTrue(all(Path(pin['path']).is_file() for pin in value['evidence'].values()))
            Path(config['candidate_evidence_paths'][0]).write_text('{}')
            self.assertTrue(all(candidates.sha(pin['path']) == checksum
                                for checksum, pin in value['evidence'].items()))
            self.assertEqual(Path(config['campaign_plan']).read_bytes(), before)
            self.assertFalse(value['CLOAK_admission_changed'])

    def test_native_harps_coordinates_cover_targets_without_name_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.fixture(Path(directory))
            harps = Path(config['bank_root']) / 'HARPS'
            harps.mkdir(parents=True)
            (harps / 'READ.ME').write_text('RAdeg and DEdeg are degrees at J2000')
            (harps / 'rvbank.dat').write_text('A 10.0000 -20.0000 2450000 data\nA 10.0001 -20.0000 2450001 data\nB 20.0 30.0 2450001 data\nB --- --- missing\n')
            plan = candidates.build_plan(config)
            self.assertEqual(plan['counts']['targets_with_coordinates'], 2)
            self.assertEqual(plan['counts']['targets_without_any_locator'], 0)
            for target in ('A', 'B'):
                self.assertEqual(plan['targets'][target]['candidate_source_ids'], [])
                self.assertTrue(all(110 <= position['minimum_radius_arcsec'] <= 120
                                    for position in plan['targets'][target]['coordinates']))
                self.assertIsNone(plan['targets'][target]['selected_source_id'])

    def test_successful_discovery_admits_all_candidates_for_data_only(self):
        class Archive:
            def __init__(self, path):
                self.path = path
            def query(self, sql, label, **kwargs):
                raw = b'preserved native provider response'
                self.path.write_bytes(raw)
                return ([{'dr3_source_id': '111', 'source_id': '222', 'probable_match': False},
                         {'dr3_source_id': '111', 'source_id': '223', 'probable_match': True}],
                        {'source_snapshot': str(self.path), 'source_sha256': hashlib.sha256(raw).hexdigest()})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.fixture(root)
            result = candidates.discover(config, archive=Archive(root / 'response'), headers=False)
            plan = candidates.read(result['plan']['path'])
            self.assertEqual(plan['targets']['A']['candidate_source_ids'], ['222', '223'])
            self.assertEqual(set(plan['sources']), {'222', '223'})
            self.assertEqual(plan['counts']['candidate_source_product_slots'], 30)
            self.assertTrue(all(not row['scientific_identity_accepted'] for row in plan['sources'].values()))
            self.assertIsNone(plan['targets']['A']['selected_source_id'])
            self.assertEqual(plan['scientific_identity_promotions'], 0)

    def test_provider_pending_is_checkpointed_without_empty_or_failed_claim(self):
        class Pending(Exception):
            pending = True
            phase = 'QUEUED'
            job_url = 'https://gaia.aip.de/tap/async/42'
        class Archive:
            def query(self, *args, **kwargs):
                raise Pending()
        with tempfile.TemporaryDirectory() as directory:
            config = self.fixture(Path(directory))
            result = candidates.discover(config, archive=Archive(), headers=False, max_seconds=10)
            self.assertEqual(set(result['batches'].values()), {'provider_pending'})
            stored = next((Path(config['state_root']) / 'candidates-243/discovery').glob('*.json'))
            evidence = candidates.read(stored)
            self.assertNotIn('empty_response', evidence)
            self.assertEqual(evidence['phase'], 'QUEUED')
            self.assertEqual(result['plan']['counts']['targets'], 2)

    def test_provider_rate_limit_stops_new_query_submission(self):
        class Archive:
            calls = 0
            def query(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError('http_429')
        with tempfile.TemporaryDirectory() as directory:
            config = self.fixture(Path(directory))
            write(Path(config['candidate_evidence_paths'][0]), {'targets': {
                'A': {'gaia_dr3_id': '111'}, 'B': {'gaia_dr3_id': '112'}}})
            archive = Archive()
            result = candidates.discover(config, archive=archive, headers=False, batch_size=1)
            self.assertEqual(archive.calls, 1)
            self.assertEqual(result['stop_reason'], 'provider_backoff_http_429')
            self.assertEqual(result['batch_count'], 2)


if __name__ == '__main__':
    unittest.main()
