"""Handoff safeguards without real selection, downloading, or sampling."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tools.gaia_manager import empress_adapter as adapter


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class HandoffTests(unittest.TestCase):
    def test_exact_source_rejects_float_and_out_of_range(self):
        for value in (123., 123, '1e18', '0', str(2**63), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapter._source_id(value)
        self.assertEqual(adapter._source_id('9007199254740993'), '9007199254740993')

    def test_filed_metadata_preserves_identity_scope(self):
        metadata = {'release': 'Gaia DR4', 'product': 'EPOCH_ASTROMETRY'}
        filed = {'target': 'A', 'metadata': metadata, 'scientific_identity_accepted': False}
        native, record = adapter._metadata(filed, Path('/unused'))
        self.assertIs(native, metadata)
        self.assertIs(record, filed)

    def test_review_identity_blocks_before_any_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            epoch = Path(directory) / 'A.vot'
            epoch.write_bytes(b'unchanged native bytes')
            metadata = {'target': 'A', 'source_id': '123', 'sha256': adapter.digest(epoch),
                        'metadata': {'source_id': '123'}, 'scientific_identity_accepted': False}
            with patch.object(adapter, 'validate_epoch', side_effect=ValueError('Source identity is Review')):
                with patch.object(adapter, '_workspace') as workspace:
                    result = adapter.prepare_target('A', epoch, directory, directory, '123', epoch_metadata=metadata)
                    self.assertEqual(result['status'], 'blocked')
                    self.assertIn('Review', result['blockers'][0])
                    workspace.assert_not_called()

    def test_checksum_bound_metadata_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'native-metadata.json'
            write(path, {'release': 'Gaia DR4'})
            pin = {'path': str(path), 'sha256': adapter.digest(path)}
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                adapter._metadata({'artifact': {'metadata': pin}}, Path('/unused'))

    def test_original_target_capture_uses_routed_live_state(self):
        with tempfile.TemporaryDirectory() as directory:
            old = Path(directory) / 'original-memory'
            delegated = SimpleNamespace(state_root=old)
            class Workspace:
                state_root = Path(directory) / 'successor-memory'
                def target(self, target):
                    return {'revision': 8, 'working_fingerprint': 'current working cut'}
                def for_target(self, target):
                    return delegated
                def capture_for_analysis(self, target, revision, *, destination):
                    self.destination = destination
                    self.revision = revision
                    return {'status': 'ready', 'selection': {}, 'path': str(destination)}
            workspace = Workspace()
            result, _ = adapter._capture(workspace, 'original target', 'abc')
            self.assertTrue(workspace.destination.is_relative_to(old / 'captures'))
            self.assertFalse(workspace.destination.is_relative_to(workspace.state_root))
            self.assertEqual(workspace.revision, 8)
            self.assertEqual(result['status'], 'ready')

    def test_saved_capture_requires_every_pinned_file(self):
        with tempfile.TemporaryDirectory() as directory:
            class Workspace:
                state_root = Path(directory)
                def target(self, target):
                    return {'revision': 8, 'working_fingerprint': 'current'}
                def for_target(self, target):
                    return self
                def capture_for_analysis(self, *args, **kwargs):
                    raise AssertionError('Existing capture should be verified')
            signature = sha256(adapter._raw({'target': 'A', 'epoch': 'abc', 'revision': 8,
                                             'working_fingerprint': 'current'})).hexdigest()
            capture = Path(directory) / 'captures/gaia-manager-v1' / signature
            write(capture / 'manifest.json', {'target': 'A', 'revision': 8,
                  'files_sha256': {'selection.json': 'wrong'}})
            write(capture / 'selection.json', {'status': 'ready'})
            with self.assertRaisesRegex(ValueError, 'checksum'):
                adapter._capture(Workspace(), 'A', 'abc')

    def test_corrected_starts_override_older_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)
            starts = bank / 'correction.json'
            write(starts, {'target': 'HIP54597', 'source': 'corrected'})
            write(bank / 'EMPRESS/reviews/default-v2/revisions/bad-dates-v1/corrected-results.json',
                  {'targets': {'HIP54597': {'handoff': {'path': str(starts), 'sha256': adapter.digest(starts)}}}})
            result = adapter._historical_starts(bank, 'HIP54597', bank / 'no-older-progress')
            self.assertEqual(result['path'], str(starts.resolve()))
            starts.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                adapter._historical_starts(bank, 'HIP54597', bank / 'no-older-progress')

    def test_context_matches_exact_target_hash_with_safe_filename(self):
        target = 'BD+053835'
        key = sha256(target.encode()).hexdigest()[:10]
        member = 'targets/BD_053835_' + key + '/stellar_provenance.json'
        manifest = {'files': {member: 'pin', 'targets/other/stellar_provenance.json': 'other'}}
        self.assertEqual(adapter._context_target_member(manifest, target), member)
        self.assertRaises(ValueError, adapter._context_target_member, manifest, 'BD-053835')
        manifest['files']['targets/duplicate_' + key + '/stellar_provenance.json'] = 'second'
        self.assertRaises(ValueError, adapter._context_target_member, manifest, target)

    def test_reference_identity_uses_archived_dr3_relationship(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'identity.json'
            write(path, {'targets': {'A': {'gaia_dr3_id': '456'}},
                         'sources': {'123': {'targets': ['A'], 'gaia_dr3_ids': ['456']}}})
            epoch = {'filed': {'source_id': '123', 'artifact': {'identity': {
                     'path': str(path), 'sha256': adapter.digest(path)}}}}
            self.assertEqual(adapter._accepted_dr3_identity('A', epoch), '456')
            self.assertRaises(ValueError, adapter._accepted_dr3_identity, 'different target', epoch)
            path.write_text('{}')
            self.assertRaises(ValueError, adapter._accepted_dr3_identity, 'A', epoch)

    def test_pending_numerical_processing_cannot_export_historical_starts(self):
        from tools.gaia_manager import empress_processing
        with tempfile.TemporaryDirectory() as directory:
            workspace = SimpleNamespace(store=SimpleNamespace(targets={'A'}))
            capture = {'status': 'ready', 'selection': {'rv_data': {'time': [1.]}},
                       'manifest_sha256': 'selection pin'}
            epoch = {'filed': {'identity': 'accepted'}, 'sha256': 'epoch pin'}
            with patch.object(adapter, 'validate_epoch', return_value=epoch), \
                    patch.object(adapter, '_workspace', return_value=workspace), \
                    patch.object(adapter, '_capture', return_value=(capture, {'review': {'flags': {}}})), \
                    patch.object(adapter, '_catalogue', return_value=({}, [], None)), \
                    patch.object(adapter, '_historical_starts') as historical, \
                    patch.object(empress_processing, 'process_capture', return_value={
                        'status': 'processing', 'queued_job': 'frozen job'}):
                result = adapter.prepare_target('A', Path(directory) / 'native.vot',
                        Path(directory) / 'exports', directory, '123')
                self.assertEqual(result['status'], 'processing')
                self.assertFalse(result['numerical_processing_verified'])
                self.assertNotIn('export_root', result)
                self.assertFalse((Path(directory) / 'exports').exists())
                historical.assert_not_called()

    def test_unverified_numerical_result_stays_blocked(self):
        from tools.gaia_manager import empress_processing
        with tempfile.TemporaryDirectory() as directory:
            workspace = SimpleNamespace(store=SimpleNamespace(targets={'A'}))
            capture = {'status': 'ready', 'selection': {'rv_data': {'time': [1.]}},
                       'manifest_sha256': 'selection pin'}
            epoch = {'filed': {'identity': 'accepted'}, 'sha256': 'epoch pin'}
            with patch.object(adapter, 'validate_epoch', return_value=epoch), \
                    patch.object(adapter, '_workspace', return_value=workspace), \
                    patch.object(adapter, '_capture', return_value=(capture, {'review': {'flags': {}}})), \
                    patch.object(adapter, '_catalogue', return_value=({}, [], None)), \
                    patch.object(empress_processing, 'process_capture', return_value={
                        'status': 'processed', 'numerical_processing_verified': False}):
                result = adapter.prepare_target('A', Path(directory) / 'native.vot',
                        Path(directory) / 'exports', directory, '123')
                self.assertEqual(result['status'], 'blocked')
                self.assertIn('numerical processing is unverified', result['blockers'][0])
                self.assertNotIn('export_root', result)


if __name__ == '__main__':
    unittest.main()
