"""Completed-run cleanup is exact, bounded, and preserves scientific results."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from astroemperor.cloak.run_cleanup import cleanup_run_chains


class CloakRunCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / 'outputs' / 'run_2' / 'k1'
        self.run.mkdir(parents=True)
        self.sim = SimpleNamespace(
            delete_chains_after_run=True, saveplace=str(self.run),
            save_loc=str(self.root / 'outputs'), backend_name='HIP123_run_2',
            engine__=SimpleNamespace(__name__='reddemcee'),
            engine_config={'setup': [2, 8, 10, 1]},
            chain=['in-memory-chain'], likes=['in-memory-likes'],
            posts=['in-memory-posts'], extra_chains=['derived-samples'])

    def write(self, relative, content='keep', base=None):
        path = (base or self.run) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_deletes_exact_current_backend_and_chain_files_only(self):
        removed = [self.write('restore/backends/HIP123_run_2.h5'),
                   self.write('restore/backends/HIP123_run_2_0.h5'),
                   self.write('restore/backends/HIP123_run_2_1.h5'),
                   self.write('samples/chains/chain_0.dat'),
                   self.write('samples/chains/derived_chain.dat')]
        preserved = [self.write('restore/backends/HIP123_run_2_2.h5'),
                     self.write('restore/backends/HIP123_run_20.h5'),
                     self.write('restore/backends/HIP123_run_2.pkl'),
                     self.write('restore/backends/other.h5'),
                     self.write('samples/posteriors/posteriors.dat'),
                     self.write('samples/likelihoods/likelihoods.dat'),
                     self.write('samples/chains/nested/chain.dat'),
                     self.write('tables/chain_summary.dat'),
                     self.write('plots/posteriors/chains/chain.png'),
                     self.write('diagnostics/fit_result.json'),
                     self.write('best_fit.dat')]
        audit = cleanup_run_chains(self.sim)
        self.assertEqual(audit['status'], 'completed')
        self.assertEqual(set(audit['deleted']), {str(path.resolve()) for path in removed})
        self.assertTrue(all(not path.exists() for path in removed))
        self.assertTrue(all(path.read_text() == 'keep' for path in preserved))
        self.assertEqual(self.sim.chain, ['in-memory-chain'])
        self.assertEqual(self.sim.likes, ['in-memory-likes'])
        self.assertEqual(self.sim.posts, ['in-memory-posts'])
        self.assertEqual(self.sim.extra_chains, ['derived-samples'])

    def test_preserves_sibling_parent_and_input_run_files(self):
        preserved = [self.write('restore/backends/HIP123_run_2.h5', base=self.run.parent),
                     self.write('run_1/k1/restore/backends/HIP123_run_2.h5',
                                base=self.root / 'outputs'),
                     self.write('datafiles/HIP123/RV/observations.vels', base=self.root)]
        removed = self.write('restore/backends/HIP123_run_2.h5')
        cleanup_run_chains(self.sim)
        self.assertFalse(removed.exists())
        self.assertTrue(all(path.read_text() == 'keep' for path in preserved))

    def test_dynesty_removes_only_exact_pickle_backend_and_chain_files(self):
        self.sim.engine__.__name__ = 'dynesty'
        self.sim.engine_config = {'name': 'dynesty'}
        removed = self.write('restore/backends/HIP123_run_2.pkl')
        preserved = [self.write('restore/backends/HIP123_run_20.pkl'),
                     self.write('restore/backends/HIP123_run_2.h5')]
        cleanup_run_chains(self.sim)
        self.assertFalse(removed.exists())
        self.assertTrue(all(path.exists() for path in preserved))

    def test_numpy_sampler_setup_cleans_all_configured_temperature_backends(self):
        self.sim.engine_config['setup'] = np.array([3, 8, 10, 1])
        removed = [self.write(f'restore/backends/HIP123_run_2_{temperature}.h5')
                   for temperature in range(3)]
        preserved = self.write('restore/backends/HIP123_run_2_3.h5')
        cleanup_run_chains(self.sim)
        self.assertTrue(all(not path.exists() for path in removed))
        self.assertTrue(preserved.exists())

    def test_unknown_engine_preserves_backend_but_cleans_owned_chain_files(self):
        self.sim.engine__.__name__ = 'unknown_sampler'
        backend = self.write('restore/backends/HIP123_run_2.h5')
        chain = self.write('samples/chains/chain.dat')
        audit = cleanup_run_chains(self.sim)
        self.assertTrue(backend.exists())
        self.assertFalse(chain.exists())
        self.assertTrue(any(item['reason'] == 'unsupported_backend_engine:unknown_sampler'
                            for item in audit['skipped']))

    def test_disabled_or_blank_run_is_a_noop(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        self.sim.delete_chains_after_run = False
        self.assertEqual(cleanup_run_chains(self.sim)['reason'], 'disabled')
        self.sim.delete_chains_after_run = True
        for value in (None, '', '  '):
            with self.subTest(saveplace=value):
                self.sim.saveplace = value
                self.assertEqual(cleanup_run_chains(self.sim)['reason'], 'run_directory_unavailable')
        self.assertTrue(backend.exists())

    def test_run_outside_configured_output_root_is_refused_before_deletion(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        self.sim.save_loc = str(self.root / 'different_outputs')
        with self.assertRaisesRegex(ValueError, 'outside'):
            cleanup_run_chains(self.sim)
        self.assertTrue(backend.exists())

    def test_blank_output_root_still_cleans_only_exact_current_run(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        self.sim.save_loc = ''
        cleanup_run_chains(self.sim)
        self.assertFalse(backend.exists())

    def test_symlink_run_directory_is_refused(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        alias = self.root / 'run_alias'
        alias.symlink_to(self.run, target_is_directory=True)
        self.sim.saveplace = str(alias)
        with self.assertRaisesRegex(ValueError, 'symlink directory'):
            cleanup_run_chains(self.sim)
        self.assertTrue(backend.exists())

    def test_symlink_run_parent_pointing_to_sibling_within_output_root_is_refused(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        alias = self.root / 'outputs' / 'run_alias'
        alias.symlink_to(self.run.parent, target_is_directory=True)
        self.sim.saveplace = str(alias / 'k1')
        with self.assertRaisesRegex(ValueError, 'symlink directory'):
            cleanup_run_chains(self.sim)
        self.assertTrue(backend.exists())

    def test_symlink_parent_pointing_to_output_root_itself_is_refused(self):
        backend = self.write('restore/backends/HIP123_run_2.h5')
        alias = self.root / 'outputs' / 'root_alias'
        alias.symlink_to(self.root / 'outputs', target_is_directory=True)
        self.sim.saveplace = str(alias / 'run_2' / 'k1')
        with self.assertRaisesRegex(ValueError, 'symlink directory'):
            cleanup_run_chains(self.sim)
        self.assertTrue(backend.exists())

    def test_symlink_output_subdirectories_are_refused_before_any_deletion(self):
        for relative in ('restore', 'restore/backends', 'samples', 'samples/chains'):
            with self.subTest(directory=relative), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run = root / 'run'
                run.mkdir()
                target = root / 'external'
                target.mkdir()
                directory = run / relative
                directory.parent.mkdir(parents=True, exist_ok=True)
                directory.symlink_to(target, target_is_directory=True)
                sim = SimpleNamespace(**vars(self.sim))
                sim.saveplace, sim.save_loc = str(run), str(root)
                preserved = target / 'HIP123_run_2.h5'
                preserved.write_text('external')
                with self.assertRaisesRegex(ValueError, 'symlink directory'):
                    cleanup_run_chains(sim)
                self.assertEqual(preserved.read_text(), 'external')

    def test_symlink_chain_or_backend_files_are_preserved(self):
        outside = self.write('external.h5', base=self.root)
        paths = [self.run / 'restore/backends/HIP123_run_2.h5',
                 self.run / 'samples/chains/external.dat']
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(outside)
        audit = cleanup_run_chains(self.sim)
        self.assertEqual(audit['deleted'], [])
        self.assertTrue(all(path.is_symlink() for path in paths))
        self.assertEqual(outside.read_text(), 'keep')

    def test_backend_basename_escape_is_refused_before_chain_deletion(self):
        chain = self.write('samples/chains/chain.dat')
        for name in ('../other_run', '/tmp/other_run', 'parent\\other_run', '..', ''):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'exact backend basename'):
                self.sim.backend_name = name
                cleanup_run_chains(self.sim)
        self.assertTrue(chain.exists())

    def test_missing_backend_name_still_cleans_current_chain_directory(self):
        self.sim.backend_name = None
        chain = self.write('samples/chains/chain.dat')
        cleanup_run_chains(self.sim)
        self.assertFalse(chain.exists())

    def test_invalid_temperature_count_is_refused_before_chain_deletion(self):
        chain = self.write('samples/chains/chain.dat')
        self.sim.engine_config['setup'][0] = -1
        with self.assertRaisesRegex(ValueError, 'temperature count'):
            cleanup_run_chains(self.sim)
        self.assertTrue(chain.exists())

    def test_cleanup_is_idempotent(self):
        self.write('restore/backends/HIP123_run_2.h5')
        cleanup_run_chains(self.sim)
        audit = cleanup_run_chains(self.sim)
        self.assertEqual(audit['status'], 'completed')
        self.assertEqual(audit['deleted'], [])


if __name__ == '__main__':
    unittest.main()
