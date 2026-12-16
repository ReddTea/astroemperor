"""Reloading a generated model must preserve its streamed posterior samples."""
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import reddemcee

from astroemperor import Simulation


class StreamedBackendImportTests(unittest.TestCase):
    def test_generated_backend_import_preserves_real_samples_and_last_state(self):
        with tempfile.TemporaryDirectory() as directory:
            sim = Simulation()
            sim.set_engine('reddemcee')
            sim.backend_name = 'streamed'
            sim.saveplace = directory
            (Path(directory) / 'restore' / 'backends').mkdir(parents=True)
            code = io.StringIO()
            sim._set_backends(code)
            source = code.getvalue()
            settings = dict(ntemps=2, nwalkers=8, ndim=2)
            execution = dict(settings, __name__='__main__')
            exec(source, execution)
            backend = execution['my_backend']

            def likelihood(theta):
                return -.5 * np.sum(np.asarray(theta)**2, axis=-1)

            def prior(theta):
                return np.zeros(np.asarray(theta).shape[:-1])

            sampler = reddemcee.PTSampler(8, 2, likelihood, prior,
                                         ntemps=2, backend=backend, vectorise=True)
            coordinates = np.random.default_rng(400).normal(size=(2, 8, 2))
            sampler.run_mcmc(coordinates, nsweeps=8, nsteps=1, progress=False)
            chain = backend.get_chain().copy()
            last = backend.get_last_sample()
            self.assertEqual(backend.iteration, 8)

            # Emperor imports the same generated script after the subprocess
            # exits. Before the guard this emptied parent and child HDF files.
            imported = dict(settings, __name__='_astroemperor_generated_test')
            exec(source, imported)
            reopened = imported['my_backend']
            self.assertEqual(reopened.iteration, 8)
            np.testing.assert_array_equal(reopened.get_chain(), chain)
            for temperature in range(2):
                np.testing.assert_array_equal(reopened.get_last_sample()[temperature].coords,
                                              last[temperature].coords)

            restored_sampler = reddemcee.PTSampler(8, 2, likelihood, prior,
                                                   ntemps=2, backend=reopened, vectorise=True)
            np.testing.assert_array_equal(restored_sampler.get_chain(), chain)
            self.assertEqual(restored_sampler.backend.iteration, 8)

    def test_backend_cleanup_respects_retention_and_other_files(self):
        with tempfile.TemporaryDirectory(prefix='emperor backend ') as directory:
            sim = Simulation()
            sim.set_engine('reddemcee')
            sim.engine_config['setup'] = [2, 32, 1, 1]
            sim.saveplace = directory
            sim.backend_name = 'model'
            folder = Path(directory) / 'restore' / 'backends'
            folder.mkdir(parents=True)
            for name in ('model.h5', 'model_0.h5', 'model_1.h5', 'other.h5'):
                (folder / name).touch()
            sim.save_backends = True
            sim._delete_backends()
            self.assertEqual(len(list(folder.iterdir())), 4)
            sim.save_backends = False
            sim._delete_backends()
            self.assertEqual(list(folder.iterdir()), [folder / 'other.h5'])

    def test_dynesty_still_exports_results_with_streaming_default(self):
        from types import SimpleNamespace

        sim = Simulation()
        sim.engine__ = SimpleNamespace(__name__='dynesty')
        sim.backend_name = 'nested'
        sim.saveplace = '.'
        code = io.StringIO()
        sim._save_backend(code)
        self.assertIn('nested.pkl', code.getvalue())
        self.assertIn('pickle.dump(sampler.results', code.getvalue())

    def test_in_memory_backend_generation_is_unchanged(self):
        sim = Simulation()
        sim.set_engine('reddemcee')
        sim.backend_bool = False
        sim.backend_name = 'in_memory'
        code = io.StringIO()
        sim._set_backends(code)
        namespace = dict(__name__='_astroemperor_generated_test')
        exec(code.getvalue(), namespace)
        self.assertIsNone(namespace['my_backend'])


if __name__ == '__main__':
    unittest.main()
