"""Generated execution modes and seeded fresh-run reproducibility."""

import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import reddemcee

from gp_3sho_case import working_directory
from test_vectorised import generate, peg_simulation


class ReddemceeExecutionOptionsTests(unittest.TestCase):
    def test_likelihood_only_import_maps_rv_and_skips_sampler(self):
        import runpy

        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            sim.backend_bool = True
            sim.engine_config.update(vectorise_workers=2, seed=42)
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim._prepare_run()
                sim.write_script()
                script = str(sim._temp_script_path())
                worker = runpy.run_path(script, run_name='__mp_main__')
                self.assertFalse(any(name in worker for name in
                                     ('p1', 'sampler', 'my_backend', 'my_prior', 'pd', 'reddemcee')))
                self.assertIsInstance(worker['X_'], np.memmap)
                self.assertFalse(worker['X_'].flags.writeable)
                self.assertFalse(list(Path(directory).rglob('*.h5')))
                main = runpy.run_path(script, run_name='reloaded_model')
                batch = np.asarray(main['p1'])[0]
                np.testing.assert_array_equal(worker['my_likelihood'](batch),
                                              main['my_likelihood'](batch))

    def test_vectorised_workers_leave_hdf_writer_to_sampler(self):
        from reddemcee.hdf import PTHDFBackend

        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            sim.backend_bool = True
            sim.engine_config.update(
                setup=[3, 32, 4, 1], betas=[1., .3, 0.], seed=42,
                vectorise=True, batch_temperatures=True, vectorise_workers=2)
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim.run()
            self.assertIsInstance(sim.sampler.backend, PTHDFBackend)
            self.assertEqual(sim.sampler.backend.iteration, 4)
            self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())

    def test_weighted_moves_reach_script_and_reloaded_sampler(self):
        from reddemcee.moves import DifferentialEvolutionMove, StretchMove

        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            sim.engine_config.update(
                setup=[3, 32, 4, 1], betas=[1., .3, 0.], seed=42, batch_temperatures=False,
                moves=[{'name': 'stretch', 'a': 1.6, 'weight': 2}, {'name': 'de', 'weight': 3}])
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim.run()
            for sampler in (sim.sampler, sim._temp_model_module.sampler):
                self.assertEqual([type(m) for m in sampler._moves],
                                 [StretchMove, DifferentialEvolutionMove])
                self.assertEqual(sampler._moves[0].a, 1.6)
                np.testing.assert_allclose(sampler._weights, [.4, .6])
            self.assertEqual(sim.sampler.get_tsw().shape, (4, 2))
            self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())

    def test_batched_snooker_reaches_generated_and_reloaded_sampler(self):
        from reddemcee.moves import DESnookerMove

        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            sim.engine_config.update(
                setup=[3, 32, 4, 1], betas=[1., .3, 0.], seed=42,
                vectorise=True, batch_temperatures=True,
                moves=[{'name': 'stretch'}, {'name': 'de'},
                       {'name': 'snooker', 'gammas': 1.5, 'weight': 2}])
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim.run()
            for sampler in (sim.sampler, sim._temp_model_module.sampler):
                self.assertIsInstance(sampler._moves[2], DESnookerMove)
                self.assertEqual(sampler._moves[2].gammas, 1.5)
                np.testing.assert_allclose(sampler._weights, [.25, .25, .5])
            self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())

    def test_bad_move_settings_are_rejected_before_launch(self):
        sim = peg_simulation()
        for specs in ([], [{'name': 'unknown'}], [{'name': 'de', 'weight': -1}],
                      [{'name': 'stretch', 'weight': np.nan}]):
            sim.engine_config['moves'] = specs
            with self.subTest(moves=specs), self.assertRaises(ValueError):
                sim._reddemcee_sampler_options()

    def test_new_simulation_defaults(self):
        from astroemperor import Simulation

        sim = Simulation()
        self.assertTrue(sim.backend_bool)
        self.assertFalse(sim.save_backends)
        self.assertTrue(sim.gdr4_transit_binning)
        self.assertFalse(sim.plot_histograms['plot'])
        sim.set_engine('reddemcee')
        options = sim._reddemcee_sampler_options()
        for key, expected in dict(vectorise=True, batch_temperatures=True,
                                  jit=False, vectorise_workers=1).items():
            self.assertEqual(sim.engine_config[key], expected)
            self.assertEqual(options[key], expected)

    def test_scalar_and_legacy_options(self):
        sim = peg_simulation(False)
        for key, default in (('batch_temperatures', False), ('jit', False), ('seed', None),
                             ('vectorise_workers', 1)):
            self.assertIs(sim.engine_config[key], default)
            self.assertIs(sim._reddemcee_sampler_options()[key], default)
            # Older saved configurations need not contain the new options.
            del sim.engine_config[key]
            self.assertIs(sim._reddemcee_sampler_options()[key], default)

    def test_vectorised_workers_reach_generated_sampler_without_scalar_pool(self):
        sim = peg_simulation()
        sim.engine_config.update(vectorise=True, vectorise_workers=8)
        stream = io.StringIO()
        sim._set_multiprocessing(stream)
        sim._set_sampler_reddemcee(stream)
        runtime = dict(np=np, reddemcee=reddemcee, nwalkers=32, ndim=7, ntemps=2,
                       my_likelihood=np.sum, my_prior=np.sum, my_backend=None,
                       betas=[1., 0.])
        exec(stream.getvalue(), runtime)
        self.assertIsNone(runtime['sampler'].pool)
        self.assertEqual(runtime['sampler'].vectorise_workers, 8)

    def test_seeded_initialization_is_private_and_repeatable(self):
        sim = peg_simulation()
        sim.engine_config['seed'] = 1234
        sim.temp_script = '<seeded initialization test>'
        with tempfile.TemporaryDirectory() as directory:
            runtime = generate(sim, directory, priors=True)
            runtime.update(ntemps=2, nwalkers=32, ndim=sim.model.ndim__)
            source = io.StringIO()
            sim._set_pos0(source)
            before = np.random.get_state()
            exec(source.getvalue(), runtime)
            first = runtime['p1'].copy()
            exec(source.getvalue(), runtime)
            np.testing.assert_array_equal(runtime['p1'], first)
            after = np.random.get_state()
            for actual, expected in zip(after, before):
                np.testing.assert_array_equal(actual, expected)

            sim.engine_config['seed'] = 4321
            source = io.StringIO()
            sim._set_pos0(source)
            exec(source.getvalue(), runtime)
            self.assertFalse(np.array_equal(runtime['p1'], first))

    def test_seeded_derived_orbits_and_mixtures_are_repeatable(self):
        import test_joint_astrometry as joint

        fixture = joint.JointSimulationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        with contextlib.redirect_stdout(io.StringIO()):
            gaia = fixture.simulation('GDR4_ONLY')
            gaia.set_engine('reddemcee')
            gaia.load_data('target')
            gaia.starmass, gaia.starmass_err = 1.0, .05
            gaia.prepare_joint_model(1)

        for sim in (peg_simulation(), gaia):
            with self.subTest(joint=bool(sim._joint_settings)):
                # Hold the fitted chain fixed to isolate postprocessing draws.
                free = [p for block in sim.model for p in block[block.C_]]
                for p in free:
                    p.value = np.mean(p.limits)
                centre = np.array([p.value for p in free])
                sim.chain = [centre + np.random.default_rng(11).normal(
                    0, .001, (128, len(free)))]
                sim.best_loc_post = sim.best_loc_like = 0
                sim.engine_config['seed'] = 0
                before = np.random.get_state()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    def derived():
                        sim._set_additional_parameters()
                        sim._set_gaussian_mixtures(sim.chain[0], sim.extra_chains)
                        return [*sim.extra_chains, *(p.GM_parameter.means_ for p in free)]

                    first, second = derived(), derived()
                self.assertEqual(len(first), 2 + len(free))
                for actual, expected in zip(second, first):
                    np.testing.assert_array_equal(actual, expected)
                for actual, expected in zip(np.random.get_state(), before):
                    np.testing.assert_array_equal(actual, expected)
                sim.engine_config['seed'] = 1
                sim._set_additional_parameters()
                for actual, previous in zip(sim.extra_chains, first[:2]):
                    self.assertFalse(np.array_equal(actual, previous))

    def test_incompatible_execution_options_raise_reddemcee_errors(self):
        for settings, message in (
                ({'vectorise': False, 'batch_temperatures': True},
                 'requires vectorise=True'),
                ({'jit': True, 'batch_temperatures': False},
                 'requires batch_temperatures=True')):
            with self.subTest(settings=settings):
                sim = peg_simulation()
                sim.engine_config.update(settings)
                with self.assertRaisesRegex(ValueError, message):
                    reddemcee.PTSampler(32, 7, lambda x: 0., lambda x: 0.,
                                        betas=[1., 0.],
                                        **sim._reddemcee_sampler_options())

    def _run_seeded(self, backend, jit):
        with tempfile.TemporaryDirectory(prefix='emperor seeded ') as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            sim.backend_bool = backend
            sim.engine_config.update(setup=[2, 32, 3, 1], betas=[1., 0.],
                                     batch_temperatures=True, jit=jit, seed=1234)
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim.run()
            self.assertTrue(sim.sampler.vectorise)
            self.assertTrue(sim.sampler.batch_temperatures)
            self.assertIs(sim.sampler.jit, jit)
            self.assertTrue(sim.sampler.backend.seeded)
            self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())
            script = sim._temp_script_path().read_text()
            self.assertIn("'batch_temperatures': True", script)
            self.assertIn(f"'jit': {jit}", script)
            self.assertIn("'seed': 1234", script)
            initial = sim._temp_model_module.p1.copy()
            chain = sim.sampler.get_chain().copy()
            checkpoint_rng = sim.sampler.backend.random_state
            self.assertIsNotNone(checkpoint_rng)
            # Reloading with another configured seed must use the checkpoint.
            sim.engine_config['seed'] = 4321
            sim._load_sampler_reddemcee()
            self.assertTrue(sim.sampler.backend.seeded)
            for actual, expected in zip(sim.sampler._random.get_state(), checkpoint_rng):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(chain.shape, (2, 3, 32, 7))
            self.assertTrue((Path(sim.saveplace) / 'restore/backends' /
                             (sim.backend_name + '.h5')).is_file())
            return initial, chain

    def test_batched_seeded_runs_sample_reload_and_repeat_in_ram_and_hdf(self):
        for backend in (False, True):
            with self.subTest(backend=backend):
                first = self._run_seeded(backend, jit=False)
                second = self._run_seeded(backend, jit=False)
                for actual, expected in zip(second, first):
                    np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(importlib.util.find_spec('numba'), 'optional Numba unavailable')
    def test_sampler_jit_runs_and_reloads_with_seed(self):
        first = self._run_seeded(False, jit=True)
        second = self._run_seeded(False, jit=True)
        for actual, expected in zip(second, first):
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
