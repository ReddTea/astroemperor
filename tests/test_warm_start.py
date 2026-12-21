"""Tempered starts must preserve joint samples, not just their marginals."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import astroemperor as emp
from astroemperor.warm_start import _matching_rows, prepare_start, resize_ladder
from test_vectorised import DATA, peg_simulation


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='warm start ')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def simulation(self, planets=1, vectorise=True):
        sim = peg_simulation(vectorise, planets=planets)
        sim.save_loc = str(self.root) + '/'
        sim.engine_config.update(seed=42, betas=[1., .3, 0.], setup=[3, 32, 12, 1])
        sim.multiprocess_method = 0
        sim.cores__ = 1
        return sim

    def test_autorun_matches_every_coordinate_after_cleanup(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = emp.Simulation()
            self.assertEqual(sim.initialisation, 'tempered')
            self.assertTrue(sim.inherit_betas)
            sim.read_loc = str(DATA.parent) + '/'
            sim.load_data('51PEG')
            sim.set_engine('reddemcee')
            sim.engine_config.update(seed=42, betas=[1., .3, 0.], setup=[3, 32, 40, 1], progress=False)
            sim.save_loc = str(self.root) + '/'
            sim.cores__ = 1
            sim.switch_evidence = False
            sim.posterior_fit_method = None
            sim.constrain['method'] = 'None'
            sim.result_storage = 'light'
            sim.add_condition(['Period 1', 'init_pos', [4.1, 4.3]])
            for plot in sim.plot_all_list:
                plot['plot'] = False
            sim.autorun(0, 1)
        run = Path(sim.saveplace).parent
        first = emp.restore(run, k=0)
        second = emp.restore(run, k=1)
        self.assertFalse(first.has_chain)
        self.assertFalse(list(run.glob('k*/restore/backends/*.h5')))
        self.assertTrue(sim.ensemble_path.is_file())
        self.assertEqual(second.metadata['settings']['initialisation'], 'tempered')
        with np.load(first.saveplace / 'restore/ensemble.npz') as data:
            start = sim._temp_model_module.p1
            np.testing.assert_array_equal(second.metadata['initial_betas'], data['betas'])
            np.testing.assert_array_equal(start[:, :, -2:], data['coords'])
            self.assertTrue(np.all((start[:, :, 0] >= 4.1) & (start[:, :, 0] <= 4.3)))
            self.assertEqual(data['coords'].shape, (3, 32, 2))
        sim = self.simulation(planets=0).warm_start(first)
        self.assertEqual(sim._warm_start_path, first.saveplace / 'restore/ensemble.npz')
        sim.warm_start(run)
        self.assertEqual(sim._warm_start_path, second.saveplace / 'restore/ensemble.npz')

    def test_portable_restore_and_independent_beta_switch(self):
        source = self.simulation(planets=0)
        source.backend_bool = False
        source.inherit_betas = False
        source.result_storage = 'none'
        with contextlib.redirect_stdout(io.StringIO()):
            source.run()
        self.assertEqual(source.engine_config['betas'], [1., .3, 0.])
        last = source.sampler.get_last_sample()
        final = np.stack([t.coords for t in last])
        with np.load(source.ensemble_path) as data:
            np.testing.assert_array_equal(data['coords'], final)
            np.testing.assert_array_equal(data['betas'], last.betas)
            self.assertEqual(len(json.loads(str(data['metadata']))['keys']), 2)
        source._delete_backends()
        saved = self.root / 'moved.npz'
        shutil.move(source.ensemble_path, saved)
        with self.assertRaisesRegex(FileNotFoundError, 'cold chain'):
            source.warm_start(source.saveplace)
        for vectorise in (True, False):
            sim = self.simulation(vectorise=vectorise).warm_start(saved)
            sim.inherit_betas = False
            sim.engine_config.update(setup=[4, 32, 5, 1], betas=[1., .95, .3, 0.])
            with contextlib.redirect_stdout(io.StringIO()):
                sim._prepare_run()
                sim.write_script()
                sim._load_script_models()
            start = sim._temp_model_module.p1
            np.testing.assert_array_equal(start[:, :, -2:], final[[0, 0, 1, 2]])
            self.assertEqual(sim._initial_betas, [1., .95, .3, 0.])
            sim.instrument_names_RV = ['other']
            with self.assertRaisesRegex(ValueError, 'Incompatible'):
                prepare_start(sim)

    def test_ladder_resize_and_joint_resampling(self):
        old = np.array([1., .1, .01, 0.])
        np.testing.assert_array_equal(resize_ladder(old, 4), old)
        new = resize_ladder(old, 6)
        np.testing.assert_allclose(new, [1., np.sqrt(.1), .1, np.sqrt(.001), .01, 0.])
        np.testing.assert_allclose(resize_ladder([1., 0.], 3), [1., .5, 0.])
        for bad in ([1., 0., .1], [1., .2, .2], [1., np.nan], [1., -1.]):
            with self.assertRaisesRegex(ValueError, 'ladder'):
                resize_ladder(bad, 5)
        coords = np.arange(4 * 12 * 3).reshape(4, 12, 3)
        for n in (5, 24):
            rows = _matching_rows(old, np.array([1., .02, 0.]), coords, n, 123)
            np.testing.assert_array_equal(rows, _matching_rows(old, [1., .02, 0.], coords, n, 123))
            for picked, pool in zip(rows, coords[[0, 2, 3]]):
                self.assertEqual(len(set(map(tuple, picked))), min(n, 12))
                self.assertLessEqual(set(map(tuple, picked)), set(map(tuple, pool)))

    def test_recheck_prior_replaces_only_invalid_walkers(self):
        sim = self.simulation()
        path = self.root / 'rows.npy'
        shared = np.full((3, 32, 1), .3)
        shared[1, 4] = 20.
        np.save(path, shared)
        sim._tempered_start = [5], str(path)
        sim.temp_script = 'test'
        for vectorise in (False, True):
            sim.engine_config['vectorise'] = vectorise
            stream = io.StringIO()
            sim._set_pos0(stream)
            ctx = dict(np=np, ntemps=3, nwalkers=32, ndim=7,
                       my_prior=lambda x: np.where(np.abs(x[..., 5]) <= 10., 0., -np.inf))
            exec(stream.getvalue(), ctx)
            offset = ctx['p1'][:, :, 5]
            self.assertLessEqual(abs(offset[1, 4]), 10.)
            self.assertEqual(np.count_nonzero(offset != .3), 1)

    def test_settings(self):
        sim = self.simulation()
        for mode in ('random', 'smart', 'tempered'):
            sim.initialisation = mode
            prepare_start(sim)
            self.assertIsNone(sim._tempered_start)
        sim.initialisation = 'typo'
        with self.assertRaisesRegex(ValueError, 'initialisation'):
            prepare_start(sim)
        sim.initialisation = 'tempered'
        sim.inherit_betas = 'no'
        with self.assertRaisesRegex(ValueError, 'inherit_betas'):
            prepare_start(sim)
