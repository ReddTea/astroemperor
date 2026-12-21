"""Portable runs, independent of the original data, scripts, and working directory."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import astroemperor as emp
from astroemperor.result_storage import save_joint, load_joint, storage_level
from test_vectorised import generate, peg_simulation
import test_joint_astrometry as joint


class ResultTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='moved results ')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_portable_storage_and_model_selection(self):
        sim = peg_simulation(planets=1)
        self.assertEqual(sim.result_storage, 'standard')
        sim.save_loc = str(self.root) + '/'
        sim.engine_config.update(setup=[3, 32, 40, 1], seed=1234, betas=[1., .3, 0.])
        sim.run_config.update(burnin=.5, thin=2)
        sim.cores__ = 1
        sim.switch_evidence = False
        sim.stellar_metallicity = .12
        sim.posterior_fit_method = None
        sim.run()
        sim.postprocess()
        original = Path(sim.saveplace)
        path = original / 'restore' / 'results.h5'
        self.assertTrue(path.exists())
        collection = emp.Collection(original)
        signal = collection.planets().iloc[0]
        self.assertEqual(signal.feh, .12)
        self.assertEqual(signal.mass_kind, 'minimum')
        self.assertGreater(signal.mass_mjup, 0)
        self.assertAlmostEqual(signal.period_days, np.median(sim.chain[0][:, 0]))
        self.assertTrue(np.isnan(signal.logZ))
        cold = sim.chain[0].copy()
        likes = sim.likes[0].copy()
        posts = sim.posts[0].copy()
        self.assertEqual(len(cold), 320)
        with patch('astroemperor.result_storage._save_sampler', side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                sim.save_results()
        np.testing.assert_array_equal(emp.restore(path).get_chain(), cold)
        moved = self.root / 'portable' / 'star' / 'run_3'
        dest = moved / 'k1' / 'restore'
        dest.mkdir(parents=True)
        shutil.copyfile(path, dest / 'results.h5')
        sim.result_storage = 'light'
        sim.save_results()
        light = emp.restore(original)
        self.assertFalse(light.has_chain)
        # Report bounds survive even without a retained chain, including derived orbits.
        from astroemperor.math_utils import hdi_of_samples
        self.assertTrue(any(p['derived'] for p in light.parameters))
        for p in light.parameters:
            if p.get('fixed') is None:
                self.assertEqual(len(p['q16_q84']), 2)
                self.assertEqual(len(p['hdi68']), 2)
        period = next(p for p in light.parameters if p['name'] == 'Period 1')
        np.testing.assert_allclose(period['q16_q84'], np.percentile(cold[:, 0], [16, 84]))
        np.testing.assert_allclose(period['hdi68'], hdi_of_samples(cold[:, 0], .6826894921370859))
        self.assertNotIn('corner', light.available_plots)
        with self.assertRaisesRegex(ValueError, 'No saved chain'):
            light.get_chain()
        light.plot('keplerian_model', planet=1, dpi=35)
        sim.result_storage = 'full'
        sim.save_results()
        sim._delete_backends()
        full = emp.restore(original)
        np.testing.assert_array_equal(full.get_chain(temperature=1), sim.chain[1])
        actual = full.estimate_evidence('ss')
        expected = sim.sampler.get_evidence_ss(discard=20, thin=2)
        np.testing.assert_allclose(actual, expected)
        sim.result_storage = 'standard'
        sim._delete_backends()
        self.assertFalse(list((original / 'restore' / 'backends').glob('*.h5')))
        shutil.rmtree(original.parent)
        result = emp.restore(self.root / 'portable')
        np.testing.assert_array_equal(result.get_chain(), cold)
        np.testing.assert_array_equal(result.get_log_like(), likes)
        np.testing.assert_array_equal(result.get_log_prob(), posts)
        self.assertEqual(result.metadata['initial_betas'], [1., .3, 0.])
        self.assertEqual(result.statistics['BIC'], sim.BIC)
        self.assertEqual(result.get_chain(burnin=0, thin=1, flat=False).shape[:2], (40, 32))
        self.assertEqual(result.metadata['orbits'][0][0], sim.ajuste[0])
        np.testing.assert_allclose(result.rv['RV'] - result.rv['model'], result.rv['residuals'])
        view = result.postprocess(burnin=.25, thin=3)
        np.testing.assert_allclose(view['mean'], result.get_chain().mean(axis=0))
        for option in ({'burnin': -1}, {'thin': 0}, {'temperature': -1}, {'burnin': 40}):
            with self.assertRaises(ValueError):
                result.get_chain(**option)
        with self.assertRaisesRegex(ValueError, 'all temperature'):
            result.estimate_evidence()
        for name in result.available_plots:
            options = {'parameters': result.free_names[:2]} if name == 'corner' else {}
            fig = result.plot(name, dpi=35, **options)
            self.assertTrue(fig.axes)
            self.assertTrue((moved / 'k1' / 'plots' / 'restored' / (name + '.png')).is_file())
        with h5py.File(dest / 'results.h5', 'r+') as f:
            f.attrs['schema_version'] = 99
        with self.assertRaisesRegex(ValueError, 'schema version'):
            emp.restore(moved)

    def test_legacy_and_ambiguous_paths(self):
        run = self.root / 'target' / 'run_3'
        for k in (0, 2, 10):
            folder = run / f'k{k}'
            (folder / 'tables').mkdir(parents=True)
            (folder / 'tables' / 'stats.dat').write_text(f'BIC \t{10 + k}\n')
            (folder / 'restore').mkdir()
            np.savetxt(folder / 'restore' / 'residuals.dat', np.ones((4, 10)))
        result = emp.restore(run)
        self.assertEqual(result.available_models, (0, 2, 10))
        self.assertEqual(result.k, 10)
        self.assertEqual(result.select_model(2).statistics['BIC'], 12)
        self.assertNotIn('rv', result.available_plots)
        with self.assertRaisesRegex(ValueError, 'No k1'):
            result.select_model(1)
        self.assertEqual(result.k, 2)
        self.assertEqual(emp.restore(run, k=0).k, 0)
        self.assertEqual(emp.restore(run / 'k2' / 'restore').k, 2)
        shutil.copytree(run, run.parent / 'run_4')
        with self.assertRaisesRegex(ValueError, 'Choose one run'):
            emp.restore(self.root)

    def test_cloak_chain_deletion_is_respected(self):
        sim = emp.Simulation()
        sim._cloak_managed_run = True
        self.assertEqual(storage_level(sim), 'light')
        sim.result_storage = 'full'
        with self.assertRaisesRegex(ValueError, 'delete_chains'):
            storage_level(sim)
        sim.result_storage = 'unknown'
        with self.assertRaisesRegex(ValueError, 'result_storage'):
            storage_level(sim)

    def test_joint_roundtrip_preserves_binned_gaia_and_hipparcos(self):
        fixture = joint.JointSimulationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.gaia.transit_id = np.arange(len(fixture.gaia.times)) // 3
        for mode in ('GDR4_HCAT', 'GDR4_HIAD', 'GDR4_ONLY'):
            with self.subTest(mode=mode):
                sim = fixture.simulation(mode)
                sim.keplerian_parameterisation = 1
                sim.load_data('target')
                sim.set_engine('reddemcee')
                model = sim.prepare_joint_model(1)
                runtime = generate(sim, self.root)
                original = runtime['joint_astrometry']
                theta = np.array([p.fixed if p.fixed is not None else
                                  (0. if p.name == 'Offset PLX' else np.mean(p.limits))
                                  for block in model for p in block])
                with h5py.File(self.root / 'example.h5', 'w') as f:
                    save_joint(f, original, theta)
                    restored, physical = load_joint(f)
                for key, likelihood in original.components(theta).items():
                    self.assertTrue(np.isfinite(likelihood))
                    self.assertAlmostEqual(restored.components(physical)[key], likelihood)
                np.testing.assert_allclose(restored.terms['Gaia DR4'].jitter_kernel,
                                           original.terms['Gaia DR4'].jitter_kernel)
