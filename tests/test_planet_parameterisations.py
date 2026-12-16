"""Equivalent RV and sky predictions across sampled Keplerian coordinates."""
import contextlib
import importlib.util
import io
import tempfile
import unittest

import numpy as np

import test_joint_astrometry as joint
from test_vectorised import generate, peg_simulation


class ParameterisationTests(unittest.TestCase):
    def setUp(self):
        self.case = joint.JointSimulationTests()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def build(self, mode, codes, backend='numpy', fix_amplitude=True):
        with contextlib.redirect_stdout(io.StringIO()):
            if mode == 'RV':
                sim = peg_simulation(planets=0)
            else:
                sim = self.case.simulation(mode)
                sim.set_engine('reddemcee')
                sim.engine_config['vectorise'] = True
                sim.astrometry_backend = backend
                sim.load_data('target')
            sim.keplerian_parameterisation = codes
            if fix_amplitude:
                sim.add_condition(['Amplitude 1', 'fixed', 53.])
            else:
                sim.add_condition(['Jitter 1', 'fixed', .5])
            if mode == 'RV':
                sim.add_keplerian()
                sim.add_keplerian()
                sim.apply_conditions()
                sim.update_model()
            else:
                sim.prepare_joint_model(2)
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            runtime = generate(sim, directory.name, priors=True)
        return sim, runtime

    def test_mixed_orbits_match_direct_coordinates(self):
        modes = [(mode, 'numpy') for mode in ('RV', 'GDR4_ONLY', 'GDR4_HCAT', 'GDR4_HIAD')]
        if importlib.util.find_spec('numba'):
            modes.append(('GDR4_HCAT', 'numba'))
        for mode, backend in modes:
            with self.subTest(mode=mode, backend=backend):
                sim, mixed = self.build(mode, [1, 3], backend)
                _, direct = self.build(mode, 0, backend)
                first, second = list(sim.model)[:2]
                self.assertEqual([first.parameterisation, second.parameterisation], [1, 3])
                self.assertEqual([first[3].name, first[4].name, second[2].name],
                                 ['Ecc_sin 1', 'Ecc_cos 1', 'T_0 2'])
                row = [np.mean(p.limits) for b in sim.model for p in b[b.C_]]
                points = np.tile(row, (4, 1))
                omega = np.array([0., .9, 3.9, 5.7])
                ecc = np.array([0., .1, .4, .7])
                points[:, first[0].cpointer] = 4.25
                points[:, first[3].cpointer] = np.sqrt(ecc) * np.sin(omega)
                points[:, first[4].cpointer] = np.sqrt(ecc) * np.cos(omega)
                points[:, second[0].cpointer] = 32.
                points[:, second[1].cpointer] = 11.
                points[:, second[2].cpointer] = [-6., -2., 0., 4.]
                canonical = points.copy()
                canonical[:, first[3].cpointer] = ecc
                canonical[:, first[4].cpointer] = omega
                canonical[:, second[2].cpointer] = [3*np.pi/8, np.pi/8, 0., 7*np.pi/4]
                before = points.copy()
                prior = mixed['my_prior'](points)
                self.assertTrue(np.isfinite(prior).all())
                np.testing.assert_allclose(prior, [mixed['my_prior'](p) for p in points])
                bad = points[0].copy()
                bad[[first[3].cpointer, first[4].cpointer]] = .9
                self.assertEqual(mixed['my_prior'](bad), -np.inf)
                np.testing.assert_allclose(mixed['RVModel'](points)[0], direct['RVModel'](canonical)[0],
                                           rtol=1e-10, atol=1e-8)
                for key in (['my_likelihood'] if mode == 'RV' else ['my_likelihood', 'loglike_AM_vectorised']):
                    expected = direct[key](canonical)
                    self.assertTrue(np.isfinite(expected).all())
                    np.testing.assert_allclose(mixed[key](points), expected, rtol=2e-10, atol=1e-6)
                    np.testing.assert_allclose([mixed[key](p) for p in points], expected,
                                               rtol=2e-10, atol=1e-6)
                np.testing.assert_array_equal(points, before)

                # A circular sample must not erase the other longitudes.
                sim.chain = [points]
                sim.best_loc_like = sim.best_loc_post = 1
                for block in sim.model:
                    for p in block[block.C_]:
                        p.value = points[1, p.cpointer]
                sim._set_additional_parameters()
                np.testing.assert_allclose(sim.extra_chains[0], ecc)
                np.testing.assert_allclose(sim.extra_chains[1], omega)

    def test_single_code_and_short_list(self):
        for code in (1, 3):
            sim, _ = self.build('GDR4_ONLY', code)
            self.assertEqual([b.parameterisation for b in list(sim.model)[:2]], [code, code])
        sim = peg_simulation(planets=0)
        sim.keplerian_parameterisation = [1]
        sim.add_keplerian()
        with self.assertRaisesRegex(ValueError, 'planet 2'):
            sim.add_keplerian()
        self.assertEqual(sim.kplanets__, 1)

    def test_remaining_mixed_orbits_and_derived_chains(self):
        modes = [(mode, 'numpy') for mode in ('RV', 'GDR4_ONLY', 'GDR4_HCAT', 'GDR4_HIAD')]
        if importlib.util.find_spec('numba'):
            modes.append(('GDR4_HIAD', 'numba'))
        for mode, backend in modes:
            ref, direct = self.build(mode, 0, backend, fix_amplitude=False)
            row = [np.mean(p.limits) for b in ref.model for p in b[b.C_]]
            canonical = np.tile(row, (3, 1))
            for i, block in enumerate(list(ref.model)[:2]):
                ix = [p.cpointer for p in block[:5]]
                canonical[:, ix] = [[4.25, 5., .7, .16, 4.2],
                                    [4.5, 7., 5.6, .05, 2.3],
                                    [4.7, 6., 2.5, 0., 0.]]
                canonical[:, ix[0]] *= 1 + 2*i
            for codes in ([2, 4], [5, 6], [7, 2]):
                with self.subTest(mode=mode, backend=backend, codes=codes):
                    sim, runtime = self.build(mode, codes, backend, fix_amplitude=False)
                    points = canonical.copy()
                    expected_derived = {}
                    for i, block in enumerate(list(sim.model)[:2], 1):
                        code = codes[i-1]
                        ix = [p.cpointer for p in block[:5]]
                        period, amp, phase, ecc, omega = canonical[:, ix].T
                        if code in (2, 6, 7):
                            points[:, ix[0]] = np.log(period)
                            expected_derived[f'Period {i}'] = period
                        if code == 2:
                            points[:, ix[1]] = np.sqrt(amp) * np.sin(phase)
                            points[:, ix[2]] = np.sqrt(amp) * np.cos(phase)
                            expected_derived[f'Amplitude {i}'] = amp
                            expected_derived[f'Phase {i}'] = phase
                        if code == 4:
                            points[:, ix[2]] = -period * phase / (2*np.pi)
                        if code in (2, 4, 7):
                            points[:, ix[3]] = np.sqrt(ecc) * np.sin(omega)
                            points[:, ix[4]] = np.sqrt(ecc) * np.cos(omega)
                            expected_derived[f'Eccentricity {i}'] = ecc
                            expected_derived[f'Longitude {i}'] = omega
                    before = points.copy()
                    rv, var = runtime['RVModel'](points)
                    expected_rv, expected_var = direct['RVModel'](canonical)
                    np.testing.assert_allclose(rv, expected_rv, rtol=1e-9, atol=1e-7)
                    np.testing.assert_array_equal(var, expected_var)
                    for key in ('my_likelihood', 'loglike_AM_vectorised'):
                        if key not in direct:
                            continue
                        expected = direct[key](canonical)
                        self.assertTrue(np.isfinite(expected).all())
                        np.testing.assert_allclose(runtime[key](points), expected, rtol=2e-9, atol=1e-5)
                        np.testing.assert_allclose([runtime[key](p) for p in points], expected,
                                                   rtol=2e-9, atol=1e-5)
                    np.testing.assert_array_equal(points, before)
                    # Only compare priors within a parameterisation: the measures differ.
                    mid = np.array([np.mean(p.limits) for b in sim.model for p in b[b.C_]])
                    self.assertTrue(np.isfinite(runtime['my_prior'](mid)))
                    self.assertAlmostEqual(runtime['my_prior'](mid), runtime['my_prior'](mid[None])[0])
                    self.assertTrue(np.isfinite(runtime['my_likelihood'](mid[None])).all())
                    sim.chain = [points]
                    sim.best_loc_like = sim.best_loc_post = 1
                    for block in sim.model:
                        for p in block[block.C_]:
                            p.value = points[1, p.cpointer]
                    sim._set_additional_parameters()
                    names = [p.name for b in sim.model for p in b.additional_parameters if p.has_posterior]
                    self.assertEqual(len(names), len(sim.extra_chains))
                    output = dict(zip(names, sim.extra_chains))
                    for name, values in expected_derived.items():
                        np.testing.assert_allclose(output[name], values, atol=1e-12)
                    self.assertTrue(np.isfinite(sim.mm).all())
