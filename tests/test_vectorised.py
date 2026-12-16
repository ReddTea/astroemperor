"""Scalar parity and reddemcee integration for the batch likelihood path.

Run with ``python -m unittest discover -s tests -p 'test_vectorised.py'``.
"""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import kepler
import numpy as np
import pandas as pd
import reddemcee

from astroemperor import Simulation
from astroemperor.block_repo import (
    AccelerationBlock, AstrometryKeplerianBlock, JitterBlock, KeplerianBlock,
    MagneticCycleBlock, MOAVBlock, OffsetBlock, SAIBlock, SinusoidBlock,
)
from astroemperor.emp_model import ReddModel
from astroemperor.support.vectorised import batch_function, gaussian_likelihood


DATA = Path(__file__).resolve().parent / 'datafiles'


def peg_simulation(vectorised=True, planets=1):
    """Use the same priors and initial ranges as RV_02_51peg_advanced."""
    with contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation()
        sim.read_loc = str(DATA.parent) + '/'
        sim.load_data('51PEG')
        sim.set_engine('reddemcee')
        sim.engine_config.update(vectorise=vectorised, batch_temperatures=vectorised)
        sim.engine_config['setup'] = [5, 32, 10, 1]
        sim.engine_config['progress'] = False
        sim.engine_config['betas'] = np.linspace(1, 0, 5).tolist()
        sim.engine_config['adapt_tau'] = 100
        sim.engine_config['adapt_nu'] = 1.5
        sim.instrument_names_RV = ['LICK']
        sim.starmass = 1.12
        sim.starmass_err = .04
        sim.keplerian_parameterisation = 0
        sim.add_condition(['Period 1', 'limits', [3., 5.]])
        sim.add_condition(['Amplitude 1', 'limits', [45., 60.]])
        sim.add_condition(['Eccentricity 1', 'limits', [0., .5]])
        sim.add_condition(['Offset 1', 'limits', [-10., 10.]])
        sim.add_condition(['Period 1', 'init_pos', [4.1, 4.3]])
        sim.add_condition(['Amplitude 1', 'init_pos', [50., 60.]])
        sim.add_condition(['Eccentricity 1', 'init_pos', [0., .1]])
        sim.k_start = planets
        sim._autorun_add_blocks()
        sim.apply_conditions()
        sim.update_model()
    return sim


def generate(sim, directory, priors=False):
    (Path(directory) / 'temp').mkdir(exist_ok=True)
    code = io.StringIO()
    sim._set_dependencies_constants(code)
    code.write(Path(sim.model.write_model(directory)).read_text())
    sim._write_likelihood(code)
    if priors:
        sim._write_prior(code)
    runtime = {'np': np, 'pd': pd, 'kepler': kepler}
    exec(compile(code.getvalue(), '<generated test model>', 'exec'), runtime)
    return runtime


class VectorisedModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = pd.DataFrame({
            'BJD': np.linspace(0., 31., 25),
            'RV': np.sin(np.arange(25)), 'eRV': np.linspace(.8, 1.5, 25),
            'Flag': np.arange(25) % 2 + 1,
            'activity': np.cos(np.arange(25)),
        })

    def runtime(self, blocks, values, fixed=()):
        start = 0
        for block in blocks:
            block.slice = slice(start, start + len(block))
            start += len(block)
        for index in fixed:
            for block in blocks:
                if block.slice.start <= index < block.slice.stop:
                    block[index - block.slice.start].fixed = values[index]
        model = ReddModel(blocks, data_RV=self.data)
        model.nins__ = 2
        model.cornums = [1, 0]
        sim = Simulation()
        sim.set_engine('reddemcee')
        sim.engine_config['vectorise'] = True
        sim.switch_RV = True
        sim.model = model
        model.get_constants = lambda: {
            'A_': list(fixed), 'mod_fixed_': model.mod_fixed.tolist(),
        }
        runtime = generate(sim, self.temp.name)
        theta = np.delete(np.asarray(values, dtype=float), fixed)
        # Multiple distinct points catch accidental cross-walker reductions.
        points = np.array([theta, theta * 1.001, theta * .997])
        return runtime, points

    def assert_parity(self, runtime, points, atol=1e-8):
        likelihood = runtime['my_likelihood']
        expected = np.array([likelihood(row) for row in points])
        np.testing.assert_allclose(likelihood(points), expected, rtol=1e-11, atol=atol)
        np.testing.assert_allclose(likelihood(points[:1]), expected[:1], atol=atol)
        self.assertEqual(likelihood(points[:0]).shape, (0,))
        if 'my_model_vectorised' in runtime:
            if 'RVModel' in runtime:
                self.assertIs(runtime['my_model_vectorised'], runtime['RVModel'])
                self.assertEqual(runtime['RVModel'].__code__.co_argcount, 1)
                self.assertEqual(runtime['RVModel'].__code__.co_filename, '<generated test model>')
                for name, function in runtime.items():
                    if name.startswith('_rv_keplerian'):
                        self.assertEqual(function.__code__.co_argcount, 1)
                        self.assertEqual(function.__code__.co_filename, '<generated test model>')
            prediction, variance = runtime['my_model_vectorised'](points)
            for index, row in enumerate(points):
                scalar_model, scalar_variance = runtime['my_model'](row)
                np.testing.assert_allclose(prediction[index], scalar_model, atol=atol)
                np.testing.assert_allclose(variance[index], scalar_variance, atol=atol)

    def test_all_eight_keplerian_parameterisations(self):
        for parameterisation in range(8):
            with self.subTest(parameterisation=parameterisation):
                values = [4.23, 55., .7, .08, 1.2]
                if parameterisation in (2, 6, 7):
                    values[0] = np.log(values[0])
                if parameterisation in (1, 2, 4, 7):
                    values[3:] = [.2, .1]
                if parameterisation == 2:
                    values[1:3] = [5., 4.]
                runtime, points = self.runtime(
                    [KeplerianBlock(parameterisation, 1, False), OffsetBlock(2), JitterBlock(2)],
                    values + [1., -2., .4, .7])
                self.assert_parity(runtime, points)

    def test_mixed_keplerian_parameterisations_use_their_own_embedded_helpers(self):
        runtime, points = self.runtime(
            [KeplerianBlock(0, 1, False), KeplerianBlock(2, 2, False),
             OffsetBlock(2), JitterBlock(2)],
            [4.23, 55., .7, .08, 1.2, np.log(17.), 1., 1., .2, .1,
             1., -2., .4, .7])
        self.assert_parity(runtime, points)

    def test_c_backed_keplerians(self):
        for parameterisation in range(8):
            with self.subTest(parameterisation=parameterisation):
                values = [4.23, 55., .7, .08, 1.2]
                if parameterisation in (1, 2, 4, 7):
                    values[3:] = [.2, .1]
                if parameterisation in (6, 7):
                    values[0] = np.log(4.23)
                if parameterisation == 2:
                    values[:3] = [np.log(4.23), 5., 4.]
                runtime, points = self.runtime(
                    [KeplerianBlock(parameterisation, 1, True), OffsetBlock(2), JitterBlock(2)],
                    values + [1., -2., .4, .7])
                self.assert_parity(runtime, points, atol=1e-5)

    def test_multiple_planets_and_interleaved_fixed_parameters(self):
        runtime, points = self.runtime(
            [KeplerianBlock(0, 1, False), KeplerianBlock(0, 2, False),
             OffsetBlock(2), JitterBlock(2)],
            [4.23, 55., .7, .08, 1.2, 17., 2., .4, .15, 2., 1., -2., .4, .7],
            fixed=(1, 3, 10, 13))
        self.assert_parity(runtime, points)

    def test_circular_hou_parameterisations(self):
        for parameterisation in (1, 2, 4, 7):
            values = [4.23, 55., .7, 0., 0., 1., -2., .4, .7]
            if parameterisation in (2, 7):
                values[0] = np.log(4.23)
            runtime, points = self.runtime(
                [KeplerianBlock(parameterisation, 1, False), OffsetBlock(2), JitterBlock(2)], values)
            self.assert_parity(runtime, points)

    def test_acceleration_sinusoid_magnetic_cycle_and_activity(self):
        for unit in ('day', 'year'):
            with self.subTest(unit=unit):
                runtime, points = self.runtime(
                    [AccelerationBlock(2, accel_unit=unit), OffsetBlock(2),
                     SinusoidBlock(1), MagneticCycleBlock(1), SAIBlock(2, [1, 0]), JitterBlock(2)],
                    [.001, .02, 1., -2., 10., 2., .4, 21., 1., 2., .2, .8, .3, .4, .7])
                self.assert_parity(runtime, points)

    def test_global_and_instrument_moving_averages(self):
        for is_global in (True, False):
            with self.subTest(is_global=is_global):
                ma_values = [.3, 2., .1, 4.] * (1 if is_global else 2)
                runtime, points = self.runtime(
                    [OffsetBlock(2), MOAVBlock(2, {'order': 2, 'global': is_global}), JitterBlock(2)],
                    [1., -2.] + ma_values + [.4, .7])
                self.assert_parity(runtime, points)

    def test_astrometric_keplerian_rv_component(self):
        runtime, points = self.runtime(
            [AstrometryKeplerianBlock(0, 1, False), OffsetBlock(2), JitterBlock(2)],
            [4.23, 55., .7, .08, 1.2, 1., 2., 1., -2., .4, .7])
        self.assert_parity(runtime, points)

    def test_nonpositive_variances_are_rejected_per_point(self):
        def model(theta):
            return np.zeros((len(theta), 2)), np.broadcast_to(theta[:, :1], (len(theta), 2))
        likelihood = gaussian_likelihood(lambda theta: 0., model, np.zeros(2))
        values = likelihood(np.array([[1.], [0.], [-1.], [np.nan]]))
        self.assertTrue(np.isfinite(values[0]))
        np.testing.assert_array_equal(values[1:], -np.inf)


class VectorisedLikelihoodTests(unittest.TestCase):
    def test_real_astrometry_likelihoods_with_and_without_rv(self):
        import test_astrometry_runtime as astrometry_runtime

        fixture = astrometry_runtime.IndependentAstrometryRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for with_rv in (False, True):
            with self.subTest(with_rv=with_rv):
                wrapper, rv = fixture.load(hipp=True, gdr4=True, with_rv=with_rv)
                runtime, theta, model, _ = fixture.generate(
                    wrapper, rv, fixed_ra=0., include_orbit=True)
                sim = Simulation()
                sim.set_engine('reddemcee')
                sim.engine_config['vectorise'] = True
                sim.switch_AM, sim.switch_RV = True, with_rv
                sim.model = model
                stream = io.StringIO()
                sim._write_likelihood(stream)
                exec(stream.getvalue(), runtime)
                function = runtime['my_likelihood']
                points = np.array([theta, theta * 1.001, theta * .999])
                np.testing.assert_allclose(function(points), [function(row) for row in points])
                self.assertEqual(function(points[:0]).shape, (0,))

    def test_all_likelihood_routes_preserve_scalar_results(self):
        # Exercise generated GP/AM/joint selection with deterministic scalar
        # components. A stateful GP ensures each point updates its own state.
        class GP:
            def log_likelihood(self, observations):
                return -float(self.theta @ self.theta)
        for am, rv, gp, joint in ((False, True, True, False),
                                  (True, False, False, False),
                                  (True, True, False, False),
                                  (True, True, True, False),
                                  (True, True, False, True),
                                  (True, True, True, True)):
            with self.subTest(am=am, rv=rv, gp=gp, joint=joint):
                sim = Simulation()
                sim.set_engine('reddemcee')
                sim.engine_config['vectorise'] = True
                sim.switch_AM, sim.switch_RV, sim.switch_celerite = am, rv, gp
                sim._joint_settings = {'enabled': True} if joint else None
                # Force the generic model adapter for synthetic RV components.
                if am and rv and not gp and not joint:
                    sim.model = [MOAVBlock(1, {'order': 1, 'global': False})]
                process = GP()
                def model(theta):
                    process.theta = theta.copy()
                    return np.full(2, theta[0]), np.ones(2)
                runtime = {'np': np, 'my_model': model, 'gp_': process,
                           'loglike_AM': lambda theta: -np.sum(theta**2),
                           'Y_': np.array([1., 2.]), 'ndat': 2}
                stream = io.StringIO()
                sim._write_likelihood(stream)
                exec(stream.getvalue(), runtime)
                points = np.array([[1., 2.], [3., 4.]])
                function = runtime['my_likelihood']
                np.testing.assert_allclose(function(points), [function(row) for row in points])
                self.assertEqual(function(points[:0]).shape, (0,))

    def test_prior_batch_preserves_fixed_and_derived_priors(self):
        for parameterisation in (0, 1, 2):
            sim = peg_simulation()
            # Rebuild the orbit using its normal SmartSetter, including the
            # derived eccentricity/amplitude priors for Hou parameterisations.
            sim.blocks__ = [b for b in sim.blocks__ if b.type_ != 'Keplerian']
            sim.kplanets__ = 0
            sim.keplerian_parameterisation = parameterisation
            with contextlib.redirect_stdout(io.StringIO()):
                sim.add_keplerian()
                sim.blocks__[1][0].fixed = 0.
                sim.update_model()
            with tempfile.TemporaryDirectory() as directory:
                runtime = generate(sim, directory, priors=True)
                limits = np.asarray(sim.model.get_attr_param('limits', flat=True))[sim.model.C_]
                theta = np.mean(limits, axis=1)
                points = np.array([theta, theta.copy(), theta.copy()])
                points[1, 0] = limits[0, 0] - 1.
                points[2, 0] = limits[0, 1] + 1.
                prior = runtime['my_prior']
                np.testing.assert_allclose(prior(points), [prior(row) for row in points])
                np.testing.assert_array_equal(prior(points)[1:], -np.inf)
                self.assertEqual(prior(points[:0]).shape, (0,))

    def test_51peg_scalar_parity_and_reddemcee_batch_sampling(self):
        sim = peg_simulation()
        with tempfile.TemporaryDirectory() as directory:
            runtime = generate(sim, directory, priors=True)
            rng = np.random.RandomState(1234)
            points = rng.uniform([4.1, 50., 0., 0., 0., -5., .1],
                                 [4.3, 60., 6., .1, 6., 5., .9], size=(160, 7))
            likelihood = runtime['my_likelihood']
            expected = np.array([likelihood(row) for row in points])
            np.testing.assert_allclose(likelihood(points), expected, rtol=1e-11)
            positions = points.reshape(5, 32, 7)
            sampler = reddemcee.PTSampler(
                32, 7, likelihood, runtime['my_prior'], ntemps=5,
                betas=sim.engine_config['betas'], vectorise=True)
            sampler.run_mcmc(positions, nsweeps=10, nsteps=1, progress=False)
            self.assertEqual(sampler.get_chain().shape, (5, 10, 32, 7))
            self.assertTrue(np.isfinite(sampler.get_log_like()).all())

    def test_51peg_zero_planet_likelihood(self):
        sim = peg_simulation(planets=0)
        with tempfile.TemporaryDirectory() as directory:
            runtime = generate(sim, directory, priors=True)
            points = np.array([[0., .5], [2., .7], [-1., .3]])
            function = runtime['my_likelihood']
            np.testing.assert_allclose(function(points), [function(row) for row in points])
            self.assertEqual(runtime['my_prior'](points).shape, (3,))

    def test_reddemcee_does_not_evaluate_likelihood_for_prior_rejections(self):
        sim = peg_simulation(planets=0)
        with tempfile.TemporaryDirectory() as directory:
            runtime = generate(sim, directory, priors=True)
            calls = []
            def likelihood(points):
                calls.append(points.copy())
                return runtime['my_likelihood'](points)
            sampler = reddemcee.PTSampler(4, 2, likelihood, runtime['my_prior'],
                                         ntemps=1, betas=[1.], vectorise=True)
            points = np.array([[0., .5], [1000., .5], [-1000., .5]])
            posterior, values, _ = sampler.compute_log_prob(points, 1.)
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(calls[0], points[:1])
            np.testing.assert_array_equal(posterior[1:], -np.inf)
            np.testing.assert_array_equal(values[1:], -np.inf)
            calls.clear()
            sampler.compute_log_prob(points[1:], 1.)
            self.assertFalse(calls)

    def test_vectorised_config_disables_pool_in_generated_script(self):
        sim = peg_simulation()
        sim.multiprocess_method = 1
        stream = io.StringIO()
        sim._set_multiprocessing(stream)
        self.assertEqual(stream.getvalue().strip(), 'mypool = None')
        self.assertFalse(peg_simulation(False).engine_config['vectorise'])

    def test_batch_adapter_rejects_invalid_rank(self):
        function = batch_function(lambda theta: np.sum(theta))
        with self.assertRaises(ValueError):
            function(np.zeros((1, 2, 3)))


if __name__ == '__main__':
    unittest.main()
