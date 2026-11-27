"""Real celerite parity and GJ699 notebook 3SHO generation regressions.

Run: python -m unittest discover -s tests -p 'test_vectorised_gp.py'
The full 11 x 128 x 500 x 1 sampler comparison is run_gj699_3sho_benchmark.py.
"""

import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from celerite2 import GaussianProcess, terms
except ImportError:
    GaussianProcess = terms = None

from astroemperor.support.vectorised.gp import Kernel, compiled_loglike, semiseparable_loglike
from gp_3sho_case import SETUP, generated_module, simulation, starting_positions


@unittest.skipIf(terms is None, 'celerite2 is an optional GP dependency')
class BatchKernelTests(unittest.TestCase):
    def test_all_kernel_coefficients_and_damping_regimes_against_celerite(self):
        rng = np.random.default_rng(699)
        times = np.sort(rng.uniform(0, 100, 35))
        cases = [
            ('RealTerm', dict(a=1.3, c=.03)),
            ('Matern32Term', dict(sigma=2., rho=12.)),
            ('RotationTerm', dict(period=120., sigma=2., Q0=.3, dQ=.7, f=.4)),
            ('SHOTerm', dict(sigma=1.2, rho=3., tau=.01)),
            ('SHOTerm', dict(sigma=1.2, rho=3., tau=40.)),
            ('SHOTerm', dict(S0=.3, w0=.2, Q=.5)),
            ('GonzRotationTerm', dict(rho=120., tau=30., A1=.2, A2=.1)),
        ]
        for name, parameters in cases:
            with self.subTest(kernel=name, parameters=parameters):
                spec = dict(terms=[name], params=[dict.fromkeys(parameters)])
                theta = np.array(list(parameters.values()))[None, :] * np.array([[1.], [1.001], [.999]])
                coefficients = Kernel(spec, slice(0, theta.shape[1])).coefficients(theta)
                residual = rng.normal(size=(3, len(times)))
                variance = rng.uniform(.02, .5, size=residual.shape)
                expected = []
                for row, y, diag in zip(theta, residual, variance):
                    p = dict(zip(parameters, row))
                    if name == 'GonzRotationTerm':
                        term = (terms.SHOTerm(S0=p['A1'], rho=p['rho'], tau=p['tau'])
                                + terms.SHOTerm(S0=p['A2'], rho=.5 * p['rho'], tau=p['tau']))
                    else:
                        term = getattr(terms, name)(**p)
                    gp = GaussianProcess(term)
                    gp.compute(times, diag=diag)
                    expected.append(gp.log_likelihood(y))
                for solver in (semiseparable_loglike, compiled_loglike):
                    np.testing.assert_allclose(solver(times, residual, variance, coefficients),
                                               expected, rtol=1e-10, atol=1e-8)

    def test_mixed_sho_damping_zero_amplitude_and_invalid_point_isolation(self):
        spec = dict(terms=['SHOTerm'], params=[dict(S0=None, w0=None, Q=None)])
        theta = np.array([[1., .3, .1], [1., .3, .5], [1., .3, 4.], [0., .3, 4.],
                          [1., .3, np.nan], [1., .3, -2.]])
        coefficients = Kernel(spec, slice(0, 3)).coefficients(theta)
        times = np.array([0., 0., 1., 100., 1000.])
        residual = np.ones((len(theta), len(times)))
        variance = residual.copy()
        for solver in (semiseparable_loglike, compiled_loglike):
            with np.errstate(all='ignore'):
                actual = solver(times, residual, variance, coefficients)
            self.assertTrue(np.isfinite(actual[:4]).all())
            np.testing.assert_array_equal(actual[4:], -np.inf)
            for index, row in enumerate(theta[:4]):
                gp = GaussianProcess(terms.SHOTerm(S0=row[0], w0=row[1], Q=row[2]))
                gp.compute(times, diag=variance[index])
                self.assertAlmostEqual(actual[index], gp.log_likelihood(residual[index]), places=9)
        # A nonpositive pivot in one point must not invalidate its neighbours.
        bad = Kernel(dict(terms=['RealTerm'], params=[dict(a=None, c=None)]), slice(0, 2))
        for solver in (semiseparable_loglike, compiled_loglike):
            actual = solver(times, residual[:2], variance[:2],
                            bad.coefficients(np.array([[1., .1], [-100., .1]])))
            self.assertTrue(np.isfinite(actual[0]))
            self.assertEqual(actual[1], -np.inf)


@unittest.skipIf(terms is None, 'celerite2 is an optional GP dependency')
class GJ699ThreeSHOTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.sim = simulation(self.directory.name)
        self.native = generated_module(self.sim, self.directory.name, True)
        self.scalar = generated_module(self.sim, self.directory.name, False)
        self.points = starting_positions(self.sim, self.native).reshape(-1, self.sim.model.ndim__)

    def test_tutorial_3sho_parity_chunks_and_sampling_does_not_predict(self):
        self.assertEqual(list(self.sim.engine_config['setup']), SETUP)
        self.assertEqual(len(self.native.Y_), 149)
        self.assertEqual(self.sim.my_kernel['terms'], ['SHOTerm'] * 3)
        points = self.points[:129]
        with patch.object(self.scalar.gp_, 'predict', side_effect=AssertionError('sampling predicted')):
            expected = [self.scalar.my_likelihood(point) for point in points]
        native = self.native.my_likelihood
        from astroemperor.support.vectorised.gp import GPLikelihood
        self.assertIsInstance(native, GPLikelihood)
        for solver in (semiseparable_loglike, compiled_loglike):
            native.solver = solver
            native.chunk_size = 37
            with patch.object(native, 'scalar', side_effect=AssertionError('batch called scalar')):
                np.testing.assert_allclose(native(points), expected, rtol=1e-10, atol=1e-7)
                np.testing.assert_allclose(native(points[:1]), expected[:1], rtol=1e-10, atol=1e-7)
                self.assertEqual(native(points[:0]).shape, (0,))
        np.testing.assert_allclose(self.native.my_prior(points),
                                   [self.scalar.my_prior(point) for point in points], rtol=1e-12)
        # Preserve the public predictive model for plots and diagnostics.
        with patch.object(self.scalar.gp_, 'predict', wraps=self.scalar.gp_.predict) as predict:
            prediction, variance = self.scalar.my_model(points[0])
            predict.assert_called_once()
            self.assertEqual(prediction.shape, (149,))
            self.assertTrue((variance > 0).all())

    def test_fixed_gp_and_mean_parameters_and_invalid_inputs(self):
        for name in ('Offset 1', 'SHO Term ρ 2'):
            parameter = next(p for b in self.sim.model for p in b if p.name == name)
            parameter.fixed = float(self.points[0, int(parameter.gC_)])
        with contextlib.redirect_stdout(io.StringIO()):
            self.sim.update_model()
        native = generated_module(self.sim, self.directory.name, True)
        scalar = generated_module(self.sim, self.directory.name, False)
        free = np.asarray(native.mod_fixed_, dtype=object) == None
        points = self.points[:9, free]
        expected = [scalar.my_likelihood(row) for row in points]
        np.testing.assert_allclose(native.my_likelihood(points), expected, rtol=1e-10, atol=1e-7)
        full = self.points[:9].copy()
        full[:, ~free] = np.asarray(native.mod_fixed_, dtype=object)[~free].astype(float)
        np.testing.assert_allclose(native.my_likelihood(full), expected, rtol=1e-10, atol=1e-7)
        self.assertAlmostEqual(scalar.my_likelihood(points[0]), scalar.my_likelihood(full[0]), places=10)
        bad = points.copy()
        bad[1, 0] = np.nan
        bad[2, 0] = np.inf
        actual = native.my_likelihood(bad)
        np.testing.assert_array_equal(actual[1:3], -np.inf)
        np.testing.assert_allclose(actual[3:], expected[3:], rtol=1e-10, atol=1e-7)
        with self.assertRaises(ValueError):
            native.my_likelihood(points[:, :-1])
        with self.assertRaises(ValueError):
            native.my_likelihood(points[None])

    def test_configured_solver_and_chunk_validation(self):
        self.sim.engine_config.update(gp_solver='numpy', gp_chunk_size=17)
        native = generated_module(self.sim, self.directory.name, True)
        self.assertIs(native.my_likelihood.solver, semiseparable_loglike)
        self.assertEqual(native.my_likelihood.chunk_size, 17)
        self.sim.engine_config['gp_chunk_size'] = 0
        with self.assertRaises(ValueError):
            generated_module(self.sim, self.directory.name, True)

    def test_batch_gp_combines_astrometry_and_custom_model_fallback(self):
        self.sim.switch_AM = True
        self.sim.engine_config['vectorised'] = True
        self.native.loglike_AM = lambda point: -.5 * np.sum(point**2)
        source = io.StringIO()
        self.sim._write_likelihood(source)
        exec(source.getvalue(), vars(self.native))
        function = self.native.my_likelihood
        points = self.points[:12]
        np.testing.assert_allclose(function(points), [function(point) for point in points],
                                   rtol=1e-10, atol=1e-7)
        self.assertEqual(function(points[:0]).shape, (0,))
        # A custom RV script must retain the GP likelihood, rather than falling
        # through to an independent Gaussian likelihood of GP predictions.
        offset = next(block for block in self.sim.model if block.type_ == 'Offset')
        offset.model_script = 'custom_offset.model'
        source = io.StringIO()
        self.sim._write_likelihood(source)
        exec(source.getvalue(), vars(self.native))
        fallback = self.native.my_likelihood
        np.testing.assert_allclose(fallback(points), function(points), rtol=1e-10, atol=1e-7)

    def test_kernel_constants_preserve_parameter_positions(self):
        # A constant inside a kernel dictionary occupies a full parameter slot,
        # even though generated scalar kernel expressions embed its value.
        rho = next(p for b in self.sim.model for p in b if p.name == 'SHO Term ρ 1')
        self.sim.my_kernel['params'][0]['rho'] = float(self.points[0, int(rho.gC_)])
        native = generated_module(self.sim, self.directory.name, True)
        scalar = generated_module(self.sim, self.directory.name, False)
        points = self.points[:8]
        np.testing.assert_allclose(native.my_likelihood(points),
                                   [scalar.my_likelihood(point) for point in points],
                                   rtol=1e-10, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
