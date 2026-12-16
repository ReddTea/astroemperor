"""Native array prior densities, derived constraints, and initialization checks."""

import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.stats import beta, norm
from sklearn.mixture import GaussianMixture

from astroemperor import Simulation
from astroemperor.block_repo import KeplerianBlock, OffsetBlock
from astroemperor.emp_model import Parameter, ReddModel
from astroemperor.math_utils import cps
from astroemperor.qol_utils import get_support
from astroemperor.support.vectorised.priors import (
    hill_coordinates, hill_prior, log_prior, vectorised_prior,
)


class ArrayPriorTests(unittest.TestCase):
    def setUp(self):
        mixture = GaussianMixture(n_components=2, random_state=1234)
        mixture.fit(np.array([[-2.], [-1.9], [-1.7], [.5], [.7], [.9]]))
        self.mixtures = {2: mixture}
        self.scalar = {'np': np, 'betapdf': beta, 'cps': cps,
                       'gaussian_mixture_objects': self.mixtures}
        for source in Path(get_support('priors')).glob('*.prior'):
            exec(source.read_text(), self.scalar)

    def test_all_parameter_priors_match_scalar_densities_and_boundaries(self):
        normal_logz = np.log(norm.cdf(2.) - norm.cdf(-2.))
        cases = [
            ('Uniform', [-2., 2.], np.log(.25)),
            ('Normal', [-2., 2.], [0., 1., normal_logz]),
            ('Beta', [0., 1.], [.5, 1.5]),
            ('Beta', [-.2, 1.2], [2., 3.]),
            ('Isotropic', [0., np.pi], 0.),
            ('Jeffreys', [.1, 10.], None),
            ('LogUniform', [.1, 10.], None),
            ('LogUniform', [0., 10.], None),
            ('Fixed', [None, None], None),
            ('GaussianMixture', [-3., 2.], [2]),
        ]
        rng = np.random.RandomState(1234)
        for name, limits, args in cases:
            with self.subTest(name=name, limits=limits, args=args):
                boundaries = [] if name == 'Fixed' else limits
                values = np.r_[rng.uniform(-3., 11., 100), boundaries,
                               0., 1., np.nan, -np.inf, np.inf]
                with np.errstate(divide='ignore', invalid='ignore'):
                    expected = [float(np.asarray(self.scalar[name](x, limits, args)).item())
                                for x in values]
                actual = log_prior(name, values, limits, args, self.mixtures)
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
                self.assertEqual(log_prior(name, values[:0], limits, args, self.mixtures).shape, (0,))

    def test_gaussian_mixture_scores_only_in_bounds_points_in_one_call(self):
        mixture = self.mixtures[2]
        with patch.object(mixture, 'score_samples', wraps=mixture.score_samples) as score:
            values = log_prior('GaussianMixture', np.array([-10., -1., .5, 10.]),
                               [-3., 2.], [2], self.mixtures)
            score.assert_called_once()
            np.testing.assert_array_equal(score.call_args.args[0], [[-1.], [.5]])
            np.testing.assert_array_equal(values[[0, 3]], -np.inf)
        with patch.object(mixture, 'score_samples', side_effect=AssertionError('Should not score')):
            log_prior('GaussianMixture', np.array([-10., 10.]), [-3., 2.], [2], self.mixtures)

    def test_native_batches_never_call_the_scalar_prior(self):
        scalar = Mock(return_value=123.)
        ordinary = [('Uniform', 0, [0., 2.], -np.log(2.))]
        function = vectorised_prior(scalar, [(ordinary, [])], [None], {})
        np.testing.assert_allclose(function(np.array([[.5], [1.], [3.]])),
                                   [-np.log(2.), -np.log(2.), -np.inf])
        scalar.assert_not_called()
        self.assertEqual(function(np.array([.5])), 123.)
        scalar.assert_called_once()

    def test_fixed_parameters_and_derived_amplitude_and_eccentricity(self):
        # Full parameters are As, Ac (fixed), S, C (fixed).
        blocks = [([], [('Normal', (0, 1), [0., 100.], [25., 5., 0.]),
                        ('Uniform', (2, 3), [0., 1.], 0.)])]
        function = vectorised_prior(lambda x: 0., blocks, [None, 0., None, .2], {})
        points = np.array([[5., .1], [4., .4], [5., 1.]])
        expected = []
        for amp, ecc in points:
            expected.append(self.scalar['Normal'](amp**2, [0., 100.], [25., 5., 0.])
                            + self.scalar['Uniform'](ecc**2 + .2**2, [0., 1.], 0.))
        np.testing.assert_allclose(function(points), expected)
        self.assertEqual(function(points[:0]).shape, (0,))
        with self.assertRaises(ValueError):
            function(np.zeros((1, 4)))
        with self.assertRaises(ValueError):
            function(np.zeros((1, 1, 2)))

    def test_all_fixed_prior_accepts_empty_parameter_axis(self):
        function = vectorised_prior(lambda x: 0., [([], [])], [2., .1], {})
        np.testing.assert_array_equal(function(np.empty((3, 0))), np.zeros(3))
        self.assertEqual(function(np.empty((0, 0))).shape, (0,))

    def test_gaussian_box_fast_path_matches_mixed_scalar_priors_with_fixed_parameters(self):
        ordinary = [('Uniform', 0, [-1., 1.], -np.log(2.)),
                    ('Normal', 2, [-2., 2.], [.3, .8, -.2]),
                    ('Normal', 3, [0., 3.], [1., .5, -.1])]
        function = vectorised_prior(lambda x: 0., [(ordinary, [])],
                                    [None, 42., None, None], {})
        points = np.random.RandomState(1).uniform([-2., -3., -1.], [2., 3., 4.], (100, 3))
        expected = []
        for point in points:
            expected.append(self.scalar['Uniform'](point[0], [-1., 1.], -np.log(2.))
                            + self.scalar['Normal'](point[1], [-2., 2.], [.3, .8, -.2])
                            + self.scalar['Normal'](point[2], [0., 3.], [1., .5, -.1]))
        np.testing.assert_allclose(function(points), expected, rtol=1e-13)
        self.assertEqual(function(points[:0]).shape, (0,))

    def test_isotropic_box_keeps_truncation_and_rejects_invalid_walkers(self):
        limits = [.2, 2.8]
        logz = np.log(.5 * (np.cos(limits[0]) - np.cos(limits[1])))
        ordinary = [('Isotropic', 0, limits, logz),
                    ('Isotropic', 2, [0., np.pi], 0.),
                    ('Normal', 3, [-2., 2.], [.3, .8, -.2])]
        function = vectorised_prior(None, [(ordinary, [])], [None, 1., None, None], {})
        points = np.array([[.2, .2, .5], [2.8, np.pi, 1.], [.5, 0., 0.],
                           [1., np.nan, .3], [3., .1, 1.], [1., .5, -3.]])
        with np.errstate(divide='ignore'):
            expected = [self.scalar['Isotropic'](i, limits, logz)
                        + self.scalar['Isotropic'](j, [0., np.pi], 0.)
                        + self.scalar['Normal'](x, [-2., 2.], [.3, .8, -.2])
                        for i, j, x in points]
        np.testing.assert_allclose(function(points), expected, atol=1e-13)
        self.assertEqual(function(points[:0]).shape, (0,))

    def test_rejected_blocks_skip_later_mixture_evaluations(self):
        blocks = [([('Uniform', 0, [0., 1.], 0.)], []),
                  ([('GaussianMixture', 1, [-3., 2.], [2])], [])]
        function = vectorised_prior(lambda x: 0., blocks, [None, None], self.mixtures)
        mixture = self.mixtures[2]
        with patch.object(mixture, 'score_samples', wraps=mixture.score_samples) as score:
            values = function(np.array([[.5, -.5], [2., .5], [-1., .8]]))
            score.assert_called_once()
            self.assertEqual(score.call_args.args[0].shape, (1, 1))
            self.assertTrue(np.isfinite(values[0]))
            np.testing.assert_array_equal(values[1:], -np.inf)

    def test_hill_criterion_matches_scalar_including_unsorted_planets(self):
        rng = np.random.RandomState(4321)
        periods = rng.uniform(3., 1000., (100, 3))
        amplitudes = rng.uniform(.1, 200., (100, 3))
        eccentricities = rng.uniform(0., .8, (100, 3))
        periods[0], amplitudes[0] = [10., 10.01, 10.02], 1000.
        periods[1], amplitudes[1] = [1., 100., 10000.], .1
        coordinates = np.stack([periods, amplitudes, eccentricities], axis=1)
        expected = [self.scalar['Hill'](point, None, [3, 1.12]) for point in coordinates]
        actual = hill_prior(coordinates, [3, 1.12])
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.isneginf(actual).any())
        self.assertTrue(np.isfinite(actual).any())
        self.assertEqual(hill_prior(coordinates[:0], [3, 1.12]).shape, (0,))

    def test_hill_orbit_extraction_matches_existing_templates(self):
        import textwrap
        rng = np.random.RandomState(1234)
        for parameterisation in range(8):
            points = rng.uniform(.1, .5, (10, 15))
            source = Path(get_support(f'PAE/0{parameterisation}.pae')).read_text()
            expected = []
            for point in points:
                namespace = dict(np=np, theta=point, b_len=5, kplanets=3)
                exec(textwrap.dedent(source), namespace)
                expected.append(namespace['x'])
            np.testing.assert_allclose(hill_coordinates(points, 5, 3, parameterisation), expected)

    def generated_prior(self, parameterisation=0, prior='Uniform', extra=False, hill=False, mixture=None):
        # No sampler dependency is needed to compile and exercise prior scripts.
        blocks = [KeplerianBlock(parameterisation, 1, False), OffsetBlock(2)]
        if hill:
            blocks.insert(1, KeplerianBlock(parameterisation, 2, False))
        for block in blocks:
            for parameter in block:
                parameter.limits = [-10., 100.]
                parameter.prior = 'Uniform'
        if extra:
            blocks[0].additional_parameters.append(Parameter(dict(
                name='Eccentricity 1', prior='Normal', limits=[0., 1.],
                prargs=[0., .1], has_prior=True)))
        if hill:
            blocks[0].additional_parameters.append(Parameter(dict(
                name='Hill', prior='Hill', limits=[None, None],
                prargs=[2, 1.12], has_prior=True)))
        blocks[-1][1].fixed = 0.
        blocks[0][0].prior = prior
        if prior == 'Beta':
            blocks[0][0].limits = [0., 1.]
            blocks[0][0].prargs = [2., 3.]
        if mixture is not None:
            mixture.means = mixture.means_.ravel()
            mixture.sigmas = np.ones(mixture.n_components)
            blocks[0][0].prior = 'GaussianMixture'
            blocks[0][0].prargs = [2]
            blocks[0][0].GM_parameter = mixture
        model = ReddModel(blocks)
        model.refresh__()
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation()
        sim.model = model
        sim.engine__ = SimpleNamespace(__name__='reddemcee')
        sim.engine_config = {'vectorise': True}
        runtime = dict(np=np, pd=None, cps=cps)
        dependencies = io.StringIO()
        sim._set_dependencies_constants(dependencies)
        exec(dependencies.getvalue(), runtime)
        source = io.StringIO()
        sim._write_prior(source)
        exec(source.getvalue(), runtime)
        return sim, runtime

    def test_generated_beta_dependency_and_derived_prior(self):
        for parameterisation in (0, 1, 2):
            sim, runtime = self.generated_prior(parameterisation, 'Beta', extra=True)
            points = np.random.RandomState(1).uniform(.01, .4, (64, sim.model.ndim__))
            function = runtime['my_prior']
            np.testing.assert_allclose(function(points), [function(row) for row in points])
            self.assertTrue(np.isfinite(function(points)).all())
            self.assertIn('betapdf', runtime)

    def test_generated_hill_prior(self):
        for parameterisation in range(8):
            sim, runtime = self.generated_prior(parameterisation, hill=True)
            points = np.random.RandomState(5).uniform(.1, .5, (32, sim.model.ndim__))
            function = runtime['my_prior']
            np.testing.assert_allclose(function(points), [function(row) for row in points])

    def test_custom_prior_keeps_scalar_fallback(self):
        sim, runtime = self.generated_prior(prior='Custom')
        runtime['Custom'] = Mock(return_value=-1.)
        points = np.full((3, sim.model.ndim__), .1)
        function = runtime['my_prior']
        function(points)
        self.assertEqual(runtime['Custom'].call_count, 3)

    def test_generated_mixture_registry_survives_script_restoration(self):
        for covariance in ('full', 'tied', 'diag', 'spherical'):
            with self.subTest(covariance=covariance):
                mixture = GaussianMixture(n_components=2, covariance_type=covariance,
                                          random_state=1234).fit(
                                              np.array([[-2.], [-1.9], [-1.7], [.5], [.7], [.9]]))
                sim, runtime = self.generated_prior(mixture=mixture)
                self.assertEqual(runtime['gaussian_mixture_objects'][2].covariance_type, covariance)
                points = np.full((3, sim.model.ndim__), .1)
                points[:, 0] = [-1.9, .7, 101.]
                function = runtime['my_prior']
                expected = [float(np.asarray(function(row)).item()) for row in points]
                np.testing.assert_allclose(function(points), expected)
                actual = runtime['gaussian_mixture_objects'][2].score_samples(points[:2, :1])
                np.testing.assert_allclose(actual, mixture.score_samples(points[:2, :1]))

    def test_batched_initialization_preserves_valid_walkers_and_retries_once_per_batch(self):
        sim, runtime = self.generated_prior()
        sim.debug.debugging = False
        sim.temp_script = '<initialization test>'
        sim.engine_config['setup'] = [2, 2, 10, 1]
        source = io.StringIO()
        sim._set_pos0(source)
        runtime.update(ntemps=2, nwalkers=2, ndim=sim.model.ndim__)
        # Compile the functions without automatically invoking initialization.
        exec(source.getvalue().split('\np1 = test_init()')[0], runtime)
        shape = (2, 2, sim.model.ndim__)
        initial = np.ones(shape)
        initial[0, 1, 0] = -1.
        initial[1, 0, 0] = np.nan
        replacement = np.full(shape, 2.)
        runtime['set_init'] = Mock(side_effect=[initial.copy(), replacement])
        calls = []
        def prior(points):
            calls.append(points.shape)
            return np.where(points[:, 0] > 0, 0., -np.inf)
        runtime['my_prior'] = prior
        actual = runtime['test_init']()
        np.testing.assert_array_equal(actual[[0, 1], [0, 1]], initial[[0, 1], [0, 1]])
        np.testing.assert_array_equal(actual[[0, 1], [1, 0]], replacement[[0, 1], [1, 0]])
        self.assertEqual(calls, [(4, sim.model.ndim__)] * 2)
        self.assertEqual(runtime['set_init'].call_count, 2)
        runtime['set_init'] = Mock(return_value=initial)
        runtime['my_prior'] = lambda points: np.full(len(points), -np.inf)
        with self.assertRaisesRegex(ValueError, 'finite-prior initial positions'):
            runtime['test_init'](max_repeats=2)


if __name__ == '__main__':
    unittest.main()
