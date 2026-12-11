"""Native astrometry batches compared with scalar predictions and densities."""

import contextlib
import io
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

import test_astrometry_runtime as fixtures
from astroemperor import Simulation
from astroemperor.support.vectorised.astrometry import AstrometryModel, propagate


class VectorisedAstrometryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.IndependentAstrometryRuntimeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def check(self, runtime, theta, model):
        batch = AstrometryModel(runtime)
        points = np.array([theta, theta * 1.001, theta * .999])
        expected = [runtime['loglike_AM'](point) for point in points]
        np.testing.assert_allclose(batch(points), expected, rtol=1e-10, atol=1e-7)
        components = batch.components(points)
        for name, values in components.items():
            expected_component = [runtime['loglike_AM_components'](point)[name] for point in points]
            np.testing.assert_allclose(values, expected_component, rtol=1e-10, atol=1e-7)
        self.assertEqual(batch(points[:0]).shape, (0,))
        np.testing.assert_allclose(batch(points[:1]), expected[:1], rtol=1e-10, atol=1e-7)
        self.assertEqual(batch(theta), runtime['loglike_AM'](theta))
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation()
            sim.set_engine('reddemcee')
        sim.switch_AM, sim.switch_RV = True, bool(model.switch_RV)
        sim.engine_config['vectorised'] = True
        sim.model = model
        source = io.StringIO()
        sim._write_likelihood(source)
        exec(source.getvalue(), runtime)
        np.testing.assert_allclose(runtime['my_likelihood'](points),
                                   [runtime['my_likelihood'](point) for point in points],
                                   rtol=1e-10, atol=1e-7)
        self.assertEqual(runtime['my_likelihood'](points[:0]).shape, (0,))
        return batch, points

    def test_all_independent_stream_combinations_with_and_without_rv(self):
        for hipp, gdr4, cats in itertools.product(
                (False, True), (False, True),
                ((), ('GDR2',), ('GDR3',), ('GDR2', 'GDR3'))):
            if not (hipp or gdr4 or cats):
                continue
            for with_rv in (False, True):
                with self.subTest(hipp=hipp, gdr4=gdr4, cats=cats, rv=with_rv):
                    wrapper, rv = self.fixture.load(hipp, gdr4, cats, with_rv)
                    runtime, theta, model, _ = self.fixture.generate(wrapper, rv, include_orbit=True)
                    self.check(runtime, theta, model)

    def test_fixed_parameters_and_reordered_blocks(self):
        wrapper, rv = self.fixture.load(hipp=True, gdr4=True, catalogues=('GDR2', 'GDR3'), with_rv=True)
        runtime, theta, model, _ = self.fixture.generate(wrapper, rv, fixed_ra=.1,
                                                        jitter_first=True, include_orbit=True)
        self.check(runtime, theta, model)

    def test_space_motion_with_nonzero_offsets_and_high_proper_motion(self):
        wrapper, rv = self.fixture.load(hipp=True, catalogues=('GDR2', 'GDR3'))
        runtime, theta, model, _ = self.fixture.generate(wrapper, rv, include_orbit=True)
        batch = AstrometryModel(runtime)
        states = np.array([[70., -30., 20., 200., -90., 120.],
                           [70.0001, -30.0001, 40., -1000., 2000., 800.]])
        epochs = np.array([2448348.75, 2457206., 2457936.875])
        actual = propagate(states, epochs, batch.reference_epoch)
        expected = [runtime['obs_lin_prop_PA'](state, epochs=epochs) for state in states]
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)
        points = np.tile(theta, (10, 1))
        offset_slice = runtime['AM_OFFSET_SLICE']
        points[:, offset_slice] = np.random.RandomState(31).uniform(-.2, .2, (10, 5))
        np.testing.assert_allclose(batch(points), [runtime['loglike_AM'](point) for point in points],
                                   rtol=1e-10, atol=2e-6)

    def test_absolute_al_positions_and_excess_noise(self):
        frame = self.fixture.write_iad('GDR4')
        frame['RES'] = frame['PARF'] * 20.
        destination = self.fixture.input_dir / 'target_gdr4.abs'
        frame.to_csv(destination, sep=' ', index=False)
        from astroemperor.qol_utils import DataWrapper
        wrapper = DataWrapper(
            'target', read_loc=str(self.fixture.base) + '/', include=['AM'],
            astrometry_data={'gdr4_iad': True}, astrometry_reference='GDR3',
            astrometry_solutions={'GDR3': self.fixture.references['GDR3']},
            astrometry_iad_options={'GDR4': {'observation_kind': 'along_scan_position',
                                             'ra0': 70., 'dec0': -30., 'time_scale': 'tcb'}})
        runtime, theta, model, _ = self.fixture.generate(wrapper, include_orbit=True)
        runtime['IAD_SOURCES']['GDR4']['data']['EXCESS_NOISE'] = .3
        self.check(runtime, theta, model)

    def test_invalid_points_are_isolated(self):
        wrapper, rv = self.fixture.load(hipp=True, catalogues=('GDR2', 'GDR3'))
        runtime, theta, model, _ = self.fixture.generate(wrapper, rv, include_orbit=True)
        batch = AstrometryModel(runtime)
        points = np.tile(theta, (4, 1))
        points[1, runtime['AM_OFFSET_SLICE'].start + 2] = runtime['AM_PLX_ref'] + 1.
        points[2, runtime['AM_SCALAR_INDICES']['CATALOGUES']] = 0.
        points[3, 3] = 1.1
        values = batch(points)
        self.assertTrue(np.isfinite(values[0]))
        np.testing.assert_array_equal(values[1:], -np.inf)
        with self.assertRaises(ValueError):
            batch(np.zeros((1, 2, len(theta))))

    def test_native_astrometry_with_stateful_gp_and_scalar_rv_adapter(self):
        wrapper, rv = self.fixture.load(hipp=True, catalogues=('GDR2', 'GDR3'), with_rv=True)
        runtime, theta, model, _ = self.fixture.generate(wrapper, rv, include_orbit=True)
        class GP:
            def log_likelihood(self, observed):
                return -.5 * np.sum((observed - self.mean)**2)
        process = GP()
        original_model = runtime['my_model']
        def gp_model(point):
            prediction, variance = original_model(point)
            process.mean = prediction
            return prediction, variance
        runtime.update(my_model=gp_model, gp_=process)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation()
            sim.set_engine('reddemcee')
        sim.model = model
        sim.switch_AM = sim.switch_RV = sim.switch_celerite = True
        sim.engine_config['vectorised'] = True
        source = io.StringIO()
        sim._write_likelihood(source)
        exec(source.getvalue(), runtime)
        points = np.array([theta, theta * 1.001, theta * .999])
        self.assertIsInstance(runtime['loglike_AM_vectorised'], AstrometryModel)
        np.testing.assert_allclose(runtime['my_likelihood'](points),
                                   [runtime['my_likelihood'](point) for point in points],
                                   rtol=1e-10, atol=1e-7)
        self.assertEqual(runtime['my_likelihood'](points[:0]).shape, (0,))

    def test_multiple_planets_against_the_real_hip8923_fixture(self):
        import test_astrometry_model as real_fixture
        fixture = real_fixture.AstrometryModelRegressionTests
        fixture.setUpClass()
        self.addCleanup(fixture.doClassCleanups)
        runtime = dict(fixture.functions)
        theta = fixture.parameters
        runtime['mod_fixed_'] = np.full(len(theta), None, dtype=object)
        batch = AstrometryModel(runtime)
        points = np.array([theta, theta * 1.00001, theta * .99999])
        np.testing.assert_allclose(batch(points), [runtime['loglike_AM'](point) for point in points],
                                   rtol=1e-10, atol=1e-7)
        # A second companion must sum sky displacements before projection.
        runtime = dict(runtime)
        runtime['AM_KEPLER_SLICES'] = [slice(0, 7), slice(len(theta), len(theta) + 7)]
        runtime['mod_fixed_'] = np.full(len(theta) + 7, None, dtype=object)
        second_orbit = theta[:7].copy()
        second_orbit[0] *= .4
        second_orbit[1] *= .1
        second_orbit[4:7] *= .7
        points = np.column_stack((points, np.broadcast_to(second_orbit, (len(points), 7))))
        original = fixture.functions['AM_KEPLER_SLICES']
        fixture.functions['AM_KEPLER_SLICES'] = runtime['AM_KEPLER_SLICES']
        try:
            batch = AstrometryModel(runtime)
            np.testing.assert_allclose(batch(points), [runtime['loglike_AM'](point) for point in points],
                                       rtol=1e-10, atol=1e-7)
        finally:
            fixture.functions['AM_KEPLER_SLICES'] = original


class VectorisedJointAstrometryTests(unittest.TestCase):
    def make_model(self, datasets, nplanets=1, fixed_indices=()):
        from astroemperor.astrometry.joint_astrometry import JointAstrometry, reference_state
        from astroemperor.support.vectorised.joint_astrometry import JointAstrometryModel
        import test_joint_astrometry as joint_fixture
        start = 7 * nplanets
        offsets = slice(start, start + 5)
        velocity_index = start + 5
        noise = {name: (start + 6 + 2 * i, start + 7 + 2 * i)
                 for i, name in enumerate(datasets)}
        joint = JointAstrometry(datasets, reference_state(joint_fixture.ANCHOR),
                                 joint_fixture.ANCHOR['ref_epoch'], offsets, velocity_index,
                                 noise, [slice(7 * i, 7 * (i + 1)) for i in range(nplanets)])
        values = np.concatenate([joint_fixture.PLANET.copy() for _ in range(nplanets)]
                                 + [np.array([.2, -.1, .03, .1, -.1, 120.])]
                                 + [np.array([.2, 1.3]) for _ in datasets])
        fixed = np.full(len(values), None, dtype=object)
        for index in fixed_indices:
            fixed[index] = values[index]
        def scalar(theta):
            for index in fixed_indices:
                theta = np.insert(theta, index, fixed[index])
            return sum(joint.components(theta).values())
        runtime = dict(loglike_AM=scalar, joint_astrometry=joint, mod_fixed_=fixed)
        return JointAstrometryModel(runtime), np.delete(values, fixed_indices), joint

    def test_joint_diagonal_correlated_and_calibrated_modes(self):
        from astroemperor.astrometry.joint_astrometry import CatalogueAstrometry, FrameCalibration
        import test_joint_astrometry as fixture
        for correlated, calibration, catalogue, nplanets in itertools.product(
                (False, True), (False, True), (False, True), (0, 1, 2)):
            with self.subTest(correlated=correlated, calibration=calibration,
                              catalogue=catalogue, nplanets=nplanets):
                gaia, design, _ = fixture.scans(fixture.ANCHOR['ref_epoch'], 'DR4', correlated=correlated)
                gaia.parallax_factor_radial = np.linspace(-.5, .5, len(design))
                gaia.fixed_signal = np.linspace(-.1, .1, len(design))
                hip, hip_design, reference = fixture.scans(2448348.75, 'Hip2', residual=True,
                                                           correlated=correlated)
                if calibration:
                    gaia.calibration = FrameCalibration(design[:, :2], [.1, -.2],
                                                          [[.09, .01], [.01, .04]],
                                                          dict(source='fixture', release='DR4', frame='ICRS'))
                    hip.calibration = FrameCalibration(hip_design[:, :2], [.1, -.2],
                                                         [[.09, .01], [.01, .04]],
                                                         dict(source='fixture', release='Hip2', frame='ICRS'))
                if catalogue:
                    hip = CatalogueAstrometry(hip, reference, np.eye(5) + .08,
                                               np.linalg.pinv(hip_design), reference,
                                               dict(reduction='Hip2', source='fixture'))
                model, theta, joint = self.make_model({'Gaia DR4': gaia, 'Hipparcos': hip}, nplanets)
                points = np.array([theta, theta * 1.00001, theta * .99999])
                np.testing.assert_allclose(model(points), [model(point) for point in points],
                                           rtol=1e-11, atol=1e-6)
                for name, values in model.components(points).items():
                    expected = [joint.components(point)[name] for point in points]
                    np.testing.assert_allclose(values, expected, rtol=1e-11, atol=1e-6)
                self.assertEqual(model(points[:0]).shape, (0,))
                np.testing.assert_allclose(model(points[:1]), [model(theta)], rtol=1e-11)
                if correlated:
                    model.chunk_size = 1  # Chunk boundaries cannot affect values.
                    np.testing.assert_allclose(model(points), [model(point) for point in points],
                                               rtol=1e-11, atol=1e-6)

    def test_joint_fixed_parameters_invalid_points_and_rv(self):
        import test_joint_astrometry as fixture
        gaia, _, _ = fixture.scans(fixture.ANCHOR['ref_epoch'], 'DR4')
        model, theta, joint = self.make_model({'Gaia DR4': gaia}, fixed_indices=(7, 12))
        points = np.tile(theta, (5, 1))
        points[1, 3] = 1.1
        points[2, 5] = 0.
        points[3, 11] = -1.  # Gaia jitter after removing two fixed coordinates.
        points[4, 8] = fixture.ANCHOR['parallax'] + 1.
        values = model(points)
        self.assertTrue(np.isfinite(values[0]))
        np.testing.assert_array_equal(values[1:], -np.inf)
        np.testing.assert_allclose(model(np.array([theta, theta * 1.00001])),
                                   [model(theta), model(theta * 1.00001)], rtol=1e-11)
        from astroemperor.support.vectorised.astrometry import expand
        full = expand(np.array([theta, theta * 1.00001]), model.fixed)
        times = np.linspace(-100., 100., 23)
        np.testing.assert_allclose(model.rv_barycentric(full, times),
                                   [joint.rv_barycentric(point, times) for point in full],
                                   rtol=1e-7, atol=1e-7)

    def test_gaussian_calibration_and_bad_covariance_isolation(self):
        from astroemperor.astrometry.joint_astrometry import _gaussian
        from astroemperor.support.vectorised.joint_astrometry import gaussian
        rng = np.random.RandomState(1)
        residual = rng.normal(size=(8, 7))
        for dense, rank, width in itertools.product((False, True), (0, 2), (1., 1e6)):
            factor = rng.normal(size=(7, rank)) * width
            diagonal = rng.uniform(.2, 2., (8, 7))
            covariances = np.array([np.diag(value) + .03 for value in diagonal]) if dense else diagonal
            expected = [_gaussian(r, c, factor)[0] for r, c in zip(residual, covariances)]
            np.testing.assert_allclose(gaussian(residual, covariances, factor), expected,
                                       rtol=1e-9, atol=1e-9)
            self.assertEqual(gaussian(residual[:0], covariances[:0], factor).shape, (0,))
        covariance = np.broadcast_to(np.eye(7), (3, 7, 7)).copy()
        covariance[1, 0, 1] = covariance[1, 1, 0] = 2.
        actual = gaussian(residual[:3], covariance, np.empty((7, 0)))
        self.assertTrue(np.isfinite(actual[[0, 2]]).all())
        self.assertEqual(actual[1], -np.inf)

    def test_generated_joint_likelihood_and_rv_match_scalar(self):
        import test_joint_astrometry as fixture
        from test_vectorised import generate
        case = fixture.JointSimulationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        for mode in ('GDR4_ONLY', 'GDR4_HIAD', 'GDR4_HCAT'):
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()):
                sim = case.simulation(mode)
                sim.astrometric_noise = {'gaia': {'fit_error_scale': True},
                                         'hipparcos': {'fit_jitter': False, 'jitter': .4,
                                                      'fit_error_scale': True}}
                sim.load_data('target')
                sim.set_engine('reddemcee')
                sim.engine_config['vectorised'] = True
                model = sim.prepare_joint_model(2)
                theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                                  for block in model for p in block[block.C_]])
                with tempfile.TemporaryDirectory() as directory:
                    runtime = generate(sim, directory, priors=True)
                    self.assertEqual(runtime['orbital_rv'].__code__.co_argcount, 1)
                    self.assertEqual(runtime['orbital_rv_vectorised'].__code__.co_argcount, 1)
                    self.assertIs(runtime['my_model_vectorised'].orbital,
                                  runtime['orbital_rv_vectorised'])
                    self.assertEqual(runtime['joint_rv_barycentric'].__code__.co_argcount, 1)
                    self.assertEqual(runtime['joint_rv_barycentric_vectorised'].__code__.co_argcount, 1)
                    self.assertIs(runtime['my_model_vectorised'].barycentric,
                                  runtime['joint_rv_barycentric_vectorised'])
                    self.assertEqual(runtime['space_motion'].__code__.co_argcount, 1)
                    self.assertEqual(runtime['space_motion_vectorised'].__code__.co_argcount, 1)
                    points = np.array([theta, theta * 1.00001, theta * .99999])
                    expanded = runtime['_joint_parameter_layout'].expand(points)
                    from astroemperor.astrometry.joint_astrometry import space_motion
                    from astroemperor.support.vectorised.joint_astrometry import motion
                    states = runtime['loglike_AM_vectorised'].states(expanded)
                    times = runtime['_joint_rv_native_times']
                    for state in states:
                        actual = runtime['space_motion'](state)
                        expected = space_motion(state, times)
                        for value, reference in zip(actual, expected):
                            np.testing.assert_allclose(value, reference, rtol=1e-13, atol=1e-15)
                    for batch in (states, states[:1], states[:0]):
                        actual = runtime['space_motion_vectorised'](batch)
                        expected = motion(batch, times)
                        for value, reference in zip(actual, expected):
                            np.testing.assert_allclose(value, reference, rtol=1e-13, atol=1e-15)
                    expected_rv = [runtime['joint_astrometry'].rv_barycentric(
                        point, runtime['joint_rv_times']) for point in expanded]
                    np.testing.assert_allclose(runtime['joint_rv_barycentric_vectorised'](expanded),
                                               expected_rv, rtol=1e-9, atol=1e-7)
                    for point, expected in zip(expanded, expected_rv):
                        np.testing.assert_allclose(runtime['joint_rv_barycentric'](point), expected)
                    # Repeated model calls must not recheck or reconvert the epoch grid.
                    def unexpected_time_conversion(*args):
                        raise AssertionError('RV epochs should already be bound in the script')
                    runtime['joint_astrometry'].rv_native_times = unexpected_time_conversion
                    function = runtime['my_likelihood']
                    np.testing.assert_allclose(function(points), [function(point) for point in points],
                                               rtol=1e-10, atol=1e-6)
                    np.testing.assert_allclose(runtime['my_prior'](points),
                                               [runtime['my_prior'](point) for point in points], rtol=1e-12)
                    prediction, variance = runtime['my_model_vectorised'](points)
                    for i, point in enumerate(points):
                        expected, expected_variance = runtime['my_model'](point)
                        np.testing.assert_allclose(prediction[i], expected, rtol=1e-9, atol=1e-7)
                        np.testing.assert_allclose(variance[i], expected_variance, rtol=1e-13)


if __name__ == '__main__':
    unittest.main()
