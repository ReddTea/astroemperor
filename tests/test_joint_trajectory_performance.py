"""Guard trajectory optimizations against the original Cartesian equations."""

import unittest

import kepler
import numpy as np
from astropy.time import Time

from astroemperor.astrometry.joint_astrometry import (
    AU_M, AUYR_KMS, DAY_S, MAS_PER_DEG, MAS_PER_RAD, YEAR,
    EpochAstrometry, JointAstrometry, perspective_rv, predict_al as scalar_predict_al,
)
from astroemperor.param_repo import ParameterLayout
from astroemperor.support.vectorised.joint_astrometry import (
    JointAstrometryModel, predict_al,
)


def cartesian_basis(ra, dec):
    """Independent, explicit ICRS unit vectors used before projection fusion."""
    ra, dec = np.deg2rad([ra, dec])
    return np.array([
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)],
        [-np.sin(ra), np.cos(ra), 0.],
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)],
    ])


def cartesian_motion(state, times):
    radial, east, north = cartesian_basis(*state[:2])
    velocity = (state[3] * east + state[4] * north
                + state[5] * state[2] / AUYR_KMS * radial) / MAS_PER_RAD
    position = radial + ((times - state[6]) / YEAR)[:, None] * velocity
    return position, velocity


def cartesian_al(data, state, orbits, elapsed):
    """Retain 3D propagation and reflex vectors as the numerical reference."""
    position, _ = cartesian_motion(state, data.times)
    radial, east, north = cartesian_basis(*state[:2])
    for period, amplitude, phase, eccentricity, omega, inc, node in orbits:
        anomaly = kepler.solve(2 * np.pi / period * elapsed + phase,
                               np.full(len(elapsed), eccentricity))
        root = np.sqrt(1 - eccentricity**2)
        x, y = np.cos(anomaly) - eccentricity, root * np.sin(anomaly)
        u = np.cos(omega) * x - np.sin(omega) * y
        v = np.sin(omega) * x + np.cos(omega) * y
        axis = amplitude * period * DAY_S * root / (2 * np.pi * np.sin(inc) * AU_M)
        reflex = ((u * np.sin(node) + v * np.cos(node) * np.cos(inc))[:, None] * east
                  + (u * np.cos(node) - v * np.sin(node) * np.cos(inc))[:, None] * north
                  + (v * np.sin(inc))[:, None] * radial)
        position += axis * state[2] / MAS_PER_RAD * reflex
    radial0, east0, north0 = cartesian_basis(*data.tangent_point)
    denominator = position @ radial0
    if data.parallax_factor_radial is not None:
        denominator += data.parallax_factor_radial * state[2] / MAS_PER_RAD
    denominator = np.where(denominator > 0, denominator, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        east = (position @ east0) * MAS_PER_RAD / denominator
        north = (position @ north0) * MAS_PER_RAD / denominator
        result = data.scan_ra * east + data.scan_dec * north
        result += data.parallax_factor * state[2] / denominator
    if data.reference_al is not None:
        result -= data.reference_al
    if data.fixed_signal is not None:
        result += data.fixed_signal
    return result


def cartesian_rv(state, times):
    position, velocity = cartesian_motion(state, times)
    radial_velocity = (position @ velocity) / np.linalg.norm(position, axis=1)
    return 1000 * (radial_velocity * MAS_PER_RAD / state[2] * AUYR_KMS - state[5])


def epochs(tangent=(70., -30.)):
    elapsed = np.linspace(-60., 70., 19) * YEAR
    angles = np.linspace(-1., 9., len(elapsed))
    return EpochAstrometry(
        times=2457000. + elapsed, scan_ra=np.sin(angles), scan_dec=np.cos(angles),
        parallax_factor=np.sin(elapsed / YEAR), tangent_point=tangent,
        observed=np.sin(angles) * .03, covariance=np.linspace(.3, .8, len(elapsed)),
        provenance={'release': 'DR4', 'source': 'trajectory regression'},
        reference_al=np.cos(angles) * 4., fixed_signal=np.sin(angles) * .2,
        parallax_factor_radial=np.linspace(-.8, .9, len(elapsed)))


def orbital_batches(rng, count, npoints):
    result = []
    for _ in range(count):
        orbit = np.column_stack((
            rng.uniform(30., 20000., npoints), rng.uniform(0., 2000., npoints),
            rng.uniform(-10., 10., npoints), rng.uniform(0., .98, npoints),
            rng.uniform(-np.pi, np.pi, npoints), rng.uniform(.01, np.pi - .01, npoints),
            rng.uniform(-np.pi, np.pi, npoints)))
        orbit[0, 3] = 0.  # Circular and nearly parabolic orbits share a batch.
        orbit[-1, 3] = .999
        result.append(orbit)
    return result


class JointTrajectoryRegressionTests(unittest.TestCase):
    def test_projected_al_matches_cartesian_for_zero_one_and_three_companions(self):
        rng = np.random.default_rng(8821)
        data = epochs()
        count = 18
        states = np.column_stack((
            rng.uniform(-360., 720., count), rng.uniform(-89., 89., count),
            rng.uniform(.05, 2000., count), rng.uniform(-2e5, 2e5, count),
            rng.uniform(-2e5, 2e5, count), rng.uniform(-1000., 1000., count),
            rng.uniform(2440000., 2460000., count)))
        # Tiny offsets probe cancellation in the projection; poles and large
        # proper motions probe geometry outside the usual nearby-source regime.
        states[:3, :2] = [[70., -30.], [70. + 1e-9, -30. - 1e-9], [430., -30.]]
        states[3:5, 1] = [-89.999999, 89.999999]
        for companions in (0, 1, 3):
            orbits = orbital_batches(rng, companions, count)
            elapsed = data.times - 2456543.21
            expected = np.array([cartesian_al(data, state, [o[i] for o in orbits], elapsed)
                                 for i, state in enumerate(states)])
            actual = predict_al(data, states, orbits, 2456543.21)
            with self.subTest(companions=companions):
                np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
                np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-6, equal_nan=True)
                scalar = [scalar_predict_al(data, state, [o[i] for o in orbits], 2456543.21)
                          for i, state in enumerate(states)]
                np.testing.assert_allclose(scalar, expected, rtol=2e-11, atol=2e-6, equal_nan=True)
                # Explicit elapsed clocks must take precedence over phase_epoch.
                override = elapsed * 1.00001 + .123
                expected_override = np.array([
                    cartesian_al(data, state, [o[i] for o in orbits], override)
                    for i, state in enumerate(states)])
                np.testing.assert_allclose(
                    predict_al(data, states, orbits, -123., override), expected_override,
                    rtol=2e-11, atol=2e-6, equal_nan=True)

    def test_near_and_behind_tangent_plane_keep_the_original_validity_boundary(self):
        data = epochs((0., 0.))
        states = np.tile([0., 0., 100., 0., 0., 0., 2457000.], (6, 1))
        states[:, 0] = [0., 89.999, 89.999999, 90.000001, 90.001, 180.]
        elapsed = data.times - 2457000.
        expected = np.array([cartesian_al(data, state, [], elapsed) for state in states])
        actual = predict_al(data, states, [], 2457000.)
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-6, equal_nan=True)
        self.assertTrue(np.isfinite(actual[0]).all())
        self.assertTrue(np.isnan(actual[-1]).all())

    def test_joint_fixed_parameters_and_both_orbital_clocks_match_cartesian(self):
        rng = np.random.default_rng(722)
        data = epochs()
        reference = np.array([70., -30., 65., 200., -90., 120., 2457000.])
        for clock in ('tcb', 'tdb'):
            for companions in (0, 1, 3):
                start = 7 * companions
                slices = [slice(7 * i, 7 * (i + 1)) for i in range(companions)]
                joint = JointAstrometry({'Gaia DR4': data}, reference, 2456543.21,
                                         slice(start, start + 5), start + 5,
                                         {'Gaia DR4': (start + 6, start + 7)}, slices,
                                         orbit_time_scale=clock)
                orbital = orbital_batches(rng, companions, 1)
                full = np.concatenate([o[0] for o in orbital]
                                      + [np.array([.2, -.1, .03, .1, -.1, 120., .2, 1.3])])
                fixed = np.full(len(full), None, dtype=object)
                for index in (start + 2, start + 5, start + 7):
                    fixed[index] = full[index]
                layout = ParameterLayout(fixed)
                def scalar(theta):
                    return sum(joint.components(layout.expand(theta)).values())
                model = JointAstrometryModel(dict(loglike_AM=scalar, joint_astrometry=joint,
                                                  mod_fixed_=fixed))
                points = np.tile(full[layout.free_mask], (3, 1))
                points[1] += .00001
                points[2] -= .00001
                expanded = layout.expand(points)
                states = np.tile(reference, (len(points), 1))
                offsets = expanded[:, start:start + 5]
                states[:, 0] -= offsets[:, 0] / (MAS_PER_DEG * np.cos(np.deg2rad(reference[1])))
                states[:, 1] -= offsets[:, 1] / MAS_PER_DEG
                states[:, 2:5] -= offsets[:, 2:5]
                states[:, 5] = expanded[:, start + 5]
                if clock == 'tcb':
                    orbit_elapsed = data.times - joint.phase_epoch
                else:
                    orbit_elapsed = (Time(data.times, format='jd', scale='tcb').tdb
                                     - Time(joint.phase_epoch, format='jd', scale=clock)).to_value('day')
                expected = []
                for i, state in enumerate(states):
                    prediction = cartesian_al(data, state, [expanded[i, s] for s in slices], orbit_elapsed)
                    variance = expanded[i, start + 7]**2 * data.covariance + expanded[i, start + 6]**2
                    residual = data.observed - prediction
                    expected.append(-.5 * np.sum(residual**2 / variance + np.log(variance)
                                                 + np.log(2 * np.pi)))
                with self.subTest(clock=clock, companions=companions):
                    np.testing.assert_allclose(model(points), expected, rtol=2e-9, atol=1e-5)
                    np.testing.assert_allclose([model(point) for point in points], expected,
                                               rtol=2e-9, atol=1e-5)
                    self.assertEqual(model(points[:0]).shape, (0,))
                    elapsed = np.linspace(-40000., 40000., 13)
                    native = Time(joint.phase_epoch, elapsed, format='jd', scale=clock).tcb.jd
                    expected_rv = np.array([cartesian_rv(state, native) for state in states])
                    np.testing.assert_allclose(model.rv_barycentric(expanded, elapsed), expected_rv,
                                               rtol=1e-9, atol=2e-6)
                    np.testing.assert_allclose([joint.rv_barycentric(point, elapsed) for point in expanded],
                                               expected_rv, rtol=1e-9, atol=2e-6)

    def test_barycentric_rv_preserves_velocity_reversal_after_observer_passage(self):
        reference = np.array([70., -30., 1000., 0., 0., -500., 2457000.])
        joint = JointAstrometry({}, reference, reference[6], slice(0, 5), 5, {}, [])
        model = JointAstrometryModel(dict(loglike_AM=lambda x: 0., joint_astrometry=joint,
                                          mod_fixed_=np.full(6, None, dtype=object)))
        points = np.array([[0., 0., 0., 0., 0., -500.],
                           [0., 0., 0., 500., -300., -500.],
                           [0., 0., 0., 0., 0., 500.]])
        crossing_years = -MAS_PER_RAD * AUYR_KMS / (reference[2] * reference[5])
        elapsed = crossing_years * YEAR * np.array([0., .5, .999, 1.001, 1.5, 2.])
        native = joint.rv_native_times(elapsed)
        expected = np.array([cartesian_rv(joint.state(point), native) for point in points])
        actual = model.rv_barycentric(points, elapsed)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=2e-6)
        np.testing.assert_allclose([joint.rv_barycentric(point, elapsed) for point in points], expected,
                                   rtol=1e-11, atol=2e-6)
        np.testing.assert_allclose(actual[0, :3], 0., atol=2e-6)
        np.testing.assert_allclose(actual[0, 3:], 1e6, atol=2e-6)

    def test_perspective_rv_matches_cartesian_across_sky_and_motion_scales(self):
        rng = np.random.default_rng(602)
        count = 24
        states = np.column_stack((
            rng.uniform(-720., 720., count), rng.uniform(-89.99999, 89.99999, count),
            10**rng.uniform(-3., 3., count), rng.uniform(-2e5, 2e5, count),
            rng.uniform(-2e5, 2e5, count), rng.uniform(-2000., 2000., count),
            np.full(count, 2457000.)))
        states[:3, 3:5] = [[0., 0.], [1e-8, -1e-8], [2e5, -2e5]]
        states[3, 5] = 0.
        times = 2457000. + YEAR * np.array([-10000., -100., -1., 0., 1., 100., 10000.])
        expected = np.array([cartesian_rv(state, times) for state in states])
        actual = perspective_rv(states, times)
        scalar = np.array([perspective_rv(state, times) for state in states])
        away_from_epoch = times != 2457000.
        np.testing.assert_allclose(actual[:, away_from_epoch], expected[:, away_from_epoch],
                                   rtol=2e-11, atol=2e-6)
        np.testing.assert_allclose(scalar[:, away_from_epoch], expected[:, away_from_epoch],
                                   rtol=2e-11, atol=2e-6)
        # The correction is exactly zero at the state epoch. For a distant
        # source with huge transverse motion, Cartesian dot-product roundoff
        # can dominate that zero, so check the physical identity directly.
        np.testing.assert_allclose(actual[:, ~away_from_epoch], 0., atol=2e-6)
        np.testing.assert_allclose(scalar[:, ~away_from_epoch], 0., atol=2e-6)


if __name__ == '__main__':
    unittest.main()
