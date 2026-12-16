"""Transit acceleration accuracy, grouping lifecycle, and unchanged CCD inputs."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from astroemperor.astrometry.joint_astrometry import kepler_coordinates
from astroemperor.astrometry.transit_orbits import TransitOrbitGrid
from astroemperor.support.vectorised.joint_astrometry import coordinates
import test_joint_astrometry as fixture

PLANET = fixture.PLANET
from test_vectorised import generate


class TransitOrbitTests(unittest.TestCase):
    def test_scalar_batch_empty_and_extreme_orbits_match_full_solves(self):
        rng = np.random.default_rng(42)
        centres = np.linspace(-8000., 9000., 16)
        elapsed = np.repeat(centres, 9) + np.tile(np.linspace(-20, 20, 9) / 86400, 16)
        # IDs above 2**53 must not pass through floats; CCD order need not be sorted.
        identifiers = np.repeat(2**60 + np.arange(16), 9)
        order = rng.permutation(len(elapsed))
        elapsed, identifiers = elapsed[order], identifiers[order]
        original = elapsed.copy()
        grid = TransitOrbitGrid(elapsed, identifiers)
        self.assertEqual(len(grid.centres), 16)
        orbits = np.tile(PLANET, (80, 1))
        orbits[:, 0] = np.geomspace(.001, 10000, len(orbits))
        orbits[:, 2] = rng.uniform(-10, 10, len(orbits))
        orbits[:, 3] = rng.uniform(0, .99, len(orbits))
        orbits[:3, 3] = [0., .9999, .9999999]
        for batch in (orbits, orbits[:1], orbits[:0]):
            for actual, expected in zip(grid.coordinates(batch), coordinates(batch, elapsed)):
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=2e-8)
        for orbit in orbits:
            for actual, expected in zip(grid.coordinates(orbit), kepler_coordinates(orbit, elapsed)):
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=2e-8)
        np.testing.assert_array_equal(elapsed, original)
        self.assertFalse(np.shares_memory(grid.elapsed, elapsed))

    def test_typical_orbits_solve_only_transit_centres(self):
        import kepler
        elapsed = np.repeat(np.linspace(9000., 11000., 63), 9)
        elapsed += np.tile(np.linspace(-20., 20., 9) / 86400, 63)
        grid = TransitOrbitGrid(elapsed, np.repeat(np.arange(63), 9))
        orbits = np.tile(PLANET, (128, 1))
        orbits[:, 0] = np.linspace(75., 90., len(orbits))
        orbits[:, 3] = np.linspace(.2, .5, len(orbits))
        expected = coordinates(orbits, elapsed)
        with patch('astroemperor.astrometry.transit_orbits.kepler.solve', wraps=kepler.solve) as solve:
            actual = grid.coordinates(orbits)
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(solve.call_args.args[0].shape, (128, 63))
        for value, reference in zip(actual, expected):
            np.testing.assert_allclose(value, reference, rtol=0, atol=5e-12)

    def test_missing_ids_rejected_and_fallback_remains_exact(self):
        for ids in (None, [1], [1, None]):
            with self.assertRaisesRegex(ValueError, 'ID|IDs'):
                TransitOrbitGrid([0., 1.], ids)
        grid = TransitOrbitGrid(np.array([-10., 10.]), [1, 1])
        orbit = PLANET.copy()
        orbit[0], orbit[2], orbit[3] = .001, 0., .99999
        for actual, expected in zip(grid.coordinates(orbit), kepler_coordinates(orbit, grid.elapsed)):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_generated_models_reuse_grouping_and_preserve_epoch_inputs(self):
        case = fixture.JointSimulationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.gaia.transit_id = np.arange(len(case.gaia.times), dtype=np.int64) // 3
        snapshots = {name: getattr(case.gaia, name).copy() for name in
                     ('times', 'transit_id', 'observed', 'covariance', 'scan_ra', 'scan_dec')}
        with contextlib.redirect_stdout(io.StringIO()):
            sim = case.simulation('GDR4_ONLY')
            self.assertFalse(sim.gdr4_transit_acceleration)
            sim.gdr4_transit_binning = False
            sim.gdr4_transit_acceleration = True
            sim.load_data('target')
            grid = sim._joint_settings['gdr4_transit_grid']
            sim.set_engine('reddemcee')
            sim.engine_config['vectorise'] = True
            sim.prepare_joint_model(0)
            with patch.object(TransitOrbitGrid, '__init__', side_effect=AssertionError('regrouped')):
                for nplanets in (0, 1, 2):
                    if nplanets:
                        sim.add_keplerian()
                        sim.apply_conditions()
                        sim.update_model()
                    model = sim.model
                    theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                                      for block in model for p in block[block.C_]])
                    with tempfile.TemporaryDirectory() as directory:
                        runtime = generate(sim, directory)
                        term = runtime['joint_astrometry'].terms['Gaia DR4']
                        self.assertEqual(len(term.geometry.times), len(case.gaia.times))
                        self.assertIs(sim._joint_settings['gdr4_transit_grid'], grid)
                        points = np.array([theta, theta * 1.00001])
                        accelerated = runtime['my_likelihood'](points)
                        scalar = np.array([runtime['my_likelihood'](p) for p in points])
                        del term.transit_orbit_grid
                        full = runtime['my_likelihood'](points)
                        np.testing.assert_allclose(accelerated, full, rtol=1e-10, atol=1e-6)
                        np.testing.assert_allclose(accelerated, scalar, rtol=1e-10, atol=1e-6)
        for name, original in snapshots.items():
            np.testing.assert_array_equal(getattr(case.gaia, name), original)


if __name__ == '__main__':
    unittest.main()
