"""Optional compiled likelihood accuracy, fallbacks and script integration."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from astroemperor import Simulation
from astroemperor.astrometry.joint_astrometry import FrameCalibration
from astroemperor.astrometry.transit_binning import bin_gdr4_transits
from astroemperor.astrometry.transit_orbits import TransitOrbitGrid
import test_joint_astrometry as fixture
from test_vectorised import generate
import test_vectorised_astrometry as model_fixtures


@unittest.skipUnless(importlib.util.find_spec('numba'), 'optional numba dependency is not installed')
class NumbaAstrometryTests(unittest.TestCase):
    def native(self, numpy_model):
        from astroemperor.support.vectorised.numba_astrometry import NumbaJointAstrometryModel
        return NumbaJointAstrometryModel(dict(joint_astrometry=numpy_model.joint,
            mod_fixed_=numpy_model.fixed, loglike_AM=numpy_model.scalar))

    def test_zero_one_multiple_fixed_planets_and_transit_options(self):
        for planets in (0, 1, 2):
            for mode in ('ccd', 'binned', 'accelerated'):
                with self.subTest(planets=planets, mode=mode):
                    data, _, _ = fixture.scans(fixture.ANCHOR['ref_epoch'], 'DR4')
                    data.transit_id = np.arange(len(data.times)) // 3
                    data.fixed_signal = np.linspace(-.1, .1, len(data.times))
                    data.parallax_factor_radial = np.linspace(-.2, .2, len(data.times))
                    if mode == 'binned':
                        data = bin_gdr4_transits(data)
                    numpy_model, theta, joint = model_fixtures.VectorisedJointAstrometryTests().make_model(
                        {'Gaia DR4': data}, planets, fixed_indices=(2,) if planets else ())
                    if mode == 'accelerated':
                        term = joint.terms['Gaia DR4']
                        term.transit_orbit_grid = TransitOrbitGrid(term.orbit_elapsed, data.transit_id)
                    native = self.native(numpy_model)
                    self.assertEqual(native.effective_backend, 'numba')
                    points = np.array([theta, theta * 1.00001, theta * .99999])
                    for batch in (points, points[:1], points[:0]):
                        expected = numpy_model(batch)
                        actual = native(batch)
                        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-6)
                    self.assertEqual(native(theta), numpy_model(theta))
                    # Every walker must reject independently, without entering
                    # the native kernel with invalid orbital/noise parameters.
                    invalid = points.copy()
                    invalid[0, -1] = -1
                    invalid[1, -2] = np.nan
                    invalid[2, -2] = -1
                    np.testing.assert_array_equal(native(invalid), numpy_model(invalid))
                    invalid_full = native.parameter_layout.expand(points).copy()
                    invalid_full[2, joint.offset_slice.start + 2] = joint.reference[2] + 1
                    if planets:
                        invalid_full[0, 0] = -1
                        invalid_full[1, 3] = 1.1
                    invalid_free = invalid_full[:, native.parameter_layout.free_mask]
                    np.testing.assert_array_equal(np.isfinite(native(invalid_free)),
                                                  np.isfinite(numpy_model(invalid_free)))
                    np.testing.assert_allclose(native(invalid_free), numpy_model(invalid_free),
                                               rtol=2e-10, atol=1e-6)


    def test_dense_calibrated_and_hipparcos_models_fall_back(self):
        for option in ('dense', 'calibrated', 'hipparcos'):
            with self.subTest(option=option):
                data, _, _ = fixture.scans(fixture.ANCHOR['ref_epoch'], 'DR4',
                                            correlated=option == 'dense')
                if option == 'calibrated':
                    data.calibration = FrameCalibration(np.ones((len(data.times), 1)),
                        np.zeros(1), np.eye(1), {'source':'test','release':'DR4','frame':'ICRS'})
                datasets = {'Gaia DR4': data}
                if option == 'hipparcos':
                    datasets['Hipparcos IAD'] = fixture.scans(2448348.75, 'Hip2', residual=True)[0]
                numpy_model, theta, _ = model_fixtures.VectorisedJointAstrometryTests().make_model(datasets)
                with self.assertWarnsRegex(RuntimeWarning, 'using NumPy'):
                    native = self.native(numpy_model)
                self.assertEqual(native.effective_backend, 'numpy')
                points = np.array([theta, theta * 1.00001])
                np.testing.assert_array_equal(native(points), numpy_model(points))

    def test_generated_joint_script_selects_backend_and_retains_scalar_diagnostics(self):
        case = fixture.JointSimulationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = case.simulation('GDR4_ONLY')
            self.assertEqual(sim.astrometry_backend, 'numpy')
            sim.astrometry_backend = 'numba'
            sim.set_engine('reddemcee')
            sim.engine_config['vectorised'] = True
            sim.load_data('target')
            model = sim.prepare_joint_model(1)
            theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                              for block in model for p in block[block.C_]])
            with tempfile.TemporaryDirectory() as directory:
                runtime = generate(sim, directory)
                function = runtime['my_likelihood']
                self.assertEqual(runtime['loglike_AM_vectorised'].effective_backend, 'numba')
                points = np.array([theta, theta * 1.00001])
                self.assertTrue(np.isfinite(function(points)).all())
                np.testing.assert_allclose(function(points), [function(p) for p in points],
                                           rtol=2e-10, atol=1e-6)


class BackendConfigurationTests(unittest.TestCase):
    def test_default_backend_and_invalid_backend_name(self):
        from astroemperor.support.vectorised.generation import write_likelihood
        sim = Simulation()
        self.assertEqual(sim.astrometry_backend, 'numpy')
        sim.astrometry_backend = 'invalid'
        with self.assertRaisesRegex(ValueError, 'astrometry_backend'):
            write_likelihood(sim, io.StringIO())

    def test_missing_optional_dependency_reports_install_instruction(self):
        from pathlib import Path
        from astroemperor.qol_utils import get_support
        source = Path(get_support('vectorised/numba_astrometry.py')).read_text()
        with patch.dict('sys.modules', {'numba': None}):
            with self.assertRaisesRegex(ImportError, r'astroemperor\[numba\]'):
                exec(compile(source, '<missing numba>', 'exec'), {})


if __name__ == '__main__':
    unittest.main()
