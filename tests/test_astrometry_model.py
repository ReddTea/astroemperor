"""Exercise the generated RV + astrometry model against the AM_mini fixture.

The saved tutorial fit used the former negative sky-orbit convention. Its node
must be shifted by pi for the current positive convention; keeping the old,
narrow node prior excludes that equivalent sky orientation.
"""

from pathlib import Path
import tempfile
import unittest

import kepler
import numpy as np
import pandas as pd

from astroemperor.block_repo import (
    AstrometryJitterBlock,
    AstrometryKeplerianBlock,
    AstrometryOffsetBlock,
    JitterBlock,
    OffsetBlock,
)
from astroemperor.emp_model import ReddModel
from astroemperor.qol_utils import DataWrapper, get_support


class AstrometryModelRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_root = Path(__file__).resolve().parents[1] / 'docs' / 'tutorials'
        wrapper = DataWrapper('HIP8923', read_loc=str(fixture_root) + '/',
                              include=['RV', 'AM'])
        rv_data = wrapper.get_data__()
        blocks = [AstrometryKeplerianBlock(0, 1, False), OffsetBlock(3),
                  JitterBlock(3), AstrometryOffsetBlock(5),
                  AstrometryJitterBlock(2)]
        offset = 0
        for block in blocks:
            block.slice = slice(offset, offset + len(block))
            offset += len(block)
        model = ReddModel(blocks, data_RV=rv_data, data_AM=wrapper['AM'])
        model.nins__ = 3
        model.cornums = np.zeros(3, dtype=int)
        model.switch_AM = True

        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        (Path(temporary.name) / 'temp').mkdir()
        script_path = Path(model.write_model(loc=temporary.name))
        namespace = {'np': np, 'pd': pd, 'kepler': kepler,
                     'A_': [], 'mod_fixed_': []}
        exec(compile(script_path.read_text(), str(script_path), 'exec'), namespace)
        cls.functions = namespace
        cls.old_node_parameters = np.array([
            5156.654, 49.224, 4.919, .005, .932, .429, 1.731,
            -29.846, -38.360, 29.177, 1.728, 2.818, 1.003,
            .602, .427, .011, .222, -.233, .950, 1.112,
        ])
        cls.parameters = cls.old_node_parameters.copy()
        cls.parameters[6] += np.pi

    @classmethod
    def rv_log_likelihood(cls, parameters):
        model, variance = cls.functions['my_model'](parameters.copy())
        residual = cls.functions['Y_'] - model
        return float(-0.5 * np.sum(
            residual**2 / variance + np.log(variance) + np.log(2 * np.pi)))

    def test_am_mini_likelihood_with_current_node_convention(self):
        am_log_likelihood = float(self.functions['loglike_AM'](
            self.parameters.copy()))
        combined = self.rv_log_likelihood(self.parameters) + am_log_likelihood
        self.assertAlmostEqual(combined, -262.44492658, delta=0.01)

    def test_old_node_prior_excludes_the_equivalent_good_fit(self):
        old_node_am = float(self.functions['loglike_AM'](
            self.old_node_parameters.copy()))
        new_node_am = float(self.functions['loglike_AM'](
            self.parameters.copy()))
        self.assertLess(old_node_am, -3000)
        self.assertGreater(new_node_am - old_node_am, 3000)
        # A node rotation changes the sky orientation, not the RV prediction.
        self.assertAlmostEqual(self.rv_log_likelihood(self.parameters),
                               self.rv_log_likelihood(self.old_node_parameters))

    def test_plot_helpers_agree_with_fitted_orbit(self):
        namespace = dict(self.functions)
        helper_path = Path(get_support('astrometry/plot.00'))
        exec(compile(helper_path.read_text(), str(helper_path), 'exec'), namespace)
        orbit_parameters = self.parameters[:7]
        parallax = self.functions['AM_PLX_ref'] - self.parameters[15]
        fitted = self.functions['calc_astro_new'](orbit_parameters, parallax)
        plotted = namespace['calc_astro_new_t'](
            orbit_parameters, parallax,
            tt=self.functions['time_iad_all'] - self.functions['common_t'])
        np.testing.assert_allclose(plotted, fitted, rtol=1e-12, atol=1e-12)
        hip_plotted = namespace['calc_astro_hipp_binned'](
            orbit_parameters, parallax, self.functions['data_iad_hipp'])
        np.testing.assert_allclose(hip_plotted,
                                   fitted[:, :self.functions['N_HIPP']],
                                   rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
