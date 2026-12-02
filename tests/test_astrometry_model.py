"""Exercise the generated RV + astrometry model against the AM_mini fixture.

The saved tutorial fit used the former negative sky-orbit convention. Its node
must be shifted by pi for the current positive convention; keeping the old,
narrow node prior excludes that equivalent sky orientation.
"""

from pathlib import Path
import shutil
import tempfile
import unittest

import kepler
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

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
        fixture_source = Path(__file__).resolve().parents[1] / 'docs' / 'tutorials' / 'datafiles' / 'HIP8923'
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        fixture_root = Path(temporary.name)
        copied = fixture_root / 'datafiles' / 'HIP8923'
        shutil.copytree(fixture_source, copied)
        cls.original_hip = pd.read_csv(copied / 'AM' / 'HIP8923_hip2.abs', sep=r'\s+')
        cls.original_hip = cls.original_hip.loc[cls.original_hip.SRES > 0].reset_index(drop=True)
        # These explicit conventions define a historical numerical benchmark;
        # they do not validate the old export's physical clock or F2 scaling.
        wrapper = DataWrapper('HIP8923', read_loc=str(fixture_root) + '/', include=['RV', 'AM'],
                              astrometry_iad_options={'HIPP2': {
                                  'input_state': 'original', 'time_scale': 'tcb',
                                  'source': 'historical regression benchmark; stored errors and TCB convention',
                              }})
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
        functions, theta = self.functions, self.parameters.copy()
        orbit = functions['astrometry_iad_model'](theta)
        state = functions['fitted_reference_state'](theta[functions['AM_OFFSET_SLICE']])
        source = functions['IAD_SOURCES']['HIPP2']
        residual = self.original_hip.RES.to_numpy() + .140 - functions['predict_iad'](source, orbit, state)
        jitter = theta[functions['AM_JITTER_INDICES']['HIPP2']]
        variance = self.original_hip.SRES.to_numpy()**2 + 2.25**2 + jitter**2
        expected = norm.logpdf(residual, scale=np.sqrt(variance)).sum()
        gost = functions['_prepare_gost_inputs'](orbit, functions['obs_lin_prop_PA'](state))
        scale = theta[functions['AM_SCALAR_INDICES']['CATALOGUES']]
        for catalogue in functions['CATALOG_SOURCES'].values():
            prediction = catalogue['GSV'] @ gost[catalogue['mask']]
            expected += multivariate_normal.logpdf(catalogue['observed'], mean=prediction,
                                                    cov=catalogue['covariance'] * scale**2)
        actual = float(functions['loglike_AM'](theta))
        self.assertAlmostEqual(actual, expected, places=8)
        self.assertTrue(np.isfinite(self.rv_log_likelihood(theta) + actual))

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
