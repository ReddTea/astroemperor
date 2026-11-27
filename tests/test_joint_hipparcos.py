"""Scientific checks for Hipparcos epoch and compressed catalogue data."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from astropy.time import Time
from scipy.linalg import cholesky, solve_triangular

from astroemperor.astrometry.joint_astrometry import CATALOGUE_ORDER, predict_al
from astroemperor.astrometry.joint_hipparcos import load_hip2_iad, load_hipparcos_catalogue


def scans():
    rng = np.random.default_rng(64426)
    elapsed = np.linspace(-1.47, 1.67, 31)
    angles = rng.uniform(-np.pi, np.pi, elapsed.size)
    return pd.DataFrame(dict(
        BJD=2448349.0625 + 365.25 * elapsed, EPOCH=elapsed,
        PARF=np.sin(2 * np.pi * elapsed + 0.8), CPSI=np.sin(angles),
        SPSI=np.cos(angles), RES=0.5 * np.cos(4.0 * elapsed + angles),
        SRES=np.linspace(0.8, 2.1, elapsed.size), IORB=np.arange(elapsed.size),
    ))


def reference(solution_type=5):
    return dict(ra=197.5, dec=24.0, ref_epoch=2448349.0625, parallax=31.0,
                pmra=-183.0, pmdec=71.0, accra=5.0, accdec=-3.0,
                jerkra=-4.0, jerkdec=7.0, frame='Hipparcos-2',
                solution_type=solution_type)


def load_abs(tmp_path, scans, solution_type=5, **kwargs):
    path = tmp_path / 'hip2.abs'
    scans.to_csv(path, sep=' ', index=False)
    return load_hip2_iad(path, reference=reference(solution_type),
                         source='synthetic repaired IAD', time_scale='tcb', **kwargs)


def write_javatool(path, rows, expected, solution_type=7, rejected=0):
    preamble = '\n'.join([
        '# Java Tool fixture', '#', '#', '#', '#', '#',
        f'# 64426 64426 {len(rows)} 0 {solution_type} 0 1.3 0', '#',
        f'# 7.1 0.65 0 {expected} {rejected}', '#',
        '# 197.5 24 31 -183 71 1 1 1 1 1 5 -3 1 1 --- --- --- --- --- --- --- --- ---',
        '#', '# IORB EPOCH PARF CPSI SPSI RES SRES',
    ])
    columns = ['IORB', 'EPOCH', 'PARF', 'CPSI', 'SPSI', 'RES', 'SRES']
    path.write_text(preamble + '\n' + rows[columns].to_csv(sep=' ', index=False, header=False))


class HipparcosJointTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp_path = Path(directory.name)
        self.scans = scans()

    def test_recalibrated_path_and_residual_are_consistent(self):
        for solution_type in (5, 7, 9):
            with self.subTest(solution_type=solution_type):
                self.check_recalibrated_path(solution_type)


    def check_recalibrated_path(self, solution_type):
        tmp_path, scans = self.tmp_path, self.scans
        ref = reference(solution_type)
        elapsed = scans.EPOCH.to_numpy()
        east, north = elapsed * ref['pmra'], elapsed * ref['pmdec']
        if solution_type >= 7:
            east += 0.5 * elapsed**2 * ref['accra']
            north += 0.5 * elapsed**2 * ref['accdec']
        if solution_type == 9:
            east += elapsed**3 / 6 * ref['jerkra']
            north += elapsed**3 / 6 * ref['jerkdec']
        fixed_reference = 0.19 * elapsed**2
        original_path = east * scans.CPSI + north * scans.SPSI + scans.PARF * ref['parallax']

        data = load_abs(tmp_path, scans, solution_type, reference_extra_al=fixed_reference)

        assert_allclose(data.reference_al + data.observed,
                        original_path + scans.RES + 0.140 + fixed_reference)
        assert_allclose(data.covariance, scans.SRES**2 + 2.25**2)
        assert data.provenance['recalibrated']
        assert data.provenance['fixed_dispersion_applied_mas'] == 2.25
        assert data.provenance['reference_extra_al']
        assert np.linalg.norm(data.observed - scans.RES) > 0.1


    def test_ready_input_preserves_errors_residuals_and_correlations(self):
        tmp_path, scans = self.tmp_path, self.scans
        variances = scans.SRES.to_numpy()**2
        covariance = np.diag(variances) + 0.04 * (np.eye(len(scans), k=1) + np.eye(len(scans), k=-1))
        # The negative error flags an epoch; the original input row ordering also
        # determines which rows and columns to remove from the full covariance.
        scans.loc[2, 'SRES'] *= -1
        accepted = scans.SRES.to_numpy() > 0

        ready = load_abs(tmp_path, scans, input_state='recalibrated', covariance=covariance)
        assert_allclose(ready.observed, scans.RES[accepted])
        assert_allclose(ready.covariance, covariance[np.ix_(accepted, accepted)])
        assert ready.provenance['fixed_dispersion_applied_mas'] == 0
        assert ready.provenance['residual_offset_applied_mas'] == 0
        assert ready.provenance['rejected_rows'] == 1

        original = load_abs(tmp_path, scans, covariance=covariance, published_error_scale=1.2)
        expected = covariance[np.ix_(accepted, accepted)] / 1.2**2 + 2.25**2 * np.eye(accepted.sum())
        assert_allclose(original.covariance, expected)
        with self.assertRaisesRegex(ValueError, 'requires original input'):
            load_abs(tmp_path, scans, input_state='recalibrated', published_error_scale=1.2)


    @skipUnless(find_spec("htof") is not None, "HTOF is an optional Hipparcos importer")
    def test_javatool_importer_rejects_flagged_rows_and_uses_original_errors(self):
        from htof.special_parse import Hipparcos2Recalibrated

        tmp_path, scans = self.tmp_path, self.scans
        path = tmp_path / 'H064426.d'
        rows = scans.copy()
        rows.loc[2, 'SRES'] *= -1
        write_javatool(path, rows, expected=len(rows), rejected=1)

        imported = load_hip2_iad(path)
        expected = load_abs(tmp_path, scans.drop(index=2), solution_type=7)
        htof = Hipparcos2Recalibrated(residual_offset=0.140, cosmic_dispersion=2.25)
        htof.parse('64426', str(tmp_path))

        assert_allclose(imported.covariance, expected.covariance)
        assert_allclose(imported.reference_al, expected.reference_al)
        assert_allclose(imported.observed, expected.observed)
        assert_allclose(imported.covariance, htof.along_scan_errs**2)
        # HTOF refits with converted Julian years. EMPEROR reconstructs the
        # source model using native EPOCH, so the refits agree to sub-µas.
        assert_allclose(imported.observed, htof.residuals, atol=1e-3)
        expected_times = Time(scans.BJD.drop(index=2), format='jd', scale='tt').tcb.jd
        assert_allclose(imported.times, expected_times, rtol=0, atol=1e-8)
        assert imported.provenance['hip_id'] == 64426
        assert imported.provenance['rejected_rows'] == 1
        assert 2 not in imported.transit_id

    @skipUnless(find_spec("htof") is not None, "HTOF is an optional Hipparcos importer")
    def test_javatool_repair_keeps_epoch_and_residual_associations(self):
        scans = self.scans
        sigma = scans.SRES.to_numpy()
        design = np.array([scans.CPSI, scans.SPSI, scans.PARF,
                           scans.CPSI * scans.EPOCH, scans.SPSI * scans.EPOCH]).T
        delta = np.linalg.lstsq(design / sigma[:, None], scans.RES / sigma, rcond=None)[0]
        scans['RES'] -= design @ delta  # exact residuals of the published fit

        # Reproduce the Java Tool bug: one spurious scan geometry row, with
        # the residual fields shifted separately and its last residual copied.
        extra = scans.iloc[[5]].copy()
        extra['IORB'] = 12345
        extra['EPOCH'] = 0.1
        extra['CPSI'], extra['SPSI'], extra['PARF'] = 0.0, 1.0, -0.3
        raw = pd.concat([scans.iloc[:5], extra, scans.iloc[5:]], ignore_index=True)
        for column in ('RES', 'SRES'):
            raw[column] = np.r_[scans[column], scans[column].iloc[-1]]
        path = self.tmp_path / 'H064426.d'
        write_javatool(path, raw, expected=len(scans), solution_type=5)

        imported = load_hip2_iad(path)
        expected = load_abs(self.tmp_path, scans)
        assert imported.provenance['java_tool_repaired_rows'] == 1
        assert_allclose(imported.transit_id, expected.transit_id)
        assert_allclose(imported.observed, expected.observed)
        assert_allclose(imported.covariance, expected.covariance)

    def test_catalogue_operator_matches_an_explicit_fit_to_curved_orbit(self):
        tmp_path, scans = self.tmp_path, self.scans
        iad = load_abs(tmp_path, scans)
        time0 = iad.provenance['reference_epoch']
        catalogue = load_hipparcos_catalogue(source='recalibrated synthetic IAD compression',
                                             reduction='Hip2_recalibrated', recalibrated_iad=iad)
        state = [*iad.tangent_point, 29.0, -180.0, 69.0, 90.0, time0]
        orbit = (424.0, 3000.0, 1.6, 0.3, 0.6, 1.1, 2.4)
        al_delta = predict_al(iad, state, [orbit], phase_epoch=time0)

        elapsed = scans.EPOCH.to_numpy()
        design = np.array([scans.CPSI, scans.SPSI, scans.PARF,
                           elapsed * scans.CPSI, elapsed * scans.SPSI]).T
        sigma = np.sqrt(iad.covariance)
        fit = np.linalg.lstsq(design / sigma[:, None], al_delta / sigma, rcond=None)[0]
        projected = catalogue.reference + catalogue.operator @ al_delta
        assert_allclose(projected, catalogue.reference + fit)
        assert_allclose(catalogue.operator @ design, np.eye(5), atol=2e-15)
        assert_allclose(catalogue.covariance, np.linalg.inv((design / sigma[:, None]).T @ (design / sigma[:, None])))
        # An instantaneous transverse orbit velocity at the reference epoch is
        # different from the finite-window slope of the same curved trajectory.
        step = 1e-3
        epoch_only = replace(iad, times=[time0 - step, time0 + step], scan_ra=[1, 1], scan_dec=[0, 0],
                             parallax_factor=[0, 0], observed=[0, 0], covariance=[1, 1],
                             reference_al=None, transit_id=None)
        instantaneous = np.diff(predict_al(epoch_only, state, [orbit], phase_epoch=time0))[0] * 365.25 / (2 * step)
        assert abs(projected[3] - instantaneous) > 1.0

    def test_standalone_catalogue_keeps_separate_covariances(self):
        tmp_path, scans = self.tmp_path, self.scans
        iad = load_abs(tmp_path, scans, input_state='recalibrated')
        # The catalogue may provide a full covariance distinct from the inverse
        # normal matrix used to form its estimator (e.g. a fixed external scale).
        ref = reference()
        vector = [0.0, 0.0, ref['parallax'], ref['pmra'], ref['pmdec']]
        geometry = replace(iad, provenance=dict(iad.provenance, reduction='Hip2'),
                           observed=np.zeros(len(scans)))
        independent_cov = np.diag([0.5, 0.6, 0.7, 0.4, 0.3])
        independent_cov[2, 3] = independent_cov[3, 2] = 0.17
        estimator_cov = np.diag(scans.SRES**2) + 0.1 * np.ones((len(scans), len(scans)))
        cat = load_hipparcos_catalogue(source='synthetic standalone Hip2', reduction='Hip2',
                                      reference=ref, observed=vector, covariance=independent_cov,
                                      geometry=geometry, estimator_covariance=estimator_cov,
                                      estimator_source='synthetic native scan GLS weights')

        assert cat.provenance['parameter_order'] == CATALOGUE_ORDER
        assert cat.provenance['units'] == ('mas', 'mas', 'mas', 'mas/year', 'mas/year')
        assert_allclose(cat.covariance, independent_cov)
        lower = cholesky(estimator_cov, lower=True)
        design = np.array([scans.CPSI, scans.SPSI, scans.PARF,
                           scans.EPOCH * scans.CPSI, scans.EPOCH * scans.SPSI]).T
        expected = np.linalg.lstsq(solve_triangular(lower, design, lower=True),
                                   solve_triangular(lower, np.eye(len(scans)), lower=True), rcond=None)[0]
        assert_allclose(cat.operator, expected, atol=2e-16)
        assert_allclose(cat.angular_jitter_covariance, expected @ expected.T)
        assert np.abs(cat.angular_jitter_covariance[0, 4]) > 1e-3

        no_native_years = replace(geometry, metadata={})
        options = dict(source='synthetic standalone Hip2', reduction='Hip2', reference=ref,
                       covariance=independent_cov, geometry=no_native_years,
                       estimator_covariance=estimator_cov, estimator_source='synthetic GLS weights')
        with self.assertRaisesRegex(ValueError, 'native scan years'):
            load_hipparcos_catalogue(**options)
        supplied_design = load_hipparcos_catalogue(**options, estimator_design=design)
        assert_allclose(supplied_design.operator, expected, atol=2e-16)


    def test_catalogue_rejects_missing_weights_or_unsupported_solutions(self):
        tmp_path, scans = self.tmp_path, self.scans
        with self.assertRaisesRegex(ValueError, 'Unsupported Hipparcos solution type 12'):
            load_abs(tmp_path, scans, solution_type=12)
        with self.assertRaisesRegex(ValueError, 'requires matching scan geometry'):
            load_hipparcos_catalogue(source='Hip1', reduction='Hip1', reference=reference())
        with self.assertRaisesRegex(ValueError, 'five-parameter'):
            load_hipparcos_catalogue(source='Hip2', reduction='Hip2_recalibrated',
                                     recalibrated_iad=load_abs(tmp_path, scans, solution_type=9))
