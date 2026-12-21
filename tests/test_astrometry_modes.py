"""Mode discovery, orbital clocks and likelihood-conditioned plotting regressions."""

import contextlib
import io
from itertools import product
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time

from astroemperor import Simulation, canvas
from astroemperor.astrometry.astrometry_inputs import encode_joint_inputs, decode_joint_inputs
from astroemperor.astrometry.joint_astrometry import (
    EpochAstrometry, FrameCalibration, JointAstrometry, elapsed_in_scale,
    local_plane_coordinates, predict_al, reference_state,
)
from astroemperor.astrometry.joint_hipparcos import HIP2_HEADER, load_hip2_iad, prepare_hip2_iad
from astroemperor.support.vectorised.joint_astrometry import JointAstrometryModel
from astroemperor.support.vectorised.astrometry import AstrometryModel
import test_joint_astrometry as joint_fixture
import test_joint_gaia as gaia_fixture
import test_joint_hipparcos as hip_fixture
import test_astrometry_runtime as legacy_fixture


def point(model):
    values = []
    for block in model:
        for index, parameter in enumerate(block):
            if parameter.fixed is not None:
                value = parameter.fixed
            elif block.type_ == 'Keplerian':
                value = (370. * block.number_, 30., .4, .2, .7, 1.2, 2.3)[index]
            elif block.type_ == 'AstrometryOffset':
                value = 0.
            else:
                value = np.mean(parameter.limits)
            values.append(value)
    return np.asarray(values, dtype=float)[model.C_]


class AstrometryModesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(plt.close, 'all')
        self.root = Path(self.temporary.name)
        self.am = self.root / 'datafiles/target/AM'
        self.am.mkdir(parents=True)
        rv = self.am.parent / 'RV'
        rv.mkdir()
        t = np.linspace(2448300., 2458500., 30)
        np.savetxt(rv / 'a.vels', np.column_stack((t, np.sin(t), np.ones(len(t)))))
        fixture = gaia_fixture.GaiaJointInputsTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        shutil.copy2(fixture.csv, self.am / 'target_gdr4.csv')
        self.manifest = {'reference': dict(joint_fixture.ANCHOR, ra=198., dec=17.5)}
        self.write_manifest()

    def write_manifest(self):
        (self.am / 'astrometry.json').write_text(json.dumps(self.manifest))

    def simulation(self, mode='GDR4_ONLY'):
        sim = Simulation()
        sim.read_loc = str(self.root) + '/'
        sim.save_loc = str(self.root) + '/'
        sim.astrometry_mode = mode
        return sim

    def write_hip(self):
        hip_fixture.scans().to_csv(self.am / 'target_hip2.abs', sep=' ', index=False)
        self.manifest['hipparcos'] = {
            'reference': hip_fixture.reference(), 'source': 'synthetic repaired Hip2',
            'time_scale': 'tcb', 'input_state': 'original'}
        self.write_manifest()

    def write_catalogue(self):
        self.write_hip()
        # An obsolete published-catalogue entry must not replace the BMB23
        # five-parameter refit or supply its covariance.
        self.manifest['catalogue'] = {
            'source': 'unmatched published Hipparcos catalogue',
            'covariance': (999. * np.eye(5)).tolist()}
        self.write_manifest()

    def test_automatic_inputs_reference_and_mode_switch_have_no_stale_objects(self):
        sim = self.simulation()
        sim.load_data('target')
        first = sim.joint_astrometry_inputs['gaia']
        native = first.times.copy()
        self.assertEqual(set(sim.joint_astrometry_inputs), {'gaia'})
        self.assertEqual(sim._joint_settings['phase_epoch'], sim.my_data_common_t)
        np.testing.assert_array_equal(first.times, native)
        self.write_hip()
        sim.astrometry_mode = 'GDR4_HIAD'
        sim.load_data('target')
        self.assertEqual(set(sim.joint_astrometry_inputs), {'gaia', 'hipparcos'})
        self.assertTrue(sim.joint_astrometry_inputs['hipparcos'].provenance['recalibrated'])
        sim.astrometry_mode = 'GDR4_ONLY'
        sim.load_data('target')
        self.assertEqual(set(sim.joint_astrometry_inputs), {'gaia'})
        shutil.copytree(self.am.parent, self.root / 'datafiles/other')
        destination = self.root / 'datafiles/other/AM/astrometry.json'
        manifest = json.loads(destination.read_text())
        manifest['reference']['parallax'] = 45.
        destination.write_text(json.dumps(manifest))
        sim.load_data('other')
        self.assertEqual(sim.astrometry_reference['parallax'], 45.)
        self.assertIsNot(sim.joint_astrometry_inputs['gaia'], first)
        np.testing.assert_array_equal(first.times, native)

    def test_missing_and_ambiguous_files_and_missing_scientific_metadata(self):
        sim = self.simulation()
        (self.am / 'target_gdr4.csv').unlink()
        with self.assertRaisesRegex(FileNotFoundError, "GDR4_ONLY.*gdr4"):
            sim.load_data('target')
        gaia, _, _ = joint_fixture.scans(joint_fixture.ANCHOR['ref_epoch'], 'DR4')
        sim.joint_astrometry_inputs = {'gaia': gaia}
        sim.astrometry_mode = 'GDR4_HIAD'
        with self.assertRaisesRegex(FileNotFoundError, 'GDR4_HIAD.*hip2'):
            sim.load_data('target')
        hip_fixture.scans().to_csv(self.am / 'target_hip2.abs', sep=' ', index=False)
        with self.assertRaisesRegex(ValueError, 'GDR4_HIAD.*native HIPP2 reference'):
            sim.load_data('target')
        sim.astrometry_mode = 'GDR4_HCAT'
        with self.assertRaisesRegex(ValueError, 'GDR4_HCAT.*native HIPP2 reference'):
            sim.load_data('target')
        # Discovery never selects an arbitrary one of two matching files.
        (self.am / 'a_gdr4.csv').touch()
        (self.am / 'b_gdr4.csv').touch()
        sim.astrometry_mode, sim.joint_astrometry_inputs = 'GDR4_ONLY', {}
        with self.assertRaisesRegex(ValueError, 'GDR4_ONLY.*ambiguous'):
            sim.load_data('target')

    def test_prepared_overrides_and_portable_configuration_round_trip(self):
        case = joint_fixture.JointSimulationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.gaia.calibration = FrameCalibration(
            np.ones((len(case.gaia.times), 1)), [.2], [[.04]],
            dict(source='fixture', release='DR4', frame='ICRS'))
        inputs = {'gaia': case.gaia, 'hipparcos': case.catalogue}
        encoded = json.loads(json.dumps(encode_joint_inputs(inputs)))
        restored = decode_joint_inputs(encoded)
        np.testing.assert_array_equal(restored['gaia'].calibration.factor,
                                       case.gaia.calibration.factor)
        np.testing.assert_array_equal(restored['hipparcos'].operator, case.catalogue.operator)
        sim = self.simulation('GDR4_HCAT')
        sim.joint_astrometry_inputs = inputs
        sim.load_data('target')
        self.assertIs(sim.joint_astrometry_inputs['gaia'], case.gaia)
        first = sim.prepare_joint_model(1)
        likelihood = sim.joint_astrometry_report(point(first))['log_likelihood']
        clone = self.simulation('GDR4_HCAT')
        clone.joint_astrometry_inputs = encoded
        clone.load_data('target')
        second = clone.prepare_joint_model(1)
        self.assertEqual(clone.joint_astrometry_report(point(second))['log_likelihood'], likelihood)

    def test_catalogue_refit_uses_the_same_recalibrated_epochs_and_ignores_published_covariance(self):
        self.write_catalogue()
        # Explicit clock metadata must continue to use the supplied BJD dates.
        path = self.am / 'target_hip2.abs'
        scans = pd.read_csv(path, sep=r'\s+')
        scans['BJD'] += .125
        scans.to_csv(path, sep=' ', index=False)
        sim = self.simulation('GDR4_HCAT')
        sim.load_data('target')
        catalogue = sim.joint_astrometry_inputs['hipparcos']
        epochs = prepare_hip2_iad(self.am / 'target_hip2.abs', **self.manifest['hipparcos'])
        self.assertEqual(catalogue.provenance['reduction'], 'Hip2_recalibrated')
        self.assertIn('BMB23', catalogue.provenance['source'])
        for name in ('times', 'reference_al', 'observed', 'covariance'):
            np.testing.assert_array_equal(getattr(catalogue.geometry, name), getattr(epochs, name))
        vector = epochs.metadata['reference_vector']
        np.testing.assert_allclose(catalogue.observed, vector + catalogue.operator @ epochs.observed)
        years = epochs.metadata['native_years']
        design = np.column_stack((epochs.scan_ra, epochs.scan_dec, epochs.parallax_factor,
                                  years * epochs.scan_ra, years * epochs.scan_dec))
        expected = np.linalg.inv(design.T @ (design / epochs.covariance[:, None]))
        np.testing.assert_allclose(catalogue.covariance, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(np.allclose(catalogue.covariance, self.manifest['catalogue']['covariance']))
        self.assertTrue((self.am / 'target_hip2r.abs').is_file())
        sim.prepare_joint_model(0)

    def test_defaults_noise_overrides_validation_and_compatibility(self):
        self.write_hip()
        sim = self.simulation('GDR4_HIAD')
        sim.astrometric_noise = {'gaia': {'fit_error_scale': True},
                                 'hipparcos': {'fit_jitter': False, 'jitter': .4}}
        sim.load_data('target')
        model = sim.prepare_joint_model(0)
        params = {p.name: p for block in model for p in block}
        self.assertEqual(params['Jitter Gaia'].limits, [0., 5.])
        self.assertEqual(params['Jitter Hipp'].fixed, .4)
        self.assertEqual(params['Jitter Scalar Hipp'].fixed, 1.)
        self.assertEqual(params['Jitter Scalar Gaia'].limits, [.2, 5.])
        for key, value in [('jitter', -1.), ('jitter', np.nan),
                            ('error_scale', 0.), ('error_scale', np.inf)]:
            bad = self.simulation()
            bad.astrometric_noise = {'gaia': {'fit_' + key: False, key: value}}
            bad.load_data('target')
            with self.assertRaises(ValueError):
                bad.prepare_joint_model(0)
        compat = self.simulation(None)
        with self.assertWarns(DeprecationWarning):
            compat.hipparcos = {'mode': 'GDR4_ONLY'}
        compat.load_data('target')
        self.assertEqual(compat._joint_settings['mode'], 'GDR4_ONLY')
        compat.astrometry_mode = 'GDR4_HCAT'
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            compat.load_data('target')

    def test_catalogue_refit_uses_inline_original_metadata_without_a_json_file(self):
        self.write_hip()
        path = self.am / 'target_hip2.abs'
        payload = path.read_text()
        loader = self.manifest['hipparcos']
        path.write_text(HIP2_HEADER + json.dumps(dict(version=1, kind='raw', loader=loader))
                        + '\n' + payload)
        (self.am / 'astrometry.json').unlink()
        sim = self.simulation('GDR4_HCAT')
        sim.astrometry_reference = self.manifest['reference']
        sim.load_data('target')
        data = sim.joint_astrometry_inputs['hipparcos']
        self.assertEqual(data.observed.size, 5)
        self.assertEqual(data.provenance['reduction'], 'Hip2_recalibrated')
        self.assertTrue((self.am / 'target_hip2r.abs').is_file())
        self.assertFalse(list(self.am.glob('*.json')))

    def test_joint_modes_accept_headerless_htof_iad_with_local_catalogue(self):
        path = self.am / 'target_hip2.abs'
        scans = hip_fixture.scans()
        # HTOF's old calendar-year BJD is replaced by the native EPOCH clock.
        scans['BJD'] -= .3125
        scans.to_csv(path, sep=' ', index=False)
        original = path.read_bytes()
        (self.am / 'astrometry.json').unlink()
        hip = {name: hip_fixture.reference()[name] for name in
               ('ra', 'dec', 'parallax', 'pmra', 'pmdec')}
        hip['ref_epoch'] = 2448348.75
        anchor = self.manifest['reference']
        for suffix, mode in product(('hipgaia.catalogues', 'hipgaia.hg123'),
                                    ('GDR4_HCAT', 'GDR4_HIAD')):
            with self.subTest(suffix=suffix, mode=mode):
                table = self.am / ('target_' + suffix)
                frame = pd.DataFrame([hip, dict(anchor, ref_epoch=2457206.), anchor])
                if suffix == 'hipgaia.catalogues':
                    frame['catalog'] = ['HIPP', 'GDR2', 'GDR3']
                    frame['frame'] = ['Hipparcos-2', np.nan, np.nan]
                    frame['solution_type'] = [5, np.nan, np.nan]
                frame.to_csv(table, sep=' ', index=False, na_rep='nan')
                sim = self.simulation(mode)
                sim.load_data('target')
                hipparcos = sim.joint_astrometry_inputs['hipparcos']
                epochs = hipparcos.geometry if mode == 'GDR4_HCAT' else hipparcos
                native = dict(hip, frame='Hipparcos-2', solution_type=5,
                              ref_epoch=2448349.0625, time_scale='tt')
                expected = load_hip2_iad(
                    path, reference=native, source='HTOF Hipparcos-2 IAD',
                    time_scale='tt', input_state='original', use_native_epochs=True)
                for name in ('times', 'reference_al', 'observed', 'covariance'):
                    np.testing.assert_array_equal(getattr(epochs, name), getattr(expected, name))
                np.testing.assert_allclose(epochs.covariance, scans['SRES']**2 + 2.25**2)
                self.assertEqual(epochs.provenance['input_state'], 'original')
                self.assertEqual(epochs.provenance['residual_offset_applied_mas'], .140)
                self.assertEqual(path.read_bytes(), original)
                with patch('astroemperor.astrometry.joint_hipparcos._recalibrate_hip2',
                           side_effect=AssertionError('cache must not be recalibrated')):
                    sim.load_data('target')
                np.testing.assert_array_equal(
                    sim.joint_astrometry_inputs['hipparcos'].observed, hipparcos.observed)
                sim.prepare_joint_model(0)
                table.unlink()
                # A prepared cache retains its reference even without the raw
                # IAD or catalogue row, and must never receive raw defaults.
                path.unlink()
                cached = self.simulation(mode)
                cached.astrometry_reference = anchor
                with patch('astroemperor.astrometry.joint_hipparcos._recalibrate_hip2',
                           side_effect=AssertionError('cache must not be recalibrated')):
                    cached.load_data('target')
                np.testing.assert_array_equal(
                    cached.joint_astrometry_inputs['hipparcos'].observed, hipparcos.observed)
                path.write_bytes(original)
        self.assertTrue((self.am / 'target_hip2r.abs').is_file())
        self.assertFalse(list(self.am.glob('*.json')))

    def test_hipparcos_aliases_use_supplied_solution_without_iad_metadata(self):
        hip_fixture.scans().to_csv(self.am / 'target_hip2.abs', sep=' ', index=False)
        (self.am / 'astrometry.json').unlink()
        for alias, mode in (('catalogue', 'GDR4_HCAT'),
                            ('hip2_iad_recalibrated', 'GDR4_HIAD')):
            with self.subTest(alias=alias):
                sim = self.simulation(alias)
                sim.astrometry_reference = self.manifest['reference']
                sim.astrometry_solutions = {'HIP2': hip_fixture.reference()}
                sim.load_data('target')
                hipparcos = sim.joint_astrometry_inputs['hipparcos']
                epochs = hipparcos.geometry if mode == 'GDR4_HCAT' else hipparcos
                self.assertEqual(hipparcos.provenance['reduction'], 'Hip2_recalibrated')
                self.assertEqual(hipparcos.observed.size, 5 if mode == 'GDR4_HCAT' else 31)
                self.assertEqual(epochs.provenance['source'], 'HTOF Hipparcos-2 IAD')
                self.assertEqual(sim.astrometry_iad_options, {})

    def test_headerless_iad_uses_the_native_acceleration_solution(self):
        hip_fixture.scans().to_csv(self.am / 'target_hip2.abs', sep=' ', index=False)
        (self.am / 'astrometry.json').unlink()
        for solution_type in (7, 9):
            with self.subTest(solution_type=solution_type):
                sim = self.simulation('GDR4_HIAD')
                sim.astrometry_reference = self.manifest['reference']
                sim.astrometry_solutions = {'HIPP2': hip_fixture.reference(solution_type)}
                sim.load_data('target')
                epochs = sim.joint_astrometry_inputs['hipparcos']
                self.assertEqual(epochs.provenance['solution_type'], solution_type)
                self.assertEqual(len(epochs.metadata['reference_vector']), solution_type)
                self.assertEqual(epochs.provenance['original_reference']['accra'], 5.)
                if solution_type == 9:
                    self.assertEqual(epochs.provenance['original_reference']['jerkra'], -4.)

    def test_rv_only_defaults_do_not_require_astrometry(self):
        shutil.rmtree(self.am)
        sim = self.simulation(None)
        sim.load_data('target')
        self.assertTrue(sim.switch_RV)
        self.assertFalse(sim.switch_AM)

    def test_compatibility_aliases_resolve_to_canonical_modes(self):
        self.write_hip()
        for alias, canonical in (('none', 'GDR4_ONLY'),
                                 ('hip2_iad_recalibrated', 'GDR4_HIAD'),
                                 ('catalogue', 'GDR4_HCAT')):
            with self.subTest(alias=alias):
                sim = self.simulation(alias)
                sim.load_data('target')
                self.assertEqual(sim._joint_settings['mode'], canonical)

    def test_gost_preset_ignores_dr4_and_reports_missing_files(self):
        fixture = legacy_fixture.IndependentAstrometryRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.load(hipp=True, gdr4=True, catalogues=('GDR2', 'GDR3'), with_rv=True)
        fixture.write_catalogues(('HIPP2', 'GDR2', 'GDR3'))
        (fixture.input_dir / 'bad_gdr4.csv').write_text('unused malformed DR4 file')
        sim = Simulation()
        sim.read_loc = str(fixture.base) + '/'
        sim.save_loc = str(fixture.base) + '/'
        sim.astrometry_mode = 'GOST'
        sim.load_data('target')
        self.assertIsNone(sim._joint_settings)
        self.assertEqual(set(sim.data_AM['iad_sources']), {'HIPP2'})
        self.assertEqual(set(sim.data_AM['catalog_sources']), {'GDR2', 'GDR3'})
        source = sim.data_AM['iad_sources']['HIPP2']
        np.testing.assert_allclose(source['data']['RES'], .140, atol=1e-12)
        np.testing.assert_allclose(source['data']['SRES'], np.sqrt(.2**2 + 2.25**2), atol=1e-12)
        self.assertTrue(source['provenance']['recalibrated'])
        self.assertTrue((fixture.input_dir / 'target_hip2r.abs').is_file())
        (fixture.input_dir / 'target_gost.csv').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'GOST.*gost.csv'):
            sim.load_data('target')

    def test_joint_figures_all_modes_planet_counts_fixed_parameters_and_covariance(self):
        from types import SimpleNamespace
        from astroemperor.report_data import _astrometry

        self.write_catalogue()
        for mode, count in [('GDR4_ONLY', 0), ('GDR4_ONLY', 1), ('GDR4_ONLY', 3),
                             ('GDR4_HIAD', 3), ('GDR4_HCAT', 1)]:
            with self.subTest(mode=mode, planets=count):
                sim = self.simulation(mode)
                if count:
                    sim.add_condition(['Eccentricity 1', 'fixed', .2])
                sim.load_data('target')
                model = sim.prepare_joint_model(count)
                theta = point(model)
                before = sim.joint_astrometry_report(theta)['log_likelihood']
                function = canvas.plot_gdr4 if mode == 'GDR4_ONLY' else canvas.plot_AstrometricModel
                figure = function(model, theta, {'saveloc': str(self.root), 'orbit_points': 29,
                                                'binning': 'ccd', 'residual_binning': 'ccd'})
                panels = 3 if mode == 'GDR4_HIAD' else 2
                self.assertEqual(len(figure.axes), panels)
                np.testing.assert_array_equal(figure.get_size_inches(), (10, 8 if panels == 3 else 4))
                self.assertEqual(len(figure.planet_figures), count)
                self.assertEqual(sum(line.get_label() == '_nodes' for line in figure.axes[0].lines), count)
                self.assertEqual(sum(line.get_label() == '_periapsis' for line in figure.axes[0].lines), count)
                for planet_figure in figure.planet_figures:
                    self.assertEqual(sum(line.get_label() == '_nodes'
                                         for line in planet_figure.axes[0].lines), 1)
                runtime = canvas._iad_plot_runtime(model)
                _, expanded = canvas._iad_plot_parameters(model, theta, runtime)
                joint = runtime['joint_astrometry']
                reports = joint.components(expanded, True)
                sky = _astrometry(SimpleNamespace(joint_model=lambda: (joint, expanded)), [])
                for plane, static in zip(sky['planes'], [figure, *figure.planet_figures], strict=True):
                    np.testing.assert_allclose(plane['t'][[0, -1]], static.orbit_curve_times_tcb[[0, -1]])
                    np.testing.assert_allclose(plane['xy'][[0, -1]], static.orbit_curve.T[[0, -1]])
                    for mission, obs in zip(sky['missions'], plane['observations'], strict=True):
                        if mission.get('catalogue'):
                            np.testing.assert_allclose(obs['center'], static.catalogue_data['point'])
                            continue
                        expected = static.astrometry_data[mission['name']]
                        np.testing.assert_allclose(obs['native']['segments'], expected['segments'])
                        np.testing.assert_allclose(obs['native']['xy'], expected['observations'])
                        self.assertEqual(len(obs['native']['colors']), len(expected['times']))
                for name, data in figure.astrometry_data.items():
                    np.testing.assert_allclose(data['residuals'], reports[name]['residuals'])
                    np.testing.assert_allclose(data['sigma'], np.sqrt(reports[name]['variance']))
                    np.testing.assert_array_equal(data['unbinned']['residuals'], reports[name]['residuals'])
                if mode == 'GDR4_HCAT':
                    self.assertEqual(np.shape(figure.catalogue_data['point']), (2,))
                    self.assertEqual(np.shape(figure.catalogue_data['polygon'])[1], 2)
                    self.assertTrue(np.isfinite(figure.catalogue_data['polygon']).all())
                self.assertTrue(sim._plot_is_enabled(dict(sim.plot_gdr4, plot=True)))
                self.assertFalse(sim._plot_is_enabled(dict(sim.plot_gdr4, plot=False)))
                self.assertFalse(sim._plot_is_enabled(dict(sim.plot_hipparcos, plot=True)))
                self.assertEqual(sim._plot_is_enabled(dict(sim.plot_astrometric_model, plot=True)),
                                 mode != 'GDR4_ONLY')
                if mode != 'GDR4_ONLY':
                    gaia = canvas.plot_gdr4(model, theta, {
                        'saveloc': str(self.root), 'orbit_points': 29,
                        'binning': 'ccd', 'residual_binning': 'ccd'})
                    self.assertEqual(len(gaia.axes), 2)
                    self.assertEqual(set(gaia.astrometry_data), {'Gaia DR4'})
                    self.assertFalse(hasattr(gaia, 'catalogue_data'))
                    self.assertEqual(len(gaia.planet_figures), count)
                    self.assertTrue((self.root / 'plots/models/gdr4_model.png').is_file())
                    self.assertTrue((self.root / 'plots/models/astrometry_model.png').is_file())
                    for key in ('residuals', 'sigma', 'observations', 'orbital'):
                        np.testing.assert_allclose(gaia.astrometry_data['Gaia DR4'][key],
                                                   figure.astrometry_data['Gaia DR4'][key])
                    for isolated in gaia.planet_figures:
                        self.assertEqual(set(isolated.astrometry_data), {'Gaia DR4'})
                        self.assertEqual(len(isolated.axes), 2)
                self.assertEqual(sim.joint_astrometry_report(theta)['log_likelihood'], before)
                self.assertTrue(sim._plot_is_enabled(dict(
                    sim.plot_gdr4 if mode == 'GDR4_ONLY' else sim.plot_astrometric_model, plot=True)))
                if count:
                    term = joint.terms['Gaia DR4']
                    orbits = [expanded[s] for s in joint.orbit_slices]
                    # Projection back onto the native AL direction verifies
                    # that per-planet displays remove the other predictions.
                    target = figure.planet_figures[0].astrometry_data['Gaia DR4']
                    state = joint.state(expanded)
                    contribution = (predict_al(term.geometry, state, orbits, joint.phase_epoch,
                                                term.orbit_elapsed)
                                    - predict_al(term.geometry, state, orbits[1:], joint.phase_epoch,
                                                 term.orbit_elapsed))
                    kwargs = dict(orbit_elapsed=term.orbit_elapsed,
                                  parallax_factor_radial=term.geometry.parallax_factor_radial)
                    full_parallax = local_plane_coordinates(term.geometry.times,
                        term.geometry.tangent_point, state, orbits, joint.phase_epoch, **kwargs)[2]
                    without_parallax = local_plane_coordinates(term.geometry.times,
                        term.geometry.tangent_point, state, orbits[1:], joint.phase_epoch, **kwargs)[2]
                    projected = (target['orbital'][:, 0] * term.geometry.scan_ra
                                 + target['orbital'][:, 1] * term.geometry.scan_dec
                                 + term.geometry.parallax_factor * (full_parallax - without_parallax))
                    np.testing.assert_allclose(projected, contribution, atol=1e-5)
                    self.assertGreater(np.max(abs(target['orbital'])), 0.)
                    self.assertTrue((self.root / 'plots/models' / (
                        ('gdr4_model' if mode == 'GDR4_ONLY' else 'astrometry_model')
                        + '_planet_1.png')).is_file())

    def test_legacy_plot_has_common_grid_and_actual_oc_with_fixed_parameters(self):
        fixture = legacy_fixture.IndependentAstrometryRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        wrapper, rv = fixture.load(hipp=True, catalogues=('GDR2', 'GDR3'), with_rv=True)
        runtime, theta, model, _ = fixture.generate(wrapper, rv, fixed_ra=.1, include_orbit=True)
        figure = canvas.plot_AstrometricModel(model, theta,
                                              {'saveloc': str(self.root), 'orbit_points': 31})
        expected = runtime['loglike_AM_components'](theta, True)['HIPP2']
        np.testing.assert_allclose(figure.astrometry_data['Hipparcos']['residuals'], expected['residuals'])
        self.assertGreater(np.max(abs(expected['residuals'])), 0.)
        self.assertEqual(figure.orbit_curve.shape[1], 31)
        figure.canvas.draw()
        self.assertAlmostEqual(figure.axes[1].get_position().width,
                               figure.axes[2].get_position().width, places=10)

    def test_catalogue_zero_motion_ribbon_uses_reference_epoch_covariance(self):
        from astroemperor.astrometry.astrometry_plotting import _catalogue_geometry
        observed = np.array([3., -2., 26., 4., -7.])
        background = np.array([1., 3., 26., 4., -7.])
        covariance = np.diag([4., 1., .2, 9., 16.])
        covariance[0, 3] = covariance[3, 0] = .9
        covariance[1, 4] = covariance[4, 1] = .3
        point, polygon = _catalogue_geometry(observed, background, covariance)
        np.testing.assert_allclose(point, observed[:2] - background[:2])
        offsets = polygon - point
        ellipse = np.einsum('ni,ij,nj->n', offsets, np.linalg.inv(covariance[:2, :2]), offsets)
        # A 250-sample +/-one-year grid has no exact zero sample. Its middle
        # sample's covariance cannot substitute for the reference-epoch C0.
        np.testing.assert_allclose(ellipse, 1., rtol=1e-12, atol=1e-12)

    def test_legacy_zero_and_three_planet_plots_use_one_grid(self):
        fixture = legacy_fixture.IndependentAstrometryRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.load(hipp=True, catalogues=('GDR2', 'GDR3'), with_rv=True)
        fixture.write_catalogues(('HIPP2', 'GDR2', 'GDR3'))
        for count in (0, 3):
            sim = Simulation()
            sim.read_loc, sim.astrometry_mode = str(fixture.base) + '/', 'GOST'
            sim.save_loc = str(fixture.base) + '/'
            sim.load_data('target')
            sim.k_start = count
            sim._autorun_add_blocks()
            sim.update_model()
            theta = point(sim.model)
            runtime = canvas._iad_plot_runtime(sim.model)
            _, expanded = canvas._iad_plot_parameters(sim.model, theta, runtime)
            figure = canvas.plot_AstrometricModel(sim.model, theta,
                {'saveloc': str(self.root), 'orbit_points': 31})
            grid = elapsed_in_scale(figure.orbit_curve_times_tcb, runtime['common_t'], 'tdb')
            parallax = runtime['AM_PLX_ref'] - expanded[runtime['AM_OFFSET_SLICE']][2]
            expected = np.zeros((6, len(grid)))
            for s in runtime['AM_KEPLER_SLICES']:
                expected += runtime['calc_astro_new_t'](expanded[s], parallax, tt=grid)
            np.testing.assert_allclose(figure.orbit_curve, expected, atol=1e-12)
            batch = AstrometryModel(runtime)
            points = np.array([theta, theta * 1.00001])
            np.testing.assert_allclose(batch(points), [runtime['loglike_AM'](p) for p in points],
                                       rtol=1e-10, atol=1e-6)

    def test_transit_plot_uses_full_fitted_covariance(self):
        self.manifest['gaia'] = {'transit_jitter': .4, 'colour_model': 'constrained'}
        self.write_manifest()
        sim = self.simulation()
        sim.gdr4_transit_binning = False  # Test plot binning on individual CCDs.
        sim.load_data('target')
        model = sim.prepare_joint_model(1)
        theta = point(model)
        figure = canvas.plot_gdr4(model, theta, {'saveloc': str(self.root),
            'orbit_points': 19, 'binning': 'transit', 'per_planet': False})
        runtime = canvas._iad_plot_runtime(model)
        _, full = canvas._iad_plot_parameters(model, theta, runtime)
        joint = runtime['joint_astrometry']
        report = joint.components(full, True)['Gaia DR4']
        epochs = joint.terms['Gaia DR4'].geometry
        data = figure.astrometry_data['Gaia DR4']
        import pandas as pd
        codes, identifiers = pd.factorize(epochs.transit_id, sort=False)
        self.assertEqual(len(data['times']), 2)
        for index in range(len(identifiers)):
            selected = np.flatnonzero(codes == index)
            covariance = report['covariance'][np.ix_(selected, selected)]
            weights = np.linalg.solve(covariance, np.ones(len(selected)))
            expected_sigma = np.sqrt(1 / weights.sum())
            weights /= weights.sum()
            self.assertAlmostEqual(data['sigma'][index], expected_sigma)
            self.assertAlmostEqual(data['residuals'][index], weights @ report['residuals'][selected])
        np.testing.assert_array_equal(data['unbinned']['residuals'], report['residuals'])
        np.testing.assert_allclose(data['binned']['residuals'], data['residuals'])
        np.testing.assert_allclose(data['binned']['sigma'], data['sigma'])

    def test_default_sky_binning_and_residual_transit_means_are_independent(self):
        self.write_hip()
        frame = hip_fixture.scans()
        frame['IORB'] = np.arange(len(frame)) // 2
        frame.to_csv(self.am / 'target_hip2.abs', sep=' ', index=False)
        sim = self.simulation('GDR4_HIAD')
        sim.gdr4_transit_binning = False  # Test plot binning on individual CCDs.
        sim.load_data('target')
        model = sim.prepare_joint_model(1)
        theta = point(model)
        figure = canvas.plot_AstrometricModel(model, theta, {
            'saveloc': str(self.root), 'orbit_points': 23, 'per_planet': False})
        gaia = sim.joint_astrometry_inputs['gaia']
        hip = sim.joint_astrometry_inputs['hipparcos']
        gaia_data = figure.astrometry_data['Gaia DR4']
        hip_data = figure.astrometry_data['Hipparcos IAD']
        self.assertEqual(len(gaia_data['times']), len(np.unique(gaia.transit_id)))
        self.assertEqual(len(gaia_data['unbinned']['times']), len(gaia.times))
        self.assertEqual(len(hip_data['times']), len(hip.times))
        self.assertEqual(len(hip_data['binned']['times']), len(np.unique(hip.transit_id)))
        runtime = canvas._iad_plot_runtime(model)
        _, expanded = canvas._iad_plot_parameters(model, theta, runtime)
        report = runtime['joint_astrometry'].components(expanded, True)['Hipparcos IAD']
        for group, identifier in enumerate(np.unique(hip.transit_id)):
            selected = hip.transit_id == identifier
            weights = 1. / report['variance'][selected]
            expected_sigma = np.sqrt(1. / weights.sum())
            weights /= weights.sum()
            self.assertAlmostEqual(hip_data['binned']['sigma'][group], expected_sigma)
            self.assertAlmostEqual(hip_data['binned']['residuals'][group],
                                   weights @ report['residuals'][selected])

    def test_auto_binning_retains_every_epoch_when_transit_identifiers_are_missing(self):
        for incomplete in (False, True):
            with self.subTest(partially_missing=incomplete):
                sim = self.simulation()
                sim.gdr4_transit_binning = False  # Test plot binning on individual CCDs.
                sim.load_data('target')
                epochs = sim.joint_astrometry_inputs['gaia']
                if incomplete:
                    identifiers = epochs.transit_id.astype(object)
                    identifiers[0] = None
                    epochs.transit_id = identifiers
                else:
                    epochs.transit_id = None
                model = sim.prepare_joint_model(0)
                theta = point(model)
                options = {'saveloc': str(self.root), 'orbit_points': 11, 'per_planet': False}
                figure = canvas.plot_gdr4(model, theta, options)
                data = figure.astrometry_data['Gaia DR4']
                np.testing.assert_array_equal(data['times'], epochs.times)
                np.testing.assert_array_equal(data['binned']['times'], epochs.times)
                np.testing.assert_array_equal(data['unbinned']['times'], epochs.times)
                np.testing.assert_array_equal(data['counts'], np.ones(len(epochs.times)))
                labels = figure.axes[1].get_legend_handles_labels()[1]
                self.assertIn('Original epochs', labels)
                self.assertNotIn('Transit means', labels)
                for override in ({'binning': 'transit'},
                                 {'binning': 'ccd', 'residual_binning': 'transit'}):
                    with self.subTest(explicit=override), self.assertRaisesRegex(ValueError, 'identifier'):
                        canvas.plot_gdr4(model, theta, {**options, **override})

    def test_activity_export_preserves_mode_and_serializes_prepared_inputs(self):
        sim = self.simulation()
        sim.pre_analysis = True
        sim.pre_analysis_config = {'period_min': 2., 'period_max': 500.,
            'max_frequencies': 100, 'alias_max_comparisons': 0,
            'output_dir': str(self.root / 'diagnostics')}
        sim.load_data('target')
        sim.prepare_joint_model(0)
        exported = json.loads(json.dumps(sim.activity_fit_result()))
        config = exported['configuration']
        self.assertEqual(config['astrometry_mode'], 'GDR4_ONLY')
        self.assertEqual(config['joint_astrometry_inputs']['gaia']['kind'], 'epoch')
        clone = self.simulation()
        for key in ('astrometry_mode', 'joint_astrometry_inputs', 'astrometry_reference', 'rv_time_scale'):
            setattr(clone, key, config[key])
        clone.load_data('target')
        self.assertEqual(clone._joint_settings['mode'], 'GDR4_ONLY')
        np.testing.assert_array_equal(clone.joint_astrometry_inputs['gaia'].observed,
                                       sim.joint_astrometry_inputs['gaia'].observed)


class OrbitalClockTests(unittest.TestCase):
    def test_clock_conversion_preserves_the_same_geometric_reflex_orbit(self):
        times = np.linspace(2448000., 2459000., 31)
        tcb_origin = 2457000.
        native_origin = Time(tcb_origin, format='jd', scale='tcb')
        tdb_origin = float(native_origin.tdb.jd)
        elapsed_tcb = times - tcb_origin
        elapsed_tdb = elapsed_in_scale(times, tdb_origin, 'tdb')
        rate = (elapsed_tdb[-1] - elapsed_tdb[0]) / (elapsed_tcb[-1] - elapsed_tcb[0])
        offset = (native_origin.tdb - Time(tdb_origin, format='jd', scale='tdb')).to_value('day')
        tdb_orbit = joint_fixture.PLANET.copy()
        tcb_orbit = tdb_orbit.copy()
        # Preserve the geometric axis K*P and the physical phase when changing
        # the parameter's coordinate-time convention.
        tcb_orbit[0] /= rate
        tcb_orbit[1] *= rate
        tcb_orbit[2] += 2 * np.pi / tdb_orbit[0] * offset
        state = reference_state(joint_fixture.ANCHOR)
        a = local_plane_coordinates(times, (70., -30.), state, [tdb_orbit],
                                    orbit_elapsed=elapsed_tdb)
        b = local_plane_coordinates(times, (70., -30.), state, [tcb_orbit],
                                    orbit_elapsed=elapsed_tcb)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)

    def test_both_clocks_native_dates_scalar_batches_and_shared_phase(self):
        gaia, _, _ = joint_fixture.scans(joint_fixture.ANCHOR['ref_epoch'], 'DR4')
        native = gaia.times.copy()
        epoch = joint_fixture.ANCHOR['ref_epoch']
        reference = reference_state(joint_fixture.ANCHOR)
        for scale in ('tdb', 'tcb'):
            with self.subTest(scale=scale):
                origin = float(getattr(Time(epoch, format='jd', scale='tcb'), scale).jd)
                joint = JointAstrometry({'Gaia DR4': gaia}, reference, origin, slice(21, 26),
                                         26, {'Gaia DR4': (27, 28)},
                                         [slice(i * 7, i * 7 + 7) for i in range(3)], scale)
                orbits = [joint_fixture.PLANET.copy() for _ in range(3)]
                for index, orbit in enumerate(orbits):
                    orbit[0] *= index + 1
                theta = np.concatenate(orbits + [np.array([0., 0., 0., 0., 0., 120., .2, 1.3])])
                elapsed = elapsed_in_scale(gaia.times, origin, scale)
                expected_elapsed = (getattr(Time(gaia.times, format='jd', scale='tcb'), scale)
                                    - Time(origin, format='jd', scale=scale)).to_value('day')
                np.testing.assert_allclose(elapsed, expected_elapsed, atol=1e-10)
                report = joint.components(theta, True)['Gaia DR4']
                expected = predict_al(gaia, reference, orbits, origin, elapsed)
                np.testing.assert_allclose(report['prediction'], expected, atol=1e-10)
                batch = JointAstrometryModel(dict(joint_astrometry=joint,
                    loglike_AM=lambda value: sum(joint.components(value).values()),
                    mod_fixed_=np.full(len(theta), None, dtype=object)))
                points = np.array([theta, theta * 1.00001])
                np.testing.assert_allclose(batch(points), [batch(p) for p in points], atol=1e-6)
                rv_elapsed = np.linspace(-5000., 5000., 10)
                np.testing.assert_allclose(batch.rv_barycentric(points, rv_elapsed),
                    [joint.rv_barycentric(p, rv_elapsed) for p in points], atol=1e-7)
                np.testing.assert_array_equal(gaia.times, native)


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
