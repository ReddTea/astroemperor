"""Scientific and generated-sampler checks for the joint Gaia DR4 models."""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal

from astroemperor import Simulation
from astroemperor.astrometry.joint_astrometry import (
    AU_M, AUYR_KMS, DAY_S, MAS_PER_RAD, YEAR, CatalogueAstrometry, EpochAstrometry,
    FrameCalibration, _AstrometricTerm, companion_mass_and_axis, kepler_coordinates,
    orbital_rv, predict_al, reference_state, rv_elapsed_tcb, sky_basis, space_motion,
)


ANCHOR = dict(ra=70., dec=-30., parallax=65., pmra=200., pmdec=-90.,
              radial_velocity=120., ref_epoch=2457936.875)
PLANET = np.array([720., 180., 0.3, 0.28, 1.1, 1.23, 0.7])


def scans(epoch, release, residual=False, correlated=False):
    years = np.linspace(-1.7, 1.7, 17)
    angle = np.linspace(0.15, 8.4, len(years))
    scan_ra, scan_dec = np.sin(angle), np.cos(angle)
    parallax_factor = np.sin(2 * np.pi * years)
    design = np.column_stack((scan_ra, scan_dec, parallax_factor,
                              years * scan_ra, years * scan_dec))
    reference = np.array([0., 0., ANCHOR['parallax'], 3., -7.])
    reference_al = design @ reference if residual else None
    base = np.linspace(0.3, 0.7, len(years))
    covariance = np.diag(base) + 0.05 if correlated else base
    sample = EpochAstrometry(times=epoch + years * YEAR, scan_ra=scan_ra, scan_dec=scan_dec,
                             parallax_factor=parallax_factor, tangent_point=(70., -30.),
                             observed=np.cos(angle) * 0.2, covariance=covariance,
                             reference_al=reference_al,
                             transit_id=np.arange(len(years)) if release == 'DR4' else None,
                             provenance={'release': release, 'recalibrated': residual})
    return sample, design, reference


class JointLikelihoodTests(unittest.TestCase):
    def test_generated_orbital_rv_binds_epochs_and_matches_shared_functions(self):
        import kepler
        from astroemperor.qol_utils import get_support
        from astroemperor.support.vectorised.joint_astrometry import orbital_rv as batch_rv

        orbits = np.array([PLANET, PLANET, PLANET])
        orbits[:, 3] = [0., .28, .95]
        for times in (np.array([]), np.array([201.]), np.linspace(-900., 1200., 31)):
            runtime = {'np': np, 'kepler': kepler, 'joint_rv_times': times}
            source = Path(get_support('astrometry/orbital_rv.scr')).read_text()
            exec(compile(source, '<generated orbital RV>', 'exec'), runtime)
            for orbit in orbits:
                np.testing.assert_allclose(runtime['orbital_rv'](orbit), orbital_rv(orbit, times),
                                           rtol=1e-11, atol=1e-9)
            for batch in (orbits, orbits[:1], orbits[:0]):
                np.testing.assert_allclose(runtime['orbital_rv_vectorised'](batch),
                                           batch_rv(batch, times), rtol=1e-11, atol=1e-9)

    def test_independent_jitter_scale_degeneracy_including_normalization(self):
        sample, _, _ = scans(ANCHOR['ref_epoch'], 'DR4')
        sample.covariance = np.full(sample.times.size, 0.25)
        term = _AstrometricTerm(sample)
        state = reference_state(ANCHOR)
        a = term.evaluate(state, [], 0, 0.0, 2., True)
        b = term.evaluate(state, [], 0, np.sqrt(0.75), 1., True)
        self.assertAlmostEqual(a['loglike'], b['loglike'], places=8)
        residual = sample.observed - predict_al(sample, state)
        expected = -0.5 * (residual @ residual + residual.size * np.log(2.0 * np.pi))
        self.assertAlmostEqual(a['loglike'], expected, places=8)
        self.assertEqual(term.evaluate(state, [], 0, 0., -1., True)['loglike'], -np.inf)

    def test_covariance_and_exact_calibration_marginalization(self):
        sample, design, _ = scans(ANCHOR['ref_epoch'], 'DR4', correlated=True)
        mean, variance = 0.2, 0.13
        sample.calibration = FrameCalibration(design[:, :1], [mean], [[variance]],
                                              dict(source='synthetic', frame='ICRS', release='DR4'))
        sample.observed = predict_al(sample, reference_state(ANCHOR)) + np.linspace(-0.2, 0.4, len(design))
        term = _AstrometricTerm(sample)
        jitter, scale = 0.28, 1.7
        covariance = scale**2 * sample.covariance + jitter**2 * np.eye(len(design))
        residual = sample.observed - predict_al(sample, reference_state(ANCHOR))
        actual = term.evaluate(reference_state(ANCHOR), [], 0, jitter, scale, False)
        distribution = multivariate_normal(cov=covariance)
        density = quad(lambda z: distribution.pdf(residual - design[:, 0] * z)
                       * np.exp(-0.5 * (z - mean)**2 / variance) / np.sqrt(2 * np.pi * variance),
                       mean - 10 * np.sqrt(variance), mean + 10 * np.sqrt(variance),
                       epsabs=1e-25)[0]
        self.assertAlmostEqual(actual, np.log(density), places=10)
        np.testing.assert_allclose(actual, multivariate_normal.logpdf(
            residual, mean * design[:, 0], covariance + variance * (design[:, :1] @ design[:, :1].T)))

    def test_shared_motion_across_epochs_and_perspective(self):
        hip_epoch = 2448348.75
        gaia, _, _ = scans(ANCHOR['ref_epoch'], 'DR4')
        hip, _, _ = scans(hip_epoch, 'Hip2', residual=True)
        state = reference_state(ANCHOR | {'parallax': 750., 'pmra': 2500.,
                                          'pmdec': -1400., 'radial_velocity': 800.})
        propagated, vector_velocity = space_motion(state, np.array([hip_epoch]))
        propagated = propagated[0]
        distance = np.linalg.norm(propagated)
        normal = propagated / distance
        ra = np.rad2deg(np.arctan2(normal[1], normal[0]))
        dec = np.rad2deg(np.arcsin(normal[2]))
        pmra, pmdec = sky_basis(ra, dec)[1:] @ vector_velocity * MAS_PER_RAD / distance
        rv = (normal @ vector_velocity) * MAS_PER_RAD * AUYR_KMS / state[2]
        hip_state = (ra, dec, state[2] / distance, pmra, pmdec, rv, hip_epoch)
        for source in (gaia, hip):
            np.testing.assert_allclose(predict_al(source, state), predict_al(source, hip_state), atol=1e-7)
        zero_velocity = state.copy()
        zero_velocity[5] = 0.
        self.assertGreater(np.max(np.abs(predict_al(hip, state) - predict_al(hip, zero_velocity))), 8.)

    def test_mass_function_matches_reflex_orbit(self):
        period, amplitude, _, ecc, _, inc, _ = PLANET
        stellar_mass = 0.9
        axis, mass = companion_mass_and_axis(period, amplitude, ecc, inc, stellar_mass)
        ratio = mass * 1.89813e27 / (stellar_mass * 1.98847e30)
        velocity = 2 * np.pi * axis * AU_M * ratio / (1 + ratio) * np.sin(inc)
        self.assertAlmostEqual(velocity / (period * DAY_S * np.sqrt(1 - ecc**2)), amplitude)
        # Verify the positive line-of-sight derivative against the RV expression.
        span = np.array([201.0 - 0.001, 201.0 + 0.001])
        cos_e, sin_e, root = kepler_coordinates(PLANET, span)
        omega = PLANET[4]
        projected = (np.sin(omega) * (cos_e - ecc) + np.cos(omega) * root * sin_e)
        reflex_m = axis * AU_M * ratio / (1 + ratio) * np.sin(inc) * projected
        np.testing.assert_allclose(np.diff(reflex_m) / (0.002 * DAY_S),
                                   orbital_rv(PLANET, np.array([201.])), rtol=1e-8)

    def test_time_conversion_preserves_elapsed_precision(self):
        elapsed, origin = rv_elapsed_tcb(np.array([0., 10., 100.]), 2457000.0, 'tdb')
        self.assertGreater(origin, 2457000.0)
        np.testing.assert_allclose(elapsed, [0., 10., 100.], atol=2e-6)
        self.assertGreater(elapsed[-1], 100.)

    def test_rejects_state_behind_the_tangent_plane(self):
        sample, _, _ = scans(ANCHOR['ref_epoch'], 'DR4')
        state = reference_state(ANCHOR | {'ra': 250., 'dec': 30.})
        diagnostics = _AstrometricTerm(sample).evaluate(state, [], 0, 0., 1., True)
        self.assertEqual(diagnostics['loglike'], -np.inf)
        self.assertIn('Nonfinite prediction', diagnostics['failure'])


class JointSimulationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        rv = root / 'datafiles' / 'target' / 'RV'
        rv.mkdir(parents=True)
        for i in range(2):
            times = np.linspace(2448290. + i * 17, 2458300., 20)
            np.savetxt(rv / f'{i}.vels', np.column_stack((times, np.sin(times) * 200, 3 + times * 0)))
        # A legacy directory can coexist, even with files that must never be read.
        am = rv.parent / 'AM'
        am.mkdir()
        (am / 'bad_hipgaia.hg123').write_text('This unrelated legacy table must not be read.')
        (am / 'bad_gost.csv').touch()
        self.gaia, _, _ = scans(ANCHOR['ref_epoch'], 'DR4')
        self.hip, design, reference = scans(2448348.75, 'Hip2', residual=True)
        weighting = design.T / self.hip.covariance
        self.catalogue = CatalogueAstrometry(
            geometry=self.hip, observed=reference, covariance=np.eye(5) + 0.08,
            operator=np.linalg.solve(weighting @ design, weighting), reference=reference,
            provenance={'reduction': 'Hip2_recalibrated', 'source': 'synthetic BMB23 catalogue'})

    def simulation(self, mode):
        sim = Simulation()
        sim.read_loc = self.temp.name + '/'
        sim.save_loc = self.temp.name + '/'
        sim.astrometry_mode = mode
        sim.astrometry_reference = ANCHOR.copy()
        sim.joint_astrometry_inputs = {'gaia': self.gaia}
        if mode in ('GDR4_HIAD', 'GDR4_HCAT'):
            sim.joint_astrometry_inputs['hipparcos'] = (
                self.hip if mode == 'GDR4_HIAD' else self.catalogue)
        return sim

    def test_mode_selection_and_parameter_registration(self):
        for mode, dataset in [('GDR4_ONLY', None), ('GDR4_HIAD', 'Hipparcos IAD'),
                              ('GDR4_HCAT', 'Hipparcos catalogue')]:
            with self.subTest(mode=mode):
                sim = self.simulation(mode)
                sim.astrometric_noise = {'gaia': {'fit_error_scale': True},
                                         'hipparcos': {'fit_jitter': False, 'jitter': 0.4}}
                sim.load_data('target')
                model = sim.prepare_joint_model(2)
                theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                                  for block in model for p in block[block.C_]])
                report = sim.joint_astrometry_report(theta)
                output = Path(sim.saveplace)
                self.assertTrue((output.parent / 'temp' / 'joint_astrometry_k2_report.pkl').is_file())
                self.assertFalse((output / 'temp').exists())
                expected = {'RV', 'Gaia DR4'}
                if dataset:
                    expected.add(dataset)
                self.assertEqual(set(report['log_likelihood']), expected)
                self.assertEqual(report['mode'], mode)
                self.assertEqual(model.kplan__, 2)
                self.assertEqual(model.nins__, 2)
                parameters = {p['name']: p for p in report['parameters']}
                self.assertEqual(parameters['Jitter Scalar Gaia']['prior'], 'LogUniform')
                self.assertEqual(parameters['Systemic Radial Velocity']['value'], 120.)
                self.assertEqual('Jitter Hipp' in parameters, dataset is not None)
                if dataset:
                    self.assertEqual(report['astrometric_noise'][dataset]['jitter_mas'], 0.4)
                    self.assertEqual(report['astrometric_noise'][dataset]['error_scale'], 1.)
                self.assertTrue(np.isfinite(list(report['log_likelihood'].values())).all())

    def test_rejects_double_counting_and_wrong_branch(self):
        sim = self.simulation(['GDR4_HIAD', 'GDR4_HCAT'])
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            sim.load_data('target')
        sim = self.simulation('GDR4_HCAT')
        sim.joint_astrometry_inputs['hipparcos_iad'] = self.hip
        with self.assertRaisesRegex(ValueError, 'no other astrometry'):
            sim.load_data('target')
        sim = self.simulation('GDR4_HCAT')
        sim.astrometry_data = {'catalogues': ('GDR3',)}
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            sim.load_data('target')
        sim = self.simulation('GDR4_HCAT')
        sim.joint_astrometry_inputs['hipparcos'] = self.hip
        with self.assertRaisesRegex(ValueError, 'recalibrated Hipparcos catalogue'):
            sim.load_data('target')
        sim = self.simulation('GDR4_HCAT')
        sim.joint_astrometry_inputs['hipparcos'].provenance['reduction'] = 'Hip2'
        with self.assertRaisesRegex(ValueError, 'BMB23 recalibrated'):
            sim.load_data('target')

    def test_noise_conditions_and_metadata_follow_their_mission_and_covariance_role(self):
        sim = self.simulation('GDR4_HIAD')
        sim.load_data('target')
        values = {'Jitter Hipp': .9, 'Jitter Gaia': .4,
                  'Jitter Scalar Hipp': 1.25, 'Jitter Scalar Gaia': 1.15}
        for name, value in values.items():
            sim.add_condition([name, 'fixed', value])
        model = sim.prepare_joint_model(1)
        self.assertFalse(sim.conds)
        parameters = {p.name: p for block in model for p in block}
        for name, symbol, texname, unit in (
                ('Jitter Hipp', 'J⁽ᴴ⁾', r'J_{\rm Hipp}', 'mas'),
                ('Jitter Gaia', 'J⁽ᴳ⁾', r'J_{\rm Gaia}', 'mas'),
                ('Jitter Scalar Hipp', 'S⁽ᴴ⁾', r'S_{\rm Hipp}', ''),
                ('Jitter Scalar Gaia', 'S⁽ᴳ⁾', r'S_{\rm Gaia}', '')):
            parameter = parameters[name]
            self.assertEqual((parameter.mininame, parameter.texname, parameter.unit), (symbol, texname, unit))
            self.assertFalse(parameter.is_circular)
            self.assertFalse(parameter.is_hou)
        theta = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                          for block in model for p in block[block.C_]])
        report = sim.joint_astrometry_report(theta)
        for mission, jitter, scalar in (('Gaia DR4', .4, 1.15), ('Hipparcos IAD', .9, 1.25)):
            self.assertEqual(report['astrometric_noise'][mission]['jitter_mas'], jitter)
            self.assertEqual(report['astrometric_noise'][mission]['error_scale'], scalar)
        self.assertEqual({p['name']: p['value'] for p in report['parameters'] if p['name'] in values}, values)
        sim.add_condition(['Jitter Scalar Gaia', 'fixed', 0.])
        sim.apply_conditions()
        with self.assertRaisesRegex(ValueError, 'Jitter Scalar Gaia'):
            sim.update_model()

    def test_generated_priors(self):
        sim = self.simulation('GDR4_ONLY')
        sim.astrometric_noise = {'gaia': {'fit_error_scale': True}}
        sim.astrometry_reference['radial_velocity_error'] = 2.
        sim.load_data('target')
        sim.prepare_joint_model(1)
        sim._prepare_run_dynesty()
        namespace = {'np': np, 'A_': sim.model.A_, 'mod_fixed_': sim.model.mod_fixed}
        dynesty, reddemcee = io.StringIO(), io.StringIO()
        sim._write_prior_dynesty(dynesty)
        sim._write_prior_reddemcee(reddemcee)
        exec(dynesty.getvalue(), namespace)
        transform = namespace['my_prior']
        exec(reddemcee.getvalue(), namespace)
        prior = namespace['my_prior']
        x = np.full(sim.model.ndim__, 0.5)
        params = {p.name: p for b in sim.model for p in b}
        jitter = params['Jitter Gaia'].cpointer
        scale = params['Jitter Scalar Gaia'].cpointer
        inclination = params['Inclination 1'].cpointer
        x[scale] = 0.25
        x[inclination] = 0.25
        actual = transform(x)
        self.assertAlmostEqual(actual[jitter], 2.5)
        self.assertAlmostEqual(actual[scale], 0.2 * 25**0.25)
        self.assertAlmostEqual(actual[inclination], np.pi / 3)
        self.assertTrue(np.isfinite(prior(actual)))
        second = actual.copy()
        second[scale] *= 2
        self.assertAlmostEqual(prior(actual) - prior(second), np.log(2))
        actual[jitter] = -0.1
        self.assertEqual(prior(actual), -np.inf)

        sim = self.simulation('GDR4_ONLY')
        sim.astrometric_noise = {'gaia': {'jitter_prior': {'prior': 'LogUniform', 'limits': [0., 5.]}}}
        sim.load_data('target')
        with self.assertRaisesRegex(ValueError, 'LogUniform limits must be positive'):
            sim.prepare_joint_model(0)

    def test_agis_excess_noise_and_fitted_jitter_are_exclusive(self):
        sim = self.simulation('GDR4_ONLY')
        self.gaia.provenance['agis_excess_noise_policy'] = 'baseline'
        sim.load_data('target')
        with self.assertRaisesRegex(ValueError, 'fixed zero Gaia jitter'):
            sim.prepare_joint_model(0)

        sim = self.simulation('GDR4_ONLY')
        sim.astrometric_noise = {'gaia': {'fit_jitter': False, 'jitter': 0.}}
        sim.load_data('target')
        model = sim.prepare_joint_model(0)
        self.assertIn('Jitter Gaia', [p.name for b in model for p in b[b.A_]])
