"""Posterior sampling, orbital clocks, scan geometry and analytic event limits."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from astropy.constants import R_sun
from astropy.time import Time
import h5py
import matplotlib.pyplot as plt
import numpy as np

import astroemperor as emp
from astroemperor.astrometry.joint_astrometry import AU_M, companion_mass_and_axis, predict_al
from astroemperor.orbital_events import transit
from astroemperor.param_repo import ParameterLayout
from astroemperor.result_storage import FORMAT, VERSION, _write_json
import test_planet_parameterisations as fixtures


EPOCH = 2459000.


class PredictionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        self.folder = Path(tmp.name) / 'k1'
        (self.folder / 'restore').mkdir(parents=True)

    def circular(self, cherry=False):
        # Fixed phase, eccentricity, trend and jitter; free amplitude varies by draw.
        blocks, params = [], []
        for kind, values in [('Keplerian', [10., None, 0., 0., 0.]),
                             ('Offset', [12.]), ('Jitter', [3.]), ('Acceleration', [1.])]:
            names = [kind + str(i) for i in range(len(values))]
            blocks.append(dict(type_=kind, parameters=names, parameterisation=0, accel_unit='day'))
            params.extend(dict(name=n, fixed=v, derived=False) for n, v in zip(names, values))
        settings = dict(rv_time_scale='tdb', starmass=1., stellar_radius=1.,
                        cherry={'cherry': cherry, 'median': True})
        meta = dict(target='Test', k=1, blocks=blocks, parameters=params,
                    free_names=['Keplerian1'], settings=settings, storage='standard',
                    instruments=['spec'], epoch=EPOCH, fit={'ajuste': [5.]},
                    statistics={}, discard=2, thin=2)
        with h5py.File(self.folder / 'restore' / 'results.h5', 'w') as f:
            f.attrs.update(format=FORMAT, schema_version=VERSION)
            _write_json(f, 'metadata', meta)
            f['rv/BJD'] = np.array([0., 1.])
            f['cold/chain'] = np.arange(1., 13.).reshape(6, 2, 1)
            f['cold/log_prob'] = np.arange(12.).reshape(6, 2)
        return emp.restore(self.folder)

    def test_draw_selection_rv_and_planning(self):
        result = self.circular()
        dates = EPOCH + np.array([10., 12.5, 15.])
        rv = result.predict(dates, instrument='spec', samples=4)
        np.testing.assert_allclose(sorted(rv.draws[:, 0]), [29., 30., 33., 34.])
        np.testing.assert_allclose(rv.draws[:, 1], 24.5)
        np.testing.assert_allclose(rv.draws[:, 0] + rv.draws[:, 2], 49.)
        self.assertEqual(rv.summary().attrs['unit'], 'm/s')
        output = self.folder / 'prediction.png'
        rv.plot(output=output)
        self.assertTrue(output.is_file())
        baseline = result.predict(dates, samples='fit', instrument='spec')
        ranks = rv.best_times(baseline, uncertainty=1.)
        self.assertEqual(ranks.time.iloc[-1], dates[1])
        self.assertAlmostEqual(ranks.score.iloc[-1], 0.)
        np.testing.assert_allclose(result.predict(dates, samples='fit', planet=1).median,
                                   [5., 0., -5.], atol=1.e-12)
        cherry = self.circular(cherry=True)
        selected = cherry.predict(dates, samples=2, planet=1)
        np.testing.assert_allclose(sorted(selected.draws[:, 0]), [11., 12.])
        cherry.postprocess(burnin=0, thin=1)
        np.testing.assert_allclose(sorted(cherry.predict(dates, samples=6, planet=1).draws[:, 0]),
                                   np.arange(7., 13.))

    def test_noisy_observations_and_validation(self):
        result = self.circular()
        args = dict(times=[EPOCH + 2.5], samples=4000, include_noise=True,
                    instrument='spec', uncertainty=4., seed=34)
        draws = result.predict(**args).draws
        np.testing.assert_array_equal(draws, result.predict(**args).draws)
        self.assertAlmostEqual(draws.std(), 5., delta=.2)
        for kwargs in [dict(level=1), dict(samples=0), dict(instrument='other'),
                       dict(observable='sky'), dict(observable='transit'),
                       dict(observable='separation', inclination=1.), dict(planet=2),
                       dict(include_noise=True), dict(uncertainty=1.)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                result.predict(EPOCH, **kwargs)

    def test_periastron_transit_and_imaging(self):
        result = self.circular()
        with self.assertWarnsRegex(UserWarning, 'circular'):
            next_peri = result.predict([EPOCH, EPOCH + .1], 'periastron', samples='fit')
        np.testing.assert_allclose(next_peri.median - EPOCH, [0., 10.])
        dates = Time([EPOCH, EPOCH + 3.], format='jd', scale='tdb')
        event = result.predict(dates.tcb, 'transit', samples='fit', inclination=np.pi/2)
        self.assertEqual(event.transit_fraction, 1.)
        np.testing.assert_allclose(event.median - EPOCH, [2.5, 12.5])
        axis, _ = companion_mass_and_axis(10., 5., 0., np.pi/2, 1.)
        expected = 10. / np.pi * np.arcsin(R_sun.value / AU_M / axis)
        np.testing.assert_allclose(event.egress - event.ingress, expected, atol=1.e-8)
        missed = result.predict(dates, 'transit', samples=10, inclination=.5)
        self.assertEqual(missed.transit_fraction, 0.)
        self.assertTrue(missed.summary()['median'].isna().all())
        self.assertTrue(result.predict(EPOCH, 'transit', samples=12, inclination=.5).plot().axes)
        sep = result.predict([EPOCH, EPOCH + 2.5], 'separation', samples='fit',
                             inclination=np.pi/2, parallax=50.)
        np.testing.assert_allclose(sep.median, [50 * axis, 0.], atol=1.e-10)

    def test_eccentric_transit_contacts(self):
        from astroemperor.support.vectorised.joint_astrometry import coordinates
        orbit = np.array([[40., 12., .4, .65, 5.4], [40., 12., .4, .65, 5.4]])
        inc = np.array([1.56, .3])
        mid, start, end = transit(orbit, EPOCH, np.array([EPOCH]), np.array([.2, .2]), inc, 2., .1)
        self.assertTrue(start[0, 0] < mid[0, 0] < end[0, 0])
        self.assertTrue(np.isnan(mid[1, 0]))
        cos_e, sin_e, root = coordinates(orbit[:1], np.array([start[0, 0], end[0, 0]]) - EPOCH)
        x, y = cos_e - .65, root * sin_e
        along = np.cos(5.4)*x - np.sin(5.4)*y
        across = np.sin(5.4)*x + np.cos(5.4)*y
        self.assertTrue((across > 0).all())
        np.testing.assert_allclose(.2*np.hypot(along, across*np.cos(inc[0])),
                                   2.1 * R_sun.value / AU_M, atol=1e-9)

    def test_generated_mixed_joint_fit_and_future_gaia(self):
        fixture = fixtures.ParameterisationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        sim, runtime = fixture.build('GDR4_HCAT', [1, 3])
        sim.ajuste = np.array([np.mean(p.limits) if p.name != 'Offset PLX' else 0.
                               for b in sim.model for p in b[b.C_]])
        first, second = list(sim.model)[:2]
        sim.ajuste[first[3].cpointer] = .2
        sim.ajuste[second[2].cpointer] = -2.
        original = runtime['joint_astrometry']
        expanded = ParameterLayout(sim.model.mod_fixed).expand(sim.ajuste)
        expected = original.components(expanded, diagnostics=True)['Gaia DR4']['prediction']
        sim._temp_model_module = SimpleNamespace(joint_astrometry=original)
        rv, var = runtime['RVModel'](sim.ajuste[None, :])
        sim._result_rv = rv[0], sim.my_data.RV.to_numpy() - rv[0], var[0]
        sim.result_storage = 'light'
        sim.saveplace = str(self.folder.parent / 'k2')
        saved = sim.save_results()
        result = emp.restore(saved)
        with self.assertRaisesRegex(ValueError, 'saved chain'):
            result.predict(EPOCH)
        for i, label in enumerate(result.metadata['instruments'], 1):
            mask = result.rv['Flag'] == i
            times = result.rv['BJD'][mask] + result.metadata['epoch']
            forecast = sim.predict(times, instrument=label, samples='fit')
            np.testing.assert_allclose(forecast.median, rv[0, mask], atol=1.e-6)
        saved_gaia = result.predict(observable='gaia_al', samples='fit')
        np.testing.assert_allclose(saved_gaia.median, expected, atol=1.e-6)
        # Retain a known draw in a tiny cold chain to test posterior propagation,
        # including the saved, correlated measurement errors.
        with h5py.File(saved, 'r+') as f:
            f['cold/chain'] = sim.ajuste[None, None, :]
        result = emp.restore(saved)
        noisy = result.predict(observable='gaia_al', samples=2000, include_noise=True, seed=4)
        variance = original.components(expanded, diagnostics=True)['Gaia DR4']['variance']
        np.testing.assert_allclose(noisy.draws.var(axis=0), variance, rtol=.14)
        epochs = original.terms['Gaia DR4'].geometry
        geometry = dict(scan_ra=epochs.scan_ra, scan_dec=epochs.scan_dec,
                        parallax_factor=epochs.parallax_factor)
        future = epochs.times + 2000.
        with self.assertRaisesRegex(ValueError, 'geometry'):
            result.predict(future, 'gaia_al', samples='fit')
        prediction = result.predict(future, 'gaia_al', geometry=geometry, samples='fit')
        from astroemperor.astrometry.joint_astrometry import elapsed_in_scale
        test = SimpleNamespace(**geometry, times=future, tangent_point=epochs.tangent_point,
                               fixed_signal=None, reference_al=None, parallax_factor_radial=None)
        state, orbits = original.state(expanded), original.orbits(expanded)
        elapsed = elapsed_in_scale(future, original.phase_epoch, original.orbit_time_scale)
        expected_al = predict_al(test, state, orbits, orbit_elapsed=elapsed)
        np.testing.assert_allclose(prediction.median, expected_al, atol=1.e-6)
        sky = result.predict(Time(future, format='jd', scale='tcb'), 'sky', samples='fit')
        self.assertEqual(sky.draws.shape, (1, len(future), 2))
        self.assertIn('north_median', sky.summary())
        self.assertTrue(sky.plot().axes[0].xaxis_inverted())
        self.assertTrue(prediction.plot().axes)
        self.assertTrue((result.predict(future, 'separation', planet=2, samples='fit').median > 0).all())
