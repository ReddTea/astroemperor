"""Verify mission-specific IAD plots against the fitted likelihood prediction."""

from pathlib import Path
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.patches import Ellipse
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import kepler
from astropy.time import Time

from astroemperor import Simulation, canvas
from astroemperor.block_repo import AstrometryKeplerianBlock
from astroemperor.emp_model import ReddModel
from astroemperor.qol_utils import DataWrapper, get_support
import test_astrometry_runtime as runtime_fixtures


class AstrometryPlotTests(unittest.TestCase):
    def setUp(self):
        self.inputs = runtime_fixtures.IndependentAstrometryRuntimeTests()
        self.inputs.setUp()
        self.addCleanup(self.inputs.doCleanups)
        self.addCleanup(plt.close, 'all')

    def prepare(self, hipp=True, gdr4=True, absolute=False, catalogues=(),
                fixed_ra=None):
        if absolute:
            if hipp:
                self.inputs.write_iad('HIPP2')
            frame = self.inputs.write_iad('GDR4')
            if catalogues:
                self.inputs.write_catalogues(catalogues)
            # This tangent origin creates a large (~636 mas) centroid baseline.
            # The sky panel must remove that baseline, unlike the raw AL input.
            origin_ra = 70.0 - 636.0 / (3.6e6 * np.cos(np.deg2rad(-30.0)))
            options = {'GDR4': {
                'observation_kind': 'along_scan_position',
                'ra0': origin_ra, 'dec0': -30.0, 'time_scale': 'tcb',
            }}
            wrapper = DataWrapper(
                'target', read_loc=str(self.inputs.base) + '/', include=['AM'],
                astrometry_data={'hipp2_iad': hipp, 'gdr4_iad': True,
                                 'catalogues': catalogues},
                astrometry_reference='HIPP2' if hipp else 'GDR3',
                astrometry_solutions=self.inputs.references,
                astrometry_iad_options=options,
            )
        else:
            wrapper, _ = self.inputs.load(hipp=hipp, gdr4=gdr4,
                                          catalogues=catalogues)

        if 'GDR4' in wrapper['AM']['iad_sources']:
            data = wrapper['AM']['iad_sources']['GDR4']['data']
            data['SRES'] = np.linspace(0.2, 0.45, len(data))
            # Rounded scan coefficients need not have norm exactly one.
            data[['CPSI', 'SPSI']] *= 1.0002

        # Generate physically predicted AL measurements plus known nonzero noise
        # so the tests distinguish O-C from raw RES and verify reconstruction.
        functions, theta, _, _ = self.inputs.generate(
            wrapper, fixed_ra=fixed_ra, include_orbit=True)
        expanded = functions['_expanded_am_theta'](theta)
        orbit = functions['astrometry_iad_model'](expanded)
        reference = functions['fitted_reference_state'](
            expanded[functions['AM_OFFSET_SLICE']])
        for name, description in functions['IAD_SOURCES'].items():
            prediction = functions['predict_iad'](description, orbit, reference)
            noise = np.linspace(-0.3, 0.3, len(prediction))
            frame = wrapper['AM']['iad_sources'][name]['data']
            frame['RES'] = np.asarray(prediction, dtype=float) + noise
        functions, theta, model, script = self.inputs.generate(
            wrapper, fixed_ra=fixed_ra, include_orbit=True)
        if 'GDR4' in functions['AM_JITTER_INDICES']:
            expanded = functions['_expanded_am_theta'](theta)
            expanded[functions['AM_JITTER_INDICES']['GDR4']] = 0.35
            theta = np.delete(expanded, functions['A_'])
        # The fixture bypasses posterior/prior setup; provide the exact fixed
        # parameter information that a fitted model obtains from refresh__().
        model.A_ = functions['A_']
        model.C_ = np.flatnonzero(model.mod_fixed == None)
        model.kplan__ = 1
        model.model_constants = {
            'A_': model.A_, 'mod_fixed_': model.mod_fixed,
            'nan': 'np.nan', 'cornums': model.cornums,
        }
        output = script.parent.parent
        return model, theta, functions, output

    @staticmethod
    def residual_container(axis):
        containers = [container for container in axis.containers
                      if isinstance(container, ErrorbarContainer)]
        if not containers or containers[0].lines[0] is None:
            raise AssertionError('The first residual errorbar must contain the O-C data')
        return containers[0]

    @staticmethod
    def source_scatter(axis, source):
        aliases = ('HIPP2', 'Hipparcos') if source == 'HIPP2' else ('GDR4', 'Gaia DR4')
        collections = [artist for artist in axis.collections
                       if isinstance(artist, PathCollection)
                       and artist.get_array() is not None
                       and any(name in artist.get_label() for name in aliases)]
        if len(collections) != 1:
            raise AssertionError('Expected one labelled ' + source + ' IAD scatter')
        return collections[0]

    def assert_source_plot(self, name, model, theta, functions, output):
        function = canvas.plot_hipparcos if name == 'HIPP2' else canvas.plot_gdr4
        figure = function(model_=model, input_theta=theta,
                          options={'saveloc': str(output), 'binning': 'ccd',
                                   'residual_binning': 'ccd'})
        self.assertEqual(len(figure.axes), 2)
        left, right = figure.axes
        self.assertLess(left.get_position().x0, right.get_position().x0)
        filename = 'hipparcos_model.png' if name == 'HIPP2' else 'gdr4_model.png'
        self.assertTrue((output / 'plots' / 'models' / filename).is_file())

        report = functions['loglike_AM_components'](
            theta, return_diagnostics=True)[name]
        expected_residual = np.asarray(report['residuals'], dtype=float)
        np.testing.assert_allclose(expected_residual,
                                   np.linspace(-0.3, 0.3, len(expected_residual)),
                                   atol=1e-7)
        errorbar = self.residual_container(right)
        np.testing.assert_allclose(errorbar.lines[0].get_ydata(), expected_residual,
                                   atol=1e-7)
        segments = np.asarray(errorbar.lines[2][0].get_segments())
        actual_sigma = (segments[:, 1, 1] - segments[:, 0, 1]) / 2
        np.testing.assert_allclose(actual_sigma, np.sqrt(report['variance']),
                                   rtol=1e-10, atol=1e-10)

        source = functions['IAD_SOURCES'][name]
        data = source['data']
        expanded = functions['_expanded_am_theta'](theta)
        orbit = functions['astrometry_iad_model'](expanded)[:2, source['slice']].T
        direction = data[['CPSI', 'SPSI']].to_numpy(dtype=float)
        norm_sq = np.sum(direction**2, axis=1)
        expected_xy = orbit + expected_residual[:, None] * direction / norm_sq[:, None]
        points = self.source_scatter(left, name)
        np.testing.assert_allclose(points.get_offsets(), expected_xy, atol=1e-7)
        scan_bars = next(artist for artist in left.collections
                         if isinstance(artist, LineCollection))
        displacement = np.sqrt(report['variance'])[:, None] * direction / norm_sq[:, None]
        expected_segments = np.stack((expected_xy - displacement,
                                      expected_xy + displacement), axis=1)
        np.testing.assert_allclose(scan_bars.get_segments(), expected_segments, atol=1e-7)
        raw_bars = [container for container in right.containers
                    if isinstance(container, ErrorbarContainer)][1]
        raw_segments = np.asarray(raw_bars.lines[2][0].get_segments())
        binned_sigma = (raw_segments[:, 1, 1] - raw_segments[:, 0, 1]) / 2
        # Both layers use fitted measurement errors; the foreground defaults
        # to transit means, explicitly kept at CCD resolution for this check.
        np.testing.assert_allclose(binned_sigma, np.sqrt(report['variance']), atol=1e-10)
        self.assertFalse(any(isinstance(patch, Ellipse) for patch in left.patches))
        return figure

    def test_hipparcos_and_gdr4_residual_plots_have_two_axes_and_correct_errors(self):
        model, theta, functions, output = self.prepare()
        for name in ('HIPP2', 'GDR4'):
            with self.subTest(source=name):
                self.assert_source_plot(name, model, theta, functions, output)

    def test_absolute_gdr4_centroids_are_reconstructed_without_the_large_baseline(self):
        model, theta, functions, output = self.prepare(absolute=True)
        raw = functions['IAD_SOURCES']['GDR4']['data']['RES'].to_numpy()
        self.assertGreater(np.max(np.abs(raw)), 100.0)
        figure = self.assert_source_plot('GDR4', model, theta, functions, output)
        points = self.source_scatter(figure.axes[0], 'GDR4').get_offsets()
        self.assertLess(np.max(np.abs(points)), 1.0)

    def test_plotting_free_and_expanded_fixed_parameter_vectors_agrees(self):
        model, theta, functions, output = self.prepare(fixed_ra=0.4)
        free_figure = self.assert_source_plot('HIPP2', model, theta, functions, output)
        full = functions['_expanded_am_theta'](theta)
        full_figure = canvas.plot_hipparcos(
            model_=model, input_theta=repr(full.tolist()),
            options={'saveloc': str(output), 'binning': 'ccd', 'residual_binning': 'ccd'})
        np.testing.assert_allclose(
            self.residual_container(free_figure.axes[1]).lines[0].get_ydata(),
            self.residual_container(full_figure.axes[1]).lines[0].get_ydata(),
            atol=1e-10)
        np.testing.assert_allclose(
            self.source_scatter(free_figure.axes[0], 'HIPP2').get_offsets(),
            self.source_scatter(full_figure.axes[0], 'HIPP2').get_offsets(),
            atol=1e-10)

    def test_catalogue_measurements_are_not_rendered_in_the_iad_figures(self):
        model, theta, functions, output = self.prepare(catalogues=('GDR2', 'GDR3'))
        for source in ('HIPP2', 'GDR4'):
            figure = self.assert_source_plot(source, model, theta, functions, output)
            for axis in figure.axes:
                labels = axis.get_legend_handles_labels()[1]
                self.assertFalse(any('GDR2' in label or 'GDR3' in label
                                     or 'Catalogue' in label for label in labels))

    def test_missing_and_empty_iad_sources_raise_clear_errors(self):
        model, theta, _, output = self.prepare(hipp=True, gdr4=False)
        with self.assertRaisesRegex(ValueError, 'GDR4'):
            canvas.plot_gdr4(model_=model, input_theta=theta,
                             options={'saveloc': str(output)})
        model, theta, _, output = self.prepare()
        source = model.data_AM['iad_sources']['GDR4']
        source['data'] = source['data'].iloc[:0].copy()
        with self.assertRaisesRegex(ValueError, '(GDR4|empty|observations)'):
            canvas.plot_gdr4(model_=model, input_theta=theta,
                             options={'saveloc': str(output)})

    def test_source_colors_share_the_epoch_normalization_between_panels(self):
        model, theta, functions, output = self.prepare()
        figure = self.assert_source_plot('GDR4', model, theta, functions, output)
        epochs = functions['IAD_SOURCES']['GDR4']['data']['BJD'].to_numpy()
        colored = []
        for axis in figure.axes:
            candidates = [artist for artist in axis.collections
                          if isinstance(artist, PathCollection)
                          and artist.get_array() is not None
                          and np.asarray(artist.get_array()).shape == epochs.shape]
            self.assertTrue(candidates, 'Each panel must encode the source epochs')
            colored.append(candidates[0])
        np.testing.assert_allclose(colored[0].get_array(), epochs)
        np.testing.assert_allclose(colored[1].get_array(), Time(epochs, format='jd', scale='tcb').jyear)
        np.testing.assert_allclose(colored[0].cmap(colored[0].norm(colored[0].get_array())),
                                   colored[1].cmap(colored[1].norm(colored[1].get_array())))
        np.testing.assert_allclose(colored[0].cmap(0.), to_rgba('tab:green'))
        np.testing.assert_allclose(colored[0].cmap(1.), to_rgba('tab:blue'))
        override = canvas.plot_gdr4(model, theta, {
            'saveloc': str(output), 'binning': 'ccd', 'residual_binning': 'ccd',
            'per_planet': False, 'cmap': 'viridis'})
        custom = []
        for axis in override.axes:
            artist = next(item for item in axis.collections
                          if isinstance(item, PathCollection) and item.get_array() is not None
                          and np.asarray(item.get_array()).shape == epochs.shape)
            self.assertEqual(artist.cmap.name, 'viridis')
            custom.append(artist.norm(artist.get_array()))
        # A JD-to-Julian-year rounding difference can straddle one discrete
        # viridis lookup bin; compare the underlying epoch fractions instead.
        np.testing.assert_allclose(custom[0], custom[1], rtol=1e-10, atol=1e-10)

    def test_plotting_does_not_mutate_a_previously_loaded_likelihood(self):
        model, theta, functions, output = self.prepare(absolute=True)
        expected_loglike = functions['loglike_AM'](theta)
        times = functions['time_iad_all'].copy()
        script_number = model.model_script_no
        for source in ('HIPP2', 'GDR4'):
            self.assert_source_plot(source, model, theta, functions, output)
        self.assertEqual(model.model_script_no, script_number)
        np.testing.assert_array_equal(functions['time_iad_all'], times)
        self.assertEqual(functions['loglike_AM'](theta), expected_loglike)

    def test_native_single_mission_style_preserves_orbital_landmarks(self):
        model, theta, functions, output = self.prepare(hipp=True, gdr4=False)
        figure = canvas.plot_hipparcos(model, theta, {'saveloc': str(output)})
        np.testing.assert_array_equal(figure.get_size_inches(), (10, 4))
        self.assertEqual(figure.axes[1].yaxis.get_label_position(), 'right')
        for axis in figure.axes:
            self.assertIn('monospace', axis.xaxis.label.get_fontfamily())
            for spine in axis.spines.values():
                np.testing.assert_allclose(to_rgba(spine.get_edgecolor()), to_rgba('gray'))
                self.assertEqual(spine.get_linewidth(), 3)
        expanded = functions['_expanded_am_theta'](theta)
        parallax = functions['AM_PLX_ref'] - expanded[functions['AM_OFFSET_SLICE']][2]
        helpers = dict(functions)
        helper = Path(get_support('astrometry/plot.00'))
        exec(compile(helper.read_text(), str(helper), 'exec'), helpers)
        expected = helpers['calc_astro_nodes'](expanded[functions['AM_KEPLER_SLICES'][0]], parallax)
        nodes = next(line for line in figure.axes[0].lines if line.get_label() == '_nodes')
        periapsis = next(line for line in figure.axes[0].lines if line.get_label() == '_periapsis')
        np.testing.assert_allclose(nodes.get_xdata(), expected[0, 2:])
        np.testing.assert_allclose(nodes.get_ydata(), expected[1, 2:])
        np.testing.assert_allclose(periapsis.get_xdata(), [0, expected[0, 1]])
        np.testing.assert_allclose(periapsis.get_ydata(), [0, expected[1, 1]])

    def test_sky_limits_ignore_uncertainty_segments(self):
        model, theta, _, output = self.prepare(hipp=True, gdr4=False)
        options = {'saveloc': str(output), 'binning': 'ccd', 'residual_binning': 'ccd'}
        first = canvas.plot_hipparcos(model, theta, options)
        first.canvas.draw()
        expected = np.r_[first.axes[0].get_xlim(), first.axes[0].get_ylim()]
        model.data_AM['iad_sources']['HIPP2']['data']['SRES'] *= 1000
        enlarged = canvas.plot_hipparcos(model, theta, options)
        enlarged.canvas.draw()
        actual = np.r_[enlarged.axes[0].get_xlim(), enlarged.axes[0].get_ylim()]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(enlarged.astrometry_data['Hipparcos']['observations'],
                                      first.astrometry_data['Hipparcos']['observations'])

    def test_iad_plot_data_is_written_under_the_run_temp_directory(self):
        model, theta, functions, output = self.prepare(absolute=True)
        location = output / 'datalogs/target/run_5/k1'
        canvas.plot_gdr4(model_=model, input_theta=theta,
                         options={'saveloc': str(location)})
        temporary = location.parent / 'temp'
        self.assertTrue((temporary / 'temp_AM_metadata_k1_plot.json').is_file())
        self.assertTrue((temporary / 'temp_gdr4_k1_plot.csv').is_file())
        self.assertFalse((location / 'temp').exists())

    def test_multiple_orbits_share_one_time_grid_covering_the_observed_epochs(self):
        original, theta, _, _ = self.prepare()
        extra_planet = AstrometryKeplerianBlock(0, 2, False)
        blocks = [original.bloques[0], extra_planet] + original.bloques[1:]
        start = 0
        for block in blocks:
            block.slice = slice(start, start + len(block))
            start += len(block)
        model = ReddModel(blocks, data_AM=original.data_AM)
        model.nins__ = 0
        model.cornums = np.zeros(0, dtype=int)
        model.switch_AM = True
        second = np.array([1379.0, 19.0, .81, .21, 1.4, .95, .3])
        theta = np.concatenate((theta[:7], second, theta[7:]))
        output = self.inputs.base / 'two_planet_plot'
        (output / 'temp').mkdir(parents=True)
        script = Path(model.write_model(loc=str(output)))
        namespace = {'np': np, 'pd': pd, 'kepler': kepler,
                     'A_': [], 'mod_fixed_': model.mod_fixed}
        exec(compile(script.read_text(), str(script), 'exec'), namespace)
        helper = Path(get_support('astrometry/plot.00'))
        exec(compile(helper.read_text(), str(helper), 'exec'), namespace)
        figure = canvas.plot_gdr4(
            model_=model, input_theta=theta,
            options={'saveloc': str(output), 'orbit_points': 31})
        curve = next(line for line in figure.axes[0].lines if len(line.get_xdata()) == 31)
        source = namespace['IAD_SOURCES']['GDR4']
        times = source['data']['BJD'].to_numpy()
        start = times.min() - namespace['common_t']
        self.assertGreater(abs(start), 1000.0)
        span = max(theta[0], theta[7], np.ptp(times))
        grid = np.linspace(start, start + span, 31)
        parallax = namespace['AM_PLX_ref'] - theta[namespace['AM_OFFSET_SLICE']][2]
        expected = sum(namespace['calc_astro_new_t'](
            theta[parameter_slice], parallax, tt=grid)
            for parameter_slice in namespace['AM_KEPLER_SLICES'])
        self.assertEqual(len(curve.get_xdata()), 31)
        np.testing.assert_allclose(curve.get_xdata(), expected[0], atol=1e-12)
        np.testing.assert_allclose(curve.get_ydata(), expected[1], atol=1e-12)
        self.assertGreaterEqual(grid[-1] + namespace['common_t'], times.max())

    def test_default_routing_selects_the_active_iad_sources_without_mutating_switches(self):
        simulation = Simulation()
        cases = (
            (True, False, (), (True, False, False)),
            (False, True, (), (False, True, False)),
            (True, True, (), (True, True, False)),
            (True, False, ('GDR2', 'GDR3'), (True, False, True)),
            (True, True, ('GDR2', 'GDR3'), (True, True, False)),
            (False, True, ('GDR2', 'GDR3'), (False, True, False)),
        )
        for hipp, gdr4, catalogues, expected in cases:
            with self.subTest(hipp=hipp, gdr4=gdr4, catalogues=catalogues):
                model, _, _, _ = self.prepare(hipp=hipp, gdr4=gdr4,
                                               catalogues=catalogues)
                simulation.model = model
                simulation.data_AM = model.data_AM
                hip_options = dict(simulation.plot_hipparcos)
                gdr4_options = dict(simulation.plot_gdr4)
                options = (simulation.plot_hipparcos, simulation.plot_gdr4,
                           dict(simulation.plot_astrometric_model, plot=True))
                actual = tuple(simulation._plot_is_enabled(option) for option in options)
                self.assertEqual(actual, expected)
                self.assertEqual(simulation.plot_hipparcos, hip_options)
                self.assertEqual(simulation.plot_gdr4, gdr4_options)
                self.assertFalse(simulation._plot_is_enabled(
                    dict(simulation.plot_hipparcos, plot=False)))
        names = [options['name'] for options in simulation.plot_all_list]
        self.assertIn('plot_hipparcos', names)
        self.assertIn('plot_gdr4', names)
        simulation.plot_all['plot'] = False
        self.assertFalse(simulation._plot_is_enabled(simulation.plot_hipparcos))
        self.assertFalse(simulation._plot_is_enabled(simulation.plot_gdr4))

    def test_mission_plot_binning_options_are_independent(self):
        simulation = Simulation()
        other = Simulation()
        defaults = dict(simulation.plot_astrometric_model['binning'])
        options = (simulation.plot_astrometric_model, simulation.plot_hipparcos,
                   simulation.plot_gdr4)
        for index, first in enumerate(options):
            for second in options[index + 1:]:
                self.assertIsNot(first['binning'], second['binning'])
        simulation.plot_gdr4['binning']['gaia'] = 'ccd'
        simulation.plot_hipparcos['binning']['hipparcos'] = 'transit'
        self.assertEqual(simulation.plot_astrometric_model['binning'], defaults)
        self.assertEqual(simulation.plot_hipparcos['binning']['gaia'], defaults['gaia'])
        self.assertEqual(simulation.plot_gdr4['binning']['hipparcos'], defaults['hipparcos'])
        self.assertEqual(other.plot_astrometric_model['binning'], defaults)
        self.assertEqual(other.plot_hipparcos['binning'], defaults)
        self.assertEqual(other.plot_gdr4['binning'], defaults)


if __name__ == '__main__':
    unittest.main()
