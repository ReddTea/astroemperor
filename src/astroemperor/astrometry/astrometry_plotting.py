"""Shared astrometry figures built from the fitted likelihood diagnostics."""

from functools import wraps
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as plc
from matplotlib.collections import LineCollection
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator
import numpy as np
from astropy.time import Time

from ..plotting_utils import format_sky_axis, set_spine_width
from .joint_astrometry import (
    CatalogueAstrometry, MAS_PER_RAD, elapsed_in_scale, local_plane_coordinates,
    predict_al, sky_basis,
)
from .joint_hipparcos import load_hipparcos_catalogue


def default_plot_options():
    """Return independent options; two-panel figures use half the base height."""
    return {
        'figsize': (10, 8), 'binning': {'gaia': 'auto', 'hipparcos': 'ccd'},
        'residual_binning': 'auto', 'per_planet': True, 'nodes': True,
        'line_width': 2, 'ceil_step': .5, 'label_fontsize': 22,
        'title_fontsize': 12, 'suptitle_fontsize': 18, 'tick_labelsize': 18,
        'major_tick_length': 8, 'minor_tick_length': 4, 'marker_size': 8,
        'scatter_size': 20, 'legend_fs': 14, 'fm_frame_lw': 3,
        'hipparcos_residual_limits': (-16, 16), 'format': 'png', 'dpi': 150,
    }


def _monospace(function):
    @wraps(function)
    def draw(*args, **kwargs):
        with plt.rc_context({'font.family': 'monospace'}):
            return function(*args, **kwargs)
    return draw


def _binning(options, name, identifiers, *, residual=False):
    value = options['residual_binning' if residual else 'binning']
    if isinstance(value, dict):
        value = value.get('gaia' if 'Gaia' in name else 'hipparcos', 'ccd')
    if value == 'auto':
        import pandas as pd
        complete = identifiers is not None and not pd.isna(identifiers).any()
        return 'transit' if complete else 'ccd'
    return value


def _common_plane(xy, native_point, common_point):
    """Exact gnomonic re-projection; native AL directions are not common axes."""
    radial, east, north = sky_basis(*native_point)
    vectors = radial + xy[:, :1] / MAS_PER_RAD * east + xy[:, 1:] / MAS_PER_RAD * north
    common_radial, common_east, common_north = sky_basis(*common_point)
    return np.column_stack((vectors @ common_east, vectors @ common_north)) * (
        MAS_PER_RAD / (vectors @ common_radial))[:, None]

def _groups(times, covariance, transit_id, binning):
    if binning not in (None, 'ccd', 'transit'):
        raise ValueError("Astrometry plot binning must be 'ccd' or 'transit'")
    if binning == 'transit':
        if transit_id is None:
            raise ValueError('Transit plot binning requires mission transit identifiers')
        import pandas as pd
        if pd.isna(transit_id).any():
            raise ValueError('Transit plot binning requires an identifier for every observation')
        codes, identifiers = pd.factorize(transit_id, sort=False)
        indices = [np.flatnonzero(codes == code) for code in range(len(identifiers))]
    else:
        indices = [np.array([i]) for i in range(len(times))]
    for selected in indices:
        cov = (np.diag(covariance[selected]) if covariance.ndim == 1
               else covariance[np.ix_(selected, selected)])
        weights = np.linalg.solve(cov, np.ones(len(selected)))
        weights /= weights.sum()
        yield selected, weights, cov

def joint_epoch_data(term, report, state, orbits, without, phase_epoch, common_point,
                     binning='ccd'):
    """Project AL observations and fitted covariance into one shared tangent plane.

    The unmeasured cross-scan coordinate is supplied by the fitted model.
    Transit displays use generalized least-squares weights from the complete
    fitted within-transit covariance; likelihood observations remain unchanged.
    """
    epochs = term.geometry
    kwargs = dict(phase_epoch=phase_epoch, parallax_factor_radial=epochs.parallax_factor_radial,
                  orbit_elapsed=term.orbit_elapsed)
    native = np.column_stack(local_plane_coordinates(
        epochs.times, epochs.tangent_point, state, orbits, **kwargs)[:2])
    native_background = np.column_stack(local_plane_coordinates(
        epochs.times, epochs.tangent_point, state, without, **kwargs)[:2])
    background = _common_plane(native_background, epochs.tangent_point, common_point)
    full = _common_plane(native, epochs.tangent_point, common_point)
    directions = np.column_stack((epochs.scan_ra, epochs.scan_dec))
    directions /= np.sum(directions**2, axis=1)[:, None]
    observed = _common_plane(native + report['residuals'][:, None] * directions,
                             epochs.tangent_point, common_point) - background
    # Derivative in common-plane mas per native AL mas. A symmetric step
    # avoids magnifying subtraction errors for remote mission tangent origins.
    jacobian = (_common_plane(native + directions, epochs.tangent_point, common_point)
                - _common_plane(native - directions, epochs.tangent_point, common_point)) / 2
    covariance = report['covariance']
    result = {key: [] for key in ('times', 'residuals', 'sigma', 'observations',
                                  'orbital', 'segments', 'counts')}
    for selected, weights, cov in _groups(epochs.times, covariance, epochs.transit_id, binning):
        center = weights @ observed[selected]
        sky_cov = jacobian[selected].T @ (cov * weights[:, None] * weights[None, :]) @ jacobian[selected]
        values, vectors = np.linalg.eigh(sky_cov)
        displacement = (vectors * np.sqrt(np.maximum(values, 0))).T
        for key, value in (
                ('times', weights @ epochs.times[selected]),
                ('residuals', weights @ report['residuals'][selected]),
                ('sigma', np.sqrt(weights @ cov @ weights)), ('observations', center),
                ('orbital', weights @ (full - background)[selected]),
                ('segments', np.stack((center - displacement, center + displacement), axis=1)),
                ('counts', len(selected))):
            result[key].append(value)
    result = {key: np.asarray(value) for key, value in result.items()}
    result['binning'] = binning
    return result


def _joint_landmarks(joint, state, orbits, planet, common_point, start_time):
    period, _, phase, eccentricity, omega, _, _ = orbits[planet]
    anomaly = np.array([0., -omega, np.pi - omega])  # periapsis, ascending, descending
    eccentric = 2 * np.arctan2(np.sqrt(1 - eccentricity) * np.sin(anomaly / 2),
                               np.sqrt(1 + eccentricity) * np.cos(anomaly / 2))
    mean = eccentric - eccentricity * np.sin(eccentric)
    elapsed = (mean - phase) * period / (2 * np.pi)
    start = elapsed_in_scale(np.array([start_time]), joint.phase_epoch, joint.orbit_time_scale)[0]
    elapsed += np.ceil((start - elapsed) / period) * period
    times = Time(joint.phase_epoch, elapsed, format='jd', scale=joint.orbit_time_scale).tcb.jd
    without = [orbit for index, orbit in enumerate(orbits) if index != planet]
    full = np.asarray(local_plane_coordinates(
        times, common_point, state, orbits, joint.phase_epoch, orbit_elapsed=elapsed)[:2])
    background = np.asarray(local_plane_coordinates(
        times, common_point, state, without, joint.phase_epoch, orbit_elapsed=elapsed)[:2])
    return full - background

def _catalogue_geometry(observed, background, covariance, native_point=None, common_point=None):
    # Transverse one-sigma envelope over +/- one native year, including cross terms.
    years = np.linspace(-1, 1, 250)
    design = np.zeros((len(years), 2, 5))
    design[:, 0, 0] = design[:, 1, 1] = 1
    design[:, 0, 3] = design[:, 1, 4] = years
    measured = design @ observed
    baseline = design @ background
    if native_point is None:
        centers = measured - baseline
        point = (observed - background)[:2]
        jacobian = design
    else:
        centers = (_common_plane(measured, native_point, common_point) -
                   _common_plane(baseline, native_point, common_point))
        point = (_common_plane(observed[None, :2], native_point, common_point) -
                 _common_plane(background[None, :2], native_point, common_point))[0]
        steps = np.eye(2)  # symmetric one-mas steps in the native tangent plane
        projection = np.stack([
            (_common_plane(measured + step, native_point, common_point) -
             _common_plane(measured - step, native_point, common_point)) / 2
            for step in steps], axis=-1)
        jacobian = projection @ design
    covariance_xy = jacobian @ covariance @ jacobian.transpose(0, 2, 1)
    velocity = np.gradient(centers, years, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    if speed.max() < 1e-10:
        reference_design = np.eye(5)[:2]
        if native_point is not None:
            reference_projection = np.column_stack([
                (_common_plane(observed[None, :2] + step, native_point, common_point) -
                 _common_plane(observed[None, :2] - step, native_point, common_point))[0] / 2
                for step in np.eye(2)])
            reference_design = reference_projection @ reference_design
        values, vectors = np.linalg.eigh(reference_design @ covariance @ reference_design.T)
        angle = np.linspace(0, 2 * np.pi, 250)
        polygon = point + (vectors @ (np.sqrt(np.maximum(values, 0))[:, None] *
                                     np.array([np.cos(angle), np.sin(angle)]))).T
    else:
        normal = np.column_stack((-velocity[:, 1], velocity[:, 0])) / np.maximum(speed[:, None], 1e-30)
        variance = np.einsum('ni,nij,nj->n', normal, covariance_xy, normal)
        offset = np.sqrt(np.maximum(variance, 0))[:, None] * normal
        polygon = np.vstack((centers + offset, (centers - offset)[::-1]))
    return point, polygon


def epoch_colormap(name, count, cmap=None):
    """Shared mission colours for the sky plane and along-scan residuals."""
    if cmap is not None:
        return plt.get_cmap(cmap)
    if 'Gaia' in name:
        return plc.LinearSegmentedColormap.from_list(
            'gaia_epochs', ['tab:green', 'tab:blue'], N=count)
    return plt.get_cmap('plasma')


class _Figure:
    def __init__(self, options, count, mode):
        self.options, self.mode = options, mode
        width, height = options['figsize']
        self.fig = plt.figure(figsize=(width, height / 2 if count == 2 else height))
        grid = self.fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1])
        self.axes = [self.fig.add_subplot(grid[:, 0])]
        if count == 2:
            self.axes.append(self.fig.add_subplot(grid[:, 1]))
        else:
            self.axes.extend((self.fig.add_subplot(grid[0, 1]), self.fig.add_subplot(grid[1, 1])))
        self.fig.subplots_adjust(wspace=.1, hspace=.30, top=.9)


    def _cmap(self, data):
        return epoch_colormap(data['name'], len(data['unbinned']['times']), self.options.get('cmap'))

    def sky(self, curve, datasets):
        axis, options, mode = self.axes[0], self.options, self.mode
        width = options['line_width']
        axis.plot(curve[0], curve[1], color='k', linewidth=width, zorder=1,
                  label='Fitted orbit' if mode == 'GDR4_ONLY' else '_nolegend_')
        axis.plot(0, 0, marker='+', color='k', mew=2, ms=12,
                  ls='none', zorder=4, label='Barycentre')
        for name, data in datasets.items():
            times = data['times']
            original_times = data['unbinned']['times']
            norm = plc.Normalize(original_times.min(), original_times.max() if np.ptp(original_times)
                                 else original_times[0] + 1)
            cmap = self._cmap(data)
            colors = cmap(norm(times))
            points = data['observations']
            if not (mode == 'GDR4_HIAD' and name == 'Hipparcos IAD'):
                segments = data['segments']
                bar_colors = np.repeat(colors, segments.shape[1], axis=0)
                axis.add_collection(LineCollection(segments.reshape(-1, 2, 2), colors=bar_colors,
                                                    alpha=.1 if mode == 'GOST' else .3, linewidths=width, zorder=0),
                                    autolim=mode != 'GOST')
                if 'sky_formal_segments' in data:
                    formal = data['sky_formal_segments']
                    axis.add_collection(LineCollection(formal.reshape(-1, 2, 2), colors=bar_colors,
                                                        alpha=.1 if mode == 'GOST' else .75, linewidths=.8, zorder=1),
                                        autolim=mode != 'GOST')
            binned = data.get('binning') == 'transit' or np.any(data.get('counts', 1) > 1)
            label = ('Gaia DR4 transits' if binned else 'Gaia DR4 CCD') if 'Gaia' in name else 'Hipparcos IAD'
            axis.scatter(points[:, 0], points[:, 1], c=times, cmap=cmap, norm=norm,
                         s=options['scatter_size'], marker='o', label=label,
                         alpha=.5 if mode == 'GDR4_HIAD' and name == 'Hipparcos IAD' else 1, zorder=3)
        axis.set(xlabel=r'$\Delta \alpha_{*}$ [mas]', ylabel=r'$\Delta \delta$ [mas]', title='(a)')
        format_sky_axis(axis, adjustable='datalim')
        axis.plot(.08, .05, color='k', marker=r'$\circlearrowleft$',
                  transform=axis.transAxes, markersize=24, ls='none')

    def residuals(self, axis, data, name, scale='tcb', native_scale='tcb'):
        options = self.options
        original, binned = data['unbinned'], data['binned']
        original_years = getattr(Time(original['times'], format='jd', scale=native_scale), scale).jyear
        axis.errorbar(original_years, original['residuals'], yerr=original['sigma'],
                      fmt='o', ms=3, color='gray', alpha=.3, elinewidth=1,
                      label='Original epochs', zorder=0)
        years = getattr(Time(binned['times'], format='jd', scale=native_scale), scale).jyear
        norm = plc.Normalize(original_years.min(), original_years.max() if np.ptp(original_years)
                             else original_years[0] + 1)
        cmap = self._cmap(data)
        colors = cmap(norm(years))
        axis.errorbar(years, binned['residuals'], yerr=binned['sigma'], fmt='none',
                      ecolor=colors, elinewidth=options['line_width'], zorder=2)
        axis.scatter(years, binned['residuals'], c=years, cmap=cmap, norm=norm,
                     s=options['scatter_size'],
                     label='Transit means' if binned['binning'] == 'transit' else 'Original epochs', zorder=3)
        axis.axhline(0, color='gray', linewidth=1)
        axis.set(xlabel='Epoch [year]', ylabel='O - C [mas]', title=name)
        if 'Hipparcos' in data['name']:
            axis.set_ylim(options['hipparcos_residual_limits'])
        axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))

    def catalogue(self, axis, point, polygon, color, label):
        options = self.options
        axis.add_patch(Polygon(polygon, closed=True, facecolor=color, alpha=.5,
                               edgecolor='none', zorder=0))
        axis.plot(*point, marker='D', color=color, ls='none', ms=options['marker_size'],
                  mec='k', mew=1, zorder=3)
        proxy = (Patch(facecolor=color, alpha=.5, edgecolor='none'),
                 Line2D([], [], ls='none', marker='D', markerfacecolor=color,
                        markeredgecolor='k', markeredgewidth=1))
        if label is not None:
            entries = getattr(axis, '_catalogue_legend', [])
            axis._catalogue_legend = entries + [(proxy, label)]

    def guides(self, nodes, axes=None):
        for axis in (self.axes[:1] if axes is None else axes):
            axis.plot(nodes[0, 1:], nodes[1, 1:], color='gray', ls=':', lw=1, label='_nodes')
            axis.plot([0, nodes[0, 0]], [0, nodes[1, 0]], color='gray', lw=1, label='_periapsis')


    def finish(self, filename, planet=None):
        fig, axes, options = self.fig, self.axes, self.options
        output = Path(options.get('output_dir') or Path(options.get('saveloc', '.')) / 'plots' / 'models')
        output.mkdir(parents=True, exist_ok=True)
        if planet is not None:
            filename += f'_planet_{planet + 1}'
        legend_handles, legend_labels = [], []
        for index, axis in enumerate(axes):
            axis.set_xlabel(axis.get_xlabel(), fontsize=options['label_fontsize'], labelpad=8)
            axis.set_ylabel(axis.get_ylabel(), fontsize=options['label_fontsize'], labelpad=8)
            title = axis.get_title()
            axis.set_title('')
            axis.text(.05, .95, title, transform=axis.transAxes, fontsize=options['title_fontsize'],
                      fontweight='bold', va='top', ha='left')
            axis.tick_params(axis='both', which='major', length=options['major_tick_length'],
                             width=options['line_width'], labelsize=options['tick_labelsize'], direction='in')
            axis.tick_params(axis='both', which='minor', length=options['minor_tick_length'],
                             width=options['line_width'], direction='in')
            axis.minorticks_on()
            if index:
                axis.yaxis.set_label_position('right')
                axis.yaxis.tick_right()
                axis.tick_params(axis='y', right=True, left=False, pad=2)
            if not axis.get_xlabel().startswith('$'):
                continue
            axis.xaxis.set_major_locator(MaxNLocator(5 if index == 0 else 3))
            handles, labels = axis.get_legend_handles_labels()
            for proxy, label in getattr(axis, '_catalogue_legend', []):
                handles.append(proxy)
                labels.append(label)
            if self.mode == 'GOST' and len(axes) == 3:
                if handles:
                    anchor = 1.12 if index == 0 else 1.28
                    anchor += max(0, (len(handles) + 1) // 2 - 2) * .06
                    axis.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, anchor),
                                ncol=2, fontsize=options['legend_fs'], frameon=False,
                                labelspacing=.25, columnspacing=1.5, scatterpoints=3,
                                handler_map={tuple: HandlerTuple(ndivide=1)})
            else:
                legend_handles.extend(handles)
                legend_labels.extend(labels)
        set_spine_width(axes, options['fm_frame_lw'])
        for axis in axes:
            for spine in axis.spines.values():
                spine.set_color('gray')
        if legend_handles:
            legend = fig.legend(legend_handles, legend_labels, loc='lower center',
                                bbox_to_anchor=(.5, .94), ncol=len(legend_handles),
                                fontsize=options['legend_fs'], frameon=False,
                                labelspacing=.25, columnspacing=1.5, scatterpoints=3,
                                handler_map={tuple: HandlerTuple(ndivide=1)})
        if self.mode != 'GOST':
            fig.canvas.draw()
            legend_top = (legend.get_window_extent().transformed(fig.transFigure.inverted()).y1
                          if legend_handles else .94)
            title = 'Full model' if planet is None else f'Planet {planet + 1}'
            fig.suptitle(title, fontsize=options['suptitle_fontsize'], va='bottom',
                         y=legend_top + .08 / fig.get_figheight())
        fig.savefig(output / (filename + '.' + options['format']), dpi=options['dpi'], bbox_inches='tight')
        plt.close(fig)
        return fig



def _iad_data(source, report, orbital, options, name):
    from ..canvas import _iad_plot_data
    identifiers = source['data'].get('IORB')

    def prepare(binning):
        return _iad_plot_data(source, report, orbital, binning=binning)

    data = prepare(_binning(options, name, identifiers))
    data['name'] = name
    data['binned'] = prepare(_binning(options, name, identifiers, residual=True))
    data['unbinned'] = {'times': source['data']['BJD'].to_numpy(dtype=float),
                        'residuals': report['residuals'], 'sigma': np.sqrt(report['variance'])}
    data['segments'] = data['sky_total_segments']
    return data


def _joint_data(term, report, state, orbits, without, joint, common_point, options, name):
    def prepare(binning):
        return joint_epoch_data(term, report, state, orbits, without,
                                joint.phase_epoch, common_point, binning)

    data = prepare(_binning(options, name, term.geometry.transit_id))
    data['name'] = name
    data['binned'] = prepare(_binning(options, name, term.geometry.transit_id, residual=True))
    covariance = report['covariance']
    data['unbinned'] = {'times': term.geometry.times, 'residuals': report['residuals'],
                        'sigma': np.sqrt(covariance if covariance.ndim == 1 else np.diag(covariance))}
    return data


def _joint_catalogue(term, report, state, without, joint, common_point):
    hip, geometry = term.data, term.geometry
    background = hip.reference + hip.operator @ predict_al(
        geometry, state, without, joint.phase_epoch, orbit_elapsed=term.orbit_elapsed)
    background += term.calibration_mean
    # Native catalogue coefficients may contain a separate reference/fixed AL path.
    shift = hip.operator @ geometry.reference_al - hip.reference - term.calibration_mean
    if geometry.fixed_signal is not None:
        shift -= hip.operator @ geometry.fixed_signal
    return _catalogue_geometry(hip.observed + shift, background + shift,
                               report['covariance'], geometry.tangent_point, common_point)


def _legacy_hipparcos_catalogue(model, runtime, source, report, orbital, state):
    prepared = model.data_AM.get('hipparcos_preparation')
    if (prepared is None or prepared.provenance.get('solution_type') != 5
            or not prepared.provenance.get('recalibrated') or source['reference'] is None
            or source['observation_kind'] != 'residual'):
        return None
    # A diagnostic compression of the same BMB23 IAD, not an independent likelihood.
    hip = load_hipparcos_catalogue(source='BMB23 Hipparcos IAD refit',
                                   reduction='Hip2_recalibrated', recalibrated_iad=prepared)
    operator = hip.operator
    original = np.r_[0., 0., source['reference'][2:5]]
    observed = original + operator @ source['data']['RES'].to_numpy(dtype=float)
    background = original + operator @ runtime['predict_iad'](source, np.zeros_like(orbital), state)
    covariance = (operator * report['variance'][None, :]) @ operator.T
    common_point = tuple(runtime['AM_PROJECTION_REFERENCE'][key] for key in ('ra', 'dec'))
    return _catalogue_geometry(observed, background, covariance, prepared.tangent_point, common_point)



def plot_joint(model, input_theta, options=None, filename='astrometry_model', gaia_only=False):
    from ..canvas import _iad_plot_parameters, _iad_plot_runtime
    options = options or {}
    runtime = _iad_plot_runtime(model, options.get('saveloc'))
    _, theta = _iad_plot_parameters(model, input_theta, runtime)
    return draw_joint(runtime['joint_astrometry'], theta, options, filename, gaia_only)


@_monospace
def draw_joint(joint, theta, options, filename, gaia_only=False):
    """Render an expanded fitted state, also usable from portable results."""
    options = {**default_plot_options(), **options}
    reports = joint.components(theta, diagnostics=True)
    # Select a display subset, retaining the parameters of the full joint fit.
    terms = ({'Gaia DR4': joint.terms['Gaia DR4']} if gaia_only else joint.terms)
    reports = {name: reports[name] for name in terms}
    if any(not np.isfinite(report['loglike']) for report in reports.values()):
        raise ValueError('Cannot plot an invalid joint astrometric prediction')
    state = joint.state(theta)
    orbits = joint.orbits(theta)
    mode = ('GDR4_HIAD' if 'Hipparcos IAD' in reports else
            'GDR4_HCAT' if 'Hipparcos catalogue' in reports else 'GDR4_ONLY')
    times = np.concatenate([term.geometry.times for term in terms.values()])
    span = max(np.ptp(times), max((orbit[0] for orbit in orbits), default=1.0))
    grid = np.linspace(times.min(), times.min() + span, max(2, int(options.get('orbit_points', 5000))))
    elapsed = elapsed_in_scale(grid, joint.phase_epoch, joint.orbit_time_scale)
    common_point = tuple(state[:2])
    full_curve = np.array(local_plane_coordinates(
        grid, common_point, state, orbits, joint.phase_epoch, orbit_elapsed=elapsed)[:2])

    def draw(planet):
        without = [] if planet is None else [orbit for i, orbit in enumerate(orbits) if i != planet]
        background = np.array(local_plane_coordinates(
            grid, common_point, state, without, joint.phase_epoch, orbit_elapsed=elapsed)[:2])
        curve = full_curve - background
        datasets = {name: _joint_data(term, reports[name], state, orbits, without, joint,
                                      common_point, options, name)
                    for name, term in terms.items() if not isinstance(term.data, CatalogueAstrometry)}
        picture = _Figure(options, 3 if mode == 'GDR4_HIAD' else 2, mode)
        fig, axes = picture.fig, picture.axes
        picture.sky(curve, datasets)
        if options['nodes']:
            for index in range(len(orbits)) if planet is None else [planet]:
                picture.guides(_joint_landmarks(joint, state, orbits, index, common_point, grid[0]))
        picture.residuals(axes[1], datasets['Gaia DR4'], '(b) Gaia DR4', joint.orbit_time_scale)
        if mode == 'GDR4_HIAD':
            picture.residuals(axes[2], datasets['Hipparcos IAD'], '(c) Hipparcos', joint.orbit_time_scale)
        elif mode == 'GDR4_HCAT':
            point, polygon = _joint_catalogue(joint.terms['Hipparcos catalogue'],
                reports['Hipparcos catalogue'], state, without, joint, common_point)
            picture.catalogue(axes[0], point, polygon, 'tab:red', 'Hipp catalogue')
            fig.catalogue_data = {'point': point, 'polygon': polygon}
        fig.astrometry_data = datasets
        fig.orbit_curve_times_tcb, fig.orbit_curve = grid, curve
        fig.planet_index = planet
        return picture.finish(filename, planet)

    views = [None] + (list(range(len(orbits))) if options['per_planet'] else [])
    figures = [draw(planet) for planet in views]
    figures[0].planet_figures = figures[1:]
    return figures[0]



@_monospace
def plot_legacy(model, input_theta, options=None):
    """Legacy Hip2 + DR2/DR3 layout using the fitted likelihood diagnostics."""
    from ..canvas import _iad_plot_parameters, _iad_plot_runtime
    options = {**default_plot_options(), **(options or {})}
    runtime = _iad_plot_runtime(model, options.get('saveloc'))
    free, theta = _iad_plot_parameters(model, input_theta, runtime)
    reports = runtime['loglike_AM_components'](free, return_diagnostics=True)
    if 'HIPP2' not in reports or not {'GDR2', 'GDR3'}.issubset(reports):
        raise ValueError('Legacy astrometric plot requires Hipparcos IAD, GDR2 and GDR3')
    if any(not np.isfinite(report['loglike']) for report in reports.values()):
        raise ValueError('Cannot plot an invalid legacy astrometric prediction')
    slices = runtime['AM_KEPLER_SLICES']
    parallax = runtime['AM_PLX_ref'] - theta[runtime['AM_OFFSET_SLICE']][2]
    times = runtime['time_iad_all']
    span = max(np.ptp(times), max((theta[s][0] for s in slices), default=1.0))
    grid = np.linspace(times.min(), times.min() + span,
                       max(2, int(options.get('orbit_points', 5000))))
    elapsed = elapsed_in_scale(grid, runtime['common_t'], runtime['AM_ORBIT_TIME_SCALE'])
    curve = np.zeros((6, len(grid)))
    for s in slices:
        curve += runtime['calc_astro_new_t'](theta[s], parallax, tt=elapsed)
    orbital = runtime['astrometry_iad_model'](theta)
    source = runtime['IAD_SOURCES']['HIPP2']
    data = _iad_data(source, reports['HIPP2'], orbital[:2, source['slice']], options, 'Hipparcos')
    picture = _Figure(options, 3, 'GOST')
    fig, axes = picture.fig, picture.axes
    picture.sky(curve[:2], {'Hipparcos': data})
    gost = orbital[:2, runtime['SOURCE_SLICES']['GOST']]
    gost_times = runtime['time_iad_all'][runtime['SOURCE_SLICES']['GOST']]
    gost_cmap = plc.LinearSegmentedColormap.from_list(
        'gost_epochs', ['tab:green', 'tab:blue'], N=len(gost_times))
    gost_norm = plc.Normalize(gost_times.min(), gost_times.max())
    gost_colors = gost_cmap(gost_norm(gost_times))
    for axis in axes[:2]:
        axis.scatter(gost[0], gost[1], s=30, facecolors='none',
                     edgecolors=gost_colors, linewidths=1.5,
                     label='GOST model' if axis is axes[0] else None, zorder=2)
    if options.get('nodes', True):
        for index, s in enumerate(slices):
            nodes = runtime['calc_astro_nodes'](theta[s], parallax)
            picture.guides(nodes[:2, 1:], axes[:2])
    state = runtime['fitted_reference_state'](theta[runtime['AM_OFFSET_SLICE']])
    bary = runtime['obs_lin_prop_PA'](state)
    hip_catalogue = _legacy_hipparcos_catalogue(model, runtime, source, reports['HIPP2'], orbital, state)
    if hip_catalogue is not None:
        picture.catalogue(axes[0], *hip_catalogue, 'tab:red', 'Hipp data')
    full_gost = runtime['_prepare_gost_inputs'](orbital, bary)
    base_gost = runtime['_prepare_gost_inputs'](np.zeros_like(orbital), bary)
    axes[1].plot(curve[0], curve[1], color='k', linewidth=options['line_width'], zorder=1)
    zoom_points = [gost.T, curve[:2].T]
    for index, (name, catalogue) in enumerate(runtime['CATALOG_SOURCES'].items()):
        prediction = catalogue['GSV'] @ (full_gost - base_gost)[catalogue['mask']]
        point = prediction + reports[name]['residuals']
        color = {'GDR2': 'tab:green', 'GDR3': 'tab:blue'}[name]
        covariance = catalogue['covariance'] * theta[runtime['AM_SCALAR_INDICES']['CATALOGUES']]**2
        point_xy, polygon = _catalogue_geometry(point, np.zeros(5), covariance)
        zoom_points.extend((polygon, prediction[None, :2]))
        for axis in axes[:2]:
            picture.catalogue(axis, point_xy, polygon, color,
                              name + ' data' if axis is axes[1] else None)
            axis.plot(*prediction[:2], marker='o', color=color, ls='none',
                      ms=options['marker_size'], mec='k', mew=1,
                      label=name + ' model' if axis is axes[1] else None, zorder=3)
    axes[1].set(xlabel=r'$\Delta\alpha_*$ [mas]', ylabel=r'$\Delta\delta$ [mas]',
                title='(b) Gaia')
    points = np.concatenate(zoom_points)
    step = options['ceil_step']
    lower = np.floor(points.min(axis=0) / step) * step
    upper = np.ceil(points.max(axis=0) / step) * step
    # Match the Gaia sky window to its GridSpec slot without shrinking its width.
    bounds = axes[1].get_position(original=True)
    ratio = bounds.width * fig.get_figwidth() / (bounds.height * fig.get_figheight())
    center = (lower + upper) / 2
    span = np.maximum(upper - lower, step)
    span[0] = max(span[0], span[1] * ratio)
    span[1] = span[0] / ratio
    lower, upper = center - span / 2, center + span / 2
    box = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]], lower])
    axes[0].plot(*box.T, color='gray', ls='--', alpha=.5, linewidth=1)
    axes[1].set_xlim(upper[0], lower[0])
    axes[1].set_ylim(lower[1], upper[1])
    axes[1].set_aspect('equal', adjustable='box')
    picture.residuals(axes[2], data, '(c) Hipparcos', runtime['AM_ORBIT_TIME_SCALE'],
               source.get('time_scale', 'tcb'))
    fig.astrometry_data = {'Hipparcos': data}
    fig.orbit_curve_times_tcb, fig.orbit_curve = grid, curve
    return picture.finish('astrometry_model')


@_monospace
def plot_iad(model_, input_theta, options, source_name, display_name, filename):
    """Plot model-conditioned AL projections and the fitted residuals.

    An IAD scan measures one coordinate. The sky display keeps the fitted
    cross-scan coordinate and displaces the orbit along the measured direction.
    Proper motion, parallax and reduction offsets are removed using the same
    full prediction as the likelihood, including absolute-position GDR4 inputs.
    """
    from ..canvas import _iad_plot_parameters, _iad_plot_runtime

    data_am = getattr(model_, 'data_AM', None)
    if (not data_am or source_name not in data_am.get('iad_sources', {})
            or data_am['iad_sources'][source_name]['data'].empty):
        raise ValueError('No ' + source_name + ' IAD observations are loaded')
    options = {**default_plot_options(), **(options or {})}
    runtime = _iad_plot_runtime(model_, options.get('saveloc'))
    theta, expanded = _iad_plot_parameters(model_, input_theta, runtime)
    source = runtime['IAD_SOURCES'][source_name]
    report = runtime['loglike_AM_components'](theta, return_diagnostics=True)[source_name]
    if 'variance' not in report or not np.isfinite(report['loglike']):
        raise ValueError('Cannot plot an invalid ' + source_name + ' astrometric prediction')
    orbital = np.asarray(runtime['astrometry_iad_model'](expanded)[:2, source['slice']], dtype=float)
    planet_slices = runtime['AM_KEPLER_SLICES']
    if options.get('_planet_index') is not None:
        planet_slices = [planet_slices[options['_planet_index']]]
        parallax = runtime['AM_PLX_ref'] - expanded[runtime['AM_OFFSET_SLICE']][2]
        orbital = np.asarray(runtime['calc_astro_new'](expanded[planet_slices[0]], parallax)
                             [:2, source['slice']], dtype=float)
    name = 'Hipparcos' if source_name == 'HIPP2' else 'Gaia DR4'
    plot_data = _iad_data(source, report, orbital, options, name)

    # Use one common JD grid for all orbits; separate phase grids cannot be
    # summed into a physical multi-planet trajectory.
    if planet_slices:
        periods = np.asarray([expanded[parameter_slice][0] for parameter_slice in planet_slices])
        if not np.isfinite(periods).all() or np.any(periods <= 0):
            raise ValueError('Astrometric plot orbital periods must be positive')
        source_times = source['data']['BJD'].to_numpy(dtype=float)
        span = max(periods.max(), np.ptp(source_times))
        points = int(options.get('orbit_points', min(20000, max(1500, 32 * span / periods.min()))))
        curve_times = elapsed_in_scale(
            np.linspace(source_times.min(), source_times.min() + span, max(points, 2)),
            runtime['common_t'], runtime['AM_ORBIT_TIME_SCALE'], source.get('time_scale', 'tcb'))
        curve = np.zeros((6, len(curve_times)))
        parallax = runtime['AM_PLX_ref'] - expanded[runtime['AM_OFFSET_SLICE']][2]
        for parameter_slice in planet_slices:
            curve += runtime['calc_astro_new_t'](expanded[parameter_slice], parallax, tt=curve_times)
    else:
        curve = np.zeros((6, 1))

    mode = 'GOST' if source_name == 'HIPP2' else 'GDR4_ONLY'
    picture = _Figure(options, 2, mode)
    fig, (sky, residual_axis) = picture.fig, picture.axes
    picture.sky(curve[:2], {name: plot_data})
    sky.set_title('(a) ' + display_name)
    if options['nodes']:
        for parameter_slice in planet_slices:
            nodes = runtime['calc_astro_nodes'](expanded[parameter_slice], parallax)
            picture.guides(nodes[:2, 1:])
    picture.residuals(residual_axis, plot_data, '(b) ' + display_name,
                    runtime['AM_ORBIT_TIME_SCALE'], source.get('time_scale', 'tcb'))
    fig.astrometry_data = {display_name: plot_data}
    return picture.finish(filename, options.get('_planet_index'))
