"""Likelihood-conditioned mission and companion astrometry figures."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
import numpy as np
from astropy.time import Time

from ..plotting_utils import format_sky_axis, set_spine_width
from .joint_astrometry import (
    CatalogueAstrometry, MAS_PER_RAD, elapsed_in_scale, local_plane_coordinates,
    sky_basis,
)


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
    return {key: np.asarray(value) for key, value in result.items()}


def _sky(axis, curve, datasets, options):
    axis.plot(curve[0], curve[1], color='black', linewidth=options.get('line_width', 2),
               label='Fitted orbit')
    axis.plot(0, 0, '+', color='black', ms=10, label='Barycentre')
    for index, (name, data) in enumerate(datasets.items()):
        color = f'C{index}'
        points = data['observations']
        axis.add_collection(LineCollection(data['segments'].reshape(-1, 2, 2),
                                            colors=color, alpha=.4, linewidths=1))
        axis.scatter(points[:, 0], points[:, 1], s=options.get('scatter_size', 16),
                     color=color, label=name + ' AL projections')
    axis.set(xlabel=r'$\Delta\alpha_*$ [mas]', ylabel=r'$\Delta\delta$ [mas]',
             title='(a) Model-conditioned AL projections')
    format_sky_axis(axis, adjustable='datalim')
    axis.legend(fontsize=8, frameon=False)


def _residuals(axis, data, name, scale='tcb', native_scale='tcb'):
    years = getattr(Time(data['times'], format='jd', scale=native_scale), scale).jyear
    axis.errorbar(years, data['residuals'], yerr=data['sigma'], fmt='o', ms=3,
                  color='0.4', alpha=.7)
    axis.axhline(0, color='0.5', lw=1)
    axis.set(xlabel=f'Epoch [Julian year, {scale.upper()}]', ylabel='O - C [mas]',
             title=name + ' residuals')


def _save(fig, options, filename, planet):
    output = Path(options.get('saveloc', '.')) / 'plots' / 'models'
    output.mkdir(parents=True, exist_ok=True)
    if planet is not None:
        filename += f'_planet_{planet + 1}'
        fig.suptitle(f'Planet {planet + 1}; other planets removed')
    for axis in fig.axes:
        axis.xaxis.label.set_fontsize(options.get('label_fontsize', 12))
        axis.yaxis.label.set_fontsize(options.get('label_fontsize', 12))
        axis.title.set_fontsize(options.get('title_fontsize', 12))
        axis.tick_params(labelsize=options.get('tick_labelsize', 10), direction='in')
    set_spine_width(fig.axes, options.get('fm_frame_lw', 1.0))
    fig.savefig(output / (filename + '.' + options.get('format', 'png')),
                dpi=options.get('dpi', 150), bbox_inches='tight')
    plt.close(fig)
    return fig


def _panels(options, count):
    if count == 2:
        return plt.subplots(1, 2, figsize=options.get('figsize', (12, 5)), constrained_layout=True)
    fig = plt.figure(figsize=options.get('figsize', (12, 8)), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    return fig, [fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]),
                 fig.add_subplot(grid[1, 1])]


def plot_joint(model, input_theta, options=None, filename='astrometry_model'):
    from ..canvas import _iad_plot_parameters, _iad_plot_runtime
    options = dict(options or {})
    runtime = _iad_plot_runtime(model, options.get('saveloc'))
    _, theta = _iad_plot_parameters(model, input_theta, runtime)
    joint = runtime['joint_astrometry']
    reports = joint.components(theta, diagnostics=True)
    if any(not np.isfinite(report['loglike']) for report in reports.values()):
        raise ValueError('Cannot plot an invalid joint astrometric prediction')
    state = joint.state(theta)
    orbits = [theta[s] for s in joint.orbit_slices]
    times = np.concatenate([term.geometry.times for term in joint.terms.values()])
    span = max(np.ptp(times), max((o[0] for o in orbits), default=1.0))
    grid = np.linspace(times.min(), times.min() + span,
                       max(2, int(options.get('orbit_points', 5000))))
    elapsed = elapsed_in_scale(grid, joint.phase_epoch, joint.orbit_time_scale)
    common_point = tuple(state[:2])
    views = [None] + (list(range(len(orbits))) if options.get('per_planet', True) else [])
    figures = []
    for planet in views:
        without = [] if planet is None else [o for i, o in enumerate(orbits) if i != planet]
        full_curve = np.array(local_plane_coordinates(
            grid, common_point, state, orbits, joint.phase_epoch, orbit_elapsed=elapsed)[:2])
        background_curve = np.array(local_plane_coordinates(
            grid, common_point, state, without, joint.phase_epoch, orbit_elapsed=elapsed)[:2])
        curve = full_curve - background_curve
        datasets = {}
        for name, term in joint.terms.items():
            if isinstance(term.data, CatalogueAstrometry):
                continue
            binning = options.get('binning', 'ccd')
            if isinstance(binning, dict):
                binning = binning.get('gaia' if name == 'Gaia DR4' else 'hipparcos', 'ccd')
            datasets[name] = joint_epoch_data(term, reports[name], state, orbits, without,
                                              joint.phase_epoch, common_point, binning)
        panels = 3 if len(joint.terms) > 1 else 2
        fig, axes = _panels(options, panels)
        _sky(axes[0], curve, datasets, options)
        _residuals(axes[1], datasets['Gaia DR4'], '(b) Gaia DR4', joint.orbit_time_scale)
        if 'Hipparcos IAD' in datasets:
            _residuals(axes[2], datasets['Hipparcos IAD'], '(c) Hipparcos', joint.orbit_time_scale)
        elif 'Hipparcos catalogue' in reports:
            report = reports['Hipparcos catalogue']
            whitened = np.linalg.solve(np.linalg.cholesky(report['covariance']), report['residuals'])
            axes[2].errorbar(np.arange(5), whitened, yerr=np.ones(5), fmt='o')
            axes[2].axhline(0, color='0.5', lw=1)
            axes[2].set(xticks=np.arange(5), xticklabels=['RA*', 'Dec', 'PLX', 'PMRA*', 'PMDec'],
                        ylabel='Whitened O - C', title='(c) Hipparcos catalogue')
        fig.astrometry_data = datasets
        fig.orbit_curve_times_tcb, fig.orbit_curve = grid, curve
        fig.planet_index = planet
        figures.append(_save(fig, options, filename, planet))
    figures[0].planet_figures = figures[1:]
    return figures[0]


def plot_legacy(model, input_theta, options=None):
    """Legacy Hip2 + DR2/DR3 layout using the fitted likelihood diagnostics."""
    from ..canvas import _iad_plot_data, _iad_plot_parameters, _iad_plot_runtime
    options = dict(options or {})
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
    data = _iad_plot_data(source, reports['HIPP2'], orbital[:2, source['slice']],
                          options.get('binning', 'ccd'))
    data['segments'] = data['sky_total_segments']
    fig, axes = _panels(options, 3)
    _sky(axes[0], curve[:2], {'Hipparcos': data}, options)
    gost = orbital[:2, runtime['SOURCE_SLICES']['GOST']]
    axes[0].scatter(gost[0], gost[1], s=10, facecolors='none', edgecolors='C1',
                     alpha=.5, label='GOST model')
    axes[0].legend(fontsize=8, frameon=False)
    if options.get('nodes', True):
        for index, s in enumerate(slices):
            nodes = runtime['calc_astro_nodes'](theta[s], parallax)
            axes[0].plot(nodes[0, 2:], nodes[1, 2:], ':', alpha=.5,
                         label=f'Planet {index + 1} nodes')
        if slices:
            axes[0].legend(fontsize=8, frameon=False)
    state = runtime['fitted_reference_state'](theta[runtime['AM_OFFSET_SLICE']])
    bary = runtime['obs_lin_prop_PA'](state)
    full_gost = runtime['_prepare_gost_inputs'](orbital, bary)
    base_gost = runtime['_prepare_gost_inputs'](np.zeros_like(orbital), bary)
    scale = theta[runtime['AM_SCALAR_INDICES']['CATALOGUES']]
    axes[1].plot(curve[0], curve[1], color='0.5', alpha=.5)
    for index, (name, catalogue) in enumerate(runtime['CATALOG_SOURCES'].items()):
        prediction = catalogue['GSV'] @ (full_gost - base_gost)[catalogue['mask']]
        point = prediction + reports[name]['residuals']
        covariance = catalogue['covariance'][:2, :2] * scale**2
        eigenvalues, vectors = np.linalg.eigh(covariance)
        angle = np.rad2deg(np.arctan2(vectors[1, 1], vectors[0, 1]))
        axes[1].add_patch(Ellipse(point[:2], 2 * np.sqrt(eigenvalues[1]),
                                 2 * np.sqrt(eigenvalues[0]), angle=angle,
                                 facecolor=f'C{index}', alpha=.2))
        axes[1].scatter(*point[:2], color=f'C{index}', label=name)
        axes[1].plot(*prediction[:2], '+', color=f'C{index}')
        head_width = max(np.hypot(*point[3:5]) * .15, np.sqrt(np.trace(covariance)) * .02)
        axes[1].arrow(*point[:2], *point[3:5], color=f'C{index}',
                       length_includes_head=True, head_width=head_width)
    axes[1].set(xlabel=r'$\Delta\alpha_*$ [mas]', ylabel=r'$\Delta\delta$ [mas]',
                title='(b) Gaia catalogue orbital signal; arrows: 1 yr')
    format_sky_axis(axes[1], adjustable='datalim')
    axes[1].legend(fontsize=8, frameon=False)
    _residuals(axes[2], data, '(c) Hipparcos', runtime['AM_ORBIT_TIME_SCALE'],
               source.get('time_scale', 'tcb'))
    fig.astrometry_data = {'Hipparcos': data}
    fig.orbit_curve_times_tcb, fig.orbit_curve = grid, curve
    return _save(fig, options, 'astrometry_model', None)
