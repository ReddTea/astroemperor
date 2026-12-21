"""Plots built from numerical results rather than transient sampling scripts."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .plotting_utils import temperature_colors


def _rv(result, name, planet=None):
    rv = result.rv
    times, flags = rv['BJD'], rv['Flag']
    labels = result.metadata.get('instruments') or []
    errors = np.sqrt(rv['variance']) if 'variance' in rv else rv['eRV']
    x, xlabel = times, 'Elapsed time [d]'
    if result.metadata.get('epoch') is not None:
        xlabel = f"BJD − {result.metadata['epoch']:.5f} [d]"
    orbits = np.asarray(result.metadata.get('orbits', []))
    if planet is not None:
        if (name != 'keplerian_model' or not isinstance(planet, int)
                or not 1 <= planet <= len(orbits)):
            raise ValueError('Use keplerian_model and a saved planet number starting at 1')
        orbits = orbits[[planet - 1]]
        x, xlabel = (times / orbits[0, 0]) % 1, 'Orbital phase [cycles]'
    only_residuals = name == 'residuals'
    fig, axes = plt.subplots(1 if only_residuals else 2, 1, squeeze=False, sharex=True,
                             figsize=(10, 3.5 if only_residuals else 6),
                             height_ratios=[1] if only_residuals else [2, 1])
    top, bottom = axes[0, 0], axes[-1, 0]
    if not only_residuals:
        if name == 'keplerian_model' and len(orbits):
            from .support.vectorised.models import keplerian
            signal = keplerian(orbits, times, 0).sum(axis=0)
            y = rv['residuals'] + signal
            grid = np.linspace(0, 1, 1000) if planet else np.linspace(x.min(), x.max(), 10000)
            elapsed = grid * orbits[0, 0] if planet else grid
            top.plot(grid, keplerian(orbits, elapsed, 0).sum(axis=0), c='0.25', lw=1,
                     label='Keplerian fit')
            top.set_ylabel('Corrected RV [m/s]')
        else:
            y = rv['RV']
            top.scatter(x, rv['model'], c='black', marker='x', s=22, label='Fit at epochs')
            top.set_ylabel('RV [m/s]')
    for i, flag in enumerate(np.unique(flags)):
        mask = flags == flag
        label = labels[int(flag)-1] if 0 < flag <= len(labels) else f'Instrument {int(flag)}'
        style = dict(fmt='.', ms=5, elinewidth=.8, alpha=.8, label=label, color=f'C{i % 10}')
        if not only_residuals:
            top.errorbar(x[mask], y[mask], errors[mask], **style)
        bottom.errorbar(x[mask], rv['residuals'][mask], errors[mask], **style)
    bottom.axhline(0, color='0.3', lw=.8)
    bottom.set(xlabel=xlabel, ylabel='Residual [m/s]')
    top.legend(frameon=False, ncol=3)
    return fig


def _astrometric_residuals(result):
    datasets = [(name, report) for name, report in result.am_diagnostics.items()
                if 'residuals' in report and 'variance' in report]
    fig, axes = plt.subplots(len(datasets), 1, squeeze=False, figsize=(10, 3 * len(datasets)))
    for ax, (name, report) in zip(axes[:, 0], datasets):
        residuals = np.asarray(report['residuals']) / np.sqrt(report['variance'])
        ax.axhline(0, color='0.3', lw=.8)
        ax.plot(residuals, '.')
        ax.set(title=name, xlabel='Measurement index', ylabel='Residual / σ')
    return fig


def _periodogram(result, config=None):
    from .cloak.activity import periodogram
    rv = result.rv
    fig, ax = plt.subplots(figsize=(10, 4))
    for key in ('RV', 'residuals'):
        if key not in rv:
            continue
        errors = np.sqrt(rv['variance']) if 'variance' in rv else rv['eRV']
        gls = periodogram(rv['BJD'], rv[key], errors, rv['Flag'], config=config)
        if gls['skipped_reason']:
            if key == 'residuals' and not ax.lines:
                plt.close(fig)
                raise ValueError(gls['skipped_reason'])
            continue
        ax.semilogx(gls['periods'], gls['powers'], lw=1, label=key)
    ax.set(xlabel='Period [d]', ylabel='GLS power')
    ax.legend(frameon=False)
    return fig


def _posterior(result, name, parameters=None, max_points=100000, **options):
    names = result.free_names
    selected = list(names[:6]) if parameters is None else list(parameters)
    if not selected or not set(selected).issubset(names):
        raise ValueError(f'Select from the sampled parameters: {names}')
    indices = [names.index(p) for p in selected]
    trace = name == 'trace'
    data = result.get_chain(flat=not trace, max_walkers=32 if trace else None,
                            max_points=None if trace else max_points)[..., indices]
    if not trace and max_points is not None and len(data) > max_points:
        # Avoid locking the subsample to the same walkers on each step.
        data = data[np.random.default_rng(0).choice(len(data), max_points, replace=False)]
    if name == 'corner':
        import corner
        return corner.corner(data, labels=selected, **options)
    fig, axes = plt.subplots(len(selected), 1, figsize=(9, 2.2 * len(selected)),
                             squeeze=False, sharex=trace)
    steps = result.get_steps() if trace else None
    for i, label in enumerate(selected):
        ax = axes[i, 0]
        if trace:
            ax.plot(steps, data[:, :, i], **{'lw': .5, 'alpha': .5, **options})
            ax.set_ylabel(label)
        else:
            ax.hist(data[:, i], **{'bins': 40, **options})
            ax.set_xlabel(label)
    if trace:
        axes[-1, 0].set_xlabel('Sampler step (up to 32 walkers)')
    return fig


def _ladder(result, name, window=100):
    history = result.history
    betas = history['betas']
    colors = temperature_colors(len(betas))
    metrics = [key for key in ('tsw', 'smd') if name == 'rates' and key in history]
    fig, axes = plt.subplots(1 + len(metrics), 1, figsize=(10, 3 + 2 * len(metrics)),
                             squeeze=False, sharex=True)
    x = np.arange(1, betas.shape[1] + 1)
    if name == 'median_log_like':
        from .evidence_diagnostics import temperature_series
        medians = temperature_series(result, evidence=False)['median_log_like']
        for i, values in enumerate(medians):
            axes[0, 0].plot(x, values, color=colors[i], label=f'T{i+1}', lw=1)
        axes[0, 0].set_ylabel('Median ln L')
        axes[0, 0].legend(frameon=False, ncol=min(6, len(betas)))
    else:
        for i, beta in enumerate(betas):
            if np.any(beta > 0):
                axes[0, 0].semilogy(x, 1 / np.where(beta > 0, beta, np.nan), color=colors[i])
        axes[0, 0].set_ylabel('Temperature')
    for ax, key in zip(axes[1:, 0], metrics):
        series = history[key]
        size = max(1, min(int(window), len(series)))
        kernel = np.ones(size) / size
        steps = np.linspace(len(x)/len(series), len(x), len(series))
        for i, values in enumerate(series.T):
            ax.plot(steps[size-1:], np.convolve(values, kernel, mode='valid'), color=colors[i])
        ax.set_ylabel('Swap fraction' if key == 'tsw' else 'SMD')
    axes[-1, 0].set_xlabel('Step')
    return fig


def plot(result, name, *, output_dir=None, format='png', dpi=150, **options):
    if format not in ('png', 'pdf', 'svg'):
        raise ValueError('Choose png, pdf or svg')
    output = Path(output_dir) if output_dir is not None else result.saveplace / 'plots' / 'restored'
    output.mkdir(parents=True, exist_ok=True)
    if name in ('astrometry', 'gdr4'):
        from .astrometry.astrometry_plotting import draw_joint
        joint, theta = result.joint_model()
        return draw_joint(joint, theta, dict(options, output_dir=output, format=format, dpi=dpi),
                          name, gaia_only=name == 'gdr4')
    stem = name
    if name in ('rv', 'keplerian_model', 'residuals'):
        fig = _rv(result, name, **options)
        if options.get('planet') is not None:
            stem += f"_planet_{options['planet']}"
    elif name == 'astrometry_residuals':
        fig = _astrometric_residuals(result, **options)
    elif name == 'periodogram':
        fig = _periodogram(result, **options)
    elif name in ('betas', 'rates', 'median_log_like'):
        fig = _ladder(result, name, **options)
    else:
        fig = _posterior(result, name, **options)
    try:
        if name != 'corner':
            fig.suptitle(f"{result.metadata['target']} · {result.k}K")
            fig.tight_layout()
        fig.savefig(output / f'{stem}.{format}', dpi=dpi, bbox_inches='tight')
    finally:
        plt.close(fig)
    return fig
