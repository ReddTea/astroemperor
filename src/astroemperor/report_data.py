"""Numerical products for the offline target report. No browser-side fitting."""
import base64
import hashlib
import re

import numpy as np

from .cloak.activity import periodogram, spectral_window
from .math_utils import median_and_intervals
from .param_repo import ParameterLayout, physical_orbit_parameters
from .support.vectorised.models import keplerian


def _series(values):
    """Centre before float32 conversion so narrow period posteriors retain precision."""
    values = np.asarray(values, dtype=float)
    offset = float(np.median(values))
    return [offset, base64.b64encode((values - offset).astype('<f4').tobytes()).decode('ascii')]


def _posterior(result, count, seed):
    if not result.has_chain or not count:
        return {}, []
    draws = result._posterior_draws(count, np.random.default_rng(seed), cap=True)
    columns, planets = _physical_columns(result, draws, seed)
    return dict(count=len(draws), names=list(result.free_names),
                columns={k: _series(v) for k, v in columns.items() if np.ptp(v) > 0}), planets


def _physical_columns(result, draws, seed):
    columns = {name: values for name, values in zip(result.free_names, draws.T)}
    planets = []
    blocks = result.metadata.get('blocks', [])
    if not blocks:
        # Legacy chains lack the full layout. Only undo explicitly named transforms.
        for i in range(1, result.k + 1):
            if f'lPeriod {i}' in columns:
                columns[f'Period {i}'] = np.exp(columns[f'lPeriod {i}'])
            for prefix, first, second in (('Ecc', 'Eccentricity', 'Longitude'),
                                          ('Amp', 'Amplitude', 'Phase')):
                a, b = columns.get(f'{prefix}_sin {i}'), columns.get(f'{prefix}_cos {i}')
                if a is not None and b is not None:
                    columns[f'{first} {i}'] = a*a + b*b
                    columns[f'{second} {i}'] = np.arctan2(a, b) % (2*np.pi)
    if blocks:
        fixed = [p['fixed'] for p in result.parameters if not p['derived']]
        transforms = []
        start = 0
        for block in blocks:
            stop = start + len(block['parameters'])
            if block['type_'] == 'Keplerian':
                transforms.append((slice(start, stop), block['parameterisation']))
            start = stop
        physical = physical_orbit_parameters(ParameterLayout(fixed).expand(draws), transforms)
        settings = result.metadata['settings']
        mass = settings.get('starmass')
        error = settings.get('starmass_err')
        if mass and error:
            variance = np.log1p((error / mass)**2)
            mass = np.random.default_rng([seed, 1]).lognormal(
                np.log(mass) - variance/2, np.sqrt(variance), len(draws))
        for i, (section, _) in enumerate(transforms, 1):
            orbit = physical[:, section]
            planets.append(orbit[:192])
            if settings.get('starmass'):
                if result.has_joint:
                    from .astrometry.joint_astrometry import companion_mass_and_axis
                    axis, companion = companion_mass_and_axis(
                        orbit[:, 0], orbit[:, 1], orbit[:, 3], orbit[:, 5], mass)
                else:
                    from .math_utils import cps
                    axis, companion = cps(orbit[:, 0], orbit[:, 1], orbit[:, 3], mass)
                    if orbit.shape[1] == 7:
                        companion /= np.sin(orbit[:, 5])
                columns[f'Semi-Major Axis {i}'] = axis
                label = 'Mass' if orbit.shape[1] == 7 else 'Minimum Mass'
                columns[f'{label} {i}'] = companion
            for label, column in zip(('Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude'),
                                     orbit.T):
                columns.setdefault(f'{label} {i}', column)
    return columns, planets


def _parameter_summaries(result):
    """Use original summaries, reconstructing missing intervals for older results."""
    params = [dict(p) for p in result.parameters]
    # Legacy RV-only dynesty stores raw weighted samples in its summary and
    # the final likelihood sample as "max", not a joint posterior maximum.
    unweighted_needed = result.metadata.get('engine') == 'dynesty' and not result.has_joint
    pending = []
    for p in params:
        # New snapshots store a fixed value (possibly zero); legacy ones a flag.
        if p.get('fixed') is not None and p['fixed'] is not False:
            continue
        if unweighted_needed:
            for key in ('value_max', 'value_mean', 'value_median', 'sigma', 'q16_q84', 'hdi68'):
                p.pop(key, None)
        if p.get('q16_q84') is None or p.get('hdi68') is None:
            pending.append(p)
    if not pending or not result.has_chain:
        return params, 0

    # Independent of the plot subsample. Use complete retained ensembles for
    # compact snapshots and bounded reads for older multi-GB backends.
    if result.metadata['settings'].get('cherry', {}).get('cherry'):
        draws = result._posterior_draws(131072, np.random.default_rng(0), cap=True)
    else:
        draws = result.get_chain(max_points=131072)
    columns, _ = _physical_columns(result, draws, 0)
    for p in pending:
        values = columns.get(p['name'])
        if values is None or not len(values) or not np.isfinite(values).all():
            continue
        median, _, quantiles, hdi = median_and_intervals(values[:, None], (), report_bounds=True)
        p.update(q16_q84=quantiles[:, 0], hdi68=hdi[:, 0])
        for key, value in [('value_mean', np.mean(values)), ('sigma', np.std(values)),
                           ('value_median', median[0])]:
            if p.get(key) is None:
                p[key] = value
    return params, len(draws)


def _spectrum(label, source, group, t, y=None, err=None, flags=None):
    data = spectral_window(t) if y is None else periodogram(t, y, err, flags)
    if not data['powers']:
        return None
    f = np.asarray(data['frequencies'])
    power = np.asarray(data['powers'])
    # GLS uses a uniform frequency grid; preserve the exact extra window anchors.
    return dict(label=label, source=source, group=group, n=data['observation_count'],
                frequencies=_series(f) if y is None else None, bounds=[f[0], f[-1]],
                power=_series(power), peak=1 / f[np.argmax(power)],
                capped=data.get('grid_capped', False))


def _rv(result, posterior, spectra):
    rv = result.rv
    if not rv:
        return None
    t, r, err, flags = (rv[key] for key in ('BJD', 'residuals', 'eRV', 'Flag'))
    labels = result.metadata.get('instruments') or []
    ids = np.unique(flags).astype(int)
    instruments = {str(i): labels[i-1] if 0 < i <= len(labels) else f'Instrument {i}' for i in ids}
    groups = [('All', np.ones(len(t), bool))]
    if len(ids) > 1:
        groups.extend((instruments[str(i)], flags == i) for i in ids)
    # Share the window and input periodograms across identical datasets.
    digest = hashlib.sha256()
    for a in (t, err, flags, rv.get('RV', [])):
        digest.update(np.asarray(a, dtype='<f8').tobytes())
    signature = digest.hexdigest()
    if signature not in spectra:
        common = []
        for group, mask in groups:
            common.append(_spectrum('Window', 'window', group, t[mask]))
            if 'RV' in rv:
                common.append(_spectrum('Input RV', 'input', group, t[mask],
                                        rv['RV'][mask], err[mask], flags[mask]))
        spectra[signature] = [s for s in common if s]
    curves = [_spectrum(f'{result.k}K residual', 'residual', group, t[mask],
                        r[mask], err[mask], flags[mask]) for group, mask in groups]
    for indicator in result.activity:
        group = instruments.get(str(indicator['instrument']), 'All')
        curves.append(_spectrum(indicator['name'], 'activity', group, indicator['time'],
                                indicator['values'], indicator['errors']))
    components = []
    bounds = [t.min(), t.max()]
    continuum = np.linspace(*bounds, 5000)
    for i, orbit in enumerate(result.metadata.get('orbits', [])):
        phase = np.linspace(0., 1., 401)
        grid = phase * orbit[0]
        params = np.asarray(orbit, dtype=float)[None, :]
        component = dict(period=orbit[0], fitted=keplerian(params, t, 0)[0],
                         continuum=_series(keplerian(params, continuum, 0)[0]),
                         line=keplerian(params, grid, 0)[0])
        if i < len(posterior):
            values = keplerian(posterior[i], grid, 0)
            component['band'] = np.quantile(values, [.16, .84], axis=0)
        components.append(component)
    return dict(t=t, r=r, err=err, flag=flags, observed=rv.get('RV'), fit=rv.get('model'),
                instruments=instruments, spectra=[s for s in curves if s], shared=signature,
                components=components, bounds=bounds,
                sigma=np.sqrt(rv['variance']) if 'variance' in rv else None)


def _astrometry(result, posterior):
    from matplotlib.colors import Normalize, to_hex
    from .astrometry.astrometry_plotting import (
        epoch_colormap, joint_epoch_data, _joint_catalogue, _joint_landmarks)
    from .astrometry.joint_astrometry import (
        CatalogueAstrometry, elapsed_in_scale, local_plane_coordinates, orbital_rv)

    joint, theta = result.joint_model()
    reports = joint.components(theta, diagnostics=True)
    state, orbits = joint.state(theta), joint.orbits(theta)
    point = tuple(state[:2])
    times = np.concatenate([term.geometry.times for term in joint.terms.values()])
    start = float(times.min())
    span = max(np.ptp(times), max((o[0] for o in orbits), default=1.))
    t = np.linspace(start, start + span, 5000)
    elapsed = elapsed_in_scale(t, joint.phase_epoch, joint.orbit_time_scale)

    def trajectory(active):
        return np.asarray(local_plane_coordinates(t, point, state, active,
                                                   orbit_elapsed=elapsed)[:2]).T

    full = trajectory(orbits)
    barycentre = trajectory([])
    planes = []
    missions = []
    for name, term in joint.terms.items():
        report = reports[name]
        if isinstance(term.data, CatalogueAstrometry):
            missions.append(dict(name=name, catalogue=True, r=report['residuals'],
                                 sigma=np.sqrt(report['variance'])))
            continue
        g = term.geometry
        east, north, plx = local_plane_coordinates(
            g.times, g.tangent_point, state, parallax_factor_radial=g.parallax_factor_radial)
        space = east*g.scan_ra + north*g.scan_dec
        parallax = plx*g.parallax_factor
        background = space + parallax + term.calibration_mean
        if g.reference_al is not None:
            background -= g.reference_al
        if g.fixed_signal is not None:
            background += g.fixed_signal
        missions.append(dict(name=name, t=g.times, r=report['residuals'],
                             sigma=np.sqrt(report['variance']), space=space,
                             parallax=parallax, orbital=report['prediction'] - background,
                             prediction=report['prediction'], observed=g.observed,
                             binned=bool(g.metadata.get('transit_binning'))))

    # Each plane removes all unselected planets, just like the static figure.
    for index in [None] + list(range(len(orbits))):
        which = range(len(orbits)) if index is None else [index]
        without = [] if index is None else [o for i, o in enumerate(orbits) if i != index]
        curve = full - (trajectory(without) if without else barycentre)
        rv = sum((orbital_rv(orbits[i], elapsed) for i in which), np.zeros_like(t))
        landmarks = [_joint_landmarks(joint, state, orbits, i, point, start).T for i in which]
        realizations = []
        if posterior and orbits:
            # Sampled orbit variation at the fitted astrometric reference state.
            for row in range(min(12, len(posterior[0]))):
                sample = [posterior[i][row] for i in which]
                realizations.append((trajectory(sample) - barycentre)[::10])
        observations = []
        for name, term in joint.terms.items():
            report = reports[name]
            if isinstance(term.data, CatalogueAstrometry):
                center, polygon = _joint_catalogue(term, report, state, without, joint, point)
                observations.append(dict(center=center, polygon=polygon))
                continue
            epochs = term.geometry.times
            cmap = epoch_colormap(name, len(epochs))
            norm = Normalize(epochs.min(), epochs.max())

            def project(binning):
                data = joint_epoch_data(term, report, state, orbits, without,
                                        joint.phase_epoch, point, binning)
                return dict(xy=data['observations'], t=data['times'], r=data['residuals'],
                            sigma=data['sigma'], counts=data['counts'], segments=data['segments'],
                            colors=[to_hex(c) for c in cmap(norm(data['times']))])
            obs = dict(native=project('ccd'))
            ids = term.geometry.transit_id
            if ids is not None and len(np.unique(ids)) < len(ids):
                obs['transit'] = project('transit')
            observations.append(obs)
        planes.append(dict(t=t, rv=rv, xy=curve, landmarks=landmarks, samples=realizations,
                           observations=observations))
    signature = hashlib.sha256()
    for term in joint.terms.values():
        for values in (term.data.observed, term.data.covariance, term.geometry.times,
                       term.geometry.scan_ra, term.geometry.scan_dec, term.geometry.parallax_factor):
            signature.update(np.asarray(values, dtype='<f8').tobytes())
    return dict(missions=missions, planes=planes, signature=signature.hexdigest())


def _legacy_setup(result):
    """Older plaintext logs are optional. Do not import generated modules."""
    logs = list(result.saveplace.glob('log*.dat'))
    if len(logs) != 1:
        return None
    text = logs[0].read_text(errors='replace')
    found = re.findall(r'Temps, Walkers, Sweeps, Steps\s*:\s*\[([0-9, ]+)\]', text)
    if found:
        values = [int(i) for i in found[-1].split(',') if i.strip()]
        if len(values) == 4:
            return values
    return None


def model_data(result, count, seed, spectra):
    meta = result.metadata
    settings = meta['settings']
    notes = []
    info = result.storage_info
    if info and info['saved_draws'] < info['target_draws']:
        notes.append(f"{result.k}K · Below the suggested posterior budget of {info['suggested_mb']} MB.")
    setup = settings.get('engine_config', {}).get('setup')
    if meta['storage'] == 'legacy':
        setup = _legacy_setup(result)
        if result.has_chain and not result.burnin:
            notes.append('Legacy chain: burn-in unknown. Draws include all stored steps.')
    betas = result.history.get('betas')
    last = None
    if betas is not None and betas.size:
        last = betas[:, -1]
        if not np.isfinite(last).all() or (last < 0).any() or (np.diff(last) >= 0).any():
            notes.append('Invalid final inverse-temperature ladder. Check the evidence.')
    if settings.get('cherry', {}).get('cherry'):
        notes.append('Posterior draws use a probability filter.')
    parameters, interval_draws = _parameter_summaries(result)
    posterior, planets = _posterior(result, count, seed)
    rv = _rv(result, planets, spectra)
    astro = _astrometry(result, planets) if result.has_joint else None
    if not astro and result.am_diagnostics:
        astro = dict(planes=[], missions=[
            dict(name=name, r=entry['residuals'], sigma=np.sqrt(entry['variance']))
            for name, entry in result.am_diagnostics.items()
            if 'residuals' in entry and 'variance' in entry])
    if not astro and settings.get('astrometry_mode'):
        notes.append('No portable sky geometry saved for this model.')
    stats = dict(result.statistics)
    if not rv and not astro:
        notes.append('No stored measurements. Only saved summaries are available.')
    if rv and 'RV' not in result.rv:
        notes.append('Residuals only: original RV table not retained.')
    return dict(k=result.k, target=meta['target'], mode=settings.get('astrometry_mode'),
                engine=meta.get('engine'), storage=meta['storage'], setup=setup,
                moves=settings.get('engine_config', {}).get('moves'),
                seed=settings.get('engine_config', {}).get('seed'), epoch=meta.get('epoch'),
                rotation=settings.get('rotation_period'), version=meta.get('version'),
                retention=info, thin=info['original_thin'] if info else result.thin,
                burnin=info['original_discard'] if info else result.burnin,
                mass=settings.get('starmass'), feh=settings.get('stellar_metallicity'),
                estimator=meta.get('evidence_estimator'), stats=stats, notes=notes, beta=last,
                parameters=parameters, interval_draws=interval_draws,
                rv=rv, astro=astro, posterior=posterior)
