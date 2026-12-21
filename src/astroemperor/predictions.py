"""Posterior predictions from portable, postprocessed EMPEROR results."""
from dataclasses import dataclass
import warnings

import numpy as np
from astropy.time import Time

from .astrometry.joint_astrometry import (
    EpochAstrometry, elapsed_in_scale, local_plane_coordinates, physical_state_mask,
)
from .orbital_events import next_event, relative_axis, separation, transit
from .param_repo import ParameterLayout, physical_orbit_parameters
from .support.vectorised.joint_astrometry import predict_al
from .support.vectorised.models import RVModel


@dataclass
class Prediction:
    """Draws have axes (sample, date[, east/north]). Interval bounds are pointwise."""

    times: np.ndarray
    draws: np.ndarray
    observable: str
    unit: str
    time_scale: str
    target: str
    level: float
    instrument: str = None
    ingress: np.ndarray = None
    egress: np.ndarray = None

    def __post_init__(self):
        if self.observable == 'transit':
            valid = np.isfinite(self.draws[:, 0])
            self.transit_fraction = valid.mean()
            values = self.draws[valid]
        else:
            values = self.draws
        if not np.isfinite(values).all():
            raise ValueError('Non-finite prediction; check the sampled model and dates')
        if len(values):
            q = (1 - self.level) / 2
            self.lower, self.median, self.upper = np.quantile(values, [q, .5, 1 - q], axis=0)
        else:
            self.lower, self.median, self.upper = np.full((3, len(self.times)), np.nan)

    def summary(self):
        """Return a DataFrame; transit bounds are conditional on a transit occurring."""
        import pandas as pd
        columns = {'time': self.times}
        for label in ('lower', 'median', 'upper'):
            value = getattr(self, label)
            if value.ndim == 2:
                columns['east_' + label], columns['north_' + label] = value.T
            else:
                columns[label] = value
        if self.ingress is not None:
            columns['transit_fraction'] = self.transit_fraction
            for key in ('ingress', 'egress'):
                values = getattr(self, key)
                columns[key + '_median'] = (np.nanmedian(values, axis=0)
                                             if self.transit_fraction else np.nan)
        frame = pd.DataFrame(columns)
        frame.attrs.update(unit=self.unit, time_scale=self.time_scale,
                           observable=self.observable, level=self.level)
        return frame

    def plot(self, *, ax=None, output=None, dpi=150):
        """Plot a pointwise band, sky trajectories, or a next-event distribution."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        order = self.times.argsort()
        t = self.times[order]
        color = '#006e73'
        if self.observable == 'sky':
            for draw in self.draws[:50]:
                ax.plot(*draw[order].T, color=color, alpha=.08, lw=.8)
            ax.plot(*self.median[order].T, color=color, marker='.' if len(t) == 1 else None)
            ax.set(xlabel='East [mas]', ylabel='North [mas]', aspect='equal')
            if not ax.xaxis_inverted():
                ax.invert_xaxis()
        elif self.observable in ('transit', 'periastron'):
            if len(t) != 1:
                raise ValueError('Plot one event reference date at a time')
            values = self.draws[:, 0]
            if np.any(np.isfinite(values)):
                ax.hist(values[np.isfinite(values)] - t[0], bins='auto', color=color)
            else:
                ax.text(.5, .5, 'No transiting draws', transform=ax.transAxes, ha='center')
            ax.set(xlabel=f'Days after JD {t[0]:.6f} ({self.time_scale.upper()})', ylabel='Draws')
        else:
            if self.observable == 'gaia_al' or len(t) == 1:
                ax.vlines(t, self.lower[order], self.upper[order], color=color, alpha=.5)
                ax.scatter(t, self.median[order], color=color, s=14)
            else:
                ax.fill_between(t, self.lower[order], self.upper[order], color=color,
                                alpha=.2, label=f'{self.level:.0%} interval')
                ax.plot(t, self.median[order], color=color, label='Median')
                ax.legend(frameon=False)
            ax.set(xlabel=f'JD ({self.time_scale.upper()})', ylabel=self.unit)
        titles = {'rv': 'Radial velocity', 'sky': 'Stellar reflex motion',
                  'gaia_al': 'Gaia along-scan', 'separation': 'Angular separation',
                  'periastron': 'Next periastron', 'transit': 'Next mid-transit'}
        ax.set_title(f'{self.target} · {titles[self.observable]}')
        ax.grid(alpha=.15)
        if output is not None:
            ax.figure.savefig(output, dpi=dpi, bbox_inches='tight')
        return ax.figure

    def best_times(self, other, uncertainty=0.):
        """Rank candidate RV dates by mean separation / combined predictive scatter."""
        import pandas as pd
        if (self.observable != 'rv' or other.observable != 'rv'
                or self.target != other.target or self.instrument != other.instrument
                or self.time_scale != other.time_scale or not np.array_equal(self.times, other.times)):
            raise ValueError('Compare RV predictions for the same target, instrument and dates')
        error = _errors(uncertainty, self.times)
        difference = np.abs(self.draws.mean(axis=0) - other.draws.mean(axis=0))
        scatter = np.sqrt(self.draws.var(axis=0) + other.draws.var(axis=0) + 2 * error**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            score = np.where(difference == 0, 0., difference / scatter)
        return pd.DataFrame(dict(time=self.times, difference_ms=difference,
                                 scatter_ms=scatter, score=score)).sort_values(
            'score', ascending=False, kind='stable', ignore_index=True)


def _errors(uncertainty, times):
    error = np.broadcast_to(np.asarray(uncertainty, dtype=float), times.shape)
    if not np.isfinite(error).all() or np.any(error < 0):
        raise ValueError('uncertainty must be finite and nonnegative')
    return error


def _parameters(result, samples, rng):
    meta = result.metadata
    if 'blocks' not in meta:
        raise ValueError('Predictions need a versioned result with the fitted parameter layout')
    params = [p for p in meta['parameters'] if not p['derived']]
    layout = ParameterLayout([p['fixed'] for p in params])
    if tuple(params[i]['name'] for i in layout.free_indices) != result.free_names:
        raise ValueError('Saved parameter order does not match the posterior')
    theta = layout.expand(result._posterior_draws(samples, rng), allow_full=False)
    blocks, transforms = [], []
    start = 0
    for block in meta['blocks']:
        section = slice(start, start + len(block['parameters']))
        kind = block['type_']
        if kind == 'Keplerian':
            transforms.append((section, block['parameterisation']))
        if kind == 'Acceleration':
            # Older snapshots keep the clock in the acceleration parameter unit.
            unit = block.get('accel_unit')
            if not unit:
                units = params[start].get('unit', '')
                unit = next((u for u in ('day', 'year') if u in units), None)
            if unit not in ('day', 'year'):
                raise ValueError('Missing acceleration time unit')
        else:
            unit = None
        blocks.append((kind, section, 0 if kind == 'Keplerian' else unit))
        start = section.stop
    if start != theta.shape[1] or len(transforms) != result.k:
        raise ValueError('Inconsistent saved block layout')
    theta = physical_orbit_parameters(theta, transforms)
    return theta, blocks, [theta[:, section] for section, _ in transforms]


def _rv(result, theta, blocks, joint, elapsed, planet, instrument, noise, uncertainty, rng):
    if not result.rv:
        raise ValueError('No fitted RV data')
    names = result.metadata['instruments'] or []
    flag = 0
    if instrument is not None:
        if instrument not in names:
            raise ValueError(f'Choose an instrument from {names}')
        flag = names.index(instrument) + 1
    if planet is not None and (flag or noise):
        raise ValueError('A single-planet RV component has no instrument or measurement noise')
    if planet is not None:
        blocks = [[b for b in blocks if b[0] == 'Keplerian'][planet - 1]]
    kinds = {b[0] for b in blocks}
    omitted = kinds.intersection({'Celerite2', 'MOAV', 'StellarActivity', 'StellarActivityPRO'})
    if omitted:
        warnings.warn(f'RV forecast excludes correlated or activity terms: {sorted(omitted)}',
                      UserWarning, stacklevel=3)
        blocks = [b for b in blocks if b[0] not in omitted]
    if flag and any(kind == 'Offset' and s.start == s.stop for kind, s, _ in blocks):
        raise ValueError('Marginalised instrument offsets are unavailable; omit instrument')
    # The acceleration polynomial is anchored at the first fitted observation,
    # not at the start of a new prediction grid.
    grid = np.r_[result.rv['BJD'][0], elapsed]
    errors = np.r_[0., _errors(uncertainty, elapsed)]
    model = RVModel(grid, errors, np.full(len(grid), flag), blocks, [None] * theta.shape[1])
    if noise and not flag and 'Jitter' in kinds:
        raise ValueError('Select an instrument to include its RV jitter')
    values = np.empty((len(theta), len(elapsed)))
    chunk = max(1, 500_000 // len(grid))
    for start in range(0, len(theta), chunk):
        batch = theta[start:start + chunk]
        means, variances = model(batch)
        if joint is not None and planet is None:
            means += np.stack([joint.rv_barycentric(row, grid) for row in batch])
        if noise:
            means += rng.normal(size=means.shape) * np.sqrt(variances)
        values[start:start + chunk] = means[:, 1:]
    return values


def _dates(times, scale):
    if times is None:
        raise ValueError('Supply absolute Julian dates or astropy.time.Time')
    if isinstance(times, Time):
        times = getattr(times, scale).jd
    dates = np.atleast_1d(np.asarray(times, dtype=float))
    if dates.ndim != 1 or not len(dates) or not np.isfinite(dates).all():
        raise ValueError('Expected a nonempty, finite vector of dates')
    return dates


def _sky(joint, states, orbits, elapsed):
    # The displacement relative to no companions, in each primary's local frame.
    times = joint.rv_native_times(elapsed)
    sky = np.empty((len(states), len(times), 2))
    for i, state in enumerate(states):
        args = (times, tuple(state[:2]), state)
        base = local_plane_coordinates(*args)[:2]
        model = local_plane_coordinates(*args, [o[i] for o in orbits],
                                        orbit_elapsed=elapsed)[:2]
        sky[i] = (np.asarray(model) - base).T
    return sky


def _gaia(joint, states, theta, orbits, times, geometry, noise, uncertainty, rng):
    term = joint.terms['Gaia DR4']
    if geometry is None:
        data = term.geometry
        if times is not None and not np.array_equal(_dates(times, 'tcb'), data.times):
            raise ValueError('New Gaia epochs require scan_ra, scan_dec and parallax_factor in geometry')
        if np.any(np.asarray(uncertainty) != 0):
            raise ValueError('Saved Gaia epochs already carry their measurement covariance')
        jitter_kernel = np.diagonal(term.jitter_kernel) if term.jitter_kernel.ndim == 2 else term.jitter_kernel
    else:
        dates = _dates(times, 'tcb')
        fields = dict(geometry)
        if not {'scan_ra', 'scan_dec', 'parallax_factor'} <= fields.keys():
            raise ValueError('Supply scan_ra, scan_dec and parallax_factor arrays in geometry')
        fields.setdefault('tangent_point', term.geometry.tangent_point)
        # EpochAstrometry validates native scan directions and the time axis.
        data = EpochAstrometry(times=dates, observed=np.zeros_like(dates),
                               covariance=np.ones_like(dates), provenance={}, **fields)
        jitter_kernel = np.ones_like(dates)
    elapsed = elapsed_in_scale(data.times, joint.phase_epoch, joint.orbit_time_scale)
    values = np.empty((len(states), len(data.times)))
    chunk = max(1, 500_000 // len(data.times))
    for start in range(0, len(states), chunk):
        rows = slice(start, start + chunk)
        values[rows] = predict_al(data, states[rows], [o[rows] for o in orbits],
                                  joint.phase_epoch, orbit_elapsed=elapsed)
    calibration_mean, factor = data.calibration_terms()
    values += calibration_mean
    if noise:
        jitter, scale = theta[:, list(joint.noise_indices['Gaia DR4'])].T
        if geometry is not None:
            err = _errors(uncertainty, data.times)
        elif data.covariance.ndim == 1:
            err = np.sqrt(data.covariance)
        else:
            err = None
        measurement = rng.normal(size=values.shape)
        measurement = (measurement @ np.linalg.cholesky(data.covariance).T
                       if err is None else measurement * err)
        values += scale[:, None] * measurement
        values += jitter[:, None] * np.sqrt(jitter_kernel) * rng.normal(size=values.shape)
        if factor.shape[1]:
            values += rng.normal(size=(len(theta), factor.shape[1])) @ factor.T
    return data.times, values


def predict(result, times=None, observable='RV', samples=1000, *, seed=0, level=.68,
            planet=None, instrument=None, include_noise=False, uncertainty=0.,
            geometry=None, inclination=None, parallax=None, stellar_radius=None,
            planet_radius=0.):
    """Forward model independent cold samples. Times are absolute JD, angles radians.

    For events, each time is a lower bound on the next event centre. Numeric
    Gaia along-scan dates use TCB; all other dates use the fitted orbital clock.
    """
    kind = observable.lower()
    units = {'rv': 'm/s', 'sky': 'mas', 'gaia_al': 'mas', 'separation': 'mas',
             'periastron': 'JD', 'transit': 'JD'}
    if kind not in units:
        raise ValueError(f'Choose observable from {tuple(units)}')
    if not 0 < level < 1:
        raise ValueError('level must be between 0 and 1')
    if planet is not None and (isinstance(planet, bool) or not isinstance(planet, (int, np.integer))
                               or not 1 <= planet <= result.k):
        raise ValueError('planet must be a fitted planet number, starting at 1')
    if kind in ('separation', 'transit', 'periastron') and planet is None:
        if result.k != 1:
            raise ValueError('Specify a single fitted planet for this observable')
        planet = 1
    if inclination is not None and kind not in ('transit', 'separation'):
        raise ValueError('inclination is only for transit and separation')
    if parallax is not None and kind != 'separation':
        raise ValueError('parallax is only for separation')
    if kind != 'transit' and (stellar_radius is not None or planet_radius != 0.):
        raise ValueError('Radii are only for transit')
    if kind != 'rv' and instrument is not None:
        raise ValueError('instrument is only for RV')
    if geometry is not None and kind != 'gaia_al':
        raise ValueError('geometry is only for gaia_al')
    if kind == 'gaia_al' and planet is not None:
        raise ValueError('Gaia AL predicts the complete measurement; use sky for one planet')
    if include_noise and kind not in ('rv', 'gaia_al'):
        raise ValueError('Measurement noise is only available for RV and Gaia AL')
    if not include_noise and np.any(np.asarray(uncertainty) != 0):
        raise ValueError('Set include_noise=True to simulate measurement errors')
    if kind in ('sky', 'gaia_al') and not result.has_joint:
        raise ValueError('This prediction requires a saved joint astrometry fit')
    rng = np.random.default_rng(seed)
    theta, blocks, orbits = _parameters(result, samples, rng)
    needs_joint = kind in ('sky', 'gaia_al', 'separation') or (kind == 'rv' and planet is None)
    joint = result.joint_model()[0] if result.has_joint and needs_joint else None
    settings = result.metadata['settings']
    epoch = result.metadata['epoch']
    scale = settings.get('rv_time_scale', 'tdb')
    if joint is not None:
        epoch, scale = joint.phase_epoch, joint.orbit_time_scale
        states = np.stack([joint.state(row) for row in theta])
        if not physical_state_mask(states).all():
            raise ValueError('Invalid sampled astrometric state')
    if epoch is None:
        raise ValueError('Missing fitted reference epoch')
    ingress = egress = None
    if kind != 'gaia_al':
        dates = _dates(times, scale)
        elapsed = dates - epoch
    if kind == 'rv':
        values = _rv(result, theta, blocks, joint, elapsed, planet, instrument,
                     include_noise, uncertainty, rng)
    elif kind == 'sky':
        selected = orbits if planet is None else [orbits[planet - 1]]
        values = _sky(joint, states, selected, elapsed)
    elif kind == 'gaia_al':
        dates, values = _gaia(joint, states, theta, orbits, times, geometry,
                              include_noise, uncertainty, rng)
        scale = 'tcb'
    else:
        orbit = orbits[planet - 1]
        if kind == 'periastron':
            if np.any(orbit[:, 3] < 1e-6):
                warnings.warn('Periastron is undefined for circular orbits; the returned times '
                              'use the fitted phase convention.', UserWarning, stacklevel=2)
            values = next_event(orbit, epoch, dates, np.zeros(len(orbit)))
        else:
            if orbit.shape[1] == 7:
                if inclination is not None:
                    raise ValueError('Use the fitted inclinations; omit inclination')
                inc = orbit[:, 5]
            elif inclination is not None and 0 < inclination < np.pi:
                inc = np.full(len(theta), inclination)
            else:
                raise ValueError('Supply inclination in radians for this RV-only fit')
            axis = relative_axis(orbit, inc, settings, rng, samples == 'fit')
            if kind == 'separation':
                if joint is not None:
                    if parallax is not None:
                        raise ValueError('Use the fitted parallaxes; omit parallax')
                    plx = states[:, 2]
                elif parallax is not None and np.isfinite(parallax) and parallax > 0:
                    plx = np.full(len(theta), parallax)
                else:
                    raise ValueError('Supply positive parallax in mas')
                values = separation(orbit, elapsed, axis, inc, plx)
            else:
                radius = settings.get('stellar_radius') if stellar_radius is None else stellar_radius
                values, ingress, egress = transit(orbit, epoch, dates, axis, inc, radius, planet_radius)
    return Prediction(dates, values, kind, units[kind], scale, result.metadata['target'],
                      level, instrument, ingress, egress)
