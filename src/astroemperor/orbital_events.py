"""Two-body ephemerides in EMPEROR's receding-positive primary RV convention."""
import numpy as np
from astropy.constants import R_sun

from .astrometry.joint_astrometry import AU_M, companion_mass_and_axis
from .support.vectorised.joint_astrometry import coordinates

TAU = 2 * np.pi


def next_event(orbit, epoch, dates, anomaly):
    period, _, phase = orbit[:, :3].T[:, :, None]
    cycles = (dates - epoch) / period + (phase - np.asarray(anomaly)[:, None]) / TAU
    # Treat an event exactly at the requested epoch as the first event.
    wait = (-cycles) % 1
    wait = np.where(1 - wait <= 8 * np.spacing(np.maximum(1., abs(cycles))), 0., wait)
    return dates + period * wait


def relative_axis(orbit, inclination, settings, rng, fit):
    mass = settings.get('starmass')
    if mass is None or not np.isfinite(mass) or mass <= 0:
        raise ValueError('A positive stellar mass in solar masses is required')
    error = settings.get('starmass_err')
    if error and not fit:
        variance = np.log1p((error / mass)**2)
        mass = rng.lognormal(np.log(mass) - variance / 2, np.sqrt(variance), len(orbit))
    return companion_mass_and_axis(orbit[:, 0], orbit[:, 1], orbit[:, 3], inclination, mass)[0]


def separation(orbit, elapsed, axis, inclination, parallax):
    """Projected star-to-companion separation, not the primary's reflex radius."""
    cos_e, sin_e, root = coordinates(orbit, elapsed)
    ecc, omega = orbit[:, [3, 4]].T[:, :, None]
    x, y = cos_e - ecc, root * sin_e
    along = np.cos(omega) * x - np.sin(omega) * y
    across = np.sin(omega) * x + np.cos(omega) * y
    return (axis * parallax)[:, None] * np.hypot(along, across * np.cos(inclination[:, None]))


def transit(orbit, epoch, dates, axis, inclination, stellar_radius, planet_radius):
    """Next inferior mid-transit and outer contacts, per draw, or NaN for misses.

    Positive line-of-sight displacement of the primary puts the companion
    in front. Minimise the projected relative separation on that half-orbit,
    then solve for the stellar limb crossings. Both radii are in solar units.
    """
    if stellar_radius is None or not np.isfinite(stellar_radius) or stellar_radius <= 0:
        raise ValueError('Transit prediction needs a positive stellar_radius in solar radii')
    if not np.isfinite(planet_radius) or planet_radius < 0:
        raise ValueError('planet_radius must be nonnegative in solar radii')
    radius = (stellar_radius + planet_radius) * R_sun.value / AU_M
    period, ecc, omega = orbit[:, [0, 3, 4]].T
    if np.any(axis * (1 - ecc) <= radius):
        raise ValueError('Transit timing requires detached orbits; check radii and periastron')
    cosine = np.cos(inclination)

    def distance(longitude):
        r = axis * (1 - ecc**2) / (1 + ecc * np.cos(longitude - omega))
        return r * np.hypot(np.cos(longitude), cosine * np.sin(longitude))

    def mean(longitude):
        f = longitude - omega
        anomaly = np.arctan2(np.sqrt(1 - ecc**2) * np.sin(f), ecc + np.cos(f))
        return anomaly - ecc * np.sin(anomaly)

    # Bracket the interior minimum nearest inferior conjunction. A crossing
    # cannot be at a node for detached orbits. Refine off-centre grazing cases.
    grid = np.linspace(0., np.pi, 129)[:, None]
    sep = distance(grid)
    minima = (sep[1:-1] <= sep[:-2]) & (sep[1:-1] <= sep[2:])
    index = 1 + np.argmin(np.where(minima, sep[1:-1], np.inf), axis=0)
    lo, hi = grid[index - 1, 0], grid[index + 1, 0]
    for _ in range(55):
        left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        first = distance(left) < distance(right)
        lo, hi = np.where(first, lo, left), np.where(first, right, hi)
    centre = (lo + hi) / 2
    hit = distance(centre) < radius
    mid_mean = mean(centre)
    mid = next_event(orbit, epoch, dates, mid_mean)
    mid[~hit] = np.nan

    def contact(node, sign):
        outside, inside = np.full_like(centre, node), centre
        for _ in range(48):
            trial = (outside + inside) / 2
            out = distance(trial) > radius
            outside, inside = np.where(out, trial, outside), np.where(out, inside, trial)
        fraction = (sign * (mean(inside) - mid_mean) % TAU) / TAU
        return mid + sign * (period * fraction)[:, None]

    return mid, contact(0., -1), contact(np.pi, 1)
