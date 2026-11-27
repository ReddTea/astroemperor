"""Array-compatible astrometric geometry and tangent-origin validation."""

import numpy as np

from ..globals import MAS_PER_DEG_LONG


def tangent_plane(ra, dec, ra0, dec0):
    """Project degree coordinates to east/north mas; inputs broadcast normally."""
    ra, dec, ra0, dec0 = map(np.deg2rad, (ra, dec, ra0, dec0))
    difference = ra - ra0
    denominator = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(difference)
    east = np.cos(dec) * np.sin(difference) / denominator
    north = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(difference)) / denominator
    return east * (180 / np.pi) * MAS_PER_DEG_LONG, north * (180 / np.pi) * MAS_PER_DEG_LONG


def validate_tangent_origin(ra, dec, *, require_ra_range=True, label='Tangent origin'):
    """Return finite degree coordinates with inclusive poles and optional RA bounds.

    Archive Gaia origins require RA in [0, 360). Legacy prepared inputs may
    retain an unwrapped RA, so their callers can disable that range check.
    """
    try:
        point = np.asarray([ra, dec], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(label + ' requires numeric ra0 and dec0') from exc
    if (point.shape != (2,) or not np.isfinite(point).all()
            or not -90 <= point[1] <= 90
            or (require_ra_range and not 0 <= point[0] < 360)):
        raise ValueError('Invalid ' + label)
    return float(point[0]), float(point[1])
