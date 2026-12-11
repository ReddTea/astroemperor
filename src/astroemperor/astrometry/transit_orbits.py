"""Transit-centred Kepler evaluation without compressing CCD observations."""

import kepler
import numpy as np
import pandas as pd


class TransitOrbitGrid:
    """Reusable transit map, built once from copied orbital-clock epochs.

    A centre solve seeds a second-order eccentric-anomaly expansion at every
    CCD. Small-angle polynomials reconstruct its sine and cosine. A conservative
    residual bound selects full solves when the local reconstruction misses the
    1e-12 rad eccentric-anomaly accuracy threshold.
    Original epoch objects, scan geometry, and likelihood covariance are untouched.
    """

    def __init__(self, elapsed, transit_id):
        self.elapsed = np.array(elapsed, dtype=float, copy=True)
        if self.elapsed.ndim != 1 or not np.isfinite(self.elapsed).all() or not self.elapsed.size:
            raise ValueError('Transit acceleration requires finite one-dimensional epochs')
        if transit_id is None or np.shape(transit_id) != self.elapsed.shape:
            raise ValueError('Transit acceleration requires an ID for every Gaia CCD')
        groups, identifiers = pd.factorize(np.asarray(transit_id), sort=False)
        if (groups < 0).any():
            raise ValueError('Transit acceleration requires nonmissing Gaia transit IDs')
        self.inverse = groups.copy()
        self.centres = np.array([(np.min(self.elapsed[groups == i])
                                  + np.max(self.elapsed[groups == i])) / 2
                                 for i in range(len(identifiers))])
        self.offsets = self.elapsed - self.centres[self.inverse]

    def coordinates(self, orbits):
        """Return cos(E), sin(E), sqrt(1-e²) for one orbit or a walker batch."""
        orbits = np.asarray(orbits)
        period, phase, ecc = (orbits[..., i, None] for i in (0, 2, 3))
        frequency = 2 * np.pi / period
        mean = frequency * self.centres + phase
        centre = kepler.solve(mean, np.broadcast_to(ecc, mean.shape))
        cos0 = np.cos(centre)[..., self.inverse]
        sin0 = np.sin(centre)[..., self.inverse]
        step = frequency * self.offsets
        denom = 1 - ecc * cos0
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            delta = step / denom - ecc * sin0 * step**2 / (2 * denom**3)
            square = delta**2
            sine = delta * (1 + square * (-1/6 + square * (1/120 - square/5040)))
            cos_minus_one = square * (-1/2 + square * (1/24 - square/720))
            # For |delta| <= .01 the omitted trig terms are below 3e-21.
            # The increment equation avoids cancellation of large anomalies.
            residual = delta - ecc * (sin0 * cos_minus_one + cos0 * sine) - step
            bad = (~np.isfinite(delta) | ~np.isfinite(residual) | (np.abs(delta) > .01)
                   | (np.abs(residual) > 1e-12 * (1 - ecc)))
        cos_e = cos0 * (1 + cos_minus_one) - sin0 * sine
        sin_e = sin0 * (1 + cos_minus_one) + cos0 * sine
        if np.any(bad):
            full_mean = frequency * self.elapsed + phase
            anomaly = kepler.solve(full_mean[bad], np.broadcast_to(ecc, full_mean.shape)[bad])
            cos_e[bad], sin_e[bad] = np.cos(anomaly), np.sin(anomaly)
        return cos_e, sin_e, np.sqrt(1 - ecc**2)
