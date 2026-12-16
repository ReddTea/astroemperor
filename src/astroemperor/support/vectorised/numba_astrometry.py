"""Compiled Gaia and Hipparcos trajectory and independent-epoch likelihoods.

The Hipparcos catalogue retains its five-parameter operator and full covariance
in the shared NumPy measurement path. Precision-sensitive sky bases and Kepler
solves stay in NumPy/C for all modes.
"""

import math
import warnings

import numpy as np

try:
    from numba import njit
except ImportError as exc:
    raise ImportError("The numba astrometry backend requires the optional dependency; "
                      "install astroemperor[numba] or select astrometry_backend='numpy'") from exc

from ...astrometry.joint_astrometry import CatalogueAstrometry, sky_basis
from .joint_astrometry import (
    JointAstrometryModel, basis, coordinates,
    AUYR_KMS as AUYR, MAS_PER_RAD as MAS, YEAR, DAY_S as DAY, AU_M as AU,
)

@njit(cache=True, fastmath=False, nogil=True, error_model='numpy')
def trajectory_gaussian(states, projected_all, velocities, orbits, cos_e, sin_e, times,
                        scan_ra, scan_dec, pf, pfr, reference, signal, noise, jitter, scale):
    """Return one log density per walker, or the scan predictions for a catalogue."""
    n, m = len(states), len(times)
    # Numba specialises on None vs a tuple, eliminating the unused branch.
    result = np.empty((n, m if noise is None else 1))
    nplanets = len(orbits)
    coeff = np.empty((nplanets, 8))
    for i in range(n):
        projected = projected_all[i]
        velocity = velocities[i]
        for k in range(nplanets):
            p, amp, e, w, inc, node = (orbits[k, i, 0], orbits[k, i, 1], orbits[k, i, 3], orbits[k, i, 4], orbits[k, i, 5], orbits[k, i, 6])
            coeff[k, 0] = math.cos(w)
            coeff[k, 1] = math.sin(w)
            coeff[k, 2] = math.sin(inc)
            coeff[k, 3] = math.cos(inc)
            coeff[k, 4] = math.sin(node)
            coeff[k, 5] = math.cos(node)
            coeff[k, 7] = math.sqrt(1 - e * e)
            coeff[k, 6] = amp * p * DAY * coeff[k, 7] / (2 * math.pi * coeff[k, 2] * AU) * states[i, 2] / MAS
        total = 0.0
        valid = True
        for j in range(m):
            years = (times[j] - states[i, 6]) / YEAR
            pos0 = projected[0, 0] + years * velocity[0]
            pos1 = projected[0, 1] + years * velocity[1]
            pos2 = projected[0, 2] + years * velocity[2]
            for k in range(nplanets):
                ecc = orbits[k, i, 3]
                x = cos_e[k, i, j] - ecc
                cw, sw, si, ci, sn, cn, axis, root = coeff[k]
                y = root * sin_e[k, i, j]
                u = cw * x - sw * y
                v = sw * x + cw * y
                east = u * sn + v * cn * ci
                north = u * cn - v * sn * ci
                radial = v * si
                pos0 += axis * (east * projected[1, 0] + north * projected[2, 0] + radial * projected[0, 0])
                pos1 += axis * (east * projected[1, 1] + north * projected[2, 1] + radial * projected[0, 1])
                pos2 += axis * (east * projected[1, 2] + north * projected[2, 2] + radial * projected[0, 2])
            denominator = pos0 + pfr[j] * states[i, 2] / MAS
            prediction = np.nan
            if denominator > 0:
                prediction = (MAS * (scan_ra[j] * pos1 + scan_dec[j] * pos2) + pf[j] * states[i, 2]) / denominator
                prediction -= reference[j]
                prediction += signal[j]
            if noise is None:
                result[i, j] = prediction
            else:
                observed, baseline, jitkernel, calibration_mean = noise
                variance = scale[i] ** 2 * baseline[j] + jitter[i] ** 2 * jitkernel[j]
                residual = observed[j] - (prediction + calibration_mean[j])
                if not math.isfinite(residual) or not math.isfinite(variance) or variance <= 0:
                    valid = False
                else:
                    total += residual * residual / variance + math.log(variance) + math.log(2 * math.pi)
        if noise is not None:
            result[i, 0] = -0.5 * total if valid and math.isfinite(total) else -np.inf
    return result


class NumbaJointAstrometryModel(JointAstrometryModel):
    """Choose the trajectory backend per mission; retain scalar diagnostics."""

    def __init__(self, runtime):
        super().__init__(runtime)
        self._numba_terms = {}
        self.term_backends = {}
        reasons = []
        for name, term in self.joint.terms.items():
            data = term.geometry
            if isinstance(term.data, CatalogueAstrometry):
                # Project the predicted AL scans once, then score five correlated
                # catalogue observables. Never score the input IAD a second time.
                noise = None
            elif data.covariance.ndim != 1 or term.calibration_factor.shape[1]:
                reason = ('measurement covariance is not diagonal' if data.covariance.ndim != 1
                          else 'calibration terms are present')
                reasons.append(f'{name}: {reason}')
                self.term_backends[name] = 'numpy'
                continue
            else:
                noise = (data.observed, data.covariance, term.jitter_kernel, term.calibration_mean)
            zeros = np.zeros(len(data.times))
            fixed = (
                data.times, data.scan_ra, data.scan_dec, data.parallax_factor,
                zeros if data.parallax_factor_radial is None else data.parallax_factor_radial,
                zeros if data.reference_al is None else data.reference_al,
                zeros if data.fixed_signal is None else data.fixed_signal,
                noise,
            )
            self._numba_terms[name] = (sky_basis(*data.tangent_point), fixed)
            self.term_backends[name] = 'numba'
        self.effective_backend = ('numpy' if not self._numba_terms else
                                  'mixed' if reasons else 'numba')
        self.fallback_reason = '; '.join(reasons) or None
        if reasons:
            warnings.warn(f'Numba astrometry backend: {self.fallback_reason}; '
                          'using NumPy for those terms.', RuntimeWarning, stacklevel=2)

    def _evaluate_term(self, name, term, states, orbits, jitter, scale):
        if name not in self._numba_terms:
            return super()._evaluate_term(name, term, states, orbits, jitter, scale)
        frame, fixed = self._numba_terms[name]
        selected_orbits = np.empty((len(orbits), len(states), 7))
        shape = (len(orbits), len(states), len(term.geometry.times))
        if len(orbits) != 1:
            cos_e, sin_e = np.empty(shape), np.empty(shape)
        grid = getattr(term, 'transit_orbit_grid', None)
        for index, orbit in enumerate(orbits):
            selected_orbits[index] = orbit
            cosine, sine, _ = (
                coordinates(selected_orbits[index], term.orbit_elapsed) if grid is None
                else grid.coordinates(selected_orbits[index]))
            if len(orbits) == 1:
                # A leading singleton axis is a view, not a second epoch grid.
                cos_e, sin_e = cosine[None], sine[None]
            else:
                cos_e[index], sin_e[index] = cosine, sine
        # Retain the exact NumPy projection order: tiny basis rounding errors
        # can otherwise be amplified when expressed in milliarcseconds.
        radial, east, north = (np.einsum('...i,ji->...j', vector, frame)
                               for vector in basis(states))
        projected = np.stack((radial, east, north), axis=1)
        velocity = (states[:, 3, None] * east + states[:, 4, None] * north
                    + (states[:, 5] * states[:, 2] / AUYR)[:, None] * radial) / MAS
        result = trajectory_gaussian(
            states, projected, velocity, selected_orbits, cos_e, sin_e, *fixed, jitter, scale)
        if isinstance(term.data, CatalogueAstrometry):
            return self._measurement_loglike(term, result, jitter, scale)
        return result[:, 0]
