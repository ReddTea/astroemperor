"""Optional compiled GDR4_ONLY likelihood; NumPy remains the general fallback.

Kepler solves and precision-sensitive sky-basis projection retain the NumPy/C
implementation. Only trajectory evaluation and the diagonal Gaussian reduction
are fused, single-threaded, with strict floating-point semantics.
"""

import math
import warnings

import numpy as np

try:
    from numba import njit
except ImportError as exc:
    raise ImportError("The numba astrometry backend requires the optional dependency; "
                      "install astroemperor[numba] or select astrometry_backend='numpy'") from exc

from .joint_astrometry import (
    JointAstrometryModel, basis, coordinates, physical_state_mask, physical_orbit_mask,
    AUYR_KMS as AUYR, MAS_PER_RAD as MAS, YEAR, DAY_S as DAY, AU_M as AU,
)

@njit(cache=True, fastmath=False, nogil=True, error_model='numpy')
def trajectory_gaussian(states, projected_all, velocities, orbits, cos_e, sin_e, times, frame, scan_ra, scan_dec, pf, pfr, reference, signal, observed, baseline, jitkernel, calibration_mean, jitter, scale):
    n, m = (len(states), len(times))
    likelihood = np.empty(n)
    for i in range(n):
        projected = projected_all[i]
        velocity = velocities[i]
        nplanets = len(orbits)
        coeff = np.empty((nplanets, 7))
        for k in range(nplanets):
            p, amp, e, w, inc, node = (orbits[k, i, 0], orbits[k, i, 1], orbits[k, i, 3], orbits[k, i, 4], orbits[k, i, 5], orbits[k, i, 6])
            coeff[k, 0] = math.cos(w)
            coeff[k, 1] = math.sin(w)
            coeff[k, 2] = math.sin(inc)
            coeff[k, 3] = math.cos(inc)
            coeff[k, 4] = math.sin(node)
            coeff[k, 5] = math.cos(node)
            coeff[k, 6] = amp * p * DAY * math.sqrt(1 - e * e) / (2 * math.pi * coeff[k, 2] * AU) * states[i, 2] / MAS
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
                y = math.sqrt(1 - ecc * ecc) * sin_e[k, i, j]
                cw, sw, si, ci, sn, cn, axis = coeff[k]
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
                prediction += signal[j] - reference[j]
            variance = scale[i] ** 2 * baseline[j] + jitter[i] ** 2 * jitkernel[j]
            residual = observed[j] - prediction - calibration_mean[j]
            if not math.isfinite(prediction) or not math.isfinite(variance) or variance <= 0:
                valid = False
            else:
                total += residual * residual / variance + math.log(variance) + math.log(2 * math.pi)
        likelihood[i] = -0.5 * total if valid else -np.inf
    return likelihood

class NumbaJointAstrometryModel(JointAstrometryModel):
    """Opt-in fused diagonal GDR4_ONLY evaluation, with scalar diagnostics intact."""

    def __init__(self, runtime):
        super().__init__(runtime)
        self.effective_backend = 'numpy'
        if set(self.joint.terms) != {'Gaia DR4'}:
            reason = 'the joint model includes Hipparcos'
        else:
            term = self.joint.terms['Gaia DR4']
            reason = ('measurement covariance is not diagonal' if term.data.covariance.ndim != 1
                      else 'calibration terms are present' if term.calibration_factor.shape[1]
                      else None)
        self.fallback_reason = reason
        if reason is not None:
            warnings.warn(f'Numba astrometry backend: {reason}; using NumPy instead.',
                          RuntimeWarning, stacklevel=2)
            return
        from ...astrometry.joint_astrometry import sky_basis
        self.effective_backend = 'numba'
        self._numba_term = term
        data = term.geometry
        zeros = np.zeros(len(data.times))
        self._numba_frame = sky_basis(*data.tangent_point)
        self._numba_fixed = (
            data.times, self._numba_frame, data.scan_ra, data.scan_dec, data.parallax_factor,
            zeros if data.parallax_factor_radial is None else data.parallax_factor_radial,
            zeros if data.reference_al is None else data.reference_al,
            zeros if data.fixed_signal is None else data.fixed_signal,
            data.observed, data.covariance, term.jitter_kernel, term.calibration_mean,
        )

    def _components(self, theta):
        if self.effective_backend != 'numba':
            return super()._components(theta)
        term = self._numba_term
        states = self.states(theta)
        orbits = [theta[:, indices] for indices in self.joint.orbit_slices]
        physical = physical_state_mask(states)
        for orbit in orbits:
            physical &= physical_orbit_mask(orbit)
        jitter, scale = theta[:, list(self.joint.noise_indices['Gaia DR4'])].T
        valid = physical & np.isfinite(jitter) & np.isfinite(scale) & (jitter >= 0) & (scale > 0)
        result = np.full(len(theta), -np.inf)
        if not valid.any():
            return {'Gaia DR4': result}
        selected_states = states[valid]
        selected_orbits = np.empty((len(orbits), len(selected_states), 7))
        shape = (len(orbits), len(selected_states), len(term.geometry.times))
        cos_e, sin_e = np.empty(shape), np.empty(shape)
        grid = getattr(term, 'transit_orbit_grid', None)
        for index, orbit in enumerate(orbits):
            selected_orbits[index] = orbit[valid]
            cos_e[index], sin_e[index], _ = (
                coordinates(selected_orbits[index], term.orbit_elapsed) if grid is None
                else grid.coordinates(selected_orbits[index]))
        # Retain the exact NumPy projection order: tiny basis rounding errors
        # can otherwise be amplified when expressed in milliarcseconds.
        radial, east, north = (np.einsum('...i,ji->...j', vector, self._numba_frame)
                               for vector in basis(selected_states))
        projected = np.stack((radial, east, north), axis=1)
        velocity = (selected_states[:, 3, None] * east + selected_states[:, 4, None] * north
                    + (selected_states[:, 5] * selected_states[:, 2] / AUYR)[:, None] * radial) / MAS
        result[valid] = trajectory_gaussian(
            selected_states, projected, velocity, selected_orbits, cos_e, sin_e,
            *self._numba_fixed, jitter[valid], scale[valid])
        return {'Gaia DR4': result}
