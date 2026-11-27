"""Native batches for the shared RV, Gaia DR4 and Hipparcos trajectory."""

import kepler
import numpy as np

from ...joint_astrometry import (
    AU_M, AUYR_KMS, DAY_S, LOG_2PI, MAS_PER_RAD, YEAR,
    CatalogueAstrometry, sky_basis,
)
from .astrometry import expand


def basis(states):
    ra, dec = np.deg2rad(states[:, :2]).T
    sr, cr, sd, cd = np.sin(ra), np.cos(ra), np.sin(dec), np.cos(dec)
    return (np.column_stack((cd * cr, cd * sr, sd)),
            np.column_stack((-sr, cr, np.zeros(len(states)))),
            np.column_stack((-sd * cr, -sd * sr, cd)))


def motion(states, times):
    radial, east, north = basis(states)
    velocity = (states[:, 3, None] * east + states[:, 4, None] * north
                + (states[:, 5] * states[:, 2] / AUYR_KMS)[:, None] * radial) / MAS_PER_RAD
    elapsed = (np.asarray(times) - states[:, 6, None]) / YEAR
    return radial[:, None] + elapsed[:, :, None] * velocity[:, None], velocity


def coordinates(orbits, elapsed):
    period, _, phase, ecc = orbits[:, :4].T[:, :, None]
    anomaly = kepler.solve(2 * np.pi / period * elapsed + phase,
                           np.broadcast_to(ecc, (len(orbits), len(elapsed))))
    return np.cos(anomaly), np.sin(anomaly), np.sqrt(1 - ecc**2)


def orbital_rv(orbits, elapsed):
    amplitude, ecc, omega = orbits[:, [1, 3, 4]].T[:, :, None]
    cos_e, sin_e, root = coordinates(orbits, elapsed)
    denominator = 1 - ecc * cos_e
    return amplitude * ((cos_e - ecc) / denominator * np.cos(omega)
                        - root * sin_e / denominator * np.sin(omega) + ecc * np.cos(omega))


def predict_al(data, states, orbits, phase_epoch, orbit_elapsed=None):
    position, _ = motion(states, data.times)
    radial, east, north = basis(states)
    elapsed = data.times - phase_epoch if orbit_elapsed is None else orbit_elapsed
    for orbit in orbits:
        period, amplitude, _, ecc, omega, inc, node = orbit.T[:, :, None]
        cos_e, sin_e, root = coordinates(orbit, elapsed)
        x, y = cos_e - ecc, root * sin_e
        u, v = np.cos(omega) * x - np.sin(omega) * y, np.sin(omega) * x + np.cos(omega) * y
        axis = amplitude * period * DAY_S * root / (2 * np.pi * np.sin(inc) * AU_M)
        reflex = ((u * np.sin(node) + v * np.cos(node) * np.cos(inc))[:, :, None] * east[:, None]
                  + (u * np.cos(node) - v * np.sin(node) * np.cos(inc))[:, :, None] * north[:, None]
                  + (v * np.sin(inc))[:, :, None] * radial[:, None])
        position += (axis * states[:, 2, None] / MAS_PER_RAD)[:, :, None] * reflex
    radial0, east0, north0 = sky_basis(*data.tangent_point)
    denominator = position @ radial0
    if data.parallax_factor_radial is not None:
        denominator += data.parallax_factor_radial * states[:, 2, None] / MAS_PER_RAD
    denominator = np.where(denominator > 0, denominator, np.nan)
    east = (position @ east0) * MAS_PER_RAD / denominator
    north = (position @ north0) * MAS_PER_RAD / denominator
    parallax = states[:, 2, None] / denominator
    prediction = data.scan_ra * east + data.scan_dec * north + data.parallax_factor * parallax
    if data.reference_al is not None:
        prediction -= data.reference_al
    if data.fixed_signal is not None:
        prediction += data.fixed_signal
    return prediction


def gaussian(residual, covariance, calibration):
    """Batched normalized Gaussian with exact low-rank calibration integration.

    Split only on a failed factorisation, so one pathological covariance cannot
    reject other points. Normal evaluation has no per-point Python loop.
    """
    result = np.full(len(residual), -np.inf)
    if not len(residual):
        return result
    diagonal = covariance.ndim == 2
    valid = np.isfinite(residual).all(axis=1)
    if diagonal:
        valid &= np.isfinite(covariance).all(axis=1) & (covariance > 0).all(axis=1)
    else:
        valid &= (np.isfinite(covariance).all(axis=(1, 2))
                  & (np.diagonal(covariance, axis1=1, axis2=2) > 0).all(axis=1))
    if not valid.any():
        return result
    selected, cov = residual[valid], covariance[valid]
    try:
        if diagonal:
            sigma = np.sqrt(cov)
            whitened = selected / sigma
            factor = calibration / sigma[:, :, None]
            logdet = np.log(cov).sum(axis=1)
        else:
            lower = np.linalg.cholesky(cov)
            rhs = np.concatenate((selected[:, :, None],
                                  np.broadcast_to(calibration, (len(selected),) + calibration.shape)), axis=2)
            solution = np.linalg.solve(lower, rhs)
            whitened, factor = solution[:, :, 0], solution[:, :, 1:]
            logdet = 2 * np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(axis=1)
        if calibration.shape[1]:
            lower = np.linalg.cholesky(np.eye(calibration.shape[1]) + factor.transpose(0, 2, 1) @ factor)
            projection = np.linalg.solve(lower, (factor.transpose(0, 2, 1) @ whitened[:, :, None]))
            correction = np.linalg.solve(lower.transpose(0, 2, 1), projection)
            difference = whitened - (factor @ correction)[:, :, 0]
            chi2 = (difference**2).sum(axis=1) + (correction[:, :, 0]**2).sum(axis=1)
            logdet += 2 * np.log(np.diagonal(lower, axis1=1, axis2=2)).sum(axis=1)
        else:
            chi2 = (whitened**2).sum(axis=1)
        values = -.5 * (chi2 + logdet + residual.shape[1] * LOG_2PI)
        result[valid] = np.where(np.isfinite(values), values, -np.inf)
    except np.linalg.LinAlgError:
        indices = np.flatnonzero(valid)
        if len(indices) > 1:
            middle = len(indices) // 2
            for part in (indices[:middle], indices[middle:]):
                result[part] = gaussian(residual[part], covariance[part], calibration)
    return result


class JointAstrometryModel:
    def __init__(self, runtime):
        self.scalar = runtime['loglike_AM']
        self.joint = runtime['joint_astrometry']
        self.fixed = np.asarray(runtime['mod_fixed_'], dtype=object)
        dense_size = max((max(term.data.observed.size if term.data.covariance.ndim == 2 else 1,
                              term.calibration_factor.shape[1])
                          for term in self.joint.terms.values()), default=1)
        # Bound temporary dense covariance stacks to roughly tens of MB.
        self.chunk_size = max(1, 2_000_000 // dense_size**2)

    def states(self, theta):
        states = np.broadcast_to(self.joint.reference, (len(theta), 7)).copy()
        offsets = theta[:, self.joint.offset_slice]
        states[:, 0] -= offsets[:, 0] / (3600000. * np.cos(np.deg2rad(states[:, 1])))
        states[:, 1] -= offsets[:, 1] / 3600000.
        states[:, 2:5] -= offsets[:, 2:5]
        states[:, 5] = theta[:, self.joint.velocity_index]
        return states

    def _components(self, theta):
        states = self.states(theta)
        orbits = [theta[:, indices] for indices in self.joint.orbit_slices]
        physical = np.isfinite(states).all(axis=1) & (states[:, 2] > 0) & (abs(states[:, 1]) < 90)
        for orbit in orbits:
            physical &= (np.isfinite(orbit).all(axis=1) & (orbit[:, 0] > 0)
                         & (orbit[:, 1] >= 0) & (orbit[:, 3] >= 0) & (orbit[:, 3] < 1)
                         & (orbit[:, 5] > 0) & (orbit[:, 5] < np.pi))
        result = {}
        for name, term in self.joint.terms.items():
            jitter, scale = theta[:, list(self.joint.noise_indices[name])].T
            valid = physical & np.isfinite(jitter) & np.isfinite(scale) & (jitter >= 0) & (scale > 0)
            result[name] = np.full(len(theta), -np.inf)
            if not valid.any():
                continue
            prediction = predict_al(term.geometry, states[valid], [orbit[valid] for orbit in orbits],
                                    self.joint.phase_epoch, term.orbit_elapsed)
            if isinstance(term.data, CatalogueAstrometry):
                prediction = term.data.reference + prediction @ term.data.operator.T
            prediction += term.calibration_mean
            axes = (None,) * term.data.covariance.ndim
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                covariance = (scale[valid][(slice(None),) + axes]**2 * term.data.covariance
                              + jitter[valid][(slice(None),) + axes]**2 * term.jitter_kernel)
            result[name][valid] = gaussian(term.data.observed - prediction, covariance, term.calibration_factor)
        return result

    def components(self, theta):
        theta = expand(theta, self.fixed)
        result = {name: np.empty(len(theta)) for name in self.joint.terms}
        for start in range(0, len(theta), self.chunk_size):
            stop = start + self.chunk_size
            for name, values in self._components(theta[start:stop]).items():
                result[name][start:stop] = values
        return result

    def rv_barycentric(self, theta, elapsed):
        """Batched RV barycentric term; RVModel supplies expanded parameters."""
        states = self.states(theta)
        position, velocity = motion(states, self.joint.rv_native_times(elapsed))
        radial_velocity = np.sum(position * velocity[:, None], axis=2) / np.linalg.norm(position, axis=2)
        return 1000 * (radial_velocity * MAS_PER_RAD / states[:, 2, None] * AUYR_KMS - states[:, 5, None])

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return self.scalar(theta)
        return sum(self.components(theta).values(), np.zeros(len(theta)))
