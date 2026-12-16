"""Native batches for the shared RV, Gaia DR4 and Hipparcos trajectory."""

import kepler
import numpy as np

from ...astrometry.joint_astrometry import (
    AU_M, AUYR_KMS, DAY_S, LOG_2PI, MAS_PER_RAD, YEAR,
    CatalogueAstrometry, perspective_rv, physical_orbit_mask, physical_state_mask, sky_basis,
)
from ...param_repo import ParameterLayout
from ...globals import MAS_PER_DEG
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


def predict_al(data, states, orbits, phase_epoch, orbit_elapsed=None, tangent_basis=None, orbit_grid=None):
    radial, east, north = basis(states)
    frame = sky_basis(*data.tangent_point) if tangent_basis is None else tangent_basis
    radial, east, north = (np.einsum('...i,ji->...j', vector, frame)
                           for vector in (radial, east, north))
    velocity = (states[:, 3, None] * east + states[:, 4, None] * north
                + (states[:, 5] * states[:, 2] / AUYR_KMS)[:, None] * radial) / MAS_PER_RAD
    years = (data.times - states[:, 6, None]) / YEAR
    # Project the basis first, avoiding point x epoch x Cartesian temporaries.
    position = [radial[:, coordinate, None] + years * velocity[:, coordinate, None]
                for coordinate in range(3)]
    elapsed = data.times - phase_epoch if orbit_elapsed is None else orbit_elapsed
    for orbit in orbits:
        period, amplitude, _, ecc, omega, inc, node = orbit.T[:, :, None]
        cos_e, sin_e, root = (coordinates(orbit, elapsed) if orbit_grid is None
                             else orbit_grid.coordinates(orbit))
        x, y = cos_e - ecc, root * sin_e
        sin_inc, cos_inc, sin_node, cos_node = np.sin(inc), np.cos(inc), np.sin(node), np.cos(node)
        axis = amplitude * period * DAY_S * root / (2 * np.pi * sin_inc * AU_M)
        axis = axis * states[:, 2, None] / MAS_PER_RAD
        # Rotate the two orbit axes once per walker. Only x and y vary by epoch.
        along = sin_node * east + cos_node * north
        across = cos_inc * (cos_node * east - sin_node * north) + sin_inc * radial
        cw, sw = np.cos(omega), np.sin(omega)
        x_axis = axis * (cw * along + sw * across)
        y_axis = axis * (cw * across - sw * along)
        for coordinate in range(3):
            position[coordinate] += (x * x_axis[:, coordinate, None]
                                     + y * y_axis[:, coordinate, None])
    denominator = position[0]
    if data.parallax_factor_radial is not None:
        denominator += data.parallax_factor_radial * states[:, 2, None] / MAS_PER_RAD
    denominator = np.where(denominator > 0, denominator, np.nan)
    prediction = (MAS_PER_RAD * (data.scan_ra * position[1] + data.scan_dec * position[2])
                  + data.parallax_factor * states[:, 2, None]) / denominator
    if data.reference_al is not None:
        prediction -= data.reference_al
    if data.fixed_signal is not None:
        prediction += data.fixed_signal
    return prediction


def gaussian(residual, covariance, calibration, transit_covariance=None, scale=None):
    """Batched normalized Gaussian with exact low-rank calibration integration.

    Split only on a failed factorisation, so one pathological covariance cannot
    reject other points. Normal evaluation has no per-point Python loop.
    """
    result = np.full(len(residual), -np.inf)
    if not len(residual):
        return result
    if transit_covariance is not None:
        scale = np.broadcast_to(scale, (len(residual),))
    diagonal = covariance.ndim == 2
    if diagonal and transit_covariance is None and not calibration.shape[1]:
        # No factorisation or row selection is needed for independent errors.
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            chi2 = ((residual / np.sqrt(covariance))**2).sum(axis=1)
            values = -.5 * (chi2 + np.log(covariance).sum(axis=1) + residual.shape[1] * LOG_2PI)
        return np.where(np.isfinite(values), values, -np.inf)
    valid = np.isfinite(residual).all(axis=1)
    if transit_covariance is not None:
        with np.errstate(over='ignore', invalid='ignore'):
            valid &= np.isfinite(scale**2 * transit_covariance.variance)
    if diagonal:
        valid &= np.isfinite(covariance).all(axis=1) & (covariance > 0).all(axis=1)
    else:
        valid &= (np.isfinite(covariance).all(axis=(1, 2))
                  & (np.diagonal(covariance, axis1=1, axis2=2) > 0).all(axis=1))
    if not valid.any():
        return result
    selected, cov = residual[valid], covariance[valid]
    try:
        if transit_covariance is not None:
            whitened, factor, logdet = transit_covariance.whiten(selected, cov, calibration, scale[valid])
        elif diagonal:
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
                result[part] = gaussian(residual[part], covariance[part], calibration,
                                         transit_covariance, None if scale is None else scale[part])
    return result


class JointAstrometryModel:
    def __init__(self, runtime):
        self.scalar = runtime['loglike_AM']
        self.joint = runtime['joint_astrometry']
        self.fixed = np.asarray(runtime['mod_fixed_'], dtype=object)
        self.parameter_layout = ParameterLayout(self.fixed)
        self.tangent_bases = {name: sky_basis(*term.geometry.tangent_point)
                              for name, term in self.joint.terms.items()}
        dense_size = max((max(term.data.observed.size if term.data.covariance.ndim == 2
                              and getattr(term, 'transit_covariance', None) is None else 1,
                              term.calibration_factor.shape[1])
                          for term in self.joint.terms.values()), default=1)
        linear_size = max((term.geometry.times.size * (8 + 2 * term.calibration_factor.shape[1])
                           for term in self.joint.terms.values()), default=1)
        # Bound trajectory, calibration and dense covariance temporaries.
        self.chunk_size = max(1, 2_000_000 // max(dense_size**2, linear_size))

    def states(self, theta):
        states = np.broadcast_to(self.joint.reference, (len(theta), 7)).copy()
        offsets = theta[:, self.joint.offset_slice]
        states[:, 0] -= offsets[:, 0] / (MAS_PER_DEG * np.cos(np.deg2rad(states[:, 1])))
        states[:, 1] -= offsets[:, 1] / MAS_PER_DEG
        states[:, 2:5] -= offsets[:, 2:5]
        states[:, 5] = theta[:, self.joint.velocity_index]
        return states

    def _components(self, theta):
        states = self.states(theta)
        orbits = self.joint.orbits(theta)
        physical = physical_state_mask(states)
        for orbit in orbits:
            physical &= physical_orbit_mask(orbit)
        result = {}
        for name, term in self.joint.terms.items():
            jitter, scale = theta[:, list(self.joint.noise_indices[name])].T
            valid = physical & np.isfinite(jitter) & np.isfinite(scale) & (jitter >= 0) & (scale > 0)
            result[name] = np.full(len(theta), -np.inf)
            if not valid.any():
                continue
            selected = slice(None) if valid.all() else valid
            result[name][selected] = self._evaluate_term(
                name, term, states[selected], [orbit[selected] for orbit in orbits],
                jitter[selected], scale[selected])
        return result

    def _evaluate_term(self, name, term, states, orbits, jitter, scale):
        """Evaluate one mission after physical and mission-specific noise checks."""
        prediction = predict_al(term.geometry, states, orbits,
                                self.joint.phase_epoch, term.orbit_elapsed, self.tangent_bases[name],
                                orbit_grid=getattr(term, 'transit_orbit_grid', None))
        return self._measurement_loglike(term, prediction, jitter, scale)

    @staticmethod
    def _measurement_loglike(term, prediction, jitter, scale):
        """Apply the measurement operator and the full normalised noise model."""
        if isinstance(term.data, CatalogueAstrometry):
            prediction = term.data.reference + prediction @ term.data.operator.T
        prediction += term.calibration_mean
        transit_covariance = getattr(term, 'transit_covariance', None)
        baseline = term.data.covariance if transit_covariance is None else transit_covariance.diagonal
        jitter_kernel = term.jitter_kernel if transit_covariance is None else 1.
        axes = (None,) * baseline.ndim
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            covariance = (scale[(slice(None),) + axes]**2 * baseline
                          + jitter[(slice(None),) + axes]**2 * jitter_kernel)
        return gaussian(term.data.observed - prediction, covariance,
                        term.calibration_factor, transit_covariance, scale)

    def components(self, theta):
        theta = expand(theta, self.parameter_layout)
        result = {name: np.empty(len(theta)) for name in self.joint.terms}
        for start in range(0, len(theta), self.chunk_size):
            stop = start + self.chunk_size
            for name, values in self._components(theta[start:stop]).items():
                result[name][start:stop] = values
        return result

    def rv_barycentric(self, theta, elapsed):
        """Batched RV barycentric term; RVModel supplies expanded parameters."""
        states = self.states(theta)
        return perspective_rv(states, self.joint.rv_native_times(elapsed))

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return self.scalar(theta)
        return sum(self.components(theta).values(), np.zeros(len(theta)))
