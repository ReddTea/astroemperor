"""Shared physical model and Gaussian likelihood for RV + Gaia DR4 fits."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256

import kepler
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .astrometry_geometry import validate_tangent_origin
from ..globals import (
    AU_METRES as AU_M, AUYR_KMS, DAYS_PER_YEAR as YEAR,
    GRAVITATIONAL_CONSTANT, JUPITER_MASS_KG, LOG_2PI, MAS_PER_DEG,
    MAS_PER_RAD, SECONDS_PER_DAY as DAY_S, SOLAR_MASS_KG,
)


_MODE_DATASETS = {
    'GDR4_ONLY': (('gaia', 'Gaia DR4'),),
    'GDR4_HIAD': (('gaia', 'Gaia DR4'), ('hipparcos', 'Hipparcos IAD')),
    'GDR4_HCAT': (('gaia', 'Gaia DR4'), ('hipparcos', 'Hipparcos catalogue')),
}
MODES = {mode: tuple(name for _, name in datasets) for mode, datasets in _MODE_DATASETS.items()}
_MODE_ALIASES = {'none': 'GDR4_ONLY', 'hip2_iad_recalibrated': 'GDR4_HIAD',
                 'catalogue': 'GDR4_HCAT'}
CATALOGUE_ORDER = ('ra_star', 'dec', 'parallax', 'pmra_star', 'pmdec')


def validate_astrometry_mode(mode, *, allow_gost=False):
    """Validate one explicit selector, optionally including the legacy preset."""
    if isinstance(mode, str):
        mode = _MODE_ALIASES.get(mode, mode)
    if not isinstance(mode, str) or (mode not in MODES and not (allow_gost and mode == 'GOST')):
        choices = ('GOST, ' if allow_gost else '') + ', '.join(MODES)
        raise ValueError('astrometry_mode must select exactly one of ' + choices)
    return mode


def astrometry_input_keys(mode):
    """Return the required prepared-input keys for one joint astrometry mode."""
    mode = validate_astrometry_mode(mode)
    return {key for key, _ in _MODE_DATASETS[mode]}


def physical_state_mask(states):
    """Validate shared states along their final (seven-parameter) axis."""
    states = np.asarray(states)
    return np.isfinite(states).all(axis=-1) & (states[..., 2] > 0) & (abs(states[..., 1]) < 90)


def physical_orbit_mask(orbits):
    """Validate joint-model orbits along their final (seven-parameter) axis."""
    orbits = np.asarray(orbits)
    return (np.isfinite(orbits).all(axis=-1) & (orbits[..., 0] > 0) & (orbits[..., 1] >= 0)
            & (orbits[..., 3] >= 0) & (orbits[..., 3] < 1)
            & (orbits[..., 5] > 0) & (orbits[..., 5] < np.pi))


def _array(value, shape, label):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{label} must be finite with shape {shape}')
    result.setflags(write=False)
    return result


def _covariance(value, n, label, diagonal=False):
    value = np.asarray(value)
    if diagonal and value.shape == (n,):
        result = _array(value, (n,), label)
        if np.any(result <= 0):
            raise ValueError(f'{label} variances must be positive')
        return result
    result = _array(value, (n, n), label)
    if not np.allclose(result, result.T, rtol=1e-10, atol=1e-14):
        raise ValueError(f'{label} must be symmetric')
    try:
        cholesky(result, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f'{label} must be positive definite') from exc
    return result


def sky_basis(ra, dec):
    """Return the unit radial, east (RA*), and north (Dec) vectors."""
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    sin_ra, cos_ra, sin_dec, cos_dec = np.sin(ra), np.cos(ra), np.sin(dec), np.cos(dec)
    return np.array([[cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
                     [-sin_ra, cos_ra, 0.0],
                     [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec]])


@dataclass
class FrameCalibration:
    """External Gaussian prior on additive AL calibration coefficients.

    Basis columns map coefficients in their declared units to mas. The
    provenance should identify the source and the mission release and frame.
    """

    design: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    provenance: dict

    def __post_init__(self):
        design = np.asarray(self.design)
        if design.ndim != 2 or not all(design.shape):
            raise ValueError('Frame calibration requires a nonempty AL design matrix')
        self.design = _array(design, design.shape, 'Calibration design')
        n = design.shape[1]
        self.mean = _array(self.mean, (n,), 'Calibration mean')
        covariance = _array(self.covariance, (n, n), 'Calibration covariance')
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-14):
            raise ValueError('Calibration covariance must be symmetric')
        eigenvalues, vectors = np.linalg.eigh(covariance)
        tolerance = 1e-12 * np.max(np.abs(eigenvalues))
        if eigenvalues.min() < -tolerance:
            raise ValueError('Calibration covariance must be positive semidefinite')
        self.covariance = covariance
        uncertain = eigenvalues > 0
        self.factor = self.design @ (vectors[:, uncertain] * np.sqrt(eigenvalues[uncertain]))
        if not isinstance(self.provenance, Mapping) or not all(
                self.provenance.get(key) for key in ('source', 'release', 'frame')):
            raise ValueError('Frame calibration requires source, release and frame provenance')
        self.provenance = dict(self.provenance)

    @classmethod
    def orientation_spin(cls, epochs, reference_epoch, mean, covariance, provenance,
                         extra_design=None):
        """Project rotation (mas), spin (mas/yr), parallax zero point (mas).

        A positive rotation maps the common-frame direction into the
        measurement frame by adding rotation cross direction. Spin evolves
        that same rotation about reference_epoch (JD TCB). Additional
        source-dependent columns may be supplied in AL units.
        """
        radial, east, north = sky_basis(*epochs.tangent_point)
        along_scan = epochs.scan_ra[:, None] * east + epochs.scan_dec[:, None] * north
        rotation = np.cross(radial, along_scan)
        elapsed = (epochs.times - reference_epoch)[:, None] / YEAR
        design = np.column_stack((rotation, elapsed * rotation, epochs.parallax_factor))
        if extra_design is not None:
            design = np.column_stack((design, extra_design))
        provenance = dict(provenance, reference_epoch_tcb_jd=float(reference_epoch),
                          base_parameter_order=('orientation_x_mas', 'orientation_y_mas',
                                                'orientation_z_mas', 'spin_x_mas_yr',
                                                'spin_y_mas_yr', 'spin_z_mas_yr', 'parallax_zero_mas'))
        return cls(design, mean, covariance, provenance)


@dataclass
class EpochAstrometry:
    """Along-scan measurements in mas, with observation times in JD TCB."""

    times: np.ndarray
    scan_ra: np.ndarray
    scan_dec: np.ndarray
    parallax_factor: np.ndarray
    tangent_point: tuple
    observed: np.ndarray
    covariance: np.ndarray
    provenance: dict
    reference_al: np.ndarray = None
    fixed_signal: np.ndarray = None
    calibration: FrameCalibration = None
    transit_id: np.ndarray = None
    metadata: dict = field(default_factory=dict)
    parallax_factor_radial: np.ndarray = None

    def __post_init__(self):
        n = np.asarray(self.times).size
        if not n:
            raise ValueError('At least one astrometric observation is required')
        for name in ('times', 'scan_ra', 'scan_dec', 'parallax_factor', 'observed'):
            setattr(self, name, _array(getattr(self, name), (n,), name))
        if not np.allclose(np.hypot(self.scan_ra, self.scan_dec), 1.0, atol=2e-4, rtol=0):
            raise ValueError('Scan direction cosines must have unit norm')
        point = _array(self.tangent_point, (2,), 'Tangent point in degrees')
        try:
            self.tangent_point = validate_tangent_origin(*point, require_ra_range=False)
        except ValueError as exc:
            raise ValueError('Tangent point declination must be in [-90, 90] degrees') from exc
        self.covariance = _covariance(self.covariance, n, 'Epoch covariance', diagonal=True)
        for name in ('reference_al', 'fixed_signal', 'parallax_factor_radial'):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _array(value, (n,), name))
        if self.transit_id is not None:
            if np.shape(self.transit_id) != (n,):
                raise ValueError('Transit IDs must match the epoch observations')
            self.transit_id = np.array(self.transit_id, copy=True)
        if not isinstance(self.provenance, Mapping):
            raise ValueError('Epoch provenance must be a mapping')
        self.provenance = dict(self.provenance)
        self.calibration_terms()

    def calibration_terms(self):
        if self.calibration is None:
            return np.zeros(self.times.size), np.empty((self.times.size, 0))
        if (not isinstance(self.calibration, FrameCalibration)
                or self.calibration.design.shape[0] != self.times.size):
            raise ValueError('Frame calibration design must match the epoch observations')
        return self.calibration.design @ self.calibration.mean, self.calibration.factor


@dataclass
class CatalogueAstrometry:
    """Five-parameter Hipparcos estimator with its native covariance."""

    geometry: EpochAstrometry
    observed: np.ndarray
    covariance: np.ndarray
    operator: np.ndarray
    reference: np.ndarray
    provenance: dict

    def __post_init__(self):
        if not isinstance(self.geometry, EpochAstrometry) or self.geometry.reference_al is None:
            raise ValueError('Catalogue geometry requires the estimator reference AL path')
        self.observed = _array(self.observed, (5,), 'Hipparcos catalogue observations')
        self.reference = _array(self.reference, (5,), 'Hipparcos catalogue reference')
        self.operator = _array(self.operator, (5, self.geometry.times.size), 'Catalogue operator')
        if np.linalg.matrix_rank(self.operator) != 5:
            raise ValueError('Hipparcos catalogue operator must have rank five')
        self.covariance = _covariance(self.covariance, 5, 'Hipparcos catalogue covariance')
        if not isinstance(self.provenance, Mapping):
            raise ValueError('Catalogue provenance must be a mapping')
        self.provenance = dict(self.provenance)

    @property
    def angular_jitter_covariance(self):
        return self.operator @ self.operator.T


def reference_state(reference):
    fields = ('ra', 'dec', 'parallax', 'pmra', 'pmdec', 'radial_velocity', 'ref_epoch')
    if not isinstance(reference, Mapping):
        raise ValueError('Joint modelling requires an astrometry_reference mapping')
    try:
        state = np.asarray([reference[key] for key in fields], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Shared astrometry_reference requires ' + ', '.join(fields)) from exc
    if state.shape != (7,) or not physical_state_mask(state):
        raise ValueError('Invalid shared reference coordinates, parallax, motion or epoch')
    return state


def barycentric_state(reference, offsets, systemic_velocity):
    """Apply the existing reference-minus-offset convention to the shared state."""
    state = np.array(reference, copy=True)
    state[0] -= offsets[0] / (MAS_PER_DEG * np.cos(np.deg2rad(state[1])))
    state[1] -= offsets[1] / MAS_PER_DEG
    state[2:5] -= offsets[2:5]
    state[5] = systemic_velocity
    return state


def space_motion(state, times):
    """Rectilinear 3D space motion in units of distance at the state epoch."""
    ra, dec, parallax, pmra, pmdec, velocity, epoch = state
    radial, east, north = sky_basis(ra, dec)
    vector_velocity = (pmra * east + pmdec * north + velocity * parallax / AUYR_KMS * radial) / MAS_PER_RAD
    elapsed = (np.asarray(times) - epoch) / YEAR
    positions = radial + elapsed[:, None] * vector_velocity
    return positions, vector_velocity


def perspective_rv(states, times):
    """Rectilinear RV perspective motion for one state or a batch of states."""
    states = np.asarray(states)
    elapsed = (np.asarray(times) - states[..., 6, None]) / YEAR
    radial = states[..., 5, None] * states[..., 2, None] / (AUYR_KMS * MAS_PER_RAD)
    transverse = np.hypot(states[..., 3, None], states[..., 4, None]) / MAS_PER_RAD
    position = 1 + elapsed * radial
    # This norm remains stable near a passage through the reference origin.
    distance = np.hypot(position, elapsed * transverse)
    radial_velocity = (position * radial + elapsed * transverse**2) / distance
    return 1000 * (radial_velocity * MAS_PER_RAD / states[..., 2, None] * AUYR_KMS
                   - states[..., 5, None])


def kepler_coordinates(orbit, elapsed):
    period, _, phase, ecc, _, _, _ = orbit
    mean_anomaly = 2.0 * np.pi / period * elapsed + phase
    anomaly = kepler.solve(mean_anomaly, np.full(mean_anomaly.shape, ecc))
    root = np.sqrt(1.0 - ecc**2)
    cos_e, sin_e = np.cos(anomaly), np.sin(anomaly)
    return cos_e, sin_e, root


def orbital_rv(orbit, elapsed):
    """Conventional receding-positive reflex velocity, in m/s."""
    _, amplitude, _, ecc, omega, _, _ = orbit
    cos_e, sin_e, root = kepler_coordinates(orbit, elapsed)
    denom = 1 - ecc * cos_e
    return amplitude * ((cos_e - ecc) / denom * np.cos(omega)
                        - root * sin_e / denom * np.sin(omega) + ecc * np.cos(omega))


def companion_mass_and_axis(period, amplitude, eccentricity, inclination, stellar_mass):
    """Solve the two-body mass function; return relative axis (AU) and mass (Mjup)."""
    stellar_mass = np.asarray(stellar_mass) * SOLAR_MASS_KG
    seconds = np.asarray(period) * DAY_S
    velocity = amplitude * np.sqrt(1.0 - eccentricity**2) / np.sin(inclination)
    ratio = seconds * velocity**3 / (2 * np.pi * GRAVITATIONAL_CONSTANT * stellar_mass)
    # q^3/(1+q)^2 = ratio. Both asymptotic regimes are covered by this bracket.
    lower = np.zeros_like(ratio)
    upper = 4 * np.maximum(np.cbrt(ratio), ratio)
    for _ in range(55):
        q = (lower + upper) / 2
        below = q * (q / (1 + q))**2 < ratio
        lower = np.where(below, q, lower)
        upper = np.where(below, upper, q)
    mass = stellar_mass * (lower + upper) / 2
    axis = np.cbrt(GRAVITATIONAL_CONSTANT * (stellar_mass + mass) * seconds**2 / (2 * np.pi)**2)
    return axis / AU_M, mass / JUPITER_MASS_KG


def local_plane_coordinates(times, tangent_point, state, orbits=(), phase_epoch=0.0,
                            parallax_factor_radial=None, orbit_elapsed=None, orbit_grid=None):
    """Return east, north and apparent parallax in mas in the mission local plane."""
    times = np.asarray(times)
    frame = sky_basis(*tangent_point)
    radial, east, north = (np.einsum('...i,ji->...j', vector, frame)
                           for vector in sky_basis(*state[:2]))
    velocity = (state[3] * east + state[4] * north
                + state[5] * state[2] / AUYR_KMS * radial) / MAS_PER_RAD
    years = (times - state[6]) / YEAR
    position = [radial[coordinate] + years * velocity[coordinate] for coordinate in range(3)]
    elapsed = times - phase_epoch if orbit_elapsed is None else np.asarray(orbit_elapsed)
    for orbit in orbits:
        period, amplitude, _, ecc, omega, inc, node = orbit
        cos_e, sin_e, root = (kepler_coordinates(orbit, elapsed) if orbit_grid is None
                             else orbit_grid.coordinates(orbit))
        x, y = cos_e - ecc, root * sin_e
        u = np.cos(omega) * x - np.sin(omega) * y
        v = np.sin(omega) * x + np.cos(omega) * y
        # The same K and inclination set the angular displacement and the
        # mass function. The receding direction is positive (primary orbit).
        sin_inc, cos_inc, sin_node, cos_node = np.sin(inc), np.cos(inc), np.sin(node), np.cos(node)
        axis = amplitude * period * DAY_S * root / (2 * np.pi * sin_inc * AU_M)
        axis = axis * state[2] / MAS_PER_RAD
        reflex_east = u * sin_node + v * cos_node * cos_inc
        reflex_north = u * cos_node - v * sin_node * cos_inc
        reflex_radial = v * sin_inc
        for coordinate in range(3):
            position[coordinate] += axis * (reflex_east * east[coordinate]
                                            + reflex_north * north[coordinate]
                                            + reflex_radial * radial[coordinate])

    denominator = position[0]
    if parallax_factor_radial is not None:
        denominator += parallax_factor_radial * state[2] / MAS_PER_RAD
    denominator = np.where(denominator > 0, denominator, np.nan)
    ra = position[1] * MAS_PER_RAD / denominator
    dec = position[2] * MAS_PER_RAD / denominator
    parallax = state[2] / denominator
    return ra, dec, parallax


def predict_al(epochs, state, orbits=(), phase_epoch=0.0, orbit_elapsed=None, orbit_grid=None):
    """Project the propagated barycentre and primary's reflex displacement."""
    east, north, parallax = local_plane_coordinates(
        epochs.times, epochs.tangent_point, state, orbits, phase_epoch,
        parallax_factor_radial=epochs.parallax_factor_radial, orbit_elapsed=orbit_elapsed,
        orbit_grid=orbit_grid)
    along_scan = epochs.scan_ra * east + epochs.scan_dec * north + epochs.parallax_factor * parallax
    if epochs.reference_al is not None:
        along_scan -= epochs.reference_al
    if epochs.fixed_signal is not None:
        along_scan += epochs.fixed_signal
    return along_scan


class _TransitCovariance:
    """Exact grouped whitening for a diagonal baseline plus transit scatter."""

    def __init__(self, diagonal, transit_id, variance):
        self.diagonal = _array(diagonal, (len(transit_id),), 'Transit baseline variances')
        _, groups = np.unique(transit_id, return_inverse=True)
        self.order = np.argsort(groups, kind='stable')
        self.groups = groups[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.groups)) + 1]
        self.variance = variance

    @classmethod
    def from_epochs(cls, data):
        if data.covariance.ndim != 2 or data.transit_id is None:
            return None
        if not np.all(data.transit_id == data.transit_id):
            return None
        scatter = data.provenance.get('fixed_transit_jitter_mas', 0.)
        if not np.isscalar(scatter):
            return None
        try:
            variance = float(scatter)**2
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(variance) or float(scatter) <= 0:
            return None
        diagonal = (data.metadata.get('transit_covariance_diagonal')
                    if isinstance(data.metadata, Mapping) else None)
        if diagonal is None:
            # Portable inputs need not retain the loader's optional metadata.
            diagonal = data.covariance.diagonal() - variance
        try:
            diagonal = np.asarray(diagonal, dtype=float)
        except (TypeError, ValueError):
            return None
        if (diagonal.shape != data.observed.shape or not np.isfinite(diagonal).all()
                or (diagonal <= 0).any()):
            return None
        expected = variance * (data.transit_id[:, None] == data.transit_id[None, :])
        expected[np.diag_indices_from(expected)] += diagonal
        # Epoch objects can be replaced or edited after loading. A stale hint
        # must never discard supplied correlations or change the likelihood.
        if not np.array_equal(expected, data.covariance):
            return None
        try:
            return cls(diagonal, data.transit_id, variance)
        except (TypeError, ValueError):
            return None

    def whiten(self, residual, covariance, calibration, scale):
        """Whiten scalar or batched inputs without forming dense covariance.

        ``covariance`` is the effective diagonal before common-mode scatter.
        Calibration factors retain their independent, unscaled Gaussian prior.
        """
        scalar = residual.ndim == 1
        residual, covariance = np.atleast_2d(residual), np.atleast_2d(covariance)
        scale = np.broadcast_to(scale, (len(residual),))
        diagonal = covariance[:, self.order]
        inverse_sigma = 1 / np.sqrt(diagonal)
        rhs = np.concatenate((residual[:, self.order, None],
                              np.broadcast_to(calibration[self.order],
                                              (len(residual),) + calibration.shape)), axis=2)
        whitened = rhs * inverse_sigma[:, :, None]
        sums = np.add.reduceat(inverse_sigma**2, self.starts, axis=1)
        variance = scale**2 * self.variance
        root = np.sqrt(1 + variance[:, None] * sums)
        # Stable form of (1 / sqrt(1 + variance * sums) - 1) / sums.
        correction = -variance[:, None] / (root * (1 + root))
        projection = np.add.reduceat(inverse_sigma[:, :, None] * whitened,
                                     self.starts, axis=1)
        whitened += (correction[:, self.groups, None] * inverse_sigma[:, :, None]
                     * projection[:, self.groups])
        logdet = (np.log(diagonal).sum(axis=1)
                  + np.log1p(variance[:, None] * sums).sum(axis=1))
        result = whitened[:, :, 0], whitened[:, :, 1:], logdet
        return tuple(value[0] for value in result) if scalar else result


def _gaussian(residual, covariance, calibration, transit_covariance=None, scale=None):
    """Integrate a normalized Gaussian calibration prior using its low-rank factor."""
    if transit_covariance is not None:
        whitened, factor, logdet = transit_covariance.whiten(residual, covariance, calibration, scale)
    elif covariance.ndim == 1:
        sigma = np.sqrt(covariance)
        whitened = residual / sigma
        factor = calibration / sigma[:, None]
        logdet = np.log(covariance).sum()
    else:
        lower = cholesky(covariance, lower=True, check_finite=False)
        whitened = solve_triangular(lower, residual, lower=True, check_finite=False)
        factor = solve_triangular(lower, calibration, lower=True, check_finite=False)
        logdet = 2.0 * np.log(lower.diagonal()).sum()
    if factor.shape[1]:
        lower = cholesky(np.eye(factor.shape[1]) + factor.T @ factor, lower=True)
        projection = solve_triangular(lower, factor.T @ whitened, lower=True)
        correction = solve_triangular(lower.T, projection)
        # This square-norm form avoids cancellation with a broad prior.
        difference = whitened - factor @ correction
        chi2 = difference @ difference + correction @ correction
        logdet += 2.0 * np.log(lower.diagonal()).sum()
    else:
        chi2 = whitened @ whitened
    return float(-0.5 * (chi2 + logdet + residual.size * LOG_2PI)), float(chi2)


class _AstrometricTerm:
    def __init__(self, data, phase_epoch=0.0, orbit_time_scale='tcb'):
        self.data = data
        self.geometry = data.geometry if isinstance(data, CatalogueAstrometry) else data
        self.orbit_elapsed = elapsed_in_scale(self.geometry.times, phase_epoch,
                                             orbit_time_scale)
        mean, factor = self.geometry.calibration_terms()
        self.transit_covariance = None
        if isinstance(data, CatalogueAstrometry):
            self.calibration_mean = data.operator @ mean
            self.calibration_factor = data.operator @ factor
            self.jitter_kernel = data.angular_jitter_covariance
        else:
            self.calibration_mean, self.calibration_factor = mean, factor
            binning = data.metadata.get('transit_binning', {})
            factors = binning.get('jitter_variance_factors', np.ones(data.times.size))
            factors = _array(factors, (data.times.size,), 'CCD jitter variance factors')
            if (factors <= 0).any():
                raise ValueError('CCD jitter variance factors must be positive')
            self.jitter_kernel = factors if data.covariance.ndim == 1 else np.diag(factors)
            self.transit_covariance = _TransitCovariance.from_epochs(data)

    def evaluate(self, state, orbits, phase_epoch, jitter, scale, diagnostics, orbit_elapsed=None):
        failure = None
        predicted = np.full_like(self.data.observed, np.nan)
        chi2, loglike = np.inf, -np.inf
        transit_covariance = getattr(self, 'transit_covariance', None)
        with np.errstate(over='ignore', invalid='ignore'):
            covariance = (scale**2 * transit_covariance.diagonal + jitter**2
                          if transit_covariance is not None else
                          scale**2 * self.data.covariance + jitter**2 * self.jitter_kernel)
            transit_finite = (transit_covariance is None
                              or np.isfinite(scale**2 * transit_covariance.variance))
        if state is None or not np.isfinite(jitter) or jitter < 0 or not np.isfinite(scale) or scale <= 0:
            failure = 'Invalid physical state or astrometric noise parameters'
        else:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                predicted = predict_al(self.geometry, state, orbits, phase_epoch,
                                       orbit_elapsed=orbit_elapsed,
                                       orbit_grid=getattr(self, 'transit_orbit_grid', None))
                if isinstance(self.data, CatalogueAstrometry):
                    predicted = self.data.reference + self.data.operator @ predicted
                predicted += self.calibration_mean
            if (np.isfinite(predicted).all() and np.isfinite(covariance).all() and transit_finite
                    and np.all(covariance.diagonal() > 0 if covariance.ndim == 2 else covariance > 0)):
                try:
                    loglike, chi2 = _gaussian(self.data.observed - predicted, covariance,
                                             self.calibration_factor, transit_covariance, scale)
                except (np.linalg.LinAlgError, ValueError):
                    failure = 'Astrometric covariance factorisation failed'
            else:
                failure = 'Nonfinite prediction or invalid astrometric covariance'
        if diagnostics:
            if transit_covariance is not None:
                with np.errstate(over='ignore', invalid='ignore'):
                    covariance = scale**2 * self.data.covariance + jitter**2 * self.jitter_kernel
            effective = covariance.copy()
            if self.calibration_factor.shape[1]:
                if effective.ndim == 1:
                    effective = np.diag(effective)
                effective += self.calibration_factor @ self.calibration_factor.T
            return {'loglike': loglike, 'chi2': chi2, 'ndata': predicted.size,
                    'residuals': self.data.observed - predicted, 'prediction': predicted,
                    'covariance': effective,
                    'variance': effective if effective.ndim == 1 else effective.diagonal(),
                    'jitter_mas': float(jitter), 'error_scale': float(scale), 'failure': failure}
        return loglike

    def describe(self):
        digest = sha256(self.data.observed.tobytes())
        for values in (self.geometry.times, self.geometry.scan_ra, self.geometry.scan_dec,
                       self.geometry.parallax_factor, self.geometry.reference_al):
            if values is not None:
                digest.update(values.tobytes())
        calibration = self.geometry.calibration
        return {'ndata': self.data.observed.size, 'observation_hash': digest.hexdigest(),
                'provenance': self.data.provenance,
                'frame_calibration': ({'provenance': calibration.provenance,
                                       'coefficient_mean': calibration.mean.tolist(),
                                       'coefficient_covariance': calibration.covariance.tolist()}
                                      if calibration else None)}


class JointAstrometry:
    """Bind shared state and mission terms to expanded EMPEROR parameter indices."""

    orbit_transforms = ()  # Existing saved models used direct coordinates.

    def __init__(self, datasets, reference, phase_epoch, offset_slice, velocity_index,
                 noise_indices, orbit_slices, orbit_time_scale='tcb'):
        validate_time_scale(orbit_time_scale)
        self.orbit_time_scale = orbit_time_scale
        self.terms = {name: _AstrometricTerm(data, phase_epoch, orbit_time_scale)
                      for name, data in datasets.items()}
        self.reference = reference
        self.phase_epoch = phase_epoch
        self.offset_slice = offset_slice
        self.velocity_index = velocity_index
        self.noise_indices = noise_indices
        self.orbit_slices = orbit_slices
        self._rv_time_cache = None

    def state(self, theta):
        return barycentric_state(self.reference, theta[self.offset_slice], theta[self.velocity_index])

    def orbits(self, theta):
        if self.orbit_transforms:
            from ..param_repo import physical_orbit_parameters
            theta = physical_orbit_parameters(theta, self.orbit_transforms)
        return [theta[..., s] for s in self.orbit_slices]

    def components(self, theta, diagnostics=False):
        state = self.state(theta)
        orbits = self.orbits(theta)
        if not physical_state_mask(state) or any(not physical_orbit_mask(orbit) for orbit in orbits):
            state = None
        return {name: term.evaluate(state, orbits, self.phase_epoch,
                                    *theta[list(self.noise_indices[name])], diagnostics,
                                    orbit_elapsed=term.orbit_elapsed)
                for name, term in self.terms.items()}

    def rv_barycentric(self, theta, elapsed):
        state = self.state(theta)
        return perspective_rv(state, self.rv_native_times(elapsed))

    def rv_native_times(self, elapsed):
        """TCB trajectory times; convert once per RV evaluation grid, not per sample."""
        elapsed = np.asarray(elapsed, dtype=float)
        cached = self._rv_time_cache
        if cached is not None and np.array_equal(elapsed, cached[0]):
            return cached[1]
        from astropy.time import Time
        times = Time(self.phase_epoch, elapsed, format='jd', scale=self.orbit_time_scale).tcb.jd
        self._rv_time_cache = (elapsed.copy(), times)
        return times


def select_datasets(mode, inputs):
    mode = validate_astrometry_mode(mode)
    expected = astrometry_input_keys(mode)
    if not isinstance(inputs, Mapping) or set(inputs) != expected:
        raise ValueError(f'astrometry_mode={mode} requires inputs {sorted(expected)} and no other astrometry')
    gaia = inputs['gaia']
    if not isinstance(gaia, EpochAstrometry):
        raise ValueError('Joint modelling requires Gaia DR4 epoch astrometry')
    if gaia.provenance.get('release') != 'DR4':
        raise ValueError('Gaia epoch data must declare release DR4')
    if gaia.reference_al is not None:
        raise ValueError('Gaia DR4 epoch inputs must use archive local-plane along-scan positions')
    if mode == 'GDR4_ONLY':
        return dict(zip(MODES[mode], (gaia,)))
    hip = inputs['hipparcos']
    if mode == 'GDR4_HCAT':
        if not isinstance(hip, CatalogueAstrometry):
            raise ValueError('Catalogue mode requires a recalibrated Hipparcos catalogue with its fixed operator')
        if hip.provenance.get('reduction') != 'Hip2_recalibrated':
            raise ValueError('GDR4_HCAT requires a BMB23 recalibrated Hipparcos catalogue')
    elif (not isinstance(hip, EpochAstrometry) or hip.reference_al is None
          or not hip.provenance.get('recalibrated')):
        raise ValueError('IAD mode requires recalibrated Hipparcos-2 epochs with their reference path')
    return dict(zip(MODES[mode], (gaia, hip)))


def rv_elapsed_tcb(shifted, origin, scale):
    """Map RV BJD to Gaia's TCB axis, preserving precision around the phase epoch."""
    if scale == 'tcb':
        return shifted, origin
    if scale != 'tdb':
        raise ValueError("rv_time_scale must be 'tdb' or 'tcb' for barycentric RV times")
    from astropy.time import Time
    times = Time(origin, shifted, format='jd', scale='tdb').tcb
    reference = Time(origin, format='jd', scale='tdb').tcb
    return (times - reference).to_value('day'), float(reference.jd)


def validate_time_scale(scale):
    if scale not in ('tdb', 'tcb'):
        raise ValueError("rv_time_scale must be 'tdb' or 'tcb' for barycentric RV times")


def elapsed_in_scale(times, origin, scale, input_scale='tcb'):
    """Native observation dates relative to an origin in the orbital clock.

    Keep native catalogue/space-motion times untouched. Astropy's two-part JD
    subtraction avoids losing precision by first forming a converted float JD.
    """
    validate_time_scale(scale)
    if input_scale == scale:
        return np.asarray(times, dtype=float) - origin
    from astropy.time import Time
    converted = getattr(Time(times, format='jd', scale=input_scale), scale)
    return (converted - Time(origin, format='jd', scale=scale)).to_value('day')
