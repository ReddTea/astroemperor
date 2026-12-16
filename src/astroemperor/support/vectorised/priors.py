"""Array priors with the same densities and block ordering as scalar scripts."""

from functools import wraps

import numpy as np

from ...param_repo import ParameterLayout
from scipy.stats import beta as beta_distribution

from ...math_utils import cps


def log_prior(name, values, limits, args, mixtures):
    """Evaluate one parameter's prior on all active points.

    Jeffreys deliberately keeps the existing scalar implementation's uniform
    density; LogUniform is the explicitly logarithmic prior in this package.
    Gaussian mixtures are scored together, only for values inside their bounds.
    """
    values = np.asarray(values, dtype=float)
    if name == 'Fixed':
        return np.zeros_like(values)
    low, high = limits
    inside = (low <= values) & (values <= high)
    result = np.full(values.shape, -np.inf)
    if name == 'LogUniform':
        inside &= (0 < low) & (low < high)
    selected = values[inside]
    if not selected.size:
        return result
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if name == 'Uniform':
            density = args
        elif name == 'Jeffreys':
            density = np.log(1 / (high - low))
        elif name == 'LogUniform':
            density = -np.log(selected) - np.log(np.log(high) - np.log(low))
        elif name == 'Normal':
            mean, sigma, log_normalisation = args
            density = (-0.5 * ((selected - mean) / sigma)**2
                       - np.log(sigma * np.sqrt(2 * np.pi)) - log_normalisation)
        elif name == 'Beta':
            # Use pdf then log, as scalar Beta does, including its boundaries.
            density = np.log(beta_distribution.pdf(selected, args[0], args[1]))
        elif name == 'Isotropic':
            density = np.log(0.5 * np.sin(selected)) - args
        elif name == 'GaussianMixture':
            density = mixtures[args[0]].score_samples(selected[:, None])
        else:
            raise ValueError(f'Unknown vectorised prior {name!r}')
    result[inside] = density
    return result


def hill_coordinates(theta, block_length, nplanets, parameterisation):
    """Extract (period, amplitude, eccentricity) with shape (points, 3, planets)."""
    period = theta[:, 0:block_length * nplanets:block_length]
    amplitude = theta[:, 1:block_length * nplanets:block_length]
    eccentricity = theta[:, 3:block_length * nplanets:block_length]
    if parameterisation in (2, 6, 7):
        period = np.exp(period)
    if parameterisation == 2:
        amplitude = amplitude**2 + theta[:, 2:block_length * nplanets:block_length]**2
    if parameterisation in (1, 2, 4, 7):
        eccentricity = eccentricity**2 + theta[:, 4:block_length * nplanets:block_length]**2
    return np.stack((period, amplitude, eccentricity), axis=1)


def hill_prior(coordinates, args):
    """Evaluate Hill stability across points, retaining the scalar criterion."""
    _, starmass = args
    periods, amplitudes, eccentricities = np.moveaxis(coordinates, 1, 0)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        gamma = np.sqrt(1 - eccentricities)
        axes, masses = cps(periods, amplitudes, eccentricities, starmass)
        order = np.argsort(axes, axis=1)
        axes = np.take_along_axis(axes, order, axis=1)
        masses = np.take_along_axis(masses, order, axis=1)
        mass = starmass * 1047.56 + masses.sum(axis=1)
        mu = masses / mass[:, None]
        alpha = mu[:, :-1] + mu[:, 1:]
        delta = np.sqrt(axes[:, 1:] / axes[:, :-1])
        # The reference scalar implementation leaves gamma in input order.
        # Preserve that convention rather than changing the scientific prior.
        lhs = (alpha**-3 * (mu[:, :-1] + mu[:, 1:] / delta**2)
               * (mu[:, :-1] * gamma[:, :-1]
                  + mu[:, 1:] * gamma[:, 1:] * delta)**2)
        rhs = 1 + (3. / alpha)**(4. / 3) * (mu[:, :-1] * mu[:, 1:])
    return np.where(np.all(lhs > rhs, axis=1), 0., -np.inf)


def _gaussian_box_terms(blocks):
    """Precompute independent bounded uniforms, normals and inclinations."""
    indices, lower, upper, normal_indices, means, sigmas, constants = [], [], [], [], [], [], []
    inclinations = []
    for ordinary, derived in blocks:
        if derived:
            return None
        for name, index, limits, args in ordinary:
            if name not in ('Uniform', 'Normal', 'Isotropic') or not np.isfinite(limits).all():
                return None
            if name == 'Uniform':
                if not np.isfinite(args):
                    return None
                constants.append(args)
            elif name == 'Isotropic':
                if not np.isfinite(args) or not 0 <= limits[0] <= limits[1] <= np.pi:
                    return None
                inclinations.append(index)
                constants.append(-args)
            else:
                mean, sigma, logz = args
                if not np.isfinite(args).all() or sigma <= 0:
                    return None
                normal_indices.append(index)
                means.append(mean)
                sigmas.append(sigma)
                constants.append(-np.log(sigma * np.sqrt(2 * np.pi)) - logz)
            indices.append(index)
            lower.append(limits[0])
            upper.append(limits[1])
    return (np.asarray(indices, dtype=int), np.asarray(lower), np.asarray(upper),
            np.asarray(normal_indices, dtype=int), np.asarray(means),
            np.asarray(sigmas), float(sum(constants)), inclinations)


def vectorised_prior(scalar, blocks, fixed, mixtures):
    """Compile scalar block metadata into a prior with no per-point Python loop.

    Each block contains ordinary terms and derived terms. A term is
    (name, source, limits, args); sources are full-vector indices for ordinary
    terms, pairs of squared components or orbital metadata for derived terms.
    Block-level rejection follows the scalar generated prior's ordering.
    """
    layout = ParameterLayout(fixed)
    gaussian_box = _gaussian_box_terms(blocks)

    @wraps(scalar)
    def evaluate(theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return scalar(theta)
        if theta.ndim != 2:
            raise ValueError(f'Expected (npoints, {layout.nfree}) free parameters')
        theta = layout.expand(theta, allow_full=False)
        if gaussian_box is not None:
            indices, lower, upper, normal_indices, means, sigmas, constant, inclinations = gaussian_box
            parameters = theta[:, indices]
            inside = ((lower <= parameters) & (parameters <= upper)).all(axis=1)
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                values = constant - 0.5 * np.sum(
                    ((theta[:, normal_indices] - means) / sigmas)**2, axis=1)
                for index in inclinations:
                    values += np.log(0.5 * np.sin(theta[:, index]))
            return np.where(inside, values, -np.inf)
        result = np.zeros(len(theta))
        active = np.ones(len(theta), dtype=bool)
        for ordinary, derived in blocks:
            for name, index, limits, args in ordinary:
                result[active] += log_prior(name, theta[active, index], limits, args, mixtures)
            active &= result != -np.inf
            if not active.any():
                return result
            for name, source, limits, args in derived:
                selected = theta[active]
                if name == 'Hill':
                    contribution = hill_prior(hill_coordinates(selected, *source), args)
                else:
                    values = selected[:, source[0]]**2 + selected[:, source[1]]**2
                    contribution = log_prior(name, values, limits, args, mixtures)
                result[active] += contribution
        return result
    return evaluate
