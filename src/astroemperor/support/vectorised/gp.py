"""Batched celerite likelihoods, with a sequential observation recurrence.

Only the small semiseparable state is carried between observations. Independent
parameter vectors share NumPy operations; they never share a mutable GP object.
The coefficient conventions and SHO regularisation match celerite2.terms.
"""

import numpy as np


def _real(a, c):
    zero = np.zeros_like(a)
    return a, zero, zero + 1, zero, c, zero


def _complex(a, b, c, d):
    zero = np.zeros_like(a)
    one = zero + 1
    return tuple(np.stack(pair, axis=1) for pair in
                 ((a, -b), (b, a), (one, zero), (zero, one), (c, c), (d, d)))


def _sho(parameters):
    w = parameters['w0'] if 'w0' in parameters else 2 * np.pi / parameters['rho']
    q = parameters['Q'] if 'Q' in parameters else .5 * w * parameters['tau']
    a = (parameters['S0'] * w * q if 'S0' in parameters else parameters['sigma']**2)
    eps = parameters.get('eps', 1e-5)
    under = q >= .5
    f = np.sqrt(np.maximum(np.abs(4 * q**2 - 1), eps))
    c = .5 * w / q
    # Both damping regimes have rank two. Select coefficients per walker rather
    # than adding unused real/complex columns when a batch straddles Q=1/2.
    zero = np.zeros_like(a)
    one = zero + 1
    return tuple(np.stack(pair, axis=1) for pair in (
        (np.where(under, a, .5 * a * (1 + 1 / f)),
         np.where(under, -a / f, .5 * a * (1 - 1 / f))),
        (np.where(under, a / f, zero), np.where(under, a, zero)),
        (one, np.where(under, zero, one)),
        (zero, np.where(under, one, zero)),
        (np.where(under, c, c * (1 - f)), np.where(under, c, c * (1 + f))),
        (np.where(under, c * f, zero), np.where(under, c * f, zero)),
    ))


class Kernel:
    """Array coefficients for the additive kernels supported by EMPEROR."""

    @staticmethod
    def supports(specification):
        terms, parameters = specification.get('terms', []), specification.get('params', [])
        if not terms or len(terms) != len(parameters):
            return False
        for name, params in zip(terms, parameters):
            keys = set(params)
            if name == 'SHOTerm':
                if (len(keys & {'w0', 'rho'}) != 1 or len(keys & {'Q', 'tau'}) != 1
                        or len(keys & {'S0', 'sigma'}) != 1
                        or keys - {'w0', 'rho', 'Q', 'tau', 'S0', 'sigma', 'eps'}):
                    return False
            elif keys != {'RealTerm': {'a', 'c'},
                          'Matern32Term': {'sigma', 'rho'},
                          'RotationTerm': {'period', 'sigma', 'Q0', 'dQ', 'f'},
                          'GonzRotationTerm': {'rho', 'tau', 'A1', 'A2'}}.get(name):
                return False
        # EMPEROR's special Gonz kernel consumes the whole GP block.
        return 'GonzRotationTerm' not in terms or terms == ['GonzRotationTerm']

    def __init__(self, specification, indices):
        if not self.supports(specification):
            raise ValueError('Unsupported batch GP kernel specification')
        self.specification = specification
        self.indices = indices

    def coefficients(self, theta):
        parameters = theta[:, self.indices]
        parts = []
        offset = 0
        for name, specification in zip(self.specification['terms'], self.specification['params']):
            p = {}
            for key, value in specification.items():
                p[key] = (parameters[:, offset] if value is None
                          else np.full(len(theta), value, dtype=float))
                offset += 1
            if name == 'RealTerm':
                parts.append(tuple(x[:, None] for x in _real(p['a'], p['c'])))
            elif name == 'SHOTerm':
                parts.append(_sho(p))
            elif name == 'Matern32Term':
                w = np.sqrt(3) / p['rho']
                parts.append(_complex(p['sigma']**2, p['sigma']**2 * w / .01,
                                      w, np.full(len(theta), .01)))
            elif name == 'RotationTerm':
                amp = p['sigma']**2 / (1 + p['f'])
                for q, factor, a in ((.5 + p['Q0'] + p['dQ'], 4, amp),
                                     (.5 + p['Q0'], 8, p['f'] * amp)):
                    w = factor * np.pi * q / (p['period'] * np.sqrt(4 * q**2 - 1))
                    parts.append(_sho({'w0': w, 'Q': q, 'S0': a / (w * q)}))
            else:  # Same two SHO terms as Simulation._write_kernel_spe.
                for rho, a in ((p['rho'], p['A1']), (.5 * p['rho'], p['A2'])):
                    parts.append(_sho({'rho': rho, 'tau': p['tau'], 'S0': a}))
        return tuple(np.concatenate(columns, axis=1) for columns in zip(*parts))


def _matrices(times, coefficients):
    uc, us, vc, vs, decay, frequency = coefficients
    phase = times[None, :, None] * frequency[:, None, :]
    cosine, sine = np.cos(phase), np.sin(phase)
    u = uc[:, None, :] * cosine + us[:, None, :] * sine
    v = vc[:, None, :] * cosine + vs[:, None, :] * sine
    return decay, np.sum(uc * vc, axis=1), u, v


def compiled_loglike(times, residual, variance, coefficients):
    """Batch matrix construction, then use celerite2's compiled point solves.

    For the small per-temperature batches submitted by reddemcee, these C++
    recurrences beat a NumPy loop over observations. No Term/GP objects are
    constructed per point. This remains a loop over points, not a batched solver.
    """
    from celerite2 import driver

    decay, diagonal, u, v = _matrices(times, coefficients)
    a = np.ascontiguousarray(variance + diagonal[:, None])
    residual = np.ascontiguousarray(residual)
    valid = (np.isfinite(a).all(axis=1) & np.isfinite(residual).all(axis=1)
             & np.isfinite(u).all(axis=(1, 2)) & np.isfinite(v).all(axis=(1, 2))
             & np.isfinite(decay).all(axis=1) & (decay >= 0).all(axis=1)
             & (variance >= 0).all(axis=1))
    values = np.full(len(a), -np.inf)
    for i in np.flatnonzero(valid):
        try:
            pivot, weight = driver.factor(times, decay[i], a[i], u[i], v[i], a[i], v[i])
        except driver.LinAlgError:
            continue
        z = residual[i, :, None].copy()
        driver.solve_lower(times, decay[i], u[i], weight, z, z)
        value = -.5 * (np.sum(z[:, 0]**2 / pivot) + np.log(pivot).sum()
                       + len(times) * np.log(2 * np.pi))
        if np.isfinite(value):
            values[i] = value
    return values


def semiseparable_loglike(times, residual, variance, coefficients):
    """LDL factorisation and forward solve, broadcasting over parameter points.

    For B points, N observations and semiseparable rank J, this costs O(B N J²)
    work and O(B N J + B J²) storage. A bad pivot invalidates only its own point.
    """
    decay, diagonal, u, v = _matrices(times, coefficients)
    batch, rank = decay.shape
    state = np.zeros((batch, rank, rank))
    forward = np.zeros((batch, rank))
    value = np.zeros(batch)
    valid = (np.isfinite(residual).all(axis=1) & np.isfinite(variance).all(axis=1)
             & (variance >= 0).all(axis=1) & np.isfinite(u).all(axis=(1, 2))
             & np.isfinite(v).all(axis=(1, 2)) & np.isfinite(decay).all(axis=1)
             & (decay >= 0).all(axis=1))
    for i in range(len(times)):
        if i:
            propagation = np.exp(-(times[i] - times[i - 1]) * decay)
            state *= propagation[:, :, None] * propagation[:, None, :]
            forward *= propagation
        su = np.einsum('bij,bj->bi', state, u[:, i])
        pivot = variance[:, i] + diagonal - np.sum(u[:, i] * su, axis=1)
        valid &= np.isfinite(pivot) & (pivot > 0)
        pivot = np.where(valid, pivot, 1.)
        weight = np.where(valid[:, None], (v[:, i] - su) / pivot[:, None], 0.)
        innovation = np.where(valid, residual[:, i] - np.sum(u[:, i] * forward, axis=1), 0.)
        value += np.log(pivot) + innovation**2 / pivot
        state += pivot[:, None, None] * weight[:, :, None] * weight[:, None, :]
        forward += weight * innovation[:, None]
    value = -.5 * (value + len(times) * np.log(2 * np.pi))
    return np.where(valid & np.isfinite(value), value, -np.inf)


class GPLikelihood:
    """A chunked batch likelihood retaining the scalar celerite entry point."""

    def __init__(self, scalar, model, observations, kernel, astrometry=None, chunk_size=1024,
                 solver='celerite'):
        if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
            raise ValueError('GP chunk_size must be a positive integer')
        self.scalar = scalar
        self.model = model
        self.observations = np.asarray(observations, dtype=float)
        self.kernel = kernel
        self.astrometry = astrometry
        self.chunk_size = int(chunk_size)
        if solver not in ('celerite', 'numpy'):
            raise ValueError("GP solver must be 'celerite' or 'numpy'")
        self.solver = {'celerite': compiled_loglike, 'numpy': semiseparable_loglike}[solver]
        if not np.isfinite(model.times).all() or (np.diff(model.times) < 0).any():
            raise ValueError('GP observation times must be finite and sorted')

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return self.scalar(theta)
        if theta.ndim != 2:
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        if theta.shape[1] not in (self.model.nfree, len(self.model.fixed)):
            raise ValueError('Incorrect number of GP model parameters')
        result = np.empty(len(theta))
        for start in range(0, len(theta), self.chunk_size):
            part = theta[start:start + self.chunk_size]
            if part.shape[1] != len(self.model.fixed):
                full = np.empty((len(part), len(self.model.fixed)))
                full[:, self.model.free] = part
                full[:, ~self.model.free] = self.model.fixed_values
            else:
                full = part
            with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                prediction, variance = self.model(full)
                values = self.solver(self.model.times, self.observations - prediction,
                                     variance, self.kernel.coefficients(full))
            values = np.where(np.isfinite(full).all(axis=1), values, -np.inf)
            if self.astrometry is not None:
                values += self.astrometry(part)
            result[start:start + len(part)] = np.where(np.isfinite(values), values, -np.inf)
        return result
