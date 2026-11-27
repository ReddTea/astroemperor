"""NumPy RV models with leading point and trailing observation axes."""

import kepler
import numpy as np


def keplerian(parameters, times, parameterisation):
    """All eight RV parameterisations, including astrometric RV companions."""
    period, amplitude, phase, eccentricity, longitude = parameters[:, :5].T
    if parameterisation in (2, 6, 7):
        period = np.exp(period)
    if parameterisation == 2:
        amp_sin, amp_cos = amplitude, phase
        amplitude = amp_sin**2 + amp_cos**2
        phase = np.arccos(amp_cos / np.sqrt(amplitude))
        phase = np.where(amp_sin < 0, 2 * np.pi - phase, phase)
    if parameterisation in (1, 2, 4, 7):
        sine, cosine = eccentricity, longitude
        eccentricity = sine**2 + cosine**2
        threshold = 1e-6 if parameterisation in (1, 7) else 1e-5
        circular = eccentricity < threshold
        longitude = np.arccos(np.clip(
            cosine / np.sqrt(np.where(circular, 1., eccentricity)), -1., 1.))
        longitude = np.where(sine < 0, 2 * np.pi - longitude, longitude)
        longitude = np.where(circular, 0., longitude)
    mean_anomaly = 2 * np.pi / period[:, None]
    if parameterisation in (3, 4):
        mean_anomaly = mean_anomaly * (times - phase[:, None])
    else:
        mean_anomaly = mean_anomaly * times + phase[:, None]
    eccentric_anomaly = kepler.solve(mean_anomaly, eccentricity[:, None])
    true_anomaly = 2 * np.arctan(
        np.sqrt((1 + eccentricity) / (1 - eccentricity))[:, None]
        * np.tan(eccentric_anomaly / 2))
    return amplitude[:, None] * (
        np.cos(true_anomaly + longitude[:, None])
        + (eccentricity * np.cos(longitude))[:, None])


class RVModel:
    """Evaluate the generated scalar model's ordered blocks on whole batches.

    ``blocks`` stores (type, parameter slice, options) tuples. Fixed values are
    restored on the parameter axis, never on the point axis.
    """
    def __init__(self, times, errors, flags, blocks, fixed, activity=(), orbital=None,
                 barycentric=None, physical_times=None):
        self.times = np.asarray(times)
        self.errors = np.asarray(errors)
        self.flags = np.asarray(flags)
        self.blocks = blocks
        self.fixed = np.asarray(fixed, dtype=object)
        self.free = self.fixed == None
        self.nfree = int(np.sum(self.free))
        self.fixed_values = self.fixed[~self.free].astype(float)
        self.error_variance = self.errors**2
        self.masks = {flag: self.flags == flag for flag in np.unique(self.flags)}
        self.activity = np.asarray(activity)
        self.orbital = orbital
        self.barycentric = barycentric
        self.physical_times = self.times if physical_times is None else np.asarray(physical_times)

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim != 2:
            raise ValueError('RVModel expects (npoints, ndim) parameters')
        if theta.shape[1] == self.nfree and self.nfree != len(self.fixed):
            full = np.empty((len(theta), len(self.fixed)))
            full[:, self.free] = theta
            full[:, ~self.free] = self.fixed_values
            theta = full
        elif theta.shape[1] != len(self.fixed):
            raise ValueError('Incorrect number of RV model parameters')
        shape = (len(theta), len(self.times))
        prediction = np.zeros(shape)
        if self.barycentric is not None:
            prediction += self.barycentric(theta, self.physical_times)
        variance = np.broadcast_to(self.error_variance, shape).copy()
        for kind, indices, option in self.blocks:
            parameters = theta[:, indices]
            if kind == 'Keplerian':
                prediction += (keplerian(parameters, self.times, option) if self.orbital is None
                               else self.orbital(parameters, self.physical_times))
            elif kind in ('Offset', 'Jitter'):
                for instrument in range(parameters.shape[1]):
                    term = parameters[:, instrument, None]
                    mask = self.masks.get(instrument + 1, False)
                    if kind == 'Offset':
                        prediction += term * mask
                    else:
                        variance += term**2 * mask
            elif kind == 'Acceleration':
                times = self.times / (365.25 if option == 'year' else 1.)
                elapsed = times - times[0]
                # Horner's rule, with zero constant term as in acc.model.
                polynomial = np.zeros(shape)
                for coefficient in parameters.T:
                    polynomial = polynomial * elapsed + coefficient[:, None]
                prediction += polynomial * elapsed
            elif kind == 'Sinusoid':
                period, amplitude, phase = parameters.T[:, :, None]
                prediction += amplitude * np.cos(2 * np.pi / period * self.times + phase)
            elif kind == 'MagneticCycle':
                period, amp1, amp2, phase1, phase2 = parameters.T[:, :, None]
                prediction += (amp1 * np.cos(np.pi / period * self.times + phase1)
                               + amp2 * np.cos(2 * np.pi / period * self.times + phase2))
            elif kind == 'StellarActivity':
                prediction += parameters @ self.activity
            elif kind == 'MOAV':
                # Global MA is recursive in time, but independent across points.
                residuals = option[1] - prediction
                for i in range(len(self.times)):
                    for lag in range(option[0]):
                        if i > lag:
                            previous = i - 1 - lag
                            term = (parameters[:, 2 * lag]
                                    * np.exp(-abs(self.times[i] - self.times[previous])
                                             / parameters[:, 2 * lag + 1])
                                    * residuals[:, previous])
                            prediction[:, i] += term
                            residuals[:, i] -= term
        return prediction, variance
