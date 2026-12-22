import numpy as np
from .globals import AU_METRES, GRAVITATIONAL_CONSTANT, SOLAR_MASS_KG, SECONDS_PER_DAY

def find_confidence_intervals(sigma):
    from scipy.stats import norm
    if sigma <= 0:
        raise ValueError('sigma must be greater than 0')
    
    p = np.diff(norm.cdf([-sigma, sigma]))[0]
    return np.array([1-p, p]) * 100


def delinearize(x, y):
    A = x**2 + y**2
    B = np.arccos(y / (A ** 0.5)) if A != 0 else 0
    if x < 0:
        B = 2 * np.pi - B
    return np.array([A, B])


def adelinearize(s, c):
    # x sine, y cosine
    A = s**2 + c**2
    # A circular sample must not zero all the other posterior longitudes.
    B = np.where(A == 0, 0., np.arctan2(s, c) % (2 * np.pi))

    #where is slower
    #B = np.where(x>0, np.arccos(y / (A ** 0.5)), 2 * np.pi - np.arccos(y[x<0] / (A[x<0] ** 0.5)))
    return np.array([A, B])


def cps(pers, amps, eccs, starmass, dM=None, *, rng=None):
    #sma, minmass = np.zeros(kplanets), np.zeros(kplanets)
    Kconst = 28.4329        # canonical constant, m/s

    # Vectorise inputs
    P_d = np.asarray(pers, dtype=float)
    K   = np.asarray(amps, dtype=float)
    e   = np.asarray(eccs, dtype=float)

    if dM:
        frac = dM / starmass
        sigma_ln = np.sqrt(np.log1p(frac**2))
        mu_ln = np.log(starmass) - 0.5 * sigma_ln**2
        if rng is None:
            rng = np.random
        M = rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=P_d.shape)

    else:
        M = starmass

    # Semi-major axis (Kepler's 3rd; ignore m_p):
    P = P_d * SECONDS_PER_DAY
    a_m = (GRAVITATIONAL_CONSTANT * (M * SOLAR_MASS_KG) * P**2 / (4.0 * np.pi**2))**(1.0/3.0)  # metres
    sma = a_m / AU_METRES  # AU

    # Minimum mass in M_Jup using the "a" form:
    # K = 28.4329 m/s * (mpsini/M_Jup) * (a/AU)^(-1/2) * (M/M_sun)^(-1/2) * (1-e^2)^(-1/2)
    minmass = (K / Kconst) * np.sqrt(1.0 - e**2) * np.sqrt(M * sma)  # M_Jup

    return sma, minmass


def fold_mass_uncertainty(a, a_err, msini, msini_err, M0, M_err):
    frac = M_err / M0
    a_err_new = np.sqrt(a_err**2 + (a * (frac/3.0))**2)
    msini_err_new = np.sqrt(msini_err**2 + (msini * (2.0*frac/3.0))**2)
    return a_err_new, msini_err_new


def hdi_of_samples(samples, cred_mass=0.9):
    return _hdi_sorted(np.sort(samples), cred_mass)


def _hdi_sorted(sorted_samples, cred_mass):
    n_samples = len(sorted_samples)
    interval_idx_inc = int(np.floor(cred_mass * n_samples))
    n_intervals = n_samples - interval_idx_inc
    
    intervals_width = sorted_samples[interval_idx_inc:] - sorted_samples[:n_intervals]
    
    min_idx = np.argmin(intervals_width)
    
    hdi_min = sorted_samples[min_idx]
    hdi_max = sorted_samples[min_idx + interval_idx_inc]
    
    return hdi_min, hdi_max


# Central probability within one standard deviation of a Gaussian.
ONE_SIGMA_MASS = 0.6826894921370859


def median_and_intervals(chain, masses, *, report_bounds=False):
    """Sort one parameter at a time, reusing it for the median and all HDIs."""
    chain = np.asarray(chain)
    n, ndim = chain.shape
    medians = np.empty(ndim)
    intervals = np.empty((len(masses), 2, ndim))
    if report_bounds:
        quantiles = np.empty((2, ndim))
        hdi = np.empty((2, ndim))
        ranks = np.array([.16, .84]) * (n - 1)
        left, right = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
    for i in range(ndim):
        column = np.sort(chain[:, i])
        medians[i] = (np.nan if np.isnan(column[-1]) else
                      np.mean(column[(n - 1) // 2:n // 2 + 1]))
        for level, mass in enumerate(masses):
            intervals[level, :, i] = _hdi_sorted(column, mass)
        if report_bounds:
            # Linear sample quantiles from this same sort, not the legacy HDI levels.
            quantiles[:, i] = column[left] + (ranks - left) * (column[right] - column[left])
            hdi[:, i] = _hdi_sorted(column, ONE_SIGMA_MASS)
    if report_bounds:
        return medians, intervals, quantiles, hdi
    return medians, intervals


def ensemble_autocorr_time(chain, thin=1, *, warn=True, workers=1):
    """emcee's per-walker normalised ACF, batched over walkers and dimensions."""
    from emcee.autocorr import auto_window
    from scipy.fft import next_fast_len
    import logging

    steps, walkers, ndim = chain.shape
    if not steps:
        raise ValueError('No retained steps for autocorrelation estimation')
    # Linear autocorrelation needs at least 2*N-1 points, not a power of two.
    nfft = next_fast_len(2 * steps, real=True)
    # Bound FFT workspace even when the chain has many walkers. Each walker
    # is normalised separately; averaging raw spectra would bias the estimate.
    batch = max(1, 262144 // (ndim * nfft))

    def accumulate(starts):
        spectrum = np.zeros((ndim, nfft // 2 + 1))
        for start in starts:
            series = chain[:, start:start + batch].transpose(1, 2, 0).copy()
            series -= series.mean(axis=-1, keepdims=True)
            energy = np.einsum('...i,...i->...', series, series)
            transform = np.fft.rfft(series, n=nfft)
            power = transform.real**2 + transform.imag**2
            # As in emcee, a zero-variance walker gives an undefined estimate.
            with np.errstate(invalid='ignore', divide='ignore'):
                power /= energy[..., None]
            spectrum += power.sum(axis=0)
        return spectrum

    starts = range(0, walkers, batch)
    if workers > 1 and len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        # Fixed partitions and reduction order, independent of thread scheduling.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            spectrum = sum(pool.map(accumulate, np.array_split(starts, workers)))
    else:
        spectrum = accumulate(starts)
    # Linearity permits a single inverse transform per parameter.
    acf = np.fft.irfft(spectrum / walkers, n=nfft)[:, :steps]
    taus = 2 * np.cumsum(acf, axis=1) - 1
    estimates = np.array([row[auto_window(row, 5)] for row in taus])
    short = np.count_nonzero(50 * estimates > steps)
    if warn and short:
        logging.getLogger('emcee.autocorr').warning(
            'The chain is shorter than 50 times the integrated autocorrelation '
            'time for %d parameter(s). Use these estimates with caution.', short)
    return thin * estimates


def hdi_of_chain(chain, cred_mass=0.9):
    """
    Calculate the HDI for each dimension in an MCMC chain.

    Parameters:
    chain (numpy.ndarray): The MCMC chain with shape (steps, dimensions).
    cred_mass (float): The credible mass for the HDI (e.g., 0.95 for 95%).

    Returns:
    hdi (numpy.ndarray): Array of shape (dimensions, 2) containing the HDI bounds 
                         for each dimension.
    """
    steps, dimensions = chain.shape
    hdi = np.zeros((dimensions, 2))

    for dim in range(dimensions):
        hdi[dim] = hdi_of_samples(chain[:, dim], cred_mass)

    return hdi


def getExtremePoints(data, typeOfExtreme = None, maxPoints = None):
    """
    from https://towardsdatascience.com/modality-tests-and-kernel-density-estimations-3f349bb9e595
    """
    a = np.diff(data)
    asign = np.sign(a)
    signchange = ((np.roll(asign, 1) - asign) != 0).astype(int)
    idx = np.where(signchange == 1)[0]

    if typeOfExtreme == 'max' and data[idx[0]] < data[idx[1]]:
        idx = idx[1:][::2]

    elif typeOfExtreme == 'min' and data[idx[0]] > data[idx[1]]:
        idx = idx[1:][::2]

    elif typeOfExtreme is not None:
        idx = idx[::2]

    # sort ids by min value
    if 0 in idx:
        idx = np.delete(idx, 0)
    if (len(data) - 1) in idx:
        idx = np.delete(idx, len(data)-1)

    idx = idx[np.argsort(data[idx])]
    # If we have maxpoints we want to make sure the timeseries has a cutpoint
    # in each segment, not all on a small interval
    if maxPoints is not None:
        idx = idx[-maxPoints:]
        if len(idx) < maxPoints:
            return (np.arange(maxPoints) + 1) * (len(data)//(maxPoints + 1))

    return idx


def running(arr, window_size=10):
    """Calculate running average of the last n values."""
    averages = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        start_idx = max(0, i - window_size + 1)  # Start of the window (avoid negative index)
        averages[i] = np.mean(arr[start_idx:i + 1], axis=0)  # Average of the last `window_size` points
    return averages


def minmax(x):
    return np.amin(x), np.amax(x)






