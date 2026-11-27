"""Batch likelihoods for reddemcee, with scalar calls for diagnostics.

Inputs have shape ``(npoints, ndim)`` and outputs have shape ``(npoints,)``.
RV and astrometry models broadcast over points and observations.
Supported celerite kernels batch their means and coefficients, with compiled
point solves or native batch solves.
Custom GP/model combinations retain sequential scalar adapters; no pool is used.
"""

from functools import wraps

import numpy as np


def batch_function(function):
    """Adapt any scalar prior/likelihood, including empty and singleton batches."""
    @wraps(function)
    def evaluate(theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return function(theta)
        if theta.ndim != 2:
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        return np.array([float(np.asarray(function(row)).item()) for row in theta])
    return evaluate


def batch_rv_model(function, ndata):
    """Keep custom RV models usable alongside native astrometry batches."""
    def evaluate(theta):
        if not len(theta):
            return np.empty((0, ndata)), np.empty((0, ndata))
        prediction, variance = zip(*(function(row) for row in theta))
        return np.asarray(prediction), np.asarray(variance)
    return evaluate


def combined_likelihood(scalar, rv, astrometry):
    """Combine batch component likelihoods, retaining scalar diagnostics."""
    @wraps(scalar)
    def evaluate(theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return scalar(theta)
        if theta.ndim != 2:
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        return rv(theta) + astrometry(theta)
    return evaluate


def gaussian_likelihood(scalar, model, observations, astrometry=None, astrometry_vectorised=False):
    """Sum Gaussian RV terms along observations, optionally adding astrometry."""
    if astrometry is not None and not astrometry_vectorised:
        astrometry = batch_function(astrometry)
    @wraps(scalar)
    def evaluate(theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return scalar(theta)
        if theta.ndim != 2:
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        prediction, variance = model(theta)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            values = -0.5 * np.sum(
                (observations - prediction)**2 / variance + np.log(variance)
                + np.log(2 * np.pi), axis=1)
        valid = (np.isfinite(prediction).all(axis=1)
                 & np.isfinite(variance).all(axis=1) & (variance > 0).all(axis=1))
        values = np.where(valid, values, -np.inf)
        if astrometry is not None:
            values += astrometry(theta)
        return values
    return evaluate
