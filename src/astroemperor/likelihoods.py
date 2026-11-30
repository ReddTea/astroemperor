"""Scalar Gaussian RV density shared by generated likelihood entry points."""

import numpy as np


def gaussian_rv_log_density(observations, prediction, variance, *,
                            normalization_count=None, validate=False):
    if validate and (not np.isfinite(prediction).all()
                     or not np.isfinite(variance).all()
                     or np.any(variance <= 0)):
        return -np.inf
    residual = observations - prediction
    terms = residual**2 / variance + np.log(variance)
    if normalization_count is None:
        return -0.5 * np.sum(terms + np.log(2 * np.pi))
    return -0.5 * np.sum(terms) - 0.5 * np.log(2 * np.pi) * normalization_count
