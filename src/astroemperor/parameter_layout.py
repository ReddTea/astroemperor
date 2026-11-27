"""Fixed and free parameter indices shared by scalar and batch evaluators."""

import numpy as np


class ParameterLayout:
    """Restore fixed values along the last axis of a parameter vector or batch."""

    def __init__(self, fixed):
        self.fixed = np.asarray(fixed, dtype=object)
        if self.fixed.ndim != 1:
            raise ValueError('Fixed parameters must be a one-dimensional sequence')
        self.free_mask = self.fixed == None
        self.free_indices = np.flatnonzero(self.free_mask)
        self.fixed_indices = np.flatnonzero(~self.free_mask)
        self.fixed_values = self.fixed[~self.free_mask].astype(float)
        self.nfree = len(self.free_indices)
        self.nfull = len(self.fixed)

    def expand(self, theta, allow_full=True, dtype=float):
        """Accept free parameters, optionally also accepting an already full vector.

        Empty batches retain their parameter axis. Already full inputs are
        returned as arrays without replacing their fixed entries, matching the
        model evaluators' existing full-vector contract. ``dtype=None`` retains
        the input dtype for scalar paths that historically used ``np.insert``.
        """
        theta = np.asarray(theta, dtype=dtype)
        if theta.ndim not in (1, 2):
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        if allow_full and theta.shape[-1] == self.nfull:
            return theta
        if theta.shape[-1] != self.nfree:
            raise ValueError(f'Expected {self.nfree} free parameters')
        if self.nfree == self.nfull:
            return theta
        full = np.empty(theta.shape[:-1] + (self.nfull,), dtype=theta.dtype)
        full[..., self.free_mask] = theta
        fixed_values = self.fixed_values if dtype is not None else self.fixed[~self.free_mask]
        full[..., ~self.free_mask] = fixed_values
        return full
