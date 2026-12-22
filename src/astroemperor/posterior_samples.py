"""Cold posterior in memory, other temperatures read from the existing HDF files."""
from contextlib import contextmanager
import operator

import numpy as np
from reddemcee.hdf import PTHDFBackend

from .postprocess import stage


class AnalysisBackend(PTHDFBackend):
    """Reader only. Capture native evidence inputs for this postprocess call."""
    _capture = None

    @contextmanager
    def capture(self, sim, cache):
        self._capture = sim, cache
        try:
            yield
        finally:
            self._capture = None

    def get_value(self, name, **kwargs):
        if self._capture is None or name != 'log_like':
            return super().get_value(name, **kwargs)
        sim, cache = self._capture
        if (kwargs.get('discard', 0) != sim.reddemcee_discard
                or kwargs.get('thin', 1) != 1 or kwargs.get('flat', False)):
            return super().get_value(name, **kwargs)
        with stage(sim, 'likelihood_read'):
            values = super().get_value(name, **kwargs)
        cache['production'] = values
        return values


class TemperatureSamples:
    """A temperature-indexed view. Explicit NumPy conversion loads all rows."""

    def __init__(self, backend, name, options, cold, masks=None):
        self.backend = backend
        self.name = name
        self.options = dict(options)
        self.masks = masks
        self.cold = cold if masks is None else cold[masks[0]]
        self.shape = (len(backend.backends),) + (cold.shape if masks is None else ())
        self.dtype = cold.dtype if masks is None else np.dtype(object)
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def sample_count(self, index):
        if self.masks is None:
            return len(self.cold)
        return np.count_nonzero(self.masks[index])

    def __getitem__(self, key):
        if isinstance(key, tuple) and key and isinstance(key[0], (int, np.integer)):
            return self[key[0]][key[1:]]
        if isinstance(key, slice):
            rows = range(len(self))[key]
            out = np.empty((len(rows),) + self.shape[1:], dtype=self.dtype)
            for i, t in enumerate(rows):
                out[i] = self[t]
            return out
        if isinstance(key, tuple) and key and isinstance(key[0], slice):
            return self[key[0]][(slice(None),) + key[1:]]
        if not isinstance(key, (int, np.integer)):
            return np.asarray(self)[key]
        t = range(len(self))[operator.index(key)]
        if t == 0:
            return self.cold
        values = self.backend[t].get_value(self.name, **self.options)
        return values if self.masks is None else values[self.masks[t]]

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError('Materialising the temperature stack requires a copy')
        out = np.empty(self.shape, dtype=self.dtype if dtype is None else dtype)
        for t in range(len(self)):
            out[t] = self[t]
        return out


def read_temperatures(backend, cold, options, cherry, *, cache=None, sim=None):
    with stage(sim, 'log_prob_read'):
        posts = backend[0].get_log_prob(**options)
    masks = None
    if cherry['cherry']:
        masks = []
        for t, part in enumerate(backend):
            with stage(sim, 'log_prob_read'):
                values = posts if t == 0 else part.get_log_prob(**options)
            if cherry['median']:
                mask = values > np.median(values)
            else:
                mask = np.max(values) - values <= cherry['diff']
            masks.append(mask)
    production = None if cache is None else cache.get('production')
    if production is not None:
        # Evidence uses every retained step, whereas fit summaries may thin.
        thin = options['thin']
        selected = production[:, thin-1::thin, :]
        likes = selected[0].reshape(-1).copy()
        with stage(sim, 'mean_log_likes'):
            cache['means'] = np.array([np.mean(row.reshape(-1) if masks is None
                                               else row.reshape(-1)[masks[t]])
                                       for t, row in enumerate(selected)])
    else:
        with stage(sim, 'likelihood_read'):
            likes = backend[0].get_log_like(**options)
    if cache is not None and 'snapshot_walkers' in cache:
        # The automatic snapshot has a known size before filtering. Keep only
        # the selected complete rows, not a second multi-GB cold chain.
        from .sized_storage import stratified_rows, target_rows
        walkers = cache['snapshot_walkers']
        n = len(cold) // walkers
        rows = stratified_rows(n, target_rows(n, walkers))
        cache['snapshot'] = {key: values.reshape(n, walkers, *values.shape[1:])[rows]
                             for key, values in (('chain', cold), ('log_like', likes),
                                                 ('log_prob', posts))}
    return (TemperatureSamples(backend, 'chain', options, cold, masks),
            TemperatureSamples(backend, 'log_like', options, likes, masks),
            TemperatureSamples(backend, 'log_prob', options, posts, masks))
