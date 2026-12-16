"""Cold posterior in memory, other temperatures read from the existing HDF files."""
import operator

import numpy as np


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


def read_temperatures(backend, cold, options, cherry):
    posts = backend[0].get_log_prob(**options)
    masks = None
    if cherry['cherry']:
        masks = []
        for t, part in enumerate(backend):
            values = posts if t == 0 else part.get_log_prob(**options)
            if cherry['median']:
                mask = values > np.median(values)
            else:
                mask = np.max(values) - values <= cherry['diff']
            masks.append(mask)
    return (TemperatureSamples(backend, 'chain', options, cold, masks),
            TemperatureSamples(backend, 'log_like', options,
                               backend[0].get_log_like(**options), masks),
            TemperatureSamples(backend, 'log_prob', options, posts, masks))
