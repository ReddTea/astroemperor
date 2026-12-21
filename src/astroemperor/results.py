"""Read-only model selection and posterior views for completed runs."""
from numbers import Integral
from pathlib import Path
import re

import h5py
import numpy as np

from .result_storage import FORMAT, VERSION, load_joint, read_json


def _model_number(folder):
    match = re.fullmatch(r'k_?(\d+)', folder.name)
    if match:
        return int(match[1])
    snapshot = folder / 'restore' / 'results.h5'
    if snapshot.is_file():
        with h5py.File(snapshot, 'r') as f:
            return _metadata(f)['k']
    raise ValueError(f'Cannot determine model number from {folder}')


def _metadata(f):
    if f.attrs.get('format') != FORMAT or f.attrs.get('schema_version') != VERSION:
        raise ValueError(f'Unsupported EMPEROR results format or schema version: {f.filename}')
    return read_json(f, 'metadata')


def _completed(folder):
    return any((folder / name).is_file() for name in (
        'restore/results.h5', 'tables/chain_summary.dat', 'restore/joint_astrometry.json',
        'restore/residuals.dat', 'best_fit.dat', 'tables/stats.dat'))


def _discover(path):
    path = Path(path).expanduser().resolve(strict=True)
    if path.is_file():
        if path.name != 'results.h5' or path.parent.name != 'restore':
            raise ValueError('Expected a run, kN folder or restore/results.h5')
        path = path.parent
    if path.name == 'restore':
        path = path.parent
    if _completed(path):
        return {_model_number(path): path}
    folders = [p for p in path.glob('k*') if re.fullmatch(r'k_?\d+', p.name) and _completed(p)]
    if not folders:
        runs = sorted(p for pattern in ('run_*', '*/run_*') for p in path.glob(pattern)
                      if p.is_dir() and any(_completed(m) for m in p.glob('k*')))
        if len(runs) > 1:
            raise ValueError('Choose one run: ' + ', '.join(str(p.relative_to(path)) for p in runs))
        if runs:
            return _discover(runs[0])
        raise FileNotFoundError(f'No completed EMPEROR models under {path}')
    models = {_model_number(p): p for p in folders}
    if len(models) != len(folders):
        raise ValueError(f'Ambiguous model folders under {path}')
    return models


def _index(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return int(value)


def _posterior_mask(prob, cherry):
    if cherry.get('median'):
        return prob > np.median(prob)
    return np.max(prob) - prob <= cherry['diff']


class Results:
    """A portable results browser, not a live sampler. Samples are read on demand."""

    def __init__(self, path, k=None):
        self._models = _discover(path)
        self.available_models = tuple(sorted(self._models))
        self.select_model(self.available_models[-1] if k is None else k)

    def select_model(self, k):
        k = _index(k, 'k')
        if k not in self._models:
            raise ValueError(f'No k{k} in this run. Available models: {self.available_models}')
        folder = self._models[k]
        snapshot = folder / 'restore' / 'results.h5'
        joint = cold = False
        diagnostics = {}
        activity = []
        if snapshot.is_file():
            with h5py.File(snapshot, 'r') as f:
                meta = _metadata(f)
                if meta['k'] != k:
                    raise ValueError(f'Model number mismatch in {snapshot}')
                rv = {n: v[()] for n, v in f.get('rv', {}).items()}
                history = {n: v[()] for n, v in f.get('history', {}).items()}
                cold, joint = 'cold' in f, 'joint' in f
                if 'activity' in f:
                    activity = read_json(f, 'activity')
                if 'am_diagnostics' in f:
                    diagnostics = read_json(f, 'am_diagnostics')
        else:
            from .legacy_results import read_legacy
            meta, rv, history = read_legacy(folder, k)
        backend = meta.get('backend')
        if backend is not None:
            if not backend or Path(backend).name != backend:
                raise ValueError('Invalid sampler backend name')
            cold = (folder / 'restore' / 'backends' / f'{backend}_0.h5').is_file()
        if cold:
            source = folder / 'restore' / 'backends' / f'{backend}_0.h5' if backend else snapshot
            with h5py.File(source, 'r') as f:
                group = f['mcmc' if backend else 'cold']
                ndim = group['chain'].shape[-1]
                if len(meta['free_names']) != ndim:
                    if meta['storage'] != 'legacy':
                        raise ValueError('Saved chain dimension does not match the model')
                    meta['free_names'] = [f'parameter {i+1}' for i in range(ndim)]
        self.k, self.saveplace, self._snapshot = k, folder, snapshot
        self.storage_info = None
        if 'retention' in meta:
            self.storage_info = dict(meta['retention'], size_bytes=snapshot.stat().st_size)
        self.activity = activity
        self.metadata, self.rv, self.history = meta, rv, history
        self.parameters, self.statistics = meta['parameters'], meta['statistics']
        self.free_names = tuple(meta['free_names'])
        self.has_chain, self.has_joint, self.am_diagnostics = cold, joint, diagnostics
        self.burnin, self.thin = meta['discard'], meta['thin']
        return self

    @property
    def available_plots(self):
        plots = []
        if self.rv:
            plots.extend(['residuals', 'periodogram'])
            if 'model' in self.rv:
                plots.extend(['rv', 'keplerian_model'])
        if self.has_joint:
            plots.extend(['astrometry', 'gdr4'])
        if any('residuals' in report and 'variance' in report
               for report in self.am_diagnostics.values()):
            plots.append('astrometry_residuals')
        if self.has_chain:
            plots.extend(['corner', 'histograms'])
            if self.metadata.get('engine') == 'reddemcee':
                plots.append('trace')
        if 'betas' in self.history:
            plots.append('betas')
            if 'median_log_like' in self.history or (self.metadata.get('backend') and self.has_chain):
                plots.append('median_log_like')
            if 'tsw' in self.history or 'smd' in self.history:
                plots.append('rates')
        return tuple(plots)

    def joint_model(self):
        """Return the fitted joint model and its expanded physical coordinates."""
        if not self.has_joint:
            raise ValueError('This model has no portable joint astrometry inputs')
        with h5py.File(self._snapshot, 'r') as f:
            return load_joint(f)

    def _selection(self, n, burnin, thin):
        discard = self.burnin if burnin is None else burnin
        thin = _index(self.thin if thin is None else thin, 'thin', 1)
        if isinstance(discard, (float, np.floating)) and 0 <= discard < 1:
            discard = int(discard * n)
        discard = _index(discard, 'burnin (or use a fraction below 1)')
        if self.metadata.get('engine') == 'dynesty' and discard:
            raise ValueError('Nested posterior samples have no burn-in')
        if discard + thin > n:
            raise ValueError('No samples remain after burn-in and thinning')
        # Match reddemcee's end-of-stride indexing.
        return slice(discard + thin - 1, n, thin)

    def _read(self, key, *, temperature=0, burnin=None, thin=None, flat=True,
              max_points=None, max_walkers=None):
        t = _index(temperature, 'temperature')
        if not self.has_chain or t >= self.metadata.get('ntemps', 1):
            raise ValueError(f'No saved chain for temperature {t}; check result_storage and backends')
        backend = self.metadata.get('backend')
        source = (self.saveplace / 'restore' / 'backends' / f'{backend}_{t}.h5'
                  if backend else self._snapshot)
        with h5py.File(source, 'r') as f:
            group = f['mcmc' if backend else 'cold']
            if key not in group:
                raise ValueError(f'{key} is unavailable for this sampler')
            n = int(group.attrs.get('iteration', len(group[key])))
            selection = self._selection(n, burnin, thin)
            cherry = self.metadata['settings'].get('cherry', {})
            # Cap plotting reads before materialising a multi-GB production chain.
            # Preserve the original stride's phase and take whole ensembles.
            if max_points is not None and not cherry.get('cherry'):
                size = len(range(*selection.indices(n))) * group[key].shape[1]
                stride = max(1, size // _index(max_points, 'max_points', 1))
                selection = slice(selection.start, n, selection.step * stride)
            if max_walkers is not None:
                max_walkers = _index(max_walkers, 'max_walkers', 1)
            data = group[key][selection, :max_walkers]
        if flat:
            data = data.reshape(-1, *data.shape[2:])
            if cherry.get('cherry'):
                if key == 'log_prob':
                    prob = data
                else:
                    prob = self.get_log_prob(temperature=t, burnin=burnin, thin=thin,
                                             max_walkers=max_walkers, flat=False).ravel()
                data = data[_posterior_mask(prob, cherry)]
        return data

    def _posterior_draws(self, samples, rng, *, cap=False):
        """Uniform retained cold draws, without materialising a production chain."""
        if samples == 'fit':
            return np.asarray(self.metadata['fit']['ajuste'], dtype=float)[None, :]
        count = _index(samples, 'samples', 1)
        if not self.has_chain:
            raise ValueError("Posterior predictions require a saved chain; use samples='fit' "
                             "for a deterministic prediction from a Light result")
        backend = self.metadata.get('backend')
        source = (self.saveplace / 'restore' / 'backends' / f'{backend}_0.h5'
                  if backend else self._snapshot)
        with h5py.File(source, 'r') as f:
            group = f['mcmc' if backend else 'cold']
            chain = group['chain']
            n = int(group.attrs.get('iteration', len(chain)))
            selection = self._selection(n, None, None)
            size = len(range(*selection.indices(n))) * chain.shape[1]
            cherry = self.metadata['settings'].get('cherry', {})
            eligible = None
            if cherry.get('cherry'):
                prob = group['log_prob'][selection].ravel()
                eligible = np.flatnonzero(_posterior_mask(prob, cherry))
                size = len(eligible)
                if not size:
                    raise ValueError('No draws remain after posterior filtering')
            if cap:
                count = min(count, size)
            indices = rng.choice(size, count, replace=count > size)
            if eligible is not None:
                indices = eligible[indices]
            steps, walkers = divmod(indices, chain.shape[1])
            steps = selection.start + steps * selection.step
            # Sorted reads keep HDF chunks hot. Draw order is preserved in the result.
            draws = np.empty((count, chain.shape[2]))
            for i in np.argsort(steps):
                draws[i] = chain[steps[i], walkers[i]]
        return draws

    def report(self, output=None, **options):
        """Compare this run's saved models; start on the selected model."""
        from .target_report import report
        return report(self, output, **options)

    def predict(self, times=None, observable='RV', samples=1000, **options):
        """Predict RV, sky, Gaia AL, separation, periastron or transit from this view.

        Numeric times are absolute JD on the model clock (Gaia AL: JD TCB).
        Pass an astropy Time for automatic scale conversion. See predictions.predict.
        """
        from .predictions import predict
        return predict(self, times, observable, samples, **options)

    def get_chain(self, **options):
        return self._read('chain', **options)

    def get_steps(self, *, burnin=None, thin=None):
        """Original one-based step numbers aligned with get_chain(flat=False)."""
        if not self.has_chain:
            raise ValueError('No saved chain')
        backend = self.metadata.get('backend')
        path = (self.saveplace / 'restore' / 'backends' / f'{backend}_0.h5'
                if backend else self._snapshot)
        with h5py.File(path, 'r') as f:
            cold = f['mcmc' if backend else 'cold']
            n = int(cold.attrs.get('iteration', len(cold['chain'])))
            sel = self._selection(n, burnin, thin)
            if self.storage_info:
                return cold['steps'][sel]
            return np.arange(sel.start, n, sel.step) + 1

    def get_log_like(self, **options):
        return self._read('log_like', **options)

    def get_log_prob(self, **options):
        return self._read('log_prob', **options)

    def postprocess(self, burnin=None, thin=None):
        """Update the posterior view only; do not replace the original fit or statistics."""
        import pandas as pd
        chain = self.get_chain(burnin=burnin, thin=thin)
        summary = pd.DataFrame(chain, columns=self.free_names).describe(
            percentiles=[.16, .5, .84]).T
        summary['std'] = chain.std(axis=0)
        if burnin is not None:
            self.burnin = burnin
        if thin is not None:
            self.thin = thin
        return summary

    def sampling_diagnostics(self, *, burnin=None, thin=None):
        """Inspect the unfiltered chain without changing the current posterior view."""
        from .sampling_diagnostics import sampling_diagnostics
        return sampling_diagnostics(self, burnin=burnin, thin=thin)

    def estimate_evidence(self, method='ss', **options):
        """Re-estimate log Z from unfiltered, retained temperature histories."""
        from reddemcee.utils import get_ss, get_ti
        estimators = {'ss': get_ss, 'ti': get_ti}
        if method not in estimators:
            raise ValueError('Use ss or ti')
        betas = self.history.get('betas')
        if betas is None or len(betas) < 2 or self.metadata.get('ntemps') != len(betas):
            raise ValueError('Evidence requires all temperature chains (result_storage="full")')
        selected = betas[:, self._selection(betas.shape[1], None, None)]
        likes = np.stack([self.get_log_like(temperature=i, flat=False) for i in range(len(betas))])
        return estimators[method](selected, likes, **options)

    def plot(self, name, **options):
        """Render a new figure from stored data, never by running generated scripts."""
        if name not in self.available_plots:
            raise ValueError(f'{name!r} unavailable for k{self.k}. Available plots: {self.available_plots}')
        from .result_plots import plot
        return plot(self, name, **options)
