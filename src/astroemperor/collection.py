"""Cross-target summaries from compact EMPEROR reports, without sampling data."""
from copy import copy
from pathlib import Path
import re
import warnings

import h5py
import numpy as np
import pandas as pd

from .legacy_results import legacy_metadata
from .results import _metadata


def _folders(root):
    # Restrict discovery to the datalog layout; don't walk plots, chains or temp.
    if root.is_file():
        if root.name != 'results.h5' or root.parent.name != 'restore':
            raise ValueError('Expected a datalog directory or restore/results.h5')
        root = root.parent.parent
    elif root.name == 'restore':
        root = root.parent
    for pattern in ('.', 'k*', 'run_*/k*', '*/run_*/k*'):
        paths = [root] if pattern == '.' else sorted(root.glob(pattern))
        for folder in paths:
            match = re.fullmatch(r'k_?(\d+)', folder.name)
            run = re.fullmatch(r'run_(\d+)', folder.parent.name)
            if not (match and run):
                continue
            if any((folder / name).is_file() for name in (
                    'restore/results.h5', 'tables/stats.dat', 'tables/chain_summary.dat',
                    'restore/joint_astrometry.json', 'best_fit.dat')):
                yield folder, int(run[1]), int(match[1])


def _finite(value):
    number = float(value) if value is not None else np.nan
    return number if np.isfinite(number) else np.nan


def _read_model(folder, run, k, metallicity):
    snapshot = folder / 'restore' / 'results.h5'
    if snapshot.is_file():
        with h5py.File(snapshot, 'r') as f:
            meta = _metadata(f)
        if meta['k'] != k:
            raise ValueError('Model number differs from folder name')
    else:
        meta = legacy_metadata(folder, k)
    stats, settings = meta['statistics'], meta['settings']
    target = meta['target']
    evidence = stats.get('evidence')
    logz, error = evidence if isinstance(evidence, (list, tuple)) else (evidence, None)
    row = dict(target=target, run=run, k=k, storage=meta['storage'],
               mode=settings.get('astrometry_mode'), logL=_finite(stats.get('like_max')),
               logZ=_finite(logz), logZ_err=_finite(error),
               estimator=meta.get('evidence_estimator'), BIC=_finite(stats.get('BIC')),
               AIC=_finite(stats.get('AIC')), RMSE=_finite(stats.get('RMSE')),
               stellar_mass_msun=_finite(settings.get('starmass')),
               feh=_finite(metallicity.get(target, settings.get('stellar_metallicity'))),
               path=folder)
    params = {p['name']: p for p in meta['parameters']}
    signals = []
    for i in range(1, k + 1):
        # Use marginal medians in physical coordinates, including derived
        # parameters for transformed Keplerians. Old reports may only have a fit.
        def value(name):
            param = params.get(f'{name} {i}', {})
            median = _finite(param.get('value_median'))
            return median if np.isfinite(median) else _finite(param.get('value'))

        mass, minimum = value('Mass'), value('Minimum Mass')
        kind = 'mass' if np.isfinite(mass) else 'minimum' if np.isfinite(minimum) else None
        signals.append(dict(path=folder, planet=i, period_days=value('Period'),
                            amplitude_ms=value('Amplitude'), eccentricity=value('Eccentricity'),
                            inclination_rad=value('Inclination'), axis_au=value('Semi-Major Axis'),
                            mass_mjup=mass if kind == 'mass' else minimum, mass_kind=kind))
    return row, signals


class Collection:
    """Index saved models once; filtering and plotting never reopen the chains.

    The summary includes all runs. By default population plots use the highest
    log-evidence model in the latest matching run of each target (including k0).
    """

    def __init__(self, path, *, metallicity=None, strict=False):
        self.path = Path(path).expanduser().resolve(strict=True)
        self.issues = {}
        if metallicity is None:
            metallicity = {}
        models, planets = [], []
        for folder, run, k in _folders(self.path):
            try:
                model, signals = _read_model(folder, run, k, metallicity)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                if strict:
                    raise ValueError(f'Cannot read {folder}: {exc}') from exc
                self.issues[folder] = str(exc)
                continue
            models.append(model)
            planets.extend(signals)
        if self.issues:
            warnings.warn(f'Skipped {len(self.issues)} unreadable models; inspect collection.issues',
                          UserWarning, stacklevel=2)
        if not models:
            raise ValueError(f'No readable EMPEROR models under {self.path}')
        table = pd.DataFrame(models).sort_values(['target', 'run', 'k'], ignore_index=True)
        if table.duplicated(['target', 'run', 'k']).any():
            raise ValueError('Duplicate target/run/model identifiers; select a narrower directory')
        # Compute before filtering. Never bridge missing k values or compare runs.
        prev = table.groupby(['target', 'run'])[['k', 'logZ', 'logZ_err', 'BIC']].shift()
        adjacent = prev.k == table.k - 1
        table['delta_logZ'] = (table.logZ - prev.logZ).where(adjacent)
        table['delta_logZ_err'] = np.hypot(table.logZ_err, prev.logZ_err).where(
            table.delta_logZ.notna())
        table['delta_BIC'] = (prev.BIC - table.BIC).where(adjacent)
        self._models = table
        self._planets = pd.DataFrame(planets, columns=[
            'path', 'planet', 'period_days', 'amplitude_ms', 'eccentricity',
            'inclination_rad', 'axis_au', 'mass_mjup', 'mass_kind'])

    def summary(self):
        """One row per fitted model; both positive deltas favour the added signal."""
        return self._models.copy().reset_index(drop=True)

    def filter(self, *, target=None, run=None, k=None, delta_logZ=None, delta_BIC=None):
        """Non-mutating subset. Delta thresholds are inclusive lower bounds."""
        table = self._models
        for key, value in [('target', target), ('run', run), ('k', k)]:
            if value is not None:
                table = table[table[key].isin([value] if np.isscalar(value) else value)]
        for key, threshold in [('delta_logZ', delta_logZ), ('delta_BIC', delta_BIC)]:
            if threshold is not None:
                if not np.isfinite(threshold):
                    raise ValueError(f'{key} threshold must be finite')
                table = table[table[key] >= threshold]
        subset = copy(self)
        subset._models = table
        return subset

    def planets(self, selection='evidence'):
        """One row per fitted orbit. 'all' deliberately includes repeated fits."""
        models = self._models
        if selection not in ('bic', 'evidence', 'all'):
            raise ValueError("selection must be 'bic', 'evidence' or 'all'")
        if selection != 'all':
            latest = models.groupby('target').run.transform('max')
            models = models[models.run == latest]
            key = 'BIC' if selection == 'bic' else 'logZ'
            missing = models[key].isna() & models.target.duplicated(keep=False)
            if missing.any():
                names = ', '.join(models.loc[missing, 'target'].unique())
                alternative = 'bic' if selection == 'evidence' else 'evidence'
                raise ValueError(f'Missing {key} for competing models of {names}; '
                                 f"choose selection='{alternative}' if available, "
                                 "filter explicitly or use selection='all'")
            models = models.sort_values(['target', key, 'k'], ascending=[True, key == 'BIC', True])
            models = models.drop_duplicates('target')
        return models.merge(self._planets, on='path', validate='one_to_many')

    def plot(self, name, *, selection='evidence', ax=None, output=None, dpi=150):
        """Create a population diagram. Save only when an output filename is supplied."""
        import matplotlib.pyplot as plt
        diagrams = {
            'period_mass': ('period_days', 'mass_mjup'),
            'eccentricity_period': ('period_days', 'eccentricity'),
            'mass_metallicity': ('feh', 'mass_mjup'),
            'mass_distribution': ('mass_mjup', None),
        }
        if name not in diagrams:
            raise ValueError(f'Choose from {tuple(diagrams)}')
        x, y = diagrams[name]
        data = self.planets(selection)
        logarithmic = {'period_days', 'mass_mjup'}
        for key in (x, y):
            if key is not None:
                data = data.dropna(subset=[key])
                if key in logarithmic:
                    data = data[data[key] > 0]
        if data.empty:
            hint = ' Supply metallicity={target: [Fe/H]} in dex.' if x == 'feh' else ''
            raise ValueError(f'No usable data for {name} in this selection.{hint}')
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        labels = {'period_days': 'Period [d]', 'mass_mjup': r'Companion mass or minimum mass [$M_{\mathrm{Jup}}$]',
                  'eccentricity': 'Eccentricity', 'feh': 'Host [Fe/H] [dex]', None: 'Count'}
        if y is None:
            edges = np.power(10., np.histogram_bin_edges(np.log10(data[x]), bins='auto'))
            # Protect the extrema against log/exp round-off.
            edges[0] = min(edges[0], data[x].min())
            edges[-1] = max(edges[-1], data[x].max())
        for kind, label, color, marker in (
                ('mass', 'Mass', '#00796b', 'o'), ('minimum', 'Minimum mass', '#bb5016', '^'),
                ('unknown', 'Mass unavailable', '#586174', 's')):
            group = data[data.mass_kind.fillna('unknown') == kind]
            if group.empty:
                continue
            if y is None:
                ax.hist(group[x], bins=edges, histtype='step', lw=2, color=color, label=label)
            else:
                ax.scatter(group[x], group[y], color=color, marker=marker, alpha=.8, label=label)
        ax.set(xlabel=labels[x], ylabel=labels[y], xscale='log' if x in logarithmic else 'linear',
               yscale='log' if y in logarithmic else 'linear',
               title=f'Fitted orbits: {len(data)}   ·   Targets: {data.target.nunique()}')
        ax.margins(x=.08, y=.12)
        ax.grid(alpha=.2)
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3)
        if output is not None:
            ax.figure.savefig(output, bbox_inches='tight', dpi=dpi)
        return ax.figure
