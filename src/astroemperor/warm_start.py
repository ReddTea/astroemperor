"""Portable last ensembles for reddemcee warm starts, not sampler checkpoints."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .result_storage import _plain


def _context(sim):
    return _plain(dict(target=sim.starname, epoch=getattr(sim, 'my_data_common_t', None),
                       instruments=getattr(sim, 'instrument_names_RV', None),
                       rv_time_scale=getattr(sim, 'rv_time_scale', None),
                       astrometry_mode=sim.astrometry_mode))


def _keys(sim):
    # Never copy a physical period into log P, or a phase into a different basis.
    return [(block.type_, getattr(block, 'parameterisation', None), p.name)
            for block in sim.model for p in block[block.C_]]


def save_ensemble(sim, state):
    """Write only coordinates and their interpretation; never reuse log densities."""
    path = Path(sim.saveplace).resolve() / 'restore' / 'ensemble.npz'
    keys = _keys(sim)
    coords = np.stack([part.coords for part in state])
    if coords.shape != (*sim.sampler_setup[:2], len(keys)):
        raise ValueError('Final ensemble does not match the free parameter layout')
    metadata = dict(version=1, context=_context(sim), keys=_plain(keys), k=int(sim.kplanets__))
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open('wb') as output:
            np.savez(output, coords=coords, betas=state.betas, metadata=json.dumps(metadata))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def ensemble_path(source, k=None):
    """Accept a selected Results object, model folder, run, or standalone archive."""
    path = Path(getattr(source, 'saveplace', source)).expanduser().resolve()
    if path.suffix == '.npz':
        if k is not None:
            raise ValueError('Supply k only when choosing a model from a run directory')
    else:
        if path.name == 'results.h5':
            path = path.parent
        if path.name == 'restore':
            path = path.parent
        if k is not None:
            if not isinstance(k, (int, np.integer)) or k < 0:
                raise ValueError('k must be a nonnegative integer')
            path = path / f'k{k}'
        elif not (path / 'restore').is_dir():
            models = [p for p in path.glob('k*') if p.name[1:].isdigit()
                      and (p / 'restore/ensemble.npz').is_file()]
            if models:
                path = max(models, key=lambda p: int(p.name[1:]))
        path = path / 'restore/ensemble.npz'
    if not path.is_file():
        raise FileNotFoundError(f'No tempered ensemble at {path}; a cold chain alone is insufficient')
    return path


def _ladder(betas):
    b = np.asarray(betas, dtype=float)
    if (b.ndim != 1 or not b.size or not np.isfinite(b).all() or b[0] != 1
            or b[-1] < 0 or np.any(np.diff(b) >= 0)):
        raise ValueError('Expected a finite, strictly decreasing beta ladder starting at 1')
    return b


def resize_ladder(betas, ntemps):
    """Interpolate log inverse temperatures, keeping an exact zero endpoint."""
    b = _ladder(betas)
    if ntemps == len(b):
        return b.copy()
    if ntemps == 1:
        return b[:1]
    if len(b) == 1:
        raise ValueError('Cannot expand a single beta; set inherit_betas=False and supply a ladder')
    if len(b) == 2 and b[-1] == 0:
        return np.linspace(1., 0., ntemps)
    positive = b[b > 0]
    grid = np.linspace(0., len(positive) - 1, ntemps - int(b[-1] == 0))
    ladder = np.exp(np.interp(grid, np.arange(len(positive)), np.log(positive)))
    return np.append(ladder, 0.) if b[-1] == 0 else ladder


def _matching_rows(old, new, coords, walkers, seed):
    # Match positive betas in log space. The prior endpoint is not a small positive beta.
    positive = old[old > 0]
    rng = np.random.default_rng(seed)
    rows = []
    for beta in new:
        t = (len(old) - 1 if beta == 0 else
             np.argmin(np.abs(np.log(positive) - np.log(beta))))
        pool = coords[t]
        if walkers < len(pool):
            pool = pool[rng.choice(len(pool), walkers, replace=False)]
        elif walkers > len(pool):
            # Keep even a singly occupied mode when expanding an ensemble.
            extra = rng.choice(len(pool), walkers - len(pool))
            pool = np.concatenate((pool, pool[extra]))
        rows.append(pool)
    return np.stack(rows)


def prepare_start(sim):
    """Resolve a source only after the destination model and fixed mask are final."""
    sim._tempered_start = None
    if sim.initialisation not in ('random', 'smart', 'tempered'):
        raise ValueError("initialisation must be 'random', 'smart' or 'tempered'")
    if not isinstance(sim.inherit_betas, (bool, np.bool_)):
        raise ValueError('inherit_betas must be a boolean')
    source = sim._warm_start_path
    if source is None:
        return
    nt, nw = sim.sampler_setup[:2]
    with np.load(source, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
        old = _ladder(data['betas'])
        coords = data['coords']
    if meta['version'] != 1 or meta['context'] != _context(sim):
        raise ValueError('Incompatible tempered ensemble: check target, instruments, epoch and astrometry mode')
    keys = [tuple(key) for key in meta['keys']]
    if (coords.ndim != 3 or coords.shape[0] != len(old) or not coords.shape[1]
            or coords.shape[2] != len(keys) or not np.isfinite(coords).all()):
        raise ValueError('Invalid tempered ensemble coordinates')
    if sim.inherit_betas:
        sim.engine_config['betas'] = resize_ladder(old, nt).tolist()
    if sim.initialisation != 'tempered':
        return
    new = sim.engine_config['betas']
    if new is None:
        # Resolve reddemcee's dimension-dependent default just for matching.
        # Leave the configuration at None for the next model.
        from reddemcee.utils import set_temp_ladder
        new = set_temp_ladder(nt, sim.model.ndim__)
    new = _ladder(new)
    if new.shape != (nt,):
        raise ValueError('Starting beta ladder must match the number of temperatures')
    current = _keys(sim)
    if len(set(keys)) != len(keys) or len(set(current)) != len(current):
        raise ValueError('Ambiguous parameter names in tempered ensemble')
    lookup = {key: i for i, key in enumerate(keys)}
    shared = [j for j, key in enumerate(current) if key in lookup]
    if not shared:
        # Legal when e.g. the previous free parameters are now all fixed.
        import warnings
        warnings.warn('No equivalent free parameters; drawing fresh positions', stacklevel=2)
        return
    cols = [lookup[current[j]] for j in shared]
    rows = _matching_rows(old, new, coords[:, :, cols], nw, sim.engine_config.get('seed'))
    # Keep the generated driver independent of the original run after restoration.
    path = sim._temp_directory() / f'tempered_start_k{sim.kplanets__}.npy'
    np.save(path, rows, allow_pickle=False)
    sim._tempered_start = shared, str(path)
