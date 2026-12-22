"""Data-only EMPEROR result snapshots. No generated modules or pickled models."""
from collections.abc import Mapping
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import h5py
import numpy as np

from .param_repo import ParameterLayout, physical_orbit_parameters
from .reporting import CHAIN_SUMMARY_COLUMNS, STATISTIC_LABELS, iter_report_parameters
from .postprocess import stage
from .sized_storage import MB, history_plan, save_posterior, size_budget

FORMAT = 'astroemperor.results'
VERSION = 1
SAMPLES = ('chain', 'log_like', 'log_prob')


def storage_level(sim):
    level = sim.result_storage
    if level not in ('none', 'light', 'standard', 'full'):
        size_budget(sim)  # Validate before starting an expensive run.
        level = 'size'
    if (getattr(sim, '_cloak_managed_run', False)
            and getattr(sim, 'delete_chains_after_run', True)):
        if level == 'full':
            raise ValueError('Full results require delete_chains_after_run=False')
        if level == 'standard':
            return 'light'
    return level


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(v) for key, v in value.items()}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return getattr(value, '__name__', type(value).__name__)


def _write_json(group, name, data):
    raw = json.dumps(_plain(data), allow_nan=False, ensure_ascii=False).encode()
    group.create_dataset(name, data=np.frombuffer(raw, dtype='u1'), compression='gzip')


def read_json(group, name):
    return json.loads(group[name][()].tobytes())


def _fields(obj, names):
    return {key: getattr(obj, key) for key in names if hasattr(obj, key)}


def _metadata(sim, level, theta):
    from . import __version__
    params = [p for block in sim.model for p in block]
    fields = [key for key, _ in CHAIN_SUMMARY_COLUMNS] + [
        'unit', 'value', 'fixed', 'prior', 'prargs', 'limits', 'has_prior', 'q16_q84', 'hdi68']
    blocks = []
    orbits = []
    for block in sim.model:
        blocks.append(dict(_fields(block, ('name_', 'type_', 'parameterisation', 'accel_unit')),
                           parameters=[p.name for p in block]))
        if block.type_ == 'Keplerian':
            physical = physical_orbit_parameters(theta, [(block.slice, block.parameterisation)])
            orbits.append(physical[block.slice][:5])
    stats = _fields(sim, (*STATISTIC_LABELS, 'dof', 'likelihood_components'))
    if not sim.switch_evidence:
        stats.pop('evidence', None)
    return dict(
        version=__version__, storage=level, target=sim.starname, k=sim.kplanets__,
        initial_betas=getattr(sim, '_initial_betas', None),
        # The freeze script uses the configured discard as *sweeps*, not steps.
        freeze_step=(sim.reddemcee_discard * sim.sampler_setup.nsteps
                     if getattr(sim, 'endit_script', None) == 'endit_freeze1.scr' else None),
        engine=sim.engine__.__name__, engine_version=getattr(sim.engine__, '__version__', None),
        settings=_fields(sim, ('engine_config', 'run_config', 'cherry', 'astrometry_mode',
                               'initialisation', 'inherit_betas',
                               'gdr4_transit_binning', 'gdr4_transit_acceleration',
                               'astrometry_backend', 'rv_time_scale', 'astrometry_reference',
                               'starmass', 'starmass_err', 'stellar_metallicity', 'stellar_radius',
                               'use_fit', 'evidence_method', 'rotation_period')),
        evidence_estimator=getattr(sim, '_evidence_estimator', None) if sim.switch_evidence else None,
        statistics=stats, blocks=blocks, orbits=orbits,
        fit=_fields(sim, ('ajuste', 'fit_max', 'fit_maxlike', 'fit_mean', 'fit_median')),
        parameters=[dict(_fields(p, fields), derived=i >= len(params))
                    for i, p in enumerate(iter_report_parameters(sim.model))],
        free_names=[p.name for p in params if p.fixed is None],
        instruments=getattr(sim, 'instrument_names_RV', None),
        epoch=getattr(sim, 'my_data_common_t', None),
        discard=getattr(sim, 'reddemcee_discard', 0), thin=getattr(sim, 'reddemcee_thin', 1))


def save_joint(group, joint, theta):
    from .astrometry.astrometry_inputs import encode_joint_inputs
    inputs = encode_joint_inputs({name: term.data for name, term in joint.terms.items()})
    # A binned transit's fitted CCD jitter is not the jitter of one observation.
    gaia = joint.terms['Gaia DR4']
    binning = gaia.geometry.metadata.get('transit_binning', {})
    if binning:
        inputs['Gaia DR4']['data']['metadata']['transit_binning'] = {
            key: binning[key] for key in ('counts', 'jitter_variance_factors') if key in binning}
    _write_json(group, 'joint', dict(
        inputs=inputs, reference=joint.reference, phase_epoch=joint.phase_epoch,
        transit_grid=hasattr(gaia, 'transit_orbit_grid'),
        offset_slice=[joint.offset_slice.start, joint.offset_slice.stop],
        velocity_index=joint.velocity_index, noise_indices=joint.noise_indices,
        orbit_slices=[[s.start, s.stop] for s in joint.orbit_slices],
        orbit_time_scale=joint.orbit_time_scale,
        theta=physical_orbit_parameters(theta, joint.orbit_transforms)))


def load_joint(group):
    from .astrometry.astrometry_inputs import decode_joint_inputs
    from .astrometry.joint_astrometry import JointAstrometry
    data = read_json(group, 'joint')
    theta = np.asarray(data.pop('theta'), dtype=float)
    inputs = decode_joint_inputs(data.pop('inputs'))
    data['reference'] = np.asarray(data['reference'], dtype=float)
    data['offset_slice'] = slice(*data['offset_slice'])
    data['orbit_slices'] = [slice(*s) for s in data['orbit_slices']]
    accelerated = data.pop('transit_grid')
    joint = JointAstrometry(inputs, **data)
    if accelerated:
        from .astrometry.transit_orbits import TransitOrbitGrid
        gaia = joint.terms['Gaia DR4']
        gaia.transit_orbit_grid = TransitOrbitGrid(gaia.orbit_elapsed, gaia.geometry.transit_id)
    return joint, theta


def _save_sampler(sim, out, meta):
    sized = meta['storage'] == 'size'
    budget = size_budget(sim) if sized else None
    # Bound the as-yet unwritten JSON and HDF5 object headers conservatively.
    reserve = len(json.dumps(_plain(meta)).encode()) + 16_384 if sized else 0
    if meta['engine'] == 'dynesty':
        from dynesty.utils import resample_equal
        samples = sim.sampler
        weights = np.exp(samples['logwt'] - samples['logz'][-1])
        if sim._joint_settings:
            arrays = dict(chain=sim.chain[0][:, None, :], log_like=sim.likes[0][:, None],
                          log_prob=sim.posts[0][:, None])
        else:
            indices = resample_equal(np.arange(weights.size), weights / weights.sum(),
                                     rstate=np.random.default_rng(0))
            arrays = dict(chain=samples['samples'][indices, None, :],
                          log_like=samples['logl'][indices, None])
        if sized:
            meta.update(discard=0, thin=1)
            return save_posterior(out, meta, arrays, len(arrays['chain']), budget, reserve)
        cold = out.create_group('cold')
        for name, values in arrays.items():
            cold[name] = values
        if meta['storage'] == 'full':
            native = out.create_group('dynesty')
            for key in ('samples', 'logwt', 'logz', 'logzerr', 'logl'):
                native[key] = samples[key]
        return
    history = out.create_group('history')
    from .evidence_diagnostics import save_evidence_series
    betas = sim.sampler.get_betas()
    histories = {'betas': betas}
    for key in ('tsw', 'smd'):
        if sim.engine_config.get(key + '_history'):
            histories[key] = getattr(sim.sampler, 'get_' + key)()
    if getattr(sim, 'autocorr_time', None) is not None:
        history['autocorr_time'] = sim.autocorr_time
    if sized:
        keep, omitted, suggested_overhead = history_plan(sim, out, meta, histories, budget, reserve)
    else:
        keep = set(histories) | {'median_log_like', 'evidence_series'}
    for key, values in histories.items():
        if key in keep:
            history[key] = values
    if 'median_log_like' in keep:
        with stage(sim, 'likelihood_diagnostics'):
            save_evidence_series(sim, out, betas, evidence=sim.switch_evidence and 'evidence_series' in keep)
    if meta['storage'] == 'full':
        # Keep the original checkpoint with all temperatures, including RNG state.
        # A caller may switch to 'full' *after* sampling into job-local scratch.
        if getattr(sim, '_scratch_directory', None):
            import shutil
            from .cloak.run_cleanup import _backend_files, _directory
            dest = Path(sim.saveplace) / 'restore' / 'backends'
            _directory(dest)
            paths, _ = _backend_files(sim, sim._scratch_directory)
            for path in paths:
                if not path.is_file() or path.is_symlink() or (dest / path.name).is_symlink():
                    raise ValueError(f'Invalid scratch checkpoint: {path.name}')
                shutil.copy2(path, dest / path.name)
        meta['backend'] = sim.backend_name
        meta['ntemps'] = sim.sampler_setup.ntemps
        return
    if sized:
        with stage(sim, 'posterior_storage'):
            return _save_cold(sim, out, meta, betas.shape[1], budget, reserve, omitted, suggested_overhead)
    with h5py.File(sim._backend_path('_0.h5'), 'r') as raw:
        source = raw['mcmc']
        cold = out.create_group('cold')
        cold.attrs['iteration'] = source.attrs['iteration']
        for name in SAMPLES:
            source.copy(name, cold)


def _save_cold(sim, out, meta, n, budget, reserve, omitted, suggested_overhead):
    discard, thin = meta['discard'], meta['thin']
    count = (n - discard) // thin
    snapshot = getattr(sim, '_post_cache', {}).get('snapshot')
    if snapshot is not None and budget is None:
        return save_posterior(out, meta, snapshot, n, budget, reserve, omitted,
                              suggested_overhead, preselected=True)
    if sim.cherry['cherry']:
        # Re-saving after postprocess or using the eager backend.
        with h5py.File(sim._backend_path('_0.h5'), 'r') as raw:
            arrays = {name: raw['mcmc'][name] for name in SAMPLES}
            return save_posterior(out, meta, arrays, n, budget, reserve, omitted,
                                  suggested_overhead, raw_backend=True)
    cold = dict(chain=sim.chain[0], log_like=sim.likes[0], log_prob=sim.posts[0])
    arrays = {name: values.reshape(count, -1, *values.shape[1:]) for name, values in cold.items()}
    return save_posterior(out, meta, arrays, n, budget, reserve, omitted, suggested_overhead)


def _activity_inputs(sim):
    # Retain time series, not source filenames or the entire data wrapper.
    wrapper = getattr(sim, 'data_wrapper', None)
    if wrapper is None:
        return []
    rv = wrapper['RV']
    series = []
    for dataset in rv.get('diagnostics', ()):
        for index in dataset['indices']:
            if not index['skipped_reason']:
                series.append(dict(instrument=dataset['instrument'], name=index['original_label'],
                                   time=dataset['time'] - sim.my_data_common_t,
                                   values=index['values'], errors=index['errors']
                                   if index['errors_provided'] else None))
    if not rv.get('diagnostics'):
        for number, frame in enumerate(rv.get('data', ()), 1):
            for key in frame:
                if key.startswith('Staract '):
                    series.append(dict(instrument=number, name=key + ' (scaled)',
                                       time=frame['BJD'].to_numpy() - sim.my_data_common_t,
                                       values=frame[key].to_numpy(), errors=None))
    return series


def save_results(sim):
    """Commit a complete snapshot atomically, before backend cleanup."""
    level = storage_level(sim)
    if level == 'none':
        return None
    theta = ParameterLayout(sim.model.mod_fixed).expand(sim.ajuste)
    meta = _metadata(sim, level, theta)
    path = Path(sim.saveplace) / 'restore' / 'results.h5'
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with h5py.File(pending, 'w') as out:
            out.attrs.update(format=FORMAT, schema_version=VERSION)
            if sim.switch_RV:
                activity = _activity_inputs(sim)
                if activity:
                    _write_json(out, 'activity', activity)
                rv = out.create_group('rv')
                for key in ('BJD', 'RV', 'eRV', 'Flag'):
                    rv[key] = sim.my_data[key].to_numpy()
                for key, values in zip(('model', 'residuals', 'variance'), sim._result_rv):
                    rv[key] = values
            if sim._joint_settings:
                save_joint(out, sim._temp_model_module.joint_astrometry, theta)
            elif sim.switch_AM:
                _write_json(out, 'am_diagnostics', getattr(sim, 'am_diagnostics', {}))
            if level != 'light':
                _save_sampler(sim, out, meta)
            _write_json(out, 'metadata', meta)
        if level == 'size':
            info = meta['retention']
            size = pending.stat().st_size
            if info['budget_bytes'] is not None and size > info['budget_bytes']:
                raise ValueError('Snapshot exceeds result_storage_size; increase the budget or use auto')
            if info['saved_draws'] < info['target_draws'] or info['omitted_history']:
                warnings.warn(f"Limited posterior storage: {info['saved_draws']:,} draws retained. "
                              f"Suggested budget: {info['suggested_mb']} MB including diagnostics.",
                              UserWarning, stacklevel=2)
        os.replace(pending, path)
        sim.result_storage_info = None
        if level == 'size':
            sim.result_storage_info = dict(info, size_bytes=size)
            sim.logger(f"Posterior snapshot: {info['saved_draws']:,} / {info['available_draws']:,} "
                       f"draws, {size / MB:.2f} MB. Suggested budget: {info['suggested_mb']} MB.")
    finally:
        pending.unlink(missing_ok=True)
    return path
