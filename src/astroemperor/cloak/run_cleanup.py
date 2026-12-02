"""Delete only chain files owned by one completed CLOAK EMPEROR run.

Call after postprocessing and plotting. This leaves in-memory samples, saved
likelihoods/posteriors, summaries, diagnostics, tables, and figures available.
"""

from numbers import Integral
from pathlib import Path


def _directory(path):
    if path.is_symlink():
        raise ValueError('Refusing chain cleanup through symlink directory: ' + str(path))
    if path.exists() and not path.is_dir():
        raise ValueError('Chain cleanup expected a directory: ' + str(path))


def _backend_files(simulation, directory):
    engine = getattr(getattr(simulation, 'engine__', None), '__name__', None)
    config = getattr(simulation, 'engine_config', {}) or {}
    engine = engine or config.get('name')
    if engine not in ('reddemcee', 'dynesty'):
        reason = 'backend_engine_unavailable' if engine is None else 'unsupported_backend_engine:' + str(engine)
        return [], reason
    name = getattr(simulation, 'backend_name', None)
    if name is None:
        return [], 'backend_name_unavailable'
    if (not isinstance(name, str) or not name or name in ('.', '..') or
            '/' in name or '\\' in name or '\x00' in name):
        raise ValueError('Chain cleanup requires an exact backend basename')
    if engine == 'dynesty':
        return [directory / (name + '.pkl')], None
    paths = [directory / (name + '.h5')]
    setup = config.get('setup')
    try:
        count = setup[0] if setup is not None else config.get('ntemps', 0)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError('Chain cleanup requires an indexable configured sampler setup') from exc
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError('Chain cleanup requires a nonnegative configured temperature count')
    paths.extend(directory / (name + '_' + str(temperature) + '.h5')
                 for temperature in range(count))
    return paths, None


def cleanup_run_chains(simulation):
    """Remove the current run's exact backends and immediate samples/chains files.

    Directory and output-root guards are checked before any deletion. Neither
    backend wildcards nor recursive directory deletion are used. The profile's
    ``delete_chains_after_run`` flag enables this otherwise opt-in operation.
    """
    audit = {'schema': 'cloak-run-chain-cleanup-v1', 'status': 'skipped',
             'run_directory': None, 'deleted': [], 'skipped': [], 'errors': []}
    if not getattr(simulation, 'delete_chains_after_run', False):
        audit['reason'] = 'disabled'
        return audit
    saveplace = getattr(simulation, 'saveplace', None)
    if saveplace is None or not str(saveplace).strip():
        audit['reason'] = 'run_directory_unavailable'
        return audit
    run = Path(saveplace).expanduser().absolute()
    _directory(run)
    output = getattr(simulation, 'save_loc', None)
    if output is not None and str(output).strip():
        configured_root = Path(output).expanduser().absolute()
        root = configured_root.resolve()
        if not run.resolve().is_relative_to(root):
            raise ValueError('Chain cleanup run directory is outside Simulation.save_loc')
        # Inspect the unresolved run path as well: a symlink below save_loc
        # can point at a sibling run while still passing resolved containment.
        for component in (run, *run.parents):
            if component == configured_root:
                break
            if component.is_symlink():
                raise ValueError('Refusing chain cleanup through symlink directory: ' + str(component))
            if component.resolve() == root:
                break
    run = run.resolve()
    audit['run_directory'] = str(run)
    restore = run / 'restore'
    backends = restore / 'backends'
    samples = run / 'samples'
    chains = samples / 'chains'
    for directory in (restore, backends, samples, chains):
        _directory(directory)
    paths, backend_skip_reason = _backend_files(simulation, backends)
    if backend_skip_reason is not None:
        audit['skipped'].append({'path': str(backends), 'reason': backend_skip_reason})
    if chains.is_dir():
        paths.extend(sorted(chains.iterdir()))
    candidates = []
    for path in paths:
        if path.is_symlink():
            audit['skipped'].append({'path': str(path), 'reason': 'symlink_file'})
        elif not path.exists():
            continue
        elif not path.is_file():
            audit['skipped'].append({'path': str(path), 'reason': 'not_a_regular_file'})
        else:
            candidates.append(path)
    for path in candidates:
        try:
            # Check the path again in case a producer changed its type after
            # preflight; unlink never follows a final-component symlink.
            if path.is_symlink() or not path.is_file():
                audit['skipped'].append({'path': str(path), 'reason': 'file_changed_after_preflight'})
                continue
            path.unlink()
            audit['deleted'].append(str(path))
        except FileNotFoundError:
            continue
        except OSError as exc:
            audit['errors'].append({'path': str(path), 'reason': type(exc).__name__ + ': ' + str(exc)})
    audit['status'] = 'partial' if audit['errors'] else 'completed'
    if not audit['deleted'] and not audit['errors']:
        audit['reason'] = 'no_chain_files_deleted'
    return audit
