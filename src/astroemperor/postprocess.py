"""I/O and profiling helpers for completed reddemcee chains."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter, process_time

import numpy as np


@contextmanager
def stage(sim, name):
    """Account for wall and CPU time, excluding nested stages."""
    timers = getattr(sim, '_postprocess_clock', None)
    if timers is None:
        yield
        return
    parent = timers[-1] if timers else None
    started = perf_counter(), process_time()
    children = [0., 0.]
    timers.append(children)
    try:
        yield
    finally:
        timers.pop()
        wall, cpu = perf_counter() - started[0], process_time() - started[1]
        if parent is not None:
            parent[0] += wall
            parent[1] += cpu
        record = sim.postprocess_timings.setdefault(name, dict(wall_s=0., cpu_s=0.))
        record['wall_s'] += wall - children[0]
        record['cpu_s'] += cpu - children[1]


def prepare_backend(backend):
    """Align fresh uncompressed HDF datasets with reddemcee's 64-row writes.

    h5py's default splits both the walker and parameter axes. Reading a single
    temperature then needs tens of thousands of small, disjoint chunks.
    Never modify a populated checkpoint or a custom/filtered dataset.
    """
    for part in backend:
        with part.open('a') as f:
            group = f[part.name]
            if group.attrs['iteration'] != 0:
                raise ValueError('Cannot change layout of a populated backend')
            for key in ('chain', 'log_like', 'log_prob'):
                ds = group[key]
                if (len(ds) or ds.chunks is None or ds.chunks[1:] == ds.shape[1:]
                        or ds.compression or ds.shuffle or ds.fletcher32 or ds.scaleoffset is not None
                        or len(ds.attrs) or ds.maxshape[0] is not None):
                    continue
                row_bytes = ds.dtype.itemsize * int(np.prod(ds.shape[1:]))
                rows = 64
                while rows > 1 and rows * row_bytes > 8 * 1024**2:
                    rows //= 2
                if not row_bytes or row_bytes >= 2**32:
                    continue
                shape, maximum, dtype = ds.shape, ds.maxshape, ds.dtype
                del group[key]
                group.create_dataset(key, shape, maxshape=maximum, dtype=dtype,
                                     chunks=(rows, *shape[1:]))


def scratch_directory(sim):
    """Opt in to job-local storage for disposable backends only."""
    root = sim.backend_scratch
    if (root is None or sim.save_backends or sim.result_storage == 'full'
            or getattr(sim, '_cloak_managed_run', False)):
        return None
    root = Path(root).expanduser().resolve(strict=True)
    if sim.backend_name is not None and (
            not sim.backend_name or os.path.basename(sim.backend_name) != sim.backend_name):
        raise ValueError('backend_name must be a basename for scratch storage')
    nt, nw, sweeps, steps = map(int, sim.sampler_setup)
    minimum = nt * nw * sweeps * steps * (sim.model.ndim__ + 2) * 8
    if shutil.disk_usage(root).free < minimum:
        raise OSError(f'Insufficient backend_scratch space in {root}: need at least {minimum} bytes')
    return Path(tempfile.mkdtemp(prefix='emperor-', dir=root))
