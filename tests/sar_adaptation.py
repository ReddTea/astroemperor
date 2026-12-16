"""Short SAR diagnostics for an EMPEROR-generated model, without saving full chains."""
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def sample_history(script, output):
    # Import by name so reddemcee's spawned likelihood workers can also import
    # the module. The generated main guard keeps its ordinary run from firing.
    script = Path(script).resolve()
    sys.path.insert(0, str(script.parent))
    model = import_module(script.stem)
    sampler = model.sampler
    if sampler.config_adaptation_mode != 'SAR' or model.nsteps != 1:
        raise ValueError('This diagnostic requires SAR and one step per sweep')
    n, nt = model.nsweeps, model.ntemps
    beta = np.empty((nt, n))
    swaps = np.empty((n, nt - 1))
    smd = np.empty_like(swaps)
    cold = np.empty(n)
    elapsed = np.empty(n)
    start = perf_counter()
    for i, state in enumerate(sampler.sample(model.p1, nsweeps=n, nsteps=1, store=False)):
        beta[:, i] = state.betas
        swaps[i] = sampler.ts_accepted
        smd[i] = sampler.smd
        cold[i] = np.median(state[0].log_like)
        elapsed[i] = perf_counter() - start
        if (i + 1) % 1000 == 0:
            print(f'{i+1:,}/{n:,} sweeps · {elapsed[i]:.1f} s', flush=True)
    if not (np.all(np.isfinite(beta)) and np.all(np.diff(beta, axis=0) < 0)
            and np.all(beta[0] == 1) and np.all(beta[-1] == 0)
            and np.isfinite(swaps).all() and np.all((swaps >= 0) & (swaps <= 1))):
        raise ValueError('Invalid temperature ladder or swap history')
    np.savez_compressed(output, beta=beta, swaps=swaps, smd=smd, logl=cold,
                        elapsed=elapsed, seconds=elapsed[-1])


if __name__ == '__main__':
    sample_history(*sys.argv[1:])
