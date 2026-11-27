"""GJ699 tutorial 3SHO: parity and full 11 x 128 x 500 x 1 sampler benchmark.

Run: python tests/run_gj699_3sho_benchmark.py --output /tmp/gj699-3sho
All cases use the same notebook model, starts, ladder, priors and random states.
Timings include sampling, adaptation and in-memory chain storage, but exclude
model generation, pool startup, plotting and postprocessing. Pool startup is
reported separately. Individual MCMC trajectories may diverge after roundoff.
"""

import os
for _thread_variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                         'VECLIB_MAXIMUM_THREADS'):
    os.environ[_thread_variable] = '1'

import argparse
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np
import reddemcee

from astroemperor.support.vectorised.gp import compiled_loglike, semiseparable_loglike
from gp_3sho_case import (
    NOTEBOOK, NTEMPS, NWALKERS, NSWEEPS, NSTEPS, SEED, SETUP,
    generated_module, simulation, starting_positions,
)


def sample(sim, module, positions, vectorised, workers):
    start = time.perf_counter()
    # Match EMPEROR's multiprocessing mode 1 on macOS. Workers inherit the
    # generated module and each owns an independent copy of its scalar GP.
    pool = multiprocessing.get_context('fork').Pool(workers) if workers else None
    startup = time.perf_counter() - start
    np.random.seed(SEED)
    config = sim.engine_config
    sampler = reddemcee.PTSampler(
        NWALKERS, sim.model.ndim__, module.my_likelihood, module.my_prior,
        ntemps=NTEMPS, betas=config['betas'], vectorize=vectorised, pool=pool,
        tsw_history=config['tsw_history'], smd_history=config['smd_history'],
        adapt_tau=config['adapt_tau'], adapt_nu=config['adapt_nu'], adapt_mode=config['adapt_mode'])
    sampler._random.set_state(np.random.RandomState(SEED).get_state())
    sampler.D_ = np.diff(np.asarray(sim.model.get_attr_param('limits', flat=True))[sim.model.C_]).ravel()
    try:
        start = time.perf_counter()
        sampler.run_mcmc(positions.copy(), nsweeps=NSWEEPS, nsteps=NSTEPS, progress=False)
        seconds = time.perf_counter() - start
        chain = sampler.get_chain()
        assert chain.shape == (NTEMPS, NSWEEPS * NSTEPS, NWALKERS, sim.model.ndim__)
        assert np.isfinite(chain).all()
        assert np.isfinite(sampler.get_log_like()).all()
        cold = chain[0, int(NSWEEPS * .3):]
        period = cold[..., 0]
        assert ((period >= 3.12) & (period <= 3.19)).all()
        return dict(seconds=seconds, pool_startup_seconds=startup,
                    chain_shape=list(chain.shape),
                    cold_period_quantiles=np.quantile(period, [.16, .5, .84]).tolist()), chain[:, -1].copy()
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def run(output, workers=8, cases=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sim = simulation(output)
    native = generated_module(sim, output, True)
    scalar = generated_module(sim, output, False)
    positions = starting_positions(sim, native)
    points = positions.reshape(-1, sim.model.ndim__)
    expected = np.array([scalar.my_likelihood(point) for point in points])
    actual = native.my_likelihood(points)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-7)
    np.testing.assert_allclose(native.my_prior(points), [scalar.my_prior(point) for point in points],
                               rtol=1e-12)
    print(f'GJ699 3SHO: {len(native.Y_)} observations, {sim.model.ndim__} parameters; setup={SETUP}', flush=True)
    print(f'Maximum starting log-likelihood difference: {max(abs(actual - expected)):.3g}', flush=True)
    summary = dict(notebook=str(NOTEBOOK), setup=SETUP, observations=len(native.Y_),
                   ndim=sim.model.ndim__, seed=SEED, workers=workers,
                   max_starting_likelihood_difference=float(max(abs(actual - expected))),
                   likelihood_seconds={}, sampler={})
    # Per-temperature red/blue moves submit at most 64 walkers, with prior
    # rejection reducing that count. Also measure the full ensemble separately.
    for size in (32, 64, 128, NTEMPS * NWALKERS):
        functions = {
            'scalar': lambda: [scalar.my_likelihood(point) for point in points[:size]],
            'batched_celerite': lambda: native.my_likelihood(points[:size]),
        }
        for name, function in functions.items():
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                function()
                samples.append(time.perf_counter() - start)
            summary['likelihood_seconds'][f'{name}_{size}'] = float(np.median(samples))
    available = [('batched_celerite', native, True, 0, compiled_loglike),
                 ('batched_numpy', native, True, 0, semiseparable_loglike),
                 ('scalar_serial', scalar, False, 0, None),
                 ('scalar_pool', scalar, False, workers, None)]
    for name, module, vectorised, nworkers, solver in available:
        if cases and name not in cases:
            continue
        if solver is not None:
            native.my_likelihood.solver = solver
        result, last = sample(sim, module, positions, vectorised, nworkers)
        # Verify the implemented density at sampled endpoints, independently of
        # trajectory equality (small rounding changes can alter accept/reject).
        last = last.reshape(-1, sim.model.ndim__)
        reference = np.array([scalar.my_likelihood(point) for point in last])
        native.my_likelihood.solver = compiled_loglike
        evaluated = native.my_likelihood(last)
        np.testing.assert_allclose(evaluated, reference, rtol=1e-10, atol=1e-7)
        result['max_final_likelihood_difference'] = float(np.max(abs(evaluated - reference)))
        summary['sampler'][name] = result
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'{name}: {result["seconds"]:.3f}s; pool startup {result["pool_startup_seconds"]:.3f}s', flush=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cases', nargs='+', choices=['batched_celerite', 'batched_numpy',
                                                     'scalar_serial', 'scalar_pool'])
    args = parser.parse_args()
    run(args.output or tempfile.mkdtemp(prefix='astroemperor-gj699-3sho-'), args.workers, args.cases)
