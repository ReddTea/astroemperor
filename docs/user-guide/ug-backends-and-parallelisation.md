# Backends and Parallelisation

For `reddemcee` runs, you can choose how samples are stored and how likelihoods are evaluated. The storage backend works independently of multiprocessing and vectorisation.

## Storage backends

`EMPEROR` exposes two storage backends:

| Setting | Backend | Behaviour |
| --- | --- | --- |
| `sim.backend_bool = False` | RAM (`PTBackend`) | Stores samples in memory, then exports them to HDF5 after sampling. Uses more RAM and avoids disk writes during sampling. |
| `sim.backend_bool = True` | Disk (`PTHDFBackend`) | Writes samples to HDF5 during sampling. Uses less RAM, with additional disk I/O. |

Disk is the default. Set `sim.backend_bool = False` for RAM sampling. Both modes use HDF5 for postprocessing. By default, `sim.save_backends = False` removes the model’s backend files after successful `autorun()` processing, not after a standalone `run()`. Set `sim.save_backends = True` to keep them.

```python
sim.backend_bool = False
```

You can customise the output prefix with `sim.backend_name`:

```python
sim.backend_name = 'my_run'
```

### Memory during analysis

Both modes reload the HDF5 files after sampling. Standard reddemcee
post-processing reads one temperature at a time for autocorrelation,
keeps the retained cold samples in RAM, and reads hotter temperatures
when requested (e.g. `sim.chain[3]`). The same applies to `sim.likes`
and `sim.posts`. Individual hot reads are temporary: copy or assign the
returned array if you need to reuse it. Explicit conversion with
`np.asarray(sim.chain)` loads the entire retained stack. For the old
eager array interface set `sim.run_config['stream_postprocess'] = False`
after selecting the engine. CLOAK-managed runs keep the eager path because
their files may be removed while callers still use the results.

Evidence estimators still read the likelihoods they require. This does
not thin the stored chain, change the burn-in or drop any temperatures.
`sim.save_backends = False` removes HDF5 backends during successful
`autorun` cleanup, after plots and logs, not on return from `run()`.

### Profiling and shared filesystems

Each completed postprocess writes `restore/postprocess_timings.json`. The same
per-stage timings are available in `sim.postprocess_timings` and in the time
table. Times are exclusive: e.g. `likelihood_read` is not included again in
`evidence`, and `diagnostic_read` is separate from `likelihood_diagnostics`.
Wall time includes waits; process CPU adds the work of threads. A large wall
versus CPU gap suggests waiting, not necessarily disk I/O. Plotting, the sampler
and HTML rendering are outside the postprocessing timer.

The HDF writer groups whole walker ensembles into chunks. Streamed analysis
reuses the evidence estimator's production likelihoods for the log and
diagnostics. With `result_storage='auto'` and posterior filtering, the same
unfiltered snapshot rows are selected before filtering, without a second
cold-chain read. All temperatures still contribute to autocorrelation
diagnostics. FFTs use up to four of the configured `vectorise_workers`.
No extra burn-in, walker selection or thinning is applied.

If the results directory is on a busy shared filesystem, point **only the
temporary backends** at a writable, job-local disk before sampling:

```python
import os
sim.backend_scratch = os.environ['LOCAL_SCRATCH']  # if provided by your cluster
sim.result_storage = 'auto'
sim.save_backends = False
```

Alternatively export `ASTROEMPEROR_BACKEND_SCRATCH` before creating the
simulation. The default is to use the normal output directory. Verify that the
path is actually local and has sufficient space **per concurrent job**. Allow
at least `8 * ntemps * nwalkers * nsweeps * nsteps * (ndim + 2)` bytes plus HDF
overhead and headroom. At 12 × 512 × 40,000 × 1 and 29 dimensions the raw
payload alone is about 57 GiB. Do not use a RAM-backed disk unless it is
included in your memory reservation.

Each model gets a unique directory. Successful `autorun()` cleans only its
own disposable files; standalone `run()` and failed runs leave them in place.
Job-local files may disappear when a scheduler releases a node. The portable
results, final ensemble, logs and plots remain under the normal run directory.
Set `save_backends=True` or `result_storage='full'` before sampling to keep the
original backends there instead. CLOAK-managed runs use their own cleanup.

## Multiprocessing

Multiprocessing distributes scalar likelihood evaluations among workers. Set `sim.multiprocess_method` to select a pool:

| Method | Pool | Behaviour |
| --- | --- | --- |
| `0` | None | Evaluates parameter vectors serially in one process. |
| `1` | `multiprocessing.Pool` | Uses separate worker processes; the default method. |
| `2` | `multiprocess.Pool` | Uses an alternative process pool. |
| `3` | `multiprocessing.pool.ThreadPool` | Uses threads within one process. |
| `4` | `pathos.multiprocessing.ProcessingPool` | Uses a Pathos process pool. |
| `5` | `schwimmbad.SerialPool` | Uses a serial pool interface. |
| `6` | `schwimmbad.JoblibPool` | Uses a Joblib pool. |
| `7` | `schwimmbad.MultiPool` | Uses a Schwimmbad process pool. |

Methods `2` and `4`–`7` require the corresponding optional libraries. `sim.cores__` sets the worker count for methods `1` and `2`; the other pool implementations currently use their default sizes.

For example, to use four worker processes:

```python
sim.set_engine('reddemcee')
sim.engine_config.update(vectorise=False, batch_temperatures=False)
sim.multiprocess_method = 1
sim.cores__ = 4
```

More workers can add communication overhead, so increasing the worker count does not always improve sampling speed.

## Vectorisation

Vectorisation evaluates batches of walkers together using array operations:

| Setting | Behaviour |
| --- | --- |
| `sim.engine_config['vectorise'] = False` | Evaluates one parameter vector per call. Can use a multiprocessing pool. Also set `batch_temperatures=False`. |
| `sim.engine_config['vectorise'] = True` | Evaluates batches of parameter vectors. Bypasses the multiprocessing pool. This is the default. |

Native batch calculations cover RV models, Hipparcos/Gaia astrometry, shared RV + Gaia DR4 models, and built-in priors. GP, instrument-local moving average, and custom prior components retain scalar adapters where required. Scalar calls remain available for plots and diagnostics.

```python
sim.set_engine('reddemcee')
sim.engine_config['vectorise'] = True
sim.backend_bool = False
```

In vectorised mode, `multiprocess_method` and `cores__` do not control likelihood evaluation. Plotting can still use `cores__` independently.

For parallel vectorised evaluation, set `sim.engine_config['vectorise_workers'] = 8`
(or another positive count). One is the serial default. Spawned workers
load the likelihood without constructing a sampler, initial positions
or an HDF5 writer. Compatible RV inputs and joint astrometric data are
memory-mapped read-only from the run's temporary directory. Keep that
directory available to the workers. Custom RV models can fall back to the
DataFrame loader.

Use `vectorise` for the configuration key and reddemcee sampler keyword. Older examples used `vectorised`; update interactive code to the new spelling. Saved CLOAK run configurations migrate the old key automatically.

The vectorised implementations live in `astroemperor.support.vectorised`; generated scripts import their batch models, likelihoods, and priors from this package.

## Batching temperatures and sampler JIT

The newer reddemcee execution settings are also available through `engine_config`:

```python
sim.set_engine('reddemcee')
sim.engine_config['vectorise'] = True
sim.engine_config['batch_temperatures'] = True
sim.engine_config['jit'] = False
sim.engine_config['seed'] = 1234
```

`batch_temperatures=True` combines likelihood and prior evaluations across temperatures. It requires vectorisation and two-split Stretch, DE or DE-snooker moves, including weighted mixtures. Both RAM and HDF5 storage are supported. Temperature batching is enabled by default with one vectorised worker.

With `jit=False`, reddemcee uses its native C batch implementation when built, otherwise NumPy. Setting `jit=True` uses its optional Numba kernels for proposals, swaps, and reweighting; install `reddemcee[fast]` if needed. First use includes compilation, so account for warm-up when timing runs. This sampler setting is independent of `sim.astrometry_backend='numba'`, which accelerates the astrometric likelihood.

Set `seed` after `set_engine('reddemcee')` to reproduce fresh runs with the same data, model, and execution settings. The seed controls initial walkers, proposals and swaps, stellar-mass uncertainty in derived masses and semi-major axes, and optional Gaussian-mixture fits. These use private random streams without reseeding global NumPy. The default `None` leaves runs unseeded.

Batched and non-batched modes can consume random draws differently; the same seed need not produce identical chains across modes or numerical environments. A restored reddemcee checkpoint retains its saved sampler RNG stream.

## Optional Numba astrometric backend

Install the optional dependencies with `pip install 'astroemperor[numba]'`, then select:

```python
sim.set_engine('reddemcee')
sim.engine_config['vectorise'] = True
sim.astrometry_backend = 'numba'  # default: 'numpy'
```

All three joint modes support Numba. In `GDR4_ONLY` and `GDR4_HIAD`, Numba evaluates the along-scan trajectory and Gaussian likelihood for independent epochs. In `GDR4_HCAT`, it evaluates the Hipparcos scan trajectory, then NumPy projects it through the fixed catalogue operator and evaluates the full five-parameter covariance, including propagated jitter. The underlying Hipparcos scans are not counted as a second likelihood.

An epoch dataset with dense covariance or calibration terms falls back to vectorised NumPy with a warning. Other supported missions still use Numba. The generated model's `loglike_AM_vectorised.term_backends` shows the trajectory backend for each dataset. Selecting Numba without installing its optional dependency gives an installation error.

The existing Kepler solver and scalar diagnostics are unchanged. Numba fuses the trajectory and diagonal Gaussian calculations, uses one thread with `fastmath=False`, and caches compiled code. The first call can take longer because of compilation; subsequent calls reuse it. This works with both transit binning and transit orbital acceleration and does not change their data/noise semantics. Select `'numpy'` to restore the default implementation.
