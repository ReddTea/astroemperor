# Backends and Parallelisation

For `reddemcee` runs, you can choose how samples are stored and how likelihoods are evaluated. The storage backend works independently of multiprocessing and vectorisation.

## Storage backends

`EMPEROR` exposes two storage backends:

| Setting | Backend | Behaviour |
| --- | --- | --- |
| `sim.backend_bool = False` | RAM (`PTBackend`) | Stores samples in memory, then exports them to HDF5 after sampling. Uses more RAM and avoids disk writes during sampling. |
| `sim.backend_bool = True` | Disk (`PTHDFBackend`) | Writes samples to HDF5 during sampling. Uses less RAM, with additional disk I/O. |

Leaving `backend_bool` unset, or setting it to `None`, selects RAM. RAM mode still saves and reloads your results for postprocessing; it does not discard them. Both backends support scalar and vectorised likelihoods.

```python
sim.backend_bool = False
```

You can customise the output prefix with `sim.backend_name`:

```python
sim.backend_name = 'my_run'
```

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
sim.engine_config['vectorised'] = False
sim.multiprocess_method = 1
sim.cores__ = 4
```

More workers can add communication overhead, so increasing the worker count does not always improve sampling speed.

## Vectorisation

Vectorisation evaluates batches of walkers together using array operations:

| Setting | Behaviour |
| --- | --- |
| `sim.engine_config['vectorised'] = False` | Evaluates one parameter vector per call. Can use a multiprocessing pool. This is the default. |
| `sim.engine_config['vectorised'] = True` | Evaluates batches of parameter vectors. Bypasses the multiprocessing pool. |

Native batch calculations cover RV models, Hipparcos/Gaia astrometry, shared RV + Gaia DR4 models, and built-in priors. GP, instrument-local moving average, and custom prior components retain scalar adapters where required. Scalar calls remain available for plots and diagnostics.

```python
sim.set_engine('reddemcee')
sim.engine_config['vectorised'] = True
sim.backend_bool = False
```

In vectorised mode, `multiprocess_method` and `cores__` do not control likelihood evaluation. Plotting can still use `cores__` independently.

The vectorised implementations live in `astroemperor.support.vectorised`; generated scripts import their batch models, likelihoods, and priors from this package.

## Optional Numba astrometric backend

Install the optional dependencies with `pip install 'astroemperor[numba]'`, then select:

```python
sim.set_engine('reddemcee')
sim.engine_config['vectorised'] = True
sim.astrometry_backend = 'numba'  # default: 'numpy'
```

The compiled path currently supports `GDR4_ONLY` with diagonal measurement covariance and no calibration terms. Other joint modes, dense covariance, or calibration terms issue a warning and retain the NumPy implementation. Selecting Numba without installing its optional dependency gives an installation error.

The existing Kepler solver and scalar diagnostics are unchanged. Numba fuses the trajectory and diagonal Gaussian calculations, uses one thread with `fastmath=False`, and caches compiled code. The first call can take longer because of compilation; subsequent calls reuse it. This works with both transit binning and transit orbital acceleration and does not change their data/noise semantics. Select `'numpy'` to restore the default implementation.
