# Model Management

Modelling is done via `blocks`, which are objects containing a specific part of the overall model. Each block represents a single function, and contains its associated parameters (in `specs` objects), and all relevant metadata (e.g. model name, LaTeX representation, cardinality, dimensionality, python dependencies, and script-writing routines). `Specs`, in turn, hold their own metadata for each parameter (e.g. parameter name, units, boundaries, and prior distribution). After a run is executed, its results are stored locally and accessed by the main script for post-processing.

There are two ways of adding `blocks` in `emperor`, manually, and through the automatic mode. We start by making a short summary of each available block for the automatic mode, and we show how to use them in the code.

## Blocks




### Keplerian Block

One parameterisation extensively used in the literature, corresponds to (P, K, \\(\phi\\), $e$, \\(\bar{\omega}\\)), representing the period, semi-amplitude, phase of pericentre passage, eccentricity and longitude of periastron, respectively.

Alternatively, [Hou et al.](https://arxiv.org/abs/1104.2612) propose an equivalent set (P, \\(K_c\\), \\(K_s\\), \\(e_c\\), \\(e_s\\)), where 


\\[K_c = \sqrt{K}\cos(\phi), \,\, K_s = \sqrt{K}\sin(\phi) \\]

\\[e_c = \sqrt{e}\cos(\bar{\omega}), \,\,\,\,\,\, e_s = \sqrt{e}\sin(\bar{\omega})\\]

This re-parameterisation is used to bound periodically both \\(\bar{\omega}\\) and \\(\phi\\), improving the performance of the sampler while linearising these circular parameters.

In EMPEROR, `T_0` is the **time of periastron** in days relative to the orbital reference epoch, not an absolute Julian date or a time of inferior conjunction. Its equivalent phase in radians is `-2 * np.pi * T_0 / P` modulo a full turn.

The following table lists the exact parameter names in sampling order. Append
the planet number when setting a condition (e.g. `lPeriod 1` or `T_0 2`).

| Code | Sampled parameters |
| --- | --- |
| 0 | `Period`, `Amplitude`, `Phase`, `Eccentricity`, `Longitude` |
| 1 | `Period`, `Amplitude`, `Phase`, `Ecc_sin`, `Ecc_cos` |
| 2 | `lPeriod`, `Amp_sin`, `Amp_cos`, `Ecc_sin`, `Ecc_cos` |
| 3 | `Period`, `Amplitude`, `T_0`, `Eccentricity`, `Longitude` |
| 4 | `Period`, `Amplitude`, `T_0`, `Ecc_sin`, `Ecc_cos` |
| 5 | `Period`, `Amplitude`, `M0`, `Eccentricity`, `Longitude` |
| 6 | `lPeriod`, `Amplitude`, `Phase`, `Eccentricity`, `Longitude` |
| 7 | `lPeriod`, `Amplitude`, `Phase`, `Ecc_sin`, `Ecc_cos` |

`lPeriod` is the natural logarithm of the period in days. Use
`np.log([1.1, 10_000]).tolist()` for a 1.1–10,000 day interval in codes 2, 6
and 7. Code 5 uses the same mean anomaly at the reference epoch (radians) as
code 0, under the name `M0`. Astrometric blocks append `Inclination` and
`Omega` in radians. Conditions apply to sampled parameters: for code 2,
`Amplitude` is derived from the two components, not a sampled coordinate.

Adding Keplerians is done when calling the `autorun` method. Furthermore, `emperor` also estimates the minimum-mass and semi-major axis of each planet if the mass of the star is provided.


For example, if we want to use the (P, A, \\(T_0\\), \\(e_c\\), \\(e_s\\)) parameterisation, and evaluate the model with one, then two, and then three Keplerian signals, we simply do:


```python
sim.starmass = 1.12  # mass for 51 Peg
sim.keplerian_parameterisation = 4  # as seen in the table
sim.autorun(1, 3)  # from 1 Keplerian, to 3 Keplerians
```

An integer applies to every planet. A list specifies one code per planet, in
order. For example, the following fits two planets, the first using
`Ecc_sin 1` and `Ecc_cos 1` and the second using `T_0 2`:

```python
sim.keplerian_parameterisation = [1, 3]
sim.autorun(2, 2)
```

Set the codes before building the model. A list does not add planets by itself;
provide enough entries for the largest model you intend to fit. The joint
Gaia DR4 modes support all eight codes with `use_c=False`. Equal physical
orbits give the same predictions, but the priors on sampled coordinates differ.



### Sinusoid Block

This sinusoid can be used for modelling the magnetic cycle.
\\[S_{i}(t) = K_i \cos{(\omega_i t + \phi_i)}\\]

```python
sim.sinusoid = True  # adds a sinusoid
sim.autorun(0, 0)  # no Keplerians, it will evaluate just the sinusoid
```



### Offset Block
The acceleration function \\(\Gamma\\) models offsets and accelerations:
\\[\Gamma_{i, \mathrm{INS}}(t_i, a) = \sum{\frac{\partial^a \gamma}{\partial^a dt} \cdot t^a}\\]

For orders greater than zero, it is assumed that the linear trend is mainly caused by the observed system, and contributions per instrument are detrended in the image reduction. In this way, accelerations are shared among instruments, giving the more familiar notation \\[\Gamma_{i, \mathrm{INS}}(t_i, a=1) = \gamma_{\mathrm{INS}} + \dot{\gamma} \cdot t_i\\].

This is why the first term is handled by the Offset Block, while the rest by the Acceleration Block. The Offset Block will have one parameter per instrument.


### Acceleration Block
The acceleration can be set as:

```python
sim.acceleration = 0
```

A value of 0 will use only offsets. A value of 1, offsets plus a common linear acceleration. And so on.


### Jitter Block
Jitter represents additional white noise beyond the instrumental error \\(\sigma_{i}\\) , often linked to stellar activity.
Jitter increases the uncertainty in the hypothesis, providing a more conservative posterior estimate:
\\[p(D | \pmb{\theta}) = \prod_{\mathrm{INS}}\prod_i^N \sqrt{\frac{1}{2 \pi (\sigma_i^2 + \sigma_{\mathrm{INS}}^2)}} \exp{(- \frac{\xi_i^2}{2 (\sigma_i^2 + \sigma_{\mathrm{INS}}^2)})}\\]


### Moving Average Block
A low-pass filter to smooth the signal by removing correlated noise with the previous q residuals, where q is the order of the moving average:

\\[R_{i,\mathrm{INS}} = \sum_{q}\Phi_{\mathrm{INS},q} \exp(\frac{-|t_{i-q}-t_i|}{\tau_{\mathrm{INS},q}}) \xi_{i-q,\mathrm{INS}}\\]

With \\(\Phi_{\mathrm{INS},q}\\) the Moving Average Coefficient, \\(\tau_{\mathrm{INS},q}\\) the characteristic timescale (decay over time factor) and \\(\xi\\) the residuals. If \\(q=0\\), only white noise is modelled, and for \\(q \geq 1\\) higher orders of correlated noise can be captured.

The moving average customisation options are handled through a dictionary. To select if you want to use it per instrument or shared, rely on the `global` keyword, and for the order, `order`.

```python
sim.moav['global'] = False
sim.moav['order'] = 0
```


### Stellar Activity Block

This `Block` represents linear correlations with activity indices, which could be chromospheric stellar activity proxies (e.g. the S-index or log RHK) or line asymmetry measurements (e.g. full width at half maximum, bisector index slope). Indices need to be included in the input data, and they enter the model via

\\[ A\_{i,\mathrm{INS}} = \sum\_{\mathcal{A}} \mathcal{C}\_{\mathcal{A},\mathrm{INS}} \cdot \mathcal{A}\_{i,\mathrm{INS}} \\]

where \\(\mathcal{A}\_{i,\mathrm{INS}}\\) denotes each measured activity index, and \\(\mathcal{C}\_{\mathcal{A},\mathrm{INS}}\\) is the corresponding coefficient (the first-order Taylor expansion of the RV dependence on that index).

To use this model simply add the line:

```python
sim.switch_SA = True
```

### Magnetic Cycle Block
Used to model Magnetic Cycles:

\\[M(t) = K_1 \cos{(\omega_1 t + \phi_1)} + K_2 \cos{(2\omega_1 t + \phi_2)}\\]


To use, add the line:
```python
sim.magnetic_cycle = True
```

### Celerite Block

The celerite mode must be turned on or off with `switch_celerite`.
The `celerite` kernel must be added through a dictionary. Terms are additive, and they go in as a list. Their respective parameterisation must be defined as in:

```python
sim.switch_celerite = True
sim.my_kernel = {'terms':['RotationTerm'],
                 'params':[{'period':None,
                            'sigma':None,
                            'Q0':None,
                            'dQ':None,
                            'f':None}]
                            }
```

The order of the parameters defined in my_kernel is important! It should match the parameter order in the terminal.

Please refer to the excellent documentation of [celerite2](https://celerite2.readthedocs.io/en/latest/api/python/#model-building).

For `reddemcee`, enable batch evaluation with:

```python
sim.engine_config['vectorise'] = True
sim.engine_config['gp_solver'] = 'celerite'  # default: compiled solves
sim.engine_config['gp_chunk_size'] = 1024   # maximum points per internal chunk
```

Supported additive Real, SHO, Matern-3/2, Rotation and GonzRotation kernels
evaluate the RV mean, jitter and kernel coefficients over batches. The default
uses celerite2's compiled factorisation and solve separately for each point,
without rebuilding GP objects. An alternative, `gp_solver='numpy'`, batches the
semiseparable solver across points with a recurrence over observations. For
small per-temperature walker batches, the compiled solver is usually faster;
benchmark your workload before switching. Both paths preserve the structured
covariance algorithm and bound temporary storage with `gp_chunk_size`.

Sampling computes the GP likelihood without predictions; the predictive model
remains available for plotting. Unsupported custom kernel/model combinations
retain scalar evaluation. Vectorised mode does not use a process pool.

The GJ699 tutorial's 3SHO regression and full sampler comparison can be run from
the repository root (with celerite2 installed):

```sh
python -m unittest discover -s tests -p 'test_vectorised_gp.py'
python tests/run_gj699_3sho_benchmark.py --output /tmp/gj699-3sho --workers 8
```

The comparison uses the notebook's 149 observations and priors with
`ntemps, nwalkers, nsweeps, nsteps = 11, 128, 500, 1`. It checks likelihood parity
and times complete sampling runs for both batch solvers, scalar serial celerite,
and scalar celerite with multiprocessing. Each run starts from the same walker
positions and random state; roundoff can lead to different MCMC trajectories.


## Specs and Priors

`Specs` are `EMPEROR`'s representation of the parameters. They contain all the metadata corresponding to each parameter, such as name, units, boundaries, prior distribution, etc.

Modifying parameters is most easily done via the `add_condition` function.
For example, let's say we examined the periodogram of our RVs, and we want to set a Normal prior on the period, constrain the amplitude in a certain range, and fix the eccentricity to 0:


```python
sim.add_condition(['Period 1', 'prior', 'Normal'])  # Use the Normal function
sim.add_condition(['Period 1', 'prargs', [4.23, 1]])  # Use ~Normal(4.23, 1)

sim.add_condition(['Amplitude 1', 'limits', [40, 60]])  # ~Uniform[40, 60]

sim.add_condition(['Eccentricity 1', 'fixed', 0])
sim.add_condition(['Longitude 1', 'fixed', 0])
```

The `add_condition` function receives a list with three items. The parameter name as `str`, what to change as `str`, and the new value.

Properties that are worth keeping in mind for adjustments:


| property        | value       | Example                                   |
|-----------------|-------------|-------------------------------------------|
| ```limits```    | ```list```  | ```'Amplitude 1', 'limits', [40, 60]```   |
| ```prior```     | ```str```   | ```'Period 1', 'prior', 'Normal'```       |
| ```prargs```    | ```list```  | ```'Period 1', 'prargs', [4.23, 1]```     |
| ```init_pos```  | ```list```  | ```'Period S1', 'init_pos', [4.1, 4.3]``` |
| ```fixed```     | ```float``` | ```'Eccentricity 1', 'fixed', 0```        |


The out-of-the-box available priors are:
Uniform, Normal, Beta, Jeffreys, and GaussianMixture.

