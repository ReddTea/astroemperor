# The Results

## Interactive target report

```python
import astroemperor as emp

# Compare saved runs of one target. No refit, server or network access.
path = emp.report('datalogs/51Peg')       # datalogs/51Peg/report.html

# Limit the report to a run, or start from a restored posterior view.
result = emp.restore('datalogs/51Peg/run_2', k=1)
result.report(output='run_2.html', posterior_samples=5000, seed=1234)
```

Open the returned HTML file directly. It contains the measurements, model
summaries and a subset of posterior draws: share it only if those data can
be shared. It does not depend on the original folder once written. Rebuilding
replaces the named HTML file atomically, not the data or the static plots.

To generate it automatically **once at the end of** `autorun()`:

```python
sim.report_config.update(enabled=True, include_previous_runs=True,
                         posterior_samples=10_000, theme='monokai')
sim.autorun(0, 5)
print(sim.report_path)
```

Automatic export is off by default. After postprocessing you can also call
`sim.report()` manually. A simulation includes the target's other runs by
default. A restored result or an explicit run path includes only that run
unless you pass `include_previous_runs=True`. When given a target directory,
all completed runs are included. The default `theme='monokai'` uses a warm dark
background with bright model and instrument colours. Switch via **Colour theme**
or choose `'light'`, `'dark'` or `'auto'` (system) at export. Temperature traces
keep the EMPEROR colour map. PNG exports retain the white background and
Tableau cycle, and saved Canvas images are unchanged.

Saved Canvas figures in each model's `plots/models/`, `plots/betas/`,
`plots/arviz/corner *.png` and `plots/posteriors/scatter/0_temp/`
are embedded by default (PNG, JPEG or WebP). Expand **Compare
with Canvas** under a plot or open **Canvas** to see the focus model's
originals. These images reflect the saved fit, not changes to the interactive
controls. Exporting an existing run does not recreate missing figures. Pass
`canvas=False` to `report()` or set `sim.report_config['canvas'] = False`
to keep the file smaller.

### Reading the report

- **Show** checkboxes control the visible models across the report. The default
  pair contains the highest-evidence model and the next simpler available fit
  (or its next neighbour if it is the simplest). If ranking is unavailable,
  the two highest completed k values are shown. A restored selection takes
  precedence. **All** and **Default pair** reset the checkboxes. At least one
  model stays visible; selections are remembered per run while the page is open.
- **Focus** chooses the detailed fit. **Compare to** sets the baseline. Positive
  differences favour the focus model: ln Z(focus) − ln Z(baseline) and
  BIC(baseline) − BIC(focus). Reported ln Z errors are combined in quadrature
  assuming independent estimates. The highest-evidence label considers the
  **whole run**, including hidden models. Check the likelihood conventions,
  priors and convergence before interpreting rankings. A change between runs
  is flagged, not automatically interpreted as a detection or a sampling error.
- **Overview** compares statistics, residuals, available likelihood components,
  jitter and orbital parameters. The selector above **Orbits and jitter** also
  applies to **All parameters**. Set the initial display with
  `sim.report_config['parameter_summary']` or `emp.report(path, parameter_summary='median')`:
  `'mean'` shows the marginal mean ± posterior standard deviation, `'median'`
  (default) uses asymmetric errors to the 16th and 84th percentiles, and
  `'max'` shows the highest sampled joint posterior (MAP) with signed offsets
  to the upper and lower bounds of the shortest contiguous 68.27% marginal
  interval. Hover for the actual bounds. A dagger marks an estimate outside
  its interval, where both offsets have the same sign. Prior bounds are in a
  separate column. New reddemcee runs save these statistics before posterior
  subsampling. Older reports estimate missing intervals from retained draws
  when possible; [—] means an interval is unavailable. Changing the selector
  does not change the fitted curves or residuals. The report rounds uncertainties
  to two significant digits, e.g. 3270 ± 190. Expand the sampling details to check evidence
  estimators, settings and final inverse temperatures.
- **Radial velocities** pairs each time or phase plot with full-fit residuals
  on a shared horizontal axis, including in PNG exports. The default orbital
  view adds the selected Keplerians back to the residuals, as in Canvas.
  Toggle non-orbital terms to see the input scale. Folding isolates one planet.
  The orbital band shows pointwise 16th–84th percentiles
  from up to 192 retained draws over the first fitted cycle, not future
  measurement noise.
- **Astrometry** marks the barycentre at (0, 0) with a plus sign and shows
  equal-scale sky coordinates, east to the left. The sky and along-scan
  residuals share epoch colours. **Compare models** switches the along-scan
  panel to model colours. Choose an orbital component, move
  the epoch slider to link sky position and RV, or inspect along-scan residuals,
  space motion and parallax. Projected sky points use the model for the
  unmeasured cross-scan direction. Transit binning cannot be undone: the
  native/combined switch is available only where repeated transit IDs remain.
  Hipparcos catalogue fits show the catalogue constraints, not invented epochs.
- **Periodograms** shows floating-offset GLS spectra for the input RVs, visible
  models' residuals, individual instruments and saved activity indicators.
  Toggle the spectral window and possible daily/yearly aliases. Click a peak or
  enter a period to fold residuals without refitting. RV spectra use formal
  uncertainties. A marked alias is a frequency relationship, not a classification.
- **Posterior** shows per-model histograms, draws for a chosen pair, and a
  clickable linear correlation matrix for the focus model. **Corner** and
  **Scatter** show saved cold-chain plots by block when present. These figures
  remain available even if no individual draws were embedded. Switch between
  sampled and physical coordinates. Dashed prior curves are shown only for
  supported, fully specified priors over the visible range. Shared parameter
  names are not a guarantee of identical planet identities.

Set `posterior_samples=0` for a smaller file without draws. Otherwise the
report randomly selects up to that many retained cold draws **per model**,
without replacement. `burnin` and `thin` can override the stored selection
for report plots without changing the saved fits. Light and legacy runs show
only available information; if historical burn-in is unknown, provide it
explicitly before interpreting posterior plots. No generated code or pickled
model is loaded by the report builder.

## Sampling diagnostics

The **Sampling** tab is included by default when a report is generated.
It does not change the sampler, evidence used for model selection, or saved fit.

```python
import astroemperor as emp

fit = emp.restore('datalogs/HIP54597/run_1', k=1)
checks = fit.sampling_diagnostics()
print(checks.get('warnings', checks.get('reason')))
fit.report()                                # all models of this run
fit.report(output='later.html', burnin=.6)  # alternative window, no refit
```

Use `sim.sampling_diagnostics()` after postprocessing for the last saved model.
For a lighter report, pass `diagnostics=False`. To skip both pre-cleanup evidence
reduction and automatic diagnostic panels, set `sim.report_config['diagnostics'] = False`
before sampling. This option is independent of `report_config['enabled']`,
which controls automatic HTML generation.

**Ladder.** Select temperatures, inverse temperature or log-scaled temperature,
a linear or logarithmic step axis, and the rolling window in sweeps. A zero
inverse temperature has no finite temperature, but its likelihood trace is
still included. All temperature series use EMPEROR's plasma scale from 0 to
0.85, cold to hot. Pair diagnostics follow the colder member.

**Median ln L** shows one line per enabled temperature. Each point is the
median of the untempered log likelihoods across walkers at one stored step,
including warm-up. The display uses the same step grid as β, independently of
the smoothing selected for swap statistics. Use `fit.plot('median_log_like')`
for a full-resolution static plot. The reported last change is
observed, not proof of a freeze. The configured freeze marker is available
when a new run uses the two-stage freeze script. Swap acceptance and swap
mean distance are available if their histories were enabled.

- Dβ is the maximum absolute change in log median interior β between equal
  early and late production halves. Swap SD is the population standard deviation
  across the adjacent pairs' production-mean acceptances, not a time-series SD.
- Gap changes are the absolute step-to-step changes in log adjacent β spacing.
  Histories longer than 4,096 points use up to 1,600 display bins (end β,
  maximum gap change and mean swap statistics). Numerical checks use the
  original histories. Steps and sweeps are aligned even when `nsteps > 1`.

**Cold chain.** The selected parameter shows representative walker traces,
running median and 16–84% interval, early/late histograms, autocorrelation time
and approximate effective sample size (ESS). The log-likelihood panel includes
warm-up. No posterior probability filter is applied. The length check compares
the retained time span per walker to 50τ, **not** to the flattened draw count;
it is a heuristic, not a convergence certificate. A median shift greater than
0.5 pooled standard deviations is flagged. Angular diagnostics are linear in
the saved coordinates.

The final τ uses the full-ensemble value saved during postprocessing when
the selection matches. Other τ values and trends use at most 16 evenly spaced
walker slots and preserve the retained time axis. Prefix quantiles use up to
16,384 draws. ESS is estimated as walkers × retained steps × thinning / τ,
where τ is in unthinned steps. These estimates can be unreliable for trapped
walkers, very short chains or multimodal posteriors.

**Independent runs.** Never use the walkers of a single ensemble as independent
chains. If you have independently initialised replicates with the same physical
model, priors and data, explicitly identify them:

```python
emp.report('datalogs/HIP54597', independent_runs=[1, 2, 3])
```

For each shared model, EMPEROR computes rank-normalised split R-hat and its
folded counterpart across runs, using equally long retained tails. The table
reports the maximum over both diagnostics and up to four corresponding walker
slots. Values above 1.01 or undefined estimates prompt review. Reused known
seeds and mismatches in available model, data or prior metadata suppress the
comparison. These checks cannot establish independence or recover missing
legacy metadata. See [Vehtari et al.](https://arxiv.org/abs/1903.08008) and
[emcee's ensemble guidance](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/).

**Evidence.** The saved evidence and actual estimator are kept separate from
the diagnostic bridge stepping-stone (SS) and PCHIP thermodynamic-integration
(TI) calculations. Up to 32 cumulative checkpoints, pair contributions, mean
log likelihood by β and a burn-in sensitivity table are available. The focus
minus comparison curve requires matching data, endpoints and retained steps.
Diagnostic estimates use the displayed discard and thinning; they need not
match a saved hybrid estimate or an estimate computed without thinning.

Invalid retained ladders and non-finite retained likelihoods suppress evidence
curves. A positive hottest β gives a **partial log normalisation ratio**, not
full evidence. For changing ladders, per-step gaps and TI integrals are
exploratory only; stationary errors are not quoted. Fixed full-range windows
flag large SS/TI discrepancies and second-half drift using three error estimates
as a screening threshold. The two methods share samples; the flag is not a
significance test. Parameter stability does not guarantee evidence stability.

When diagnostics are enabled, Standard and Full results retain the medians
even if evidence is disabled (8 bytes per temperature per step before
compression). Older results require the original temperature likelihoods to
recover them; evidence means alone do not determine medians.

When evidence and diagnostics are enabled, new Standard and Full reddemcee
results store walker-averaged likelihood statistics and both log bridge weights
per step before backend cleanup, not every hot walker. This costs approximately
`8 × (3 × ntemps − 2) × stored_steps` bytes before compression. Older Full or
legacy runs can reconstruct these products if temperature files are still
available. Older cold-only results cannot recover missing hot likelihoods.
Light results and nested posterior samples do not provide these time-series
checks. Replica round-trip times are unavailable without identity histories.

## Restore a run and make new plots

`autorun()` writes a versioned result for each completed model. If you call
`run()` yourself, call `sim.postprocess()` afterwards to produce the result.
You can then use `sim.plot('residuals')` immediately, or start a fresh session:

```python
import astroemperor as emp

result = emp.restore('datalogs/HIP54597/run_1')
print(result.available_models)           # e.g. (0, 1, 2); highest completed k selected
result.select_model(1)                   # or emp.restore(path, k=1)
print(result.statistics, result.free_names)
print(result.available_plots)            # depends on the data and storage level

result.plot('keplerian_model', planet=1) # one-based, phase folded
result.plot('periodogram', config={'period_min': 2, 'period_max': 5000})
result.plot('corner', parameters=['Period 1', 'Amplitude 1'], format='pdf')
# For a joint Gaia fit:
if 'astrometry' in result.available_plots:
    result.plot('astrometry', per_planet=False)
    result.plot('gdr4')                   # Gaia view of the same joint fit
```

Pass a run, an individual `kN` folder, its `restore` directory, or
`restore/results.h5`. A parent such as `datalogs` also works if only one
completed run is present. Opening results never executes generated scripts or
unpickles models. For older runs, EMPEROR reads available text tables, RV
residuals, matching RV data, joint reports and native HDF5 chains. It cannot
recreate missing observations or samples. Legacy chains default to **all**
steps; specify your burn-in and thinning before using them.

Plots return Matplotlib figures and save to `kN/plots/restored/`, separate from
the original figures. Override with `output_dir=...`, `dpi=...` or
`format='png'`, `'pdf'` or `'svg'`. The RV plot shows the full prediction at the
observed epochs. The Keplerian plot removes the other fitted terms; the lower
panel always shows the full model residuals. The GLS periodogram fits separate
instrument offsets and is a screening diagnostic, not a planet detection test.
Corner, trace and histogram plots default to the first six free parameters.
Corner and histogram plots use at most 100,000 draws by default; use
`max_points=None` for every draw. Traces show up to 32 walkers.

### What is retained?

Set `sim.result_storage` before running. This controls the **result**, independently
of whether the sampler runs in memory or streams to disk.

| Level | Contents |
|---|---|
| `'light'` | Settings, priors and parameter summaries, fit, statistics, RV data and residuals, and prepared joint Gaia/Hipparcos inputs when fitted. No chain. |
| `'auto'` | Light plus a representative production subsample and recorded diagnostics. Chooses the size per model. |
| `'100 MB'` | Same products with a hard **per-model** file limit, using remaining space for more posterior draws. |
| `'standard'` (default) | Light plus the cold chain **including warm-up**, log likelihoods, log probabilities and recorded temperature diagnostics for reddemcee. |
| `'full'` | All temperatures and the native checkpoint. Keep the entire `restore/` folder together; chains live in `backends/` rather than being duplicated. |
| `'none'` | Only the existing outputs, without a new result snapshot. |

Every completed reddemcee fit also writes `kN/restore/ensemble.npz` before
backend cleanup, even for `'none'`. This separate warm-start file is outside
the `results.h5` size limit. It holds the final coordinates at all temperatures,
the final beta ladder and the parameter layout, not a chain or an RNG checkpoint.
Its coordinate data cost approximately `8 × ntemps × nwalkers × ndim` bytes.
Use `sim.warm_start(...)` as described in [The samplers](ug-the-samplers.md#starting-successive-models).

For Light, budgeted and Standard results, the portable data live in `kN/restore/results.h5`
(HDF5 format `astroemperor.results`, schema version 1). Standard can still be
large: 40,000 steps × 512 walkers × 20 coordinates plus two log values is about
3.36 GiB in float64. Use Light if you only need fit plots. Full retains the
backends even if `sim.save_backends` is false. CLOAK runs configured to delete
chains use Light instead of Standard and reject Full. For dynesty, Standard
stores equal-weight posterior draws, not a temperature ladder; Full also stores
the original weighted samples. Nested samples have no burn-in.

### Keep a compact posterior

```python
sim.result_storage = 'auto'       # recommended for most diagnostic plots
# Or specify a hard limit instead:
# sim.result_storage = '100 MB'
sim.autorun(0, 2)
print(sim.result_storage_info)    # most recently completed model

fit = emp.restore(sim.saveplace)
print(fit.storage_info['suggested_mb'], fit.storage_info['saved_draws'])
fit.plot('trace')
fit.plot('histograms')
fit.report()
```

`sim.result_storage = 'size'` with `sim.result_storage_size = 100` is equivalent
to `'100 MB'`. The limit covers the **entire** portable HDF5 file, including
measurements and diagnostics (1 MB = 1,000,000 bytes). It does not cap temporary
sampler files, separately retained backends, plots, logs or HTML reports. Three
models with a 100 MB budget can therefore use up to 300 MB for snapshots.
The snapshot is checked before replacing the previous file or deleting backends.
If even the model and one ensemble cannot fit, saving raises an error. Increase
the budget and retry `sim.save_results()` before cleanup. For tight budgets the
posterior takes priority; omitted histories are listed in `storage_info['omitted_history']`.

Auto targets 100,000 raw draws and at least 256 complete ensembles, capped by
the available production sample. The suggested MB includes the free coordinates,
log values, step indices, measurements and enabled histories. These are
**plotting heuristics**, not independent sample counts or a convergence test.
Check **Overview → Posterior snapshots** for the largest shift of a sampled
parameter's median, in original posterior standard deviations (unfiltered
reddemcee). A small shift does not guarantee recovery of tails or rare modes.

For reddemcee, EMPEROR chooses whole cold ensembles across the production
window without replacement using a deterministic, separate random stream.
Every saved row preserves walker order and matched log values. Burn-in and
thinning have **already** been applied. Further selections operate on the
saved rows only; `fit.get_steps()` returns their original one-based indices.
Trace plots use those indices. Where retained, ladder and evidence diagnostics
use the original window. EMPEROR does not estimate autocorrelation, ESS or
replicate R-hat from irregularly spaced samples; the default view can show the
original saved autocorrelation estimate and corresponding ESS. Dynesty is
subsampled after equal-weight resampling. Use Standard to revisit warm-up, or
Full if you need all temperatures.

### Re-examine the chain

```python
summary = result.postprocess(burnin=0.6, thin=5)
samples = result.get_chain()             # (draws, free parameters)
walkers = result.get_chain(flat=False)   # (retained steps, walkers, free parameters)
log_l = result.get_log_like()
result.plot('trace')
if 'rates' in result.available_plots:
    result.plot('rates', window=200)
# With all reddemcee temperatures and a suitable production ladder:
# log_z, error = result.estimate_evidence('ss')  # or 'ti'
```

Burn-in is a fraction in [0, 1) or an integer number of stored steps. Thinning
follows reddemcee's end-of-stride convention. The new selection applies to
posterior plots and sample access until you switch models. The returned table
summarises the free parameters; this does **not** refit the model, change the
saved statistics or best-fit curves, resume sampling, or overwrite the run.
Flat samples respect the original posterior filter; unflattened chains and
evidence estimates use unfiltered ensembles. Use `result.metadata`,
`result.parameters`, `result.rv` and `result.history` to inspect the saved values.

## Posterior predictions and observation planning

After postprocessing, call `sim.predict(...)` directly or use a restored model:

```python
import astroemperor as emp
import numpy as np

result = emp.restore('datalogs/HIP54597/run_1', k=1)
dates = np.linspace(2461500., 2461700., 401)
rv = result.predict(times=dates, observable='RV', samples=1000, seed=1234)
print(rv.summary())                # absolute dates, lower, median, upper
rv.plot(output='rv_forecast.pdf')
```

Predictions use the current burn-in, thinning and posterior filter. The same
seed reproduces the same draw selection. Each draw uses **one parameter vector
across every date**, preserving orbital correlations. Sampling is uniform over
retained cold draws, with replacement only if more draws are requested than
are available. The default `level=.68` gives pointwise equal-tail intervals,
not a simultaneous band. Inspect `rv.draws` (samples × dates), `rv.median`,
`rv.lower`, `rv.upper`, `rv.unit` and `rv.time_scale`. Standard and Full results
support posterior draws. Use `samples='fit'` for a single saved fit, including
Light results. Legacy tables alone do not provide a reliable parameter layout.

**Dates:** supply absolute Julian dates in the fitted orbital time scale
(normally BJD TDB), except for Gaia AL dates, which are JD TCB. An Astropy
`Time` array converts scales automatically. This does not apply an observatory
light-travel-time correction. Planets are numbered from 1.

### RV signals and future measurements

By default the signal is in m/s on the fitted, centred RV scale, without
instrument offsets. It includes fitted deterministic trends, sinusoids and
joint perspective motion. Use `planet=1` for just one Keplerian, or choose an
instrument to apply its fitted offset. Simulate new independent measurements
by adding the fitted instrument jitter and a scalar or per-date 1σ error:

```python
instrument = result.metadata['instruments'][0]
observed = result.predict(dates, instrument=instrument, include_noise=True,
                          uncertainty=1.5, samples=1000)
```

The forecast warns when it omits GP, moving-average or activity-regressor
terms. It does not extrapolate unknown future stellar activity.

### Sky, Gaia and direct imaging

```python
sky = result.predict(dates, 'sky')
sky.plot()                                       # east left, north up
separation = result.predict(dates, 'separation', planet=1)
gaia = result.predict(observable='gaia_al')      # fitted Gaia scan geometry
future = result.predict(gaia_jd_tcb, 'gaia_al', geometry={
    'scan_ra': scan_ra, 'scan_dec': scan_dec, 'parallax_factor': parallax_factor,
})
```

* `sky` returns the primary's angular reflex displacement relative to its
  barycentric track in the local east/north frame (mas; last axis of length 2).
  Set `planet` to isolate a companion. Both `sky` and `gaia_al` require a joint fit.
* `gaia_al` returns along-scan positions in mas, including space motion,
  parallax and the orbit. New epochs need scan direction cosines and parallax
  factors. The tangent point defaults to the fitted Gaia plane; optionally
  pass `tangent_point` in degrees and `parallax_factor_radial`. With
  `include_noise=True`, saved epochs use the fitted error scale, covariance,
  binned jitter factors and calibration prior. Future rows are independent
  CCD measurements with the supplied `uncertainty` in mas and fitted jitter.
* `separation` is the projected **relative** companion separation in mas at the
  reference distance, not the primary's astrometric amplitude. It uses the
  two-body mass function and the fitted inclination and parallax. For an RV-only
  fit, supply both `inclination` in radians and `parallax` in mas. Check the
  adopted stellar mass (`sim.starmass`, solar masses) before using physical
  predictions. Separation does not imply observability or adequate contrast.

### Periastron and transit windows

```python
peri = result.predict(dates[0], 'periastron', planet=1)
event = result.predict(dates[0], 'transit', planet=1, stellar_radius=1.05,
                       planet_radius=.09)
print(event.summary())
```

Each input date asks for the next event centre at or after that date. Specify
`planet` for multi-planet models. Periastron is not meaningful for a circular
orbit. Transit timing minimises projected separation with the companion in
front, then finds first and fourth contact for detached spherical bodies
(see [Winn, Transits and Occultations, §2](https://arxiv.org/abs/1001.2010)).
Both radii are in **solar radii**. The companion defaults to a point; the
stellar radius can instead be stored via `sim.stellar_radius` before postprocessing.
RV-only transit predictions require an explicit inclination, e.g.
`inclination=np.pi/2` for an edge-on scenario. No inclination prior is invented.

`event.transit_fraction` is the fraction of the draws that transit, conditional
on the supplied geometry and radii. For misses, mid-times and contacts are NaN.
Summary intervals are conditional on transiting draws. Inspect `event.ingress`
and `event.egress` to plan coverage, especially when uncertainty spans multiple
cycles. These are Keplerian ephemerides, not a visibility or timing-variation model.

### When would another RV help?

```python
a = result.select_model(0).predict(dates)
b = result.select_model(1).predict(dates)
print(a.best_times(b, uncertainty=1.5).head(10))
```

Use the same target, time grid, RV zero point and instrument in both predictions.
Dates are ranked by the absolute difference of the predictive means divided by
the quadrature sum of the two predictive standard deviations and independent
measurement errors. Supply errors here only if they are not already simulated.
This is a separation score, not a Bayes factor. Restrict the grid to observable
times before ranking.

## Compare a population of targets

Use `Collection` to read many completed models without loading observations,
chains, or generated code. Pass a `datalogs` root, target, run, or model directory.
New runs use only the snapshot metadata. Older runs use the saved summary tables,
best fits and joint JSON report where available.

```python
import astroemperor as emp

sample = emp.Collection('datalogs')
models = sample.summary()                 # DataFrame: every target, run and k
print(models[['target', 'run', 'k', 'logZ', 'logZ_err', 'delta_logZ', 'BIC']])

supported = sample.filter(delta_logZ=5)   # keep models with Δln Z >= 5
print(supported.summary())
orbits = sample.planets()                 # DataFrame: one row per selected orbit
sample.plot('period_mass', output='period_mass.pdf')
sample.plot('eccentricity_period')
sample.plot('mass_distribution')
```

**Repeated fits.** By default, `planets()` and `plot()` take the highest numbered
matching run per target, then the highest ln Z within that run. A selected 0K
model contributes no orbits. Use `selection='bic'` to minimise BIC
instead. Ties favour lower k. If competing models lack the requested statistic,
select explicitly, e.g. `sample.filter(target='HIP64426', run=4, k=2).planets()`.
A run with just one model uses that fit, not a claim of detection. Use
`selection='all'` to inspect repeated fits rather than count distinct systems.

**Comparison conventions.** Differences are calculated before filtering,
only for adjacent models of the same target and run. Positive values favour
the extra Keplerian: `delta_logZ = logZ(k) - logZ(k-1)` and
`delta_BIC = BIC(k-1) - BIC(k)`. Missing or non-finite values stay missing.
`delta_logZ_err` combines reported errors in quadrature assuming independent
estimates. Check likelihood comparability and convergence before interpreting
a threshold. Filters return a new collection, not a change to the underlying
runs. Filtering a 2K model keeps both of its fitted orbits.

**Physical quantities.** The orbit table uses marginal medians when available,
otherwise the saved parameter values. Periods are in days, amplitudes in m/s,
semi-major axes in AU and masses in Jupiter masses. `mass_kind` distinguishes
`minimum` (RV minimum mass) from `mass` (inclination-corrected mass);
the plots distinguish them too. These are fitted signals, not a completeness-
corrected occurrence sample.

For host metallicity, set `sim.stellar_metallicity` to [Fe/H] in dex before
postprocessing. This is metadata only; it does not affect the fit. Alternatively,
provide a target-to-[Fe/H] mapping to add or override values without editing
runs:

```python
sample = emp.Collection('datalogs', metallicity=host_feh)
sample.plot('mass_metallicity')
```

Plots return a Matplotlib figure and omit rows missing the required coordinates.
Unreadable results raise a warning and are listed in `sample.issues`; use
`strict=True` to stop at the first error. If you add new runs, construct a new
collection to refresh the index.

## Run Review

All results can be found in the `datalogs` folder:

```
📂working_directory
 ┣ 📂datalogs
 ┃ ┣ 📂51Peg
 ┃ ┃ ┗ 📂run_1
 ┃ ┃ ┃ ┗ 📂temp
 ┃ ┃ ┃ ┃ ┣ 📜temp_script_51Peg_run_1.py
 ┃ ┃ ┃ ┃ ┣ 📜temp_kernel_51Peg_run_1_00
 ┃ ┃ ┃ ┃ ┗ 📜temp_kernel_51Peg_run_1_01
 ┃ ┃ ┃ ┗ 📂k0
 ┃ ┃ ┃ ┗ 📂k1
 ┃ ┃ ┃ ┃ ┗ 📂plots
 ┃ ┃ ┃ ┃ ┗ 📂restore
 ┃ ┃ ┃ ┃ ┗ 📂samples
 ┃ ┃ ┃ ┃ ┗ 📂tables
 ┃ ┃ ┃ ┃ ┗ 📜best_fit.dat
 ┃ ┃ ┃ ┃ ┗ 📜log_1_51Peg.dat
```

- The log.dat file contains a summary of the whole run up to this point, plus everything that was printed on the terminal.
- The best_fit.dat has a summary of the best values.
- The `plots` folder contains all plots for this run.
- The `restore` folder contains the result snapshot, residuals, and any retained sampler backends. Restoring results is distinct from restarting a sampler.
- The `samples` folder is deprecated.
- The `tables` folder contains information about the chains, the parameters and the stats, as well as copy-pastable latex tables.
- All generated temporary files are written and read under `datalogs/<starname>/run_<number>/temp/`: sampling scripts, kernel snippets, model source, RV and astrometry data, and plotting helpers. They remain available if sampling fails. Model and data filenames include the `k<number>` stage to keep different models separate. Kernel filenames end in `00` for initialisation and `01` for parameter updates.

## Tables

Output example of the latex table, `values.tex`:

```latex
\begin{tabular}{ll}
\toprule
Parameter & Value \\
\midrule
Period 1 & $4.23078861^{+8.2e-06}_{-2.089e-05}$ \\
Amplitude 1 & $55.60434115^{+0.26899442}_{-0.14248269}$ \\
Phase 1 & $1.61264175^{+0.47363979}_{-0.12433487}$ \\
Eccentricity 1 & $0.01221629^{+0.00042225}_{-0.00621666}$ \\
Longitude 1 & $1.11372836^{+0.1321468}_{-0.46498999}$ \\
Acceleration & $-0.00429192^{+0.00011135}_{-0.00028684}$ \\
Offset 1 & $5.21358051^{+0.23550286}_{-0.09804832}$ \\
Jitter 1 & $0.70021693^{+0.15318861}_{-0.45306398}$ \\
\bottomrule
\end{tabular}
```

Output example of `stats.tex`:

```latex
\begin{tabular}{ll}
\toprule
Stat & Value \\
\midrule
$\log{Z}$ & -902.413 +- 23.211 \\
$\log{P}$ & -859.835 \\
$\log{L}$ & -837.213 \\
BIC  & 1718.787 \\
$chi^{2}_{\nu}$ & 1.035 \\
RMSE & 6.906 \\
\bottomrule
\end{tabular}
```

the latex table paramter values can be rounded by setting before-hand:

```
sim.rounder_tables = 3
```

## Plots
Each plot is customisable through its own dictionary. Additionally, you can modify common options through the `plot_all` property. Every plot has the `plot` keyword, to turn on or off the plot, as well as a `format` keyword, default set to 'png'.
The plots can be found in the following folders:

 📂k1
 ┣ 📂plots
 ┃ ┗ 📂arviz
 ┃ ┗ 📂betas
 ┃ ┗ 📂GMEstimates
 ┃ ┗ 📂histograms
 ┃ ┗ 📂models
 ┃ ┗ 📂posteriors

### Posterior Plot
The default is scatter only, on the cold chain. To save both sets of
per-block figures in a reddemcee run:

```python
sim.plot_posteriors.update(plot=True, modes=[0], temps=[0], format='png')
sim.plot_corner_dfm.update(plot=True, format='png')
```

Both default to a reproducible sample of up to 100,000 production draws
per figure. Set `max_points=None` on either plot dictionary to use all draws.
This does not affect fitting, saved posterior samples or the interactive
explorer. Trace mode always uses the chronological series.

Posteriors are colour-coded by block, in four different formats.
To select which modes to plot, include them in the `modes` list.

| Mode              | Value (int)   | Description         |
|-------------------|---------------|---------------------|
| Scatter           | 0             | Simple scatter plot. Useful for checking the overall shape of the posterior distribution. |
| Hexbin            | 1             | Hexbin plot. Usefull for visualising the samples allocation.          |
| Gaussian filter   | 2             | Scatter plot with markers Gaussian-difussed. Serves both for overall posterior shape and sample density.      |
| Chain             | 3             | A chain plot to oversee the space exploration over time.           |

Each mode and plotting utility has its own dictionary as well, passed as kwargs to the default matplotlib plotting function. To modify any default values, do it through:

```python

sim.plot_posteriors['modes'] = [0, 3]  # Scatter and chain
sim.plot_posteriors['temps'] = None  # Plots all temperatures. [0, 8] plots for the cold chain and the 8th temp

sim.plot_posteriors['scatter_kwargs']['alpha'] = 0.7  # transparency
sim.plot_posteriors['scatter_kwargs']['s'] = 10  # marker size

sim.plot_posteriors['chain_kwargs']['alpha'] = 0.2  # transparency
sim.plot_posteriors['chain_kwargs']['marker'] = 'o'  # marker shape

sim.plot_posteriors['vlines_kwargs']['alpha'] = 0.75  # global
sim.plot_posteriors['label_kwargs']['fontsize'] = 44  # global
```

Examples:
Posterior plot (mode=0) for the Keplerian Block, cold chain (temp=0):
![png](img/posteriors/scatter_kep_t0.png)

Posterior plot (mode=0) for the same Keplerian Block, at temp=8:
![png](img/posteriors/scatter_kep_t8.png)

Offset Block, hexbin plot (mode=1):
![png](img/posteriors/hex_offset_t0.png)

Offset Block, Gaussian plot (mode=2):
![png](img/posteriors/gau_offset_t0.png)


### Histograms

```python
sim.plot_histograms['plot'] = True  # Disabled by default
sim.plot_histograms['temps'] = None  # Plots all temperatures. [0, 8] plots for the cold chain and the 8th temp

sim.plot_histograms['axis_fs'] = 18
sim.plot_histograms['title_fs'] = 24
```

Plot of the Histograms:

![png](img/histograms/OffsetBlock.png)

### Model
Model with its residuals. Histograms at the side showing the RV distribution.

```python
sim.plot_keplerian_model['hist'] = True  # Turn on/off the histograms

sim.plot_keplerian_model['errors'] = True  # add errorbars for measured error and jitter
sim.plot_keplerian_model['periodogram'] = True  # Plot a periodogram for the residuals
```

Plot of the Keplerian model:
![png](img/model/k1.png)

### Betas
Plots pertaining the `reddemcee` sampler.  

```python
sim.plot_betas['plot'] = True  # Turn on these plots
sim.plot_betas['format'] = 'png'  # save as png
```

The `ladder` plot shows the final inverse temperature distribution, against the mean log-likelihood of each chain. Both values are used to estimate the \\(\log Z\\) with thermodynamic integration:
![png](img/betas/beta_ladder.png)


The `rate` plot helps to assess the adaptation of the temperatures. From top to bottom, temperature evolution over time, temperature swap rate, and Swap Mean Distance:
![png](img/betas/rates.png)

The `density` plot tracks how close to each other the temperatures are. This is the chain density across temperatures. Peaks signal where phase-change occurs within this MCMC system, or where different solutions merge:

![png](img/betas/density.png)


### Trace Plots

The traceplots are additional plots that require the `arviz` library installed. Four modes are considered:

| Mode                  | Value (int) |
|-----------------------|-------------|
| Trace                 | 0           | 
| Normalised Posterior  | 1           | 
| Density Interval      | 2           |
| Corner                | 3           |



```python
sim.plot_trace['modes'] = [0, 1, 2, 3]
```

Trace for the Keplerian parameters:
![png](img/trace/trace_kep.png)

Normalised posterior for the Keplerian amplitude:
![png](img/trace/normpost_amp.png)

High Density Interval (HDI) for the Offset Block:
![png](img/trace/hdi_off.png)

Each Block has its own corner plot, provided it has two or more dimensions. For example, the corner plot for the Keplerian Block:
![png](img/trace/corner_kep.png)

### Gaussian Mixtures

Gaussian mixture fitting and plotting are disabled by default. Enable both to fit and plot them:

```python
sim.gaussian_mixtures_fit = True
sim.plot_gaussian_mixtures['plot'] = True
```

For example, the amplitude parameter of the Keplerian Block:
![png](img/gm/kep_amp.png)
