# Optional stellar-activity screening

Activity pre-analysis provides advisory explanations and concrete alternative
Emperor configurations. It does not confirm planets or automatically discard
RV signals. It adds no mandatory dependency. Network requests occur only when
the separate optional SIMBAD lookup is explicitly enabled.
The default `sim.pre_analysis = False` retains the legacy loader, construction,
initialization and sampling paths. In particular, legacy headerless trailing
columns keep their historical `switch_SA` behavior.

## Load and analyze without a sampler

```python
from astroemperor import Simulation

sim = Simulation()
sim.read_loc = "docs/tutorials/"  # contains datafiles/HD55693/RV
sim.include_data = ["RV"]
sim.pre_analysis = True         # set BEFORE load_data
sim.pre_analysis_config = {
    "seed": 42,
    "period_min": 1.1,
    "period_max": 20_000.,
    "significance_threshold": 0.01,
    "max_frequencies": 20_000,
    "output_dir": ".cache/HD55693/pre_analysis",
    "stellar_file": ".cache/HD55693/stellar_info.json",
}
sim.load_data("HD55693")        # computes and saves; no plots or sampling
results = sim.activity_diagnostics
# Optional recomputation / plotting:
# sim.run_pre_analysis(plots=True)
```

`pre_analysis_config` is separate from the fitting configuration. Numerical
defaults and computational bounds are documented in `activity.DEFAULT_CONFIG`.
The enabled workflow runs after input loading and before sampling. Results are
available even with `switch_SA = False`. Only complete, varying activity columns
are eligible for normalized positional model regressors. Sparse, constant and
partly missing series remain in raw diagnostics with exclusion reasons. No
missing indicator measurement is substituted with a physical zero. Zeros in
another instrument's positional SA columns are structural inactive regressors.

## Input and local stellar information

Named whitespace/CSV headers, including `# BJD RV eRV CRX e_CRX`, identify
measurements and their errors. Canonical names are CRX, dLW, Halpha, NaD1,
FWHM, BIS, CON, RHKp, S-index and unknown. Original labels and unique
instrument/column identifiers remain available. Headerless activity columns
are unknown unless explicitly mapped. Use a zero-based mapping for ambiguous
or undocumented files:

```python
sim.pre_analysis_config["input"] = {
    "columns": {
        "time": 0, "rv": 1, "rv_error": 2,
        "indices": [{"column": 3, "error": 4,
                     "name": "CRX", "label": "pipeline CRX"}],
    },
    # Optional per-file override:
    "instruments": {"other.vels": {"columns": {
        "time": "BJD", "rv": "RV", "rv_error": "eRV", "indices": []}}},
}
```

Uncertainty and recognized metadata columns are excluded from regressors.
For unfamiliar metadata, use an explicit `indices` list. Raw measurements,
errors, original times, instruments, availability masks and excluded rows live
in `sim.data_wrapper['RV']['diagnostics']` and serialized `inputs`, independently
of the centered fitting frame. Invalid RV rows are excluded only in the enabled
path; an instrument with no valid RVs raises an input error.

The default local stellar file is `datafiles/<target>/stellar_info.json`.
Override `stellar_file` to write elsewhere, including for read-only observations.
Existing files are reused. Each field stores `value`, `uncertainty`, `unit`,
`source`, `uncertainty_source` and `explicit`. A minimal file looks like:

```json
{
  "schema_version": 1,
  "fields": {
    "stellar_mass": {"value": null, "uncertainty": null, "unit": "solMass"},
    "spectral_type": {"value": null, "uncertainty": null, "unit": null},
    "rotation_period": {"value": null, "uncertainty": null, "unit": "day"},
    "magnetic_cycle_period": {"value": null, "uncertainty": null, "unit": "day"}
  }
}
```

Supply actual measurements with `sim.stellar_information` or
`pre_analysis_config['stellar']`, using these entries or scalar fields and
`*_err` keys. Explicit entries override the existing file field by field; a new
value clears an older uncertainty unless the override supplies a valid one.
Explicit assignments to `sim.starmass` and `sim.starmass_err` are recognized,
including a deliberate mass of 1. The library default mass is unavailable for
diagnostic interpretation. Radius, v sin i, identifiers, coordinates and
evolutionary classification are optional. Loaded astrometric coordinates
supply coordinates only; no mass or stellar periods are inferred. There is no
network fallback by default. Missing metadata does not stop numerical analysis.

### Optional local catalogue and SIMBAD enrichment

Both routines are disabled by default and run only inside enabled pre-analysis:

```python
sim.pre_analysis = True
sim.pre_analysis_config.update({
    'stellar_catalogue': True,  # default False: inspect local datafiles/<target>/AM/
    'simbad': True,             # default False: query France, then Harvard on failure
    'stellar_catalogue_config': {'max_files': 16, 'max_rows': 1000},
    'simbad_config': {'timeout': 5.0, 'max_requests': 12, 'cache_days': 30},
})
sim.load_data('HD55693')
```

Local Hipparcos/Gaia files are tried first when `stellar_catalogue=True`, even
when `include_data=['RV']`; this does not enable an astrometric fit. Only fields
actually present in a catalogue are used. Supported files include named CSV,
JSON and whitespace catalogue tables such as `*_hipgaia.hg123`. Explicit field
maps can be supplied through `stellar_catalogue_config['columns']`. Ambiguous
multi-object files are skipped. Gaia/Hip identifiers remain exact strings.
Catalogue interval bounds are retained as bounds, without inventing a Gaussian
uncertainty. Astrometric coordinates do not supply physical stellar properties.

The independent `simbad=True` option fills fields still unavailable after the
local step. France is tried first, with the Harvard TAP mirror used after a
failed connection/query. It uses only Python's standard library. Requests,
rows, response bytes and request timeouts are bounded. Unavailable services or
missing catalogue files are recorded and do not stop numerical analysis.

Supported stored quantities include `rotation_period` (Prot),
`magnetic_cycle_period` (Pmag), `spectral_type`, `luminosity` in solar luminosities,
`b_v` in magnitudes, `vsini` in km/s, `stellar_radius` in solar radii, `teff` in K,
and separate `rhk_prime` (linear, dimensionless) / `log_rhk_prime` (dex).
The bounded SIMBAD reader retrieves documented spectral classification,
projected rotation velocity, effective temperature and Johnson B/V photometry.
It computes B-V from returned B and V magnitudes, retaining both citations and
the independent-error propagation assumption. SIMBAD does not provide every
requested quantity through these supported tables: Prot, Pmag, physical radius,
luminosity and R'HK remain unavailable unless supplied locally or explicitly.
Generic variability periods, angular diameters, Gaia BP-RP and luminosity
classes are not substituted for those quantities.

Precedence is explicit user input, existing stellar file, local catalogue, then
SIMBAD. Each retained value records its source, units, uncertainty provenance,
and available citation/bibcode/reference URLs. If an original paper reference is
absent, the local file or SIMBAD object URL remains the traceable source; a
paper citation is not invented. Retrieval attempts, limitations and skipped
fields are saved under `metadata_retrieval` in the stellar JSON and diagnostics.

SIMBAD results, including unavailable fields, are cached in the stellar file for
30 days by default; failed requests use a one-hour cache. This prevents each
alternative model from repeating the same lookup. Use
`simbad_config={'refresh': True}` to request a fresh lookup, or configure
`cache_days` / `failure_cache_seconds`. The private automated notebook enables
both lookup flags for HD55693 and GJ699 while keeping its likelihood RV-only.

## Numerical products and interpretation

`activity.periodogram`, `activity.analyze` and the correlation functions are
numerical. Plot functions accept their computed results. The old exploratory
canvas entry points are adapters to those functions; existing production
plotting paths remain available.

GLS fits a sinusoid and floating mean with inverse-variance weights. Combined
RV fits independent instrument intercepts in both null and signal models;
centering only RVs while leaving sinusoid columns uncentered is insufficient.
The grid is uniform in frequency with baseline-based resolution, subject to
`samples_per_peak` and `max_frequencies`. Grid truncation and insufficient
baseline are recorded. Candidate maxima, alternatives, frequencies, powers,
counts, exclusions and poorly resolved/partial-cycle flags are saved.

Where available, FAP is a conditional Gaussian white-noise screening statistic
for the searched grid and supplied measurement errors. It is not a probability
that a signal is planetary. The output records the exact null, method and
frequency interval; missing/unsupported FAPs are null. Window peaks, catalogue
periods and derived aliases have no invented FAP.

Sampling windows use actual timestamps and extend beyond 2 cycles/day, including
daily sampling despite the 1.1-day astrophysical search minimum. Suspect periods
include windows, known rotation/harmonics, magnetic cycles, significant activity
periods and signal/window aliases. Their CSV columns include float `Period`,
string `Origin`, nullable float `FAP`, and boolean `Matches RV`, plus stable IDs,
instrument/index IDs, parent frequencies, match reasons and resolution limits.
The matching tolerance combines the coarser relevant series' baseline resolution
and available frequency uncertainties; it is not a fixed period percentage. The
unresolved low-frequency window main lobe is retained with a limitation and
excluded from derived alias alternatives. Bounded alias
simulations fit amplitude and phase at actual times and retain pattern/phase
comparisons and ambiguous alternatives. A window association is a possible
alias flag, not a rejection.

RV–activity correlations are computed per instrument and per season, before
and after independent weighted linear trends are removed from both series.
`season_gap_days` or explicit season boundaries define the segments. By default
coefficients are descriptive and calibrated significance is unavailable.
Optional bounded block resampling and exploratory lag analysis are configurable;
the results record their method, pair counts and uncertainty treatment. Lags use
actual time differences within segments without gap interpolation, with the
sign convention recorded in the output. Choosing the best lag does not calibrate
its significance. Activity-period labels (`possible_rotation`,
`possible_magnetic_cycle`, `unknown`) require period associations. Spectral type,
v sin i, RV correlation or absence of correlation alone do not determine origin.

Initialization respects explicit positions, fixed values and prior support.
Otherwise the highest-power eligible significant combined RV candidate seeds
one new signal. Period and `lPeriod` names are resolved against the blocks;
`lPeriod` receives natural log days. Prior limits stay unchanged. After fitting,
new planets use deterministic residual candidates. No eligible peak means the
existing initializer remains in use. Set `initialize=False` to disable this.

## Post-processing and saved suggestions

Normal runs still use `sim.autorun(...)`, or `run()` followed by `postprocess()`.
Enabled post-processing writes beneath each run's `diagnostics/` directory:

- `pre_analysis/diagnostics.json` and numerical CSVs, including configuration,
  seed, raw inputs, provenance, exclusions and skipped reasons.
- `deterministic_residual/` periodograms, correlations and updated suspects.
- `conditional_gp_residual/` separately, when a GP was fitted. A peak removed by
  GP prediction alone is not evidence against a planet.
- `fit_result.json`, with fitted parameter names/units, original comparison
  priors, observations, evidence error and convergence status.

Fitted offsets are saved in the stellar-information file, with the original
input centering and the fitted model-frame offset separately recorded in m/s.
No figure is required to obtain any numerical product.

```python
from astroemperor.controller.activity_controller import suggest_models, prepare_suggestion

bundle = suggest_models("path/to/run/diagnostics/fit_result.json",
                        output="suggestions.json")
# Inspect a suggestion's model, candidate, reasons, limitations, configuration,
# prior_conditions, initial_positions and exact add_condition_calls.
if bundle["suggestions"]:
    alternative = prepare_suggestion(bundle["suggestions"][0],
                                     output_directory="alternative_001")
    # Constructed but no sampler launched. Explicitly opt in to run:
    # alternative.run()
    # alternative.postprocess()
```

The controller flags aliases and proposes alternative initialization, rotation
replacement/addition and cycle replacement/addition, retaining all other fitted
planets. Unknown activity origin is a flag without an invented physical model.
RotationTerm uses period in days, sigma in m/s, and no phase. Its configurable
proper Uniform priors default to Q0,dQ in [0.05,100], f in [0.01,0.99], period
in [1.1,20000] days and sigma in [1e-6,1000] m/s. Q0/dQ/f initial positions are
configured independently; K/sqrt(2) only seeds sigma. The cycle is an existing
sinusoid with a weighted sinusoidal-fit phase, using distinct `Period True`,
`Amplitude True`, `Phase True` names to avoid collisions with Keplerian names.
Independent measurements may set `independent_period_priors`; RV posterior
intervals affect initialization only. New residual-guided planets use configurable
`period_limits`, `amplitude_limits` and `new_planet_priors`, rather than inheriting
another planet's individual period prior. Setting `data_dependent_priors=True`
labels comparisons exploratory. Ambiguous/unmatched conditions fail clearly.

## Explicit bounded execution

```python
from astroemperor.controller.activity_controller import execute_suggestions

report = execute_suggestions(bundle)  # default: suggestions only
# Explicit execution after review:
# report = execute_suggestions(bundle, execute=True,
#     output_directory="activity_alternatives",
#     config={"max_models": 6, "max_planets": 3, "max_depth": 2,
#             "time_budget_seconds": 3600, "minimum_log_bayes_factor": 5.},
#     output="execution_report.json")
```

Every run gets a separate Simulation and output directory, original observations,
shared nuisance assumptions and comparison priors. Absolute input paths, original
file hashes and a fitting-observation fingerprint prevent comparisons after inputs
change. Older snapshots without a fingerprint remain ineligible for final evidence
comparisons. A finite deduplicated queue
limits models, planets and depth. The time budget is checked between fits; it
does not interrupt a sampler already running. Within a family, residual peaks
suggest the next count, and evidence controls continued expansion. Other queued
alternatives continue within budget.

Log Bayes factors are child log evidence minus parent log evidence. The existing
statistic named `BayesFactor` is not used. Evidence errors are combined in
quadrature and convergence is required for a pass/fail result. Unverified,
failed and uncertain fits remain inconclusive. The legacy sampler does not
provide a universal calibrated convergence decision; `activity_convergence`
defaults to unavailable. A caller can set it after checking a fit, or an external
driver callback can supply `evidence['converged']`. Same-data prior narrowing is
disabled in the driver, and narrowed-parent comparisons remain exploratory.

### Search from 0K and revisit activity families

`execute_suggestions` normally runs alternatives to an existing fit. To search
successive counts from scratch, construct a 0K nuisance model and use
`plan_model_search` instead of a provisional 1K point fit:

```python
from astroemperor.controller.activity_controller import plan_model_search, execute_suggestions

import numpy as np

sim.set_engine('reddemcee')
sim.engine_config.update(setup=[12, 256, 10_000, 1], ntemps=12,
                         betas=list(np.r_[np.geomspace(1., 1e-6, 11), 0.]))
sim.run_config.update(burnin=0.5, adaptation_batches=1,
                      adaptation_nsweeps=5000)
sim.constrain['method'] = 'None'
sim.k_start = 0                  # use a fresh, loaded Simulation
sim._autorun_add_blocks()
sim._activity_capture_priors()
plan = plan_model_search(sim.activity_fit_result(), config={'max_planets': 3})

# No sampling occurs while planning. Explicit execution:
# report = execute_suggestions(plan, execute=True, output_directory='search',
#     output='search/execution_report.json',
#     config={'max_models': 12, 'max_planets': 3, 'max_depth': 8,
#             'expand_inconclusive': True})
```

The search runs 0K, then seeds 1K from the 0K deterministic residuals, then 2K
from the 1K residuals, and so on. It prioritizes the combined RV series' strongest
eligible significant peak. Counts stop at the budget, when no eligible residual
candidate remains, or when a verified evidence comparison fails the threshold.

Rotation/cycle associations discovered during these fits create separate queued
activity families. The current count branch finishes first; the next family
restarts at 0K + RotationTerm (or the cycle sinusoid), then tests 1K + that term,
2K + that term, etc. These baseline models test an entire family; the original
replacement/addition suggestions retaining the other fitted planets remain
available in each run's `suggestions.json`. An unknown activity origin never
creates a physical activity term. A failed count does not discard other already
queued families. Only one rotation family and one cycle family with equivalent
priors/configurations are run, avoiding repeated copies from later counts.

The default `expand_inconclusive=False` requires usable convergence and evidence
before expanding. Setting it to `True` explicitly permits bounded exploratory
expansion of completed fits whose convergence or comparison is inconclusive.
It does not label those comparisons passes or rejections. Failed fits never
expand. Every run checkpoints `execution_report.json`, with its pending queue,
diagnostic flags, expansion status and stopping reasons. The notebook
`Private/gdr4_auto_test.ipynb` uses this search mode for HD55693 and GJ699, with
up to 3K, 12 models per target and exploratory inconclusive expansion. It retrieves
and audits ADHD inputs, uses local catalogue and SIMBAD stellar enrichment, and
fits RVs only. It retains a full `[12, 256, 10000, 1]` profile and an explicitly
selected exploratory `[12, 128, 2000, 1]` profile.

The notebook reinitializes each model's temperature ladder with a beta=0 endpoint.
SAR adaptation can otherwise move an interior beta below a fixed positive hot
endpoint, invalidating thermodynamic integration. The native two-stage run adapts
during discarded warmup and then selects adjustment `NONE` for production. The
runner checks ordering throughout the chain, constant production temperatures and a
Gaussian likelihood ceiling before allowing numerical results to guide the search.
These checks are necessary safeguards, not a convergence certificate. Adapted
betas do not change statistical model identity, and the strongest eligible
combined-residual candidate is preserved before suggestion truncation.

## HD55693 and HIP54597 example

Run `python examples/activity_preanalysis.py` from the repository root. HD55693
uses the existing tutorial observations. HIP54597 uses the local
`Private/datafiles/HIP54597/RV` observations, or provide `--hip-root <parent>`;
the example reports unavailable data honestly when that local copy is absent.
It reads named HIP54597 indicators and preserves the headerless HD55693 index
as unknown. It writes diagnostics, local stellar files, a provisional circular
sinusoidal point fit and serialized suggested alternatives under
`.cache/activity-example/<target>/`. It makes no archive request, creates no
stellar measurements and launches no sampler. Its point fit has unavailable
evidence; suggestions are demonstrations to test, not accepted explanations.
For production suggestions use the post-processed Emperor `fit_result.json`.

The focused checks are `test_activity_inputs.py`, `test_activity_diagnostics.py`,
`test_activity_workflow.py`, `test_activity_controller.py` and
`test_activity_search.py`. Legacy input and
magnetic-cycle regressions are in `test_rv_inputs.py` and `test_magnetic_cycle.py`.
Joint multi-output GPs, exhaustive archives, full false-positive calibration and
unrestricted recursive selection are outside this version.
