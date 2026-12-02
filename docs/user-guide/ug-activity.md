# CLOAK: activity screening and bounded model search

CLOAK is astroemperor's controller for activity diagnostics and finite model
searches. Its canonical package is `astroemperor.cloak`; planning and execution
live in `astroemperor.cloak.search`. Historical `astroemperor.controller.*` and
flat imports such as `astroemperor.activity_controller` remain compatibility
aliases, including saved pickle references.

Activity pre-analysis provides advisory explanations and concrete alternative
Emperor configurations. It does not confirm planets or automatically discard
RV signals. It adds no mandatory dependency. Network requests occur only when
the separate optional SIMBAD lookup is explicitly enabled.
The default `sim.pre_analysis = False` retains the legacy loader, construction,
initialization and sampling paths. In particular, legacy headerless trailing
columns keep their historical `switch_SA` behavior.

## EMPRESS native handoff

Install the current EMPRESS package into the same Python environment. CLOAK
imports its lowercase `empress` API only when this integration is requested;
ordinary astroemperor usage has no EMPRESS dependency. The package checkout is
code, not `read_loc`. Supply an explicitly selected native generation containing
`manifest.json`, `datafiles/` and pinned starting-position JSON.

The current EMPRESS `Private/latest/preserved/` links distinguish the native
export, scientific report, stellar provenance supplement and saved target
selection. The newer report can describe fits refreshed after the native
selection was exported. Use the native manifest for runnable observations and
starts. A stellar-only provenance patch is never a native observation root.

```python
from astroemperor.cloak.empress import prepare_empress_target, plan_empress_search
from astroemperor.cloak.search import execute_suggestions

# Read-only verification: preserves review holds and requested-input checks.
verified = prepare_empress_target(native_root, "HD4308")

# An empty configuration enables the CLOAK EMPEROR defaults below.
# Explicit prior declarations and run settings can override those defaults.
config = {}
prepared = plan_empress_search(
    native_root, "HD4308", config,
    output_directory="Private/cloak/HD4308/preparation",
    search_config={"max_planets": 3},
    # Optional: stellar_patch=matching_stellar_patch,
    # Optional: existing_stellar_file=previous_owned_cloak_metadata,
    # Optional: selection=matching_checksum_bound_selection,
)
if prepared["bundle"] is not None:
    report = execute_suggestions(prepared["bundle"])  # planned only
    # Sampling is a separate opt-in step, with an explicit execution budget:
    # report = execute_suggestions(prepared["bundle"], execute=True,
    #     output_directory="Private/cloak/HD4308/search",
    #     output="Private/cloak/HD4308/search/execution_report.json",
    #     config={"max_models": 8, "max_planets": 3, "max_depth": 8})
```

`prepare_empress_target(..., config=config, output_directory=...)` also prepares
a particular EMPRESS branch/count for a later single-model run. It preserves the
native adapter's explicit `branch_path` and `component_count` options, centering
translation, native phase-epoch shift, fixed review constraints and independent
priors. `plan_empress_search` accepts an omitted configuration, deliberately
prepares the 0K baseline and uses CLOAK's residual-guided count strategy.
Orbital family priors, including numbered overrides, propagate to newly added
planets. Neither function runs a sampler. In contrast,
`prepare_empress_target(..., config=None)` remains read-only verification.

### Default EMPEROR configuration

Every model built by `prepare_suggestion`, including models executed by
`execute_suggestions`, uses these sampling and plotting defaults. Explicit
settings saved in the source fit or supplied during preparation override them:

```python
import numpy as np

ntemps, nwalkers, nsweeps, nsteps = 12, 256, 40_000, 1
sim.set_engine("reddemcee")
sim.multiprocess_method = 1
sim.backend_bool = False
sim.gaussian_mixtures_fit = False
sim.engine_config.update({
    "setup": [ntemps, nwalkers, nsweeps, nsteps],
    "vectorised": True,
    "tsw_history": True,
    "smd_history": True,
    "adapt_tau": 100,
    "adapt_nu": 1.0,
    "adapt_mode": "SAR",
    "betas": list(np.geomspace(1, 0.001, ntemps)),
})
sim.engine_config["betas"][-1] = 0
sim.run_config["burnin"] = 0.5
sim.plot_posteriors["temps"] = [0]
sim.plot_gaussian_mixtures["plot"] = False
sim.plot_histograms["plot"] = False
sim.plot_all["format"] = "png"
sim.plot_keplerian_model["format"] = "pdf"
sim.plot_astrometric_model["format"] = "pdf"
sim.plot_hipparcos["format"] = "pdf"
sim.plot_gdr4["format"] = "pdf"
sim.delete_chains_after_run = True
```

`burnin=0.5` discards half of the iterations. These settings are retained in fit
snapshots so later models inherit them. Preparing a model does not start the
40,000-sweep run.

Keplerian and astrometric model figures, including the Hipparcos and GDR4 views,
default to PDF; other figures default to PNG. CLOAK's prepared models finish
`postprocess()` by saving plots and the fit snapshot, then deleting only that
run's sampler backend files and raw chain exports. Parent and sibling runs,
plots, diagnostics, and chain summary tables are preserved. If postprocessing,
plotting, or snapshot saving fails, chains remain available. Set
`delete_chains_after_run=False` to retain them. The cleanup receipt is saved as
`diagnostics/chain_cleanup.json` within the completed run.

Configured EMPRESS preparations additionally default to
`sim.astrometry_mode = "GDR4_ONLY"`, `sim.acceleration = 0`,
`sim.jitter_prargs = [0, 15]` and `sim.eccentricity_prargs = [0, 0.1]`.
The GDR4 catalogue supplies `sim.starmass` and `sim.starmass_err`. RV instrument
names are derived from the files actually loaded from `datafiles/<target>/RV/`
and matched to their read order before assigning `sim.instrument_names_RV`.
For EMPRESS exports, each exact filename maps to its manifest `display_name`
(for example, `COR-07DAC-G2`); older manifests fall back to `group`. The run-input
audit retains the original scientific `group` alongside an explicit display
name. Local files named `<target>_<number>_<tag>.vels` use `<tag>` as the label,
with the numeric instrument prefix controlling the filename sort order.
An explicit `config={"mode": "RV"}` selects an RV-only preparation.
Missing catalogue values remain `None`; catalogue interval bounds are retained
as provenance rather than converted into an assumed Gaussian uncertainty.

The default supports cover every loaded RV instrument and every planet,
including the final numbered member. A shared
`KMAX = max(1000, 3 * np.std(RV))` is calculated from the loaded, centered RVs
and retained across the search:

- RV offsets: Uniform support `[-KMAX, KMAX]`.
- RV jitters: Normal arguments `[0, 15]`, support `[1e-4, KMAX]`.
- Periods: support `[1.1, 20_000]`; amplitudes: support `[0.5, KMAX]`.
- Eccentricities: Normal arguments `[0, 0.1]`.
- Astrometric offsets: support `[-100, 100]` for RA, DE, parallax and both
  proper motions. The actual RA parameter names are `Offset RA*` and
  `Offset pm RA*`.
- Astrometric jitter: additive only, Uniform support `[0, 5]`; multiplicative
  error scales are fixed at one.

For a prepared EMPRESS branch, saved orbital starts supply the initial
positions. The count search also retains a verified bank of saved EMPRESS
orbital starts: each newly added planet uses its saved period, amplitude and
native epoch-corrected phase when available inside the independent supports.
Existing planets retain their posterior-based starts; counts beyond the saved
components use residual guidance when an eligible peak is available. In full
model-search mode, missing peaks leave the next planet's native prior-wide
initialization in place. The bank defaults to the saved selected
leader, or an exact saved branch selected by `config["seed_branch_path"]`.
The first preparation sets eccentricity starts to `[0, 0.1]`,
inclination starts to `[np.pi/2 - 0.1, np.pi/2 + 0.1]`, node (`Omega`) starts to
`[np.pi - 0.1, np.pi + 0.1]`, and astrometric offset starts to `[-0.1, 0.1]`.
These intervals affect initialization only; they do not narrow the declared
prior supports.

Review holds and unavailable requested astrometry return a blocked audit and no
Simulation/bundle; there is no implicit RV-only fallback. The native adapter
remains responsible for explicit astrometry modes and their readiness contract.
Display target names are distinct from encoded on-disk folders. Each fit snapshot
retains both identities, the source generation hash, starting-position hash and
EMPRESS preparation audit under `data.empress`. Rebuilding a suggestion rechecks
that binding as well as native input membership/hashes and fitting observations.

When requested, the current `empress.cloak_stellar_inputs` adapter prepares an
owned `stellar_info.json`. The stellar patch must bind the exact selected native
generation; a saved target selection must likewise match its export manifest.
For example, the current stellar supplement binds products-v2, while the saved
ReddSample400-v1 selection binds products-v1; they cannot be silently joined.
Existing metadata and explicit unknown choices retain precedence. Provisional
status, citations, QA and asymmetric source errors stay in provenance. The
stellar supplement remains diagnostic metadata; the modeling mass is assigned
separately from the GDR4 catalogue. Source
products remain read-only; choose a fresh owned output directory for preparation.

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
In full `model_search` mode, periodograms supply starting positions only: the
absence of an eligible peak does not stop the next planet count.

## Post-processing and saved suggestions

Normal runs still use `sim.autorun(...)`, or `run()` followed by `postprocess()`.
Enabled post-processing writes beneath each run's `diagnostics/` directory:

- `pre_analysis/diagnostics.json` and numerical CSVs, including configuration,
  seed, raw inputs, provenance, exclusions and skipped reasons.
- `deterministic_residual/` periodograms, correlations and updated suspects.
- `conditional_gp_residual/` separately, when a GP was fitted. A peak removed by
  GP prediction alone is not evidence against a planet.
- `fit_result.json`, with fitted parameter names/units and posterior
  `value_range` intervals, original comparison priors, observations, evidence
  error and convergence status.

Fitted offsets are saved in the stellar-information file, with the original
input centering and the fitted model-frame offset separately recorded in m/s.
No figure is required to obtain any numerical product.

```python
from astroemperor.cloak.search import suggest_models, prepare_suggestion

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

CLOAK flags aliases and proposes alternative initialization, rotation
replacement/addition and cycle replacement/addition, retaining all other fitted
planets. Unknown activity origin is a flag without an invented physical model.
RotationTerm uses period in days, sigma in m/s, and no phase. Its configurable
proper Uniform priors default to Q0,dQ in [0.05,100], f in [0.01,0.99], period
in [1.1,20000] days and sigma in [1e-6,1000] m/s. Q0/dQ/f initial positions are
configured independently. The flagged Keplerian's fitted period seeds rotation,
mapped to the rotation fundamental when the association identifies a harmonic;
its K/sqrt(2) seeds sigma. The cycle sinusoid uses the flagged Keplerian's fitted
period and amplitude. Its phase is fitted separately to the original RVs at that
period, with independent instrument intercepts; other retained signals can bias
this starting phase. Cycle Uniform priors remain period [1.1,20000] days,
amplitude [1e-6,1000] m/s and phase [0,2*pi]. Distinct `Period True`,
`Amplitude True`, `Phase True` names avoid collisions with Keplerian names.
Independent measurements may set `independent_period_priors`; RV posterior
intervals affect initialization only. Retained free parameters start within their
fitted `value_range`, clipped to the original comparison-prior support. Older
snapshots or unusable intervals fall back to a small interval around the fitted
value, then any valid saved starting interval. Fixed values and prior supports
are preserved. New planets use configurable
`period_limits`, `amplitude_limits` and `new_planet_priors`, rather than inheriting
another planet's individual period prior. Setting `data_dependent_priors=True`
labels comparisons exploratory. Ambiguous/unmatched conditions fail clearly.

## Explicit bounded execution

```python
from astroemperor.cloak.search import execute_suggestions

report = execute_suggestions(bundle)  # default: suggestions only
# Explicit execution after review:
# report = execute_suggestions(bundle, execute=True,
#     output_directory="activity_alternatives",
#     config={"max_models": 6, "max_planets": 3, "max_depth": 2,
#             "time_budget_seconds": 3600, "minimum_log_bayes_factor": 3.},
#     output="execution_report.json")
```

Every run gets a separate Simulation and output directory, original observations,
shared nuisance assumptions and comparison priors. Absolute input paths, original
file hashes and a fitting-observation fingerprint prevent comparisons after inputs
change. Older snapshots without a fingerprint remain ineligible for final evidence
comparisons. A finite deduplicated queue limits models, planets, total signals
and depth. The time budget is checked between fits; it does not interrupt a
sampler already running. Within a family, residual peaks can seed the next
planet, and evidence controls continued expansion. Other queued alternatives
continue within budget.

Log Bayes factors are child log evidence minus parent log evidence. The existing
statistic named `BayesFactor` is not used. Evidence errors are combined in
quadrature and reported. The default `minimum_log_bayes_factor=3` and
`evidence_uncertainty_multiplier=0` accept a converged comparison with
`delta_lnZ >= 3`, including equality. A positive multiplier requires the lower
edge of the corresponding uncertainty band to reach the cutoff. Convergence and
finite evidence errors are required even when the multiplier is zero. Failed
fits, unverified convergence or unavailable errors keep comparisons inconclusive.
The legacy sampler does not
provide a universal calibrated convergence decision; `activity_convergence`
defaults to unavailable. A caller can set it after checking a fit, or an external
driver callback can supply `evidence['converged']`. Same-data prior narrowing is
disabled in the driver, and narrowed-parent comparisons remain exploratory.

### Search from 0K and revisit activity families

`execute_suggestions` normally runs alternatives to an existing fit. To search
successive counts from scratch, construct a 0K nuisance model and use
`plan_model_search` instead of a provisional 1K point fit:

```python
from astroemperor.cloak.search import plan_model_search, execute_suggestions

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

The search runs 0K, then 1K, then 2K, and so on. For each new planet it uses a
verified EMPRESS starting interval when available; otherwise it seeds the period
from the combined RV series' strongest eligible significant deterministic-residual
peak. If neither supplies a start, the next count still runs with native
prior-wide initialization. Periodogram significance controls initialization,
while convergence and evidence control continued count expansion. Counts stop at
the configured limits, after an evidence rejection, or when an inconclusive
comparison cannot expand under the execution policy.

Rotation/cycle associations discovered during these fits create separate queued
activity families. The current count branch finishes first; the next family
restarts at 0K + RotationTerm (or the cycle sinusoid), then tests 1K + that term,
2K + that term, etc. A family can include both RotationTerm and the magnetic-cycle
sinusoid; it likewise restarts at 0K with both terms. These baseline models test
an entire family; the original replacement/addition suggestions retaining the
other fitted planets remain
available in each run's `suggestions.json`. An unknown activity origin never
creates a physical activity term. A failed count does not discard other already
queued families. Equivalent activity families with the same priors and
configuration are deduplicated, including combined rotation/cycle families.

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

### Current automation limits

CLOAK's core search consumes Emperor fit snapshots. The optional EMPRESS handoff
above prepares those snapshots from the current native export contract; callers
still supply independent priors and an execution policy.
The normal Simulation export leaves convergence unknown unless a caller supplies
a decision; the default execution policy therefore stops after the 0K baseline
in that case. Exploratory expansion is an explicit bounded option.

The default execution limits are twenty models, five planets, five total signals
and depth sixteen (`max_models=20`, `max_planets=5`, `max_signals=5`,
`max_depth=16`). Each Keplerian, cycle sinusoid and RotationTerm counts as one
signal. The default signal cap permits 5K, 4K + sinusoid, 4K + RotationTerm, or
3K + sinusoid + RotationTerm.
Depth counts planet additions as well as activity-family restarts, so it can
stop a search before the planet limit and leave an activity baseline without
budget to grow. The current family finishes before queued activity families.
Full-search mode executes one model per next count, using a residual or EMPRESS
seed when available and native initialization otherwise; same-count alias
initializations are saved as suggestions but are not automatically scheduled.

Execution reports describe completed runs and summarize pending families/counts.
They do not contain a resumable queue, restore completed-model caches on restart,
or select a final model across families. Reusing an output directory is not a
resume operation. These are integration and scheduling limits, independent of
whether any candidate ultimately receives scientific confirmation.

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
