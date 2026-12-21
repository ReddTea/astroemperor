# Joint RV, Gaia DR4 and Hipparcos

Select `Simulation.astrometry_mode` before `load_data()`. The three DR4 modes share an orbit and barycentric state with the radial velocities.

| Mode | Likelihood contributions |
| --- | --- |
| `GOST` | RV + BMB23 recalibrated Hipparcos-2 IAD + Gaia DR2/DR3 catalogues using GOST |
| `GDR4_ONLY` | RV + Gaia DR4 CCD epochs |
| `GDR4_HCAT` | RV + Gaia DR4 CCD epochs + the five-parameter refit of the BMB23 recalibrated Hip2 epochs |
| `GDR4_HIAD` | RV + Gaia DR4 CCD epochs + BMB23 recalibrated Hip2 IAD |

```python
from astroemperor import Simulation

sim = Simulation()
sim.astrometry_mode = 'GDR4_HIAD'
sim.load_data('HIP64426')
sim.set_engine('reddemcee')
```

`load_data()` prepares the observations, recalibration and catalogue estimator internally. No JSON input file or manually constructed catalogue object is required. Use a fresh `Simulation` for each fitted mode. GOST uses its legacy model and never adds a separate Hipparcos catalogue likelihood on top of the Hip2 IAD.

The earlier names `'none'`, `'catalogue'` and `'hip2_iad_recalibrated'` remain aliases for `GDR4_ONLY`, `GDR4_HCAT` and `GDR4_HIAD`. Python `None` keeps automatic legacy selection and RV-only support; it is different from `GDR4_ONLY`. Do not combine an explicit mode with legacy `astrometry_data` selections.

Install `pip install -e '.[astrometry]'` from the checkout. Add `.[hipparcos]` for HTOF ingestion of native Java Tool files, or `.[gaia-audit]` for ESA source-solution reproduction.

## Automatic local inputs

Normal handoffs use `datafiles/<target>/RV/` and `datafiles/<target>/AM/`:

| AM product | Purpose |
| --- | --- |
| `<target>_hipgaia.catalogues` | Labelled native catalogue rows and the default coordinate reference |
| `<target>_gdr4.csv` | Original Gaia DR4 CCD epoch measurements for every DR4 mode |
| `<target>_hip2.abs` | Hip2 IAD needing BMB23 recalibration; headerless HTOF exports are accepted by `GDR4_HCAT` and `GDR4_HIAD` |
| `<target>_gost.csv` | Predicted scan geometry, needed only by GOST |
| `<target>_hip2r.abs` | Derived recalibrated cache, created internally and reused |

Keep the original Hip2 input unchanged. The cache is a derived product, not an additional download. The importer also accepts native `Hxxxxxx.d` Java Tool files, which supply their original reference and TT epoch convention. The joint Gaia loader also accepts archive VOTables; normal EMPRESS handoffs retain the raw DR4 CSV rather than exporting a DR4 `.abs` copy.

For `GDR4_HCAT` and `GDR4_HIAD`, a headerless `<target>_hip2.abs` is assumed to be an HTOF Hipparcos-2 export that still needs BMB23 recalibration. No IAD metadata block or JSON file is required. The loader takes the native Hipparcos reference from `sim.astrometry_solutions['HIPP2']` or the local catalogue table, defaults to a five-parameter solution at J1991.25 TT, and reconstructs observation times from the native `EPOCH` offsets in Julian years before converting to TCB. The catalogue row supplies the native reference, not an extra likelihood term. Explicit loader options remain available through `sim.astrometry_iad_options['HIPP2']` or the optional `astrometry.json` file. `SRES` is used as supplied unless a documented `published_error_scale` is provided to undo prior uniform scaling.

Other input conventions can be declared in a raw Hip2 `.abs` comment header with `input_state`, `reference`, `source`, `time_scale`, and any documented `published_error_scale`. The reference includes `ra`, `dec`, `ref_epoch`, `parallax`, `pmra`, `pmdec`, `frame`, `solution_type`, and acceleration/jerk terms for seven- or nine-parameter native solutions. The reference epoch has its declared native time scale. `GOST` and the lower-level loaders retain their existing metadata requirements; provide the same information through `sim.astrometry_iad_options['HIPP2']` for GOST headerless exports or directly to lower-level loaders. Missing required files or reference values, ambiguous products and conflicting selections raise errors; the loader never selects another mode silently.

For an older HTOF export whose BJD column used a calendar-year conversion, `use_native_epochs=True` reconstructs observation dates from the original native `EPOCH` offsets and the correctly declared native reference epoch, then converts to TCB. This is the default for headerless HTOF inputs in `GDR4_HCAT` and `GDR4_HIAD` when no `time_scale` is declared. Explicit `time_scale` options retain the supplied BJD dates unless `use_native_epochs=True` is also requested. Other workflows can request native epoch reconstruction explicitly. The [v3 notebook](../../tests/AM_gdr4_v3.ipynb) includes explicit declarations for an older export, including its prior error scale.

`joint_astrometry_inputs` can still override prepared datasets. A `GDR4_HCAT` override must be a matched BMB23 recalibrated five-parameter product, not an original published Hip2 catalogue. Automatic inputs are refreshed when the target or mode changes.

## Catalogue reference and source identity

The preferred whitespace table is `<target>_hipgaia.catalogues`. Label rows explicitly with `catalog` or `source_catalog`: `HIPP` (internally `HIPP2`), `GDR2`, `GDR3`, and future `GDR4`. Row order is immaterial; releases can be absent. The old `.hg123` and `.hg234` filenames remain readable for compatibility.

Keep `ref_epoch` as a JD together with `ref_epoch_timescale`; it is an epoch, not a unique catalogue identifier. Original and recalibrated Hip2 products share an epoch, and releases can share epochs. RA/Dec are degrees, parallax is mas, proper motions are mas per native Julian year, and position covariance uses RA* and Dec. Preserve full native covariance and exact decimal source identifiers. The original Hipparcos row remains original; the internally derived BMB23 refit does not overwrite it.

The default coordinate anchor is the newest supported usable catalogue release. `sim.astrometry_reference` explicitly overrides it. Choosing an anchor does not add its measured vector or covariance as a prior or another likelihood term. The three DR4 modes never fit overlapping Gaia DR2/DR3 catalogue likelihoods alongside the DR4 epochs.

For example, a minimal `AM/HIP123_hipgaia.catalogues` for `GDR4_ONLY` can contain
just one row (illustrative values, not measurements of HIP123):

```text
catalog source_id ref_epoch ref_epoch_format ref_epoch_timescale ra dec parallax pmra pmdec radial_velocity astro_pipeline unreliable_astrometry
GDR4 3937211745905473025 2457936.875 jd tcb 70.0 -30.0 65.0 200.0 -90.0 120.0 3 False
```

Keep the source ID as exact decimal digits matching the separate GDR4 epoch
file. RA and Dec are in degrees, parallax in mas, proper motions in mas/yr,
and systemic radial velocity in km/s. Copy the quality flags from the actual
catalogue; do not change them to force acceptance.

A GDR4 reference must have native `astro_pipeline=3`, `unreliable_astrometry` explicitly false, and JD TCB epoch metadata. Invalid or ambiguous preferred inputs raise errors. A physical reference also needs a sourced systemic radial velocity in km/s; instrument RV offsets are separate parameters. `radial_velocity_error` optionally allows that systemic velocity to vary against an external measurement.

Source identifiers are release-specific. An older Gaia reference can supply the coordinate anchor without establishing a DR4 association, even when its identifier happens to match the DR4 integer. Its identity is recorded as `unresolved`; the loader retains the older identifier and does not invent a crossmatch. An evidenced `gdr4_source_id` or a matching GDR4 reference row establishes `verified` identity. These explicit DR4 identifiers must match the epoch data; a mismatch remains an error. Generic physical references without identity metadata also remain unresolved.

Release-day checks remain necessary: verify archive schema/units, source associations, and reproduction of published single-source solutions before production fits. The HIP64426 prerelease fixture demonstrates the workflow; it does not establish a confirmed companion or release stability.

## Shared trajectory and data provenance

The shared astrometric state is propagated across mission epochs with perspective acceleration. The two missions constrain this state jointly through their native scan directions, reference points and parallax factors. Epoch adapters retain native JD TCB dates for space motion, catalogue estimators and calibration. Orbital elapsed times are converted once to `sim.rv_time_scale`: TDB by default, or TCB for RV timestamps declared in that scale. Periods and the phase origin follow that clock. RV dates are converted separately to TCB for barycentric space-motion propagation. Native observation objects and catalogue proper-motion/scan-year conventions remain unchanged. Each planet adds its reflex orbit to the same trajectory. Its fitted RV semi-amplitude, period, eccentricity and inclination determine the primary's linear reflex semi-major axis, and the shared parallax determines its angular size. The stellar mass enters the derived masses through the mass function. This model assumes the epoch photocentre follows the primary. A luminous companion can require additional information about its light contribution. The joint modes support `keplerian_parameterisation` values 0–7 (default 0), including per-planet lists such as `[2, 4, 7]`, and independent Keplerians with `switch_dynamics=False`. Other orbital parameterisations and dynamics options remain available through the established workflows.

Keep the position and proper-motion anchor independent of any astrometric likelihood terms. A catalogue solution may specify the coordinate origin without adding its parallax, covariance or other data as a prior. Use either the recalibrated Hip2 epochs or their five-parameter refit in a mode; do not fit both as independent observations. An HGCA solution incorporates Hipparcos and Gaia astrometry, and its proper motions share those data with the individual missions. Earlier Gaia solutions also overlap the DR4 epoch measurements. Fitting any of those additional astrometric terms would require an explicit joint dependence model. [Brandt (2021)](https://arxiv.org/abs/2105.11662)

## Gaia DR4 epochs

Use `astroemperor.astrometry.joint_gaia.load_gaia_dr4` with the original epoch DataLink CSV or VOTable and the expected Gaia source identifier. `centroid_pos_al` is the local-plane along-scan coordinate at the source's `ra0`, `dec0` tangent point. The loader uses the sine of `scan_pos_angle` for east (RA*) and the cosine for north (Dec), converting the angle from degrees. It reads the CCD observation time in nanoseconds relative to J2010.0 TCB, adds the supplied transit barycentric time correction and uses the transit along-scan parallax factor. It retains transit and CCD identifiers, selection flags, and the colour and excess-noise fields. The loader retains the individual CCDs, using the AGIS selection by default and the native DR4 reference epoch J2017.5 TCB. [Gaia DR4 data model](https://www.cosmos.esa.int/web/gaia/dr4#datamodel), [ESA Gaia source-update documentation](https://esa.github.io/gaia-supdate/)

By default, `sim.load_data()` groups Gaia DR4 CCDs once by transit ID and fits one covariance-weighted mean per transit. The original epochs are unchanged. This approximation discards within-transit scatter. Set `sim.gdr4_transit_binning = False` **before loading** to fit individual CCDs, use transit orbital acceleration, or supply epochs without transit IDs. Use the same binning choice for models whose evidences you compare.

`centroid_pos_error_al` supplies the baseline by default. Its variance already includes the IPD uncertainty and AGIS calibration excess. Gaia's separate AGIS source excess-noise estimate comes from a source solution, so it can include the orbital signal of interest. The default `excess_noise='exclude'` leaves that term out of the baseline. Selecting `excess_noise='baseline'` adds it as a fixed baseline contribution, on which the Gaia scale acts. This option requires `fit_jitter=False` and `jitter=0.0` for Gaia. For a source model requiring pseudocolour, supply the appropriate external differential colour correction or uncertainty against the published effective wavenumber and colour factors. The along-scan correction is `-colour_factor_al * colour_offset` with the offset in inverse microns. `colour_model='constrained'` integrates a Gaussian prior on the offset separately from measurement noise. Use `reproduce_gaia_source()` with the optional `gaiasupdate` package to audit the single-source conventions separately from the orbit fit. The local HIP64426 CSV and ESA prerelease VOTable agree across all 558 selected CCDs. [ESA Gaia source-update implementation](https://esa.github.io/gaia-supdate/_modules/gaiasupdate/epoch_astrometry.html)

## Recalibrated Hipparcos-2 epochs and cache

All modes using Hip2 IAD apply the Brandt, Michalik & Brandt (2023) preparation once: undo any documented prior uniform error scaling, shift the measured along-scan observations by +0.140 mas, add 2.25 mas in quadrature to the formal errors, then refit and recenter the native reference solution. Headerless HTOF input in `GDR4_HCAT` and `GDR4_HIAD` is assumed to need this preparation; its supplied `SRES` values define the formal errors unless a prior scale is declared. Residuals and reference path move together so the reconstructed observations remain consistent. [BMB23](https://academic.oup.com/rasti/article/2/1/218/7153350)

`prepare_hip2_iad()` reuses `load_hip2_iad()` and writes `<target>_hip2r.abs` atomically. Its inline header preserves the covariance, original tangent point, full refitted reference vector/path, time conventions, source provenance and any external calibration. A fingerprint of the original source and loader settings invalidates stale caches. Reading a prepared cache hydrates it directly; the fixed corrections are not applied a second time. No JSON sidecar is created.

Native Java Tool inputs use HTOF for supported rejection/association repairs, original formal uncertainties, and Julian-year offsets from J1991.25 TT. Already recalibrated inputs must declare their state and matching reference/errors. A separate Rømer correction requires delay metadata absent from these files. Seven- and nine-parameter references retain their acceleration/jerk terms; `reference_extra_al` supports an additional documented native reference path. [HTOF](https://github.com/gmbrandt/HTOF)

## Hipparcos five-parameter refit

`GDR4_HCAT` constructs its vector, full covariance and fixed estimator from the same recalibrated epochs used by `GDR4_HIAD`. It fits only the resulting five-parameter vector. This is a new BMB23 refit, not the original published standalone Hip2 catalogue, and the original published covariance is not substituted for the refit's covariance. It supports native five-parameter Hipparcos solutions.

The estimator uses the recalibrated along-scan covariance and native scan-year design:

```text
L_H = solve(A_H.T @ W_H @ A_H, A_H.T @ W_H)
a_pred = a_reference + L_H @ (y_model - y_reference)
```

The five parameters are local east position (RA*), north position, parallax, east proper motion and north proper motion. Positions/parallax use mas and proper motions use mas/year. The finite observing window projects orbital curvature into the fitted coefficients; it is not an instantaneous proper-motion measurement. Compression retains the five fitted projections and discards the remaining residual components. The sampled noise parameters leave this estimator fixed.

The lower-level `load_hipparcos_catalogue()` still supports separately supplied standalone products for explicit analysis. Such products require their actual full covariance, matching native geometry and original estimator weights. They are not the automatically selected input for `GDR4_HCAT`.

## Jitter, uncertainty scales and frame calibration

The Gaussian likelihood includes the covariance determinant and the dimensional normalisation for every active dataset. In either epoch branch, `C_base` contains the formal measurement covariance after fixed measurement-error calibration. `f` multiplies the standard errors, and `j` in mas describes additional independent along-scan scatter. For catalogue astrometry the same angular jitter is propagated through the fixed catalogue operator.

```text
C_epoch = f**2 * C_base + j**2 * I
C_catalogue = f_H**2 * C_H_base + j_H**2 * (L_H @ L_H.T)
```

The catalogue expression gives jitter-induced correlations and the appropriate units for positions, parallaxes and proper motions. The sampled noise parameters leave `L_H` fixed. In the Hip2 epoch mode the scale acts on the baseline that already includes the 2.25 mas dispersion. `Jitter Hipp` describes additional scatter beyond that baseline, and can be fixed at zero. If all formal errors within a dataset are equal and independent, only the combination `f**2 * sigma_base**2 + j**2` is identifiable from those measurements. Setting a fixed `transit_jitter` in `load_gaia_dr4` adds a shared covariance within each transit as part of the baseline. Fitted Gaia jitter remains independent across CCD measurements.

These `astrometric_noise` options apply to the joint modes. GOST retains its legacy Hipparcos additive jitter and dimensionless Gaia catalogue covariance multiplier. Explicit `astrometric_noise` overrides in a legacy mode raise an error rather than changing the multiplier's units or being ignored.

Each active mission has its own `sim.astrometric_noise` entry. `fit_jitter` defaults to `True`, with a uniform prior on [0, 20] mas for Hipparcos and [0, 5] mas for Gaia. `fit_error_scale` defaults to `False` and `error_scale` to 1.0. A sampled scale has a dimensionless log-uniform prior on [0.2, 5]. `fit_jitter=False, jitter=0.0` fixes the additional angular scatter at zero for controlled comparisons. The two scale switches can be changed independently.

The parameter names used by conditions, plots, and reports are:

| Definition | Parameter | Units | Symbol |
| --- | --- | --- | --- |
| `dJitterH` | `Jitter Hipp` | mas | `J⁽ᴴ⁾` |
| `dJitterG` | `Jitter Gaia` | mas | `J⁽ᴳ⁾` |
| `dJitterHs` | `Jitter Scalar Hipp` | dimensionless | `S⁽ᴴ⁾` |
| `dJitterGs` | `Jitter Scalar Gaia` | dimensionless | `S⁽ᴳ⁾` |

The `fit_error_scale`, `error_scale`, and `error_scale_prior` options control the corresponding `Jitter Scalar` parameter. Legacy GOST catalogue covariance uses `Jitter Scalar Gaia`, while HIPP2 and GDR4 epoch measurements use their mission's additive jitter. A scalar multiplies standard errors, so its square multiplies the covariance.

```python
sim.astrometric_noise = {
    'gaia': {
        'fit_error_scale': True,
        'error_scale_prior': {'prior': 'Normal', 'limits': [0.2, 5.0], 'prargs': [1.0, 0.3]},
    },
    'hipparcos': {
        'fit_jitter': True,
        'jitter_prior': {'prior': 'LogUniform', 'limits': [0.001, 20.0]},
        'fit_error_scale': False,
    },
}
```

Log-uniform priors require strictly positive bounds. Record which reference frames, frame epoch and release are applicable to externally adopted orientation, spin, differential parallax zero-point or source-specific corrections. A linear Gaussian calibration prior can be integrated by adding its projected covariance `B @ Lambda @ B.T` separately from the scaled measurement covariance. The full covariance participates in the Gaussian likelihood. Supply independently justified DR4 calibration values or explicitly declare the common-frame assumption. Published Gaia DR3, EDR3 and HGCA calibration parameters pertain to the releases and populations used to derive them. [Feng et al. (2024)](https://doi.org/10.3847/1538-4365/ad27d2), [Brandt (2021)](https://arxiv.org/abs/2105.11662)

`astroemperor.astrometry.joint_astrometry.FrameCalibration.orientation_spin(epochs, reference_epoch, mean, covariance, provenance)` constructs the along-scan design for an external calibration, using the calibration's reference epoch in JD TCB. Supply the three rotation components in mas, the three spin components in mas/year, and the parallax zero-point in mas, in that order. Positive rotation adds the cross product of rotation and the common-frame direction. `extra_design` can append source-specific columns. The provenance mapping requires `source`, `release`, and `frame`. Attach the calibration to the mission's `EpochAstrometry.calibration` before loading the simulation. For the Hipparcos catalogue branch, attach it to the epoch geometry before compression so the same catalogue operator projects it.

## Inspecting results and comparing models

Plots use the fitted likelihood predictions, residuals and effective covariance. Every DR4 mode saves a `Full model` figure and one `Planet N` figure per companion with the other fitted planets removed from its sky signal. Gaia-only and catalogue mode use two panels: the orbital sky signal and Gaia residuals. Catalogue mode adds the recalibrated Hipparcos catalogue diamond and its position/proper-motion uncertainty polygon to the sky panel. Hipparcos IAD mode adds its sky points at half opacity and a third panel for Hipparcos residuals.

GOST retains its sky, Gaia catalogue and Hipparcos residual layout, plus a separate Hipparcos-only figure. Its Hipparcos catalogue overlay is a diagnostic refit of the same BMB23 IAD; it adds no independent likelihood. Catalogue polygons include position–proper-motion cross-covariances over one native year on either side of the catalogue epoch. All sky panels show the grey periapsis radius and dotted line of nodes separately for each planet. Summed curves use one shared physical time grid. Sky points are model-conditioned AL projections: the fitted model supplies the unmeasured cross-scan coordinate.

The shared style uses monospace text, grey frames, single-row legends for the DR4 views, and a 10×8 base canvas (10×4 for two-panel figures). Gaia and GOST epochs use a `tab:green` to `tab:blue` colormap; Hipparcos IAD uses `plasma`. Catalogue markers/polygons use green for GDR2, blue for GDR3 and red for Hipparcos.

Gaia sky points default to generalized least-squares transit means, while Hipparcos sky points remain unbinned. Residual panels show the original fitted epoch residuals in grey and the binned means in colour. The default `auto` binning uses mission identifiers when available and otherwise retains individual epochs. Explicit `binning='transit'` requires those identifiers. Sky and residual binning are independent; neither changes the likelihood inputs:

```python
sim.plot_astrometric_model['binning'] = {'gaia': 'transit', 'hipparcos': 'ccd'}
sim.plot_astrometric_model['residual_binning'] = 'transit'
sim.plot_astrometric_model['per_planet'] = False  # only the full model
```

Use `sim.plot_gdr4` for Gaia-only mode and `sim.plot_hipparcos` for the separate legacy Hipparcos view. The public `astroemperor.canvas.plot_AstrometricModel`, `plot_gdr4` and `plot_hipparcos` functions accept the same options and return their Figure. Joint full-model Figures expose their companion views in `planet_figures`. Reports record `phase_epoch_jd` together with `orbit_time_scale`.

`sim.joint_astrometry_report()` reports the selected mode, active datasets, likelihood contributions, priors and noise values, and data and calibration provenance for the fitted point. Use `sim.prepare_joint_model(n_planets=1)` and pass a free-parameter vector to the report to inspect a point without sampling. After sampling, `restore/joint_astrometry.json` records the report alongside the normal posterior outputs. Sampled jitter and scale parameters appear with the other parameters in the normal posterior summaries. Likelihood contributions can also help diagnose a frame mismatch or inconsistent uncertainty convention.

Compare planet counts or noise hypotheses within a mode using identical observations, quality cuts, and priors on shared parameters. Adding Hipparcos changes the data whose probability the evidence describes. Evidences across those different data vectors do not furnish a Bayes factor for the inclusion of Hipparcos.
