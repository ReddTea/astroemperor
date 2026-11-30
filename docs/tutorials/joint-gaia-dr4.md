# Joint RV, Gaia DR4 and Hipparcos

Select `Simulation.astrometry_mode` before `load_data()`. The selector determines which astrometry is fitted; the joint modes share an orbit and barycentric state with the radial velocities.

| `mode` | Likelihood contributions | What Hipparcos measures |
| --- | --- | --- |
| `GOST` | RV, Hipparcos-2 IAD, Gaia DR2/DR3 catalogues using GOST | Legacy Hipparcos along-scan measurements |
| `none` | RV and Gaia CCD measurements | — |
| `hip2_iad_recalibrated` | RV, Gaia CCD measurements and recalibrated Hipparcos-2 intermediate astrometric data (IAD) | Along-scan measurements at the individual Hipparcos epochs |
| `catalogue` | RV, Gaia CCD measurements and one standalone Hipparcos catalogue vector | The astrometric fit that the catalogue estimator would recover over the Hipparcos observing window |

Python `None` remains the default automatic legacy selection and permits RV-only targets without astrometry files. The string `'none'` explicitly selects Gaia DR4 without Hipparcos. `'GOST'` explicitly selects Hipparcos-2 IAD and both Gaia DR2/DR3 catalogues, regardless of available DR4 files. Do not combine an explicit joint mode with `astrometry_data`. Use a fresh `Simulation` after building a model when comparing configurations. The deprecated `hipparcos={'mode': ...}` input remains supported; conflicting selectors raise an error.

From a source checkout, install `pip install -e '.[astrometry]'` for the joint model and prepared inputs. Use `.[hipparcos]` to include HTOF for raw Hip2 Java-tool files, or `.[gaia-audit]` for ESA source-solution reproduction.

```python
from astroemperor import Simulation

sim = Simulation()
sim.astrometry_mode = 'none'
sim.load_data('HIP64426')
sim.set_engine('reddemcee')
```

## Automatic local inputs

Joint inputs are populated during `load_data()` from `datafiles/<target>/AM`. Gaia discovery accepts one `*_gdr4.csv`, `*_gdr4.vot`, `*_gdr4.votable`, or `*_gdr4.xml` archive file. Hipparcos IAD discovery accepts one `Hxxxxxx.d` Java Tool file or `*_hip2.abs`. Multiple matching files are an error; select an explicit `path` in the metadata. Compatibility Gaia `.abs` files belong to the legacy reader, not the joint archive loader.

Place optional loader settings and required scientific metadata in `AM/astrometry.json`. Paths are relative to that directory. For example:

```json
{
  "reference": {
    "ra": 198.0, "dec": 17.5, "ref_epoch": 2457936.875,
    "parallax": 26.0, "pmra": -581.0, "pmdec": 1.0,
    "radial_velocity": 49.6
  },
  "gaia": {
    "path": "HIP64426_gdr4.csv",
    "expected_source_id": "3937211745905473024"
  }
}
```

These numbers illustrate the schema; use the actual target's reference. The reference is a coordinate and space-motion anchor with RA/Dec in degrees, `ref_epoch` in JD TCB, parallax in mas, proper motions in mas per TCB Julian year (RA includes cos(dec)), and physical systemic radial velocity in km/s. Include `radial_velocity_error` to sample that velocity from an external measurement. RV instrument offsets have separate parameters. An explicitly supplied `astrometry_reference` takes precedence. Otherwise the loader uses the manifest reference, named `astrometry_solutions`, or a Gaia row in `*_catalogue.hg234` (preferred), falling back to the established `*_hipgaia.hg123` only when no new table exists. The new table uses its explicitly labelled GDR4 row as the default coordinate anchor without adding a catalogue likelihood. An invalid or ambiguous preferred table raises an error; it never silently selects an older file.

For a prepared Hipparcos `.abs` file, add a `hipparcos` mapping containing `path`, `source`, `time_scale`, `input_state` (`original` or `recalibrated`), and the actual native `reference` accepted by `load_hip2_iad`. That reference must declare `frame`, `solution_type`, `ref_epoch`, `ra`, `dec`, `parallax`, `pmra`, `pmdec`, and any acceleration/jerk coefficients required by the solution type. Supply documented prior error scaling or additional reference paths through the loader's corresponding options. Java Tool files supply their native reference and TT timing internally.

For `'catalogue'`, the manifest requires a `catalogue` mapping with `source`, `reduction`, `reference`, full `covariance`, `geometry`, `estimator_covariance`, and `estimator_source`. `observed` and `estimator_design` are optional loader arguments. `geometry` is a mapping of `EpochAstrometry` constructor fields: JD TCB `times`, scan directions, parallax factors, tangent point, reference AL path, compatible covariance, provenance, and `metadata.native_years` (or supply the actual estimator design). Use the matching native reduction and weights. The geometry's `observed` array is not fitted in catalogue mode; only the standalone five-parameter vector is fitted. Automatic loading never substitutes an IAD-compressed catalogue.

`joint_astrometry_inputs` remains a dictionary and can optionally override either required prepared dataset. Omit its `hipparcos` key in `'none'` mode. Automatic entries are refreshed when the target or mode changes; explicit overrides remain the caller's responsibility. Missing inputs raise `FileNotFoundError` naming the mode and required file or pattern. Missing metadata, ambiguous files and conflicting selections raise descriptive `ValueError`s. No remote data are fetched and no alternate mode is selected silently.

The `'GOST'` preset requires `*_hip2.abs`, a `*_catalogue.hg234` or `*_hipgaia.hg123` table, and `*_gost.csv`, and fits only RV and AM data. Existing `astrometry_solutions`, `astrometry_reference`, and IAD options remain available for the legacy reference conventions.

## Preferred catalogue export

`AM/<target>_catalogue.hg234` is a named whitespace table. It contains the available HIPP2, GDR2 and GDR3 rows plus a required GDR4 row. Label releases with `catalog` (`HIPP2`, `GDR2`, `GDR3`, `GDR4`) and/or `source_catalog` (`Hipparcos-2`, `Gaia_DR2`, `Gaia_DR3`, `Gaia_DR4`); both labels must agree if present. Row order and a complete four-row set are not required. A GDR4 reference must declare `astro_pipeline=3` and `unreliable_astrometry` explicitly false (`false`, `f` or `0`); missing or unknown diagnostics remain unsuitable for the automatic reference. No additional general `quality_flag` cut is imposed. Keep `ID`, `source_id`, and optional `gdr4_source_id` as exact decimal strings. The GDR4 `ref_epoch` is JD TCB; optional `ref_epoch_format` and `ref_epoch_timescale` must declare `jd` and `tcb`. Retain source units, full covariance and missing older-product fields. Position errors/covariances use RA* (RA times cos(dec)), Dec, parallax and proper-motion units, while the `ra`/`dec` reference coordinates remain degrees.

The automatic reader and explicit joint modes both prefer this export. The GDR4 row sets the reference position, motion, parallax, epoch and astrometric offset origin. The joint parallax bounds use that same reference. Explicit `astrometry_reference` or manifest reference settings still take precedence. HIPP2 residuals retain their own reduction reference. Missing HIPP2 catalogue covariance does not prevent fitting HIPP2 IAD. A reference needs no covariance unless it is selected as a catalogue measurement. Joint modelling still requires a physical systemic radial velocity; supply an evidenced reference if the GDR4 catalogue lacks it.

Source IDs are release-specific. An earlier Gaia row's `ID` or `source_id` does not establish a DR4 association, even when its decimal value is equal. To use a named GDR2/GDR3 anchor with raw DR4 epochs, supply an evidenced `gdr4_source_id` on that anchor, or use the release-local GDR4 row. A mismatching DR4 reference is rejected. Generic physical references without identity metadata retain unresolved identity; they do not acquire a crossmatch by inference. Automatic loading never combines the new GDR4 catalogue covariance with its epochs, or adds older Gaia catalogue terms to a joint DR4 fit. The existing explicitly requested legacy catalogue/epoch combinations require their own dependence assessment.

Release-day checks remain necessary: compare the final archive schema and units with the export contract, verify release-local crossmatches and the real target's epoch identity, reproduce a published single-source solution, and run the catalogue/epoch regression and scientific controls before fitting production data. No prerelease sample establishes production schema stability or a confirmed companion.

## Shared trajectory and data provenance

The shared astrometric state is propagated across mission epochs with perspective acceleration. The two missions constrain this state jointly through their native scan directions, reference points and parallax factors. Epoch adapters retain native JD TCB dates for space motion, catalogue estimators and calibration. Orbital elapsed times are converted once to `sim.rv_time_scale`: TDB by default, or TCB for RV timestamps declared in that scale. Periods and the phase origin follow that clock. RV dates are converted separately to TCB for barycentric space-motion propagation. Native observation objects and catalogue proper-motion/scan-year conventions remain unchanged. Each planet adds its reflex orbit to the same trajectory. Its fitted RV semi-amplitude, period, eccentricity and inclination determine the primary's linear reflex semi-major axis, and the shared parallax determines its angular size. The stellar mass enters the derived masses through the mass function. This model assumes the epoch photocentre follows the primary. A luminous companion can require additional information about its light contribution. The joint modes use `keplerian_parameterisation=0` and independent Keplerians with `switch_dynamics=False`. Other orbital parameterisations and dynamics options remain available through the established workflows.

Keep the position and proper-motion anchor independent of any astrometric likelihood terms. A catalogue solution may specify the coordinate origin without adding its parallax, covariance or other data as a prior. Supply standalone Hipparcos data for the Hipparcos term. An HGCA solution incorporates Hipparcos and Gaia astrometry, and its proper motions share those data with the individual missions. Earlier Gaia solutions also overlap the DR4 epoch measurements. Fitting any of those additional astrometric terms would require an explicit joint dependence model. [Brandt (2021)](https://arxiv.org/abs/2105.11662)

## Gaia DR4 epochs

Use `astroemperor.astrometry.joint_gaia.load_gaia_dr4` with the original epoch DataLink CSV or VOTable and the expected Gaia source identifier. `centroid_pos_al` is the local-plane along-scan coordinate at the source's `ra0`, `dec0` tangent point. The loader uses the sine of `scan_pos_angle` for east (RA*) and the cosine for north (Dec), converting the angle from degrees. It reads the CCD observation time in nanoseconds relative to J2010.0 TCB, adds the supplied transit barycentric time correction and uses the transit along-scan parallax factor. It retains transit and CCD identifiers, selection flags, and the colour and excess-noise fields. This branch fits individual CCDs on the actual observation times, using the AGIS selection by default and the native DR4 reference epoch J2017.5 TCB. [Gaia DR4 data model](https://www.cosmos.esa.int/web/gaia/dr4#datamodel), [ESA Gaia source-update documentation](https://esa.github.io/gaia-supdate/)

`centroid_pos_error_al` supplies the baseline by default. Its variance already includes the IPD uncertainty and AGIS calibration excess. Gaia's separate AGIS source excess-noise estimate comes from a source solution, so it can include the orbital signal of interest. The default `excess_noise='exclude'` leaves that term out of the baseline. Selecting `excess_noise='baseline'` adds it as a fixed baseline contribution, on which the Gaia scale acts. This option requires `fit_jitter=False` and `jitter=0.0` for Gaia. For a source model requiring pseudocolour, supply the appropriate external differential colour correction or uncertainty against the published effective wavenumber and colour factors. The along-scan correction is `-colour_factor_al * colour_offset` with the offset in inverse microns. `colour_model='constrained'` integrates a Gaussian prior on the offset separately from measurement noise. Use `reproduce_gaia_source()` with the optional `gaiasupdate` package to audit the single-source conventions separately from the orbit fit. The local HIP64426 CSV and ESA prerelease VOTable agree across all 558 selected CCDs. [ESA Gaia source-update implementation](https://esa.github.io/gaia-supdate/_modules/gaiasupdate/epoch_astrometry.html)

## Recalibrated Hipparcos-2 epochs

Declare whether the source files contain the original Hip2 residuals and compatible original formal errors, or a consistently recalibrated product. For original inputs, the Brandt, Michalik & Brandt recalibration shifts the measured along-scan residual by +0.140 mas and adds 2.25 mas in quadrature to the original formal error. For recalibrated inputs, use the product's matched residuals, reference solution and errors directly. If a refit moved the reference sky path, using the old reference solution with the new residuals would change the reconstructed observations. [Brandt, Michalik & Brandt (2023)](https://academic.oup.com/rasti/article/2/1/218/7153350)

Use `astroemperor.astrometry.joint_hipparcos.load_hip2_iad()` and the original Hip2 Java-tool scan files when available. HTOF handles the reduction's rejected measurements and supported repairs for inconsistencies in the published IAD. The importer uses native Julian-year offsets from J1991.25 TT and converts them to TCB. A separate Rømer correction requires delay metadata unavailable in the Java-tool files. For prepared `.abs` files, supply the source reference and date time scale, and declare any known published error scale to undo before recalibration. When the fitted reference was a seven- or nine-parameter solution, its acceleration or jerk enters the source path used to reconstruct the observations. Supply `reference_extra_al` for any additional known reference-path term such as perspective. The physical orbit and barycentric trajectory then replace that reference path in the prediction. Uncertainty recalibration can improve the statistical model of the released IAD. Information suppressed during the Hip2 reduction can still be absent. [HTOF](https://github.com/gmbrandt/HTOF), [Brandt, Michalik & Brandt (2023)](https://academic.oup.com/rasti/article/2/1/218/7153350)

## Standalone Hipparcos catalogue

Use `astroemperor.astrometry.joint_hipparcos.load_hipparcos_catalogue()` and declare the catalogue reduction as `Hip1`, `Hip2`, or `Hip2_recalibrated`. Supply its full covariance and the observing epochs, scan geometry, and angular covariance associated with the catalogue estimator. Supply the reference model for those scans in the same frame and at the same native epoch as the catalogue. The catalogue order is east position (RA*), north position (Dec), parallax, east proper motion and north proper motion. The two positions are local offsets in mas. Parallax uses mas and proper motions use mas/year. This branch supports five-parameter catalogue solutions and requires a full-rank design. To construct a recalibrated catalogue from matching epochs, set `reduction='Hip2_recalibrated'` and pass `recalibrated_iad=hip_epochs`. [Leclerc et al. (2023)](https://arxiv.org/abs/2209.04210)

The fixed catalogue operator maps an along-scan difference between the physical trajectory and reference sky path into catalogue-parameter differences. This includes curvature from orbital motion and changes in the barycentric trajectory across the observing window.

```text
L_H = solve(A_H.T @ W_H @ A_H, A_H.T @ W_H)
a_pred = a_reference + L_H @ (y_model - y_reference)
```

Here `A_H` is the catalogue design matrix and `W_H` contains the estimator's original weights. Provide the native scan-year offsets in the geometry or pass the actual along-scan Jacobian as `estimator_design`. The fit uses only the resulting catalogue vector likelihood. The input scan geometry supports prediction and covariance propagation, so it need not contain the corresponding measured residuals. Linear compression retains the projection of curvature onto the five fitted parameters and discards components outside that design. Supply matching weights for the declared product, including any recalibration already used in its estimator. With a recalibrated catalogue, its measurement covariance must come from that same refit or a product with equivalent conventions.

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

Plots use the fitted likelihood predictions, residuals and effective covariance. Gaia-only mode saves a combined orbit/residual figure and one figure per planet with the other fitted planets removed. Recalibrated Hipparcos mode uses three panels: the combined Hipparcos/Gaia sky signal in a common tangent plane, Gaia residuals, and Hipparcos residuals. Catalogue mode uses Gaia sky and residual panels plus Cholesky-whitened Hipparcos catalogue residuals in the stated five-parameter order. These whitened components account for covariance and are not five independent native parameter errors.

GOST retains its sky, Gaia catalogue and Hipparcos residual layout. All summed curves use a shared physical time grid, and nodes are displayed separately for each planet. Sky points are model-conditioned AL projections: the fitted model supplies the unmeasured cross-scan coordinate. The catalogue term is not displayed as observed Hipparcos epoch residuals.

`per_planet=False` disables extra companion figures. `binning='transit'` displays generalized least-squares transit means in the joint modes using the full fitted within-transit covariance; CCDs remain the likelihood inputs. A per-mission mapping such as `binning={'gaia': 'transit', 'hipparcos': 'ccd'}` is also supported for joint plots. Plot functions return the combined Figure; its `planet_figures` list holds any companion Figures. Reports record `phase_epoch_jd` together with `orbit_time_scale`.

`sim.joint_astrometry_report()` reports the selected mode, active datasets, likelihood contributions, priors and noise values, and data and calibration provenance for the fitted point. Use `sim.prepare_joint_model(n_planets=1)` and pass a free-parameter vector to the report to inspect a point without sampling. After sampling, `restore/joint_astrometry.json` records the report alongside the normal posterior outputs. Sampled jitter and scale parameters appear with the other parameters in the normal posterior summaries. Likelihood contributions can also help diagnose a frame mismatch or inconsistent uncertainty convention.

Compare planet counts or noise hypotheses within a mode using identical observations, quality cuts, and priors on shared parameters. Adding Hipparcos changes the data whose probability the evidence describes. Evidences across those different data vectors do not furnish a Bayes factor for the inclusion of Hipparcos.
