"""Input-layer checks for independently selected astrometry measurements.

Run with ``python -m unittest discover -s tests -p 'test_astrometry_inputs.py'``.
The synthetic catalogues and scan files are intentionally small: no sampler or
generated likelihood is needed to verify the data contract.
"""

import itertools
import json
import shutil
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from astroemperor import Simulation
from astroemperor.qol_utils import DataWrapper


ASTROMETRIC_FIELDS = ("ra", "dec", "parallax", "pmra", "pmdec")
REFERENCE_EPOCHS = {
    "HIPP2": 2448348.75,
    "GDR2": 2457206.0,
    "GDR3": 2457388.5,
    "GDR4": 2457936.875,
}


def reference_solution(name):
    return {
        "ref_epoch": REFERENCE_EPOCHS[name],
        "ra": 70.0,
        "dec": -30.0,
        "parallax": 20.0,
        "pmra": 60.0,
        "pmdec": -10.0,
        "radial_velocity": 15.0,
    }


def catalogue_frame(names, labelled=True):
    rows = []
    for name in names:
        row = reference_solution(name)
        row.update({field + "_error": 0.2 for field in ASTROMETRIC_FIELDS})
        row.update({
            a + "_" + b + "_cov": 0.0
            for a, b in itertools.combinations(ASTROMETRIC_FIELDS, 2)
        })
        if labelled:
            row["catalog"] = name
        rows.append(row)
    return pd.DataFrame(rows)


def iad_frame(name, with_orbit_ids=True):
    origin = REFERENCE_EPOCHS[name]
    epochs = np.linspace(-0.8, 0.8, 9)
    angles = np.linspace(0.0, 2.5, len(epochs))
    result = pd.DataFrame({
        "BJD": origin + epochs * 365.25,
        "EPOCH": epochs,
        "PARF": np.cos(angles * 2),
        "CPSI": np.cos(angles),
        "SPSI": np.sin(angles),
        "RES": np.linspace(-0.1, 0.1, len(epochs)),
        "SRES": np.full(len(epochs), 0.2),
    })
    if with_orbit_ids:
        result.insert(1, "IORB", np.arange(len(result)))
    return result


class AstrometryInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.am_directory = self.base / "datafiles" / "target" / "AM"
        self.am_directory.mkdir(parents=True)

    def write_iad(self, name, frame=None):
        suffix = "hip2" if name == "HIPP2" else "gdr4"
        destination = self.am_directory / ("target_" + suffix + ".abs")
        (iad_frame(name) if frame is None else frame).to_csv(
            destination, sep=" ", index=False,
        )
        if name == 'HIPP2':
            loader = dict(reference=dict(reference_solution(name), frame='Hipparcos-2', solution_type=5),
                          source='original synthetic Hip2 scans', time_scale='tcb', input_state='original')
            header = {'version': 1, 'kind': 'raw', 'loader': loader}
            destination.write_text('# astroemperor_hip2 ' + json.dumps(header) + '\n' + destination.read_text())
        return destination

    def test_legacy_uses_fixed_recalibration_and_reuses_one_cache(self):
        path = self.write_iad('HIPP2')
        original = path.read_bytes()
        am = self.load({'hipp2_iad': True}, solutions={'HIPP2': reference_solution('HIPP2')})['AM']
        prepared = am['hipparcos_preparation']
        raw = iad_frame('HIPP2')
        np.testing.assert_allclose(am['df_hipp'].RES, raw.RES + 0.140, atol=1e-11)
        np.testing.assert_allclose(am['df_hipp'].SRES**2, raw.SRES**2 + 2.25**2)
        self.assertTrue(prepared.provenance['recalibrated'])
        self.assertEqual(path.read_bytes(), original)
        cache = path.with_name('target_hip2r.abs')
        timestamp = cache.stat().st_mtime_ns
        again = self.load({'hipp2_iad': True}, solutions={'HIPP2': reference_solution('HIPP2')})['AM']
        self.assertEqual(cache.stat().st_mtime_ns, timestamp)
        np.testing.assert_array_equal(am['df_hipp'].RES, again['df_hipp'].RES)
        self.assertEqual(list(self.am_directory.glob('*.json')), [])

    def test_headerless_hipparcos_requires_a_declared_input_state_and_clock(self):
        path = self.write_iad('HIPP2')
        path.write_text(path.read_text().split('\n', 1)[1])
        with self.assertRaisesRegex(ValueError, 'Headerless Hipparcos.*metadata'):
            self.load({'hipp2_iad': True}, solutions={'HIPP2': reference_solution('HIPP2')})

    def write_catalogues(self, names=("HIPP2", "GDR2", "GDR3"),
                         labelled=True, frame=None):
        destination = self.am_directory / "target_hipgaia.hg123"
        (catalogue_frame(names, labelled) if frame is None else frame).to_csv(
            destination, sep=" ", index=False, na_rep="nan",
        )
        return destination

    def write_gost(self):
        # Dense, varying scan directions leave enough valid samples after the
        # release-specific dead-time filtering to recover five coefficients.
        times = np.linspace(2456900.0, 2457850.0, 240)
        angles = np.linspace(0.0, 30.0, len(times))
        pd.DataFrame({
            "ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]": times,
            "scanAngle[rad]": angles,
            "parallaxFactorAlongScan": np.sin(angles * 1.7),
            "parallaxFactorAcrossScan": np.cos(angles * 1.7),
        }).to_csv(self.am_directory / "target_gost.csv", index=False)

    def load(self, selection=None, solutions=None, reference=None, iad_options=None):
        return DataWrapper(
            "target", read_loc=str(self.base) + "/", include=["AM"],
            astrometry_data=selection,
            astrometry_solutions=solutions,
            astrometry_reference=reference,
            astrometry_iad_options=iad_options,
        )

    def test_all_fifteen_nonempty_component_selections(self):
        self.write_iad("HIPP2")
        self.write_iad("GDR4")
        self.write_catalogues()
        self.write_gost()
        solutions = {"GDR4": reference_solution("GDR4")}
        tested = 0
        for hipp, gdr4, catalogues in itertools.product(
                (False, True), (False, True),
                ((), ("GDR2",), ("GDR3",), ("GDR2", "GDR3"))):
            if not (hipp or gdr4 or catalogues):
                continue
            selection = {
                "hipp2_iad": hipp, "catalogues": catalogues,
                "gdr4_iad": gdr4,
            }
            with self.subTest(selection=selection):
                am = self.load(selection, solutions)["AM"]
                self.assertTrue(am["use"])
                expected_iad = ({"HIPP2"} if hipp else set()) | (
                    {"GDR4"} if gdr4 else set())
                self.assertEqual(set(am["iad_sources"]), expected_iad)
                self.assertEqual(set(am["catalog_sources"]), set(catalogues))
                self.assertEqual(tuple(am["cats"]), catalogues)
                self.assertEqual(am["AM_hipp"], hipp)
                self.assertEqual(am["AM_gdr4"], gdr4)
                self.assertEqual(am["AM_cata"], bool(catalogues))
                self.assertEqual(am["AM_gost"], bool(catalogues))
                for name in expected_iad:
                    source = am["iad_sources"][name]
                    self.assertEqual(len(source["data"]), 9)
                    self.assertEqual(source["reduction_reference"]["ref_epoch"],
                                     REFERENCE_EPOCHS[name])
                for source in am["catalog_sources"].values():
                    self.assertEqual(np.asarray(source["observed"]).shape, (5,))
                    self.assertEqual(np.asarray(source["covariance"]).shape, (5, 5))
                    self.assertEqual(source["GSV"].shape,
                                     (5, int(source["mask"].sum())))
                self.assertTrue(np.isfinite(am["common_t"]))
                tested += 1
        self.assertEqual(tested, 15)

    def test_disabled_measurements_are_not_read(self):
        for name in ("target_hip2.abs", "target_gdr4.abs", "target_gost.csv",
                     "target_hipgaia.hg123"):
            (self.am_directory / name).write_text("not a valid data file\n")
        am = self.load({})["AM"]
        self.assertFalse(am["use"])
        self.assertEqual(am["iad_sources"], {})
        self.assertEqual(am["catalog_sources"], {})

    def test_gdr4_only_needs_no_hip_catalogue_or_gost_file(self):
        self.write_iad("GDR4", iad_frame("GDR4", with_orbit_ids=False))
        am = self.load({"gdr4_iad": True}, {
            "GDR4": reference_solution("GDR4"),
        })["AM"]
        self.assertEqual(set(am["iad_sources"]), {"GDR4"})
        self.assertEqual(am["catalog_sources"], {})
        self.assertEqual(am["fit_reference"]["ref_epoch"],
                         REFERENCE_EPOCHS["GDR4"])

    def test_automatic_selection_reports_missing_gdr4_reference_without_fallback(self):
        self.write_iad("HIPP2")
        self.write_iad("GDR4")
        self.write_catalogues(labelled=False)
        self.write_gost()
        with self.assertRaisesRegex(ValueError, "GDR4"):
            self.load()

    def test_automatic_selection_includes_gdr4_with_a_reference(self):
        self.write_iad("GDR4")
        am = self.load(solutions={"GDR4": reference_solution("GDR4")})["AM"]
        self.assertEqual(set(am["iad_sources"]), {"GDR4"})

    def test_automatic_selection_prefers_hipp_and_gdr4_over_gaia_catalogues(self):
        self.write_iad("HIPP2")
        self.write_iad("GDR4")
        self.write_catalogues()
        self.write_gost()
        am = self.load(solutions={"GDR4": reference_solution("GDR4")})["AM"]
        self.assertEqual(set(am["iad_sources"]), {"HIPP2", "GDR4"})
        self.assertEqual(am["catalog_sources"], {})
        self.assertEqual(am["cats"], [])
        self.assertFalse(am["AM_gost"])
        self.assertFalse(am["AM_cata"])
        self.assertTrue(am["df_gost"].empty)

    def test_automatic_gdr4_precedence_does_not_read_unused_malformed_gost(self):
        self.write_iad("HIPP2")
        self.write_iad("GDR4")
        self.write_catalogues()
        (self.am_directory / "target_gost.csv").write_text("malformed\n")
        am = self.load(solutions={"GDR4": reference_solution("GDR4")})["AM"]
        self.assertEqual(set(am["iad_sources"]), {"HIPP2", "GDR4"})
        self.assertEqual(am["catalog_sources"], {})
        self.assertTrue(am["df_gost"].empty)

    def test_automatic_gdr4_without_hipp_file_ignores_available_hipp_metadata(self):
        self.write_iad("GDR4")
        self.write_catalogues()
        self.write_gost()
        solutions = {name: reference_solution(name) for name in ("HIPP2", "GDR4")}
        am = self.load(solutions=solutions)["AM"]
        self.assertEqual(set(am["iad_sources"]), {"GDR4"})
        self.assertFalse(am["AM_hipp"])
        self.assertEqual(am["catalog_sources"], {})
        self.assertTrue(am["df_hipp"].empty)

    def test_automatic_selection_uses_catalogues_when_gdr4_is_absent(self):
        self.write_catalogues()
        self.write_gost()
        for hipp in (False, True):
            with self.subTest(hipp_file=hipp):
                if hipp:
                    self.write_iad("HIPP2")
                am = self.load()["AM"]
                self.assertEqual(set(am["iad_sources"]), {"HIPP2"} if hipp else set())
                self.assertEqual(tuple(am["catalog_sources"]), ("GDR2", "GDR3"))
                self.assertTrue(am["AM_gost"])
                self.assertFalse(am["AM_gdr4"])

    def test_automatic_selection_uses_hipp_only_without_gdr4_or_gost(self):
        self.write_iad("HIPP2")
        self.write_catalogues()
        am = self.load()["AM"]
        self.assertEqual(set(am["iad_sources"]), {"HIPP2"})
        self.assertEqual(am["catalog_sources"], {})
        self.assertFalse(am["AM_gost"])
        self.assertFalse(am["AM_gdr4"])

    def test_explicit_catalogue_selection_overrides_present_gdr4_file(self):
        self.write_catalogues()
        self.write_gost()
        (self.am_directory / "target_gdr4.abs").write_text("malformed\n")
        am = self.load({"catalogues": ("GDR3",)})["AM"]
        self.assertEqual(tuple(am["catalog_sources"]), ("GDR3",))
        self.assertEqual(am["iad_sources"], {})
        self.assertFalse(am["AM_gdr4"])

    def test_automatic_absolute_gdr4_uses_gdr3_anchor_without_gdr4_solution(self):
        self.write_iad("GDR4")
        options = {"GDR4": {"observation_kind": "along_scan_position",
                            "ra0": 70.0, "dec0": -30.0}}
        am = self.load(solutions={"GDR3": reference_solution("GDR3")},
                       reference="GDR3", iad_options=options)["AM"]
        self.assertEqual(set(am["iad_sources"]), {"GDR4"})
        self.assertEqual(am["catalog_sources"], {})
        self.assertEqual(am["fit_reference_name"], "GDR3")
        self.assertEqual(set(am["reference_solutions"]), {"GDR3"})
        source = am["iad_sources"]["GDR4"]
        self.assertEqual(source["observation_kind"], "along_scan_position")
        self.assertIsNone(source["reduction_reference"])
        self.assertEqual(source["tangent_reference"], {"ra": 70.0, "dec": -30.0})
        np.testing.assert_allclose(source["data"]["RES"], iad_frame("GDR4")["RES"])

    def test_automatic_catalogue_selection_requires_its_metadata(self):
        self.write_gost()
        with self.assertRaisesRegex(ValueError, "GDR[23]"):
            self.load()

    def test_automatic_gdr4_selection_ignores_an_irrelevant_malformed_table(self):
        self.write_iad("GDR4")
        (self.am_directory / "target_hipgaia.hg123").write_text("malformed\n")
        am = self.load(solutions={"GDR4": reference_solution("GDR4")})["AM"]
        self.assertEqual(set(am["iad_sources"]), {"GDR4"})
        self.assertEqual(am["catalog_sources"], {})

    def test_large_iad_orbit_identifiers_keep_their_precision(self):
        frame = iad_frame("GDR4")
        ids = np.arange(len(frame), dtype=np.int64) + 24802890040890569
        frame["IORB"] = ids
        self.write_iad("GDR4", frame)
        source = self.load({"gdr4_iad": True}, {
            "GDR4": reference_solution("GDR4"),
        })["AM"]["iad_sources"]["GDR4"]
        self.assertTrue(np.issubdtype(source["data"]["IORB"].dtype, np.integer))
        np.testing.assert_array_equal(source["data"]["IORB"].to_numpy(), ids)

    def test_hipp_only_accepts_external_reference_and_ignores_disabled_files(self):
        self.write_iad("HIPP2")
        (self.am_directory / "target_hipgaia.hg123").write_text("malformed\n")
        (self.am_directory / "target_gost.csv").write_text("malformed\n")
        am = self.load({"hipp2_iad": True}, {
            "hip2": reference_solution("HIPP2"),
        })["AM"]
        self.assertEqual(set(am["iad_sources"]), {"HIPP2"})
        self.assertEqual(am["catalog_sources"], {})

    def test_missing_requested_file_is_an_input_error(self):
        with self.assertRaises(ValueError):
            self.load({"gdr4_iad": True}, {
                "GDR4": reference_solution("GDR4"),
            })

    def test_missing_requested_reference_is_an_input_error(self):
        self.write_iad("GDR4")
        with self.assertRaises(ValueError):
            self.load({"gdr4_iad": True})

    def test_invalid_component_selection_is_rejected(self):
        for selection in ({"gdr4": True}, {"gdr4_iad": "yes"},
                          {"catalogues": ("GDR4",)},
                          {"catalogues": ("GDR2", "GDR2")}):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    self.load(selection)

    def test_invalid_reference_values_are_rejected(self):
        self.write_iad("GDR4")
        reference = reference_solution("GDR4")
        reference["pmra"] = np.nan
        with self.assertRaises(ValueError):
            self.load({"gdr4_iad": True}, {"GDR4": reference})

    def test_null_reference_solution_is_an_input_error(self):
        self.write_iad("GDR4")
        with self.assertRaises(ValueError):
            self.load({"gdr4_iad": True}, {"GDR4": None})

    def test_reference_radial_velocity_is_optional_but_must_be_valid_if_given(self):
        self.write_iad("GDR4")
        missing = object()
        for value in (missing, None, np.nan):
            with self.subTest(optional_value=value):
                reference = reference_solution("GDR4")
                reference.pop("radial_velocity")
                if value is not missing:
                    reference["radial_velocity"] = value
                am = self.load({"gdr4_iad": True}, {"GDR4": reference})["AM"]
                self.assertNotIn("radial_velocity", am["reference_solutions"]["GDR4"])
                self.assertNotIn("radial_velocity", am["fit_reference"])
                self.assertNotIn("radial_velocity",
                                 am["iad_sources"]["GDR4"]["reduction_reference"])
        for value in (np.inf, "unknown"):
            with self.subTest(invalid_value=value):
                reference = reference_solution("GDR4")
                reference["radial_velocity"] = value
                with self.assertRaises(ValueError):
                    self.load({"gdr4_iad": True}, {"GDR4": reference})

    def test_selected_catalogue_requires_gost(self):
        self.write_catalogues()
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR3",)})

    def test_reference_can_come_from_a_disabled_catalogue(self):
        self.write_iad("HIPP2")
        self.write_catalogues()
        am = self.load({"hipp2_iad": True}, reference="gdr3")["AM"]
        self.assertEqual(am["fit_reference"]["ref_epoch"],
                         REFERENCE_EPOCHS["GDR3"])
        self.assertEqual(am["catalog_sources"], {})

    def test_iad_epoch_origin_is_preserved_separately_from_solution_epoch(self):
        frame = iad_frame("GDR4")
        origin = REFERENCE_EPOCHS["HIPP2"]
        frame["EPOCH"] = (frame["BJD"] - origin) / 365.25
        self.write_iad("GDR4", frame)
        am = self.load({"gdr4_iad": True}, {
            "GDR4": reference_solution("GDR4"),
        })["AM"]
        source = am["iad_sources"]["GDR4"]
        np.testing.assert_allclose(source["data"]["EPOCH"], frame["EPOCH"])
        self.assertAlmostEqual(source["epoch_origin"], origin)
        self.assertEqual(source["reduction_reference"]["ref_epoch"],
                         REFERENCE_EPOCHS["GDR4"])

    def test_iad_validation_rejects_invalid_errors_and_epoch_origins(self):
        for bad_field, bad_value in (("SRES", 0.0), ("RES", np.inf),
                                     ("EPOCH", 50.0)):
            with self.subTest(field=bad_field):
                frame = iad_frame("GDR4")
                frame.loc[0, bad_field] = bad_value
                self.write_iad("GDR4", frame)
                with self.assertRaises(ValueError):
                    self.load({"gdr4_iad": True}, {
                        "GDR4": reference_solution("GDR4"),
                    })

    def test_named_single_catalogue_has_no_legacy_row_requirement(self):
        self.write_catalogues(names=("GDR3",))
        self.write_gost()
        am = self.load({"catalogues": ("GDR3",)})["AM"]
        self.assertEqual(tuple(am["catalog_sources"]), ("GDR3",))
        self.assertEqual(am["df_astro"].shape, (1, 5))

    def test_unlabelled_subset_is_rejected_instead_of_guessing_release(self):
        self.write_catalogues(names=("GDR2", "GDR3"), labelled=False)
        self.write_gost()
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR3",)})

    def test_only_selected_catalogue_covariances_are_validated(self):
        frame = catalogue_frame(("HIPP2", "GDR2", "GDR3"))
        frame.loc[1, "ra_dec_cov"] = 1.0  # Invalid DR2 covariance.
        self.write_catalogues(frame=frame)
        self.write_gost()
        am = self.load({"catalogues": ("GDR3",)})["AM"]
        self.assertEqual(set(am["catalog_sources"]), {"GDR3"})
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR2",)})

    def test_negative_catalogue_uncertainty_is_rejected(self):
        frame = catalogue_frame(("GDR3",))
        frame.loc[0, "ra_error"] = -0.2
        self.write_catalogues(frame=frame)
        self.write_gost()
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR3",)})

    def test_missing_or_nonnumeric_covariance_fields_are_input_errors(self):
        self.write_gost()
        for missing in ("ra_error", "ra_dec_cov"):
            with self.subTest(missing=missing):
                frame = catalogue_frame(("GDR3",)).drop(columns=missing)
                self.write_catalogues(frame=frame)
                with self.assertRaises(ValueError):
                    self.load({"catalogues": ("GDR3",)})
        frame = catalogue_frame(("GDR3",))
        frame["ra_error"] = frame["ra_error"].astype(object)
        frame.loc[0, "ra_error"] = "unknown"
        self.write_catalogues(frame=frame)
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR3",)})

    def test_hipp_iad_reference_does_not_require_catalogue_covariance(self):
        self.write_iad("HIPP2")
        frame = catalogue_frame(("HIPP2", "GDR2", "GDR3"))
        covariance_columns = [name for name in frame.columns
                              if name.endswith(("_error", "_cov"))]
        frame.loc[0, covariance_columns] = np.nan
        self.write_catalogues(frame=frame)
        self.write_gost()
        am = self.load({"hipp2_iad": True,
                        "catalogues": ("GDR2", "GDR3")})["AM"]
        self.assertEqual(set(am["iad_sources"]), {"HIPP2"})
        self.assertEqual(set(am["catalog_sources"]), {"GDR2", "GDR3"})
        self.assertEqual(am["AM_inv_COV"].shape, (3, 5, 5))
        for name in ("GDR2", "GDR3"):
            np.testing.assert_allclose(am["catalog_sources"][name]["covariance"],
                                       np.eye(5) * 0.04)

    def test_covariance_with_positive_determinant_can_still_be_invalid(self):
        frame = catalogue_frame(("GDR3",))
        # Two negative eigenvalues give a positive determinant. The validation
        # must check positive definiteness, not just slogdet's sign.
        frame.loc[0, "ra_dec_cov"] = 0.08
        frame.loc[0, "parallax_pmra_cov"] = 0.08
        self.write_catalogues(frame=frame)
        self.write_gost()
        with self.assertRaises(ValueError):
            self.load({"catalogues": ("GDR3",)})

    def test_covariance_construction_uses_positions_not_dataframe_labels(self):
        wrapper = self.load({})
        subset = catalogue_frame(("HIPP2", "GDR2", "GDR3")).iloc[[2]]
        covariance = wrapper._construct_cov(subset)
        self.assertEqual(covariance.shape, (1, 5, 5))
        np.testing.assert_allclose(covariance[0], np.eye(5) * 0.04)

    def test_repeated_dead_time_validation_is_idempotent(self):
        self.write_catalogues()
        self.write_gost()
        wrapper = self.load({"catalogues": ("GDR2", "GDR3")})
        am = wrapper["AM"]
        masks = {name: am["mask_" + name].copy() for name in am["cats"]}
        gaps = {name: am["dead_" + name.lower()].copy() for name in am["cats"]}
        wrapper.astrometry_validate_epochs()
        for name in am["cats"]:
            np.testing.assert_array_equal(am["mask_" + name], masks[name])
            pd.testing.assert_frame_equal(am["dead_" + name.lower()], gaps[name])

    def test_legacy_hip21850_inputs_still_prepare(self):
        tests_directory = Path(__file__).resolve().parent
        shutil.copytree(tests_directory / 'datafiles/HIP21850', self.base / 'datafiles/HIP21850')
        # This layout regression declares its historical fixture conventions;
        # production headerless exports need their actual source metadata.
        wrapper = DataWrapper("HIP21850", read_loc=str(self.base) + "/", include=["AM"],
                              astrometry_iad_options={'HIPP2': {
                                  'input_state': 'original', 'time_scale': 'tcb',
                                  'source': 'legacy layout fixture with test-declared conventions'}})
        am = wrapper["AM"]
        self.assertTrue(am["use"])
        self.assertEqual(set(am["iad_sources"]), {"HIPP2"})
        self.assertEqual(tuple(am["catalog_sources"]), ("GDR2", "GDR3"))
        self.assertEqual(am["AM_inv_COV"].shape, (3, 5, 5))
        self.assertEqual(am["df_astro"].shape, (2, 5))
        self.assertEqual(am["fit_reference"]["ref_epoch"],
                         REFERENCE_EPOCHS["GDR3"])

    def test_simulation_exposes_gdr4_inputs_without_rv(self):
        self.write_iad("GDR4")
        sim = Simulation()
        sim.logger = lambda *args, **kwargs: None
        sim.read_loc = str(self.base) + "/"
        sim.include_data = ["AM"]
        sim.astrometry_data = {"gdr4_iad": True}
        sim.astrometry_solutions = {"GDR4": reference_solution("GDR4")}
        sim.load_data("target")
        self.assertTrue(sim.switch_AM)
        self.assertTrue(sim.switch_inclination)
        self.assertFalse(sim.switch_RV)
        self.assertIsNone(sim.my_data)
        self.assertIs(sim.data_AM, sim.data_wrapper["AM"])
        self.assertEqual(set(sim.data_AM["iad_sources"]), {"GDR4"})
        self.assertEqual(sim.my_data_common_t,
                         iad_frame("GDR4")["BJD"].min())

    def test_simulation_reload_resets_component_switches_and_time_origin(self):
        self.write_iad("GDR4")
        sim = Simulation()
        sim.logger = lambda *args, **kwargs: None
        sim.read_loc = str(self.base) + "/"
        sim.include_data = ["RV", "AM"]
        sim.astrometry_data = {"gdr4_iad": True}
        sim.astrometry_solutions = {"GDR4": reference_solution("GDR4")}
        sim.load_data("target")

        rv_directory = self.am_directory.parent / "RV"
        rv_directory.mkdir()
        np.savetxt(rv_directory / "target.vels", np.column_stack([
            np.arange(2459000.0, 2459004.0), np.arange(4.0), np.ones(4),
        ]))
        sim.astrometry_data = {}
        sim.load_data("target")
        self.assertTrue(sim.switch_RV)
        self.assertFalse(sim.switch_AM)
        self.assertFalse(sim.switch_inclination)
        self.assertIsNone(sim.data_AM)
        self.assertEqual(sim.my_data_common_t, 2459000.0)
        self.assertEqual(sim.nins__, 1)
        np.testing.assert_array_equal(sim.my_data["BJD"], np.arange(4.0))


if __name__ == "__main__":
    unittest.main()
