"""Native EMPRESS export handoffs without sampling or scientific source writes."""

import contextlib
from copy import deepcopy
from hashlib import sha256
import importlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import quote

import numpy as np

from astroemperor import Simulation
from astroemperor.cloak.empress import prepare_empress_target, plan_empress_search
from astroemperor.cloak.search import prepare_suggestion, suggest_models


TARGET = "HD 12+34/%"
FOLDER = quote(TARGET, safe="")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def independent_config():
    limits = {"Period": [1.1, 500.], "Amplitude": [.001, 100.],
              "Phase": [0., 2 * math.pi], "Eccentricity": [0., .9],
              "Longitude": [0., 2 * math.pi], "Offset": [-1000., 1000.],
              "Jitter": [.001, 50.]}
    return {"mode": "RV", "priors": {name: {"prior": "Uniform", "limits": bounds,
                               "prargs": None}
                       for name, bounds in limits.items()},
            "initial_half_widths": {"Period": .1, "Amplitude": .2,
                                    "Phase": .05, "Eccentricity": .05,
                                    "Longitude": .05, "Offset": .3}}


def make_export(root, branch_module):
    """A saved circular branch, with a display name unlike its literal folder."""
    epoch = 2457000.125
    period, amplitude, phase = 13.171, 5., math.atan2(4., 3.)
    component = {"period_days": period, "frequency_per_day": 1 / period,
                 "cosine_coefficient": 3., "sine_coefficient": -4.,
                 "amplitude": amplitude, "phase_radians": phase,
                 "epoch": epoch, "eccentricity": 0.,
                 "frequency_status": "jointly_refined"}
    offsets = {"H1": 299.1, "COR98": -81.3}
    saved = {"target": TARGET,
             "rv_data": {"units": "m/s", "time_unit": "day",
                         "time_convention": "native BJD source clock unresolved"},
             "selection": {"leader_path": "A", "status": "provisional_leader"},
             "search": {"epoch": epoch, "status": "unresolved",
                        "stop_reason": "depth_limit_exhausted",
                        "config": {"min_period_days": 1.1,
                                   "max_period_days": 2000.},
                        "baseline": {"components": [],
                                     "offsets": {"H1": 300., "COR98": -84.},
                                     "bic": 300., "chi2": 500.},
                        "nodes": [{"path": "A", "id": "root:p1",
                                   "leader_eligible": True, "status": "fit_passing",
                                   "stop_reason": "depth_limit_exhausted",
                                   "fit": {"components": [component],
                                           "offsets": offsets, "bic": 200.,
                                           "chi2": 300.}}]},
             "provenance": {"input_fingerprint": "saved-rv-selection",
                            "decree_run": "frozen-test-generation"}}
    handoff = branch_module.initial_positions(saved)
    rv_directory = root / "datafiles" / FOLDER / "RV"
    rv_directory.mkdir(parents=True)
    datasets = []
    spacing = np.array([0., .4, 1.7, 4., 7.3, 11., 13., 18., 23.,
                        29., 33., 38., 43., 49., 56., 64., 71., 83.])
    for group, filename, shift in (("H1", "a_H1.vels", 0.),
                                   ("COR98", "z_COR98.vels", .25)):
        time = epoch + 7 + spacing + shift
        rv = offsets[group] + amplitude * np.cos(2 * np.pi * (time - epoch) / period + phase)
        path = rv_directory / filename
        np.savetxt(path, np.column_stack((time, rv, np.full(len(time), .7))),
                   fmt="%.17g")
        datasets.append({"group": group, "filename": filename,
                         "path": str(path.relative_to(root)), "sha256": digest(path)})
    starts = root / "starts.json"
    starts.write_text(json.dumps(handoff), encoding="utf-8")
    record = {"folder": FOLDER,
              "starts": {"path": "starts.json", "sha256": digest(starts)},
              "rv_datasets": datasets, "am_files": [],
              "input_relation": "same_saved_measurements",
              "readiness": {"status": "blocked", "reason": "No verified DR4 clock"},
              "time_coordinate": {"unit": "day", "native_unchanged": True}}
    manifest = {"schema": "empress-emperor-export-v1", "targets": {TARGET: record}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return handoff, manifest


def make_stellar_patch(root, parent, parent_manifest):
    """A checksum-bound stellar overlay with one explicitly provisional value."""
    summaries = importlib.import_module("empress.target_summary_export")

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return digest(path)

    rows = [{"key": key, "property": label, "unit": unit,
             "value": TARGET if key == "target" else None,
             "status": "available" if key == "target" else "unknown"}
            for key, label, unit in summaries.PROPERTIES]
    row = {"target": TARGET, "identity_status": "resolved", "cells": {}}
    summary = {"target": TARGET, "identity_status": "resolved", "rows": rows}
    row_path = "stellar/stellar-properties.json"
    summary_path = "target-summary/stellar-summary.json"
    row_sha = write(parent / row_path, row)
    summary_sha = write(parent / summary_path, summary)
    parent_manifest.update(output_schema="empress-output-products-v2", status="complete",
                           files={row_path: row_sha, summary_path: summary_sha})
    parent_manifest["targets"][TARGET].update(
        stellar_properties={"path": row_path, "sha256": row_sha},
        target_summary={"directory": "target-summary",
                        "files": {"stellar-summary.json": summary_sha}})
    write(parent / "manifest.json", parent_manifest)
    cell = next(cell for cell in rows if cell["key"] == "stellar_mass")
    cell.update(value=.85, unit="solMass", status="provisional_species_fallback",
                validation_status="unvalidated", uncertainty={"uncertainty": .04},
                citation={"source": "Saved provisional source", "bibcode": "2026Test"},
                quality_flags={"review": "unvalidated"})
    row["cells"]["stellar_mass"] = {key: deepcopy(value) for key, value in cell.items()
                                           if key not in ("key", "property")}
    patched_row = write(root / row_path, row)
    patched_summary = write(root / summary_path, summary)
    source = root / "sources" / "species.dat"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("Saved provisional source; target mass 0.85 solMass\n", encoding="utf-8")
    manifest = {
        "schema": "empress-stellar-provenance-patch-v1", "status": "complete", "patch_only": True,
        "parent": {"root": str(parent.resolve()), "manifest_path": str(parent / "manifest.json"),
                   "manifest_sha256": digest(parent / "manifest.json")},
        "canonical_source": {"path": "sources/species.dat", "sha256": digest(source)},
        "implementation": {}, "files": {row_path: patched_row, summary_path: patched_summary},
        "targets": {TARGET: {
            "stellar_row": {"path": row_path, "sha256": patched_row},
            "summary": {"path": summary_path, "sha256": patched_summary},
            "parent": {"stellar_row": {"path": row_path, "sha256": row_sha},
                       "summary": {"path": summary_path, "sha256": summary_sha}}}}}
    write(root / "manifest.json", manifest)
    return deepcopy(cell), manifest


class EmpressHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.branches = importlib.import_module("empress.branch_handoff")
            importlib.import_module("empress.automated_emperor_v2")
        except ModuleNotFoundError as exc:
            if exc.name == "empress":
                raise unittest.SkipTest("Optional EMPRESS package is unavailable") from exc
            raise

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.export = self.directory / "frozen-export"
        self.handoff, self.manifest = make_export(self.export, self.branches)
        self.before = snapshot(self.export)
        self.addCleanup(self.assert_source_unchanged)
        # A native sampler is never needed to verify a handoff or a plan.
        for name in ("run", "autorun"):
            guard = patch.object(Simulation, name,
                                 side_effect=AssertionError("Handoff started inference"))
            guard.start()
            self.addCleanup(guard.stop)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def assert_source_unchanged(self):
        self.assertEqual(snapshot(self.export), self.before)

    def prepare(self, config=None, **kwargs):
        return prepare_empress_target(self.export, TARGET, config,
                                      output_directory=self.directory / "prepared", **kwargs)

    def rewrite_manifest(self):
        (self.export / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.before = snapshot(self.export)

    def test_dryrun_verifies_the_literal_encoded_folder_without_outputs(self):
        result = prepare_empress_target(self.export, TARGET)
        self.assertIsNone(result["simulation"])
        self.assertEqual(result["audit"]["status"], "dryrun_verified")
        self.assertEqual(result["audit"]["folder"], FOLDER)
        self.assertFalse(result["audit"]["sampling_started"])
        self.assertEqual(result["audit"]["numerical_searches"], 0)
        self.assertEqual(set(path.name for path in self.directory.iterdir()), {"frozen-export"})

    def test_review_holds_remain_blocked_and_do_not_prepare_partial_models(self):
        for restriction in ({"rv_status": "blocked"},
                            {"run_policy": {"eligible": False, "blockers": ["review_hold"]}},
                            {"review_flags": {"remove_rv": True}},
                            {"review_flags": {"rule_out": True}}):
            with self.subTest(restriction=restriction):
                record = self.manifest["targets"][TARGET]
                for key in ("rv_status", "run_policy", "review_flags"):
                    record.pop(key, None)
                record.update(restriction)
                self.rewrite_manifest()
                result = self.prepare(independent_config())
                self.assertIsNone(result["simulation"])
                self.assertEqual(result["audit"]["status"], "blocked")
                self.assertFalse((self.directory / "prepared").exists())

    def test_changed_or_unregistered_scientific_inputs_are_rejected(self):
        path = self.export / self.manifest["targets"][TARGET]["rv_datasets"][0]["path"]
        original = path.read_bytes()
        path.write_bytes(original + b"2457200 0 1\n")
        self.before = snapshot(self.export)
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare_empress_target(self.export, TARGET)
        path.write_bytes(original)
        unregistered = path.parent / "unregistered.vels"
        unregistered.write_text("2457200 0 1\n", encoding="utf-8")
        self.before = snapshot(self.export)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            prepare_empress_target(self.export, TARGET)

    def test_configured_preparation_requires_an_owned_output_directory(self):
        with self.assertRaises(ValueError):
            prepare_empress_target(self.export, TARGET, independent_config())
        for destination in (self.export, self.export / "diagnostics"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                prepare_empress_target(self.export, TARGET, independent_config(),
                                       output_directory=destination)

    def test_selected_hypothesis_retains_independent_priors_phase_and_offsets(self):
        config = independent_config()
        config.update(component_count=1, branch_path="A")
        config["priors"]["Eccentricity"]["fixed"] = 0.
        before_config = deepcopy(config)
        result = self.prepare(config, pre_analysis_config={"max_frequencies": 256})
        simulation, audit = result["simulation"], result["audit"]
        self.assertEqual(config, before_config)
        self.assertEqual(simulation.starname, FOLDER)
        self.assertEqual(simulation.kplanets__, 1)
        self.assertEqual(simulation.include_data, ["RV"])
        self.assertFalse(simulation.switch_AM)
        self.assertEqual(simulation.constrain["method"], "None")
        self.assertEqual(audit["selected_branch"], "A")
        self.assertFalse(audit["evidence_priors_from_empress"])
        self.assertFalse(audit["sampling_started"])
        parameters = {p.name: p for block in simulation.blocks__ for p in block}
        for name, parameter in parameters.items():
            family = name.rsplit(" ", 1)[0]
            if family == "Eccentricity":
                self.assertEqual(parameter.fixed, 0.)
                self.assertEqual(parameter.prior, "Fixed")
                self.assertEqual(parameter.init_pos, [None, None])
            else:
                self.assertEqual(parameter.prior, config["priors"][family]["prior"])
                self.assertEqual(list(parameter.limits), config["priors"][family]["limits"])
                self.assertIsNone(parameter.fixed)
        centers = {row["name"]: row["center"] for row in audit["initialization"]["parameters"]}
        time = simulation.my_data["BJD"].to_numpy()
        flags = simulation.my_data["Flag"].to_numpy()
        prediction = np.array([centers["Offset %d" % flag] for flag in flags])
        prediction += centers["Amplitude 1"] * np.cos(
            2 * np.pi * time / centers["Period 1"] + centers["Phase 1"])
        np.testing.assert_allclose(prediction, simulation.my_data["RV"], atol=3e-11, rtol=0)
        for name in ("Period 1", "Phase 1", "Offset 1", "Offset 2"):
            self.assertAlmostEqual(np.mean(parameters[name].init_pos), centers[name])
        template = simulation.activity_fit_result()
        self.assertEqual(template["data"]["target"], FOLDER)
        self.assertEqual(template["data"]["empress"]["target"], TARGET)
        self.assertEqual(template["evidence"]["status"], "unfitted")
        self.assertTrue(all(p["value"] is None for block in template["blocks"]
                            for p in block["parameters"]))
        json.dumps(template, allow_nan=False)

    def test_stellar_sidecar_stays_metadata_and_does_not_promote_modeling_mass(self):
        existing = self.directory / "existing-stellar.json"
        metadata = {"schema_version": 1, "fields": {"stellar_mass": {
            "value": .85, "uncertainty": .04, "unit": "solMass", "explicit": False,
            "source": "provisional catalogue", "provenance": {"unvalidated": True}}}}
        existing.write_text(json.dumps(metadata), encoding="utf-8")
        before = existing.read_bytes()
        result = self.prepare(independent_config(), existing_stellar_file=existing,
                              pre_analysis_config={"max_frequencies": 128})
        simulation = result["simulation"]
        self.assertIsNone(simulation.starmass)
        self.assertIsNone(simulation.starmass_err)
        mass = simulation.stellar_info["fields"]["stellar_mass"]
        self.assertEqual(mass["value"], .85)
        self.assertEqual(mass["provenance"], {"unvalidated": True})
        self.assertFalse(mass["explicit"])
        self.assertEqual(existing.read_bytes(), before)
        self.assertNotEqual(Path(simulation.stellar_info_path), existing)

    def test_verified_stellar_patch_keeps_provisional_evidence_in_an_owned_sidecar(self):
        patch_root = self.directory / "stellar-patch"
        cell, _ = make_stellar_patch(patch_root, self.export, self.manifest)
        self.before = snapshot(self.export)
        before_patch = snapshot(patch_root)
        result = self.prepare(independent_config(), stellar_patch=patch_root,
                              pre_analysis_config={"max_frequencies": 128})
        simulation = result["simulation"]
        self.assertIsNone(simulation.starmass)
        self.assertIsNone(simulation.starmass_err)
        mass = simulation.stellar_info["fields"]["stellar_mass"]
        self.assertEqual(mass["value"], .85)
        self.assertEqual(mass["provenance"]["empress_cell"], cell)
        self.assertFalse(mass["explicit"])
        self.assertEqual(snapshot(patch_root), before_patch)
        self.assertEqual(Path(simulation.stellar_info_path).parent.resolve(),
                         (self.directory / "prepared").resolve())
        receipt = result["audit"]["stellar_sidecar"]
        self.assertEqual(receipt["sha256"], digest(receipt["path"]))
        self.assertIn("stellar_patch", simulation.activity_fit_result()["data"]["empress"])

    def test_stellar_patch_cannot_bind_another_parent_or_own_the_outputs(self):
        patch_root = self.directory / "stellar-patch"
        _, manifest = make_stellar_patch(patch_root, self.export, self.manifest)
        self.before = snapshot(self.export)
        before_patch = snapshot(patch_root)
        with self.assertRaises(ValueError):
            prepare_empress_target(self.export, TARGET, independent_config(),
                                   stellar_patch=patch_root,
                                   output_directory=patch_root / "owned")
        self.assertEqual(snapshot(patch_root), before_patch)
        manifest["parent"]["root"] = str(self.directory / "different-generation")
        (patch_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        before_patch = snapshot(patch_root)
        with self.assertRaisesRegex(ValueError, "parent root"):
            self.prepare(independent_config(), stellar_patch=patch_root)
        self.assertEqual(snapshot(patch_root), before_patch)

    def test_zero_plan_reload_keeps_offsets_priors_and_full_source_binding(self):
        config = independent_config()
        config.update(component_count=1, branch_path="A")
        original = deepcopy(config)
        result = plan_empress_search(self.export, TARGET, config,
                                    search_config={"max_planets": 2},
                                    output_directory=self.directory / "planned",
                                    pre_analysis_config={"max_frequencies": 256})
        self.assertEqual(config, original)
        simulation, bundle = result["simulation"], result["bundle"]
        self.assertEqual(simulation.kplanets__, 0)
        self.assertEqual(result["audit"]["selected_branch"], "baseline")
        self.assertEqual([s["model"]["n_keplerians"] for s in bundle["suggestions"]], [0])
        for family in ("Period", "Amplitude", "Phase", "Eccentricity", "Longitude"):
            self.assertEqual(bundle["configuration"]["new_planet_priors"][family],
                             config["priors"][family])
        suggestion = bundle["suggestions"][0]
        template = simulation.activity_fit_result()
        binding = template["data"]["empress"]
        self.assertEqual(binding["manifest_sha256"], digest(self.export / "manifest.json"))
        self.assertEqual(suggestion["data"]["empress"], binding)
        self.assertEqual(suggestion["data"]["target"], FOLDER)
        self.assertIn("Offset 1", suggestion["initial_positions"])
        restored = prepare_suggestion(suggestion, output_directory=self.directory / "reloaded")
        restored.apply_conditions()
        restored_template = restored.activity_fit_result()
        self.assertEqual(restored_template["data"]["empress"], binding)
        self.assertEqual(restored_template["observation_fingerprint"], template["observation_fingerprint"])
        restored_parameters = {p.name: p for block in restored.blocks__ for p in block}
        for name, initial in suggestion["initial_positions"].items():
            self.assertEqual(restored_parameters[name].init_pos, initial)
        self.assertEqual(list(restored_parameters["Offset 1"].limits), config["priors"]["Offset"]["limits"])
        # A new advisory proposal must retain the binding after the reload too.
        from astroemperor.cloak.activity import analyze
        residual = analyze(restored.data_wrapper["RV"]["diagnostics"],
                           config={"max_frequencies": 512}, stage="deterministic_residual")
        restored_template["residual_diagnostics"] = {"deterministic_residual": residual}
        proposals = suggest_models(restored_template, config=bundle["configuration"])
        descendants = [s for s in proposals["suggestions"] if s["model"]["n_keplerians"] == 1]
        self.assertTrue(descendants)
        child = descendants[0]
        self.assertEqual(child["data"]["empress"], binding)
        self.assertEqual(child['initial_positions']['Period 1'],
                         binding['initial_positions_by_count']['1']['Period 1'])
        self.assertEqual(child['initial_positions']['Amplitude 1'],
                         binding['initial_positions_by_count']['1']['Amplitude 1'])
        for name in ("Period", "Amplitude"):
            self.assertEqual({key: child["prior_conditions"][name + " 1"][key]
                              for key in config["priors"][name]}, config["priors"][name])
        self.assertTrue((self.directory / "planned" / "search_plan.json").is_file())

    def test_saved_suggestion_rechecks_the_pinned_export_generation(self):
        result = plan_empress_search(self.export, TARGET, independent_config(),
                                    output_directory=self.directory / "planned",
                                    pre_analysis_config={"max_frequencies": 128})
        self.manifest["targets"][TARGET]["review_flags"] = {"rule_out": True}
        self.rewrite_manifest()
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            prepare_suggestion(result["bundle"]["suggestions"][0],
                               output_directory=self.directory / "reloaded")

    def test_numbered_orbital_priors_override_family_priors_for_new_planets(self):
        config = independent_config()
        config["priors"].update({
            "Period 1": {"prior": "Uniform", "limits": [10., 20.], "prargs": None},
            "Amplitude 1": {"prior": "Normal", "limits": [1., 20.], "prargs": [5., 2.]},
            "Eccentricity 1": {"prior": "Uniform", "limits": [0., .9],
                               "prargs": None, "fixed": 0.}})
        result = plan_empress_search(self.export, TARGET, config,
                                    output_directory=self.directory / "planned",
                                    pre_analysis_config={"max_frequencies": 512})
        simulation, bundle = result["simulation"], result["bundle"]
        from astroemperor.cloak.activity import analyze
        template = simulation.activity_fit_result()
        template["residual_diagnostics"] = {"deterministic_residual": analyze(
            simulation.data_wrapper["RV"]["diagnostics"],
            config={"max_frequencies": 512}, stage="deterministic_residual")}
        proposals = suggest_models(template, config=bundle["configuration"])
        children = [item for item in proposals["suggestions"]
                    if item["model"]["n_keplerians"] == 1]
        self.assertTrue(children)
        child = children[0]
        for name in ("Period 1", "Amplitude 1", "Eccentricity 1"):
            for attribute, expected in config["priors"][name].items():
                self.assertEqual(child["prior_conditions"][name][attribute], expected)
        native = prepare_suggestion(child, output_directory=self.directory / "one-planet")
        native.apply_conditions()
        parameters = {p.name: p for block in native.blocks__ for p in block}
        self.assertEqual(list(parameters["Period 1"].limits), [10., 20.])
        self.assertEqual(parameters["Amplitude 1"].prior, "Normal")
        self.assertEqual(parameters["Amplitude 1"].prargs, [5., 2.])
        self.assertEqual(parameters["Eccentricity 1"].fixed, 0.)

    def test_search_supplies_missing_independent_orbital_family_from_defaults(self):
        config = independent_config()
        del config["priors"]["Phase"]
        result = plan_empress_search(self.export, TARGET, config,
                                    output_directory=self.directory / "planned",
                                    pre_analysis_config={"max_frequencies": 128})
        self.assertEqual(result['bundle']['configuration']['new_planet_priors']['Phase'],
                         {'prior': 'Uniform', 'limits': [0., 2 * math.pi], 'prargs': None})
        self.assertNotIn('Phase', config['priors'])

    def test_default_gdr4_mode_blocks_missing_inputs_without_rv_fallback(self):
        result = self.prepare({})
        self.assertIsNone(result['simulation'])
        self.assertEqual(result['audit']['mode'], 'GDR4_ONLY')
        self.assertEqual(result['audit']['status'], 'blocked')
        self.assertTrue(result['audit']['blockers'])
        self.assertFalse((self.directory / 'prepared').exists())

    def test_default_profile_and_instrument_order_survive_suggestion_reload(self):
        result = self.prepare({'mode': 'RV'}, pre_analysis_config={'max_frequencies': 128})
        simulation = result['simulation']
        self.assertEqual(simulation.instrument_names_RV, ['H1', 'COR98'])
        self.assertEqual(simulation.engine_config['setup'], [12, 256, 40000, 1])
        self.assertTrue(simulation.engine_config['vectorised'])
        self.assertEqual(simulation.engine_config['betas'][-1], 0.)
        self.assertEqual(simulation.run_config['burnin'], .5)
        self.assertEqual(simulation.plot_posteriors['temps'], [0])
        self.assertFalse(simulation.plot_gaussian_mixtures['plot'])
        self.assertFalse(simulation.plot_histograms['plot'])
        parameters = {p.name: p for block in simulation.blocks__ for p in block}
        for index in (1, 2):
            self.assertEqual(parameters[f'Offset {index}'].limits, [-1000., 1000.])
            self.assertEqual(parameters[f'Jitter {index}'].limits, [1e-4, 1000.])
        self.assertEqual(parameters['Amplitude 1'].limits, [.5, 1000.])
        self.assertEqual(parameters['Eccentricity 1'].init_pos, [0., .1])

    def test_unready_requested_astrometry_stays_blocked_without_rv_fallback(self):
        for mode in ("none", "catalogue"):
            with self.subTest(mode=mode):
                config = independent_config()
                config["mode"] = mode
                result = self.prepare(config)
                self.assertIsNone(result["simulation"])
                self.assertEqual(result["audit"]["mode"], mode)
                self.assertEqual(result["audit"]["status"], "blocked")
                self.assertTrue(result["audit"]["blockers"])
                self.assertFalse((self.directory / "prepared").exists())

    def test_selection_from_another_export_is_rejected_before_preparation(self):
        selections = importlib.import_module("empress.target_selection")
        selection = self.directory / "selection.json"
        selection.write_text(json.dumps({
            "schema": "empress-target-selection-v1", "status": "completed",
            "name": "ReddSample400", "criteria": selections.CRITERIA,
            "include_unknown": True,
            "source_export_manifest": {"sha256": "0" * 64}}), encoding="utf-8")
        before = selection.read_bytes()
        with self.assertRaisesRegex(ValueError, "source checksum differs"):
            self.prepare(independent_config(), selection=selection)
        self.assertEqual(selection.read_bytes(), before)
        self.assertFalse((self.directory / "prepared").exists())


if __name__ == "__main__":
    unittest.main()
