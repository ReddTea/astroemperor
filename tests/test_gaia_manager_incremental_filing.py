"""Incremental epoch filing preserves the whole inventory and cycle ownership."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from tools.gaia_manager import incremental_filing as fast
from tools.gaia_manager.state import State, cycle_lock


@pytest.fixture
def setup(tmp_path, monkeypatch):
    names = ["A", "B", "C", "D"]
    targets = tmp_path / "targets.txt";targets.write_text("\n".join(names) + "\n")
    config = {"state_root": str(tmp_path / "state"), "archive_root": str(tmp_path / "archive"),
              "targets_file": str(targets), "campaign_plan": str(tmp_path / "campaign.json"),
              "collect_legacy_inventory": True, "collect_host_seconds": 180}
    campaign = {"target_order": names, "targets": {
        "A": {"selected_source_id": "123"}, "B": {"selected_source_id": "456"},
        "C": {"selected_source_id": None}, "D": {"selected_source_id": "789"}}}
    state = State(config["state_root"], names)
    state.inventory({"A": {"epoch_astrometry": {"status": "pending", "source_id": "123"},
                            "ap_xp": {"status": "filed", "source_id": "123", "path": "preserved", "sha256": "same"}},
                     "B": {"epoch_astrometry": {"status": "filed", "source_id": "456"},
                            "epoch_photometry": {"status": "unavailable", "source_id": "456"},
                            "ap_rvs": {"status": "filed", "source_id": "456"}},
                     "C": {"epoch_astrometry": {"status": "unresolved", "source_id": None}},
                     "D": {"epoch_astrometry": {"status": "filed", "source_id": "900"}}})
    state.db.close()
    audit = {"updated_utc": "2026-12-05T00:00:00Z", "products": {}, "issues": [], "targets": {}}
    for name, binding in campaign["targets"].items():
        sid = binding["selected_source_id"]
        audit["targets"][name] = {p: {"status": "unresolved" if sid is None else "pending", "source_id": sid}
                                   for p in fast.EPOCHS}
    audit["targets"]["A"]["epoch_astrometry"]["status"] = "filed"
    audit["targets"]["B"]["epoch_astrometry"]["status"] = "filed"
    audit["targets"]["B"]["epoch_photometry"]["status"] = "unavailable"
    spools = [tmp_path / "coherent-local", tmp_path / "coherent-remote"]
    for path in spools:path.mkdir()
    calls = {"collect": [], "file": [], "audit": [], "assignments": []}
    monkeypatch.setattr(fast.downloads, "load_campaign", lambda _path: campaign)
    monkeypatch.setattr(fast.jobs, "collect_downloads", lambda c: calls["collect"].append(deepcopy(c)) or {"status": "collected"})
    monkeypatch.setattr(fast.jobs, "collection_spools", lambda _c: spools)
    def file(_config, spool, *, source_products=None):
        calls["file"].append((Path(spool), source_products))
        return {"filed": 1, "issues": []}
    monkeypatch.setattr(fast.downloads, "file_worker_spool", file)
    def audited(_config, *, products=None, include_candidates=True):
        calls["audit"].append((products, include_candidates))
        return deepcopy(audit)
    monkeypatch.setattr(fast.downloads, "audit_filed", audited)
    monkeypatch.setattr(fast.jobs, "update_download_assignments",
                        lambda _c, pairs: calls["assignments"].append(set(pairs)) or {"status": "updated"})
    return config, campaign, audit, spools, calls


def rows(config):
    with sqlite3.connect(Path(config["state_root"]) / "manager.sqlite3") as db:
        return {(target, product): (status, json.loads(detail)) for target, product, status, detail in
                db.execute("SELECT target,product,status,detail FROM products")}


def test_busy_main_cycle_does_not_collect_file_or_touch_database(setup, monkeypatch):
    config, _, _, _, calls = setup
    before = rows(config)
    monkeypatch.setattr(fast, "State", lambda *_a, **_k: pytest.fail("State opened while main lock was busy"))
    with cycle_lock(config["state_root"]):
        result = fast.run(config)
    assert result["status"] == "waiting_for_current_cycle"
    assert calls == {"collect": [], "file": [], "audit": [], "assignments": []}
    assert rows(config) == before
    assert not (Path(config["state_root"]) / "incremental-epoch-filing.json").exists()


def test_only_pending_current_selected_epoch_pairs_are_filed_and_partial_merge_preserves_others(setup):
    config, _, _, spools, calls = setup
    before = rows(config)
    result = fast.run(config)
    expected = {("123", p) for p in fast.EPOCHS} | {("789", p) for p in fast.EPOCHS}
    assert calls["file"] == [(path, expected) for path in spools]
    assert calls["audit"] == [(fast.EPOCHS, False)]
    assert config["collect_legacy_inventory"] is True
    assert calls["collect"][0]["collect_legacy_inventory"] is False
    assert calls["collect"][0]["collect_host_seconds"] == 90
    after = rows(config)
    assert after[("A", "ap_xp")] == before[("A", "ap_xp")]
    assert after[("B", "ap_rvs")] == before[("B", "ap_rvs")]
    assert after[("A", "epoch_astrometry")][0] == "filed"
    assert ("123", "epoch_astrometry") in calls["assignments"][0]
    assert ("900", "epoch_astrometry") not in calls["assignments"][0]
    assert ("123", "ap_xp") in calls["assignments"][0]
    assert set(result["summary"]["products"]) == set(fast.downloads.PRODUCTS)
    assert result["empress_actions"] == result["cloak_actions"] == 0
    with sqlite3.connect(Path(config["state_root"]) / "manager.sqlite3") as db:
        assert {r[0] for r in db.execute("SELECT status FROM targets")} == {"waiting_for_epochs"}
        assert db.execute("SELECT COUNT(*) FROM cloak").fetchone()[0] == 0


def test_precollected_mode_does_not_fetch_again(setup):
    config, _, _, _, calls = setup
    fast.run(config, collect=False)
    assert calls["collect"] == []
    assert calls["file"]


def test_collection_failure_keeps_prior_coherent_snapshots_available(setup, monkeypatch):
    config, _, _, _, calls = setup
    def fail(_config):
        raise TimeoutError("bounded remote collection")
    monkeypatch.setattr(fast.jobs, "collect_downloads", fail)
    result = fast.run(config)
    assert calls["file"]
    assert result["status"] == "completed_with_issues"
    assert {"stage": "collection", "error_class": "TimeoutError"} in result["issues"]


def test_empty_pending_filter_never_means_file_every_source(setup):
    config, campaign, audit, _, calls = setup
    state = State(config["state_root"], campaign["target_order"])
    complete = {target: {p: {"status": "filed", "source_id": row["selected_source_id"]}
                         for p in fast.EPOCHS} for target, row in campaign["targets"].items()
                if row["selected_source_id"] is not None}
    state.inventory(complete, replace=False);state.db.close()
    audit["targets"].update(complete)
    result = fast.run(config, collect=False)
    assert result["pending_source_products"] == 0
    assert calls["file"] == []


def test_invalid_native_audit_cannot_be_credited_from_filer_counts(setup):
    config, _, audit, _, calls = setup
    audit["targets"]["A"]["epoch_astrometry"]["status"] = "pending"
    audit["issues"] = [{"target": "A", "product": "epoch_astrometry", "error_class": "E05"}]
    result = fast.run(config, collect=False)
    assert sum(row["filed"] for row in result["spools"]) > 0
    assert rows(config)[("A", "epoch_astrometry")][0] == "pending"
    assert ("123", "epoch_astrometry") not in calls["assignments"][0]
    assert result["status"] == "completed_with_issues"


def test_candidate_audited_completion_is_preserved_for_queue_revocation(setup):
    config, _, _, _, calls = setup
    config["candidate_acquisition_plan"] = "existing-candidate-plan"
    path = Path(config["state_root"]) / "candidates-243/status.json";path.parent.mkdir()
    path.write_text(json.dumps({"schema": "gaia-manager-provisional-acquisition-status-v1",
                               "completed_source_products": [["999", "epoch_astrometry"], ["999", "ap_xp"]]}))
    fast.run(config, collect=False)
    assert {("999", "epoch_astrometry"), ("999", "ap_xp")} <= calls["assignments"][0]


def test_only_closed_hash_bound_offline_replay_spools_enter_filing(setup, tmp_path):
    config, _, _, _, calls = setup
    closed = tmp_path / "replay";closed.mkdir()
    raw = json.dumps({"stage": "offline_replay_complete", "done": {"123:epoch_astrometry": {}}}).encode()
    (closed / "status.json").write_bytes(raw)
    (closed / "integrity-audit.json").write_text(json.dumps({
        "schema": "gaia-manager-offline-replay-integrity-audit-v1", "source_count": 1, "issues": [],
        "status_pin": {"sha256": hashlib.sha256(raw).hexdigest()}}))
    config["retained_replay_spools"] = [str(closed)]
    fast.run(config, collect=False)
    assert closed in [p for p, _filter in calls["file"]]
    calls["file"].clear()
    (closed / "status.json").write_bytes(raw + b" ")
    result = fast.run(config, collect=False)
    assert closed not in [p for p, _filter in calls["file"]]
    assert any(issue["stage"] == "closed_replay" for issue in result["issues"])
