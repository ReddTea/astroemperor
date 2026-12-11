"""File pending canonical epochs between the heavier manager cycles.

The normal cycle is requested every 30 minutes, but one cycle can take longer
than 30 minutes.  This optional watchdog path uses only an idle existing cycle
lock; a busy lock means wait, never overlap.  It collects coherent snapshots,
files exact pending epoch pairs, merges their strict audit and refreshes the
full product manifests.  It does not prepare EMPRESS or operate CLOAK.

The watchdog enables this with ``incremental_epoch_filing=True``.  Call
``run(config, collect=False)`` after an independent coherent precollection to
avoid fetching the same snapshots twice.  Closed offline replay spools may be
listed in ``retained_replay_spools``; they receive the same strict filing checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from . import downloads, jobs
from .state import State, cycle_lock, utc, write_json

EPOCHS = ("epoch_astrometry", "epoch_photometry")
COMPLETE = frozenset(("filed", "queried_empty", "unavailable"))
SCHEMA = "gaia-manager-incremental-epoch-filing-v1"


def _pending(state, campaign):
    observed = {(row["target"], row["product"]): row for row in state.db.execute(
        "SELECT target,product,status,detail FROM products WHERE product IN (?,?)", EPOCHS)}
    pending = set()
    for target, binding in campaign["targets"].items():
        sid = binding.get("selected_source_id")
        if sid is None:
            continue
        sid = downloads.exact_source(sid)
        for product in EPOCHS:
            row = observed.get((target, product))
            if (row is None or row["status"] in {"pending", "unresolved"}
                    or json.loads(row["detail"]).get("source_id") != sid):
                pending.add((sid, product))
    return pending


def _completed(state, campaign, config):
    result = set()
    for row in state.db.execute("SELECT target,product,status,detail FROM products"):
        if row["status"] not in COMPLETE or row["product"] not in downloads.PRODUCTS:
            continue
        sid = json.loads(row["detail"]).get("source_id")
        if sid and campaign["targets"].get(row["target"], {}).get("selected_source_id") == sid:
            result.add((downloads.exact_source(sid), row["product"]))
    if config.get("candidate_acquisition_plan"):
        path = Path(config["state_root"]) / "candidates-243/status.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            if saved.get("schema") != "gaia-manager-provisional-acquisition-status-v1":
                raise ValueError("Unsupported candidate completion audit")
            for sid, product in saved.get("completed_source_products", []):
                if product not in downloads.PRODUCTS:
                    raise ValueError("Candidate audit contains an unknown product")
                result.add((downloads.exact_source(sid), product))
    return result


def _closed_replays(config, issues):
    paths = config.get("retained_replay_spools", [])
    if not isinstance(paths, list):
        raise ValueError("Retained replay spools must be an explicit list")
    result = []
    for name in paths:
        path = Path(name)
        try:
            status_path = path / "status.json"
            if path.is_symlink() or status_path.is_symlink():
                raise ValueError("Replay spool cannot be a symlink")
            raw = status_path.read_bytes()
            status = json.loads(raw)
            proof = json.loads((path / "integrity-audit.json").read_bytes())
            if (status.get("stage") != "offline_replay_complete"
                    or proof.get("schema") != "gaia-manager-offline-replay-integrity-audit-v1"
                    or proof.get("issues") != []
                    or proof.get("source_count") != len(status.get("done", {}))
                    or proof.get("status_pin", {}).get("sha256") != hashlib.sha256(raw).hexdigest()):
                raise ValueError("Replay spool is not bound to a completed integrity audit")
            result.append(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append({"stage": "closed_replay", "spool": str(path), "error_class": type(error).__name__})
    return result


def _locked(config, *, collect):
    started = time.monotonic()
    report = {"schema": SCHEMA, "started_utc": utc(), "status": "running",
              "collection_requested": collect, "issues": [], "spools": []}
    roster = [target for target in Path(config["targets_file"]).read_text().splitlines() if target]
    campaign = downloads.load_campaign(config["campaign_plan"])
    if set(roster) != set(campaign["targets"]):
        raise ValueError("Incremental filing cannot change the frozen source roster")
    state = State(config["state_root"], roster)
    try:
        pending = _pending(state, campaign)
        report["pending_source_products"] = len(pending)
        if collect:
            bounded = dict(config, collect_legacy_inventory=False)
            budget = float(config.get("incremental_epoch_collect_host_seconds", 90))
            if not 1 <= budget <= 600:
                raise ValueError("Incremental collection budget must be 1..600 seconds per host")
            bounded["collect_host_seconds"] = min(float(config.get("collect_host_seconds", 180)), budget)
            try:
                report["collection"] = jobs.collect_downloads(bounded)
            except Exception as error:
                # Earlier committed coherent snapshots can still be validated;
                # an unsuccessful collection is never completion evidence.
                report["issues"].append({"stage": "collection", "error_class": type(error).__name__})
        spools = [Path(path) for path in jobs.collection_spools(config)]
        spools.extend(_closed_replays(config, report["issues"]))
        spools = list(dict.fromkeys(path.resolve() for path in spools))
        # An empty filter must never turn into source_products=None (all pairs).
        if pending:
            for spool in spools:
                try:
                    result = downloads.file_worker_spool(config, spool, source_products=pending)
                    report["spools"].append({"path": str(spool), **result})
                    report["issues"].extend({"stage": "filing", "spool": str(spool), **issue}
                                            for issue in result.get("issues", []))
                except Exception as error:
                    report["issues"].append({"stage": "filing", "spool": str(spool),
                                             "error_class": type(error).__name__})
        audit = downloads.audit_filed(config, products=EPOCHS, include_candidates=False)
        if any(set(products) - set(EPOCHS) for products in audit["targets"].values()):
            raise ValueError("Incremental audit escaped the epoch product scope")
        state.inventory(audit["targets"], replace=False)
        report["audit"] = {key: audit[key] for key in ("updated_utc", "products", "issues")}
        report["summary"] = state.export(config["archive_root"], downloads.PRODUCTS)
        completed = _completed(state, campaign, config)
        report["assignment_update"] = jobs.update_download_assignments(config, completed)
        report.update(status="completed_with_issues" if report["issues"] or audit["issues"] else "completed",
                      completed_utc=utc(), elapsed_seconds=time.monotonic() - started,
                      empress_actions=0, cloak_actions=0)
        write_json(Path(config["state_root"]) / "incremental-epoch-filing.json", report)
        return report
    finally:
        state.db.close()


def run(config, *, collect=True):
    """Run only while the existing main cycle lock is idle; never wait for it."""
    guard = cycle_lock(config["state_root"])
    try:
        guard.__enter__()
    except BlockingIOError:
        return {"schema": SCHEMA, "status": "waiting_for_current_cycle", "updated_utc": utc(),
                "collection_requested": collect, "empress_actions": 0, "cloak_actions": 0}
    try:
        return _locked(config, collect=collect)
    finally:
        guard.__exit__(None, None, None)
