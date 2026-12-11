"""Replay retained AIP HTTP evidence offline, without changing live queues.

Only real retained HTTP receipts can establish a request.  Result listings,
completed phases, parent source queries and exact response checksums are
replayed before the existing source-isolating native preparer is invoked.
The output is a separate, portable worker spool for later ordinary filing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

from . import aip, aip_catalogue, aip_delivery, aip_validation

SCHEMA = "gaia-manager-offline-aip-replay-v1"
SOURCE_SQL = re.compile(
    r"SELECT source_id FROM gaiadr4\.all_source_flags WHERE source_id IN \(([0-9,]+)\)\Z")
JOB = re.compile(r"https://gaia\.aip\.de/(?:tap/async|uws/data-delivery)/[A-Za-z0-9-]+\Z")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _bytes(path):
    supplied = Path(path)
    if supplied.is_symlink() or not supplied.is_file():
        raise ValueError("Offline evidence must be a regular file")
    return supplied.read_bytes()


def _pin(path, expected=None):
    supplied = Path(path)
    raw = _bytes(supplied)
    path = supplied.resolve()
    checksum = aip.sha(raw)
    if expected is not None and checksum != expected:
        raise ValueError("Offline evidence checksum differs")
    return {"path": str(path), "sha256": checksum, "bytes": len(raw)}


class OfflineCache:
    """Index original HTTP pairs; this class has no network implementation."""

    def __init__(self, output_root):
        self.root = Path(output_root).resolve()
        self.by_url = defaultdict(list)
        self.by_checksum = defaultdict(list)
        self.items = {}
        self.origins = []
        self.issues = []

    def _add(self, receipt_path, response_path, receipt_sha=None, response_sha=None):
        receipt_pin = _pin(receipt_path, receipt_sha)
        if receipt_pin["sha256"] in self.items:
            return
        value = json.loads(_bytes(receipt_path))
        request = value.get("request", {})
        url = aip.secure_url(request.get("url"))
        if (value.get("schema") != "gaia-aip-http-receipt-v1"
                or value.get("provider") != "gaia_aip"
                or request.get("method") not in {"GET", "POST"}
                or not url.startswith((aip.TAP + "/async", aip.DELIVERY))
                or any(str(key).lower() in {"authorization", "cookie", "password", "token"}
                       for key in request.get("params", {}))):
            raise ValueError("Offline cache contains an untrusted request receipt")
        expected = value.get("sha256")
        if response_sha is not None and expected != response_sha:
            raise ValueError("Recovered response pin differs from original receipt")
        response_pin = _pin(response_path, expected)
        if value.get("bytes") != response_pin["bytes"]:
            raise ValueError("Original HTTP response length differs")
        item = {"value": value, "receipt": receipt_pin, "response": response_pin}
        self.items[receipt_pin["sha256"]] = item
        self.by_url[url].append(item)
        self.by_checksum[response_pin["sha256"]].append(item)

    def add_local(self, root):
        root = Path(root).resolve()
        for path in sorted((root / "aip/raw").glob("*/*.receipt.json")):
            try:
                value = json.loads(_bytes(path))
                if value.get("status") != "downloaded" or not value.get("path"):
                    continue
                if not str(value.get("request", {}).get("url", "")).startswith((aip.TAP + "/async", aip.DELIVERY)):
                    continue
                response = Path(value["path"])
                if not response.is_absolute():
                    response = root / response
                if not response.resolve().is_relative_to(root / "aip/raw"):
                    raise ValueError("Local cached response escapes its acquisition root")
                self._add(path, response)
            except (OSError, ValueError, KeyError) as error:
                self.issues.append({"receipt_path": str(path), "error_class": type(error).__name__})
        self.origins.append({"kind": "local_http_cache", "root": str(root)})

    def add_recovery(self, pointer_path):
        pointer = Path(pointer_path).resolve()
        current = json.loads(_bytes(pointer))
        manifest_pin = current["manifest"]
        manifest_path = Path(manifest_pin["path"]).resolve()
        _pin(manifest_path, manifest_pin["sha256"])
        manifest = json.loads(_bytes(manifest_path))
        root = pointer.parent
        if manifest.get("schema") != "gaia-manager-raw-recovery-v1":
            raise ValueError("Unsupported retained raw recovery manifest")
        files = manifest["files"]

        def recovered(reference):
            entry = files[reference["path"]]
            if entry["sha256"] != reference["sha256"] or not entry.get("retained_path"):
                raise ValueError("Raw recovery evidence is incomplete")
            path = root / entry["retained_path"]
            if not path.resolve().is_relative_to(root / "objects"):
                raise ValueError("Recovered evidence escapes its object archive")
            return path

        for record in manifest["records"]:
            if record.get("error_class") or not record.get("response") or not record.get("receipt"):
                continue
            if not str(record.get("endpoint", "")).startswith((aip.TAP + "/async", aip.DELIVERY)):
                continue
            try:
                self._add(recovered(record["receipt"]), recovered(record["response"]),
                          record["receipt"]["sha256"], record["response"]["sha256"])
            except (OSError, ValueError, KeyError) as error:
                self.issues.append({"receipt_path": record["receipt"]["path"], "error_class": type(error).__name__})
        self.origins.append({"kind": "retained_raw_recovery", "manifest": _pin(manifest_path)})

    def _retain(self, pin, suffix):
        raw = _bytes(pin["path"])
        if aip.sha(raw) != pin["sha256"]:
            raise ValueError("Original cache changed during replay")
        path = self.root / "objects" / pin["sha256"] / ("payload" + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            _pin(path, pin["sha256"])
        else:
            with path.open("xb") as stream:
                stream.write(raw)
        return str(path)

    def _view(self, item):
        result = deepcopy(item["value"])
        result.update(path=self._retain(item["response"], ".response"),
                      receipt=self._retain(item["receipt"], ".json"),
                      receipt_sha256=item["receipt"]["sha256"])
        return result

    def _get(self, url, *, method="GET", statuses=(200,)):
        return [item for item in self.by_url[url]
                if item["value"]["request"]["method"] == method
                and item["value"].get("http_status") in statuses
                and item["value"].get("status") == "downloaded"]

    def _creation(self, job_url):
        endpoint = job_url.rsplit("/", 1)[0]
        candidates = [item for item in self._get(endpoint, method="POST", statuses=(200, 201, 302, 303))
                      if item["value"].get("location") == job_url]
        identities = {aip.canonical(item["value"]["request"]["params"]) for item in candidates}
        if len(identities) != 1:
            raise ValueError("Unique retained original job creation is not proven")
        return min(candidates, key=lambda item: item["value"].get("requested_utc", ""))

    def _envelope(self, result):
        url = result["value"]["request"]["url"]
        job_url = url.split("/results/", 1)[0]
        if not JOB.fullmatch(job_url) or "/results/" not in url:
            raise ValueError("Original result URL does not identify one UWS job")
        creation = self._creation(job_url)
        phases = self._get(job_url + "/phase")
        completed = [item for item in phases if _bytes(item["response"]["path"]).strip().upper() == b"COMPLETED"]
        if not completed:
            raise ValueError("Retained completed server phase is missing")
        listings = []
        for item in self._get(job_url + "/results"):
            document = ET.fromstring(_bytes(item["response"]["path"]))
            for node in document.iter():
                if node.tag.rsplit("}", 1)[-1] == "result":
                    href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("href")
                    if href and aip.secure_url(href, base=job_url + "/results/") == url:
                        listings.append(item)
        if not listings:
            raise ValueError("Retained UWS result listing does not bind this response")
        runs = self._get(job_url + "/phase", method="POST", statuses=(200, 201, 302, 303))
        runs = [item for item in runs if item["value"]["request"].get("params", {}).get("PHASE") == "RUN"]
        # A completed GET observation is evidence of completion, never a forged
        # successful RUN acknowledgement when the POST was lost.
        run = self._view(runs[0]) if runs else dict(self._view(completed[-1]),
            offline_run_qualification="existing_completed_phase_observation; original RUN acknowledgement unavailable")
        result = self._view(result)
        result["async_job"] = {"url": job_url, "creation": self._view(creation), "run": run,
            "polls": [self._view(item) for item in phases], "result_listing": self._view(listings[0])}
        return result

    def reconstruct(self, raw_path):
        """Return the original full request scope and its replayable closure."""
        checksum = aip.sha(_bytes(raw_path))
        results = [item for item in self.by_checksum[checksum]
                   if item["value"].get("http_status") == 200
                   and item["value"]["request"].get("method") == "GET"
                   and item["value"]["request"]["url"].startswith(aip.DELIVERY + "/")
                   and "/results/" in item["value"]["request"]["url"]]
        if not results:
            raise ValueError("Original DDS result HTTP receipt is unavailable")
        errors = []
        for item in sorted(results, key=lambda value: value["value"].get("requested_utc", "")):
            try:
                result = self._envelope(item)
                params = result["async_job"]["creation"]["request"]["params"]
                if params.get("table_name") != "epoch_astrometry" or not re.fullmatch(r"[A-Za-z0-9-]+", str(params.get("job_id", ""))):
                    raise ValueError("Original DDS request does not prove epoch astrometry")
                source_job = aip.TAP + "/async/" + params["job_id"]
                source_creation = self._creation(source_job)
                query_params = source_creation["value"]["request"]["params"]
                match = SOURCE_SQL.fullmatch(query_params.get("QUERY", ""))
                if not match:
                    raise ValueError("Original source-query SQL has an unsupported scope")
                ids = [aip.exact_id(value) for value in match[1].split(",")]
                if ids != sorted(set(ids), key=int):
                    raise ValueError("Original source-query identifiers are not exact and canonical")
                aip.validate_creation_evidence(self._view(source_creation), aip.TAP + "/async",
                    {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": match[0]})
                source_results = [value for url, values in self.by_url.items() if url.startswith(source_job + "/results/")
                                  for value in values if value["value"].get("http_status") == 200
                                  and value["value"]["request"].get("method") == "GET"]
                if not source_results:
                    raise ValueError("Original delivery source-query result is unavailable")
                source = self._envelope(source_results[0])
                rows, metadata = aip_catalogue.read_catalogue_votable(_bytes(source["path"]))
                if (len(rows) != len(ids) or {aip.exact_id(str(row["source_id"])) for row in rows} != set(ids)
                        or [column["name"] for column in metadata["columns"]] != ["source_id"]):
                    raise ValueError("Original source-query rows do not prove the exact DDS request scope")
                metadata.update(provider="gaia_aip", source_service=aip.TAP, source_snapshot=source["path"],
                    source_sha256=source["sha256"], query=match[0], query_sha256=aip.sha(match[0].encode()),
                    retrieval_receipt=source, async_job=source["async_job"], label="delivery-source-ids")
                result.update(provider="gaia_aip", release="Gaia DR4", product="EPOCH_ASTROMETRY",
                    requested_source_ids=ids, source_query=metadata, retained_original=True,
                    native_validation="not_yet_verified", offline_reconstruction="retained_original_http_receipts_only")
                return _bytes(result["path"]), result, ids
            except (OSError, ValueError, KeyError, ET.ParseError) as error:
                errors.append(type(error).__name__ + ": " + str(error))
        raise ValueError("Retained DDS closure cannot be reconstructed: " + "; ".join(errors[:3]))


def _portable(value, root):
    if isinstance(value, list):
        return [_portable(item, root) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _portable(item, root) for key, item in value.items()}
    if isinstance(value.get("path"), str) and value.get("sha256"):
        result["path"] = str(Path(value["path"]).resolve().relative_to(root))
    if isinstance(value.get("receipt"), str) and value.get("receipt_sha256"):
        result["receipt"] = str(Path(value["receipt"]).resolve().relative_to(root))
    return result


def replay(config, audit_path, output_root, *, max_seconds=600, max_deliveries=100):
    """Prepare selected current-bound pending targets; never file or query."""
    import fcntl
    if not 1 <= max_seconds <= 7200 or not 1 <= max_deliveries <= 1000:
        raise ValueError("Offline replay must have bounded duration and delivery count")
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _replay(config, audit_path, root, max_seconds=max_seconds, max_deliveries=max_deliveries)


def _replay(config, audit_path, output_root, *, max_seconds, max_deliveries):
    from .acquisition import bindings
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    audit_pin = _pin(audit_path)
    audit = json.loads(_bytes(audit_path))
    current = bindings(config)
    wanted = {row["source_id"] for row in audit["targets"]
              if row.get("category") == "raw_received_not_yet_validated"
              and not row.get("raw", {}).get("malformed_boolean") and row["source_id"] in current}
    selected = {}
    for row in audit["targets"]:
        if row["source_id"] in wanted:
            for path in row.get("raw", {}).get("paths", []):
                if Path(path).is_file():
                    selected.setdefault(aip.sha(_bytes(path)), path)
    cache = OfflineCache(root)
    cache.add_local(Path(config["state_root"]) / "downloads/local")
    for host in ("sirius", "predator"):
        pointer = Path(config["state_root"]) / "remote-raw-recovery" / host / "current.json"
        if pointer.exists():
            cache.add_recovery(pointer)
    # Export only an already retained, validated official contract. No call to
    # ensure_contract (which can fetch documents) is permitted in this module.
    contract = aip_validation.export_contract(
        aip_validation.pin(Path(config["state_root"]) / "downloads/local/aip-contract/contract.json"),
        root / "aip-contract")
    state = {"schema": "gaia-manager-download-worker-v1", "provider": "gaia_aip", "host": "offline_replay",
             "done": {}, "attempts": {}, "retry_at": {}, "stage": "offline_native_replay", "updated_utc": _utc()}
    existing = root / "status.json"
    if existing.exists():
        previous = json.loads(_bytes(existing))
        state["done"] = previous.get("done", {})
    results = []
    for checksum, path in selected.items():
        if len(results) >= max_deliveries or time.monotonic() - started >= max_seconds:
            break
        report = {"raw_sha256": checksum, "observed_original_path": path}
        try:
            raw, receipt, ids = cache.reconstruct(path)
            errors = {}
            artifacts = aip_delivery.prepare_delivery(root / "products", raw, receipt, ids,
                "EPOCH_ASTROMETRY", contract, source_errors=errors)
            admitted = []
            for sid, artifact in artifacts.items():
                if sid not in wanted:
                    continue
                state["done"][sid + ":epoch_astrometry"] = {
                    "artifact": _portable(artifact, root), "completed_utc": _utc(), "offline_replayed": True}
                admitted.append(sid)
            report.update(status="replayed", original_requested_ids=ids, admitted_sources=admitted,
                          source_errors=errors, valid_sources_in_original_batch=len(artifacts))
        except Exception as error:
            report.update(status="blocked_missing_or_invalid_evidence", error_class=type(error).__name__,
                          reason=str(error)[:600])
        results.append(report)
        state["updated_utc"] = _utc()
        aip.atomic(root / "status.json", state)
        aip.atomic(root / "replay-progress.json", {"schema": SCHEMA, "audit": audit_pin, "deliveries": results})
    state.update(stage="offline_replay_complete", updated_utc=_utc())
    aip.atomic(root / "status.json", state)
    report = {"schema": SCHEMA, "created_utc": _utc(), "audit": audit_pin, "cache_origins": cache.origins,
        "wanted_sources": sorted(wanted, key=int), "requested_deliveries": len(selected), "deliveries": results,
        "cache_index_issues": cache.issues,
        "validated_selected_sources": sorted((key.split(":")[0] for key in state["done"]), key=int),
        "spool": str(root), "http_requests_performed": 0, "scientific_filing_performed": False,
        "live_queue_modified": False, "database_modified": False, "measurements_or_masks_normalized": False}
    aip.atomic(root / "replay-receipt.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-seconds", type=int, default=600)
    args = parser.parse_args(argv)
    config = json.loads(_bytes(args.config))
    import sys
    for key in ("empress_source", "astroemperor_source"):
        if config.get(key):
            sys.path.insert(0, config[key])
    result = replay(config, args.audit, args.output_root, max_seconds=args.max_seconds)
    print(json.dumps({"spool": result["spool"], "validated_sources": len(result["validated_selected_sources"]),
                      "processed_deliveries": len(result["deliveries"]), "http_requests_performed": 0}))


if __name__ == "__main__":
    main()
