"""Offline salvage needs original request proof, never a replacement request."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from tools.gaia_manager import aip, aip_replay as replay, aip_validation as validation
from tools.gaia_manager import downloads
from test_gaia_manager_aip_validation import native, contract  # reusable native science fixture


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests
    monkeypatch.setattr(requests.sessions.Session, "request",
                        lambda *_a, **_k: pytest.fail("Offline replay attempted HTTP"))


@pytest.fixture
def cache(tmp_path, native):
    root = tmp_path / "cache"
    counter = 0
    files = []

    def http(method, url, raw=b"", *, params=None, status=200, location=None):
        nonlocal counter
        counter += 1
        folder = root / "aip/raw" / (str(counter).zfill(64))
        folder.mkdir(parents=True)
        response = folder / "20261205T000000000000Z.response"
        receipt_path = folder / "20261205T000000000000Z.receipt.json"
        response.write_bytes(raw)
        receipt = {"schema": "gaia-aip-http-receipt-v1", "provider": "gaia_aip",
                   "request": {"method": method, "url": url, "params": params or {}},
                   "requested_utc": "2026-12-05T00:00:" + str(counter).zfill(2) + "+00:00",
                   "http_status": status, "status": "downloaded", "location": location,
                   "path": str(response), "sha256": aip.sha(raw), "bytes": len(raw)}
        aip.atomic(receipt_path, receipt)
        files.append((response, receipt_path))
        return response, receipt_path

    def job(endpoint, job_id, params, raw):
        url = endpoint + "/" + job_id
        creation = http("POST", endpoint, params=params, status=303, location=url)
        http("POST", url + "/phase", params={"PHASE": "RUN"}, status=303, location=url)
        phase = http("GET", url + "/phase", b"COMPLETED")
        listing = http("GET", url + "/results", (
            '<results xmlns:xlink="http://www.w3.org/1999/xlink"><result id="result" xlink:href="'
            + url + '/results/result"/></results>').encode())
        result = http("GET", url + "/results/result", raw)
        return {"url": url, "creation": creation, "phase": phase, "listing": listing, "result": result}

    source_raw = (b'<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE><FIELD name="source_id" datatype="long"/>'
                  b'<DATA><TABLEDATA><TR><TD>123</TD></TR><TR><TD>456</TD></TR></TABLEDATA></DATA>'
                  b'</TABLE></RESOURCE></VOTABLE>')
    sql = "SELECT source_id FROM gaiadr4.all_source_flags WHERE source_id IN (123,456)"
    source = job(aip.TAP + "/async", "source-job",
                 {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": sql}, source_raw)
    delivery = job(aip.DELIVERY, "delivery-job",
                   {"job_id": "source-job", "table_name": "epoch_astrometry"}, native[1])
    return {"root": root, "source": source, "delivery": delivery, "files": files, "http": http}


def test_exact_scope_and_original_receipts_reconstruct_without_http(tmp_path, cache):
    index = replay.OfflineCache(tmp_path / "output")
    index.add_local(cache["root"])
    raw, receipt, ids = index.reconstruct(cache["delivery"]["result"][0])
    assert ids == ["123", "456"]
    assert aip.sha(raw) == receipt["sha256"]
    assert receipt["source_query"]["query"].endswith("(123,456)")
    assert receipt["async_job"]["creation"]["request"]["params"] == {
        "job_id": "source-job", "table_name": "epoch_astrometry"}
    for item in validation._receipt_pins(receipt):
        assert Path(item["path"]).is_relative_to(tmp_path / "output")
        validation.checked(item)
    original = json.loads(cache["delivery"]["creation"][1].read_bytes())
    copied = json.loads(Path(receipt["async_job"]["creation"]["receipt"]).read_bytes())
    assert copied == original


@pytest.mark.parametrize("missing", ["creation", "phase", "listing"])
def test_missing_original_protocol_evidence_never_becomes_a_request(tmp_path, cache, missing):
    cache["delivery"][missing][1].unlink()
    index = replay.OfflineCache(tmp_path / "output")
    index.add_local(cache["root"])
    with pytest.raises(ValueError, match="cannot be reconstructed"):
        index.reconstruct(cache["delivery"]["result"][0])


def test_changed_raw_is_not_admitted_from_its_original_receipt(tmp_path, cache):
    raw_path = cache["delivery"]["result"][0]
    raw_path.write_bytes(raw_path.read_bytes() + b"tampered")
    index = replay.OfflineCache(tmp_path / "output")
    index.add_local(cache["root"])
    assert index.issues
    with pytest.raises(ValueError, match="receipt is unavailable"):
        index.reconstruct(raw_path)


def test_parent_query_actual_rows_must_cover_original_ids(tmp_path, cache):
    path = cache["source"]["result"][0]
    raw = path.read_bytes().replace(b"456", b"789")
    path.write_bytes(raw)
    receipt_path = cache["source"]["result"][1]
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(sha256=aip.sha(raw), bytes=len(raw))
    aip.atomic(receipt_path, receipt)
    index = replay.OfflineCache(tmp_path / "output")
    index.add_local(cache["root"])
    with pytest.raises(ValueError, match="exact DDS request scope"):
        index.reconstruct(cache["delivery"]["result"][0])


def test_successful_source_survives_malformed_neighbour_with_full_self_contained_proof(tmp_path, cache, contract):
    original = cache["delivery"]["result"][0]
    document = ET.fromstring(original.read_bytes())
    names = [field.get("name") for field in document.findall(".//{*}FIELD")]
    bad = document.findall(".//{*}TABLEDATA/{*}TR")[0]
    bad[names.index("used_by_agis_al")].text = "None True True True True True True True True True"
    raw = ET.tostring(document)
    original.write_bytes(raw)
    path = cache["delivery"]["result"][1]
    receipt = json.loads(path.read_bytes());receipt.update(sha256=aip.sha(raw), bytes=len(raw))
    aip.atomic(path, receipt)
    output = tmp_path / "replay"
    index = replay.OfflineCache(output);index.add_local(cache["root"])
    raw, receipt, ids = index.reconstruct(original)
    exported = validation.export_contract(contract, output / "aip-contract")
    errors = {}
    artifacts = replay.aip_delivery.prepare_delivery(output / "products", raw, receipt, ids,
        "EPOCH_ASTROMETRY", exported, source_errors=errors)
    assert set(artifacts) == {"456"}
    assert errors["123"]["error_class"] in {"E04", "E05"}
    assert artifacts["456"]["exact_request_source_ids"] == ["123", "456"]
    # Removing the original cache must not remove any evidence needed to load
    # the replayed good source; the malformed original is retained unchanged.
    shutil.rmtree(cache["root"])
    proof = validation.validate_artifact({"state_root": str(output)}, artifacts["456"], "456", "EPOCH_ASTROMETRY")
    assert proof["decoder"]["accepted_ccds"] == 10
    assert Path(receipt["path"]).read_bytes() == raw
    assert b"None True" in raw


def test_hash_pinned_remote_recovery_resolves_original_remote_paths(tmp_path, cache):
    recovery = tmp_path / "recovery";recovery.mkdir()
    records, files = [], {}
    for response, receipt_path in cache["files"]:
        one = {}
        for kind, path in (("response", response), ("receipt", receipt_path)):
            raw = path.read_bytes();checksum = aip.sha(raw)
            relative = str(path.relative_to(cache["root"]))
            dest = recovery / "objects" / checksum / "payload";dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            pin = {"path": relative, "sha256": checksum, "bytes": len(raw)}
            files[relative] = dict(pin, retained_path=str(dest.relative_to(recovery)))
            one[kind] = pin
        one["endpoint"] = json.loads(receipt_path.read_bytes())["request"]["url"]
        records.append(one)
    manifest = recovery / "manifest.json"
    aip.atomic(manifest, {"schema": "gaia-manager-raw-recovery-v1", "files": files, "records": records})
    pointer = recovery / "current.json";aip.atomic(pointer, {"manifest": validation.pin(manifest)})
    raw_pin = validation.pin(cache["delivery"]["result"][0])
    retained = recovery / files[str(cache["delivery"]["result"][0].relative_to(cache["root"]))]["retained_path"]
    shutil.rmtree(cache["root"])
    index = replay.OfflineCache(tmp_path / "output");index.add_recovery(pointer)
    raw, receipt, ids = index.reconstruct(retained)
    assert aip.sha(raw) == raw_pin["sha256"]
    assert ids == ["123", "456"]


def test_symlinked_response_is_not_usable_evidence(tmp_path, cache):
    path = cache["delivery"]["result"][0]
    target = tmp_path / "actual";target.write_bytes(path.read_bytes())
    path.unlink();path.symlink_to(target)
    index = replay.OfflineCache(tmp_path / "output");index.add_local(cache["root"])
    assert index.issues
    with pytest.raises(ValueError):
        index.reconstruct(path)


def test_worker_spool_contains_only_selected_sources_and_loads_after_cache_removal(tmp_path, cache, contract, monkeypatch):
    from tools.gaia_manager import acquisition
    state = tmp_path / "state"
    validation.export_contract(contract, state / "downloads/local/aip-contract")
    original_add = replay.OfflineCache.add_local
    monkeypatch.setattr(replay.OfflineCache, "add_local", lambda self, _root: original_add(self, cache["root"]))
    monkeypatch.setattr(acquisition, "bindings", lambda _config: {"456": [{"target": "T", "provisional": False}]})
    audit = tmp_path / "audit.json"
    aip.atomic(audit, {"targets": [{"source_id": "456", "category": "raw_received_not_yet_validated",
                                  "raw": {"paths": [str(cache["delivery"]["result"][0])], "malformed_boolean": False}}]})
    output = tmp_path / "output"
    report = replay.replay({"state_root": str(state)}, audit, output)
    saved = json.loads((output / "status.json").read_bytes())
    assert set(saved["done"]) == {"456:epoch_astrometry"}
    assert report["http_requests_performed"] == 0
    assert report["scientific_filing_performed"] is False
    shutil.rmtree(cache["root"])
    shutil.rmtree(state)
    artifact = downloads._localize(saved["done"]["456:epoch_astrometry"]["artifact"], output)
    for pin in downloads._artifact_pins(artifact):
        assert Path(pin["path"]).is_relative_to(output)
        validation.checked(pin)
    proof = validation.validate_artifact({"state_root": str(output)}, artifact, "456", "EPOCH_ASTROMETRY")
    assert proof["decoder"]["status"] == "passed"
    assert artifact["exact_request_source_ids"] == ["123", "456"]
