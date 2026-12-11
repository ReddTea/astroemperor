"""Bounded, resumable acquisition of an explicitly authorized catalogue need-list.

This module produces evidence only. It never updates a catalogue, association,
scientific availability ledger, EMPRESS, or a pipeline database.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET

from . import aip, aip_catalogue, downloads

SCHEMA = "gaia-targeted-catalogue-result-v1"
AIP_PROVIDER = "gaia_aip"
ESA_PROVIDER = "esa_public_tap_sync"
ESA_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
WHITELIST = {
    ("gaiadr3.gaia_source", "source_id"): "Gaia_DR3",
    ("gaiadr3.astrophysical_parameters", "source_id"): "Gaia_DR3",
    ("gaiadr4.gaia_source", "source_id"): "Gaia_DR4",
    ("gaiadr4.dr3_neighbourhood", "dr3_source_id"): "Gaia_DR3",
    ("gaiadr4.dr3_neighbourhood", "source_id"): "Gaia_DR4",
    ("gaiadr3.hipparcos2_best_neighbour", "original_ext_source_id"): "Hipparcos_2",
    ("gaiadr3.hipparcos2_neighbourhood", "original_ext_source_id"): "Hipparcos_2",
    ("gaiadr3.hipparcos2_best_neighbour", "source_id"): "Gaia_DR3",
    ("gaiadr3.hipparcos2_neighbourhood", "source_id"): "Gaia_DR3",
}
SQL = re.compile(r"SELECT\s+\*\s+FROM\s+([a-z0-9_.]+)\s+WHERE\s+([a-z_][a-z0-9_]*)\s+IN\s*\(([0-9,\s]+)\)\s*\Z", re.I)
_PIN_CACHE = {}


def _pin(path, expected=None):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("evidence_not_regular")
    stat = p.stat()
    key = (str(p.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, expected)
    if key in _PIN_CACHE:
        return dict(_PIN_CACHE[key])
    raw = p.read_bytes()
    checksum = aip.sha(raw)
    if expected is not None and checksum != expected:
        raise ValueError("evidence_checksum_changed")
    result = {"path": str(p.resolve()), "sha256": checksum, "bytes": len(raw)}
    if len(_PIN_CACHE) > 8192:
        _PIN_CACHE.clear()
    _PIN_CACHE[key] = result
    return dict(result)


def _read(pin):
    path = Path(pin["path"])
    if path.is_symlink() or not path.is_file():
        raise ValueError("evidence_not_regular")
    raw = path.read_bytes()
    if aip.sha(raw) != pin["sha256"]:
        raise ValueError("evidence_checksum_changed")
    return raw


def _scope_map(value):
    """Explicit reservations, not evidence of scientific or acquisition success."""
    result = set()
    for key, values in (value or {}).items():
        table, column = key.split("|", 1) if isinstance(key, str) else key
        if (table, column) not in WHITELIST:
            raise ValueError("reservation_scope_not_authorized")
        result.update((table, column, aip.exact_id(sid)) for sid in values)
    return result


def _current(plan):
    _pin(plan["request_input"]["path"], plan["request_input"]["sha256"])
    for pin in plan.get("current_pins", []):
        _pin(pin["path"], pin["sha256"])
    for directory, names in plan.get("manual_event_directories", {}).items():
        if sorted(path.name for path in Path(directory).glob("*.json")) != names:
            raise ValueError("current_manual_event_directory_changed")
    for directory, names in plan.get("manual_event_roots", {}).items():
        root = Path(directory)
        if sorted(str(path.relative_to(root)) for path in root.glob("*/events/*.json")) != names:
            raise ValueError("current_manual_event_root_changed")
    for item in plan["current_views"]:
        pin = _pin(item["path"], item["sha256"])
        view = json.loads(_read(pin))
        if view.get("revision") != item["revision"]:
            raise ValueError("current_stage3_revision_changed")
        expected = view.get("files", {}).get("ID-verification/evidence.json")
        if expected != item["evidence"]["sha256"]:
            raise ValueError("current_evidence_binding_changed")
        _pin(item["evidence"]["path"], expected)


def plan(input_csv, authorized_sha, *, cache_index=None, blocked=None, filter_tables=None):
    """Freeze pure IN subsets; cached-ID hints reserve work but confer no credit.

    Reservation maps use ``table|column`` keys and exact string identifiers.
    Existing complete query identities are independently reused by AIPArchive.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorized_sha)):
        raise ValueError("explicit_authorized_sha_required")
    input_pin = _pin(input_csv, authorized_sha)
    rows = list(csv.DictReader(_read(input_pin).decode("utf-8").splitlines()))
    if not rows:
        raise ValueError("empty_need_list")
    cached = _scope_map(cache_index)
    owned = _scope_map(blocked)
    jobs, records, views = {}, [], {}
    tables = set(filter_tables) if filter_tables else None
    if tables and not tables <= {key[0] for key in WHITELIST}:
        raise ValueError("table_filter_not_authorized")
    for ordinal, row in enumerate(rows, 1):
        scope = row.get("table"), row.get("column")
        if (scope not in WHITELIST or row.get("namespace") != WHITELIST[scope]
                or row.get("legacy_source_pin_state") != "CURRENT"):
            raise ValueError("need_list_scope_or_CURRENT_gate_failed")
        if row.get("product") != scope[0].split(".", 1)[1]:
            raise ValueError("need_list_product_changed")
        sql = row.get("query", "")
        match = SQL.fullmatch(sql)
        ids = json.loads(row["requested_ids"])
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 25
                or len(set(ids)) != len(ids) or any(aip.exact_id(sid) != sid for sid in ids)
                or match is None or match.group(1).lower() != scope[0]
                or match.group(2).lower() != scope[1]
                or [token.strip() for token in match.group(3).split(",")] != ids
                or aip.sha(sql.encode()) != row.get("query_sha256")):
            raise ValueError("parent_query_or_exact_ID_scope_changed")
        refs = json.loads(row["target_refs"])
        if set(refs) != set(ids) or any(not isinstance(refs[sid], list) or not refs[sid] for sid in ids):
            raise ValueError("target_refs_scope_changed")
        evidence = _pin(row["evidence_path"], row["evidence_sha256"])
        view_path = Path(row["evidence_path"]).parent / "view.json"
        view = {"path": str(view_path), "sha256": row["current_pointer_sha256"],
                "revision": row["stage3_revision"], "evidence": evidence}
        views[(view["path"], view["sha256"])] = view
        active = [sid for sid in ids if (scope[0], scope[1], sid) not in owned | cached
                  and (tables is None or scope[0] in tables)]
        actual_sql = sql if active == ids else (
            "SELECT * FROM " + scope[0] + " WHERE " + scope[1] + " IN (" + ",".join(active) + ")")
        key = aip.sha(aip.canonical({"endpoint": aip.TAP + "/async", "params": _params(actual_sql)})) if active else None
        parent = dict(row, need_list_data_row=ordinal)
        if active:
            job = jobs.setdefault(key, {"key": key, "table": scope[0], "column": scope[1],
                "namespace": row["namespace"], "ids": active, "query": actual_sql,
                "query_sha256": aip.sha(actual_sql.encode()), "parents": []})
            job["parents"].append(parent)
        for sid in ids:
            reservation = "main_owned_not_requested" if (*scope, sid) in owned else (
                "cache_reserved_requires_verified_proof" if (*scope, sid) in cached else (
                "filtered_not_requested" if tables is not None and scope[0] not in tables else "planned"))
            records.append({"table": scope[0], "column": scope[1], "namespace": row["namespace"],
                "source_id": sid, "target_refs": refs[sid], "parent_query_sha256": row["query_sha256"],
                "need_list_data_row": ordinal, "reservation": reservation,
                "job_key": key if sid in active else None})
    result = {"request_input": input_pin, "authorized_sha256": authorized_sha,
              "current_views": list(views.values()), "jobs": list(jobs.values()), "records": records,
              "scientific_adoption": False}
    _current(result)
    return result


def _params(query):
    return {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": query}


ID_EVIDENCE_SCOPES = {
    ("gaiadr4.dr3_neighbourhood", "dr3_source_id"): "Gaia_DR3",
    ("gaiadr4.dr3_neighbourhood", "source_id"): "Gaia_DR4",
    ("gaiadr4.gaia_source", "source_id"): "Gaia_DR4",
    ("gaiadr3.hipparcos2_best_neighbour", "source_id"): "Gaia_DR3",
    ("gaiadr3.hipparcos2_neighbourhood", "source_id"): "Gaia_DR3",
}
ESA_ID_EVIDENCE_SCOPES = {
    ("gaiadr3.hipparcos2_best_neighbour", "source_id"): "Gaia_DR3",
    ("gaiadr3.hipparcos2_neighbourhood", "source_id"): "Gaia_DR3",
    ("gaiadr4.dr3_neighbourhood", "dr3_source_id"): "Gaia_DR3",
    ("gaiadr4.dr3_neighbourhood", "source_id"): "Gaia_DR4",
}
HIP_ID_EVIDENCE_SCOPES = {
    ("gaiadr3.hipparcos2_best_neighbour", "original_ext_source_id"): "Hipparcos_2",
    ("gaiadr3.hipparcos2_neighbourhood", "original_ext_source_id"): "Hipparcos_2",
}
DR3_HIP_SOURCE_SCOPES = {
    ("gaiadr3.hipparcos2_best_neighbour", "source_id"): "Gaia_DR3",
    ("gaiadr3.hipparcos2_neighbourhood", "source_id"): "Gaia_DR3",
}
HIP_NATIVE_SCOPES = {**HIP_ID_EVIDENCE_SCOPES, **DR3_HIP_SOURCE_SCOPES}
HIP_IDENTIFIER_QUALIFICATION = (
    "Hipparcos_2 names only the requested native external-column identifier domain; "
    "this lookup does not establish Hip2 membership or accepted target identity")


def _evidence_graph_pins(value):
    """Collect immutable file references after expanding HTTP receipt pins."""
    result = {}
    def walk(item):
        if isinstance(item, list):
            for member in item:
                walk(member)
        elif isinstance(item, dict):
            if isinstance(item.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
                pin = _pin(item["path"], item["sha256"])
                result[(pin["path"], pin["sha256"])] = pin
            for member in item.values():
                walk(member)
    walk(_expanded(value))
    return list(result.values())


def _forward_dependency(dependency_pin, request_sha, allowed_forward):
    """Verify a frozen candidate set against complete, retained forward replies.

    Expected JSON: ``{request_sha256, candidate_ids, forward_results:[file pins]}``.
    Historical replies may contain other requested anchors; only native rows for
    the explicitly authorized forward IDs contribute candidates. No native row
    is filtered or altered in its retained proof.
    """
    pin = _pin(dependency_pin["path"], dependency_pin["sha256"])
    value = json.loads(_read(pin))
    ids = value.get("candidate_ids")
    if (value.get("request_sha256") != request_sha or not isinstance(ids, list)
            or len(set(ids)) != len(ids) or any(aip.exact_id(sid) != sid for sid in ids)
            or not isinstance(value.get("forward_results"), list)):
        raise ValueError("frozen_forward_dependency_scope_changed")
    observed, pins, origins, unaddressable = set(), [pin], {}, []
    for item in value["forward_results"]:
        proof_pin = _pin(item["path"], item["sha256"])
        saved = json.loads(_read(proof_pin))
        job = saved["request"]
        if (job.get("table"), job.get("column"), job.get("namespace")) != (
                "gaiadr4.dr3_neighbourhood", "dr3_source_id", "Gaia_DR3"):
            raise ValueError("dependency_is_not_forward_release_link_evidence")
        relevant = set(job["ids"]) & allowed_forward
        if not relevant:
            raise ValueError("dependency_has_no_authorized_forward_IDs")
        rows, _ = validate_result(job, saved["metadata"])
        pins.append(proof_pin)
        pins.extend(_evidence_graph_pins(saved["metadata"]))
        for index, row in enumerate(rows):
            if str(row["dr3_source_id"]) in relevant:
                origin = {"forward_result": proof_pin, "row_zero_based": index,
                          "dr3_source_id": str(row["dr3_source_id"])}
                if row["source_id"] is None:
                    unaddressable.append(dict(origin, source_id=None,
                        qualification="Native NULL counterpart retained; no exact SID exists for a dependent request"))
                    continue
                sid = aip.exact_id(str(row["source_id"]))
                observed.add(sid)
                origins.setdefault(sid, []).append(origin)
    if set(ids) != observed:
        raise ValueError("frozen_candidate_IDs_differ_from_native_forward_rows")
    return ids, pins, origins, unaddressable


def plan_ID_evidence(packet_path, authorized_sha, *, cache_index=None, blocked=None,
                     filter_scopes=None, dependency_pin=None, redd_only=False, provider=AIP_PROVIDER):
    """Plan a finite pinned ID-review packet using the existing native pipeline.

    ``filter_scopes`` uses ``table|column`` strings. Reservations withhold exact
    release/predicate work and confer no identity or completion credit.
    ``dependency_pin`` optionally supplies a frozen, proof-verified candidate set
    derived solely from this packet's authorized forward anchors.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorized_sha)):
        raise ValueError("explicit_authorized_sha_required")
    if provider not in {AIP_PROVIDER, ESA_PROVIDER}:
        raise ValueError("ID_evidence_provider_not_authorized")
    input_pin = _pin(packet_path, authorized_sha)
    packet = json.loads(_read(input_pin))
    if packet.get("state") != "FINITE_EXACT_ID_EVIDENCE_REQUEST_NO_ADOPTION":
        raise ValueError("ID_evidence_packet_not_authorized")
    baseline_pin = _pin(packet["baseline_pin"]["path"], packet["baseline_pin"]["sha256"])
    baseline = json.loads(_read(baseline_pin))
    pins = [baseline_pin]
    for key in ("base_resolver", "catalogue", "descriptor", "final242_overlay", "owner", "view"):
        pins.append(_pin(baseline[key]["path"], baseline[key]["sha256"]))
    pins.extend(_pin(item["path"], item["sha256"]) for item in baseline["rosters"])
    pins.extend(_pin(path, sha) for path, sha in baseline["manual_event_pins"].items())
    manual_dirs, manual_roots = {}, {}
    for path in baseline["manual_event_pins"]:
        event = Path(path)
        if event.parent.name != "events":
            raise ValueError("baseline_manual_event_path_not_under_events")
        manual_dirs.setdefault(str(event.parent), []).append(event.name)
        identity_root = event.parents[2]
        manual_roots.setdefault(str(identity_root), []).append(str(event.relative_to(identity_root)))
    for directory, names in baseline.get("manual_event_directories", {}).items():
        if names != manual_dirs.get(directory, []):
            raise ValueError("baseline_manual_directory_unpinned_member")
        manual_dirs.setdefault(directory, [])
    for directory, names in baseline.get("manual_event_roots", {}).items():
        if names != manual_roots.get(directory, []):
            raise ValueError("baseline_manual_root_unpinned_member")
        manual_roots.setdefault(directory, [])
    manual_dirs = {path: sorted(names) for path, names in manual_dirs.items()}
    manual_roots = {path: sorted(names) for path, names in manual_roots.items()}
    owner = _pin(baseline["owner"]["path"], baseline["owner"]["sha256"])
    views = [{"path": baseline["view"]["path"], "sha256": baseline["view"]["sha256"],
              "revision": baseline["owner"]["revision"], "evidence": owner}]
    cached, owned = _scope_map(cache_index), _scope_map(blocked)
    if any(scope[:2] not in ID_EVIDENCE_SCOPES for scope in cached | owned):
        raise ValueError("ID_evidence_reservation_scope_not_authorized")
    selected = None
    if filter_scopes is not None:
        selected = set()
        for value in filter_scopes:
            table, column = value.split("|", 1)
            if (table, column) not in ID_EVIDENCE_SCOPES:
                raise ValueError("ID_evidence_filter_not_authorized")
            selected.add((table, column))
    needs, allowed_forward, forward_priority, forward_refs = [], set(), {}, {}
    for ordinal, original in enumerate(packet["needs"], 1):
        scope = original.get("table"), original.get("column")
        if scope not in ID_EVIDENCE_SCOPES:
            raise ValueError("ID_evidence_native_scope_not_authorized")
        sid = aip.exact_id(original.get("source_object_id"))
        if (not isinstance(original.get("in_reddsample"), bool)
                or not isinstance(original.get("target_ids"), list) or not original["target_ids"]
                or any(not isinstance(target, str) or not target for target in original["target_ids"])):
            raise ValueError("ID_evidence_target_refs_or_priority_changed")
        need = dict(original, need_json_record=ordinal, namespace=ID_EVIDENCE_SCOPES[scope])
        needs.append(need)
        if scope == ("gaiadr4.dr3_neighbourhood", "dr3_source_id"):
            allowed_forward.add(sid)
            forward_priority[sid] = forward_priority.get(sid, False) or need["in_reddsample"]
            forward_refs.setdefault(sid, []).append(need)
    unaddressable = []
    if dependency_pin is not None:
        candidate_ids, dependency_pins, origins, unaddressable = _forward_dependency(dependency_pin, authorized_sha, allowed_forward)
        pins.extend(dependency_pins)
        for sid in candidate_ids:
            origin_rows = origins[sid]
            refs = [need for origin in origin_rows for need in forward_refs[origin["dr3_source_id"]]]
            priority = any(forward_priority[origin["dr3_source_id"]] for origin in origin_rows)
            for table, column in (("gaiadr4.gaia_source", "source_id"), ("gaiadr4.dr3_neighbourhood", "source_id")):
                needs.append({"table": table, "column": column, "source_object_id": sid,
                    "namespace": "Gaia_DR4", "target_ids": list(dict.fromkeys(target for need in refs for target in need["target_ids"])),
                    "in_reddsample": priority, "need_json_record": None,
                    "reason": "Finite native forward-reply candidate dependency; no identity adoption",
                    "dependency_origins": origin_rows})
    grouped, records = {}, []
    for need in needs:
        table, column, sid = need["table"], need["column"], need["source_object_id"]
        scope = table, column
        reservation = "main_owned_not_requested" if (*scope, sid) in owned else (
            "cache_reserved_requires_verified_proof" if (*scope, sid) in cached else (
            "filtered_not_requested" if (selected is not None and scope not in selected)
            or (redd_only and not need["in_reddsample"]) else "planned"))
        record = {"table": table, "column": column, "namespace": need["namespace"], "source_id": sid,
                  "target_refs": [need], "parent_query_sha256": None,
                  "need_json_record": need["need_json_record"], "in_reddsample": need["in_reddsample"],
                  "reservation": reservation, "job_key": None}
        records.append(record)
        if reservation == "planned":
            grouped.setdefault(scope, {}).setdefault(sid, []).append(record)
    jobs = []
    for scope, identifiers in grouped.items():
        for priority in (True, False):
            ids = [sid for sid, occurrences in identifiers.items() if any(record["in_reddsample"] for record in occurrences) == priority]
            for start in range(0, len(ids), 25):
                batch = ids[start:start + 25]
                sql = "SELECT * FROM " + scope[0] + " WHERE " + scope[1] + " IN (" + ",".join(batch) + ")"
                key = _query_key(sql, provider)
                if provider == ESA_PROVIDER and scope not in ESA_ID_EVIDENCE_SCOPES:
                    raise ValueError("ESA_ID_native_table_not_authorized")
                query_sha = aip.sha(sql.encode())
                jobs.append({"key": key, "table": scope[0], "column": scope[1],
                    "namespace": ID_EVIDENCE_SCOPES[scope], "ids": batch, "query": sql,
                    "query_sha256": query_sha, "priority": 0 if priority else 1,
                    "parents": [ref for sid in batch for record in identifiers[sid] for ref in record["target_refs"]]})
                for sid in batch:
                    for record in identifiers[sid]:
                        record.update(job_key=key, parent_query_sha256=query_sha)
    result = {"request_input": input_pin, "authorized_sha256": authorized_sha,
              "request_input_kind": "FINITE_exact_ID_evidence_JSON", "current_views": views,
              "current_pins": pins, "manual_event_directories": manual_dirs,
              "manual_event_roots": manual_roots,
              "jobs": jobs, "records": records, "scientific_adoption": False,
              "redd_only": bool(redd_only),
              "offline_parse_needs": packet.get("offline_parse_needs", [])}
    result["dependency_native_NULL_counterpart_rows"] = unaddressable
    if provider == ESA_PROVIDER:
        result["provider"] = provider
        for job in result["jobs"]:
            job["provider"] = provider
    _current(result)
    return result


def plan_HIP_ID_evidence(packet_path, authorized_sha, *, cache_index=None, blocked=None,
                         redd_only=False):
    """Plan exact native HIP lookup tuples under the existing ID baseline CAS.

    This plan does not dispatch any returned DR3 IDs or alter the parent queue.
    It reuses parent/baseline evidence as pinned inputs without writing a parent
    pointer. The two native external-ID predicates remain distinct scopes.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorized_sha)):
        raise ValueError("explicit_authorized_sha_required")
    input_pin = _pin(packet_path, authorized_sha)
    packet = json.loads(_read(input_pin))
    if packet.get("state") != "FINITE_EXACT_ID_RECOVERY_EVIDENCE_ONLY":
        raise ValueError("HIP_ID_evidence_packet_not_authorized")
    parent_pin = _pin(packet["parent_request"]["path"], packet["parent_request"]["sha256"])
    parent = json.loads(_read(parent_pin))
    if packet.get("baseline_pin") != parent.get("baseline_pin"):
        raise ValueError("HIP_parent_baseline_binding_changed")
    planned = plan_ID_evidence(parent_pin["path"], parent_pin["sha256"], filter_scopes=[])
    policy_pin = _pin(packet["policy_pin"]["path"], packet["policy_pin"]["sha256"])
    expected_metadata = {"https://gaia.aip.de/metadata/" + table.replace(".", "/", 1) + "/"
                         for table, column in HIP_ID_EVIDENCE_SCOPES}
    if set(packet.get("metadata_refs", [])) != expected_metadata:
        raise ValueError("HIP_native_metadata_reference_scope_changed")
    cached, owned = _scope_map(cache_index), _scope_map(blocked)
    grouped, records = {}, []
    for ordinal, original in enumerate(packet["needs"], 1):
        scope = original.get("table"), original.get("column")
        if scope not in HIP_ID_EVIDENCE_SCOPES:
            raise ValueError("HIP_native_query_scope_not_authorized")
        sid, sql = aip.exact_id(original.get("source_object_id")), original.get("query", "")
        match = SQL.fullmatch(sql)
        if (match is None or (match.group(1).lower(), match.group(2).lower()) != scope
                or [token.strip() for token in match.group(3).split(",")] != [sid]
                or not isinstance(original.get("in_reddsample"), bool)
                or original.get("anchor_status") not in {"RESOLVED", "REVIEW", "UNAVAILABLE"}
                or not isinstance(original.get("target_ids"), list) or not original["target_ids"]
                or any(not isinstance(target, str) or not target for target in original["target_ids"])):
            raise ValueError("HIP_exact_query_refs_or_anchor_literal_changed")
        reservation = "main_owned_not_requested" if (*scope, sid) in owned else (
            "cache_reserved_requires_verified_proof" if (*scope, sid) in cached else (
            "filtered_not_requested" if redd_only and not original["in_reddsample"] else "planned"))
        record = {"table": scope[0], "column": scope[1], "namespace": "Hipparcos_2", "source_id": sid,
                  "native_source_namespace": "Gaia_DR3", "identifier_qualification": HIP_IDENTIFIER_QUALIFICATION,
                  "anchor_status": original["anchor_status"], "need_json_record": ordinal,
                  "in_reddsample": original["in_reddsample"], "target_refs": [dict(original, need_json_record=ordinal)],
                  "parent_query_sha256": aip.sha(sql.encode()), "reservation": reservation, "job_key": None}
        records.append(record)
        if reservation == "planned":
            grouped.setdefault(scope, {}).setdefault(sid, []).append(record)
    jobs = []
    for scope, identifiers in grouped.items():
        for priority in (True, False):
            ids = [sid for sid, occurrences in identifiers.items()
                   if any(record["in_reddsample"] for record in occurrences) == priority]
            for start in range(0, len(ids), 25):
                batch = ids[start:start + 25]
                sql = "SELECT * FROM " + scope[0] + " WHERE " + scope[1] + " IN (" + ",".join(batch) + ")"
                key = _query_key(sql, ESA_PROVIDER)
                jobs.append({"key": key, "provider": ESA_PROVIDER, "table": scope[0], "column": scope[1],
                    "namespace": "Hipparcos_2", "native_source_namespace": "Gaia_DR3",
                    "identifier_qualification": HIP_IDENTIFIER_QUALIFICATION,
                    "ids": batch, "query": sql, "query_sha256": aip.sha(sql.encode()),
                    "priority": 0 if priority else 1,
                    "parents": [ref for sid in batch for record in identifiers[sid] for ref in record["target_refs"]]})
                for sid in batch:
                    for record in identifiers[sid]:
                        record["job_key"] = key
    planned.update(request_input=input_pin, authorized_sha256=authorized_sha, provider=ESA_PROVIDER,
                   request_input_kind="FINITE_exact_HIP_ID_evidence_JSON", jobs=jobs, records=records,
                   redd_only=bool(redd_only), parent_request=parent_pin, policy_pin=policy_pin,
                   identifier_qualification=HIP_IDENTIFIER_QUALIFICATION, offline_parse_needs=[],
                   deferred_returned_ID_handling="Root must freeze and deduplicate returned DR3 IDs against parent forward holds/queue before any DR4 requests")
    planned["current_pins"] = list(planned["current_pins"]) + [parent_pin, policy_pin]
    _current(planned)
    return planned


def _esa_params(query):
    return dict(_params(query), MAXREC="50000")


def _query_key(query, provider=AIP_PROVIDER):
    if provider == AIP_PROVIDER:
        return aip.sha(aip.canonical({"endpoint": aip.TAP + "/async", "params": _params(query)}))
    if provider == ESA_PROVIDER:
        # GaiaArchive.request's established cache identity omits a final newline.
        request = {"url": ESA_SYNC, "params": _esa_params(query), "method": "POST"}
        return aip.sha(json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    raise ValueError("catalogue_provider_not_authorized")


def plan_astrophysical_parameters(input_ids, authorized_sha, *, cache_index=None, blocked=None,
                                 expected_count=647, provider=AIP_PROVIDER):
    """Plan an exact, SHA-authorized AP ID list, without an EMPRESS live-view gate.

    The source-only authorization binds the original bytes and order. Reservations
    are hints to withhold requests, never proof that an AP row exists. Native
    responses are validated and retained by the same protocol as need-list work.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorized_sha)):
        raise ValueError("explicit_authorized_sha_required")
    if not isinstance(expected_count, int) or isinstance(expected_count, bool) or expected_count < 1:
        raise ValueError("positive_explicit_ID_count_required")
    pin = _pin(input_ids, authorized_sha)
    ids = _read(pin).decode("ascii").splitlines()
    if (len(ids) != expected_count or len(set(ids)) != len(ids)
            or any(aip.exact_id(sid) != sid for sid in ids)):
        raise ValueError("authorized_exact_ID_list_changed")
    table, column, namespace = "gaiadr3.astrophysical_parameters", "source_id", "Gaia_DR3"
    if provider not in {AIP_PROVIDER, ESA_PROVIDER}:
        raise ValueError("catalogue_provider_not_authorized")
    cached, owned = _scope_map(cache_index), _scope_map(blocked)
    if any(scope[:2] != (table, column) for scope in cached | owned):
        raise ValueError("AP_reservation_scope_not_authorized")
    jobs, records = [], []
    for start in range(0, len(ids), 25):
        parent_ids = ids[start:start + 25]
        parent_sql = "SELECT * FROM " + table + " WHERE " + column + " IN (" + ",".join(parent_ids) + ")"
        parent_sha = aip.sha(parent_sql.encode())
        active = [sid for sid in parent_ids if (table, column, sid) not in cached | owned]
        sql = "SELECT * FROM " + table + " WHERE " + column + " IN (" + ",".join(active) + ")"
        key = _query_key(sql, provider) if active else None
        if active:
            jobs.append({"key": key, "table": table, "column": column, "namespace": namespace, "provider": provider,
                         "ids": active, "query": sql, "query_sha256": aip.sha(sql.encode()),
                         "parents": [{"table": table, "column": column, "namespace": namespace,
                                      "requested_ids": parent_ids, "query": parent_sql,
                                      "query_sha256": parent_sha,
                                      "input_line_numbers": list(range(start + 1, start + len(parent_ids) + 1))}]})
        for offset, sid in enumerate(parent_ids, start + 1):
            reservation = "main_owned_not_requested" if (table, column, sid) in owned else (
                "cache_reserved_requires_verified_proof" if (table, column, sid) in cached else "planned")
            records.append({"table": table, "column": column, "namespace": namespace,
                            "source_id": sid, "target_refs": [], "parent_query_sha256": parent_sha,
                            "input_line_number": offset, "reservation": reservation,
                            "job_key": key if sid in active else None})
    return {"request_input": pin, "request_input_kind": "exact_source_ID_lines",
            "authorized_sha256": authorized_sha, "current_views": [], "jobs": jobs,
            "records": records, "provider": provider, "scientific_adoption": False}


def _http(receipt, method, url, statuses=(200,)):
    original = json.loads(_read({"path": receipt["receipt"], "sha256": receipt["receipt_sha256"]}))
    raw = _read(receipt)
    if (original.get("schema") != "gaia-aip-http-receipt-v1"
            or original.get("provider") != "gaia_aip" or original.get("status") != "downloaded"
            or original.get("http_status") not in statuses
            or original.get("request", {}).get("method") != method
            or original.get("request", {}).get("url") != url
            or original.get("sha256") != aip.sha(raw) or original.get("bytes") != len(raw)
            or receipt.get("http_status") != original["http_status"]):
        raise ValueError("original_HTTP_response_not_proven")
    return raw, original


def validate_result(job, metadata):
    """Replay provider-specific exact requests and complete typed native rows."""
    scope = job.get("table"), job.get("column")
    if scope not in WHITELIST or job.get("namespace") != WHITELIST[scope]:
        raise ValueError("result_scope_not_authorized")
    match = SQL.fullmatch(job.get("query", ""))
    ids = job.get("ids")
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 25 or len(set(ids)) != len(ids)
            or any(aip.exact_id(sid) != sid for sid in ids) or match is None
            or (match.group(1).lower(), match.group(2).lower()) != scope
            or [token.strip() for token in match.group(3).split(",")] != ids
            or aip.sha(job["query"].encode()) != job.get("query_sha256")):
        raise ValueError("result_query_scope_not_authorized")
    if metadata.get("query") != job["query"] or metadata.get("query_sha256") != job["query_sha256"]:
        raise ValueError("actual_result_query_differs")
    provider = job.get("provider", AIP_PROVIDER)
    if provider == ESA_PROVIDER:
        if scope != ("gaiadr3.astrophysical_parameters", "source_id") and scope not in HIP_NATIVE_SCOPES and scope not in ESA_ID_EVIDENCE_SCOPES:
            raise ValueError("ESA_catalogue_scope_required")
        raw = _esa_http(job, metadata)
        return _validate_native_result(job, raw)
    if provider != AIP_PROVIDER or metadata.get("provider", AIP_PROVIDER) != AIP_PROVIDER:
        raise ValueError("result_provider_not_authorized")
    result = metadata["retrieval_receipt"]
    async_job = result["async_job"]
    url = aip.secure_url(async_job["url"])
    if not re.fullmatch(re.escape(aip.TAP + "/async/") + r"[A-Za-z0-9-]+", url):
        raise ValueError("result_not_TAP_job")
    creation = async_job["creation"]
    expected = _params(job["query"])
    aip.validate_creation_evidence(creation, aip.TAP + "/async", expected, expected_job_url=url)
    if creation.get("schema") == "gaia-aip-owned-job-adoption-v2" and creation.get("params") != expected:
        raise ValueError("recovered_creation_has_different_parameters")
    if creation.get("schema") != "gaia-aip-owned-job-adoption-v2":
        _, saved = _http(creation, "POST", aip.TAP + "/async", (200, 201, 302, 303))
        if saved.get("request", {}).get("params") != expected or saved.get("location") != url:
            raise ValueError("creation_SQL_or_job_reference_differs")
    completed = False
    for receipt in async_job.get("polls", []):
        raw, _ = _http(receipt, "GET", url + "/phase")
        if aip._phase(raw) == "COMPLETED":
            completed = True
    if not completed:
        raise ValueError("completed_phase_not_proven")
    listing, _ = _http(async_job["result_listing"], "GET", url + "/results")
    result_url = result["request"]["url"]
    references = []
    for node in ET.fromstring(listing).iter():
        if node.tag.rsplit("}", 1)[-1] == "result":
            href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("href")
            if href:
                references.append(aip.secure_url(href, base=url + "/results"))
    if result_url not in references:
        raise ValueError("result_listing_does_not_bind_response")
    raw, _ = _http(result, "GET", result_url)
    return _validate_native_result(job, raw)


def _esa_http(job, metadata):
    if metadata.get("provider") != ESA_PROVIDER or metadata.get("source_service") != ESA_SYNC:
        raise ValueError("ESA_public_sync_provider_not_proven")
    receipt = metadata["retrieval_receipt"]
    original = json.loads(_read({"path": receipt["receipt"], "sha256": receipt["receipt_sha256"]}))
    raw = _read(receipt)
    expected = {"url": ESA_SYNC, "method": "POST", "params": _esa_params(job["query"])}
    if (original.get("status") != "downloaded" or original.get("http_status") != 200
            or original.get("request") != expected or original.get("final_url") != ESA_SYNC
            or receipt.get("request") != expected or receipt.get("final_url") != ESA_SYNC
            or receipt.get("http_status") != 200 or original.get("sha256") != aip.sha(raw)
            or original.get("bytes") != len(raw) or receipt.get("bytes") != len(raw)):
        raise ValueError("ESA_original_HTTP_response_not_proven")
    return raw


def _validate_native_result(job, raw):
    document = ET.fromstring(raw)
    statuses = [node.get("value", "").upper() for node in document.findall(".//{*}INFO")
                if node.get("name", "").upper() == "QUERY_STATUS"]
    if not statuses or any(value != "OK" for value in statuses):
        raise ValueError("complete_QUERY_STATUS_OK_required")
    if (job["table"], job["column"]) in DR3_HIP_SOURCE_SCOPES:
        for node in document.findall(".//{*}PARAM"):
            if (node.get("name", "").lower() in {"release", "data_release", "gaia_release", "catalogue", "catalog", "table"}
                    and re.search(r"(?:gaia[ _.-]*)?EDR[ _.-]*3", node.get("value", ""), re.I)):
                raise ValueError("native_EDR3_not_DR3_cross_reference")
    fields = document.findall(".//{*}FIELD")
    names = {node.get("name") or node.get("ID") for node in fields}
    is_hip = (job["table"], job["column"]) in HIP_NATIVE_SCOPES
    if is_hip:
        required = {"source_id", "original_ext_source_id"}
    elif job["table"] == "gaiadr3.astrophysical_parameters":
        required = {"source_id", "mass_flame", "radius_flame", "lum_flame"}
    elif job["table"].endswith("dr3_neighbourhood"):
        required = {"source_id", "dr3_source_id"}
    else:
        required = {"source_id", "ref_epoch", "ra", "dec", "ra_error", "dec_error", "parallax", "parallax_error",
                    "pmra", "pmdec", "pmra_error", "pmdec_error", "phot_g_mean_mag"}
    if not required <= names:
        raise ValueError("native_catalogue_core_schema_incomplete")
    if job["table"].endswith("dr3_neighbourhood") and any(
            node.get("datatype") != "long" or node.get("arraysize") not in (None, "1")
            for node in fields if (node.get("name") or node.get("ID")) in required):
        raise ValueError("neighbourhood_identifiers_not_scalar_int64")
    key_fields = [node for node in fields if (node.get("name") or node.get("ID")) == job["column"]]
    if is_hip:
        source_fields = [node for node in fields if (node.get("name") or node.get("ID")) == "source_id"]
        if (len(source_fields) != 1 or source_fields[0].get("datatype") != "long"
                or source_fields[0].get("arraysize") not in (None, "1")):
            raise ValueError("HIP_native_Gaia_source_ID_not_scalar_int64")
        if job["column"] == "source_id" and (len(key_fields) != 1 or key_fields[0].get("datatype") != "long"):
            raise ValueError("HIP_requested_Gaia_ID_not_scalar_int64")
        if len(key_fields) != 1 or key_fields[0].get("datatype") not in {"int", "long", "char", "unicodeChar"}:
            raise ValueError("HIP_native_external_ID_not_exact_integer_or_char")
        if key_fields[0].get("datatype") in {"int", "long"} and key_fields[0].get("arraysize") not in (None, "1"):
            raise ValueError("HIP_native_external_integer_ID_not_scalar")
    elif (len(key_fields) != 1 or key_fields[0].get("datatype") != "long"
            or key_fields[0].get("arraysize") not in (None, "1")):
        raise ValueError("requested_source_column_not_scalar_int64")
    if is_hip:
        if job.get("provider", AIP_PROVIDER) == ESA_PROVIDER:
            from . import esa_catalogue
            rows, schema = esa_catalogue.read_catalogue_votable(raw, job["table"].split(".", 1)[1])
        else:
            rows, schema = aip_catalogue.read_catalogue_votable(raw)
        from .source_packet import _types_masks
        schema["parsed_native_types_and_masks"] = _types_masks(raw, schema, allow_masked_source=job["column"] != "source_id")
        schema["native_column_identifier_domains"] = {
            "original_ext_source_id": "Hipparcos_2 external-column lookup domain only",
            "source_id": "Gaia_DR3"}
        schema["identifier_qualification"] = (HIP_IDENTIFIER_QUALIFICATION if job["column"] != "source_id" else
            "Exact Gaia_DR3 source_id lookup only; returned HIP alternatives do not establish Hip2 membership or target adoption")
        schema["native_NULL_Gaia_counterpart_rows_zero_based"] = [i for i, row in enumerate(rows) if row.get("source_id") is None]
    elif job.get("provider", AIP_PROVIDER) == ESA_PROVIDER and (job["table"], job["column"]) in ESA_ID_EVIDENCE_SCOPES:
        from . import esa_catalogue
        rows, schema = esa_catalogue.read_catalogue_votable(raw, "dr3_neighbourhood")
        from .source_packet import _types_masks
        schema["parsed_native_types_and_masks"] = _types_masks(raw, schema)
    else:
        rows, schema = (read_AP_native_votable(raw) if job["table"] == "gaiadr3.astrophysical_parameters"
                        else aip_catalogue.read_catalogue_votable(raw))
    for row in rows:
        value = row.get(job["column"])
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError("returned_source_ID_inexact_or_null")
        if aip.exact_id(str(value)) not in job["ids"]:
            raise ValueError("returned_source_ID_outside_actual_subset")
    expected_release = job["table"].split(".")[0][-1]
    def release_values(value):
        return set(re.findall(r"(?:Gaia[ _-]*DR[ _-]*|\bDR[ _-]*)([34])\b", str(value), re.I))
    if job["table"].endswith(".gaia_source") and any(
            release_values(row.get("designation", "")) - {expected_release} for row in rows):
        raise ValueError("designation_release_contradicts_queried_table")
    for node in document.findall(".//{*}PARAM"):
        if node.get("name", "").lower() in {"release", "data_release", "gaia_release", "catalogue", "catalog", "table"}:
            values = release_values(node.get("value", ""))
            if len(values) == 1 and expected_release not in values:
                raise ValueError("native_release_PARAM_contradicts_queried_table")
    schema["native_xml"] = {
        "fields": [dict(node.attrib, description="".join(node.find("{*}DESCRIPTION").itertext())
                        if node.find("{*}DESCRIPTION") is not None else None,
                        values=[dict(value.attrib) for value in node.findall("{*}VALUES")],
                        xml=ET.tostring(node, encoding="unicode")) for node in fields],
        "coosys": [dict(node.attrib) for node in document.findall(".//{*}COOSYS")],
        "timesys": [dict(node.attrib) for node in document.findall(".//{*}TIMESYS")],
        "params": [dict(node.attrib, xml=ET.tostring(node, encoding="unicode")) for node in document.findall(".//{*}PARAM")],
        "query_status": statuses, "raw_response_unchanged": True}
    return rows, schema


def read_AP_native_votable(raw):
    """Decode unchanged AP TABLEDATA/BINARY2 with narrow recorded unit warnings.

    Native FIELD metadata and the original bytes remain authoritative. Astropy
    supplies int64 decoding and native masks; derived JSON carries masks and
    nonfinite-cell markers separately so its null summary is unambiguous.
    """
    import numpy as np
    from astropy.io.votable import parse_single_table
    from astropy.io.votable.exceptions import W50
    from astropy.units import UnitsWarning
    from empress.gaia_bulk import _safe
    document = ET.fromstring(raw)
    tables = document.findall(".//{*}TABLE")
    if len(tables) != 1 or any(any(key.rsplit("}", 1)[-1] == "href" for key in node.attrib)
                               for node in document.findall(".//{*}STREAM")):
        raise ValueError("AP_native_requires_one_selfcontained_TABLE")
    data = tables[0].findall("{*}DATA")
    if (len(data) != 1 or len(data[0]) != 1
            or data[0][0].tag.rsplit("}", 1)[-1] not in {"TABLEDATA", "BINARY2"}):
        raise ValueError("AP_native_requires_TABLEDATA_or_Binary2")
    statuses = [node.get("value", "").upper() for node in document.findall(".//{*}INFO")
                if node.get("name", "").upper() == "QUERY_STATUS"]
    if not statuses or any(value != "OK" for value in statuses):
        raise ValueError("complete_QUERY_STATUS_OK_required")
    fields = [dict(node.attrib, name=node.get("name") or node.get("ID"))
              for node in tables[0].findall("{*}FIELD")]
    names = [field["name"] for field in fields]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("AP_native_FIELD_names_must_be_unique")
    required = {"source_id", "mass_flame", "radius_flame", "lum_flame"}
    if not required <= set(names):
        raise ValueError("native_catalogue_core_schema_incomplete")
    source = next(field for field in fields if field["name"] == "source_id")
    if source.get("datatype") != "long" or source.get("arraysize") not in (None, "1"):
        raise ValueError("AP_native_source_ID_must_be_scalar_int64")
    units = {field.get("unit", "") for field in fields}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        table = parse_single_table(io.BytesIO(raw), verify="warn").to_table(use_names_over_ids=True)
    accepted = []
    for warning in captured:
        message = str(warning.message)
        is_log = (isinstance(warning.message, W50) and "log(cm.s**-2)" in units
                  and re.search(r"W50: Invalid unit string 'log\(cm\.s\*\*-2\)'(?: \(suppressing further warnings of this type\.\.\.\))?\Z", message))
        is_angstrom = (isinstance(warning.message, UnitsWarning) and "angstrom" in units
                       and message == "The unit 'angstrom' has been deprecated in the VOUnit standard. Suggested: 0.1nm.")
        if not is_log and not is_angstrom:
            raise ValueError("AP_native_unapproved_parser_warning")
        accepted.append({"category": warning.category.__name__, "message": message,
                         "native_unit": "log(cm.s**-2)" if is_log else "angstrom",
                         "handling": "Native spelling, values, masks and serialization preserved; no unit conversion"})
    source_column = table["source_id"]
    if source_column.dtype.kind != "i" or source_column.dtype.itemsize != 8 or len(source_column.shape) != 1:
        raise ValueError("AP_native_decoded_source_ID_not_scalar_int64")
    if np.any(np.ma.getmaskarray(source_column)):
        raise ValueError("AP_native_source_ID_is_masked")
    rows = []
    for record in table:
        row = {name: _safe(record[name]) for name in table.colnames}
        row["source_id"] = aip.exact_id(str(int(record["source_id"])))
        rows.append(row)
    mask_info = []
    for name in table.colnames:
        column = table[name]
        masks = np.ma.getmaskarray(column)
        nonfinite = []
        if column.dtype.kind in {"f", "c"}:
            values = np.asarray(column)
            for index in np.argwhere(~np.isfinite(values) & ~masks):
                cell = tuple(int(value) for value in index)
                nonfinite.append({"index": list(cell), "value": str(values[cell])})
        mask_info.append({"name": name, "decoded_dtype": str(column.dtype),
                          "decoded_shape": list(column.shape), "decoded_mask": _safe(masks),
                          "unmasked_nonfinite_cells": nonfinite})
    return rows, {"columns": fields, "rows": len(rows), "parser_warnings": accepted,
                  "native_decoding": "Astropy parse_single_table; original serialization unchanged",
                  "native_serialization": [node.tag.rsplit("}", 1)[-1] for node in tables[0].findall("{*}DATA/*")],
                  "parsed_native_types_and_masks": mask_info, "server_response_unchanged": True,
                  "mask_qualification": "Masks are those returned by Astropy from native serialization; original bytes remain authoritative",
                  "original_response_sha256": aip.sha(raw)}


class ESAPublicAPArchive:
    """Exact public sync AP requests with cache reuse and a pre-request hold.

    Failed receipts and uncertain submissions are never retried automatically.
    The wrapper does not change serialization, raw bytes or native parser rules.
    """
    def __init__(self, root, token_file=None, *, max_wait=30, result_transfer_seconds=None,
                 archive_factory=None):
        if archive_factory is None:
            from empress.gaia_bulk import GaiaArchive
            archive_factory = GaiaArchive
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive = archive_factory(self.root, service=ESA_SYNC, retry_failed=False,
                                       max_bytes=32 * 1024**2, timeout=(min(10, max_wait), max_wait))
        self.key = None

    def _journal_path(self):
        return self.root / "submission-holds" / (self.key + ".json")

    def _receipt_path(self):
        return self.root / "raw" / self.key / "receipt.json"

    def evidence_checkpoint(self):
        if self.key is None:
            return {}
        result = {"provider": ESA_PROVIDER, "request_key": self.key}
        journal, receipt = self._journal_path(), self._receipt_path()
        if journal.is_file():
            result["submission_hold"] = _pin(journal)
        if receipt.is_file():
            result["original_http_receipt"] = _pin(receipt)
            value = json.loads(_read(result["original_http_receipt"]))
            member = value.get("member")
            if isinstance(member, str) and Path(member).name == member:
                raw = receipt.parent / member
                if raw.is_file():
                    pin = _pin(raw)
                    if pin["sha256"] == value.get("sha256"):
                        result["native_raw"] = pin
                    else:
                        result["observed_raw_checksum_mismatch"] = pin
                        result["expected_native_sha256"] = value.get("sha256")
                else:
                    result["native_raw_missing"] = True
        return result

    def query(self, sql, label="targeted-catalogue-evidence", *, max_wait=None):
        match = SQL.fullmatch(sql)
        if (match is None or (match.group(1).lower(), match.group(2).lower()) !=
                ("gaiadr3.astrophysical_parameters", "source_id")):
            raise ValueError("ESA_AP_scope_required")
        ids = [token.strip() for token in match.group(3).split(",")]
        if not 1 <= len(ids) <= 25 or len(set(ids)) != len(ids) or any(aip.exact_id(sid) != sid for sid in ids):
            raise ValueError("ESA_exact_ID_scope_required")
        self.key = _query_key(sql, ESA_PROVIDER)
        lock = self.root / "request-locks" / (self.key + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise aip.AIPPending("esa_sync_existing_request_owner") from None
            try:
                return self._query_owned(sql, label)
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _query_owned(self, sql, label):
        journal, receipt_path = self._journal_path(), self._receipt_path()
        request = {"url": ESA_SYNC, "method": "POST", "params": _esa_params(sql)}
        cached = receipt_path.is_file()
        if cached:
            previous = json.loads(_read(_pin(receipt_path)))
            if previous.get("status") != "downloaded":
                raise aip.AIPUnavailable("esa_sync_previous_failed_response_retained")
        elif journal.exists():
            # A crash/timeout can leave no reliable response. Preserve ownership.
            raise aip.AIPPending("esa_sync_uncertain_prior_submission")
        else:
            aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": ESA_PROVIDER,
                                 "request_key": self.key, "request": request,
                                 "submission_status": "submitting", "started_utc": aip.utc()})
        try:
            raw, receipt = self.archive.request(label, ESA_SYNC, _esa_params(sql), method="POST")
        except Exception:
            if receipt_path.is_file():
                aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": ESA_PROVIDER,
                                     "request_key": self.key, "request": request,
                                     "submission_status": "response_retained", "updated_utc": aip.utc(),
                                     "original_http_receipt": _pin(receipt_path)})
                raise aip.AIPUnavailable("esa_sync_failed_response_retained") from None
            raise aip.AIPPending("esa_sync_submission_outcome_unknown") from None
        receipt = dict(receipt, receipt_sha256=_pin(receipt["receipt"])["sha256"])
        if not journal.exists() or not cached:
            aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": ESA_PROVIDER,
                                 "request_key": self.key, "request": request,
                                 "submission_status": "response_retained", "updated_utc": aip.utc(),
                                 "reused_existing_response": cached,
                                 "original_http_receipt": _pin(receipt_path)})
        try:
            rows, schema = read_AP_native_votable(raw)
        except Exception:
            raise aip.AIPUnavailable("invalid_retained_ESA_native_votable") from None
        schema.update(provider=ESA_PROVIDER, source_service=ESA_SYNC, source_snapshot=receipt["path"],
                      source_sha256=receipt["sha256"], query=sql, query_sha256=aip.sha(sql.encode()),
                      retrieval_receipt=receipt, label=label)
        return rows, schema

    def close(self):
        self.archive.session.close()


def _expanded(value):
    if isinstance(value, list):
        return [_expanded(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _expanded(item) for key, item in value.items() if key != "job_state"}
    if value.get("receipt") and value.get("receipt_sha256"):
        result["original_http_receipt"] = {"path": value["receipt"], "sha256": value["receipt_sha256"]}
    return result


def _retained(config, value):
    def portable(item):
        if isinstance(item, list):
            return [portable(value) for value in item]
        if not isinstance(item, dict):
            return item
        result = {key: portable(value) for key, value in item.items()}
        if result.get("original_http_receipt") and isinstance(result.get("receipt"), str):
            result["original_receipt_path"] = result["receipt"]
            result["receipt"] = result["original_http_receipt"]["path"]
        if result.get("retrieval_receipt") and result.get("source_snapshot"):
            result["original_source_snapshot"] = result["source_snapshot"]
            result["source_snapshot"] = result["retrieval_receipt"]["path"]
        return result
    return portable(downloads._archive_pins(config, _expanded(value)))


def _publish(root, planned, state):
    _current(planned)
    records = []
    for original in planned["records"]:
        record = dict(original)
        progress = state["jobs"].get(record["job_key"], {})
        record["status"] = record.pop("reservation")
        if record["job_key"]:
            record["status"] = progress.get("status", "planned")
            if progress.get("status") == "complete":
                record["status"] = progress["source_status"][record["source_id"]]
                record["result"] = progress["result"]
                flags = [item for item in progress.get("review_flags", [])
                         if item["requested_identifier"] == record["source_id"]]
                if flags:
                    record["review_flags"] = flags
            elif progress.get("next_poll_unix"):
                record["next_poll_unix"] = progress["next_poll_unix"]
        records.append(record)
    manifest = {"schema": "gaia-targeted-catalogue-manifest-v1", "updated_utc": aip.utc(),
                "request_input": state.get("scope_evidence", {}).get("request_input", planned["request_input"]),
                "request_input_kind": planned.get("request_input_kind", "CURRENT_catalogue_need_list_CSV"),
                "current_views": state.get("scope_evidence", {}).get("current_views", planned["current_views"]),
                "live_CURRENT_gates": planned["current_views"],
                "scope_evidence": state.get("scope_evidence", {}),
                "scientific_adoption": False, "records": records}
    aip.atomic(root / "manifest-current.json", manifest)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["table", "column", "namespace", "source_id", "status",
        "parent_query_sha256", "need_list_data_row", "input_line_number", "need_json_record", "in_reddsample", "native_source_namespace", "identifier_qualification", "anchor_status", "review_flags", "job_key", "target_refs", "result", "next_poll_unix"])
    writer.writeheader()
    for record in records:
        writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else value
                         for key, value in record.items()})
    path = root / "manifest-current.csv"
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_text(buffer.getvalue())
    temporary.replace(path)
    return manifest


@contextmanager
def _locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".runner.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run(config, input_csv, authorized_sha, *, root, cache_index=None, blocked=None,
        filter_tables=None, budget_seconds=1800, parallel=2, follow=True, client_factory=None):
    planned = plan(input_csv, authorized_sha, cache_index=cache_index, blocked=blocked, filter_tables=filter_tables)
    return _run_planned(config, planned, authorized_sha, root=root, budget_seconds=budget_seconds,
                        parallel=parallel, follow=follow, client_factory=client_factory)


def run_astrophysical_parameters(config, input_ids, authorized_sha, *, root, cache_index=None,
                                blocked=None, expected_count=647, budget_seconds=1800, parallel=2,
                                follow=True, client_factory=None, provider=AIP_PROVIDER):
    planned = plan_astrophysical_parameters(input_ids, authorized_sha, cache_index=cache_index,
                                           blocked=blocked, expected_count=expected_count, provider=provider)
    return _run_planned(config, planned, authorized_sha, root=root, budget_seconds=budget_seconds,
                        parallel=parallel, follow=follow, client_factory=client_factory)


def run_ID_evidence(config, packet_path, authorized_sha, *, root, cache_index=None, blocked=None,
                    filter_scopes=None, dependency_pin=None, budget_seconds=1800, parallel=2,
                    follow=True, client_factory=None, redd_only=False, provider=AIP_PROVIDER):
    planned = plan_ID_evidence(packet_path, authorized_sha, cache_index=cache_index,
                               blocked=blocked, filter_scopes=filter_scopes, dependency_pin=dependency_pin,
                               redd_only=redd_only, provider=provider)
    if provider == ESA_PROVIDER and client_factory is None:
        from .source_packet import ESAPublicCatalogueArchive
        client_factory = ESAPublicCatalogueArchive
    return _run_planned(config, planned, authorized_sha, root=root, budget_seconds=budget_seconds,
                        parallel=parallel, follow=follow, client_factory=client_factory)


def run_HIP_ID_evidence(config, packet_path, authorized_sha, *, root, cache_index=None, blocked=None,
                        redd_only=False, budget_seconds=1800, parallel=2, follow=False, client_factory=None):
    planned = plan_HIP_ID_evidence(packet_path, authorized_sha, cache_index=cache_index,
                                   blocked=blocked, redd_only=redd_only)
    if client_factory is None:
        from .source_packet import ESAPublicCatalogueArchive
        client_factory = ESAPublicCatalogueArchive
    return _run_planned(config, planned, authorized_sha, root=root, budget_seconds=budget_seconds,
                        parallel=parallel, follow=follow, client_factory=client_factory)


def _run_planned(config, planned, authorized_sha, *, root, budget_seconds=1800, parallel=2,
                 follow=True, client_factory=None):
    if not 1 <= budget_seconds <= 3600 or not 1 <= parallel <= 2:
        raise ValueError("bounded_budget_and_parallelism_required")
    root = Path(root).resolve()
    for key in ("empress_source", "astroemperor_source"):
        if config.get(key) and str(config[key]) not in sys.path:
            sys.path.insert(0, str(config[key]))
    archive = Path(config["archive_root"])
    aip_root = archive / "_manager/downloads/local/aip"
    provider = planned.get("provider", AIP_PROVIDER)
    if provider == ESA_PROVIDER:
        client_root = Path(config["esa_catalogue_cache_root"]).resolve()
        client_factory = client_factory or ESAPublicAPArchive
    elif provider == AIP_PROVIDER:
        client_root = aip_root
        client_factory = client_factory or aip_catalogue.AIPArchive
    else:
        raise ValueError("catalogue_provider_not_authorized")
    deadline = time.monotonic() + budget_seconds
    with _locked(root):
        state_path = root / "operation-state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {"request_sha256": authorized_sha, "jobs": {}}
        signature = aip.sha(aip.canonical(planned))
        if state["request_sha256"] != authorized_sha or state.get("plan_sha256", signature) != signature:
            raise ValueError("persisted_operation_scope_changed")
        state["plan_sha256"] = signature
        scope_evidence = {"request_input": planned["request_input"], "current_views": planned["current_views"]}
        for name in ("current_pins", "manual_event_directories", "manual_event_roots", "dependency_native_NULL_counterpart_rows", "parent_request", "policy_pin", "identifier_qualification", "deferred_returned_ID_handling"):
            if name in planned:
                scope_evidence[name] = planned[name]
        state["scope_evidence"] = _retained(config, scope_evidence)
        for key, progress in state["jobs"].items():
            if progress.get("status") == "complete":
                saved = json.loads(_read(progress["result"]))
                job = next(item for item in planned["jobs"] if item["key"] == key)
                validate_result(job, saved["metadata"])
        attempted = set()
        def attempt(job):
            progress = None
            remaining = max(1, min(30, deadline - time.monotonic()))
            _current(planned)
            client = client_factory(client_root, config.get("aip_token_file"), max_wait=remaining,
                                    result_transfer_seconds=remaining)
            try:
                _, metadata = client.query(job["query"], "targeted-catalogue-evidence", max_wait=remaining)
                rows, schema = validate_result(job, metadata)
                _current(planned)
                preserved = _retained(config, metadata)
                review_flags = []
                if ((job["table"], job["column"]) in HIP_ID_EVIDENCE_SCOPES
                        and any(str(row.get("original_ext_source_id")) == "92836" for row in rows)):
                    review_flags.append({"requested_identifier": "92836",
                        "kind": "HIP92836_nonempty_native_reply_requires_W02_review",
                        "qualification": "New native HIP lookup evidence only; prior scoped Hip2 membership absence is unchanged"})
                result = {"schema": SCHEMA, "request_input": state["scope_evidence"]["request_input"],
                          "current_views": state["scope_evidence"]["current_views"],
                          "scope_evidence": state["scope_evidence"],
                          "request": job, "metadata": preserved, "schema_metadata": schema,
                          "rows": rows, "row_occurrences": len(rows), "scientific_adoption": False,
                          "parsed_view_qualification": "Derived JSON summary; _safe may represent native NaN and null as None. Original VOTable bytes remain authoritative for values, masks and native format.",
                          "native_raw": {key: preserved["retrieval_receipt"][key] for key in ("path", "sha256", "bytes")},
                          "native_format": "VOTable",
                          "review_flags": review_flags,
                          "row_mapping_zero_based": {sid: [i for i, row in enumerate(rows) if str(row[job["column"]]) == sid] for sid in job["ids"]}}
                temporary = root / "batch-results" / (job["key"] + ".json")
                aip.atomic(temporary, result)
                pin = downloads._archive_object(config, temporary)
                present = {str(row[job["column"]]) for row in rows}
                progress = {"status": "complete", "result": pin, "review_flags": review_flags, "source_status": {
                    sid: "data" if sid in present else "confirmed_empty" for sid in job["ids"]}}
                return progress
            except aip.AIPPending as exc:
                progress = {"status": "pending", "classification": str(exc) if re.fullmatch("[a-z0-9_]+", str(exc)) else "pending",
                        "phase": exc.phase, "job_url": exc.job_url, "next_poll_unix": time.time() + 30}
                return progress
            except Exception as exc:
                progress = {"status": "error", "error_class": type(exc).__name__,
                        "classification": str(exc) if re.fullmatch("[A-Za-z0-9_]+", str(exc)) else "validation_or_provider_failure"}
                state_file = aip_root / "jobs" / (job["key"] + ".json")
                try:
                    saved_state = json.loads(state_file.read_text()) if provider == AIP_PROVIDER else {}
                except (OSError, ValueError):
                    saved_state = {}
                if saved_state.get("submission_status") in {"submitting", "outcome_unknown"}:
                    progress.update(status="pending", classification="owned_submission_recovery_pending",
                                    next_poll_unix=time.time() + 30)
                return progress
            finally:
                if progress is not None and hasattr(client, "evidence_checkpoint"):
                    try:
                        progress["provider_checkpoint"] = _retained(config, client.evidence_checkpoint())
                    except Exception as exc:
                        progress["checkpoint_error_class"] = type(exc).__name__
                client.close()
                state_file = aip_root / "jobs" / (job["key"] + ".json")
                if provider == AIP_PROVIDER and progress is not None and state_file.is_file():
                    try:
                        raw_state = state_file.read_bytes()
                        progress["job_checkpoint"] = {"state": downloads._archive_object(config, state_file, aip.sha(raw_state)),
                            "evidence": _retained(config, json.loads(raw_state))}
                    except Exception as exc:
                        progress["checkpoint_error_class"] = type(exc).__name__
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            running = {}
            route_failed = bool(state.get("route_failure_hold"))
            max_new_jobs = planned.get("max_new_jobs_per_wave")
            while (time.monotonic() < deadline and not route_failed
                   and (max_new_jobs is None or len(attempted) < max_new_jobs)):
                ready = [job for job in planned["jobs"] if job["key"] not in {x["key"] for x in running.values()}
                         and state["jobs"].get(job["key"], {}).get("status") not in {"complete", "error"}
                         and state["jobs"].get(job["key"], {}).get("next_poll_unix", 0) <= time.time()
                         and (follow or job["key"] not in attempted)]
                ready.sort(key=lambda job: (job.get("priority", 0), state["jobs"].get(job["key"], {}).get("status") != "pending", job["key"]))
                if running:
                    active_priority = min(job.get("priority", 0) for job in running.values())
                    ready = [job for job in ready if job.get("priority", 0) <= active_priority]
                for job in ready[:max(0, parallel - len(running))]:
                    attempted.add(job["key"])
                    running[pool.submit(attempt, job)] = job
                if not running:
                    if not follow or not any(p.get("status") == "pending" for p in state["jobs"].values()):
                        break
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
                    continue
                done, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    job = running.pop(future)
                    try:
                        state["jobs"][job["key"]] = future.result()
                    except Exception as exc:
                        state["jobs"][job["key"]] = {"status": "error", "error_class": type(exc).__name__}
                    if (planned.get("stop_on_route_failure")
                            and state["jobs"][job["key"]].get("status") != "complete"):
                        route_failed = True
                        state["route_failure_hold"] = {"job_key": job["key"], "observed_utc": aip.utc(),
                            "qualification": "No further jobs admitted on this route; original request reservation retained"}
                    aip.atomic(state_path, state)
                    _publish(root, planned, state)
            for future, job in running.items():
                try:
                    state["jobs"][job["key"]] = future.result()
                except Exception as exc:
                    state["jobs"][job["key"]] = {"status": "error", "error_class": type(exc).__name__}
        aip.atomic(state_path, state)
        return _publish(root, planned, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--authorized-sha", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--tables", nargs="+")
    parser.add_argument("--blocked-json")
    parser.add_argument("--cache-index-json")
    parser.add_argument("--budget-seconds", type=int, default=1800)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    value = run(json.loads(Path(args.config).read_text()), args.input_csv, args.authorized_sha,
                root=args.root, filter_tables=args.tables, budget_seconds=args.budget_seconds, parallel=args.parallel,
                follow=not args.once, blocked=json.loads(Path(args.blocked_json).read_text()) if args.blocked_json else None,
                cache_index=json.loads(Path(args.cache_index_json).read_text()) if args.cache_index_json else None)
    counts = {}
    for record in value["records"]:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    print(json.dumps({"manifest": str(Path(args.root) / "manifest-current.json"), "counts": counts}))


if __name__ == "__main__":
    main()
