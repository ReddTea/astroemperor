"""Merge retained catalogue evidence into an immutable, read-only handoff.

No archive client, pipeline database, identity ledger or Stage3 writer is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

from . import aip, catalogue_evidence as runner


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


class Evidence:
    def __init__(self, destination, publish, archive_root=None):
        self.destination, self.publish = Path(destination), publish
        self.checked, self.mapping, self.localizations, self.by_hash = {}, {}, {}, {}
        self.archive_root = Path(archive_root) if archive_root else None

    def read(self, pin):
        path = Path(pin["path"])
        if not path.is_file() or path.is_symlink():
            mapped = self.mapping.get((str(path), pin["sha256"]))
            if mapped is None:
                mapped = self.by_hash.get(pin["sha256"])
            if mapped is None and self.archive_root:
                # Direct content-address lookup only; never enumerate a cache
                # tree or fetch an absent original location from another host.
                for prefix in (self.archive_root / "_manager/objects", self.archive_root / "supplements/gaia-dr4-catalogues-v1/objects"):
                    directory = prefix / pin["sha256"]
                    if directory.is_dir():
                        for candidate in sorted(directory.iterdir()):
                            if candidate.is_file() and not candidate.is_symlink():
                                raw = candidate.read_bytes()
                                if aip.sha(raw) == pin["sha256"]:
                                    mapped = {"path":str(candidate),"sha256":pin["sha256"],"bytes":len(raw)}
                                    break
                    if mapped:
                        break
            if mapped:
                self.localizations[(str(path), pin["sha256"])] = {"original_path":str(path),"sha256":pin["sha256"],"local":mapped}
                return self.read(mapped)
            raise ValueError("evidence_missing_or_not_regular:" + str(path))
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, pin["sha256"])
        if key in self.checked:
            return self.checked[key]
        raw = path.read_bytes()
        if aip.sha(raw) != pin["sha256"] or ("bytes" in pin and len(raw) != pin["bytes"]):
            raise ValueError("evidence_checksum_changed:" + str(path))
        self.checked[key] = raw
        self.by_hash[pin["sha256"]] = {"path":str(path.resolve()),"sha256":pin["sha256"],"bytes":len(raw)}
        return raw

    def frozen_bytes(self, path, expected=None):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("input_document_not_regular:" + str(path))
        raw = path.read_bytes()
        checksum = aip.sha(raw)
        if expected is not None and checksum != expected:
            raise ValueError("input_checksum_changed")
        result = {"path": str(path.resolve()), "sha256": checksum, "bytes": len(raw)}
        if self.publish:
            target = self.destination / "inputs" / checksum / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("immutable_input_changed")
            if not target.exists():
                with target.open("xb") as stream:
                    stream.write(raw)
            result = dict(result, original_path=result["path"], path=str(target))
        self.read(result)
        return raw, result

    def document(self, path, expected=None):
        raw, result = self.frozen_bytes(path, expected)
        return json.loads(raw), result

    def closure(self, value, *, descend=False):
        """Check explicit local/native proof pins, excluding administrative states."""
        if isinstance(value, list):
            for child in value:
                self.closure(child, descend=descend)
        elif isinstance(value, dict):
            if isinstance(value.get("path"), str) and re.fullmatch("[0-9a-f]{64}", str(value.get("sha256", ""))):
                raw = self.read(value)
                if descend and raw.lstrip().startswith((b"{", b"[")):
                    self.closure(json.loads(raw), descend=False)
            if isinstance(value.get("receipt"), str) and re.fullmatch("[0-9a-f]{64}", str(value.get("receipt_sha256", ""))):
                self.read({"path": value["receipt"], "sha256": value["receipt_sha256"]})
            for key, child in value.items():
                if key not in {"job_state", "original_worker_proof", "collection_origin_proof"} and isinstance(child, (list, dict)):
                    self.closure(child, descend=descend)


def build(operation_base, *, config=None, runner_manifests=None, output=None, publish=True):
    base = Path(operation_base).resolve()
    output = Path(output or base / "handoff").resolve()
    config = config or {}
    for key in ("empress_source", "astroemperor_source"):
        if config.get(key) and str(config[key]) not in sys.path:
            sys.path.insert(0, str(config[key]))
    ev = Evidence(output, publish, config.get("archive_root"))
    auth, auth_pin = ev.document(base / "authorization.json")
    request_raw = ev.read(auth["request"])
    request_sha = aip.sha(request_raw)
    request_snapshot = auth["request"]
    if publish:
        path = output / "inputs" / request_sha / "catalogue-evidence-need-list.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != request_raw:
            raise ValueError("immutable_request_changed")
        if not path.exists():
            path.write_bytes(request_raw)
        request_snapshot = dict(auth["request"], path=str(path), original_path=auth["request"]["path"])
    records, scopes, issues, inputs, queries = {}, {}, [], {"authorization": auth_pin}, {}
    for ordinal, row in enumerate(csv.DictReader(io.StringIO(request_raw.decode())), 1):
        table, column, namespace = row["table"], row["column"], row["namespace"]
        if runner.WHITELIST.get((table, column)) != namespace or row["legacy_source_pin_state"] != "CURRENT":
            raise ValueError("authorized_request_scope_not_CURRENT")
        ids, refs = json.loads(row["requested_ids"]), json.loads(row["target_refs"])
        if set(ids) != set(refs) or aip.sha(row["query"].encode()) != row["query_sha256"]:
            raise ValueError("request_identifiers_or_query_changed")
        for position, sid in enumerate(ids):
            if aip.exact_id(sid) != sid:
                raise ValueError("inexact_request_ID")
            key = (table, column, namespace, sid)
            record = records.setdefault(key, {"table":table,"column":column,"namespace":namespace,"source_id":sid,
                "request_occurrences":[],"verified_evidence":[],"progress":[],"issues":[]})
            record["request_occurrences"].append({"need_list_data_row":ordinal,"requested_position_zero_based":position,
                "parent_query_sha256":row["query_sha256"],"target_refs":refs[sid]})
    extras = {}
    # Load the explicit origin-to-copy map before checking older occurrences:
    # some unchanged cache receipts refer to these already recovered bytes.
    live_summary = base / "live-owned/retained-summary.json"
    if live_summary.exists():
        initial_summary = json.loads(live_summary.read_text())
        initial_live = json.loads(ev.read(initial_summary["index"]))
        if initial_live["request_sha256"] != request_sha:
            raise ValueError("live_owned_request_scope_changed")
        for item in initial_live["origin_to_local_pin_mapping"]:
            ev.mapping[(item["original_path"],item["local"]["sha256"])] = item["local"]
            if item.get("original_relative_path"):
                ev.mapping[(item["original_relative_path"],item["local"]["sha256"])] = item["local"]

    def target(table, column, sid, extra=False):
        namespace = runner.WHITELIST.get((table,column), "Gaia_DR4" if table == "gaiadr4.all_source_astrometry" else None)
        key = (table,column,namespace,sid)
        if not extra:
            return records.get(key)
        return extras.setdefault(key, {"table":table,"column":column,"namespace":namespace,"source_id":sid,
            "cache_only_extra":True,"request_occurrences":[],"verified_evidence":[],"progress":[],"issues":[]})

    def register_query(kind, index_pin, key, query):
        qid = kind + ":" + key
        if qid in queries:
            return qid
        sql = query["query"]
        match = runner.SQL.fullmatch(sql.strip().rstrip(";"))
        if (not match or match[1].lower() != query["table"] or match[2].lower() != query["column"]
                or aip.sha(sql.encode()) != query["query_sha256"]
                or set(x.strip() for x in match[3].split(",")) != set(query["requested_ids"])
                or not query.get("query_status") or any(x != "OK" for x in query["query_status"])):
            raise ValueError("cached_query_scope_or_completion_changed")
        ev.closure({k:v for k,v in query.items() if k in {"raw","receipt","creation_evidence","creation_receipt","source_proof"}}, descend=True)
        queries[qid] = {"kind":kind,"source_index":index_pin,"source_json_pointer":"/queries/"+key,
            "table":query["table"],"column":query["column"],"query":sql,"query_sha256":query["query_sha256"],
            "requested_ids":query["requested_ids"],"native_raw":query["raw"],"receipt":query["receipt"],
            "creation_evidence":query.get("creation_evidence", [query["creation_receipt"]] if query.get("creation_receipt") else []),
            "verification":"Prior native cache validation plus present checksum closure; original decoder is not inferred from current code.",
            "native_versus_derived":"Original raw VOTable is authoritative; rows/metadata in source index are derived native-preserving summaries."}
        return qid

    def bind_query(record, query, *, runner_result=False):
        """A numeric identifier alone never crosses a release or predicate."""
        expected = (record["table"],record["column"],record["namespace"])
        actual = (query.get("table"),query.get("column"))
        namespace = (query.get("namespace") if runner_result else
            runner.WHITELIST.get(actual, "Gaia_DR4" if actual == ("gaiadr4.all_source_astrometry","source_id") else None))
        if (*actual,namespace) != expected:
            raise ValueError("result_release_or_predicate_scope_differs")
        ids = query.get("ids" if runner_result else "requested_ids", [])
        match = runner.SQL.fullmatch(str(query.get("query", "")).strip().rstrip(";"))
        if (not match or (match[1].lower(),match[2].lower()) != actual
                or not isinstance(ids,list) or set(ids) != {x.strip() for x in match[3].split(",")}):
            raise ValueError("actual_query_ID_or_predicate_scope_differs")
        if record["source_id"] not in ids:
            raise ValueError("source_not_in_actual_result_request")

    summary, summary_pin = ev.document(base / "dr4-cache/summary.json")
    cache = json.loads(ev.read(summary["index"]))
    inputs["dr4_cache_summary"], inputs["dr4_cache_index"] = summary_pin, summary["index"]
    if cache["input"]["sha256"] != request_sha:
        raise ValueError("cache_request_scope_changed")
    for scope in cache["scopes"]:
        extra = scope.get("related_not_requested", False) or scope["table"] == "gaiadr4.all_source_astrometry"
        for item in scope["identifiers"]:
            record = target(scope["table"], scope["column"], item["identifier"], extra)
            if record is None:
                raise ValueError("cache_identifier_outside_request")
            for hit in item.get("verified_hits", []):
                try:
                    occurrence = cache["proof_occurrences"][hit["proof_occurrence_index"]]
                    ev.read(occurrence["proof"])
                    q = cache["queries"][hit["query_key"]]
                    bind_query(record,q)
                    qid = register_query("cache", summary["index"], hit["query_key"], q)
                    sid = record["source_id"]
                    indices = q["row_mapping_zero_based"][sid]
                    if sid not in q["requested_ids"] or indices != hit["row_indices_zero_based"] or hit["successful_empty"] != (not indices):
                        raise ValueError("cache_source_row_mapping_changed")
                    record["verified_evidence"].append({"query_evidence":qid,"proof":occurrence["proof"],
                        "proof_occurrence_index":hit["proof_occurrence_index"],"row_indices_zero_based":indices,
                        "status":"data" if indices else "confirmed_empty"})
                except Exception as exc:
                    record["issues"].append({"kind":"cache_evidence_invalid","error_class":type(exc).__name__,"reason":str(exc)})

    if live_summary.exists():
        summary, summary_pin = ev.document(live_summary)
        live = json.loads(ev.read(summary["index"]))
        inputs["live_owned_summary"], inputs["live_owned_index"] = summary_pin, summary["index"]
        if live["request_sha256"] != request_sha:
            raise ValueError("live_owned_request_scope_changed")
        ev.mapping.update({(x["original_path"],x["local"]["sha256"]):x["local"] for x in live["origin_to_local_pin_mapping"]})
        for mapped in live["origin_to_local_pin_mapping"]:
            ev.read(mapped["local"])
        for case in live["cases"]:
            record = target(case["table"],case["column"],case["source_id"])
            if record is None:
                raise ValueError("live_owned_identifier_outside_request")
            try:
                q = live["queries"][case["query_key"]]
                bind_query(record,q)
                qid = register_query("live",summary["index"],case["query_key"],q)
                indices = [i for i,row in enumerate(q["rows"]) if str(row[q["column"]]) == case["source_id"]]
                if indices != case["row_indices_zero_based"]:
                    raise ValueError("live_owned_row_mapping_changed")
                record["verified_evidence"].append({"query_evidence":qid,"proof":case["source_proof"],
                    "row_indices_zero_based":indices,"status":"data" if indices else "confirmed_empty"})
            except Exception as exc:
                record["issues"].append({"kind":"live_owned_invalid","error_class":type(exc).__name__,"reason":str(exc)})

    manifests = runner_manifests if runner_manifests is not None else [base / name / "manifest-current.json" for name in ("dr4-fetch","dr3-fetch")]
    for path in manifests:
        path = Path(path)
        if not path.exists():
            continue
        manifest, manifest_pin = ev.document(path)
        inputs[str(path.parent.name)+"_manifest"] = manifest_pin
        if manifest["request_input"]["sha256"] != request_sha:
            raise ValueError("runner_request_scope_changed")
        code_path = base / "contract/code" / (path.parent.name.replace("fetch","run") + "-code.json")
        code = None
        if code_path.exists():
            code_value, code = ev.document(code_path)
            ev.closure(code_value)
        saved_results = {}
        for n, item in enumerate(manifest["records"]):
            record = target(item["table"],item["column"],item["source_id"])
            if record is None:
                raise ValueError("runner_identifier_outside_request")
            if item["namespace"] != record["namespace"]:
                raise ValueError("runner_manifest_release_scope_changed")
            expected = [x for x in record["request_occurrences"] if x["need_list_data_row"] == item["need_list_data_row"]]
            if not expected or expected[0]["target_refs"] != item["target_refs"] or expected[0]["parent_query_sha256"] != item["parent_query_sha256"]:
                raise ValueError("runner_target_refs_or_parent_scope_changed")
            progress = {"manifest":manifest_pin,"source_json_pointer":"/records/"+str(n),"status":item["status"],
                "job_key":item.get("job_key"),"next_poll_unix":item.get("next_poll_unix")}
            record["progress"].append(progress)
            if item["status"] not in {"data","confirmed_empty"}:
                continue
            try:
                result_pin = item["result"]
                qid = "runner:"+result_pin["sha256"]
                if qid not in saved_results:
                    saved = json.loads(ev.read(result_pin))
                    bind_query(record,saved["request"],runner_result=True)
                    rows, _ = runner.validate_result(saved["request"],saved["metadata"])
                    if rows != saved["rows"] or saved["request_input"]["sha256"] != request_sha:
                        raise ValueError("runner_native_summary_or_request_changed")
                    ev.closure(saved["metadata"])
                    queries[qid] = {"kind":"runner","result":result_pin,"request":saved["request"],
                        "native_raw":saved["native_raw"],"execution_code_manifest":code,
                        "execution_code_attribution":"Parent-captured runtime source pins" if code else "Not recorded; no current-code execution attribution inferred",
                        "native_versus_derived":saved["parsed_view_qualification"]}
                    saved_results[qid] = saved
                saved = saved_results[qid]
                bind_query(record,saved["request"],runner_result=True)
                sid = record["source_id"]
                indices = [i for i,row in enumerate(saved["rows"]) if str(row[item["column"]]) == sid]
                if saved["row_mapping_zero_based"].get(sid) != indices or item["status"] != ("data" if indices else "confirmed_empty"):
                    raise ValueError("runner_source_row_mapping_or_status_changed")
                record["verified_evidence"].append({"query_evidence":qid,"result":result_pin,
                    "row_indices_zero_based":indices,"status":item["status"]})
            except Exception as exc:
                record["issues"].append({"kind":"runner_result_invalid","error_class":type(exc).__name__,"reason":str(exc)})

    blocked = base / "run-blocked-main-owners.json"
    if blocked.exists():
        blocked_value, blocked_pin = ev.document(blocked)
        inputs["main_owner_reservations"] = blocked_pin
        for scope, ids in blocked_value.items():
            table,column = scope.split("|",1)
            for sid in ids:
                record = target(table,column,sid)
                if record:
                    record["progress"].append({"status":"main_owned_not_requested","source":blocked_pin})
    for record in [*records.values(), *extras.values()]:
        success = {x["status"] for x in record["verified_evidence"]}
        progress = {x["status"] for x in record["progress"]}
        record["status"] = ("data" if "data" in success else "confirmed_empty" if "confirmed_empty" in success else
            "pending" if progress & {"pending","main_owned_not_requested"} else
            "error" if "error" in progress or record["issues"] else "planned_unowned")
        record["has_data_and_empty_alternatives"] = success == {"data","confirmed_empty"}
        if record.get("cache_only_extra") and record["status"] == "planned_unowned":
            record["status"] = "missing_cache_only_not_queried"
        scope = (record["table"],record["column"],record["namespace"])
        key = "|".join(scope)
        scopes.setdefault(key,Counter())[record["status"]] += 1
    code_manifests = {}
    for name in ("dr4-run-code.json","dr3-run-code.json"):
        path = base / "contract/code" / name
        if path.exists():
            value, pin = ev.document(path)
            ev.closure(value)
            code_manifests[name] = pin
    references = base / "contract/validation-code-snapshots.json"
    if references.exists():
        value, pin = ev.document(references)
        for item in value["snapshots"]:
            ev.read(item["snapshot"])
        code_manifests["prior_reference_snapshots_not_per_response_execution_attribution"] = pin
    verification_code = [ev.frozen_bytes(path)[1] for path in
        (Path(__file__),Path(runner.__file__),Path(aip.__file__),Path(runner.aip_catalogue.__file__))]
    bulk = sys.modules.get("empress.gaia_bulk")
    if bulk is not None:
        verification_code.append(ev.frozen_bytes(Path(bulk.__file__))[1])
    report = {"schema":"gaia-catalogue-native-handoff-snapshot-v1","scientific_identity_adoption":False,
        "stage3_writes":False,"archive_requests_issued":0,
        "archive_requests_issued_scope":"Offline merge only; query evidence includes existing and newly authorized retrievals.",
        "request_input":request_snapshot,
        "stage3_revision":auth["stage3_revision"],"authorized_view":auth["view"],"inputs":inputs,
        "scopes":{k:dict(v) for k,v in sorted(scopes.items())},
        "request_occurrences":sum(len(x["request_occurrences"]) for x in records.values()),
        "records":[records[k] for k in sorted(records)],
        "cache_only_extras":[extras[k] for k in sorted(extras)],"query_evidence":queries,
        "code_provenance":{"runtime_source_manifests":code_manifests,"merge_and_offline_revalidation_code":verification_code,
            "qualification":"Parent runtime manifests describe their respective recorded runs. Current verifier source is not attributed to older cached response execution. Prior snapshots are reference evidence only unless an original result binds them."},
        "checksum_closure":{"verified_file_versions":len(ev.checked),"basis":"Explicit indexed native/proof/receipt pins plus direct exact-SHA object resolution; no directory cache scan or network", "administrative_job_states_excluded":True,
            "original_path_localizations":list(ev.localizations.values())},
        "qualifications":["All original request occurrences and target refs retained, without identity promotion.",
            "Native raw VOTables remain authoritative; derived JSON may collapse NaN and null to None.",
            "Older cache execution decoder is not inferred from currently installed code. Source-index builder pins and existing contract snapshots remain separate provenance.",
            "data takes summary precedence over confirmed_empty, while every conflicting response occurrence remains in verified_evidence.",
            "planned_unowned is acquisition work not yet admitted; pending preserves existing ownership or provider jobs."]}
    raw = encoded(report)
    snapshot = {"path":str(output / ("snapshot-"+aip.sha(raw)+".json")),"sha256":aip.sha(raw),"bytes":len(raw)}
    if publish:
        output.mkdir(parents=True,exist_ok=True)
        p = Path(snapshot["path"])
        if p.exists() and p.read_bytes() != raw:
            raise ValueError("immutable_snapshot_changed")
        if not p.exists():
            with p.open("xb") as stream:
                stream.write(raw)
        aip.atomic(output / "current.json", {"schema":"gaia-catalogue-native-handoff-pointer-v1","snapshot":snapshot,
            "request_sha256":request_sha,"scientific_identity_adoption":False})
    return report, snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--operation-base",required=True)
    p.add_argument("--config")
    p.add_argument("--output")
    p.add_argument("--runner-manifest",action="append")
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text()) if args.config else {}
    report, snapshot = build(args.operation_base,config=config,output=args.output,
        runner_manifests=args.runner_manifest,publish=not args.dry_run)
    print(json.dumps({"snapshot":snapshot,"scopes":report["scopes"],"request_occurrences":report["request_occurrences"],
        "records_with_issues":sum(bool(x["issues"]) for x in [*report["records"],*report["cache_only_extras"]]),"published":not args.dry_run},sort_keys=True))


if __name__ == "__main__":
    main()
