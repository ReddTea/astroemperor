"""Finite, exact-ID, source-only catalogue evidence from a pinned owner packet.

No active EMPRESS inputs, identity decisions, epochs, queues, or services are
changed. Existing cache/ownership reservations withhold work without conferring
success. Provider selection is explicit and never changes after a failure.
"""
from __future__ import annotations

import json
import fcntl
from pathlib import Path
import re
import time
import warnings
import xml.etree.ElementTree as ET

from . import aip, aip_catalogue, catalogue_evidence as c, downloads, esa_catalogue

SCOPES = {
    "gaiadr2.gaia_source": ("Gaia_DR2", c.ESA_PROVIDER),
    "gaiadr3.gaia_source": ("Gaia_DR3", c.ESA_PROVIDER),
    "gaiadr3.astrophysical_parameters": ("Gaia_DR3", c.ESA_PROVIDER),
    "gaiadr4.vari_rotation_modulation": ("Gaia_DR4", c.AIP_PROVIDER),
    "gaiadr4.ap_rvs": ("Gaia_DR4", c.AIP_PROVIDER),
}
SIMBAD = ("SIMBAD", "EXISTING_SIMBAD_MEASUREMENT_PROVIDERS")
GAIA_CORE = {"source_id", "ref_epoch", "ra", "dec", "ra_error", "dec_error", "parallax",
             "parallax_error", "pmra", "pmdec", "pmra_error", "pmdec_error", "phot_g_mean_mag"}


def _reservations(value):
    result = set()
    for scope, ids in (value or {}).items():
        if scope not in {table + "|source_id" for table in SCOPES}:
            raise ValueError("reservation_scope_not_authorized")
        table = scope.split("|", 1)[0]
        result.update((table, aip.exact_id(sid)) for sid in ids)
    return result


def check_current(planned):
    """Gate against the original packet's unchanged current source/owner pins."""
    c._pin(planned["request_input"]["path"], planned["request_input"]["sha256"])
    for pin in planned["current_pins"]:
        c._pin(pin["path"], pin["sha256"])
    owner = planned["owner"]
    view = json.loads(c._read(owner["view"]))
    if (view.get("revision") != planned["owner_revision"] or
            view.get("files", {}).get("ID-verification/evidence.json") != owner["evidence"]["sha256"]):
        raise ValueError("current_owner_binding_changed")


def plan(packet_path, authorized_sha, *, cache_index=None, blocked=None):
    """Build pure missing-only IN batches of at most 25 exact release-local IDs.

    Reservation maps use ``table|source_id`` keys and lists of exact string IDs.
    They withhold a request; they do not mark a source as data or confirmed-empty.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", str(authorized_sha)):
        raise ValueError("explicit_authorized_SHA_required")
    request_pin = c._pin(packet_path, authorized_sha)
    packet = json.loads(c._read(request_pin))
    if packet.get("state") != "W01_COORDINATED_CACHE_FIRST_STAGED_RETRIEVAL_REQUEST":
        raise ValueError("source_packet_state_not_authorized")
    pins = {str(path): sha for path, sha in packet["source_pins"].items()}
    for item in [packet["canonical"], packet["source_index"], packet["outcome_packet"],
                 packet["transition"], packet["owner"]["view"], packet["owner"]["evidence"]]:
        if item["path"] in pins and pins[item["path"]] != item["sha256"]:
            raise ValueError("conflicting_packet_source_pins")
        pins[item["path"]] = item["sha256"]
    current_pins = [c._pin(path, sha) for path, sha in sorted(pins.items())]
    owner = {key: c._pin(packet["owner"][key]["path"], packet["owner"][key]["sha256"])
             for key in ("view", "evidence")}
    cached, owned = _reservations(cache_index), _reservations(blocked)
    records, grouped = [], {}
    for ordinal, original in enumerate(packet["records"], 1):
        namespace, table = original.get("namespace"), original.get("native_table")
        record = {"packet_record": ordinal, "original": original, "namespace": namespace,
                  "table": table, "source_id": original.get("source_object_id"), "job_key": None}
        if (namespace, table) == SIMBAD:
            record["reservation"] = "pending_unsupported_native_provider"
            records.append(record)
            continue
        if table not in SCOPES or namespace != SCOPES[table][0]:
            raise ValueError("packet_native_scope_not_authorized")
        if original.get("action") != "W01_CACHE_FIRST_EXISTING_OWNER_STAGED_RETRIEVAL_ONLY":
            raise ValueError("packet_action_not_authorized")
        sid = aip.exact_id(record["source_id"])
        reservation = "pending_existing_owner" if (table, sid) in owned else (
            "cache_reserved_requires_verified_proof" if (table, sid) in cached else "planned")
        record["reservation"] = reservation
        records.append(record)
        if reservation == "planned":
            grouped.setdefault(table, {}).setdefault(sid, []).append(ordinal)
    jobs = []
    for table, ids_to_occurrences in grouped.items():
        ids = list(ids_to_occurrences)
        namespace, provider = SCOPES[table]
        for start in range(0, len(ids), 25):
            selected = ids[start:start + 25]
            sql = "SELECT * FROM " + table + " WHERE source_id IN (" + ",".join(selected) + ")"
            key = c._query_key(sql, provider)
            job = {"key": key, "provider": provider, "namespace": namespace, "table": table,
                   "column": "source_id", "ids": selected, "query": sql,
                   "query_sha256": aip.sha(sql.encode()),
                   "packet_occurrences": {sid: ids_to_occurrences[sid] for sid in selected}}
            jobs.append(job)
            for record in records:
                if record["table"] == table and record["source_id"] in selected and record["reservation"] == "planned":
                    record["job_key"] = key
    planned = {"schema": "gaia-source-only-packet-plan-v1", "request_input": request_pin,
               "current_pins": current_pins, "owner": owner, "owner_revision": packet["owner_revision"],
               "records": records, "jobs": jobs, "scientific_adoption": False,
               "provider_support": {"gaiadr2.gaia_source": "https://gaia.aip.de/metadata/gaiadr2/gaia_source/"}}
    check_current(planned)
    return planned


def _job_scope(job, metadata):
    table = job.get("table")
    if (table not in SCOPES or job.get("column") != "source_id"
            or (job.get("namespace"), job.get("provider")) != SCOPES[table]):
        raise ValueError("result_native_scope_not_authorized")
    ids, match = job.get("ids"), c.SQL.fullmatch(job.get("query", ""))
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 25 or len(set(ids)) != len(ids)
            or any(aip.exact_id(sid) != sid for sid in ids) or match is None
            or (match.group(1).lower(), match.group(2).lower()) != (table, "source_id")
            or [token.strip() for token in match.group(3).split(",")] != ids
            or aip.sha(job["query"].encode()) != job.get("query_sha256")
            or job.get("key") != c._query_key(job["query"], job["provider"])):
        raise ValueError("result_exact_query_scope_changed")
    if (metadata.get("query") != job["query"] or metadata.get("query_sha256") != job["query_sha256"]
            or metadata.get("provider") != job["provider"]):
        raise ValueError("actual_result_query_or_provider_changed")


def _aip_protocol_raw(job, metadata):
    result = metadata["retrieval_receipt"]
    async_job = result["async_job"]
    url = aip.secure_url(async_job["url"])
    if not re.fullmatch(re.escape(aip.TAP + "/async/") + r"[A-Za-z0-9-]+", url):
        raise ValueError("result_not_official_AIP_job")
    expected, creation = c._params(job["query"]), async_job["creation"]
    aip.validate_creation_evidence(creation, aip.TAP + "/async", expected, expected_job_url=url)
    if creation.get("schema") == "gaia-aip-owned-job-adoption-v2":
        if creation.get("params") != expected:
            raise ValueError("recovered_creation_parameters_changed")
    else:
        _, original = c._http(creation, "POST", aip.TAP + "/async", (200, 201, 302, 303))
        if original.get("request", {}).get("params") != expected or original.get("location") != url:
            raise ValueError("actual_POST_scope_not_proven")
    completed = False
    for poll in async_job.get("polls", []):
        body, _ = c._http(poll, "GET", url + "/phase")
        completed |= aip._phase(body) == "COMPLETED"
    if not completed:
        raise ValueError("completed_phase_not_proven")
    listing, _ = c._http(async_job["result_listing"], "GET", url + "/results")
    result_url = result["request"]["url"]
    refs = []
    for node in ET.fromstring(listing).iter():
        if node.tag.rsplit("}", 1)[-1] == "result":
            href = node.get("{http://www.w3.org/1999/xlink}href") or node.get("href")
            if href:
                refs.append(aip.secure_url(href, base=url + "/results"))
    if result_url not in refs:
        raise ValueError("result_listing_does_not_bind_response")
    return c._http(result, "GET", result_url)[0]


def _types_masks(raw, schema, *, allow_masked_source=False):
    """Expose masks from exactly the frozen catalogue parser's metadata view."""
    import io
    import numpy as np
    from astropy.io.votable import parse_single_table
    from empress.gaia_bulk import _safe
    doc = ET.fromstring(raw)
    original_data = [ET.tostring(node) for node in doc.findall(".//{*}DATA")]
    for annotation in schema.get("catalogue_parser_annotations", []):
        fields = [node for node in doc.findall(".//{*}FIELD")
                  if (node.get("name") or node.get("ID")) == annotation["field"]]
        if len(fields) != 1:
            raise ValueError("catalogue_parser_annotation_scope_changed")
        if "parser_ucd" in annotation:
            fields[0].set("ucd", annotation["parser_ucd"])
        if "parser_unit" in annotation:
            if annotation["parser_unit"] in (None, ""):
                fields[0].attrib.pop("unit", None)
            else:
                fields[0].set("unit", annotation["parser_unit"])
    if original_data != [ET.tostring(node) for node in doc.findall(".//{*}DATA")]:
        raise ValueError("catalogue_mask_view_changed_DATA")
    # The frozen reader has already rejected every unapproved warning on this
    # exact metadata view; this second decoding only exposes its types/masks.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = parse_single_table(io.BytesIO(ET.tostring(doc, encoding="utf-8")), verify="warn").to_table(use_names_over_ids=True)
    source = table["source_id"]
    if (source.dtype.kind != "i" or source.dtype.itemsize != 8 or len(source.shape) != 1
            or (not allow_masked_source and np.any(np.ma.getmaskarray(source)))):
        raise ValueError("decoded_source_ID_not_unmasked_scalar_int64")
    result = []
    for name in table.colnames:
        column, masks = table[name], np.ma.getmaskarray(table[name])
        nonfinite = []
        if column.dtype.kind in {"f", "c"}:
            values = np.asarray(column)
            for index in np.argwhere(~np.isfinite(values) & ~masks):
                cell = tuple(int(value) for value in index)
                nonfinite.append({"index": list(cell), "value": str(values[cell])})
        result.append({"name": name, "decoded_dtype": str(column.dtype), "decoded_shape": list(column.shape),
                       "decoded_mask": _safe(masks), "unmasked_nonfinite_cells": nonfinite})
    return result


def validate_result(job, metadata):
    """Replay exact query/protocol proof and preserve native rows, schema/masks."""
    _job_scope(job, metadata)
    raw = c._esa_http(job, metadata) if job["provider"] == c.ESA_PROVIDER else _aip_protocol_raw(job, metadata)
    document = ET.fromstring(raw)
    tables = document.findall(".//{*}TABLE")
    if len(tables) != 1 or any(any(key.rsplit("}", 1)[-1] == "href" for key in node.attrib)
                               for node in document.findall(".//{*}STREAM")):
        raise ValueError("native_response_not_one_selfcontained_TABLE")
    statuses = [node.get("value", "").upper() for node in document.findall(".//{*}INFO")
                if node.get("name", "").upper() == "QUERY_STATUS"]
    if not statuses or any(value != "OK" for value in statuses):
        raise ValueError("complete_QUERY_STATUS_OK_required")
    fields = tables[0].findall("{*}FIELD")
    keys = [node for node in fields if (node.get("name") or node.get("ID")) == "source_id"]
    if len(keys) != 1 or keys[0].get("datatype") != "long" or keys[0].get("arraysize") not in (None, "1"):
        raise ValueError("source_ID_not_scalar_int64")
    if job["table"].endswith(".gaia_source") and not GAIA_CORE <= {node.get("name") or node.get("ID") for node in fields}:
        raise ValueError("gaia_source_core_schema_incomplete")
    if job["table"] == "gaiadr3.astrophysical_parameters":
        rows, schema = c.read_AP_native_votable(raw)
    else:
        rows, schema = (esa_catalogue.read_catalogue_votable(raw, "gaia_source")
                        if job["provider"] == c.ESA_PROVIDER else aip_catalogue.read_catalogue_votable(raw))
        schema["parsed_native_types_and_masks"] = _types_masks(raw, schema)
    for row in rows:
        sid = row.get("source_id")
        if isinstance(sid, bool) or not isinstance(sid, (str, int)) or aip.exact_id(str(sid)) not in job["ids"]:
            raise ValueError("returned_source_ID_outside_exact_scope")
    release = job["namespace"][-1]
    def releases(value):
        return set(re.findall(r"(?:Gaia[ _-]*DR[ _-]*|\bDR[ _-]*)([234])\b", str(value), re.I))
    if job["table"].endswith(".gaia_source") and any(releases(row.get("designation", "")) - {release} for row in rows):
        raise ValueError("native_designation_release_contradicts_query")
    for node in document.findall(".//{*}PARAM"):
        if node.get("name", "").lower() in {"release", "data_release", "gaia_release", "catalogue", "catalog", "table"}:
            found = releases(node.get("value", ""))
            if len(found) == 1 and release not in found:
                raise ValueError("native_PARAM_release_contradicts_query")
    schema["native_xml"] = {"fields": [dict(node.attrib, xml=ET.tostring(node, encoding="unicode")) for node in fields],
                            "coosys": [dict(node.attrib) for node in document.findall(".//{*}COOSYS")],
                            "timesys": [dict(node.attrib) for node in document.findall(".//{*}TIMESYS")],
                            "params": [dict(node.attrib, xml=ET.tostring(node, encoding="unicode")) for node in document.findall(".//{*}PARAM")],
                            "query_status": statuses, "raw_response_unchanged": True}
    schema["mask_qualification"] = "Decoded masks belong to the frozen parser's metadata view; original native reply is authoritative"
    return rows, schema


class ESAPublicSourceArchive(c.ESAPublicAPArchive):
    """Same established public request cache/hold contract for exact source rows."""
    def query(self, sql, label="finite-source-packet", *, max_wait=None):
        match = c.SQL.fullmatch(sql)
        if match is None:
            raise ValueError("ESA_source_scope_not_authorized")
        scope = match.group(1).lower(), match.group(2).lower()
        is_hip = scope in c.HIP_NATIVE_SCOPES
        is_neighbourhood = scope in c.ESA_ID_EVIDENCE_SCOPES
        if (not is_hip and not is_neighbourhood and (scope[1] != "source_id" or scope[0] not in SCOPES
                or SCOPES[scope[0]][1] != c.ESA_PROVIDER)):
            raise ValueError("ESA_source_scope_not_authorized")
        self.table, self.column = scope
        self.ids = [token.strip() for token in match.group(3).split(",")]
        if (not 1 <= len(self.ids) <= 25 or len(set(self.ids)) != len(self.ids)
                or any(aip.exact_id(sid) != sid for sid in self.ids)):
            raise ValueError("ESA_exact_ID_scope_required")
        if self.table == "gaiadr3.astrophysical_parameters":
            return super().query(sql, label, max_wait=max_wait)
        self.key = c._query_key(sql, c.ESA_PROVIDER)
        lock = self.root / "request-locks" / (self.key + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise aip.AIPPending("esa_sync_existing_request_owner") from None
            try:
                return self._source_query_owned(sql, label)
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _source_query_owned(self, sql, label):
        journal, receipt_path = self._journal_path(), self._receipt_path()
        request = {"url": c.ESA_SYNC, "method": "POST", "params": c._esa_params(sql)}
        cached = receipt_path.is_file()
        if cached:
            original = json.loads(c._read(c._pin(receipt_path)))
            if original.get("status") != "downloaded":
                raise aip.AIPUnavailable("esa_sync_previous_failed_response_retained")
        elif journal.exists():
            raise aip.AIPPending("esa_sync_uncertain_prior_submission")
        else:
            aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": c.ESA_PROVIDER,
                                 "request_key": self.key, "request": request,
                                 "submission_status": "submitting", "started_utc": aip.utc()})
        try:
            raw, receipt = self.archive.request(label, c.ESA_SYNC, c._esa_params(sql), method="POST")
        except Exception:
            if receipt_path.is_file():
                aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": c.ESA_PROVIDER,
                                     "request_key": self.key, "request": request,
                                     "submission_status": "response_retained", "updated_utc": aip.utc(),
                                     "original_http_receipt": c._pin(receipt_path)})
                raise aip.AIPUnavailable("esa_sync_failed_response_retained") from None
            raise aip.AIPPending("esa_sync_submission_outcome_unknown") from None
        receipt = dict(receipt, receipt_sha256=c._pin(receipt["receipt"])["sha256"])
        if not journal.exists() or not cached:
            aip.atomic(journal, {"schema": "gaia-ESA-sync-submission-hold-v1", "provider": c.ESA_PROVIDER,
                                 "request_key": self.key, "request": request,
                                 "submission_status": "response_retained", "updated_utc": aip.utc(),
                                 "reused_existing_response": cached,
                                 "original_http_receipt": c._pin(receipt_path)})
        try:
            rows, schema = esa_catalogue.read_catalogue_votable(raw, self.table.split(".", 1)[1])
        except Exception:
            raise aip.AIPUnavailable("invalid_retained_ESA_source_votable") from None
        schema.update(provider=c.ESA_PROVIDER, source_service=c.ESA_SYNC, source_snapshot=receipt["path"],
                      source_sha256=receipt["sha256"], query=sql, query_sha256=aip.sha(sql.encode()),
                      retrieval_receipt=receipt, label=label)
        is_hip = (self.table, self.column) in c.HIP_NATIVE_SCOPES
        is_neighbourhood = (self.table, self.column) in c.ESA_ID_EVIDENCE_SCOPES
        namespace = (c.HIP_NATIVE_SCOPES[(self.table, self.column)] if is_hip else
                     c.ESA_ID_EVIDENCE_SCOPES[(self.table, self.column)] if is_neighbourhood else SCOPES[self.table][0])
        job = {"key": self.key, "table": self.table, "namespace": namespace,
               "provider": c.ESA_PROVIDER, "column": self.column, "ids": self.ids,
               "query": sql, "query_sha256": aip.sha(sql.encode())}
        if is_hip or is_neighbourhood:
            c.validate_result(job, schema)
        else:
            validate_result(job, schema)
        return rows, schema


# The same durable source-only adapter also supports the two exact HIP-native
# predicates explicitly authorized by the finite ID-recovery packet.
ESAPublicCatalogueArchive = ESAPublicSourceArchive


def _publish(root, planned, state):
    check_current(planned)
    records = []
    for original in planned["records"]:
        record = dict(original)
        record["status"] = record.pop("reservation")
        progress = state["jobs"].get(record["job_key"], {})
        if record["job_key"]:
            record["status"] = progress.get("status", "planned")
            if progress.get("status") == "complete":
                record["status"] = progress["source_status"][record["source_id"]]
                record["result"] = progress["result"]
        records.append(record)
    manifest = {"schema": "gaia-source-only-packet-manifest-v1", "updated_utc": aip.utc(),
                "request_input": state["scope_evidence"]["request_input"],
                "source_owner_pins": state["scope_evidence"], "records": records,
                "scientific_adoption": False, "active_EMPRESScurrent_writes": False}
    aip.atomic(root / "manifest-current.json", manifest)
    return manifest


def run(config, packet_path, authorized_sha, *, root, cache_index=None, blocked=None,
        budget_seconds=300, follow=False, client_factories=None):
    """Acquire missing finite jobs once; resume pending exact jobs without retries.

    ``client_factories`` is an optional provider→factory map for focused tests.
    An operation's packet/reservation plan is immutable across resumes.
    """
    import sys
    if not isinstance(budget_seconds, (int, float)) or not 1 <= budget_seconds <= 3600:
        raise ValueError("bounded_budget_required")
    for name in ("empress_source", "astroemperor_source"):
        if config.get(name) and str(config[name]) not in sys.path:
            sys.path.insert(0, str(config[name]))
    planned = plan(packet_path, authorized_sha, cache_index=cache_index, blocked=blocked)
    root = Path(root).resolve()
    aip_root = Path(config["archive_root"]) / "_manager/downloads/local/aip"
    deadline, attempted = time.monotonic() + budget_seconds, set()
    with c._locked(root):
        path = root / "operation-state.json"
        state = json.loads(path.read_text()) if path.exists() else {"jobs": {}}
        signature = aip.sha(aip.canonical(planned))
        if state.get("plan_sha256", signature) != signature:
            raise ValueError("persisted_packet_scope_changed")
        state["plan_sha256"] = signature
        state["scope_evidence"] = c._retained(config, {"request_input": planned["request_input"],
                                                      "current_pins": planned["current_pins"],
                                                      "owner": planned["owner"]})
        for job in planned["jobs"]:
            progress = state["jobs"].get(job["key"], {})
            if progress.get("status") == "complete":
                saved = json.loads(c._read(progress["result"]))
                validate_result(job, saved["metadata"])
        while time.monotonic() < deadline:
            ready = [job for job in planned["jobs"]
                     if state["jobs"].get(job["key"], {}).get("status") not in {"complete", "error"}
                     and state["jobs"].get(job["key"], {}).get("next_poll_unix", 0) <= time.time()
                     and (follow or job["key"] not in attempted)]
            if not ready:
                if not follow or not any(item.get("status") == "pending" for item in state["jobs"].values()):
                    break
                time.sleep(min(1, max(0, deadline - time.monotonic())))
                continue
            job = ready[0]
            attempted.add(job["key"])
            check_current(planned)
            remaining = max(1, min(30, deadline - time.monotonic()))
            provider = job["provider"]
            cache_root = aip_root if provider == c.AIP_PROVIDER else Path(config["esa_catalogue_cache_root"])
            factory = (client_factories or {}).get(provider) or (
                aip_catalogue.AIPArchive if provider == c.AIP_PROVIDER else ESAPublicSourceArchive)
            client = factory(cache_root, config.get("aip_token_file"), max_wait=remaining, result_transfer_seconds=remaining)
            progress = None
            try:
                _, metadata = client.query(job["query"], "finite-source-packet", max_wait=remaining)
                rows, schema = validate_result(job, metadata)
                check_current(planned)
                retained = c._retained(config, metadata)
                result = {"schema": "gaia-source-only-packet-result-v1", "request": job,
                          "request_input": state["scope_evidence"]["request_input"],
                          "metadata": retained, "schema_metadata": schema, "rows": rows,
                          "row_mapping_zero_based": {sid: [i for i, row in enumerate(rows) if str(row["source_id"]) == sid] for sid in job["ids"]},
                          "native_raw": {key: retained["retrieval_receipt"][key] for key in ("path", "sha256", "bytes")},
                          "parsed_view_qualification": "Derived JSON can represent native NaN and null as None; original native bytes, schema and decoded masks remain available",
                          "scientific_adoption": False}
                temporary = root / "batch-results" / (job["key"] + ".json")
                aip.atomic(temporary, result)
                pin = downloads._archive_object(config, temporary)
                present = {str(row["source_id"]) for row in rows}
                progress = {"status": "complete", "result": pin,
                            "source_status": {sid: "data" if sid in present else "confirmed_empty" for sid in job["ids"]}}
            except aip.AIPPending as exc:
                progress = {"status": "pending", "classification": str(exc) if re.fullmatch(r"[a-z0-9_]+", str(exc)) else "provider_pending",
                            "phase": exc.phase, "job_url": exc.job_url, "next_poll_unix": time.time() + 30}
            except Exception as exc:
                progress = {"status": "error", "error_class": type(exc).__name__,
                            "classification": str(exc) if re.fullmatch(r"[a-zA-Z0-9_]+", str(exc)) else "provider_or_validation_failure"}
                state_path = aip_root / "jobs" / (job["key"] + ".json")
                if provider == c.AIP_PROVIDER and state_path.is_file():
                    saved = json.loads(state_path.read_text())
                    if saved.get("submission_status") in {"submitting", "outcome_unknown"}:
                        progress.update(status="pending", classification="owned_submission_recovery_pending", next_poll_unix=time.time() + 30)
            finally:
                if progress is not None:
                    try:
                        if hasattr(client, "evidence_checkpoint"):
                            progress["provider_checkpoint"] = c._retained(config, client.evidence_checkpoint())
                        elif provider == c.AIP_PROVIDER:
                            saved_path = aip_root / "jobs" / (job["key"] + ".json")
                            if saved_path.is_file():
                                progress["provider_checkpoint"] = c._retained(config, {"state": c._pin(saved_path), "evidence": json.loads(saved_path.read_text())})
                    except Exception as exc:
                        progress["checkpoint_error_class"] = type(exc).__name__
                client.close()
            state["jobs"][job["key"]] = progress
            aip.atomic(path, state)
            _publish(root, planned, state)
        aip.atomic(path, state)
        return _publish(root, planned, state)
