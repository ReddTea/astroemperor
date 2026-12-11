"""Authenticated Gaia@AIP TAP and DR4 Data Delivery, with resumable UWS jobs.

Official protocol: https://gaia.aip.de/cms/services/data-delivery-service/
Tokens are read from a private file and sent only to https://gaia.aip.de.
Every original response and immutable receipt remains under the supplied root.
"""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import warnings
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET

ORIGIN = "https://gaia.aip.de"
TAP = ORIGIN + "/tap"
DELIVERY = ORIGIN + "/uws/data-delivery"
PRODUCTS = {"EPOCH_ASTROMETRY": "epoch_astrometry", "EPOCH_PHOTOMETRY": "epoch_photometry"}
DOCUMENTATION = [ORIGIN + "/cms/services/scripted-access/", ORIGIN + "/cms/services/data-delivery-service/"]


class AIPUnavailable(RuntimeError):
    """A sanitized failure classification; never contains response text."""


class AIPPending(AIPUnavailable):
    """An existing/uncertain UWS request must retain its exact source ownership."""
    pending = True
    provider_pending = True

    def __init__(self, classification="uws_job_pending", *, job_url=None, phase="UNKNOWN"):
        super().__init__(classification)
        self.job_url = secure_url(job_url) if job_url else None
        self.phase = phase


class AIPNotSubmitted(AIPPending):
    """A local preflight prevented any network submission."""
    network_attempted = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".aip-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def exact_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value) or int(value) > 2**63 - 1:
        raise ValueError("Exact positive int64 source identifier required")
    return value


def secure_url(value, *, base=ORIGIN):
    """Reject redirects, credentials, or token forwarding to another origin."""
    absolute = urljoin(base, str(value))
    parsed = urlsplit(absolute)
    if (parsed.scheme != "https" or parsed.hostname != "gaia.aip.de" or parsed.port not in (None, 443)
            or parsed.username is not None or parsed.password is not None or parsed.fragment):
        raise AIPUnavailable("untrusted_aip_url")
    return absolute


def read_token(path):
    path = Path(path)
    stat = path.stat()
    if path.is_symlink() or not path.is_file() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise AIPUnavailable("token_file_must_be_private_and_owned")
    if not 1 <= stat.st_size <= 4096:
        raise AIPUnavailable("invalid_token_file")
    token = path.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,256}", token):
        raise AIPUnavailable("invalid_token_format")
    return token


def read_aip_votable(raw):
    """Read unchanged AIP values; record valid non-VOUnit unit spellings.

    AIP emits spellings such as ``1 / um`` and ``pix / s`` from its published
    schema. They are valid Astropy units but not VOUnit lexical forms. Only
    these semantic unit warnings are admitted; structural warnings, external
    streams, duplicate fields, inexact IDs and TAP ERROR/OVERFLOW still fail.
    """
    from io import BytesIO
    from astropy.io.votable import parse_single_table
    from astropy.io.votable.exceptions import W50
    from astropy.units import Unit, UnitsWarning
    from empress.gaia_bulk import _safe, exact_id as native_id
    document = ET.fromstring(raw)
    for info in document.findall(".//{*}INFO"):
        if info.get("name", "").upper() == "QUERY_STATUS" and info.get("value", "").upper() in {"ERROR", "OVERFLOW"}:
            raise ValueError("AIP TAP response reports ERROR/OVERFLOW")
    tables = document.findall(".//{*}TABLE")
    if len(tables) != 1 or any(any(key.rsplit("}", 1)[-1] == "href" for key in node.attrib) for node in document.findall(".//{*}STREAM")):
        raise ValueError("AIP response must contain one self-contained table")
    fields = [{"name": element.get("name") or element.get("ID"), "column_name": element.get("name") or element.get("ID"),
               "datatype": element.get("datatype"), "arraysize": element.get("arraysize"),
               "unit": element.get("unit", ""), "ref": element.get("ref")}
              for element in document.findall(".//{*}FIELD")]
    names = [field["name"] for field in fields]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("AIP fields must have unique names")
    identifiers = {"source_id", "dr3_source_id", "parent_source_id", "solution_id", "transit_id"}
    if any(field["name"] in identifiers and field["datatype"] != "long" for field in fields):
        raise ValueError("AIP identifiers must retain exact int64 storage")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        table = parse_single_table(BytesIO(raw), verify="warn").to_table(use_names_over_ids=True)
    accepted = []
    units = {field["unit"] for field in fields}
    for warning in captured:
        match = re.search(r"Invalid unit string '([^']+)'", str(warning.message))
        unit = match[1] if match else None
        if isinstance(warning.message, UnitsWarning) and "'Angstrom'" in str(warning.message) and "Angstrom" in units:
            unit = "Angstrom"
        if not isinstance(warning.message, (W50, UnitsWarning)) or unit not in units:
            raise ValueError("AIP VOTable has an unapproved structural/parser warning")
        if unit != "log(cm.s**-2)":
            try:
                Unit(unit)
            except (ValueError, TypeError):
                raise ValueError("AIP unit declaration has no verified interpretation") from None
        accepted.append({"category": warning.category.__name__, "native_unit": unit,
                         "handling": "Native spelling and values preserved; semantic unit parsed without conversion"})
    rows = []
    for record in table:
        row = {name: _safe(record[name]) for name in table.colnames}
        for name in identifiers & row.keys():
            if row[name] is not None:
                row[name] = native_id(row[name])
        rows.append(row)
    return rows, {"columns": fields, "timesys": [dict(node.attrib) for node in document.findall(".//{*}TIMESYS")],
                  "params": [dict(node.attrib) for node in document.findall(".//{*}PARAM")],
                  "rows": len(rows), "parser_warnings": accepted, "server_response_unchanged": True}


def _phase(raw):
    value = raw.decode(errors="replace").strip()
    if value.startswith("<"):
        try:
            value = ET.fromstring(raw).text.strip()
        except (ET.ParseError, AttributeError):
            raise AIPUnavailable("invalid_uws_phase") from None
    if value not in {"PENDING", "QUEUED", "EXECUTING", "COMPLETED", "ERROR", "ABORTED", "HELD", "SUSPENDED", "UNKNOWN"}:
        raise AIPUnavailable("invalid_uws_phase")
    return value


def _timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError()
        return parsed
    except (TypeError, ValueError):
        raise AIPUnavailable("invalid_uws_timestamp") from None


def _job_refs(raw, endpoint):
    try:
        document = ET.fromstring(raw)
    except ET.ParseError:
        raise AIPUnavailable("invalid_owned_job_listing") from None
    if document.tag.rsplit("}", 1)[-1] != "jobs":
        raise AIPUnavailable("invalid_owned_job_listing")
    refs = []
    for node in document:
        if node.tag.rsplit("}", 1)[-1] != "jobref":
            raise AIPUnavailable("incomplete_owned_job_listing")
        url = secure_url(node.get("{http://www.w3.org/1999/xlink}href") or node.get("href") or
                         (endpoint.rstrip("/") + "/" + str(node.get("id"))))
        if not re.fullmatch(re.escape(endpoint.rstrip("/")) + r"/[A-Za-z0-9._~-]+", url):
            raise AIPUnavailable("owned_job_ref_outside_service")
        created = next((child.text for child in node if child.tag.rsplit("}", 1)[-1] == "creationTime"), None)
        refs.append({"url": url, "created_utc": created})
    if len({ref["url"] for ref in refs}) != len(refs):
        raise AIPUnavailable("duplicate_owned_job_ref")
    return refs


def _job_document(raw, url):
    try:
        document = ET.fromstring(raw)
    except ET.ParseError:
        raise AIPUnavailable("invalid_owned_job_document") from None
    if document.tag.rsplit("}", 1)[-1] != "job":
        raise AIPUnavailable("invalid_owned_job_document")
    values = {node.tag.rsplit("}", 1)[-1]: node.text for node in document}
    if values.get("jobId") != url.rstrip("/").rsplit("/", 1)[-1] or not values.get("ownerId"):
        raise AIPUnavailable("owned_job_identity_missing")
    _timestamp(values.get("creationTime"))
    phase = _phase(str(values.get("phase", "UNKNOWN")).encode())
    params = {}
    for node in document.findall(".//{*}parameter"):
        name = str(node.get("id", "")).lower()
        if not name or name in params:
            raise AIPUnavailable("ambiguous_owned_job_parameters")
        params[name] = node.text or ""
    return {"owner_sha256": sha(values["ownerId"].encode()), "created_utc": values["creationTime"],
            "phase": phase, "parameters": params}


def _parameters_match(endpoint, expected, actual, *, allow_missing_dds_table_name=False):
    expected = {key.lower(): str(value) for key, value in expected.items()}
    if endpoint == TAP + "/async":
        if not expected.get("query") or actual.get("query") != expected["query"]:
            return False
        if actual.get("request") != expected.get("request", "doQuery"):
            return False
        if expected.get("lang", "ADQL").upper() != "ADQL" or actual.get("query_language", "").lower() not in {"adql", "adql-2.0", "adql-2.1"}:
            return False
        # AIP does not retain FORMAT in its public job parameters. Only the
        # supported VOTable request is recoverable, and the result is parsed
        # strictly before it can be used or filed.
        return expected.get("format", "votable").lower() == "votable" and set(expected) <= {"query", "request", "lang", "format"}
    if endpoint == DELIVERY:
        if set(expected) != {"job_id", "table_name"} or actual.get("job_id") != expected["job_id"]:
            return False
        if actual.get("table_name") == expected["table_name"]:
            return True
        return allow_missing_dds_table_name and "table_name" not in actual and actual.get("request") == "doQuery"
    return False


def _checked_evidence(pin):
    path = Path(pin["path"])
    if path.is_symlink() or not path.is_file():
        raise AIPUnavailable("recovery_evidence_missing")
    raw = path.read_bytes()
    if sha(raw) != pin["sha256"]:
        raise AIPUnavailable("recovery_evidence_checksum_changed")
    return raw


def validate_creation_evidence(creation, endpoint, expected_params, *, expected_job_url=None, allow_missing_dds_table_name=False):
    """Replay a real POST receipt or separately proven owned-job adoption."""
    endpoint = secure_url(endpoint)
    if creation.get("schema") != "gaia-aip-owned-job-adoption-v2":
        request = creation.get("request", {})
        params = request.get("params", {})
        if (creation.get("http_status") not in (200, 201, 302, 303) or request.get("method") != "POST"
                or request.get("url") != endpoint or any(params.get(key) != value for key, value in expected_params.items())):
            raise AIPUnavailable("exact_creation_post_not_proven")
        return True
    params, url = creation.get("params", {}), secure_url(creation.get("job_url"))
    if (creation.get("endpoint") != endpoint or any(params.get(key) != value for key, value in expected_params.items())
            or expected_job_url is not None and url != secure_url(expected_job_url)
            or creation.get("identity_sha256") != sha(canonical({"endpoint": endpoint, "params": params}))):
        raise AIPUnavailable("recovered_creation_scope_changed")
    def response(raw_key, receipt_key, expected_url):
        raw = _checked_evidence(creation[raw_key])
        receipt = json.loads(_checked_evidence(creation[receipt_key]))
        if (receipt.get("http_status") != 200 or receipt.get("request", {}).get("method") != "GET"
                or receipt.get("request", {}).get("url") != expected_url or receipt.get("sha256") != sha(raw)):
            raise AIPUnavailable("owned_recovery_response_not_proven")
        return raw
    refs = _job_refs(response("listing_raw", "listing_receipt", endpoint), endpoint)
    matches = [ref for ref in refs if ref["url"] == url]
    if len(matches) != 1:
        raise AIPUnavailable("recovered_job_not_in_owned_listing")
    document = _job_document(response("document_raw", "document_receipt", url), url)
    if (not _parameters_match(endpoint, params, document["parameters"], allow_missing_dds_table_name=allow_missing_dds_table_name)
            or abs((_timestamp(document["created_utc"]) - _timestamp(creation["submission_started_utc"])).total_seconds()) > 120
            or document["owner_sha256"] != creation.get("owner_sha256") or creation.get("match_count") != 1):
        raise AIPUnavailable("owned_job_exact_parameters_or_time_not_proven")
    if creation.get("owner_reference_raw"):
        reference_url = secure_url(creation["owner_reference_url"])
        reference = _job_document(response("owner_reference_raw", "owner_reference_receipt", reference_url), reference_url)
        if reference["owner_sha256"] != document["owner_sha256"]:
            raise AIPUnavailable("recovered_job_owner_differs")
    possible = {ref["url"] for ref in refs if ref["created_utc"] is None or
        abs((_timestamp(ref["created_utc"]) - _timestamp(creation["submission_started_utc"])).total_seconds()) <= 120}
    inspections = creation.get("inspections", [])
    if {item.get("url") for item in inspections} != possible or len(inspections) != len(possible):
        raise AIPUnavailable("owned_job_uniqueness_not_proven")
    exact = []
    for item in inspections:
        inspected_raw = _checked_evidence(item["raw"])
        inspected_receipt = json.loads(_checked_evidence(item["receipt"]))
        if (inspected_receipt.get("http_status") != 200 or inspected_receipt.get("request", {}).get("method") != "GET"
                or inspected_receipt.get("request", {}).get("url") != item["url"]
                or inspected_receipt.get("sha256") != sha(inspected_raw)):
            raise AIPUnavailable("owned_job_inspection_not_proven")
        candidate = _job_document(inspected_raw, item["url"])
        if (abs((_timestamp(candidate["created_utc"]) - _timestamp(creation["submission_started_utc"])).total_seconds()) <= 120
                and _parameters_match(endpoint, params, candidate["parameters"], allow_missing_dds_table_name=allow_missing_dds_table_name)):
            exact.append(item["url"])
    if exact != [url]:
        raise AIPUnavailable("owned_job_adoption_ambiguous")
    if creation.get("submission_attempt_receipt"):
        attempt = json.loads(_checked_evidence(creation["submission_attempt_receipt"]))
        if attempt.get("request") != {"method": "POST", "url": endpoint, "params": params}:
            raise AIPUnavailable("original_submission_attempt_scope_changed")
    return True


class AIPArchive:
    def __init__(self, root, token_file, *, timeout=(15, 45), max_wait=180, max_bytes=512 * 1024**2, result_transfer_seconds=180, session=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout, self.max_wait, self.max_bytes = timeout, max_wait, max_bytes
        if not 1 <= max_wait <= 3600 or not 1 <= max_bytes <= 2 * 1024**3 or not 1 <= result_transfer_seconds <= 1800:
            raise ValueError("AIP requests require finite time and byte limits")
        self._token = read_token(token_file)
        if session is None:
            import requests

            class OriginSession(requests.Session):
                def request(self, method, url, **kwargs):
                    secure_url(url)
                    kwargs["allow_redirects"] = False
                    return super().request(method, url, **kwargs)

                def close(self):
                    self.headers.pop("Authorization", None)
                    super().close()

            session = OriginSession()
            session.trust_env = False
        self.session = session
        self.session.headers["Authorization"] = "Token " + self._token
        self.authentication_status = "token_submitted_unverified"
        self.authenticated = False
        self._deadline = None
        self._transfer_deadline = None
        self.result_transfer_seconds = result_transfer_seconds

    def close(self):
        self.session.headers.pop("Authorization", None)
        self.session.close()
        self._token = ""

    def _request(self, method, url, params=None):
        url = secure_url(url)
        if self._token in url or any(self._token in str(value) for value in (params or {}).values()):
            raise AIPUnavailable("credential_in_request_metadata")
        request = {"method": method, "url": url, "params": params or {}}
        directory = self.root / "raw" / sha(canonical(request))
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / (stamp + ".response")
        remaining = self._deadline - time.monotonic() if self._deadline is not None else sum(self.timeout)
        if remaining <= 0:
            raise AIPNotSubmitted("request_deadline_no_network")
        timeout = (min(self.timeout[0], max(.01, remaining / 2)), min(self.timeout[1], max(.01, remaining / 2)))
        receipt = {"schema": "gaia-aip-http-receipt-v1", "provider": "gaia_aip", "request": request,
                   "requested_utc": utc(), "authorization_recorded": False, "status": "requesting"}
        response = None
        try:
            kwargs = {"params" if method == "GET" else "data": params or {}}
            response = self.session.request(method, url, timeout=timeout, stream=True, allow_redirects=False, **kwargs)
            status = int(response.status_code)
            content = []
            total = 0
            for chunk in response.iter_content(1024**2):
                if self._deadline is not None and time.monotonic() >= self._deadline:
                    raise AIPUnavailable("response_absolute_deadline")
                total += len(chunk)
                if total > self.max_bytes:
                    raise AIPUnavailable("response_byte_limit")
                content.append(chunk)
            raw = b"".join(content)
            if self._token.encode() in raw:
                receipt.update(status="withheld_secret_reflection", http_status=status, bytes=total)
                raise AIPUnavailable("response_contains_private_token")
            location = response.headers.get("Location")
            if location:
                if self._token in location:
                    raise AIPUnavailable("response_location_contains_private_token")
                location = secure_url(location, base=url)
            path.write_bytes(raw)
            os.chmod(path, 0o600)
            receipt.update(status="downloaded" if 200 <= status < 400 else "http_error", http_status=status,
                           content_type=response.headers.get("Content-Type"), location=location,
                           path=str(path), sha256=sha(raw), bytes=total, completed_utc=utc())
        except Exception as error:
            receipt.update(status="failed" if receipt["status"] == "requesting" else receipt["status"],
                           error_class=type(error).__name__)
            raw = None
            failure = error if isinstance(error, AIPUnavailable) else AIPUnavailable("transport_failure")
        else:
            failure = None
        finally:
            if response is not None:
                response.close()
        receipt_path = directory / (stamp + ".receipt.json")
        atomic(receipt_path, receipt)
        receipt = dict(receipt, receipt=str(receipt_path), receipt_sha256=sha(receipt_path.read_bytes()))
        if failure is not None:
            error = AIPUnavailable(str(failure))
            error.network_attempted = True
            error.receipt_pin = self._pin(receipt_path)
            raise error from None
        if receipt["http_status"] >= 400:
            error = AIPUnavailable("http_" + str(receipt["http_status"]))
            error.network_attempted = True
            error.receipt_pin = self._pin(receipt_path)
            raise error
        return raw, receipt

    def _pin(self, path):
        path = Path(path)
        raw = path.read_bytes()
        return {"path": str(path), "sha256": sha(raw), "bytes": len(raw)}

    def _preflight(self):
        if self._deadline is not None and self._deadline <= time.monotonic():
            raise AIPNotSubmitted("request_deadline_no_network")

    @contextmanager
    def _completed_transfer_budget(self):
        previous = self._deadline
        self._deadline = min(self._transfer_deadline or previous or float("inf"), time.monotonic() + self.result_transfer_seconds)
        try:
            yield
        finally:
            self._deadline = previous

    def _observe_owned_job(self, url):
        """Cache immutable owner/creation/parameters; phase is refreshed later."""
        url = secure_url(url)
        destination = self.root / "jobs" / "observations" / (sha(url.encode()) + ".json")
        if destination.exists():
            try:
                saved = json.loads(destination.read_text())
                raw = _checked_evidence(saved["raw"])
                receipt_raw = _checked_evidence(saved["receipt"])
                receipt = json.loads(receipt_raw)
                if (saved.get("url") != url or receipt.get("http_status") != 200
                        or receipt.get("request", {}).get("url") != url or receipt.get("request", {}).get("method") != "GET"
                        or receipt.get("sha256") != sha(raw)):
                    raise AIPUnavailable("owned_observation_scope_changed")
                return raw, receipt, saved["receipt"]
            except (OSError, ValueError, KeyError, AIPUnavailable):
                # Administrative cache corruption never provides evidence.
                # A fresh read of this same existing job can replace it.
                pass
        raw, receipt = self._request("GET", url)
        _job_document(raw, url)
        saved = {"url": url, "raw": self._pin(receipt["path"]), "receipt": self._pin(receipt["receipt"]),
                 "observed_utc": utc(), "scope": "Immutable UWS owner, creation time and submitted parameters; phase must be refreshed"}
        atomic(destination, saved)
        return raw, receipt, saved["receipt"]

    def recover_existing_job(self, endpoint, params, state):
        """Read owned UWS jobs and adopt one exact, time-bounded lost POST.

        This function performs GETs only. The caller holds the request lock;
        absent or ambiguous matches never authorize another POST by themselves.
        """
        endpoint = secure_url(endpoint)
        started = _timestamp(state["submission_started_utc"])
        try:
            raw, listing = self._request("GET", endpoint)
            refs = _job_refs(raw, endpoint)
            possible = [ref for ref in refs if ref["created_utc"] is None or
                abs((_timestamp(ref["created_utc"]) - started).total_seconds()) <= 120]
            if len(possible) > 1024:
                raise AIPPending("owned_job_recovery_window_too_large")
            inspections, exact = [], []
            for ref in sorted(possible, key=lambda row: row["url"]):
                content, receipt, receipt_pin = self._observe_owned_job(ref["url"])
                document = _job_document(content, ref["url"])
                inspection = {"url": ref["url"], "raw": self._pin(receipt["path"]), "receipt": receipt_pin}
                inspections.append(inspection)
                if (abs((_timestamp(document["created_utc"]) - started).total_seconds()) <= 120
                        and _parameters_match(endpoint, params, document["parameters"], allow_missing_dds_table_name=endpoint == DELIVERY)):
                    exact.append((ref["url"], document, receipt, receipt_pin))
        except AIPUnavailable as error:
            if isinstance(error, AIPPending):
                raise
            raise AIPPending("uws_submission_outcome_unknown_recovery_pending") from None
        evidence = {"listing_raw": self._pin(listing["path"]), "listing_receipt": self._pin(listing["receipt"]),
                    "inspections": inspections, "submission_started_utc": state["submission_started_utc"],
                    "endpoint": endpoint, "params": params, "match_count": len(exact), "observed_utc": utc()}
        if len(exact) != 1:
            if exact:
                raise AIPPending("owned_job_recovery_ambiguous")
            return {"status": "no_match", "evidence": evidence}
        url, document, receipt, receipt_pin = exact[0]
        adoption = dict(evidence, schema="gaia-aip-owned-job-adoption-v2", job_url=url,
            identity_sha256=sha(canonical({"endpoint": endpoint, "params": params})),
            document_raw=self._pin(receipt["path"]), document_receipt=receipt_pin,
            owner_sha256=document["owner_sha256"], owner_match_basis="authenticated_owned_job_listing",
            format_policy="AIP omits FORMAT; only strict self-contained VOTable results can be consumed",
            original_post_receipt_available=False)
        if endpoint == DELIVERY and "table_name" not in document["parameters"]:
            adoption["product_binding"] = "deferred_until_native_result_schema_validation"
        if state.get("submission_attempt_receipt"):
            adoption["submission_attempt_receipt"] = state["submission_attempt_receipt"]
        # An acknowledged local job supplies an additional account binding.
        for path in sorted((self.root / "jobs").glob("*.json")):
            other = json.loads(path.read_text())
            creation = other.get("creation", {})
            if not other.get("url") or creation.get("http_status") not in (200, 201, 302, 303):
                continue
            try:
                content, reference_receipt, reference_pin = self._observe_owned_job(secure_url(other["url"]))
                reference = _job_document(content, other["url"])
            except AIPUnavailable:
                raise AIPPending("owned_job_owner_reference_pending") from None
            if reference["owner_sha256"] != document["owner_sha256"]:
                raise AIPPending("owned_job_owner_mismatch")
            adoption.update(owner_reference_url=other["url"], owner_reference_raw=self._pin(reference_receipt["path"]),
                            owner_reference_receipt=reference_pin)
            break
        validate_creation_evidence(adoption, endpoint, params, expected_job_url=url, allow_missing_dds_table_name=endpoint == DELIVERY)
        destination = self.root / "jobs" / "recoveries" / (sha(canonical(adoption)) + ".json")
        atomic(destination, adoption)
        creation = dict(adoption, receipt=str(destination), receipt_sha256=sha(destination.read_bytes()))
        return {"status": "adopted", "url": url, "creation": creation, "phase": document["phase"],
                "created_utc": document["created_utc"], "submission_status": "recovered_owned_job"}

    def _legacy_no_network(self, endpoint, params, state, recovery):
        """Migrate only a caught old preflight failure, never a crashed POST."""
        if (state.get("submission_status") != "outcome_unknown" or recovery.get("status") != "no_match"
                or state.get("network_attempted") is not None or state.get("submission_implementation_sha256") is not None):
            return None
        request = {"method": "POST", "url": endpoint, "params": params}
        directory = self.root / "raw" / sha(canonical(request))
        started = _timestamp(state["submission_started_utc"])
        for path in directory.glob("*.receipt.json"):
            try:
                receipt = json.loads(path.read_text())
                when = _timestamp(receipt["requested_utc"])
            except (KeyError, ValueError, AIPUnavailable):
                return None
            if receipt.get("request") == request and abs((when - started).total_seconds()) <= 120:
                return None
        proof = {"schema": "gaia-aip-legacy-preflight-recovery-v1", "identity": state["identity"],
            "prior_status": "outcome_unknown", "submission_started_utc": state["submission_started_utc"],
            "network_attempt_receipts_in_window": 0, "owned_recovery": recovery["evidence"],
            "approved_legacy_source_sha256": "2bcb51c7cf73c95d4480e913fa6ad1149640402cbd325b3e5ab810b23ae37649",
            "control_flow_basis": "Only caught AIPUnavailable writes outcome_unknown; every reached network call persists a receipt; deadline preflight does not. A process crash leaves submitting.",
            "recovered_utc": utc()}
        destination = self.root / "jobs" / "recoveries" / (sha(canonical(proof)) + ".json")
        atomic(destination, proof)
        return self._pin(destination)

    def _job(self, endpoint, params, *, max_wait=None):
        endpoint = secure_url(endpoint)
        identity = {"endpoint": endpoint, "params": params}
        key = sha(canonical(identity))
        state_path = self.root / "jobs" / (key + ".json")
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with (state_path.parent / (key + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AIPPending("uws_job_owned_by_another_process") from None
            state = json.loads(state_path.read_text()) if state_path.exists() else {"identity": identity, "polls": []}
            if state.get("identity") != identity:
                raise AIPUnavailable("persisted_job_scope_changed")
            if state.get("url") and state.get("creation", {}).get("schema") == "gaia-aip-owned-job-adoption-v1":
                with self._completed_transfer_budget():
                    recovery = self.recover_existing_job(endpoint, params, state)
                if recovery.get("url") != state["url"]:
                    raise AIPPending("manual_adoption_upgrade_not_proven")
                prior = state["creation"]
                state.update({key: value for key, value in recovery.items() if key != "status"})
                state["prior_manual_adoption"] = prior
                if state.get("result"):
                    result = dict(state["result"])
                    result["async_job"] = dict(result.get("async_job", {}), url=state["url"], creation=state["creation"])
                    result["creation_evidence_upgraded"] = True
                    state["result"] = result
                atomic(state_path, state)
            if not state.get("url"):
                if state.get("submission_status") in {"submitting", "outcome_unknown"}:
                    with self._completed_transfer_budget():
                        recovery = self.recover_existing_job(endpoint, params, state)
                    if recovery["status"] == "adopted":
                        state.update({key: value for key, value in recovery.items() if key != "status"})
                        atomic(state_path, state)
                    else:
                        migration = self._legacy_no_network(endpoint, params, state, recovery)
                        if migration:
                            state.update(submission_status="not_submitted", preflight_migration=migration, updated_utc=utc())
                            atomic(state_path, state)
                            raise AIPNotSubmitted("legacy_preflight_recovered_retry_pending")
                        raise AIPPending("uws_submission_outcome_unknown")
            if not state.get("url"):
                self._preflight()
                state.update(submission_status="submitting", submission_started_utc=utc(),
                             submission_implementation_sha256=sha(Path(__file__).read_bytes()))
                atomic(state_path, state)
                try:
                    raw, creation = self._request("POST", endpoint, params)
                except AIPNotSubmitted:
                    state.update(submission_status="not_submitted", submission_error="request_deadline_no_network", updated_utc=utc())
                    atomic(state_path, state)
                    raise
                except AIPUnavailable as error:
                    definitive = re.fullmatch(r"http_4[0-9][0-9]", str(error))
                    state["submission_status"] = "rejected_http" if definitive else "outcome_unknown"
                    state.update(submission_error=str(error), network_attempted=getattr(error, "network_attempted", True))
                    if getattr(error, "receipt_pin", None):
                        state["submission_attempt_receipt"] = error.receipt_pin
                    atomic(state_path, state)
                    if not definitive:
                        raise AIPPending("uws_submission_outcome_unknown") from None
                    raise
                job_url = creation.get("location")
                if not job_url:
                    try:
                        document = ET.fromstring(raw)
                        job_id = next(element.text for element in document.iter() if element.tag.rsplit("}", 1)[-1] == "jobId")
                        job_url = endpoint.rstrip("/") + "/" + job_id
                    except (ET.ParseError, StopIteration, TypeError):
                        raise AIPUnavailable("job_creation_has_no_official_location") from None
                state.update(url=secure_url(job_url), creation=creation, created_utc=utc(), phase="PENDING", submission_status="acknowledged")
                atomic(state_path, state)
                self.authenticated = True
                self.authentication_status = "authenticated_uws_job_created"
            url = secure_url(state["url"])
            if state.get("result"):
                result = dict(state["result"])
                # Early probe versions included a mutable administrative
                # checkpoint pin. It is not acquisition evidence; actual
                # creation/run/poll/result receipts remain immutable.
                administrative = result.get("job_state")
                if administrative and (not Path(administrative["path"]).is_file()
                        or sha(Path(administrative["path"]).read_bytes()) != administrative["sha256"]):
                    result.pop("job_state")
                    result["legacy_administrative_pin_discarded"] = True
                path = Path(result["path"])
                if path.is_file() and sha(path.read_bytes()) == result["sha256"]:
                    return path.read_bytes(), result, state
                raise AIPUnavailable("retained_job_result_checksum_changed")
            if state.get("phase") in {"ERROR", "ABORTED"}:
                raise AIPUnavailable("uws_job_" + state["phase"].lower())
            if not state.get("run_submitted"):
                try:
                    raw, observed = self._request("GET", url + "/phase")
                except AIPUnavailable:
                    raise AIPPending("uws_start_phase_observation_pending", job_url=url, phase=state.get("phase", "UNKNOWN")) from None
                phase = _phase(raw)
                state["polls"].append(observed)
                state.update(phase=phase, updated_utc=utc())
                atomic(state_path, state)
                if phase in {"QUEUED", "EXECUTING", "COMPLETED", "ERROR", "ABORTED"}:
                    state.update(run_submitted=True, run={"status": "server_phase_proves_prior_start", "phase": phase, "observation": observed})
                elif phase == "PENDING":
                    try:
                        raw, run = self._request("POST", url + "/phase", {"PHASE": "RUN"})
                    except AIPUnavailable:
                        # A RUN acknowledgement can be lost after execution
                        # already began. Observe the existing job before any
                        # retry; never create another job or blindly RUN again.
                        try:
                            raw, observed = self._request("GET", url + "/phase")
                            phase = _phase(raw)
                        except AIPUnavailable:
                            raise AIPPending("uws_start_acknowledgement_pending", job_url=url, phase=state.get("phase", "UNKNOWN")) from None
                        state["polls"].append(observed)
                        state.update(phase=phase, updated_utc=utc())
                        if phase in {"QUEUED", "EXECUTING", "COMPLETED", "ERROR", "ABORTED"}:
                            state.update(run_submitted=True, run={"status": "server_phase_proves_prior_start", "phase": phase, "observation": observed})
                        atomic(state_path, state)
                        if not state.get("run_submitted"):
                            raise AIPPending("uws_start_acknowledgement_pending", job_url=url, phase=phase) from None
                    else:
                        state.update(run_submitted=True, run=run)
                else:
                    raise AIPPending("uws_job_not_startable_yet", job_url=url, phase=phase)
                atomic(state_path, state)
            end = min(self._deadline or float("inf"), time.monotonic() + (max_wait or self.max_wait))
            while time.monotonic() < end:
                try:
                    raw, poll = self._request("GET", url + "/phase")
                except AIPUnavailable:
                    raise AIPPending("uws_monitor_temporarily_unavailable", job_url=url, phase=state.get("phase", "UNKNOWN")) from None
                phase = _phase(raw)
                state["polls"].append(poll)
                state.update(phase=phase, updated_utc=utc())
                atomic(state_path, state)
                if phase in {"ERROR", "ABORTED"}:
                    raise AIPUnavailable("uws_job_" + phase.lower())
                if phase == "COMPLETED":
                    break
                time.sleep(min(3, max(0, end - time.monotonic())))
            else:
                raise AIPPending("uws_job_pending_saved_for_resume", job_url=url, phase=state.get("phase", "UNKNOWN"))
            with self._completed_transfer_budget():
                try:
                    raw, listing = self._request("GET", url + "/results")
                except AIPUnavailable:
                    raise AIPPending("uws_result_listing_pending", job_url=url, phase="COMPLETED") from None
                try:
                    document = ET.fromstring(raw)
                    results = [element for element in document.iter() if element.tag.rsplit("}", 1)[-1] == "result"]
                    result = next((element for element in results if element.get("id") == "result"), results[0])
                    href = result.get("{http://www.w3.org/1999/xlink}href") or result.get("href")
                    if not href:
                        raise ValueError()
                    result_url = secure_url(href, base=url + "/results")
                except (ET.ParseError, IndexError, ValueError):
                    raise AIPUnavailable("uws_result_reference_missing") from None
                for _ in range(4):
                    try:
                        raw, fetched = self._request("GET", result_url)
                    except AIPUnavailable:
                        raise AIPPending("uws_result_transfer_pending", job_url=url, phase="COMPLETED") from None
                    if fetched.get("location"):
                        result_url = secure_url(fetched["location"])
                        continue
                    break
                else:
                    raise AIPUnavailable("result_redirect_limit")
            state_raw = state_path.read_bytes()
            snapshot = state_path.parent / "snapshots" / (sha(state_raw) + ".json")
            if not snapshot.exists():
                atomic(snapshot, json.loads(state_raw))
            fetched = dict(fetched, async_job={"url": url, "creation": state["creation"], "run": state["run"],
                "polls": state["polls"], "result_listing": listing}, job_state=self._pin(snapshot))
            state.update(result=fetched, phase="COMPLETED", updated_utc=utc())
            atomic(state_path, state)
            return raw, fetched, state

    def query(self, sql, label="query", *, max_wait=None):
        previous = self._deadline
        previous_transfer = self._transfer_deadline
        if previous_transfer is None:
            self._transfer_deadline = previous or float("inf")
        self._deadline = min(previous or float("inf"), time.monotonic() + (max_wait or self.max_wait))
        try:
            raw, receipt, state = self._job(TAP + "/async", {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable", "QUERY": sql}, max_wait=max_wait)
            try:
                rows, metadata = read_aip_votable(raw)
            except Exception:
                raise AIPUnavailable("invalid_tap_votable") from None
            metadata.update(provider="gaia_aip", source_service=TAP, source_snapshot=receipt["path"], source_sha256=receipt["sha256"],
                query=sql, query_sha256=sha(sql.encode()), retrieval_receipt=receipt, async_job=receipt["async_job"], label=label)
            return rows, metadata
        finally:
            self._deadline = previous
            self._transfer_deadline = previous_transfer

    def query_exact_ids(self, ids, table="all_source_flags"):
        ids = sorted({exact_id(value) for value in ids}, key=int)
        if not 1 <= len(ids) <= 1000 or not re.fullmatch(r"[a-z][a-z0-9_]*", table):
            raise ValueError("AIP query needs 1..1000 exact IDs and a Gaia table name")
        return self.query("SELECT * FROM gaiadr4." + table + " WHERE source_id IN (" + ",".join(ids) + ")", table)

    def retrieve_epochs(self, ids, product="EPOCH_ASTROMETRY", *, max_wait=None):
        ids = sorted({exact_id(value) for value in ids}, key=int)
        if not 1 <= len(ids) <= 1000 or product not in PRODUCTS:
            raise ValueError("AIP epoch retrieval requires 1..1000 exact IDs and a supported product")
        previous = self._deadline
        previous_transfer = self._transfer_deadline
        if previous_transfer is None:
            self._transfer_deadline = previous or float("inf")
        self._deadline = min(previous or float("inf"), time.monotonic() + (max_wait or self.max_wait))
        try:
            sql = "SELECT source_id FROM gaiadr4.all_source_flags WHERE source_id IN (" + ",".join(ids) + ")"
            rows, query = self.query(sql, "delivery-source-ids", max_wait=max_wait)
            if {exact_id(str(row["source_id"])) for row in rows} != set(ids):
                raise AIPUnavailable("delivery_source_query_does_not_cover_exact_ids")
            job_id = query["async_job"]["url"].rstrip("/").rsplit("/", 1)[-1]
            raw, receipt, state = self._job(DELIVERY, {"job_id": job_id, "table_name": PRODUCTS[product]}, max_wait=max_wait)
            return raw, dict(receipt, provider="gaia_aip", release="Gaia DR4", product=product, requested_source_ids=ids,
                source_query=query, retained_original=True, native_validation="not_yet_verified")
        finally:
            self._deadline = previous
            self._transfer_deadline = previous_transfer

    def epochs(self, ids, product):
        return self.retrieve_epochs(ids, product)

    def probe(self):
        raw, receipt = self._request("GET", TAP + "/capabilities")
        try:
            root = ET.fromstring(raw)
            standards = sorted({element.get("standardID") for element in root.iter() if element.get("standardID")})
        except ET.ParseError:
            standards = []
        return {"provider": "gaia_aip", "official_documentation": DOCUMENTATION, "capabilities": receipt,
                "standards": standards, "token_status": self.authentication_status, "native_epoch_verified": False}
