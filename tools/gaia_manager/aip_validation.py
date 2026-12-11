"""Explicit AIP-original -> consumer VOTable derivation and proof validation.

The original DDS VOTable is retained byte for byte. Added release/TIMESYS and
unit spelling changes are derived annotations sourced to pinned official docs;
they are never represented as native metadata in the original AIP response.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

try:
    from .aip import AIPUnavailable, ORIGIN, PRODUCTS, atomic, canonical, exact_id, read_aip_votable, secure_url, sha, validate_creation_evidence
except ImportError:  # Standalone deployed download worker.
    from aip import AIPUnavailable, ORIGIN, PRODUCTS, atomic, canonical, exact_id, read_aip_votable, secure_url, sha, validate_creation_evidence

DOCUMENTS = {
    "aip_release": "https://gaia.aip.de/cms/data/gdr4/",
    "aip_astrometry": "https://gaia.aip.de/metadata/gaiadr4/epoch_astrometry/",
    "esa_astrometry": "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html",
    "esa_photometry": "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_photometry/ssec_dm_epoch_photometry.html",
}
_DATA = OrderedDict()
_HASH = {}
_CONTRACT = set()


def begin_validation_pass():
    _DATA.clear()
    _HASH.clear()
    _CONTRACT.clear()


def pin(path):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    return {"path": str(path), "sha256": sha(raw), "bytes": len(raw)}


def checked(value):
    path = Path(value["path"])
    if path.is_symlink() or not path.is_file():
        raise ValueError("AIP proof pin is not a regular file")
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, value["sha256"])
    if key not in _HASH:
        if sha(path.read_bytes()) != value["sha256"]:
            raise ValueError("AIP proof pin checksum differs")
        _HASH[key] = True
    return path


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, value):
        self.parts.append(value)


def _text(raw):
    parser = _Text()
    parser.feed(raw.decode(errors="strict"))
    return " ".join(" ".join(parser.parts).split())


def _contract(contract_pin, documents=None):
    path = checked(contract_pin)
    value = json.loads(path.read_text())
    if value.get("schema") != "gaia-aip-documented-epoch-contract-v1":
        raise ValueError("Unsupported AIP epoch contract")
    if value.get("release") != "Gaia DR4" or value.get("time_scale") != "TCB" or value.get("time_origin_jd") != 2455197.5:
        raise ValueError("AIP declared clock differs from the documented contract")
    supplied = documents or contract_pin.get("documents") or {}
    retained, paths = {}, {}
    for label, url in DOCUMENTS.items():
        expected = value["documents"][label]
        item = supplied.get(label) or dict(expected, path=str(path.parent / expected["path"]))
        if item["sha256"] != expected["sha256"] or expected.get("url") != url:
            raise ValueError("AIP clock documentation identity differs")
        actual = checked(item)
        retained[label] = {"path": str(actual.resolve()), "sha256": item["sha256"], "bytes": actual.stat().st_size, "url": url}
        paths[label] = actual
    signature = (contract_pin["sha256"], tuple((label, item["sha256"]) for label, item in sorted(retained.items())))
    if signature in _CONTRACT:
        return value, retained
    text = {label: _text(path.read_bytes()) for label, path in paths.items()}
    if not ("Gaia DR4" in text["aip_release"] and "identical to that distributed by the Gaia Archive at ESAC" in text["aip_release"]):
        raise ValueError("Official AIP final-DR4 equivalence evidence is absent")
    if not ("obs_time_tcb" in text["esa_astrometry"] and "nanoseconds since J2010.0" in text["esa_astrometry"]
            and "TCB" in text["esa_astrometry"] and "AF4" in text["esa_astrometry"]):
        raise ValueError("Published astrometry TCB/J2010/AF4 clock evidence is absent")
    if not ("obs_time_tcb" in text["aip_astrometry"] and "ns" in text["aip_astrometry"]
            and "TCB" in text["aip_astrometry"] and "Data Delivery Service" in text["aip_astrometry"]):
        raise ValueError("AIP official astrometry field contract is absent")
    compact = re.sub(r"\s+", "", text["esa_photometry"])
    if not ("g_obs_time" in compact and "bp_obs_time" in compact and "rp_obs_time" in compact
            and "BarycentricJD" in compact and "TCB" in compact and "2455197.5" in compact):
        raise ValueError("Published barycentric photometry clock evidence is absent")
    _CONTRACT.add(signature)
    return value, retained


def ensure_contract(root, archive=None):
    """Fetch public official documentation once, using no authentication."""
    import requests
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "contract.json"
    if not path.exists():
        documents = {}
        session = requests.Session()
        session.trust_env = False
        try:
            for label, url in DOCUMENTS.items():
                target = root / (label + ".html")
                # This independent public session has no AIP token or cookies.
                response = session.get(url, timeout=(15, 45), allow_redirects=False)
                if response.status_code != 200 or len(response.content) > 2 * 1024**2:
                    raise AIPUnavailable("official_clock_documentation_unavailable")
                target.write_bytes(response.content)
                documents[label] = dict(pin(target), path=target.name, url=url)
        finally:
            session.close()
        atomic(path, {"schema": "gaia-aip-documented-epoch-contract-v1", "documents": documents,
            "release": "Gaia DR4", "time_scale": "TCB", "time_origin_jd": 2455197.5,
            "origin_derivation": "J2010.0 = JD 2451545.0 + (2010-2000)*365.25 = JD 2455197.5; explicit photometry JD offset independently agrees",
            "native_time_units": {"EPOCH_ASTROMETRY": "ns", "EPOCH_PHOTOMETRY": "d"},
            "astrometry_correction": "Native scalar AF4 barycentric correction retained separately; no numerical time transformation here"})
    value = pin(path)
    _, documents = _contract(value)
    return dict(value, documents=documents)


def export_contract(source_pin, destination_root):
    """Copy the complete public proof closure without a token or private job."""
    value, documents = _contract(source_pin)
    destination = Path(destination_root)
    destination.mkdir(parents=True, exist_ok=True)
    for label, item in documents.items():
        target = destination / value["documents"][label]["path"]
        raw = checked(item).read_bytes()
        if target.exists() and target.read_bytes() != raw:
            raise ValueError("Immutable exported AIP clock document differs")
        if not target.exists():
            target.write_bytes(raw)
    path = destination / "contract.json"
    raw = checked(source_pin).read_bytes()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Immutable exported AIP contract differs")
    if not path.exists():
        path.write_bytes(raw)
    result = pin(path)
    _, copied = _contract(result)
    return dict(result, documents=copied)


def _dataset(raw):
    key = sha(raw)
    if key in _DATA:
        _DATA.move_to_end(key)
        return _DATA[key]
    document = ET.fromstring(raw)
    for node in document.findall(".//{*}TIMESYS"):
        if node.get("timescale") and node.get("timescale").upper() != "TCB":
            raise ValueError("AIP native clock contradicts the documented TCB contract")
        if node.get("timeorigin") and float(node.get("timeorigin")) != 2455197.5:
            raise ValueError("AIP native origin contradicts the documented J2010 contract")
    if any(node.get("value") != "Gaia DR4" for node in document.findall(".//{*}PARAM") if node.get("name", "").lower() == "release"):
        raise ValueError("AIP native release contradicts the requested final DR4 table")
    tables = document.findall(".//{*}TABLE")
    if len(tables) != 1 or any(node.get("value", "").upper() in {"ERROR", "OVERFLOW"}
            for node in document.findall(".//{*}INFO") if node.get("name", "").upper() == "QUERY_STATUS"):
        raise ValueError("AIP delivery must contain one successful table")
    table = tables[0]
    fields = table.findall("{*}FIELD")
    names = [node.get("name") or node.get("ID") for node in fields]
    if len(names) != len(set(names)) or "source_id" not in names or "transit_id" not in names:
        raise ValueError("AIP delivery lacks unique exact source/transit fields")
    for name in ("source_id", "transit_id", "solution_id"):
        if name in names and fields[names.index(name)].get("datatype") != "long":
            raise ValueError("AIP native identifiers lost int64 storage")
    data = table.find("{*}DATA/{*}TABLEDATA")
    if data is None:
        raise ValueError("Unobserved AIP delivery encoding; original retained, no implicit conversion")
    rows, groups, seen = list(data), {}, set()
    source_column, transit_column = names.index("source_id"), names.index("transit_id")
    for index, row in enumerate(rows):
        cells = list(row)
        if len(cells) != len(names):
            raise ValueError("AIP native row width differs from schema")
        sid = exact_id((cells[source_column].text or "").strip())
        transit = exact_id((cells[transit_column].text or "").strip())
        if (sid, transit) in seen:
            raise ValueError("AIP delivery repeats a source/transit pair")
        seen.add((sid, transit))
        groups.setdefault(sid, []).append(index)
    result = (document, table, fields, names, rows, groups)
    _DATA[key] = result
    # One original multi-source XML dataset only. This prevents 500 copies or
    # parses of a 100 MB delivery, and bounds memory on 4 GB download workers.
    while len(_DATA) > 1:
        _DATA.popitem(last=False)
    return result


def _consumer(raw, sid, product, dataset=None):
    from astropy.units import Unit
    original, table, fields, names, rows, groups = dataset or _dataset(raw)
    indices = groups[sid]
    namespace = original.tag.split("}", 1)[0] + "}" if "}" in original.tag else ""
    if namespace:
        ET.register_namespace("", namespace[1:-1])
    selected = {id(rows[index]) for index in indices}

    def copy_node(node):
        if node.tag.rsplit("}", 1)[-1] == "TABLEDATA":
            result = ET.Element(node.tag, dict(node.attrib))
            result.extend(deepcopy(child) for child in node if id(child) in selected)
            return result
        result = ET.Element(node.tag, dict(node.attrib))
        result.text, result.tail = node.text, node.tail
        result.extend(copy_node(child) for child in node)
        return result

    derived = copy_node(original)
    derived.set("version", "1.4")
    resource = derived.find(".//{*}RESOURCE")
    if resource is None:
        raise ValueError("AIP VOTable has no RESOURCE")
    timesys = ET.Element(namespace + "TIMESYS", {"ID": "aip_documented_time", "timescale": "TCB",
        "timeorigin": "2455197.5", "refposition": "TOPOCENTER" if product == "EPOCH_ASTROMETRY" else "BARYCENTER"})
    resource.insert(0, timesys)
    derived_table = derived.find(".//{*}TABLE")
    derived_table.insert(0, ET.Element(namespace + "PARAM", {"name": "release", "datatype": "char", "arraysize": "8", "value": "Gaia DR4"}))
    changes = []
    for field in derived_table.findall("{*}FIELD"):
        name = field.get("name") or field.get("ID")
        unit = field.get("unit")
        if unit and unit != "log(cm.s**-2)":
            try:
                replacement = Unit(unit).to_string("vounit")
            except ValueError:
                if Unit(unit) != Unit("electron / s"):
                    raise
                # Electron count is an observed Gaia native custom unit, not
                # a VOUnit base. Preserve AIP's exact spelling and let the
                # scoped reader verify its semantic electron/second meaning.
                replacement = unit
            if replacement != unit:
                field.set("unit", replacement)
                changes.append({"field": name, "attribute": "unit", "original": unit, "derived": replacement,
                                "numerical_values_converted": False})
        if name in ({"obs_time_tcb", "obs_time_bary_corr"} if product == "EPOCH_ASTROMETRY" else {"g_obs_time", "bp_obs_time", "rp_obs_time"}):
            field.set("ref", "aip_documented_time")
    return ET.tostring(derived, encoding="utf-8", xml_declaration=True), indices, changes


def _equal_rows(original, consumer, sid, indices, dataset=None):
    from astropy.units import Unit
    document, table, fields, names, rows, groups = dataset or _dataset(original)
    if indices != groups[sid]:
        raise ValueError("AIP derived source selection indices differ")
    derived = ET.fromstring(consumer)
    derived_fields = derived.findall(".//{*}FIELD")
    if [node.get("name") or node.get("ID") for node in derived_fields] != names:
        raise ValueError("AIP derived consumer reordered fields")
    if any(left.get("datatype") != right.get("datatype") or left.get("arraysize") != right.get("arraysize") for left, right in zip(fields, derived_fields)):
        raise ValueError("AIP derived consumer changed storage types/shapes")
    for left, right in zip(fields, derived_fields):
        before, after = left.get("unit", ""), right.get("unit", "")
        if before != after and Unit(before) != Unit(after):
            raise ValueError("AIP consumer unit changed scale or physical meaning")
    actual = derived.findall(".//{*}TABLEDATA/{*}TR")
    signatures = lambda records: [[(cell.attrib, cell.text) for cell in row] for row in records]
    if signatures(actual) != signatures([rows[index] for index in indices]):
        raise ValueError("AIP derived consumer changed native measurements or masks")


def _receipt_pins(receipt):
    if isinstance(receipt, list):
        for item in receipt:
            yield from _receipt_pins(item)
    elif isinstance(receipt, dict):
        if isinstance(receipt.get("path"), str) and receipt.get("sha256"):
            yield {key: receipt[key] for key in ("path", "sha256")}
        if isinstance(receipt.get("receipt"), str) and receipt.get("receipt_sha256"):
            yield {"path": receipt["receipt"], "sha256": receipt["receipt_sha256"]}
        for key, item in receipt.items():
            if key != "job_state" and isinstance(item, (dict, list)):
                yield from _receipt_pins(item)


def prepare_delivery(root, raw, receipt, ids, product, contract_pin):
    if product not in PRODUCTS:
        raise ValueError("Unsupported AIP epoch product")
    def without_checkpoints(value):
        if isinstance(value, list):
            return [without_checkpoints(item) for item in value]
        if isinstance(value, dict):
            return {key: without_checkpoints(item) for key, item in value.items() if key != "job_state"}
        return value
    receipt = without_checkpoints(receipt)
    ids = sorted({exact_id(value) for value in ids}, key=int)
    _, documents = _contract(contract_pin)
    if (receipt.get("provider") != "gaia_aip" or receipt.get("product") != product or receipt.get("release") != "Gaia DR4"
            or receipt.get("requested_source_ids") != ids or receipt.get("sha256") != sha(raw)):
        raise ValueError("AIP delivery receipt differs from exact requested product/sources")
    creation = receipt["async_job"]["creation"]
    dataset = _dataset(raw)
    names = set(dataset[3])
    required = ({"obs_time_tcb", "scan_pos_angle", "centroid_pos_al", "used_by_agis_al"} if product == "EPOCH_ASTROMETRY"
                else {"g_obs_time", "bp_obs_time", "rp_obs_time", "g_flux", "bp_flux", "rp_flux"})
    forbidden = {"g_obs_time"} if product == "EPOCH_ASTROMETRY" else {"obs_time_tcb"}
    if not required <= names or names & forbidden:
        raise ValueError("AIP native result does not prove its requested epoch product")
    source_job = receipt.get("source_query", {}).get("async_job", {}).get("url")
    expected = {"table_name": PRODUCTS[product]}
    if source_job:
        expected["job_id"] = source_job.rstrip("/").rsplit("/", 1)[-1]
    validate_creation_evidence(creation, ORIGIN + "/uws/data-delivery", expected,
        expected_job_url=receipt["async_job"].get("url"), allow_missing_dds_table_name=True)
    evidence = list(_receipt_pins(receipt))
    for item in evidence:
        checked(item)
    delivery_checksum = receipt["sha256"]
    returned = set(dataset[-1])
    if not returned or not returned <= set(ids):
        raise ValueError("AIP native delivery contains unrequested or no sources")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for sid in sorted(returned, key=int):
        content, indices, changes = _consumer(None, sid, product, dataset)
        folder = root / sid / product.lower()
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / (sha(content) + ".vot")
        if not output.exists():
            output.write_bytes(content)
        metadata = {"provider": "gaia_aip", "source_id": sid, "product": product, "release": "Gaia DR4",
            "sha256": sha(content), "raw_delivery_sha256": delivery_checksum, "row_indices": indices,
            "source_response_unchanged": True, "consumer_is_explicit_derivative": True,
            "native_timesys_present": bool(dataset[0].findall(".//{*}TIMESYS")),
            "derived_annotations": {"release": "Gaia DR4", "time_scale": "TCB", "time_origin_jd": 2455197.5,
                                    "source": "Pinned official ESA data model plus AIP identical-content release statement"},
            "field_changes": changes, "measurements_or_masks_changed": False, "physical_time_conversion_performed": False,
            "identity_promoted": False, "scientific_fit_performed": False, "scientific_ready": False}
        metadata_path = output.with_suffix(".metadata.json")
        atomic(metadata_path, metadata)
        artifact = {"provider": "gaia_aip", "source": pin(output), "metadata": pin(metadata_path),
            "raw_delivery": {key: receipt[key] for key in ("path", "sha256", "bytes")},
            "contract": {key: contract_pin[key] for key in ("path", "sha256")}, "contract_documents": documents,
            "evidence_pins": evidence, "exact_request_source_ids": ids,
            "retrieval_receipt": receipt, "consumer_is_explicit_derivative": True}
        validate_artifact({"state_root": str(root)}, artifact, sid, product)
        artifacts[sid] = artifact
    return artifacts


def validate_artifact(config, artifact, sid, product):
    from empress.gaia_bulk import _time_system_status
    from astroemperor.astrometry.joint_gaia import load_gaia_dr4
    if artifact.get("provider") != "gaia_aip" or sid not in artifact.get("exact_request_source_ids", []):
        raise ValueError("AIP artifact scope differs")
    source = checked(artifact["source"])
    metadata_path = checked(artifact["metadata"])
    delivery = checked(artifact["raw_delivery"])
    _contract(artifact["contract"], artifact.get("contract_documents"))
    for item in artifact.get("evidence_pins", []):
        checked(item)
    metadata_raw = metadata_path.read_bytes()
    metadata = json.loads(metadata_raw)
    if (metadata.get("source_id") != sid or metadata.get("product") != product
            or metadata.get("sha256") != artifact["source"]["sha256"]
            or metadata.get("raw_delivery_sha256") != artifact["raw_delivery"]["sha256"]
            or metadata.get("measurements_or_masks_changed") is not False):
        raise ValueError("AIP consumer derivation metadata differs")
    try:
        from . import aip
    except ImportError:
        import aip
    from astroemperor.astrometry import gaia_iad
    code = [pin(__file__), pin(aip.__file__), pin(load_gaia_dr4.__code__.co_filename), pin(gaia_iad.__file__)]
    cache_key = sha(canonical({"source": artifact["source"]["sha256"], "metadata": artifact["metadata"]["sha256"],
        "delivery": artifact["raw_delivery"]["sha256"], "contract": artifact["contract"]["sha256"],
        "source_id": sid, "product": product, "code": [{"sha256": item["sha256"]} for item in code]}))
    cache_path = Path(config["state_root"]) / "aip-native-validation" / (cache_key + ".json")
    raw = source.read_bytes()
    if cache_path.exists():
        saved = json.loads(cache_path.read_text())
        validation, decoder = saved["native_validation"], saved["decoder"]
        if (saved.get("key") != cache_key or validation.get("source_id") != sid or validation.get("product") != product
                or validation.get("raw_sha256") != artifact["source"]["sha256"] or validation.get("validation_status") != "verified_raw_contract"
                or product == "EPOCH_ASTROMETRY" and (decoder.get("status") != "passed" or decoder.get("source_id") != sid)):
            raise ValueError("AIP retained validation proof differs from exact inputs")
    else:
        dataset = _DATA.get(artifact["raw_delivery"]["sha256"])
        if dataset is None:
            dataset = _dataset(delivery.read_bytes())
        _equal_rows(None, raw, sid, metadata["row_indices"], dataset)
        rows, native = read_aip_votable(raw)
        if not rows or {str(row["source_id"]) for row in rows} != {sid}:
            raise ValueError("AIP derived consumer does not contain exactly one requested source")
        releases = [item.get("value") for item in native["params"] if item.get("name", "").lower() == "release"]
        time_fields = ["obs_time_tcb"] if product == "EPOCH_ASTROMETRY" else [band + "_obs_time" for band in ("g", "bp", "rp")]
        if not releases or set(releases) != {"Gaia DR4"} or _time_system_status(native, time_fields, barycentric=product == "EPOCH_PHOTOMETRY") != "verified_native_tcb_origin":
            raise ValueError("AIP derived annotations differ from the pinned release/clock contract")
        if product == "EPOCH_ASTROMETRY":
            required = {"obs_time_tcb": ("long", "ns"), "obs_time_bary_corr": ("float", "ns"),
                        "scan_pos_angle": ("double", "deg"), "centroid_pos_al": ("double", "mas"),
                        "centroid_pos_error_al": ("float", "mas"), "parallax_factor_al": ("float", "")}
            columns = {field["name"]: field for field in native["columns"]}
            if any((columns.get(name, {}).get("datatype"), columns.get(name, {}).get("unit", "")) != contract for name, contract in required.items()):
                raise ValueError("AIP astrometry units/storage differ from published contract")
            for row in rows:
                if any(not isinstance(row[name], list) or len(row[name]) != 10 for name in ("obs_time_tcb", "scan_pos_angle", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al")):
                    raise ValueError("AIP astrometry lost native ten-slot CCD arrays")
            data = load_gaia_dr4(source, expected_source_id=sid)
            decoder = {"status": "passed", "source_id": sid, "accepted_ccds": len(data.observed),
                       "processing": data.metadata["processing"], "provenance": data.provenance, "inference_run": False}
        else:
            from astropy import units as u
            columns = {field["name"]: field for field in native["columns"]}
            for name in ("source_id", "solution_id", "transit_id"):
                if columns.get(name, {}).get("datatype") != "long":
                    raise ValueError("AIP photometry identifiers lost int64 storage")
            if columns.get("g_n_obs", {}).get("datatype") != "int":
                raise ValueError("AIP photometry observation count changed storage")
            for band in ("g", "bp", "rp"):
                clock = columns.get(band + "_obs_time", {})
                if clock.get("datatype") != "double" or clock.get("unit") not in {"d", "day"}:
                    raise ValueError("AIP photometry clock units differ")
                for suffix in ("_flux", "_flux_error"):
                    field = columns.get(band + suffix, {})
                    if field.get("datatype") != "float" or u.Unit(field.get("unit", "")) != u.electron / u.s:
                        raise ValueError("AIP native photometry flux units/storage differ")
                if columns.get(band + "_mag", {}).get("datatype") != "float" or columns.get(band + "_mag", {}).get("unit") != "mag":
                    raise ValueError("AIP native photometry magnitude units/storage differ")
            for row in rows:
                if row.get("g_n_obs") is not None and not 0 <= row["g_n_obs"] <= 9:
                    raise ValueError("AIP native photometry observation count is outside 0..9")
                for name, count in (("phot_ccd_proc_flags", 12), ("xp_ccd_info_flags", 2)):
                    if columns.get(name, {}).get("datatype") not in {"short", "int", "unsignedByte"} or row.get(name) is not None and (not isinstance(row[name], list) or len(row[name]) != count):
                        raise ValueError("AIP native photometry flag storage/shape differs")
            decoder = {"status": "not_applicable", "source_id": sid, "inference_run": False}
        validation = dict(native, source_id=sid, product=product, release="Gaia DR4", raw_sha256=sha(raw),
            validation_status="verified_raw_contract", release_status="verified_documented_service_scope",
            time_system_status="verified_documented_tcb_origin", validation_scope="unchanged_AIP_measurements_explicit_consumer_derivation_and_published_clock",
            original_delivery_sha256=artifact["raw_delivery"]["sha256"], consumer_is_explicit_derivative=True,
            native_metadata_not_fabricated=True, scientific_ready=False)
        atomic(cache_path, {"native_validation": validation, "decoder": decoder, "key": cache_key})
    return {"raw": raw, "metadata_raw": metadata_raw, "source": artifact["source"], "metadata_pin": artifact["metadata"],
        "raw_delivery": artifact["raw_delivery"], "archive_member": source.name, "native_validation": validation,
        "decoder": decoder, "request_coverage_scope": "request_exact_ids", "evidence_pins": artifact.get("evidence_pins", []),
        "source_qualification": {"provider": "gaia_aip", "consumer_is_explicit_derivative": True,
            "contract": artifact["contract"], "contract_documents": artifact.get("contract_documents"), "identity_promoted": False}}
