"""Isolate per-source delivery failures while retaining strict native checks.

The canonical preparer's receipt, scope, contract and consumer rules are kept
verbatim. Each source uses the unchanged strict validator; a failed source is
returned only as a failure and cannot suppress another source's valid artifact.
"""
from __future__ import annotations
import ast
import hashlib
from pathlib import Path
try:
    from . import aip_validation as native
except ImportError:
    import aip_validation as native

_RECIPE_SHA256 = 'b2705cf6fcf5ad12473f1e3c51e786b4e04040b86bfb753a54fbf84df9ad807e'

def _check_recipe():
    source = Path(native.__file__).read_text()
    node = next(item for item in ast.parse(source).body
                if isinstance(item, ast.FunctionDef) and item.name == "prepare_delivery")
    if hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest() != _RECIPE_SHA256:
        raise ValueError("Canonical AIP delivery rules changed; review source isolation adapter")

PRODUCTS = native.PRODUCTS
ORIGIN = native.ORIGIN
exact_id = native.exact_id
sha = native.sha
_contract = native._contract
_dataset = native._dataset
_consumer = native._consumer
_receipt_pins = native._receipt_pins
checked = native.checked
pin = native.pin
atomic = native.atomic
validate_creation_evidence = native.validate_creation_evidence

def prepare_delivery(root, raw, receipt, ids, product, contract_pin, *, source_errors=None):
    _check_recipe()
    source_errors = {} if source_errors is None else source_errors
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
        try:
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
            native.validate_artifact({"state_root": str(root)}, artifact, sid, product)
            artifacts[sid] = artifact
        except Exception as error:
            source_errors[sid] = {"classification": "native_source_validation_failed", "error_class": type(error).__name__}
    return artifacts
