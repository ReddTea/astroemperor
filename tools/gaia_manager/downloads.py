"""Gaia acquisition ownership and verified, self-contained ReddBank filing.

Credentials never enter assignments. Failed requests remain pending, and only
verified bytes retained below ``archive_root`` count as completed downloads.
The historical EMPRESS native and catalogue publishers remain the validators.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

PRODUCTS = tuple("ap_rvs ap_xp gaia_source all_source_flags vari_rotation_modulation ap_emission epoch_photometry spurious_signal gaia_source_environment all_source_astrometry dr3_neighbourhood gaia_exoplanet_candidates all_source_photometry all_source_rvs epoch_astrometry".split())
EPOCHS = {"epoch_astrometry", "epoch_photometry"}
SCHEMA = "gaia-manager-filed-product-v1"
_OBJECT_CACHE = {}
_SELECTION_CACHE = {}
_NATIVE_HASH_CACHE = {}
_NATIVE_CODE_CACHE = {}


def _begin_native_pass():
    _NATIVE_HASH_CACHE.clear()
    _NATIVE_CODE_CACHE.clear()
    # AIP has an independent proof contract and must not reuse a prior pass's
    # file-stat or original-table memoization. Avoid importing it on ESA-only work.
    for name in ('tools.gaia_manager.aip_validation','aip_validation'):
        module=sys.modules.get(name)
        if module is not None:
            module.begin_validation_pass()


def _artifact_pins(value):
    if isinstance(value, list):
        for item in value:
            yield from _artifact_pins(item)
    elif isinstance(value, dict):
        if isinstance(value.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", ""))):
            yield value
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("/") and re.fullmatch(r"[0-9a-f]{64}", str(item)):
                yield {"path": key, "sha256": item}
            elif isinstance(item, (dict, list)):
                yield from _artifact_pins(item)


def _rehash_once(pin):
    path = Path(pin["path"])
    if path.is_symlink():
        raise ValueError("Pinned artifact cannot be a symlink")
    stat = path.stat()
    signature = (str(path.resolve()), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, pin["sha256"])
    if signature not in _NATIVE_HASH_CACHE:
        _pin(path, pin["sha256"])
        _NATIVE_HASH_CACHE[signature] = True


def _normalized_artifact(value):
    """Bind exact bytes/roles while allowing their verified archive copies."""
    if isinstance(value, list):
        return [_normalized_artifact(item) for item in value]
    if not isinstance(value, dict):
        return value
    if isinstance(value.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", ""))):
        return {"sha256": value["sha256"]}
    result, mapped = {}, []
    for key, item in value.items():
        if isinstance(key, str) and key.startswith("/") and re.fullmatch(r"[0-9a-f]{64}", str(item)):
            mapped.append(item)
        else:
            result[key] = _normalized_artifact(item)
    if mapped:
        result["_pinned_evidence_hashes"] = sorted(mapped)
    return result


def _native_helper_fingerprint():
    """Bind the validation closure, excluding transport, scheduling and filing."""
    import ast
    names={'_artifact_pins','_rehash_once','_normalized_artifact','_native_helper_fingerprint',
           '_native_contract','_native_cache_proof','_native_cache_result','_legacy_native_cache',
           '_validated_native','_pin','_checked_pin','digest','encoded','read'}
    tree=ast.parse(Path(__file__).read_text())
    functions={node.name:ast.dump(node,include_attributes=False) for node in tree.body
               if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names}
    if set(functions)!=names:
        raise ValueError('Native validation helper closure is incomplete')
    return digest(encoded({'schema':'gaia-manager-native-helper-closure-v2','functions':functions}))


def _native_contract(artifact):
    value={field:artifact.get(field) for field in ('source','metadata','raw_zip','exact_request_source_ids')}
    value['archive_member']=artifact.get('archive_member') or json.loads(
        Path(artifact['metadata']['path']).read_text()).get('archive_member')
    return _normalized_artifact(value)


def _native_cache_proof(cached, descriptor, artifact, sid, product, *, proof_checksum=False):
    if not isinstance(cached,dict) or cached.get('descriptor')!=descriptor:
        raise ValueError('Native cached proof descriptor differs')
    proof=cached.get('proof',{})
    if not isinstance(proof,dict):raise ValueError('Native cached proof is malformed')
    native=proof.get('native_validation',{});decoder=proof.get('decoder',{})
    if (not isinstance(native,dict) or not isinstance(decoder,dict)
            or native.get('source_id')!=sid or native.get('product')!=product
            or native.get('validation_status')!='verified_raw_contract'
            or native.get('raw_sha256')!=artifact['source']['sha256']
            or proof.get('archive_member')!=descriptor['artifact']['archive_member']
            or product=='EPOCH_ASTROMETRY' and
               (decoder.get('status')!='passed' or str(decoder.get('source_id'))!=sid)):
        raise ValueError('Native cached proof does not match its exact inputs')
    if proof_checksum and cached.get('proof_sha256')!=digest(encoded(proof)):
        raise ValueError('Native cached proof checksum differs')
    return proof


def _native_cache_result(proof, artifact, key, *, migrated=False):
    # Qualification is always freshly checked, never inherited from a decoder
    # cache whose original source location may have moved into the archive.
    evidence=[]
    for field in ('receipt','retrieval_receipt','identity','identity_proof_pins','accepted_state_pin','validator_pins','evidence_pins'):
        evidence.extend(_artifact_pins(artifact.get(field)))
    return {**proof,'raw':Path(artifact['source']['path']).read_bytes(),
        'metadata_raw':Path(artifact['metadata']['path']).read_bytes(),
        'source':artifact['source'],'metadata_pin':artifact['metadata'],'raw_zip':artifact['raw_zip'],
        'evidence_pins':evidence,'source_qualification':{name:artifact[name] for name in
            ('identity','identity_proof_pins','accepted_state_pin','origin_scope','scientific_identity_accepted',
             'scientific_ready','scientific_fit_performed','exact_request_source_ids','exact_request_source_ids_origin') if name in artifact},
        'validation_cache':{'reused':True,'key':key,'migrated':migrated}}


def _legacy_native_cache(config, descriptor, artifact, sid, product):
    """Only explicitly approved backed-up transports can authorize v1 reuse."""
    for source in config.get('native_validation_legacy_sources',[]):
        if not isinstance(source,dict) or not re.fullmatch(r'[0-9a-f]{64}',str(source.get('sha256',''))):
            raise ValueError('Legacy native cache source needs an explicit approved SHA-256 pin')
        _rehash_once(source)
        backup=Path(source['path'])
        old_transport={'path':str(Path(source.get('original_path',__file__)).resolve()),
                       'sha256':source['sha256'],'bytes':backup.stat().st_size}
        legacy={name:value for name,value in descriptor.items() if name!='native_helper_fingerprint'}
        legacy['schema']='gaia-manager-native-validation-cache-v1'
        legacy['validator_code_pins']=[*descriptor['validator_code_pins'],old_transport]
        path=Path(config['state_root'])/'native-validation'/(digest(encoded(legacy))+'.json')
        if not path.exists():continue
        if path.is_symlink():raise ValueError('Legacy native cache cannot be a symlink')
        cached=read(path)
        proof=_native_cache_proof(cached,legacy,artifact,sid,product)
        if not cached.get('validated_utc'):
            raise ValueError('Legacy native cache lacks a completed validation timestamp')
        return proof,{'schema':'gaia-manager-native-cache-migration-v1',
            'original_cache':_pin(path),'approved_transport_source':_pin(backup,source['sha256']),
            'original_descriptor_sha256':digest(encoded(legacy)),
            'original_proof_sha256':digest(encoded(proof)),
            'qualification':'Exact native source/metadata/ZIP bytes and actual decoder pins unchanged; all current evidence rehashed'}
    return None


def _validated_native(config, publisher, artifact, sid, product, bundle_cache):
    """Rehash all retained inputs, then reuse only an exact native decoder proof."""
    if artifact.get('provider')=='gaia_aip':
        try:from .aip_validation import validate_artifact
        except ImportError:
            try:from tools.gaia_manager.aip_validation import validate_artifact
            except ImportError:from aip_validation import validate_artifact
        return validate_artifact(config,artifact,sid,product)
    if 'source' not in artifact:
        artifact=dict(artifact,source={name:artifact[name] for name in ('path','sha256','bytes') if name in artifact})
    for item in _artifact_pins(artifact):_rehash_once(item)
    module_path=str(Path(publisher.__file__).resolve())
    if module_path not in _NATIVE_CODE_CACHE:
        codes=publisher._code_pins()
        for item in codes:_rehash_once(item)
        _NATIVE_CODE_CACHE[module_path]={'pins':codes,'helper':_native_helper_fingerprint()}
    code=_NATIVE_CODE_CACHE[module_path]
    for item in code['pins']:_rehash_once(item)
    descriptor={'schema':'gaia-manager-native-validation-cache-v2','source_id':sid,'product':product,
        'source_format_suffix':Path(artifact['source']['path']).suffix.lower(),
        'artifact':_native_contract(artifact),'validator_code_pins':code['pins'],
        'native_helper_fingerprint':code['helper']}
    key=digest(encoded(descriptor));path=Path(config['state_root'])/'native-validation'/(key+'.json')
    if path.exists():
        if path.is_symlink():raise ValueError('Native validation cache cannot be a symlink')
        cached=read(path)
        proof=_native_cache_proof(cached,descriptor,artifact,sid,product,proof_checksum=True)
        return _native_cache_result(proof,artifact,key)
    legacy=_legacy_native_cache(config,descriptor,artifact,sid,product)
    if legacy is not None:
        proof,migration=legacy
        atomic(path,{'descriptor':descriptor,'proof':proof,'proof_sha256':digest(encoded(proof)),
                     'validated_utc':utc(),'migration':migration})
        return _native_cache_result(proof,artifact,key,migrated=True)
    validated=publisher.validate_artifact(artifact,sid,product,bundle_cache)
    proof={field:validated[field] for field in ('native_validation','archive_member','request_coverage_scope','decoder')}
    _native_cache_proof({'descriptor':descriptor,'proof':proof},descriptor,artifact,sid,product)
    atomic(path,{'descriptor':descriptor,'proof':proof,'proof_sha256':digest(encoded(proof)),'validated_utc':utc()})
    return dict(validated,validation_cache={'reused':False,'key':key})


def utc():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".gaia-manager-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def exact_source(value):
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value) or int(value) > 2**63 - 1:
        raise ValueError("Gaia source ID must be an exact positive int64 string")
    return value


def component(value):
    if not isinstance(value, str) or value in {"", ".", ".."} or "/" in value or "\\" in value or "\x00" in value:
        raise ValueError("Unsafe target path component")
    return value


def _pin(path, expected=None, *, root=None):
    supplied = Path(path)
    path = supplied.resolve(strict=True)
    if supplied.is_symlink() or not path.is_file() or root is not None and not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact must be a regular contained file")
    raw = path.read_bytes()
    checksum = digest(raw)
    if expected is not None and checksum != expected:
        raise ValueError("Artifact checksum differs")
    return {"path": str(path), "sha256": checksum, "bytes": len(raw)}


def _checked_pin(pin, root=None):
    _pin(pin["path"], pin["sha256"], root=root)
    return Path(pin["path"]).read_bytes()


def _check_retained_pin(pin, root=None):
    """Verify shared immutable evidence once per audit, without reading twice.

    Changed stat signatures trigger a new checksum; the memo is cleared by
    _begin_native_pass before each independent audit.
    """
    path=Path(pin['path'])
    if root is not None and not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Pinned evidence escapes its archive root')
    _rehash_once(pin)
    return path


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _runtime(config):
    for key in ("empress_source", "astroemperor_source"):
        if config.get(key) and str(config[key]) not in sys.path:
            sys.path.insert(0, str(config[key]))
    return _module(Path(config["publication_root"]) / "publish_gaia_native.py", "gaia_manager_native_publisher")


def load_campaign(plan_path):
    plan = read(plan_path)
    order, targets = plan["target_order"], plan["targets"]
    if len(order) != len(set(order)) or set(order) != set(targets) or plan.get("target_count") != len(order):
        raise ValueError("Campaign roster is not exact and unique")
    if set(str(p).lower() for p in plan["requested_tables"] + plan["requested_epoch_products"]) != set(PRODUCTS):
        raise ValueError("Campaign must retain all fifteen requested Gaia products")
    for target in order:
        component(target)
        if targets[target].get("selected_source_id") is not None:
            exact_source(targets[target]["selected_source_id"])
    return plan


def _archive_object(config, source, expected=None):
    supplied = Path(source)
    if supplied.is_symlink():
        raise ValueError("Artifact must be a regular file, not a symlink")
    stat = supplied.stat()
    key = ("suffix-v2", str(Path(config["archive_root"]).resolve()), str(supplied.resolve()), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, expected)
    cached = _OBJECT_CACHE.get(key)
    if cached is not None and Path(cached["path"]).is_file():
        return dict(cached)
    pin = _pin(source, expected)
    root = Path(config["archive_root"]).resolve()
    # Scientific loaders select native VOTable versus delimited input by file
    # extension. Content addressing must preserve that dispatch contract.
    suffix = supplied.suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,12}", suffix):
        suffix = ".bin"
    destination = root / "_manager" / "objects" / pin["sha256"] / ("payload" + suffix)
    raw = Path(pin["path"]).read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _checked_pin({"path": str(destination), "sha256": pin["sha256"]}, root)
    else:
        fd, temporary = tempfile.mkstemp(prefix=".object-", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
    result = {**pin, "original_path": pin["path"], "path": str(destination)}
    _OBJECT_CACHE[key] = result
    return dict(result)


def _archive_pins(config, value):
    """Preserve pinned evidence bytes, retaining original locations as labels."""
    if isinstance(value, list):
        return [_archive_pins(config, item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _archive_pins(config, item) for key, item in value.items()}
    for key, checksum in value.items():
        if isinstance(key, str) and key.startswith("/") and re.fullmatch(r"[0-9a-f]{64}", str(checksum)):
            result.pop(key)
            copy = _archive_object(config, key, checksum)
            result[copy["path"]] = copy["sha256"]
    if isinstance(value.get("path"), str) and re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", ""))):
        result.update(_archive_object(config, value["path"], value["sha256"]))
    return result


def _record_path(config, target, product):
    return Path(config["archive_root"]) / "_manager" / "filed" / component(target) / (product + ".json")


def _write_record(config, record):
    record = dict(record, schema=SCHEMA)
    if record.get('provisional'):
        from tools.gaia_manager.acquisition import candidate_record_path
        if record.get('scientific_identity_accepted') is True:
            raise ValueError('Provisional acquisition cannot confirm a scientific identity')
        path = candidate_record_path(config,record['target'],record['source_id'],record['product'])
    else:
        path = _record_path(config, record["target"], record["product"])
    def semantic(value):
        result=dict(value)
        for field in ('filed_utc','worker_status'):
            result.pop(field,None)
        for field in ('artifact','context','selections','acquisition_binding',
                      'publication_provenance','reference_qualification'):
            if field in result:
                result[field]=_normalized_artifact(result[field])
        return result
    if path.exists():
        previous=read(path)
        if previous.get('path') and semantic(previous)==semantic(record):
            # Keep the original filing receipt and its original completion
            # timestamp when a rolling collection contains the same bytes.
            _checked_pin({'path':previous['path'],'sha256':previous['sha256']},config['archive_root'])
            return _pin(path)
    raw = encoded(record)
    history = Path(config["archive_root"]) / "_manager" / "filed-history" / (digest(raw) + ".json")
    if not history.exists():
        atomic(history, record)
    atomic(path, record)
    return _pin(path)


def file_native_sidecars(config):
    """Adopt published native bytes after revalidating their untouched ZIP."""
    _begin_native_pass()
    publisher = _runtime(config)
    plan = load_campaign(config["campaign_plan"])
    root = Path(config["archive_root"])
    cache, filed, issues = {}, 0, []
    for target, target_record in plan["targets"].items():
        sid = target_record.get("selected_source_id")
        if sid is None:
            continue
        for product in EPOCHS:
            # Latest valid generation wins; invalid later evidence never erases
            # an earlier valid file or a retained variant.
            sidecars = sorted((root / component(target) / ".gaia-provenance").glob("*/" + product.upper() + ".json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for sidecar in sidecars:
                try:
                    provenance = read(sidecar)
                    row = provenance["product"]
                    if row.get("target") != target or row.get("source_id") != sid or row.get("product") != product.upper():
                        raise ValueError("Published target/source/product differs from campaign")
                    source, metadata = row["archive_copy"], row["archive_metadata"]
                    _checked_pin(source, root)
                    _checked_pin(metadata, root)
                    artifact = dict(row.get("source_qualification", {}), source=source, metadata=metadata,
                                    raw_zip=row["raw_zip"], archive_member=row["archive_member"], evidence_pins=row.get("evidence_pins", []))
                    verified = _validated_native(config, publisher, artifact, sid, product.upper(), cache)
                    archived = _archive_pins(config, artifact)
                    _write_record(config, {"target": target, "source_id": sid, "product": product,
                        "status": "filed", "with_data": True, "path": source["path"], "sha256": source["sha256"],
                        "artifact": archived, "native_validation": verified["native_validation"],
                        "metadata": json.loads(verified["metadata_raw"]),
                        "identity_status": target_record.get("scientific_identity_status"),
                        "scientific_identity_accepted": bool(artifact.get("scientific_identity_accepted")),
                        "holds": row.get("holds", []), "source_aliases": row.get("source_aliases", [target]),
                        "reference_qualification": _archive_pins(config, row.get("reference_qualification", {})),
                        "publication_provenance": _archive_object(config, sidecar), "filed_utc": utc()})
                    filed += 1
                    break
                except Exception as exc:
                    issues.append({"target": target, "product": product, "error_class": type(exc).__name__, "reason": str(exc)[:240]})
    return {"native_filed": filed, "issues": issues}


def file_catalogue_contexts(config):
    """File checked selections and successful empty replies from the publisher."""
    _runtime(config)
    _SELECTION_CACHE.clear()
    root = Path(config["archive_root"])
    pointer_path = root / "gaia-catalogues-current.json"
    if not pointer_path.exists():
        return {"catalogue_filed": 0, "issues": []}
    pointer = read(pointer_path)
    manifest = json.loads(_checked_pin(pointer["manifest"], root))
    plan = load_campaign(config["campaign_plan"])
    count, issues = 0, []
    for target, pin in manifest["targets"].items():
        try:
            context = json.loads(_checked_pin(pin, root))
            expected = plan["targets"][target].get("selected_source_id")
            if context.get("target") != target or context.get("selected_source_id") != expected:
                raise ValueError("Catalogue context target/source differs")
        except Exception as exc:
            issues.append({"target": target, "error_class": type(exc).__name__, "reason": str(exc)[:240]})
            continue
        for product, evidence in context["products"].items():
            if product not in set(PRODUCTS) - EPOCHS or evidence.get("checked") is not True:
                continue
            try:
                # Each selection references copied immutable official response
                # proof and raw bytes. The original publisher verifies SQL and
                # successful sync/async acquisition receipts before producing it.
                selections, selected_data = [], []
                for selection in evidence.get("selections", []):
                    try:
                        selected_data.append(_validate_selection(config, product, expected, selection))
                        selections.append(selection)
                    except Exception as exc:
                        # A retained prior-DR3 relationship query is useful
                        # evidence, but cannot count as DR4 source-direction
                        # coverage. It must not hide unrelated valid products
                        # or a separately proven source-direction selection.
                        issues.append({"target": target, "product": product, "scope": "selection",
                                       "error_class": type(exc).__name__, "reason": str(exc)[:240]})
                if not selections:
                    raise ValueError("Checked catalogue product has no actual response proof")
                with_data = any(selected_data)
                _write_record(config, {"target": target, "source_id": expected, "product": product,
                    "status": "filed" if with_data else "queried_empty", "with_data": with_data,
                    "path": pin["path"], "sha256": pin["sha256"], "context": pin,
                    "selections": selections, "original_context_with_data": evidence.get("with_data"),
                    "identity_status": context.get("scientific_identity_status"), "filed_utc": utc()})
                count += 1
            except Exception as exc:
                issues.append({"target": target, "product": product, "scope": "product", "error_class": type(exc).__name__, "reason": str(exc)[:240]})
    return {"catalogue_filed": count, "issues": issues}


def _validate_selection(config, product, sid, selection):
    root = Path(config["archive_root"])
    proof_pin = selection["source_response"]
    key = (str(root.resolve()), proof_pin["path"], proof_pin["sha256"])
    # Cache within one bounded filing/audit pass. Every raw response/receipt is
    # still rehashed once per pass; hundreds of target selections need not
    # repeatedly parse the same large untouched VOTable batch.
    cached = _SELECTION_CACHE.get(key)
    proof = cached[0] if cached else json.loads(_checked_pin(proof_pin, root))
    if proof.get("product") != product or proof.get("http_status") != 200 or not proof.get("original_server_response_unchanged"):
        raise ValueError("Catalogue response proof is unverified")
    expected_column = "parent_source_id" if product == "gaia_source_environment" else "source_id"
    # DR3 relationship queries are retained as relationship evidence, but do
    # not establish that the DR4 product was requested in the source direction.
    if proof.get("column") != expected_column or selection.get("source_column") != expected_column:
        raise ValueError("Catalogue proof is not in the required DR4 source direction")
    if sid not in proof.get("requested_ids", []) or selection.get("exact_identifier") != sid:
        raise ValueError("Catalogue selection does not cover the selected exact ID")
    if digest(proof["query"].encode()) != proof.get("query_sha256"):
        raise ValueError("Catalogue SQL fingerprint differs")
    if cached:
        receipt, rows = cached[1], cached[2]
    else:
        raw = _checked_pin(proof["raw"], root)
        receipt = json.loads(_checked_pin(proof["receipt"], root))
        if proof.get('provider')=='gaia_aip':
            try:
                from .aip_catalogue import read_catalogue_votable as parse_response
            except ImportError:
                from tools.gaia_manager.aip_catalogue import read_catalogue_votable as parse_response
        else:
            try:
                from .esa_catalogue import read_catalogue_votable
            except ImportError:
                from tools.gaia_manager.esa_catalogue import read_catalogue_votable
            parse_response = lambda content: read_catalogue_votable(content, product)
        rows, _ = parse_response(raw)
    if receipt.get("http_status") != 200:
        raise ValueError("Actual catalogue request did not succeed")
    request = receipt.get("request", {})
    if request.get("url") == "https://gea.esac.esa.int/tap-server/tap/sync":
        if request.get("params", {}).get("QUERY") != proof["query"]:
            raise ValueError("Actual catalogue SQL differs")
    elif urlsplit(str(request.get('url',''))).hostname=='gaia.aip.de':
        origin=urlsplit(request['url'])
        if origin.scheme!='https' or origin.port not in (None,443) or origin.username or origin.password:
            raise ValueError('Untrusted Gaia@AIP catalogue origin')
        creation=json.loads(_checked_pin(proof['aip_creation_receipt'],root))
        if creation.get('schema')=='gaia-aip-owned-job-adoption-v2':
            evidence=dict(proof['aip_creation_evidence'])
            evidence.pop('receipt',None);evidence.pop('receipt_sha256',None)
            if _normalized_artifact(evidence)!=_normalized_artifact(creation):
                raise ValueError('AIP recovered creation differs from its original evidence')
            creation=evidence
        try:
            from .aip import validate_creation_evidence
        except ImportError:
            from tools.gaia_manager.aip import validate_creation_evidence
        result_url=str(request.get('url',''))
        if not re.fullmatch(r'https://gaia\.aip\.de/tap/async/[A-Za-z0-9._~-]+/results/result',result_url):
            raise ValueError('AIP TAP result lacks its exact official job URL')
        validate_creation_evidence(creation,'https://gaia.aip.de/tap/async',
            {'QUERY':proof['query']},expected_job_url=result_url.removesuffix('/results/result'))
    elif not re.fullmatch(r"https://gea\.esac\.esa\.int/tap-server/tap/async/[A-Za-z0-9._~-]+/results/result", str(request.get("url", ""))):
        raise ValueError("Catalogue response is not from an official Gaia TAP service")
    _SELECTION_CACHE[key] = (proof, receipt, rows)
    selected = [row for row in rows if str(row[expected_column]) == sid]
    if selected != selection.get("rows"):
        raise ValueError("Catalogue exact-source selection differs from original response")
    return bool(selected)


def _validate_availability(config, product, sid, selection):
    """Prove a native epoch product absent from an exact flags-table row.

    Only an actual, successful all_source_flags selection with one literal
    Boolean false is conclusive. Missing rows, NULL, strings and integer zero
    remain unknown and must never become unavailable epoch completions.
    """
    product = str(product).lower()
    fields = {"epoch_astrometry": "has_epoch_astrometry", "epoch_photometry": "has_epoch_photometry"}
    if product not in fields:
        raise ValueError("Native availability applies only to the two epoch products")
    if not _validate_selection(config, "all_source_flags", sid, selection):
        raise ValueError("Native availability lacks an actual exact-source flags row")
    rows = selection.get("rows", [])
    if len(rows) != 1 or rows[0].get(fields[product]) is not False:
        raise ValueError("Native unavailability requires one literal false official flag")
    return True


def _file_selection(config, spool, selection):
    """File a selected TAP row and its complete untouched response proof."""
    selection = _localize(selection, spool)
    source = selection["source_response"]
    proof = _localize(json.loads(_checked_pin(source)), spool)
    proof = _archive_pins(config, proof)
    if proof.get("original_worker_proof"):
        proof["collection_origin_proof"] = proof["original_worker_proof"]
    proof["original_worker_proof"] = _archive_object(config, source["path"], source["sha256"])
    local_proof = Path(config["archive_root"]) / "_manager" / "proofs" / (digest(encoded(proof)) + ".json")
    if not local_proof.exists():
        atomic(local_proof, proof)
    selection["source_response"] = _pin(local_proof)
    return selection


def file_existing_downloads(config, *, refresh=True, collect=True):
    """Collect cached remote artifacts, invoke established publishers, then file.

    This starts no Gaia acquisition and never changes historical worker queues.
    Existing publishers keep their own locks; source files remain untouched.
    """
    publication = Path(config["publication_root"])
    root = Path(config["state_root"])
    root.mkdir(parents=True, exist_ok=True)
    # Historical adoption precedes live spools so retained older contexts
    # cannot replace newly validated provider records or their current bindings.
    # Each legacy stage is isolated: failure must still allow live filing.
    refresh_issues, logs = [], []
    commands = []
    if refresh:
        inventory = root / "epoch-inventory.json"
        transfer = root / "epoch-transfer.json"
        args = ["--output", str(inventory), "--cache", str(root / "native-validation-cache.json"),
                "--remote-cache", str(publication / "remote-cache"), "--transfer-plan", str(transfer)]
        commands.append(("build_epoch_inventory.py", args))
        if collect:
            commands.extend([("sync_epoch_artifacts.py", ["--plan", str(transfer), "--execute"]), ("build_epoch_inventory.py", args)])
        # Native publication always validates the new exact inventory checksum.
        # Its additive EMPRESS output is a staging input, never a readiness mark.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(filter(None, [config.get("empress_source"), config.get("astroemperor_source"), os.environ.get("PYTHONPATH", "")])))
        try:
            for script, argv in commands:
                log = root / (script + ".log")
                with log.open("a") as stream:
                    result = subprocess.run([config["python"], "-B", str(publication / script), *argv], stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=1800)
                logs.append({"script": script, "returncode": result.returncode, "log": str(log)})
                if result.returncode:
                    raise RuntimeError(script + " failed; see " + str(log))
            publish_native_inventory(config, inventory)
        except Exception as exc:
            refresh_issues.append({"stage": "legacy_native_refresh", "error_class": type(exc).__name__, "reason": str(exc)[:500]})
        try:
            catalogue = _module(publication / "publish_catalogues.py", "gaia_manager_catalogue_publisher")
            catalogue.Publisher(config["campaign_plan"], config["archive_root"]).run()
        except Exception as exc:
            refresh_issues.append({"stage": "legacy_catalogue_refresh", "error_class": type(exc).__name__, "reason": str(exc)[:500]})
    try:
        native = file_native_sidecars(config)
    except Exception as exc:
        native = {"native_filed":0,"issues":[{"stage":"legacy_native_adoption",
                  "error_class":type(exc).__name__,"reason":str(exc)[:500]}]}
    try:
        catalogues = file_catalogue_contexts(config)
    except Exception as exc:
        catalogues = {"catalogue_filed":0,"issues":[{"stage":"legacy_catalogue_adoption",
                      "error_class":type(exc).__name__,"reason":str(exc)[:500]}]}
    workers = file_worker_downloads(config, root / "downloads")
    reviewed={'filed':0,'issues':[]}
    if config.get('reviewid_decisions'):
        from tools.gaia_manager.review_sync import file_selected_candidates
        reviewed=file_selected_candidates(config)
    from tools.gaia_manager.acquisition import file_retained_candidates
    candidates=file_retained_candidates(config) if config.get('candidate_acquisition_plan') else {'filed':0,'issues':[]}
    result = {"schema": "gaia-manager-filing-result-v1", "updated_utc": utc(), **native,
              "catalogue_filed": catalogues["catalogue_filed"], "worker_filed": workers["filed"],
              "candidate_retained_filed":candidates['filed'],
              "reviewed_candidate_filed":reviewed['filed'],
              "legacy_refresh": {"status": "failed" if refresh_issues else "completed" if refresh else "skipped", "commands": logs},
              "issues": refresh_issues + native["issues"] + catalogues["issues"] + workers["issues"] + candidates['issues'] + reviewed['issues']}
    atomic(root / "filing-current.json", result)
    return result


def publish_native_inventory(config, inventory):
    """Run the existing publisher with strict reusable native decoder proofs."""
    from types import SimpleNamespace
    publisher = _runtime(config)
    original = publisher.validate_artifact
    validator = SimpleNamespace(__file__=publisher.__file__, _code_pins=publisher._code_pins, validate_artifact=original)
    _begin_native_pass()
    publisher.validate_artifact = lambda artifact, sid, product, bundle_cache=None: _validated_native(
        config, validator, artifact, sid, product, bundle_cache)
    inventory = Path(inventory)
    try:
        return publisher.publish(inventory, digest(inventory.read_bytes()), archive_root=Path(config["archive_root"]),
                                 empress_root=Path(config["state_root"]) / "publication-staging", apply=True)
    finally:
        publisher.validate_artifact = original


def audit_filed(config, *, products=None, include_candidates=True):
    """Recheck archived native and catalogue evidence; absence is still unknown."""
    requested = tuple(PRODUCTS if products is None else products)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(PRODUCTS):
        raise ValueError("Audit products must be a nonempty unique subset of requested Gaia products")
    _SELECTION_CACHE.clear()
    _begin_native_pass()
    publisher = _runtime(config)
    plan = load_campaign(config["campaign_plan"])
    root = Path(config["archive_root"])
    targets, issues, cache = {}, [], {}
    for target in plan["target_order"]:
        source = plan["targets"][target].get("selected_source_id")
        targets[target] = {}
        for product in requested:
            row = {"status": "unresolved" if source is None else "pending", "source_id": source, "with_data": False}
            path = _record_path(config, target, product)
            if path.exists():
                try:
                    saved = read(path)
                    if (saved.get("schema") != SCHEMA or saved.get("target") != target
                            or saved.get("product") != product or saved.get("source_id") != source):
                        raise ValueError("Filed record differs from requested target/source/product")
                    if saved.get("status") == "unavailable":
                        if saved.get("with_data") is not False:
                            raise ValueError("Unavailable product cannot contain epoch observations")
                        _check_retained_pin(saved["context"], root)
                        _checked_pin({"path": saved["path"], "sha256": saved["sha256"]}, root)
                        _validate_availability(config, product, source, saved["availability_selection"])
                    elif product in EPOCHS:
                        validation = _validated_native(config, publisher, saved["artifact"], source, product.upper(), cache)
                        _checked_pin({"path": saved["path"], "sha256": saved["sha256"]}, root)
                        if validation["native_validation"].get("validation_status") != "verified_raw_contract":
                            raise ValueError("Epoch native contract was not verified")
                    else:
                        _check_retained_pin(saved["context"], root)
                        with_data = [_validate_selection(config, product, source, item) for item in saved["selections"]]
                        if not with_data or any(with_data) != saved["with_data"]:
                            raise ValueError("Filed catalogue data/empty status differs")
                    row = saved
                except Exception as exc:
                    row["error_class"] = type(exc).__name__
                    issues.append({"target": target, "product": product, "error_class": type(exc).__name__, "reason": str(exc)[:240]})
            targets[target][product] = row
    summary = {p: dict(Counter(targets[t][p]["status"] for t in targets)) for p in requested}
    result={"schema": "gaia-manager-filed-audit-v1", "updated_utc": utc(), "target_count": len(targets),
            "targets": targets, "products": summary, "issues": issues}
    if include_candidates and config.get('candidate_acquisition_plan'):
        from tools.gaia_manager.acquisition import audit_candidates
        _,result['provisional_candidates']=audit_candidates(config,plan)
    return result


def plan_assignments(target_source_map, completed_source_products=(), hosts=("local", "sirius", "predator"), *, existing_owners=None):
    """Create disjoint stable ownership of exact source/product pairs.

    Completed pairs include both filed data and verified empty TAP replies.
    Existing live owners are retained until explicitly relinquished; callers
    must never reshard live leases just because another host is unavailable.
    """
    hosts = tuple(hosts)
    if not hosts or len(set(hosts)) != len(hosts):
        raise ValueError("Download hosts must be nonempty and unique")
    by_source = defaultdict(list)
    for target, sid in target_source_map.items():
        component(target)
        if sid is not None:
            by_source[exact_source(sid)].append(target)
    complete = {(exact_source(sid), str(product).lower()) for sid, product in completed_source_products}
    if any(product not in PRODUCTS for _, product in complete):
        raise ValueError("Unknown completed product")
    assigned = {host: [] for host in hosts}
    owners = existing_owners or {}
    for sid in sorted(by_source, key=int):
        for product in PRODUCTS:
            if (sid, product) in complete:
                continue
            key = sid + ":" + product
            owner = owners.get(key)
            if owner is None:
                owner = max(hosts, key=lambda host: hashlib.sha256((key + ":" + host).encode()).digest())
            if owner not in assigned:
                raise ValueError("A live owner is missing from the host set")
            assigned[owner].append({"source_id": sid, "product": product, "targets": sorted(by_source[sid])})
    return {"schema": "gaia-manager-download-assignments-v1", "assignments": assigned,
            "resolved_targets": sum(len(v) for v in by_source.values()), "unique_sources": len(by_source),
            "completed_pairs": len(complete), "pending_pairs": sum(map(len, assigned.values())), "disjoint": True}


def _localize(value, spool):
    """Resolve worker-relative pins after a complete remote spool is collected."""
    if isinstance(value, list):
        return [_localize(item, spool) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _localize(item, spool) for key, item in value.items()}
    if isinstance(value.get("path"), str) and not Path(value["path"]).is_absolute():
        path = (Path(spool) / value["path"]).resolve()
        if not path.is_relative_to(Path(spool).resolve()):
            raise ValueError("Worker artifact escaped its spool")
        result["path"] = str(path)
    return result


def immutable_receipt(root, path, expected_sha256=None):
    """Freeze an exact receipt, recovering old bytes only by their saved SHA.

    GaiaArchive's current receipt contains its complete previous attempt list.
    A historical receipt can be reconstructed only when the original producer
    serialization reproduces the already recorded checksum exactly.
    """
    root=Path(root).resolve();supplied=Path(path);path=supplied.resolve()
    if not path.is_relative_to(root) or supplied.is_symlink():
        raise ValueError('Receipt escapes its acquisition spool')
    raw=path.read_bytes();latest_raw=raw;actual=digest(raw)
    recovered=None
    if expected_sha256 is not None and actual!=expected_sha256:
        value=json.loads(raw);attempts=value.get('attempts',[])
        for index,entry in enumerate(attempts):
            candidate=dict(entry,attempts=attempts[:index+1])
            original=json.dumps(candidate,indent=2,sort_keys=True,allow_nan=False).encode()
            if digest(original)==expected_sha256:
                recovered={'source_receipt_sha256':actual,'original_receipt_sha256':expected_sha256,
                           'attempt_index':index,'method':'exact_original_serialization_sha256_match'}
                raw=original;break
        else:
            raise ValueError('The original successful receipt bytes are unavailable')
    destination=root/'proofs'/'receipts'/(digest(raw)+'.json')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.read_bytes()!=raw:
            raise ValueError('Immutable receipt conflict')
    else:
        fd,temp=tempfile.mkstemp(prefix='.receipt-',dir=destination.parent)
        try:
            with os.fdopen(fd,'wb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            os.replace(temp,destination)
        finally:
            Path(temp).unlink(missing_ok=True)
    if recovered:
        parent=root/'proofs'/'receipts'/(actual+'.json')
        if not parent.exists():
            parent.write_bytes(latest_raw);parent.chmod(0o600)
        atomic(destination.with_suffix('.recovery.json'),recovered)
    return _pin(destination)


def stabilize_done_receipts(root, state):
    """Replace mutable receipt references while preserving all original bytes."""
    root=Path(root).resolve();changed=0;proof_cache={}
    def portable(pin):
        return dict(pin,path=str(Path(pin['path']).relative_to(root)))
    def signature(path,checksum):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Worker response proof escapes its acquisition spool')
        stat=path.stat()
        return (str(path),checksum,stat.st_dev,stat.st_ino,stat.st_mode,
                stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    for key,saved in state.get('done',{}).items():
        try:
            if key.rsplit(':',1)[-1] in EPOCHS and not saved.get("unavailable"):
                artifact=saved['artifact'];pins=artifact.get('evidence_pins',[])
                for index,pin in enumerate(pins):
                    path=Path(pin['path']);path=path if path.is_absolute() else root/path
                    if path.name=='receipt.json':
                        pins[index]=portable(immutable_receipt(root,path,pin['sha256']));changed+=1
            else:
                selection=saved['availability_selection'] if saved.get('unavailable') else saved['selection'];source=selection['source_response']
                path=Path(source['path']);path=path if path.is_absolute() else root/path
                key=signature(path,source['sha256'])
                if key not in proof_cache:
                    # Also memoize unchanged and failed proofs. Ordinary worker
                    # integrity checks still reject invalid original pins; this
                    # pass never invents a replacement for missing/corrupt bytes.
                    proof_cache[key]=None
                    proof=json.loads(_checked_pin({'path':str(path),'sha256':source['sha256']},root))
                    pin=proof['receipt'];receipt=Path(pin['path']);receipt=receipt if receipt.is_absolute() else root/receipt
                    if receipt.name=='receipt.json':
                        proof['receipt']=portable(immutable_receipt(root,receipt,pin['sha256']))
                        proof['original_worker_proof']=dict(source)
                        checksum=digest(encoded(proof))
                        destination=root/'proofs'/(checksum+'.json')
                        if not destination.exists():
                            atomic(destination,proof)
                        replacement=portable(_pin(destination,checksum,root=root))
                        proof_cache[key]={'pin':replacement,'signature':signature(destination,replacement['sha256'])}
                cached=proof_cache[key]
                if cached is not None:
                    replacement=cached['pin'];destination=root/replacement['path']
                    try:
                        observed=signature(destination,replacement['sha256'])
                        if observed!=cached['signature']:
                            _checked_pin({'path':str(destination),'sha256':replacement['sha256']},root)
                            cached['signature']=observed
                    except (OSError,ValueError,KeyError,TypeError):
                        proof_cache[key]=None
                        raise
                    selection['source_response']=dict(replacement);changed+=1
        except (OSError,ValueError,KeyError,TypeError):
            # A missing original proof stays incomplete and is requeued by the
            # worker's ordinary integrity check, never invented or credited.
            continue
    return changed


def file_worker_spool(config, spool, *, source_products=None):
    """File a coherent spool, optionally limiting work to exact pending pairs."""
    requested = None if source_products is None else {
        (exact_source(sid), product) for sid, product in source_products}
    if requested is not None and any(product not in PRODUCTS for sid, product in requested):
        raise ValueError('Incremental filing requested an unknown product')
    _SELECTION_CACHE.clear()
    _begin_native_pass()
    spool = Path(spool)
    state = read(spool / "status.json")
    plan = load_campaign(config["campaign_plan"])
    from tools.gaia_manager.acquisition import bindings,candidate_destination
    source_bindings=bindings(config,plan)
    publisher = _runtime(config)
    cache, count, issues = {}, 0, []
    for key, saved in state.get("done", {}).items():
        try:
            sid, product = key.split(":", 1)
            exact_source(sid)
            if product not in PRODUCTS:
                raise ValueError("Unknown completed worker product")
            if requested is not None and (sid, product) not in requested:
                continue
            views=source_bindings.get(sid,[])
            targets=[view['target'] for view in views if not view['provisional']]
            if not views:
                raise ValueError("Worker source is outside the campaign")
            if saved.get("unavailable") is True:
                selection = _file_selection(config, spool, saved.get("availability_selection", saved.get("selection")))
                _validate_availability(config, product, sid, selection)
                proof_pin = selection["source_response"]
                context = _archive_object(config, spool / "status.json")
                for view in views:
                    target, provisional = view["target"], view["provisional"]
                    if provisional:
                        from tools.gaia_manager.acquisition import candidate_record_path
                        current = candidate_record_path(config, target, sid, product)
                    else:
                        current = _record_path(config, target, product)
                    if current.exists():
                        prior = read(current)
                        if prior.get("status") in {"filed", "filed_provisional"} and prior.get("with_data") is True:
                            raise ValueError("False epoch flag contradicts an existing retained native product")
                    _write_record(config, {"target": target, "source_id": sid, "product": product,
                        "status": "unavailable_provisional" if provisional else "unavailable", "with_data": False,
                        "unavailable": True, "path": proof_pin["path"], "sha256": proof_pin["sha256"], "context": context,
                        "availability_selection": selection, "availability_basis": "official_all_source_flags_literal_false",
                        "provisional": provisional, "scientific_identity_accepted": False,
                        "identity_status": view["identity_status"], "acquisition_binding": _archive_pins(config, view),
                        "filed_utc": utc()})
                    count += 1
            elif product in EPOCHS:
                artifact = _localize(saved["artifact"], spool)
                validated = _validated_native(config, publisher, artifact, sid, product.upper(), cache)
                archived = _archive_pins(config, artifact)
                for view in views:
                    target=view['target'];provisional=view['provisional']
                    status = view['identity_status']
                    source = archived["source"]
                    basename = component(target) + ("_gdr4.vot" if product == "epoch_astrometry" else "_gdr4_photometry.vot")
                    destination = (candidate_destination(config,target,sid,basename) if provisional else
                                   Path(config["archive_root"])/component(target)/basename)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists() and digest(destination.read_bytes()) != source["sha256"]:
                        destination = destination.parent / ".gaia-conflicts" / basename / source["sha256"]
                        destination.parent.mkdir(parents=True, exist_ok=True)
                    if not destination.exists():
                        destination.write_bytes(_checked_pin(source, config["archive_root"]))
                    row = {"target": target, "source_id": sid, "product": product,
                           "status": "filed_provisional" if provisional else "filed", "with_data": True,
                           "path": str(destination), "sha256": source["sha256"], "artifact": archived,
                           "native_validation": validated["native_validation"], "identity_status": status,
                           "metadata": json.loads(validated["metadata_raw"]),
                           "scientific_identity_accepted": not provisional and status == "legacy_identity_verified",
                           "holds": [] if not provisional and status == "legacy_identity_verified" and len(targets) == 1 else ["identity_or_shared_source_review_required"],
                           "source_aliases": [target] if provisional else targets,
                           "provisional":provisional,"acquisition_binding":_archive_pins(config,view),
                           "filed_utc": utc(), "worker_status": _archive_object(config, spool / "status.json")}
                    _write_record(config, row)
                    count += 1
            else:
                selection = _file_selection(config, spool, saved["selection"])
                local_proof = Path(selection["source_response"]["path"])
                with_data = _validate_selection(config, product, sid, selection)
                context = _archive_object(config, spool / "status.json")
                for view in views:
                    target=view['target'];provisional=view['provisional']
                    _write_record(config, {"target": target, "source_id": sid, "product": product,
                        "status": ('filed_provisional' if with_data else 'queried_empty_provisional') if provisional else
                                  ("filed" if with_data else "queried_empty"), "with_data": with_data,
                        "path": str(local_proof), "sha256": selection["source_response"]["sha256"], "context": context,
                        "selections": [selection], "identity_status": view['identity_status'],
                        'provisional':provisional,'scientific_identity_accepted':False if provisional else
                        view['identity_status']=='legacy_identity_verified',
                        'acquisition_binding':_archive_pins(config,view),'filed_utc': utc()})
                    count += 1
        except Exception as exc:
            issues.append({"key": key, "error_class": type(exc).__name__, "reason": str(exc)[:240]})
    return {"filed": count, "issues": issues}


def file_worker_downloads(config, workers_cache_root):
    """Import every collected host spool, excluding session/credential files."""
    base = Path(workers_cache_root)
    from tools.gaia_manager.jobs import collection_spools
    spools=collection_spools(config) if (Path(config['state_root'])/'collection-spools.json').exists() else (
        sorted(base.iterdir()) if base.exists() else [])
    if not spools:
        return {"filed": 0, "issues": []}
    count, issues = 0, []
    for spool in spools:
        spool=Path(spool)
        if spool.is_dir() and (spool / "status.json").exists():
            result = file_worker_spool(config, spool)
            count += result["filed"]
            issues.extend(dict(item, host=spool.name) for item in result["issues"])
    return {"filed": count, "issues": issues}


def run_assignment(assignment_path, root, session_path=None, *, run_seconds=1500, host=None, batch_size=128):
    """Run serial bounded requests for one frozen, disjoint host assignment.

    Assignment JSON accepts ``tasks`` or ``assignments[host]``. Every task is
    ``{source_id, product, targets}``. An optional absolute ``expires_utc`` is
    honored before each request. Output pins are relative for rsync portability.
    """
    import fcntl
    import signal
    import time
    try:
        from .download_order import select_batch
    except ImportError:
        try:
            from tools.gaia_manager.download_order import select_batch
        except ImportError:
            from download_order import select_batch

    if not 1 <= run_seconds <= 86400 or not 1 <= batch_size <= 128:
        raise ValueError("Worker duration/batch size must be bounded")
    assignment_path, root = Path(assignment_path).resolve(), Path(root).resolve()
    assignment_raw = assignment_path.read_bytes()
    assignment = json.loads(assignment_raw)
    for key in ("empress_source", "astroemperor_source"):
        if assignment.get(key):
            sys.path.insert(0, assignment[key])
    from empress import gaia_bulk as bulk
    from empress.gaia_epoch_validation import validate_epoch_bundle
    import requests

    provider = assignment.get("provider", "esa")
    if provider not in {"esa", "gaia_aip"}:
        raise ValueError("Unknown Gaia acquisition provider")
    host = host or assignment.get("host", "local")
    tasks = assignment.get("tasks", assignment.get("assignments", {}).get(host))
    if not isinstance(tasks, list):
        raise ValueError("Worker needs an explicit task list for its host")
    todo = {}
    for task in tasks:
        sid, product = exact_source(task["source_id"]), task["product"]
        if product not in PRODUCTS or sid + ":" + product in todo:
            raise ValueError("Worker assignment repeats a pair or has an unknown product")
        todo[sid + ":" + product] = task
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = root / "status.json"
    state = read(checkpoint) if checkpoint.exists() else {"done": {}, "attempts": {}, "retry_at": {}}
    # Backend outages cannot penalize a new provider's batching or retry clock.
    # Legacy checkpoints predate provider selection and therefore belong to ESA.
    previous_provider=state.get('provider','esa')
    if previous_provider not in {'esa','gaia_aip'}:raise ValueError('Unknown saved Gaia provider')
    provider_retries=state.setdefault('provider_retries',{})
    provider_retries[previous_provider]={'attempts':state.get('attempts',{}),'retry_at':state.get('retry_at',{})}
    active_retries=provider_retries.setdefault(provider,{'attempts':{},'retry_at':{}})
    state.update(provider=provider,attempts=active_retries['attempts'],retry_at=active_retries['retry_at'])
    # A host spool may span assignment generations. Successes are immutable
    # source/product facts and retained; only the active pending scope changes.
    state.update(schema="gaia-manager-download-worker-v1", host=host, pid=os.getpid(),
                 assignment_sha256=digest(assignment_raw), assignment_path=str(assignment_path), started_utc=utc())
    deadline = time.monotonic() + run_seconds
    expires = assignment.get("expires_utc")
    if expires:
        instant = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        if instant.tzinfo is None:
            raise ValueError("Assignment expiry requires a timezone")
        deadline = min(deadline, time.monotonic() + max(0, (instant - datetime.now(timezone.utc)).total_seconds()))
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    def save(stage, **fields):
        state.update(stage=stage, updated_utc=utc(), remaining_pairs=sum(key not in state["done"] for key in todo), **fields)
        atomic(checkpoint, state)

    def pin(path):
        value = _pin(path)
        value["path"] = str(Path(value["path"]).relative_to(root))
        return value

    stabilize_done_receipts(root,state)

    def portable_pins(value):
        if isinstance(value,list):
            return [portable_pins(item) for item in value]
        if not isinstance(value,dict):
            return value
        result={key:portable_pins(item) for key,item in value.items()}
        if isinstance(value.get("path"),str) and value.get("sha256"):
            result["path"]=str(Path(value["path"]).resolve().relative_to(root))
        return result

    def catalogue_selections(sql, product, column, ids, rows, metadata):
        receipt = metadata["retrieval_receipt"]
        receipt_pin = (pin(receipt["receipt"]) if provider == "gaia_aip" else
                       pin(immutable_receipt(root,receipt["receipt"])["path"]))
        proof = {"schema": "empress-gaia-actual-catalogue-response-reference-v1", "product": product,
                 "query": sql, "query_sha256": digest(sql.encode()), "column": column, "requested_ids": ids,
                 "raw": pin(metadata["source_snapshot"]), "receipt": receipt_pin,
                 "http_status": 200, "original_server_response_unchanged": True}
        if provider == "gaia_aip":
            proof["provider"] = "gaia_aip"
            proof["aip_creation_receipt"] = pin(metadata["async_job"]["creation"]["receipt"])
            proof["aip_creation_evidence"] = portable_pins(metadata["async_job"]["creation"])
        path = root / "proofs" / (digest(encoded(proof)) + ".json")
        if not path.exists():
            atomic(path, proof)
        return {sid:{"operation":"derived_exact_target_filter","source_column":column,"exact_identifier":sid,
                     "source_response":pin(path),"rows":[row for row in rows if str(row[column])==sid],
                     "server_response_unchanged":True} for sid in ids}

    # Resume only successes whose retained files still match their pins. A
    # missing/corrupt product must re-enter acquisition, never become an eternal
    # trusted "done" record that the central filer keeps rejecting.
    _begin_native_pass()
    retained_proofs={}
    save('checking_retained_files')
    for key in list(state["done"]):
        if key not in todo:
            continue
        try:
            saved = state["done"][key]
            product = todo[key]["product"]
            if product in EPOCHS and not saved.get("unavailable"):
                artifact = _localize(saved["artifact"], root)
                for evidence in _artifact_pins(artifact):
                    _check_retained_pin(evidence, root)
                for evidence in artifact.get("evidence_pins", []):
                    _check_retained_pin(evidence, root)
            else:
                selection = _localize(saved["availability_selection"] if saved.get("unavailable") else saved["selection"], root)
                reference=selection['source_response'];_check_retained_pin(reference,root)
                proof_key=(reference['path'],reference['sha256'])
                if proof_key not in retained_proofs:
                    retained_proofs[proof_key]=_localize(json.loads(Path(reference['path']).read_bytes()),root)
                proof=retained_proofs[proof_key]
                for evidence in _artifact_pins(proof):
                    _check_retained_pin(evidence, root)
        except Exception:
            del state["done"][key]
            state["retry_at"].pop(key, None)
    if all(key in state["done"] for key in todo):
        save("complete")
        lock.close()
        return state
    if deadline <= time.monotonic():
        save("assignment_expired")
        lock.close()
        return state
    save("authenticating")

    if provider == "gaia_aip":
        # AIP and ESA never share an authenticated session or credential.
        if __package__:
            from .aip_catalogue import AIPArchive
            from .aip_validation import ensure_contract
            from .aip_delivery import prepare_delivery
        else:
            from aip_catalogue import AIPArchive
            from aip_validation import ensure_contract
            from aip_delivery import prepare_delivery
        archive = AIPArchive(root / "aip", assignment["aip_token_file"], max_wait=25)
        contract = ensure_contract(root / "aip-contract")
        session = archive.session
    else:
        # Native curl keeps ESA cookie headers in private stdin configuration.
        try:
            from empress.gaia_curl import NativeCurlSession
            session = NativeCurlSession(temp_root=root / ".native-curl", max_time=min(180, run_seconds))
        except ImportError:
            session = requests.Session()
            session.trust_env = False
        archive = bulk.GaiaArchive(root, session=session, retry_failed=True, timeout=(20, min(180, run_seconds)))
    session_signature = None

    def reload_session():
        nonlocal session_signature
        if provider == "gaia_aip" or not session_path:
            return
        path = Path(session_path)
        stat = path.stat()
        if path.is_symlink() or stat.st_mode & 0o077:
            raise PermissionError("ESA session jar must be a private regular file")
        signature = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        if signature == session_signature:
            return
        cookies = [requests.cookies.create_cookie(**cookie) for cookie in read(path)["cookies"]]
        # Replace both service sessions atomically in memory after parsing the
        # full private jar; a refresh is adopted before the next ESA request.
        archive.session.cookies.clear()
        for cookie in cookies:
            archive.session.cookies.set_cookie(cookie)
        session_signature = signature
        archive.authentication_status = "existing_private_session_unverified"

    try:
        if provider == "gaia_aip":
            pass
        elif session_path:
            reload_session()
        else:
            from empress.esa_credentials import load_esa_credentials
            credential = load_esa_credentials()
            if credential is None:
                save("blocked_missing_credentials")
                archive.session.close()
                lock.close()
                return state
            try:
                archive.login(credential.username, credential.password)
            finally:
                del credential
    except Exception as exc:
        save("authentication_pending", last_error_class=type(exc).__name__)
        archive.session.close()
        lock.close()
        return state
    save("running")
    tables = [p for p in PRODUCTS if p not in EPOCHS]
    # Astrometry receives two turns per round, while every other requested
    # product gets a turn even during a sustained astrometry backend outage.
    order = ["epoch_astrometry", "epoch_photometry", *tables[:7], "epoch_astrometry", *tables[7:]]
    cursor = state.get("product_cursor", 0)
    if type(cursor) is not int or not 0 <= cursor < len(order):
        cursor = 0
    retry_cohorts = state.setdefault("retry_cohort_cursor", {})

    def failure_classification():
        # ESA service error bodies may echo private account/session values.
        # Inspect only for fixed backend markers and persist whitelisted labels.
        receipts = list((root / "raw").glob("*/receipt.json"))
        if not receipts:
            return {"classification": "request_failed"}
        latest = max(receipts, key=lambda path: path.stat().st_mtime_ns)
        try:
            evidence = read(latest)
            status = evidence.get("http_status")
            result = {"classification": "request_failed"}
            if type(status) is int:
                result["http_status"] = status
            if status in (401, 403):
                result["classification"] = "authentication_required"
            elif status == 429:
                result["classification"] = "archive_rate_limited"
            elif status == 500:
                result["classification"] = "archive_service_error"
                member = evidence.get("member")
                if isinstance(member, str) and Path(member).name == member:
                    with (latest.parent / member).open("rb") as stream:
                        content = stream.read(65536).lower()
                    if b"unable to create connection to database" in content:
                        result["classification"] = "esa_database_connection_unavailable"
            return result
        except Exception:
            return {"classification": "request_failed"}
    try:
        while not stopped and time.monotonic() < deadline:
            if assignment_path.read_bytes() != assignment_raw:
                save("assignment_changed")
                break
            try:
                reload_session()
            except Exception as exc:
                save("authentication_pending", last_error_class=type(exc).__name__)
                time.sleep(min(5, max(0, deadline - time.monotonic())))
                continue
            now = time.time()
            deferred = state.setdefault('provider_deferred', {}) if provider == 'gaia_aip' else {}
            held = {key for batches in deferred.values() for batch in batches
                    if batch['next_poll'] > now for key in batch['keys']}
            available = [key for key in todo if key not in state["done"] and key not in held
                         and state["retry_at"].get(key, 0) <= now]
            if not available:
                if all(key in state["done"] for key in todo):
                    break
                time.sleep(min(1, max(0, deadline - time.monotonic())))
                continue
            available_products = {todo[key]["product"] for key in available}
            index = next((cursor + offset) % len(order) for offset in range(len(order)) if order[(cursor + offset) % len(order)] in available_products)
            product = order[index]
            cursor = (index + 1) % len(order)
            state["product_cursor"] = cursor
            epoch_limit = int(assignment.get("epoch_batch_size", 500 if provider == "gaia_aip" else 10))
            if not 1 <= epoch_limit <= (1000 if provider == "gaia_aip" else 128):
                raise ValueError("Epoch batch size exceeds provider limit")
            size = (epoch_limit if product in EPOCHS and provider == "gaia_aip" else
                    min(batch_size, epoch_limit if product in EPOCHS or product == "vari_rotation_modulation" else
                        25 if product == "gaia_source_environment" else 128))
            pending = state.setdefault("provider_pending", {}).get(product)
            if provider == 'gaia_aip' and not pending:
                due = next((batch for batch in deferred.get(product, [])
                            if batch['next_poll'] <= now and any(key in available for key in batch['keys'])), None)
                if due is not None:
                    deferred[product].remove(due)
                    pending = {key: value for key, value in due.items() if key != 'next_poll'}
                    state['provider_pending'][product] = pending
            if provider == "gaia_aip" and pending:
                # Poll the same exact UWS request across worker lifetimes. A
                # queued request is neither a failure nor a smaller new batch.
                keys = pending["keys"]
                if any(key not in todo for key in keys):
                    # A central assignment may remove a completed subset; its
                    # existing job can still finish for its original full IDs.
                    if not any(key in todo and key not in state["done"] for key in keys):
                        state["provider_pending"].pop(product, None)
                        continue
                ids = pending["source_ids"]
            else:
                eligible = [key for key in available if todo[key]['product'] == product]
                keys, attempts, retry_cohorts[product] = select_batch(
                    eligible, todo, state['attempts'], assignment.get('preferred_source_ids'),
                    retry_cohorts.get(product), size)
                ids = [todo[key]["source_id"] for key in keys]
                if provider == "gaia_aip":
                    state["provider_pending"][product] = {"keys":keys,"source_ids":ids,"started_utc":utc()}
            if deadline - time.monotonic() < 2:
                break
            archive.timeout = (min(20, max(.1, (deadline - time.monotonic()) / 2)), max(.1, min(180, deadline - time.monotonic())))
            if hasattr(session, "max_time"):
                session.max_time = max(1, min(180, int(deadline - time.monotonic())))
            save("requesting", current_product=product, current_source_ids=ids)
            try:
                if product in EPOCHS and provider == "gaia_aip":
                    archive._deadline = deadline
                    flag_sql = "SELECT source_id,has_epoch_astrometry,has_epoch_photometry FROM gaiadr4.all_source_flags WHERE source_id IN ("+",".join(ids)+")"
                    flags,flag_metadata = archive.query(flag_sql,"epoch-availability")
                    if any(exact_source(str(row["source_id"])) not in ids for row in flags):
                        raise ValueError("AIP availability response contains an unrequested source")
                    selections = catalogue_selections(flag_sql,"all_source_flags","source_id",ids,flags,flag_metadata)
                    unavailable=set()
                    for sid,selection in selections.items():
                        rows=selection["rows"]
                        if len(rows)==1 and rows[0].get("has_"+product) is False:
                            unavailable.add(sid)
                            state["done"][sid+":"+product]={"unavailable":True,
                                "availability_selection":selection,"completed_utc":utc()}
                    delivery_ids=[sid for sid in ids if sid not in unavailable]
                    if delivery_ids:
                        raw, receipt = archive.epochs(delivery_ids, product.upper())
                        source_errors = {}
                        artifacts = prepare_delivery(root / "products",raw,receipt,delivery_ids,product.upper(),contract,
                                                     source_errors=source_errors)
                        for sid in delivery_ids:
                            state.setdefault("native_source_failures", {}).pop(sid+":"+product, None)
                        for sid, failure in source_errors.items():
                            state["native_source_failures"][sid+":"+product] = dict(failure, updated_utc=utc())
                    else:
                        artifacts={}
                    for sid,artifact in artifacts.items():
                        state["done"][sid+":"+product] = {"artifact":portable_pins(artifact),"completed_utc":utc()}
                elif product in EPOCHS:
                    raw, receipt = archive.epochs(ids, product.upper())
                    receipt = dict(receipt, receipt=immutable_receipt(root,receipt["receipt"])["path"])
                    bundles = validate_epoch_bundle(raw, product.upper(), ids)
                    for sid in ids:
                        if sid not in bundles:
                            continue
                        content, native = bundles[sid]
                        if native.get("validation_status") != "verified_raw_contract":
                            raise ValueError("Native epoch contract was not verified")
                        folder = root / "products" / sid / product
                        folder.mkdir(parents=True, exist_ok=True)
                        vot = folder / (digest(content) + ".vot")
                        if not vot.exists():
                            vot.write_bytes(content)
                        metadata = folder / (digest(content) + "." + digest(encoded(receipt)) + ".metadata.json")
                        atomic(metadata, dict(native, sha256=digest(content), retrieval_receipt=receipt))
                        artifact = {"source": pin(vot), "metadata": pin(metadata), "raw_zip": pin(receipt["path"]),
                                    "archive_member": native["archive_member"], "exact_request_source_ids": ids,
                                    "evidence_pins": [pin(receipt["receipt"])]}
                        state["done"][sid + ":" + product] = {"artifact": artifact, "completed_utc": utc()}
                else:
                    column = "parent_source_id" if product == "gaia_source_environment" else "source_id"
                    sql = "SELECT * FROM gaiadr4." + product + " WHERE " + column + " IN (" + ",".join(ids) + ")"
                    if provider == "gaia_aip":
                        archive._deadline = deadline
                    rows, metadata = archive.query(sql, product)
                    if any(exact_source(str(row[column])) not in ids for row in rows):
                        raise ValueError("TAP response contains an unrequested source")
                    for sid,selection in catalogue_selections(sql,product,column,ids,rows,metadata).items():
                        state["done"][sid + ":" + product] = {"selection":selection,"completed_utc":utc()}
                state.setdefault("provider_pending",{}).pop(product,None)
                for key in keys:
                    if key in state["done"]:
                        state["retry_at"].pop(key, None)
                        continue
                    state["attempts"][key] = state["attempts"].get(key, 0) + 1
                    state["retry_at"][key] = time.time() + min(1800, 30 * 2**min(state["attempts"][key], 6))
                save("running", current_product=None, current_source_ids=[])
            except Exception as exc:
                if provider == "gaia_aip" and getattr(exc,"provider_pending",False):
                    for key in keys:
                        if key not in state["done"]:
                            state["retry_at"][key]=time.time()+30
                    if str(exc) in {'uws_submission_outcome_unknown', 'uws_submission_outcome_unknown_recovery_pending'}:
                        # Retain the uncertain exact request and its exclusive
                        # source/product reservations. Recheck its existing job
                        # after 15 minutes while unrelated IDs can progress.
                        # Never clear the provider's job cache or repeat its POST.
                        batch = state['provider_pending'].pop(product)
                        if any(set(batch['keys']) & set(saved['keys']) for saved in deferred.get(product, [])):
                            raise ValueError('Uncertain AIP requests overlap')
                        deferred.setdefault(product, []).append(dict(batch, next_poll=time.time()+900))
                    save("provider_pending",last_error_class=type(exc).__name__,
                         last_failure={"classification":"aip_existing_job_pending","phase":getattr(exc,"phase","UNKNOWN"),
                                       "reason":str(exc) if re.fullmatch(r"[a-z0-9_]{1,100}",str(exc)) else type(exc).__name__},
                         current_product=None,current_source_ids=[])
                    continue
                state.setdefault("provider_pending",{}).pop(product,None)
                for key in keys:
                    if key in state["done"]:
                        continue
                    state["attempts"][key] = state["attempts"].get(key, 0) + 1
                    state["retry_at"][key] = time.time() + min(1800, 30 * 2**min(state["attempts"][key], 6))
                # Do not serialize exception messages: transport exceptions can
                # contain request objects. Raw official request receipts remain.
                save("pending_retry", last_error_class=type(exc).__name__, last_failure=failure_classification(), current_product=None, current_source_ids=[])
        save("complete" if all(key in state["done"] for key in todo) else "paused")
        return state
    finally:
        archive.session.close()
        lock.close()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--assignment", required=True, type=Path)
    worker.add_argument("--root", required=True, type=Path)
    worker.add_argument("--session", type=Path)
    worker.add_argument("--run-seconds", type=int, default=1500)
    worker.add_argument("--host")
    worker.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.command == "worker":
        state = run_assignment(args.assignment, args.root, args.session, run_seconds=args.run_seconds, host=args.host, batch_size=args.batch_size)
        print(json.dumps({"stage": state["stage"], "remaining_pairs": state.get("remaining_pairs"), "completed_pairs": len(state["done"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
