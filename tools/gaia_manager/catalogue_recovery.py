"""Build a closed filing spool from an already completed native catalogue job.

This is an offline operation: no client, token, worker checkpoint, assignment,
pipeline database, identity ledger, or catalogue consumer is opened or changed.
Explicit local pins must cover the original sanitized HTTP proof graph.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import aip, catalogue_evidence as evidence, downloads


def build_spool(config, source_job, source_job_sha256, *, source_ids,
                evidence_files, root, expected_query_sha256,
                expected_raw_sha256, expected_receipt_sha256):
    """Retain complete native evidence; publish only the requested selections.

    ``evidence_files`` maps original remote filenames to verified local pins.
    It is only a relocation map: original HTTP receipt bytes remain untouched.
    The resulting worker-format spool can be filed under the manager cycle lock.
    It grants no identity acceptance and never updates an active worker spool.
    """
    root = Path(root).resolve()
    archive = Path(config['archive_root']).resolve()
    if not root.is_relative_to(archive):
        raise ValueError('recovery_spool_outside_archive')
    ids = [aip.exact_id(value) for value in source_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('explicit_unique_recovery_sources_required')
    source_pin = evidence._pin(source_job, source_job_sha256)
    saved = json.loads(evidence._read(source_pin))
    identity = saved.get('identity', {})
    sql = identity.get('params', {}).get('QUERY', '')
    match = evidence.SQL.fullmatch(sql)
    if (saved.get('phase') != 'COMPLETED' or identity.get('endpoint') != aip.TAP + '/async'
            or identity.get('params') != evidence._params(sql)
            or match is None or match.group(1).lower() != 'gaiadr4.gaia_source'
            or match.group(2).lower() != 'source_id'
            or aip.sha(sql.encode()) != expected_query_sha256):
        raise ValueError('completed_DR4_native_job_required')
    requested = [aip.exact_id(token.strip()) for token in match.group(3).split(',')]
    if (len(requested) != len(set(requested)) or not 1 <= len(requested) <= 128
            or not set(ids) <= set(requested)):
        raise ValueError('recovery_sources_outside_original_exact_query')
    result = saved['result']
    if (result.get('sha256') != expected_raw_sha256
            or result.get('receipt_sha256') != expected_receipt_sha256):
        raise ValueError('original_native_result_pin_differs')

    used = {}
    def relocate_pin(path, sha):
        if path not in evidence_files:
            raise ValueError('original_native_proof_file_missing')
        pin = evidence_files[path]
        if pin.get('sha256') != sha:
            raise ValueError('relocation_pin_differs_from_original')
        checked = evidence._pin(pin['path'], sha)
        used[path] = checked
        return checked

    def relocate(value):
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if not isinstance(value, dict):
            return value
        copy = {key: relocate(item) for key, item in value.items() if key != 'job_state'}
        if value.get('path') and value.get('sha256'):
            copy.update(relocate_pin(value['path'], value['sha256']))
            copy['original_remote_path'] = value['path']
        if value.get('receipt') and value.get('receipt_sha256'):
            copy['receipt'] = relocate_pin(value['receipt'], value['receipt_sha256'])['path']
            copy['original_remote_receipt'] = value['receipt']
        return copy

    local_result = relocate(result)
    job = {'table':'gaiadr4.gaia_source', 'column':'source_id', 'namespace':'Gaia_DR4',
           'query':sql, 'query_sha256':expected_query_sha256, 'ids':requested}
    metadata = {'provider':'gaia_aip', 'source_service':aip.TAP,
                'query':sql, 'query_sha256':expected_query_sha256,
                'source_snapshot':local_result['path'],
                'source_sha256':expected_raw_sha256,
                'retrieval_receipt':local_result,
                'async_job':local_result['async_job']}
    rows, schema = evidence.validate_result(job, metadata)
    mapping = {sid:[index for index,row in enumerate(rows) if str(row['source_id']) == sid]
               for sid in ids}
    # These two-row recovery uses require actual rows. Successful-empty coverage
    # is a different operation and must not be manufactured by a bad selection.
    if any(not indices for indices in mapping.values()):
        raise ValueError('requested_recovery_source_has_no_native_row')
    # The unchanged originals plus portable protocol evidence are retained before
    # publishing a completion marker. Replaying the retained graph verifies that
    # the spool does not depend on mutable worker files or remote paths.
    preserved = evidence._retained(config, metadata)
    evidence.validate_result(job, preserved)
    source_job_pin = downloads._archive_object(config, source_job, source_job_sha256)
    creation = preserved['retrieval_receipt']['async_job']['creation']
    proof = {'schema':'empress-gaia-actual-catalogue-response-reference-v1',
             'provider':'gaia_aip', 'product':'gaia_source', 'column':'source_id',
             'query':sql, 'query_sha256':expected_query_sha256, 'requested_ids':requested,
             'raw':{key:preserved['retrieval_receipt'][key] for key in ('path','sha256','bytes')},
             'receipt':evidence._pin(preserved['retrieval_receipt']['receipt'],expected_receipt_sha256),
             'aip_creation_receipt':evidence._pin(creation['receipt'],creation['receipt_sha256']),
             'aip_creation_evidence':creation,
             'http_status':200, 'original_server_response_unchanged':True,
             'offline_native_protocol':preserved, 'native_schema':schema,
             'offline_recovery_source_job':source_job_pin,
             'parsed_view_qualification':'Derived exact-source selections only. Original VOTable bytes are authoritative for native nulls, masks, values and metadata.',
             'scientific_identity_adoption':False}
    proof_sha = downloads.digest(downloads.encoded(proof))
    proof_path = root/'proofs'/(proof_sha+'.json')
    if proof_path.exists():
        evidence._pin(proof_path,proof_sha)
    else:
        downloads.atomic(proof_path,proof)
    proof_pin = evidence._pin(proof_path,proof_sha)
    done = {sid+':gaia_source':{'selection':{
        'operation':'derived_exact_target_filter', 'source_column':'source_id',
        'exact_identifier':sid, 'source_response':proof_pin,
        'rows':[rows[index] for index in mapping[sid]], 'server_response_unchanged':True}}
        for sid in ids}
    for sid in ids:
        downloads._validate_selection(config,'gaia_source',sid,done[sid+':gaia_source']['selection'])
    status = {'schema':'gaia-manager-download-worker-v1', 'host':'offline-native-recovery',
              'provider':'gaia_aip', 'phase':'complete', 'done':done,
              'attempts':{}, 'retry_at':{}, 'updated_utc':result['completed_utc'],
              'offline_recovery':{'source_job':source_job_pin,
                  'selected_source_ids':ids, 'row_mapping_zero_based':mapping,
                  'original_query_rows':len(rows), 'original_query_ids':len(requested),
                  'remote_mutations':False, 'archive_requests_issued':0,
                  'scientific_identity_adoption':False}}
    destination = root/'status.json'
    if destination.exists():
        if destination.read_bytes() != downloads.encoded(status):
            raise ValueError('immutable_recovery_spool_changed')
    else:
        downloads.atomic(destination,status)
    return {'status':evidence._pin(destination), 'proof':proof_pin,
            'source_job':source_job_pin, 'row_mapping_zero_based':mapping,
            'native_row_count':len(rows), 'retained_original_files':len(used),
            'archive_requests_issued':0, 'main_filing_performed':False}
