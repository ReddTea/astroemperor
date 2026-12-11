"""Exact-current EMPRESS analysis, with a bounded detached numerical queue.

The current 4,471-target CompositeWorkspace supplies selected observations. A
saved analysis is reusable only when its complete numerical input signature,
frozen stream requests, result bytes and starting-position product all match.
Otherwise the unchanged successor-cohort worker searches the immutable capture
under EMPRESS's original campaign lock. Acquisition cycles never wait for fits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

from .state import utc, write_json


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def pin(path, expected=None):
    supplied = Path(path)
    path = supplied.resolve(strict=True)
    if supplied.is_symlink() or not path.is_file():
        raise ValueError('Numerical evidence must be a regular file')
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError('Numerical evidence checksum differs: ' + str(path))
    return dict(path=str(path), sha256=actual)


def member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Numerical member must be contained')
    path = Path(root) / relative
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Numerical member escapes generation')
    return path


def modules(bank):
    bank = Path(bank).resolve()
    if str(bank) not in sys.path:
        sys.path.insert(0, str(bank))
    # The installed EMPRESS compatibility shim may already occupy that name.
    # Give the preserved bank package a proper parent namespace so the external
    # cohort controller's relative scientific imports keep their frozen files.
    namespace = '_gaia_manager_frozen_' + hashlib.sha256(str(bank).encode()).hexdigest()[:12]
    if namespace not in sys.modules:
        source = bank / 'EMPRESS'
        spec = importlib.util.spec_from_file_location(namespace, source / '__init__.py',
                                                      submodule_search_locations=[str(source)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[namespace] = package
        spec.loader.exec_module(package)
    prefix = namespace + '.cohort_expansion'
    result = {name: importlib.import_module(prefix + '.' + name)
              for name in ('master', 'controller', 'scientific_rv_export')}
    if result['controller'].PROJECT.resolve() != bank:
        raise ValueError('Numerical successor controller belongs to a different ReddBank')
    result['working'] = importlib.import_module(namespace + '.explorer.working_analysis')
    result['worker'] = importlib.import_module(namespace + '.explorer.worker')
    result['storage'] = importlib.import_module(namespace + '.explorer.storage')
    result['lock'] = importlib.import_module(namespace + '.campaign_lock')
    return result


def context(target, capture, bank, workspace=None):
    """Build guarded current inputs without widening the active cohort."""
    bank = Path(bank).resolve()
    api = modules(bank)
    review = bank / 'EMPRESS/reviews/default-v2'
    plan = read(review / 'plan.json')
    if target not in plan['targets'] or not (len(plan['targets']) == len(set(plan['targets'])) == 4471):
        raise ValueError('Target is outside the current 4,471-host successor cohort')
    for name, expected in plan['scientific_source_sha256'].items():
        pin(member(bank, name), expected)
    capture_root = Path(capture['path']).resolve()
    if digest(capture_root / 'manifest.json') != capture['manifest_sha256']:
        raise ValueError('Current selection capture changed')
    _, manifest, selection, overlay = api['working']._capture(capture_root)
    if manifest['target'] != target:
        raise ValueError('Current numerical capture belongs to another target')
    master = workspace.master_root if workspace is not None else bank / 'EMPRESS/master_RV-v2'
    bundle = api['master'].bundle_from_selection(target, selection, master_root=master)
    bundle['offset_constraints'] = deepcopy(overlay.get('offsets', {}))
    api['controller'].validate_bundle(bundle, bundle['cohort_dispatch'])
    request = api['controller'].blind_request(bundle, plan)
    signature = api['working'].input_signature(bundle)
    return api, review, plan, bundle, request, signature


def _stream_evidence(numerical_pin, request, api):
    """Verify every requested stream, including the sampling window."""
    numerical = read(pin(numerical_pin['path'], numerical_pin['sha256'])['path'])
    directory = Path(numerical_pin['path']).parent
    streams = list(request['streams'])
    rv = streams[0]
    streams.append(dict(id='WINDOW', source='sampling', time=rv['time'], group=rv['group'],
                        instruments=request['rv_instruments']))
    evidence = []
    for stream in streams:
        receipt = numerical.get('streams', {}).get(stream['id'])
        if not isinstance(receipt, dict):
            raise ValueError('Committed numerical manifest lacks a requested stream')
        expected = api['worker'].stream_request_sha(request, stream)
        if receipt.get('request_sha256') != expected:
            return None  # A different scientific protocol/input is not a cache hit.
        source = member(directory, receipt['result_path'])
        evidence.append(pin(source, receipt['result_sha256']))
    return evidence


def find_cached(target, bundle, request, review, plan, api):
    """Adopt only a fully pinned exact-current analysis, including corrections."""
    exporter = api['scientific_rv_export']
    verifier = exporter.Verifier()
    plan_pin = pin(review / 'plan.json')
    progress, _ = verifier.read(review / 'progress.json')
    task = progress.get('tasks', {}).get(target, {})
    if task.get('status') not in ('completed', 'unresolved_processing'):
        return None
    corrected = review / 'revisions/bad-dates-v1/corrected-results.json'
    entries = read(corrected).get('targets', {}) if corrected.exists() else {}
    if target in entries:
        saved, source = exporter._corrected(target, entries[target], plan_pin, plan, verifier)
        starts = source['handoff']
        numerical = source['numerical_manifest']
        task_status = source['task_status']
    else:
        old, _ = verifier.reference(plan['source_pins']['previous_plan'])
        registry, _ = verifier.read(review / 'inputs/previous-current-registry.json')
        saved, source = exporter.resolve_input(target, review, plan, progress, old, registry, verifier)
        starts = pin(member(review, task['emperor_handoff']['path']), task['emperor_handoff']['sha256'])
        numerical = pin(member(review, task['numerical_manifest']['path']), task['numerical_manifest']['sha256'])
        task_status = task['status']
    signature = api['working'].input_signature(bundle)
    if api['working'].input_signature(saved) != signature:
        return None
    numerical_value = read(numerical['path'])
    bound_target = numerical_value.get('target', numerical_value.get('binding', {}).get('target'))
    if bound_target != target or numerical_value.get('outcome') != 'searched':
        return None
    streams = _stream_evidence(numerical, request, api)
    if streams is None:
        return None
    starts = pin(starts['path'], starts['sha256'])
    handoff = read(starts['path'])
    if handoff.get('schema') != 'empress-emperor-branch-starts-v1' or handoff.get('target') != target:
        raise ValueError('Saved numerical starting positions have the wrong identity/schema')
    verifier.recheck()
    return dict(schema='gaia-manager-current-empress-analysis-v1', target=target, status='processed',
                origin='reused_exact_current_numerical_result', reused_numerical_result=True,
                numerical_processing_verified=True, numerical_searches=0,
                input_signature=signature, starts=starts, numerical_manifest=numerical,
                stream_evidence=streams, source_input=source['input_pin'],
                source_plan=plan_pin, scientific_processing_status=task_status,
                scientific_acceptance='Unchanged bounded EMPRESS hypotheses; no detection claim or inferred convergence')


def verify_receipt(receipt, signature):
    if receipt.get('status') != 'processed' or receipt.get('input_signature') != signature:
        raise ValueError('Completed EMPRESS analysis belongs to different current inputs')
    for item in [receipt['starts'], receipt['numerical_manifest'], receipt['source_input'],
                 receipt['source_plan'], *receipt.get('stream_evidence', [])]:
        pin(item['path'], item['sha256'])
    return receipt


def launch_worker(root):
    """A detached queue has its own lock; duplicate launch attempts exit safely."""
    repo = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(repo) + os.pathsep + environment.get('PYTHONPATH', '')
    environment['PYTHONDONTWRITEBYTECODE'] = '1'
    with (Path(root) / 'worker.log').open('ab') as output:
        process = subprocess.Popen([sys.executable, '-B', '-m', 'tools.gaia_manager.empress_processing',
                                    'worker', '--root', str(root)], cwd=repo, env=environment,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    return process.pid


def process_capture(target, capture, reddbank_root, output_root, epoch_sha256, *, workspace=None,
                    start_worker=True):
    """Return a verified current analysis or stage its nonblocking numerical job."""
    api, review, plan, bundle, request, signature = context(target, capture, reddbank_root, workspace)
    identity = hashlib.sha256(canonical(dict(target=target, input_signature=signature,
        config=plan['config'], scientific_source_sha256=plan['scientific_source_sha256']))).hexdigest()
    root = Path(output_root).resolve()
    directory = root / identity
    directory.mkdir(parents=True, exist_ok=True)
    receipt_path = directory / 'processing-receipt.json'
    if receipt_path.exists():
        receipt = verify_receipt(read(receipt_path), signature)
        return {**receipt, 'current_capture_sha256': capture['manifest_sha256'], 'epoch_sha256': epoch_sha256}
    cached = find_cached(target, bundle, request, review, plan, api)
    if cached is not None:
        write_json(receipt_path, cached)
        return {**cached, 'current_capture_sha256': capture['manifest_sha256'], 'epoch_sha256': epoch_sha256}
    job_path = directory / 'job.json'
    if not job_path.exists():
        api['controller']._gzip(directory / 'input-bundle.json.gz', bundle)
        api['controller']._gzip(directory / 'request.json.gz', request)
        local_plan = deepcopy(plan)
        record = dict(input_path='input-bundle.json.gz', input_sha256=digest(directory / 'input-bundle.json.gz'),
                      request_path='request.json.gz', request_sha256=digest(directory / 'request.json.gz'),
                      numerical_dir='numerical', guard=bundle['cohort_dispatch'], input_signature=signature)
        local_plan.update(schema='gaia-manager-empress-numerical-plan-v1', pass_id=identity,
                          targets=[target], target_records={target: record},
                          source_successor_plan=pin(review / 'plan.json'),
                          current_capture=dict(path=capture['path'], sha256=capture['manifest_sha256']))
        write_json(directory / 'plan.json', local_plan)
        write_json(job_path, dict(target=target, identity=identity, input_signature=signature,
            bank_root=str(Path(reddbank_root).resolve()), status='pending', created_utc=utc(),
            plan=pin(directory / 'plan.json'), input=pin(directory / 'input-bundle.json.gz'),
            request=pin(directory / 'request.json.gz')))
    else:
        job = read(job_path)
        for field in ('plan', 'input', 'request'):
            pin(job[field]['path'], job[field]['sha256'])
        if job['input_signature'] != signature or job['target'] != target:
            raise ValueError('Numerical queue identity differs')
        if job.get('status') == 'failed':
            raise ValueError('Prior numerical processing failed and is preserved for review: ' + job.get('error', 'unknown'))
    pid = launch_worker(root) if start_worker else None
    return dict(status='processing', target=target, input_signature=signature,
                numerical_processing_verified=False, numerical_searches=0, queued_job=str(job_path),
                worker_pid=pid, epoch_sha256=epoch_sha256)


def _run_job(path, fd, api, stop):
    job = read(path)
    for field in ('plan', 'input', 'request'):
        pin(job[field]['path'], job[field]['sha256'])
    root = Path(path).parent
    plan = read(job['plan']['path'])
    controller = api['controller']
    record = plan['target_records'][job['target']]
    if shutil.disk_usage(root).free < plan['disk_floor_bytes']:
        return {'status': 'pending', 'reason': 'Frozen EMPRESS disk floor reached'}
    job.update(status='running', started_utc=utc())
    write_json(path, job)
    try:
        outcome = controller._run_task(job['target'], root, record, fd, plan, stop, None)
        if outcome == 'interrupted':
            job['status'] = 'pending'
            write_json(path, job)
            return job
        task = controller.finish_host(root, plan, job['target'], outcome)
        if outcome != 'searched':
            raise RuntimeError('EMPRESS numerical worker did not finish: ' + str(outcome))
        numerical = pin(member(root, task['numerical_manifest']['path']), task['numerical_manifest']['sha256'])
        starts = pin(member(root, task['emperor_handoff']['path']), task['emperor_handoff']['sha256'])
        request = api['storage'].read_gzip(root / record['request_path'])
        streams = _stream_evidence(numerical, request, api)
        if streams is None:
            raise ValueError('New numerical stream belongs to another request')
        receipt = dict(schema='gaia-manager-current-empress-analysis-v1', target=job['target'], status='processed',
            origin='new_current_selection_blind_search', reused_numerical_result=False,
            numerical_processing_verified=True, numerical_searches=len(request['streams']),
            input_signature=job['input_signature'], starts=starts, numerical_manifest=numerical,
            stream_evidence=streams, source_input=job['input'], source_plan=job['plan'],
            scientific_processing_status=task['status'], completed_utc=utc(),
            scientific_acceptance='Bounded EMPRESS hypotheses; exhausted work remains unresolved and never implies detection')
        write_json(root / 'processing-receipt.json', receipt)
        job.update(status='processed', completed_utc=utc())
        write_json(path, job)
        return job
    except Exception as error:
        job.update(status='failed', failed_utc=utc(), error=type(error).__name__ + ': ' + str(error))
        write_json(path, job)
        return job


def worker(root, *, max_targets=25):
    """Borrow the original campaign lock once for at most twelve host workers."""
    root = Path(root).resolve()
    with (root / '.queue.lock').open('a+') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'queue_already_running'}
        jobs = [(path, read(path)) for path in sorted(root.glob('*/job.json'))]
        pending = [(path, job) for path, job in jobs if job['status'] in ('pending', 'running')]
        pending.sort(key=lambda item: (item[1].get('created_utc', ''), item[1]['target']))
        pending = pending[:max_targets]
        if not pending:
            return {'status': 'idle'}
        banks = {job['bank_root'] for _, job in pending}
        if len(banks) != 1:
            raise ValueError('One numerical queue must belong to one ReddBank')
        bank = Path(next(iter(banks)))
        api = modules(bank)
        owner = api['lock'].CampaignLock(bank / 'EMPRESS/campaigns/known-planet-v1/campaign.lock',
                                         metadata_path=root / 'campaign-owner.json')
        if not owner.acquire(blocking=False):
            return {'status': 'campaign_busy', 'pending': len(pending)}
        try:
            stop = threading.Event()
            results = []
            with ThreadPoolExecutor(max_workers=min(12, len(pending))) as pool:
                futures = [pool.submit(_run_job, path, owner.fileno(), api, stop) for path, _ in pending]
                for future in as_completed(futures):
                    results.append(future.result())
            result = dict(status='batch_finished', completed_utc=utc(), targets=results)
            write_json(root / 'last-batch.json', result)
            return result
        finally:
            owner.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['worker'])
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(worker(args.root)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
