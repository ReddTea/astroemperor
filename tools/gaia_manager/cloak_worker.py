#!/usr/bin/env python3
"""Sirius-side durable CLOAK queue. Standard library only until a PBS fit starts.

Only this worker submits jobs. A submission with an uncertain outcome is never
repeated automatically. Computational receipts bind the exact input generation;
scientific convergence and candidate acceptance are recorded separately.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import traceback


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def emit(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def safe_root(path):
    root = Path(path).resolve()
    if not root.is_absolute() or 'reddtea' not in root.parts:
        raise ValueError('Remote writes must resolve beneath a reddtea directory')
    return root


def member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe export member: ' + name)
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Export member escapes its root: ' + name)
    return path


def verify_export(path, target, expected_manifest=None):
    root = Path(path).resolve()
    actual = digest(root / 'manifest.json')
    if expected_manifest is not None and actual != expected_manifest:
        raise ValueError('EMPRESS manifest changed')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('schema') != 'empress-emperor-export-v1':
        raise ValueError('A native EMPRESS export is required')
    record = manifest['targets'][target]
    for name, pin in manifest.get('files', {}).items():
        expected = pin['sha256'] if isinstance(pin, dict) else pin
        if digest(member(root, name)) != expected:
            raise ValueError('Export member checksum differs: ' + name)
    for pin in record.get('rv_datasets', []) + record.get('am_files', []) + [record['starts']]:
        if digest(member(root, pin['path'])) != pin['sha256']:
            raise ValueError('Target input checksum differs: ' + pin['path'])
    am = [pin for pin in record.get('am_files', [])
          if Path(pin['path']).name.endswith(('_gdr4.vot', '_gdr4.csv'))]
    if not am:
        raise ValueError('No registered GDR4 epoch input')
    processed = manifest.get('numerical_processing_verified') is True
    if processed:
        analysis = json.loads(member(root, 'inputs/empress-analysis.json').read_text())
        if (analysis.get('status') != 'processed' or analysis.get('numerical_processing_verified') is not True
                or analysis.get('target') != target
                or analysis.get('starts', {}).get('sha256') != record['starts']['sha256']
                or digest(member(root, 'inputs/empress-numerical-manifest.json')) !=
                   analysis.get('numerical_manifest', {}).get('sha256')):
            raise ValueError('Native export lacks an exactly bound current EMPRESS numerical analysis')
    return {'manifest_sha256': actual, 'files_verified': len(manifest.get('files', {})),
            'epoch_sha256': digest(member(root, am[0]['path'])),
            'numerical_processing_verified': processed}


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.tick.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def job_records(root):
    return [(path, json.loads(path.read_text())) for path in sorted(root.glob('jobs/*/*/job.json'))]


ACTIVE = frozenset(('cloaking', 'submitting', 'submission_unknown'))


def batch_records(root):
    return [(path, json.loads(path.read_text())) for path in sorted(root.glob('batches/*/batch.json'))]


def computational_result(report):
    """A completed numerical program may have inconclusive scientific evidence."""
    if not isinstance(report, dict) or not isinstance(report.get('runs', []), list):
        return False, [{'error':'Malformed CLOAK computational report'}]
    runs = report.get('runs', [])
    if any(not isinstance(run, dict) for run in runs):
        return False, [{'error':'Malformed CLOAK run record'}]
    errors = [run for run in runs if run.get('error') or run.get('status') in
              ('failed', 'error', 'cancelled', 'unfitted')]
    valid_end = report.get('termination') in ('queue_exhausted', 'max_models', 'time_budget')
    return bool(report.get('executed') and runs and valid_end and not errors), errors


def _scheduler(job, run=subprocess.run):
    result = run(['/opt/pbs/bin/qstat', '-xf', job['job_id']], capture_output=True,
                 text=True, timeout=30)
    if result.returncode:
        return {'state': 'unknown', 'detail': result.stderr.strip()[-1000:]}
    state = re.search(r'^\s*job_state\s*=\s*(\S+)', result.stdout, re.M)
    exit_code = re.search(r'^\s*Exit_status\s*=\s*(-?\d+)', result.stdout, re.M)
    return {'state': state.group(1) if state else 'unknown',
            'exit_status': int(exit_code.group(1)) if exit_code else None}


def verified_success(directory, job):
    """A child exit code alone cannot establish computational completion."""
    try:
        receipt = json.loads((directory / 'computational_success.json').read_text())
        if not isinstance(receipt, dict):
            return False
        bound = all(receipt.get(key) == job.get(key) for key in
                    ('target', 'generation', 'manifest_sha256', 'epoch_sha256'))
        report = directory / 'output' / 'execution_report.json'
        return bool(bound and receipt.get('computational_success') is True
                    and receipt.get('mode') == 'GDR4_ONLY' and report.is_file()
                    and digest(report) == receipt.get('report_sha256')
                    and computational_result(json.loads(report.read_text()))[0])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def reconcile_jobs(root, run=subprocess.run):
    records = []
    observations = {}
    batches = batch_records(root)
    accepted = {}
    for _, batch in batches:
        if batch.get('job_id'):
            for item in batch['members']:
                accepted[(item['target'], item['generation'])] = (batch, item)

    def scheduler(job):
        identifier = job['job_id']
        if identifier not in observations:
            observations[identifier] = _scheduler(job, run)
        return observations[identifier]

    for path, job in job_records(root):
        parent = accepted.get((job['target'], job['generation']))
        if parent is not None:
            batch, item = parent
            matches = all(job.get(key) == item.get(key) for key in
                          ('target','generation','manifest_sha256','epoch_sha256'))
            if matches:
                # qsub may have succeeded immediately before the coordinator
                # crashed while updating member files. Recover its parent ID
                # before consulting markers or the scheduler; never resubmit.
                if not job.get('job_id'):
                    job.update(job_id=batch['job_id'], batch_id=batch['batch_id'],
                               batch_directory=batch['batch_directory'])
                if job.get('status') in ('ready','submitting','submission_unknown'):
                    job['status'] = 'cloaking'
            elif job.get('status') in ('ready','submitting','submission_unknown'):
                job.update(status='blocked', error='Accepted PBS batch membership input pins differ')
        marker = path.parent / 'computational_success.json'
        failed = path.parent / 'failure.json'
        if marker.is_file():
            verified = verified_success(path.parent, job)
            job.update(status='cloaked' if verified else 'failed',
                       computational_success=bool(verified), receipt=str(marker))
            if not verified:
                job['error'] = 'Computational receipt does not match pinned generation/report'
        elif failed.is_file():
            job.update(status='failed', computational_success=False,
                       failure=json.loads(failed.read_text()))
        elif job.get('job_id') and job.get('status') not in ('cloaked', 'failed'):
            observation = scheduler(job)
            job['scheduler'] = observation
            if observation['state'] == 'F':
                job.update(status='failed', computational_success=False,
                           error='PBS finished without a verified computational success receipt')
            elif observation['state'] in ('Q', 'R', 'H', 'W', 'T', 'E', 'S', 'B'):
                job['status'] = 'cloaking'
            # Missing PBS history is uncertain, never proof of successful execution.
        job['checked_utc'] = now()
        emit(path, job)
        records.append(job)
    by_member = {(job['target'], job['generation']): job for job in records}
    for path, batch in batches:
        if batch.get('job_id') and batch.get('status') in ACTIVE:
            observation = scheduler(batch)
            batch['scheduler'] = observation
            if observation['state'] == 'F':
                statuses = [by_member.get((item['target'], item['generation']), {}).get('status')
                            for item in batch['members']]
                batch['status'] = 'completed' if all(status == 'cloaked' for status in statuses) else 'failed'
            elif observation['state'] in ('Q', 'R', 'H', 'W', 'T', 'E', 'S', 'B'):
                batch['status'] = 'cloaking'
            batch['checked_utc'] = now()
            emit(path, batch)
    emit(root / 'targets_cloaking_cloaked.json', records)
    return records


def _script(batch, config):
    python = config['python']
    worker = batch['worker']
    work = Path(batch['batch_directory'])
    return '\n'.join([
        '#!/usr/bin/env bash', '#PBS -N ' + batch['job_name'],
        '#PBS -q ' + config.get('queue', 'limited'),
        '#PBS -l select=1:ncpus=' + str(batch['parallel']) + ':mem=' + config.get('memory', '48gb'),
        '#PBS -l walltime=' + config.get('walltime', '72:00:00'), '#PBS -j oe',
        '#PBS -o ' + str(work / 'pbs.log'), 'set -euo pipefail',
        'cd -- ' + shlex.quote(str(work)),
        'export PATH=' + shlex.quote(str(Path(python).parent)) + ':"$PATH"',
        'unset PYTHONPATH',
        'unset PYTHONHOME', 'export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg',
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
        'export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1',
        'exec ' + shlex.join([python, '-B', '-u', worker, 'run-batch', '--batch', str(work / 'batch.json')]), ''])


def active_requests(root, records):
    """Count PBS requests, retaining claims even after a partial staging crash."""
    requests, targets = set(), set()
    parent_keys = {}
    for _, batch in batch_records(root):
        key = ('pbs', batch['job_id']) if batch.get('job_id') else ('batch', batch['batch_id'])
        parent_keys[batch['batch_id']] = key
        if batch.get('status') in ACTIVE:
            requests.add(key)
            targets.update(item['target'] for item in batch['members'])
    for job in records:
        if job.get('status') in ACTIVE:
            key = (('pbs', job['job_id']) if job.get('job_id') else
                   parent_keys.get(job['batch_id'], ('batch', job['batch_id'])) if job.get('batch_id') else
                   ('single', job['target'], job['generation']))
            requests.add(key)
            targets.add(job['target'])
    return requests, targets


def tick(root, config, run=subprocess.run, only=None):
    root = safe_root(root)
    with locked(root):
        records = reconcile_jobs(root, run)
        if config.get('submissions_enabled', True) is not True:
            emit(root / 'last_tick.json', {'checked_utc': now(), 'status': 'submissions_paused',
                                          'jobs': len(records)})
            return records
        requests, active_targets = active_requests(root, records)
        active = len(requests)
        limit = int(config.get('concurrency', 2))
        if limit < 1:
            raise ValueError('CLOAK concurrency must be positive')
        batch_size = config.get('batch_size', 5)
        parallel = config.get('batch_parallel', 5)
        allow_partial = config.get('allow_partial_batch', False)
        if type(batch_size) is not int or batch_size != 5:
            raise ValueError('Future CLOAK requests require batch_size=5')
        if type(parallel) is not int or not 1 <= parallel <= 5:
            raise ValueError('CLOAK batch_parallel must be between one and five')
        if type(allow_partial) is not bool:
            raise ValueError('allow_partial_batch must be an explicit boolean')
        ready = []
        selected_targets = set()
        for path, job in job_records(root):
            if job.get('status') != 'ready' or (only and job['target'] != only):
                continue
            if job['target'] in active_targets or job['target'] in selected_targets:
                continue
            try:
                verified = verify_export(job['export_root'], job['target'], job['manifest_sha256'])
                if verified.get('numerical_processing_verified') is not True:
                    raise ValueError('Current EMPRESS numerical analysis is required before CLOAK submission')
            except (ValueError, OSError, KeyError, TypeError) as error:
                job.update(status='blocked', error=str(error),
                           blocked_reason='current_numerical_empress_analysis_unverified')
                emit(path, job)
                continue
            ready.append((path, job))
            selected_targets.add(job['target'])
        while active < limit and ready:
            if len(ready) < batch_size and not allow_partial:
                break
            admitted, ready = ready[:batch_size], ready[batch_size:]
            members = [{key: job[key] for key in ('target', 'generation', 'manifest_sha256', 'epoch_sha256')}
                       | {'job': str(path)} for path, job in admitted]
            identity = hashlib.sha256(json.dumps(members, sort_keys=True).encode()).hexdigest()
            directory = root / 'batches' / identity
            directory.mkdir(parents=True, exist_ok=True)
            batch_path = directory / 'batch.json'
            if batch_path.exists():
                # A previously claimed request is never submitted again, even
                # if a crash occurred before its member files were updated.
                raise ValueError('Preserving an existing CLOAK batch claim: ' + identity)
            batch = dict(schema='gaia-manager-cloak-batch-v1', batch_id=identity,
                         batch_directory=str(directory), members=members, status='submitting',
                         submitted_utc=now(), job_name='gmb_' + identity[:12],
                         worker=config.get('worker', str(Path(__file__).resolve())),
                         python=config['python'], parallel=min(parallel, len(members)))
            # The batch claim precedes every member claim and qsub. It reserves
            # all five targets even if the coordinator crashes between writes.
            emit(batch_path, batch)
            script = directory / 'run.pbs'
            script.write_text(_script(batch, config))
            for path, job in admitted:
                job.update(status='submitting', submitted_utc=batch['submitted_utc'],
                           batch_id=identity, batch_directory=str(directory), script=str(script))
                emit(path, job)
            try:
                submitted = run(['/opt/pbs/bin/qsub', str(script)], capture_output=True,
                                text=True, timeout=45, cwd=directory)
                job_id = submitted.stdout.strip()
                if submitted.returncode or not re.fullmatch(r'\d+(?:\[[^\]]*\])?\.\S+', job_id):
                    batch.update(status='submission_unknown',
                               error='qsub outcome requires review',
                               qsub_stdout=job_id[-1000:], qsub_stderr=submitted.stderr[-1000:])
                else:
                    batch.update(status='cloaking', job_id=job_id)
            except (OSError, subprocess.SubprocessError) as exc:
                batch.update(status='submission_unknown', error=type(exc).__name__ + ': ' + str(exc))
            emit(batch_path, batch)
            for path, job in admitted:
                job.update(status=batch['status'])
                if batch.get('job_id'):
                    job['job_id'] = batch['job_id']
                if batch.get('error'):
                    job['error'] = batch['error']
                emit(path, job)
            active += 1
        records = [job for _, job in job_records(root)]
        emit(root / 'targets_cloaking_cloaked.json', records)
        emit(root / 'last_tick.json', {'checked_utc': now(), 'jobs': len(records), 'active': active,
                                     'active_pbs_requests': active, 'batch_size': batch_size,
                                     'waiting_for_full_batch': len(ready) if len(ready) < batch_size else 0})
        return records


def run_batch(path, run=subprocess.run):
    """Run five independently pinned target processes within one PBS request."""
    batch = json.loads(Path(path).read_text())
    directory = safe_root(batch['batch_directory'])
    members = batch['members']
    if not 1 <= len(members) <= 5 or len({item['target'] for item in members}) != len(members):
        raise ValueError('A CLOAK batch requires at most five distinct targets')
    parallel = batch['parallel']
    if type(parallel) is not int or not 1 <= parallel <= len(members):
        raise ValueError('Invalid target concurrency for this PBS batch')
    with (directory / '.run.lock').open('a+') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 2
        status_path = directory / 'batch-status.json'
        if status_path.exists():
            # No repeated target attempts after a prior dispatched batch, even
            # when PBS reruns a request after interrupting its parent process.
            return 0 if json.loads(status_path.read_text()).get('status') == 'completed' else 2
        report = dict(schema='gaia-manager-cloak-batch-execution-v1', batch_id=batch['batch_id'],
                      status='running', started_utc=now(), parallel=parallel,
                      pbs_job_id=os.environ.get('PBS_JOBID'), targets={})
        emit(status_path, report)

        def execute(item):
            job_path = Path(item['job'])
            result = dict(target=item['target'], generation=item['generation'], started_utc=now())
            try:
                job = json.loads(job_path.read_text())
                if job.get('batch_id') != batch['batch_id'] or any(job.get(key) != item[key] for key in
                        ('target', 'generation', 'manifest_sha256', 'epoch_sha256')):
                    raise ValueError('Target job differs from its immutable PBS batch membership')
                destination = safe_root(job['job_directory'])
                environment = os.environ.copy()
                environment.update(PYTHONPATH=str(Path(job['runtime_root']) / 'src'),
                    PATH=str(Path(batch['python']).parent) + os.pathsep + environment.get('PATH', ''),
                    PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
                environment.update({name:'1' for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})
                command = [batch['python'], '-B', '-u', job['worker'], 'run', '--job', str(job_path)]
                result.update(command=command, log=str(destination / 'pbs.log'))
                with (destination / 'pbs.log').open('ab') as log:
                    completed = run(command, cwd=destination, env=environment, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
                result.update(returncode=completed.returncode,
                              status='completed' if completed.returncode == 0 else 'failed')
                if completed.returncode == 0 and not verified_success(destination, job):
                    raise ValueError('Target process exited without a verified computational success receipt')
            except Exception as error:
                result.update(status='failed', error=type(error).__name__ + ': ' + str(error))
            if result['status'] == 'failed':
                destination = Path(item['job']).parent
                failure = destination / 'failure.json'
                if not failure.exists() and not (destination / 'computational_success.json').exists():
                    emit(failure, dict(target=item['target'], generation=item['generation'],
                         batch_id=batch['batch_id'], failed_utc=now(),
                         error=result.get('error', 'Target process exited with code ' + str(result.get('returncode')))))
            result['completed_utc'] = now()
            return result

        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = [executor.submit(execute, item) for item in members]
            for future in as_completed(futures):
                result = future.result()
                report['targets'][result['target']] = result
                emit(status_path, report)
        success = all(result['status'] == 'completed' for result in report['targets'].values())
        report.update(status='completed' if success else 'finished_with_failures', completed_utc=now())
        emit(status_path, report)
        return 0 if success else 1


def run_target(path):
    job = json.loads(Path(path).read_text())
    directory = safe_root(job['job_directory'])
    try:
        verified = verify_export(job['export_root'], job['target'], job['manifest_sha256'])
        if verified.get('numerical_processing_verified') is not True:
            raise ValueError('Current EMPRESS numerical analysis is required before numerical inference')
        if verified['epoch_sha256'] != job['epoch_sha256']:
            raise ValueError('Epoch identity differs from deployment receipt')
        # Per-job lock also rejects accidental duplicate qsub/manual invocations.
        with (directory / '.run.lock').open('a+') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 2  # A duplicate invocation must not mark the live fit failed.
            output = directory / 'output'
            if output.exists():
                raise FileExistsError('Preserving existing output; use a new reviewed generation')
            output.mkdir()
            os.chdir(directory)
            for name, relative in (('MPLCONFIGDIR', 'cache/matplotlib'),
                                   ('IPYTHONDIR', 'cache/ipython'), ('TMPDIR', 'tmp')):
                cache = directory / relative
                cache.mkdir(parents=True, exist_ok=True)
                os.environ[name] = str(cache)
            from astroemperor.cloak.empress import plan_empress_search
            from astroemperor.cloak.search import execute_suggestions
            from astroemperor.cloak.activity_workflow import json_value
            import numpy as np
            import astroemperor
            import empress
            import reddemcee
            settings = job.get('settings', {})
            setup = settings.get('setup', [12, 256, 40000, 1])
            search = dict(max_models=20, max_planets=5, max_signals=5, max_depth=16,
                          minimum_log_bayes_factor=3., evidence_uncertainty_multiplier=0.,
                          expand_inconclusive=False, time_budget_seconds=250000)
            search.update(settings.get('search', {}))
            seed = int(hashlib.sha256((job['target'] + ':' + job['generation']).encode()).hexdigest()[:8], 16)
            np.random.seed(seed)
            preparation = plan_empress_search(job['export_root'], job['target'],
                config={'mode': 'GDR4_ONLY'}, output_directory=output / 'preparation',
                search_config={key: search[key] for key in ('max_planets', 'max_signals')},
                pre_analysis_config={'seed': seed, 'max_frequencies': 20000,
                                     'stellar_catalogue': False, 'simbad': False},
                engine='reddemcee', engine_config={'setup': setup, 'ntemps': setup[0],
                    'vectorised': True, 'betas': list(np.r_[np.geomspace(1., .001, setup[0] - 1), 0.])},
                run_config={'burnin': .5, 'thin': 10, 'adaptation_batches': 1,
                            'adaptation_nsweeps': setup[2] // 2})
            emit(output / 'preparation_audit.json', json_value(preparation['audit']))
            if preparation['bundle'] is None:
                raise ValueError('Native GDR4_ONLY preparation blocked: ' + str(preparation['audit']))
            bundle = preparation['bundle']
            for suggestion in bundle['suggestions']:
                scientific = suggestion['configuration']
                scientific.update(backend_bool=True, multiprocess_method=1)
                for key in scientific:
                    if key.startswith('plot_') and isinstance(scientific[key], dict):
                        scientific[key]['plot'] = key in ('plot_all', 'plot_keplerian_model',
                                                       'plot_gdr4', 'plot_betas', 'plot_rates')
            emit(output / 'search_plan.json', bundle)
            emit(output / 'runtime.json', {'seed': seed, 'python': sys.executable,
                 'packages': {name: {'path': module.__file__, 'version': getattr(module, '__version__', None)}
                              for name, module in (('astroemperor', astroemperor), ('empress', empress), ('reddemcee', reddemcee))},
                 'pbs_job_id': os.environ.get('PBS_JOBID'), 'mode': 'GDR4_ONLY'})
            report_path = output / 'execution_report.json'
            report = execute_suggestions(bundle, execute=True, config=search,
                                         output_directory=output / 'search', output=report_path)
            success, errors = computational_result(report)
            if not success:
                raise RuntimeError('CLOAK numerical program failed: ' + json.dumps(errors))
            receipt = {key: job[key] for key in ('target', 'generation', 'manifest_sha256', 'epoch_sha256')}
            receipt.update(schema='gaia-manager-cloak-computational-success-v1',
                           computational_success=True, completed_utc=now(),
                           mode='GDR4_ONLY', report_sha256=digest(report_path),
                           models=len(report['runs']), termination=report['termination'],
                           scientific_results=[run.get('evidence', {}) for run in report['runs']],
                           acceptance_policy='Program completed; scientific convergence and evidence are not completion gates')
            emit(directory / 'computational_success.json', receipt)
            return 0
    except Exception as exc:
        emit(directory / 'failure.json', {'target': job['target'], 'generation': job['generation'],
             'failed_utc': now(), 'error': type(exc).__name__ + ': ' + str(exc),
             'traceback': traceback.format_exc()})
        traceback.print_exc()
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('tick', 'reconcile', 'run', 'run-batch', 'verify'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--target')
    parser.add_argument('--export-root', type=Path)
    args = parser.parse_args(argv)
    if args.action == 'run':
        return run_target(args.job)
    if args.action == 'run-batch':
        return run_batch(args.batch)
    if args.action == 'verify':
        print(json.dumps(verify_export(args.export_root, args.target)))
        return 0
    root = safe_root(args.root)
    if args.action == 'tick':
        config = json.loads((root / 'config.json').read_text())
        records = tick(root, config, only=args.target)
    else:
        with locked(root):
            records = reconcile_jobs(root)
    print(json.dumps(records, allow_nan=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
