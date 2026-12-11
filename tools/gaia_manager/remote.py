"""Verified deployment and the single-owner Sirius CLOAK queue adapter."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_ROOT = '/mnt/beegfs_data/work/reddtea/experiments/gaia_manager_20261203'
DEFAULT_PYTHON = '/mnt/beegfs_data/work/reddtea/experiments/sirius_cloak_9systems_20261202/.venv/bin/python'


def submissions_enabled(config):
    return config.get('sirius', config).get('submissions_enabled', True) is True


def configuration(config):
    settings = dict(host='sirius', work_root=DEFAULT_ROOT, python=DEFAULT_PYTHON,
                    queue='limited', concurrency=2, batch_size=5, batch_parallel=5,
                    memory='48gb')
    settings.update(config.get('sirius', config))
    if not submissions_enabled(config):
        # Older immutable workers reject zero concurrency before any qsub.
        settings['concurrency'] = 0
    root = Path(settings['work_root'])
    if not root.is_absolute() or 'reddtea' not in root.parts or '..' in root.parts:
        raise ValueError('Sirius work_root must be absolute beneath a reddtea directory')
    for key in ('queue', 'memory', 'walltime'):
        if key in settings and not re.fullmatch(r'[A-Za-z0-9_:.-]+', str(settings[key])):
            raise ValueError('Unsafe PBS setting: ' + key)
    for key in ('concurrency','batch_size','batch_parallel'):
        if key == 'concurrency' and not submissions_enabled(config):
            continue
        if not isinstance(settings[key],int) or isinstance(settings[key],bool) or settings[key]<1:
            raise ValueError('PBS '+key+' must be a positive integer')
    if settings['batch_parallel']>settings['batch_size']:
        raise ValueError('Batch parallelism cannot exceed the number of systems')
    return settings


def ssh(settings, command, *, data=None, timeout=180):
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                             '-o', 'ClearAllForwardings=yes', settings['host'], command],
                            input=data, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError('Sirius command failed: ' + result.stderr.decode(errors='replace')[-3000:])
    return result.stdout.decode()


def _python(settings, source, arguments=(), *, data=None, timeout=180):
    return ssh(settings, shlex.join([settings['python'], '-B', '-c', source, *map(str, arguments)]),
               data=data, timeout=timeout)


def _archive(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        for name, path in sorted(files.items()):
            archive.add(path, arcname=name, recursive=False)
    return stream.getvalue()


def _transfer(settings, destination, files):
    """Extract only regular, relative archive members; never overwrite different bytes."""
    code = '''import hashlib,io,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1]).resolve()
assert 'reddtea' in root.parts
root.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as archive:
 for entry in archive:
  rel=pathlib.Path(entry.name)
  if rel.is_absolute() or '..' in rel.parts or not entry.isfile(): raise ValueError('Unsafe archive member')
  path=(root/rel).resolve()
  if not path.is_relative_to(root): raise ValueError('Escaping member')
  data=archive.extractfile(entry).read()
  if path.exists():
   if path.read_bytes()!=data: raise ValueError('Immutable destination differs: '+str(path))
  else:
   path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('xb') as stream: stream.write(data)
print('verified')'''
    _python(settings, code, [destination], data=_archive(files))


def install(config):
    """Pin current code without changing any existing experiment/environment."""
    settings = configuration(config)
    packages = {'astroemperor': PROJECT / 'src' / 'astroemperor',
                'empress': PROJECT.parent / 'empress' / 'src' / 'empress',
                'reddemcee': PROJECT.parent / 'reddemcee' / 'src' / 'reddemcee'}
    files = {'cloak_worker.py': HERE / 'cloak_worker.py'}
    for package, root in packages.items():
        if not root.is_dir():
            raise FileNotFoundError('Scientific package source unavailable: ' + str(root))
        for path in root.rglob('*'):
            if path.is_file() and not any(part in ('__pycache__', '.git') for part in path.relative_to(root).parts):
                files['src/' + package + '/' + path.relative_to(root).as_posix()] = path
    pins = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    identity = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    runtime = settings['work_root'] + '/runtime/' + identity
    _transfer(settings, runtime, files)
    worker = runtime + '/cloak_worker.py'
    settings.update(runtime_root=runtime, worker=worker, runtime_sha256=identity)
    code = '''import json,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve(); assert 'reddtea' in root.parts
root.mkdir(parents=True,exist_ok=True)
path=root/'config.json'; tmp=root/'config.json.tmp'
tmp.write_text(sys.stdin.read()); tmp.replace(path)
print(json.dumps({'installed':str(path)}))'''
    _python(settings, code, [settings['work_root']], data=json.dumps(settings).encode())
    return settings


def _installed(config):
    settings = configuration(config)
    code = "import pathlib,sys; print((pathlib.Path(sys.argv[1])/'config.json').read_text())"
    installed = json.loads(_python(settings, code, [settings['work_root']]))
    settings.update(installed)
    return settings


def deploy_inputs(config, target, prepared):
    if not submissions_enabled(config):
        raise ValueError('CLOAK queue admissions to Sirius are paused')
    generation = str(prepared['generation'])
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]*', value) for value in (target, generation)):
        raise ValueError('Target and generation must be path-safe identifiers')
    export = Path(prepared['export_root']).resolve()
    native = json.loads((export / 'manifest.json').read_text())
    if (native.get('numerical_processing_verified') is not True
            or prepared.get('receipt', {}).get('numerical_processing_verified') is not True):
        raise ValueError('Delivery requires current verified EMPRESS numerical processing')
    settings = _installed(config)
    if not submissions_enabled(settings):
        raise ValueError('CLOAK queue admissions to Sirius are paused')
    files = {path.relative_to(export).as_posix(): path for path in export.rglob('*') if path.is_file()}
    destination = settings['work_root'] + '/inputs/' + target + '/' + generation
    _transfer(settings, destination, files)
    command = shlex.join([settings['python'], '-B', settings['worker'], 'verify',
                          '--export-root', destination, '--target', target])
    checked = json.loads(ssh(settings, command))
    expected = prepared.get('manifest_sha256') or hashlib.sha256((export / 'manifest.json').read_bytes()).hexdigest()
    if checked['manifest_sha256'] != expected or checked['epoch_sha256'] != prepared['epoch_sha256']:
        raise ValueError('Remote input receipt differs from the local pinned generation')
    if checked.get('numerical_processing_verified') is not True:
        raise ValueError('Sirius runtime cannot attest current EMPRESS numerical processing; install the current worker before delivery')
    job_directory = settings['work_root'] + '/jobs/' + target + '/' + generation
    receipt = dict(target=target, generation=generation, status='ready',
                   export_root=destination, job_directory=job_directory,
                   manifest_sha256=expected, epoch_sha256=prepared['epoch_sha256'],
                   worker=settings['worker'], runtime_root=settings['runtime_root'],
                   runtime_sha256=settings['runtime_sha256'],
                   job_name='gm_' + hashlib.sha256((target + ':' + generation).encode()).hexdigest()[:12],
                   settings=config.get('cloak', {}), remote_verified=True,
                   empress_analysis_verified=True)
    code = '''import json,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve(); assert 'reddtea' in root.parts
root.mkdir(parents=True,exist_ok=True); path=root/'job.json'; incoming=json.loads(sys.stdin.read())
if path.exists():
 current=json.loads(path.read_text())
 for key in ('target','generation','manifest_sha256','epoch_sha256'):
  if current[key]!=incoming[key]: raise ValueError('Immutable job pin differs: '+key)
else:
 temporary=root/'job.json.tmp'
 temporary.write_text(json.dumps(incoming,indent=2,sort_keys=True)+'\\n')
 temporary.replace(path)
print(json.dumps(json.loads(path.read_text())))'''
    return json.loads(_python(settings, code, [job_directory], data=json.dumps(receipt).encode()))


def tick(config):
    settings = _installed(config)
    if not submissions_enabled(config) or not submissions_enabled(settings):
        return reconcile(config)
    return json.loads(ssh(settings, shlex.join([settings['python'], '-B', settings['worker'],
                                              'tick', '--root', settings['work_root']])))


def submit_target(config, target, deployment):
    """Compatibility entrypoint; the remote queue remains the only submitter."""
    records = tick(config)
    return next(row for row in records if row['target'] == target and
                row['generation'] == deployment['generation'])


def reconcile(config):
    settings = _installed(config)
    return json.loads(ssh(settings, shlex.join([settings['python'], '-B', settings['worker'],
                                              'reconcile', '--root', settings['work_root']])))


def ensure_scheduler(config):
    settings = _installed(config)
    marker = '# gaia-manager-cloak-' + hashlib.sha256(settings['work_root'].encode()).hexdigest()[:12]
    if not submissions_enabled(config) or not submissions_enabled(settings):
        code = '''import fcntl,json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); marker=sys.argv[2]
with (root/'.tick.lock').open('a+') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX)
 path=root/'config.json'; value=json.loads(path.read_text())
 if int(value.get('concurrency',2))>0: value['resume_concurrency']=value['concurrency']
 value.update(submissions_enabled=False,concurrency=0)
 temporary=root/'config.json.pause.tmp'; temporary.write_text(json.dumps(value,indent=2)+'\\n'); temporary.replace(path)
 old=subprocess.run(['crontab','-l'],capture_output=True,text=True,timeout=20)
 if old.returncode not in (0,1): raise RuntimeError(old.stderr)
 lines=[entry for entry in old.stdout.splitlines() if marker not in entry]
 body='\\n'.join(lines)+('\\n' if lines else '')
 if body!=old.stdout: subprocess.run(['crontab','-'],input=body,text=True,check=True,timeout=20)
print(json.dumps({'installed':False,'submissions_enabled':False,'status':'paused'}))'''
        return json.loads(_python(settings, code, [settings['work_root'],marker]))
    command = shlex.join([settings['python'], '-B', settings['worker'], 'tick', '--root', settings['work_root']])
    line = '*/30 * * * * ' + command + ' >> ' + shlex.quote(settings['work_root'] + '/scheduler.log') + ' 2>&1 ' + marker
    code = '''import json,subprocess,sys
marker,line=sys.argv[1:]
old=subprocess.run(['crontab','-l'],capture_output=True,text=True)
if old.returncode not in (0,1): raise RuntimeError(old.stderr)
lines=[entry for entry in old.stdout.splitlines() if marker not in entry]
lines.append(line)
body='\\n'.join(lines)+'\\n'
if body!=old.stdout:
 subprocess.run(['crontab','-'],input=body,text=True,check=True)
print(json.dumps({'installed':True,'schedule':'*/30 * * * *','entry':line}))'''
    return json.loads(_python(settings, code, [marker, line]))
