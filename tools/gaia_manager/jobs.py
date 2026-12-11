"""Deterministic OS jobs for three disjoint download queues and local upkeep."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import fcntl
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import plistlib
import re
import shutil
import signal
import shlex
import subprocess
import sys
import tempfile
import time

from .state import atomic, utc, write_json

SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ClearAllForwardings=yes']


def _queue_id(config):
    value=str(config.get('download_queue_id','main'))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',value):
        raise ValueError('Unsafe download queue identifier')
    return value


def command(argv, **kwargs):
    result = subprocess.run(list(map(str,argv)),capture_output=True,text=True,**kwargs)
    if result.returncode:
        raise RuntimeError('Command failed: '+str(argv[0])+': '+result.stderr[-1500:])
    return result.stdout


def _bounded_collection_process(argv, *, timeout, capture_output=False, text=False, **kwargs):
    """End the collector's entire rsync/auditor process group on a timeout."""
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    process=subprocess.Popen(argv,start_new_session=True,text=text,**kwargs)
    try:
        stdout,stderr=process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.communicate()
        raise
    return subprocess.CompletedProcess(argv,process.returncode,stdout,stderr)


_SHA = re.compile(r'[0-9a-f]{64}\Z')
_PORTABLE = frozenset(('products','raw','proofs','objects','receipts'))
_AIP_PUBLIC_CONTRACT = frozenset(('contract.json','aip_release.html','aip_astrometry.html',
                                'esa_astrometry.html','esa_photometry.html'))


def _hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def _pins(value):
    if isinstance(value,dict):
        if isinstance(value.get('path'),str) and _SHA.fullmatch(str(value.get('sha256',''))):
            yield value
        for item in value.values():
            if isinstance(item,(dict,list)):
                yield from _pins(item)
    elif isinstance(value,list):
        for item in value:
            yield from _pins(item)


def _portable_path(path, source_root):
    """Only pinned acquisition artifacts can enter a transfer, never auth."""
    if not isinstance(path,str) or any(char in path for char in ('\0','\n','\r','\\')):
        raise ValueError('Unsafe acquisition path')
    relative = PurePosixPath(path)
    if relative.is_absolute():
        relative = relative.relative_to(PurePosixPath(source_root))
    public_aip=(relative.parts[:2]==('aip','raw') or
                relative.parts[:3]==('aip','jobs','snapshots') or
                len(relative.parts)==4 and relative.parts[:3]==('aip','jobs','recoveries')
                and re.fullmatch(r'[0-9a-f]{64}\.json',relative.parts[3]) is not None or
                len(relative.parts)==2 and relative.parts[0]=='aip-contract'
                and relative.parts[1] in _AIP_PUBLIC_CONTRACT)
    if (not relative.parts or relative.parts[0] not in _PORTABLE and not public_aip
            or any(part in ('','..') or part.startswith('.') for part in relative.parts)):
        raise ValueError('Path is outside portable acquisition artifacts')
    return relative.as_posix()


def _regular(root, relative):
    root=Path(root).resolve();path=root/relative
    if not path.resolve().is_relative_to(root):
        return None
    current=path
    while current!=root:
        if current.is_symlink():
            return None
        current=current.parent
    return path if path.is_file() else None


def _status_snapshot(settings, timeout):
    if not settings.get('host'):
        return (Path(settings['root'])/'status.json').read_bytes()
    source="import pathlib,sys;sys.stdout.buffer.write((pathlib.Path(sys.argv[1])/'status.json').read_bytes())"
    # Large checkpoints repeat source/proof metadata and compress strongly.
    # SSH compression is scoped to this read; rsync and worker transports keep
    # their own settings. Binary capture also preserves exact checkpoint bytes
    # rather than normalizing newlines through subprocess text mode.
    result=_bounded_collection_process([*SSH,'-o','Compression=yes',settings['host'],
        shlex.join([settings['python'],'-B','-c',source,settings['root']])],
        timeout=timeout,capture_output=True,text=False)
    if result.returncode:
        raise RuntimeError('Remote worker status transfer failed')
    return result.stdout


def _collect_host(config, host, settings):
    """Freeze one status, copy its exact pin closure, publish only coherent rows."""
    started=time.monotonic()
    budget=float(config.get('collect_host_seconds',180))
    deadline=started+budget
    commit_reserve=min(float(config.get('collect_commit_seconds',15)),max(.1,budget*.2))
    root=Path(config.get('collected_downloads_root',Path(config['state_root'])/'collected-downloads'))
    spool_root=root/host
    spool_root.mkdir(parents=True,exist_ok=True)
    status_budget=float(config.get('collect_status_seconds',30))
    if not 1<=status_budget<=600:
        raise ValueError('Collection status transfer budget must be 1..600 seconds')
    raw=_status_snapshot(settings,max(.1,min(status_budget,deadline-time.monotonic())))
    original=json.loads(raw)
    if (not isinstance(original,dict) or original.get('schema')!='gaia-manager-download-worker-v1'
            or not isinstance(original.get('done'),dict) or original.get('host')!=host):
        raise ValueError('Worker status identity/schema differs')
    source_sha=hashlib.sha256(raw).hexdigest()
    incoming=spool_root/'incoming'
    incoming.mkdir(exist_ok=True)
    objects=root/'objects'
    objects.mkdir(exist_ok=True)
    memo={};resolved={};wanted={};issues=[];transfers=[]

    def check(path,expected):
        if path is None or not path.is_file() or path.is_symlink():
            return False
        stat=path.stat();key=(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,expected)
        if key not in memo:
            memo[key]=_hash(path)==expected
        return memo[key]

    def object_path(checksum,name):
        suffix=PurePosixPath(name).suffix.lower()
        if not re.fullmatch(r'\.[a-z0-9]{1,12}',suffix):suffix='.bin'
        return objects/checksum/('payload'+suffix)

    def retain(source,expected,name):
        destination=object_path(expected,name)
        if destination.exists():
            if not check(destination,expected):raise ValueError('Immutable collected object changed')
            return destination
        destination.parent.mkdir(parents=True,exist_ok=True)
        fd,temporary=tempfile.mkstemp(prefix='.collect-',dir=destination.parent)
        os.close(fd)
        try:
            shutil.copyfile(source,temporary)
            if _hash(temporary)!=expected:raise ValueError('Acquisition file changed during collection')
            # A second host may retain identical bytes concurrently.
            try:os.link(temporary,destination)
            except FileExistsError:
                if not check(destination,expected):raise ValueError('Collected object promotion conflict')
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination

    def retain_raw(content,name):
        checksum=hashlib.sha256(content).hexdigest();destination=object_path(checksum,name)
        if not destination.exists():
            destination.parent.mkdir(parents=True,exist_ok=True)
            fd,temporary=tempfile.mkstemp(prefix='.metadata-',dir=destination.parent)
            try:
                with os.fdopen(fd,'wb') as stream:stream.write(content)
                try:os.link(temporary,destination)
                except FileExistsError:pass
            finally:Path(temporary).unlink(missing_ok=True)
        if not check(destination,checksum):raise ValueError('Collected metadata object changed')
        return destination

    def locate(item):
        relative=_portable_path(item['path'],settings['root']);checksum=item['sha256'];key=(relative,checksum)
        if key in resolved:return resolved[key]
        if time.monotonic()>=deadline:
            wanted[key]=relative
            return None
        candidates=[object_path(checksum,relative)]
        archived=Path(config['state_root'])/'objects'/checksum
        if archived.is_dir():candidates.extend(archived.glob('payload.*'))
        previous=Path(config['state_root'])/'downloads'/host
        for base in (previous,incoming):
            candidates.append(_regular(base,relative))
        if not settings.get('host'):candidates.append(_regular(settings['root'],relative))
        for candidate in candidates:
            if check(candidate,checksum):
                resolved[key]=retain(candidate,checksum,relative)
                return resolved[key]
        wanted[key]=relative
        return None

    def transfer():
        # Reuse complete files from an interrupted previous rsync before asking
        # for bytes again. Leave time to validate and commit after a timeout.
        for relative,checksum in list(wanted):
            if (relative,checksum) not in resolved:
                locate({'path':relative,'sha256':checksum})
        missing=sorted({relative for key,relative in wanted.items() if key not in resolved})
        remaining=deadline-time.monotonic()-commit_reserve
        if not missing or not settings.get('host') or remaining<=0:return
        maximum=int(config.get('collect_max_files',20000))
        missing=missing[:maximum]
        listing=spool_root/'files-from.txt';listing.write_text(''.join(name+'\n' for name in missing))
        remaining=max(.1,remaining)
        argv=['rsync','-rt','--partial','--timeout='+str(max(1,min(30,int(remaining)))),
              '-e',shlex.join(SSH),'--files-from='+str(listing),
              settings['host']+':'+settings['root'].rstrip('/')+'/',str(incoming)+'/']
        try:
            result=_bounded_collection_process(argv,capture_output=True,text=True,timeout=remaining)
            transfers.append({'files_requested':len(missing),'returncode':result.returncode})
        except subprocess.TimeoutExpired:
            transfers.append({'files_requested':len(missing),'error_class':'TimeoutExpired'})

    rows=original['done']
    def selection_for(saved):
        if not isinstance(saved,dict):return {}
        return saved.get('availability_selection' if saved.get('unavailable') else 'selection',{})
    # First obtain direct artifact/proof pins; then discover only the original
    # TAP proof's required raw response and retrieval receipt, never credentials.
    for saved in rows.values():
        values= saved.get('artifact') if isinstance(saved,dict) and 'artifact' in saved else (
            selection_for(saved).get('source_response'))
        for item in _pins(values):
            try:locate(item)
            except (ValueError,OSError):pass
    transfer()
    for saved in rows.values():
        proof_pin=selection_for(saved).get('source_response')
        if proof_pin:
            try:
                path=locate(proof_pin)
                if path is not None:
                    proof=json.loads(path.read_text())
                    if proof.get('schema')!='empress-gaia-actual-catalogue-response-reference-v1':
                        raise ValueError('Unsupported catalogue response proof')
                    for item in _pins(proof):
                        locate(item)
            except (ValueError,OSError,KeyError,TypeError):pass
    transfer()
    linked={}

    def normalized_pin(item):
        path=locate(item)
        if path is None:raise FileNotFoundError('Required pinned acquisition artifact unavailable')
        relative='objects/'+item['sha256']+'/'+path.name
        linked[relative]=path
        value={key:normalize(child) if isinstance(child,(dict,list)) else child for key,child in item.items()}
        return {**value,'path':relative,'original_path':item['path']}

    def normalize(value):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and _SHA.fullmatch(str(value.get('sha256',''))):
                return normalized_pin(value)
            return {key:normalize(item) for key,item in value.items()}
        if isinstance(value,list):return [normalize(item) for item in value]
        return value

    done={}
    for key,saved in rows.items():
        if time.monotonic()>=deadline:
            issues.append({'key':key,'error_class':'CollectionBudgetExceeded'});continue
        try:
            value=deepcopy(saved)
            if 'artifact' in value:
                value['artifact']=normalize(value['artifact'])
            else:
                selection=selection_for(value);original_pin=selection['source_response']
                proof_path=locate(original_pin)
                if proof_path is None:raise FileNotFoundError('Original response proof unavailable')
                proof=json.loads(proof_path.read_text())
                if proof.get('schema')!='empress-gaia-actual-catalogue-response-reference-v1':
                    raise ValueError('Unsupported catalogue response proof')
                proof=normalize(proof)
                proof['collector_original_worker_proof']=normalized_pin(original_pin)
                proof['collection_derivation']={'schema':'gaia-manager-portable-proof-derivation-v1',
                    'operation':'Localize pinned metadata references; original server response and retrieval receipt bytes unchanged',
                    'source_status_sha256':source_sha}
                proof_raw=(json.dumps(proof,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
                retained=retain_raw(proof_raw,'proof.json');checksum=hashlib.sha256(proof_raw).hexdigest()
                relative='objects/'+checksum+'/'+retained.name;linked[relative]=retained
                selection['source_response']={'path':relative,'sha256':checksum,'bytes':len(proof_raw)}
            done[key]=value
        except (ValueError,OSError,KeyError,TypeError) as error:
            issues.append({'key':key,'error_class':type(error).__name__})
    status={**original,'done':done,'collection':{'schema':'gaia-manager-coherent-spool-v1',
        'source_status_sha256':source_sha,'source_root':settings['root'],'source_done_count':len(rows),
        'coherent_done_count':len(done),'incomplete_done_count':len(rows)-len(done)}}
    status_raw=(json.dumps(status,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if rows and not done and time.monotonic()>=deadline:
        raise TimeoutError('Collection budget exhausted before any coherent row could commit')
    snapshot_sha=hashlib.sha256(status_raw).hexdigest()
    destination=spool_root/'snapshots'/snapshot_sha
    destination.parent.mkdir(exist_ok=True)
    source_status=retain_raw(raw,'source-status.json')
    if not destination.exists():
        stage=Path(tempfile.mkdtemp(prefix='.snapshot-',dir=destination.parent))
        try:
            linked['inputs/source-status.json']=source_status
            for relative,path in linked.items():
                target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True)
                try:os.link(path,target)
                except OSError:shutil.copyfile(path,target)
            (stage/'status.json').write_bytes(status_raw)
            stage.rename(destination)
        finally:
            if stage.exists():shutil.rmtree(stage)
    elif _hash(destination/'status.json')!=snapshot_sha:
        raise ValueError('Immutable spool snapshot changed')
    return {'status':'collected' if len(done)==len(rows) else 'partial',
        'path':str(destination),'status_sha256':snapshot_sha,'source_status_sha256':source_sha,
        'source_done':len(rows),'coherent_done':len(done),'incomplete_done':len(rows)-len(done),
        'issues':issues,'transfers':transfers,'elapsed_seconds':time.monotonic()-started}


def collection_spools(config):
    """Return only complete immutable snapshots named in the last collection."""
    path=Path(config['state_root'])/'collection-spools.json'
    if not path.exists():return []
    registry=json.loads(path.read_text());root=Path(config.get('collected_downloads_root',Path(config['state_root'])/'collected-downloads')).resolve()
    result=[]
    for host,record in registry.get('hosts',{}).items():
        spool=Path(record['path'])
        if host not in config['download_hosts'] or not spool.resolve().is_relative_to(root) or spool.is_symlink():
            raise ValueError('Collected spool is outside its configured queue')
        if (spool/'status.json').is_symlink() or _hash(spool/'status.json')!=record['status_sha256']:
            raise ValueError('Collected status snapshot changed')
        result.append(spool)
    return result


def _collect_legacy(config):
    collector=Path(config['legacy_epochs_root'])/'coordination/collect_remote_inventories.py'
    with (Path(config['state_root'])/'legacy-collector.log').open('a') as log:
        result=_bounded_collection_process([config['python'],'-B',str(collector)],stdout=log,stderr=subprocess.STDOUT,
                                           timeout=float(config.get('collect_legacy_seconds',90)))
    return {'returncode':result.returncode}


def _collect_downloads_locked(config):
    state=Path(config['state_root']);state.mkdir(parents=True,exist_ok=True)
    registry_path=state/'collection-spools.json'
    registry=json.loads(registry_path.read_text()) if registry_path.exists() else {
        'schema':'gaia-manager-collected-spools-v1','hosts':{}}
    results={};started=time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1,min(4,len(config['download_hosts'])+1))) as pool:
        futures={pool.submit(_collect_host,config,host,settings):host for host,settings in config['download_hosts'].items()}
        if config.get('collect_legacy_inventory',True) and config.get('legacy_epochs_root'):
            futures[pool.submit(_collect_legacy,config)]='legacy_inventory'
        for future in as_completed(futures):
            host=futures[future]
            try:
                value=future.result();results[host]=value
                if host=='legacy_inventory':results['legacy_inventory_returncode']=value['returncode']
                else:
                    registry['hosts'][host]={key:value[key] for key in
                        ('path','status_sha256','source_status_sha256','coherent_done','source_done')}
            except Exception as error:
                results[host]={'status':'pending','error_class':type(error).__name__,
                               'retained_prior_snapshot':host in registry['hosts']}
    registry['checked_utc']=utc();write_json(registry_path,registry)
    results['elapsed_seconds']=time.monotonic()-started
    write_json(state/'collection-current.json',results)
    return results


def collect_downloads(config):
    state=Path(config['state_root']);state.mkdir(parents=True,exist_ok=True)
    with (state/'.collection.lock').open('a+') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'collection_already_running'}
        return _collect_downloads_locked(config)


def _assignment_operation(config, operation, *args):
    state=Path(config['state_root']);state.mkdir(parents=True,exist_ok=True)
    with (state/'.assignments.lock').open('a+') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'download_assignments_already_running'}
        return operation(config,*args)


def update_download_assignments(config, completed_pairs):
    """Maintain exclusive queues without racing an installer or another cycle."""
    return _assignment_operation(config,_update_download_assignments_locked,completed_pairs)


def reprioritize_download_assignments(config):
    """Publish only an ordering change; never audit, admit or revoke requests."""
    return _assignment_operation(config, _update_download_assignments_locked, (), True)


def _update_download_assignments_locked(config, completed_pairs, reorder_only=False):
    """Revoke filed requests and admit newly discovered candidates in place."""
    state = Path(config['state_root'])
    registry_path = state/'assignments.json'
    if not registry_path.exists():
        return {'status':'no_download_assignments'}
    registry = json.loads(registry_path.read_text())
    completed = set(completed_pairs)
    retained={tuple(pair) for pair in registry.get('retained_source_products',[])}
    skip=completed|retained
    desired={host:[row for row in rows if reorder_only or (row['source_id'],row['product']) not in skip]
             for host,rows in registry['assignments'].items()}
    planned=None
    if config.get('candidate_acquisition_plan') and not reorder_only:
        from .acquisition import plan_assignments
        owners={row['source_id']+':'+row['product']:host
                for host,rows in registry['assignments'].items() for row in rows}
        planned=plan_assignments(config,skip,existing_owners=owners)
        desired=planned['assignments']
        # An evolving discovery checkpoint cannot silently withdraw a live
        # request. Its source/product owner remains stable until bytes are filed.
        present={(row['source_id'],row['product']) for rows in desired.values() for row in rows}
        for host,rows in registry['assignments'].items():
            for row in rows:
                pair=(row['source_id'],row['product'])
                if pair not in skip and pair not in present:
                    desired[host].append(row);present.add(pair)
    from .priority import order_tasks, ruled_out_targets, selected_sources_first
    ruled_out = ruled_out_targets(config)
    selected = selected_sources_first(config)
    desired = {host: order_tasks(rows, ruled_out, selected_sources=selected) for host, rows in desired.items()}
    preferred_ids = sorted(selected, key=int) if selected is not None else None
    removed,added,errors,changes = {},{},{},{}
    for host,rows in registry['assignments'].items():
        pending=desired[host]
        try:
            settings = config['download_hosts'][host]
            local_assignment = state/'download-bundles'/host/'assignment.json'
            assignment = json.loads(local_assignment.read_text())
            if assignment.get('host')!=host:raise ValueError('Host assignment identity differs')
            if pending==rows and assignment.get('preferred_source_ids')==preferred_ids:
                continue
            if reorder_only and assignment['tasks'] != rows:
                raise ValueError('Assignment bundle differs from central ownership')
            assignment['tasks'] = pending
            assignment['preferred_source_ids'] = preferred_ids
            assignment['updated_utc'] = utc()
            before={(r['source_id'],r['product']) for r in rows}
            after={(r['source_id'],r['product']) for r in pending}
            changes[host]=(settings,assignment,pending,len(before-after),len(after-before),local_assignment,rows)
        except Exception as error:errors[host]={'error_class':type(error).__name__}
    def revoke(change):
        settings,assignment,pending,count,admitted,local_assignment,previous=change
        if not settings.get('host'):
            destination = Path(settings['root'])/'assignment.json'
            if reorder_only and json.loads(destination.read_text())['tasks'] != previous:
                raise ValueError('Worker assignment changed before priority update')
            write_json(destination,assignment)
        else:
            source = '''import hashlib,json,os,pathlib,sys,tempfile
root=pathlib.Path(sys.argv[1]); path=root/'assignment.json'
value=json.load(sys.stdin)
if sys.argv[2]:
 current=json.loads(path.read_text())
 if hashlib.sha256(json.dumps(current['tasks'],sort_keys=True).encode()).hexdigest()!=sys.argv[2]: raise ValueError('Worker assignment changed before priority update')
 value=dict(current,tasks=value['tasks'],updated_utc=value['updated_utc'],preferred_source_ids=value.get('preferred_source_ids'))
fd,temporary=tempfile.mkstemp(prefix='.assignment-',dir=root)
try:
 with os.fdopen(fd,'w') as stream: json.dump(value,stream,indent=2); stream.write('\\n'); stream.flush(); os.fsync(stream.fileno())
 os.replace(temporary,path)
 if json.loads(path.read_text())['tasks']!=value['tasks']: raise ValueError('Priority readback differs')
finally:
 pathlib.Path(temporary).unlink(missing_ok=True)
'''
            expected = hashlib.sha256(json.dumps(previous,sort_keys=True).encode()).hexdigest() if reorder_only else ''
            command([*SSH,settings['host'],shlex.join([settings['python'],'-B','-c',source,settings['root'],expected])],
                    input=json.dumps(assignment),timeout=45)
        return assignment,pending,count,admitted,local_assignment
    if changes:
        with ThreadPoolExecutor(max_workers=min(3,len(changes))) as pool:
            futures={pool.submit(revoke,change):host for host,change in changes.items()}
            for future in as_completed(futures):
                host=futures[future]
                try:
                    assignment,pending,count,admitted,local_assignment=future.result()
                    write_json(local_assignment,assignment)
                    registry['assignments'][host]=pending;removed[host]=count;added[host]=admitted
                    # Persist only confirmed revocations; a failed host retains
                    # exclusive ownership rather than silently reassigning it.
                    registry['pending_pairs']=sum(map(len,registry['assignments'].values()))
                    if not reorder_only:
                        registry['central_filed_pairs']=len(completed)
                    if planned is not None:
                        registry.update({key:value for key,value in planned.items()
                                         if key not in {'assignments','pending_pairs'}})
                        registry['desired_pending_pairs']=sum(map(len,desired.values()))
                    write_json(registry_path,registry)
                except Exception as error:errors[host]={'error_class':type(error).__name__}
    return {'status':'partial' if errors else 'updated','revoked_completed_pairs':removed,
            'added_source_product_pairs':added,
            'host_errors':errors,'pending_pairs':registry.get('pending_pairs',sum(map(len,registry['assignments'].values())))}


def refresh_sessions(config):
    """Refresh each private remote session using the native credential over stdin."""
    if config.get('download_provider')=='gaia_aip' and config.get('esa_fallback',True) is False:
        return {'provider':'gaia_aip','esa_authentication_refresh':'disabled_by_configuration'}
    for path in (config['empress_source'],config['astroemperor_source']):
        if path not in sys.path:
            sys.path.insert(0,path)
    from empress.esa_credentials import load_esa_credentials
    credential = load_esa_credentials()
    if credential is None:
        raise RuntimeError('Stored ESA credential unavailable')
    results = {}
    code = '''import json,os,pathlib,sys
sys.path.insert(0,sys.argv[1])
from empress.gaia_bulk import GaiaArchive
from empress.gaia_curl import NativeCurlSession
root=pathlib.Path(sys.argv[2]); root.mkdir(parents=True,exist_ok=True)
session=NativeCurlSession(temp_root=root/'.native-auth',max_time=60)
archive=GaiaArchive(root/'authentication',session=session,timeout=(20,60))
credential=json.load(sys.stdin)
try:
 archive.login(credential['username'],credential['password'])
 if not archive.authenticated: raise RuntimeError('ESA did not confirm authentication')
 path=pathlib.Path(sys.argv[3]); temporary=path.with_suffix('.tmp')
 cookies=[dict(name=c.name,value=c.value,domain=c.domain,path=c.path,secure=c.secure,expires=c.expires) for c in session.cookies]
 fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
 with os.fdopen(fd,'w') as out: json.dump({'cookies':cookies},out)
 temporary.chmod(0o600); temporary.replace(path)
 print(json.dumps({'authentication':'verified'}))
finally:
 credential.clear(); session.close()
'''
    try:
        payload = json.dumps({'username':credential.username,'password':credential.password})
        def refresh(settings):
            return json.loads(command([*SSH,settings['host'],shlex.join([
                settings['python'],'-B','-c',code,settings['root']+'/runtime/src',settings['root'],settings['session']])],input=payload,timeout=160))
        remote_hosts={host:settings for host,settings in config['download_hosts'].items() if settings.get('host')}
        with ThreadPoolExecutor(max_workers=max(1,min(3,len(remote_hosts)))) as pool:
            futures={pool.submit(refresh,settings):host for host,settings in remote_hosts.items()}
            for future in as_completed(futures):
                host=futures[future]
                try:results[host]=future.result()
                except Exception as error:results[host]={'authentication':'pending','error_class':type(error).__name__}
    finally:
        del credential
        if 'payload' in locals():
            del payload
    write_json(Path(config['state_root'])/'authentication-status.json',results)
    return results


def _cron(settings, line, marker):
    code = '''import json,subprocess,sys
marker,line=sys.argv[1:]
old=subprocess.run(['crontab','-l'],capture_output=True,text=True)
if old.returncode not in (0,1): raise RuntimeError(old.stderr)
lines=[s for s in old.stdout.splitlines() if marker not in s]
lines.append(line)
body='\n'.join(lines)+'\n'
if body!=old.stdout: subprocess.run(['crontab','-'],input=body,text=True,check=True)
print(json.dumps({'installed':True,'schedule':'*/30 * * * *'}))
'''
    # Escape embedded newlines in the program's string literals, not the
    # crontab itself. Source is sent as an SSH command argument.
    code = code.replace("body='\n'.join(lines)+'\n'", "body='\\n'.join(lines)+'\\n'")
    return json.loads(command([*SSH,settings['host'],shlex.join([settings['python'],'-c',code,marker,line])],timeout=45))


def _deploy_worker(config, host, settings, tasks):
    queue=_queue_id(config)
    state = Path(config['state_root'])
    bundle = state/'download-bundles'/host
    bundle.mkdir(parents=True,exist_ok=True)
    remote_root = settings['root']
    if host=='local':
        package_root = config['empress_source']
        astro_root = config['astroemperor_source']
    else:
        package_root = remote_root+'/runtime/src'
        astro_root = package_root
    assignment = {'schema':'gaia-manager-host-assignment-v1','host':host,'tasks':tasks,
                  'empress_source':package_root,'astroemperor_source':astro_root,
                  'created_utc':utc(),'ownership':'exclusive source/product assignment; stable until explicitly replaced'}
    provider=config.get('download_provider','esa')
    assignment['provider']=provider
    runtime_files=['downloads.py','esa_catalogue.py','download_order.py']+(['aip.py','aip_catalogue.py','aip_validation.py','aip_delivery.py','acquisition.py'] if provider=='gaia_aip' else [])
    runtime_pins={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in runtime_files}
    assignment['runtime_sha256']=hashlib.sha256(json.dumps(runtime_pins,sort_keys=True).encode()).hexdigest()
    assignment['epoch_batch_size']=int(config.get('epoch_batch_size',500 if provider=='gaia_aip' else 10))
    from .priority import selected_sources_first
    selected = selected_sources_first(config)
    assignment['preferred_source_ids'] = sorted(selected, key=int) if selected is not None else None
    if provider=='gaia_aip':
        token=settings.get('aip_token_file',config.get('aip_token_file') if host=='local' else None)
        if not token:
            raise ValueError('AIP worker requires its own private token-file path')
        assignment['aip_token_file']=token
        assignment['esa_fallback']=config.get('esa_fallback',True)
    # Keep the assignment bytes stable when only the installer is rerun.
    prior = bundle/'assignment.json'
    if prior.exists():
        old = json.loads(prior.read_text())
        if all(old.get(key)==assignment.get(key) for key in
               ('tasks','provider','epoch_batch_size','aip_token_file','esa_fallback','runtime_sha256','preferred_source_ids')):
            assignment = old
    write_json(prior,assignment)
    worker = str(Path(__file__).parent/'downloads.py') if host=='local' else remote_root+'/downloads.py'
    argv = [settings['python'],'-B',worker,'worker','--assignment',remote_root+'/assignment.json',
            '--root',remote_root,'--run-seconds','1500','--host',host]
    if settings.get('session'):
        argv += ['--session',settings['session']]
    body = '#!/usr/bin/env bash\nset -euo pipefail\numask 077\nexport PYTHONDONTWRITEBYTECODE=1\n'
    body += 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
    body += 'exec '+shlex.join(argv)+'\n'
    atomic(bundle/'run_worker.sh',body)
    if host=='local':
        root = Path(remote_root)
        root.mkdir(parents=True,exist_ok=True)
        atomic(root/'assignment.json',prior.read_text())
        atomic(root/'run_worker.sh',body)
        return {'host':host,'root':remote_root,'tasks':len(tasks),'script':str(root/'run_worker.sh')}
    command([*SSH,settings['host'],shlex.join(['mkdir','-p',remote_root+'/runtime/src'])],timeout=45)
    transport = shlex.join(SSH)
    for source,dest in [(Path(config['empress_source'])/'empress',remote_root+'/runtime/src/'),
                        (Path(config['astroemperor_source'])/'astroemperor',remote_root+'/runtime/src/')]:
        command(['rsync','-rt','--exclude=__pycache__','--exclude=*.pyc','-e',transport,str(source),settings['host']+':'+dest],timeout=180)
    worker_files=[str(Path(__file__).parent/name) for name in ('downloads.py','esa_catalogue.py','download_order.py')]
    if provider=='gaia_aip':
        for name in ('aip.py','aip_catalogue.py','aip_validation.py','aip_delivery.py','acquisition.py'):
            module=Path(__file__).parent/name
            if not module.is_file():raise FileNotFoundError('AIP provider worker module is unavailable: '+name)
            worker_files.append(str(module))
    command(['rsync','-rt','-e',transport,*worker_files,str(prior),str(bundle/'run_worker.sh'),settings['host']+':'+remote_root+'/'],timeout=90)
    if provider!='gaia_aip' or config.get('esa_fallback',True):
        refresh_sessions(dict(config,download_hosts={host:settings}))
    if host=='sirius':
        # Cron submits a single PBS download worker; archive traffic runs on a
        # compute node. The qsub wrapper pins uncertain submissions in a file.
        pbs = '#!/usr/bin/env bash\n#PBS -N gm_download\n#PBS -q limited\n#PBS -l select=1:ncpus=1:mem=4gb\n#PBS -l walltime=00:29:00\n#PBS -j oe\n#PBS -o '+remote_root+'/pbs-download.log\nexec bash '+shlex.quote(remote_root+'/run_worker.sh')+'\n'
        atomic(bundle/'download.pbs',pbs)
        driver = '''import fcntl,hashlib,json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]); guard=(root/'.submit.lock').open('a'); fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
path=root/'download-job.json'
def save(value):
 tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value)); tmp.replace(path)
status=root/'status.json'
if status.exists():
 observed=json.loads(status.read_text())
 if observed.get('stage')=='complete' and observed.get('assignment_sha256')==hashlib.sha256((root/'assignment.json').read_bytes()).hexdigest(): sys.exit(0)
if path.exists():
 old=json.loads(path.read_text())
 if not old.get('job_id'): sys.exit(0)
 r=subprocess.run(['/opt/pbs/bin/qstat','-xf',old['job_id']],capture_output=True,text=True,timeout=30)
 if r.returncode or 'job_state = F' not in r.stdout: sys.exit(0)
save({'status':'submitting'})
r=subprocess.run(['/opt/pbs/bin/qsub',str(root/'download.pbs')],capture_output=True,text=True,timeout=45)
job=r.stdout.strip()
save({'status':'submitted' if r.returncode==0 and job else 'unknown','job_id':job if r.returncode==0 else None})
print(path.read_text())
'''
        atomic(bundle/'submit_download.py',driver)
        command(['rsync','-rt','-e',transport,str(bundle/'download.pbs'),str(bundle/'submit_download.py'),settings['host']+':'+remote_root+'/'],timeout=90)
        start = shlex.join([settings['python'],'-B',remote_root+'/submit_download.py',remote_root])
    else:
        start = shlex.join(['bash',remote_root+'/run_worker.sh'])
    marker = '# gaia-manager-download-'+host+('' if queue=='main' else '-'+queue)
    _cron(settings,'*/30 * * * * '+start+' >> '+shlex.quote(remote_root+'/service.log')+' 2>&1 '+marker,marker)
    # The initial run uses the same single-owner entrypoint as later cron runs.
    if host=='sirius':
        initial = command([*SSH,settings['host'],start],timeout=60)
    else:
        initial = command([*SSH,settings['host'],'nohup '+start+' >> '+shlex.quote(remote_root+'/service.log')+' 2>&1 < /dev/null &'],timeout=45)
    return {'host':host,'root':remote_root,'tasks':len(tasks),'started':initial.strip(),'schedule':'*/30 * * * *'}


def start_downloads(config):
    return _assignment_operation(config,_start_downloads_locked)


def _start_downloads_locked(config):
    from .downloads import audit_filed, load_campaign, _pin
    from .acquisition import plan_assignments
    state = Path(config['state_root'])
    audit = audit_filed(config)
    campaign = load_campaign(config['campaign_plan'])
    completed = {(r['source_id'],p) for products in audit['targets'].values() for p,r in products.items()
                 if r['status'] in {'filed','queried_empty','unavailable'}}
    completed.update(tuple(pair) for pair in audit.get('provisional_candidates',{}).get('completed_source_products',[]))
    # Original remote downloads may already have been collected and validated
    # locally while their central publication is still catching up. Reserve
    # those requests for filing instead of acquiring the same bytes again.
    retained = set()
    inventory_path = state/'epoch-inventory.json'
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
        for row in inventory.get('entries',[]):
            if row.get('native_validation',{}).get('validation_status')!='verified_raw_contract':
                continue
            try:
                for key in ('source','metadata','raw_zip'):
                    pin = row[key]
                    _pin(pin['path'],pin['sha256'])
                retained.add((row['source_id'],row['product'].lower()))
            except (OSError,ValueError,KeyError):
                continue
    oldpath = state/'assignments.json'
    owners = {}
    if oldpath.exists():
        old = json.loads(oldpath.read_text())
        owners = {r['source_id']+':'+r['product']:host for host,rows in old['assignments'].items() for r in rows}
    assignment = plan_assignments(config,completed|retained,existing_owners=owners,campaign=campaign)
    assignment['central_filed_pairs'] = len(completed)
    assignment['retained_pairs_reserved_for_filing'] = len(retained-completed)
    assignment['retained_source_products'] = sorted(retained)
    write_json(oldpath,assignment)
    receipts = []
    with ThreadPoolExecutor(max_workers=min(3,len(config['download_hosts']))) as pool:
        futures={pool.submit(_deploy_worker,config,host,settings,assignment['assignments'][host]):host
                 for host,settings in config['download_hosts'].items()}
        for future in as_completed(futures):
            host=futures[future]
            try:receipts.append(future.result())
            except Exception as error:
                receipts.append({'host':host,'status':'pending','error_class':type(error).__name__,
                                 'tasks':len(assignment['assignments'][host])})
    receipts.sort(key=lambda row:list(config['download_hosts']).index(row['host']))
    result = {'schema':'gaia-manager-download-deployment-v1','updated_utc':utc(),
              'pending_pairs':assignment['pending_pairs'],'completed_pairs':assignment['completed_pairs'],
              'hosts':receipts}
    write_json(state/'download-deployment.json',result)
    return result


def install_local_timer(config, config_path):
    state = Path(config['state_root'])
    directory = Path.home()/'Library/LaunchAgents'
    directory.mkdir(parents=True,exist_ok=True)
    receipts = []
    local = config['download_hosts']['local']
    queue=_queue_id(config);suffix='' if queue=='main' else '-'+queue
    entries = [('org.reddtea.gaia-manager'+suffix, [config['python'],'-B','-m','tools.gaia_manager.manager','--config',str(config_path),'cycle']),
               ('org.reddtea.gaia-download'+suffix,['/bin/bash',local['root']+'/run_worker.sh'])]
    watchdog_interval=config.get('download_watchdog_interval_seconds')
    if watchdog_interval is not None:
        if type(watchdog_interval) is not int or not 60<=watchdog_interval<=1800:
            raise ValueError('Download watchdog interval must be 60..1800 seconds')
        entries.append(('org.reddtea.gaia-download-watchdog'+suffix,
            [config['python'],'-B','-m','tools.gaia_manager.download_watchdog','--config',str(config_path),'--ensure']))
    if config.get('candidate_acquisition_plan') and config.get('aip_token_file'):
        entries.append(('org.reddtea.gaia-candidate-discovery'+suffix,
            [config['python'],'-B','-m','tools.gaia_manager.candidates','--config',str(config_path),
             '--discover','--follow','--token-file',config['aip_token_file'],'--max-seconds','1500']))
    raw_interval=config.get('raw_retention_interval_seconds')
    if raw_interval is not None:
        if type(raw_interval) is not int or not 60<=raw_interval<=86400:
            raise ValueError('Raw retention interval must be 60..86400 seconds')
        entries.append(('org.reddtea.gaia-raw-retention'+suffix,
            [config['python'],'-B','-m','tools.gaia_manager.raw_recovery','--config',str(config_path),
             '--budget-seconds','600']))
    for label,argv in entries:
        path = directory/(label+'.plist')
        interval=watchdog_interval if label=='org.reddtea.gaia-download-watchdog'+suffix else 1800
        if label=='org.reddtea.gaia-raw-retention'+suffix:
            interval=raw_interval
        plist = {'Label':label,'ProgramArguments':argv,'WorkingDirectory':config['repo_root'],
                 'StartInterval':interval,'RunAtLoad':False,
                 'StandardOutPath':str(state/(label+'.log')),'StandardErrorPath':str(state/(label+'.log')),
                 'EnvironmentVariables':{'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':config['empress_source']+os.pathsep+config['astroemperor_source']}}
        raw = plistlib.dumps(plist)
        changed = not path.exists() or path.read_bytes()!=raw
        if changed:
            path.write_bytes(raw)
            subprocess.run(['launchctl','bootout','gui/'+str(os.getuid()),str(path)],capture_output=True)
        loaded = subprocess.run(['launchctl','print','gui/'+str(os.getuid())+'/'+label],capture_output=True)
        if loaded.returncode:
            command(['launchctl','bootstrap','gui/'+str(os.getuid()),str(path)],timeout=30)
        receipts.append({'label':label,'path':str(path),'interval_seconds':interval,'installed':True})
    write_json(state/'local-timers.json',receipts)
    return receipts
