"""Retain immutable AIP request evidence, without granting product completion.

This separate archive also covers received responses that failed native
validation or belong to pending UWS work. It never edits acquisition ownership,
the filing database, scientific inputs, or any remote files.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import tempfile
import time

from . import jobs
from .state import atomic, utc

SCHEMA='gaia-manager-raw-recovery-v1'
NAME=re.compile(r'[0-9]{8}T[0-9]{12}Z\.(?:response|receipt\.json)\Z')
SHA=re.compile(r'[0-9a-f]{64}\Z')


def encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def write_json(path,value):
    atomic(path,encoded(value).decode('utf8'))


def checksum(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def safe_path(value):
    path=PurePosixPath(value)
    if (not isinstance(value,str) or '\\' in value or path.is_absolute() or len(path.parts)!=4
            or path.parts[:2]!=('aip','raw') or not SHA.fullmatch(path.parts[2])
            or not NAME.fullmatch(path.parts[3])):
        raise ValueError('Raw recovery path is outside immutable AIP request payloads')
    return path.as_posix()


# Only the standard library is required on the acquisition hosts. All remote
# operations below read files; the local caller owns checkpoints and staging.
REMOTE=r'''
import hashlib,json,os,pathlib,re,stat,sys,time
from datetime import datetime,timezone
from urllib.parse import urlsplit
root=pathlib.Path(sys.argv[1]).resolve();request=json.load(sys.stdin)
name=re.compile(r'[0-9]{8}T[0-9]{12}Z\.(?:response|receipt\.json)\Z')
sha=re.compile(r'[0-9a-f]{64}\Z')
def safe(value):
 p=pathlib.PurePosixPath(value)
 if not isinstance(value,str) or '\\' in value or p.is_absolute() or len(p.parts)!=4 or p.parts[:2]!=('aip','raw') or not sha.fullmatch(p.parts[2]) or not name.fullmatch(p.parts[3]):raise ValueError('unsafe_payload_path')
 return root.joinpath(*p.parts)
def signature(path):
 if path.is_symlink() or not path.resolve().is_relative_to(root):raise ValueError('unsafe_payload_file')
 s=path.stat()
 if not stat.S_ISREG(s.st_mode):raise ValueError('payload_not_regular')
 return [s.st_dev,s.st_ino,s.st_mode,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def pin(path,expected=None):
 before=signature(path);h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
 if before!=signature(path):raise ValueError('payload_changed_during_hash')
 actual=h.hexdigest()
 if expected and actual!=expected:raise ValueError('response_differs_from_original_receipt')
 return {'path':str(path.relative_to(root)),'sha256':actual,'bytes':before[3]}
if request['operation']=='snapshot':
 cutoff=time.time_ns();entries=[];orphans=[];excluded=0
 base=root/'aip/raw'
 if base.is_symlink() or not base.resolve().is_relative_to(root):raise ValueError('unsafe_raw_root')
 for directory in sorted(base.iterdir()) if base.exists() else []:
  if directory.is_symlink() or not directory.is_dir() or not sha.fullmatch(directory.name):excluded+=1;continue
  files={}
  for path in directory.iterdir():
   if path.is_symlink():excluded+=1;continue
   if name.fullmatch(path.name):files[path.name]=path
  for filename,path in sorted(files.items()):
   try:
    observed=signature(path)
    if observed[4]>cutoff:continue
    if filename.endswith('.receipt.json'):
     entries.append({'path':str(path.relative_to(root)),'signature':observed})
    elif filename[:-9]+'.receipt.json' not in files:
     orphans.append({'path':str(path.relative_to(root)),'bytes':observed[3],'reason':'response_without_completed_receipt_at_cutoff'})
   except (OSError,ValueError):excluded+=1
 status_pin=None;done_delivery=[];status=root/'status.json'
 if status.exists():
  raw=status.read_bytes();saved=json.loads(raw);status_pin={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'updated_utc':saved.get('updated_utc')}
  for value in saved.get('done',{}).values():
   item=value.get('artifact',{}).get('raw_delivery',{})
   if sha.fullmatch(str(item.get('sha256',''))):done_delivery.append(item['sha256'])
 print(json.dumps({'schema':'gaia-manager-raw-cutoff-v1','configured_source_root':sys.argv[1],'cutoff_utc':datetime.fromtimestamp(cutoff/1e9,timezone.utc).isoformat(),
  'cutoff_ns':cutoff,'source_root':str(root),'entries':entries,'orphans':orphans,'excluded_unsafe_entries':excluded,
  'epoch_done_delivery_sha256':sorted(set(done_delivery)),'worker_status':status_pin}))
elif request['operation']=='pin':
 from concurrent.futures import ThreadPoolExecutor
 started=time.monotonic()
 def one(entry):
  if time.monotonic()-started>request.get('seconds',40):return None
  try:
   path=safe(entry['path'])
   if signature(path)!=entry['signature']:raise ValueError('receipt_changed_after_cutoff')
   raw=path.read_bytes();value=json.loads(raw)
   if signature(path)!=entry['signature']:raise ValueError('receipt_changed_during_read')
   req=value.get('request',{});url=urlsplit(str(req.get('url','')))
   if (value.get('schema')!='gaia-aip-http-receipt-v1' or value.get('provider')!='gaia_aip'
       or value.get('authorization_recorded') is not False or url.scheme!='https' or url.hostname!='gaia.aip.de'
       or url.port not in (None,443) or url.username or url.password or req.get('headers')):raise ValueError('receipt_is_not_sanitized_official_aip_evidence')
   if any(str(k).lower() in {'token','password','authorization','cookie','access_token','api_key'} for k in req.get('params',{})):raise ValueError('private_request_metadata')
   receipt={'path':entry['path'],'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
   response=None
   if value.get('path'):
    target=pathlib.Path(value['path']);relative=str(target.relative_to(root)) if target.is_absolute() else value['path']
    target=safe(relative)
    if target!=path.with_name(path.name[:-13]+'.response'):raise ValueError('response_receipt_names_differ')
    expected=value.get('sha256')
    if not sha.fullmatch(str(expected or '')):raise ValueError('response_lacks_original_sha256')
    response=pin(target,expected)
    if response['bytes']!=value.get('bytes'):raise ValueError('response_size_differs_from_original_receipt')
   return {'receipt':receipt,'response':response,'http_status':value.get('http_status'),'status':value.get('status'),
     'method':req.get('method'),'endpoint':req.get('url'),'content_type':value.get('content_type')}
  except Exception as error:
   return {'receipt_path':entry['path'],'error_class':type(error).__name__,
    'reason':str(error) if isinstance(error,ValueError) and re.fullmatch(r'[a-z_]+',str(error)) else 'source_payload_unavailable'}
 with ThreadPoolExecutor(max_workers=4) as pool:
  output=list(pool.map(one,request['entries']))
 output=output[:next((i for i,value in enumerate(output) if value is None),len(output))]
 print(json.dumps({'records':output}))
else:raise ValueError('unknown_raw_recovery_operation')
'''


def remote(settings,request,timeout=55):
    argv=[*jobs.SSH,'-o','Compression=yes',settings['host'],
          shlex.join([settings['python'],'-B','-c',REMOTE,settings['root']])]
    return json.loads(jobs.command(argv,input=json.dumps(request),timeout=timeout))


def _regular(path,root):
    path=Path(path);root=Path(root).resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():return False
    current=path
    while current!=root:
        if current.is_symlink():return False
        current=current.parent
    return True


def recover_host(config,host,*,budget_seconds=600):
    """Resume one frozen cutoff until pinned files are retained or budget ends."""
    import fcntl
    settings=config['download_hosts'][host]
    if not settings.get('host'):raise ValueError('Raw remote recovery needs a configured remote host')
    state=Path(config['state_root']);root=state/'remote-raw-recovery'/host
    root.mkdir(parents=True,exist_ok=True);started=time.monotonic();deadline=started+budget_seconds
    with (root/'.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'host':host,'status':'raw_recovery_already_running'}
        checkpoint=root/'checkpoint.json'
        progress=json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        if progress is None or progress.get('status') in {'complete','cutoff_closed_with_gaps'}:
            snapshot=remote(settings,{'operation':'snapshot'},timeout=90)
            for entry in snapshot['entries']:safe_path(entry['path'])
            raw=encoded(snapshot);key=hashlib.sha256(raw).hexdigest();path=root/'cutoffs'/(key+'.json')
            write_json(path,snapshot)
            progress={'schema':SCHEMA,'host':host,'snapshot':str(path),'snapshot_sha256':key,'cursor':0,'records':[],'status':'pinning'}
            write_json(checkpoint,progress)
        snapshot_path=Path(progress['snapshot'])
        if checksum(snapshot_path)!=progress['snapshot_sha256']:raise ValueError('Frozen raw cutoff manifest changed')
        snapshot=json.loads(snapshot_path.read_text())
        if snapshot.get('configured_source_root',snapshot['source_root'])!=settings['root']:
            raise ValueError('Raw cutoff root differs from configuration')
        while progress['cursor']<len(snapshot['entries']) and deadline-time.monotonic()>15:
            rows=snapshot['entries'][progress['cursor']:progress['cursor']+128]
            result=remote(settings,{'operation':'pin','entries':rows,'seconds':min(35,deadline-time.monotonic()-10)},
                          timeout=min(55,max(1,deadline-time.monotonic())))
            records=result['records']
            if not records:break
            progress['records'].extend(records);progress['cursor']+=len(records)
            write_json(checkpoint,progress)
        files={}
        for record in progress['records']:
            if record.get('error_class'):continue
            for kind in ('receipt','response'):
                pin=record.get(kind)
                if pin:
                    safe_path(pin['path'])
                    if not SHA.fullmatch(pin['sha256']):raise ValueError('Malformed source payload checksum')
                    if pin['path'] in files and files[pin['path']]['sha256']!=pin['sha256']:
                        raise ValueError('One immutable raw path acquired conflicting checksums')
                    files[pin['path']]=dict(pin,kind=kind)
        objects=root/'objects';staging=root/'staging';staging.mkdir(exist_ok=True)
        verified={};hash_memo={}
        def valid(path,pin,base):
            if not _regular(path,base):return False
            st=path.stat();key=(str(path),st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,pin['sha256'])
            if key not in hash_memo:hash_memo[key]=st.st_size==pin['bytes'] and checksum(path)==pin['sha256']
            return hash_memo[key]
        def retain(source,pin,source_root):
            if not valid(source,pin,source_root):return None
            destination=objects/pin['sha256']/'payload'
            if destination.exists():
                if not valid(destination,pin,root):raise ValueError('Immutable recovered payload changed')
                return destination
            destination.parent.mkdir(parents=True,exist_ok=True)
            fd,temp=tempfile.mkstemp(prefix='.raw-',dir=destination.parent);os.close(fd)
            try:
                shutil.copyfile(source,temp)
                if checksum(temp)!=pin['sha256']:raise ValueError('Payload changed during local retention')
                os.replace(temp,destination)
            finally:Path(temp).unlink(missing_ok=True)
            return destination
        def locate(pin):
            destination=objects/pin['sha256']/'payload'
            if valid(destination,pin,root):return destination
            partial=staging/pin['path']
            if _regular(partial,staging) and not valid(partial,pin,staging):
                # A same-size/same-mtime partial must not pass rsync's quick
                # check forever. Only this recovery's untrusted staging copy
                # is removed; source and immutable archive objects stay intact.
                partial.unlink()
            candidates=[(staging/pin['path'],staging),
                        (state/'collected-downloads'/host/'incoming'/pin['path'],state/'collected-downloads'/host/'incoming')]
            for base in (state/'objects'/pin['sha256'],state/'collected-downloads/objects'/pin['sha256']):
                if base.is_dir():candidates.extend((p,base) for p in base.glob('payload*'))
            for path,base in candidates:
                saved=retain(path,pin,base)
                if saved:return saved
            return None
        for name,pin in files.items():
            if time.monotonic()>=deadline:break
            saved=locate(pin)
            if saved:verified[name]=saved
        missing=[name for name in files if name not in verified]
        transfer={}
        if missing and deadline-time.monotonic()>10:
            listing=root/'files-from.txt';listing.write_text(''.join(name+'\n' for name in sorted(missing)))
            remaining=deadline-time.monotonic()-5
            argv=['rsync','-rtz','--partial','--timeout=30','-e',shlex.join(jobs.SSH),
                  '--files-from='+str(listing),settings['host']+':'+settings['root'].rstrip('/')+'/',str(staging)+'/']
            try:
                result=jobs._bounded_collection_process(argv,capture_output=True,text=True,timeout=remaining)
                transfer={'requested_files':len(missing),'returncode':result.returncode}
            except __import__('subprocess').TimeoutExpired:
                transfer={'requested_files':len(missing),'error_class':'TimeoutExpired'}
            for name in missing:
                if time.monotonic()>=deadline:break
                saved=locate(files[name])
                if saved:verified[name]=saved
        errors=[record for record in progress['records'] if record.get('error_class')]
        missing=sorted(set(files)-set(verified))
        pinned=progress['cursor']==len(snapshot['entries'])
        complete=pinned and not missing and not errors and not snapshot['orphans'] and not snapshot['excluded_unsafe_entries']
        status='complete' if complete else 'pinning' if not pinned else 'incomplete'
        # A closed cutoff with explicit source gaps must not prevent future
        # scheduled runs from retaining newly arrived request evidence.
        progress['status']='cutoff_closed_with_gaps' if pinned and not missing and not complete else status
        write_json(checkpoint,progress)
        manifest={'schema':SCHEMA,'host':host,'source_root':settings['root'],'cutoff_utc':snapshot['cutoff_utc'],
            'source_cutoff':{'path':str(snapshot_path),'sha256':progress['snapshot_sha256']},
            'product_completion_credit':False,'remote_mutations':False,'records':progress['records'],
            'files':{name:{**pin,'retained_path':str(verified[name].relative_to(root)) if name in verified else None}
                     for name,pin in files.items()},'orphans':snapshot['orphans'],'errors':errors,
            'excluded_unsafe_entries':snapshot['excluded_unsafe_entries'],'all_cutoff_receipts_pinned':pinned,
            'missing_files':missing,'status':status}
        raw=encoded(manifest);key=hashlib.sha256(raw).hexdigest();manifest_path=root/'manifests'/(key+'.json')
        write_json(manifest_path,manifest)
        not_done=[record['response'] for record in progress['records'] if record.get('response')
                  and '/uws/data-delivery/' in str(record.get('endpoint','')) and record.get('http_status')==200
                  and '/results/' in str(record.get('endpoint',''))
                  and record['response']['sha256'] not in snapshot.get('epoch_done_delivery_sha256',[])]
        summary={'schema':SCHEMA,'host':host,'updated_utc':utc(),'cutoff_utc':snapshot['cutoff_utc'],
            'status':status,'cutoff_receipts':len(snapshot['entries']),'receipts_pinned':progress['cursor'],
            'record_errors':len(errors),'orphan_responses':len(snapshot['orphans']),
            'excluded_unsafe_entries':snapshot['excluded_unsafe_entries'],'pinned_files':len(files),'retained_files':len(verified),
            'retained_bytes':sum(files[name]['bytes'] for name in verified),'missing_files':len(missing),
            'manifest':{'path':str(manifest_path),'sha256':key},'transfer':transfer,
            'finished_dds_responses_not_in_epoch_done':not_done,'elapsed_seconds':time.monotonic()-started,
            'product_completion_credit':False}
        write_json(root/'current.json',summary)
        return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--host',action='append',choices=('sirius','predator'))
    parser.add_argument('--budget-seconds',type=int,default=600)
    args=parser.parse_args(argv)
    if not 30<=args.budget_seconds<=3600:parser.error('budget must be30..3600seconds')
    config=json.loads(args.config.read_text());hosts=args.host or ['sirius','predator']
    def run_host(host):
        try:return recover_host(config,host,budget_seconds=args.budget_seconds)
        except Exception as error:
            result={'schema':SCHEMA,'host':host,'updated_utc':utc(),'status':'retry_required',
                    'error_class':type(error).__name__,'product_completion_credit':False}
            write_json(Path(config['state_root'])/'remote-raw-recovery'/host/'current.json',result)
            return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run_host,hosts))
    for result in results:
        public=dict(result,finished_dds_responses_not_in_epoch_done=len(result.get('finished_dds_responses_not_in_epoch_done',[])))
        print(json.dumps(public))
    return 0


if __name__=='__main__':raise SystemExit(main())
