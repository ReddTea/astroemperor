"""Observe live download requests and resume idle, exclusively owned queues.

This never stops a worker or changes scientific inputs. PBS submissions use
the existing durable submitter; the worker lock prevents overlapping runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sqlite3

from .downloads import PRODUCTS
from .state import utc, write_json
from . import jobs


# Runs on each acquisition host using only the standard library. A compute
# node PID must never be tested against an unrelated login-node PID.
PROBE = r'''
import collections,fcntl,hashlib,json,pathlib,re,shlex,subprocess,sys
r=pathlib.Path(sys.argv[1]);host=sys.argv[2]
a=json.loads((r/'assignment.json').read_text());s=json.loads((r/'status.json').read_text())
lock=r/'.worker.lock';busy=False
if lock.exists():
 with lock.open('r+') as guard:
  try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:busy=True
process=False;pbs=None;uncertain=False
if host=='sirius':
 p=r/'download-job.json'
 if p.exists():
  saved=json.loads(p.read_text());jid=saved.get('job_id')
  if isinstance(jid,str) and re.fullmatch(r'[0-9]+[.][A-Za-z0-9_.-]+',jid):
   q=subprocess.run(['/opt/pbs/bin/qstat','-xf',jid],capture_output=True,text=True,timeout=20)
   match=re.search(r'job_state\s*=\s*([A-Z])',q.stdout)
   pbs=match[1] if q.returncode==0 and match else None
   uncertain=pbs is None
  else:uncertain=True
else:
 pid=s.get('pid')
 if type(pid)==int and pid>0:
  q=subprocess.run(['ps','-p',str(pid),'-o','args='],capture_output=True,text=True,timeout=10)
  try:args=shlex.split(q.stdout.strip())
  except ValueError:args=[]
  process=(str(r/'assignment.json') in args and str(r) in args and 'worker' in args
           and any(v.endswith('/downloads.py') for v in args))
done=s.get('done',{});remaining=collections.Counter()
for task in a['tasks']:
 if task['source_id']+':'+task['product'] not in done:remaining[task['product']]+=1
print(json.dumps({'observed_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
 'host':host,'stage':s.get('stage'),'updated_utc':s.get('updated_utc'),
 'pid_verified':process,'lock_busy':busy,'pbs_state':pbs,'submission_uncertain':uncertain,
 'assignment_matches':s.get('assignment_sha256')==hashlib.sha256((r/'assignment.json').read_bytes()).hexdigest(),
 'current_product':s.get('current_product'),'current_source_ids':s.get('current_source_ids',[]),
 'remaining_source_products':dict(remaining),'pending_provider_products':list(s.get('provider_pending',{})),
 'last_error_class':s.get('last_error_class')}))
'''


def probe(config, host):
    settings=config['download_hosts'][host]
    argv=[settings['python'],'-B','-c',PROBE,settings['root'],host]
    if settings.get('host'):
        argv=[*jobs.SSH,settings['host'],shlex.join(argv)]
    try:
        observed=json.loads(jobs.command(argv,timeout=45))
        if observed['host']!=host:
            raise ValueError('Download probe host differs')
        return observed
    except Exception as error:
        return {'host':host,'observed_utc':utc(),'error_class':type(error).__name__}


def request_is_live(row, *, now=None):
    if row.get('error_class') or row.get('submission_uncertain'):
        return False
    running=(row.get('pbs_state')=='R' if row['host']=='sirius' else row.get('pid_verified'))
    try:
        age=((now or datetime.now(timezone.utc))-datetime.fromisoformat(row['updated_utc'].replace('Z','+00:00'))).total_seconds()
    except (ValueError,KeyError,TypeError):
        return False
    # BeeGFS lock visibility from the login node need not match compute-node
    # flock state. A verified PBS execution is the authority on Sirius.
    lock_verified=True if row['host']=='sirius' else row.get('lock_busy')
    return bool(running and lock_verified and row.get('assignment_matches')
                and row.get('stage')=='requesting' and 0<=age<=900)


def downloading_counts(config, hosts):
    """Deduplicate target labels in live requests; queued work is not active."""
    campaign=json.loads(Path(config['campaign_plan']).read_text())
    by_source={}
    for target,value in campaign['targets'].items():
        sid=value.get('selected_source_id')
        if sid:
            by_source.setdefault(sid,set()).add(target)
    database=Path(config['state_root'])/'manager.sqlite3'
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        completed={(target,product) for target,product,status in db.execute('SELECT target,product,status FROM products')
                   if status in {'filed','queried_empty','unavailable'}}
    counts={p:set() for p in PRODUCTS}
    unknown=any(row.get('error_class') or row.get('submission_uncertain') or
                row.get('lock_busy') and row.get('stage')=='requesting' and not request_is_live(row)
                for row in hosts.values())
    for row in hosts.values():
        if not request_is_live(row):
            continue
        product=row.get('current_product')
        if product not in counts:
            continue
        for sid in row.get('current_source_ids',[]):
            if not isinstance(sid,str):
                raise ValueError('Live request has an inexact identifier')
            counts[product].update(t for t in by_source.get(sid,()) if (t,product) not in completed)
    known_targets=set().union(*by_source.values()) if by_source else set()
    return {p:{'downloading':None if unknown and any((t,p) not in completed for t in known_targets) else len(targets),
               'verified_active_minimum':len(targets)}
            for p,targets in counts.items()}


def start_idle(config, row):
    host=row['host'];settings=config['download_hosts'][host]
    if row.get('error_class'):
        return {'status':'inspection_unavailable'}
    if not sum(row.get('remaining_source_products',{}).values()):
        return {'status':'no_remaining_work'}
    if row.get('lock_busy') or row.get('pid_verified') or row.get('pbs_state') in {'Q','R','E','H','W','T','S'}:
        return {'status':'already_active_or_queued'}
    if row.get('submission_uncertain'):
        return {'status':'submission_unknown_no_duplicate'}
    if host=='local':
        if not (Path(config['empress_source'])/'empress/gaia_bulk.py').is_file():
            return {'status':'blocked_source_path_missing'}
        queue=jobs._queue_id(config);suffix='' if queue=='main' else '-'+queue
        jobs.command(['launchctl','kickstart','gui/'+str(__import__('os').getuid())+'/org.reddtea.gaia-download'+suffix],timeout=20)
    elif host=='sirius':
        jobs.command([*jobs.SSH,settings['host'],shlex.join([settings['python'],'-B',settings['root']+'/submit_download.py',settings['root']])],timeout=60)
    else:
        script=shlex.join(['bash',settings['root']+'/run_worker.sh'])
        jobs.command([*jobs.SSH,settings['host'],'nohup '+script+' >> '+shlex.quote(settings['root']+'/service.log')+' 2>&1 < /dev/null &'],timeout=30)
    return {'status':'resume_requested'}


def coverage(config, *, detailed=False):
    """Cover every current canonical/provisional pair, including new discovery.

    SQLite and the candidate audit supply verified completion facts. This is a
    lightweight ownership check, not another native decode or archive request.
    Main/candidate gap sets may overlap when one exact source serves both views.
    """
    from .acquisition import bindings
    state=Path(config['state_root']);assignment=json.loads((state/'assignments.json').read_text())
    assigned={(row['source_id'],row['product']) for tasks in assignment['assignments'].values() for row in tasks}
    reserved={tuple(pair) for pair in assignment.get('retained_source_products',[])}
    campaign=json.loads(Path(config['campaign_plan']).read_text())
    by_source=bindings(config,campaign)
    main_sources={sid for sid,views in by_source.items() if any(not view['provisional'] for view in views)}
    candidate_sources={sid for sid,views in by_source.items() if any(view['provisional'] for view in views)}
    main_pairs={(sid,product) for sid in main_sources for product in PRODUCTS}
    candidate_pairs={(sid,product) for sid in candidate_sources for product in PRODUCTS}
    completed=set()
    with sqlite3.connect((state/'manager.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        for product,sid in db.execute("SELECT product,json_extract(detail,'$.source_id') FROM products WHERE status IN ('filed','queried_empty','unavailable')"):
            if not sid:
                continue
            completed.add((sid,product))
    if config.get('candidate_acquisition_plan'):
        status=state/'candidates-243/status.json'
        if status.exists():
            completed.update(tuple(pair) for pair in json.loads(status.read_text()).get('completed_source_products',[]))
    covered=completed|assigned|reserved
    main_missing=main_pairs-covered;candidate_missing=candidate_pairs-covered
    missing=main_missing|candidate_missing
    if detailed:
        return {'completed':completed,'main_missing':main_missing,'candidate_missing':candidate_missing,
                'all_missing':missing,'expected_source_products':len(main_pairs|candidate_pairs)}
    return completed,missing


def run(config, *, ensure=False):
    import fcntl
    state=Path(config['state_root'])
    with (state/'.download-watchdog.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return {'status':'download_watchdog_already_running'}
        review_sync=None;review_plan_changed=False
        if ensure and config.get('reviewid_decisions'):
            from .state import cycle_lock
            from .review_sync import synchronize
            try:
                with cycle_lock(state):
                    previous_plan=config['campaign_plan'];review_sync=synchronize(config)
                    review_plan_changed=config['campaign_plan']!=previous_plan
            except BlockingIOError:review_sync={'status':'waiting_for_current_manager_cycle'}
            except Exception as error:
                review_sync={'status':'review_sync_failed_existing_queues_preserved','error_class':type(error).__name__}
        ownership=coverage(config,detailed=True)
        completed=ownership['completed'];missing=ownership['all_missing']
        result={'schema':'gaia-manager-download-activity-v1','updated_utc':utc(),
                'unassigned_missing_main_pairs':len(ownership['main_missing']),
                'unassigned_missing_candidate_pairs':len(ownership['candidate_missing']),
                'unassigned_missing_all_pairs':len(missing),
                'expected_source_products':ownership['expected_source_products'],'actions':{}}
        if review_sync is not None:result['identity_review_sync']=review_sync
        if ensure and (missing or review_plan_changed):
            result['assignment_repair']=jobs.update_download_assignments(config,completed)
        if ensure and (state/'download-priority.json').exists():
            # Keep operational ordering current even when an older long-running
            # cycle publishes its queue after a newer priority decision.
            result['assignment_priority']=jobs.reprioritize_download_assignments(config)
        names=list(config['download_hosts'])
        with ThreadPoolExecutor(max_workers=min(3,len(names))) as pool:
            hosts=dict(zip(names,pool.map(lambda h:probe(config,h),names)))
        if ensure:
            def start(name):
                try:return start_idle(config,hosts[name])
                except Exception as error:return {'status':'resume_failed','error_class':type(error).__name__}
            with ThreadPoolExecutor(max_workers=min(3,len(names))) as pool:
                result['actions']=dict(zip(names,pool.map(start,names)))
            with ThreadPoolExecutor(max_workers=min(3,len(names))) as pool:
                hosts=dict(zip(names,pool.map(lambda h:probe(config,h),names)))
        result.update(updated_utc=utc(),hosts=hosts,products=downloading_counts(config,hosts))
        if ensure and config.get('incremental_epoch_filing') is True:
            from .incremental_filing import run as file_epochs
            try:
                filing=file_epochs(config)
                result['incremental_filing']={key:filing[key] for key in
                    ('status','completed_utc','elapsed_seconds','pending_source_products','audit') if key in filing}
            except Exception as error:
                result['incremental_filing']={'status':'filing_failed','error_class':type(error).__name__}
            result['updated_utc']=utc()
        write_json(state/'download-activity.json',result)
        return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--ensure',action='store_true')
    args=parser.parse_args(argv)
    result=run(json.loads(args.config.read_text()),ensure=args.ensure)
    print(json.dumps(result))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
