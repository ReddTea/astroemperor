"""Run a locked acquisition/filing/EMPRESS/Sirius reconciliation cycle."""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
import traceback

from .state import State, atomic, cycle_lock, utc, write_json


def read_config(path):
    config = json.loads(Path(path).read_text())
    for key in ('bank_root','archive_root','state_root','campaign_plan','publication_root',
                'empress_source','python','targets_file'):
        if key not in config:
            raise ValueError('Missing manager config: ' + key)
    for folder in (config['empress_source'],config['bank_root']):
        if folder not in sys.path:
            sys.path.insert(0,folder)
    return config


def normalize_inventory(audit):
    """Accept the adapter's target->product mapping without inferring success."""
    return audit['targets']


def cycle(config, *, prepare=True, collect=True):
    from . import downloads
    from . import empress_adapter
    from . import remote
    targets = Path(config['targets_file']).read_text().splitlines()
    targets = [t for t in targets if t]
    with cycle_lock(config['state_root']):
        if config.get('reviewid_decisions'):
            from .review_sync import synchronize
            synchronize(config)
        state = State(config['state_root'],targets)
        record = {'schema':'gaia-manager-cycle-v1','started_utc':utc(),'status':'running','stages':{},'errors':[]}
        def stage(name, function, summarize=None):
            record['active_stage'] = name
            write_json(Path(config['state_root'])/'cycle-current.json',record)
            try:
                result = function()
                observation = summarize(result) if summarize else result
                record['stages'][name] = observation
                state.event(name,observation)
                write_json(Path(config['state_root'])/'cycle-current.json',record)
                return result
            except Exception as error:
                detail = {'stage':name,'type':type(error).__name__,'reason':str(error)}
                record['errors'].append(detail)
                state.event(name,detail)
                logging.exception('Gaia manager stage failed: %s',name)
                write_json(Path(config['state_root'])/'cycle-current.json',record)
                return None

        if collect:
            from .jobs import collect_downloads, refresh_sessions
            stage('collect_downloads',lambda:collect_downloads(config))
            stage('refresh_remote_sessions',lambda:refresh_sessions(config))
        stage('file_downloads',lambda:downloads.file_existing_downloads(config))
        audit = stage('audit_filed',lambda:downloads.audit_filed(config),
                      lambda a:{k:a[k] for k in ('schema','updated_utc','target_count','products','issues')})
        if audit is not None:
            records = normalize_inventory(audit)
            state.inventory(records)
            if prepare:
                from .jobs import update_download_assignments
                completed_pairs = {(row['source_id'],product) for products in records.values()
                    for product,row in products.items() if row['status'] in {'filed','queried_empty','unavailable'}}
                completed_pairs.update(tuple(pair) for pair in audit.get('provisional_candidates',{}).get('completed_source_products',[]))
                stage('revoke_completed_downloads',lambda:update_download_assignments(config,completed_pairs))
            # Previously ready inputs lose current credit if their central
            # epoch file is missing, corrupt or changed.
            for target in targets:
                prior = state.target(target)
                epoch = records.get(target,{}).get('epoch_astrometry',{})
                if prior['status']=='ready' and (epoch.get('status')!='filed' or
                                                epoch.get('sha256')!=prior['epoch_sha256']):
                    state.target_status(target,'waiting_for_epochs',error='Filed epoch changed or unavailable')
            if prepare:
                stage('sirius_scheduler',lambda:remote.ensure_scheduler(config))
                prepared_count = 0
                preparation_deadline = time.monotonic()+config.get('prepare_seconds',900)
                processing_path = Path(config['state_root'])/'processing-targets.json'
                processing = json.loads(processing_path.read_text()) if processing_path.exists() else {}
                def priority(target):
                    row = state.target(target)
                    pending = processing.get(target,{})
                    job = pending.get('queued_job')
                    completed = bool(job and (Path(job).parent/'processing-receipt.json').is_file())
                    return (not completed,row['status']=='blocked',row['updated_utc'],row['ordinal'])
                candidates = sorted(targets,key=priority)
                for target in candidates:
                    epoch = records.get(target,{}).get('epoch_astrometry',{})
                    prior = state.target(target)
                    if epoch.get('status')!='filed' or (prior['status']=='ready' and
                        json.loads(prior['ready_receipt'] or '{}').get('empress_analysis_verified') is True):
                        continue
                    if prepared_count >= config.get('prepare_batch',25) or time.monotonic()>=preparation_deadline:
                        break
                    prepared_count += 1
                    try:
                        state.target_status(target,'preparing',epoch_sha256=epoch['sha256'])
                        prepared = empress_adapter.prepare_target(
                            target,epoch['path'],output_root=Path(config['state_root'])/'empress',
                            reddbank_root=config['bank_root'],expected_source_id=epoch['source_id'],epoch_metadata=epoch,
                            reference_context_run=config.get('reference_context_run'))
                        if prepared.get('status')=='processing':
                            state.target_status(target,'processing',epoch_sha256=epoch['sha256'])
                            processing[target] = prepared['receipt']
                            write_json(processing_path,processing)
                            state.event('empress_processing',prepared,target)
                            continue
                        if prepared.get('status') not in {'prepared','ready'}:
                            raise ValueError('EMPRESS preparation blocked: ' + json.dumps(prepared))
                        if prepared.get('receipt',{}).get('numerical_processing_verified') is not True:
                            raise ValueError('Current EMPRESS numerical processing was not verified')
                        generation = prepared.get('generation') or prepared['manifest_sha256']
                        prepared['generation'] = generation
                        if prepared.get('target') != target or prepared.get('epoch_sha256') != epoch['sha256']:
                            raise ValueError('EMPRESS output differs from the filed target or epoch identity')
                        if not remote.submissions_enabled(config):
                            write_json(Path(config['state_root'])/'prepared-for-sirius'/(target+'.json'),prepared)
                            state.target_status(target,'prepared',epoch_sha256=epoch['sha256'])
                            processing.pop(target,None)
                            write_json(processing_path,processing)
                            state.event('empress_prepared_sirius_paused',prepared,target)
                            continue
                        deployed = remote.deploy_inputs(config,target,prepared)
                        if deployed.get('remote_verified') is not True:
                            raise ValueError('Sirius delivery was not verified')
                        deployed['empress_analysis_verified'] = True
                        deployed['empress_analysis'] = prepared['receipt']['empress_analysis']
                        expected = dict(target=target, generation=generation, epoch_sha256=epoch['sha256'],
                                        manifest_sha256=prepared['manifest_sha256'])
                        if any(deployed.get(key) != value for key,value in expected.items()):
                            raise ValueError('Sirius delivery receipt differs from the prepared input pins')
                        state.target_status(target,'ready',epoch_sha256=epoch['sha256'],
                                            generation=generation,receipt=deployed)
                        processing.pop(target,None)
                        write_json(processing_path,processing)
                        state.event('empress_delivered',deployed,target)
                    except Exception as error:
                        state.target_status(target,'blocked',epoch_sha256=epoch.get('sha256'),error=str(error))
                        state.event('empress_blocked',{'type':type(error).__name__,'reason':str(error)},target)
                        logging.exception('EMPRESS handoff blocked for %s',target)
                record['stages']['empress_attempted'] = prepared_count
        if prepare:
            if hasattr(remote,'tick'):
                stage('sirius_tick',lambda:remote.tick(config))
            runs = stage('cloak_reconcile',lambda:remote.reconcile(config))
            if runs is not None:
                for run in runs:
                    if run.get('target') in targets:
                        try:
                            status = {'ready':'pending','submission_unknown':'unknown'}.get(run['status'],run['status'])
                            state.cloak_status(run['target'],run['generation'],status,run)
                        except (ValueError, KeyError, TypeError) as error:
                            detail = {'stage':'cloak_merge','target':run.get('target'),
                                      'type':type(error).__name__,'reason':str(error)}
                            record['errors'].append(detail)
                            state.event('cloak_merge',detail,run.get('target'))
                            logging.exception('Invalid CLOAK observation for %s',run.get('target'))
        record['completed_utc'] = utc()
        record['active_stage'] = None
        record['status'] = 'completed_with_errors' if record['errors'] else 'completed'
        record['summary'] = state.export(config['archive_root'],downloads.PRODUCTS)
        write_json(Path(config['state_root'])/'cycle-current.json',record)
        state.db.close()
        return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('command',choices=['cycle','inventory','start-downloads','install','status'])
    args = parser.parse_args(argv)
    config = read_config(args.config)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.command=='status':
        print((Path(config['archive_root'])/'manager_status.json').read_text())
    elif args.command=='install':
        from .jobs import install_local_timer
        from . import remote
        remote.install(config)
        remote.ensure_scheduler(config)
        print(json.dumps(install_local_timer(config,args.config),indent=2))
    elif args.command=='start-downloads':
        from .jobs import start_downloads
        print(json.dumps(start_downloads(config),indent=2))
    else:
        try:
            result = cycle(config,prepare=args.command=='cycle')
        except BlockingIOError:
            print(json.dumps({'status':'cycle_already_running'}))
            return 0
        print(json.dumps(result.get('summary',{}),indent=2))
        return int(bool(result['errors']))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
