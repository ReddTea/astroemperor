"""Acquisition associations, including explicitly unconfirmed candidate sources.

The frozen scientific target association is never changed by this module.
Candidate files have their own namespace and cannot supply inference readiness.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re


def _source(value):
    if not isinstance(value,str) or not re.fullmatch(r'[1-9][0-9]*',value) or int(value)>2**63-1:
        raise ValueError('Acquisition source IDs must be exact int64 strings')
    return value


def load_candidate_plan(config):
    """Follow a hash-pinned discovery checkpoint to its immutable plan."""
    path=Path(config['candidate_acquisition_plan']).resolve()
    raw=path.read_bytes();plan=json.loads(raw)
    if plan.get('schema')=='gaia-manager-candidate-acquisition-current-v1':
        reference=plan['plan'];path=Path(reference['path']).resolve();raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=reference['sha256']:
            raise ValueError('Candidate discovery checkpoint checksum differs')
        plan=json.loads(raw)
    return plan,{'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


def bindings(config, campaign=None):
    if campaign is None:
        campaign=json.loads(Path(config['campaign_plan']).read_text())
    result=defaultdict(list)
    for target,row in campaign['targets'].items():
        sid=row.get('selected_source_id')
        if sid is not None:
            result[_source(sid)].append({'target':target,'source_id':sid,'provisional':False,
                'identity_status':row.get('scientific_identity_status'),
                **({'identity_review':row['identity_review_evidence']} if row.get('identity_review_evidence') else {})})
    scope=config.get('candidate_acquisition_plan')
    if not scope:
        return dict(result)
    plan,pin=load_candidate_plan(config)
    unresolved={t for t,r in campaign['targets'].items() if r.get('selected_source_id') is None}
    original=set(campaign.get('candidate_discovery_roster',unresolved))
    if not unresolved<=original or set(plan.get('target_order',[]))!=original or set(plan.get('targets',{}))!=original:
        raise ValueError('Candidate acquisition must retain the entire unresolved roster')
    for target,row in plan['targets'].items():
        if row.get('selected_source_id') is not None or row.get('scientific_identity_accepted') is True:
            raise ValueError('An acquisition candidate cannot promote scientific identity')
        for sid in dict.fromkeys(row.get('candidate_source_ids',[])):
            sid=_source(sid)
            if campaign['targets'][target].get('selected_source_id')==sid:
                continue
            evidence=[]
            for entry in row.get('candidate_evidence',{}).get(sid,[]):
                reference=entry.get('evidence_sha256')
                if reference not in plan.get('evidence',{}):
                    raise ValueError('Candidate source evidence is absent from the pinned plan')
                evidence.append(dict(entry,source_evidence=plan['evidence'][reference]))
            result[sid].append({'target':target,'source_id':sid,'provisional':True,
                'identity_status':'candidate_pending_posterior_review',
                'acquisition_plan':pin,'candidate_evidence':evidence or row.get('evidence_pins',[])})
    return dict(result)


def candidate_record_path(config,target,sid,product):
    from .downloads import component
    return Path(config['state_root'])/'candidate-filed'/component(target)/_source(sid)/(product+'.json')


def candidate_destination(config,target,sid,basename):
    from .downloads import component
    return Path(config['archive_root'])/component(target)/'candidates'/_source(sid)/basename


def plan_assignments(config, completed_pairs=(), *, existing_owners=None, campaign=None):
    """One owner per source/product across confirmed and provisional views."""
    from .downloads import PRODUCTS
    from .priority import order_tasks, ruled_out_targets, selected_sources_first
    by_source=bindings(config,campaign)
    hosts=tuple(config['download_hosts'])
    if not hosts or len(set(hosts))!=len(hosts):
        raise ValueError('Acquisition needs distinct download queues')
    done=set(completed_pairs);owners=existing_owners or {};assigned={h:[] for h in hosts}
    def priority(item):
        sid,views=item
        if any(not view['provisional'] for view in views):
            return 0,int(sid)
        saved_dr4=any(evidence.get('origin')=='DR4' for view in views
                       for evidence in view.get('candidate_evidence',[]))
        return (1 if saved_dr4 else 2),int(sid)
    for sid,views in sorted(by_source.items(),key=priority):
        targets=sorted({view['target'] for view in views})
        for product in PRODUCTS:
            if (sid,product) in done:
                continue
            key=sid+':'+product
            host=owners.get(key)
            if host is None:
                host=max(hosts,key=lambda h:hashlib.sha256((key+':'+h).encode()).digest())
            if host not in assigned:
                raise ValueError('An active source/product owner cannot be silently reassigned')
            assigned[host].append({'source_id':sid,'product':product,'targets':targets,
                                  'has_provisional_associations':any(v['provisional'] for v in views)})
    ruled_out = ruled_out_targets(config)
    selected = selected_sources_first(config, campaign)
    assigned = {host: order_tasks(rows, ruled_out, selected_sources=selected) for host, rows in assigned.items()}
    return {'schema':'gaia-manager-download-assignments-v1','assignments':assigned,
            'resolved_targets':len({v['target'] for views in by_source.values() for v in views if not v['provisional']}),
            'provisional_targets':len({v['target'] for views in by_source.values() for v in views if v['provisional']}),
            'provisional_source_candidates':len({sid for sid,views in by_source.items() if any(v['provisional'] for v in views)}),
            'unique_sources':len(by_source),'completed_pairs':len(done),
            'pending_pairs':sum(map(len,assigned.values())),'disjoint':True}


def file_retained_candidates(config, campaign=None):
    """Fan out verified central source facts to provisional views, without I/O requests.

    A canonical completed pair can be absent from every acquisition queue. Its
    exact retained bytes must still populate subsequently discovered candidate
    associations, while the candidate identity remains explicitly unconfirmed.
    """
    import os
    import tempfile
    from . import downloads as d
    if not config.get('candidate_acquisition_plan'):
        return {'filed':0,'source_products_reused':0,'issues':[]}
    if campaign is None:
        campaign=d.load_campaign(config['campaign_plan'])
    by_source=bindings(config,campaign)
    shared={sid:views for sid,views in by_source.items()
            if any(v['provisional'] for v in views) and any(not v['provisional'] for v in views)}
    root=Path(config['archive_root']).resolve()
    publisher=None;cache={};filed=0;reused=0;issues=[]
    d._begin_native_pass()
    d._SELECTION_CACHE.clear()

    def copy_consumer(target,sid,product,pin):
        basename=d.component(target)+('_gdr4.vot' if product=='epoch_astrometry' else '_gdr4_photometry.vot')
        destination=candidate_destination(config,target,sid,basename)
        if not destination.resolve().is_relative_to(root):
            raise ValueError('Candidate destination escapes the central archive')
        if destination.exists() and d._pin(destination)['sha256']!=pin['sha256']:
            destination=destination.parent/'.gaia-conflicts'/basename/pin['sha256']
        if not destination.resolve().is_relative_to(root):
            raise ValueError('Candidate conflict destination escapes the central archive')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            raw=d._checked_pin(pin,root)
            fd,temporary=tempfile.mkstemp(prefix='.candidate-',dir=destination.parent)
            try:
                with os.fdopen(fd,'wb') as stream:
                    stream.write(raw);stream.flush();os.fsync(stream.fileno())
                os.replace(temporary,destination)
            finally:Path(temporary).unlink(missing_ok=True)
        return d._pin(destination,pin['sha256'],root=root)

    for sid,views in shared.items():
        canonical=[v for v in views if not v['provisional']]
        provisional=[v for v in views if v['provisional']]
        for product in d.PRODUCTS:
            verified=None
            for source_view in canonical:
                path=d._record_path(config,source_view['target'],product)
                if not path.exists():continue
                try:
                    record_pin=d._pin(path,root=root);saved=d.read(path)
                    if (saved.get('schema')!=d.SCHEMA or saved.get('target')!=source_view['target']
                            or saved.get('source_id')!=sid or saved.get('product')!=product
                            or saved.get('provisional') is True):
                        raise ValueError('Canonical retained association differs')
                    status=saved.get('status');with_data=saved.get('with_data')
                    if status not in {'filed','queried_empty','unavailable'}:
                        continue
                    source_pin={'path':saved['path'],'sha256':saved['sha256']}
                    d._checked_pin(source_pin,root)
                    native=None
                    if status=='unavailable':
                        if with_data is not False:raise ValueError('Unavailable epochs cannot contain observations')
                        d._check_retained_pin(saved['context'],root)
                        d._validate_availability(config,product,sid,saved['availability_selection'])
                    elif product in d.EPOCHS:
                        if status!='filed' or with_data is not True:
                            raise ValueError('Retained epochs require actual native observations')
                        if saved['artifact']['source']['sha256']!=source_pin['sha256']:
                            raise ValueError('Canonical epoch copy differs from its native artifact')
                        for pin in d._artifact_pins(saved['artifact']):d._checked_pin(pin,root)
                        if publisher is None:publisher=d._runtime(config)
                        native=d._validated_native(config,publisher,saved['artifact'],sid,product.upper(),cache)
                        if native['native_validation'].get('validation_status')!='verified_raw_contract':
                            raise ValueError('Retained native source contract is unverified')
                    else:
                        d._check_retained_pin(saved['context'],root)
                        selections=[d._validate_selection(config,product,sid,item) for item in saved['selections']]
                        if (not selections or any(selections)!=with_data
                                or status!=('filed' if with_data else 'queried_empty')):
                            raise ValueError('Retained catalogue selection/data state differs')
                    # Pin the exact record consumed, even if a concurrent filer
                    # updates its latest pointer after this bounded read.
                    d._checked_pin(record_pin,root)
                    record_pin=d._archive_object(config,path,record_pin['sha256'])
                    verified=(saved,source_pin,record_pin,native)
                    break
                except (OSError,ValueError,KeyError,TypeError) as error:
                    issues.append({'target':source_view['target'],'source_id':sid,'product':product,
                                   'error_class':type(error).__name__})
            if verified is None:continue
            saved,source_pin,record_pin,native=verified;reused+=1
            for view in provisional:
                target=view['target']
                try:
                    current=candidate_record_path(config,target,sid,product)
                    if current.exists():
                        try:
                            previous=d.read(current)
                            if (previous.get('schema')!=d.SCHEMA or previous.get('target')!=target
                                    or previous.get('source_id')!=sid or previous.get('product')!=product
                                    or previous.get('provisional') is not True
                                    or previous.get('scientific_identity_accepted') is not False):
                                raise ValueError('Candidate association differs')
                            d._checked_pin({'path':previous['path'],'sha256':previous['sha256']},root)
                            previous_status=previous.get('status')
                            if previous_status=='unavailable_provisional':
                                if previous.get('with_data') is not False:raise ValueError('Unavailable candidate contains observations')
                                d._check_retained_pin(previous['context'],root)
                                d._validate_availability(config,product,sid,previous['availability_selection'])
                            elif product in d.EPOCHS:
                                if previous_status!='filed_provisional' or previous.get('with_data') is not True:
                                    raise ValueError('Candidate epochs are incomplete')
                                if previous['artifact']['source']['sha256']!=previous['sha256']:
                                    raise ValueError('Candidate epoch copy differs from its native artifact')
                                for pin in d._artifact_pins(previous['artifact']):d._checked_pin(pin,root)
                                if publisher is None:publisher=d._runtime(config)
                                prior_native=d._validated_native(config,publisher,previous['artifact'],sid,product.upper(),cache)
                                if prior_native['native_validation'].get('validation_status')!='verified_raw_contract':
                                    raise ValueError('Candidate native contract is unverified')
                            else:
                                d._check_retained_pin(previous['context'],root)
                                selected=[d._validate_selection(config,product,sid,item) for item in previous['selections']]
                                if (not selected or any(selected)!=previous.get('with_data') or
                                        previous_status!=('filed_provisional' if any(selected) else 'queried_empty_provisional')):
                                    raise ValueError('Candidate catalogue state differs')
                            continue
                        except (OSError,ValueError,KeyError,TypeError):
                            pass  # Repair only missing/invalid candidate receipts.
                    row={'target':target,'source_id':sid,'product':product,
                        'status':{'filed':'filed_provisional','queried_empty':'queried_empty_provisional',
                                  'unavailable':'unavailable_provisional'}[saved['status']],
                        'with_data':saved['with_data'],'path':source_pin['path'],'sha256':source_pin['sha256'],
                        'provisional':True,'scientific_identity_accepted':False,
                        'identity_status':'candidate_pending_posterior_review',
                        'holds':['identity_or_shared_source_review_required'],'source_aliases':[target],
                        'acquisition_binding':d._archive_pins(config,view),
                        'retained_canonical_source_record':record_pin,'filed_utc':d.utc()}
                    if saved['status']=='unavailable':
                        row.update(unavailable=True,availability_selection=saved['availability_selection'],
                            availability_basis='official_all_source_flags_literal_false',context=saved['context'])
                    elif product in d.EPOCHS:
                        copied=copy_consumer(target,sid,product,source_pin)
                        row.update(path=copied['path'],sha256=copied['sha256'],artifact=saved['artifact'],
                                   native_validation=native['native_validation'],metadata=json.loads(native['metadata_raw']))
                    else:
                        row.update(context=saved['context'],selections=saved['selections'])
                    d._write_record(config,row);filed+=1
                except (OSError,ValueError,KeyError,TypeError) as error:
                    issues.append({'target':target,'source_id':sid,'product':product,
                                   'error_class':type(error).__name__})
    return {'filed':filed,'source_products_reused':reused,'issues':issues}


def audit_candidates(config, campaign=None):
    """Validate retained candidate bytes without claiming target confirmation."""
    from . import downloads as d
    from .state import atomic,write_json,utc
    if campaign is None:
        campaign=d.load_campaign(config['campaign_plan'])
    by_source=bindings(config,campaign)
    requested={v['target'] for views in by_source.values() for v in views if v['provisional']}
    if config.get('candidate_acquisition_plan'):
        requested=set(load_candidate_plan(config)[0]['target_order'])
    requested={target for target in requested if campaign['targets'][target].get('selected_source_id') is None}
    results={t:{} for t in requested};issues=[];publisher=None;cache={}
    output=io.StringIO();writer=csv.writer(output)
    writer.writerow(['target','candidate_source_id','product','status','path','sha256','identity_confirmed'])
    for sid,views in by_source.items():
        for view in views:
            if not view['provisional']:
                continue
            target=view['target'];results.setdefault(target,{})[sid]={}
            for product in d.PRODUCTS:
                path=candidate_record_path(config,target,sid,product)
                row={'status':'pending','source_id':sid,'provisional':True}
                if path.exists():
                    try:
                        saved=d.read(path)
                        if (saved.get('schema')!=d.SCHEMA or saved.get('product')!=product or
                            saved.get('target')!=target or saved.get('source_id')!=sid or
                            saved.get('provisional') is not True or saved.get('scientific_identity_accepted') is True):
                            raise ValueError('Candidate filing association changed')
                        if product in d.EPOCHS:
                            if saved.get('status')=='unavailable_provisional':
                                d._validate_availability(config,product,sid,saved['availability_selection'])
                            else:
                                if publisher is None:
                                    publisher=d._runtime(config)
                                verified=d._validated_native(config,publisher,saved['artifact'],sid,product.upper(),cache)
                                if verified['native_validation'].get('validation_status')!='verified_raw_contract':
                                    raise ValueError('Candidate native contract is unverified')
                            d._checked_pin({'path':saved['path'],'sha256':saved['sha256']},config['archive_root'])
                        else:
                            d._check_retained_pin(saved['context'],config['archive_root'])
                            valid=[d._validate_selection(config,product,sid,s) for s in saved['selections']]
                            if not valid or any(valid)!=saved['with_data']:
                                raise ValueError('Candidate source selection no longer matches original bytes')
                        if saved.get('status') not in {'filed_provisional','queried_empty_provisional','unavailable_provisional'}:
                            raise ValueError('Candidate completion state differs')
                        row=saved
                    except (OSError,ValueError,KeyError,TypeError) as error:
                        issues.append({'target':target,'source_id':sid,'product':product,'error_class':type(error).__name__})
                results[target][sid][product]=row
                writer.writerow([target,sid,product,row['status'],row.get('path',''),row.get('sha256',''),False])
    current={target:results[target] for target in requested}
    epoch_targets={target for target,sources in current.items() if any(
        products['epoch_astrometry'].get('status')=='filed_provisional' for products in sources.values())}
    summary={'schema':'gaia-manager-provisional-acquisition-status-v1','updated_utc':utc(),
             'requested_targets':len(requested),'targets_with_source_candidates':sum(bool(v) for v in current.values()),
             'candidate_sources':sum(len(v) for v in current.values()),'targets_with_epoch_astrometry':len(epoch_targets),
             'scientific_identities_promoted':0,'issues':issues,
             'completed_source_products':sorted({(sid,product) for sources in results.values()
                 for sid,products in sources.items() for product,row in products.items()
                 if row['status'] in {'filed_provisional','queried_empty_provisional','unavailable_provisional'}})}
    root=Path(config['state_root'])/'candidates-243';root.mkdir(parents=True,exist_ok=True)
    atomic(root/'products_manifest.csv',output.getvalue())
    write_json(root/'status.json',summary)
    return current,summary
