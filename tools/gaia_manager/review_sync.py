"""Pin saved ReviewID decisions into an additive acquisition-plan successor.

USE without a selected ID never chooses a component. Bright-catalogue IDs
never become main-catalogue IDs. Original plans and reviewer files are intact.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from . import downloads as d
from .state import write_json,utc


def build(base, decisions, dataset, evidence):
    if (decisions.get('format')!='ReviewID-shared-decisions' or decisions.get('version')!=2
            or decisions.get('dataset_id')!=dataset.get('dataset_id')):
        raise ValueError('ReviewID dataset/decision identity differs')
    cases={row['target']:row for row in dataset['cases']}
    if len(cases)!=len(dataset['cases']):
        raise ValueError('Review dataset has duplicate targets')
    result=deepcopy(base);original={t for t,v in base['targets'].items() if v.get('selected_source_id') is None}
    result['candidate_discovery_roster']=base.get('candidate_discovery_roster',sorted(original))
    selected=[];multiple=[];special=[];ruled=[];conflicts=[]
    verdicts=Counter()
    for target,entry in decisions['records'].items():
        if target not in cases or target not in result['targets']:
            raise ValueError('Review target is outside the exact campaign/dataset')
        record=entry['record'];verdict=record['verdict'];verdicts[verdict]+=1
        if verdict not in {'USE','RULED OUT','UNREVIEWED'}:
            raise ValueError('Unsupported ReviewID verdict')
        row=result['targets'][target]
        row['identity_review_verdict']=verdict
        if verdict=='RULED OUT':
            ruled.append(target)
        if target not in original or verdict!='USE':
            # Existing bindings are not silently redirected by a review import.
            sid=record.get('dr4_id')
            if verdict=='USE' and sid and row.get('selected_source_id')!=sid:
                conflicts.append(target)
            continue
        if record.get('gdr4_unresolved') is True:
            multiple.append(target);continue
        sid=record.get('dr4_id')
        if not sid:
            multiple.append(target);continue
        d.exact_source(sid)
        matches=[c for c in cases[target].get('candidates',[]) if c.get('dr4_id')==sid]
        if record.get('id_origin')=='candidate' and len(matches)!=1:
            raise ValueError('Selected review ID is not one exact saved candidate')
        namespace=(matches[0].get('catalogue_table','gaiadr4.gaia_source') if matches else 'gaiadr4.gaia_source')
        if namespace not in {'gaiadr4.gaia_source','gaiadr4.all_source_astrometry'}:
            special.append({'target':target,'source_id':sid,'catalogue_table':namespace})
            row['reviewed_special_source']=special[-1];continue
        row.update(selected_source_id=sid,admission_status='saved_reviewid_USE_acquisition',
                   scientific_identity_status='reviewid_use_acquisition_authorized',
                   scientific_identity_accepted=False,
                   identity_review_evidence={'decision':record,'revision':entry['revision'],**evidence})
        selected.append(target)
    if conflicts:
        raise ValueError('Saved review conflicts with existing selected IDs: '+','.join(conflicts))
    result['identity_review_import']={'schema':'gaia-manager-reviewid-import-v1',
        'review_verdicts':dict(verdicts),'new_selected_targets':sorted(selected),
        'USE_without_unique_main_source':sorted(multiple),'special_catalogue_sources':special,
        'ruled_out_targets':sorted(ruled),'evidence':evidence,
        'scientific_identity_promotions':0,
        'scope':'Saved USE decisions admit exact main-catalogue acquisition; scientific references and component checks remain independent.'}
    return result


def synchronize(config):
    decisions_path=config.get('reviewid_decisions');dataset_path=config.get('reviewid_dataset')
    if not decisions_path or not dataset_path:
        return {'status':'not_configured'}
    state=Path(config['state_root']);base_path=Path(config.get('base_campaign_plan',config['campaign_plan']))
    base=d.load_campaign(base_path)
    raw=Path(decisions_path).read_bytes();dataset_raw=Path(dataset_path).read_bytes()
    decisions=json.loads(raw);dataset=json.loads(dataset_raw)
    if Path(decisions_path).read_bytes()!=raw or Path(dataset_path).read_bytes()!=dataset_raw:
        raise ValueError('Review source changed while being pinned')
    evidence={'base_campaign':d._archive_object(config,base_path),
              'decisions':d._archive_object(config,decisions_path,d.digest(raw)),
              'dataset':d._archive_object(config,dataset_path,d.digest(dataset_raw))}
    plan=build(base,decisions,dataset,evidence)
    content=d.encoded(plan);folder=state/'reviewed-campaigns';folder.mkdir(exist_ok=True)
    destination=folder/(hashlib.sha256(content).hexdigest()+'.json')
    if not destination.exists():d.atomic(destination,plan)
    config['base_campaign_plan']=str(base_path)
    config['campaign_plan']=str(destination)
    info=plan['identity_review_import']
    summary={'schema':'gaia-manager-review-sync-v1','updated_utc':utc(),
        'status':'synchronized','effective_campaign':d._pin(destination),'review_verdicts':info['review_verdicts'],
        'new_selected_targets':len(info['new_selected_targets']),
        'USE_without_unique_main_source':len(info['USE_without_unique_main_source']),
        'special_catalogue_sources':info['special_catalogue_sources'],
        'ruled_out_targets':len(info['ruled_out_targets']),
        'remaining_without_selected_main_source':sum(v.get('selected_source_id') is None for v in plan['targets'].values()),
        'scientific_identity_promotions':0}
    write_json(state/'identity-sync.json',summary)
    if config.get('configuration_file'):
        write_json(config['configuration_file'],config)
    return summary


def file_selected_candidates(config):
    """Reuse verified exact-source downloads under the newly selected view."""
    from .acquisition import candidate_record_path
    import os
    import tempfile
    plan=d.load_campaign(config['campaign_plan']);publisher=None;cache={};filed=0;issues=[]
    d._begin_native_pass();d._SELECTION_CACHE.clear()
    for target in plan.get('identity_review_import',{}).get('new_selected_targets',[]):
        row=plan['targets'][target];sid=row['selected_source_id']
        for product in d.PRODUCTS:
            existing=d._record_path(config,target,product)
            if existing.exists():
                value=d.read(existing)
                if value.get('source_id')==sid and value.get('status') in {'filed','queried_empty','unavailable'}:
                    continue
            path=candidate_record_path(config,target,sid,product)
            if not path.exists():continue
            try:
                saved=d.read(path)
                if (saved.get('schema')!=d.SCHEMA or saved.get('target')!=target or saved.get('source_id')!=sid or saved.get('product')!=product
                        or saved.get('provisional') is not True):raise ValueError('Candidate association differs')
                d._checked_pin({'path':saved['path'],'sha256':saved['sha256']},config['archive_root'])
                status=saved['status']
                if status=='unavailable_provisional':
                    d._validate_availability(config,product,sid,saved['availability_selection']);status='unavailable'
                elif product in d.EPOCHS:
                    if publisher is None:publisher=d._runtime(config)
                    d._validated_native(config,publisher,saved['artifact'],sid,product.upper(),cache)
                    name=d.component(target)+('_gdr4.vot' if product=='epoch_astrometry' else '_gdr4_photometry.vot')
                    destination=Path(config['archive_root'])/target/name;destination.parent.mkdir(parents=True,exist_ok=True)
                    if destination.exists() and d._pin(destination)['sha256']!=saved['sha256']:
                        destination=destination.parent/'.gaia-conflicts'/name/saved['sha256'];destination.parent.mkdir(parents=True,exist_ok=True)
                    if not destination.exists():
                        raw=d._checked_pin({'path':saved['path'],'sha256':saved['sha256']},config['archive_root'])
                        fd,temporary=tempfile.mkstemp(prefix='.reviewed-source-',dir=destination.parent)
                        try:
                            with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
                            os.replace(temporary,destination)
                        finally:Path(temporary).unlink(missing_ok=True)
                    saved.update(d._pin(destination,saved['sha256']));status='filed'
                else:
                    values=[d._validate_selection(config,product,sid,s) for s in saved['selections']]
                    if not values or any(values)!=saved['with_data']:raise ValueError('Candidate rows differ')
                    status='filed' if any(values) else 'queried_empty'
                saved.update(status=status,provisional=False,scientific_identity_accepted=False,
                    identity_status=row['scientific_identity_status'],
                    acquisition_binding={'identity_review':row['identity_review_evidence']},
                    holds=['scientific_identity_or_reference_admission_pending'],source_aliases=[target],filed_utc=utc())
                d._write_record(config,saved);filed+=1
            except (OSError,ValueError,KeyError,TypeError) as error:
                issues.append({'target':target,'product':product,'error_class':type(error).__name__})
    return {'filed':filed,'issues':issues}
