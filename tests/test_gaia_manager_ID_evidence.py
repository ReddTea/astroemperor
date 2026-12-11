"""Pinned finite ID-review packets reuse the established catalogue machinery."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from tools.gaia_manager import aip, catalogue_evidence as c
from test_gaia_manager_catalogue_evidence import envelope, http


@pytest.fixture
def packet(tmp_path):
    def write(name,value):
        path=tmp_path/name;aip.atomic(path,value);return c._pin(path)
    evidence=write('evidence.json',{})
    view=write('view.json',{'revision':'idv_request','files':{'ID-verification/evidence.json':evidence['sha256']}})
    manual=write('manual/events/idr_fixture.json',{})
    baseline={key:write(key+'.json',{}) for key in ('base_resolver','catalogue','descriptor','final242_overlay')}
    baseline.update(owner=dict(evidence,revision='idv_request'),view=view,rosters=[write('roster.json',{})],
                    manual_event_pins={manual['path']:manual['sha256']})
    base=write('baseline.json',baseline)
    ids=['9007199254740993','9007199254740995']
    needs=[]
    for table,column,sid,priority in [('gaiadr4.dr3_neighbourhood','dr3_source_id',ids[0],True),
        ('gaiadr4.dr3_neighbourhood','dr3_source_id',ids[1],False),
        ('gaiadr4.dr3_neighbourhood','source_id',ids[0],True),('gaiadr4.gaia_source','source_id',ids[0],True)]:
        needs.append({'table':table,'column':column,'source_object_id':sid,'target_ids':['tgt_'+sid],
                      'in_reddsample':priority,'display_names':['Native name'],'execution':'W01_CACHE_FIRST_QUEUED_NOT_SENT'})
    value={'state':'FINITE_EXACT_ID_EVIDENCE_REQUEST_NO_ADOPTION','baseline_pin':base,'needs':needs,
           'offline_parse_needs':[{'source_object_id':'99','reference':{'path':'already-received-array-payload'}}]}
    pin=write('request.json',value)
    return {'path':Path(pin['path']),'sha':pin['sha256'],'value':value,'ids':ids,'baseline':baseline,
            'config':{'archive_root':str(tmp_path/'bank'),'aip_token_file':str(tmp_path/'private-token')}}


def native(root,job,ids):
    return envelope(root,job,ids,counterpart=job['table'].endswith('dr3_neighbourhood'))


def test_finite_JSON_plan_preserves_scope_priority_refs_and_offline_holds(packet):
    planned=c.plan_ID_evidence(packet['path'],packet['sha'])
    assert len(planned['jobs'])==4 and len(planned['records'])==4
    assert [job['priority'] for job in planned['jobs']]==[0,1,0,0]
    assert planned['offline_parse_needs']==packet['value']['offline_parse_needs']
    assert all('WHERE '+job['column']+' IN (' in job['query'] for job in planned['jobs'])
    assert all(record['target_refs'][0]['target_ids'] for record in planned['records'])
    reserved=c.plan_ID_evidence(packet['path'],packet['sha'],redd_only=True,
        filter_scopes=['gaiadr4.dr3_neighbourhood|dr3_source_id'],
        cache_index={'gaiadr4.gaia_source|source_id':[packet['ids'][0]]},
        blocked={'gaiadr4.dr3_neighbourhood|source_id':[packet['ids'][0]]})
    assert len(reserved['jobs'])==1 and reserved['jobs'][0]['ids']==[packet['ids'][0]]
    assert {record['reservation'] for record in reserved['records']}=={
        'planned','filtered_not_requested','main_owned_not_requested','cache_reserved_requires_verified_proof'}


@pytest.mark.parametrize('change',[{'table':'gaiadr3.gaia_source'},{'column':'designation'},
    {'source_object_id':'9007199254740993.0'},{'in_reddsample':'true'},{'target_ids':[]}])
def test_ID_packet_scope_is_narrow_and_exact(packet,change):
    value=deepcopy(packet['value']);value['needs'][0].update(change);aip.atomic(packet['path'],value)
    with pytest.raises(ValueError):c.plan_ID_evidence(packet['path'],aip.sha(packet['path'].read_bytes()))


@pytest.mark.parametrize('change',['baseline','manual_content','manual_addition','view'])
def test_baseline_manual_and_owner_CAS_pins_hold(packet,change):
    planned=c.plan_ID_evidence(packet['path'],packet['sha'])
    if change=='baseline':Path(packet['value']['baseline_pin']['path']).write_text('{}')
    if change=='manual_content':Path(next(iter(packet['baseline']['manual_event_pins']))).write_text('changed')
    if change=='manual_addition':aip.atomic(Path(next(iter(packet['baseline']['manual_event_pins']))).with_name('new_event.json'),{})
    if change=='view':Path(packet['baseline']['view']['path']).write_text('{}')
    with pytest.raises(ValueError):c._current(planned)


@pytest.mark.parametrize('new_target',[False,True])
def test_unpinned_manual_event_before_plan_is_rejected(packet,new_target):
    event=Path(next(iter(packet['baseline']['manual_event_pins'])))
    path=event.parents[2]/'new_target'/'events'/'new_event.json' if new_target else event.with_name('new_event.json')
    aip.atomic(path,{})
    with pytest.raises(ValueError,match='manual_event_(directory|root)_changed'):
        c.plan_ID_evidence(packet['path'],packet['sha'])


def test_first_manual_event_under_new_target_after_plan_is_rejected(packet):
    planned=c.plan_ID_evidence(packet['path'],packet['sha'])
    event=Path(next(iter(packet['baseline']['manual_event_pins'])))
    aip.atomic(event.parents[2]/'new_target'/'events'/'new_event.json',{})
    with pytest.raises(ValueError,match='manual_event_root_changed'):c._current(planned)


def test_existing_runner_publishes_immutable_native_allrows_and_empty_then_resumes(packet,tmp_path):
    planned=c.plan_ID_evidence(packet['path'],packet['sha']);by_sql={job['query']:job for job in planned['jobs']}
    calls=[]
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,sql,*a,**k):
            calls.append(sql);job=by_sql[sql]
            return [],native(tmp_path/job['key'],job,[] if job['priority'] else [job['ids'][0]]*2)
        def close(self):pass
    root=tmp_path/'operation'
    manifest=c.run_ID_evidence(packet['config'],packet['path'],packet['sha'],root=root,
                               follow=False,budget_seconds=10,client_factory=Client)
    assert len(calls)==4
    assert [record['status'] for record in manifest['records']]==['data','confirmed_empty','data','data']
    proof=json.loads(Path(manifest['records'][0]['result']['path']).read_text())
    assert len(proof['rows'])==2 and proof['row_mapping_zero_based'][packet['ids'][0]]==[0,1]
    assert proof['scope_evidence']['current_pins'] and manifest['scope_evidence']['manual_event_directories']
    c.run_ID_evidence(packet['config'],packet['path'],packet['sha'],root=root,follow=False,budget_seconds=5,
                      client_factory=lambda *a,**k:pytest.fail('complete proof must not create client'))
    assert len(calls)==4


def test_frozen_dependency_accepts_all_native_candidates_and_rejects_invention(packet,tmp_path):
    planned=c.plan_ID_evidence(packet['path'],packet['sha'])
    job=planned['jobs'][0]
    proof=tmp_path/'forward-proof.json';aip.atomic(proof,{'request':job,'metadata':native(tmp_path/'http',job,job['ids'])})
    dependency=tmp_path/'frozen-dependency.json'
    value={'request_sha256':packet['sha'],'candidate_ids':['99'],'forward_results':[c._pin(proof)]}
    aip.atomic(dependency,value)
    expanded=c.plan_ID_evidence(packet['path'],packet['sha'],dependency_pin=c._pin(dependency))
    extra=[record for record in expanded['records'] if record['source_id']=='99']
    assert len(extra)==2 and all(record['in_reddsample'] for record in extra)
    assert {record['table'] for record in extra}=={'gaiadr4.gaia_source','gaiadr4.dr3_neighbourhood'}
    assert all(record['target_refs'][0]['dependency_origins'][0]['dr3_source_id']==packet['ids'][0] for record in extra)
    value['candidate_ids']=['100'];aip.atomic(dependency,value)
    with pytest.raises(ValueError,match='differ_from_native'):
        c.plan_ID_evidence(packet['path'],packet['sha'],dependency_pin=c._pin(dependency))


def test_dependency_foreign_anchors_cannot_expand_scope(packet,tmp_path):
    planned=c.plan_ID_evidence(packet['path'],packet['sha']);job=deepcopy(planned['jobs'][0])
    job['ids']=['999'];job['query']='SELECT * FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN (999)'
    job['query_sha256']=aip.sha(job['query'].encode());job['key']=c._query_key(job['query'])
    proof=tmp_path/'foreign.json';aip.atomic(proof,{'request':job,'metadata':native(tmp_path/'http',job,['999'])})
    path=tmp_path/'dependency.json';aip.atomic(path,{'request_sha256':packet['sha'],'candidate_ids':['99'],'forward_results':[c._pin(proof)]})
    with pytest.raises(ValueError,match='no_authorized_forward'):
        c.plan_ID_evidence(packet['path'],packet['sha'],dependency_pin=c._pin(path))


def test_native_NULL_forward_counterpart_is_retained_reported_and_not_coerced_to_ID(packet,tmp_path):
    job=c.plan_ID_evidence(packet['path'],packet['sha'])['jobs'][0]
    metadata=native(tmp_path/'http',job,job['ids'])
    old=metadata['retrieval_receipt'];document=ET.fromstring(Path(old['path']).read_bytes())
    document.find('.//{*}TR')[1].text=None
    receipt=http(tmp_path/'http','result',ET.tostring(document,encoding='utf-8',xml_declaration=True),
                 'GET',old['request']['url'])
    receipt['async_job']=old['async_job'];metadata['retrieval_receipt']=receipt
    assert c.validate_result(job,metadata)[0][0]['source_id'] is None
    proof=tmp_path/'null-proof.json';aip.atomic(proof,{'request':job,'metadata':metadata})
    frozen=tmp_path/'frozen-null.json';aip.atomic(frozen,{'request_sha256':packet['sha'],
        'candidate_ids':[],'forward_results':[c._pin(proof)]})
    planned=c.plan_ID_evidence(packet['path'],packet['sha'],dependency_pin=c._pin(frozen))
    assert len(planned['records'])==4
    nulls=planned['dependency_native_NULL_counterpart_rows']
    assert len(nulls)==1 and nulls[0]['source_id'] is None and nulls[0]['row_zero_based']==0


def test_new_manual_event_during_response_prevents_current_publication(packet,tmp_path):
    planned=c.plan_ID_evidence(packet['path'],packet['sha']);job=planned['jobs'][0]
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,*a,**k):
            metadata=native(tmp_path/'http',job,job['ids'])
            aip.atomic(Path(next(iter(packet['baseline']['manual_event_pins']))).with_name('new_event.json'),{})
            return [],metadata
        def close(self):pass
    with pytest.raises(ValueError,match='manual_event_directory'):
        c.run_ID_evidence(packet['config'],packet['path'],packet['sha'],root=tmp_path/'operation',
                          follow=False,parallel=1,budget_seconds=5,client_factory=Client)
    assert not (tmp_path/'operation'/'manifest-current.json').exists()
