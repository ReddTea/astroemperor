import csv
import json
from pathlib import Path

import pytest

from tools.gaia_manager import aip, catalogue_handoff as handoff


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = handoff.encoded(value)
    path.write_bytes(raw)
    return {"path":str(path),"sha256":aip.sha(raw),"bytes":len(raw)}


@pytest.fixture
def sample(tmp_path):
    base = tmp_path / 'operation'
    base.mkdir()
    ids = ['9007199254740993','9007199254740995']
    sql = 'SELECT * FROM gaiadr4.gaia_source WHERE source_id IN ('+','.join(ids)+')'
    refs = {sid:[{'target_id':'target_'+sid,'component':'A'},{'target_id':'alias_'+sid,'component':'unknown'}] for sid in ids}
    row = {'table':'gaiadr4.gaia_source','column':'source_id','namespace':'Gaia_DR4','product':'gaia_source',
        'legacy_source_pin_state':'CURRENT','query':sql,'query_sha256':aip.sha(sql.encode()),
        'requested_ids':json.dumps(ids),'target_refs':json.dumps(refs)}
    request = base/'request.csv'
    with request.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    raw=request.read_bytes();request_pin={'path':str(request),'sha256':aip.sha(raw),'bytes':len(raw)}
    save(base/'authorization.json',{'request':request_pin,'stage3_revision':'idv_fixture','view':{'path':'original-view-label','sha256':'1'*64}})
    native=save(base/'objects/native.json',{'unchanged_native_fixture':True})
    receipt=save(base/'objects/receipt.json',{'request':{'method':'POST','params':{'QUERY':sql}},'http_status':200})
    proof=save(base/'objects/proof.json',{'native_raw':native,'receipt':receipt})
    q={'table':row['table'],'column':'source_id','query':sql,'query_sha256':row['query_sha256'],'requested_ids':ids,
        'query_status':['OK'],'raw':native,'receipt':receipt,'creation_evidence':[],
        'row_mapping_zero_based':{ids[0]:[0,1],ids[1]:[]},'rows_for_relevant_ids':{ids[0]:[{'source_id':ids[0]},{'source_id':ids[0]}],ids[1]:[]}}
    index={'input':request_pin,'queries':{'q':q},'proof_occurrences':[{'proof':proof}],
        'scopes':[{'table':row['table'],'column':'source_id','related_not_requested':False,'identifiers':[
            {'identifier':sid,'verified_hits':[{'query_key':'q','proof_occurrence_index':0,
                'row_indices_zero_based':q['row_mapping_zero_based'][sid],'successful_empty':sid==ids[1]}]} for sid in ids]}]}
    index_pin=save(base/'dr4-cache/index.json',index)
    save(base/'dr4-cache/summary.json',{'index':index_pin})
    return {'base':base,'ids':ids,'refs':refs,'index':index,'index_pin':index_pin,'native':native,
        'proof':proof,'request_pin':request_pin,'row':row,'q':q}


def test_complete_rows_and_empty_preserve_all_refs_and_immutable_pointer(sample):
    report,pin=handoff.build(sample['base'])
    assert [r['status'] for r in report['records']]==['data','confirmed_empty']
    assert report['records'][0]['verified_evidence'][0]['row_indices_zero_based']==[0,1]
    assert report['request_occurrences']==2
    assert report['archive_requests_issued']==0
    assert 'Offline merge only' in report['archive_requests_issued_scope']
    assert report['records'][0]['request_occurrences'][0]['target_refs']==sample['refs'][sample['ids'][0]]
    assert json.loads((sample['base']/'handoff/current.json').read_text())['snapshot']==pin
    assert aip.sha(Path(pin['path']).read_bytes())==pin['sha256']
    second,second_pin=handoff.build(sample['base'])
    assert second_pin==pin
    assert second==report


def test_corrupt_proof_never_becomes_data_or_empty(sample):
    Path(sample['proof']['path']).write_text('changed')
    report,_=handoff.build(sample['base'],publish=False)
    assert {r['status'] for r in report['records']}=={'error'}
    assert all(r['issues'] and not r['verified_evidence'] for r in report['records'])


def test_missing_original_label_uses_only_exact_preverified_bytes(sample):
    ev=handoff.Evidence(sample['base']/'output',False)
    original=ev.read(sample['native'])
    missing=dict(sample['native'],path='/absent/remote/native.json')
    assert ev.read(missing)==original
    assert len(ev.localizations)==1
    changed=dict(missing,sha256='0'*64)
    with pytest.raises(ValueError,match='missing'):
        ev.read(changed)


def test_changed_index_cannot_replace_published_pointer(sample):
    _,pin=handoff.build(sample['base'])
    Path(sample['index_pin']['path']).write_text('changed index')
    with pytest.raises(ValueError,match='checksum'):
        handoff.build(sample['base'])
    assert json.loads((sample['base']/'handoff/current.json').read_text())['snapshot']==pin


def test_pending_main_owner_and_cache_only_extras_stay_separate(sample):
    index=sample['index'];index['scopes'][0]['identifiers'][1]['verified_hits']=[]
    index['scopes'].append({'table':'gaiadr4.all_source_astrometry','column':'source_id','related_not_requested':True,
        'identifiers':[{'identifier':sample['ids'][0],'verified_hits':[]}]})
    updated=save(Path(sample['index_pin']['path']),index)
    save(sample['base']/'dr4-cache/summary.json',{'index':updated})
    save(sample['base']/'run-blocked-main-owners.json',{'gaiadr4.gaia_source|source_id':[sample['ids'][1]]})
    report,_=handoff.build(sample['base'],publish=False)
    assert report['records'][1]['status']=='pending'
    assert report['cache_only_extras'][0]['status']=='missing_cache_only_not_queried'
    assert report['cache_only_extras'][0]['request_occurrences']==[]


def test_runner_summary_mismatch_cannot_gain_empty_credit(sample,monkeypatch):
    index=sample['index'];index['scopes'][0]['identifiers'][1]['verified_hits']=[]
    updated=save(Path(sample['index_pin']['path']),index)
    save(sample['base']/'dr4-cache/summary.json',{'index':updated})
    result={'request':{'query':sample['row']['query'],'table':'gaiadr4.gaia_source','column':'source_id',
        'namespace':'Gaia_DR4','ids':sample['ids']},'metadata':{},
        'request_input':sample['request_pin'],'rows':[], 'native_raw':sample['native'],
        'parsed_view_qualification':'derived only','row_mapping_zero_based':{sample['ids'][1]:[7]}}
    result_pin=save(sample['base']/'runner-result.json',result)
    row=sample['row'];manifest={'request_input':sample['request_pin'],'records':[{'table':row['table'],
        'column':row['column'],'namespace':row['namespace'],'source_id':sample['ids'][1],
        'need_list_data_row':1,'parent_query_sha256':row['query_sha256'],
        'target_refs':sample['refs'][sample['ids'][1]],'status':'confirmed_empty','result':result_pin}]}
    save(sample['base']/'dr4-fetch/manifest-current.json',manifest)
    monkeypatch.setattr(handoff.runner,'validate_result',lambda *args:([],{}))
    report,_=handoff.build(sample['base'],publish=False)
    assert report['records'][1]['status']=='error'
    assert not report['records'][1]['verified_evidence']


@pytest.mark.parametrize('changed',[
    {'table':'gaiadr3.gaia_source','namespace':'Gaia_DR3'},
    {'column':'dr3_source_id'},
    {'ids':['9007199254740993']},
    {'query':'SELECT * FROM gaiadr4.gaia_source WHERE source_id IN (9007199254740993)'},
])
def test_runner_same_numeric_ID_cannot_cross_release_predicate_or_request(sample,monkeypatch,changed):
    index=sample['index'];index['scopes'][0]['identifiers'][1]['verified_hits']=[]
    updated=save(Path(sample['index_pin']['path']),index)
    save(sample['base']/'dr4-cache/summary.json',{'index':updated})
    sid=sample['ids'][1]
    request={'query':sample['row']['query'],'table':'gaiadr4.gaia_source','column':'source_id',
        'namespace':'Gaia_DR4','ids':sample['ids']}
    request.update(changed)
    result={'request':request,'metadata':{},'request_input':sample['request_pin'],
        'rows':[{'source_id':sid}],'native_raw':sample['native'],'parsed_view_qualification':'derived only',
        'row_mapping_zero_based':{sid:[0]}}
    result_pin=save(sample['base']/'wrong-scope-result.json',result)
    row=sample['row'];save(sample['base']/'dr4-fetch/manifest-current.json',{
        'request_input':sample['request_pin'],'records':[{'table':row['table'],'column':row['column'],
        'namespace':row['namespace'],'source_id':sid,'need_list_data_row':1,
        'parent_query_sha256':row['query_sha256'],'target_refs':sample['refs'][sid],
        'status':'data','result':result_pin}]})
    monkeypatch.setattr(handoff.runner,'validate_result',lambda *args:([{'source_id':sid}],{}))
    report,_=handoff.build(sample['base'],publish=False)
    record=report['records'][1]
    assert record['status']=='error'
    assert not record['verified_evidence']
    assert any('scope_differs' in x['reason'] or 'not_in_actual' in x['reason'] for x in record['issues'])


@pytest.mark.parametrize('column',['source_id','dr3_source_id'])
def test_cached_hit_cannot_bind_different_table_or_predicate(sample,column):
    index=sample['index']
    q=index['queries']['q']
    q['table']='gaiadr4.dr3_neighbourhood';q['column']=column
    q['query']='SELECT * FROM gaiadr4.dr3_neighbourhood WHERE '+column+' IN ('+','.join(sample['ids'])+')'
    q['query_sha256']=aip.sha(q['query'].encode())
    updated=save(Path(sample['index_pin']['path']),index)
    save(sample['base']/'dr4-cache/summary.json',{'index':updated})
    report,_=handoff.build(sample['base'],publish=False)
    assert all(r['status']=='error' and not r['verified_evidence'] for r in report['records'])
    assert all(any('scope_differs' in x['reason'] for x in r['issues']) for r in report['records'])
