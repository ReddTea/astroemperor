"""Finite source packet scope, immutable replay and no-resubmission guards."""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from tools.gaia_manager import aip, catalogue_evidence as c, source_packet as s
from test_gaia_manager_catalogue_evidence import envelope, http, vot, esa_cached_response, ap_envelope


@pytest.fixture
def packet(tmp_path):
    evidence=tmp_path/'evidence.json';evidence.write_text('{}')
    view=tmp_path/'view.json';aip.atomic(view,{'revision':'idv_packet','files':{'ID-verification/evidence.json':aip.sha(evidence.read_bytes())}})
    def pin(path):return c._pin(path)
    auxiliary={}
    for name in ['canonical','source_index','outcome_packet','transition']:
        path=tmp_path/(name+'.json');path.write_text('{}');auxiliary[name]=pin(path)
    ids=['9007199254740993','9007199254740995']
    records=[]
    for table,(namespace,provider) in s.SCOPES.items():
        for sid in ids[:1] if table.startswith('gaiadr4') else ids:
            records.append({'namespace':namespace,'native_table':table,'source_object_id':sid,
                            'target_id':'tgt_'+sid,'status':'CACHE_MISS_PENDING',
                            'action':'W01_CACHE_FIRST_EXISTING_OWNER_STAGED_RETRIEVAL_ONLY'})
    records.append(deepcopy(records[0]))
    records.append({'namespace':'SIMBAD','native_table':s.SIMBAD[1],'source_object_id':'Native exact main ID',
                    'target_id':'tgt_simbad','action':'W01_EXACT_OID_CACHE_FIRST_STAGED_RETRIEVAL_ONLY'})
    owner={'view':pin(view),'evidence':pin(evidence)}
    value={'state':'W01_COORDINATED_CACHE_FIRST_STAGED_RETRIEVAL_REQUEST','owner_revision':'idv_packet',
           **auxiliary,'owner':owner,'source_pins':{v['path']:v['sha256'] for v in list(auxiliary.values())+list(owner.values())},
           'records':records}
    path=tmp_path/'packet.json';aip.atomic(path,value)
    return {'path':path,'sha':aip.sha(path.read_bytes()),'ids':ids,'value':value,
            'config':{'archive_root':str(tmp_path/'bank'),'esa_catalogue_cache_root':str(tmp_path/'esa-cache')},'view':view}


def source_raw(ids, *, bare=False, release=None):
    doc=ET.fromstring(vot(ids,release=release))
    fields=doc.findall('.//{*}FIELD')
    for field in fields:field.attrib.pop('ucd',None)
    if bare:
        table=doc.find('.//{*}TABLE')
        for field in fields[1:]:table.remove(field)
        for row in doc.findall('.//{*}TR'):
            for cell in list(row)[1:]:row.remove(cell)
    return ET.tostring(doc,encoding='utf-8',xml_declaration=True)


def metadata(root,job,ids, *, bare=False, release=None):
    if job['provider']==c.ESA_PROVIDER:
        if job['table'].endswith('astrophysical_parameters'):
            raw=Path(ap_envelope(root/'native',job,ids)['retrieval_receipt']['path']).read_bytes()
        else:raw=source_raw(ids,release=release)
        receipt=esa_cached_response(root/'cache',job,raw)
        return {'provider':c.ESA_PROVIDER,'source_service':c.ESA_SYNC,'query':job['query'],
                'query_sha256':job['query_sha256'],'source_snapshot':receipt['path'],'retrieval_receipt':receipt}
    result=envelope(root/'aip',job,ids)
    previous=result['retrieval_receipt']
    receipt=http(root/'aip','result',source_raw(ids,bare=bare,release=release),'GET',previous['request']['url'])
    receipt['async_job']=previous['async_job'];result['retrieval_receipt']=receipt
    result['provider']=c.AIP_PROVIDER;result['source_snapshot']=receipt['path']
    return result


def test_packet_pins_scopes_provider_selection_and_all_occurrences(packet):
    planned=s.plan(packet['path'],packet['sha'])
    assert len(planned['jobs'])==5
    assert all(len(job['ids'])<=25 for job in planned['jobs'])
    assert planned['jobs'][0]['table']=='gaiadr2.gaia_source'
    assert planned['jobs'][0]['provider']==c.ESA_PROVIDER
    assert len(planned['jobs'][0]['packet_occurrences'][packet['ids'][0]])==2
    assert planned['records'][-1]['reservation']=='pending_unsupported_native_provider'
    assert all(job['provider']==(c.AIP_PROVIDER if job['table'].startswith('gaiadr4') else c.ESA_PROVIDER) for job in planned['jobs'])
    with pytest.raises(ValueError,match='checksum'):s.plan(packet['path'],'0'*64)
    packet['view'].write_text('{}')
    with pytest.raises(ValueError,match='checksum'):s.check_current(planned)


def test_reservations_withhold_exact_release_scope_and_do_not_credit_success(packet):
    sid=packet['ids'][0]
    planned=s.plan(packet['path'],packet['sha'],cache_index={'gaiadr2.gaia_source|source_id':[sid]},
                   blocked={'gaiadr3.gaia_source|source_id':[sid]})
    assert planned['jobs'][0]['ids']==[packet['ids'][1]]
    assert next(job for job in planned['jobs'] if job['table']=='gaiadr3.astrophysical_parameters')['ids']==packet['ids']
    assert planned['records'][0]['reservation']=='cache_reserved_requires_verified_proof'
    assert planned['records'][2]['reservation']=='pending_existing_owner'
    with pytest.raises(ValueError,match='reservation_scope'):
        s.plan(packet['path'],packet['sha'],blocked={'gaiadr4.gaia_source|source_id':[sid]})


@pytest.mark.parametrize('change',[{'namespace':'Gaia_DR4'}, {'native_table':'gaiadr3.not_authorized'},
    {'source_object_id':'9007199254740993.0'}, {'action':'NAME_MATCH'}])
def test_packet_rejects_changed_release_table_ID_or_action(packet,change):
    value=deepcopy(packet['value']);value['records'][0].update(change)
    aip.atomic(packet['path'],value)
    with pytest.raises(ValueError):s.plan(packet['path'],aip.sha(packet['path'].read_bytes()))


def test_all_profiles_replay_native_proof_masks_and_empty(packet,tmp_path):
    for job in s.plan(packet['path'],packet['sha'])['jobs']:
        native=metadata(tmp_path/job['table'],job,[job['ids'][0]],bare=job['table'].startswith('gaiadr4'))
        rows,schema=s.validate_result(job,native)
        assert rows[0]['source_id']==job['ids'][0]
        assert schema['parsed_native_types_and_masks'][0]['decoded_dtype']=='int64'
        assert schema['native_xml']['query_status']==['OK']
        assert s.validate_result(job,metadata(tmp_path/(job['table']+'-empty'),job,[],bare=job['table'].startswith('gaiadr4')))[0]==[]
        preserved=c._retained(packet['config'],native)
        assert s.validate_result(job,preserved)[0]==rows


def test_gaia_core_required_but_rotation_and_rvs_need_only_native_ID(packet,tmp_path):
    jobs=s.plan(packet['path'],packet['sha'])['jobs']
    for job in jobs:
        if job['table'].endswith('astrophysical_parameters'):continue
        native=metadata(tmp_path/job['table'],job,job['ids'],bare=True)
        if job['table'].endswith('gaia_source'):
            # ESA fixture helper keeps its astrometric fields; explicitly remove them.
            receipt=esa_cached_response(tmp_path/(job['table']+'-bare'),job,source_raw(job['ids'],bare=True))
            native['retrieval_receipt']=receipt
            with pytest.raises(ValueError,match='core_schema'):s.validate_result(job,native)
        else:assert len(s.validate_result(job,native)[0])==len(job['ids'])


def test_protocol_and_native_guards_fail_closed(packet,tmp_path):
    jobs=s.plan(packet['path'],packet['sha'])['jobs']
    dr2=jobs[0]
    with pytest.raises(ValueError,match='release_contradicts'):
        s.validate_result(dr2,metadata(tmp_path/'wrong-release',dr2,dr2['ids'],release='Gaia DR3'))
    aipjob=jobs[-1];native=metadata(tmp_path/'aip',aipjob,aipjob['ids'],bare=True)
    native['retrieval_receipt']['async_job']['polls']=[]
    with pytest.raises(ValueError,match='completed_phase'):s.validate_result(aipjob,native)
    for changed in ({'namespace':'Gaia_DR2'},{'ids':['99']},{'provider':c.ESA_PROVIDER}):
        with pytest.raises(ValueError):s.validate_result(dict(aipjob,**changed),native)
    with pytest.raises(ValueError,match='outside_exact_scope'):
        s.validate_result(dr2,metadata(tmp_path/'outside',dr2,['99']))


def test_packet_runner_immutable_data_empty_resume_and_no_active_writes(packet,tmp_path):
    planned=s.plan(packet['path'],packet['sha']);by_sql={job['query']:job for job in planned['jobs']}
    calls=[]
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,sql,*a,**k):
            calls.append(sql);job=by_sql[sql]
            return [],metadata(tmp_path/job['key'],job,[job['ids'][0]],bare=job['table'].startswith('gaiadr4'))
        def close(self):pass
    root=tmp_path/'operation';factories={provider:Client for provider in (c.AIP_PROVIDER,c.ESA_PROVIDER)}
    first=s.run(packet['config'],packet['path'],packet['sha'],root=root,budget_seconds=10,client_factories=factories)
    assert len(calls)==5
    assert {record['status'] for record in first['records']}=={'data','confirmed_empty','pending_unsupported_native_provider'}
    assert len({record['result']['sha256'] for record in first['records'] if 'result' in record})==5
    s.run(packet['config'],packet['path'],packet['sha'],root=root,budget_seconds=10,
          client_factories={provider:lambda *a,**k:pytest.fail('complete proof must not create client') for provider in factories})
    assert len(calls)==5 and first['scientific_adoption'] is False


def test_unknown_AIP_POST_is_pending_and_never_automatically_resubmitted(packet,tmp_path):
    reserved={table+'|source_id':packet['ids'] for table in s.SCOPES if table!='gaiadr4.ap_rvs'}
    planned=s.plan(packet['path'],packet['sha'],cache_index=reserved);job=planned['jobs'][0]
    class Client:
        def __init__(self,root,*a,**k):self.root=Path(root)
        def query(self,*a,**k):
            aip.atomic(self.root/'jobs'/(job['key']+'.json'),{'submission_status':'outcome_unknown'})
            raise aip.AIPUnavailable('proxy502')
        def close(self):pass
    root=tmp_path/'operation'
    result=s.run(packet['config'],packet['path'],packet['sha'],root=root,cache_index=reserved,
                 client_factories={c.AIP_PROVIDER:Client},budget_seconds=5)
    assert next(record for record in result['records'] if record['table']=='gaiadr4.ap_rvs')['status']=='pending'
    s.run(packet['config'],packet['path'],packet['sha'],root=root,cache_index=reserved,budget_seconds=1,
          client_factories={c.AIP_PROVIDER:lambda *a,**k:pytest.fail('unknown POST must not be retried')})


def test_current_pin_change_during_response_holds_publication(packet,tmp_path):
    planned=s.plan(packet['path'],packet['sha']);job=planned['jobs'][0]
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,*a,**k):
            result=metadata(tmp_path/'native',job,job['ids'])
            packet['view'].write_text('{}')
            return [],result
        def close(self):pass
    with pytest.raises(ValueError,match='checksum'):
        s.run(packet['config'],packet['path'],packet['sha'],root=tmp_path/'operation',budget_seconds=5,
              client_factories={c.ESA_PROVIDER:Client})
    assert not (tmp_path/'operation'/'manifest-current.json').exists()
