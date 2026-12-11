"""Exact native HIP lookup IDs, nullable counterparts and durable ESA proof."""
from copy import deepcopy
import io
import json
from pathlib import Path
import re

import pytest

from tools.gaia_manager import aip, catalogue_evidence as c, source_packet as s
from test_gaia_manager_ID_evidence import packet as parent_packet
from test_gaia_manager_catalogue_evidence import esa_cached_response


@pytest.fixture
def hip(parent_packet,tmp_path):
    policy=tmp_path/'policy.json';aip.atomic(policy,{'state':'frozen policy'})
    needs=[]
    for table,column in c.HIP_ID_EVIDENCE_SCOPES:
        for sid,priority,status in [('23452',True,'RESOLVED'),('92836',False,'UNAVAILABLE')]:
            needs.append({'table':table,'column':column,'source_object_id':sid,
                'query':'SELECT * FROM '+table+' WHERE '+column+' IN ('+sid+')',
                'target_ids':['tgt_'+sid],'display_names':['Native target'],'in_reddsample':priority,
                'anchor_status':status})
    value={'state':'FINITE_EXACT_ID_RECOVERY_EVIDENCE_ONLY','needs':needs,
           'parent_request':c._pin(parent_packet['path']),
           'baseline_pin':parent_packet['value']['baseline_pin'],'policy_pin':c._pin(policy),
           'metadata_refs':['https://gaia.aip.de/metadata/'+table.replace('.','/',1)+'/' for table,column in c.HIP_ID_EVIDENCE_SCOPES]}
    path=tmp_path/'hip.json';aip.atomic(path,value)
    config=dict(parent_packet['config'],esa_catalogue_cache_root=str(tmp_path/'esa-public-cache'))
    return {'path':path,'sha':aip.sha(path.read_bytes()),'value':value,'parent':parent_packet,'config':config}


def hip_raw(ids, *, datatype='int',source_type='long',null_source=False):
    arraysize=' arraysize="*"' if datatype in {'char','unicodeChar'} else ''
    fields=(f'<FIELD name="source_id" datatype="{source_type}"/>'
            f'<FIELD name="original_ext_source_id" datatype="{datatype}"{arraysize}/>'
            '<FIELD name="score" datatype="double"/><FIELD name="xm_flag" datatype="short"/>')
    rows=''.join('<TR><TD>'+('' if null_source else '9007199254740993')+'</TD><TD>'+sid+'</TD><TD>inf</TD><TD>0</TD></TR>' for sid in ids)
    return ('<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><INFO name="QUERY_STATUS" value="OK"/><TABLE>'
            +fields+'<DATA><TABLEDATA>'+rows+'</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>').encode()


def hip_binary2_masked():
    import numpy as np
    from astropy.table import Table, MaskedColumn
    from astropy.io.votable import from_table
    table=Table({'source_id':MaskedColumn(np.array([9007199254740993,9007199254740995],dtype=np.int64),mask=[False,True]),
                 'original_ext_source_id':np.array([23452,23452],dtype=np.int32),
                 'score':MaskedColumn([float('inf'),1.0],mask=[False,True]),'xm_flag':np.array([0,1],dtype=np.int16)})
    out=io.BytesIO();from_table(table).to_xml(out,tabledata_format='binary2')
    return re.sub(rb'(<TABLE(?:\s|>))',b'<INFO name="QUERY_STATUS" value="OK"/>\\1',out.getvalue(),count=1)


def native(root,job,raw):
    receipt=esa_cached_response(root,job,raw)
    return {'provider':c.ESA_PROVIDER,'source_service':c.ESA_SYNC,'query':job['query'],
            'query_sha256':job['query_sha256'],'retrieval_receipt':receipt,'source_snapshot':receipt['path']}


def test_HIP_plan_exact_native_domain_priorities_and_literal_statuses(hip):
    planned=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])
    assert len(planned['records'])==4 and len(planned['jobs'])==4
    assert all(job['provider']==c.ESA_PROVIDER and job['namespace']=='Hipparcos_2' for job in planned['jobs'])
    assert [record['anchor_status'] for record in planned['records']]==['RESOLVED','UNAVAILABLE']*2
    assert all('does not establish Hip2 membership' in record['identifier_qualification'] for record in planned['records'])
    assert len(c.plan_HIP_ID_evidence(hip['path'],hip['sha'],redd_only=True)['jobs'])==2
    assert planned['parent_request']['sha256']==hip['parent']['sha']
    assert not any(job['table'].startswith('gaiadr4') for job in planned['jobs'])


def test_HIP_reservation_and_duplicate_occurrence_keep_requests_unique(hip):
    value=deepcopy(hip['value']);value['needs'].append(deepcopy(value['needs'][0]));aip.atomic(hip['path'],value)
    planned=c.plan_HIP_ID_evidence(hip['path'],aip.sha(hip['path'].read_bytes()),
        blocked={'gaiadr3.hipparcos2_best_neighbour|original_ext_source_id':['23452']},
        cache_index={'gaiadr3.hipparcos2_neighbourhood|original_ext_source_id':['92836']})
    assert len(planned['records'])==5 and len(planned['jobs'])==2
    assert planned['records'][0]['reservation']=='main_owned_not_requested'
    assert planned['records'][-1]['reservation']=='main_owned_not_requested'
    assert planned['records'][3]['reservation']=='cache_reserved_requires_verified_proof'


@pytest.mark.parametrize('change',[{'column':'source_id'},{'table':'gaiadr3.gaia_source'},
    {'source_object_id':'23452.0'},{'query':'SELECT * FROM gaiadr3.hipparcos2_best_neighbour WHERE original_ext_source_id IN (92836)'},
    {'anchor_status':'CANDIDATE'}])
def test_HIP_packet_rejects_scope_query_or_literal_changes(hip,change):
    value=deepcopy(hip['value']);value['needs'][0].update(change);aip.atomic(hip['path'],value)
    with pytest.raises(ValueError):c.plan_HIP_ID_evidence(hip['path'],aip.sha(hip['path'].read_bytes()))


@pytest.mark.parametrize('datatype',['int','long','char'])
def test_HIP_external_native_types_and_all_rows_flags_survive(hip,tmp_path,datatype):
    job=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])['jobs'][0]
    rows,schema=c.validate_result(job,native(tmp_path/'native',job,hip_raw(['23452','23452'],datatype=datatype)))
    assert len(rows)==2 and all(str(row['original_ext_source_id'])=='23452' for row in rows)
    assert all(row['xm_flag']==0 for row in rows)
    columns={item['name']:item for item in schema['parsed_native_types_and_masks']}
    assert columns['source_id']['decoded_dtype']=='int64'
    assert columns['original_ext_source_id']['decoded_dtype']==('int32' if datatype=='int' else 'int64' if datatype=='long' else 'object')
    assert columns['score']['unmasked_nonfinite_cells']==[{'index':[0],'value':'inf'},{'index':[1],'value':'inf'}]
    assert schema['native_xml']['fields'][1]['datatype']==datatype


@pytest.mark.parametrize('raw',[hip_raw(['23452'],datatype='double'),hip_raw(['23452'],source_type='double'),
    hip_raw(['23452.0'],datatype='char'),hip_raw(['99999'])])
def test_HIP_float_inexact_and_outside_ids_never_receive_credit(hip,tmp_path,raw):
    job=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])['jobs'][0]
    with pytest.raises(ValueError):c.validate_result(job,native(tmp_path/'native',job,raw))


def test_HIP_native_NULL_Gaia_counterpart_remains_with_masks_and_nonfinite_sidecar(hip,tmp_path):
    job=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])['jobs'][0]
    rows,schema=c.validate_result(job,native(tmp_path/'native',job,hip_binary2_masked()))
    assert rows[1]['source_id'] is None and rows[0]['source_id']=='9007199254740993'
    assert schema['native_NULL_Gaia_counterpart_rows_zero_based']==[1]
    types={item['name']:item for item in schema['parsed_native_types_and_masks']}
    assert types['source_id']['decoded_dtype']=='int64' and types['source_id']['decoded_mask']==[False,True]
    assert types['original_ext_source_id']['decoded_dtype']=='int32' and types['original_ext_source_id']['decoded_mask']==[False,False]
    assert types['score']['unmasked_nonfinite_cells']==[{'index':[0],'value':'inf'}]
    assert types['score']['decoded_mask']==[False,True]


def test_HIP_policy_parent_and_global_manual_event_CAS_are_live_gates(hip):
    planned=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])
    Path(hip['value']['policy_pin']['path']).write_text('{}')
    with pytest.raises(ValueError,match='checksum'):c._current(planned)


def test_HIP_runner_marks_complete_empty_and_92836_review_without_identity_change(hip,tmp_path):
    planned=c.plan_HIP_ID_evidence(hip['path'],hip['sha']);by_sql={job['query']:job for job in planned['jobs']};calls=[]
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,sql,*a,**k):
            job=by_sql[sql];calls.append(job['priority'])
            return [],native(tmp_path/job['key'],job,hip_raw(job['ids'] if '92836' in job['ids'] else []))
        def close(self):pass
    root=tmp_path/'operation'
    manifest=c.run_HIP_ID_evidence(hip['config'],hip['path'],hip['sha'],root=root,follow=False,
                                  parallel=1,budget_seconds=10,client_factory=Client)
    assert calls==[0,0,1,1]
    assert [record['status'] for record in manifest['records']]==['confirmed_empty','data']*2
    for record in manifest['records']:
        if record['source_id']=='92836':
            assert record['anchor_status']=='UNAVAILABLE' and record['review_flags'][0]['kind']=='HIP92836_nonempty_native_reply_requires_W02_review'
    assert manifest['scope_evidence']['deferred_returned_ID_handling'].startswith('Root must freeze')
    assert not manifest['scientific_adoption']
    c.run_HIP_ID_evidence(hip['config'],hip['path'],hip['sha'],root=root,follow=False,budget_seconds=1,
                         client_factory=lambda *a,**k:pytest.fail('completed native proof must not requery'))


def test_HIP_public_adapter_reuses_existing_reply_and_holds_unknown_without_rePOST(hip,tmp_path):
    from empress.gaia_bulk import GaiaArchive
    job=c.plan_HIP_ID_evidence(hip['path'],hip['sha'])['jobs'][0]
    root=tmp_path/'cached';esa_cached_response(root,job,hip_raw(job['ids']))
    class Session:
        def request(self,*a,**k):pytest.fail('existing exact native reply must not be requeried')
        def close(self):pass
    client=s.ESAPublicCatalogueArchive(root,archive_factory=lambda *a,**k:GaiaArchive(*a,**k,session=Session()))
    rows,metadata=client.query(job['query']);assert len(c.validate_result(job,metadata)[0])==1;client.close()
    unknown=tmp_path/'unknown';calls=[]
    class Archive:
        def __init__(self,*a,**k):self.session=self
        def request(self,*a,**k):calls.append('POST');raise ConnectionError('unknown')
        def close(self):pass
    for attempt in range(2):
        client=s.ESAPublicCatalogueArchive(unknown,archive_factory=Archive)
        with pytest.raises(aip.AIPPending):client.query(job['query'])
        client.close()
    assert calls==['POST']

