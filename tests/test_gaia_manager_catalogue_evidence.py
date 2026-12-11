"""Exact scope, durable resume, and independently replayable HTTP proof."""
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import pytest

from tools.gaia_manager import aip, catalogue_evidence as c

CORE = ['ref_epoch','ra','dec','ra_error','dec_error','parallax','parallax_error','pmra','pmdec','pmra_error','pmdec_error','phot_g_mean_mag']


def vot(ids, *, column='source_id', status='OK', datatype='long', counterpart=False, release=None):
    columns = [(column,datatype)] + ( [('source_id','long')] if counterpart and column!='source_id' else [] )
    if counterpart and column!='dr3_source_id':columns.append(('dr3_source_id','long'))
    if not counterpart:columns.extend((name,'double') for name in CORE)
    fields=''.join(f'<FIELD name="{name}" datatype="{kind}"'+(' ucd="meta.id;meta.main;meta.ref"' if name=='source_id' else '')+'><DESCRIPTION>Native field</DESCRIPTION></FIELD>' for name,kind in columns)
    rows=''.join('<TR>'+''.join(f'<TD>{sid if name==column else 99 if kind=="long" else 0.0}</TD>' for name,kind in columns)+'</TR>' for sid in ids)
    param=f'<PARAM name="release" datatype="char" arraysize="*" value="{release}"/>' if release else ''
    return (f'<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE>{param}<INFO name="QUERY_STATUS" value="{status}"/><TABLE>{fields}<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>').encode()


def http(root, name, raw, method, url, *, params=None, status=200, location=None):
    root.mkdir(parents=True,exist_ok=True)
    p=root/(name+'.response');p.write_bytes(raw)
    value={'schema':'gaia-aip-http-receipt-v1','provider':'gaia_aip','status':'downloaded','http_status':status,
           'request':{'method':method,'url':url,'params':params or {}},'path':str(p),'sha256':aip.sha(raw),'bytes':len(raw)}
    if location:value['location']=location
    receipt=root/(name+'.receipt.json');aip.atomic(receipt,value)
    return dict(value,receipt=str(receipt),receipt_sha256=aip.sha(receipt.read_bytes()))


def envelope(root, job, ids, **options):
    url=aip.TAP+'/async/owned-job-1'
    creation=http(root,'creation',b'created','POST',aip.TAP+'/async',params=c._params(job['query']),status=303,location=url)
    phase=http(root,'phase',b'COMPLETED','GET',url+'/phase')
    listing=http(root,'listing',f'<results xmlns:xlink="http://www.w3.org/1999/xlink"><result id="result" xlink:href="{url}/results/result"/></results>'.encode(),'GET',url+'/results')
    result=http(root,'result',vot(ids,column=job['column'],**options),'GET',url+'/results/result')
    result['async_job']={'url':url,'creation':creation,'polls':[phase],'result_listing':listing}
    return {'query':job['query'],'query_sha256':job['query_sha256'],'retrieval_receipt':result,'source_snapshot':result['path']}


@pytest.fixture
def need(tmp_path):
    evidence=tmp_path/'ID-verification/evidence.json';evidence.parent.mkdir();evidence.write_text('{}')
    view=evidence.with_name('view.json');aip.atomic(view,{'revision':'idv_fixture','files':{'ID-verification/evidence.json':aip.sha(evidence.read_bytes())}})
    ids=['9007199254740993','9007199254740995']
    sql='SELECT * FROM gaiadr3.gaia_source WHERE source_id IN ('+','.join(ids)+')'
    row={'table':'gaiadr3.gaia_source','column':'source_id','namespace':'Gaia_DR3','product':'gaia_source',
         'requested_ids':json.dumps(ids),'query':sql,'query_sha256':aip.sha(sql.encode()),
         'target_refs':json.dumps({sid:[{'target_id':'tgt_'+sid,'status':'REVIEW'},{'target_id':'alias_'+sid,'status':'REVIEW'}] for sid in ids}),
         'legacy_source_pin_state':'CURRENT','stage3_revision':'idv_fixture','current_pointer_sha256':aip.sha(view.read_bytes()),
         'evidence_path':str(evidence),'evidence_sha256':aip.sha(evidence.read_bytes())}
    path=tmp_path/'request.csv'
    def save(changes=None):
        value=dict(row,**(changes or {}))
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(value));writer.writeheader();writer.writerow(value)
        return path,aip.sha(path.read_bytes())
    p,sha=save()
    return {'path':p,'sha':sha,'row':row,'save':save,'view':view,'evidence':evidence,'ids':ids,
            'config':{'archive_root':str(tmp_path/'bank'),'aip_token_file':str(tmp_path/'private-token')}}


def test_exact_SHA_CURRENT_and_live_identity_gate(need):
    p,sha=need['path'],need['sha']
    with pytest.raises(ValueError,match='checksum'):c.plan(p,'0'*64)
    p,sha=need['save']({'legacy_source_pin_state':'MISSING_RELOCATION_PENDING'})
    with pytest.raises(ValueError,match='CURRENT'):c.plan(p,sha)
    p,sha=need['save']();need['view'].write_text('{}')
    with pytest.raises(ValueError,match='checksum'):c.plan(p,sha)


def test_subset_derivation_preserves_parent_scope_all_refs(need):
    p=c.plan(need['path'],need['sha'],blocked={'gaiadr3.gaia_source|source_id':[need['ids'][0]]})
    assert p['jobs'][0]['ids']==[need['ids'][1]]
    assert p['jobs'][0]['query'].endswith('('+need['ids'][1]+')')
    assert p['jobs'][0]['parents'][0]['query_sha256']==need['row']['query_sha256']
    assert len(p['records'])==2 and all(len(r['target_refs'])==2 for r in p['records'])
    assert p['records'][0]['reservation']=='main_owned_not_requested'


@pytest.mark.parametrize('changed',[{'table':'gaiadr4.all_source_astrometry'},{'namespace':'Gaia_DR4'},
    {'requested_ids':'[9007199254740993]'}, {'query_sha256':'0'*64}])
def test_unauthorized_scope_or_inexact_ID_rejected(need,changed):
    p,sha=need['save'](changed)
    with pytest.raises((ValueError,TypeError)):c.plan(p,sha)


def test_complete_empty_is_distinct_from_error_overflow_and_missing_OK(need,tmp_path):
    job=c.plan(need['path'],need['sha'])['jobs'][0]
    metadata=envelope(tmp_path/'ok',job,[])
    rows,schema=c.validate_result(job,metadata)
    assert rows==[] and schema['native_xml']['query_status']==['OK']
    for status in ['ERROR','OVERFLOW','']:
        with pytest.raises(ValueError):c.validate_result(job,envelope(tmp_path/status.replace('','x'),job,[],status=status))
    metadata['retrieval_receipt']['async_job']['polls']=[]
    with pytest.raises(ValueError,match='completed_phase'):c.validate_result(job,metadata)


def test_real_catalogue_UCD_and_ALL_row_occurrences_survive(need,tmp_path):
    job=c.plan(need['path'],need['sha'])['jobs'][0]
    ids=[need['ids'][0],need['ids'][0],need['ids'][1]]
    metadata=envelope(tmp_path/'http',job,ids)
    rows,schema=c.validate_result(job,metadata)
    assert [r['source_id'] for r in rows]==ids
    assert schema['catalogue_parser_annotations'][0]['field']=='source_id'
    assert schema['native_xml']['fields'][0]['description']=='Native field'
    preserved=c._retained(need['config'],metadata)
    for path in (tmp_path/'http').iterdir():path.unlink()
    assert len(c.validate_result(job,preserved)[0])==3


def test_source_type_subset_release_and_schema_fail_closed(need,tmp_path):
    job=c.plan(need['path'],need['sha'])['jobs'][0]
    for key,ids,options in [('outside',['99'],{}),('float',need['ids'],{'datatype':'double'}),
                            ('release',need['ids'],{'release':'Gaia DR4'})]:
        with pytest.raises(ValueError):c.validate_result(job,envelope(tmp_path/key,job,ids,**options))
    metadata=envelope(tmp_path/'listing',job,need['ids'])
    metadata['retrieval_receipt']['request']['url']+='-different'
    with pytest.raises(ValueError,match='listing'):c.validate_result(job,metadata)


def test_recovered_creation_cannot_add_MAXREC(need,tmp_path,monkeypatch):
    job=c.plan(need['path'],need['sha'])['jobs'][0]
    metadata=envelope(tmp_path/'maxrec',job,[])
    metadata['retrieval_receipt']['async_job']['creation']={'schema':'gaia-aip-owned-job-adoption-v2','params':dict(c._params(job['query']),MAXREC='0')}
    monkeypatch.setattr(aip,'validate_creation_evidence',lambda *a,**k:True)
    with pytest.raises(ValueError,match='different_parameters'):c.validate_result(job,metadata)


def test_run_success_mapping_portability_and_no_duplicate_client_restart(need,tmp_path):
    calls=[]
    class Client:
        def __init__(self,*a,**k):calls.append('client')
        def query(self,sql,*a,**k):
            job=c.plan(need['path'],need['sha'])['jobs'][0]
            return [],envelope(tmp_path/'responses',job,[need['ids'][0]]*2)
        def close(self):pass
    root=tmp_path/'operation'
    first=c.run(need['config'],need['path'],need['sha'],root=root,client_factory=Client,follow=False,budget_seconds=5)
    assert [r['status'] for r in first['records']]==['data','confirmed_empty']
    saved=json.loads(Path(first['records'][0]['result']['path']).read_text())
    assert saved['row_mapping_zero_based']=={need['ids'][0]:[0,1],need['ids'][1]:[]}
    assert saved['scientific_adoption'] is False and 'Derived JSON' in saved['parsed_view_qualification']
    assert Path(saved['current_views'][0]['path']).is_relative_to(Path(need['config']['archive_root'])/'_manager/objects')
    for p in (tmp_path/'responses').iterdir():p.unlink()
    c.run(need['config'],need['path'],need['sha'],root=root,client_factory=Client,follow=False,budget_seconds=5)
    assert calls==['client']
    assert 'private-token' not in (root/'manifest-current.json').read_text()


@pytest.mark.parametrize('kind',['pending','preflight','unknown_state'])
def test_pending_and_uncertain_native_state_remain_resumable(need,tmp_path,kind):
    class Client:
        def __init__(self,root,*a,**k):self.root=Path(root)
        def query(self,sql,*a,**k):
            if kind=='preflight':raise aip.AIPNotSubmitted('request_deadline_no_network')
            if kind=='pending':raise aip.AIPPending('uws_job_pending_saved_for_resume',job_url=aip.TAP+'/async/existing')
            key=c.plan(need['path'],need['sha'])['jobs'][0]['key']
            aip.atomic(self.root/'jobs'/(key+'.json'),{'submission_status':'submitting','identity':{'QUERY':sql}})
            raise aip.AIPUnavailable('job_creation_has_no_official_location')
        def close(self):pass
    root=tmp_path/'operation'
    result=c.run(need['config'],need['path'],need['sha'],root=root,client_factory=Client,follow=False,budget_seconds=5)
    assert {r['status'] for r in result['records']}=={'pending'}
    assert 0 < result['records'][0]['next_poll_unix']-time.time() <= 30
    c.run(need['config'],need['path'],need['sha'],root=root,client_factory=lambda *a,**k:pytest.fail('must not reset pending'),follow=False,budget_seconds=1)


def test_single_operation_lock_blocks_second_runner(tmp_path):
    with c._locked(tmp_path):
        with pytest.raises(BlockingIOError):
            with c._locked(tmp_path):pass


def test_changed_current_scope_during_response_cannot_publish_current_success(need,tmp_path):
    class Client:
        def __init__(self,*a,**k):pass
        def query(self,*a,**k):
            job=c.plan(need['path'],need['sha'])['jobs'][0]
            metadata=envelope(tmp_path/'http',job,need['ids'])
            need['view'].write_text('{}')
            return [],metadata
        def close(self):pass
    root=tmp_path/'operation'
    with pytest.raises(ValueError,match='checksum'):
        c.run(need['config'],need['path'],need['sha'],root=root,client_factory=Client,follow=False,budget_seconds=5)
    assert not (root/'manifest-current.json').exists()


def test_neighbourhood_needs_both_release_specific_ID_fields(need,tmp_path):
    row=need['row'];ids=need['ids'];sql='SELECT * FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN ('+','.join(ids)+')'
    path,sha=need['save']({'table':'gaiadr4.dr3_neighbourhood','column':'dr3_source_id','product':'dr3_neighbourhood',
                         'query':sql,'query_sha256':aip.sha(sql.encode())})
    job=c.plan(path,sha)['jobs'][0]
    with pytest.raises(ValueError,match='schema_incomplete'):
        c.validate_result(job,envelope(tmp_path/'missing',job,ids))
    rows,_=c.validate_result(job,envelope(tmp_path/'both',job,[ids[0],ids[0]],counterpart=True))
    assert len(rows)==2 and all(r['dr3_source_id']==ids[0] and r['source_id']=='99' for r in rows)


def ap_input(tmp_path, ids):
    path=tmp_path/'exact-ap-ids.txt'
    path.write_text(''.join(sid+'\n' for sid in ids))
    return path,aip.sha(path.read_bytes())


def ap_envelope(root, job, ids, *, omit=None, datatype='long'):
    metadata=envelope(root,job,ids)
    columns=[('source_id',datatype),('mass_flame','float'),('radius_flame','float'),('lum_flame','float')]
    columns=[(name,kind) for name,kind in columns if name!=omit]
    fields=''.join(f'<FIELD name="{name}" datatype="{kind}"><DESCRIPTION>Native AP field</DESCRIPTION></FIELD>' for name,kind in columns)
    rows=''.join('<TR>'+''.join('<TD>'+ (sid if name=='source_id' else '') +'</TD>' for name,kind in columns)+'</TR>' for sid in ids)
    raw=(f'<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><INFO name="QUERY_STATUS" value="OK"/><TABLE>{fields}<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>').encode()
    previous=metadata['retrieval_receipt']
    result=http(root,'result',raw,'GET',previous['request']['url'])
    result['async_job']=previous['async_job']
    metadata['retrieval_receipt']=result
    metadata['source_snapshot']=result['path']
    return metadata


def test_exact_AP_order_chunking_and_SHA_without_EMPRESScurrent_view(tmp_path):
    ids=[str(9007199254740993+i*2) for i in range(647)]
    path,sha=ap_input(tmp_path,ids)
    planned=c.plan_astrophysical_parameters(path,sha)
    assert planned['current_views']==[] and len(planned['jobs'])==26
    assert [sid for job in planned['jobs'] for sid in job['ids']]==ids
    assert [len(job['ids']) for job in planned['jobs']]==[25]*25+[22]
    assert planned['jobs'][0]['query']=='SELECT * FROM gaiadr3.astrophysical_parameters WHERE source_id IN ('+','.join(ids[:25])+')'
    assert [r['input_line_number'] for r in planned['records']]==list(range(1,648))
    with pytest.raises(ValueError,match='checksum'):
        c.plan_astrophysical_parameters(path,'0'*64)


@pytest.mark.parametrize('ids',[['1','1'],['1','1.0'],['1',' 2'],['1',str(2**63)]])
def test_AP_plan_rejects_duplicate_rounded_whitespace_outofrange_IDs(tmp_path,ids):
    path,sha=ap_input(tmp_path,ids)
    with pytest.raises(ValueError):
        c.plan_astrophysical_parameters(path,sha,expected_count=2)


def test_AP_reservations_withhold_only_exact_AP_IDs_and_confer_no_credit(tmp_path):
    path,sha=ap_input(tmp_path,['9007199254740993','9007199254740995'])
    planned=c.plan_astrophysical_parameters(path,sha,expected_count=2,
        cache_index={'gaiadr3.astrophysical_parameters|source_id':['9007199254740993']})
    assert planned['jobs'][0]['ids']==['9007199254740995']
    assert planned['records'][0]['reservation']=='cache_reserved_requires_verified_proof'
    with pytest.raises(ValueError,match='reservation_scope'):
        c.plan_astrophysical_parameters(path,sha,expected_count=2,
            blocked={'gaiadr3.gaia_source|source_id':['9007199254740993']})


def test_AP_schema_retains_native_nulls_and_all_occurrences_without_astrometric_core(tmp_path):
    ids=['9007199254740993','9007199254740995']
    path,sha=ap_input(tmp_path,ids)
    job=c.plan_astrophysical_parameters(path,sha,expected_count=2)['jobs'][0]
    metadata=ap_envelope(tmp_path/'http',job,[ids[0],ids[0]])
    rows,schema=c.validate_result(job,metadata)
    assert [row['source_id'] for row in rows]==[ids[0],ids[0]]
    assert all(row['mass_flame'] is None for row in rows)
    assert schema['native_xml']['fields'][1]['description']=='Native AP field'
    for omitted in ('source_id','mass_flame','radius_flame','lum_flame'):
        with pytest.raises(ValueError,match='schema_incomplete'):
            c.validate_result(job,ap_envelope(tmp_path/omitted,job,[],omit=omitted))
    with pytest.raises(ValueError,match='int64'):
        c.validate_result(job,ap_envelope(tmp_path/'float-ID',job,[],datatype='double'))


@pytest.mark.parametrize('change',[{'namespace':'Gaia_DR4'}, {'table':'gaiadr4.astrophysical_parameters'},
    {'column':'designation'}, {'query':'SELECT * FROM gaiadr3.astrophysical_parameters WHERE source_id IN (99)'}])
def test_result_validator_rejects_unknown_scope_and_query_mismatch(tmp_path,change):
    path,sha=ap_input(tmp_path,['9007199254740993'])
    job=c.plan_astrophysical_parameters(path,sha,expected_count=1)['jobs'][0]
    metadata=ap_envelope(tmp_path/'http',job,[])
    with pytest.raises(ValueError,match='scope_not_authorized'):
        c.validate_result(dict(job,**change),metadata)


def test_AP_complete_empty_atomic_immutable_resume_and_input_change_guard(tmp_path):
    ids=['9007199254740993','9007199254740995']
    path,sha=ap_input(tmp_path,ids)
    config={'archive_root':str(tmp_path/'bank'),'aip_token_file':str(tmp_path/'private-token')}
    calls=[]
    class Client:
        def __init__(self,*a,**k):calls.append('client')
        def query(self,*a,**k):
            job=c.plan_astrophysical_parameters(path,sha,expected_count=2)['jobs'][0]
            return [],ap_envelope(tmp_path/'http',job,[ids[0]])
        def close(self):pass
    root=tmp_path/'operation'
    first=c.run_astrophysical_parameters(config,path,sha,expected_count=2,root=root,
        budget_seconds=5,follow=False,client_factory=Client)
    assert [r['status'] for r in first['records']]==['data','confirmed_empty']
    assert first['request_input_kind']=='exact_source_ID_lines' and first['current_views']==[]
    frozen=json.loads(Path(first['records'][0]['result']['path']).read_text())
    assert frozen['row_mapping_zero_based']=={ids[0]:[0],ids[1]:[]}
    for item in (tmp_path/'http').iterdir():item.unlink()
    c.run_astrophysical_parameters(config,path,sha,expected_count=2,root=root,
        budget_seconds=5,follow=False,client_factory=Client)
    assert calls==['client']
    planned=c.plan_astrophysical_parameters(path,sha,expected_count=2)
    path.write_text('99\n')
    with pytest.raises(ValueError,match='checksum'):
        c._current(planned)


def AP_binary2():
    import numpy as np
    from astropy.table import Table, MaskedColumn
    from astropy.io.votable import from_table
    t=Table({'source_id':np.array([9007199254740993,9007199254740995],dtype=np.int64),
             'mass_flame':MaskedColumn([1.1,2.2],mask=[False,True]),
             'radius_flame':[1.2,2.3], 'lum_flame':[float('nan'),2.4]})
    out=io.BytesIO();from_table(t).to_xml(out,tabledata_format='binary2')
    doc=ET.fromstring(out.getvalue());resource=doc.find('{*}RESOURCE')
    resource.insert(0,ET.Element('{http://www.ivoa.net/xml/VOTable/v1.3}INFO',name='QUERY_STATUS',value='OK'))
    return ET.tostring(doc,encoding='utf-8',xml_declaration=True)


def esa_cached_response(root,job,raw, *, status='downloaded'):
    key=c._query_key(job['query'],c.ESA_PROVIDER)
    directory=root/'raw'/key;directory.mkdir(parents=True,exist_ok=True)
    path=directory/'attempt-001.response';path.write_bytes(raw)
    value={'status':status,'http_status':200,'request':{'method':'POST','url':c.ESA_SYNC,'params':c._esa_params(job['query'])},
           'final_url':c.ESA_SYNC,'member':path.name,'path':str(path),'sha256':aip.sha(raw),'bytes':len(raw)}
    receipt=directory/'receipt.json';aip.atomic(receipt,value)
    return dict(value,receipt=str(receipt),receipt_sha256=aip.sha(receipt.read_bytes()))


def test_AP_binary2_int64_native_masks_nonfinite_and_narrow_unit_warnings():
    raw=AP_binary2()
    rows,schema=c.read_AP_native_votable(raw)
    assert [r['source_id'] for r in rows]==['9007199254740993','9007199254740995']
    assert rows[1]['mass_flame'] is None and rows[0]['lum_flame'] is None
    masks={column['name']:column for column in schema['parsed_native_types_and_masks']}
    assert masks['mass_flame']['decoded_mask']==[False,True]
    assert masks['lum_flame']['decoded_mask']==[True,False]
    assert masks['lum_flame']['unmasked_nonfinite_cells']==[]
    assert schema['native_serialization']==['BINARY2'] and schema['original_response_sha256']==aip.sha(raw)
    doc=ET.fromstring(raw)
    doc.findall('.//{*}FIELD')[1].set('unit','log(cm.s**-2)')
    doc.findall('.//{*}FIELD')[2].set('unit','angstrom')
    warned=ET.tostring(doc,encoding='utf-8',xml_declaration=True)
    assert {item['native_unit'] for item in c.read_AP_native_votable(warned)[1]['parser_warnings']}=={'log(cm.s**-2)','angstrom'}
    doc.findall('.//{*}FIELD')[3].set('unit','not?!?a_unit')
    with pytest.raises(ValueError,match='unapproved_parser_warning'):
        c.read_AP_native_votable(ET.tostring(doc,encoding='utf-8',xml_declaration=True))


@pytest.mark.parametrize('change',['external','FITS','missingOK','floatID','maskedID','duplicateFIELD'])
def test_AP_native_binary2_rejects_external_structural_and_inexact_IDs(change):
    doc=ET.fromstring(AP_binary2())
    if change=='external':doc.find('.//{*}STREAM').set('{http://www.w3.org/1999/xlink}href','https://example.invalid/payload')
    if change=='FITS':doc.find('.//{*}BINARY2').tag='{http://www.ivoa.net/xml/VOTable/v1.3}FITS'
    if change=='missingOK':doc.find('.//{*}INFO').set('value','OVERFLOW')
    if change=='floatID':doc.findall('.//{*}FIELD')[0].set('datatype','double')
    if change=='duplicateFIELD':doc.findall('.//{*}FIELD')[1].set('name','source_id')
    if change=='maskedID':
        import base64
        stream=doc.find('.//{*}STREAM');decoded=bytearray(base64.b64decode(stream.text));decoded[0]|=128
        stream.text=base64.b64encode(decoded).decode()
    with pytest.raises(ValueError):c.read_AP_native_votable(ET.tostring(doc,encoding='utf-8',xml_declaration=True))


def test_ESA_exact_public_receipt_replay_rejects_tampering(tmp_path):
    path,sha=ap_input(tmp_path,['9007199254740993','9007199254740995'])
    job=c.plan_astrophysical_parameters(path,sha,expected_count=2,provider=c.ESA_PROVIDER)['jobs'][0]
    receipt=esa_cached_response(tmp_path/'cache',job,AP_binary2())
    metadata={'provider':c.ESA_PROVIDER,'source_service':c.ESA_SYNC,'query':job['query'],
              'query_sha256':job['query_sha256'],'retrieval_receipt':receipt}
    assert len(c.validate_result(job,metadata)[0])==2
    for change in ('params','final_url','status'):
        original=json.loads(Path(receipt['receipt']).read_text())
        if change=='params':original['request']['params']['MAXREC']='1'
        if change=='final_url':original['final_url']='https://example.invalid/tap/sync'
        if change=='status':original['status']='failed'
        altered=tmp_path/(change+'.json');aip.atomic(altered,original)
        bad=deepcopy(metadata);bad['retrieval_receipt'].update(receipt=str(altered),receipt_sha256=aip.sha(altered.read_bytes()))
        with pytest.raises(ValueError,match='HTTP_response_not_proven'):c.validate_result(job,bad)


def test_ESA_reuses_existing_exact_native_cache_without_network(tmp_path):
    from empress.gaia_bulk import GaiaArchive
    path,sha=ap_input(tmp_path,['9007199254740993','9007199254740995'])
    job=c.plan_astrophysical_parameters(path,sha,expected_count=2,provider=c.ESA_PROVIDER)['jobs'][0]
    root=tmp_path/'cache';receipt=esa_cached_response(root,job,AP_binary2())
    class Session:
        def request(self,*a,**k):pytest.fail('cached native reply must never be requeried')
        def close(self):pass
    factory=lambda *a,**k:GaiaArchive(*a,**k,session=Session())
    client=c.ESAPublicAPArchive(root,archive_factory=factory)
    for attempt in range(2):
        rows,metadata=client.query(job['query'])
        assert len(c.validate_result(job,metadata)[0])==2
        assert metadata['retrieval_receipt']['receipt_sha256']==receipt['receipt_sha256']
    assert json.loads(client._journal_path().read_text())['reused_existing_response'] is True
    client.close()


@pytest.mark.parametrize('existing',['uncertain','failed','missingraw','corrupt_raw'])
def test_ESA_uncertain_failed_or_bad_cached_requests_never_resubmit(tmp_path,existing):
    from empress.gaia_bulk import GaiaArchive
    path,sha=ap_input(tmp_path,['9007199254740993','9007199254740995'])
    job=c.plan_astrophysical_parameters(path,sha,expected_count=2,provider=c.ESA_PROVIDER)['jobs'][0]
    root=tmp_path/'cache'
    if existing=='uncertain':aip.atomic(root/'submission-holds'/(job['key']+'.json'),{'submission_status':'submitting'})
    else:
        receipt=esa_cached_response(root,job,AP_binary2(),status='failed' if existing=='failed' else 'downloaded')
        if existing=='missingraw':Path(receipt['path']).unlink()
        if existing=='corrupt_raw':Path(receipt['path']).write_bytes(b'changed')
    class Session:
        def request(self,*a,**k):pytest.fail('retained/unknown request must never be requeried')
        def close(self):pass
    client=c.ESAPublicAPArchive(root,archive_factory=lambda *a,**k:GaiaArchive(*a,**k,session=Session()))
    with pytest.raises(aip.AIPUnavailable):client.query(job['query'])
    retained=c._retained({'archive_root':str(tmp_path/'bank')},client.evidence_checkpoint())
    assert retained.get('submission_hold') or retained.get('original_http_receipt')
    for key in ('submission_hold','original_http_receipt','native_raw'):
        if key in retained:assert c._read(retained[key])
    client.close()


def test_ESA_prePOST_journal_survives_uncertain_failure_and_prevents_retry(tmp_path):
    path,sha=ap_input(tmp_path,['9007199254740993'])
    job=c.plan_astrophysical_parameters(path,sha,expected_count=1,provider=c.ESA_PROVIDER)['jobs'][0]
    calls=[]
    class Archive:
        def __init__(self,*a,**k):self.session=self
        def request(self,*a,**k):
            calls.append('network')
            assert (tmp_path/'cache'/'submission-holds'/(job['key']+'.json')).is_file()
            raise ConnectionError('unknown response')
        def close(self):pass
    for attempt in range(2):
        client=c.ESAPublicAPArchive(tmp_path/'cache',archive_factory=Archive)
        with pytest.raises(aip.AIPPending):client.query(job['query'])
        assert client.evidence_checkpoint()['submission_hold']['sha256']
        client.close()
    assert calls==['network']


def test_ESA_runner_complete_empty_and_proofs_survive_original_cache_removal(tmp_path):
    from empress.gaia_bulk import GaiaArchive
    ids=['9007199254740993','9007199254740995','9007199254740997']
    path,sha=ap_input(tmp_path,ids)
    job=c.plan_astrophysical_parameters(path,sha,expected_count=3,provider=c.ESA_PROVIDER)['jobs'][0]
    cache=tmp_path/'cache';receipt=esa_cached_response(cache,job,AP_binary2())
    config={'archive_root':str(tmp_path/'bank'),'esa_catalogue_cache_root':str(cache)}
    class Session:
        def request(self,*a,**k):pytest.fail('runner must reuse cached reply')
        def close(self):pass
    archive_factory=lambda *a,**k:GaiaArchive(*a,**k,session=Session())
    client_factory=lambda *a,**k:c.ESAPublicAPArchive(*a,**k,archive_factory=archive_factory)
    root=tmp_path/'operation'
    first=c.run_astrophysical_parameters(config,path,sha,root=root,expected_count=3,
        provider=c.ESA_PROVIDER,client_factory=client_factory,follow=False,budget_seconds=5)
    assert [record['status'] for record in first['records']]==['data','data','confirmed_empty']
    state=json.loads((root/'operation-state.json').read_text())
    assert 'checkpoint_error_class' not in state['jobs'][job['key']]
    assert state['jobs'][job['key']]['provider_checkpoint']['original_http_receipt']['sha256']
    native=Path(receipt['path']);native.unlink();Path(receipt['receipt']).unlink()
    resumed=c.run_astrophysical_parameters(config,path,sha,root=root,expected_count=3,
        provider=c.ESA_PROVIDER,client_factory=lambda *a,**k:pytest.fail('complete proof must not create another client'),
        follow=False,budget_seconds=5)
    assert [record['status'] for record in resumed['records']]==['data','data','confirmed_empty']
