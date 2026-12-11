"""Provisional acquisition must not alter scientific identities or ownership."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.gaia_manager import acquisition as a
from tools.gaia_manager import downloads as d


def fixture(tmp_path):
    campaign={'target_order':['Confirmed','Unresolved'], 'targets':{
        'Confirmed':{'selected_source_id':'123','scientific_identity_status':'legacy_identity_verified'},
        'Unresolved':{'selected_source_id':None}}}
    plan={'target_order':['Unresolved'],'targets':{'Unresolved':{
        'selected_source_id':None,'scientific_identity_accepted':False,
        'candidate_source_ids':['123','456','456'],'evidence_pins':[]}}}
    path=tmp_path/'candidate.json';d.atomic(path,plan)
    config={'candidate_acquisition_plan':str(path),'state_root':str(tmp_path/'archive/_manager'),
        'archive_root':str(tmp_path/'archive'),'download_hosts':{'local':{},'sirius':{},'predator':{}}}
    return config,campaign,plan


def test_shared_candidate_has_one_request_and_keeps_separate_bindings(tmp_path):
    config,campaign,_=fixture(tmp_path)
    views=a.bindings(config,campaign)
    assert len(views['123'])==2
    assert {v['provisional'] for v in views['123']}=={True,False}
    original=json.dumps(campaign,sort_keys=True)
    assignment=a.plan_assignments(config,{('123','ap_xp')},campaign=campaign,
        existing_owners={'456:epoch_astrometry':'predator'})
    rows=[r for values in assignment['assignments'].values() for r in values]
    assert len(rows)==29
    assert len({(r['source_id'],r['product']) for r in rows})==29
    assert any(r['source_id']=='456' and r['product']=='epoch_astrometry' for r in assignment['assignments']['predator'])
    assert assignment['provisional_targets']==1
    assert json.dumps(campaign,sort_keys=True)==original


def test_live_candidate_pointer_requires_exact_immutable_plan_hash(tmp_path):
    config,campaign,_=fixture(tmp_path)
    path=Path(config['candidate_acquisition_plan']);raw=path.read_bytes()
    current=tmp_path/'current.json'
    d.atomic(current,{'schema':'gaia-manager-candidate-acquisition-current-v1',
        'plan':{'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}})
    config['candidate_acquisition_plan']=str(current)
    assert set(a.bindings(config,campaign))=={'123','456'}
    path.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='checksum'):
        a.bindings(config,campaign)


def test_candidate_plan_cannot_promote_or_omit_a_target(tmp_path):
    config,campaign,plan=fixture(tmp_path)
    plan['targets']['Unresolved']['selected_source_id']='456'
    d.atomic(config['candidate_acquisition_plan'],plan)
    with pytest.raises(ValueError,match='promote'):
        a.bindings(config,campaign)
    plan['targets']={};d.atomic(config['candidate_acquisition_plan'],plan)
    with pytest.raises(ValueError,match='entire unresolved'):
        a.bindings(config,campaign)


def test_filed_candidate_has_a_separate_namespace_and_cannot_confirm(tmp_path):
    config,_,_=fixture(tmp_path)
    source=tmp_path/'download.vot';source.write_bytes(b'original native bytes')
    row={'target':'Unresolved','source_id':'456','product':'epoch_astrometry','provisional':True,
         'scientific_identity_accepted':False,'status':'filed_provisional',**d._pin(source)}
    proof=d._write_record(config,row)
    assert Path(proof['path'])==a.candidate_record_path(config,'Unresolved','456','epoch_astrometry')
    assert not d._record_path(config,'Unresolved','epoch_astrometry').exists()
    with pytest.raises(ValueError,match='cannot confirm'):
        d._write_record(config,dict(row,scientific_identity_accepted=True))


def test_mutable_receipt_is_frozen_and_exact_historical_bytes_are_recovered(tmp_path):
    root=tmp_path/'spool';root.mkdir();receipt=root/'receipt.json'
    first={'http_status':200,'path':'original.zip'}
    original=json.dumps(dict(first,attempts=[first]),indent=2,sort_keys=True,allow_nan=False).encode()
    receipt.write_bytes(original);expected=d.digest(original)
    second={'http_status':500,'path':'failed.response'}
    receipt.write_text(json.dumps(dict(second,attempts=[first,second]),indent=2,sort_keys=True))
    frozen=d.immutable_receipt(root,receipt,expected)
    assert Path(frozen['path']).read_bytes()==original
    assert json.loads(receipt.read_bytes())['http_status']==500
    receipt.write_text('{"unrelated": true}')
    assert Path(frozen['path']).read_bytes()==original
    with pytest.raises(ValueError,match='unavailable'):
        d.immutable_receipt(root,receipt,'a'*64)


def test_retained_completed_source_fans_out_native_and_catalogue_without_identity_promotion(tmp_path,monkeypatch):
    config,campaign,_=fixture(tmp_path)
    archive=Path(config['archive_root']);archive.mkdir(parents=True)
    config['campaign_plan']=str(tmp_path/'campaign.json');d.atomic(config['campaign_plan'],campaign)
    def retained(name,raw):
        path=archive/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        return d._pin(path)
    source=retained('Confirmed/Confirmed_gdr4.vot',b'exact retained native epoch measurements')
    metadata=retained('_manager/objects/metadata.json',b'{"source_id":"123","product":"EPOCH_ASTROMETRY"}')
    rawzip=retained('_manager/objects/original.zip',b'original native ZIP bytes')
    artifact={'source':source,'metadata':metadata,'raw_zip':rawzip,'exact_request_source_ids':['123']}
    native={'native_validation':{'source_id':'123','product':'EPOCH_ASTROMETRY',
              'validation_status':'verified_raw_contract'},'metadata_raw':Path(metadata['path']).read_bytes()}
    publisher=object();calls=[]
    monkeypatch.setattr(d,'_runtime',lambda c:publisher)
    def validate(c,p,a,sid,product,cache):
        assert p is publisher and sid=='123' and product=='EPOCH_ASTROMETRY'
        calls.append((sid,product));return native
    monkeypatch.setattr(d,'_validated_native',validate)
    context=retained('_manager/objects/catalogue.json',b'original successful exact-source context')
    proof=retained('_manager/objects/proof.json',b'original successful exact-source proof')
    selection={'source_response':proof,'exact_identifier':'123','rows':[]}
    monkeypatch.setattr(d,'_validate_selection',lambda c,p,s,selection:False)
    availability={'source_response':proof,'exact_identifier':'123','rows':[{'source_id':'123','has_epoch_photometry':False}]}
    monkeypatch.setattr(d,'_validate_availability',lambda c,p,s,selection:True)
    common={'target':'Confirmed','source_id':'123','scientific_identity_accepted':True,
            'identity_status':'legacy_identity_verified','source_aliases':['Confirmed']}
    d._write_record(config,{**common,'product':'epoch_astrometry','status':'filed','with_data':True,
                           **source,'artifact':artifact,'native_validation':native['native_validation']})
    d._write_record(config,{**common,'product':'ap_xp','status':'queried_empty','with_data':False,
                           **proof,'context':context,'selections':[selection]})
    d._write_record(config,{**common,'product':'epoch_photometry','status':'unavailable','with_data':False,
                           **proof,'context':context,'availability_selection':availability})
    canonical={p:d._record_path(config,'Confirmed',p).read_bytes() for p in ('epoch_astrometry','epoch_photometry','ap_xp')}
    original=json.dumps(campaign,sort_keys=True)
    result=a.file_retained_candidates(config,campaign)
    assert result=={'filed':3,'source_products_reused':3,'issues':[]}
    for product,expected in [('epoch_astrometry','filed_provisional'),('ap_xp','queried_empty_provisional'),
                             ('epoch_photometry','unavailable_provisional')]:
        row=d.read(a.candidate_record_path(config,'Unresolved','123',product))
        assert row['status']==expected and row['provisional'] is True
        assert row['scientific_identity_accepted'] is False
        assert row['source_aliases']==['Unresolved'] and row['holds']==['identity_or_shared_source_review_required']
        assert row['acquisition_binding']['target']=='Unresolved'
        assert row['retained_canonical_source_record']['sha256']
    candidate=d.read(a.candidate_record_path(config,'Unresolved','123','epoch_astrometry'))
    assert Path(candidate['path'])==a.candidate_destination(config,'Unresolved','123','Unresolved_gdr4.vot')
    assert Path(candidate['path']).read_bytes()==Path(source['path']).read_bytes()
    assert json.dumps(campaign,sort_keys=True)==original
    assert all(d._record_path(config,'Confirmed',p).read_bytes()==raw for p,raw in canonical.items())
    assert not d._record_path(config,'Unresolved','epoch_astrometry').exists()
    assert a.file_retained_candidates(config,campaign)['filed']==0
    # The completed canonical pair is excluded from fresh acquisition, yet its
    # provisional native receipt already exists without any request being made.
    plan=a.plan_assignments(config,{('123','epoch_astrometry')},campaign=campaign)
    assert not any(r['source_id']=='123' and r['product']=='epoch_astrometry'
                   for rows in plan['assignments'].values() for r in rows)


def test_retained_candidate_fanout_rejects_corrupt_canonical_bytes(tmp_path,monkeypatch):
    config,campaign,_=fixture(tmp_path);root=Path(config['archive_root']);root.mkdir(parents=True)
    source=root/'native.vot';source.write_bytes(b'original native')
    pin=d._pin(source)
    d._write_record(config,{'target':'Confirmed','source_id':'123','product':'epoch_astrometry',
                           'status':'filed','with_data':True,**pin,'artifact':{'source':pin}})
    source.write_bytes(b'changed native')
    monkeypatch.setattr(d,'_runtime',lambda c:pytest.fail('corrupt bytes must fail before decoder load'))
    result=a.file_retained_candidates(config,campaign)
    assert result['filed']==0 and result['issues'][0]['error_class']=='ValueError'
    assert not a.candidate_record_path(config,'Unresolved','123','epoch_astrometry').exists()


def test_selecting_identity_preserves_completed_alternative_source_facts(tmp_path,monkeypatch):
    config,campaign,_=fixture(tmp_path)
    campaign['candidate_discovery_roster']=['Unresolved']
    campaign['targets']['Unresolved']['selected_source_id']='456'
    root=Path(config['archive_root']);root.mkdir(parents=True)
    proof=root/'proof.json';proof.write_bytes(b'unchanged retained source response')
    pin=d._pin(proof)
    record={'schema':d.SCHEMA,'target':'Unresolved','source_id':'123','product':'ap_xp',
            'provisional':True,'scientific_identity_accepted':False,'status':'filed_provisional',
            'with_data':True,'path':str(proof),'sha256':pin['sha256'],'context':pin,'selections':[{}]}
    d.atomic(a.candidate_record_path(config,'Unresolved','123','ap_xp'),record)
    monkeypatch.setattr(d,'_validate_selection',lambda *args:True)
    current,summary=a.audit_candidates(config,campaign)
    assert current=={}
    assert summary['requested_targets']==0
    assert ('123','ap_xp') in summary['completed_source_products']
