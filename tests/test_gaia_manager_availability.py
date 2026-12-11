"""Unavailable epochs require exact, literal official flags and pinned bytes."""
import json
from pathlib import Path
import sys

import pytest

from tools.gaia_manager import acquisition as a
from tools.gaia_manager import downloads as d


@pytest.fixture(autouse=True)
def scientific_reader(monkeypatch):
    source = Path(__file__).resolve().parents[2] / 'empress' / 'src'
    if source.is_dir():
        monkeypatch.syspath_prepend(str(source))
    pytest.importorskip('empress.gaia_bulk')
    monkeypatch.setattr(d, '_runtime', lambda config: None)
    d._SELECTION_CACHE.clear()


def setup(tmp_path, *, candidate=False):
    archive=tmp_path/'archive';spool=tmp_path/'spool';spool.mkdir()
    campaign={'target_count':2 if candidate else 1,
        'target_order':['Confirmed','Unresolved'] if candidate else ['Confirmed'],
        'targets':{'Confirmed':{'selected_source_id':'123','scientific_identity_status':'legacy_identity_verified'}},
        'requested_tables':[p for p in d.PRODUCTS if p not in d.EPOCHS],
        'requested_epoch_products':[p.upper() for p in d.EPOCHS]}
    if candidate:campaign['targets']['Unresolved']={'selected_source_id':None}
    plan=tmp_path/'campaign.json';d.atomic(plan,campaign)
    config={'campaign_plan':str(plan),'archive_root':str(archive),'state_root':str(archive/'_manager')}
    if candidate:
        candidates=tmp_path/'candidates.json'
        d.atomic(candidates,{'target_order':['Unresolved'],'targets':{'Unresolved':{
            'selected_source_id':None,'scientific_identity_accepted':False,'candidate_source_ids':['456']}}})
        config['candidate_acquisition_plan']=str(candidates)
    return config,spool


def selection(spool, *, sid='123', datatype='boolean', value='false'):
    from empress.gaia_bulk import read_votable
    query=f'SELECT source_id, has_epoch_astrometry, has_epoch_photometry FROM gaiadr4.all_source_flags WHERE source_id IN ({sid})'
    arraysize=' arraysize="*"' if datatype=='char' else ''
    raw=(f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE type="results">'
        f'<INFO name="QUERY_STATUS" value="OK"/><TABLE>'
        f'<FIELD name="source_id" datatype="long"/>'
        f'<FIELD name="has_epoch_astrometry" datatype="{datatype}"{arraysize}/>'
        f'<FIELD name="has_epoch_photometry" datatype="boolean"/>'
        f'<DATA><TABLEDATA><TR><TD>{sid}</TD><TD>{value}</TD><TD>true</TD></TR></TABLEDATA></DATA>'
        f'</TABLE></RESOURCE></VOTABLE>').encode()
    original=spool/'flags.vot';original.write_bytes(raw)
    receipt=spool/'receipt.json';d.atomic(receipt,{'http_status':200,'request':{
        'method':'POST','url':'https://gea.esac.esa.int/tap-server/tap/sync','params':{'QUERY':query}}})
    proof=spool/'proof.json';d.atomic(proof,{'product':'all_source_flags','column':'source_id',
        'requested_ids':[sid],'query':query,'query_sha256':d.digest(query.encode()),
        'http_status':200,'original_server_response_unchanged':True,'raw':d._pin(original),'receipt':d._pin(receipt)})
    rows,_=read_votable(raw)
    return {'source_column':'source_id','exact_identifier':sid,'source_response':d._pin(proof),'rows':rows}


def test_literal_false_files_complete_absence_with_untouched_proof(tmp_path):
    config,spool=setup(tmp_path)
    selected=selection(spool)
    original=Path(selected['source_response']['path']).read_bytes()
    d.atomic(spool/'status.json',{'done':{'123:epoch_astrometry':{
        'unavailable':True,'availability_selection':selected}}})
    result=d.file_worker_spool(config,spool)
    assert result=={'filed':1,'issues':[]}
    record=d.read(d._record_path(config,'Confirmed','epoch_astrometry'))
    assert record['status']=='unavailable' and record['with_data'] is False
    assert record['scientific_identity_accepted'] is False and 'artifact' not in record
    proof=d.read(record['availability_selection']['source_response']['path'])
    assert Path(proof['original_worker_proof']['path']).read_bytes()==original
    audit=d.audit_filed(config)
    assert audit['targets']['Confirmed']['epoch_astrometry']['status']=='unavailable'
    assert not audit['issues']


@pytest.mark.parametrize(('datatype','value'),[('boolean','?'),('char','false'),('int','0')])
def test_null_text_or_integer_flags_do_not_complete_epochs(tmp_path,datatype,value):
    config,spool=setup(tmp_path)
    selected=d._file_selection(config,spool,selection(spool,datatype=datatype,value=value))
    with pytest.raises(ValueError,match='literal false'):
        d._validate_availability(config,'epoch_astrometry','123',selected)


def test_original_flags_tampering_invalidates_unavailability_on_audit(tmp_path):
    config,spool=setup(tmp_path)
    d.atomic(spool/'status.json',{'done':{'123:epoch_astrometry':{
        'unavailable':True,'availability_selection':selection(spool)}}})
    assert d.file_worker_spool(config,spool)['filed']==1
    record=d.read(d._record_path(config,'Confirmed','epoch_astrometry'))
    proof=d.read(record['availability_selection']['source_response']['path'])
    Path(proof['raw']['path']).write_bytes(b'changed response')
    audit=d.audit_filed(config)
    assert audit['targets']['Confirmed']['epoch_astrometry']['status']=='pending'
    assert audit['issues'][0]['error_class']=='ValueError'


def test_provisional_unavailability_stays_in_candidate_namespace(tmp_path):
    config,spool=setup(tmp_path,candidate=True)
    d.atomic(spool/'status.json',{'done':{'456:epoch_astrometry':{
        'unavailable':True,'availability_selection':selection(spool,sid='456')}}})
    assert d.file_worker_spool(config,spool)=={'filed':1,'issues':[]}
    record=d.read(a.candidate_record_path(config,'Unresolved','456','epoch_astrometry'))
    assert record['status']=='unavailable_provisional'
    assert record['scientific_identity_accepted'] is False and record['with_data'] is False
    assert not d._record_path(config,'Unresolved','epoch_astrometry').exists()
    audit=d.audit_filed(config)
    assert audit['targets']['Unresolved']['epoch_astrometry']['status']=='unresolved'
    assert not list((Path(config['archive_root'])/'Unresolved').rglob('*.vot'))
