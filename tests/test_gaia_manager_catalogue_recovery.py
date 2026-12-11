"""Closed offline catalogue spools require unchanged native protocol proof."""
import json
from pathlib import Path

import pytest

from tools.gaia_manager import aip, catalogue_evidence, catalogue_recovery as recovery
from test_gaia_manager_catalogue_evidence import envelope


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests
    monkeypatch.setattr(requests.sessions.Session,'request',
                        lambda *_a,**_k:pytest.fail('Offline recovery attempted HTTP'))
    monkeypatch.setattr(aip.AIPArchive,'__init__',
                        lambda *_a,**_k:pytest.fail('Offline recovery constructed a client'))


@pytest.fixture
def completed(tmp_path):
    ids=['9007199254740993','9007199254740995','9007199254740997']
    sql='SELECT * FROM gaiadr4.gaia_source WHERE source_id IN ('+','.join(ids)+')'
    job={'query':sql,'query_sha256':aip.sha(sql.encode()),'ids':ids,
         'table':'gaiadr4.gaia_source','column':'source_id'}
    metadata=envelope(tmp_path/'native',job,[ids[0],ids[1],ids[1],ids[2]])
    metadata['retrieval_receipt']['completed_utc']='2026-12-04T07:28:31+00:00'
    state={'phase':'COMPLETED','identity':{'endpoint':aip.TAP+'/async','params':catalogue_evidence._params(sql)},
           'result':metadata['retrieval_receipt']}
    source=tmp_path/'source-job.json';aip.atomic(source,state)
    files={str(path):catalogue_evidence._pin(path) for path in (tmp_path/'native').iterdir()}
    args={'config':{'archive_root':str(tmp_path/'bank')},'source_job':source,
          'source_job_sha256':aip.sha(source.read_bytes()),'source_ids':[ids[1],ids[2]],
          'evidence_files':files,'root':tmp_path/'bank/recovery',
          'expected_query_sha256':job['query_sha256'],
          'expected_raw_sha256':metadata['retrieval_receipt']['sha256'],
          'expected_receipt_sha256':metadata['retrieval_receipt']['receipt_sha256']}
    return args,ids,state


def test_closed_spool_retains_all_original_rows_but_only_requested_selections(completed,tmp_path):
    args,ids,_=completed
    active=tmp_path/'active-worker/status.json';active.parent.mkdir();active.write_text('untouched')
    saved=recovery.build_spool(**args)
    assert saved['row_mapping_zero_based']=={ids[1]:[1,2],ids[2]:[3]}
    assert saved['native_row_count']==4 and saved['main_filing_performed'] is False
    assert active.read_text()=='untouched'
    status=json.loads(Path(saved['status']['path']).read_bytes())
    assert set(status['done'])=={sid+':gaia_source' for sid in ids[1:]}
    assert status['offline_recovery']['scientific_identity_adoption'] is False
    proof=json.loads(Path(saved['proof']['path']).read_bytes())
    assert proof['requested_ids']==ids
    for path in (tmp_path/'native').iterdir():path.unlink()
    query={'query':proof['query'],'query_sha256':proof['query_sha256'],
           'ids':proof['requested_ids'],'table':'gaiadr4.gaia_source','column':'source_id',
           'namespace':'Gaia_DR4'}
    assert len(catalogue_evidence.validate_result(query,proof['offline_native_protocol'])[0])==4
    result=recovery.downloads._validate_selection(args['config'],'gaia_source',ids[1],
                                                 status['done'][ids[1]+':gaia_source']['selection'])
    assert result is True


def test_repeated_exact_recovery_is_idempotent(completed):
    args,_,_=completed
    first=recovery.build_spool(**args)
    assert recovery.build_spool(**args)==first


@pytest.mark.parametrize('change',['missing','changed','outside','raw_pin','incomplete','query'])
def test_missing_or_changed_original_evidence_never_publishes_completion(completed,change):
    args,ids,state=completed
    if change=='missing':args['evidence_files'].pop(next(iter(args['evidence_files'])))
    if change=='changed':Path(next(iter(args['evidence_files']))).write_text('different')
    if change=='outside':args['source_ids']=['999']
    if change=='raw_pin':args['expected_raw_sha256']='0'*64
    if change in {'incomplete','query'}:
        if change=='incomplete':state['phase']='EXECUTING'
        else:state['identity']['params']['MAXREC']='1'
        aip.atomic(args['source_job'],state)
        args['source_job_sha256']=aip.sha(Path(args['source_job']).read_bytes())
    with pytest.raises((ValueError,KeyError)):
        recovery.build_spool(**args)
    assert not (args['root']/'status.json').exists()


def test_native_protocol_must_bind_exact_complete_job(completed):
    args,_,state=completed
    state['result']['async_job']['polls']=[]
    aip.atomic(args['source_job'],state)
    args['source_job_sha256']=aip.sha(Path(args['source_job']).read_bytes())
    with pytest.raises(ValueError,match='completed_phase'):
        recovery.build_spool(**args)
    assert not (args['root']/'status.json').exists()
