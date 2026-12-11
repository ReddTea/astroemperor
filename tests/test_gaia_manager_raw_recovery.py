"""Raw retention pins every eligible attempt without granting science credit."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools.gaia_manager import raw_recovery as r


def fixture(tmp_path):
    source=tmp_path/'remote';state=tmp_path/'central';source.mkdir();state.mkdir()
    folder=source/'aip/raw'/('a'*64);folder.mkdir(parents=True)
    stem='20261205T001122123456Z'
    response=folder/(stem+'.response');response.write_bytes(b'<VOTABLE>native data awaiting validation</VOTABLE>')
    receipt=folder/(stem+'.receipt.json')
    value={'schema':'gaia-aip-http-receipt-v1','provider':'gaia_aip','authorization_recorded':False,
           'status':'downloaded','http_status':200,'request':{'method':'GET',
               'url':'https://gaia.aip.de/uws/data-delivery/job/results/result','params':{}},
           'path':str(response),'sha256':r.checksum(response),'bytes':response.stat().st_size,'content_type':'application/xml'}
    receipt.write_bytes(r.encoded(value));(source/'status.json').write_text('{"done":{}}')
    config={'state_root':str(state),'download_hosts':{'sirius':{'host':'fixture','root':str(source),'python':sys.executable}}}
    return config,source,receipt,response


def local_remote(settings,request,timeout=55):
    result=subprocess.run([sys.executable,'-B','-c',r.REMOTE,settings['root']],input=json.dumps(request),
                          capture_output=True,text=True,check=True)
    return json.loads(result.stdout)


def copy_transfer(source,corrupt=False):
    def transfer(argv,**kwargs):
        listing=next(Path(arg.split('=',1)[1]) for arg in argv if arg.startswith('--files-from='))
        destination=Path(argv[-1])
        for name in listing.read_text().splitlines():
            r.safe_path(name);target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            if corrupt and name.endswith('.response'):
                target.write_bytes(b'X'*(source/name).stat().st_size)
                shutil.copystat(source/name,target)
            else:shutil.copyfile(source/name,target)
        return subprocess.CompletedProcess(argv,0,'','')
    return transfer


def test_full_cutoff_recovers_exact_raw_and_receipt_without_product_state_mutation(tmp_path,monkeypatch):
    config,source,receipt,response=fixture(tmp_path)
    sentinel=Path(config['state_root'])/'assignments.json';sentinel.write_text('unchanged acquisition ownership')
    monkeypatch.setattr(r,'remote',local_remote)
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',copy_transfer(source))
    result=r.recover_host(config,'sirius',budget_seconds=30)
    assert result['status']=='complete' and result['missing_files']==result['record_errors']==0
    assert result['cutoff_receipts']==result['receipts_pinned']==1
    assert result['retained_files']==2 and result['product_completion_credit'] is False
    manifest_path=Path(result['manifest']['path']);assert r.checksum(manifest_path)==result['manifest']['sha256']
    manifest=json.loads(manifest_path.read_text());base=manifest_path.parents[1]
    for name,pin in manifest['files'].items():
        assert (base/pin['retained_path']).read_bytes()==(source/name).read_bytes()
        assert r.checksum(base/pin['retained_path'])==pin['sha256']
    assert len(result['finished_dds_responses_not_in_epoch_done'])==1
    assert sentinel.read_text()=='unchanged acquisition ownership'
    assert not (Path(config['state_root'])/'manager.sqlite3').exists()


def test_changed_transfer_is_not_credited_and_next_pass_resumes_same_cutoff(tmp_path,monkeypatch):
    config,source,receipt,response=fixture(tmp_path);monkeypatch.setattr(r,'remote',local_remote)
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',copy_transfer(source,corrupt=True))
    first=r.recover_host(config,'sirius',budget_seconds=30)
    assert first['status']=='incomplete' and first['missing_files']==1
    assert not (Path(config['state_root'])/'remote-raw-recovery/sirius/staging'/response.relative_to(source)).exists()
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',copy_transfer(source))
    second=r.recover_host(config,'sirius',budget_seconds=30)
    assert second['status']=='complete' and second['missing_files']==0
    assert first['cutoff_utc']==second['cutoff_utc']


def test_private_receipt_metadata_and_orphan_response_are_transparent_gaps(tmp_path,monkeypatch):
    config,source,receipt,response=fixture(tmp_path)
    value=json.loads(receipt.read_text());value['request']['params']={'token':'private-sentinel-not-exported'}
    receipt.write_bytes(r.encoded(value))
    orphan=response.with_name('20261205T001123123456Z.response');orphan.write_bytes(b'orphan unconfirmed completion')
    monkeypatch.setattr(r,'remote',local_remote)
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',lambda *a,**k:pytest.fail('unsafe files cannot be copied'))
    result=r.recover_host(config,'sirius',budget_seconds=30)
    assert result['status']=='incomplete' and result['record_errors']==result['orphan_responses']==1
    text=Path(result['manifest']['path']).read_text()
    assert 'private-sentinel' not in text and result['retained_files']==0


def test_cutoff_rejects_symlinks_and_path_escape(tmp_path,monkeypatch):
    config,source,receipt,response=fixture(tmp_path)
    outside=tmp_path/'private';outside.write_text('credential sentinel')
    response.unlink();response.symlink_to(outside)
    monkeypatch.setattr(r,'remote',local_remote)
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',lambda *a,**k:pytest.fail('unsafe body cannot be copied'))
    result=r.recover_host(config,'sirius',budget_seconds=30)
    assert result['status']=='incomplete' and result['retained_files']==0
    for name in ('../private','aip/raw/'+('a'*64)+'/../private','aip/token.json','aip/raw/'+('a'*64)+'/.session'):
        with pytest.raises(ValueError):r.safe_path(name)


def test_interrupted_remote_pinning_resumes_durable_cursor_without_resnapshot(tmp_path,monkeypatch):
    config,source,receipt,response=fixture(tmp_path)
    second=response.with_name('20261205T001123123456Z.response');second.write_bytes(response.read_bytes())
    value=json.loads(receipt.read_text());value['path']=str(second)
    second.with_name('20261205T001123123456Z.receipt.json').write_bytes(r.encoded(value))
    calls=[]
    def interrupted(settings,request,timeout=55):
        calls.append(request['operation'])
        if request['operation']=='pin':
            if calls.count('pin')>1:raise RuntimeError('simulated SSH interruption')
            request=dict(request,entries=request['entries'][:1])
        return local_remote(settings,request,timeout)
    monkeypatch.setattr(r,'remote',interrupted)
    with pytest.raises(RuntimeError,match='interruption'):
        r.recover_host(config,'sirius',budget_seconds=30)
    checkpoint=Path(config['state_root'])/'remote-raw-recovery/sirius/checkpoint.json'
    progress=json.loads(checkpoint.read_text());assert progress['cursor']==1
    cutoff=progress['snapshot_sha256']
    def resumed(settings,request,timeout=55):
        assert request['operation']!='snapshot'
        return local_remote(settings,request,timeout)
    monkeypatch.setattr(r,'remote',resumed)
    monkeypatch.setattr(r.jobs,'_bounded_collection_process',copy_transfer(source))
    result=r.recover_host(config,'sirius',budget_seconds=30)
    assert result['status']=='complete' and result['retained_files']==4
    assert json.loads(checkpoint.read_text())['snapshot_sha256']==cutoff
