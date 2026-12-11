"""No numerical handoff credit before exact-current cached or committed science."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tools.gaia_manager import empress_processing as processing


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def signature(value):
    return hashlib.sha256(processing.canonical({key:value.get(key) for key in
        ('rv_data','original_exposures','activity_streams','offset_constraints')})).hexdigest()


def stream_sha(request, stream):
    return hashlib.sha256(processing.canonical(dict(config=request['config'], stream=stream))).hexdigest()


def fixture(root):
    review = root / 'review'
    request = dict(config={'version':'frozen'}, scientific_source_sha256={}, rv_instruments=['instrument'],
                   streams=[dict(id='RV', source='RV', time=[1.,2.,3.], value=[2.,3.,4.],
                                 error=[1.,1.,1.], group=['group']*3)])
    bundle = dict(target='A', rv_data={'time':[1.,2.,3.],'rv':[2.,3.,4.]},
                  original_exposures=[], activity_streams=[], offset_constraints={},
                  metadata={'published_periods':[99.]})
    numerical = review / 'numerical/manifest.json'
    streams = request['streams'] + [dict(id='WINDOW',source='sampling',time=[1.,2.,3.],
                                        group=['group']*3,instruments=['instrument'])]
    receipts = {}
    for stream in streams:
        path = numerical.parent / (stream['id'] + '.result.json.gz')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'unchanged committed scientific result for ' + stream['id'].encode())
        receipts[stream['id']] = dict(result_path=path.name,result_sha256=processing.digest(path),
                                      request_sha256=stream_sha(request,stream))
    write(numerical,dict(target='A',outcome='searched',streams=receipts))
    starts = review / 'starts.json'
    write(starts,dict(schema='empress-emperor-branch-starts-v1',target='A'))
    saved_input = review / 'input.json'
    write(saved_input,bundle)
    task = dict(status='completed',origin='adopted_baseline',
                emperor_handoff=dict(path='starts.json',sha256=processing.digest(starts)),
                numerical_manifest=dict(path='numerical/manifest.json',sha256=processing.digest(numerical)))
    plan = dict(targets=['A'],config=request['config'],scientific_source_sha256={},
                source_pins={'previous_plan':dict(path=str(review/'previous.json'),sha256='not-used')})
    write(review/'plan.json',plan)
    write(review/'previous.json',{})
    write(review/'progress.json',{'tasks':{'A':task}})
    write(review/'inputs/previous-current-registry.json',{})

    class Verifier:
        def read(self,path,expected=None):
            return processing.read(path),processing.pin(path)
        def reference(self,pin):
            return self.read(pin['path'])
        def recheck(self):
            pass

    exporter = SimpleNamespace(Verifier=Verifier,
        resolve_input=Mock(return_value=(deepcopy(bundle),{'input_pin':processing.pin(saved_input)})))
    api = dict(worker=SimpleNamespace(stream_request_sha=stream_sha),
               working=SimpleNamespace(input_signature=signature),scientific_rv_export=exporter)
    return api,review,plan,bundle,request,numerical


def test_reuse_requires_exact_current_measurements_config_and_stream_bytes(tmp_path):
    api,review,plan,bundle,request,numerical = fixture(tmp_path)
    result = processing.find_cached('A',bundle,request,review,plan,api)
    assert result['status']=='processed'
    assert result['reused_numerical_result'] is True
    assert result['numerical_searches']==0
    assert result['numerical_processing_verified'] is True
    # Publication context cannot change blind analysis identity.
    bundle['metadata']['published_periods']=[199.]
    assert processing.find_cached('A',bundle,request,review,plan,api) is not None
    changed=deepcopy(bundle);changed['rv_data']['rv'][0]+=1.
    assert processing.find_cached('A',changed,request,review,plan,api) is None
    alternate=deepcopy(request);alternate['config']['version']='other'
    assert processing.find_cached('A',bundle,alternate,review,plan,api) is None
    (numerical.parent/'RV.result.json.gz').write_bytes(b'corrupted result')
    with pytest.raises(ValueError,match='checksum differs'):
        processing.find_cached('A',bundle,request,review,plan,api)


def test_no_historical_start_fallback_when_committed_outcome_failed(tmp_path):
    api,review,plan,bundle,request,numerical = fixture(tmp_path)
    value=processing.read(numerical);value['outcome']='worker_failed';write(numerical,value)
    progress=processing.read(review/'progress.json')
    progress['tasks']['A']['numerical_manifest']['sha256']=processing.digest(numerical)
    write(review/'progress.json',progress)
    assert processing.find_cached('A',bundle,request,review,plan,api) is None


def test_completed_cache_is_rechecked_before_any_ready_credit(tmp_path):
    api,review,plan,bundle,request,numerical = fixture(tmp_path)
    receipt=processing.find_cached('A',bundle,request,review,plan,api)
    assert processing.verify_receipt(receipt,signature(bundle)) is receipt
    with pytest.raises(ValueError,match='different current inputs'):
        processing.verify_receipt(receipt,'different')
    Path(receipt['starts']['path']).write_text('{}')
    with pytest.raises(ValueError,match='checksum differs'):
        processing.verify_receipt(receipt,signature(bundle))


def test_uncached_capture_stages_once_and_returns_processing_before_outputs(tmp_path):
    api,review,plan,bundle,request,_ = fixture(tmp_path)
    bundle['cohort_dispatch']={'status':'ready'}
    capture=dict(path='/capture',manifest_sha256='capture')

    def gzip_write(path,value):
        path.write_bytes(gzip.compress(processing.canonical(value)))

    api['controller']=SimpleNamespace(_gzip=gzip_write)
    with patch.object(processing,'context',return_value=(api,review,plan,bundle,request,signature(bundle))), \
         patch.object(processing,'find_cached',return_value=None), \
         patch.object(processing,'launch_worker',return_value=123) as launch:
        first=processing.process_capture('A',capture,tmp_path,tmp_path/'queue','epoch')
        second=processing.process_capture('A',capture,tmp_path,tmp_path/'queue','epoch')
    assert first['status']==second['status']=='processing'
    assert first['queued_job']==second['queued_job']
    assert first['numerical_processing_verified'] is False
    assert len(list((tmp_path/'queue').glob('*/job.json')))==1
    assert not list((tmp_path/'queue').glob('*/processing-receipt.json'))
    assert launch.call_count==2  # Launch attempts share the queue's exclusive lock.


def test_queue_lock_prevents_overlapping_campaign_or_numerical_dispatch(tmp_path):
    with (tmp_path/'.queue.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.object(processing,'modules') as modules:
            assert processing.worker(tmp_path)['status']=='queue_already_running'
            modules.assert_not_called()


def test_busy_original_campaign_keeps_requests_pending(tmp_path):
    write(tmp_path/'generation/job.json',dict(target='A',bank_root='/bank',status='pending'))
    owner=Mock();owner.acquire.return_value=False
    api={'lock':SimpleNamespace(CampaignLock=Mock(return_value=owner))}
    with patch.object(processing,'modules',return_value=api),patch.object(processing,'_run_job') as run:
        assert processing.worker(tmp_path)['status']=='campaign_busy'
    run.assert_not_called()
    owner.acquire.assert_called_once_with(blocking=False)
    assert processing.read(tmp_path/'generation/job.json')['status']=='pending'


def test_one_owner_processes_at_most_25_target_requests_with_bounded_pool(tmp_path):
    for number in range(30):
        write(tmp_path/(str(number).zfill(2))/'job.json',dict(target='A'+str(number),
            bank_root='/bank',status='pending',created_utc=str(number).zfill(2)))
    owner=Mock();owner.acquire.return_value=True;owner.fileno.return_value=7
    api={'lock':SimpleNamespace(CampaignLock=Mock(return_value=owner))}
    run=Mock(side_effect=lambda path,fd,api,stop:dict(target=processing.read(path)['target'],status='processed'))
    with patch.object(processing,'modules',return_value=api),patch.object(processing,'_run_job',run), \
         patch.object(processing,'ThreadPoolExecutor',wraps=ThreadPoolExecutor) as pool:
        result=processing.worker(tmp_path)
    assert len(result['targets'])==run.call_count==25
    pool.assert_called_once_with(max_workers=12)
    owner.release.assert_called_once()


def test_original_4344_plan_cannot_dispatch_new_successor_targets(tmp_path):
    bank=tmp_path/'bank'
    write(bank/'EMPRESS/reviews/default-v2/plan.json',dict(targets=['A']+[str(i) for i in range(4343)]))
    with patch.object(processing,'modules',return_value={}):
        with pytest.raises(ValueError,match='4,471'):
            processing.context('A',{},bank)


def test_preserved_numerical_package_works_when_installed_uppercase_shim_is_loaded(tmp_path):
    bank=tmp_path/'bank'
    source=bank/'EMPRESS'
    names=['__init__.py','cohort_expansion/__init__.py','cohort_expansion/master.py',
           'cohort_expansion/scientific_rv_export.py','explorer/__init__.py',
           'explorer/working_analysis.py','explorer/worker.py','explorer/storage.py','campaign_lock.py']
    for name in names:
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('')
    (source/'cohort_expansion/controller.py').write_text(
        'from pathlib import Path\nPROJECT=Path(__file__).resolve().parents[2]\n')
    shim=SimpleNamespace(__file__='/installed/EMPRESS.py')
    with patch.dict(sys.modules,{'EMPRESS':shim}):
        api=processing.modules(bank)
    assert Path(api['controller'].__file__).is_relative_to(source)
    assert Path(api['worker'].__file__)==source/'explorer/worker.py'
    assert api['controller'].__package__.startswith('_gaia_manager_frozen_')
