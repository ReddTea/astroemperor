"""Manager lifecycle faults must not create readiness or stale generation credit."""
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

from tools.gaia_manager import downloads, empress_adapter, manager, remote
from tools.gaia_manager.state import State


def configuration(root, targets, batch=25):
    roster = root / 'targets.txt'
    roster.write_text('\n'.join(targets) + '\n')
    return dict(targets_file=str(roster), state_root=str(root / 'state'),
                archive_root=str(root / 'archive'), bank_root=str(root / 'bank'),
                prepare_batch=batch)


def epoch(target, checksum=None):
    return dict(status='filed', path='/unused/' + target + '.vot', source_id='123',
                sha256=checksum or 'epoch-' + target)


def prepared(target, record):
    return dict(status='prepared', target=target, generation='generation-' + record['sha256'],
                epoch_sha256=record['sha256'], manifest_sha256='manifest-' + record['sha256'],
                export_root='/unused/' + target,
                receipt={'numerical_processing_verified':True,
                         'empress_analysis':{'origin':'reused_exact_current_numerical_result',
                                            'numerical_processing_verified':True}})


def deployment(target, result):
    return {key: result[key] for key in ('target', 'generation', 'epoch_sha256', 'manifest_sha256')} | {'remote_verified': True}


def run_cycle(config, records, *, prepare=True, prepare_fn=None, deploy_fn=None, runs=()):
    audit = dict(schema='test-audit', updated_utc='test', target_count=len(records),
                 products={}, issues=[], targets=records)
    if prepare_fn is None:
        prepare_fn = lambda target, path, **kwargs: prepared(target, records[target]['epoch_astrometry'])
    with ExitStack() as stack:
        stack.enter_context(patch.object(downloads, 'file_existing_downloads', return_value={}))
        stack.enter_context(patch.object(downloads, 'audit_filed', return_value=audit))
        prepare_call = stack.enter_context(patch.object(empress_adapter, 'prepare_target', side_effect=prepare_fn))
        deploy_call = stack.enter_context(patch.object(remote, 'deploy_inputs',
            side_effect=lambda config, target, result: (deploy_fn or deployment)(target, result)))
        stack.enter_context(patch.object(remote, 'ensure_scheduler', return_value={}))
        tick = stack.enter_context(patch.object(remote, 'tick', return_value=[]))
        stack.enter_context(patch.object(remote, 'reconcile', return_value=list(runs)))
        result = manager.cycle(config, prepare=prepare, collect=False)
    return result, prepare_call, deploy_call, tick


def state_for(config):
    return State(config['state_root'], Path(config['targets_file']).read_text().splitlines())


def seed_ready(config, target, record=None):
    result = prepared(target, record or epoch(target))
    receipt = deployment(target, result)
    receipt['empress_analysis_verified']=True
    receipt['empress_analysis']=result['receipt']['empress_analysis']
    state = state_for(config)
    state.target_status(target, 'ready', epoch_sha256=result['epoch_sha256'],
                        generation=result['generation'], receipt=receipt)
    state.db.close()
    return receipt


def test_partial_handoff_failure_preserves_other_success_without_non_epoch_gates(tmp_path):
    config = configuration(tmp_path, ['A', 'B'])
    records = {target: {'epoch_astrometry': epoch(target), 'ap_xp': {'status': 'pending'}} for target in ('A', 'B')}

    def prepare(target, path, **kwargs):
        if target == 'B':
            raise ValueError('Target-specific input is held')
        return prepared(target, records[target]['epoch_astrometry'])

    result, _, deploy, tick = run_cycle(config, records, prepare_fn=prepare)
    assert result['summary']['empress_ready'] == 1
    assert [call.args[1] for call in deploy.call_args_list] == ['A']
    assert (tmp_path / 'archive/targets_with_GDR4_through_empress_ready.txt').read_text() == 'A\n'
    state = state_for(config)
    assert state.target('A')['status'] == 'ready'
    assert state.target('B')['status'] == 'blocked'
    state.db.close()
    tick.assert_called_once()


def test_wrong_delivery_or_prepared_epoch_cannot_mark_target_ready(tmp_path):
    config = configuration(tmp_path, ['A', 'B'])
    records = {target: {'epoch_astrometry': epoch(target)} for target in ('A', 'B')}

    def prepare(target, path, **kwargs):
        result = prepared(target, records[target]['epoch_astrometry'])
        if target == 'A':
            result['epoch_sha256'] = 'different epoch'
        return result

    def deploy(target, result):
        return {**deployment(target, result), 'manifest_sha256': 'wrong remote manifest'}

    result, _, delivered, _ = run_cycle(config, records, prepare_fn=prepare, deploy_fn=deploy)
    assert result['summary']['empress_ready'] == 0
    assert [call.args[1] for call in delivered.call_args_list] == ['B']
    state = state_for(config)
    assert state.target('A')['generation'] is None
    assert state.target('B')['generation'] is None
    assert 'filed target or epoch' in state.target('A')['error']
    assert 'prepared input pins' in state.target('B')['error']
    state.db.close()


def test_deleted_epoch_revokes_ready_and_current_cloak_but_keeps_history(tmp_path):
    config = configuration(tmp_path, ['A'])
    receipt = seed_ready(config, 'A')
    state = state_for(config)
    state.cloak_status('A', receipt['generation'], 'cloaked', {**receipt, 'computational_success': True})
    state.db.close()
    result, prepare, _, _ = run_cycle(config, {'A': {}}, prepare=False)
    assert result['summary']['empress_ready'] == 0
    assert result['summary']['cloak'] == {}
    assert result['summary']['cloak_history'] == {'cloaked': 1}
    prepare.assert_not_called()
    assert 'A,0,0,waiting_for_epochs,' in (tmp_path / 'archive/targets_cloaking_cloaked.csv').read_text()


def test_changed_epoch_uses_new_generation_and_old_completion_cannot_count(tmp_path):
    config = configuration(tmp_path, ['A'])
    old = seed_ready(config, 'A')
    state = state_for(config)
    state.cloak_status('A', old['generation'], 'cloaked', {**old, 'computational_success': True})
    state.db.close()
    records = {'A': {'epoch_astrometry': epoch('A', 'replacement')}}
    result, prepare, _, _ = run_cycle(config, records,
        runs=[{**old, 'status': 'cloaked', 'computational_success': True}])
    assert prepare.call_count == 1
    assert result['summary']['empress_ready'] == 1
    assert result['summary']['cloak'] == {}
    assert result['summary']['cloak_history'] == {'cloaked': 1}
    state = state_for(config)
    assert state.target('A')['generation'] == 'generation-replacement'
    state.db.close()
    assert 'A,0,0,ready,generation-replacement' in (tmp_path / 'archive/targets_cloaking_cloaked.csv').read_text()


def test_bounded_preparation_is_fair_to_new_targets_and_oldest_blocked_retry(tmp_path):
    config = configuration(tmp_path, ['A', 'B', 'C'], batch=1)
    records = {target: {'epoch_astrometry': epoch(target)} for target in ('A', 'B', 'C')}
    attempts = []

    def hold(target, path, **kwargs):
        attempts.append(target)
        return {'status': 'blocked', 'blockers': ['persistent review hold']}

    for _ in range(5):
        result, _, _, _ = run_cycle(config, records, prepare_fn=hold)
        assert result['stages']['empress_attempted'] == 1
    assert attempts == ['A', 'B', 'C', 'A', 'B']


def test_invalid_remote_record_is_isolated_from_valid_target_updates(tmp_path):
    config = configuration(tmp_path, ['A', 'B'])
    receipts = {target: seed_ready(config, target) for target in ('A', 'B')}
    records = {target: {'epoch_astrometry': epoch(target)} for target in ('A', 'B')}
    observations = [{**receipts['A'], 'status': 'cloaking', 'epoch_sha256': 'wrong'},
                    {**receipts['B'], 'status': 'cloaking', 'job_id': '123.sirius'}]
    result, _, _, _ = run_cycle(config, records, runs=observations)
    assert result['summary']['empress_ready'] == 2
    assert result['summary']['cloak'] == {'cloaking': 1}
    assert result['errors'][0]['stage'] == 'cloak_merge'
    assert result['errors'][0]['target'] == 'A'
    assert 'B,1,0,cloaking,generation-epoch-B,123.sirius' in (tmp_path / 'archive/targets_cloaking_cloaked.csv').read_text()


def test_pending_numerical_processing_never_exports_or_delivers_a_ready_input(tmp_path):
    config = configuration(tmp_path,['A'])
    records = {'A':{'epoch_astrometry':epoch('A')}}
    result, _, delivery, _ = run_cycle(config,records,
        prepare_fn=lambda *args,**kwargs:dict(status='processing',target='A',
            receipt={'queued_job':'/preserved/request','input_signature':'pending'}))
    delivery.assert_not_called()
    assert result['summary']['empress_ready']==0
    assert result['errors']==[]
    state = state_for(config)
    assert state.target('A')['status']=='processing'
    assert state.target('A')['generation'] is None
    state.db.close()


def test_capture_only_handoff_cannot_satisfy_numerical_processing_gate(tmp_path):
    config = configuration(tmp_path,['A'])
    records = {'A':{'epoch_astrometry':epoch('A')}}

    def capture_only(target,path,**kwargs):
        value=prepared(target,records[target]['epoch_astrometry'])
        value['receipt']={'numerical_processing_verified':False,'numerical_searches':0}
        return value

    result,_,delivery,_ = run_cycle(config,records,prepare_fn=capture_only)
    delivery.assert_not_called()
    assert result['summary']['empress_ready']==0
    state=state_for(config)
    assert 'numerical processing was not verified' in state.target('A')['error']
    state.db.close()


def test_completed_numerical_requests_are_delivered_before_never_attempted_targets(tmp_path):
    config = configuration(tmp_path,['A','B'],batch=1)
    records = {target:{'epoch_astrometry':epoch(target)} for target in ('A','B')}
    state=state_for(config)
    state.target_status('B','processing',epoch_sha256='epoch-B')
    state.db.close()
    job=tmp_path/'numerical-B/job.json'
    job.parent.mkdir()
    (job.parent/'processing-receipt.json').write_text('{}')
    (Path(config['state_root'])/'processing-targets.json').write_text(json.dumps({
        'B':{'queued_job':str(job),'input_signature':'B'}}))
    result,prepare,_,_ = run_cycle(config,records)
    assert prepare.call_args.args[0]=='B'
    assert result['summary']['empress_ready']==1
    assert (tmp_path/'archive/targets_with_GDR4_through_empress_ready.txt').read_text()=='B\n'


def test_paused_sirius_keeps_empress_preparations_local(tmp_path):
    config=configuration(tmp_path,['A'])
    config['sirius']={'submissions_enabled':False}
    records={'A':{'epoch_astrometry':epoch('A')}}
    result,prepare,deploy,_=run_cycle(config,records)
    prepare.assert_called_once()
    deploy.assert_not_called()
    state=state_for(config)
    assert state.target('A')['status']=='prepared'
    state.db.close()
    assert result['summary']['empress_ready']==0
    saved=Path(config['state_root'])/'prepared-for-sirius/A.json'
    assert json.loads(saved.read_text())['receipt']['numerical_processing_verified'] is True
