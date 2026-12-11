"""Live counts and restart decisions must respect exact ownership and liveness."""
from datetime import datetime, timezone
import json
import sqlite3
from unittest.mock import patch

from tools.gaia_manager import download_watchdog as w


def live(host='local',**changes):
    row={'host':host,'updated_utc':datetime.now(timezone.utc).isoformat(),'stage':'requesting',
         'lock_busy':True,'pid_verified':host!='sirius','assignment_matches':True,
         'current_product':'epoch_astrometry','current_source_ids':['123','456'],
         'remaining_source_products':{'epoch_astrometry':2},'pbs_state':'R' if host=='sirius' else None}
    return dict(row,**changes)


def config(tmp_path):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps({'targets':{
        'A':{'selected_source_id':'123'},'Alias':{'selected_source_id':'123'},
        'Completed':{'selected_source_id':'456'},'Unresolved':{'selected_source_id':None}}}))
    db=sqlite3.connect(tmp_path/'manager.sqlite3')
    db.execute('CREATE TABLE products (target TEXT,product TEXT,status TEXT,detail TEXT)')
    db.execute('INSERT INTO products VALUES(?,?,?,?)',('Completed','epoch_astrometry','filed','{}'))
    db.commit();db.close()
    source=tmp_path/'source/empress';source.mkdir(parents=True);(source/'gaia_bulk.py').write_text('# fixture')
    return {'state_root':str(tmp_path),'campaign_plan':str(plan),'empress_source':str(source.parent),'download_hosts':{
        'local':{'root':str(tmp_path/'worker')},'sirius':{'host':'sirius','root':'/owned/sirius'},
        'predator':{'host':'predator','root':'/owned/predator'}}}


def test_live_counts_alias_targets_once_and_excludes_completed(tmp_path):
    c=config(tmp_path)
    rows={'local':live(),'predator':live('predator')}
    assert w.downloading_counts(c,rows)['epoch_astrometry']['downloading']==2
    assert w.downloading_counts(c,rows)['ap_xp']['downloading']==0


def test_queue_paused_and_stale_checkpoint_are_not_active_requests():
    assert w.request_is_live(live())
    assert w.request_is_live(live('sirius',lock_busy=False))
    assert not w.request_is_live(live(stage='paused'))
    assert not w.request_is_live(live('sirius',pbs_state='Q'))
    assert not w.request_is_live(live(pid_verified=False))
    assert not w.request_is_live(live(updated_utc='2020-01-01T00:00:00+00:00'))


def test_unavailable_host_makes_counts_unknown_not_zero(tmp_path):
    c=config(tmp_path);rows={'local':live(),'predator':{'host':'predator','error_class':'TimeoutExpired'}}
    counts=w.downloading_counts(c,rows)['epoch_astrometry']
    assert counts['downloading'] is None
    assert counts['verified_active_minimum']==2


def test_no_duplicate_worker_or_uncertain_pbs_submission(tmp_path):
    c=config(tmp_path)
    with patch.object(w.jobs,'command') as command:
        assert w.start_idle(c,live())['status']=='already_active_or_queued'
        assert w.start_idle(c,live('sirius',lock_busy=False,pbs_state='Q'))['status']=='already_active_or_queued'
        assert w.start_idle(c,live('sirius',lock_busy=False,pbs_state=None,submission_uncertain=True))['status']=='submission_unknown_no_duplicate'
        command.assert_not_called()


def test_idle_remaining_queue_is_resumed_without_cancel(tmp_path):
    c=config(tmp_path)
    with patch.object(w.jobs,'command') as command:
        assert w.start_idle(c,live(lock_busy=False,pid_verified=False,stage='paused'))['status']=='resume_requested'
        argv=command.call_args.args[0]
        assert argv[:2]==['launchctl','kickstart']
        assert '-k' not in argv


def test_coverage_reports_exact_missing_pairs_and_preserves_complete(tmp_path,monkeypatch):
    monkeypatch.setattr(w,'PRODUCTS',('epoch_astrometry',))
    c=config(tmp_path)
    db=sqlite3.connect(tmp_path/'manager.sqlite3')
    db.execute('INSERT INTO products VALUES(?,?,?,?)',('A','epoch_astrometry','pending',json.dumps({'source_id':'123'})))
    db.execute('INSERT INTO products VALUES(?,?,?,?)',('Alias','epoch_astrometry','pending',json.dumps({'source_id':'123'})))
    db.execute('UPDATE products SET detail=? WHERE target=?',(json.dumps({'source_id':'456'}),'Completed'))
    db.commit();db.close()
    (tmp_path/'assignments.json').write_text(json.dumps({'assignments':{'local':[]}}))
    completed,missing=w.coverage(c)
    assert completed=={('456','epoch_astrometry')}
    assert missing=={('123','epoch_astrometry')}


def test_candidate_only_discovery_growth_repairs_all_missing_without_main_gap(tmp_path,monkeypatch):
    c=config(tmp_path);monkeypatch.setattr(w,'PRODUCTS',('epoch_astrometry','ap_xp'))
    candidate=tmp_path/'candidate.json'
    candidate.write_text(json.dumps({'target_order':['Unresolved'],'targets':{
        'Unresolved':{'candidate_source_ids':['123','789','999']}}}))
    c['candidate_acquisition_plan']=str(candidate)
    # Main sources are already owned. Candidate123 shares that ownership;
    # candidate789 is already verified empty, and999 has only one reservation.
    rows=[{'source_id':sid,'product':p} for sid in ('123','456') for p in w.PRODUCTS]
    (tmp_path/'assignments.json').write_text(json.dumps({'assignments':{'local':rows},
        'retained_source_products':[['999','epoch_astrometry']]}))
    candidate_status=tmp_path/'candidates-243/status.json';candidate_status.parent.mkdir()
    candidate_status.write_text(json.dumps({'completed_source_products':[
        ['789','epoch_astrometry'],['789','ap_xp']]}))
    before=w.coverage(c,detailed=True)
    assert before['main_missing']==set()
    assert before['candidate_missing']==before['all_missing']=={('999','ap_xp')}
    assert before['expected_source_products']==8
    def repaired(config,completed):
        assert {('789','epoch_astrometry'),('789','ap_xp')}<=completed
        return {'status':'updated'}
    monkeypatch.setattr(w.jobs,'update_download_assignments',repaired)
    monkeypatch.setattr(w,'probe',lambda config,host:live(host))
    monkeypatch.setattr(w,'start_idle',lambda config,row:{'status':'already_active_or_queued'})
    result=w.run(c,ensure=True)
    assert result['unassigned_missing_main_pairs']==0
    assert result['unassigned_missing_candidate_pairs']==result['unassigned_missing_all_pairs']==1
    assert result['assignment_repair']['status']=='updated'


def test_coverage_admits_new_canonical_source_before_database_audit(tmp_path,monkeypatch):
    c=config(tmp_path);monkeypatch.setattr(w,'PRODUCTS',('epoch_astrometry',))
    plan=json.loads(__import__('pathlib').Path(c['campaign_plan']).read_text())
    plan['targets']['Unresolved']['selected_source_id']='789'
    __import__('pathlib').Path(c['campaign_plan']).write_text(json.dumps(plan))
    (tmp_path/'assignments.json').write_text(json.dumps({'assignments':{'local':[
        {'source_id':'123','product':'epoch_astrometry'},
        {'source_id':'456','product':'epoch_astrometry'}]}}))
    # No row for789 has reached SQLite yet; current acquisition bindings are
    # nevertheless authoritative about which exact source requires ownership.
    result=w.coverage(c,detailed=True)
    assert result['main_missing']==result['all_missing']=={('789','epoch_astrometry')}
    assert result['candidate_missing']==set()


def test_watchdog_reapplies_priority_without_replanning_or_duplicate_worker(tmp_path,monkeypatch):
    c=config(tmp_path)
    (tmp_path/'download-priority.json').write_text('{}')
    monkeypatch.setattr(w,'coverage',lambda *a,**k:{'completed':set(),'main_missing':set(),
        'candidate_missing':set(),'all_missing':set(),'expected_source_products':2})
    monkeypatch.setattr(w.jobs,'update_download_assignments',lambda *a:__import__('pytest').fail('no replan needed'))
    calls=[]
    monkeypatch.setattr(w.jobs,'reprioritize_download_assignments',lambda config:calls.append(config) or {'status':'updated'})
    monkeypatch.setattr(w,'probe',lambda config,host:live(host))
    result=w.run(c,ensure=True)
    assert calls==[c]
    assert result['assignment_priority']=={'status':'updated'}
    assert all(value['status']=='already_active_or_queued' for value in result['actions'].values())


def test_incremental_filing_uses_existing_watchdog_only_when_enabled(tmp_path,monkeypatch):
    from tools.gaia_manager import incremental_filing
    c=config(tmp_path);c['incremental_epoch_filing']=True
    monkeypatch.setattr(w,'coverage',lambda *a,**k:{'completed':set(),'main_missing':set(),
        'candidate_missing':set(),'all_missing':set(),'expected_source_products':2})
    monkeypatch.setattr(w,'probe',lambda config,host:live(host))
    calls=[]
    monkeypatch.setattr(incremental_filing,'run',lambda config:calls.append(config) or {'status':'waiting_for_current_cycle'})
    result=w.run(c,ensure=True)
    assert calls==[c]
    assert result['incremental_filing']=={'status':'waiting_for_current_cycle'}
    c['incremental_epoch_filing']=False
    assert 'incremental_filing' not in w.run(c,ensure=True)
    assert calls==[c]
