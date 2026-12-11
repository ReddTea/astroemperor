import importlib.util
from pathlib import Path
import sys
import json
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.gaia_manager.state import State, cycle_lock


def receipt(target='A', generation='g', epoch='abc'):
    return {'target':target, 'generation':generation, 'epoch_sha256':epoch,
            'manifest_sha256':'manifest', 'remote_verified':True}


def test_ready_requires_delivery_and_changed_file_revokes_credit(tmp_path):
    state = State(tmp_path/'state',['A','B'])
    with pytest.raises(ValueError,match='Ready requires'):
        state.target_status('A','ready')
    state.target_status('A','ready',epoch_sha256='abc',generation='g',receipt=receipt())
    state.export(tmp_path,['epoch_astrometry'])
    assert (tmp_path/'targets_with_GDR4_through_empress_ready.txt').read_text()=='A\n'
    state.target_status('A','waiting_for_epochs',error='changed')
    state.export(tmp_path,['epoch_astrometry'])
    assert (tmp_path/'targets_with_GDR4_through_empress_ready.txt').read_text()==''


def test_idempotent_roster_and_inventory_does_not_keep_deleted_products(tmp_path):
    state = State(tmp_path,['A','B'])
    state.inventory({'A':{'epoch_astrometry':{'status':'filed','path':'p','sha256':'h'}}})
    state.inventory({'A':{'epoch_astrometry':{'status':'pending'}}})
    summary = state.export(tmp_path,['epoch_astrometry'])
    assert summary['products']['epoch_astrometry']=={'pending':1}
    with pytest.raises(ValueError,match='different frozen roster'):
        State(tmp_path,['A'])
    state.db.close()


def test_generation_specific_cloak_receipts_and_lock(tmp_path):
    state = State(tmp_path,['A'])
    state.target_status('A','ready',epoch_sha256='h',generation='new',receipt=receipt(generation='new',epoch='h'))
    state.cloak_status('A','old','cloaked',{'job_id':'old','computational_success':True})
    state.cloak_status('A','new','cloaking',{'job_id':'new','epoch_sha256':'h','manifest_sha256':'manifest'})
    state.export(tmp_path,['epoch_astrometry'])
    assert 'A,1,0,cloaking,new,new' in (tmp_path/'targets_cloaking_cloaked.csv').read_text()
    with pytest.raises(ValueError,match='cannot be downgraded'):
        state.cloak_status('A','old','failed',{})
    with cycle_lock(tmp_path):
        with pytest.raises(BlockingIOError):
            with cycle_lock(tmp_path):
                pass


def test_missing_epoch_revokes_current_cloak_credit_but_preserves_history(tmp_path):
    state = State(tmp_path/'state',['A'])
    delivered = receipt()
    state.target_status('A','ready',epoch_sha256='abc',generation='g',receipt=delivered)
    state.cloak_status('A','g','cloaked',{**delivered,'computational_success':True})
    assert state.export(tmp_path,['epoch_astrometry'])['cloak']=={'cloaked':1}
    state.target_status('A','waiting_for_epochs',error='missing epoch')
    summary = state.export(tmp_path,['epoch_astrometry'])
    assert summary['cloak']=={}
    assert summary['cloak_history']=={'cloaked':1}
    assert state.target('A')['generation'] is None
    assert ',0,0,waiting_for_epochs,' in (tmp_path/'targets_cloaking_cloaked.csv').read_text()
    state.db.close()


def test_ready_and_current_cloak_require_matching_verified_input_pins(tmp_path):
    state = State(tmp_path,['A'])
    wrong = {**receipt(), 'epoch_sha256':'wrong'}
    with pytest.raises(ValueError,match='Ready requires'):
        state.target_status('A','ready',epoch_sha256='abc',generation='g',receipt=wrong)
    state.target_status('A','ready',epoch_sha256='abc',generation='g',receipt=receipt())
    with pytest.raises(ValueError,match='input pins'):
        state.cloak_status('A','g','cloaked',{**wrong,'computational_success':True})
    with pytest.raises(ValueError,match='computational success'):
        state.cloak_status('A','g','cloaked',receipt())
    state.cloak_status('A','g','cloaked',{**receipt(),'computational_success':True})
    state.cloak_status('A','g','failed',{**receipt(),'computational_success':False,
                                     'error':'Verified remote report was corrupted'})
    assert state.export(tmp_path,['epoch_astrometry'])['cloak']=={'failed':1}
    state.db.close()


def test_earlier_running_generation_remains_visible_during_new_numerical_processing(tmp_path):
    state=State(tmp_path/'state',['A'])
    delivered=receipt()
    state.target_status('A','ready',epoch_sha256='abc',generation='g',receipt=delivered)
    state.cloak_status('A','g','cloaking',{**delivered,'job_id':'123.sirius'})
    state.target_status('A','processing',epoch_sha256='new-epoch')
    summary=state.export(tmp_path,['epoch_astrometry'])
    assert summary['cloak']=={}
    assert summary['active_cloak_jobs']==1
    assert summary['actively_cloaking_targets']==1
    text=(tmp_path/'targets_cloaking_cloaked.csv').read_text()
    assert 'A,1,0,processing,' in text
    assert '123.sirius,g' in text
    state.db.close()


def test_batch_counts_scheduler_requests_separately_from_systems(tmp_path):
    state=State(tmp_path/'state',['A','B','C'])
    for target,job_id in [('A','123.sirius'),('B','123.sirius'),('C','124.sirius')]:
        delivered=receipt(target=target)
        state.target_status(target,'ready',epoch_sha256='abc',generation='g',receipt=delivered)
        state.cloak_status(target,'g','cloaking',{**delivered,'job_id':job_id,'batch_id':'batch-'+job_id})
    summary=state.export(tmp_path,['epoch_astrometry'])
    assert summary['active_cloak_jobs']==2
    assert summary['active_cloak_systems']==3
    assert summary['actively_cloaking_targets']==3
    state.db.close()


def test_explicit_partial_inventory_preserves_other_products_and_targets(tmp_path):
    state = State(tmp_path, ['A', 'B'])
    state.inventory({'A': {'ap_xp': {'status': 'filed'}, 'epoch_astrometry': {'status': 'filed'}},
                     'B': {'ap_xp': {'status': 'pending'}}})
    state.inventory({'A': {'ap_xp': {'status': 'pending'}}}, replace=False)
    rows = {(r['target'], r['product']): r['status'] for r in state.db.execute('SELECT * FROM products')}
    assert rows == {('A', 'ap_xp'): 'pending', ('A', 'epoch_astrometry'): 'filed', ('B', 'ap_xp'): 'pending'}
    with pytest.raises(ValueError, match='escapes roster'):
        state.inventory({'Unknown': {'ap_xp': {'status': 'filed'}}}, replace=False)
    assert state.db.execute('SELECT COUNT(*) FROM products').fetchone()[0] == 3
    state.inventory({'A': {'ap_xp': {'status': 'filed'}}})
    assert state.db.execute('SELECT COUNT(*) FROM products').fetchone()[0] == 1
    state.db.close()
