"""Selected-source retries and provisional acquisition make bounded progress."""
from copy import deepcopy
import pytest

from tools.gaia_manager.download_order import select_batch


def fixture(spec):
    todo={sid+':epoch_astrometry':{'source_id':sid,'product':'epoch_astrometry',
          'targets':['Target'+sid],'has_provisional_associations':provisional}
          for sid,count,provisional in spec}
    attempts={sid+':epoch_astrometry':count for sid,count,provisional in spec}
    return list(todo),todo,attempts


def test_selected_old_failure_preempts_fresh_provisional_and_flag_is_not_identity():
    keys,todo,attempts=fixture([('123',13,True),('456',0,False)])
    before=deepcopy((keys,todo,attempts))
    selected,count,cursor=select_batch(keys,todo,attempts,['123'],None,100)
    assert selected==['123:epoch_astrometry'] and count==13
    assert cursor['last_tier']=='preferred'
    assert (keys,todo,attempts)==before


def test_preferred_priority_activation_does_not_inherit_old_provisional_cohort():
    keys,todo,attempts=fixture([('123',0,False),('456',8,False),('789',0,True)])
    selected,count,cursor=select_batch(keys,todo,attempts,['123','456'],7,100)
    assert selected==['123:epoch_astrometry'] and count==0
    keys=[key for key in keys if key not in selected]
    selected,count,cursor=select_batch(keys,todo,attempts,['123','456'],cursor,100)
    assert selected==['456:epoch_astrometry'] and count==8


def test_fresh_selected_batch_is_not_shrunk_by_another_selected_cohort():
    spec=[('123',20,False)]+[(str(n),0,False) for n in range(1000,1129)]+[('9999',0,True)]
    keys,todo,attempts=fixture(spec);preferred=[sid for sid,count,flag in spec if not flag]
    selected,count,cursor=select_batch(keys,todo,attempts,preferred,None,100)
    assert len(selected)==100 and count==0
    keys=[key for key in keys if key not in selected]
    selected,count,cursor=select_batch(keys,todo,attempts,preferred,cursor,100)
    assert len(selected)==29 and count==0
    keys=[key for key in keys if key not in selected]
    selected,count,cursor=select_batch(keys,todo,attempts,preferred,cursor,100)
    assert selected==['123:epoch_astrometry'] and count==20


def test_preferred_fresh_throughput_keeps_both_retry_counts_fair():
    keys,todo,attempts=fixture([('123',0,False),('456',3,False),('789',18,False)])
    cursor=None;counts=[]
    for turn in range(15):
        selected,count,cursor=select_batch(keys,todo,attempts,['123','456','789'],cursor,100)
        counts.append(count)
    assert counts==[0,0,0,0,3,0,0,0,0,18,0,0,0,0,3]


def test_continuously_eligible_provisional_cohorts_get_a_bounded_turn():
    keys,todo,attempts=fixture([('123',1,False),('456',7,False),('789',0,True),('999',2,True)])
    cursor=None;tiers=[];counts=[]
    for turn in range(10):
        selected,count,cursor=select_batch(keys,todo,attempts,['123','456'],cursor,100)
        tiers.append(cursor['last_tier']);counts.append(count)
    assert tiers==['preferred']*4+['other']+['preferred']*4+['other']
    assert counts[:5]==[1,7,1,7,0]
    assert counts[-1]==2  # Candidate retry rotation has its own history.


def test_backed_off_selected_sources_do_not_block_other_eligible_work():
    keys,todo,attempts=fixture([('123',18,False),('456',0,True)])
    selected,count,cursor=select_batch(['456:epoch_astrometry'],todo,attempts,['123'],None,100)
    assert selected==['456:epoch_astrometry'] and count==0
    assert cursor['last_tier']=='other'


def test_unconfigured_assignments_keep_legacy_cohort_rotation_and_integer_cursor():
    keys,todo,attempts=fixture([('123',13,False),('456',0,True)])
    selected,count,cursor=select_batch(keys,todo,attempts,None,None,100)
    assert (selected,count,cursor)==(['456:epoch_astrometry'],0,0)
    assert select_batch(keys,todo,attempts,None,cursor,100)==(['123:epoch_astrometry'],13,13)


@pytest.mark.parametrize('source',[123,'0123','123.0','0',str(2**63)])
def test_preferred_ids_require_exact_positive_int64_strings(source):
    keys,todo,attempts=fixture([('123',0,False)])
    with pytest.raises(ValueError):select_batch(keys,todo,attempts,[source],None,100)


@pytest.mark.parametrize('count',[True,-1,1.5,'2'])
def test_attempt_counts_are_not_coerced(count):
    keys,todo,attempts=fixture([('123',0,False)]);attempts[keys[0]]=count
    with pytest.raises(ValueError):select_batch(keys,todo,attempts,['123'],None,100)


def test_duplicate_or_mismatched_keys_and_mixed_products_are_rejected():
    keys,todo,attempts=fixture([('123',0,False)])
    with pytest.raises(ValueError):select_batch(keys*2,todo,attempts,['123'],None,100)
    todo[keys[0]]['source_id']='456'
    with pytest.raises(ValueError):select_batch(keys,todo,attempts,['123'],None,100)
    keys,todo,attempts=fixture([('123',0,False)])
    extra='123:epoch_photometry';keys.append(extra);todo[extra]={'source_id':'123','product':'epoch_photometry'}
    with pytest.raises(ValueError,match='one product'):select_batch(keys,todo,attempts,['123'],None,100)


@pytest.mark.parametrize('size',[True,0,1001,128.0])
def test_batch_size_is_finite_and_not_coerced(size):
    keys,todo,attempts=fixture([('123',0,False)])
    with pytest.raises(ValueError):select_batch(keys,todo,attempts,['123'],None,size)


def test_module_is_self_contained_for_standalone_remote_worker():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('download_order_standalone',Path(__file__).resolve().parents[1]/'tools/gaia_manager/download_order.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    keys,todo,attempts=fixture([('123',0,False)])
    assert module.select_batch(keys,todo,attempts,['123'],None,100)[0]==keys
