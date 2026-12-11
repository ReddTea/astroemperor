"""Review choices must reach acquisition without guessing source components."""
from copy import deepcopy
import pytest
from tools.gaia_manager.review_sync import build


def inputs():
    base={'targets':{'A':{'selected_source_id':None},'Multi':{'selected_source_id':None},
                     'Bright':{'selected_source_id':None},'Excluded':{'selected_source_id':None},
                     'Old':{'selected_source_id':'999'}}}
    records={'A':{'verdict':'USE','dr4_id':'123','id_origin':'candidate'},
        'Multi':{'verdict':'USE','dr4_id':'','id_origin':''},
        'Bright':{'verdict':'USE','dr4_id':'456','id_origin':'candidate'},
        'Excluded':{'verdict':'RULED OUT','dr4_id':'','id_origin':''},
        'Old':{'verdict':'USE','dr4_id':'999','id_origin':'candidate'}}
    decisions={'format':'ReviewID-shared-decisions','version':2,'dataset_id':'fixture',
        'records':{t:{'record':v,'revision':1} for t,v in records.items()}}
    dataset={'dataset_id':'fixture','cases':[{'target':t,'candidates':[{'dr4_id':r['dr4_id'],
        **({'catalogue_table':'gaiadr4.bright_source_astrometry'} if t=='Bright' else {})}]} for t,r in records.items()]}
    return base,decisions,dataset


def test_exact_choice_is_added_and_other_branches_are_not_guessed():
    base,decisions,dataset=inputs();original=deepcopy(base)
    result=build(base,decisions,dataset,{'decisions':{'path':'/p','sha256':'a'*64}})
    assert result['targets']['A']['selected_source_id']=='123'
    assert result['targets']['A']['scientific_identity_accepted'] is False
    assert result['targets']['Multi']['selected_source_id'] is None
    assert result['targets']['Bright']['selected_source_id'] is None
    assert result['targets']['Excluded']['selected_source_id'] is None
    assert result['targets']['Old']['selected_source_id']=='999'
    assert result['identity_review_import']['new_selected_targets']==['A']
    assert result['identity_review_import']['USE_without_unique_main_source']==['Multi']
    assert result['identity_review_import']['special_catalogue_sources'][0]['target']=='Bright'
    assert base==original


def test_mismatched_dataset_and_existing_identity_changes_fail_closed():
    base,decisions,dataset=inputs();decisions['dataset_id']='other'
    with pytest.raises(ValueError,match='dataset'):build(base,decisions,dataset,{})
    decisions['dataset_id']='fixture';decisions['records']['Old']['record']['dr4_id']='777'
    with pytest.raises(ValueError,match='conflicts'):build(base,decisions,dataset,{})


def test_missing_candidate_and_unresolved_tag_do_not_admit():
    base,decisions,dataset=inputs();decisions['records']['A']['record']['dr4_id']='777'
    with pytest.raises(ValueError,match='exact saved candidate'):build(base,decisions,dataset,{})
    decisions['records']['A']['record'].update(dr4_id='123',gdr4_unresolved=True)
    result=build(base,decisions,dataset,{})
    assert result['targets']['A']['selected_source_id'] is None
