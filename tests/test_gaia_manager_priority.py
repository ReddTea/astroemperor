"""Priority affects acquisition order only, preserving every source/product owner."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from tools.gaia_manager import acquisition, jobs, priority


def enable(tmp_path):
    config = {'state_root': str(tmp_path/'state')}
    reviews = tmp_path/'reviews'
    (reviews/'records').mkdir(parents=True)
    jobs.write_json(Path(config['state_root'])/'download-priority.json', {
        'schema': 'gaia-manager-download-priority-v1',
        'policy': 'empress_not_ruled_out_first', 'review_root': str(reviews)})
    return config, reviews


def record(reviews, target, *, flag=False, override=None):
    name = hashlib.sha256(target.encode()).hexdigest()[:20]+'.json'
    jobs.write_json(reviews/'records'/name, {
        'schema': 'empress-data-workspace-memory-v1', 'target': target,
        'review': {'flags': {'rule_out': flag}, 'priority_override': override}})


def task(sid, *targets):
    return dict(source_id=sid, product='epoch_astrometry', targets=list(targets))


def test_live_markers_legacy_priority_and_shared_sources(tmp_path):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    record(reviews, 'Legacy', override=9)
    record(reviews, 'Good')
    rows = [task('1','Ruled'), task('2','Good'), task('3','Legacy'),
            task('4','Missing'), task('5','Ruled','Good')]
    marked = priority.ruled_out_targets(config)
    assert marked == {'Ruled', 'Legacy'}
    assert priority.order_tasks(rows, marked) == [rows[i] for i in [1,3,4,0,2]]
    assert rows[0]['source_id'] == '1'
    record(reviews, 'Ruled', flag=False)
    assert priority.ruled_out_targets(config) == {'Legacy'}


def test_disabled_policy_and_invalid_existing_evidence(tmp_path):
    assert priority.ruled_out_targets({'state_root':str(tmp_path)}) is None
    config, reviews = enable(tmp_path)
    record(reviews, 'A', flag='false')
    with pytest.raises(ValueError, match='Boolean'):
        priority.ruled_out_targets(config)
    record(reviews, 'A')
    path = next((reviews/'records').glob('*.json'))
    path.rename(reviews/'records'/'wrong.json')
    with pytest.raises(ValueError, match='identity'):
        priority.ruled_out_targets(config)


def test_selected_sources_precede_candidates_even_when_ruled_out(tmp_path):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    policy_path = Path(config['state_root'])/'download-priority.json'
    policy = json.loads(policy_path.read_text())
    jobs.write_json(policy_path, dict(policy, selected_sources_first=True))
    # A selected ID can also have provisional associations; the exact ID wins.
    campaign = {'targets': {'Ruled': {'selected_source_id': '1'},
                            'Good': {'selected_source_id': '2'},
                            'Unresolved': {'selected_source_id': None}}}
    rows = [task('3', 'Candidate'), task('1', 'Ruled'), task('4', 'Ruled'),
            dict(task('2', 'Good'), has_provisional_associations=True)]
    selected = priority.selected_sources_first(config, campaign)
    result = priority.order_tasks(rows, priority.ruled_out_targets(config), selected_sources=selected)
    assert [row['source_id'] for row in result] == ['2', '1', '3', '4']
    assert {row['source_id'] for row in result} == {row['source_id'] for row in rows}
    jobs.write_json(policy_path, dict(policy, selected_sources_first='true'))
    with pytest.raises(ValueError, match='Boolean'):
        priority.selected_sources_first(config, campaign)


def test_selected_priority_planning_keeps_owner_and_all_products(tmp_path):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    policy_path = Path(config['state_root'])/'download-priority.json'
    jobs.write_json(policy_path, dict(json.loads(policy_path.read_text()), selected_sources_first=True))
    config['download_hosts'] = {'local': {}, 'sirius': {}}
    campaign = {'targets': {'Ruled': {'selected_source_id': '1'},
                            'Good': {'selected_source_id': '2'}}}
    owners = {sid+':'+p:'local' for sid in ['1','2'] for p in acquisition_plan_products()}
    result = acquisition.plan_assignments(config, campaign=campaign, existing_owners=owners)
    assert [r['source_id'] for r in result['assignments']['local']] == ['2']*15+['1']*15
    assert result['assignments']['sirius'] == []


def test_planning_preserves_all_pairs_and_existing_owners(tmp_path):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    config['download_hosts'] = {'local':{}, 'sirius':{}}
    campaign = {'targets': {'Ruled':{'selected_source_id':'1'},
                            'Good':{'selected_source_id':'2'}}}
    owners = {sid+':'+p:'local' for sid in ['1','2'] for p in acquisition_plan_products()}
    result = acquisition.plan_assignments(config, campaign=campaign, existing_owners=owners)
    rows = result['assignments']['local']
    assert [r['source_id'] for r in rows] == ['2']*15+['1']*15
    assert len({(r['source_id'],r['product']) for r in rows}) == 30
    assert result['assignments']['sirius'] == []


def acquisition_plan_products():
    from tools.gaia_manager.downloads import PRODUCTS
    return PRODUCTS


def test_reorder_only_publishes_both_hosts_without_admitting_or_revoking(tmp_path, monkeypatch):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    state = Path(config['state_root'])
    config.update(candidate_acquisition_plan='/must/not/read', download_hosts={})
    rows = [task('1','Ruled'), task('2','Good')]
    registry = {'assignments': {h:rows for h in ['local','sirius']}, 'pending_pairs':4,
                'central_filed_pairs':123, 'retained_source_products':[['1','epoch_astrometry']]}
    jobs.write_json(state/'assignments.json',registry)
    for host in registry['assignments']:
        root = tmp_path/host
        settings = {'root':str(root),'python':sys.executable}
        if host != 'local': settings['host'] = host
        config['download_hosts'][host] = settings
        assignment = {'host':host, 'tasks':rows, 'provider':'gaia_aip','sentinel':'unchanged'}
        jobs.write_json(state/'download-bundles'/host/'assignment.json',assignment)
        jobs.write_json(root/'assignment.json',assignment)
        jobs.write_json(root/'status.json',{'provider_pending':{'same':'request'},'done':{'saved':True}})
    monkeypatch.setattr(acquisition,'plan_assignments',lambda *a,**k:pytest.fail('must not replan'))
    def remote(argv, **kwargs):
        program = shlex.split(argv[-1])
        return subprocess.run([sys.executable,*program[1:]],input=kwargs['input'],
                              text=True,capture_output=True,check=True).stdout
    monkeypatch.setattr(jobs,'command',remote)
    result = jobs.reprioritize_download_assignments(config)
    assert result['status'] == 'updated'
    assert set(result['revoked_completed_pairs'].values()) == {0}
    assert set(result['added_source_product_pairs'].values()) == {0}
    updated = json.loads((state/'assignments.json').read_text())
    assert updated['central_filed_pairs'] == 123
    for host, settings in config['download_hosts'].items():
        assert updated['assignments'][host] == rows[::-1]
        saved = json.loads((Path(settings['root'])/'assignment.json').read_text())
        assert saved['tasks'] == rows[::-1] and saved['sentinel'] == 'unchanged'
        assert json.loads((Path(settings['root'])/'status.json').read_text()) == {
            'provider_pending':{'same':'request'},'done':{'saved':True}}
    assert jobs.reprioritize_download_assignments(config)['revoked_completed_pairs'] == {}


def test_changed_worker_queue_is_not_overwritten(tmp_path):
    config, reviews = enable(tmp_path)
    record(reviews, 'Ruled', flag=True)
    root = tmp_path/'local'
    config['download_hosts'] = {'local':{'root':str(root)}}
    rows = [task('1','Ruled'),task('2','Good')]
    state = Path(config['state_root'])
    jobs.write_json(state/'assignments.json',{'assignments':{'local':rows}})
    jobs.write_json(state/'download-bundles/local/assignment.json',{'host':'local','tasks':rows})
    jobs.write_json(root/'assignment.json',{'host':'local','tasks':[task('3','Other')]})
    result = jobs.reprioritize_download_assignments(config)
    assert result['status'] == 'partial'
    assert json.loads((root/'assignment.json').read_text())['tasks'] == [task('3','Other')]
    assert json.loads((state/'assignments.json').read_text())['assignments']['local'] == rows
