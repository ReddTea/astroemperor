"""Ownership and integrity checks for Gaia's persistent download manager."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
import os
import signal
import sys

import pytest


_SPEC = importlib.util.spec_from_file_location("gaia_manager_downloads_tested", Path(__file__).resolve().parents[1] / "tools" / "gaia_manager" / "downloads.py")
downloads = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(downloads)


def test_partition_deduplicates_aliases_and_excludes_completed_pairs():
    mapping = {"Alpha": "123", "AlphaAlias": "123", "Beta": "456", "Unresolved": None}
    complete = {("123", "epoch_astrometry"), ("456", "ap_xp")}
    result = downloads.plan_assignments(mapping, complete)
    rows = [row for tasks in result["assignments"].values() for row in tasks]
    pairs = [(row["source_id"], row["product"]) for row in rows]
    assert len(pairs) == len(set(pairs)) == 28
    assert not set(pairs) & complete
    assert all(row["targets"] == ["Alpha", "AlphaAlias"] for row in rows if row["source_id"] == "123")
    assert result == downloads.plan_assignments(dict(reversed(list(mapping.items()))), complete)


def test_existing_live_ownership_is_not_reassigned():
    result = downloads.plan_assignments({"Alpha": "123"}, existing_owners={"123:epoch_astrometry": "predator"})
    assert any(row["source_id"] == "123" and row["product"] == "epoch_astrometry" for row in result["assignments"]["predator"])
    with pytest.raises(ValueError, match="live owner"):
        downloads.plan_assignments({"Alpha": "123"}, hosts=("local",), existing_owners={"123:epoch_astrometry": "predator"})


@pytest.mark.parametrize("bad", [123, 123.0, "123.0", "1e10", "0123", "0", "-2", str(2**63)])
def test_inexact_source_identifiers_are_rejected(bad):
    with pytest.raises(ValueError):
        downloads.plan_assignments({"Target": bad})


def test_archive_closure_keeps_original_bytes_and_detects_changes(tmp_path):
    source = tmp_path / "original.zip"
    source.write_bytes(b"untouched original response")
    config = {"archive_root": str(tmp_path / "archive")}
    pin = downloads._archive_object(config, source)
    assert Path(pin["path"]).suffix == ".zip"
    assert Path(pin["path"]).is_relative_to(tmp_path / "archive")
    assert Path(pin["path"]).read_bytes() == source.read_bytes()
    source.write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="checksum"):
        downloads._archive_object(config, source, pin["sha256"])


def test_archived_votable_uses_the_actual_scientific_loader(tmp_path):
    table_module = pytest.importorskip("astropy.table")
    numpy = pytest.importorskip("numpy")
    from astroemperor.astrometry.joint_gaia import load_gaia_dr4

    table = table_module.Table({"source_id": [123], "transit_id": [51726035219400196],
        "ra0": [198.0], "dec0": [17.5], "obs_time_tcb": [[201509206066116322]],
        "obs_time_bary_corr": [0.0], "scan_pos_angle": [[45.0]],
        "parallax_factor_al": [0.4], "centroid_pos_al": [[14.0]],
        "centroid_pos_error_al": [[0.2]], "used_by_agis_al": [[True]]})
    source = tmp_path / "original.vot"
    table.write(source, format="votable", tabledata_format="binary2")
    archived = downloads._archive_object({"archive_root": str(tmp_path / "archive")}, source)
    expected = load_gaia_dr4(source, expected_source_id="123")
    actual = load_gaia_dr4(archived["path"], expected_source_id="123")
    assert actual.provenance["input_format"] == "votable"
    numpy.testing.assert_array_equal(actual.observed, expected.observed)
    numpy.testing.assert_array_equal(actual.times, expected.times)


def test_worker_relative_paths_cannot_escape_spool(tmp_path):
    with pytest.raises(ValueError, match="escaped"):
        downloads._localize({"path": "../outside", "sha256": "a" * 64}, tmp_path / "spool")


def _campaign(tmp_path):
    plan = tmp_path / "plan.json"
    downloads.atomic(plan, {"target_count": 1, "target_order": ["Alpha"],
        "targets": {"Alpha": {"selected_source_id": "123"}},
        "requested_tables": [p for p in downloads.PRODUCTS if p not in downloads.EPOCHS],
        "requested_epoch_products": [p.upper() for p in downloads.EPOCHS]})
    archive = tmp_path / "archive"
    archive.mkdir()
    return {"campaign_plan": str(plan), "archive_root": str(archive), "state_root": str(archive / "_manager")}


def test_incremental_spool_filter_skips_unrequested_pairs_without_relaxing_validation(tmp_path,monkeypatch):
    config=_campaign(tmp_path);spool=tmp_path/'spool'
    downloads.atomic(spool/'status.json',{'done':{
        '123:epoch_astrometry':{'artifact':{}},
        '456:epoch_astrometry':{'artifact':{'invalid':'unrequested payload'}}}})
    monkeypatch.setattr(downloads,'_runtime',lambda config:SimpleNamespace())
    calls=[]
    def rejected(config,publisher,artifact,sid,product,cache):
        calls.append(sid);raise ValueError('retained native proof rejected')
    monkeypatch.setattr(downloads,'_validated_native',rejected)
    result=downloads.file_worker_spool(config,spool,source_products={('123','epoch_astrometry')})
    assert calls==['123'] and result['filed']==0
    assert [issue['key'] for issue in result['issues']]==['123:epoch_astrometry']
    assert 'retained native proof rejected' in result['issues'][0]['reason']
    calls.clear()
    assert downloads.file_worker_spool(config,spool,source_products=set())=={'filed':0,'issues':[]}
    assert calls==[]
    with pytest.raises(ValueError,match='unknown product'):
        downloads.file_worker_spool(config,spool,source_products={('123','unknown')})


@pytest.mark.parametrize("failure", ["subprocess", "timeout", "native_publisher", "catalogue_publisher"])
def test_legacy_refresh_failure_does_not_block_independent_worker_filing(tmp_path, monkeypatch, failure):
    config = _campaign(tmp_path)
    config.update(publication_root=str(tmp_path / "publication"), python=sys.executable)
    calls = []
    monkeypatch.setattr(downloads, "file_worker_downloads", lambda *a: calls.append("workers") or {"filed": 2, "issues": []})
    monkeypatch.setattr(downloads, "file_native_sidecars", lambda *a: {"native_filed": 0, "issues": []})
    monkeypatch.setattr(downloads, "file_catalogue_contexts", lambda *a: {"catalogue_filed": 0, "issues": []})

    def run(*args, **kwargs):
        calls.append("legacy")
        if failure == "timeout":
            raise downloads.subprocess.TimeoutExpired("inventory", 1800)
        return SimpleNamespace(returncode=1 if failure == "subprocess" else 0)

    def native(*args):
        if failure == "native_publisher":
            raise ValueError("native evidence rejected")

    def catalogue(*args):
        if failure == "catalogue_publisher":
            raise ValueError("catalogue evidence rejected")

    monkeypatch.setattr(downloads.subprocess, "run", run)
    monkeypatch.setattr(downloads, "publish_native_inventory", native)
    monkeypatch.setattr(downloads, "_module", lambda *a: SimpleNamespace(Publisher=lambda *a: SimpleNamespace(run=lambda: catalogue())))
    result = downloads.file_existing_downloads(config, collect=False)
    assert calls[-1] == "workers"
    assert result["worker_filed"] == 2
    assert result["legacy_refresh"]["status"] == "failed"
    expected = "legacy_catalogue_refresh" if failure == "catalogue_publisher" else "legacy_native_refresh"
    assert [issue["stage"] for issue in result["issues"]] == [expected]
    assert json.loads((Path(config["state_root"]) / "filing-current.json").read_text())["worker_filed"] == 2


@pytest.mark.parametrize('failure',['native','catalogues'])
def test_legacy_adoption_failure_still_runs_live_worker_filing_last(tmp_path,monkeypatch,failure):
    config=_campaign(tmp_path);config['publication_root']=str(tmp_path/'publication')
    calls=[]
    def native(*args):
        calls.append('native')
        if failure=='native':raise FileNotFoundError('legacy runtime source unavailable')
        return {'native_filed':1,'issues':[]}
    def catalogues(*args):
        calls.append('catalogues')
        if failure=='catalogues':raise ValueError('legacy manifest checksum differs')
        return {'catalogue_filed':1,'issues':[]}
    monkeypatch.setattr(downloads,'file_native_sidecars',native)
    monkeypatch.setattr(downloads,'file_catalogue_contexts',catalogues)
    monkeypatch.setattr(downloads,'file_worker_downloads',lambda *args:calls.append('workers') or {'filed':2,'issues':[]})
    result=downloads.file_existing_downloads(config,refresh=False)
    assert calls==['native','catalogues','workers']
    assert result['worker_filed']==2
    assert result['native_filed']==(0 if failure=='native' else 1)
    assert result['catalogue_filed']==(0 if failure=='catalogues' else 1)
    stage='legacy_native_adoption' if failure=='native' else 'legacy_catalogue_adoption'
    assert [issue['stage'] for issue in result['issues']]==[stage]


def test_live_aip_records_win_after_legacy_adoption_and_before_review_fanout(tmp_path,monkeypatch):
    from tools.gaia_manager import acquisition,review_sync
    config=_campaign(tmp_path);config.update(publication_root=str(tmp_path/'publication'),
        reviewid_decisions='/unused/decisions',candidate_acquisition_plan='/unused/candidates')
    source=Path(config['archive_root'])/'retained.vot';source.write_bytes(b'verified retained source bytes')
    pin=downloads._pin(source);calls=[]
    def record(product,provider):
        row={'target':'Alpha','source_id':'123','product':product,'status':'filed','with_data':True,
             **pin,'receipt_provider':provider}
        if provider=='gaia_aip':row['acquisition_binding']={'target':'Alpha','source_id':'123','provisional':False}
        downloads._write_record(config,row)
    def native(*args):
        calls.append('native');record('epoch_astrometry','esa')
        return {'native_filed':1,'issues':[]}
    def catalogues(*args):
        calls.append('catalogues');record('ap_xp','esa')
        return {'catalogue_filed':1,'issues':[]}
    def workers(*args):
        calls.append('workers')
        for product in ('epoch_astrometry','ap_xp'):record(product,'gaia_aip')
        return {'filed':2,'issues':[]}
    monkeypatch.setattr(downloads,'file_native_sidecars',native)
    monkeypatch.setattr(downloads,'file_catalogue_contexts',catalogues)
    monkeypatch.setattr(downloads,'file_worker_downloads',workers)
    monkeypatch.setattr(review_sync,'file_selected_candidates',lambda *args:calls.append('reviewed') or {'filed':0,'issues':[]})
    monkeypatch.setattr(acquisition,'file_retained_candidates',lambda *args:calls.append('retained') or {'filed':0,'issues':[]})
    result=downloads.file_existing_downloads(config,refresh=False)
    assert calls==['native','catalogues','workers','reviewed','retained']
    assert result['worker_filed']==2
    for product in ('epoch_astrometry','ap_xp'):
        latest=downloads.read(downloads._record_path(config,'Alpha',product))
        assert latest['receipt_provider']=='gaia_aip'
        assert latest['acquisition_binding']['target']=='Alpha'


def test_native_file_is_not_complete_without_matching_archived_bytes(tmp_path, monkeypatch):
    config = _campaign(tmp_path)
    native = Path(config["archive_root"]) / "Alpha" / "Alpha_gdr4.vot"
    native.parent.mkdir()
    native.write_bytes(b"native epoch bytes")
    downloads._write_record(config, {"target": "Alpha", "source_id": "123", "product": "epoch_astrometry", "status": "filed",
        "path": str(native), "sha256": downloads.digest(native.read_bytes()), "with_data": True, "artifact": {}})
    monkeypatch.setattr(downloads, "_runtime", lambda config: SimpleNamespace(validate_artifact=lambda *a: {"native_validation": {"validation_status": "verified_raw_contract"}}))
    monkeypatch.setattr(downloads, "_validated_native", lambda *a: {"native_validation": {"validation_status": "verified_raw_contract"}})
    assert downloads.audit_filed(config)["targets"]["Alpha"]["epoch_astrometry"]["status"] == "filed"
    native.write_bytes(b"changed bytes")
    result = downloads.audit_filed(config)
    assert result["targets"]["Alpha"]["epoch_astrometry"]["status"] == "pending"
    assert result["issues"][0]["error_class"] == "ValueError"


def test_partial_audit_keeps_full_campaign_contract_and_checks_only_requested_products(tmp_path, monkeypatch):
    config = _campaign(tmp_path)
    monkeypatch.setattr(downloads, '_runtime', lambda *a: None)
    result = downloads.audit_filed(config, products=('gaia_source', 'all_source_photometry'), include_candidates=False)
    assert set(result['targets']['Alpha']) == {'gaia_source', 'all_source_photometry'}
    assert set(result['products']) == {'gaia_source', 'all_source_photometry'}
    assert result['issues'] == []
    for bad in [(), ('gaia_source', 'gaia_source'), ('not_a_product',)]:
        with pytest.raises(ValueError, match='Audit products'):
            downloads.audit_filed(config, products=bad)


def test_record_with_wrong_identity_never_counts_as_filed(tmp_path, monkeypatch):
    config = _campaign(tmp_path)
    downloads._write_record(config, {"target": "Alpha", "source_id": "999", "product": "ap_xp", "status": "queried_empty"})
    monkeypatch.setattr(downloads, "_runtime", lambda config: None)
    result = downloads.audit_filed(config)
    assert result["targets"]["Alpha"]["ap_xp"]["status"] == "pending"
    assert "differs" in result["issues"][0]["reason"]


def test_persistent_native_cache_rehashes_evidence_and_binds_loader_suffix(tmp_path):
    config = {"state_root": str(tmp_path / "state")}
    source, meta, bundle, evidence = [tmp_path / name for name in ("source.vot", "metadata.json", "original.zip", "identity.json")]
    for path in (source, meta, bundle, evidence):
        path.write_bytes(path.name.encode())
    artifact = {"source": downloads._pin(source), "metadata": downloads._pin(meta), "raw_zip": downloads._pin(bundle),
                "evidence_pins": [downloads._pin(evidence)], "exact_request_source_ids": ["123"], "archive_member": "original.xml"}
    calls = []

    def validate(artifact, sid, product, cache):
        calls.append(artifact["source"]["path"])
        return {"native_validation": {"source_id": sid, "product": product, "validation_status": "verified_raw_contract",
                "raw_sha256": artifact["source"]["sha256"]}, "archive_member": "original.xml", "request_coverage_scope": "request_exact_ids",
                "decoder": {"status": "passed", "source_id": sid}}

    publisher = SimpleNamespace(__file__=str(Path(__file__)), _code_pins=lambda: [], validate_artifact=validate)
    downloads._begin_native_pass()
    first = downloads._validated_native(config, publisher, artifact, "123", "EPOCH_ASTROMETRY", {})
    downloads._begin_native_pass()
    second = downloads._validated_native(config, publisher, artifact, "123", "EPOCH_ASTROMETRY", {})
    assert not first["validation_cache"]["reused"]
    assert second["validation_cache"]["reused"] and len(calls) == 1
    relocated = tmp_path / "retained-copy.vot"
    relocated.write_bytes(source.read_bytes())
    copied_artifact = dict(artifact, source=downloads._pin(relocated))
    downloads._begin_native_pass()
    copied = downloads._validated_native(config, publisher, copied_artifact, "123", "EPOCH_ASTROMETRY", {})
    assert copied["validation_cache"]["reused"] and len(calls) == 1
    different_suffix = tmp_path / "payload"
    different_suffix.write_bytes(source.read_bytes())
    changed = dict(artifact, source=downloads._pin(different_suffix))
    downloads._begin_native_pass()
    downloads._validated_native(config, publisher, changed, "123", "EPOCH_ASTROMETRY", {})
    assert len(calls) == 2
    evidence.write_bytes(b"corrupt identity evidence")
    downloads._begin_native_pass()
    with pytest.raises(ValueError, match="checksum"):
        downloads._validated_native(config, publisher, artifact, "123", "EPOCH_ASTROMETRY", {})


def test_relationship_selection_does_not_hide_other_valid_products(tmp_path, monkeypatch):
    config = _campaign(tmp_path)
    root = Path(config["archive_root"])
    context = root / "context.json"
    downloads.atomic(context, {"target": "Alpha", "selected_source_id": "123", "products": {
        "dr3_neighbourhood": {"checked": True, "with_data": True, "selections": [{"wrong_direction": True}]},
        "gaia_source": {"checked": True, "with_data": False, "selections": [{"wrong_direction": True}, {"rows": []}]}}})
    manifest = root / "manifest.json"
    downloads.atomic(manifest, {"targets": {"Alpha": downloads._pin(context)}})
    downloads.atomic(root / "gaia-catalogues-current.json", {"manifest": downloads._pin(manifest)})
    monkeypatch.setattr(downloads, "_runtime", lambda config: None)

    def validate(config, product, source, selection):
        if selection.get("wrong_direction"):
            raise ValueError("wrong DR3 query direction")
        return bool(selection["rows"])

    monkeypatch.setattr(downloads, "_validate_selection", validate)
    result = downloads.file_catalogue_contexts(config)
    assert result["catalogue_filed"] == 1
    assert not downloads._record_path(config, "Alpha", "dr3_neighbourhood").exists()
    record = downloads.read(downloads._record_path(config, "Alpha", "gaia_source"))
    assert record["status"] == "queried_empty"
    assert record["selections"] == [{"rows": []}]


def _mock_runtime(monkeypatch, archive_class, rows=()):
    package = ModuleType("empress")
    package.__path__ = []
    bulk = ModuleType("empress.gaia_bulk")
    bulk.GaiaArchive = archive_class
    bulk.read_votable = lambda raw: (list(rows), {})
    validation = ModuleType("empress.gaia_epoch_validation")
    validation.validate_epoch_bundle = lambda *args: {}
    package.gaia_bulk = bulk
    monkeypatch.setitem(sys.modules, "empress", package)
    monkeypatch.setitem(sys.modules, "empress.gaia_bulk", bulk)
    monkeypatch.setitem(sys.modules, "empress.gaia_epoch_validation", validation)


def _worker_inputs(tmp_path):
    assignment = tmp_path / "assignment.json"
    downloads.atomic(assignment, {"host": "local", "tasks": [{"source_id": "123", "product": "ap_xp", "targets": ["Alpha"]}]})
    jar = tmp_path / "session.json"
    downloads.atomic(jar, {"cookies": []})
    os.chmod(jar, 0o600)
    return assignment, jar


def test_transport_failure_remains_pending_and_never_becomes_empty(tmp_path, monkeypatch):
    class FailureArchive:
        def __init__(self, root, session, **kwargs):
            self.session = session

        def query(self, *args):
            raise RuntimeError("transport unavailable")

    _mock_runtime(monkeypatch, FailureArchive)
    assignment, jar = _worker_inputs(tmp_path)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        state = downloads.run_assignment(assignment, tmp_path / "spool", jar, run_seconds=3)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert state["done"] == {}
    assert state["remaining_pairs"] == 1
    assert state["last_error_class"] == "RuntimeError"


def test_successful_empty_tap_reply_can_be_filed_without_data(tmp_path, monkeypatch):
    class EmptyArchive:
        def __init__(self, root, session, **kwargs):
            self.root, self.session = root, session

        def query(self, sql, label):
            raw = self.root / "empty.response"
            raw.write_bytes(b"original empty VOTable bytes")
            receipt = self.root / "receipt.json"
            downloads.atomic(receipt, {"http_status": 200, "request": {"url": "https://gea.esac.esa.int/tap-server/tap/sync", "params": {"QUERY": sql}}})
            return [], {"source_snapshot": str(raw), "retrieval_receipt": {"receipt": str(receipt)}}

    _mock_runtime(monkeypatch, EmptyArchive)
    assignment, jar = _worker_inputs(tmp_path)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        state = downloads.run_assignment(assignment, tmp_path / "spool", jar, run_seconds=3)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert state["stage"] == "complete"
    config = _campaign(tmp_path)
    monkeypatch.setattr(downloads, "_runtime", lambda config: None)
    result = downloads.file_worker_spool(config, tmp_path / "spool")
    assert result == {"filed": 1, "issues": []}
    audit = downloads.audit_filed(config)
    assert audit["targets"]["Alpha"]["ap_xp"]["status"] == "queried_empty"
    assert audit["targets"]["Alpha"]["ap_xp"]["with_data"] is False


def test_failed_astrometry_does_not_starve_successful_tap(tmp_path, monkeypatch):
    requested = []

    class MixedArchive:
        def __init__(self, root, session, **kwargs):
            self.root, self.session = root, session

        def epochs(self, ids, product):
            requested.append(product)
            raise RuntimeError("backend unavailable")

        def query(self, sql, label):
            requested.append(label)
            raw = self.root / "empty.response"
            raw.write_bytes(b"original successful empty VOTable")
            receipt = self.root / "receipt.json"
            downloads.atomic(receipt, {"http_status": 200, "request": {"url": "https://gea.esac.esa.int/tap-server/tap/sync", "params": {"QUERY": sql}}})
            return [], {"source_snapshot": str(raw), "retrieval_receipt": {"receipt": str(receipt)}}

    _mock_runtime(monkeypatch, MixedArchive)
    assignment, jar = _worker_inputs(tmp_path)
    incoming = downloads.read(assignment)
    incoming["tasks"].insert(0, {"source_id": "123", "product": "epoch_astrometry", "targets": ["Alpha"]})
    downloads.atomic(assignment, incoming)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        state = downloads.run_assignment(assignment, tmp_path / "spool", jar, run_seconds=3)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert requested == ["EPOCH_ASTROMETRY", "ap_xp"]
    assert "123:ap_xp" in state["done"]
    assert "123:epoch_astrometry" not in state["done"]


def test_aip_pending_keeps_exact_batch_without_attempts_or_esa_auth(tmp_path, monkeypatch):
    """Pending UWS work survives worker lifetimes and other products progress."""
    calls=[]
    class Pending(RuntimeError):
        provider_pending=True
        phase='QUEUED'
    class Provider:
        def __init__(self,root,token_file,**kwargs):
            self.root=root;root.mkdir(parents=True,exist_ok=True)
            self.session=SimpleNamespace(close=lambda:None)
        def epochs(self,ids,product):
            calls.append(tuple(ids));raise Pending()
        def query(self,sql,label):
            raw=self.root/'empty.response';raw.write_bytes(b'original AIP empty VOTable')
            creation=self.root/'create.json'
            downloads.atomic(creation,{'http_status':303,'request':{'method':'POST',
                'url':'https://gaia.aip.de/tap/async','params':{'QUERY':sql}}})
            receipt=self.root/'result.receipt.json'
            downloads.atomic(receipt,{'http_status':200,'request':{'method':'GET',
                'url':'https://gaia.aip.de/tap/async/test/results/result'}})
            return [],{'source_snapshot':str(raw),'retrieval_receipt':{'receipt':str(receipt)},
                'async_job':{'creation':{'receipt':str(creation)}}}
    class ForbiddenESA:
        def __init__(self,*args,**kwargs):
            raise AssertionError('AIP worker attempted ESA authentication')
    _mock_runtime(monkeypatch,ForbiddenESA)
    monkeypatch.setitem(sys.modules,'aip',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_catalogue',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_validation',SimpleNamespace(begin_validation_pass=lambda:None,ensure_contract=lambda root: {},prepare_delivery=None))
    monkeypatch.setitem(sys.modules,'aip_delivery',SimpleNamespace(prepare_delivery=None))
    assignment,jar=_worker_inputs(tmp_path)
    payload=downloads.read(assignment)
    payload.update(provider='gaia_aip',aip_token_file='/private/never-read-in-test',epoch_batch_size=100)
    payload['tasks']=[{'source_id':str(sid),'product':'epoch_astrometry','targets':['Alpha']} for sid in (123,456,789)]+payload['tasks']
    downloads.atomic(assignment,payload)
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        state=downloads.run_assignment(assignment,tmp_path/'spool',jar,run_seconds=3)
        assert state['attempts']=={}
        assert calls==[('123','456','789')]
        assert '123:ap_xp' in state['done']
        assert state['provider_pending']['epoch_astrometry']['source_ids']==['123','456','789']
        state['retry_at']={};downloads.atomic(tmp_path/'spool/status.json',state)
        downloads.run_assignment(assignment,tmp_path/'spool',jar,run_seconds=3)
        assert calls==[('123','456','789')]*2
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


@pytest.mark.parametrize('has_pending',[False,True])
def test_provider_switch_isolates_legacy_backoff_and_preserves_pending_exact_ids(tmp_path,monkeypatch,has_pending):
    calls=[]
    class Pending(RuntimeError):
        provider_pending=True
        phase='QUEUED'
    class Provider:
        def __init__(self,root,token_file,**kwargs):
            self.session=SimpleNamespace(close=lambda:None)
        def query(self,sql,label):
            calls.append(sql.split(' IN (',1)[1].split(')',1)[0].split(','))
            # Leave the actual worker after this one admitted request, without
            # any waiting or external I/O. Its exact pending checkpoint is saved.
            assignment.write_bytes(assignment.read_bytes()+b' ')
            raise Pending()
    class ForbiddenESA:
        def __init__(self,*args,**kwargs):raise AssertionError('ESA authentication during AIP admission')
    _mock_runtime(monkeypatch,ForbiddenESA)
    monkeypatch.setitem(sys.modules,'aip',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_catalogue',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_validation',SimpleNamespace(begin_validation_pass=lambda:None,ensure_contract=lambda root:{},prepare_delivery=None))
    monkeypatch.setitem(sys.modules,'aip_delivery',SimpleNamespace(prepare_delivery=None))
    assignment,jar=_worker_inputs(tmp_path);payload=downloads.read(assignment)
    ids=[str(sid) for sid in range(2,102)]
    payload.update(provider='gaia_aip',aip_token_file='/private/never-read',epoch_batch_size=100,
                   tasks=[{'source_id':sid,'product':'epoch_astrometry','targets':['Alpha']} for sid in ids])
    downloads.atomic(assignment,payload)
    old_attempts={sid+':epoch_astrometry':7 for sid in ids}
    old_retry={key:4102444800 for key in old_attempts}
    done={'999:ap_xp':{'retained_source_fact':'unrelated existing success'}}
    pending={'epoch_astrometry':{'keys':[sid+':epoch_astrometry' for sid in ('1','2','3')],
                                  'source_ids':['1','2','3'],'started_utc':'original'}} if has_pending else {}
    spool=tmp_path/'spool'
    downloads.atomic(spool/'status.json',{'done':done,'attempts':old_attempts,'retry_at':old_retry,
                                         'provider_pending':pending})
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        state=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        expected=['1','2','3'] if has_pending else ids
        assert calls==[expected]  # 100 fresh IDs; no ESA-derived batch shrinking.
        assert state['provider']=='gaia_aip' and state['attempts']=={}
        assert state['done']==done
        assert state['provider_pending']['epoch_astrometry']['source_ids']==expected
        assert state['provider_retries']['esa']=={'attempts':old_attempts,'retry_at':old_retry}
        aip_retry=dict(state['retry_at'])
        # Expiry exits before authentication/requests, after provider selection.
        payload.update(provider='esa',expires_utc='2000-01-01T00:00:00+00:00')
        downloads.atomic(assignment,payload)
        restored=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        assert restored['attempts']==old_attempts and restored['retry_at']==old_retry
        assert restored['done']==done and restored['provider_pending']==state['provider_pending']
        payload['provider']='gaia_aip';downloads.atomic(assignment,payload)
        again=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        assert again['attempts']=={} and again['retry_at']==aip_retry
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


def test_uncertain_aip_submission_keeps_reservation_and_allows_unrelated_ids(tmp_path,monkeypatch):
    calls=[]
    class Unknown(RuntimeError):
        provider_pending=True
        phase='UNKNOWN'
    class Queued(RuntimeError):
        provider_pending=True
        phase='QUEUED'
    class Provider:
        def __init__(self,root,token_file,**kwargs):
            self.session=SimpleNamespace(close=lambda:None)
        def query(self,sql,label):
            ids=sql.split(' IN (',1)[1].split(')',1)[0].split(',');calls.append(ids)
            if ids==['123']:
                raise Unknown('uws_submission_outcome_unknown')
            assignment.write_bytes(assignment.read_bytes()+b' ')
            raise Queued('uws_job_pending_saved_for_resume')
    _mock_runtime(monkeypatch,SimpleNamespace())
    monkeypatch.setitem(sys.modules,'aip',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_catalogue',SimpleNamespace(AIPArchive=Provider))
    monkeypatch.setitem(sys.modules,'aip_validation',SimpleNamespace(begin_validation_pass=lambda:None,ensure_contract=lambda root:{}))
    monkeypatch.setitem(sys.modules,'aip_delivery',SimpleNamespace(prepare_delivery=None))
    assignment,jar=_worker_inputs(tmp_path);payload=downloads.read(assignment)
    payload.update(provider='gaia_aip',aip_token_file='/private/never-read',epoch_batch_size=100,
        tasks=[{'source_id':sid,'product':'epoch_astrometry','targets':['Alpha']} for sid in ['123','456','789']])
    downloads.atomic(assignment,payload);spool=tmp_path/'spool'
    batch={'keys':['123:epoch_astrometry'],'source_ids':['123'],'started_utc':'original'}
    downloads.atomic(spool/'status.json',{'provider':'gaia_aip','done':{},'attempts':{},'retry_at':{},
        'provider_pending':{'epoch_astrometry':batch}})
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        result=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        assert calls==[['123'],['456','789']]
        assert result['attempts']=={} and result['done']=={}
        parked=result['provider_deferred']['epoch_astrometry'][0]
        assert {key:value for key,value in parked.items() if key!='next_poll'}==batch
        assert result['provider_pending']['epoch_astrometry']['source_ids']==['456','789']
        # On restart, the active exact batch resumes while123 stays reserved.
        payload=downloads.read(assignment);downloads.atomic(assignment,payload)
        result['retry_at']={};downloads.atomic(spool/'status.json',result)
        again=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        assert calls[-1]==['456','789'] and calls.count(['123'])==1
        assert again['provider_deferred']['epoch_astrometry'][0]['source_ids']==['123']
        # Once due, the parked request resumes its ORIGINAL IDs.
        again['provider_pending']={};again['provider_deferred']['epoch_astrometry'][0]['next_poll']=0
        again['retry_at']={};downloads.atomic(spool/'status.json',again)
        final=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
        assert calls[-2:]==[['123'],['456','789']]
        assert final['provider_deferred']['epoch_astrometry'][0]['source_ids']==['123']
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


def test_large_shared_context_is_hashed_once_per_pass_and_tampering_is_detected(tmp_path,monkeypatch):
    path=tmp_path/'worker-snapshot.json';path.write_bytes(b'unchanged original worker evidence')
    pin=downloads._pin(path);original=downloads._pin;calls=[]
    def count(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(downloads,'_pin',count)
    downloads._begin_native_pass()
    downloads._check_retained_pin(pin,tmp_path)
    downloads._check_retained_pin(pin,tmp_path)
    assert len(calls)==1
    downloads._begin_native_pass();downloads._check_retained_pin(pin,tmp_path)
    assert len(calls)==2
    path.write_bytes(b'changed original worker evidence')
    with pytest.raises(ValueError,match='checksum'):
        downloads._check_retained_pin(pin,tmp_path)
    with pytest.raises(ValueError,match='escapes'):
        downloads._check_retained_pin(pin,tmp_path/'different-root')


def test_old_failure_does_not_shrink_fresh_batches_and_retry_cohort_gets_a_turn(tmp_path, monkeypatch):
    """One repeatedly failing source cannot serialize all untouched sources."""
    calls=[]
    class EmptyArchive:
        def __init__(self,root,session,**kwargs):self.root,self.session=root,session
        def query(self,sql,label):
            ids=sql.split('IN (',1)[1].split(')',1)[0].split(',');calls.append(ids)
            raw=self.root/'empty.response';raw.write_bytes(b'original empty VOTable')
            receipt=self.root/'receipt.json'
            downloads.atomic(receipt,{'http_status':200,'request':{
                'url':'https://gea.esac.esa.int/tap-server/tap/sync','params':{'QUERY':sql}}})
            return [],{'source_snapshot':str(raw),'retrieval_receipt':{'receipt':str(receipt)}}
    _mock_runtime(monkeypatch,EmptyArchive)
    assignment,jar=_worker_inputs(tmp_path)
    old='123';fresh=[str(value) for value in range(1000,1129)]
    payload=downloads.read(assignment)
    payload['tasks']=[{'source_id':sid,'product':'ap_xp','targets':['Alpha']} for sid in [old,*fresh]]
    downloads.atomic(assignment,payload)
    spool=tmp_path/'spool'
    downloads.atomic(spool/'status.json',{'done':{},'attempts':{old+':ap_xp':20},'retry_at':{}})
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:state=downloads.run_assignment(assignment,spool,jar,run_seconds=3)
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)
    assert calls==[fresh[:128],[old],fresh[128:]]
    assert state['stage']=='complete' and len(state['done'])==130
