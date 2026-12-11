"""Secure origin-bound AIP credentials and resumable UWS acquisition."""
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("aip_tested", Path(__file__).resolve().parents[1] / "tools/gaia_manager/aip.py")
aip = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aip)


class Response:
    def __init__(self, raw=b"response", status=200, headers=None):
        self.raw, self.status_code, self.headers = raw, status, headers or {}

    def iter_content(self, size):
        yield self.raw

    def close(self):
        pass


class Session:
    def __init__(self, responses=()):
        self.headers, self.calls, self.responses = {}, [], list(responses)

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        pass


@pytest.fixture
def token(tmp_path):
    path = tmp_path / "token"
    path.write_text("DUMMYTOKEN" * 4)
    os.chmod(path, 0o600)
    return path


@pytest.mark.parametrize("url", ["http://gaia.aip.de/tap", "https://gea.esac.esa.int/data-server/data", "https://gaia.aip.de.evil.test/tap", "https://other.gaia.aip.de/tap", "https://secret@gaia.aip.de/tap"])
def test_token_cannot_leave_exact_official_tls_origin(tmp_path, token, url):
    session = Session()
    archive = aip.AIPArchive(tmp_path / "archive", token, session=session)
    with pytest.raises(aip.AIPUnavailable, match="untrusted_aip_url"):
        archive._request("GET", url)
    assert session.calls == []


def test_token_file_requires_private_mode(tmp_path, token):
    os.chmod(token, 0o644)
    with pytest.raises(aip.AIPUnavailable, match="private"):
        aip.AIPArchive(tmp_path / "archive", token, session=Session())


def test_underlying_production_session_also_refuses_esa_origin(tmp_path, token):
    archive = aip.AIPArchive(tmp_path / "archive", token)
    with pytest.raises(aip.AIPUnavailable, match="untrusted_aip_url"):
        archive.session.get("https://gea.esac.esa.int/data-server/data")
    archive.close()


def test_receipts_omit_auth_and_keep_original_response(tmp_path, token):
    session = Session([Response(b"untouched scientific response")])
    archive = aip.AIPArchive(tmp_path / "archive", token, session=session)
    raw, receipt = archive._request("GET", aip.TAP + "/capabilities")
    assert Path(receipt["path"]).read_bytes() == raw == b"untouched scientific response"
    saved = Path(receipt["receipt"]).read_bytes()
    assert token.read_bytes() not in saved
    assert b"Authorization" not in saved
    assert session.calls[0][2]["allow_redirects"] is False
    archive.close()
    assert "Authorization" not in session.headers


def test_token_reflection_is_not_persisted_in_response_or_receipt(tmp_path, token):
    session = Session([Response(b"server reflected " + token.read_bytes())])
    archive = aip.AIPArchive(tmp_path / "archive", token, session=session)
    with pytest.raises(aip.AIPUnavailable, match="private_token"):
        archive._request("GET", aip.TAP + "/capabilities")
    assert not list(archive.root.glob("raw/*/*.response"))
    for path in archive.root.glob("raw/*/*.json"):
        assert token.read_bytes() not in path.read_bytes()


def test_foreign_redirect_is_rejected_without_forwarding_token(tmp_path, token):
    session = Session([Response(status=303, headers={"Location": "https://gea.esac.esa.int/tap"})])
    archive = aip.AIPArchive(tmp_path / "archive", token, session=session)
    with pytest.raises(aip.AIPUnavailable, match="untrusted_aip_url"):
        archive._request("POST", aip.TAP + "/async", {"QUERY": "SELECT 1"})
    assert len(session.calls) == 1


def test_pending_uws_job_resumes_without_duplicate_submission(tmp_path, token):
    job = aip.TAP + "/async/12345"
    first = Session([Response(status=303, headers={"Location": job}), Response(b"PENDING"), Response(status=303, headers={"Location": job}), Response(b"QUEUED")])
    root = tmp_path / "archive"
    archive = aip.AIPArchive(root, token, session=first)
    params = {"QUERY": "SELECT source_id FROM gaiadr4.all_source_flags WHERE source_id=123"}
    with pytest.raises(aip.AIPPending, match="pending_saved_for_resume") as pending:
        archive._job(aip.TAP + "/async", params, max_wait=.001)
    assert pending.value.pending and pending.value.phase == "QUEUED"
    assert pending.value.job_url == job
    listing = ('<results xmlns:xlink="http://www.w3.org/1999/xlink"><result id="result" xlink:href="' + job + '/results/result"/></results>').encode()
    second = Session([Response(b"COMPLETED"), Response(listing), Response(b"original result")])
    resumed = aip.AIPArchive(root, token, session=second)
    raw, receipt, state = resumed._job(aip.TAP + "/async", params)
    assert raw == b"original result"
    assert all(method == "GET" for method, _, _ in second.calls)
    assert len([c for c in first.calls if c[0] == "POST" and c[1].endswith("/async")]) == 1
    snapshot = receipt["job_state"]
    assert aip.sha(Path(snapshot["path"]).read_bytes()) == snapshot["sha256"]
    assert state["phase"] == "COMPLETED"
    # Fetching a retained result needs no second network request or new job.
    third = Session()
    again = aip.AIPArchive(root, token, session=third)
    assert again._job(aip.TAP + "/async", params)[0] == raw
    assert third.calls == []


def test_uncertain_submission_is_never_blindly_repeated(tmp_path, token):
    first = Session([TimeoutError()])
    archive = aip.AIPArchive(tmp_path / "archive", token, session=first)
    params = {"QUERY": "SELECT source_id FROM gaiadr4.all_source_flags WHERE source_id=123"}
    with pytest.raises(aip.AIPPending, match="submission_outcome_unknown"):
        archive._job(aip.TAP + "/async", params)
    second = Session()
    resumed = aip.AIPArchive(tmp_path / "archive", token, session=second)
    with pytest.raises(aip.AIPPending, match="submission_outcome_unknown"):
        resumed._job(aip.TAP + "/async", params)
    assert len(first.calls) == 1 and all(call[0] == "GET" for call in second.calls)


def test_lost_run_acknowledgement_observes_existing_job_without_duplicate_run(tmp_path, token):
    job = aip.TAP + "/async/already-started"
    listing = ('<results xmlns:xlink="http://www.w3.org/1999/xlink"><result id="result" xlink:href="' + job + '/results/result"/></results>').encode()
    session = Session([Response(status=303, headers={"Location": job}), Response(b"PENDING"),
        Response(b"Job is not PENDING", status=400), Response(b"EXECUTING"), Response(b"COMPLETED"),
        Response(listing), Response(b"successful retained result")])
    archive = aip.AIPArchive(tmp_path / "archive", token, session=session)
    raw, result, state = archive._job(aip.TAP + "/async", {"QUERY": "SELECT source_id FROM gaiadr4.gaia_source"})
    assert raw == b"successful retained result"
    assert state["run"]["status"] == "server_phase_proves_prior_start"
    assert len([call for call in session.calls if call[0] == "POST" and call[1] == job + "/phase"]) == 1
    assert len([call for call in session.calls if call[0] == "POST" and call[1] == aip.TAP + "/async"]) == 1


def test_saved_pending_job_already_completed_is_never_run_again(tmp_path, token):
    job = aip.TAP + "/async/prior-run"
    params = {"QUERY": "SELECT source_id FROM gaiadr4.all_source_flags"}
    identity = {"endpoint": aip.TAP + "/async", "params": params}
    root = tmp_path / "archive"
    path = root / "jobs" / (aip.sha(aip.canonical(identity)) + ".json")
    aip.atomic(path, {"identity": identity, "url": job, "polls": [], "phase": "PENDING",
        "creation": {"receipt": "retained-original-creation"}})
    listing = ('<results xmlns:xlink="http://www.w3.org/1999/xlink"><result id="result" xlink:href="' + job + '/results/result"/></results>').encode()
    session = Session([Response(b"COMPLETED"), Response(b"COMPLETED"), Response(listing), Response(b"prior completed result")])
    archive = aip.AIPArchive(root, token, session=session)
    raw, receipt, state = archive._job(aip.TAP + "/async", params)
    assert raw == b"prior completed result"
    assert all(call[0] == "GET" for call in session.calls)
    assert state["run"]["status"] == "server_phase_proves_prior_start"


def owned_listing(endpoint, jobs):
    return ('<jobs xmlns:xlink="http://www.w3.org/1999/xlink">' + ''.join(
        '<jobref id="'+job+'" xlink:href="'+endpoint+'/'+job+'"><creationTime>'+created+'</creationTime></jobref>'
        for job,created in jobs) + '</jobs>').encode()


def owned_document(job, created, params, phase='QUEUED'):
    from xml.sax.saxutils import escape
    return ('<job><jobId>'+job+'</jobId><ownerId>private-test-owner</ownerId><creationTime>'+created+
        '</creationTime><phase>'+phase+'</phase><parameters>'+''.join(
        '<parameter id="'+key+'">'+escape(value)+'</parameter>' for key,value in params.items())+'</parameters></job>').encode()


def test_expired_preflight_never_marks_a_job_submitted(tmp_path,token):
    session=Session();archive=aip.AIPArchive(tmp_path/'archive',token,session=session)
    archive._deadline=time.monotonic()-1
    with pytest.raises(aip.AIPNotSubmitted):
        archive._job(aip.TAP+'/async',{'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'})
    assert session.calls==[] and list((archive.root/'jobs').glob('*.json'))==[]


def test_unknown_post_adopts_unique_queued_owned_job_without_posting(tmp_path,token):
    endpoint=aip.TAP+'/async';created=aip.utc();params={'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'}
    identity={'endpoint':endpoint,'params':params};root=tmp_path/'archive'
    state={'identity':identity,'submission_status':'outcome_unknown','submission_started_utc':created,'polls':[]}
    path=root/'jobs'/(aip.sha(aip.canonical(identity))+'.json');aip.atomic(path,state)
    listing=owned_listing(endpoint,[('found',created)])
    document=owned_document('found',created,{'query':params['QUERY'],'query_language':'adql-2.1','request':'doQuery'})
    session=Session([Response(listing),Response(document),Response(b'QUEUED'),Response(b'QUEUED')])
    archive=aip.AIPArchive(root,token,session=session)
    with pytest.raises(aip.AIPPending,match='pending_saved_for_resume'):
        archive._job(endpoint,params,max_wait=.001)
    saved=json.loads(path.read_text())
    assert saved['url']==endpoint+'/found' and saved['creation']['schema']=='gaia-aip-owned-job-adoption-v2'
    assert all(call[0]=='GET' for call in session.calls)
    assert aip.validate_creation_evidence(saved['creation'],endpoint,params,expected_job_url=saved['url'])
    raw_pin=saved['creation']['document_raw'];Path(raw_pin['path']).write_bytes(b'tampered original job')
    with pytest.raises(aip.AIPUnavailable,match='checksum'):
        aip.validate_creation_evidence(saved['creation'],endpoint,params)


def test_ambiguous_owned_jobs_never_authorize_resubmission(tmp_path,token):
    endpoint=aip.TAP+'/async';created=aip.utc();params={'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'}
    listing=owned_listing(endpoint,[('one',created),('two',created)])
    actual={'query':params['QUERY'],'query_language':'adql-2.1','request':'doQuery'}
    session=Session([Response(listing),Response(owned_document('one',created,actual)),Response(owned_document('two',created,actual))])
    archive=aip.AIPArchive(tmp_path/'archive',token,session=session)
    with pytest.raises(aip.AIPPending,match='ambiguous'):
        archive.recover_existing_job(endpoint,params,{'submission_started_utc':created})
    assert all(call[0]=='GET' for call in session.calls)


def test_old_caught_preflight_without_http_attempt_can_be_requeued(tmp_path,token):
    endpoint=aip.DELIVERY;params={'job_id':'prior-tap-job','table_name':'epoch_astrometry'}
    identity={'endpoint':endpoint,'params':params};root=tmp_path/'archive'
    path=root/'jobs'/(aip.sha(aip.canonical(identity))+'.json')
    aip.atomic(path,{'identity':identity,'submission_status':'outcome_unknown','submission_started_utc':aip.utc(),'polls':[]})
    session=Session([Response(owned_listing(endpoint,[]))]);archive=aip.AIPArchive(root,token,session=session)
    with pytest.raises(aip.AIPNotSubmitted,match='legacy_preflight_recovered'):
        archive._job(endpoint,params)
    saved=json.loads(path.read_text())
    assert saved['submission_status']=='not_submitted'
    assert saved['preflight_migration']['sha256']
    assert all(call[0]=='GET' for call in session.calls)


def test_actual_failed_network_attempt_is_never_classified_as_old_preflight(tmp_path,token):
    endpoint=aip.TAP+'/async';params={'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'}
    session=Session([TimeoutError()]);archive=aip.AIPArchive(tmp_path/'archive',token,session=session)
    with pytest.raises(aip.AIPPending):archive._job(endpoint,params)
    archive.session=Session([Response(owned_listing(endpoint,[]))])
    with pytest.raises(aip.AIPPending,match='submission_outcome_unknown'):
        archive._job(endpoint,params)
    state=json.loads(next((archive.root/'jobs').glob('*.json')).read_text())
    assert state['submission_status']=='outcome_unknown' and state['network_attempted'] is True
    assert all(call[0]=='GET' for call in archive.session.calls)


def test_dds_omitted_product_requires_later_native_schema_proof(tmp_path,token):
    endpoint=aip.DELIVERY;created=aip.utc();params={'job_id':'exact-source-query','table_name':'epoch_astrometry'}
    session=Session([Response(owned_listing(endpoint,[('epoch-job',created)])),
        Response(owned_document('epoch-job',created,{'job_id':'exact-source-query','request':'doQuery'}))])
    archive=aip.AIPArchive(tmp_path/'archive',token,session=session)
    recovery=archive.recover_existing_job(endpoint,params,{'submission_started_utc':created})
    creation=recovery['creation']
    assert creation['product_binding']=='deferred_until_native_result_schema_validation'
    with pytest.raises(aip.AIPUnavailable):aip.validate_creation_evidence(creation,endpoint,params)
    assert aip.validate_creation_evidence(creation,endpoint,params,allow_missing_dds_table_name=True)


def test_completed_result_transfer_budget_exceeds_poll_budget_and_respects_worker(tmp_path,token):
    archive=aip.AIPArchive(tmp_path/'archive',token,session=Session(),max_wait=25,result_transfer_seconds=180)
    now=time.monotonic();archive._deadline=now+2;archive._transfer_deadline=now+60
    with archive._completed_transfer_budget():
        assert 58 < archive._deadline-now <= 60
    assert archive._deadline==now+2


def test_cached_result_uses_upgraded_manual_adoption_evidence(tmp_path,token,monkeypatch):
    archive=aip.AIPArchive(tmp_path/'archive',token,session=Session())
    endpoint=aip.TAP+'/async';params={'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'}
    identity={'endpoint':endpoint,'params':params};url=endpoint+'/manual'
    raw_path=archive.root/'original-result.vot';raw_path.write_bytes(b'untouched original result')
    result={'path':str(raw_path),'sha256':aip.sha(raw_path.read_bytes()),
            'async_job':{'url':url,'creation':{'schema':'gaia-aip-owned-job-adoption-v1'}}}
    state={'identity':identity,'url':url,'creation':{'schema':'gaia-aip-owned-job-adoption-v1'},
           'submission_started_utc':aip.utc(),'polls':[],'result':result}
    state_path=archive.root/'jobs'/(aip.sha(aip.canonical(identity))+'.json');aip.atomic(state_path,state)
    upgraded={'schema':'gaia-aip-owned-job-adoption-v2','receipt':'immutable-recovery-receipt'}
    monkeypatch.setattr(archive,'recover_existing_job',lambda *args:{'status':'adopted','url':url,'creation':upgraded,'phase':'COMPLETED'})
    raw,receipt,saved=archive._job(endpoint,params)
    assert raw==raw_path.read_bytes() and receipt['async_job']['creation']==upgraded
    assert saved['result']['creation_evidence_upgraded'] is True and archive.session.calls==[]


def test_partial_recovery_reuses_immutable_observations_on_next_call(tmp_path,token):
    endpoint=aip.TAP+'/async';created=aip.utc();params={'QUERY':'SELECT source_id FROM gaiadr4.gaia_source'}
    listing=owned_listing(endpoint,[('one',created),('two',created)])
    other={'query':'SELECT source_id FROM gaiadr4.other','query_language':'adql-2.1','request':'doQuery'}
    wanted={'query':params['QUERY'],'query_language':'adql-2.1','request':'doQuery'}
    first=Session([Response(listing),Response(owned_document('one',created,other)),TimeoutError()])
    root=tmp_path/'archive';archive=aip.AIPArchive(root,token,session=first)
    with pytest.raises(aip.AIPPending):
        archive.recover_existing_job(endpoint,params,{'submission_started_utc':created})
    second=Session([Response(listing),Response(owned_document('two',created,wanted))])
    resumed=aip.AIPArchive(root,token,session=second)
    recovered=resumed.recover_existing_job(endpoint,params,{'submission_started_utc':created})
    assert recovered['url']==endpoint+'/two'
    assert [url for method,url,kwargs in second.calls]==[endpoint,endpoint+'/two']
    assert aip.validate_creation_evidence(recovered['creation'],endpoint,params)
