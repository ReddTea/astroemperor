"""Native decoder cache reuse is independent of transport and exact in evidence."""
import hashlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import sys

import pytest

from tools.gaia_manager import downloads as d


def fixture(root):
    config={'state_root':str(root/'state')}
    paths={name:root/filename for name,filename in
        [('source','source.vot'),('metadata','metadata.json'),('raw_zip','original.zip'),('evidence','identity.json')]}
    for name,path in paths.items():
        path.write_bytes(json.dumps({'archive_member':'source.xml'}).encode() if name=='metadata' else name.encode())
    artifact={name:d._pin(path) for name,path in paths.items() if name!='evidence'}
    artifact.update(evidence_pins=[d._pin(paths['evidence'])],exact_request_source_ids=['123'],archive_member='source.xml')
    decoder=root/'decoder.py';decoder.write_text('preserved decoder source\n')
    proof=dict(native_validation=dict(source_id='123',product='EPOCH_ASTROMETRY',
        validation_status='verified_raw_contract',raw_sha256=artifact['source']['sha256']),
        decoder=dict(status='passed',source_id='123',accepted_ccds=25),archive_member='source.xml',
        request_coverage_scope='request_exact_ids')
    publisher=SimpleNamespace(__file__=str(root/'publisher.py'),_code_pins=lambda:[d._pin(decoder)],
                              validate_artifact=Mock(return_value=proof))
    return config,artifact,publisher,proof,paths


def legacy(root,config,artifact,publisher,proof):
    backup=root/'approved-transport.py';backup.write_text('approved previous transport source\n')
    source={**d._pin(backup),'original_path':str(root/'prior/downloads.py')}
    config['native_validation_legacy_sources']=[source]
    transport={'path':source['original_path'],'sha256':source['sha256'],'bytes':backup.stat().st_size}
    descriptor=dict(schema='gaia-manager-native-validation-cache-v1',source_id='123',product='EPOCH_ASTROMETRY',
        source_format_suffix='.vot',artifact=d._native_contract(artifact),
        validator_code_pins=[*publisher._code_pins(),transport])
    path=Path(config['state_root'])/'native-validation'/(d.digest(d.encoded(descriptor))+'.json')
    d.atomic(path,{'descriptor':descriptor,'proof':proof,'validated_utc':'2026-12-03T01:00:00+00:00'})
    return path,source


def validate(config,publisher,artifact):
    d._begin_native_pass()
    return d._validated_native(config,publisher,artifact,'123','EPOCH_ASTROMETRY',{})


def test_approved_exact_v1_proof_migrates_without_decoding_and_preserves_original(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    original,source=legacy(tmp_path,config,artifact,publisher,proof)
    original_raw=original.read_bytes()
    result=validate(config,publisher,artifact)
    assert result['validation_cache']['reused'] is True
    assert result['validation_cache']['migrated'] is True
    publisher.validate_artifact.assert_not_called()
    path=Path(config['state_root'])/'native-validation'/(result['validation_cache']['key']+'.json')
    migrated=json.loads(path.read_text())
    assert migrated['descriptor']['schema']=='gaia-manager-native-validation-cache-v2'
    assert len(migrated['descriptor']['validator_code_pins'])==1
    assert migrated['proof']==proof
    assert migrated['migration']['original_cache']['sha256']==hashlib.sha256(original_raw).hexdigest()
    assert migrated['migration']['approved_transport_source']['sha256']==source['sha256']
    assert original.read_bytes()==original_raw
    assert validate(config,publisher,artifact)['validation_cache']['reused'] is True
    publisher.validate_artifact.assert_not_called()


def test_unapproved_old_cache_is_not_a_cache_hit(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    original,source=legacy(tmp_path,config,artifact,publisher,proof)
    config.pop('native_validation_legacy_sources')
    result=validate(config,publisher,artifact)
    assert result['validation_cache']['reused'] is False
    publisher.validate_artifact.assert_called_once()


@pytest.mark.parametrize('field',['source','metadata','raw_zip','evidence'])
def test_legacy_adoption_rehashes_every_native_and_qualification_byte(tmp_path,field):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    legacy(tmp_path,config,artifact,publisher,proof)
    paths[field].write_bytes(b'changed bytes')
    with pytest.raises(ValueError,match='checksum'):
        validate(config,publisher,artifact)
    publisher.validate_artifact.assert_not_called()


def test_legacy_backup_must_match_the_explicitly_approved_transport_hash(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    original,source=legacy(tmp_path,config,artifact,publisher,proof)
    Path(source['path']).write_text('different unapproved transport')
    with pytest.raises(ValueError,match='checksum'):
        validate(config,publisher,artifact)
    publisher.validate_artifact.assert_not_called()


def test_new_decoder_source_does_not_reuse_previous_decoder_cache(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    legacy(tmp_path,config,artifact,publisher,proof)
    (tmp_path/'decoder.py').write_text('changed decoder implementation')
    result=validate(config,publisher,artifact)
    assert result['validation_cache']['reused'] is False
    publisher.validate_artifact.assert_called_once()


def test_new_qualifying_native_input_does_not_reuse_a_different_input_proof(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    legacy(tmp_path,config,artifact,publisher,proof)
    paths['metadata'].write_text('{"archive_member":"source.xml","changed":true}')
    artifact['metadata']=d._pin(paths['metadata'])
    result=validate(config,publisher,artifact)
    assert result['validation_cache']['reused'] is False
    publisher.validate_artifact.assert_called_once()


def test_invalid_legacy_decoder_claim_cannot_be_migrated(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    bad={**proof,'decoder':{'source_id':'different','status':'passed'}}
    legacy(tmp_path,config,artifact,publisher,bad)
    with pytest.raises(ValueError,match='exact inputs'):
        validate(config,publisher,artifact)
    publisher.validate_artifact.assert_not_called()


def test_v2_proof_checksum_detects_changed_counts(tmp_path):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    first=validate(config,publisher,artifact)
    path=Path(config['state_root'])/'native-validation'/(first['validation_cache']['key']+'.json')
    record=json.loads(path.read_text());record['proof']['decoder']['accepted_ccds']=9999
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='proof checksum'):
        validate(config,publisher,artifact)


def test_transport_edits_do_not_invalidate_the_native_helper_closure(tmp_path,monkeypatch):
    config,artifact,publisher,proof,paths=fixture(tmp_path)
    first=validate(config,publisher,artifact)
    source=Path(d.__file__).read_text()
    changed=tmp_path/'changed-transport.py'
    changed.write_text(source+'\n# Revised network logging and batch size\ndef unrelated_transport():\n    return 500\n')
    monkeypatch.setattr(d,'__file__',str(changed))
    second=validate(config,publisher,artifact)
    assert second['validation_cache']['key']==first['validation_cache']['key']
    assert second['validation_cache']['reused'] is True
    publisher.validate_artifact.assert_called_once()


def test_aip_dispatch_has_its_own_contract_and_does_not_call_esa_zip_validator(monkeypatch):
    module=ModuleType('tools.gaia_manager.aip_validation')
    module.validate_artifact=Mock(return_value={'aip_original_unchanged':True})
    module.begin_validation_pass=Mock()
    monkeypatch.setitem(sys.modules,'tools.gaia_manager.aip_validation',module)
    publisher=Mock();artifact={'provider':'gaia_aip'}
    assert d._validated_native({},publisher,artifact,'123','EPOCH_ASTROMETRY',{})=={'aip_original_unchanged':True}
    publisher.validate_artifact.assert_not_called()
    d._begin_native_pass()
    module.begin_validation_pass.assert_called_once()
