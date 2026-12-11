"""Shared TAP proofs are stabilized once, with exact bytes and per-pass checks."""
from copy import deepcopy
from pathlib import Path

import pytest

from tools.gaia_manager import downloads as d


def shared_rows(pin,count=400):
    state={'done':{}}
    for sid in range(1,count+1):
        source={'source_response':deepcopy(pin),'exact_identifier':str(sid)}
        state['done'][str(sid)+':ap_xp']={'selection':source}
    state['done']['999:epoch_astrometry']={'unavailable':True,
        'availability_selection':{'source_response':deepcopy(pin),'exact_identifier':'999'}}
    return state


def checked_counter(monkeypatch):
    actual=d._checked_pin;calls=[]
    def checked(pin,*args,**kwargs):
        calls.append(str(Path(pin['path']).resolve()))
        return actual(pin,*args,**kwargs)
    monkeypatch.setattr(d,'_checked_pin',checked)
    return calls


def test_shared_immutable_proof_is_rehashed_and_parsed_once_per_invocation(tmp_path,monkeypatch):
    receipt=tmp_path/'receipts/immutable.json';d.atomic(receipt,{'http_status':200})
    proof=tmp_path/'proofs/shared.json';d.atomic(proof,{'receipt':d._pin(receipt)})
    pin=dict(d._pin(proof),path='proofs/shared.json');state=shared_rows(pin)
    original=deepcopy(state);calls=checked_counter(monkeypatch)
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert calls==[str(proof)]
    assert state==original
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert calls==[str(proof)]*2  # No cross-pass trust persists.


def test_shared_legacy_receipt_migration_updates_every_source_row_once(tmp_path,monkeypatch):
    receipt=tmp_path/'raw/query/receipt.json'
    first={'http_status':200,'member':'original.vot'}
    original=d.encoded(dict(first,attempts=[first])).rstrip(b'\n')
    receipt.parent.mkdir(parents=True);receipt.write_bytes(original)
    pin=d._pin(receipt)
    # The current mutable receipt has advanced after this proof was issued.
    second={'http_status':500,'member':'later-error.response'}
    receipt.write_bytes(d.encoded(dict(second,attempts=[first,second])))
    proof=tmp_path/'proofs/shared.json'
    d.atomic(proof,{'schema':'original-worker-proof','receipt':dict(pin,path='raw/query/receipt.json')})
    source=dict(d._pin(proof),path='proofs/shared.json');state=shared_rows(source)
    actual=d.immutable_receipt;migrations=[]
    def freeze(*args,**kwargs):
        migrations.append(args);return actual(*args,**kwargs)
    monkeypatch.setattr(d,'immutable_receipt',freeze);calls=checked_counter(monkeypatch)
    assert d.stabilize_done_receipts(tmp_path,state)==401
    assert len(migrations)==1 and calls==[str(proof)]
    pins=[row.get('selection',row.get('availability_selection'))['source_response']
          for row in state['done'].values()]
    assert len({(pin['path'],pin['sha256']) for pin in pins})==1
    assert pins[0] is not pins[1]
    replacement=d.read(tmp_path/pins[0]['path'])
    assert replacement['original_worker_proof']==source
    assert (tmp_path/replacement['receipt']['path']).read_bytes()==original
    assert proof.read_bytes()==d.encoded({'schema':'original-worker-proof',
        'receipt':dict(pin,path='raw/query/receipt.json')})
    assert d.read(receipt)['http_status']==500
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert len(migrations)==1


def test_corrupt_shared_proof_is_not_replaced_and_tamper_is_rechecked_next_call(tmp_path,monkeypatch):
    receipt=tmp_path/'receipts/immutable.json';d.atomic(receipt,{'http_status':200})
    proof=tmp_path/'proofs/shared.json';d.atomic(proof,{'receipt':d._pin(receipt)})
    source=dict(d._pin(proof),path='proofs/shared.json');state=shared_rows(source)
    original=deepcopy(state);calls=checked_counter(monkeypatch)
    assert d.stabilize_done_receipts(tmp_path,state)==0
    proof.write_bytes(b'corrupt after previous invocation')
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert calls==[str(proof)]*2  # One failed original SHA check for all401 rows.
    assert state==original
    with pytest.raises(ValueError,match='checksum'):
        d._checked_pin({'path':str(proof),'sha256':source['sha256']},tmp_path)
    proof.unlink()
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert state==original


def test_shared_proof_outside_worker_root_is_never_read_or_rewritten(tmp_path,monkeypatch):
    root=tmp_path/'worker';root.mkdir()
    proof=tmp_path/'outside.json';d.atomic(proof,{'receipt':{'path':'receipt.json','sha256':'a'*64}})
    state=shared_rows(d._pin(proof),3);original=deepcopy(state)
    calls=checked_counter(monkeypatch)
    assert d.stabilize_done_receipts(root,state)==0
    assert calls==[] and state==original


def test_corrupt_existing_derived_proof_cannot_gain_a_new_trusted_hash(tmp_path):
    receipt=tmp_path/'raw/query/receipt.json';d.atomic(receipt,{'http_status':200})
    original=tmp_path/'proofs/shared.json'
    body={'receipt':dict(d._pin(receipt),path='raw/query/receipt.json')}
    d.atomic(original,body);source=dict(d._pin(original),path='proofs/shared.json')
    frozen=d.immutable_receipt(tmp_path,receipt)
    derived=dict(body,receipt=dict(frozen,path=str(Path(frozen['path']).relative_to(tmp_path))),
                 original_worker_proof=source)
    destination=tmp_path/'proofs'/(d.digest(d.encoded(derived))+'.json')
    destination.write_bytes(b'corrupt existing derived metadata')
    state=shared_rows(source,3);before=deepcopy(state)
    assert d.stabilize_done_receipts(tmp_path,state)==0
    assert state==before
