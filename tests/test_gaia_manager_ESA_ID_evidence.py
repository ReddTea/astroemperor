"""ESA neighbourhood transport is explicit and retains the current/ownership gates."""
import pytest
from tools.gaia_manager import aip, catalogue_evidence as c
from test_gaia_manager_ID_evidence import packet
from test_gaia_manager_catalogue_evidence import vot as aip_fixture_vot
from test_gaia_manager_HIP_ID_evidence import native


def vot(*args, **kwargs):
    # The AIP fixture deliberately has a nonstandard UCD; ESA fixtures use valid metadata.
    return aip_fixture_vot(*args, **kwargs).replace(b"meta.id;meta.main;meta.ref", b"meta.id;meta.main")


def test_ESA_plan_uses_separate_request_keys_and_keeps_exact_holds(packet):
    scopes=['gaiadr4.dr3_neighbourhood|dr3_source_id','gaiadr4.dr3_neighbourhood|source_id']
    old=c.plan_ID_evidence(packet['path'],packet['sha'],filter_scopes=scopes)
    new=c.plan_ID_evidence(packet['path'],packet['sha'],filter_scopes=scopes,provider=c.ESA_PROVIDER)
    assert new['provider']==c.ESA_PROVIDER and new['current_pins']==old['current_pins']
    assert {j['query'] for j in new['jobs']}=={j['query'] for j in old['jobs']}
    assert not {j['key'] for j in new['jobs']} & {j['key'] for j in old['jobs']}
    assert all(j['provider']==c.ESA_PROVIDER for j in new['jobs'])
    held=new['jobs'][0];blocked={held['table']+'|'+held['column']:[held['ids'][0]]}
    planned=c.plan_ID_evidence(packet['path'],packet['sha'],filter_scopes=scopes,provider=c.ESA_PROVIDER,blocked=blocked)
    assert any(r['source_id']==held['ids'][0] and r['column']==held['column'] and r['reservation']=='main_owned_not_requested' for r in planned['records'])
    assert all(held['ids'][0] not in j['ids'] for j in planned['jobs'] if j['column']==held['column'])
    with pytest.raises(ValueError,match='ESA_ID_native_table'):
        c.plan_ID_evidence(packet['path'],packet['sha'],provider=c.ESA_PROVIDER)


@pytest.mark.parametrize('column,namespace',[('dr3_source_id','Gaia_DR3'),('source_id','Gaia_DR4')])
def test_ESA_native_proof_and_typed_rows(tmp_path,column,namespace):
    sql=f'SELECT * FROM gaiadr4.dr3_neighbourhood WHERE {column} IN (9007199254740993)'
    j=dict(table='gaiadr4.dr3_neighbourhood',column=column,namespace=namespace,provider=c.ESA_PROVIDER,ids=['9007199254740993'],query=sql,query_sha256=aip.sha(sql.encode()))
    rows,schema=c.validate_result(j,native(tmp_path,j,vot(j['ids'],column=column,counterpart=True)))
    assert str(rows[0][column])==j['ids'][0]
    assert schema['parsed_native_types_and_masks']
    assert schema['native_xml']['query_status']==['OK']
    empty,_=c.validate_result(j,native(tmp_path/'empty',j,vot([],column=column,counterpart=True)))
    assert empty==[]
    bad=dict(j,namespace='Gaia_DR3' if namespace=='Gaia_DR4' else 'Gaia_DR4')
    with pytest.raises(ValueError,match='scope_not_authorized'):c.validate_result(bad,native(tmp_path/'wrong',j,vot([],column=column,counterpart=True)))


@pytest.mark.parametrize('column,namespace',[('dr3_source_id','Gaia_DR3'),('source_id','Gaia_DR4')])
def test_ESA_adapter_reuses_exact_native_reply_without_network(tmp_path,column,namespace):
    from empress.gaia_bulk import GaiaArchive
    from tools.gaia_manager.source_packet import ESAPublicCatalogueArchive
    from test_gaia_manager_catalogue_evidence import esa_cached_response
    sql=f'SELECT * FROM gaiadr4.dr3_neighbourhood WHERE {column} IN (9007199254740993)'
    j=dict(table='gaiadr4.dr3_neighbourhood',column=column,namespace=namespace,provider=c.ESA_PROVIDER,ids=['9007199254740993'],query=sql,query_sha256=aip.sha(sql.encode()))
    esa_cached_response(tmp_path,j,vot(j['ids'],column=column,counterpart=True))
    class Session:
        def request(self,*a,**k):pytest.fail('cached exact ESA result must not be submitted again')
        def close(self):pass
    client=ESAPublicCatalogueArchive(tmp_path,archive_factory=lambda *a,**k:GaiaArchive(*a,**k,session=Session()))
    try:
        rows,metadata=client.query(sql)
        assert metadata['provider']==c.ESA_PROVIDER
        assert str(rows[0][column])==j['ids'][0]
        assert len(c.validate_result(j,metadata)[0])==1
    finally:client.close()
