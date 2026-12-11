"""DR3 source-predicate crossrefs retain release, typed IDs and all alternatives."""
import pytest
from tools.gaia_manager import aip, catalogue_evidence as c
from test_gaia_manager_HIP_ID_evidence import hip_raw, native


def job(table):
    sql=f'SELECT * FROM {table} WHERE source_id IN (9007199254740993)'
    return dict(table=table,column='source_id',namespace='Gaia_DR3',ids=['9007199254740993'],
                provider=c.ESA_PROVIDER,query=sql,query_sha256=aip.sha(sql.encode()))


@pytest.mark.parametrize('table',[scope[0] for scope in c.DR3_HIP_SOURCE_SCOPES])
def test_source_query_keeps_all_HIP_alternatives_and_native_types(tmp_path,table):
    j=job(table); rows,schema=c.validate_result(j,native(tmp_path,j,hip_raw(['23452','23453'])))
    assert len(rows)==2 and [str(r['original_ext_source_id']) for r in rows]==['23452','23453']
    assert all(str(r['source_id'])==j['ids'][0] for r in rows)
    assert schema['native_column_identifier_domains']['source_id']=='Gaia_DR3'
    assert schema['native_xml']['query_status']==['OK']
    assert schema['parsed_native_types_and_masks'][0]['decoded_dtype']=='int64'
    assert ('gaiadr3.hipparcos2_best_neighbour','source_id') not in c.HIP_ID_EVIDENCE_SCOPES


@pytest.mark.parametrize('failure',['float','null','outside','EDR3','overflow','namespace'])
def test_source_query_rejects_invalid_domain_or_incomplete_native(tmp_path,failure):
    j=job('gaiadr3.hipparcos2_best_neighbour'); raw=hip_raw(['23452'])
    if failure=='float':raw=hip_raw(['23452'],source_type='double')
    if failure=='null':raw=hip_raw(['23452'],null_source=True)
    if failure=='outside':j['ids']=['9007199254740995'];j['query']=j['query'].replace('9007199254740993','9007199254740995');j['query_sha256']=aip.sha(j['query'].encode())
    if failure=='EDR3':raw=raw.replace(b'<TABLE>',b'<PARAM name="release" datatype="char" arraysize="*" value="Gaia EDR3"/><TABLE>')
    if failure=='overflow':raw=raw.replace(b'value="OK"',b'value="OVERFLOW"')
    if failure=='namespace':j['namespace']='Hipparcos_2'
    with pytest.raises(ValueError):c.validate_result(j,native(tmp_path,j,raw))


def test_source_query_complete_empty_has_query_coverage(tmp_path):
    j=job('gaiadr3.hipparcos2_neighbourhood')
    rows,schema=c.validate_result(j,native(tmp_path,j,hip_raw([])))
    assert rows==[] and schema['native_xml']['query_status']==['OK']
