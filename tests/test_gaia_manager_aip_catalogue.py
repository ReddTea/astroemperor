"""Only the known source-ID annotation is adapted; native values stay strict."""
import pytest
from tools.gaia_manager.aip_catalogue import read_catalogue_votable
from tools.gaia_manager.aip import read_aip_votable


def table(ucd='meta.id;meta.main;meta.ref',flag='T'):
    return f'''<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>
    <FIELD name="source_id" datatype="long" ucd="{ucd}"/><FIELD name="flag" datatype="boolean"/>
    <DATA><TABLEDATA><TR><TD>9007199254740993</TD><TD>{flag}</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'''.encode()


def test_catalogue_ucd_view_keeps_exact_int64_values_and_original_bytes():
    raw=table();before=bytes(raw)
    with pytest.raises(ValueError,match='unapproved'):read_aip_votable(raw)
    rows,metadata=read_catalogue_votable(raw)
    assert rows==[{'source_id':'9007199254740993','flag':True}]
    assert raw==before
    assert metadata['catalogue_parser_annotations'][0]['field']=='source_id'


def test_bad_measurement_boolean_and_unrecognized_ucd_still_fail():
    with pytest.raises(Exception):read_catalogue_votable(table(flag='not-a-boolean'))
    with pytest.raises(ValueError,match='unapproved'):read_catalogue_votable(table(ucd='unknown.invalid.ucd'))


@pytest.mark.parametrize('existing_transfer',[None,1000.0])
def test_catalogue_query_preserves_outer_worker_transfer_budget(monkeypatch,existing_transfer):
    from tools.gaia_manager import aip_catalogue as module
    archive=object.__new__(module.AIPArchive)
    archive._deadline=1000.0 if existing_transfer is None else 125.0
    previous=archive._deadline;archive._transfer_deadline=existing_transfer
    archive.max_wait=25;archive.result_transfer_seconds=180
    monkeypatch.setattr(module.time,'monotonic',lambda:100.0)
    def completed(*args,**kwargs):
        assert archive._deadline==125.0
        assert archive._transfer_deadline==1000.0
        with archive._completed_transfer_budget():assert archive._deadline==280.0
        assert archive._deadline==125.0
        return b'unchanged response',{'path':'original.vot','sha256':'0'*64,'async_job':{}},{}
    archive._job=completed
    monkeypatch.setattr(module,'read_catalogue_votable',lambda raw:([],{}))
    rows,metadata=archive.query('SELECT source_id FROM gaiadr4.gaia_source')
    assert rows==[] and metadata['source_snapshot']=='original.vot'
    assert archive._deadline==previous and archive._transfer_deadline==existing_transfer


def test_exact_DR3_flux_and_point_metadata_view_preserves_native_values_and_units():
    raw=b'''<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>
    <FIELD name="source_id" datatype="long"/><FIELD name="phot_g_mean_flux" datatype="double" unit='"electron".s**-1'/>
    <FIELD name="pos" datatype="double" arraysize="2" xtype="point" unit="deg" ucd="(pos.eq.ra,pos.eq.dec)"/>
    <DATA><TABLEDATA><TR><TD>9007199254740993</TD><TD>123.75</TD><TD>1.5 -2.5</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>'''
    before=bytes(raw)
    rows,metadata=read_catalogue_votable(raw)
    assert rows==[{'source_id':'9007199254740993','phot_g_mean_flux':123.75,'pos':[1.5,-2.5]}]
    assert raw==before
    assert metadata['columns'][1]['unit']=='"electron".s**-1'
    assert metadata['catalogue_parser_annotations'][0]['original_unit']=='"electron".s**-1'
    assert metadata['catalogue_parser_annotations'][0]['parser_unit'] is None
    assert metadata['catalogue_parser_annotations'][0]['semantic_unit']=='electron / s'
    assert metadata['catalogue_parser_annotations'][1]['original_ucd']=='(pos.eq.ra,pos.eq.dec)'


def test_unknown_unit_or_different_tuple_UCD_is_not_silently_normalized():
    raw=table().replace(b'<FIELD name="flag" datatype="boolean"/>',b'<FIELD name="flag" datatype="double" unit="unknown_physical_unit_per_s"/>').replace(b'<TD>T</TD>',b'<TD>1</TD>')
    _,metadata=read_catalogue_votable(raw)
    assert metadata['columns'][1]['unit']=='unknown_physical_unit_per_s'
    assert not any(item['field']=='flag' for item in metadata['catalogue_parser_annotations'])
    raw=raw.replace(b'unit="unknown_physical_unit_per_s"',b'unit=\'"unverified_unit".s**-1\'')
    with pytest.raises(ValueError):read_catalogue_votable(raw)


def test_DR3_catalogue_parser_does_not_change_native_epoch_unit_formatting():
    import subprocess
    import sys
    script='''from astropy.units import Unit
from tools.gaia_manager.aip_catalogue import read_catalogue_votable
def spelling():
    try:return Unit("electron / s").to_string("vounit")
    except ValueError:return "not-a-VOUnit"
before=spelling()
raw=b''' + repr('''<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE><FIELD name="phot_g_mean_flux" datatype="double" unit='"electron".s**-1'/><DATA><TABLEDATA><TR><TD>12.5</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>''') + '''
read_catalogue_votable(raw)
assert spelling()==before
'''
    subprocess.run([sys.executable,'-c',script],check=True,capture_output=True)
    raw=table().replace(b'<FIELD name="flag" datatype="boolean"/>',b'<FIELD name="flag" datatype="double" ucd="(pos.eq.ra,pos.eq.dec)"/>').replace(b'<TD>T</TD>',b'<TD>1</TD>')
    with pytest.raises(ValueError):read_catalogue_votable(raw)
