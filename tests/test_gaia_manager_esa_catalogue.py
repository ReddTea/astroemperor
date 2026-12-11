"""ESA catalogue metadata remains stable after Astropy custom-unit priming."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from tools.gaia_manager.esa_catalogue import read_catalogue_votable


@pytest.fixture(autouse=True)
def scientific_source(monkeypatch):
    project=Path(__file__).resolve().parents[2]
    for package in ('empress_oldversion','empress'):
        source=project/package/'src'
        if source.is_dir():monkeypatch.syspath_prepend(str(source));break
    pytest.importorskip('empress.gaia_bulk')


def table(*, unit="'electron'.s**-1", field='phot_g_mean_flux', datatype='double', extra=''):
    return f'''<?xml version="1.0"?><VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>
    <FIELD name="source_id" datatype="long"/>
    <FIELD name="{field}" datatype="{datatype}" unit="{unit}"><DESCRIPTION>Unit metadata only.</DESCRIPTION></FIELD>
    <FIELD name="phot_g_mean_flux_error" datatype="float" unit="'electron'.s**-1"/>
    {extra}<DATA><TABLEDATA><TR><TD>9007199254740993</TD><TD>12</TD><TD></TD></TR></TABLEDATA></DATA>
    </TABLE></RESOURCE></VOTABLE>'''.encode()


def test_known_parser_view_keeps_exact_values_masks_units_and_original_bytes():
    raw=table();before=bytes(raw)
    rows,metadata=read_catalogue_votable(raw,'gaia_source')
    assert rows==[{'source_id':'9007199254740993','phot_g_mean_flux':12.0,'phot_g_mean_flux_error':None}]
    assert raw==before and metadata['original_response_sha256']==hashlib.sha256(raw).hexdigest()
    assert metadata['measurements_or_masks_changed'] is False
    assert metadata['columns'][1]['unit']=="'electron'.s**-1"
    assert metadata['columns'][2]['unit']=="'electron'.s**-1"
    assert all(a['physical_unit_conversion_performed'] is False for a in metadata['catalogue_parser_annotations'])


def test_real_registry_order_regression_is_scoped_to_catalogue_parser():
    import base64
    code='''from pathlib import Path
import sys,json,base64,warnings
from astropy import units as u
from empress.gaia_bulk import read_votable
from tools.gaia_manager.esa_catalogue import read_catalogue_votable
raw=base64.b64decode(sys.argv[1])
with warnings.catch_warnings():
 warnings.simplefilter('ignore');u.Unit('electron.s**-1',format='vounit',parse_strict='warn')
try:read_votable(raw);native='unexpectedly_passed'
except ValueError:native='strict_native_rejected'
rows,metadata=read_catalogue_votable(raw,'gaia_source')
print(json.dumps({'native':native,'rows':rows,'units':[x['unit'] for x in metadata['columns']]}))'''
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path))
    result=subprocess.run([sys.executable,'-B','-c',code,base64.b64encode(table()).decode()],
        capture_output=True,text=True,env=env,timeout=20,check=True)
    parsed=json.loads(result.stdout)
    assert parsed['native']=='strict_native_rejected'
    assert parsed['rows'][0]['source_id']=='9007199254740993'
    assert parsed['units'][1:]==["'electron'.s**-1","'electron'.s**-1"]


@pytest.mark.parametrize(('field','datatype'),[('unknown_flux','double'),('phot_g_mean_flux','int')])
def test_unreviewed_flux_metadata_is_not_adapted(field,datatype):
    with pytest.raises(ValueError,match='reviewed'):
        read_catalogue_votable(table(field=field,datatype=datatype),'gaia_source')


def test_unrelated_unit_and_structural_warnings_still_fail():
    with pytest.raises(ValueError):read_catalogue_votable(table(unit='bad!!unit'),'gaia_source')
    raw=table().replace(b'name="source_id"',b'name="source_id" ucd="unknown.invalid.ucd"')
    with pytest.raises(ValueError):read_catalogue_votable(raw,'gaia_source')
    raw=table().replace(b'<TD>12</TD>',b'<TD>not-a-number</TD>')
    with pytest.raises(Exception):read_catalogue_votable(raw,'gaia_source')


@pytest.mark.parametrize('status',['ERROR','OVERFLOW'])
def test_tap_failure_status_remains_rejected(status):
    raw=table().replace(b'<RESOURCE>',f'<RESOURCE><INFO name="QUERY_STATUS" value="{status}"/>'.encode())
    with pytest.raises(ValueError,match='did not complete'):read_catalogue_votable(raw,'gaia_source')


@pytest.mark.parametrize(('product','checksum'),[
 ('gaia_source','3c7f7d5658804fdb3c540581f19fbff4b8624eb799986b9e8b6bf0eafcac1665'),
 ('all_source_photometry','e1df11bf37a7329e864d36d1f5514d215ae8eaf374d22628111704e069317d57'),
 ('all_source_rvs','19ef0df7ade4a80e3763f36fc626b98baadc91ec263e848062c054481d4ec361')])
def test_retained_real_binary_catalogue_rows_and_masks_match_selection(product,checksum):
    root=Path('/Users/reddtea/reddtea/ReddBank/GDR4_epochs')
    raw_path=root/'supplements/gaia-dr4-catalogues-v1/objects'/checksum/'payload'
    record_path=root/'_manager/filed/HD10700'/(product+'.json')
    if not raw_path.exists() or not record_path.exists():pytest.skip('Retained Gaia integration data unavailable')
    raw=raw_path.read_bytes();assert hashlib.sha256(raw).hexdigest()==checksum
    record=json.loads(record_path.read_text())
    selections=[s for s in record.get('selections',[]) if json.loads(Path(s['source_response']['path']).read_text())['raw']['sha256']==checksum]
    if not selections:pytest.skip('Current target filing uses a different proven response')
    rows,metadata=read_catalogue_votable(raw,product)
    selected=[row for row in rows if row['source_id']==record['source_id']]
    assert selected==selections[0]['rows']
    original=ET.fromstring(raw)
    columns={c['name']:c for c in metadata['columns']}
    for field in original.findall('.//{*}FIELD'):
        assert columns[field.get('name') or field.get('ID')]['unit']==field.get('unit','')
    assert metadata['measurements_or_masks_changed'] is False
