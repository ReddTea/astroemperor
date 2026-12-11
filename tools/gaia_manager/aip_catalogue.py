"""Catalogue-only parsing view for AIP's identifier UCD annotation.

Original responses remain unchanged. Epoch delivery and its strict scientific
validation continue to use aip.read_aip_votable directly.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET

try:
    from .aip import AIPArchive as BaseArchive,read_aip_votable,sha,TAP,AIPUnavailable
except ImportError:
    from aip import AIPArchive as BaseArchive,read_aip_votable,sha,TAP,AIPUnavailable


def read_catalogue_votable(raw):
    document=ET.fromstring(raw)
    if document.tag.startswith('{'):
        ET.register_namespace('',document.tag.split('}',1)[0][1:])
    annotations=[]
    native_units={}
    original_data=[ET.tostring(node) for node in document.findall('.//{*}DATA')]
    for field in document.findall('.//{*}FIELD'):
        name=field.get('name') or field.get('ID')
        native_units[name]=field.get('unit','')
        if name in {'source_id':'long','designation':'char'} and field.get('datatype')=={'source_id':'long','designation':'char'}[name] and field.get('ucd')=='meta.id;meta.main;meta.ref':
            annotations.append({'field':name,'original_ucd':field.get('ucd'),
                'parser_ucd':'meta.id;meta.main','handling':'Catalogue parser metadata view only; original response and all values/masks remain unchanged'})
            field.set('ucd','meta.id;meta.main')
        if (name in {'phot_g_mean_flux','phot_g_mean_flux_error','phot_bp_mean_flux',
                     'phot_bp_mean_flux_error','phot_rp_mean_flux','phot_rp_mean_flux_error'}
                and field.get('datatype') in {'float','double'}
                and field.get('arraysize') in (None,'1')
                and field.get('unit')=='"electron".s**-1'):
            annotations.append({'field':name,'original_unit':field.get('unit'),
                'parser_unit':None,'semantic_unit':'electron / s',
                'authority':'Gaia DR3 gaia_source phot_*_mean_flux definitions: electrons per second; VOUnits 1.1 quoting syntax',
                'handling':'Omitted only in catalogue parser view to avoid Astropy global custom-unit registration; native metadata restored, no value, mask, scale or native unit conversion'})
            field.attrib.pop('unit')
        if (name=='pos' and field.get('datatype')=='double' and field.get('arraysize')=='2'
                and field.get('xtype')=='point' and field.get('unit')=='deg'
                and field.get('ucd')=='(pos.eq.ra,pos.eq.dec)'):
            annotations.append({'field':name,'original_ucd':field.get('ucd'),
                'parser_ucd':'pos.eq',
                'handling':'Catalogue parser metadata view for this exact equatorial point annotation; original coordinate array and native UCD preserved'})
            field.set('ucd','pos.eq')
    if not annotations:
        return read_aip_votable(raw)
    if original_data!=[ET.tostring(node) for node in document.findall('.//{*}DATA')]:
        raise ValueError('Catalogue metadata view changed native data')
    rows,metadata=read_aip_votable(ET.tostring(document,encoding='utf-8',xml_declaration=True))
    metadata['catalogue_parser_annotations']=annotations
    metadata['original_response_sha256']=sha(raw)
    for column in metadata.get('columns',[]):
        name=column.get('name') or column.get('column_name')
        if name in native_units:
            column['unit']=native_units[name]
    return rows,metadata


class AIPArchive(BaseArchive):
    """Same durable UWS requests; only catalogue parser annotations differ."""
    def query(self,sql,label='query',*,max_wait=None):
        previous=self._deadline
        previous_transfer=self._transfer_deadline
        if previous_transfer is None:
            self._transfer_deadline=previous or float('inf')
        self._deadline=min(previous or float('inf'),time.monotonic()+(max_wait or self.max_wait))
        try:
            raw,receipt,state=self._job(TAP+'/async',{'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'votable','QUERY':sql},max_wait=max_wait)
            try:rows,metadata=read_catalogue_votable(raw)
            except Exception:raise AIPUnavailable('invalid_tap_votable') from None
            metadata.update(provider='gaia_aip',source_service=TAP,source_snapshot=receipt['path'],
                source_sha256=receipt['sha256'],query=sql,query_sha256=sha(sql.encode()),
                retrieval_receipt=receipt,async_job=receipt['async_job'],label=label)
            return rows,metadata
        finally:
            self._deadline=previous
            self._transfer_deadline=previous_transfer
