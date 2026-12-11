"""Read retained ESA catalogue values independently of VOUnit cache order.

Astropy's process-wide VOUnit custom-unit cache can reject ESA's explicitly
quoted ``'electron'.s**-1`` after seeing AIP's unquoted spelling. Only known
catalogue flux FIELD annotations are omitted in a temporary parser view, then
restored verbatim in returned column metadata. DATA, values, masks, identifiers,
original response bytes and all epoch/native validators remain unchanged.
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from xml.parsers import expat

_QUOTED_ELECTRON_RATE = "'electron'.s**-1"
_MEAN_FLUX = {f"phot_{band}_mean_flux{suffix}" for band in ("g", "bp", "rp") for suffix in ("", "_error")}
_PHOTOMETRY = _MEAN_FLUX | {f"phot_{band}_{suffix}" for band in ("g", "bp", "rp") for suffix in (
    "flux_standard_deviation", "pc05", "pc95", "flux_median", "flux_mad", "flux_min", "flux_max",
    "flux_first_quartile", "flux_third_quartile")} | {"bp_integrated_spectrum", "rp_integrated_spectrum"}
_FIELDS = {"gaia_source": _MEAN_FLUX, "all_source_photometry": _PHOTOMETRY,
           "all_source_rvs": {"grvs_flux", "grvs_flux_error"}}
_UNIT_ATTRIBUTE = re.compile(rb"\s+unit\s*=\s*(?:\"[^\"]*\"|'[^']*')")


def _start_tag_end(raw, start):
    quote = None
    for index in range(start, len(raw)):
        value = raw[index]
        if quote is not None:
            if value == quote:
                quote = None
        elif value in (34, 39):
            quote = value
        elif value == 62:
            return index + 1
    raise ValueError("ESA catalogue contains an incomplete FIELD start tag")


def read_catalogue_votable(raw, product):
    from empress.gaia_bulk import read_votable

    allowed = _FIELDS.get(product)
    if allowed is None:
        return read_votable(raw)
    document = ET.fromstring(raw)
    original_data = [ET.tostring(node) for node in document.findall(".//{*}DATA")]
    parser = expat.ParserCreate(namespace_separator="}")
    replacements, annotations = [], []

    def field(tag, attrs):
        if tag.rsplit("}", 1)[-1] != "FIELD" or attrs.get("unit") != _QUOTED_ELECTRON_RATE:
            return
        name = attrs.get("name") or attrs.get("ID")
        if name not in allowed or attrs.get("datatype") not in {"float", "double"}:
            raise ValueError("Quoted electron unit is outside the reviewed ESA catalogue flux fields")
        start = parser.CurrentByteIndex
        end = _start_tag_end(raw, start)
        replacement, count = _UNIT_ATTRIBUTE.subn(b"", raw[start:end])
        if count != 1:
            raise ValueError("ESA catalogue FIELD unit annotation is ambiguous")
        replacements.append((start, end, replacement))
        annotations.append({"field": name, "original_unit": attrs["unit"], "parser_unit": "",
            "handling": "Original unit retained in metadata; value parser does not interpret this known custom unit",
            "physical_unit_conversion_performed": False})

    parser.StartElementHandler = field
    parser.Parse(raw, True)
    if not replacements:
        return read_votable(raw)
    # Replace only actual FIELD start tags located by the XML parser. This
    # preserves the original namespace spelling and every byte of each DATA
    # section, including binary payloads and masked-array serialization.
    view = raw
    for start, end, replacement in reversed(replacements):
        view = view[:start] + replacement + view[end:]
    parsed_view = ET.fromstring(view)
    if original_data != [ET.tostring(node) for node in parsed_view.findall(".//{*}DATA")]:
        raise ValueError("ESA catalogue parser view changed native DATA")
    original_fields = document.findall(".//{*}FIELD")
    view_fields = parsed_view.findall(".//{*}FIELD")
    expected_annotations = {item["field"] for item in annotations}
    if len(original_fields) != len(view_fields):
        raise ValueError("ESA catalogue parser view changed FIELD structure")
    for original, current in zip(original_fields, view_fields):
        expected = dict(original.attrib)
        name = original.get("name") or original.get("ID")
        if name in expected_annotations:
            expected.pop("unit")
        if expected != current.attrib or original.text != current.text:
            raise ValueError("ESA catalogue parser view changed unrelated FIELD metadata")
    rows, metadata = read_votable(view)
    columns = {column["name"]: column for column in metadata["columns"]}
    for annotation in annotations:
        columns[annotation["field"]]["unit"] = annotation["original_unit"]
    metadata["catalogue_parser_annotations"] = annotations
    metadata["original_response_sha256"] = hashlib.sha256(raw).hexdigest()
    metadata["parser_view_sha256"] = hashlib.sha256(view).hexdigest()
    metadata["measurements_or_masks_changed"] = False
    return rows, metadata
