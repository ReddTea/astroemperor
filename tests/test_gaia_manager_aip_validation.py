"""Original AIP observations stay exact through explicit consumer derivation."""
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from astropy.table import Table

HERE = Path(__file__).resolve().parents[1] / "tools/gaia_manager"
sys.path.insert(0, str(HERE))
EMPRESS_SOURCE = HERE.parents[2] / "empress/src"
if EMPRESS_SOURCE.is_dir():
    sys.path.insert(0, str(EMPRESS_SOURCE))
import aip_validation as validation
import aip_delivery as delivery


@pytest.fixture
def contract(tmp_path):
    root = tmp_path / "contract"
    root.mkdir()
    bodies = {
        "aip_release": "Gaia DR4 data content is identical to that distributed by the Gaia Archive at ESAC",
        "aip_astrometry": "obs_time_tcb ns TCB Data Delivery Service",
        "esa_astrometry": "obs_time_tcb TCB nanoseconds since J2010.0 AF4",
        "esa_photometry": "g_obs_time bp_obs_time rp_obs_time Barycentric JD in TCB - 2 455 197.5",
    }
    documents = {}
    for label, text in bodies.items():
        path = root / (label + ".html")
        path.write_text("<html><body>" + text + "</body></html>")
        documents[label] = dict(validation.pin(path), path=path.name, url=validation.DOCUMENTS[label])
    path = root / "contract.json"
    validation.atomic(path, {"schema": "gaia-aip-documented-epoch-contract-v1", "release": "Gaia DR4", "time_scale": "TCB",
        "time_origin_jd": 2455197.5, "documents": documents})
    return validation.pin(path)


@pytest.fixture
def native(tmp_path):
    table = Table({"source_id": np.array([123, 456], dtype=np.int64),
        "solution_id": np.array([2888461026632663040] * 2, dtype=np.int64),
        "transit_id": np.array([51726035219400196, 51726035219400708], dtype=np.int64),
        "ra0": [198., 199.], "dec0": [17.5, 18.5],
        "obs_time_tcb": np.array([[201509206066116322 + i * 1000000000 for i in range(10)]] * 2, dtype=np.int64),
        "obs_time_bary_corr": np.array([293055660032., 293055660032.], dtype=np.float32),
        "scan_pos_angle": np.array([[0., 20., 40., 60., 80., 100., 120., 140., 160., 180.]] * 2, dtype=np.float64),
        "parallax_factor_al": np.array([.4, .5], dtype=np.float32),
        "centroid_pos_al": np.array([[14.] * 10, [15.] * 10], dtype=np.float64),
        "centroid_pos_error_al": np.array([[.2] * 10] * 2, dtype=np.float32),
        "used_by_agis_al": np.array([[True] * 10] * 2),
        "nu_eff_used_in_astrometry": np.array([1.55, 1.56], dtype=np.float32)})
    for name, unit in {"ra0": "deg", "dec0": "deg", "obs_time_tcb": "ns", "obs_time_bary_corr": "ns",
                       "scan_pos_angle": "deg", "centroid_pos_al": "mas", "centroid_pos_error_al": "mas"}.items():
        table[name].unit = unit
    path = tmp_path / "original.vot"
    table.write(path, format="votable", tabledata_format="tabledata")
    doc = ET.fromstring(path.read_bytes())
    ET.register_namespace("", "http://www.ivoa.net/xml/VOTable/v1.3")
    next(node for node in doc.findall(".//{*}FIELD") if node.get("name") == "nu_eff_used_in_astrometry").set("unit", "1 / um")
    raw = ET.tostring(doc, encoding="utf-8", xml_declaration=True)
    path.write_bytes(raw)
    return path, raw


def receipt(tmp_path, path):
    creation_path = tmp_path / "creation.json"
    creation = {"http_status": 303, "request": {"method": "POST", "url": "https://gaia.aip.de/uws/data-delivery",
        "params": {"table_name": "epoch_astrometry"}}}
    validation.atomic(creation_path, creation)
    return dict(validation.pin(path), provider="gaia_aip", product="EPOCH_ASTROMETRY", release="Gaia DR4",
        requested_source_ids=["123", "456"], async_job={"creation": dict(creation,
            receipt=str(creation_path), receipt_sha256=validation.sha(creation_path.read_bytes()))})


def test_one_malformed_source_does_not_hide_valid_batch_neighbour(tmp_path, native, contract):
    from astropy.io.votable.exceptions import E05
    path, raw = native
    document = ET.fromstring(raw)
    fields = [field.get('name') for field in document.findall('.//{*}FIELD')]
    next(field for field in document.findall('.//{*}FIELD') if field.get('name') == 'used_by_agis_al').set('datatype', 'boolean')
    for row in document.findall('.//{*}TABLEDATA/{*}TR'):
        row[fields.index('used_by_agis_al')].text = 'True True True True True True True True True True'
    first = document.findall('.//{*}TABLEDATA/{*}TR')[0]
    first[fields.index('used_by_agis_al')].text = 'None True True True True True True True True True'
    raw = ET.tostring(document, encoding='utf-8', xml_declaration=True)
    path.write_bytes(raw)
    actual_receipt = receipt(tmp_path, path)
    with pytest.raises(E05):
        validation.prepare_delivery(tmp_path/'old', raw, actual_receipt, ['123','456'], 'EPOCH_ASTROMETRY', contract)
    errors = {}
    artifacts = delivery.prepare_delivery(tmp_path/'isolated', raw, actual_receipt, ['123','456'],
                                          'EPOCH_ASTROMETRY', contract, source_errors=errors)
    assert set(artifacts) == {'456'}
    assert set(errors) == {'123'}
    assert errors['123']['error_class'] == 'E05'
    proof = validation.validate_artifact({'state_root':str(tmp_path/'isolated')}, artifacts['456'], '456', 'EPOCH_ASTROMETRY')
    assert proof['decoder']['accepted_ccds'] == 10
    assert proof['native_validation']['validation_status'] == 'verified_raw_contract'
    assert path.read_bytes() == raw


def test_isolated_delivery_retains_exact_valid_outputs_and_batch_scope_guard(tmp_path, native, contract):
    path, raw = native
    actual_receipt = receipt(tmp_path, path)
    original = validation.prepare_delivery(tmp_path/'original', raw, actual_receipt, ['123','456'], 'EPOCH_ASTROMETRY', contract)
    errors = {}
    isolated = delivery.prepare_delivery(tmp_path/'isolated', raw, actual_receipt, ['123','456'], 'EPOCH_ASTROMETRY', contract, source_errors=errors)
    assert errors == {}
    for sid in original:
        assert original[sid]['source']['sha256'] == isolated[sid]['source']['sha256']
        assert original[sid]['metadata']['sha256'] == isolated[sid]['metadata']['sha256']
    with pytest.raises(ValueError, match='receipt differs'):
        delivery.prepare_delivery(tmp_path/'bad', raw, actual_receipt, ['123'], 'EPOCH_ASTROMETRY', contract)


def test_bulk_original_parsed_once_and_selected_measurements_stay_exact(tmp_path, native, contract, monkeypatch):
    pytest.importorskip("empress.gaia_bulk")
    path, raw = native
    validation.begin_validation_pass()
    original_parser = validation.ET.fromstring
    original_parses = []

    def track(value, *args, **kwargs):
        if value == raw:
            original_parses.append(1)
        return original_parser(value, *args, **kwargs)

    monkeypatch.setattr(validation.ET, "fromstring", track)
    artifacts = validation.prepare_delivery(tmp_path / "products", raw, receipt(tmp_path, path), ["123", "456"], "EPOCH_ASTROMETRY", contract)
    assert set(artifacts) == {"123", "456"}
    assert len(original_parses) == 1
    assert path.read_bytes() == raw
    for sid, artifact in artifacts.items():
        decoded = validation.validate_artifact({"state_root": str(tmp_path / "products")}, artifact, sid, "EPOCH_ASTROMETRY")
        assert decoded["native_validation"]["validation_status"] == "verified_raw_contract"
        assert decoded["native_validation"]["consumer_is_explicit_derivative"]
        assert decoded["decoder"]["status"] == "passed"
        assert decoded["decoder"]["accepted_ccds"] == 10


def test_published_clock_contract_export_is_portable_and_checksum_bound(tmp_path, contract):
    exported = validation.export_contract(contract, tmp_path / "export")
    value, documents = validation._contract(exported)
    assert len(documents) == 4
    assert all(Path(item["path"]).is_relative_to(tmp_path / "export") for item in documents.values())
    Path(documents["esa_astrometry"]["path"]).write_text("corrupted clock evidence")
    validation.begin_validation_pass()
    with pytest.raises(ValueError, match="checksum"):
        validation._contract(exported)


def test_original_contradictory_clock_is_rejected(tmp_path, native):
    path, raw = native
    doc = ET.fromstring(raw)
    resource = doc.find(".//{*}RESOURCE")
    resource.insert(0, ET.Element("{http://www.ivoa.net/xml/VOTable/v1.3}TIMESYS", {"ID": "wrong", "timescale": "UTC", "timeorigin": "2455197.5"}))
    validation.begin_validation_pass()
    with pytest.raises(ValueError, match="contradicts"):
        validation._dataset(ET.tostring(doc))


def test_derived_measurement_edit_fails_exact_original_equality(tmp_path, native):
    path, raw = native
    validation.begin_validation_pass()
    derived, indices, changes = validation._consumer(raw, "123", "EPOCH_ASTROMETRY")
    doc = ET.fromstring(derived)
    cells = doc.findall(".//{*}TABLEDATA/{*}TR/{*}TD")
    cells[3].text = "1.0"  # ra0; scalar numerical change must never be admitted.
    with pytest.raises(ValueError, match="changed native measurements"):
        validation._equal_rows(raw, ET.tostring(doc), "123", indices)


def test_observed_aip_electron_unit_is_retained_without_invalid_vounit_conversion(tmp_path):
    table = Table({"source_id": np.array([123], dtype=np.int64),
        "transit_id": np.array([51726035219400196], dtype=np.int64), "g_flux": np.array([12.5], dtype=np.float32)})
    path = tmp_path / "photometry.vot"
    table.write(path, format="votable", tabledata_format="tabledata")
    doc = ET.fromstring(path.read_bytes())
    next(node for node in doc.findall(".//{*}FIELD") if node.get("name") == "g_flux").set("unit", "electron / s")
    raw = ET.tostring(doc)
    validation.begin_validation_pass()
    consumer, indices, changes = validation._consumer(raw, "123", "EPOCH_PHOTOMETRY")
    validation._equal_rows(raw, consumer, "123", indices)
    derived = ET.fromstring(consumer)
    flux = next(node for node in derived.findall(".//{*}FIELD") if node.get("name") == "g_flux")
    assert flux.get("unit") == "electron / s"
    assert derived.findall(".//{*}TABLEDATA/{*}TR/{*}TD")[-1].text == "12.5"
