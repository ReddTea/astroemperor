"""Standard per-source PARAM constants preserve native Gaia FIELD observations."""
from astropy.io.votable import from_table, writeto
from astropy.io.votable.tree import Param
from astropy.table import MaskedColumn, Table
import numpy as np
import pytest

from astroemperor.astrometry.joint_gaia import load_gaia_dr4


SOURCE = 2417456431710276096
SOLUTION = 2888461026632663040
TIME_NS = 201509206066116322


def write_archive(path, *, parameters, keep_fields=False, invalid=None):
    table = Table()
    constants = {'source_id': ('long', None, SOURCE), 'solution_id': ('long', None, SOLUTION),
                 'ra0': ('double', 'deg', 198.), 'dec0': ('double', 'deg', 17.5)}
    for name, (_, _, value) in constants.items():
        if not parameters or keep_fields:
            table[name] = np.asarray([value, value])
    table['transit_id'] = np.array([51726035219400196, 51726035219400197], dtype=np.int64)
    table['obs_time_tcb'] = np.asarray([[TIME_NS + i * 1000000000 for i in range(10)],
                                      [TIME_NS + 86400000000000 + i * 1000000000 for i in range(10)]], dtype=np.int64)
    table['obs_time_bary_corr'] = [293055660032., -180000000000.]
    table['scan_pos_angle'] = np.asarray([np.arange(10) * 10., np.arange(10) * 7.])
    table['parallax_factor_al'] = [.4, -.2]
    mask = np.zeros((2, 10), dtype=bool)
    mask[1, 4] = True
    table['centroid_pos_al'] = MaskedColumn(np.arange(20).reshape(2, 10).astype(float), mask=mask)
    table['centroid_pos_error_al'] = np.ones((2, 10)) * .2
    table['used_by_agis_al'] = np.asarray([[False, *([True] * 9)]] * 2)
    archive = from_table(table)
    if parameters:
        target = archive.resources[0].tables[0]
        for name, (datatype, unit, value) in constants.items():
            if invalid == 'float_id' and name == 'source_id':
                datatype, value = 'double', float(value)
            if invalid == 'unit' and name == 'ra0':
                unit = 'rad'
            if invalid == 'conflict' and name == 'source_id':
                value += 1
            target.params.append(Param(archive, name=name, datatype=datatype, unit=unit, value=value))
        target.params.append(Param(archive, name='provider_constant', datatype='double', value=123.))
    writeto(archive, str(path), tabledata_format='binary2')
    return path


def test_parameter_layout_matches_fields_without_changing_masks_ids_or_clocks(tmp_path):
    ordinary = load_gaia_dr4(write_archive(tmp_path / 'fields.vot', parameters=False), expected_source_id=SOURCE)
    path = write_archive(tmp_path / 'params.vot', parameters=True)
    raw = path.read_bytes()
    standard = load_gaia_dr4(path, expected_source_id=SOURCE)
    np.testing.assert_array_equal(standard.observed, ordinary.observed)
    np.testing.assert_array_equal(standard.times, ordinary.times)
    np.testing.assert_array_equal(standard.transit_id, ordinary.transit_id)
    np.testing.assert_array_equal(standard.metadata['accepted_ccds']['obs_time_tcb'].to_numpy(dtype=np.int64),
                                  ordinary.metadata['accepted_ccds']['obs_time_tcb'].to_numpy(dtype=np.int64))
    assert standard.metadata['ccd_data']['centroid_pos_al_masked'].sum() == 1
    assert standard.provenance['source_id'] == SOURCE
    constants = standard.metadata['archive_constant_params']
    assert constants['source_id']['value'] == str(SOURCE)
    assert constants['solution_id']['value'] == str(SOLUTION)
    assert set(constants) == {'source_id', 'solution_id', 'ra0', 'dec0'}
    assert 'source_id' not in standard.metadata['archive_table'].colnames
    assert 'provider_constant' not in standard.metadata['raw'].columns
    assert path.read_bytes() == raw


def test_matching_fields_and_params_are_checked_without_replacing_fields(tmp_path):
    result = load_gaia_dr4(write_archive(tmp_path / 'matching.vot', parameters=True, keep_fields=True))
    assert result.metadata['processing']['broadcast_table_params'] == []
    assert all(record['field_present'] for record in result.metadata['archive_constant_params'].values())


@pytest.mark.parametrize('invalid', ['float_id', 'unit', 'conflict'])
def test_per_source_params_reject_wrong_type_unit_and_field_conflicts(tmp_path, invalid):
    path = write_archive(tmp_path / 'bad.vot', parameters=True, keep_fields=invalid == 'conflict', invalid=invalid)
    with pytest.raises(ValueError, match='PARAM'):
        load_gaia_dr4(path, expected_source_id=SOURCE)
