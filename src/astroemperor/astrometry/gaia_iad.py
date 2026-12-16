"""Read Gaia epoch astrometry without altering the archive measurements.

Gaia's ``centroid_pos_al`` is a local-plane along-scan position, not a residual
from an astrometric solution.  The normalized ``RES`` column retains that
position for compatibility with Emperor's IAD model; ``observation_kind`` is
always ``along_scan_position``.  The raw transit table and the unfiltered CCD
table remain available separately from the observations used in the fit.
"""

import ast
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .astrometry_geometry import validate_tangent_origin
from ..globals import DAYS_PER_YEAR as _DAYS_PER_YEAR, NANOSECONDS_PER_DAY as _NS_PER_DAY


_TIME_ZERO_JD = 2455197.5
_J2000_JD = 2451545.0
_REQUIRED = (
    'source_id', 'transit_id', 'ra0', 'dec0', 'obs_time_tcb',
    'obs_time_bary_corr', 'scan_pos_angle', 'parallax_factor_al',
    'centroid_pos_al', 'centroid_pos_error_al',
)
_NUMERIC_CCD_FIELDS = (
    'obs_time_tcb', 'obs_time_bary_corr', 'scan_pos_angle',
    'parallax_factor_al', 'centroid_pos_al', 'centroid_pos_error_al',
)
_DEFAULTS = {
    'used_by_agis_only': True,
    'reject_multipeak': False,
    'reject_blended': False,
    'reject_ccd_flags': 0,
    'reject_transit_flags': 0,
    'excess_noise': False,
    'display_binning': 'transit',
}
_OPTIONS = set(_DEFAULTS) | {
    'observation_kind', 'ra0', 'dec0', 'time_scale', 'source_id',
    'reference_epoch', 'epoch_origin',
}
_INTEGER = re.compile(r'^[+-]?\d+$')


def _masked(value):
    return value is None or (isinstance(value, (float, np.floating))
                             and not np.isfinite(value))


def _parse_cell(text, column, row):
    """Parse JSON/Python scalars and flat arrays; never execute CSV contents."""
    text = str(text).strip()
    if text.lower() in ('', 'null', 'none', '--', 'nan'):
        return None
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        try:
            result = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.startswith('[') and text.endswith(']'):
                # Astropy/numpy string exports may use whitespace and '--'
                # instead of commas and JSON nulls.
                tokens = text[1:-1].replace(',', ' ').split()
                result = []
                for token in tokens:
                    if token.lower() in ('--', 'null', 'none', 'nan'):
                        result.append(None)
                    elif token.lower() in ('true', 'false'):
                        result.append(token.lower() == 'true')
                    else:
                        try:
                            result.append(int(token) if _INTEGER.match(token) else float(token))
                        except ValueError as exc:
                            raise ValueError('Invalid Gaia array in ' + column
                                             + ' at CSV row ' + str(row + 2)) from exc
            elif text.startswith('[') or text.endswith(']'):
                raise ValueError('Invalid Gaia array in ' + column
                                 + ' at CSV row ' + str(row + 2))
            else:
                # Preserve additional free-text archive metadata as text.
                result = text
    if isinstance(result, tuple):
        result = list(result)
    if isinstance(result, list) and any(isinstance(item, (list, tuple, dict)) for item in result):
        raise ValueError('Gaia arrays must be one-dimensional: ' + column
                         + ' at CSV row ' + str(row + 2))
    if isinstance(result, (dict, set)):
        raise ValueError('Expected a Gaia scalar or CCD array in ' + column
                         + ' at CSV row ' + str(row + 2))
    return result


def _identifier(value, name):
    # Parsing IDs via float silently corrupts the 64-bit Gaia identifiers.
    if isinstance(value, (bool, float, np.floating)) or value is None:
        raise ValueError('Gaia ' + name + ' must be an exact integer')
    text = str(value).strip()
    if not _INTEGER.match(text):
        raise ValueError('Gaia ' + name + ' must be an exact integer')
    result = int(text)
    if result < 0 or result > np.iinfo(np.int64).max:
        raise ValueError('Gaia ' + name + ' must be a nonnegative int64')
    return result


def _processing_flags(value, name):
    # Gaia's archive transit and CCD processing flags are signed int16.
    # Their sign bits are processing flags, so retain the uint16 pattern.
    # Identifiers continue to use the strict nonnegative integer parser.
    if (name in ('transit_proc_flags', 'ccd_proc_flags') and isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)) and value < 0):
        if value < np.iinfo(np.int16).min:
            raise ValueError('Gaia ' + name + ' is outside the int16 range')
        return int(value) & 0xffff
    return _identifier(value, name)


def _number(value, name):
    if isinstance(value, (bool, list, tuple)) or value is None:
        raise ValueError('Gaia ' + name + ' must be numeric')
    try:
        return float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Gaia ' + name + ' must be numeric') from exc


def _boolean(value, name):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    raise ValueError('Gaia ' + name + ' must contain boolean flags')


def _validate_options(options):
    if options is not None and not isinstance(options, dict):
        raise ValueError('Gaia CSV options must be a mapping')
    supplied = dict(options or {})
    unknown = set(supplied) - _OPTIONS
    if unknown:
        raise ValueError('Unknown Gaia CSV options: ' + ', '.join(sorted(unknown)))
    result = dict(_DEFAULTS, **supplied)
    for name in ('used_by_agis_only', 'reject_multipeak', 'reject_blended', 'excess_noise'):
        if not isinstance(result[name], (bool, np.bool_)):
            raise ValueError('Gaia ' + name + ' must be a boolean')
        result[name] = bool(result[name])
    for name in ('reject_ccd_flags', 'reject_transit_flags'):
        result[name] = _identifier(result[name], name)
    if result.get('observation_kind', 'along_scan_position') != 'along_scan_position':
        raise ValueError('Raw Gaia centroid_pos_al requires observation_kind="along_scan_position"')
    result['observation_kind'] = 'along_scan_position'
    if str(result.get('time_scale', 'tcb')).lower() != 'tcb':
        raise ValueError('Raw Gaia obs_time_tcb uses time_scale="tcb"')
    result['time_scale'] = 'tcb'
    if result['display_binning'] not in ('transit', 'ccd'):
        raise ValueError('Gaia display_binning must be "transit" or "ccd"')
    if 'source_id' in result:
        result['source_id'] = _identifier(result['source_id'], 'source_id')
    year = _number(result.get('reference_epoch', 1991.25), 'reference_epoch')
    if not math.isfinite(year):
        raise ValueError('Gaia reference_epoch must be finite')
    epoch = _J2000_JD + (year - 2000.0) * _DAYS_PER_YEAR
    if 'epoch_origin' in result:
        origin = _number(result['epoch_origin'], 'epoch_origin')
        if not math.isfinite(origin):
            raise ValueError('Gaia epoch_origin must be finite')
        if 'reference_epoch' in supplied and not np.isclose(origin, epoch, atol=1e-8, rtol=0):
            raise ValueError('Gaia epoch_origin and reference_epoch are inconsistent')
        epoch = origin
    result['epoch_origin'] = float(epoch)
    result.pop('reference_epoch', None)
    return result


def read_gaia_epoch_csv(path, options=None):
    """Read transit-level Gaia CSV and prepare unbinned along-scan CCD data.

    Defaults retain finite CCDs with positive formal errors that were used by
    AGIS.  Additional rejection of blended/multipeak detections and processing
    flag bitmasks is opt-in. ``reject_ccd_flags`` applies to ``ccd_proc_flags``;
    ``reject_transit_flags`` applies to ``transit_proc_flags``.  Missing flags
    fail a requested filter. ``excess_noise=True`` supplies the AGIS excess
    noise in ``EXCESS_NOISE``; ``SRES`` always remains the original formal error.
    The likelihood adds excess-noise and fitted-jitter variances separately.

    ``display_binning`` defaults to ``'transit'``; the returned fitting data
    always contain individual CCDs.  ``source_id`` can select one source from
    a multi-source file.  All transits for it must have a single tangent origin.
    ``epoch_origin`` (JD) or ``reference_epoch`` (Julian year, default 1991.25)
    controls only the compatibility EPOCH column, not the observation times.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _prepare_gaia_epoch(raw, path, options, input_format='csv')


def _prepare_gaia_epoch(raw, path, options, input_format):
    """Normalize archive transit cells before flattening and filtering CCDs."""
    settings = _validate_options(options)
    if raw.empty:
        raise ValueError('Gaia ' + input_format.upper() + ' contains no transits')
    columns = [str(name).strip() for name in raw.columns]
    if len(columns) != len(set(columns)):
        raise ValueError('Gaia CSV has duplicate column names')
    normalized = raw.copy(deep=False)
    normalized.columns = columns
    required = set(_REQUIRED)
    for enabled, name in ((settings['used_by_agis_only'], 'used_by_agis_al'),
                          (settings['reject_multipeak'], 'multipeak'),
                          (settings['reject_blended'], 'blended'),
                          (settings['reject_ccd_flags'], 'ccd_proc_flags'),
                          (settings['reject_transit_flags'], 'transit_proc_flags'),
                          (settings['excess_noise'], 'agis_source_excess_noise')):
        if enabled:
            required.add(name)
    missing = required - set(columns)
    if missing:
        raise ValueError('Gaia CSV is missing columns: ' + ', '.join(sorted(missing)))
    source_ids = [_identifier(value, 'source_id') for value in normalized['source_id']]
    available_sources = sorted(set(source_ids))
    source_id = settings.get('source_id')
    if source_id is None:
        if len(available_sources) != 1:
            raise ValueError('Gaia CSV contains multiple source_id values; select one with source_id')
        source_id = available_sources[0]
    if source_id not in available_sources:
        raise ValueError('Requested Gaia source_id is not present in the CSV')
    selected_rows = [i for i, value in enumerate(source_ids) if value == source_id]
    tangent = None
    flattened = []
    # Extract each transit once instead of constructing a pandas Series per
    # cell. Tuples keep exact IDs and raw array strings in their native types.
    selected = normalized if len(selected_rows) == len(normalized) else normalized.iloc[selected_rows]
    for row_index, row in zip(selected_rows, selected.itertuples(index=False, name=None)):
        parsed = {column: _parse_cell(value, column, row_index)
                  for column, value in zip(columns, row)}
        parsed['source_id'] = source_id
        parsed['transit_id'] = _identifier(parsed['transit_id'], 'transit_id')
        if 'solution_id' in parsed:
            parsed['solution_id'] = _identifier(parsed['solution_id'], 'solution_id')
        ra = _number(parsed['ra0'], 'ra0')
        dec = _number(parsed['dec0'], 'dec0')
        try:
            ra, dec = validate_tangent_origin(ra, dec)
        except ValueError as exc:
            raise ValueError('Gaia CSV has an invalid tangent reference') from exc
        if tangent is None:
            tangent = {'ra': ra, 'dec': dec}
        elif not np.allclose([ra, dec], [tangent['ra'], tangent['dec']], atol=1e-10, rtol=0):
            raise ValueError('Gaia CSV has changing ra0/dec0 tangent references')
        times = parsed['obs_time_tcb']
        count = len(times) if isinstance(times, list) else 1
        arrays = {}
        for column, value in parsed.items():
            if isinstance(value, list):
                if not value and column not in required:
                    value = [None] * count
                elif len(value) != count:
                    raise ValueError('Gaia CCD array length mismatch for ' + column
                                     + ' at CSV row ' + str(row_index + 2))
                arrays[column] = value
            else:
                arrays[column] = [value] * count
        for ccd_index in range(count):
            measurement = {column: values[ccd_index] for column, values in arrays.items()}
            measurement.update({column + '_masked': _masked(value)
                                for column, value in list(measurement.items())})
            measurement.update(row_index=row_index, ccd_index=ccd_index)
            flattened.append(measurement)
    for supplied, field in (('ra0', 'ra'), ('dec0', 'dec')):
        if supplied in settings:
            value = _number(settings[supplied], supplied)
            if not np.isfinite(value) or not np.isclose(value, tangent[field], atol=1e-10, rtol=0):
                raise ValueError('Configured Gaia ' + supplied + ' disagrees with the CSV tangent reference')
    if not flattened:
        raise ValueError('Gaia CSV contains no CCD measurements')
    # dtype=object prevents nulls in integer time/flag columns from promoting
    # them to float and destroying nanosecond or identifier precision.
    ccd_data = pd.DataFrame(flattened, dtype=object)
    prepared = []
    rejection_counts = {}
    accepted = []
    for measurement in flattened:
        reasons = []
        values = {}
        for field in _NUMERIC_CCD_FIELDS:
            value = measurement[field]
            if _masked(value):
                reasons.append('nonfinite_measurement')
                values[field] = np.nan
            else:
                values[field] = _number(value, field)
                if not np.isfinite(values[field]):
                    reasons.append('nonfinite_measurement')
        if np.isfinite(values['centroid_pos_error_al']) and values['centroid_pos_error_al'] <= 0:
            reasons.append('nonpositive_error')
        if settings['used_by_agis_only']:
            value = measurement['used_by_agis_al']
            if _masked(value) or not _boolean(value, 'used_by_agis_al'):
                reasons.append('not_used_by_agis')
        for option, field in (('reject_multipeak', 'multipeak'), ('reject_blended', 'blended')):
            if settings[option]:
                value = measurement[field]
                if _masked(value) or _boolean(value, field):
                    reasons.append(field)
        for option, field in (('reject_ccd_flags', 'ccd_proc_flags'),
                              ('reject_transit_flags', 'transit_proc_flags')):
            if settings[option]:
                value = measurement[field]
                if _masked(value) or _processing_flags(value, field) & settings[option]:
                    reasons.append(field)
        excess = 0.0
        if settings['excess_noise']:
            value = measurement['agis_source_excess_noise']
            excess = np.nan if _masked(value) else _number(value, 'agis_source_excess_noise')
            if not np.isfinite(excess) or excess < 0:
                reasons.append('invalid_excess_noise')
        keep = not reasons
        accepted.append(keep)
        for reason in set(reasons):
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        measurement['rejection_reasons'] = tuple(sorted(set(reasons)))
        if not keep:
            continue
        # Add the correction before the large JD, retaining the integer
        # nanoseconds until extended precision arithmetic is available.
        days = (np.longdouble(measurement['obs_time_tcb'])
                + np.longdouble(measurement['obs_time_bary_corr'])) / _NS_PER_DAY
        bjd = float(np.longdouble(_TIME_ZERO_JD) + days)
        angle = np.deg2rad(values['scan_pos_angle'])
        prepared.append({
            'BJD': bjd, 'IORB': measurement['transit_id'],
            'EPOCH': (bjd - settings['epoch_origin']) / _DAYS_PER_YEAR,
            'PARF': values['parallax_factor_al'], 'CPSI': np.sin(angle),
            'SPSI': np.cos(angle), 'RES': values['centroid_pos_al'],
            'SRES': values['centroid_pos_error_al'], 'EXCESS_NOISE': excess,
            'source_id': source_id, 'transit_id': measurement['transit_id'],
            'row_index': measurement['row_index'], 'ccd_index': measurement['ccd_index'],
        })
    ccd_data['accepted'] = np.asarray(accepted, dtype=bool)
    ccd_data['rejection_reasons'] = [item['rejection_reasons'] for item in flattened]
    if not prepared:
        raise ValueError('No usable Gaia CCD measurements remain after quality filtering')
    data = pd.DataFrame(prepared).sort_values('BJD', kind='mergesort').reset_index(drop=True)
    settings.update(source_id=source_id, ra0=tangent['ra'], dec0=tangent['dec'])
    processing = {
        'input_format': input_format, 'likelihood_binning': 'ccd',
        'n_transits_raw': len(raw), 'n_transits_selected': len(selected_rows),
        'n_ccd_raw': len(flattened), 'n_ccd_accepted': len(data),
        'n_ccd_rejected': len(flattened) - len(data),
        'rejection_counts': rejection_counts, 'options': settings,
        'time_zero_jd': _TIME_ZERO_JD, 'time_unit': 'ns',
        'barycentric_correction_applied': True,
    }
    return {
        'data': data, 'raw': raw, 'ccd_data': ccd_data,
        'tangent_reference': tangent, 'source_id': source_id,
        'observation_kind': 'along_scan_position', 'input_format': input_format,
        'input_filename': Path(path).name, 'input_path': str(Path(path).resolve()),
        'time_scale': 'tcb', 'epoch_origin': settings['epoch_origin'],
        'display_binning': settings['display_binning'], 'processing': processing,
    }


def export_gaia_iad(result, path):
    """Write prepared CCD data and an absolute-position metadata sidecar.

    The table is a compatibility export; the raw archive CSV remains the
    authoritative input.  Its ``.meta.json`` sidecar must travel with the table
    so that ``RES`` cannot silently become a Hipparcos-style residual.  Numeric
    ``EXCESS_NOISE`` is exported separately from the formal ``SRES`` error.
    """
    if result.get('observation_kind') != 'along_scan_position':
        raise ValueError('Gaia compatibility export requires along-scan positions')
    path = Path(path)
    original = result.get('input_path')
    if original is not None and path.resolve() == Path(original).resolve():
        raise ValueError('A Gaia compatibility export must not overwrite the raw CSV')
    tangent = result['tangent_reference']
    metadata = {
        'observation_kind': 'along_scan_position',
        'ra0': float(tangent['ra']), 'dec0': float(tangent['dec']),
        'time_scale': result.get('time_scale', 'tcb'),
        'epoch_origin': float(result['epoch_origin']),
        'source_id': int(result['source_id']),
        'display_binning': result.get('display_binning', 'transit'),
        'input_format': 'abs',
        'input_filename': result.get('input_filename'),
        'input_path': result.get('input_path'),
        'processing': result.get('processing', {}),
    }
    # Serialize first: metadata failures must not leave an apparently complete
    # export whose convention was lost.
    serialized = json.dumps(metadata, indent=2, allow_nan=False)
    result['data'].to_csv(path, sep=' ', index=False)
    sidecar = Path(str(path) + '.meta.json')
    sidecar.write_text(serialized + '\n')
    return path


def read_gaia_iad_metadata(path):
    """Return a compatibility table's metadata, or {} when no sidecar exists."""
    sidecar = Path(str(path) + '.meta.json')
    if not sidecar.is_file():
        return {}
    try:
        result = json.loads(sidecar.read_text())
    except (ValueError, OSError) as exc:
        raise ValueError('Invalid Gaia IAD metadata sidecar: ' + str(sidecar)) from exc
    if not isinstance(result, dict):
        raise ValueError('Gaia IAD metadata must be a mapping: ' + str(sidecar))
    if result.get('observation_kind') != 'along_scan_position':
        raise ValueError('Gaia compatibility metadata requires observation_kind="along_scan_position"')
    for field in ('ra0', 'dec0', 'epoch_origin'):
        value = _number(result.get(field), field)
        if not np.isfinite(value):
            raise ValueError('Gaia compatibility metadata requires finite ' + field)
        result[field] = value
    try:
        validate_tangent_origin(result['ra0'], result['dec0'])
    except ValueError as exc:
        raise ValueError('Gaia compatibility metadata has an invalid tangent reference') from exc
    if result.get('time_scale', 'tcb') != 'tcb':
        raise ValueError('Gaia compatibility metadata requires time_scale="tcb"')
    if 'source_id' in result:
        result['source_id'] = _identifier(result['source_id'], 'source_id')
    return result
