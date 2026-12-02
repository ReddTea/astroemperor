"""Opt-in RV/activity ingestion and a small, local stellar-information file.

Headers may be whitespace or comma separated, with an optional leading ``#``.
Headerless files retain the legacy first-three-column RV convention. Explicit
zero-based columns can be supplied as ``{'time': 0, 'rv': 1, 'rv_error': 2,
'indices': [{'column': 3, 'error': 4, 'name': 'CRX'}]}``. Header names are also
accepted instead of column numbers. Per-file overrides live in
``activity_config['instruments'][filename]['columns']``. Unlisted metadata and
uncertainty columns are never selected when an explicit indices list is used.

The diagnostic arrays are raw measurements, including NaNs. Only complete,
nonconstant activity series enter the legacy positional regressor frame;
partially missing series remain available for the numerical diagnostics.
This module performs no network access and imports no optional dependency.
"""

import json
import os
import re

import numpy as np


CANONICAL_INDICES = ('CRX', 'dLW', 'Halpha', 'NaD1', 'FWHM', 'BIS',
                     'CON', 'RHKp', 'S-index', 'unknown')


def _token(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


_INDEX_NAMES = {
    'crx': 'CRX', 'dlw': 'dLW', 'halpha': 'Halpha', 'ha': 'Halpha',
    'nad1': 'NaD1', 'nai1': 'NaD1', 'fwhm': 'FWHM', 'fwhmdrs': 'FWHM',
    'bis': 'BIS', 'bisector': 'BIS', 'bisspan': 'BIS', 'con': 'CON',
    'contrast': 'CON', 'contr': 'CON', 'rhkp': 'RHKp', 'logrhk': 'RHKp',
    'rhk': 'RHKp', 'sindex': 'S-index', 'smw': 'S-index', 'unknown': 'unknown',
}
_RV_NAMES = {'rv', 'vrad', 'radialvelocity', 'drv', 'drvmlcnzp', 'rvc', 'vradms'}
_TIME_NAMES = {'bjd', 'jd', 'rjd', 'mjd', 'time', 'bjdtdb', 'bjdtcb'}
_ERROR_RV_NAMES = {'erv', 'rverr', 'ervms', 'ervrad', 'svrad', 'sigmarv',
                   'rvuncertainty', 'edrvmlcnzp', 'edrv', 'errorrv', 'rve'}
_METADATA_NAMES = {'flag', 'instrument', 'instrumentid', 'inst', 'ins', 'id',
                   'night', 'season', 'exptime', 'exposure', 'snr', 'sn',
                   'airmass', 'date', 'target', 'name', 'sourceid', 'filename',
                   'quality', 'berv', 'drift', 'secularacceleration', 'exposureid'}


def canonical_index(label):
    """Return a supported index name without discarding its original label."""
    return _INDEX_NAMES.get(_token(label), 'unknown')


def _is_number(value):
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return str(value).strip().lower() in ('na', 'nan', 'none', 'null', '--', '')


def _read_table(path, metadata_columns=()):
    """Read numeric data, finding a documented header among comment lines."""
    with open(path, encoding='utf-8-sig') as handle:
        lines = handle.readlines()
    delimiter = ',' if any(',' in line for line in lines[:20]) else None

    def split(line):
        return [piece.strip() for piece in (line.split(',') if delimiter else line.split())]

    comments, rows, header = [], [], None
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            comments.append(split(line.lstrip('#').strip()))
            continue
        fields = split(line.split('#', 1)[0].strip())
        if header is None and not rows and not all(_is_number(piece) for piece in fields):
            header = fields
            continue
        if not rows and header is None:
            for candidate in reversed(comments):
                if len(candidate) == len(fields) and any(_token(x) in _TIME_NAMES for x in candidate):
                    header = candidate
                    break
        if rows and len(fields) != len(rows[0]):
            raise ValueError('Inconsistent column count in {} at line {}'.format(path, line_number))
        rows.append(fields)
    if not rows:
        raise ValueError('No observations in ' + str(path))
    if len(rows[0]) < 3:
        raise ValueError('RV observations require at least three columns: ' + str(path))
    if header is not None and len(header) != len(rows[0]):
        raise ValueError('Header/data column count mismatch: ' + str(path))
    labels = header or ['column_{}'.format(i) for i in range(len(rows[0]))]
    values = np.full((len(rows), len(labels)), np.nan)
    raw_columns = []
    for pos, label in enumerate(labels):
        raw = [row[pos] for row in rows]
        try:
            numeric = [np.nan if _token(piece) in ('na', 'nan', 'none', 'null', '') or piece == '--'
                       else float(piece) for piece in raw]
            values[:, pos] = numeric
            raw_columns.append(np.asarray(numeric, dtype=float))
        except ValueError as exc:
            if _token(label) not in _METADATA_NAMES and label not in metadata_columns and pos not in metadata_columns:
                raise ValueError('Nonnumeric measurement in {} column {}'.format(path, label)) from exc
            raw_columns.append(np.asarray(raw, dtype=object))
    return values, header, raw_columns


def _column(reference, labels, count):
    if isinstance(reference, (int, np.integer)) and not isinstance(reference, (bool, np.bool_)):
        position = int(reference)
        if 0 <= position < count:
            return position
        raise ValueError('Column index outside input table: ' + str(reference))
    matches = [i for i, label in enumerate(labels) if label == reference]
    if not matches:
        matches = [i for i, label in enumerate(labels) if _token(label) == _token(reference)]
    if len(matches) != 1:
        raise ValueError('Column name is unmatched or ambiguous: ' + str(reference))
    return matches[0]


def _error_base(label):
    token = _token(label)
    for suffix in ('uncertainty', 'error', 'sigma', 'err', 'sig'):
        if token.endswith(suffix) and len(token) > len(suffix):
            return token[:-len(suffix)]
    for prefix in ('uncertainty', 'error', 'sigma', 'err', 'sig', 'e'):
        if token.startswith(prefix) and len(token) > len(prefix):
            return token[len(prefix):]
    return None


def _declared_error(label):
    """Unpaired, explicitly delimited uncertainty names are not regressors."""
    label = str(label).strip().lower()
    return bool(re.match(r'^(e|err|error|sig|sigma|uncertainty)[_\s.\-]', label) or
                re.search(r'[_\s.\-](err|error|sig|sigma|uncertainty)$', label))


def read_activity_rv(path, instrument, config=None):
    """Return raw diagnostics plus safe legacy-model columns for one instrument.

    Diagnostic availability means finite time and value. Error availability
    additionally requires a finite, strictly positive error. Neither condition
    invents measurements, and raw invalid errors are retained for inspection.
    """
    config = dict(config or {})
    filename = os.path.basename(path)
    per_file = config.get('instruments', {}).get(filename, {})
    options = dict(config)
    options.update(per_file)
    mapping = options.get('columns', {})
    if not isinstance(mapping, dict):
        raise ValueError('activity input columns must be a mapping')
    values, header, raw_columns = _read_table(path, mapping.get('metadata', ()))
    labels = header or ['column_{}'.format(i) for i in range(values.shape[1])]
    count = values.shape[1]

    def resolve(key, accepted, default):
        if key in mapping:
            return _column(mapping[key], labels, count)
        found = [i for i, label in enumerate(labels) if _token(label) in accepted]
        if len(found) > 1:
            raise ValueError('Ambiguous {} columns; supply an explicit mapping'.format(key))
        return found[0] if found else default

    positions = [resolve('time', _TIME_NAMES, 0), resolve('rv', _RV_NAMES, 1),
                 resolve('rv_error', _ERROR_RV_NAMES, 2)]
    if len(set(positions)) != 3:
        raise ValueError('Time, RV and RV uncertainty must be separate columns')
    metadata_positions = {_column(reference, labels, count)
                          for reference in mapping.get('metadata', ())}
    time, rv, rv_error = [values[:, i].copy() for i in positions]
    tokens = [_token(label) for label in labels]
    error_bases = {i: _error_base(label) for i, label in enumerate(labels)}
    # Header-declared uncertainties stay protected even with explicit mappings.
    error_positions = {i for i, base in error_bases.items()
                       if _declared_error(labels[i]) or (base is not None and
                          (base in tokens or base in _INDEX_NAMES or i in positions))}
    index_specs = []
    if 'indices' in mapping:
        if not isinstance(mapping['indices'], (list, tuple)):
            raise ValueError('columns.indices must be a list of column mappings')
        for raw_spec in mapping['indices']:
            spec = {'column': raw_spec} if isinstance(raw_spec, (str, int)) else dict(raw_spec)
            pos = _column(spec['column'], labels, count)
            error = _column(spec['error'], labels, count) if spec.get('error') is not None else None
            if error is not None:
                error_positions.add(error)
            index_specs.append((pos, error, spec))
    else:
        for pos, label in enumerate(labels):
            if pos in positions or pos in error_positions or pos in metadata_positions or _token(label) in _METADATA_NAMES:
                continue
            paired = [i for i, base in error_bases.items() if i not in positions and base == _token(label)]
            if len(paired) > 1:
                raise ValueError('Ambiguous uncertainty columns for ' + label)
            index_specs.append((pos, paired[0] if paired else None, {}))
    index_positions = [pos for pos, _, _ in index_specs]
    if len(set(index_positions)) != len(index_positions):
        raise ValueError('An activity column may only be mapped once')
    if set(index_positions) & (set(positions) | error_positions | metadata_positions):
        raise ValueError('RV, time, metadata and uncertainty columns cannot be activity regressors')

    minimum = int(options.get('min_points', 4))
    if minimum < 2:
        raise ValueError('activity input min_points must be at least two')
    rv_available = np.isfinite(time) & np.isfinite(rv) & np.isfinite(rv_error) & (rv_error > 0)
    diagnostic = dict(instrument=int(instrument), label=filename, path=str(path),
                      time=time, rv=rv, rv_error=rv_error,
                      rv_available=rv_available, time_available=np.isfinite(time),
                      original_columns=list(labels), header_present=header is not None,
                      model_row_indices=np.flatnonzero(rv_available), indices=[])
    diagnostic['raw_columns'] = {label: raw_columns[i].copy() for i, label in enumerate(labels)}
    diagnostic['input_centering'] = float(np.mean(rv[rv_available])) if np.any(rv_available) else None
    diagnostic['exclusions'] = {'invalid_rv_rows': int(np.count_nonzero(~rv_available))}
    model_indices = []
    for pos, error_pos, spec in index_specs:
        label = str(spec.get('label', labels[pos]))
        canonical = canonical_index(spec.get('name', labels[pos])) if header is not None or 'name' in spec else 'unknown'
        raw = values[:, pos].copy()
        errors = values[:, error_pos].copy() if error_pos is not None else np.full(len(time), np.nan)
        available = np.isfinite(time) & np.isfinite(raw)
        error_available = available & np.isfinite(errors) & (errors > 0)
        finite = raw[available]
        reason = None
        if len(finite) < minimum:
            reason = 'insufficient_points'
        elif np.ptp(finite) == 0:
            reason = 'constant_series'
        model_reason = reason
        if model_reason is None and not np.all(np.isfinite(raw[rv_available])):
            model_reason = 'missing_measurements_diagnostic_only'
        if model_reason is None and (len(raw[rv_available]) < minimum or
                                     np.ptp(raw[rv_available]) == 0):
            model_reason = 'insufficient_model_variation'
        entry = dict(id='instrument_{}_column_{}'.format(instrument, pos),
                     canonical_name=canonical, original_label=label,
                     column=int(pos), error_column=error_pos, values=raw, errors=errors,
                     error_label=labels[error_pos] if error_pos is not None else None,
                     available=available, error_available=error_available,
                     errors_provided=error_pos is not None, skipped_reason=reason,
                     model_exclusion_reason=model_reason)
        diagnostic['indices'].append(entry)
        if model_reason is None:
            model_indices.append(entry)
    return diagnostic, model_indices


_STELLAR_FIELDS = {
    'stellar_mass': 'solMass', 'spectral_type': None,
    'rotation_period': 'day', 'magnetic_cycle_period': 'day',
    'stellar_radius': 'solRad', 'vsini': 'km/s',
    'luminosity': 'solLum', 'b_v': 'mag', 'teff': 'K',
    'rhk_prime': '', 'log_rhk_prime': 'dex',
    'identifiers': None, 'coordinates': 'deg', 'evolutionary_classification': None,
}
_FIELD_ALIASES = {
    'mass': 'stellar_mass', 'starmass': 'stellar_mass', 'mstar': 'stellar_mass',
    'spectraltype': 'spectral_type', 'sptype': 'spectral_type',
    'stellartype': 'spectral_type',
    'prot': 'rotation_period', 'rotation': 'rotation_period',
    'cycleperiod': 'magnetic_cycle_period', 'magneticcycle': 'magnetic_cycle_period',
    'pmag': 'magnetic_cycle_period',
    'radius': 'stellar_radius', 'rstar': 'stellar_radius', 'vsini': 'vsini',
    'lum': 'luminosity', 'lstar': 'luminosity', 'lsun': 'luminosity',
    'bv': 'b_v', 'bminusv': 'b_v', 'effectivetemperature': 'teff',
    'rhk': 'rhk_prime', 'rhkp': 'rhk_prime', 'rprimehk': 'rhk_prime',
    'logrhk': 'log_rhk_prime', 'logrhkp': 'log_rhk_prime',
    'class': 'evolutionary_classification',
}
_NORMAL_FIELDS = {_token(field): field for field in _STELLAR_FIELDS}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _normal_stellar(source):
    source = dict(source or {})
    if 'fields' in source:
        source = dict(source['fields'])
    result, uncertainties = {}, {}
    for name, value in source.items():
        key = _token(name)
        uncertainty = False
        for suffix in ('uncertainty', 'error', 'err'):
            if key.endswith(suffix):
                key, uncertainty = key[:-len(suffix)], True
                break
        field = _NORMAL_FIELDS.get(key, _FIELD_ALIASES.get(key))
        if field is None:
            continue
        if uncertainty:
            uncertainties[field] = value
        else:
            result[field] = dict(value) if isinstance(value, dict) else {'value': value}
    for field, value in uncertainties.items():
        result.setdefault(field, {})['uncertainty'] = value
    if 'coordinates' not in result and source.get('ra') is not None and source.get('dec') is not None:
        result['coordinates'] = {'value': {'ra': source['ra'], 'dec': source['dec']},
                                 'source': source.get('source', 'local_astrometry_metadata')}
    if 'identifiers' not in result and source.get('source_id') is not None:
        result['identifiers'] = {'value': {'source_id': str(source['source_id'])},
                                 'source': source.get('source', 'local_astrometry_metadata')}
    return result


def stellar_information(path, explicit=None, local_metadata=None, save=True):
    """Load/update a documented JSON file with fieldwise provenance.

    Precedence is explicit user input, existing file, then supplied local or
    already-loaded catalogue metadata. A replacement value never inherits the
    older value's uncertainty. ``None`` represents unavailable information;
    no default solar mass, rotation or cycle is inserted. Scalars and entries
    of the form ``{'value': ..., 'uncertainty': ..., 'source': ...}`` work.
    ``*_err``/``*_uncertainty`` flat keys work too. Metadata must identify its
    own source; this function neither searches archives nor infers stellar
    properties from astrometry. Instrument-offset dictionaries are retained.
    ``save=False`` validates and merges in memory without changing the file.
    """
    saved = {}
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as handle:
            saved = json.load(handle)
        if not isinstance(saved, dict):
            raise ValueError('Stellar-information JSON must contain an object')
    fields = {name: dict(value=None, uncertainty=None, unit=unit, source=None,
                         uncertainty_source=None, explicit=False)
              for name, unit in _STELLAR_FIELDS.items()}
    for data, default_source, is_explicit in ((local_metadata, 'local_metadata', False),
                                              (saved, 'stellar_information_file', False),
                                              (explicit, 'user', True)):
        for name, incoming in _normal_stellar(data).items():
            entry = dict(incoming)
            if 'value' in entry:
                # An explicit unavailable value deliberately clears old data.
                if entry['value'] is None and not is_explicit and not entry.get('explicit', False):
                    continue
                unit = entry.get('unit', _STELLAR_FIELDS[name])
                aliases = {'msun': 'solMass', 'm_sun': 'solMass', 'solar masses': 'solMass',
                           'rsun': 'solRad', 'r_sun': 'solRad', 'solar radii': 'solRad',
                           'lsun': 'solLum', 'l_sun': 'solLum', 'solar luminosities': 'solLum',
                           'k': 'K', 'kelvin': 'K', 'magnitude': 'mag', 'magnitudes': 'mag',
                           'dimensionless': '', '1': '',
                           'days': 'day', 'd': 'day', 'degrees': 'deg'}
                unit = aliases.get(str(unit).lower(), unit)
                if _STELLAR_FIELDS[name] is not None and unit != _STELLAR_FIELDS[name]:
                    raise ValueError('{} must use {}; received {}'.format(name, _STELLAR_FIELDS[name], unit))
                value = _json_safe(entry['value'])
                uncertainty = _json_safe(entry.get('uncertainty'))
                if name in ('stellar_mass', 'stellar_radius', 'rotation_period',
                            'magnetic_cycle_period', 'vsini', 'luminosity',
                            'b_v', 'teff', 'rhk_prime', 'log_rhk_prime') and value is not None:
                    try:
                        value = float(value)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(name + ' must be numeric or unavailable') from exc
                    if not np.isfinite(value):
                        value = None
                    elif name not in ('b_v', 'log_rhk_prime') and (value < 0 or (name != 'vsini' and value == 0)):
                        raise ValueError(name + ' must be positive or unavailable')
                if uncertainty is not None:
                    try:
                        uncertainty = float(uncertainty)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(name + ' uncertainty must be numeric or unavailable') from exc
                    if not np.isfinite(uncertainty):
                        uncertainty = None
                    elif uncertainty < 0:
                        raise ValueError(name + ' uncertainty must be nonnegative or unavailable')
                if value is None:
                    uncertainty = None
                fields[name] = dict(value=value, uncertainty=uncertainty,
                                    unit=unit,
                                    source=entry.get('source', default_source),
                                    uncertainty_source=entry.get('uncertainty_source',
                                        entry.get('source', default_source)) if uncertainty is not None else None,
                                    explicit=bool(is_explicit or entry.get('explicit', False)))
                # Keep the original paper/catalogue references and measurement
                # bounds, rather than reducing every source to a service name.
                for key in ('citation', 'citations', 'bibcode', 'bibcodes', 'reference_url',
                            'source_url', 'references', 'uncertainty_bibcode',
                            'retrieved_at', 'provenance', 'uncertainty_lower_bound',
                            'uncertainty_upper_bound', 'uncertainty_assumptions',
                            'uncertainty_kind', 'measurement_kind', 'limitations',
                            'reported_unit', 'selection_method', 'alternatives',
                            'components', 'method'):
                    if key in entry and value is not None:
                        fields[name][key] = _json_safe(entry[key])
            elif 'uncertainty' in entry and fields[name]['value'] is not None:
                fields[name]['uncertainty'] = _json_safe(entry['uncertainty'])
                fields[name]['uncertainty_source'] = entry.get('source', default_source)
    result = dict(schema_version=1, fields=fields,
                  instrument_offsets=_json_safe(saved.get('instrument_offsets', {})),
                  metadata_retrieval=_json_safe(saved.get('metadata_retrieval', {})),
                  notes='Unavailable values are null. Periods use days, mass/radius use solar units; '
                        'explicit inputs replace values and only retain supplied uncertainties. '
                        'Local catalogue and SIMBAD enrichment are separate opt-in pre-analysis routines. '
                        'Linear R\'HK and logarithmic log(R\'HK) are stored separately.')
    for data in (local_metadata, explicit):
        if isinstance(data, dict) and 'instrument_offsets' in data:
            result['instrument_offsets'].update(_json_safe(data['instrument_offsets']))
    if save:
        parent = os.path.dirname(os.fspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write('\n')
    return result
