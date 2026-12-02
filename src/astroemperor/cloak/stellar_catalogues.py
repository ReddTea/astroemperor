"""Bounded, optional reading of already available local stellar catalogues.

No archive client, astrometry activation or network access is involved. The
reader is disabled unless ``config={'enabled': True}`` is supplied. Only files
immediately inside the supplied AM directory are considered. CSV, named
whitespace .hg123/.hg234/.abs/.txt tables, and JSON records are supported. Generic
variability ``period``, Gaia ``bp_rp`` and angular diameters are deliberately
not interpreted as rotation, B-V or physical radius.

``columns`` may map a canonical field to a custom column name, or to a mapping
with ``value``, ``uncertainty``, ``lower``, ``upper`` and ``unit``. Coordinates
can use ``{'ra': 'RA_CUSTOM', 'dec': 'DEC_CUSTOM', 'unit': 'deg'}``.
``identifiers={'source_id': '123', 'hip': '54597'}`` restricts target selection;
``target`` also matches named/HIP/HD identifiers. Ambiguous multi-object input
is skipped. Repeated target-specific .hg123 astrometric solutions are coalesced
field by field, with newer named Gaia releases preferred. Catalogue interval
bounds are retained as bounds; they are never converted to a Gaussian sigma.
"""

import csv
import json
import math
import re
from pathlib import Path


DEFAULT_CONFIG = {
    'enabled': False, 'max_files': 16, 'max_rows': 1000,
    'max_bytes_per_file': 2_000_000, 'max_total_bytes': 8_000_000,
    'max_directory_entries': 256, 'columns': {}, 'identifiers': {},
}

FIELD_UNITS = {
    'stellar_mass': 'solMass', 'spectral_type': None, 'rotation_period': 'day',
    'magnetic_cycle_period': 'day', 'stellar_radius': 'solRad', 'vsini': 'km/s',
    'luminosity': 'solLum', 'b_v': 'mag', 'teff': 'K',
    'rhk_prime': '', 'log_rhk_prime': 'dex',
    'identifiers': None, 'coordinates': 'deg',
}

_ALIASES = {
    'stellar_mass': ('stellar_mass', 'mass_flame', 'mass', 'starmass', 'mstar'),
    'spectral_type': ('spectral_type', 'sp_type', 'sptype', 'spectype'),
    'rotation_period': ('rotation_period', 'prot', 'p_rot', 'rot_per', 'period_rotation'),
    'magnetic_cycle_period': ('magnetic_cycle_period', 'magnetic_period', 'cycle_period', 'pcyc', 'pmag'),
    'stellar_radius': ('stellar_radius', 'radius_flame', 'radius_gspphot', 'radius_rsun', 'rstar', 'radius'),
    'vsini': ('vsini', 'v_sin_i', 'vrot_sini', 'projected_rotation_velocity'),
    'luminosity': ('luminosity', 'lum_flame', 'lstar', 'lum'),
    'b_v': ('b_v', 'b-v', 'bv'),
    'teff': ('teff', 'teff_gspphot', 'teff_val', 'effective_temperature'),
    'rhk_prime': ('rhk_prime', 'rhkp', "r'hk", 'r_hk_prime'),
    'log_rhk_prime': ('log_rhk_prime', 'logrhkp', "logr'hk", 'logrhk'),
}
_ID_ALIASES = {
    'source_id': ('source_id', 'gaia_source_id', 'gaia_id'),
    'hip': ('hip', 'hip_id', 'hipparcos_id'), 'hd': ('hd', 'hd_id'),
    'designation': ('designation', 'main_id', 'target', 'star', 'name', 'id'),
    'tic': ('tic', 'tic_id'), 'tyc': ('tyc', 'tyc_id'),
}
_NULL = {'', 'none', 'null', 'nan', 'na', 'n/a', '--', 'unavailable'}


def _token(value):
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def _present(value):
    return value is not None and str(value).strip().lower() not in _NULL


def _lookup(row, names):
    """Return original column and its value, preserving exact string IDs."""
    for name in names:
        if name in row:
            return name, row[name]
        matches = [key for key in row if _token(key) == _token(name)]
        if len(matches) == 1:
            return matches[0], row[matches[0]]
    return None, None


def _cell(value):
    return value.get('value') if isinstance(value, dict) else value


def _identifier_values(row, path=None):
    found = {}
    entry = row.get('identifiers')
    if isinstance(entry, dict):
        entry = entry.get('value', entry)
        if isinstance(entry, dict):
            found.update({str(key): str(value).strip() for key, value in entry.items() if _present(value)})
    for canonical, aliases in _ID_ALIASES.items():
        column, value = _lookup(row, aliases)
        value = _cell(value)
        if column is not None and _present(value):
            found[canonical] = str(value).strip()
    designation = found.get('designation')
    if designation:
        named = re.match(r'^(hip|hd|tic|tyc)([0-9].*)$', _token(designation))
        if named:
            found.setdefault(named.group(1), named.group(2))
        if path is not None and path.suffix.lower() in ('.hg123', '.hg234') and designation.isdigit():
            # The established tables label native identifiers ID. New exports
            # explicitly distinguish Hipparcos from each Gaia release.
            if path.suffix.lower() == '.hg234':
                from ..astrometry.catalogue_inputs import catalogue_name
                release = catalogue_name(row.get('catalog') or row.get('source_catalog') or '')
                found.setdefault('hip' if release == 'HIPP2' else 'source_id', designation)
            else:
                found.setdefault('source_id', designation)
    return found


def _id_key(value):
    result = _token(value)
    # CSV integer identifiers occasionally carry .0, but IDs are never routed
    # through float (which would corrupt Gaia's 64-bit identifiers).
    text = str(value).strip()
    return _token(text[:-2]) if re.fullmatch(r'\d+\.0', text) else result


def _target_specific(path, target):
    return bool(target and _token(path.stem).startswith(_token(target)))


def _select_rows(rows, path, target, identifiers):
    if not rows:
        return [], 'empty_catalogue'
    requested = {str(key): str(value) for key, value in identifiers.items()}
    if requested:
        selected = []
        for row in rows:
            actual = _identifier_values(row, path)
            def matches(key, expected):
                column, value = _lookup(row, (key,) + _ID_ALIASES.get(key, ()))
                if column is None and key == 'source_id' and path.suffix.lower() in ('.hg123', '.hg234'):
                    column, value = _lookup(row, ('ID',))
                if column is not None:
                    return _id_key(_cell(value)) == _id_key(expected)
                return any(_token(key) == _token(name) and _id_key(value) == _id_key(expected)
                           for name, value in actual.items())
            if all(matches(key, expected) for key, expected in requested.items()):
                selected.append(row)
        return (selected, None) if selected else ([], 'explicit_identifier_not_found')
    if target:
        expected = _id_key(target)
        selected = []
        for row in rows:
            ids = _identifier_values(row, path)
            expanded = list(ids.values())
            expanded.extend(key + value for key, value in ids.items() if key in ('hip', 'hd', 'tic', 'tyc'))
            if any(_id_key(value) == expected for value in expanded):
                selected.append(row)
        if selected:
            return selected, None
        prefix = re.match(r'^(hip|hd|tic|tyc)(.+)$', _token(target))
        if prefix and any(prefix.group(1) in _identifier_values(row, path) for row in rows):
            return [], 'target_identifier_mismatch'
        named_columns = [_lookup(row, ('target', 'star', 'name')) for row in rows]
        if all(column is not None and _present(_cell(value)) for column, value in named_columns):
            return [], 'target_name_mismatch'
    if len(rows) == 1:
        return rows, None
    # A table repeating one unique source ID is a sequence of solutions for
    # one object. Missing IDs do not establish that different rows are one star.
    ids = [_identifier_values(row, path) for row in rows]
    for key in ('source_id', 'hip', 'hd', 'designation'):
        values = [entry.get(key) for entry in ids]
        if all(_present(value) for value in values) and len({_id_key(value) for value in values}) == 1:
            return rows, None
    if path.suffix.lower() == '.hg234' and _target_specific(path, target):
        # This target-specific export explicitly labels each release; IDs can
        # differ between releases and do not constitute a crossmatch by equality.
        from ..astrometry.catalogue_inputs import catalogue_name
        names = [catalogue_name(row.get('catalog') or row.get('source_catalog') or '') for row in rows]
        if ('GDR4' in names and len(names) == len(set(names))
                and set(names).issubset({'HIPP2', 'GDR2', 'GDR3', 'GDR4'})):
            return rows, None
    if path.suffix.lower() == '.hg123' and _target_specific(path, target):
        # This established file format contains reference solutions for the
        # target encoded in its filename, not a general multi-object catalogue.
        distinct = {tuple(sorted(entry.items())) for entry in ids if entry}
        if len(distinct) <= 1:
            return rows, None
    return [], 'ambiguous_multiobject_catalogue'


def _json_rows(payload, target, maximum):
    if maximum < 1:
        raise ValueError('row_limit_exceeded')
    def flatten(row):
        result = dict(row)
        fields = result.pop('fields', None)
        if isinstance(fields, dict):
            result.update(fields)
        return result
    context = {}
    if isinstance(payload, dict):
        for key in ('catalogue', 'catalog', 'release', 'bibcode', 'url', 'citation'):
            if key in payload:
                context[key] = payload[key]
        if 'fields' in payload and isinstance(payload['fields'], dict):
            return [flatten(payload)]
        if target and any(_token(key) == _token(target) and isinstance(value, dict)
                          for key, value in payload.items()):
            key = next(key for key, value in payload.items()
                       if _token(key) == _token(target) and isinstance(value, dict))
            selected = dict(context, **flatten(payload[key]))
            selected['target'] = target
            return [selected]
        for key in ('records', 'data', 'results', 'sources', 'rows', 'stellar', 'star', 'catalogue_data'):
            if key in payload and isinstance(payload[key], (list, dict)):
                data = payload[key]
                if isinstance(data, dict):
                    data = [data]
                if len(data) > maximum:
                    raise ValueError('row_limit_exceeded')
                if any(not isinstance(row, dict) for row in data):
                    raise ValueError('invalid_json_records')
                return [dict(context, **flatten(row)) for row in data]
        recognized = any(key in FIELD_UNITS or any(_token(key) == _token(alias)
                         for aliases in _ALIASES.values() for alias in aliases) for key in payload)
        objects = [(key, value) for key, value in payload.items() if isinstance(value, dict)]
        if not recognized and objects and len(objects) == len(payload):
            if len(objects) > maximum:
                raise ValueError('row_limit_exceeded')
            return [dict(flatten(value), target=key) for key, value in objects]
        return [payload]
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise ValueError('invalid_json_records')
    if len(payload) > maximum:
        raise ValueError('row_limit_exceeded')
    return [flatten(row) for row in payload]


def _read_rows(path, text, target, maximum):
    if path.suffix.lower() == '.json':
        return _json_rows(json.loads(text), target, maximum)
    lines = text.splitlines()
    data_lines = [line for line in lines if line.strip() and not line.lstrip().startswith('#')]
    if not data_lines:
        raise ValueError('empty_catalogue')
    first = data_lines[0]
    comma = ',' in first
    splitter = (lambda line: next(csv.reader([line]))) if comma else (lambda line: line.split())
    first_tokens = splitter(first)
    header_names = {_token(alias) for aliases in _ALIASES.values() for alias in aliases}
    header_names.update(_token(alias) for aliases in _ID_ALIASES.values() for alias in aliases)
    header_names.update(('ra', 'dec', 'refepoch', 'raj2000', 'dej2000'))
    first_is_header = any(_token(part) in header_names for part in first_tokens)
    header = first_tokens
    commented_header = None
    if not first_is_header:
        for line in reversed(lines[:lines.index(first)]):
            if line.lstrip().startswith('#'):
                candidate = splitter(line.lstrip().lstrip('#').strip())
                if len(candidate) == len(first_tokens) and any(_token(part) in header_names for part in candidate):
                    commented_header = candidate
                    break
    if commented_header is not None:
        header = commented_header
        content = data_lines
    elif _number(first_tokens[0]) is not None:
        raise ValueError('named_columns_required')
    else:
        content = data_lines[1:]
    if len(content) > maximum:
        raise ValueError('row_limit_exceeded')
    if len(set(header)) != len(header):
        raise ValueError('duplicate_column_names')
    rows = []
    for line in content:
        values = splitter(line)
        if len(values) != len(header):
            raise ValueError('column_count_mismatch')
        rows.append(dict(zip(header, values)))
    return rows


def _catalogue(row, path):
    labels = [str(row.get(key, '')) for key in ('catalogue', 'catalog', 'source_catalog', 'release')]
    labels.append(path.name)
    joined = ' '.join(labels).lower()
    for number in (4, 3, 2, 1):
        if re.search(r'(?:gaia[ _-]*|gdr|dr)[ _-]*' + str(number) + r'(?:\b|_)', joined):
            return 'Gaia DR' + str(number), number * 100
    epoch = _number(_cell(row.get('ref_epoch')))
    if path.suffix.lower() == '.hg123' and epoch is not None:
        for known, label, priority in ((2457936.875, 'Gaia DR4', 400),
                                       (2457388.5, 'Gaia DR3', 300),
                                       (2457206., 'Gaia DR2', 200),
                                       (2448348.75, 'Hipparcos', 100)):
            if abs(epoch - known) < .01:
                return label, priority
    if re.search(r'hipparcos|hipgaia|(?:^|[_ .-])hip[12](?:[_ .-]|$)', joined):
        return 'Hipparcos', 100
    if 'gaia' in joined:
        return 'Gaia (release unavailable)', 150
    return 'local catalogue (release unavailable)', 0


def _uncertainty_column(row, column, names):
    return _lookup(row, tuple(column + ending for ending in names) +
                        tuple(prefix + column for prefix in ('e_', 'err_', 'sigma_')))


def _unit_factor(unit, canonical):
    if unit == canonical or unit is None and canonical is None:
        return 1.
    key = str(unit).strip().lower()
    aliases = {
        'solMass': {'solmass': 1., 'msun': 1., 'm_sun': 1., 'solar masses': 1.},
        'solRad': {'solrad': 1., 'rsun': 1., 'r_sun': 1., 'solar radii': 1.},
        'solLum': {'sollum': 1., 'lsun': 1., 'l_sun': 1., 'solar luminosities': 1.},
        'day': {'day': 1., 'days': 1., 'd': 1., 'hour': 1./24, 'hours': 1./24,
                'year': 365.25, 'years': 365.25},
        'km/s': {'km/s': 1., 'kms-1': 1., 'm/s': .001, 'ms-1': .001},
        'K': {'k': 1., 'kelvin': 1.}, 'mag': {'mag': 1.},
        'dex': {'dex': 1., 'log10': 1.}, 'deg': {'deg': 1., 'degree': 1., 'degrees': 1.},
        None: {'1': 1., 'dimensionless': 1., '': 1.},
        '': {'1': 1., 'dimensionless': 1., '': 1.},
    }
    if key not in aliases.get(canonical, {}):
        raise ValueError('incompatible_unit:' + str(unit))
    return aliases[canonical][key]


def _entry(field, value, uncertainty, unit, row, path, columns, catalogue,
           source=None, citation=None, lower=None, upper=None, details=None):
    reference_column, reference = _lookup(row, (columns[0] + '_reference', field + '_reference',
                                                'reference', 'bibcode', 'citation', 'url'))
    reference = _cell(reference)
    if field != 'coordinates' and _present(reference):
        reference_catalogue, reference_priority = _catalogue({'catalogue': str(reference)}, path)
        if reference_priority > _catalogue({'catalogue': catalogue}, path)[1]:
            catalogue = reference_catalogue
    provenance = {'file': str(path), 'columns': list(columns), 'catalogue': catalogue,
                  'retrieval': 'local_file', 'reference_column': reference_column}
    if _present(reference):
        provenance['reference'] = reference
    provenance.update(details or {})
    result = {'value': value, 'uncertainty': uncertainty, 'unit': unit,
              'source': source or (str(reference) if reference_column and 'reference' in reference_column.lower()
                                   and _present(reference) else '{}: {}'.format(catalogue, path.name)),
              'uncertainty_source': '{}: {}'.format(catalogue, path.name) if uncertainty is not None or lower is not None or upper is not None else None,
              'citation': citation or row.get('bibcode') or row.get('url') or row.get('citation') or str(path),
              'provenance': provenance, 'explicit': False}
    if lower is not None:
        result['uncertainty_lower_bound'] = lower
    if upper is not None:
        result['uncertainty_upper_bound'] = upper
    if lower is not None or upper is not None:
        result['uncertainty_kind'] = 'catalogue_interval_bounds; not a Gaussian sigma'
    return result


def _physical_fields(row, path, mapping, catalogue):
    fields, reasons = {}, []
    for field, aliases in _ALIASES.items():
        specification = mapping.get(field)
        if specification is None:
            column, raw = _lookup(row, aliases)
            spec = {}
        else:
            spec = {'value': specification} if isinstance(specification, str) else dict(specification)
            column, raw = _lookup(row, (spec.get('value', spec.get('column', field)),))
        if column is None:
            continue
        declared = dict(raw) if isinstance(raw, dict) else {}
        value = _cell(raw)
        if not _present(value):
            continue
        unit_column, column_unit = _lookup(row, (str(column) + '_unit', field + '_unit'))
        unit = spec.get('unit', declared.get('unit', column_unit or FIELD_UNITS[field]))
        used = [column]
        if unit_column:
            used.append(unit_column)
        try:
            factor = _unit_factor(unit, FIELD_UNITS[field])
            if field == 'spectral_type':
                value = str(value).strip()
            else:
                value = _number(value)
                if value is None:
                    raise ValueError('invalid_numeric_value')
                value *= factor
                positive = field in ('stellar_mass', 'stellar_radius', 'rotation_period',
                                     'magnetic_cycle_period', 'luminosity', 'teff', 'rhk_prime')
                if (positive and value <= 0) or (field == 'vsini' and value < 0):
                    raise ValueError('nonphysical_value')
                if field == 'log_rhk_prime' and value >= 0:
                    raise ValueError('log_rhk_prime_must_be_negative')
            error = declared.get('uncertainty')
            error_column = None
            if 'uncertainty' in spec:
                error_column, error = _lookup(row, (spec['uncertainty'],))
            elif error is None:
                error_column, error = _uncertainty_column(row, column, ('_error', '_err', '.err', '_uncertainty'))
            if error_column:
                used.append(error_column)
            error_unit_column, error_unit = _lookup(row, (str(error_column) + '_unit',)) if error_column else (None, None)
            if error_unit_column:
                used.append(error_unit_column)
            error_factor = _unit_factor(spec.get('uncertainty_unit', declared.get('uncertainty_unit', error_unit or unit)), FIELD_UNITS[field])
            raw_error = error
            error = _number(raw_error)
            if _present(raw_error) and error is None:
                reasons.append(field + ':invalid_or_nonscalar_uncertainty_retained_in_provenance')
            if error is not None:
                if error < 0:
                    raise ValueError('negative_uncertainty')
                error *= error_factor
            bounds = []
            for side in ('lower', 'upper'):
                bound = declared.get('uncertainty_' + side + '_bound', declared.get(side + '_bound'))
                bound_column = None
                if side in spec:
                    bound_column, bound = _lookup(row, (spec[side],))
                elif bound is None:
                    bound_column, bound = _lookup(row, (column + '_' + side, column + '.' + side,
                                                        column + '_' + ('lo' if side == 'lower' else 'hi')))
                if bound_column:
                    used.append(bound_column)
                number = _number(bound)
                bounds.append(number * factor if number is not None else None)
            lower, upper = bounds
            if field != 'spectral_type' and ((lower is not None and lower > value) or
                                             (upper is not None and upper < value)):
                reasons.append(field + ':invalid_interval_bounds_omitted')
                lower, upper = None, None
            fields[field] = _entry(field, value, error, FIELD_UNITS[field], row, path, used, catalogue,
                                   declared.get('source'), declared.get('citation'), lower, upper)
            if isinstance(raw_error, (dict, list)):
                fields[field]['provenance']['raw_uncertainty'] = raw_error
            if declared.get('uncertainty_source') is not None and error is not None:
                fields[field]['uncertainty_source'] = declared['uncertainty_source']
        except (TypeError, ValueError) as exc:
            reasons.append(field + ':' + str(exc))
    return fields, reasons


def _coordinates(row, path, mapping, catalogue):
    direct = row.get('coordinates')
    declaration = dict(direct) if isinstance(direct, dict) else {}
    value = declaration.get('value', declaration)
    spec = mapping.get('coordinates', {})
    spec = dict(spec) if isinstance(spec, dict) else {}
    source = value if isinstance(value, dict) and 'ra' in value and 'dec' in value else row
    ra_column, ra = _lookup(source, (spec.get('ra', 'ra'), 'ra_deg', 'raj2000'))
    dec_column, dec = _lookup(source, (spec.get('dec', 'dec'), 'dec_deg', 'dej2000'))
    if ra_column is None or dec_column is None:
        return None, None
    ra, dec = _number(_cell(ra)), _number(_cell(dec))
    if ra is None or dec is None or not (0 <= ra < 360 and -90 <= dec <= 90):
        return None, 'coordinates:invalid_degrees'
    try:
        _, declared_unit = _lookup(row, ('coordinates_unit', 'ra_unit'))
        _, dec_unit = _lookup(row, ('dec_unit',))
        _unit_factor(spec.get('unit', declaration.get('unit', declared_unit or 'deg')), 'deg')
        if dec_unit is not None:
            _unit_factor(dec_unit, 'deg')
    except ValueError as exc:
        return None, 'coordinates:' + str(exc)
    details = {}
    if declaration.get('uncertainty') is not None:
        details['raw_coordinate_uncertainty'] = declaration['uncertainty']
        details['coordinate_uncertainty_unit'] = declaration.get('uncertainty_unit', declaration.get('unit', 'deg'))
    errors = {}
    for coordinate, column in (('ra', ra_column), ('dec', dec_column)):
        error_column, error = _uncertainty_column(source, column, ('_error', '_err'))
        number = _number(_cell(error))
        if number is not None and number >= 0:
            errors[coordinate] = {'value': number, 'column': error_column,
                                  'unit': 'mas' if catalogue.startswith(('Gaia', 'Hipparcos')) else None}
    if errors:
        details['coordinate_uncertainties'] = errors
    return _entry('coordinates', {'ra': ra, 'dec': dec}, None, 'deg', row, path,
                  [ra_column, dec_column], catalogue, source=declaration.get('source'),
                  citation=declaration.get('citation'), details=details), None


def read_local_stellar_metadata(am_directory, target=None, config=None):
    """Return provenance-bearing fields and bounded attempts; errors never abort.

    Newer explicitly named Gaia solutions take precedence over older Gaia and
    Hipparcos entries, independently for each available field. Conflicting
    same-priority fields are omitted rather than averaged. This is a small local
    reader, not a remote archive reconciliation or a stellar-property estimator.
    """
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    result = {'fields': {}, 'attempts': [], 'limitations': [
        'Only already available local catalogue values are read; no remote queries or inferred stellar properties.',
        'Catalogue interval bounds are not Gaussian measurement uncertainties.',
    ]}
    if not cfg.get('enabled', False):
        result['attempts'].append({'status': 'skipped', 'reason': 'disabled'})
        return result
    try:
        for key in ('max_files', 'max_rows', 'max_bytes_per_file', 'max_total_bytes', 'max_directory_entries'):
            if isinstance(cfg[key], bool) or int(cfg[key]) != cfg[key] or cfg[key] < 0:
                raise ValueError(key + ' must be a nonnegative integer')
            cfg[key] = int(cfg[key])
        if not isinstance(cfg['columns'], dict) or not isinstance(cfg['identifiers'], dict):
            raise ValueError('columns and identifiers must be mappings')
        directory = Path(am_directory)
        if not directory.is_dir():
            result['attempts'].append({'status': 'skipped', 'reason': 'directory_unavailable', 'directory': str(directory)})
            return result
        paths = []
        for number, path in enumerate(directory.iterdir()):
            if number >= cfg['max_directory_entries']:
                result['limitations'].append('Directory inventory capped at max_directory_entries.')
                break
            if path.is_file() and not path.name.startswith('.') and path.suffix.lower() in ('.json', '.csv', '.hg123', '.hg234', '.abs', '.txt', '.tsv'):
                paths.append(path)
        paths.sort(key=lambda path: (-_catalogue({}, path)[1], path.name))
        if len(paths) > cfg['max_files']:
            result['attempts'].append({'status': 'skipped', 'reason': 'file_count_limit', 'count': len(paths) - cfg['max_files']})
        total, priorities, ambiguous = 0, {}, set()
        for source in paths[:cfg['max_files']]:
            path = source.resolve()
            attempt = {'file': str(path), 'status': 'skipped', 'fields': []}
            result['attempts'].append(attempt)
            try:
                size = path.stat().st_size
                attempt['bytes'] = size
                if size > cfg['max_bytes_per_file']:
                    attempt['reason'] = 'file_byte_limit'
                    continue
                if total + size > cfg['max_total_bytes']:
                    attempt['reason'] = 'total_byte_limit'
                    continue
                read_limit = min(cfg['max_bytes_per_file'], cfg['max_total_bytes'] - total)
                with path.open('rb') as handle:
                    raw = handle.read(read_limit + 1)
                if len(raw) > read_limit:
                    attempt['reason'] = 'byte_limit_exceeded_during_read'
                    continue
                total += len(raw)
                text = raw.decode('utf-8-sig')
                rows = _read_rows(path, text, target, cfg['max_rows'])
                attempt['row_count'] = len(rows)
                rows, reason = _select_rows(rows, path, target, cfg['identifiers'])
                if reason:
                    attempt['reason'] = reason
                    continue
                attempt['selected_rows'] = len(rows)
                for row in rows:
                    catalogue, priority = _catalogue(row, path)
                    fields, reasons = _physical_fields(row, path, cfg['columns'], catalogue)
                    coordinate, reason = _coordinates(row, path, cfg['columns'], catalogue)
                    if coordinate:
                        fields['coordinates'] = coordinate
                    if reason:
                        reasons.append(reason)
                    ids = _identifier_values(row, path)
                    if ids:
                        id_columns = [column for aliases in _ID_ALIASES.values()
                                      for column, _ in [_lookup(row, aliases)] if column is not None]
                        if 'identifiers' in row:
                            id_columns.append('identifiers')
                        declaration = row.get('identifiers')
                        declaration = declaration if isinstance(declaration, dict) else {}
                        fields['identifiers'] = _entry('identifiers', ids, None, None, row, path,
                                                       id_columns, catalogue, source=declaration.get('source'),
                                                       citation=declaration.get('citation'))
                    if reasons:
                        attempt.setdefault('exclusions', []).extend(reasons)
                    for field, entry in fields.items():
                        field_priority = _catalogue({'catalogue': entry['provenance']['catalogue']}, path)[1]
                        old_priority = priorities.get(field, -1)
                        if field == 'identifiers' and field in result['fields']:
                            previous = result['fields'][field]
                            if field_priority > old_priority:
                                entry['value'] = dict(previous['value'], **entry['value'])
                            else:
                                previous['value'] = dict(entry['value'], **previous['value'])
                            retained = entry if field_priority > old_priority else previous
                            retained['provenance'].setdefault('additional_identifier_sources', []).append(
                                {'file': previous['provenance']['file'] if retained is entry else entry['provenance']['file'],
                                 'columns': previous['provenance']['columns'] if retained is entry else entry['provenance']['columns']})
                        if field_priority > old_priority:
                            result['fields'][field] = entry
                            priorities[field] = field_priority
                            ambiguous.discard(field)
                        elif field_priority == old_priority:
                            old = result['fields'].get(field)
                            if old and old['value'] != entry['value']:
                                if field == 'identifiers':
                                    old['value'].update(entry['value'])
                                else:
                                    result['fields'].pop(field, None)
                                    ambiguous.add(field)
                            # Equal values coalesce; uncertainties stay with the
                            # selected measurement rather than cross-attaching.
                        attempt['fields'].append(field)
                attempt['fields'] = sorted(set(attempt['fields']))
                attempt['status'] = 'read' if attempt['fields'] else 'skipped'
                if not attempt['fields']:
                    attempt['reason'] = 'no_supported_stellar_fields'
            except (OSError, UnicodeError, ValueError, TypeError, KeyError, csv.Error) as exc:
                attempt['reason'] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__ + ': ' + str(exc)
        if ambiguous:
            result['limitations'].append('Conflicting same-priority values omitted: ' + ', '.join(sorted(ambiguous)))
    except (OSError, ValueError, TypeError) as exc:
        result['attempts'].append({'status': 'skipped', 'reason': 'invalid_or_unavailable_local_configuration: ' + str(exc)})
    return result
