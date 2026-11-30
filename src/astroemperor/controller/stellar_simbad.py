"""Small, optional SIMBAD TAP metadata lookup using only the standard library.

``query_simbad_metadata(..., config={'enabled': True})`` explicitly enables
HTTP requests. The default is disabled. The Strasbourg endpoint is tried first;
Harvard is a fallback for a failed request/query, never merely missing values.

Only documented SIMBAD quantities are read: basic spectral classification,
mesRot projected rotation velocity, mesFe_h effective temperature, and B/V
photometry. B-V is a difference of magnitudes, with independent reported errors
combined in quadrature. No variability period is called rotation or a magnetic
cycle, and no angular diameter is called a physical radius. This is deliberately
not a literature, VizieR, or archive-reconciliation service.

References checked November 2026:
https://simbad.unistra.fr/ (official mirror announcement)
https://docs.astropy.org/projects/astroquery/en/stable/simbad/simbad.html
https://simbad.idia.ac.za/simbad/sim-display?data=meas
Actual column names/units are inspected through bounded TAP_SCHEMA queries on
each endpoint before use; no astroquery or astropy dependency is introduced.
"""

from datetime import datetime, timezone
import json
import math
import re
import time
from urllib.parse import quote, urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ENDPOINTS = (
    'https://simbad.cds.unistra.fr/simbad/sim-tap/sync',
    'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',
)
DEFAULT_CONFIG = {'enabled': False, 'timeout': 5.0, 'max_requests': 12,
                  'max_rows': 256, 'max_response_bytes': 1024 * 1024}
FIELD_UNITS = {
    'spectral_type': None, 'rotation_period': 'day', 'magnetic_cycle_period': 'day',
    'luminosity': 'solLum', 'b_v': 'mag', 'vsini': 'km/s',
    'stellar_radius': 'solRad', 'teff': 'K', 'rhk_prime': '', 'log_rhk_prime': 'dex',
}
_SUPPORTED = {'spectral_type', 'vsini', 'teff', 'b_v'}
_UNSUPPORTED_REASONS = {
    'rotation_period': 'No dedicated rotation-period measurement is supported; generic mesVar periods are not rotation periods.',
    'magnetic_cycle_period': 'No dedicated magnetic-cycle measurement is supported; generic variability periods are not magnetic cycles.',
    'stellar_radius': 'Physical radius is not supplied by this bounded lookup; mesDiameter angular diameters are not stellar radii.',
    'luminosity': 'No documented physical-luminosity column is supported; luminosity class is not luminosity.',
    'rhk_prime': 'No dedicated RHK-prime measurement is supported by this SIMBAD schema reader.',
    'log_rhk_prime': 'No dedicated log RHK-prime measurement is supported by this SIMBAD schema reader.',
}
_DOCS = ['https://simbad.unistra.fr/',
         'https://docs.astropy.org/projects/astroquery/en/stable/simbad/simbad.html',
         'https://simbad.idia.ac.za/simbad/sim-display?data=meas']


class _QueryFailure(Exception):
    pass


class _BudgetExhausted(Exception):
    pass


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def _unavailable(field, reason):
    return {'value': None, 'uncertainty': None, 'unit': FIELD_UNITS.get(field),
            'source': None, 'source_url': None, 'bibcode': None, 'references': [],
            'uncertainty_source': None, 'explicit': False, 'unavailable_reason': reason}


def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def _identifier(value):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
        raise _QueryFailure('Unsupported TAP schema identifier')
    return '"' + value + '"'


def _target_names(target):
    """Only exact identifiers; normalize common catalogue-prefix spacing."""
    names = [target.strip()]
    match = re.fullmatch(r'(HD|HIP|GJ|GL|HR|SAO|BD|CD)\s*(\d+)', names[0], re.IGNORECASE)
    if match:
        catalogue, number = match.group(1).upper(), int(match.group(2))
        names.extend([catalogue + ' ' + str(number), catalogue + ' ' + format(number, '6d')])
    match = re.fullmatch(r'(TYC)\s*(\d+-\d+-\d+)', names[0], re.IGNORECASE)
    if match:
        names.append(match.group(1).upper() + ' ' + match.group(2))
    return list(dict.fromkeys(names))


class _Client:
    def __init__(self, config, attempts):
        self.config, self.attempts = config, attempts
        self.requests = 0
        self.schemas = {}

    def query(self, endpoint, query, purpose, rows=None):
        if self.requests >= self.config['max_requests']:
            raise _BudgetExhausted('SIMBAD maximum request count reached')
        rows = min(rows or self.config['max_rows'], self.config['max_rows'])
        self.requests += 1
        attempt = {'endpoint': endpoint, 'purpose': purpose, 'query': query,
                   'status': 'pending', 'max_rows': rows}
        self.attempts.append(attempt)
        started = time.monotonic()
        try:
            payload = urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'json',
                                 'MAXREC': rows, 'QUERY': query}).encode('utf-8')
            request = Request(endpoint, data=payload, headers={
                'Content-Type': 'application/x-www-form-urlencoded', 'Accept': 'application/json',
                'User-Agent': 'astroemperor optional stellar metadata'})
            with urlopen(request, timeout=self.config['timeout']) as response:
                content = response.read(self.config['max_response_bytes'] + 1)
            if len(content) > self.config['max_response_bytes']:
                raise _QueryFailure('SIMBAD response byte limit exceeded')
            result = json.loads(content.decode('utf-8'))
            if not isinstance(result, dict) or not isinstance(result.get('metadata'), list) or not isinstance(result.get('data'), list):
                raise _QueryFailure('SIMBAD returned no TAP JSON table')
            names = [column['name'].lower() for column in result['metadata']]
            if len(names) != len(set(names)):
                raise _QueryFailure('SIMBAD returned ambiguous column names')
            if len(result['data']) > rows:
                raise _QueryFailure('SIMBAD response row limit exceeded')
            table = []
            for row in result['data']:
                if not isinstance(row, list) or len(row) != len(names):
                    raise _QueryFailure('SIMBAD returned a malformed row')
                table.append(dict(zip(names, row)))
            attempt.update(status='ok', row_count=len(table), response_bytes=len(content),
                           bound_reached=len(table) == rows)
            return table
        except Exception as exc:
            attempt.update(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:240])
            if isinstance(exc, HTTPError):
                # TAP reports ADQL parser errors in its response body. Retain a
                # small bounded excerpt so a 400 is distinguishable from an
                # unavailable service without reading an unbounded error page.
                attempt['http_status'] = exc.code
                try:
                    attempt['response_body_excerpt'] = exc.read(
                        min(self.config['max_response_bytes'], 2048)).decode('utf-8', errors='replace')
                except (OSError, ValueError):
                    pass
                finally:
                    exc.close()
            raise _QueryFailure(attempt['error']) from exc
        finally:
            attempt['elapsed_seconds'] = time.monotonic() - started

    def schema(self, endpoint):
        if endpoint in self.schemas:
            return self.schemas[endpoint]
        # Fixed, documented tables only; no keyword scan of the whole archive.
        query = ("SELECT TOP {rows} table_name,column_name,unit,ucd,description FROM TAP_SCHEMA.columns "
                 "WHERE table_name IN ('basic','ident','mesRot','mesFe_h','flux','filter') "
                 "ORDER BY table_name,column_name").format(rows=self.config['max_rows'])
        schema = {}
        for row in self.query(endpoint, query, 'schema'):
            table, column = row.get('table_name'), row.get('column_name')
            if not isinstance(table, str) or not isinstance(column, str):
                continue
            # Retain actual case for ADQL quoted identifiers.
            group = schema.setdefault(table.lower(), {'name': table, 'columns': {}})
            group['columns'][column.lower()] = dict(row, name=column)
        self.schemas[endpoint] = schema
        return schema


def _column(schema, table, *alternatives):
    for name in alternatives:
        found = schema.get(table.lower(), {}).get('columns', {}).get(name.lower())
        if found:
            return found
    return None


def _table_name(schema, table):
    return _identifier(schema[table.lower()]['name'])


def _reference(endpoint, main_id, table, column, bibcode):
    source_url = endpoint.split('/sim-tap/')[0] + '/sim-id?' + urlencode({'Ident': main_id})
    bibcode = str(bibcode).strip() if bibcode is not None else None
    bibcode = bibcode or None
    refs = [source_url, 'https://doi.org/10.1051/aas:2000332']
    citations = [{'source': 'SIMBAD record', 'url': source_url},
                 {'source': 'SIMBAD database description', 'bibcode': '2000A&AS..143....9W',
                  'url': refs[1]}]
    if bibcode:
        refs.append('https://ui.adsabs.harvard.edu/abs/' + quote(bibcode, safe='') + '/abstract')
        citations.append({'source': 'primary measurement', 'bibcode': bibcode, 'url': refs[-1]})
    return {'source': 'SIMBAD ' + table + '.' + column, 'source_url': source_url,
            'reference_url': source_url, 'bibcode': bibcode, 'references': refs,
            'citation': bibcode or ('SIMBAD record: ' + main_id), 'citations': citations,
            'endpoint': endpoint, 'provenance': {'service': 'SIMBAD', 'endpoint': endpoint,
                                               'main_id': main_id, 'table': table, 'column': column},
            'retrieved_at': datetime.now(timezone.utc).isoformat()}


def _entry(value, error, unit, reference):
    error = _number(error)
    error = error if error is not None and error >= 0 else None
    return dict(reference, value=value, uncertainty=error, unit=unit, explicit=False,
                uncertainty_source=reference['source'] + ' (same measurement row)' if error is not None else None,
                uncertainty_bibcode=reference['bibcode'] if error is not None else None,
                uncertainty_kind='reported_same_measurement' if error is not None else None,
                measurement_kind='catalogue_measurement',
                unavailable_reason=None)


def _unit_factor(metadata, canonical):
    raw = str(metadata.get('unit') or '').lower().replace(' ', '')
    if canonical == 'km/s':
        if raw in ('', 'km/s', 'km.s-1', 'kms-1', 'km.s**-1', 'km*s**(-1)'):
            return 1.0
        if raw in ('m/s', 'm.s-1', 'ms-1', 'm.s**-1'):
            return 0.001
    # SIMBAD TAP_SCHEMA currently labels mesFe_h.teff as "unit-degK".
    if canonical == 'K' and raw in ('', 'k', 'kelvin', 'unit-degk'):
        return 1.0
    return None


def _measurements(client, endpoint, schema, oid, main_id, table, field, value_names, error_names,
                  unit, limitations):
    value = _column(schema, table, *value_names)
    identity = _column(schema, table, 'oidref')
    if value is None or identity is None:
        return None
    factor = _unit_factor(value, unit)
    if factor is None:
        limitations.append(field + ': unsupported SIMBAD unit ' + str(value.get('unit')))
        return None
    error = _column(schema, table, *error_names)
    bibliography = _column(schema, table, 'bibcode')
    upper = _column(schema, table, 'upvsini', 'up_vsini', 'upperlimit') if field == 'vsini' else None
    # VALUE is reserved in ADQL, including when used as a result alias.
    selections = [_identifier(value['name']) + ' AS ' + _identifier('value')]
    for column, alias in ((error, 'error'), (bibliography, 'bibcode'), (upper, 'upper_limit')):
        if column:
            selections.append(_identifier(column['name']) + ' AS ' + _identifier(alias))
    limit = min(client.config['max_rows'], 32)
    query = 'SELECT TOP ' + str(limit) + ' ' + ','.join(selections) + ' FROM ' + _table_name(schema, table)
    query += ' WHERE ' + _identifier(identity['name']) + '=' + str(oid)
    if bibliography:
        query += ' ORDER BY ' + _identifier(bibliography['name']) + ' DESC'
    candidates = []
    for row in client.query(endpoint, query, field, limit):
        numeric = _number(row.get('value'))
        if row.get('upper_limit') and str(row['upper_limit']).strip() not in ('', '='):
            limitations.append(field + ': a reported limit was not treated as a point measurement')
            continue
        if numeric is None or numeric < 0 or (field == 'teff' and numeric == 0):
            continue
        uncertainty = _number(row.get('error'))
        reference = _reference(endpoint, main_id, schema[table.lower()]['name'], value['name'], row.get('bibcode'))
        candidate = _entry(numeric * factor, uncertainty * factor if uncertainty is not None else None,
                           unit, reference)
        candidate['reported_unit'] = value.get('unit')
        candidates.append(candidate)
    if not candidates:
        return None
    # No averaging and no scatter-derived uncertainty. Keep bounded alternatives.
    candidates.sort(key=lambda item: (item['bibcode'] or '',
                                     -(item['uncertainty'] if item['uncertainty'] is not None else math.inf)), reverse=True)
    chosen = dict(candidates[0])
    chosen['selection_method'] = 'latest publication bibcode within bounded results; ties smaller reported uncertainty'
    chosen['alternatives'] = candidates[1:]
    if len(candidates) > 1:
        limitations.append(field + ': multiple literature measurements retained; no comprehensive reconciliation performed')
    return chosen


def _colour(client, endpoint, schema, oid, main_id, limitations):
    needed = {name: _column(schema, 'flux', name) for name in ('filter', 'flux', 'oidref')}
    if not all(needed.values()):
        return None
    error = _column(schema, 'flux', 'flux_err', 'flux_error')
    bibliography = _column(schema, 'flux', 'bibcode')
    selections = ['f.' + _identifier(needed['filter']['name']) + ' AS band',
                  'f.' + _identifier(needed['flux']['name']) + ' AS magnitude']
    for column, alias in ((error, 'error'), (bibliography, 'bibcode')):
        if column:
            selections.append('f.' + _identifier(column['name']) + ' AS ' + alias)
    filter_name = _column(schema, 'filter', 'filtername')
    filter_unit = _column(schema, 'filter', 'unit')
    joined = filter_name is not None and filter_unit is not None
    if joined:
        selections.append('p.' + _identifier(filter_unit['name']) + ' AS photometric_unit')
    limit = min(client.config['max_rows'], 32)
    query = 'SELECT TOP ' + str(limit) + ' ' + ','.join(selections) + ' FROM ' + _table_name(schema, 'flux') + ' AS f'
    if joined:
        query += (' LEFT JOIN ' + _table_name(schema, 'filter') + ' AS p ON f.' +
                  _identifier(needed['filter']['name']) + '=p.' + _identifier(filter_name['name']))
    query += (' WHERE f.' + _identifier(needed['oidref']['name']) + '=' + str(oid) +
              ' AND f.' + _identifier(needed['filter']['name']) + " IN ('B','V')")
    if bibliography:
        # SIMBAD's ADQL ordering accepts the selected alias here, whereas a
        # qualified joined-table column is rejected by its parser.
        query += ' ORDER BY ' + _identifier('bibcode') + ' DESC'
    bands = {}
    for row in client.query(endpoint, query, 'b_v', limit):
        band = str(row.get('band', '')).strip()
        value = _number(row.get('magnitude'))
        photometric_unit = str(row.get('photometric_unit') or '').lower().strip()
        # Johnson B,V in SIMBAD flux are documented magnitudes. If the live
        # filter schema explicitly disagrees, decline the conversion.
        if value is None or band not in ('B', 'V') or photometric_unit not in ('', 'mag', 'magnitude'):
            continue
        if band not in bands:
            bands[band] = row
    if not all(name in bands for name in ('B', 'V')):
        return None
    b, v = bands['B'], bands['V']
    eb, ev = _number(b.get('error')), _number(v.get('error'))
    uncertainty = math.hypot(eb, ev) if eb is not None and ev is not None and min(eb, ev) >= 0 else None
    refs = [_reference(endpoint, main_id, 'flux', band, bands[band].get('bibcode')) for band in ('B', 'V')]
    result = _entry(float(b['magnitude']) - float(v['magnitude']), uncertainty, 'mag', refs[0])
    result.update(bibcode=None, bibcodes=[ref['bibcode'] for ref in refs],
                  references=list(dict.fromkeys(url for ref in refs for url in ref['references'])),
                  citations=[item for ref in refs for item in ref['citations']],
                  citation='SIMBAD Johnson B,V photometry: ' + ', '.join(str(ref['bibcode'] or 'bibcode unavailable') for ref in refs),
                  source='SIMBAD Johnson B minus V magnitudes',
                  components={band: _entry(float(bands[band]['magnitude']), bands[band].get('error'), 'mag', refs[i])
                              for i, band in enumerate(('B', 'V'))},
                  method='B-V = B - V; uncertainty = hypot(sigma_B,sigma_V) assuming independent errors',
                  uncertainty_source='quadrature of independently reported B,V magnitude errors' if uncertainty is not None else None,
                  uncertainty_kind='propagated_independent_photometry' if uncertainty is not None else None,
                  uncertainty_assumptions=['Independent B,V magnitude errors; no added calibration for covariance, variability or non-simultaneity.'],
                  measurement_kind='derived_catalogue_colour',
                  uncertainty_bibcode=None)
    result['provenance'] = dict(result['provenance'], operation='B magnitude minus V magnitude',
                                components=result['components'], bibcodes=result['bibcodes'])
    limitations.append('B-V is derived from catalogue magnitudes; independent errors are assumed and variability, covariance, and non-simultaneity are not calibrated.')
    return result


def query_simbad_metadata(target, fields=None, config=None):
    """Return bounded, provenance-bearing SIMBAD metadata without required extras.

    Requests are disabled unless ``config['enabled'] is True``. ``timeout`` is
    per HTTP request (seconds), ``max_requests`` covers both sites together,
    ``max_rows`` bounds every TAP table, and ``max_response_bytes`` bounds each
    response. A query/connection failure permits the mirror; absent measurements
    or an absent/ambiguous exact identifier do not trigger archive searching.
    Already retrieved French values survive a later request failure and are not
    replaced by mirror values. Errors and exhausted limits return diagnostics.
    """
    requested = list(FIELD_UNITS if fields is None else ([fields] if isinstance(fields, str) else fields))
    requested = list(dict.fromkeys(requested))
    result = {'fields': {name: _unavailable(name, 'not_retrieved') for name in requested},
              'attempts': [], 'limitations': [], 'target': target, 'status': 'disabled',
              'documentation': list(_DOCS)}
    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    if cfg['enabled'] is not True:
        for entry in result['fields'].values():
            entry['unavailable_reason'] = 'simbad_lookup_disabled'
        return result
    try:
        if not isinstance(target, str) or not target.strip() or len(target) > 200:
            raise ValueError('SIMBAD target must be a nonempty identifier of at most 200 characters')
        bounds = {'timeout': (0, 60), 'max_requests': (1, 32), 'max_rows': (2, 1000),
                  'max_response_bytes': (128, 8 * 1024 * 1024)}
        for key, (low, high) in bounds.items():
            value = _number(cfg[key])
            if value is None or (value <= low if key == 'timeout' else value < low) or value > high:
                raise ValueError('SIMBAD ' + key + ' outside bounded allowed range')
            if key != 'timeout' and (not isinstance(cfg[key], int) or isinstance(cfg[key], bool)):
                raise ValueError('SIMBAD ' + key + ' must be an integer')
    except (TypeError, ValueError) as exc:
        result.update(status='skipped_invalid_configuration')
        result['limitations'].append(str(exc))
        return result
    for name in requested:
        if name not in _SUPPORTED:
            reason = _UNSUPPORTED_REASONS.get(name, 'Unsupported requested canonical field')
            result['fields'][name]['unavailable_reason'] = reason
            result['limitations'].append(name + ': ' + reason)
    if not _SUPPORTED.intersection(requested):
        result['status'] = 'no_supported_fields'
        return result
    client = _Client(cfg, result['attempts'])
    primary_id = None
    for endpoint in ENDPOINTS:
        try:
            schema = client.schema(endpoint)
            oid = _column(schema, 'basic', 'oid')
            main = _column(schema, 'basic', 'main_id')
            ident = _column(schema, 'ident', 'id')
            oidref = _column(schema, 'ident', 'oidref')
            if not all((oid, main, ident, oidref)):
                result['status'] = 'unavailable'
                result['limitations'].append('Required exact-identifier schema columns unavailable within the configured row bound.')
                break
            spectral = _column(schema, 'basic', 'sp_type') if 'spectral_type' in requested else None
            spectral_ref = _column(schema, 'basic', 'sp_bibcode') if spectral else None
            selections = ['b.' + _identifier(oid['name']) + ' AS object_id',
                          'b.' + _identifier(main['name']) + ' AS main_id']
            for column, alias in ((spectral, 'spectral_type'), (spectral_ref, 'spectral_bibcode')):
                if column:
                    selections.append('b.' + _identifier(column['name']) + ' AS ' + alias)
            names = ','.join(_literal(name) for name in _target_names(target))
            query = ('SELECT TOP 2 ' + ','.join(selections) + ' FROM ' + _table_name(schema, 'basic') +
                     ' AS b WHERE b.' + _identifier(oid['name']) + ' IN (SELECT i.' + _identifier(oidref['name']) +
                     ' FROM ' + _table_name(schema, 'ident') + ' AS i WHERE i.' + _identifier(ident['name']) +
                     ' IN (' + names + '))')
            objects = client.query(endpoint, query, 'identifier', 2)
            if len(objects) != 1:
                result['status'] = 'not_found' if not objects else 'unavailable'
                result['identifier_status'] = 'absent' if not objects else 'ambiguous'
                result['limitations'].append('Exact identifier resolved to ' + str(len(objects)) + ' objects; no measurements assigned.')
                break
            obj = objects[0]
            object_number = _number(obj.get('object_id'))
            if object_number is None or object_number < 0 or object_number != int(object_number) or not obj.get('main_id'):
                raise _QueryFailure('Invalid resolved SIMBAD object identity')
            main_id = str(obj['main_id'])
            normalized = ' '.join(main_id.split()).casefold()
            if primary_id is not None and normalized != primary_id:
                result['limitations'].append('Mirror resolved a different primary identifier; partial values were preserved without merging identities.')
                result['status'] = 'mirror_identity_mismatch'
                break
            primary_id = normalized
            result.setdefault('resolved_identifier', {'main_id': main_id, 'object_id': int(object_number), 'endpoint': endpoint})
            if spectral and str(obj.get('spectral_type') or '').strip() and result['fields']['spectral_type']['value'] is None:
                reference = _reference(endpoint, main_id, 'basic', spectral['name'], obj.get('spectral_bibcode'))
                result['fields']['spectral_type'] = _entry(str(obj['spectral_type']).strip(), None, None, reference)
                result['fields']['spectral_type']['measurement_kind'] = 'catalogue_classification'
            if 'vsini' in requested and result['fields']['vsini']['value'] is None:
                entry = _measurements(client, endpoint, schema, int(object_number), main_id, 'mesRot', 'vsini',
                                      ('vsini',), ('vsini_err', 'err'), 'km/s', result['limitations'])
                if entry:
                    result['fields']['vsini'] = entry
            if 'teff' in requested and result['fields']['teff']['value'] is None:
                entry = _measurements(client, endpoint, schema, int(object_number), main_id, 'mesFe_h', 'teff',
                                      ('teff',), ('teff_err', 'teff_error', 'e_teff'), 'K', result['limitations'])
                if entry:
                    result['fields']['teff'] = entry
            if 'b_v' in requested and result['fields']['b_v']['value'] is None:
                entry = _colour(client, endpoint, schema, int(object_number), main_id, result['limitations'])
                if entry:
                    result['fields']['b_v'] = entry
            result['status'] = 'completed'
            break
        except _BudgetExhausted as exc:
            result['status'] = 'request_budget_exhausted'
            result['limitations'].append(str(exc))
            break
        except _QueryFailure as exc:
            result['status'] = 'failed'
            result['limitations'].append(endpoint + ': ' + str(exc))
            continue
    completed = result['status'] == 'completed'
    for name, entry in result['fields'].items():
        if entry['value'] is None and entry['unavailable_reason'] == 'not_retrieved':
            entry['unavailable_reason'] = 'no_supported_measurement_returned' if completed else result['status']
        if entry['value'] is not None and not entry.get('bibcode') and not any(entry.get('bibcodes', [])):
            result['limitations'].append(name + ': primary bibliographic reference unavailable; SIMBAD record URL retained')
    result['limitations'] = list(dict.fromkeys(result['limitations']))
    if completed:
        result['status'] = ('ok' if all(entry['value'] is not None for entry in result['fields'].values())
                            else 'partial')
    return result
