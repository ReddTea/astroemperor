"""Small opt-in catalogue/SIMBAD enrichment, with per-field saved provenance."""
from datetime import datetime, timezone
import json
from pathlib import Path

from .activity_inputs import _normal_stellar, stellar_information


RELEVANT_FIELDS = ('rotation_period', 'magnetic_cycle_period', 'spectral_type',
                   'luminosity', 'b_v', 'vsini', 'stellar_radius', 'teff',
                   'rhk_prime', 'log_rhk_prime')


def _now():
    return datetime.now(timezone.utc)


def enrich_stellar_information(path, target, am_directory, *, explicit=None,
                               local_metadata=None, config=None):
    """Fill unavailable fields: local AM catalogue first, then optional SIMBAD.

    ``stellar_catalogue`` and ``simbad`` flags both default to False. User and
    saved values retain precedence. Unsupported measurements remain unavailable.
    Bad or missing source data never abort the numerical analysis. Request-cache
    records preserve negative results so every alternative does not repeat them.
    """
    cfg = dict(config or {})
    for flag in ('stellar_catalogue', 'simbad'):
        if not isinstance(cfg.get(flag, False), bool):
            raise ValueError(flag + ' must be a boolean')
    path = Path(path)
    merged = _normal_stellar(local_metadata)
    current = stellar_information(path, explicit=explicit, local_metadata=merged, save=False)
    retrieval = current.get('metadata_retrieval', {})

    def apply_fields(report):
        nonlocal current, merged
        for field, entry in _normal_stellar(report.get('fields', {})).items():
            existing = current['fields'].get(field, {})
            if entry.get('value') is None or existing.get('value') is not None or existing.get('explicit'):
                continue
            proposed = dict(merged, **{field: entry})
            try:
                prospective = stellar_information(path, explicit=explicit,
                                                   local_metadata=proposed, save=False)
            except (TypeError, ValueError) as exc:
                report.setdefault('limitations', []).append('Skipped invalid ' + field + ': ' + str(exc))
                continue
            merged, current = proposed, prospective

    if cfg.get('stellar_catalogue', False):
        from .stellar_catalogues import read_local_stellar_metadata
        options = dict(cfg.get('stellar_catalogue_config', {}), enabled=True)
        try:
            report = read_local_stellar_metadata(am_directory, target=target, config=options)
        except Exception as exc:
            report = {'fields': {}, 'attempts': [], 'status': 'failed',
                      'limitations': ['Local stellar catalogue unavailable: ' + type(exc).__name__ + ': ' + str(exc)]}
        apply_fields(report)
        retrieval['stellar_catalogue'] = {'target': target, 'retrieved_at': _now().isoformat(), 'result': report}

    if cfg.get('simbad', False):
        options = dict(cfg.get('simbad_config', {}), enabled=True)
        fields = options.get('fields', RELEVANT_FIELDS)
        if not isinstance(fields, (list, tuple)) or any(field not in RELEVANT_FIELDS for field in fields):
            raise ValueError('simbad_config.fields must list canonical supported stellar fields')
        needed = [field for field in fields if current['fields'][field]['value'] is None
                  and not current['fields'][field].get('explicit')]
        query_target = options.get('target', target)
        request_options = {key: value for key, value in options.items()
                           if key not in ('enabled', 'fields', 'target', 'refresh', 'cache_days', 'failure_cache_seconds')}
        cached = retrieval.get('simbad', {})
        fresh = False
        if cached and not options.get('refresh', False):
            try:
                age = (_now() - datetime.fromisoformat(cached['retrieved_at'])).total_seconds()
                failed = cached.get('result', {}).get('status') not in ('ok', 'partial', 'not_found', 'no_supported_fields')
                ttl = float(options.get('failure_cache_seconds', 3600) if failed else
                            options.get('cache_days', 30) * 86400)
                fresh = (0 <= age < ttl and cached.get('target') == query_target and
                         cached.get('request_options', {}) == request_options and
                         set(needed).issubset(cached.get('requested_fields', [])))
            except (KeyError, TypeError, ValueError):
                pass
        if needed and fresh:
            report = dict(cached['result'])
            apply_fields(report)
            retrieval['simbad']['last_use'] = 'cached'
        elif needed:
            from .stellar_simbad import query_simbad_metadata
            try:
                report = query_simbad_metadata(query_target, fields=needed, config=options)
            except Exception as exc:
                report = {'fields': {}, 'attempts': [], 'status': 'failed',
                          'limitations': ['SIMBAD unavailable: ' + type(exc).__name__ + ': ' + str(exc)]}
            apply_fields(report)
            retrieval['simbad'] = {'target': query_target, 'retrieved_at': _now().isoformat(),
                                   'requested_fields': needed, 'request_options': request_options,
                                   'last_use': 'queried', 'result': report}
        else:
            retrieval['simbad_last_action'] = 'skipped: requested fields already supplied or explicitly unavailable'

    current['metadata_retrieval'] = retrieval
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2, allow_nan=False) + '\n')
    return current
