"""Additive, provisional acquisition scope for Gaia targets without accepted IDs.

Every saved DR4 neighbourhood/cone alternative is retained. DR3 identifiers are
query prerequisites, never copied into the DR4 slot. Candidate acquisition does
not alter the frozen cohort, select a counterpart, or admit a scientific run.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import re
import time

from .downloads import PRODUCTS
from .state import write_json

SCHEMA = 'gaia-manager-provisional-candidate-acquisition-v1'
_PINS = {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('Candidate IDs must remain exact integer strings')
    text = str(value)
    if not re.fullmatch(r'[1-9][0-9]*', text) or int(text) > 2**63 - 1:
        raise ValueError('Invalid Gaia int64 candidate ID')
    return text


def separation_arcsec(ra, dec, other_ra, other_dec):
    a, b, c, d = map(math.radians, (ra, dec, other_ra, other_dec))
    h = math.sin((b-d)/2)**2 + math.cos(b)*math.cos(d)*math.sin((a-c)/2)**2
    return math.degrees(2*math.asin(min(1., math.sqrt(max(0., h)))))*3600


def read(path):
    return json.loads(Path(path).read_text())


def pin(path, expected=None):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    cached = _PINS.get(str(path))
    if cached and cached[0] == signature:
        checksum = cached[1]
    else:
        checksum = sha(path)
        after = path.stat()
        if signature != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('Evidence changed during checksum verification')
        _PINS[str(path)] = (signature, checksum)
    if expected is not None and checksum != expected:
        raise ValueError('Candidate evidence checksum changed: ' + str(path))
    return {'path': str(path), 'sha256': checksum, 'bytes': path.stat().st_size}


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _rows(value):
    if isinstance(value, list):
        return [(row.get('target'), row) for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        return [(name, row) for name, row in value.items() if isinstance(row, dict)]
    return []


class Collector:
    def __init__(self, targets):
        self.targets = {target: {'dr3_ids': {}, 'candidates': {}, 'coordinates': {}, 'locator_requests': []} for target in targets}
        self.evidence = {}
        self.issues = []

    def source(self, path, expected=None, *, raw=None):
        if raw is None:
            source = pin(path, expected)
        else:
            checksum = hashlib.sha256(raw).hexdigest()
            if expected is not None and checksum != expected:
                raise ValueError('Candidate evidence checksum changed')
            source = {'path': str(Path(path).resolve()), 'sha256': checksum, 'bytes': len(raw)}
        self.evidence[source['sha256']] = source
        return source

    def identifier(self, target, value, release, source, location, row=None):
        if target not in self.targets or value is None:
            return
        try:
            sid = exact_id(value)
        except ValueError:
            self.issues.append({'target': target, 'evidence_sha256': source['sha256'],
                                'location': location, 'reason': 'Nonexact identifier retained only in source evidence'})
            return
        bucket = self.targets[target]['dr3_ids' if release == 'DR3' else 'candidates']
        proof = {'evidence_sha256': source['sha256'], 'location': location,
                 'origin': release, 'scientific_identity_accepted': False}
        if row is not None:
            proof['saved_row'] = row
        if proof not in bucket.setdefault(sid, []):
            bucket[sid].append(proof)

    def coordinate(self, target, ra, dec, source, location, *, epoch=None, kind=None, radius=None):
        if target not in self.targets:
            return
        ra, dec = _finite(ra), _finite(dec)
        if ra is None or dec is None or not 0 <= ra < 360 or not -90 <= dec <= 90:
            return
        key = (ra, dec, str(epoch), str(kind))
        evidence = {'evidence_sha256': source['sha256'], 'location': location}
        item = self.targets[target]['coordinates'].setdefault(key,
            {'ra_deg': ra, 'dec_deg': dec, 'epoch_claim': epoch, 'kind': kind or 'saved_coordinate',
             'scientific_identity_accepted': False, 'evidence': []})
        if radius is not None:
            item['minimum_radius_arcsec'] = float(radius)
        if evidence not in item['evidence']:
            item['evidence'].append(evidence)

    def record(self, target, row, source, location='', release=None):
        """Read only explicit release-labelled IDs and source-bound positions."""
        if target not in self.targets:
            return
        if isinstance(row, list):
            for i, value in enumerate(row):
                self.record(target, value, source, location + '/' + str(i), release)
            return
        if not isinstance(row, dict):
            if isinstance(row, str):
                for value in re.findall(r'\bGaia\s+DR3\s+([0-9]+)\b', row):
                    self.identifier(target, value, 'DR3', source, location)
            return
        for key in ('gaia_dr3_id', 'dr3_id', 'dr3_source_id', 'candidate_dr3_id_string'):
            if row.get(key) is not None:
                self.identifier(target, row[key], 'DR3', source, location + '/' + key)
        for key in ('dr4_candidate', 'gaia_dr4_id', 'candidate_dr4_id_string', 'accepted_dr4_id_string'):
            if row.get(key) is not None:
                self.identifier(target, row[key], 'DR4', source, location + '/' + key)
        for key in ('candidate_source_ids', 'dr4_candidate_ids'):
            for value in row.get(key, []) or []:
                self.identifier(target, value, 'DR4', source, location + '/' + key)
        for key in ('gaia_dr3', 'gaia_dr3_identifiers', 'gaia_dr3_ids', 'dr3_ids'):
            values = row.get(key, []) or []
            values = [values] if isinstance(values, (str, int)) else values
            for value in values:
                self.identifier(target, value, 'DR3', source, location + '/' + key)
        if row.get('source_id') is not None and release in ('DR3', 'DR4'):
            self.identifier(target, row['source_id'], release, source, location + '/source_id', row)
        # Returned DR4 neighbours are candidate payloads, not new search
        # centres: repeated runs must not grow an unbounded friend-of-friend
        # sky region. Original labelled locators remain the finite cone scope.
        if release != 'DR4':
            self.coordinate(target, row.get('ra_deg', row.get('ra')), row.get('dec_deg', row.get('dec')),
                            source, location, epoch=row.get('ref_epoch', row.get('epoch')), kind=release,
                            radius=row.get('minimum_radius_arcsec'))
        self.coordinate(target, row.get('commanded_ra_deg'), row.get('commanded_dec_deg'),
                        source, location, epoch=row.get('coordinate_fields', {}).get('HIERARCH ESO TEL TARG EPOCH'),
                        kind='original_observation_commanded_pointing')
        if isinstance(row.get('ra'), dict) and isinstance(row.get('dec'), dict):
            self.coordinate(target, row['ra'].get('value'), row['dec'].get('value'), source,
                            location + '/sourced_fields', kind='sourced_stellar_coordinate')
        for key, value in row.items():
            child_release = release
            if key in ('forward_alternatives', 'reverse_alternatives', 'all_reverse_neighbourhood_rows'):
                child_release = 'DR4'
            self.record(target, value, source, location + '/' + str(key), child_release)

    def document(self, path, *, default_release=None):
        raw = Path(path).read_bytes()
        source = self.source(path, raw=raw)
        value = json.loads(raw)
        if not isinstance(value, dict):
            return
        for field in ('targets', 'unresolved'):
            for target, row in _rows(value.get(field, [])):
                self.record(target, row, source, '/' + field + '/' + str(target), default_release)
        # Saved explicit DR4 cone evidence keeps the label inside its center.
        cones = value.get('cones', []) or []
        cones = list(cones.values()) if isinstance(cones, dict) else cones
        for i, cone in enumerate(cones):
            if not isinstance(cone, dict):
                continue
            center = cone.get('center', {})
            target = center.get('target')
            self.coordinate(target, center.get('ra_deg'), center.get('dec_deg'), source,
                            '/cones/' + str(i) + '/center', kind='saved_DR4_cone_center')
            self.record(target, center, source, '/cones/' + str(i) + '/center', 'DR4')
            for j, member in enumerate(cone.get('sources', [])):
                self.record(target, member.get('source', member), source,
                            '/cones/' + str(i) + '/sources/' + str(j), 'DR4')
        # Target-labelled HATS Gaia recovery summaries contain DR3 cone rows.
        if Path(path).name in ('gaia_all_results.json', 'gaia_pilot_results.json'):
            for target, row in _rows(value.get('targets', [])):
                self.record(target, row, source, '/targets/' + str(target), 'DR3')
        # Component/alias summaries contain exact, possibly multiple object IDs.
        for target, row in _rows(value.get('candidates', [])):
            self.record(target, row, source, '/candidates/' + str(target), default_release)
        # Saved crowding batches are OR-unions of cones. Geometrically assign
        # each returned source to every covered target, never all batch targets.
        batches = value.get('batches', {})
        for name, batch in batches.items() if isinstance(batches, dict) else []:
            query = batch.get('metadata', {}).get('query', '')
            if not re.search(r'FROM\s+gaiadr4\.', query, re.I):
                continue
            circles = re.findall(r"CIRCLE\s*\(\s*'ICRS'\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)", query, re.I)
            targets = batch.get('case_targets', [])
            if len(circles) != len(targets):
                self.issues.append({'evidence_sha256': source['sha256'], 'reason': 'Saved cone-to-target ordering is ambiguous'})
                continue
            for target, circle in zip(targets, circles):
                ra, dec, radius = map(float, circle)
                self.coordinate(target, ra, dec, source, '/batches/' + str(name), kind='saved_DR4_cone_center')
                for i, candidate in enumerate(batch.get('rows', [])):
                    a, b = _finite(candidate.get('ra')), _finite(candidate.get('dec'))
                    if a is not None and b is not None and separation_arcsec(ra, dec, a, b) <= radius*3600 + 1e-5:
                        self.record(target, candidate, source, '/batches/' + str(name) + '/rows/' + str(i), 'DR4')
        return value

    def neighbourhood_document(self, path):
        """Join raw saved relationship rows against every known target DR3 ID."""
        raw = Path(path).read_bytes()
        source = self.source(path, raw=raw)
        value = json.loads(raw)
        by_dr3 = defaultdict(list)
        for target, record in self.targets.items():
            for sid in record['dr3_ids']:
                by_dr3[sid].append(target)
        def visit(node, location=''):
            if isinstance(node, dict):
                if node.get('dr3_source_id') is not None and node.get('source_id') is not None:
                    try:
                        dr3 = exact_id(node['dr3_source_id'])
                    except ValueError:
                        dr3 = None
                    for target in by_dr3.get(dr3, []):
                        self.identifier(target, node['source_id'], 'DR4', source, location, node)
                for key, item in node.items():
                    visit(item, location + '/' + str(key))
            elif isinstance(node, list):
                for i, item in enumerate(node):
                    visit(item, location + '/' + str(i))
        visit(value)


def evidence_paths(config):
    repo = Path(config.get('repo_root', Path(__file__).resolve().parents[2]))
    private = repo / 'Private'
    patterns = {
        'gaia_identity_audit_20261203': ('results.json', 'crowding_results.json', 'selection.json'),
        'identity_dr3_recovery_20261203': ('alias_results.json', 'results.json', 'gaia_all_results.json',
            'gaia_pilot_results.json', 'commanded_coordinate_candidates.json', 'eso_headers_results.json'),
        'identity_resolution_pilot_20261203': ('saved_response_candidates.json', 'candidate_dr3_review.json'),
        'identity_gaia_followup_20261203_v2': ('plan.json', 'conditional_candidates.json'),
        'identity_unsealed127_20261203_v1': ('plan.json', 'supplement_review_v1.json', 'supplement_review_v2.json', 'supplement_review_v3.json'),
        'identity_unsealed127_components_20261203_v1': ('component_evidence_v1.json', 'hierarchy_evidence_v1.json'),
        'identity_unsealed127_cones_20261203_v1': ('plan.json', 'cone_evidence.json'),
        'unsealed_identity_query_plan_20261203': ('candidate_query_plan.json',),
    }
    paths = [private / directory / name for directory, names in patterns.items() for name in names]
    for directory in ('identity_gaia_followup_20261203_v2', 'identity_unsealed127_20261203_v1'):
        for pattern in ('forward-*.json', 'reverse-*.json'):
            paths.extend(sorted((private / directory).glob(pattern)))
    paths.extend(Path(path) for path in config.get('candidate_evidence_paths', []))
    return sorted({path.resolve() for path in paths if path.is_file()})


def original_observations(collector, config):
    """Recover native ESO pointings and exact public HARPS exposure locators."""
    bank = Path(config['bank_root'])
    root = bank / 'EMPRESS/master_RV'
    path = root / 'manifest.json'
    if not path.exists():
        return
    manifest = read(path)
    collector.source(path)
    base_radius = float(config.get('candidate_radius_arcsec', 30))
    for target, target_record in collector.targets.items():
        entry = manifest.get('target_files', {}).get(target)
        if not entry:
            continue
        try:
            supplied = root / entry['path']
            if not supplied.resolve().is_relative_to(root.resolve()):
                raise ValueError('Master target path escapes its generation')
            source = collector.source(supplied, entry['sha256'])
            value = json.loads(gzip.decompress(supplied.read_bytes()))
            if value.get('target') != target:
                raise ValueError('Original observation target differs')
            clusters, exposures = [], []
            for index, row in enumerate(value.get('measurements', [])):
                fields = row.get('original_fields', {})
                if row.get('source') == 'HARPS' and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+', str(row.get('exposure_id', ''))):
                    exposures.append((row['exposure_id'], index))
                # ESO TAP observation RA/DEC are retained in degree columns.
                if not str(row.get('source', '')).startswith('ESO'):
                    continue
                ra, dec = _finite(fields.get('RA')), _finite(fields.get('DEC'))
                if ra is None or dec is None or not 0 <= ra < 360 or not -90 <= dec <= 90:
                    continue
                label = (row.get('source'), fields.get('source_target', target))
                cluster = next((item for item in clusters if item['label'] == label and
                                separation_arcsec(item['ra'], item['dec'], ra, dec) <= 10), None)
                if cluster is None:
                    cluster = {'label': label, 'ra': ra, 'dec': dec, 'max_offset': 0., 'rows': []}
                    clusters.append(cluster)
                cluster['max_offset'] = max(cluster['max_offset'], separation_arcsec(cluster['ra'], cluster['dec'], ra, dec))
                cluster['rows'].append(index)
            for i, cluster in enumerate(clusters):
                collector.coordinate(target, cluster['ra'], cluster['dec'], source,
                    '/measurements/ESO_pointing_cluster/' + str(i) + '/rows=' + ','.join(map(str, cluster['rows'])),
                    kind='original_ESO_RV_source_pointing_degrees_native_epoch',
                    radius=base_radius + cluster['max_offset'])
            # Missing locators remain explicit requests for original headers;
            # no guessed source ID or name-to-nearest-star promotion is made.
            if not target_record['coordinates']:
                exposures = sorted(set(exposures))
                selected = [exposures[0], exposures[-1]] if len(exposures) > 1 else exposures
                for exposure, index in dict(selected).items():
                    target_record['locator_requests'].append({'type': 'eso_header', 'target': target,
                        'dp_id': 'HARPS.' + exposure, 'exposure_id': exposure,
                        'url': 'https://archive.eso.org/hdr?DpId=HARPS.' + exposure,
                        'evidence_sha256': source['sha256'], 'location': '/measurements/' + str(index)})
        except (ValueError, OSError, TypeError, KeyError) as error:
            collector.issues.append({'target': target, 'reason': 'Original observation recovery: ' + str(error)})


def original_harps_pointings(collector, config):
    """Read exact-label native RVBank sky coordinates before remote locators.

    READ.ME declares the first two position columns in degrees at J2000. An
    otherwise unlocated target receives a conservative finite two-arcminute
    cone because its motion to the DR4 epoch has not been reconciled. This is
    deliberately a provisional acquisition region, never an identity verdict.
    """
    root = Path(config['bank_root']) / 'HARPS'
    path = root / 'rvbank.dat'
    if not path.is_file():
        return
    source = collector.source(path)
    if (root / 'READ.ME').is_file():
        collector.source(root / 'READ.ME')
    clusters = defaultdict(list)
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            columns = line.split(maxsplit=4)
            if len(columns) < 3 or columns[0] not in collector.targets:
                continue
            target = columns[0]
            ra, dec = _finite(columns[1]), _finite(columns[2])
            if ra is None or dec is None or not 0 <= ra < 360 or not -90 <= dec <= 90:
                continue
            cluster = next((item for item in clusters[target]
                if separation_arcsec(ra, dec, item['ra'], item['dec']) <= 10), None)
            if cluster is None:
                cluster = {'ra': ra, 'dec': dec, 'max_offset': 0., 'rows': []}
                clusters[target].append(cluster)
            cluster['rows'].append(number)
            cluster['max_offset'] = max(cluster['max_offset'], separation_arcsec(ra, dec, cluster['ra'], cluster['dec']))
    for target, groups in clusters.items():
        existing = bool(collector.targets[target]['coordinates'])
        base = float(config.get('candidate_radius_arcsec', 30)) if existing else 110.
        for cluster in groups:
            collector.coordinate(target, cluster['ra'], cluster['dec'], source,
                '/rows/' + ','.join(map(str, cluster['rows'])), epoch='J2000 per HARPS READ.ME; motion to DR4 unresolved',
                kind='original_HARPS_RVBank_pointing_degrees', radius=min(120., base + cluster['max_offset']))


def build_plan(config, extra_evidence=()):
    canonical = Path(config['campaign_plan']).resolve()
    cohort = read(canonical)
    order = [target for target in cohort['target_order']
             if cohort['targets'][target].get('selected_source_id') is None]
    if len(order) != len(set(order)) or len(order) != config.get('candidate_expected_count', 243):
        raise ValueError('Provisional scope must retain the exact originally unresolved target denominator')
    collector = Collector(order)
    canonical_pin = collector.source(canonical)
    legacy = cohort.get('legacy_identity_manifest')
    if legacy:
        collector.source(legacy['path'], legacy['sha256'])
        collector.document(legacy['path'])
    legacy_root = cohort.get('legacy_cohort_root')
    paths = evidence_paths(config)
    if legacy_root:
        paths += [Path(legacy_root) / name for name in ('cohort-identity-audit.json', 'identity-holds.json')
                  if (Path(legacy_root) / name).exists()]
    paths += [Path(path).resolve() for path in extra_evidence]
    supplemental = Path(config['state_root']) / 'candidates-243'
    paths += [path for path in (supplemental / 'locator-results.json', supplemental / 'discovery-results.json',
                               supplemental / 'supplemental-results.json') if path.exists()]
    for path in sorted(set(paths)):
        try:
            collector.document(path)
        except (ValueError, OSError, TypeError, KeyError) as error:
            collector.issues.append({'path': str(path), 'reason': type(error).__name__ + ': ' + str(error)})
    # Fixed qualified StellarContext run supplies target positions/aliases. Its
    # manifest is preserved; no sibling generation or nearest object is chosen.
    context = config.get('reference_context_run')
    if context:
        context = Path(context).resolve()
        manifest = read(context / 'manifest.json')
        collector.source(context / 'manifest.json')
        outputs = manifest.get('outputs', {})
        for target in order:
            member = outputs.get(target)
            if member is None:
                continue
            path = context / member
            try:
                source = collector.source(path, manifest['files'][member])
                value = read(path)
                if value.get('target') != target:
                    raise ValueError('Context target differs')
                collector.record(target, value, source, '/stellar_provenance')
            except (ValueError, OSError, TypeError, KeyError) as error:
                collector.issues.append({'target': target, 'path': str(path), 'reason': str(error)})
    original_harps_pointings(collector, config)
    original_observations(collector, config)
    for path in [canonical, *(paths), *([Path(legacy['path'])] if legacy else [])]:
        try:
            collector.neighbourhood_document(path)
        except (ValueError, OSError, TypeError, KeyError) as error:
            collector.issues.append({'path': str(path), 'reason': 'Relationship replay: ' + str(error)})
    targets, sources, queries = {}, {}, []
    radius = float(config.get('candidate_radius_arcsec', 30))
    if not 0 < radius <= 120:
        raise ValueError('Candidate search radius must be positive and at most 120 arcsec')
    for target in order:
        found = collector.targets[target]
        ids = sorted(found['candidates'], key=int)
        dr3 = sorted(found['dr3_ids'], key=int)
        coordinates = list(found['coordinates'].values())
        targets[target] = {'target': target, 'selected_source_id': None,
            'candidate_source_ids': ids, 'dr3_ids': dr3, 'coordinates': coordinates,
            'locator_requests': found['locator_requests'],
            'candidate_evidence': found['candidates'], 'dr3_evidence': found['dr3_ids'],
            'requested_products': list(PRODUCTS), 'scientific_identity_accepted': False,
            'identity_review_status': 'pending_posterior_review', 'acquisition_only': True,
            'status': 'candidate_ids_available' if ids else 'coordinate_search_pending' if coordinates else 'locator_evidence_pending'}
        for sid in ids:
            source = sources.setdefault(sid, {'source_id': sid, 'targets': [], 'requested_products': list(PRODUCTS),
                                             'scientific_identity_accepted': False, 'acquisition_only': True})
            source['targets'].append(target)
        if dr3:
            queries.append({'type': 'dr3_neighbourhood', 'target': target, 'dr3_ids': dr3,
                'query': 'SELECT * FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN (' + ','.join(dr3) + ')'})
        for index, coordinate in enumerate(coordinates):
            coordinate_radius = max(radius, coordinate.get('minimum_radius_arcsec', radius))
            if not 0 < coordinate_radius <= 120:
                raise ValueError('Every provisional coordinate cone must remain within 120 arcsec')
            queries.append({'type': 'dr4_cone', 'target': target, 'coordinate_index': index,
                'radius_arcsec': coordinate_radius, 'coordinate': coordinate,
                'query': "SELECT source_id,ra,dec,ref_epoch,phot_g_mean_mag FROM gaiadr4.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS'," +
                    format(coordinate['ra_deg'], '.17g') + ',' + format(coordinate['dec_deg'], '.17g') + ',' + format(coordinate_radius/3600, '.17g') + '))'})
    return {'schema': SCHEMA, 'created_utc': utc(), 'target_count': len(order), 'target_order': order,
        'canonical_plan': canonical_pin, 'canonical_plan_modified': False,
        'requested_products': list(PRODUCTS), 'targets': targets, 'sources': sources,
        'candidate_queries': queries, 'evidence': collector.evidence, 'issues': collector.issues,
        'scientific_identity_promotions': 0, 'scientific_identity_accepted': False,
        'CLOAK_admission_changed': False, 'counterpart_selection_performed': False,
        'counts': {'targets': len(order), 'targets_with_dr3_ids': sum(bool(r['dr3_ids']) for r in targets.values()),
            'targets_with_candidate_dr4_ids': sum(bool(r['candidate_source_ids']) for r in targets.values()),
            'candidate_target_pairs': sum(len(r['candidate_source_ids']) for r in targets.values()),
            'unique_candidate_dr4_ids': len(sources), 'candidate_source_product_slots': len(sources)*len(PRODUCTS),
            'targets_with_coordinates': sum(bool(r['coordinates']) for r in targets.values()),
            'targets_without_ids_or_coordinates': sum(not r['candidate_source_ids'] and not r['coordinates'] for r in targets.values()),
            'targets_with_header_locator_requests': sum(bool(r['locator_requests']) for r in targets.values()),
            'targets_without_any_locator': sum(not r['candidate_source_ids'] and not r['coordinates'] and not r['dr3_ids'] and not r['locator_requests'] for r in targets.values()),
            'query_tasks': len(queries)},
        'qualification': 'Download all preserved plausible counterparts provisionally; candidate data never assert target identity, scientific absence, or inference readiness.'}


def save_plan(config, plan):
    root = Path(config['state_root']) / 'candidates-243'
    plan = deepcopy(plan)
    for checksum, source in plan['evidence'].items():
        pin(source['path'], checksum)
        destination = root / 'evidence' / checksum
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            pin(destination, checksum)
        else:
            raw = Path(source['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError('Evidence changed while saving candidate scope')
            destination.write_bytes(raw)
            pin(destination, checksum)
        source.update(original_path=source['path'], path=str(destination))
    raw = encoded(plan)
    identity = hashlib.sha256(raw).hexdigest()
    path = root / 'plans' / (identity + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Immutable candidate plan differs')
    if not path.exists():
        path.write_bytes(raw)
    write_json(root / 'current.json', {'schema': 'gaia-manager-candidate-acquisition-current-v1',
                                     'plan': pin(path), 'counts': plan['counts'], 'updated_utc': utc()})
    write_json(root / 'queries.json', {'schema': 'gaia-manager-candidate-query-tasks-v1',
                                     'plan': pin(path), 'tasks': plan['candidate_queries']})
    return {'path': str(path), 'sha256': identity, 'counts': plan['counts']}


def _packed_angle(value, *, ra=False):
    value = float(value)
    sign = -1 if value < 0 else 1
    absolute = abs(value)
    major = int(absolute // 10000)
    minute = int(absolute // 100) % 100
    second = absolute % 100
    if minute >= 60 or second >= 60 or (ra and (sign < 0 or major >= 24)) or (not ra and major > 90):
        raise ValueError('Invalid native packed ESO target angle')
    return sign*(major + minute/60 + second/3600)*(15 if ra else 1)


def parse_eso_header(raw):
    text = html.unescape(raw.decode(errors='replace'))
    def field(key):
        match = re.search(r'^' + re.escape(key) + r'\s*=\s*([^/\n]+)', text, re.M)
        return match.group(1).strip().strip("'") if match else None
    fields = {key: field(key) for key in ('OBJECT', 'RA', 'DEC', 'DATE-OBS',
        'HIERARCH ESO TEL TARG ALPHA', 'HIERARCH ESO TEL TARG DELTA',
        'HIERARCH ESO TEL TARG EPOCH', 'HIERARCH ESO TEL TARG EQUINOX',
        'HIERARCH ESO TEL TARG PMA', 'HIERARCH ESO TEL TARG PMD')}
    coordinates = []
    a, b = _finite(fields['RA']), _finite(fields['DEC'])
    if a is not None and b is not None and 0 <= a < 360 and -90 <= b <= 90:
        coordinates.append({'ra_deg': a, 'dec_deg': b, 'epoch': fields['DATE-OBS'],
                            'kind': 'original_ESO_header_pointing', 'clock_reconciled': False})
    if fields['HIERARCH ESO TEL TARG ALPHA'] and fields['HIERARCH ESO TEL TARG DELTA']:
        coordinates.append({'ra_deg': _packed_angle(fields['HIERARCH ESO TEL TARG ALPHA'], ra=True),
                            'dec_deg': _packed_angle(fields['HIERARCH ESO TEL TARG DELTA']),
                            'epoch': fields['HIERARCH ESO TEL TARG EPOCH'],
                            'kind': 'original_ESO_commanded_target', 'clock_reconciled': False})
    if not coordinates:
        raise ValueError('Original ESO response has no usable pointing fields')
    return fields, coordinates


def fetch_locators(config, plan, *, workers=4, session=None):
    """Retrieve public, exact original exposure headers; no name guessing."""
    import requests
    root = Path(config['state_root']) / 'candidates-243'
    root.mkdir(parents=True, exist_ok=True)
    output = root / 'locator-results.json'
    records = read(output).get('requests', {}) if output.exists() else {}
    tasks = [task for row in plan['targets'].values() for task in row['locator_requests']]
    get = session.get if session is not None else requests.get
    def execute(task):
        identity = hashlib.sha256(task['url'].encode()).hexdigest()
        prior = records.get(identity)
        if prior and prior.get('status') == 'ok':
            pin(prior['raw']['path'], prior['raw']['sha256'])
            return identity, prior
        result = {'request': task, 'target': task['target'], 'requested_utc': utc()}
        try:
            response = get(task['url'], timeout=(10, 30))
            try:
                raw = response.content
                if len(raw) > 4*1024**2:
                    raise ValueError('ESO header response exceeds finite evidence limit')
                destination = root / 'headers' / (hashlib.sha256(raw).hexdigest() + '.html')
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.write_bytes(raw)
                result.update(raw=pin(destination), http_status=int(response.status_code), source_url=response.url)
                response.raise_for_status()
                fields, coordinates = parse_eso_header(raw)
                result.update(status='ok', raw=pin(destination), fields=fields, coordinates=coordinates,
                              http_status=int(response.status_code), source_url=response.url)
            finally:
                response.close()
        except Exception as error:
            result.update(status='pending_locator', error_class=type(error).__name__)
        result['completed_utc'] = utc()
        return identity, result
    def checkpoint():
        by_target = defaultdict(list)
        for result in records.values():
            if result.get('status') == 'ok':
                by_target[result['target']].append({'coordinates': result['coordinates'],
                    'raw_header': result['raw'], 'source_request': result['request'],
                    'fields': result['fields'], 'identity_accepted': False})
        write_json(output, {'schema': 'gaia-manager-original-exposure-locators-v1',
            'updated_utc': utc(), 'requests': records,
            'targets': [{'target': target, 'headers': values} for target, values in by_target.items()],
            'scientific_identity_promotions': 0})
    with ThreadPoolExecutor(max_workers=min(4, max(1, workers))) as executor:
        futures = [executor.submit(execute, task) for task in tasks]
        for future in as_completed(futures):
            identity, result = future.result()
            records[identity] = result
            checkpoint()
    checkpoint()
    return {'requested': len(tasks), 'complete': sum(r.get('status') == 'ok' for r in records.values()),
            'pending': sum(r.get('status') != 'ok' for r in records.values()), 'path': str(output)}


def query_batches(plan, batch_size=30):
    """Deduplicate provider jobs while retaining every target/cone assignment."""
    if not 1 <= batch_size <= 100:
        raise ValueError('Candidate discovery batches must contain 1..100 locators')
    dr3 = defaultdict(list)
    cones = {}
    for task in plan['candidate_queries']:
        if task['type'] == 'dr3_neighbourhood':
            for sid in task['dr3_ids']:
                if task['target'] not in dr3[sid]:
                    dr3[sid].append(task['target'])
        elif task['type'] == 'dr4_cone':
            coordinate = task['coordinate']
            key = (coordinate['ra_deg'], coordinate['dec_deg'], task['radius_arcsec'])
            cone = cones.setdefault(key, {'ra_deg': key[0], 'dec_deg': key[1], 'radius_arcsec': key[2], 'targets': []})
            if task['target'] not in cone['targets']:
                cone['targets'].append(task['target'])
    batches = []
    keys = sorted(dr3, key=int)
    for offset in range(0, len(keys), batch_size):
        subset = keys[offset:offset+batch_size]
        query = 'SELECT * FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN (' + ','.join(subset) + ')'
        batches.append({'type': 'dr3_neighbourhood', 'query': query, 'dr3_targets': {sid: dr3[sid] for sid in subset}})
    circles = [cones[key] for key in sorted(cones)]
    for offset in range(0, len(circles), batch_size):
        subset = circles[offset:offset+batch_size]
        terms = ["1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS'," + format(c['ra_deg'], '.17g') + ',' +
                 format(c['dec_deg'], '.17g') + ',' + format(c['radius_arcsec']/3600, '.17g') + '))' for c in subset]
        query = 'SELECT source_id,ra,dec,ref_epoch,phot_g_mean_mag FROM gaiadr4.gaia_source WHERE ' + ' OR '.join(terms)
        batches.append({'type': 'dr4_cone', 'query': query, 'cones': subset})
    for batch in batches:
        batch['query_id'] = hashlib.sha256(batch['query'].encode()).hexdigest()
    return batches


def assign_rows(batch, rows):
    """Retain every in-scope source, including improbable and crowded matches."""
    targets = defaultdict(set)
    for row in rows:
        sid = exact_id(row['source_id'])
        if batch['type'] == 'dr3_neighbourhood':
            prior = exact_id(row['dr3_source_id'])
            if prior not in batch['dr3_targets']:
                raise ValueError('Discovery response returned an unrequested DR3 identity')
            for target in batch['dr3_targets'][prior]:
                targets[target].add(sid)
        else:
            ra, dec = _finite(row.get('ra')), _finite(row.get('dec'))
            if ra is None or dec is None:
                raise ValueError('Cone discovery result lacks finite coordinates')
            for cone in batch['cones']:
                if separation_arcsec(ra, dec, cone['ra_deg'], cone['dec_deg']) <= cone['radius_arcsec'] + 1e-5:
                    for target in cone['targets']:
                        targets[target].add(sid)
    return {target: sorted(ids, key=int) for target, ids in targets.items()}


def _discover(config, *, token_file=None, archive=None, headers=True, max_seconds=1800, batch_size=30):
    """Execute/checkpoint finite locator queries without promoting counterpart IDs."""
    if not math.isfinite(max_seconds) or not 1 <= max_seconds <= 7200:
        raise ValueError('Candidate discovery requires a finite 1..7200 second budget')
    root = Path(config['state_root']) / 'candidates-243'
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max_seconds
    plan = build_plan(config)
    initial = save_plan(config, plan)
    locator = fetch_locators(config, plan) if headers else None
    plan = build_plan(config)
    initial = save_plan(config, plan)
    own_archive = archive is None
    if archive is None:
        from .aip import AIPArchive
        path = token_file or config.get('aip_token_file')
        if not path:
            raise ValueError('An explicit private AIP token-file path is required')
        archive = AIPArchive(root / 'aip', path, max_wait=30)
    batch_root = root / 'discovery'
    batch_root.mkdir(exist_ok=True)
    jobs = query_batches(plan, batch_size)
    status = {'schema': 'gaia-manager-candidate-discovery-status-v1', 'started_utc': utc(),
              'initial_plan': initial, 'locator_results': locator, 'batches': {}}
    def cumulative():
        values = defaultdict(set)
        proofs = defaultdict(list)
        for path in sorted(batch_root.glob('*.json')):
            saved = read(path)
            if saved.get('status') != 'complete':
                continue
            for target, ids in saved.get('assignments', {}).items():
                values[target].update(ids)
                proofs[target].append(pin(path))
        write_json(root / 'discovery-results.json', {'schema': 'gaia-manager-provisional-discovery-results-v1',
            'updated_utc': utc(), 'scientific_identity_promotions': 0,
            'targets': {target: {'target': target, 'candidate_source_ids': sorted(values[target], key=int),
                                'query_evidence': proofs[target], 'scientific_identity_accepted': False}
                        for target in plan['target_order']}})
    try:
        for batch in jobs:
            if time.monotonic() >= deadline:
                status['stop_reason'] = 'finite_runner_budget_saved_for_resume'
                break
            path = batch_root / (batch['query_id'] + '.json')
            saved = read(path) if path.exists() else {}
            if saved.get('status') == 'complete':
                metadata = saved['metadata']
                pin(metadata['source_snapshot'], metadata['source_sha256'])
                status['batches'][batch['query_id']] = 'complete_cached'
                continue
            result = {'batch': batch, 'requested_utc': utc(), 'scientific_identity_accepted': False}
            stop_submission = False
            try:
                rows, metadata = archive.query(batch['query'], 'candidate-243-' + batch['type'], max_wait=30)
                assignments = assign_rows(batch, rows)
                result.update(status='complete', rows=rows, metadata=metadata, assignments=assignments,
                              empty_response=not rows, completed_utc=utc())
            except Exception as error:
                pending = bool(getattr(error, 'pending', False) or getattr(error, 'provider_pending', False))
                result.update(status='provider_pending' if pending else 'request_pending_retry',
                              error_class=type(error).__name__)
                if str(error) in {'http_429', 'http_503', 'http_401', 'http_403'}:
                    result['error_code'] = str(error)
                    status['stop_reason'] = 'provider_backoff_' + str(error)
                    stop_submission = True
                for field in ('phase', 'job_url'):
                    if hasattr(error, field):
                        result[field] = getattr(error, field)
            write_json(path, result)
            status['batches'][batch['query_id']] = result['status']
            cumulative()
            if result['status'] == 'complete':
                status['plan'] = save_plan(config, build_plan(config))
            status['updated_utc'] = utc()
            write_json(root / 'discovery-status.json', status)
            if stop_submission:
                break
        cumulative()
        final = save_plan(config, build_plan(config))
        status.update(completed_utc=utc(), plan=final, batch_count=len(jobs))
        write_json(root / 'discovery-status.json', status)
        return status
    finally:
        if own_archive:
            archive.close()


def discover(config, *, token_file=None, archive=None, headers=True, max_seconds=1800, batch_size=30):
    """Single-owner discovery; repeated invocations resume saved provider jobs."""
    root = Path(config['state_root']) / 'candidates-243'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.discovery.lock').open('a+') as guard:
        try:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'discovery_already_running', 'current': str(root / 'current.json')}
        return _discover(config, token_file=token_file, archive=archive, headers=headers,
                         max_seconds=max_seconds, batch_size=batch_size)


def watch_publication(config, *, max_seconds=1800, interval=1):
    """Publish live completed batches without interrupting an active UWS client."""
    if not math.isfinite(max_seconds) or not 1 <= max_seconds <= 7200 or not .1 <= interval <= 60:
        raise ValueError('Candidate publication requires finite bounded timing')
    root = Path(config['state_root']) / 'candidates-243'
    deadline = time.monotonic() + max_seconds
    previous, publication = None, None
    while time.monotonic() < deadline:
        source = root / 'discovery-results.json'
        if source.exists():
            stat = source.stat()
            current = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if current != previous:
                try:
                    publication = save_plan(config, build_plan(config))
                    previous = current
                    write_json(root / 'publication-status.json', {'updated_utc': utc(), 'plan': publication})
                except ValueError:
                    # A rolling result pointer changed while being frozen.
                    # The immutable source verifier rejects it; retry the new
                    # complete atomic pointer rather than publish mixed bytes.
                    pass
        status_path = root / 'discovery-status.json'
        if status_path.exists() and read(status_path).get('completed_utc'):
            return publication
        time.sleep(min(interval, max(0, deadline-time.monotonic())))
    return publication


def follow_discovery(config, *, token_file=None, max_seconds=1800):
    """Resume queued UWS discovery jobs within one finite controller budget."""
    if not math.isfinite(max_seconds) or not 1 <= max_seconds <= 7200:
        raise ValueError('Candidate discovery follow-up requires a finite budget')
    deadline = time.monotonic() + max_seconds
    result = None
    while time.monotonic() < deadline:
        remaining = deadline-time.monotonic()
        if remaining < 1:
            break
        result = discover(config, token_file=token_file, max_seconds=remaining)
        if result.get('stop_reason', '').startswith('provider_backoff_'):
            break
        outcomes = list(result.get('batches', {}).values())
        if outcomes and len(outcomes) == result.get('batch_count') and all(value in ('complete', 'complete_cached') for value in outcomes):
            break
        # Unclassified transport/parse errors stay explicit for the next
        # reconciliation; a tight controller loop must not flood the provider.
        if 'request_pending_retry' in outcomes:
            break
        time.sleep(min(10, max(0., deadline-time.monotonic())))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--extra-evidence', action='append', default=[], type=Path)
    parser.add_argument('--discover', action='store_true', help='Execute original-header and authenticated AIP locator queries')
    parser.add_argument('--watch', action='store_true', help='Publish the live discovery stream without disturbing its active provider jobs')
    parser.add_argument('--follow', action='store_true', help='Resume provider-pending discovery jobs until complete or the finite budget ends')
    parser.add_argument('--token-file', type=Path, help='Private owned token file; its value is never recorded')
    parser.add_argument('--max-seconds', type=float, default=1800)
    args = parser.parse_args(argv)
    config = read(args.config)
    for path in (config.get('empress_source'), config.get('astroemperor_source')):
        if path:
            import sys
            if path not in sys.path:
                sys.path.insert(0, path)
    if args.watch:
        result = watch_publication(config, max_seconds=args.max_seconds)
    elif args.discover:
        operation = follow_discovery if args.follow else discover
        result = operation(config, token_file=args.token_file, max_seconds=args.max_seconds)
    else:
        result = save_plan(config, build_plan(config, args.extra_evidence))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
