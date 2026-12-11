"""Current EMPRESS selections and native Gaia inputs in immutable handoffs.

This adapter captures inputs, verifies an exact-current EMPRESS numerical result
or queues its bounded search, and validates the resulting native handoff. It
never assigns scientific priors or invokes EMPEROR sampling. The caller records
readiness only after a separate verified Sirius delivery.
"""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def _raw(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def _put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else _raw(value)
    with path.open('xb') as stream:
        stream.write(raw)


def _pin(path, expected=None):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError('Pinned input is not a regular file')
    checksum = digest(path)
    if expected is not None and expected != checksum:
        raise ValueError('Pinned input checksum changed: ' + str(path))
    return {'path': str(path), 'sha256': checksum}


def _source_id(value):
    if (not isinstance(value, str) or not re.fullmatch(r'[1-9][0-9]*', value)
            or int(value) > 2**63 - 1):
        raise ValueError('Expected an exact positive Gaia int64 source string')
    return value


def _metadata(value, path):
    if value is None:
        sidecar = Path(str(path) + '.metadata.json')
        return _json(sidecar), {}
    if isinstance(value, (str, Path)):
        return _json(value), {}
    if not isinstance(value, dict):
        raise ValueError('Epoch metadata must be a JSON mapping or its path')
    # The filed record carries identity/holds in addition to the native sidecar.
    if isinstance(value.get('metadata'), dict) and 'release' not in value:
        return value['metadata'], value
    if isinstance(value.get('artifact'), dict):
        pin = value['artifact'].get('metadata')
        if isinstance(pin, dict):
            return _json(_pin(pin['path'], pin['sha256'])['path']), value
    return value, {}


def validate_epoch(target, path, expected_source_id, metadata=None, *, validation_root=None):
    """Reparse raw bytes and enforce target/release/identity before a handoff."""
    from empress.gaia_epoch_validation import validate_epoch_bundle
    from astroemperor.astrometry.joint_gaia import load_gaia_dr4

    sid = _source_id(expected_source_id)
    path = Path(path).resolve(strict=True)
    meta, filed = _metadata(metadata, path)
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    if filed:
        if filed.get('target') != target or str(filed.get('source_id')) != sid:
            raise ValueError('Filed epoch target/source differs')
        if filed.get('sha256') != checksum:
            raise ValueError('Filed epoch checksum differs')
        if filed.get('scientific_identity_accepted') is not True:
            raise ValueError('Source identity is Review or unaccepted for scientific handoff')
        # Publication may precede a physical reference being attached. The
        # handoff below can resolve this specific hold from pinned older Gaia
        # coordinates and a sourced systemic velocity; all other holds remain.
        holds = [hold for hold in filed.get('holds', [])
                 if hold != 'explicit_source_bound_physical_reference_missing']
        if holds:
            raise ValueError('Acquisition holds remain: ' + json.dumps(holds))
    if meta.get('target') not in (None, target) or str(meta.get('source_id')) != sid:
        raise ValueError('Native epoch metadata target/source differs')
    for key in ('sha256', 'raw_sha256'):
        if meta.get(key) is not None and meta[key] != checksum:
            raise ValueError('Native epoch metadata checksum differs')
    if meta.get('release') != 'Gaia DR4' or meta.get('product') != 'EPOCH_ASTROMETRY':
        raise ValueError('Final Gaia DR4 epoch astrometry metadata is required')
    artifact=filed.get('artifact',{}) if filed else {}
    if artifact.get('provider')=='gaia_aip':
        # AIP supplies native TABLEDATA without the ESA archive annotations.
        # Recheck the explicitly derived consumer against untouched AIP rows,
        # official clock/schema evidence and the actual science decoder.
        from .aip_validation import validate_artifact
        import tempfile
        with tempfile.TemporaryDirectory(prefix='gaia-aip-validate-') as temporary:
            checked=validate_artifact({'state_root':str(validation_root or temporary)},artifact,sid,'EPOCH_ASTROMETRY')
        content,proof=checked['raw'],checked['native_validation']
    else:
        bundled = BytesIO()
        with zipfile.ZipFile(bundled, 'w', compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(path.name if path.suffix.lower() in {'.vot', '.votable', '.xml'} else 'epoch.vot', raw)
        products = validate_epoch_bundle(bundled.getvalue(), 'EPOCH_ASTROMETRY', [sid])
        content, proof = products[sid]
    if content != raw or proof.get('validation_status') != 'verified_raw_contract':
        raise ValueError('Native epoch release/time/unit contract is unverified')
    data = load_gaia_dr4(path, expected_source_id=sid)
    if str(data.provenance.get('source_id')) != sid or not len(data.observed):
        raise ValueError('Native epoch loader has no accepted CCDs for the exact source')
    return {'metadata': meta, 'filed': filed, 'sha256': checksum,
            'native_validation': proof, 'accepted_ccds': len(data.observed)}


def _workspace(bank):
    # The successor cohort integration lives with the external ReddBank, not
    # in the released EMPRESS wheel. Keep both their scientific modules intact.
    bank = Path(bank).resolve(strict=True)
    if str(bank) not in sys.path:
        sys.path.insert(0, str(bank))
    # A source install's uppercase EMPRESS compatibility finder cannot resolve
    # the newer external cohort package. Load that existing package under an
    # adapter-owned namespace, keeping its code, files and absolute integrations.
    namespace = '_gaia_manager_external_cohort_' + sha256(str(bank).encode()).hexdigest()[:12]
    if namespace not in sys.modules:
        external = bank / 'EMPRESS/cohort_expansion'
        spec = importlib.util.spec_from_file_location(namespace, external / '__init__.py',
                                                      submodule_search_locations=[str(external)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[namespace] = package
        spec.loader.exec_module(package)
    module = importlib.import_module(namespace + '.workspace')
    master = importlib.import_module(namespace + '.master')
    if master.PROJECT.resolve() != bank:
        raise ValueError('Loaded EMPRESS successor workspace belongs to a different ReddBank')
    return module.CompositeWorkspace(master_root=bank / 'EMPRESS/master_RV-v2',
                              state_root=bank / 'EMPRESS/review_state/data-workspace-v2',
                              review_root=bank / 'EMPRESS/reviews/default-v2')


def _capture(workspace, target, epoch_sha):
    view = workspace.target(target)
    delegate = workspace.for_target(target)
    signature = sha256(_raw({'target': target, 'epoch': epoch_sha,
                             'revision': view['revision'],
                             'working_fingerprint': view['working_fingerprint']})).hexdigest()
    destination = delegate.state_root / 'captures/gaia-manager-v1' / signature
    if destination.exists():
        capture = _json(destination / 'manifest.json')
        if capture['target'] != target or capture['revision'] != view['revision']:
            raise ValueError('Existing selection capture differs')
        for member, expected in capture['files_sha256'].items():
            path = destination / member
            if Path(member).is_absolute() or '..' in Path(member).parts or not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Selection capture member escapes')
            _pin(path, expected)
        capture.update(path=str(destination), selection=_json(destination / 'selection.json'),
                       manifest_sha256=digest(destination / 'manifest.json'))
    else:
        capture = workspace.capture_for_analysis(target, view['revision'], destination=destination)
    return capture, view


def _historical_starts(bank, target, review):
    corrected = bank / 'EMPRESS/reviews/default-v2/revisions/bad-dates-v1/corrected-results.json'
    if corrected.exists():
        item = _json(corrected).get('targets', {}).get(target, {})
        if item.get('handoff'):
            pin = item['handoff']
            return _pin(pin['path'], pin['sha256'])
    progress = _json(review / 'progress.json')
    pin = progress.get('tasks', {}).get(target, {}).get('emperor_handoff')
    if not pin:
        return None
    return _pin(review / pin['path'], pin['sha256'])


def _context_target_member(manifest, target):
    # StellarContext's display-safe folder stem replaces punctuation (such as
    # '+') with '_'. Its exact target hash is the stable manifest identity.
    suffix = '_' + sha256(target.encode()).hexdigest()[:10] + '/stellar_provenance.json'
    matches = [member for member in manifest['files']
               if member.startswith('targets/') and member.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError('StellarContext target provenance is missing or ambiguous: ' + target)
    return matches[0]


def _accepted_dr3_identity(target, epoch):
    """Read the target's earlier ID from its archived acquisition identity pin."""
    pin = epoch['filed'].get('artifact', {}).get('identity')
    if not isinstance(pin, dict):
        raise ValueError('Archived target DR3 identity evidence is missing')
    evidence = _json(_pin(pin['path'], pin['sha256'])['path'])
    row = evidence.get('targets', {}).get(target)
    if not isinstance(row, dict):
        raise ValueError('Archived identity evidence does not contain this exact target')
    values = []
    if row.get('gaia_dr3_id') is not None:
        values.append(row['gaia_dr3_id'])
    if row.get('frozen_identity', {}).get('gaia_dr3_id') is not None:
        values.append(row['frozen_identity']['gaia_dr3_id'])
    values.extend(row.get('gaia_dr3_ids', []))
    # Some existing manifest formats keep the same relationship in their
    # source index. Never infer it from equal DR3 and DR4 integer values.
    source = evidence.get('sources', {}).get(epoch['filed'].get('source_id'), {})
    if target in source.get('targets', []):
        values.extend(source.get('gaia_dr3_ids', []))
    exact = {_source_id(value) for value in values}
    if len(exact) != 1:
        raise ValueError('Archived target DR3 identity is missing or ambiguous')
    return exact.pop()


def _catalogue(bank, target, epoch, parent_catalogue=None, reference_context_run=None):
    """Find a checksum-bound earlier coordinate anchor; no DR4 table required."""
    from astroemperor.astrometry.catalogue_inputs import read_catalogue_table, newest_catalogue_reference
    from astroemperor.astrometry.joint_astrometry import reference_state

    filed, meta = epoch['filed'], epoch['metadata']
    qualification = filed.get('reference_qualification', {})
    if qualification.get('reference') and qualification.get('reference_evidence'):
        def pins(value):
            if isinstance(value, dict):
                if isinstance(value.get('path'), str) and value.get('sha256'):
                    yield value
                else:
                    for item in value.values():
                        yield from pins(item)
            elif isinstance(value, list):
                for item in value:
                    yield from pins(item)
        checked = [_pin(p['path'], p['sha256']) for p in pins(qualification['reference_evidence'])]
        if not checked:
            raise ValueError('Physical reference has no checksum-bound source evidence')
        reference = dict(qualification['reference'])
        reference_state(reference)
        return reference, checked, None
    candidate = parent_catalogue or meta.get('parent_catalogue')
    expected = meta.get('parent_catalogue_sha256')
    if isinstance(candidate, dict):
        expected, candidate = candidate['sha256'], candidate['path']
    if candidate is None:
        # Sourced native systemic RV provenance points to its original cached
        # catalogue. Its manifest pin verifies the unchanged coordinate anchor.
        plan = _json(bank / 'EMPRESS/master_RV-v2/plan.json')
        context = Path(reference_context_run or plan['context_run']).resolve(strict=True)
        if not context.is_relative_to(bank / 'StellarContext/runs'):
            raise ValueError('Reference context must be an explicit local StellarContext run')
        manifest = _json(context / 'manifest.json')
        member = _context_target_member(manifest, target)
        provenance = context / member
        _pin(provenance, manifest['files'][member])
        sourced = _json(provenance)
        if sourced.get('target') != target:
            raise ValueError('StellarContext provenance target differs')
        expected_dr3 = _accepted_dr3_identity(target, epoch)
        if str(sourced.get('identity', {}).get('gaia_dr3_id')) != expected_dr3:
            raise ValueError('Reference context DR3 identity differs from accepted acquisition identity')
        fields = sourced['fields']
        source = fields.get('radial_velocity', {}).get('provenance', {})
        candidate, expected = source.get('file'), source.get('sha256')
        if not candidate or not expected:
            raise ValueError('No source-bound physical coordinate/systemic-velocity anchor')
    pin = _pin(candidate, expected)
    table, names = read_catalogue_table(pin['path'])
    named = {name: table.iloc[i].to_dict() for i, name in enumerate(names)}
    selected = newest_catalogue_reference(named)
    if selected is None:
        raise ValueError('Pinned coordinate catalogue lacks a usable Gaia reference')
    row = named[selected]
    if selected == 'GDR3':
        if str(row.get('source_id', row.get('ID'))) != _accepted_dr3_identity(target, epoch):
            raise ValueError('Reference catalogue DR3 source differs from accepted target identity')
    elif selected == 'GDR4':
        if str(row.get('source_id', row.get('ID'))) != epoch['filed'].get('source_id'):
            raise ValueError('Reference catalogue DR4 source differs from accepted target identity')
    else:
        raise ValueError('A source-bound DR3 or DR4 coordinate anchor is required')
    reference = {name: float(row[name]) for name in
                 ('ra', 'dec', 'parallax', 'pmra', 'pmdec', 'radial_velocity', 'ref_epoch')}
    scale = row.get('ref_epoch_timescale')
    # Legacy hg123 native Gaia rows use explicitly preserved Julian-day epochs.
    if isinstance(scale, str) and scale.lower() != 'tcb':
        from astropy.time import Time
        reference['ref_epoch'] = float(Time(reference['ref_epoch'], format='jd', scale=scale.lower()).tcb.jd)
    reference.update(catalog=selected, ref_epoch_timescale='tcb', time_scale='tcb')
    reference_state(reference)
    return reference, [pin], pin


def verify_export(export_root, target=None):
    """Check every registered byte and the supported native export contract."""
    from empress.automated_emperor import load_export
    root = Path(export_root).resolve(strict=True)
    manifest = _json(root / 'manifest.json')
    actual = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Export generation contains a symlink')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(manifest['files']) | {'manifest.json'}:
        raise ValueError('Export contains missing or unregistered members')
    for member, expected in manifest['files'].items():
        path = root / member
        if Path(member).is_absolute() or '..' in Path(member).parts or not path.resolve().is_relative_to(root):
            raise ValueError('Export member escapes generation')
        _pin(path, expected)
    for name in ([target] if target is not None else manifest['targets']):
        load_export(root, name)
    return {'manifest_sha256': digest(root / 'manifest.json'), 'files': dict(manifest['files'])}


def prepare_target(target, epoch_path, output_root, reddbank_root, expected_source_id, *,
                   epoch_metadata=None, parent_catalogue=None, identity_evidence=None,
                   reference_context_run=None):
    """Capture live reviewed RV inputs and export a verified Gaia-only handoff.

    Return ``status=blocked`` with explicit reasons when any required native
    identity/selection/physical input is unresolved. No other Gaia product is
    required. Starts must come from a verified exact-current EMPRESS result;
    missing or changed numerical work is queued, never replaced by stale starts.
    """
    bank = Path(reddbank_root).resolve(strict=True)
    sid = _source_id(expected_source_id)
    try:
        epoch = validate_epoch(target, epoch_path, sid, epoch_metadata,
                               validation_root=Path(output_root)/'_native-validation')
        if not epoch['filed'] and not (isinstance(identity_evidence, dict)
                and identity_evidence.get('scientific_identity_accepted') is True
                and identity_evidence.get('source_id') == sid):
            raise ValueError('An accepted exact target/source identity record is required for scientific handoff')
        workspace = _workspace(bank)
        if target not in workspace.store.targets:
            raise ValueError('Target is outside the active ReddSample successor cohort')
        capture, view = _capture(workspace, target, epoch['sha256'])
        flags = view['review'].get('flags', {})
        holds = [name for name in ('rule_out', 'remove_rv') if flags.get(name) is True]
        if holds:
            raise ValueError('Personal scientific run hold: ' + ', '.join(holds))
        rv = capture['selection'].get('rv_data')
        if capture['status'] != 'ready' or not isinstance(rv, dict) or not rv.get('time'):
            raise ValueError('Current canonical RV selection is blocked or unavailable')
        reference, reference_pins, catalogue_pin = _catalogue(
            bank, target, epoch, parent_catalogue, reference_context_run)
        # The caller supplies the exact accepted source; the filed row's
        # scientific acceptance is required above. Never equate release IDs.
        if reference.get('gdr4_source_id') not in (None, sid):
            raise ValueError('Physical reference binds a different Gaia DR4 source')
        reference['gdr4_source_id'] = sid
        from .empress_processing import process_capture
        analysis = process_capture(target, capture, bank,
                                   Path(output_root).resolve().parent / 'empress-processing',
                                   epoch['sha256'], workspace=workspace)
        if analysis.get('status') == 'processing':
            return {'status': 'processing', 'target': target,
                    'epoch_sha256': epoch['sha256'], 'receipt': analysis,
                    'numerical_processing_verified': False}
        if analysis.get('status') != 'processed' or analysis.get('numerical_processing_verified') is not True:
            raise ValueError('Exact-current EMPRESS numerical processing is unverified')
        starts_pin = _pin(analysis['starts']['path'], analysis['starts']['sha256'])
        signature = {'target': target, 'epoch_sha256': epoch['sha256'],
                     'selection_manifest_sha256': capture['manifest_sha256'],
                     'reference': reference, 'reference_pins': reference_pins,
                     'current_numerical_analysis': analysis,
                     'adapter_sha256': digest(__file__)}
        generation = sha256(_raw(signature)).hexdigest()
        destination = Path(output_root).resolve() / generation
        if destination.exists():
            checked = verify_export(destination, target)
            receipt = _json(destination / 'processing-receipt.json')
            return {'status': 'prepared', 'target': target, 'generation': generation,
                    'export_root': str(destination), 'epoch_sha256': epoch['sha256'],
                    **checked, 'receipt': receipt}
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.empress-gaia-', dir=destination.parent) as temporary:
            stage = Path(temporary) / 'export'
            stage.mkdir()
            from empress.emperor_export import rv_files
            folder, datasets = rv_files(target, rv, stage)
            am = stage / 'datafiles' / folder / 'AM'
            suffix = Path(epoch_path).suffix.lower()
            basename = folder + '_gdr4' + (suffix if suffix in {'.vot', '.votable', '.xml'} else '.vot')
            _put(am / basename, Path(epoch_path).read_bytes())
            _put(am / (basename + '.metadata.json'), epoch['metadata'])
            _put(am / 'astrometry.json', {'gaia': {'path': basename, 'expected_source_id': sid},
                                         'reference': reference})
            if catalogue_pin:
                _put(am / (folder + '_hipgaia' + Path(catalogue_pin['path']).suffix), Path(catalogue_pin['path']).read_bytes())
            _put(stage / 'inputs/selection-manifest.json', (Path(capture['path']) / 'manifest.json').read_bytes())
            _put(stage / 'inputs/review.json', (Path(capture['path']) / 'review.json').read_bytes())
            _put(stage / 'inputs/selection.json', (Path(capture['path']) / 'selection.json').read_bytes())
            evidence = []
            for pin in reference_pins:
                member = 'inputs/reference-evidence/' + pin['sha256']
                if not (stage / member).exists():
                    _put(stage / member, Path(pin['path']).read_bytes())
                evidence.append({'original_path': pin['path'], 'path': member, 'sha256': pin['sha256']})
            _put(stage / 'inputs/reference-evidence.json', {'sources': evidence})
            _put(stage / 'inputs/source-bindings.json', signature)
            _put(stage / 'inputs/epoch-filing.json', epoch['filed'] or epoch['metadata'])
            _put(stage / 'inputs/empress-analysis.json', analysis)
            _put(stage / 'inputs/empress-numerical-manifest.json',
                 Path(analysis['numerical_manifest']['path']).read_bytes())
            starts_path = stage / 'starting_positions' / (folder + '.json')
            _put(starts_path, Path(starts_pin['path']).read_bytes())
            from astroemperor.astrometry.astrometry_inputs import resolve_joint_inputs
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                _, loaded, _, anchor = resolve_joint_inputs(am, 'GDR4_ONLY', {})
            if str(loaded['gaia'].provenance.get('source_id')) != sid:
                raise ValueError('Native joint-load probe differs from exact Gaia source')
            am_files = [{'path': p.relative_to(stage).as_posix(), 'sha256': digest(p)}
                        for p in sorted(am.iterdir()) if p.is_file()]
            record = {'target': target, 'folder': folder, 'rv_status': 'ready',
                'rv_datasets': datasets, 'starts': {'path': starts_path.relative_to(stage).as_posix(), 'sha256': digest(starts_path)},
                'am_files': am_files, 'review_flags': flags,
                'run_policy': {'eligible': True, 'blockers': []},
                'identity': {'status': 'verified', 'gaia_dr4': sid},
                'offset_constraints_raw_mps': capture.get('offsets', {}),
                'input_relation': 'same_saved_measurements',
                'input_relation_reasons': ['Current live composite working selection, numerical input signature, frozen stream requests, result bytes and starting positions are verified together'],
                'empress_analysis': {'input_signature': analysis['input_signature'],
                                     'origin': analysis['origin'],
                                     'numerical_processing_verified': True,
                                     'numerical_manifest_sha256': analysis['numerical_manifest']['sha256']},
                'rv_time_contract': {'unit': rv.get('time_unit', 'day'), 'convention': rv.get('time_convention', 'native source claims'),
                                     'physical_scale': 'unresolved_original_source_conventions', 'conversion_applied': False},
                'readiness': {'status': 'native_GDR4_ONLY_load_verified', 'accepted_ccds': len(loaded['gaia'].observed),
                              'reference_epoch': float(anchor['ref_epoch']), 'scientific_fit_performed': False}}
            receipt = {'schema': 'gaia-manager-empress-processing-v1', 'target': target,
                'generation': generation, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'epoch_sha256': epoch['sha256'], 'source_id': sid,
                'selection_capture': {'path': capture['path'], 'sha256': capture['manifest_sha256'], 'revision': capture['revision']},
                'selected_rv_points': len(rv['time']), 'rv_datasets': len(datasets),
                'accepted_ccds': epoch['accepted_ccds'], 'native_GDR4_ONLY_load_verified': True,
                'starts_relation': record['input_relation'],
                'numerical_processing_verified': True, 'empress_analysis': analysis,
                'numerical_searches': analysis['numerical_searches'],
                'inference_runs': 0, 'scientific_priors_assigned': False, 'remote_delivery_verified': False}
            _put(stage / 'processing-receipt.json', receipt)
            files = {p.relative_to(stage).as_posix(): digest(p) for p in stage.rglob('*') if p.is_file()}
            manifest = {'schema': 'empress-emperor-export-v1', 'status': 'complete',
                'generation': generation, 'created_utc': receipt['created_utc'],
                'targets': {target: record}, 'files': files,
                'numerical_processing_verified': True,
                'numerical_searches': analysis['numerical_searches'], 'inference_runs': 0, 'sampling_started': False}
            _put(stage / 'manifest.json', manifest)
            verify_export(stage, target)
            from empress.automated_emperor_v2 import prepare_target as native_prepare
            audit = native_prepare(stage, target)['audit']
            if audit['status'] != 'dryrun_verified':
                raise ValueError('EMPRESS native export consumer rejected the generation: ' + str(audit['status']))
            stage.rename(destination)
        return {'status': 'prepared', 'target': target, 'generation': generation,
                'export_root': str(destination), 'epoch_sha256': epoch['sha256'],
                **verify_export(destination, target), 'receipt': receipt}
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        return {'status': 'blocked', 'target': target, 'blockers': [type(exc).__name__ + ': ' + str(exc)],
                'numerical_searches': 0, 'inference_runs': 0}
