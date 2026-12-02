"""Deterministic local inputs for the public astrometry mode selector.

Optional ``AM/astrometry.json`` contains reference, gaia, hipparcos and
catalogue entries. Loader options have the same names as the public loaders;
paths are relative to AM. Catalogue geometry is an EpochAstrometry mapping.
Headerless HTOF inputs in the joint Hipparcos modes use the local native Hip2 reference.
No remote query is performed here.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .catalogue_inputs import (
    find_catalogue_table, read_catalogue_table, gaia_reference_id, newest_catalogue_reference,
    catalogue_name,
)
from .joint_astrometry import (
    CatalogueAstrometry, EpochAstrometry, FrameCalibration, astrometry_input_keys,
    reference_state, select_datasets, validate_astrometry_mode,
)


GOST_SELECTION = {'hipp2_iad': True, 'catalogues': ['GDR2', 'GDR3'], 'gdr4_iad': False}


def _json_input(value):
    import numpy as np
    if isinstance(value, Mapping):
        return {str(key): _json_input(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_input(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def encode_joint_inputs(inputs):
    """Portable likelihood inputs for activity configuration round-trips.

    Audit dataframes are omitted; the observations, native timing/design
    metadata, covariance, calibration and provenance needed by the fit remain.
    """
    def encode(data):
        if isinstance(data, CatalogueAstrometry):
            values = {key: getattr(data, key) for key in
                      ('observed', 'covariance', 'operator', 'reference', 'provenance')}
            values['geometry'] = encode(data.geometry)
            return {'kind': 'catalogue', 'data': _json_input(values)}
        if not isinstance(data, EpochAstrometry):
            raise ValueError('joint_astrometry_inputs must contain prepared astrometry objects')
        values = {key: getattr(data, key) for key in (
            'times', 'scan_ra', 'scan_dec', 'parallax_factor', 'tangent_point', 'observed',
            'covariance', 'provenance', 'reference_al', 'fixed_signal', 'transit_id',
            'parallax_factor_radial')}
        values['metadata'] = {key: data.metadata[key] for key in ('native_years', 'reference_vector')
                              if key in data.metadata}
        if data.calibration is not None:
            values['calibration'] = {key: getattr(data.calibration, key) for key in
                                     ('design', 'mean', 'covariance', 'provenance')}
        return {'kind': 'epoch', 'data': _json_input(values)}
    return {name: encode(data) for name, data in inputs.items()}


def decode_joint_inputs(inputs):
    def decode(value):
        if not isinstance(value, Mapping) or 'kind' not in value:
            return value
        data = _mapping(value.get('data'), 'serialized astrometry data')
        if value['kind'] == 'catalogue':
            data['geometry'] = decode(data.get('geometry'))
            return CatalogueAstrometry(**data)
        if value['kind'] != 'epoch':
            raise ValueError('Unknown serialized astrometry kind: ' + str(value['kind']))
        if data.get('calibration') is not None:
            data['calibration'] = _hydrate_calibration(data['calibration'])
        return EpochAstrometry(**data)
    return {name: decode(value) for name, value in inputs.items()}


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(label + ' must be a mapping')
    return dict(value)


def _hydrate_calibration(value):
    """Hydrate serialized calibration priors without rebuilding prepared objects."""
    return FrameCalibration(**value) if isinstance(value, Mapping) else value


def _file(directory, mode, options, patterns):
    path = options.pop('path', None)
    if path is not None:
        path = directory / path
        if not path.is_file():
            raise FileNotFoundError(f'astrometry_mode={mode!r} requires file {path}')
        return path
    matches = sorted({p for pattern in patterns for p in directory.glob(pattern) if p.is_file()})
    if not matches:
        raise FileNotFoundError(f'astrometry_mode={mode!r} requires file in {directory}: '
                                + ' or '.join(patterns))
    if len(matches) != 1:
        raise ValueError(f'astrometry_mode={mode!r} has ambiguous inputs: '
                         + ', '.join(map(str, matches)) + '; select path in astrometry.json')
    return matches[0]


def _reference(directory, manifest, supplied, solutions, mode):
    reference = supplied if supplied is not None else manifest.get('reference')
    requested_name = None
    if isinstance(reference, str):
        requested_name = catalogue_name(reference)
        reference = (solutions or {}).get(requested_name)
    if reference is None:
        # Existing Gaia reference rows are a coordinate anchor only: they do
        # not add their measured parameters/covariance to the likelihood.
        named = dict(solutions or {})
        path = find_catalogue_table(directory)
        if path is not None:
            table, names = read_catalogue_table(path)
            for name, row in zip(names, table.to_dict('records')):
                named.setdefault(name, row)
        selected_name = requested_name or newest_catalogue_reference(named)
        reference = named.get(selected_name)
        if reference is not None:
            reference = dict(reference)
            reference.setdefault('catalog', selected_name)
    try:
        reference_state(reference)
    except ValueError as exc:
        raise ValueError(f'astrometry_mode={mode!r} requires a physical reference in '
                         f'{directory / "astrometry.json"} (reference), '
                         'astrometry_reference, or a Gaia reference solution: ' + str(exc)) from exc
    reference = dict(reference)
    if requested_name is not None:
        reference.setdefault('catalog', requested_name)
    if pd.isna(reference.get('radial_velocity_error')):
        reference.pop('radial_velocity_error', None)
    scale = reference.pop('time_scale', None)
    if scale is None or pd.isna(scale):
        scale = reference.get('ref_epoch_timescale')
    if scale is None or pd.isna(scale):
        scale = 'tcb'
    if scale != 'tcb':
        # Proper motions retain their native TCB-year convention. Only the
        # epoch tag may have been exported in another explicitly named scale.
        from astropy.time import Time
        reference['ref_epoch'] = float(Time(reference['ref_epoch'], format='jd', scale=scale).tcb.jd)
    reference['ref_epoch_timescale'] = 'tcb'
    return reference


def _read_manifest(directory, mode):
    """Read the optional local manifest with mode-specific error context."""
    manifest_path = directory / 'astrometry.json'
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = _mapping(json.loads(manifest_path.read_text()), str(manifest_path))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'astrometry_mode={mode!r}: invalid {manifest_path}: {exc}') from exc
        unknown = set(manifest) - {'reference', 'gaia', 'hipparcos', 'catalogue'}
        if unknown:
            raise ValueError(f'astrometry_mode={mode!r}: unknown astrometry.json fields {sorted(unknown)}')
    return manifest


def _load_gaia_input(directory, mode, manifest):
    from .joint_gaia import load_gaia_dr4

    options = _mapping(manifest.get('gaia', {}), 'gaia loader options')
    path = _file(directory, mode, options,
                 ('*_gdr4.csv', '*_gdr4.vot', '*_gdr4.votable', '*_gdr4.xml'))
    try:
        if 'calibration' in options:
            options['calibration'] = _hydrate_calibration(options['calibration'])
        return load_gaia_dr4(path, **options)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid Gaia file {path}: {exc}') from exc


def _htof_hip2_reference(directory, solutions):
    """Use the native Hip2 catalogue row for a headerless HTOF export."""
    from astropy.time import Time

    named = {catalogue_name(name): value for name, value in (solutions or {}).items()}
    if 'HIPP2' not in named:
        path = find_catalogue_table(directory)
        if path is not None:
            table, names = read_catalogue_table(path)
            named.update(zip(names, table.to_dict('records')))
    if 'HIPP2' not in named:
        raise ValueError('HTOF Hipparcos input requires a native HIPP2 reference in '
                         'astrometry_solutions or the local catalogue table')
    row = _mapping(named['HIPP2'], 'HIPP2 reference')
    reference = {name: row[name] for name in (
        'ra', 'dec', 'parallax', 'pmra', 'pmdec', 'frame', 'solution_type',
        'accra', 'accdec', 'jerkra', 'jerkdec') if name in row and pd.notna(row[name])}
    reference.setdefault('frame', 'Hipparcos-2')
    reference.setdefault('solution_type', 5)
    if reference['solution_type'] in (5, 7, 9):
        # Mixed catalogue columns may represent native integer types as floats.
        reference['solution_type'] = int(reference['solution_type'])
    # Older catalogue exports used a calendar-year JD for 1991.25. Native
    # Hip2 EPOCH offsets instead use Julian years from J1991.25 TT.
    reference.update(ref_epoch=float(Time(1991.25, format='jyear', scale='tt').jd),
                     time_scale='tt')
    return reference


def _load_hipparcos_iad_input(directory, mode, manifest, iad_options=None, solutions=None):
    from .joint_hipparcos import prepare_hip2_iad, _hip2_header

    options = _mapping(manifest.get('hipparcos', {}), 'hipparcos loader options')
    # Inline and explicit options can describe other input conventions;
    # joint Hipparcos modes accept headerless HTOF exports with native defaults.
    allowed = {'path', 'reference', 'source', 'time_scale', 'input_state',
               'published_error_scale', 'covariance', 'calibration', 'reference_extra_al',
               'use_native_epochs'}
    for name, value in (iad_options or {}).get('HIPP2', {}).items():
        if name in allowed:
            options.setdefault(name, value)
    patterns = ('H[0-9][0-9][0-9][0-9][0-9][0-9].d', '*_hip2.abs')
    if ('path' not in options
            and not any(path.is_file() for pattern in patterns for path in directory.glob(pattern))):
        patterns = ('*_hip2r.abs',)
    path = _file(directory, mode, options, patterns)
    try:
        header = _hip2_header(path) if path.suffix.lower() == '.abs' else None
        if path.suffix.lower() == '.abs' and header is None:
            if mode in ('GDR4_HCAT', 'GDR4_HIAD'):
                # An explicit BJD clock retains its existing interpretation.
                # Otherwise reconstruct the native HTOF Julian-year epochs.
                native_epochs = options.get('time_scale') is None
                if options.get('reference') is None:
                    options['reference'] = _htof_hip2_reference(directory, solutions)
                for name, value in dict(source='HTOF Hipparcos-2 IAD', time_scale='tt',
                                        input_state='original', use_native_epochs=native_epochs).items():
                    options.setdefault(name, value)
            missing = {'reference', 'source', 'time_scale', 'input_state'} - set(options)
            if missing:
                raise ValueError('Headerless Hipparcos input requires metadata ' + ', '.join(sorted(missing)))
        elif header is not None and header['kind'] == 'raw':
            state = options.get('input_state', header.get('loader', {}).get('input_state'))
            if state not in ('original', 'recalibrated'):
                raise ValueError('Raw Hipparcos metadata must declare its input_state')
        if 'calibration' in options:
            options['calibration'] = _hydrate_calibration(options['calibration'])
        cache = directory / (directory.parent.name + '_hip2r.abs') if path.suffix.lower() == '.d' else None
        return prepare_hip2_iad(path, cache_path=cache, **options)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid Hipparcos metadata or file {path}: {exc}') from exc


def _load_catalogue_input(directory, mode, manifest, iad_options=None, solutions=None):
    from .joint_hipparcos import load_hipparcos_catalogue

    hipparcos = _load_hipparcos_iad_input(directory, mode, manifest, iad_options, solutions)
    return load_hipparcos_catalogue(
        source='BMB23 five-parameter refit of ' + hipparcos.provenance['source'],
        reduction='Hip2_recalibrated', recalibrated_iad=hipparcos)


def resolve_joint_inputs(directory, mode, supplied, reference=None, solutions=None, iad_options=None):
    """Return validated datasets, populated inputs, automatic entries and anchor."""
    mode = validate_astrometry_mode(mode)
    directory = Path(directory)
    expected = astrometry_input_keys(mode)
    inputs = decode_joint_inputs(_mapping(supplied, 'joint_astrometry_inputs'))
    if set(inputs) - expected:
        raise ValueError(f'astrometry_mode={mode} requires inputs {sorted(expected)} and no other astrometry')
    manifest = _read_manifest(directory, mode)
    automatic = {}
    if 'gaia' not in inputs:
        automatic['gaia'] = inputs['gaia'] = _load_gaia_input(directory, mode, manifest)
    if 'hipparcos' in expected and 'hipparcos' not in inputs:
        loader = _load_hipparcos_iad_input if mode == 'GDR4_HIAD' else _load_catalogue_input
        automatic['hipparcos'] = inputs['hipparcos'] = loader(
            directory, mode, manifest, iad_options, solutions)
    datasets = select_datasets(mode, inputs)
    try:
        anchor = _reference(directory, manifest, reference, solutions, mode)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid reference metadata in '
                         f'{directory}: {exc}') from exc
    source_id = inputs['gaia'].provenance.get('source_id')
    # An older release may supply the coordinate anchor without asserting a
    # DR4 crossmatch. Only a DR4 row or an explicit association verifies IDs.
    anchor_id = gaia_reference_id(anchor, require_older_association=False) if source_id is not None else None
    if source_id is not None and anchor_id is not None and str(source_id) != str(anchor_id):
        raise ValueError('Gaia DR4 source ID does not match astrometry_reference')
    anchor['gaia_reference_identity'] = 'verified' if anchor_id is not None else 'unresolved'
    return datasets, inputs, automatic, anchor


def require_gost_files(directory):
    """An explicit preset must never silently disable missing measurements."""
    directory = Path(directory)
    _file(directory, 'GOST', {}, ('*_hip2.abs',) if any(directory.glob('*_hip2.abs')) else ('*_hip2r.abs',))
    _file(directory, 'GOST', {}, ('*_gost.csv',))
    if find_catalogue_table(directory) is None:
        raise FileNotFoundError('astrometry_mode=GOST requires *_hipgaia.catalogues')
