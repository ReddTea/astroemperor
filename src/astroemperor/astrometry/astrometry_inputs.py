"""Deterministic local inputs for the public astrometry mode selector.

Optional ``AM/astrometry.json`` contains reference, gaia, hipparcos and
catalogue entries. Loader options have the same names as the public loaders;
paths are relative to AM. Catalogue geometry is an EpochAstrometry mapping.
No remote query or scientific metadata inference is performed here.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .catalogue_inputs import find_catalogue_table, read_catalogue_table, gaia_reference_id
from .joint_astrometry import (
    CatalogueAstrometry, EpochAstrometry, FrameCalibration, astrometry_input_keys,
    reference_state, select_datasets,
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
        requested_name = reference.upper()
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
        selected_name = requested_name or next(
            (name for name in ('GDR4', 'GDR3', 'GDR2') if name in named), None)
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
    scale = reference.pop('time_scale', 'tcb')
    if scale != 'tcb':
        # Proper motions retain their native TCB-year convention. Only the
        # epoch tag may have been exported in another explicitly named scale.
        from astropy.time import Time
        reference['ref_epoch'] = float(Time(reference['ref_epoch'], format='jd', scale=scale).tcb.jd)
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


def _load_hipparcos_iad_input(directory, mode, manifest):
    from .joint_hipparcos import load_hip2_iad

    options = _mapping(manifest.get('hipparcos', {}), 'hipparcos loader options')
    path = _file(directory, mode, options, ('H[0-9][0-9][0-9][0-9][0-9][0-9].d', '*_hip2.abs'))
    if path.suffix.lower() == '.abs':
        missing = {'reference', 'source', 'time_scale', 'input_state'} - set(options)
        if missing:
            raise ValueError(f'astrometry_mode={mode!r}: {directory / "astrometry.json"} hipparcos '
                             f'requires metadata {sorted(missing)} for {path}')
    try:
        if 'calibration' in options:
            options['calibration'] = _hydrate_calibration(options['calibration'])
        return load_hip2_iad(path, **options)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid Hipparcos file {path}: {exc}') from exc


def _load_catalogue_input(directory, mode, manifest):
    from .joint_hipparcos import load_hipparcos_catalogue

    manifest_path = directory / 'astrometry.json'
    if 'catalogue' not in manifest:
        raise FileNotFoundError(f'astrometry_mode={mode!r} requires file {manifest_path} '
                                'with a standalone catalogue entry')
    options = _mapping(manifest['catalogue'], 'catalogue loader options')
    if 'recalibrated_iad' in options:
        raise ValueError('astrometry_mode=catalogue requires a standalone solution; '
                         'pass an explicitly prepared CatalogueAstrometry to use IAD compression')
    try:
        geometry = _mapping(options.pop('geometry'), 'catalogue geometry')
        if 'calibration' in geometry:
            geometry['calibration'] = _hydrate_calibration(geometry['calibration'])
        options['geometry'] = EpochAstrometry(**geometry)
        return load_hipparcos_catalogue(**options)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid catalogue metadata '
                         f'in {manifest_path}: {exc}') from exc


def resolve_joint_inputs(directory, mode, supplied, reference=None, solutions=None):
    """Return validated datasets, populated inputs, automatic entries and anchor."""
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
        loader = _load_hipparcos_iad_input if mode == 'hip2_iad_recalibrated' else _load_catalogue_input
        automatic['hipparcos'] = inputs['hipparcos'] = loader(directory, mode, manifest)
    datasets = select_datasets(mode, inputs)
    try:
        anchor = _reference(directory, manifest, reference, solutions, mode)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'astrometry_mode={mode!r}: invalid reference metadata in '
                         f'{directory}: {exc}') from exc
    source_id = inputs['gaia'].provenance.get('source_id')
    anchor_id = gaia_reference_id(anchor) if source_id is not None else None
    if source_id is not None and anchor_id is not None and str(source_id) != str(anchor_id):
        raise ValueError('Gaia DR4 source ID does not match astrometry_reference')
    return datasets, inputs, automatic, anchor


def require_gost_files(directory):
    """An explicit preset must never silently disable missing measurements."""
    directory = Path(directory)
    for pattern in ('*_hip2.abs', '*_gost.csv'):
        _file(directory, 'GOST', {}, (pattern,))
    if find_catalogue_table(directory) is None:
        raise FileNotFoundError('astrometry_mode=GOST requires *_catalogue.hg234 or *_hipgaia.hg123')
