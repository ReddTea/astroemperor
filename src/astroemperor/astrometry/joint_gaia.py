"""Gaia DR4 local-plane epoch observations for the joint astrometric model."""

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import block_diag

from .gaia_iad import _identifier, _prepare_gaia_epoch, read_gaia_epoch_csv
from .joint_astrometry import EpochAstrometry, FrameCalibration, _covariance


DR4_REFERENCE_EPOCH = 2017.5  # Julian year, TCB
AU_LIGHT_TIME_SECONDS = 499.004783836156
GAIA_DATA_MODEL = 'https://www.cosmos.esa.int/web/gaia/dr4#datamodel'
GAIA_SOURCE_UPDATE = 'https://esa.github.io/gaia-supdate/'


def _archive_cell(value):
    """Preserve exact integers and element masks in a VOTable transit cell."""
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    if np.ma.is_masked(value):
        return ''
    if isinstance(value, bytes):
        return value.decode()
    return str(value.item() if isinstance(value, np.generic) else value)


def _read_epoch_data(path, options):
    if Path(path).suffix.lower() not in ('.xml', '.vot', '.votable'):
        return read_gaia_epoch_csv(path, options)

    from astropy.io.votable import parse_single_table

    archive = parse_single_table(path)
    table = archive.to_table(use_names_over_ids=True)
    raw = pd.DataFrame({name: [_archive_cell(value) for value in table[name]]
                        for name in table.colnames})
    # DATAMODEL_STANDARD may store these documented per-source scalars as
    # TABLE PARAMs rather than repeating them in every transit FIELD. No other
    # PARAM becomes observation data; original FIELD arrays/masks stay intact.
    source_scalars = {'source_id': ('long', ''), 'solution_id': ('long', ''),
                      'ra0': ('double', 'deg'), 'dec0': ('double', 'deg')}
    constants = {}
    for parameter in archive.params:
        name = parameter.name or parameter.ID
        if name not in source_scalars:
            continue
        if name in constants:
            raise ValueError('Duplicate per-source TABLE PARAM: ' + name)
        datatype, unit = source_scalars[name]
        native_unit = '' if parameter.unit is None else str(parameter.unit)
        if (parameter.datatype != datatype or native_unit != unit
                or parameter.arraysize not in (None, '1')):
            raise ValueError('Unverified native per-source PARAM datatype/unit/shape: ' + name)
        value = parameter.value
        if isinstance(value, np.ndarray) and value.size == 1:
            value = value.reshape(-1)[0]
        if datatype == 'long':
            value = _identifier(value, name)
            if value <= 0:
                raise ValueError('Per-source PARAM requires a positive exact identifier: ' + name)
            serialized = str(value)
        else:
            value = float(value)
            if not np.isfinite(value):
                raise ValueError('Per-source coordinate PARAM is not finite: ' + name)
            serialized = str(value)
        field_present = name in raw
        if field_present:
            for item in raw[name]:
                previous = _identifier(item, name) if datatype == 'long' else float(item)
                if previous != value:
                    raise ValueError('FIELD conflicts with per-source TABLE PARAM: ' + name)
        else:
            raw[name] = serialized
        constants[name] = {'origin': 'TABLE_PARAM', 'datatype': datatype, 'unit': unit,
                           'value': serialized, 'field_present': field_present,
                           'broadcast_rows': 0 if field_present else len(raw)}
    result = _prepare_gaia_epoch(raw, path, options, input_format='votable')
    result['archive_table'] = table
    if constants:
        result['archive_constant_params'] = constants
        result['processing']['broadcast_table_params'] = [name for name, entry in constants.items()
                                                         if not entry['field_present']]
    return result


def _accepted_ccds(prepared):
    indices = ['row_index', 'ccd_index']
    fitted = pd.MultiIndex.from_frame(prepared['data'][indices])
    return prepared['ccd_data'].set_index(indices).loc[fitted].reset_index()


def _prepare_dr4_observations(path, settings):
    """Align accepted archive CCDs and reject duplicate or mixed solutions."""
    prepared = _read_epoch_data(path, settings)
    ccd = _accepted_ccds(prepared)
    if ccd.duplicated(subset=['transit_id', 'obs_time_tcb']).any():
        raise ValueError('Duplicate Gaia CCD observations have the same transit ID and CCD time')
    solution_ids = sorted(set(ccd['solution_id'])) if 'solution_id' in ccd else []
    if len(solution_ids) > 1:
        raise ValueError('Gaia epoch data must come from a single archive solution_id')
    return prepared, ccd, solution_ids


def _dr4_covariance(data, transit_id, covariance, transit_jitter, metadata=None):
    """Build the fixed measurement baseline in selected CCD order."""
    baseline = data['SRES'].to_numpy()**2
    if covariance is not None:
        baseline = _covariance(covariance, len(data), 'Gaia supplied CCD covariance', diagonal=True).copy()
    extra_variance = data['EXCESS_NOISE'].to_numpy()**2
    if baseline.ndim == 1:
        baseline += extra_variance
    else:
        baseline[np.diag_indices_from(baseline)] += extra_variance
    if transit_jitter:
        if baseline.ndim == 1:
            if metadata is not None:
                metadata['transit_covariance_diagonal'] = baseline.copy()
            baseline = np.diag(baseline)
        baseline += float(transit_jitter)**2 * (transit_id[:, None] == transit_id[None, :])
    return baseline


def _dr4_colour_calibration(ccd, colour_model, colour_offset, colour_sigma,
                            calibration, data_release, frame):
    """Prepare fixed colour signal or append its independent Gaussian prior."""
    colour = {'model': colour_model, 'offset_per_micron': float(colour_offset)}
    fixed_signal = None
    if colour_model == 'constrained' or colour_offset:
        columns = ['colour_factor_al', 'nu_eff_used_in_astrometry']
        if set(columns) - set(ccd.columns):
            raise ValueError('A Gaia colour correction requires colour_factor_al and nu_eff_used_in_astrometry')
        factor, nu_eff = ccd[columns].to_numpy(dtype=float).T
        if (not np.isfinite(factor).all() or not np.isfinite(nu_eff).all()
                or (nu_eff <= 0).any() or not np.allclose(nu_eff, nu_eff[0], rtol=0, atol=1e-8)):
            raise ValueError('A Gaia colour correction requires finite factors and a constant adopted effective wavenumber')
        # ESA's archive-to-AGIS source update multiplies the archive factor by
        # -1000 and expresses the offset in nm^-1. In micrometre units the
        # multiplicative coefficient is -1.
        basis = (-factor)[:, None]
        colour['adopted_wavenumber_per_micron'] = float(nu_eff[0])
        if colour_model == 'fixed':
            fixed_signal = basis[:, 0] * colour_offset
        else:
            colour['sigma_per_micron'] = float(colour_sigma)
            colour_prior = {'source': GAIA_SOURCE_UPDATE, 'release': data_release, 'frame': frame,
                            'term': 'differential pseudocolour'}
            if calibration is None:
                calibration = FrameCalibration(basis, [colour_offset], [[colour_sigma**2]], colour_prior)
            else:
                calibration = FrameCalibration(
                    np.column_stack((calibration.design, basis)),
                    np.append(calibration.mean, colour_offset),
                    block_diag(calibration.covariance, [[colour_sigma**2]]),
                    dict(calibration.provenance, pseudocolour=colour_prior))
    return colour, fixed_signal, calibration


def _dr4_provenance(prepared, solution_ids, data_release, frame, colour,
                    excess_noise, covariance, transit_jitter):
    """Describe archive conventions and the baseline used by the likelihood."""
    provenance = {
        'source': prepared['input_path'], 'source_id': prepared['source_id'],
        'release': 'DR4', 'data_release': data_release, 'frame': frame,
        'archive_solution_ids': solution_ids,
        'data_model': GAIA_DATA_MODEL, 'observation_kind': prepared['observation_kind'],
        'input_format': prepared['input_format'], 'time_scale': 'TCB',
        'native_reference_epoch_jd_tcb': prepared['epoch_origin'],
        'barycentric_correction_applied': True, 'scan_angle_unit': 'deg',
        'measurement_unit': 'mas', 'colour': colour, 'agis_excess_noise_policy': excess_noise,
        'baseline_errors': ('centroid_pos_error_al (IPD and AGIS calibration excess)'
                            if covariance is None else 'supplied CCD covariance'),
        'fixed_transit_jitter_mas': float(transit_jitter), 'processing': prepared['processing'],
    }
    return provenance


def load_gaia_dr4(path, *, expected_source_id=None, data_release='Gaia DR4',
                  frame='Gaia-CRF4 (ICRS-aligned)', reference_epoch=DR4_REFERENCE_EPOCH,
                  options=None, excess_noise='exclude', colour_model='fixed',
                  colour_offset=0.0, colour_sigma=0.085, transit_jitter=0.0,
                  covariance=None, calibration=None):
    """Load Gaia DR4 archive-format CSV or VOTable transit data for orbital inference.

    The likelihood uses individual along-scan CCD centroids in mas. The data
    model supplies the local-plane tangent point, scan direction, parallax
    factor and barycentric timestamp in TCB. ``options`` accepts the quality
    filters of :func:`read_gaia_epoch_csv`. ``expected_source_id`` validates or
    selects the source using its exact identifier.

    The default baseline uses ``centroid_pos_error_al``, which includes the
    IPD uncertainty and the AGIS calibration excess. A supplied covariance
    can replace these variances and must follow the selected CCDs in
    ascending time order (file order for ties). ``excess_noise='baseline'``
    adds the AGIS single-source excess variance to that baseline, and
    ``transit_jitter`` adds a fixed common-mode variance among CCDs of each
    transit. Both are in the baseline to which the measurement scale applies.

    In the fixed-colour model the centroids already incorporate the archive
    effective wavenumber. An optional ``colour_offset`` is the correction in
    inverse microns relative to that value. The constrained-colour model uses
    this offset as the mean of a Gaussian prior with width ``colour_sigma`` in
    the same units. Its uncertainty is marginalized outside the measurement
    scaling, along with any independently provided ``FrameCalibration``.
    """
    if options is not None and not isinstance(options, Mapping):
        raise ValueError('Gaia epoch options must be a mapping')
    if excess_noise not in ('exclude', 'baseline'):
        raise ValueError("Gaia excess_noise must be 'exclude' or 'baseline'")
    if colour_model not in ('fixed', 'constrained'):
        raise ValueError("Gaia colour_model must be 'fixed' or 'constrained'")
    if not all(isinstance(v, str) and v.strip() for v in (frame, data_release)):
        raise ValueError('Gaia frame and data release provenance must be specified')
    if not np.isfinite(colour_offset):
        raise ValueError('Gaia colour_offset must be finite (inverse microns)')
    if colour_model == 'constrained' and (not np.isfinite(colour_sigma) or colour_sigma <= 0):
        raise ValueError('Gaia colour_sigma must be positive (inverse microns)')
    if not np.isfinite(transit_jitter) or transit_jitter < 0:
        raise ValueError('Gaia transit_jitter must be nonnegative (mas)')
    if calibration is not None and not isinstance(calibration, FrameCalibration):
        raise ValueError('Gaia frame calibration must be a FrameCalibration')
    settings = dict(options or {})
    conflicting = {'reference_epoch', 'epoch_origin', 'excess_noise'} & settings.keys()
    if conflicting:
        raise ValueError('Declare the Gaia native epoch and excess-noise policy through load_gaia_dr4')
    settings.update(reference_epoch=reference_epoch, excess_noise=excess_noise == 'baseline')
    if expected_source_id is not None:
        expected_source_id = _identifier(expected_source_id, 'expected_source_id')
        if _identifier(settings.get('source_id', expected_source_id), 'source_id') != expected_source_id:
            raise ValueError('Gaia source_id disagrees with expected_source_id')
        settings['source_id'] = expected_source_id
    prepared, ccd, solution_ids = _prepare_dr4_observations(path, settings)
    data = prepared['data']
    transit_id = data['transit_id'].to_numpy(dtype=np.int64)
    metadata = dict(prepared, accepted_ccds=ccd)
    baseline = _dr4_covariance(data, transit_id, covariance, transit_jitter, metadata)
    colour, fixed_signal, calibration = _dr4_colour_calibration(
        ccd, colour_model, colour_offset, colour_sigma, calibration, data_release, frame)
    provenance = _dr4_provenance(
        prepared, solution_ids, data_release, frame, colour, excess_noise, covariance, transit_jitter)
    tangent = prepared['tangent_reference']
    return EpochAstrometry(
        times=data['BJD'].to_numpy(), scan_ra=data['CPSI'].to_numpy(), scan_dec=data['SPSI'].to_numpy(),
        parallax_factor=data['PARF'].to_numpy(), tangent_point=(tangent['ra'], tangent['dec']),
        observed=data['RES'].to_numpy(), covariance=baseline, provenance=provenance,
        parallax_factor_radial=-ccd['obs_time_bary_corr'].to_numpy(dtype=float) / (1e9 * AU_LIGHT_TIME_SECONDS),
        fixed_signal=fixed_signal, calibration=calibration, transit_id=transit_id,
        metadata=metadata,
    )


def reproduce_gaia_source(path, *, source_id=None, model='6p_constrained_colour'):
    """Run ESA's source-update diagnostic on archive CCDs with its AGIS noise model.

    Requires the optional ``gaiasupdate`` package. Returns the ESA result with
    its native TCB time convention. This output is derived from the epoch
    data and is for catalogue reproduction, outside the joint likelihood.
    """
    if model not in ('5p_single_source', '6p_constrained_colour'):
        raise ValueError('Select an ESA five-parameter or constrained-colour six-parameter model')
    try:
        from gaiasupdate.epoch_astrometry import GaiaEpochAstrometryArchive
    except ImportError as exc:
        raise ImportError('Gaia catalogue reproduction requires the optional gaiasupdate package') from exc

    settings = {'reference_epoch': DR4_REFERENCE_EPOCH, 'excess_noise': True}
    if source_id is not None:
        settings['source_id'] = source_id
    prepared = _read_epoch_data(path, settings)
    ccd = _accepted_ccds(prepared)
    types = {
        'source_id': np.int64, 'obs_time_tcb': np.int64, 'obs_time_bary_corr': float,
        'centroid_pos_al': float, 'centroid_pos_error_al': float, 'scan_pos_angle': float,
        'parallax_factor_al': float, 'colour_factor_al': float, 'used_by_agis_al': bool,
        'agis_source_excess_noise': float, 'ccd_proc_flags': np.int16, 'ipd_error_al': float,
        'nu_eff_used_in_astrometry': float,
    }
    missing = types.keys() - set(ccd.columns)
    if missing:
        raise ValueError('ESA source update is missing archive columns: ' + ', '.join(sorted(missing)))
    archive = ccd[list(types)].astype(types)
    return GaiaEpochAstrometryArchive.supdate(archive, prepared['source_id'], model=model)
