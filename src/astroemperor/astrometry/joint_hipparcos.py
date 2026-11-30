"""Hipparcos observations and fixed catalogue estimators for joint RV fits."""

from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
import re

from astropy.time import Time
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular

from .joint_astrometry import (
    CATALOGUE_ORDER, CatalogueAstrometry, EpochAstrometry, YEAR, _covariance,
)


RESIDUAL_OFFSET_MAS = 0.140
FIXED_DISPERSION_MAS = 2.25
HIP2_RECALIBRATION = 'Brandt, Michalik & Brandt (2023), doi:10.1093/rasti/rzad011'
_REDUCTIONS = ('Hip1', 'Hip2', 'Hip2_recalibrated')
_REFERENCE_TERMS = ('parallax', 'pmra', 'pmdec', 'accra', 'accdec', 'jerkra', 'jerkdec')


def _design(scan_ra, scan_dec, parallax_factor, years, solution_type):
    columns = [scan_ra, scan_dec, parallax_factor, years * scan_ra, years * scan_dec]
    if solution_type >= 7:
        columns.extend((0.5 * years**2 * scan_ra, 0.5 * years**2 * scan_dec))
    if solution_type == 9:
        columns.extend((years**3 / 6 * scan_ra, years**3 / 6 * scan_dec))
    return np.column_stack(columns)


def _estimator(design, covariance):
    """Whiten, then solve the full-rank weighted least-squares problem by QR."""
    covariance = _covariance(covariance, len(design), 'Hipparcos estimator covariance',
                             diagonal=True)
    nparam = design.shape[1]
    if covariance.ndim == 1:
        sigma = np.sqrt(covariance)
        whitened = design / sigma[:, None]
    else:
        lower = cholesky(covariance, lower=True)
        whitened = solve_triangular(lower, design, lower=True)
    if np.linalg.matrix_rank(whitened) != nparam:
        raise ValueError('Hipparcos scan geometry and weights cannot determine the declared solution')
    q, r = np.linalg.qr(whitened, mode='reduced')
    if covariance.ndim == 1:
        weighted_transpose = q.T / sigma
    else:
        weighted_transpose = solve_triangular(lower.T, q).T
    operator = solve_triangular(r, weighted_transpose)
    inverse_r = solve_triangular(r, np.eye(nparam))
    return operator, inverse_r @ inverse_r.T


def _reference(reference, supported_types):
    if not isinstance(reference, Mapping) or not reference.get('frame'):
        raise ValueError('Declare the native Hipparcos reference solution and its frame')
    solution_type = reference.get('solution_type')
    if solution_type not in supported_types:
        raise ValueError(f'Unsupported Hipparcos solution type {solution_type!r}; expected {supported_types}')
    required = ('ra', 'dec', 'ref_epoch') + _REFERENCE_TERMS[:solution_type - 2]
    try:
        values = np.asarray([reference[key] for key in required], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Hipparcos reference requires numeric ' + ', '.join(required)) from exc
    if values.shape != (len(required),) or not np.isfinite(values).all() or abs(values[1]) >= 90:
        raise ValueError('Invalid Hipparcos reference coordinates or astrometric coefficients')
    return dict(zip(required, values), frame=str(reference['frame']), solution_type=solution_type)


def _reference_vector(reference):
    # The published position defines the native tangent origin.
    terms = _REFERENCE_TERMS[:reference['solution_type'] - 2]
    return np.array([0.0, 0.0] + [reference[key] for key in terms])


def _read_javatool(path, input_state):
    try:
        from htof import parse as htof_parse
    except ImportError as exc:
        raise ImportError('Install htof to ingest Hipparcos-2 Java Tool .d files') from exc

    # Use the exact local file, even when a target directory contains several
    # reductions. HTOF still performs the source-specific Java Tool repair.
    class LocalJavaTool(htof_parse.HipparcosRereductionJavaTool):
        def get_intermediate_data_file_path(self, star_id, intermediate_data_directory):
            return str(path), ''

    parser = LocalJavaTool()
    header = parser.read_header('', str(path.parent))
    star_id = header['first']['HIP']
    if int(path.stem[1:]) != star_id:
        raise ValueError('Hipparcos Java Tool filename and header contain different HIP identifiers')
    flagged = Path(htof_parse.__file__).parent / 'data' / 'hip2_Javatool_flagged.txt'
    if (input_state == 'original' and flagged.is_file()
            and str(star_id) in flagged.read_text().split()):
        raise ValueError(f'HTOF flags HIP {star_id} as having an unreliable Java Tool refit')
    solution_type = header['first']['isol_n']
    if solution_type not in (5, 7, 9):
        raise ValueError(f'Unsupported Hipparcos-2 Java Tool solution type {solution_type}')
    with path.open() as stream:
        preamble = ''.join(stream.readline() for _ in range(5)).lower()
    if input_state == 'original' and 'recalibrated' in preamble:
        raise ValueError('Declare input_state="recalibrated" for a recalibrated Java Tool file')

    header, raw = parser.parse(str(star_id), str(path.parent), error_inflate=False,
                               attempt_adhoc_rejection=True, reject_known=True)
    additional = getattr(parser, 'additional_rejected_epochs', {})
    repaired = len(additional.get('orbit/scan_angle/time', ()))
    expected = int(header['first']['NRES'] - header['second']['NOB'])
    if (len(raw) != header['first']['NRES'] or repaired != expected
            or len(raw) - len(parser) < repaired):
        raise ValueError(f'Hipparcos-2 Java Tool inconsistencies for HIP {star_id} could not be repaired')

    names = ('ra', 'dec') + _REFERENCE_TERMS
    fields = ('RAdeg', 'DEdeg', 'Plx', 'pm_RA', 'pm_DE', 'dpmRA', 'dpmDE', 'ddpmRA', 'ddpmDE')
    reference = {name: header['third'][field] for name, field in zip(names, fields)}
    reference.update(ref_epoch=Time(1991.25, format='jyear', scale='tt').jd,
                     solution_type=solution_type, frame='Hipparcos-2')
    # EPOCH is a Julian-year offset from J1991.25(TT) in the native model.
    # HTOF's decimalyear conversion instead uses calendar-year lengths.
    years = parser.epoch - 1991.25
    scans = pd.DataFrame({'BJD': reference['ref_epoch'] + YEAR * years, 'EPOCH': years,
                          'PARF': parser.parallax_factors.to_numpy(),
                          'CPSI': np.sin(parser.scan_angle.to_numpy()),
                          'SPSI': np.cos(parser.scan_angle.to_numpy()),
                          'RES': parser.residuals.to_numpy(), 'SRES': parser.along_scan_errs.to_numpy(),
                          'IORB': parser._iorb.to_numpy()})
    provenance = {'hip_id': star_id, 'importer': f'HTOF {version("htof")} HipparcosRereductionJavaTool',
                  'epoch_conversion': 'J1991.25 TT plus native EPOCH in Julian years; no Rømer correction',
                  'java_tool_repaired_rows': repaired,
                  'rejected_rows': len(raw) - len(parser) - repaired}
    return scans, reference, provenance


def _read_hip2_input(path, input_state, reference, source, time_scale,
                     published_error_scale, covariance):
    """Read native Java Tool data or the caller-described normalized table."""
    provenance = {}
    if path.suffix.lower() == '.d':
        if reference is not None or published_error_scale is not None or covariance is not None:
            raise ValueError('Java Tool .d files supply their own reference and original uncertainties')
        if time_scale not in (None, 'tt'):
            raise ValueError('Hipparcos Java Tool native times are interpreted as TT')
        if re.fullmatch(r'H\d{6}\.d', path.name, re.IGNORECASE) is None:
            raise ValueError('Expected a Hipparcos-2 Java Tool filename of the form Hxxxxxx.d')
        scans, reference, provenance = _read_javatool(path, input_state)
        time_scale = 'tt'
        source = source or 'Hipparcos-2 Java Tool'
    else:
        if path.suffix.lower() != '.abs' or not source or not time_scale:
            raise ValueError('A prepared Hipparcos .abs file requires source and BJD time_scale')
        scans = pd.read_csv(path, sep=r'\s+')
        provenance = {'importer': 'EMPEROR .abs (caller-declared repaired row associations)',
                      'epoch_conversion': 'supplied BJD; native EPOCH for astrometric design'}
    return scans, reference, source, time_scale, provenance


def _hip2_covariance(sigma, covariance, kept, published_error_scale):
    """Select the input-row covariance and undo a declared published scaling."""
    base = sigma**2
    if covariance is not None:
        full = np.asarray(covariance, dtype=float)
        if full.shape != (len(kept), len(kept)):
            raise ValueError('Hipparcos scan covariance must be in input file row order')
        base = _covariance(full[np.ix_(kept, kept)], len(sigma), 'Hipparcos input covariance')
        if not np.allclose(base.diagonal(), sigma**2):
            raise ValueError('Hipparcos scan covariance diagonal must equal accepted SRES squared')
    if published_error_scale is not None:
        base = base / published_error_scale**2
    return base


def _recalibrate_hip2(residual, base, design, reference_al, reference_vector):
    """Apply the fixed Hip2 residual offset, dispersion and native refit."""
    identity = np.eye(len(residual)) if base.ndim == 2 else 1.0
    base = base + FIXED_DISPERSION_MAS**2 * identity
    operator, _ = _estimator(design, base)
    corrected = residual + RESIDUAL_OFFSET_MAS
    delta = operator @ corrected
    design_delta = design @ delta
    reference_al += design_delta
    reference_vector += delta
    residual = corrected - design_delta
    return residual, base, reference_al, reference_vector


def _hip2_provenance(provenance, *, source, path, reference, reference_epoch,
                      time_scale, reference_scale, reference_vector, input_state,
                      applied, published_error_scale, reference_extra_al, kept):
    """Record the native reference and each fixed preparation correction."""
    provenance.update(source=str(source), path=str(path), reduction='Hip2_recalibrated',
                      frame=reference['frame'], solution_type=reference['solution_type'],
                      reference_epoch=float(reference_epoch), input_time_scale=time_scale,
                      native_reference_epoch=float(reference['ref_epoch']),
                      native_reference_time_scale=reference_scale,
                      reference_tangent_degrees=(float(reference['ra']), float(reference['dec'])),
                      reference_vector=reference_vector.tolist(),
                      reference_parameter_order=CATALOGUE_ORDER + _REFERENCE_TERMS[3:reference['solution_type'] - 2],
                      input_state=input_state, recalibrated=True,
                      fixed_recalibration=HIP2_RECALIBRATION if applied else 'as supplied',
                      residual_offset_applied_mas=RESIDUAL_OFFSET_MAS if applied else 0.0,
                      fixed_dispersion_applied_mas=FIXED_DISPERSION_MAS if applied else 0.0,
                      removed_published_error_scale=published_error_scale,
                      reference_extra_al=reference_extra_al is not None,
                      rejected_rows=provenance.get('rejected_rows', 0) + int((~kept).sum()))
    return provenance


def _hip2_scan_rows(scans, solution_type):
    """Check required finite measurements and select positive-error rows."""
    columns = ('BJD', 'EPOCH', 'PARF', 'CPSI', 'SPSI', 'RES', 'SRES')
    if not set(columns).issubset(scans.columns):
        raise ValueError('Hipparcos scans require ' + ', '.join(columns))
    rows = scans.loc[:, list(columns)].to_numpy(dtype=float)
    kept = rows[:, -1] > 0
    if not np.isfinite(rows).all() or kept.sum() < solution_type:
        raise ValueError('Hipparcos IAD require finite measurements and enough accepted scans')
    return rows, kept


def _hip2_times(jd, reference_epoch, time_scale, reference_scale):
    """Convert observation and reference tags from their declared native scales."""
    if time_scale not in ('tt', 'tdb', 'tcb', 'utc'):
        raise ValueError('Hipparcos input time_scale must be tt, tdb, tcb or utc')
    times = Time(jd, format='jd', scale=time_scale).tcb.jd
    if reference_scale not in ('tt', 'tdb', 'tcb', 'utc'):
        raise ValueError('Hipparcos reference time_scale must be tt, tdb, tcb or utc')
    reference_epoch = Time(reference_epoch, format='jd', scale=reference_scale).tcb.jd
    return times, reference_epoch


def load_hip2_iad(path, *, input_state='original', reference=None, source=None, time_scale=None,
                  published_error_scale=None, covariance=None, calibration=None,
                  reference_extra_al=None):
    """Prepare Hip2 Java Tool or EMPEROR .abs data for the recalibrated IAD term.

    A normalised .abs file requires its actual IAD reference solution, a source
    description, and the time scale of its BJD column. The reference epoch
    shares that scale by default and may declare its own ``time_scale``.
    Exports must have repaired Java Tool row associations. Nonpositive SRES
    rows are dropped.
    An optional covariance is in input row order, in mas², with diagonal equal
    to SRES² on accepted rows. ``published_error_scale`` undoes a documented
    prior uniform goodness-of-fit scaling on original input. If provided,
    ``reference_extra_al`` is an additional fixed native reference path in mas
    (for example, perspective applied in the original reduction), in input
    row order for .abs or accepted row order for Java Tool files.
    """
    path = Path(path)
    if input_state not in ('original', 'recalibrated'):
        raise ValueError('Hipparcos IAD input_state must be original or recalibrated')
    if published_error_scale is not None and (input_state != 'original'
            or not np.isfinite(published_error_scale) or published_error_scale <= 0):
        raise ValueError('published_error_scale requires original input and a positive factor')
    scans, reference, source, time_scale, provenance = _read_hip2_input(
        path, input_state, reference, source, time_scale, published_error_scale, covariance)
    reference_scale = reference.get('time_scale', time_scale) if isinstance(reference, Mapping) else None
    reference = _reference(reference, (5, 7, 9))
    rows, kept = _hip2_scan_rows(scans, reference['solution_type'])
    jd, years, parallax_factor, scan_ra, scan_dec, residual, sigma = rows[kept].T
    scan_norm = np.hypot(scan_ra, scan_dec)
    if not np.allclose(scan_norm, 1.0, rtol=0, atol=2e-4):
        raise ValueError('Hipparcos CPSI/SPSI must be scan direction cosines')
    scan_ra, scan_dec = scan_ra / scan_norm, scan_dec / scan_norm
    # A prepared file may have converted BJD separately from its native epoch.
    if path.suffix.lower() == '.d':
        reference_scale = 'tt'
    times, reference_epoch = _hip2_times(jd, reference['ref_epoch'], time_scale, reference_scale)

    base = _hip2_covariance(sigma, covariance, kept, published_error_scale)

    design = _design(scan_ra, scan_dec, parallax_factor, years, reference['solution_type'])
    reference_vector = _reference_vector(reference)
    reference_al = design @ reference_vector
    if reference_extra_al is not None:
        extra = np.asarray(reference_extra_al, dtype=float)
        if extra.shape != (len(rows),) or not np.isfinite(extra).all():
            raise ValueError('Hipparcos reference_extra_al must contain one finite value per input row')
        reference_al += extra[kept]
    applied = input_state == 'original'
    if applied:
        residual, base, reference_al, reference_vector = _recalibrate_hip2(
            residual, base, design, reference_al, reference_vector)

    provenance = _hip2_provenance(
        provenance, source=source, path=path, reference=reference, reference_epoch=reference_epoch,
        time_scale=time_scale, reference_scale=reference_scale, reference_vector=reference_vector,
        input_state=input_state, applied=applied, published_error_scale=published_error_scale,
        reference_extra_al=reference_extra_al, kept=kept)
    return EpochAstrometry(
        times=times, scan_ra=scan_ra, scan_dec=scan_dec, parallax_factor=parallax_factor,
        tangent_point=(reference['ra'], reference['dec']), observed=residual, covariance=base,
        provenance=provenance, reference_al=reference_al, calibration=calibration,
        transit_id=scans.loc[kept, 'IORB'].to_numpy() if 'IORB' in scans else None,
        metadata={'native_years': years, 'reference_vector': reference_vector},
    )


def _standalone_catalogue_reference(reference, geometry, reduction,
                                    estimator_covariance, estimator_source):
    """Validate that standalone coefficients match their native scan geometry."""
    ref = _reference(reference, (5,))
    ref['reference_epoch'] = ref['ref_epoch']
    if not isinstance(geometry, EpochAstrometry) or estimator_covariance is None or not estimator_source:
        raise ValueError('Catalogue requires matching scan geometry, estimator weights and their source')
    if (geometry.provenance.get('reduction') != reduction
            or geometry.provenance.get('frame') != ref['frame']
            or geometry.provenance.get('solution_type') != ref['solution_type']
            or geometry.provenance.get('reference_epoch') != ref['reference_epoch']
            or geometry.tangent_point != (ref['ra'], ref['dec'])):
        raise ValueError('Catalogue and scan geometry must share reduction, frame, epoch, origin and solution type')
    vector = _reference_vector(ref)
    geometry_vector = geometry.metadata.get('reference_vector')
    if geometry_vector is not None and (np.shape(geometry_vector) != vector.shape
            or not np.allclose(geometry_vector, vector, rtol=0, atol=1e-8)):
        raise ValueError('Catalogue reference coefficients do not match the scan reference path')
    return ref, vector


def _catalogue_design(geometry, estimator_design):
    """Use the declared AL Jacobian or the native five-parameter design."""
    if estimator_design is None:
        years = np.asarray(geometry.metadata.get('native_years'), dtype=float)
        if years.shape != geometry.times.shape or not np.isfinite(years).all():
            raise ValueError('Catalogue geometry requires finite native scan years or an explicit estimator design')
        design = _design(geometry.scan_ra, geometry.scan_dec, geometry.parallax_factor, years, 5)
    else:
        design = np.asarray(estimator_design, dtype=float)
        if design.shape != (len(geometry.times), 5) or not np.isfinite(design).all():
            raise ValueError('Hipparcos estimator design must have five finite columns in catalogue order')
    return design


def _catalogue_provenance(source, reduction, ref, estimator_source, estimator_design, geometry):
    """Describe the fixed catalogue estimator and its source geometry."""
    provenance = {'source': str(source), 'reduction': reduction, 'solution_type': 5,
                  'frame': ref['frame'], 'reference_epoch': float(ref['reference_epoch']),
                  'parameter_order': CATALOGUE_ORDER,
                  'units': ('mas', 'mas', 'mas', 'mas/year', 'mas/year'),
                  'estimator_source': str(estimator_source),
                  'estimator_design': 'supplied' if estimator_design is not None else 'linear five-parameter',
                  'geometry': geometry.provenance}
    return provenance


def load_hipparcos_catalogue(*, source, reduction, reference=None, observed=None, covariance=None,
                              geometry=None, estimator_covariance=None, estimator_source=None,
                              estimator_design=None, recalibrated_iad=None):
    """Prepare a native five-parameter catalogue observable.

    Supply a standalone catalogue and the matching scan geometry and estimator
    weights, or compress a recalibrated five-parameter Hip2 IAD data set. A
    standalone ``reference`` uses JD TCB and its published RA/Dec as the
    tangent point. ``observed`` and ``covariance`` use ``CATALOGUE_ORDER``
    with positions given as local offsets in mas, parallax in mas, and proper
    motions in mas/year. When observed is omitted, reference is the measured
    catalogue solution. ``estimator_covariance`` is the fixed AL covariance
    (variances or full matrix in mas²) of the catalogue estimator, independent
    of the supplied catalogue covariance and any sampled noise. Include
    ``metadata['native_years']`` in the geometry, relative to the declared
    reference epoch, or pass the actual AL Jacobian in ``estimator_design``.
    """
    if not source or reduction not in _REDUCTIONS:
        raise ValueError(f'Catalogue requires a standalone source and a reduction from {_REDUCTIONS}')
    if recalibrated_iad is not None:
        if (reduction != 'Hip2_recalibrated' or not isinstance(recalibrated_iad, EpochAstrometry)
                or not recalibrated_iad.provenance.get('recalibrated') or any(
                    item is not None for item in (reference, observed, covariance, geometry,
                                                  estimator_covariance, estimator_source,
                                                  estimator_design))):
            raise ValueError('Catalogue compression requires only a recalibrated Hip2 IAD with its metadata')
        geometry = recalibrated_iad
        ref = geometry.provenance
        if ref.get('solution_type') != 5:
            raise ValueError('Catalogue mode supports five-parameter Hipparcos solutions only')
        vector = geometry.metadata['reference_vector']
        estimator_covariance = geometry.covariance
        estimator_source = 'Fixed recalibrated Hipparcos IAD covariance'
    else:
        ref, vector = _standalone_catalogue_reference(
            reference, geometry, reduction, estimator_covariance, estimator_source)
        if observed is None:
            observed = vector

    design = _catalogue_design(geometry, estimator_design)
    operator, fitted_covariance = _estimator(design, estimator_covariance)
    if recalibrated_iad is not None:
        observed = vector + operator @ geometry.observed
        covariance = fitted_covariance
    elif covariance is None:
        raise ValueError('A standalone Hipparcos catalogue requires its full 5 by 5 covariance')
    provenance = _catalogue_provenance(
        source, reduction, ref, estimator_source, estimator_design, geometry)
    return CatalogueAstrometry(geometry=geometry, observed=observed, covariance=covariance,
                               operator=operator, reference=vector, provenance=provenance)
