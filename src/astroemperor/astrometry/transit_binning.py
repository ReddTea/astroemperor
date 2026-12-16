"""One baseline-covariance-weighted GDR4 observation per field transit."""

from copy import deepcopy

import numpy as np
import pandas as pd


def bin_gdr4_transits(epochs):
    """Return a derived epoch object; never change the source CCD observations.

    Fixed GLS weights use the supplied measurement covariance, not fitted noise.
    This is approximate data compression: within-transit scatter is discarded.
    Independent CCD jitter is propagated through the same linear transform.
    """
    from .joint_astrometry import EpochAstrometry, FrameCalibration

    if not isinstance(epochs, EpochAstrometry):
        raise ValueError('GDR4 transit binning requires epoch astrometry')
    if epochs.transit_id is None:
        raise ValueError('GDR4 transit binning requires an ID for every CCD; '
                         'set gdr4_transit_binning=False before load_data() to fit individual CCDs')
    groups, identifiers = pd.factorize(np.asarray(epochs.transit_id), sort=False)
    if (groups < 0).any():
        raise ValueError('GDR4 transit binning requires nonmissing transit IDs; '
                         'set gdr4_transit_binning=False before load_data() to fit individual CCDs')
    weights = np.zeros((len(identifiers), len(epochs.times)))
    counts = np.bincount(groups)
    for group in range(len(identifiers)):
        selected = np.flatnonzero(groups == group)
        if epochs.covariance.ndim == 1:
            precision = 1 / epochs.covariance[selected]
        else:
            block = epochs.covariance[np.ix_(selected, selected)]
            precision = np.linalg.solve(block, np.ones(len(selected)))
        weights[group, selected] = precision / precision.sum()

    # Averaging nearby scan directions slightly changes their norm. Apply the
    # same rescaling to the measurements, covariance and additive model terms.
    scan_ra, scan_dec = weights @ epochs.scan_ra, weights @ epochs.scan_dec
    norm = np.hypot(scan_ra, scan_dec)
    if not np.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError('GDR4 transit has incompatible scan directions')
    transform = weights / norm[:, None]
    if epochs.covariance.ndim == 1:
        covariance = np.sum(transform**2 * epochs.covariance, axis=1)
    else:
        covariance = transform @ epochs.covariance @ transform.T
        covariance = (covariance + covariance.T) / 2
        off_diagonal = covariance.copy()
        np.fill_diagonal(off_diagonal, 0.)
        if not np.any(off_diagonal):
            covariance = covariance.diagonal().copy()
    calibration = None
    if epochs.calibration is not None:
        source = epochs.calibration
        calibration = FrameCalibration(transform @ source.design, source.mean.copy(),
                                       source.covariance.copy(), deepcopy(source.provenance))
    provenance = deepcopy(epochs.provenance)
    provenance['transit_binning'] = {'method': 'baseline_covariance_weighted',
                                    'n_ccd': len(epochs.times), 'n_transits': len(identifiers),
                                    'approximate': True}
    metadata = deepcopy(epochs.metadata)
    metadata.pop('transit_covariance_diagonal', None)  # CCD-shaped loader hint
    metadata['transit_binning'] = {
        'transform': transform, 'counts': counts,
        'jitter_variance_factors': np.sum(transform**2, axis=1),
    }
    def average(name):
        values = getattr(epochs, name)
        return None if values is None else transform @ values

    # Centre the sum to avoid losing subsecond timing precision in large JDs.
    times = epochs.times[0] + weights @ (epochs.times - epochs.times[0])
    return EpochAstrometry(
        times=times, scan_ra=scan_ra / norm, scan_dec=scan_dec / norm,
        parallax_factor=transform @ epochs.parallax_factor,
        tangent_point=epochs.tangent_point, observed=transform @ epochs.observed,
        covariance=covariance, provenance=provenance,
        reference_al=average('reference_al'), fixed_signal=average('fixed_signal'),
        calibration=calibration, transit_id=np.array(identifiers, copy=True), metadata=metadata,
        parallax_factor_radial=(None if epochs.parallax_factor_radial is None
                                else weights @ epochs.parallax_factor_radial))
