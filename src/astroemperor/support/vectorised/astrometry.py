"""Batched Hipparcos/Gaia IAD and catalogue likelihoods.

Arrays use point, coordinate, and epoch axes. Only source and companion counts
are looped over; observations and sampler points use NumPy broadcasting.
"""

import kepler
import numpy as np

from ...astrometry.astrometry_geometry import tangent_plane
from ...param_repo import ParameterLayout, physical_orbit_parameters
from ...globals import (
    DAYS_PER_YEAR, LEGACY_AUYR_KMS, LEGACY_MAS_PER_RAD, LEGACY_PC_TO_AU,
    LOG_2PI, MAS_PER_DEG_LONG as MAS_PER_DEG, PC_PER_KPC,
)


def expand(theta, fixed):
    """Restore fixed parameters along the last axis of a free-vector batch."""
    theta = np.asarray(theta, dtype=float)
    layout = fixed if isinstance(fixed, ParameterLayout) else ParameterLayout(fixed)
    if theta.ndim != 2 or theta.shape[1] != layout.nfree:
        raise ValueError('Expected a batch with one column per free parameter')
    return layout.expand(theta, allow_full=False)


def propagate(state, epochs, reference_epoch):
    """Batch equivalent of the existing six-coordinate space propagation."""
    ra, dec, parallax, pmra, pmdec, rv = state.T
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    cosra, sinra, cosdec, sindec = np.cos(ra), np.sin(ra), np.cos(dec), np.sin(dec)
    distance = 1 / parallax
    x, y, z = cosdec * cosra * distance * PC_PER_KPC, cosdec * sinra * distance * PC_PER_KPC, sindec * distance * PC_PER_KPC
    vra, vdec, vr = pmra * distance, pmdec * distance, rv / LEGACY_AUYR_KMS
    vx = vr * cosdec * cosra - vdec * sindec * cosra - vra * sinra
    vy = vr * cosdec * sinra - vdec * sindec * sinra + vra * cosra
    vz = vr * sindec + vdec * cosdec
    elapsed = (np.asarray(epochs) - reference_epoch) / (DAYS_PER_YEAR * LEGACY_PC_TO_AU)
    x1, y1, z1 = (position[:, None] + velocity[:, None] * elapsed
                   for position, velocity in ((x, vx), (y, vy), (z, vz)))
    dec1 = np.arctan2(z1, np.sqrt(x1**2 + y1**2))
    ra1 = np.arctan2(y1, x1) % (2 * np.pi)
    distance1 = np.sqrt(x1**2 + y1**2 + z1**2) * 1e-3
    cr, sr, cd, sd = np.cos(ra1), np.sin(ra1), np.cos(dec1), np.sin(dec1)
    zeros, ones = np.zeros_like(cr), np.ones_like(cr)
    rotz = np.array([[cr, sr, zeros], [-sr, cr, zeros], [zeros, zeros, ones]]).transpose(2, 3, 0, 1)
    roty = np.array([[cd, zeros, sd], [zeros, ones, zeros], [-sd, zeros, cd]]).transpose(2, 3, 0, 1)
    velocity = np.einsum('ntij,nj->nti', np.matmul(roty, rotz), np.column_stack((vx, vy, vz)))
    return np.stack((np.rad2deg(ra1), np.rad2deg(dec1), 1 / distance1,
                     velocity[:, :, 1] / distance1, velocity[:, :, 2] / distance1,
                     velocity[:, :, 0] * LEGACY_AUYR_KMS), axis=2)


class AstrometryModel:
    """Bind immutable NumPy data once, retaining scalar diagnostics unchanged."""
    def __init__(self, runtime):
        self.scalar = runtime['loglike_AM']
        self.fixed = np.asarray(runtime['mod_fixed_'], dtype=object)
        self.parameter_layout = ParameterLayout(self.fixed)
        self.offset_slice = runtime['AM_OFFSET_SLICE']
        self.orbit_slices = runtime['AM_KEPLER_SLICES']
        self.orbit_transforms = runtime.get('AM_ORBIT_TRANSFORMS', ())
        self.jitter_indices = runtime['AM_JITTER_INDICES']
        self.scalar_indices = runtime.get('AM_SCALAR_INDICES', self.jitter_indices)
        self.reference = runtime['AM_catalogs_obs_ref']
        self.reference_epoch = runtime['AM_ref_epoch_']
        self.times = runtime['AM_ORBIT_ELAPSED']
        self.catalogue_times = runtime['AM_catalogs_times']
        self.fit_index = runtime['AM_iref_']
        self.sources = {}
        for name, source in runtime['IAD_SOURCES'].items():
            data = source['data']
            arrays = {key: data[key].to_numpy(copy=True) for key in
                      ('BJD', 'EPOCH', 'CPSI', 'SPSI', 'PARF', 'RES', 'SRES')}
            arrays['variance'] = arrays['SRES']**2
            if 'EXCESS_NOISE' in data:
                arrays['variance'] += data['EXCESS_NOISE'].to_numpy()**2
            self.sources[name] = dict(source, arrays=arrays)
        self.catalogues = runtime['CATALOG_SOURCES']
        if self.catalogues:
            self.gost_slice = runtime['SOURCE_SLICES']['GOST']
            self.gost_times = runtime['time_iad_gost']
            self.gost_ra, self.gost_dec, self.gost_parallax = (
                runtime[key] for key in ('SPSI_GOST_', 'CPSI_GOST_', 'PARF_GOST_'))
            self.projection_reference = runtime['AM_PROJECTION_REFERENCE']

    def state(self, theta):
        offsets = theta[:, self.offset_slice].copy()
        offsets[:, 0] = offsets[:, 0].astype(np.longdouble) / MAS_PER_DEG / np.cos(np.deg2rad(self.reference[1]))
        offsets[:, 1] = offsets[:, 1].astype(np.longdouble) / MAS_PER_DEG
        return self.reference - np.column_stack((offsets, np.zeros(len(theta))))

    def orbit(self, theta, parallax):
        prediction = np.zeros((len(theta), 6, len(self.times)))
        for indices in self.orbit_slices:
            period, amplitude, phase, ecc, omega, inc, node = theta[:, indices].T[:, :, None]
            sin_i, cos_i = np.sin(inc), np.cos(inc)
            root = np.sqrt(1 - ecc**2)
            anomaly = kepler.solve(2 * np.pi / period * self.times + phase,
                                   np.broadcast_to(ecc, (len(theta), len(self.times))))
            true_anomaly = 2 * np.arctan(np.sqrt((1 + ecc) / (1 - ecc)) * np.tan(anomaly / 2))
            so, co, sn, cn = np.sin(omega), np.cos(omega), np.sin(node), np.cos(node)
            a, b = co * cn - so * sn * cos_i, co * sn + so * cn * cos_i
            f, g = -so * cn - co * sn * cos_i, -so * sn + co * cn * cos_i
            c, h = so * sin_i, co * sin_i
            x, y = np.cos(anomaly) - ecc, root * np.sin(anomaly)
            vx, vy = -np.sin(true_anomaly), np.cos(true_anomaly) + ecc
            alpha0 = amplitude / sin_i / PC_PER_KPC / LEGACY_AUYR_KMS
            beta0 = period / DAYS_PER_YEAR * (amplitude / PC_PER_KPC / LEGACY_AUYR_KMS) * root / (2 * np.pi) / sin_i
            alpha, beta = alpha0 * parallax[:, None], beta0 * parallax[:, None]
            prediction += np.stack((beta * (b * x + g * y), beta * (a * x + f * y),
                                     -beta * (c * x + h * y) * parallax[:, None] / LEGACY_MAS_PER_RAD,
                                     alpha * (b * vx + g * vy), alpha * (a * vx + f * vy),
                                     alpha0 * (c * vx + h * vy) * LEGACY_AUYR_KMS), axis=1)
        return prediction

    def predict_iad(self, source, orbit, state):
        data = source['arrays']
        epoch = orbit[:, :, source['slice']]
        if source['observation_kind'] == 'along_scan_position':
            bary = propagate(state, data['BJD'], self.reference_epoch)
            origin = source['tangent_reference']
            east, north = tangent_plane(bary[:, :, 0], bary[:, :, 1], origin['ra'], origin['dec'])
            return (data['CPSI'] * (east + epoch[:, 0])
                    + data['SPSI'] * (north + epoch[:, 1])
                    + data['PARF'] * (bary[:, :, 2] + epoch[:, 2]))
        bary = propagate(state, [source['ref_epoch']], self.reference_epoch)[:, 0]
        reference = source['reference']
        ra = (bary[:, 0] - reference[0]) * np.cos(np.deg2rad(.5 * (reference[1] + bary[:, 1]))) * MAS_PER_DEG
        dec = (bary[:, 1] - reference[1]) * MAS_PER_DEG
        return (data['CPSI'] * (epoch[:, 0] + ra[:, None]
                              + (bary[:, 3] - reference[3])[:, None] * data['EPOCH'])
                + data['SPSI'] * (epoch[:, 1] + dec[:, None]
                                 + (bary[:, 4] - reference[4])[:, None] * data['EPOCH'])
                + data['PARF'] * (bary[:, 2] - reference[2])[:, None])

    def predict_gost(self, orbit, state):
        bary = propagate(state, self.catalogue_times, self.reference_epoch)[:, self.fit_index]
        elapsed = self.gost_times - self.reference_epoch
        dec = np.deg2rad(bary[:, 1, None]) + bary[:, 4, None] * elapsed / DAYS_PER_YEAR / LEGACY_MAS_PER_RAD
        ra = np.deg2rad(bary[:, 0, None]) + bary[:, 3, None] * elapsed / DAYS_PER_YEAR / np.cos(dec) / LEGACY_MAS_PER_RAD
        epoch = orbit[:, :, self.gost_slice]
        dec = np.rad2deg(dec) + epoch[:, 1].astype(np.longdouble) / MAS_PER_DEG
        east = ((np.rad2deg(ra) - self.projection_reference['ra']) * np.cos(np.deg2rad(dec))
                * MAS_PER_DEG + epoch[:, 0])
        north = (dec - self.projection_reference['dec']) * MAS_PER_DEG
        return (self.gost_ra * east + self.gost_dec * north
                + self.gost_parallax * (bary[:, 2, None] + epoch[:, 2]))

    def components(self, theta):
        theta = expand(theta, self.parameter_layout)
        theta = physical_orbit_parameters(theta, self.orbit_transforms)
        state = self.state(theta)
        valid = np.isfinite(state).all(axis=1) & (state[:, 2] > 0)
        for indices in self.orbit_slices:
            orbit = theta[:, indices]
            valid &= (np.isfinite(orbit).all(axis=1) & (orbit[:, 0] > 0)
                      & (orbit[:, 3] >= 0) & (orbit[:, 3] < 1)
                      & (orbit[:, 5] > 0) & (orbit[:, 5] < np.pi))
        values = {name: np.full(len(theta), -np.inf) for name in (*self.sources, *self.catalogues)}
        if not valid.any():
            return values
        selected, state = theta[valid], state[valid]
        orbit = self.orbit(selected, state[:, 2])
        for name, source in self.sources.items():
            residual = source['arrays']['RES'] - self.predict_iad(source, orbit, state)
            variance = source['arrays']['variance'] + selected[:, self.jitter_indices[name], None]**2
            with np.errstate(divide='ignore', invalid='ignore'):
                ll = -.5 * np.sum(residual**2 / variance + np.log(variance) + LOG_2PI, axis=1)
            values[name][valid] = np.where(np.isfinite(ll), ll, -np.inf)
        if self.catalogues:
            signal = self.predict_gost(orbit, state)
            scale = selected[:, self.scalar_indices['CATALOGUES']]**2
            for name, source in self.catalogues.items():
                residual = source['observed'] - signal[:, source['mask']] @ source['GSV'].T
                quad = np.sum((residual @ source['inv_covariance']) * residual, axis=1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ll = -.5 * (quad / scale + 5 * np.log(scale)
                                + source['log_det_covariance'] + 5 * LOG_2PI)
                values[name][valid] = np.where((scale > 0) & np.isfinite(ll), ll, -np.inf)
        return values

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return self.scalar(theta)
        return sum(self.components(theta).values(), np.zeros(len(theta)))
