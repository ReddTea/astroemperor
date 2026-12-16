"""Write a run-specific batch RV function into the generated sampler script."""


def _write_keplerian(stream, parameterisation, name):
    """Specialise a local Keplerian function to the run's epochs and convention."""
    stream.write(f'''
def {name}(parameters):
    """Batched Keplerian RV on this script's fixed observation grid."""
    period, amplitude, phase, eccentricity, longitude = parameters[:, :5].T
''')
    if parameterisation in (2, 6, 7):
        stream.write('    period = np.exp(period)\n')
    if parameterisation == 2:
        stream.write('''    amp_sin, amp_cos = amplitude, phase
    amplitude = amp_sin**2 + amp_cos**2
    phase = np.arctan2(amp_sin, amp_cos) % (2 * np.pi)
''')
    if parameterisation in (1, 2, 4, 7):
        threshold = 1e-6 if parameterisation in (1, 7) else 1e-5
        stream.write(f'''    sine, cosine = eccentricity, longitude
    eccentricity = sine**2 + cosine**2
    circular = eccentricity < {threshold!r}
    longitude = np.arccos(np.clip(
        cosine / np.sqrt(np.where(circular, 1., eccentricity)), -1., 1.))
    longitude = np.where(sine < 0, 2 * np.pi - longitude, longitude)
    longitude = np.where(circular, 0., longitude)
''')
    stream.write('    mean_anomaly = 2 * np.pi / period[:, None]\n')
    if parameterisation in (3, 4):
        stream.write('    mean_anomaly = mean_anomaly * (X_ - phase[:, None])\n')
    else:
        stream.write('    mean_anomaly = mean_anomaly * X_ + phase[:, None]\n')
    stream.write('''    eccentric_anomaly = kepler.solve(mean_anomaly, eccentricity[:, None])
    true_anomaly = 2 * np.arctan(
        np.sqrt((1 + eccentricity) / (1 - eccentricity))[:, None]
        * np.tan(eccentric_anomaly / 2))
    return amplitude[:, None] * (
        np.cos(true_anomaly + longitude[:, None])
        + (eccentricity * np.cos(longitude))[:, None])

''')


def write_rv_model(stream, blocks, activity, joint=False, transform_orbits=False):
    """Bind observations once and select model terms at generation time."""
    stream.write(f'''
from astroemperor.param_repo import ParameterLayout
_rv_batch_layout = ParameterLayout(mod_fixed_)
_rv_batch_variance = YERR_ ** 2
_rv_batch_flags = _rv_flags if '_rv_flags' in globals() else my_data['Flag'].values
_rv_columns = {{}}
for _flag in np.unique(_rv_batch_flags):
    _columns = np.flatnonzero(_rv_batch_flags == _flag)
    if _columns.size:
        # Use a view for grouped observations; allow interleaved instruments too.
        _rv_columns[_flag] = (slice(_columns[0], _columns[-1] + 1)
                              if _columns[-1] - _columns[0] + 1 == _columns.size else _columns)
_rv_batch_activity = np.asarray({activity})
''')
    options = sorted({option for kind, _, option in blocks if kind == 'Keplerian'}) if not joint else []
    keplerian_names = {option: ('_rv_keplerian' if len(options) == 1 else f'_rv_keplerian_{option}')
                       for option in options}
    if options:
        stream.write('import kepler\n')
    for option, name in keplerian_names.items():
        _write_keplerian(stream, option, name)
    for number, (kind, _, option) in enumerate(blocks):
        if kind == 'Acceleration':
            divisor = 365.25 if option == 'year' else 1.
            stream.write(f'_rv_elapsed_{number} = (X_ - X_[0]) / {divisor!r}\n')

    stream.write('''
def RVModel(theta):
    """Vectorised RV prediction and variance using this run's fixed data."""
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2:
        raise ValueError('RVModel expects (npoints, ndim) parameters')
    theta = _rv_batch_layout.expand(theta)
    shape = (len(theta), len(X_))
    variance = np.broadcast_to(_rv_batch_variance, shape).copy()
''')
    if transform_orbits:
        stream.write('    theta = physical_orbit_parameters(theta, _rv_orbit_transforms)\n')
    if joint:
        stream.write('    prediction = joint_rv_barycentric_vectorised(theta)\n')
    else:
        stream.write('    prediction = np.zeros(shape)\n')
    for number, (kind, indices, option) in enumerate(blocks):
        if kind in ('AstrometryOffset', 'AstrometryJitter', 'JointAstrometry'):
            continue
        stream.write(f'    parameters = theta[:, {indices!r}]\n')
        if kind == 'Keplerian':
            expression = ('orbital_rv_vectorised(parameters)' if joint else
                          f'{keplerian_names[option]}(parameters)')
            stream.write(f'    prediction += {expression}\n')
        elif kind in ('Offset', 'Jitter'):
            for instrument in range(indices.stop - indices.start):
                term = f'parameters[:, {instrument}, None]'
                target = 'prediction' if kind == 'Offset' else 'variance'
                if kind == 'Jitter':
                    term += '**2'
                stream.write(f'    {target}[:, _rv_columns.get({instrument + 1}, slice(0, 0))] += {term}\n')
        elif kind == 'Acceleration':
            stream.write('    polynomial = np.zeros(shape)\n')
            for coefficient in range(indices.stop - indices.start):
                stream.write(f'    polynomial = polynomial * _rv_elapsed_{number} + parameters[:, {coefficient}, None]\n')
            stream.write(f'    prediction += polynomial * _rv_elapsed_{number}\n')
        elif kind == 'Sinusoid':
            stream.write('''    period, amplitude, phase = parameters.T[:, :, None]
    prediction += amplitude * np.cos(2 * np.pi / period * X_ + phase)
''')
        elif kind == 'MagneticCycle':
            stream.write('''    period, amp1, amp2, phase1, phase2 = parameters.T[:, :, None]
    prediction += (amp1 * np.cos(np.pi / period * X_ + phase1)
                   + amp2 * np.cos(2 * np.pi / period * X_ + phase2))
''')
        elif kind == 'StellarActivity':
            stream.write('    prediction += parameters @ _rv_batch_activity\n')
        elif kind == 'MOAV':
            stream.write(f'''    residuals = Y_ - prediction
    for i in range(len(X_)):
        for lag in range({option[0]}):
            if i > lag:
                previous = i - 1 - lag
                term = (parameters[:, 2 * lag]
                        * np.exp(-abs(X_[i] - X_[previous]) / parameters[:, 2 * lag + 1])
                        * residuals[:, previous])
                prediction[:, i] += term
                residuals[:, i] -= term
''')
        else:
            raise ValueError(f'Unsupported generated RV block: {kind}')
    stream.write('''    return prediction, variance

# Metadata consumed by GP likelihoods and model inspection.
RVModel.layout = _rv_batch_layout
RVModel.fixed = _rv_batch_layout.fixed
RVModel.free = _rv_batch_layout.free_mask
RVModel.nfree = _rv_batch_layout.nfree
RVModel.fixed_values = _rv_batch_layout.fixed_values
RVModel.times = X_
''')
    stream.write('RVModel.orbital = ' + ('orbital_rv_vectorised' if joint else 'None') + '\n')
    stream.write('RVModel.barycentric = ' + ('joint_rv_barycentric_vectorised' if joint else 'None') + '\n')
    stream.write('my_model_vectorised = RVModel\n')
