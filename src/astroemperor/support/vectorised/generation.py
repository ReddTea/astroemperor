"""Connect generated likelihood scripts to the vectorised implementations."""


def write_prior(simulation, stream):
    """Generate native array priors, preserving a fallback for custom terms."""
    supported = {'Uniform', 'Normal', 'Beta', 'Isotropic', 'Jeffreys',
                 'LogUniform', 'GaussianMixture', 'Fixed'}
    blocks = []
    for block in simulation.model:
        ordinary = [(p.prior, int(p.gC_), p.limits, p.prargs) for p in block[block.C_]]
        derived = []
        for parameter in block.additional_parameters:
            if not parameter.has_prior:
                continue
            if parameter.name[:3] == 'Amp':
                source = (block.slice.start + 1, block.slice.start + 2)
            elif parameter.name[:3] == 'Ecc':
                source = (block.slice.start + 3, block.slice.start + 4)
            elif parameter.name == 'Hill' and parameter.prargs[0] > 1:
                source = (len(block), parameter.prargs[0], block.parameterisation)
            elif parameter.name.startswith('Inc1'):
                # Keep custom inclination constraints on their scalar path.
                stream.write('from astroemperor.support.vectorised import batch_function\n'
                             'my_prior = batch_function(my_prior)\n')
                return
            else:
                continue  # Match the scalar writer's unused additional terms.
            derived.append((parameter.prior, source, parameter.limits, parameter.prargs))
        if any(term[0] not in supported for term in ordinary + derived
               if term[0] != 'Hill'):
            stream.write('from astroemperor.support.vectorised import batch_function\n'
                         'my_prior = batch_function(my_prior)\n')
            return
        blocks.append((ordinary, derived))
    stream.write(f'''
from astroemperor.support.vectorised.priors import vectorised_prior
my_prior = vectorised_prior(my_prior, {blocks!r}, mod_fixed_, gaussian_mixture_objects)
''')


def _write_rv_fallback(simulation, stream):
    if simulation.switch_celerite:
        _write_gp_fallback(simulation, stream)
        return
    if simulation.switch_AM:
        stream.write('from astroemperor.support.vectorised import batch_rv_model\n'
                     'my_model_vectorised = batch_rv_model(my_model, len(Y_))\n'
                     'my_likelihood = gaussian_likelihood(my_likelihood, my_model_vectorised, Y_, '
                     'astrometry=loglike_AM_vectorised, astrometry_vectorised=True)\n')
    else:
        stream.write('my_likelihood = batch_function(my_likelihood)\n')


def _write_gp_fallback(simulation, stream):
    if simulation.switch_AM:
        stream.write('''
from astroemperor.support.vectorised import combined_likelihood
def _rv_gp_likelihood(theta):
    _gp_likelihood_model(theta)
    return gp_.log_likelihood(Y_)
my_likelihood = combined_likelihood(my_likelihood, batch_function(_rv_gp_likelihood), loglike_AM_vectorised)
''')
    else:
        stream.write('my_likelihood = batch_function(my_likelihood)\n')


def write_likelihood(simulation, stream):
    """Retain scalar entry points, selecting broadcasting where it is supported."""
    stream.write('\nfrom astroemperor.support.vectorised import batch_function, gaussian_likelihood\n')
    if simulation._joint_settings and not getattr(simulation.model, 'joint_astrometry', None):
        stream.write('my_likelihood = batch_function(my_likelihood)\n')
        return

    backend = getattr(simulation, 'astrometry_backend', 'numpy')
    if backend not in ('numpy', 'numba'):
        raise ValueError("astrometry_backend must be 'numpy' or 'numba'")
    if simulation.switch_AM:
        if simulation._joint_settings and getattr(simulation.model, 'joint_astrometry', None):
            model_module = 'numba_astrometry' if backend == 'numba' else 'joint_astrometry'
            model_class = 'NumbaJointAstrometryModel' if backend == 'numba' else 'JointAstrometryModel'
            stream.write(f'from astroemperor.support.vectorised.{model_module} import {model_class}\n'
                         f'loglike_AM_vectorised = {model_class}(globals())\n')
            stream.write('''
from astroemperor.support.vectorised.joint_astrometry import basis as _joint_rv_basis

def space_motion_vectorised(states):
    radial, east, north = _joint_rv_basis(states)
    velocity = (states[:, 3, None] * east + states[:, 4, None] * north
                + (states[:, 5] * states[:, 2] / AUYR_KMS)[:, None] * radial) / MAS_PER_RAD
    elapsed = (_joint_rv_native_times - states[:, 6, None]) / YEAR
    return radial[:, None] + elapsed[:, :, None] * velocity[:, None], velocity

def joint_rv_barycentric_vectorised(theta):
    states = loglike_AM_vectorised.states(theta)
    position, velocity = space_motion_vectorised(states)
    radial_velocity = np.sum(position * velocity[:, None], axis=2) / np.linalg.norm(position, axis=2)
    return 1000 * (radial_velocity * MAS_PER_RAD / states[:, 2, None] * AUYR_KMS - states[:, 5, None])
''')
        elif getattr(simulation.model, 'switch_AM', False) and not simulation._joint_settings:
            stream.write('from astroemperor.support.vectorised.astrometry import AstrometryModel\n'
                         'loglike_AM_vectorised = AstrometryModel(globals())\n')
        else:
            stream.write('loglike_AM_vectorised = batch_function(loglike_AM)\n')
    gp_block = None
    if simulation.switch_celerite:
        from .gp import Kernel
        gp_blocks = [block for block in simulation.model if block.type_ == 'Celerite2']
        if len(gp_blocks) != 1 or not Kernel.supports(simulation.my_kernel):
            _write_gp_fallback(simulation, stream)
            return
        gp_block = gp_blocks[0]
    if not simulation.switch_RV:
        stream.write('my_likelihood = loglike_AM_vectorised\n')
        return

    blocks = []
    for block in simulation.model:
        kind = block.type_
        option = None
        if kind == 'Celerite2' and gp_block is not None:
            continue
        elif kind == 'Keplerian':
            option = 0 if block.astrometry_bool else block.parameterisation
        elif kind == 'Acceleration':
            option = block.accel_unit
        elif kind == 'MOAV':
            if not block.is_global:
                # Retain the scalar implementation's instrument-local recursion.
                _write_rv_fallback(simulation, stream)
                return
            option = (block.moav, None)
        elif kind in ('Offset', 'StellarActivity'):
            expected = 'offset00.model' if kind == 'Offset' else 'sai00.model'
            if block.model_script != expected:
                _write_rv_fallback(simulation, stream)
                return
        elif kind not in ('Jitter', 'Sinusoid', 'MagneticCycle',
                          'AstrometryOffset', 'AstrometryJitter', 'JointAstrometry'):
            _write_rv_fallback(simulation, stream)
            return
        blocks.append((kind, block.slice, option))

    cornums = simulation.model.cornums
    nactivity = int(sum(cornums)) if cornums is not None else 0
    activity = '[' + ', '.join(f'SAI{i+1}_' for i in range(nactivity)) + ']'
    astrometry = 'loglike_AM_vectorised' if simulation.switch_AM else 'None'
    joint = bool(simulation._joint_settings and getattr(simulation.model, 'joint_astrometry', None))
    from .rv_generation import write_rv_model
    write_rv_model(stream, blocks, activity, joint=joint)
    if gp_block is not None:
        chunk_size = simulation.engine_config.get('gp_chunk_size', 1024)
        solver = simulation.engine_config.get('gp_solver', 'celerite')
        stream.write(f'''
from astroemperor.support.vectorised.gp import GPLikelihood, Kernel
my_likelihood = GPLikelihood(my_likelihood, my_model_vectorised, Y_,
                             Kernel({simulation.my_kernel!r}, {gp_block.slice!r}),
                             astrometry={astrometry}, chunk_size={chunk_size!r}, solver={solver!r})
''')
    else:
        stream.write(f'''
my_likelihood = gaussian_likelihood(my_likelihood, my_model_vectorised, Y_,
                                   astrometry={astrometry}, astrometry_vectorised=True)
''')
