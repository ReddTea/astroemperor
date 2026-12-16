# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT
# **FIN  : Finish this

import itertools
import numpy as np

from . import param_repo as pr
from .emp_model import Parameter, Parameter_Block
from .kernel_specs import (kernel_parameter_names, supported_kernel,
                           default_kernel_bounds)
from .param_repo import SUBSCRIPT_NUMBERS

subscript_nums = SUBSCRIPT_NUMBERS
supscript_nums = ['', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹']


def _subscript_number(number):
    return str(number).translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')) if number else ''


def Parameter_add_number(p, number):
    p.name += f' {number}'
    p.mininame += _subscript_number(number)
    p.texname += rf'_{{{number}}}' if number >= 10 else rf'_{number}'


def _make_parameter(name, number=None):
    """Build an independent parameter and optionally apply its block number."""
    parameter = Parameter(pr.make_parameter(getattr(pr, name)))
    if number:
        Parameter_add_number(parameter, number)
    return parameter


def _make_parameters(names, number=None):
    return [_make_parameter(name, number) for name in names]


def _block_attributes(attributes):
    """Supply metadata shared by the template-backed block factories."""
    return {'is_iterative': False, 'display_on_data_': False,
            'parameterisation': None, 'moav': 0, 'slice': None,
            'additional_priors_bool': None, 'dynamics_bool': None,
            **attributes}


def planet_parameterisation(setting, number):
    """Resolve a common code or the code for this one-based planet number."""
    if isinstance(setting, (list, tuple, np.ndarray)):
        if np.ndim(setting) != 1 or not 1 <= number <= len(setting):
            raise ValueError(f'Expected one keplerian_parameterisation entry per planet; missing planet {number}')
        setting = setting[number - 1]
    if isinstance(setting, (bool, np.bool_)) or not isinstance(setting, (int, np.integer)) or not 0 <= setting <= 7:
        raise ValueError(f'Invalid Keplerian parameterisation for planet {number}: expected an integer from 0 to 7')
    return int(setting)


def KeplerianBlock(parameterisation, number, use_c):
    parameterisation = planet_parameterisation(parameterisation, number)
    params_param = [['dPeriod', 'dAmplitude', 'dPhase', 'dEccentricity', 'dLongitude'],
                    ['dPeriod', 'dAmplitude', 'dPhase', 'dEcc_sin', 'dEcc_cos'],
                    ['dlPeriod', 'dAmp_sin', 'dAmp_cos', 'dEcc_sin', 'dEcc_cos'],
                    ['dPeriod', 'dAmplitude', 'dT_0', 'dEccentricity', 'dLongitude'],
                    ['dPeriod', 'dAmplitude', 'dT_0', 'dEcc_sin', 'dEcc_cos'],
                    ['dPeriod', 'dAmplitude', 'dM0', 'dEccentricity', 'dLongitude'],
                    ['dlPeriod', 'dAmplitude', 'dPhase', 'dEccentricity', 'dLongitude'],
                    ['dlPeriod', 'dAmplitude', 'dPhase', 'dEcc_sin', 'dEcc_cos'],
                    ]
    param_list = params_param[parameterisation]
    Kep_Block = {'model_script':f'kep0{parameterisation}.model',
                 'math_display_':f'K⋅(cos(ν(t,P,𝜙,e)+𝜔 )+e⋅cos(𝜔 ))|{subscript_nums[number]}',
                 }

    if parameterisation == 5:
        Kep_Block = {'model_script':'kep00.model',
                    'math_display_':f'K⋅(cos(ν(t,P,𝜙,e)+𝜔 )+e⋅cos(𝜔 ))|{subscript_nums[number]}',
                    }

    my_params = _make_parameters(param_list, number)

    Empty_Block = {'name_':f'KeplerianBlock {number}',
                   'type_':'Keplerian',
                   'class_':'Model',
                   'is_iterative':True,
                   'display_on_data_':True,
                   'dynamics_bool':False,
                   'astrometry_bool':False,
                   'parameterisation':parameterisation,
                   'number_':number,
                   'write_args':['slice'],
                   'dependencies':['import kepler',
                                   'from astroemperor.support.scalar import keplerian_rv']
                    }
    block_attributes = {**Empty_Block, **Kep_Block}

    if use_c:
        kernel = 1 if parameterisation in (3, 4) else 0
        template = 0 if parameterisation == 5 else parameterisation
        block_attributes['model_script'] = f'clib/ckep0{template}.model'
        block_attributes['dependencies'] = [f'from fast_kepler import calc_rv{kernel}']

    return Parameter_Block(my_params, block_attributes)


def SinusoidBlock(number):
    param_list = ['dPeriod', 'dAmplitude', 'dPhase']
    my_params = _make_parameters(param_list, number)

    block_attributes = _block_attributes({'name_':'SinusoidBlock',
                        'type_':'Sinusoid',
                        'class_':'Model',
                        'display_on_data_':True,
                        'number_':number,
                        'math_display_':'K⋅(cos(𝜔 t + 𝜙)',
                        'model_script':'sinusoid00.model',
                        'write_args':['slice'],
                        })
    return Parameter_Block(my_params, block_attributes)


def OffsetBlock(number, marginalize=False):
    my_params = []
    if marginalize:
        model_to_use = 'offset01.model'
    else:
        my_params = [_make_parameter('dOffset', i + 1) for i in range(number)]
        model_to_use = 'offset00.model'
    

    block_attributes = _block_attributes({'name_':'OffsetBlock',
                        'type_':'Offset',
                        'class_':'Data',
                        'number_':number,
                        'math_display_':'γ₀|ᵢ',
                        'model_script':model_to_use,
                        'write_args':['number_', 'slice'],
                        })


    return Parameter_Block(my_params, block_attributes)


def AccelerationBlock(accel, accel_unit='year'):
    my_params = []
    for i in range(accel):
        accel_param = _make_parameter('dAcceleration')
        if accel > 0:
            accel_param.unit = r'($\frac{m}{s day^%s}$)' % str(i + 1)  # holder

            if accel_unit =='day':
                accel_param.unit = r'($\frac{m}{s day^%s}$)' % str(i + 1)
            elif accel_unit =='year':
                accel_param.unit = r'($\frac{m}{s year^%s}$)' % str(i + 1)
            Parameter_add_number(accel_param, i+1)

        my_params.append(accel_param)

    math_display = f'γ{subscript_nums[1]}'
    for j in range(accel-1):
        math_display += f' + γ{subscript_nums[2 + j]}'

    block_attributes = _block_attributes({'name_':f'AccelerationBlock 𝓞{accel}',
                        'type_':'Acceleration',
                        'class_':'Data',
                        'number_':accel,

                        'bnumber_':0,
                        'accel_unit':accel_unit,
                        'model_script':f'acc.model',
                        'write_args':['slice', 'accel_unit'],
                        'math_display_':math_display,
                        })

    return Parameter_Block(my_params[::-1], block_attributes)


def JitterBlock(number):
    my_params = [_make_parameter('dJitter', i + 1) for i in range(number)]
    
    block_attributes = _block_attributes({'name_':'JitterBlock',
                        'type_':'Jitter',
                        'class_':'Data',
                        'number_':number,
                        
                        'bnumber_':0,
                        'model_script':'jitter00.model',
                        'write_args':['number_', 'slice'],
                        'math_display_':'𝝈ᵢ',
                        })

    return Parameter_Block(my_params, block_attributes)


def MOAVBlock(number, moav_args=None):
    moav_args = moav_args or {}
    # number +1?
    my_params = []
    order = moav_args['order']
    is_global = moav_args['global']
    param_range = 1 if is_global else number

    for i, j in itertools.product(range(param_range), range(order)):
        MA_coef_dict = pr.make_parameter(getattr(pr, 'dMACoefficient'))
        MA_coef_dict['name'] += f' {i+1} Order {j+1}'
        MA_coef_dict['mininame'] += f'{subscript_nums[i+1]} 𝓞{supscript_nums[j+1]}'
        MA_coef_dict['texname'] += f'_{i+1}({j+1})'

        MA_time_dict = pr.make_parameter(getattr(pr, 'dMATimescale'))
        MA_time_dict['name'] += f' {i+1} Order {j+1}'

        my_params.extend((Parameter(MA_coef_dict), Parameter(MA_time_dict)))
    block_attributes = _block_attributes({
        'name_': 'MOAVBlock',
        'type_': 'MOAV',
        'class_': 'Data',
        'number_': number,
        'bnumber_': 0,
        'moav': order,
        'is_global': is_global,
        'write_args': ['number_', 'slice', 'moav'],
        'math_display_': '𝛴ᵢ𝛴ₘ 𝛷ₘ⋅exp((t₍ᵢ₋ₘ₎-tᵢ)/𝜏ₘ)⋅𝜀(t₍ᵢ₋ₘ₎)',
        'model_script': 'moav01.model' if is_global else 'moav00.model',
    })
    return Parameter_Block(my_params, block_attributes)  


def SAIBlock(number, sa=False):
    my_params = []
    for i in range(number):
        for si in range(sa[i]):
            d0 = pr.make_parameter(getattr(pr, 'dStaract'))
            d0['name'] += f' {i+1} {si+1}'
            d0['mininame'] += f'{subscript_nums[i+1]}{subscript_nums[si+1]}'
            d0['texname'] += f'_{i+1}^{si+1}'
            my_params.append(Parameter(d0))


    block_attributes = _block_attributes({'name_':'StellarActivityBlock',
                        'type_':'StellarActivity',
                        'class_':'Data',
                        'number_':number,
                        
                        'bnumber_':0,
                        'model_script':'sai00.model',
                        'write_args':['number_', 'slice'],
                        'math_display_':'𝜁ₘ⋅𝓐ᵢ',
                        })


    return Parameter_Block(my_params, block_attributes)


def MagneticCycleBlock(number):
    param_list = ['dPeriod', 'dAmplitude', 'dAmplitude', 'dPhase', 'dPhase']
    my_params = _make_parameters(param_list)

    my_params[0].name += f' S1'
    my_params[0].mininame += f' S₁'
    my_params[0].texname += rf' S_1'

    my_params[1].name += f' S1'
    my_params[1].mininame += f' S₁'
    my_params[1].texname += rf' S_1'
    my_params[2].name += f' S2'
    my_params[2].mininame += f' S₂'
    my_params[2].texname += rf' S_2'

    my_params[3].name += f' S1'
    my_params[3].mininame += f' S₁'
    my_params[3].texname += rf' S_1'
    my_params[4].name += f' S2'
    my_params[4].mininame += f' S₂'
    my_params[4].texname += rf' S_2'


    block_attributes = _block_attributes({'name_':'MagneticCycleBlock',
                        'type_':'MagneticCycle',
                        'class_':'Model',
                        'display_on_data_':True,
                        'number_':number,
                        'math_display_':'K₁⋅(cos(𝜔 ₁t + 𝜙₁) + K₂⋅(cos(2⋅𝜔 ₁t + 𝜙₂)',
                        'model_script':'magneticcycle00.model',
                        'write_args':['slice'],
                        })
    return Parameter_Block(my_params, block_attributes)


def SAIPROBlock(number, cornum_pro):
    my_params = []
    param_list = ['dPeriod', 'dAmplitude', 'dPhase', 'dOffset']
    my_params = _make_parameters(param_list)
    for p in my_params:
        p.name = f'SAI {p.name}'
        p.mininame = f'SAI {p.mininame}'        
        p.name += f' {number}'
        p.mininame += f' {number}'
        
    block_attributes = _block_attributes({'name_':'StellarActivityPROBlock',
                        'type_':'StellarActivityPRO',
                        'class_':'Data',
                        'number_':number,
                        
                        'bnumber_':0,
                        'model_script':'saipro00.model',
                        'write_args':['slice'],
                        'math_display_':'',
                        })


    return Parameter_Block(my_params, block_attributes)


def CeleriteBlock(nins, my_kernel):
    my_params = []
    nterms = len(my_kernel['terms'])
    

    for current_term, current_params in zip(my_kernel['terms'],
                                            my_kernel['params']):
        
        if supported_kernel(current_term):
            term_params = [f'd{current_term}_{name}'
                           for name in kernel_parameter_names(current_term, current_params)]
        else:
            print(f'ERROR: Current kernel {current_term} not identified. -RT')
            term_params = []

        my_params.extend(_make_parameters(term_params))

    if nterms > 1:
        nterms_counter = 1
        params_counter = 0
        for t in range(nterms):
            for _ in my_kernel['params'][t]:
                Parameter_add_number(my_params[params_counter], nterms_counter)
                params_counter += 1
            nterms_counter += 1

    block_attributes = _block_attributes({'name_':'CeleriteBlock',
                        'type_':'Celerite2',
                        'class_':'Model',
                        'number_':nins,
                        
                        'bnumber_':0,
                        'model_script':'real_term00.model',
                        'math_display_':'',
                        'dependencies':['import celerite2',
                                        'import celerite2.terms as cterms']
                        })

    return Parameter_Block(my_params, block_attributes)




def AstrometryKeplerianBlock(parameterisation, number, use_c):
    init_Block = KeplerianBlock(parameterisation,
                                number,
                                use_c)
                                   
    Empty_Block = {'name_':f'AstrometryKeplerianBlock {number}',
                    'model_script':'akep00.model',
                    'math_display_':f'K⋅sin(I)⋅(cos(ν(t,P,𝜙,e)+𝜔 )+e⋅cos(𝜔 ))|{subscript_nums[number]}',
                    'astrometry_bool':True,
                    }
    for change in Empty_Block:
        setattr(init_Block, change, Empty_Block[change])

    param_list = ['dInclination', 'dOmega']
    my_params = _make_parameters(param_list, number)
    
    init_Block.list_ = np.append(init_Block.list_, my_params)

    return init_Block


def AstrometryOffsetBlock(number):
    param_list = ['dOffset_ra', 'dOffset_de', 'dOffset_plx',
                  'dOffset_pm_ra', 'dOffset_pm_de']

    my_params = _make_parameters(param_list)
    
    block_attributes = _block_attributes({'name_':'AstrometryOffsetBlock',
                        'type_':'AstrometryOffset',
                        'class_':'Data',
                        'number_':number,
                        
                        'bnumber_':0,
                        'model_script':'am_offset00.model',
                        'write_args':['slice'],
                        'math_display_':'γ₀|ᵢ',  # put proper utf8
                        })

    return Parameter_Block(my_params, block_attributes)


def AstrometryJitterBlock(number=None, sources=None):
    """Create error parameters only for the selected AM likelihood streams."""
    supported = ('HIPP2', 'CATALOGUES', 'GDR4')
    if sources is None:
        # Preserve the historical two-parameter factory call.
        number = 2 if number is None else number
        if not isinstance(number, (int, np.integer)) or not 0 < number <= 3:
            raise ValueError('AstrometryJitterBlock number must be between one and three')
        sources = supported[:number]
    else:
        sources = tuple(sources)
        if not sources or len(set(sources)) != len(sources) or set(sources) - set(supported):
            raise ValueError('Unknown or duplicate astrometry jitter sources')
        sources = tuple(source for source in supported if source in sources)
    definitions = dict(HIPP2='dJitterH', CATALOGUES='dJitterGs', GDR4='dJitterG')
    param_list = [definitions[source] for source in sources]

    my_params = _make_parameters(param_list)
    for source, parameter in zip(sources, my_params):
        parameter.noise_kind = 'error_scale' if source == 'CATALOGUES' else 'jitter'
        parameter.noise_mission = 'hipparcos' if source == 'HIPP2' else 'gaia'
    
    block_attributes = _block_attributes({'name_':'AstrometryJitterBlock',
                        'type_':'AstrometryJitter',
                        'class_':'Data',
                        'number_':len(sources),
                        'jitter_sources':sources,
                        'jitter_index':{source: index for index, source in enumerate(sources)},
                        
                        'bnumber_':0,
                        'model_script':'am_jitter00.model',
                        'write_args':['slice'],
                        'dependencies':['from numpy.linalg import inv, slogdet'],
                        'math_display_':'',
                        })

    return Parameter_Block(my_params, block_attributes)


def physical_astrometry_offset_limits(limits, reference, *, extend_default=False):
    """Intersect offset support with the physical reference-minus-offset state.

    Limits are in mas; the reference declination is in degrees.  Keep existing
    narrower bounds and move physical boundaries inward for floating-point
    proposals.  Explicit user conditions may subsequently replace these defaults.
    """
    result = [list(bound) for bound in limits]
    if reference is None:
        return result
    parallax = float(reference['parallax'])
    dec = float(reference['dec'])
    if not np.isfinite([parallax, dec]).all():
        raise ValueError('Astrometry reference declination and parallax must be finite')
    # A noisy catalogue parallax can be negative. Extend only default support,
    # never an explicitly supplied prior, if it has no physical overlap.
    if extend_default and parallax <= result[2][0]:
        width = result[2][1] - result[2][0]
        result[2][0] = min(parallax - width,
                           np.nextafter(np.nextafter(parallax, -np.inf), -np.inf))
        if not np.isfinite(result[2][0]):
            raise ValueError('Cannot construct finite default limits for reference parallax')
    result[2][1] = min(result[2][1], np.nextafter(parallax, -np.inf))
    # Offset DE is subtracted from the reference; moving the declination
    # boundary inward before converting also handles rounding near the poles.
    lower = (dec - np.nextafter(90., -np.inf)) * 3_600_000.
    upper = (dec - np.nextafter(-90., np.inf)) * 3_600_000.
    result[1][0] = max(result[1][0], np.nextafter(lower, np.inf))
    result[1][1] = min(result[1][1], np.nextafter(upper, -np.inf))
    for index, name in ((1, 'Offset DE'), (2, 'Offset PLX')):
        if result[index][0] >= result[index][1]:
            raise ValueError(f'{name} default limits have no physical overlap with the reference; '
                             'provide a suitable prior range')
    return result


def JointAstrometryParameters(reference, datasets, noise):
    """Create the shared astrometric state and per-mission noise parameters."""
    if not isinstance(noise, dict) or set(noise) - {'gaia', 'hipparcos'}:
        raise ValueError('astrometric_noise must map Gaia and/or Hipparcos options')
    offset = AstrometryOffsetBlock(5)
    parallax = float(reference['parallax'])
    bounds = [(-1000., 1000.), (-1000., 1000.),
              (parallax - max(1000., 10 * parallax), np.nextafter(parallax, -np.inf)),
              (-100., 100.), (-100., 100.)]
    bounds = physical_astrometry_offset_limits(bounds, reference)
    for parameter, limits in zip(offset, bounds):
        parameter.limits = list(limits)
    offset[3].unit = offset[4].unit = 'mas/yr'

    velocity = float(reference['radial_velocity'])
    velocity_parameter = {'name': 'Systemic Radial Velocity', 'mininame': 'γ',
                          'texname': r'v_{\rm sys}', 'unit': 'km/s'}
    if reference.get('radial_velocity_error') is None:
        velocity_parameter['fixed'] = velocity
    else:
        error = float(reference['radial_velocity_error'])
        if not np.isfinite(error) or error <= 0:
            raise ValueError('radial_velocity_error must be positive and finite in km/s')
        velocity_parameter.update(prior='Normal', prargs=[velocity, error],
                                  limits=[velocity - 8 * error, velocity + 8 * error])

    parameters = [_joint_parameter(**velocity_parameter)]
    for dataset in datasets:
        gaia = dataset == 'Gaia DR4'
        mission = 'Gaia DR4' if gaia else 'Hipparcos'
        settings = noise.get('gaia' if gaia else 'hipparcos', {})
        if not isinstance(settings, dict) or set(settings) - {
                'fit_jitter', 'jitter', 'jitter_prior', 'fit_error_scale',
                'error_scale', 'error_scale_prior'}:
            raise ValueError(f'Invalid astrometric noise options for {mission}')
        for key, parameter_definition, default_fit, default_value, default_prior in (
                ('jitter', pr.dJitterG if gaia else pr.dJitterH, True, 0.0,
                 {'prior': 'Uniform', 'limits': [0.0, 5.0 if gaia else 20.0]}),
                ('error_scale', pr.dJitterGs if gaia else pr.dJitterHs, False, 1.0,
                 {'prior': 'LogUniform', 'limits': [0.2, 5.0]})):
            fit = settings.get('fit_' + key, default_fit)
            if not isinstance(fit, (bool, np.bool_)):
                raise ValueError(f'fit_{key} for {mission} must be a boolean')
            definition = settings.get(key + '_prior', default_prior)
            if not isinstance(definition, dict) or set(definition) - {'prior', 'limits', 'prargs'}:
                raise ValueError(f'{key}_prior for {mission} must define an EMPEROR prior')
            definition = {**default_prior, **definition}
            parameter = _joint_parameter(
                **parameter_definition, noise_kind=key,
                noise_mission='gaia' if gaia else 'hipparcos',
                fixed=None if fit else float(settings.get(key, default_value)), **definition)
            validate_joint_noise_parameter(parameter)
            parameters.append(parameter)
    attributes = dict(name_='Joint Astrometry', type_='JointAstrometry', class_='Data',
                      parameterisation=None, display_on_data_=False, is_iterative=False,
                      math_display_='Shared space motion and mission measurement covariance')
    return offset, Parameter_Block(parameters, attributes)


def _joint_parameter(**definition):
    return Parameter(pr.make_parameter({'is_circular': False, 'is_hou': False, **definition}))


def validate_joint_noise_parameter(parameter):
    name = parameter.name
    kind = getattr(parameter, 'noise_kind', None)
    if kind not in ('jitter', 'error_scale'):
        return
    strictly_positive = kind == 'error_scale'
    if parameter.fixed is not None:
        value = float(parameter.fixed)
        if not np.isfinite(value) or value < 0 or (strictly_positive and value == 0):
            raise ValueError(f'Invalid fixed value for {name}')
        parameter.fixed = value
        return
    if parameter.prior not in ('Uniform', 'Normal', 'LogUniform'):
        raise ValueError(f'Use Uniform, Normal or LogUniform for {name}')
    limits = np.asarray(parameter.limits, dtype=float)
    if (limits.shape != (2,) or not np.isfinite(limits).all() or not 0 <= limits[0] < limits[1]
            or (strictly_positive or parameter.prior == 'LogUniform') and limits[0] == 0):
        raise ValueError(f'Invalid {name} limits. Scale and LogUniform limits must be positive')
    parameter.limits = limits.tolist()
    if parameter.prior == 'Normal':
        args = np.asarray(parameter.prargs, dtype=float)
        if args.shape not in ((2,), (3,)) or not np.isfinite(args[:2]).all() or args[1] <= 0:
            raise ValueError(f'{name} Normal prior requires a finite mean and positive sigma')
        parameter.prargs = args[:2].tolist()


class SmartSetter(object):
    def __init__(self, data, data_AM=None):
        self.data = data
        self.data_AM = data_AM
        self.uni = 'Uniform'
        self.norm = 'Normal'
        self.unit_limiter = [0, 1]
        self.angular_limiter = [0, 2*np.pi]

        # TODO set acceleration
        # TODO set astrometry
        # TODO set GP

    def set_Keplerian(self, b, *args, **kwargs):
        period_min, amplitude_min = 1.5, 1e-6
        if self.data is not None and len(self.data):
            per_limiter, amp_limiter = self._rv_orbit_limits()
        else:
            limits = kwargs.get('orbital_limits') or {}
            period_limits = limits.get('period')
            amplitude_limits = limits.get('amplitude')
            if amplitude_limits is None:
                parameter_name = 'Amplitude ' + str(b.number_)
                for name, attribute, value in kwargs.get('conditions', ()):
                    if name == parameter_name and attribute == 'limits':
                        amplitude_limits = value
            if amplitude_limits is None:
                raise ValueError('AM-only orbital fits require amplitude limits in m/s; '
                                 'set astrometry_orbit_limits["amplitude"] or an Amplitude limits condition')
            if period_limits is None:
                am = self.data_AM or {}
                times = [source['data']['BJD'].values for source in am.get('iad_sources', {}).values()]
                if am.get('catalog_sources'):
                    times.append(am['df_gost']['BJD'].values)
                if not times:
                    raise ValueError('No astrometric epochs available to set orbital period limits')
                epochs = np.concatenate(times)
                period_limits = (period_min, max(float(np.ptp(epochs)), 2 * period_min))
            try:
                period_min, per_limiter = map(float, period_limits)
                amplitude_min, amp_limiter = map(float, amplitude_limits)
            except (TypeError, ValueError) as exc:
                raise ValueError('AM-only period/amplitude limits must each contain two numeric bounds') from exc
            if not (np.isfinite([period_min, per_limiter, amplitude_min, amp_limiter]).all()
                    and 0 < period_min < per_limiter and 0 <= amplitude_min < amp_limiter):
                raise ValueError('AM-only period/amplitude limits must be finite, increasing bounds '
                                 'with positive periods and nonnegative amplitudes')

        ecc_limits, ecc_prargs = kwargs['prargs']

        if b.parameterisation in (0, 5):
            lims = [[period_min, per_limiter],
                    [amplitude_min, amp_limiter],
                    self.angular_limiter,
                    ecc_limits,
                    self.angular_limiter]
            
            priors = [self.uni, self.uni, self.uni, self.norm, self.uni]
            prargs = [None, None, None, ecc_prargs, None]

        if b.parameterisation == 1:
            lims = [[period_min, per_limiter],
                    [amplitude_min, amp_limiter],
                    self.angular_limiter,
                    [-1, 1],
                    [-1, 1]]
            
            priors = [self.uni, self.uni, self.uni, self.uni, self.uni]
            prargs = [None, None, None, None, None]
            self.ecc_w_add_additional(b)

        if b.parameterisation == 2:
            kamp = np.sqrt(amp_limiter/2)
            lims = [[np.log(period_min), np.log(per_limiter)],
                    [-kamp, kamp],
                    [-kamp, kamp],
                    [-1, 1],
                    [-1, 1]]
            
            priors = [self.uni, self.uni, self.uni, self.uni, self.uni]
            prargs = [None, None, None, None, None]
            # Match the order of the physical posterior chains in _set_additional_parameters.
            self.per_add_additional(b, per_limiter=per_limiter)
            self._add_derived_parameter(b, 'dAmplitude', has_prior=False,
                                        has_posterior=True, limits=[0, amp_limiter])
            self._add_derived_parameter(b, 'dPhase', has_prior=False,
                                        has_posterior=True, limits=self.angular_limiter)
            self.ecc_w_add_additional(b)

        if b.parameterisation == 3:
            lims = [[period_min, per_limiter],
                    [amplitude_min, amp_limiter],
                    [-1000, 1000],
                    ecc_limits,
                    self.angular_limiter]
            
            priors = [self.uni, self.uni, self.uni, self.norm, self.uni]
            prargs = [None, None, None, ecc_prargs, None]

        if b.parameterisation == 4:
            lims = [[period_min, per_limiter],
                    [amplitude_min, amp_limiter],
                    [-1000, 1000],
                    [-1, 1],
                    [-1, 1]]
            
            priors = [self.uni, self.uni, self.uni, self.uni, self.uni]
            prargs = [None, None, None, None, None]
            self.ecc_w_add_additional(b)

        if b.parameterisation == 6:
            lims = [[np.log(period_min), np.log(per_limiter)],
                    [amplitude_min, amp_limiter],
                    self.angular_limiter,
                    ecc_limits,
                    self.angular_limiter]
            
            priors = ['Jeffreys', self.uni, self.uni, self.norm, self.uni]
            prargs = [None, None, None, ecc_prargs, None]
            self.per_add_additional(b, per_limiter=per_limiter)

        if b.parameterisation == 7:
            lims = [[np.log(period_min), np.log(per_limiter)],
                    [amplitude_min, amp_limiter],
                    self.angular_limiter,
                    [-1, 1],
                    [-1, 1]]
            
            priors = ['Jeffreys', self.uni, self.uni, self.uni, self.uni]
            prargs = [None, None, None, None, None]

            self.per_add_additional(b, per_limiter=per_limiter)
            self.ecc_w_add_additional(b, prargs=ecc_prargs)


        if b.astrometry_bool:
            lims.extend([[0, np.pi], self.angular_limiter])
            priors.extend(['Isotropic', self.uni])
            prargs.extend([None, None])

        if kwargs['starmass']:
            # TODO
            self.sma_minmass_add_additional(b)
        
            if kwargs['dynamics']:
                if not kwargs['dynamics_already_included'] and d['kplan'] > 1:
                    d0 = {'name': 'Hill',
                        'display_name': 'Dynamical Criteria',
                        'prior': 'Hill',
                        'limits':[None, None],
                        'prargs':[d['kplan'], d['starmass']],
                        'has_prior':True,
                        'has_posterior':False,
                        'unit':None,
                        'fixed':None,
                        }
                    kwargs['dynamics_already_included'] = True
                    b.add_additional_parameters(d0)

        return lims, priors, prargs


    def _add_derived_parameter(self, block, name, *, has_prior, has_posterior,
                               limits, **attributes):
        parameter = _make_parameter(name, block.number_)
        parameter.has_prior = has_prior
        parameter.has_posterior = has_posterior
        parameter.limits = list(limits)
        for key, value in attributes.items():
            setattr(parameter, key, value)
        parameter.display_name = parameter.mininame
        block.add_additional_parameters(parameter)
        return parameter

    def true_incs_add_additional(self, b):
        for name in ('dInc1', 'dInc2'):
            self._add_derived_parameter(b, name, has_prior=True,
                                        has_posterior=False, limits=[0, np.pi])

    def sma_minmass_add_additional(self, b):
        for name in ('dSMA', 'dMinM'):
            self._add_derived_parameter(b, name, has_prior=False,
                                        has_posterior=True, limits=[1e-5, 1000])

    def ecc_w_add_additional(self, b, prargs=None):
        prior_arguments = {} if prargs is None else {'prior': self.norm, 'prargs': prargs}
        self._add_derived_parameter(b, 'dEccentricity', has_prior=True,
                                    has_posterior=True, limits=[0, 1], **prior_arguments)
        self._add_derived_parameter(b, 'dLongitude', has_prior=False,
                                    has_posterior=True, limits=self.angular_limiter)

    def per_add_additional(self, b, per_limiter=None):
        # Preserve the existing unnumbered-block behavior.
        if b.number_:
            self._add_derived_parameter(b, 'dPeriod', has_prior=False,
                                        has_posterior=True, limits=[0, per_limiter])

    def _rv_orbit_limits(self):
        """Return the observed time baseline and common amplitude upper bound."""
        baseline = self.data['BJD'].max() - self.data['BJD'].min()
        amplitude = self.data['RV'].std(ddof=0) * np.sqrt(4)
        return baseline, amplitude

    def _instrument_rv_maximum(self, instrument):
        mask = self.data['Flag'] == instrument
        return self.data[mask]['RV'].abs().max()

    def set_Offset(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        for nin in range(b.number_):
            jit_limiter = self._instrument_rv_maximum(nin + 1)
            lims.append([-jit_limiter, jit_limiter])
            priors.append(self.uni)
            prargs.append(None)

        return lims, priors, prargs


    def set_Jitter(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        
        jit_limits, jit_prargs = args
        for nin in range(b.number_):
            jit_limiter = self._instrument_rv_maximum(nin + 1)
            
            lims.append([1e-5, jit_limiter])
            priors.append(self.norm)
            prargs.append(jit_prargs)

        return lims, priors, prargs


    def set_MOAV(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        
        for _ in range(b.number_):
            for _ in range(b.moav):
                lims.append([0.0, 0.3])
                lims.append([5, 25])
               
                priors.append(self.uni)
                priors.append(self.uni)

                prargs.append(None)
                prargs.append(None)

        return lims, priors, prargs


    def set_StellarActivity(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        for cornum in b.cornums:
            for _ in range(cornum):
                lims.append([-1., 1.])
                priors.append(self.uni)
                prargs.append(None)
        return lims, priors, prargs


    def set_StellarActivityPRO(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        for _ in range(b.cornum_pro):
            lims.append([-1., 1.])
            priors.append(self.uni)
            prargs.append(None)
        return lims, priors, prargs    


    def set_Celerite2(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        d = kwargs
        pc = 0
        for i in range(len(d['terms'])):
            current_term = d['terms'][i]
            current_params = d['params'][i]
            for param in current_params:
                if current_params[param] == None:
                    if supported_kernel(current_term):
                        lims.append(default_kernel_bounds(param))
                        priors.append('Uniform')
                    else:
                        print(f'Unidentified kernel term {current_term} !')

                else:
                    lims.append([np.nan, np.nan])
                    priors.append('Fixed')
                    b[pc].fixed = current_params[param]

                prargs.append(None)
                pc += 1
        return lims, priors, prargs


    def set_Acceleration(self, b, *args, **kwargs):
        lims, priors, prargs = [], [], []
        if b.accel_unit == 'day':
            acc_lims = [-1, 1]
        elif b.accel_unit == 'year':
            acc_lims = [-365.25, 365.25]
        for _ in range(b.number_):
            lims.append(acc_lims)
            priors.append(self.uni)
            prargs.append(None)


        return lims, priors, prargs


    def set_Sinusoid(self, b, *args, **kwargs):
        per_limiter, amp_limiter = self._rv_orbit_limits()
        lims = [[1.5, per_limiter],
                [1e-6, amp_limiter],
                self.angular_limiter,
                ]
            
        priors = [self.uni, self.uni, self.uni]
        prargs = [None, None, None]
        return lims, priors, prargs


    def set_MagneticCycle(self, b, *args, **kwargs):
        per_limiter, amp_limiter = self._rv_orbit_limits()
        lims = [[1.5, per_limiter],
                [1e-6, amp_limiter],
                [1e-6, amp_limiter],
                self.angular_limiter,
                self.angular_limiter,
                ]
            
        priors = [self.uni, self.uni, self.uni, self.uni, self.uni]
        prargs = [None, None, None, None, None]
        return lims, priors, prargs


    def set_AstrometryJitter(self, b, *args, **kwargs):
        bounds = {'HIPP2': [0, 20], 'CATALOGUES': [1e-6, 10], 'GDR4': [0, 20]}
        lims = [list(bounds[source]) for source in b.jitter_sources]
        priors = ['Uniform'] * len(lims)
        prargs = [[] for _ in lims]

        return lims, priors, prargs


    def set_AstrometryOffset(self, b, *args, **kwargs):
        am = self.data_AM or {}
        reference = am.get('fit_reference')
        lims = physical_astrometry_offset_limits(
            [[-10., 10.] for _ in range(5)], reference, extend_default=True)
        if reference is not None:
            lims[2][1] = np.nextafter(float(reference['parallax']), -np.inf)
        priors = ['Uniform', 'Uniform', 'Uniform', 'Uniform', 'Uniform']
        prargs = [[], [], [], [], []]

        return lims, priors, prargs


    def __call__(self, block, *args, **kwargs):
        #try:
        lims, priors, prargs = getattr(self, f'set_{block.type_}')(block, *args, **kwargs)
        #except Exception:
        #    print(f'Unidentified block type {block.type_}')

        block.set_attr('limits', lims, silent=True)
        block.set_attr('prior', priors, silent=True)
        block.set_attr('prargs', prargs, silent=True)

#
