# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT
# **FIN  : Finish this

import numpy as np
import pandas as pd
import os
import sys
import gc
import itertools
import io
import textwrap
import json
from hashlib import sha256
from subprocess import run as run_subprocess
from pathlib import Path
from .qol_utils import DataWrapper, reddlog, Debugger, create_directory_structure, get_support, get_run_temp_directory, load_generated_module, GM_Estimator, adjust_table_tex, sec_to_clock
from .math_utils import (find_confidence_intervals, cps, delinearize, adelinearize,
                         ensemble_autocorr_time, median_and_intervals)
from .param_repo import format_mixture_posterior
from .postprocess import stage
from .reporting import (CONFIDENCE_MASSES, CHAIN_SUMMARY_COLUMNS,
                        CONSOLE_STATISTICS, DATA_STATISTICS, LATEX_STATISTICS,
                        assign_parameter_summary, iter_report_parameters,
                        parameter_columns, statistic_rows)

from .block_repo import (AccelerationBlock, AstrometryJitterBlock,
                         AstrometryKeplerianBlock, AstrometryOffsetBlock,
                         CeleriteBlock, JitterBlock, JointAstrometryParameters,
                         KeplerianBlock, MOAVBlock, MagneticCycleBlock,
                         OffsetBlock, SAIBlock, SAIPROBlock, SinusoidBlock,
                         SmartSetter, planet_parameterisation, validate_joint_noise_parameter)
from .emp_model  import ReddModel
from .canvas import plot_GM_Estimator, plot_beta_density, plot_trace2, plot_KeplerianModel, super_plots, plot_histograms, plot_betas, plot_rates, plot_AstrometricModel, plot_corner_dfm, plot_hipparcos, plot_gdr4
from .astrometry.astrometry_plotting import default_plot_options
from .globals import _CORES, _PLATFORM_SYSTEM
from .astrometry.joint_astrometry import companion_mass_and_axis, reference_state, validate_time_scale
from .astrometry.astrometry_inputs import GOST_SELECTION, require_gost_files, resolve_joint_inputs
from .cloak.activity_workflow import ActivityWorkflow
from .kernel_specs import supported_kernel
from .astrometry.joint_astrometry import validate_astrometry_mode
from .configuration import AstrometryLoadPlan, PlotSpecification, SamplerSetup

from tabulate import tabulate
from termcolor import colored
from tqdm import tqdm
import time


def _report_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise TypeError(f'{type(value).__name__} cannot be written to the joint astrometry report')


class emp_retainer(object):
    NONETHINGS = ['starname', 'betas', 'saveplace', 'ndim__',
                  'instrument_names_RV', 'instrument_names_AM', 'instrument_names_PM',
                  'backend_name']
    SWITCHES_F = ['switch_RV', 'switch_SA', 'switch_SA_pro',
                    'switch_dynamics', 'dynamics_already_included',
                    'switch_celerite', 'switch_AM', 'switch_PM', 'switch_inclination',
                    'FPTS', 'save_all', 'save_plots', 'save_backends', 'use_c', 'gaussian_mixtures_fit']
    SWITCHES_T = ['switch_first_run', 'switch_evidence', 'switch_jitter',
                      'save_log', 'save_log_simple', 'backend_bool', 'debug_first']
    EMPTYLISTS = ['blocks__', 'model', 'conds', 'general_dependencies', 'model_dependencies']
    ZEROTHINGS = ['kplanets__', 'nins__','acceleration', 'keplerian_parameterisation']
    EMPTYSTRINGS = ['save_loc', 'read_loc']
    STATS_POSI = ['chi2', 'chi2_red', 'AIC', 'BIC',
                  'DIC', 'HQIC', 'RMSE', 'RMSi', 'Weights']
    STATS_NEGA = ['post_max', 'like_max', 'BayesFactor', 'Evidence']
    TIMERS = ['time_calc_gm']

    def _init_default_config(self):
        for c in self.NONETHINGS:
            setattr(self, c, None)

        for switch in self.SWITCHES_F:
            setattr(self, switch, False)

        for switch in self.SWITCHES_T:
            setattr(self, switch, True)

        for e in self.EMPTYLISTS:
            setattr(self, e, [])

        for nu in self.ZEROTHINGS:
            setattr(self, nu, 0)

        for e in self.EMPTYSTRINGS:
            setattr(self, e, '')

        for stat in self.STATS_POSI:
            setattr(self, stat, np.inf)

        for stat in self.STATS_NEGA:
            setattr(self, stat, -np.inf)

        for timer in self.TIMERS:
            setattr(self, timer, 0)

    def _init_others_config(self):
        self.rounder_display = 3
        self.rounder_math = 4
        self.rounder_tables = 4
        self.starmass = 1.
        self.starmass_err = None
        self.stellar_radius = None  # solar radii, optional for transit predictions
        self.stellar_metallicity = None  # optional [Fe/H] in dex, for population summaries
        self.multiprocess_method = 1
        self.cores__ = _CORES
        self.evidence = (-np.inf, np.inf)
        self.debug = Debugger()

        self.include_data = ['RV', 'PM', 'AM']


    def _init_model_config(self):
        self.moav = {'order':0,
                     'global':False}

        self.sinusoid = 0
        self.magnetic_cycle = 0
        self.rotation_period = 0

        self.eccentricity_limits = [0, 1]
        self.eccentricity_prargs = [0, 0.1]

        self.jitter_limits = [0, 1]
        self.jitter_prargs = [5, 5]

        self.accel_unit = 'year'

        self.astrometry_data = None
        self.astrometry_solutions = {}
        self.astrometry_iad_options = {}
        self.astrometry_reference = None  # 'gdr4'
        self.astrometry_orbit_limits = {'period': None, 'amplitude': None}
        self.astrometry_backend = 'numpy'  # 'numba' compiles Gaia and Hipparcos trajectories
        self.gdr4_transit_binning = True  # set before load_data(); weighted transit means
        self.gdr4_transit_acceleration = False  # set before load_data(); retains every CCD
        self.astrometry_mode = None  # automatic selection; GDR4_ONLY explicitly omits Hipparcos
        self._hipparcos_compat = None
        self.joint_astrometry_inputs = {}
        self._automatic_joint_inputs = {}
        self._automatic_astrometry_reference = None
        self.astrometric_noise = {}
        self.rv_time_scale = 'tdb'
        self._joint_settings = None
        self._joint_prepared_nplanets = None


    def _init_postprocess_config(self):
        self.report_config = dict(enabled=False, include_previous_runs=True, diagnostics=True, canvas=True,
                                  posterior_samples=10_000, theme='monokai', parameter_summary='median')
        self.result_storage = 'standard'  # or 'auto', '100 MB', 'size', 'light', 'full', 'none'
        self.result_storage_size = 100  # decimal MB per model in 'size' mode
        self.result_storage_info = None
        self.backend_scratch = os.environ.get('ASTROEMPEROR_BACKEND_SCRATCH') or None
        self._scratch_directory = None
        self.postprocess_timings = {}
        self.initialisation = 'tempered'
        self.inherit_betas = True
        self.ensemble_path = None
        self._warm_start_path = None
        self._tempered_start = None
        # use as point estimate
        self.use_fit = 'max_post'

        # constrain
        self.constrain = {'method':'range',
                          'sigma':3,
                          'types':['Keplerian', 'Jitter'],
                          'tol':1e-4,
                          'known_methods':['sigma', 'GM', 'range', 'None']}
    
        # posterior
        self.cherry = {'cherry':False,
                       'median':False,
                       'diff':20}
        
        self.posterior_fit_method = 'GM'  # KDE*soon

        self.posterior_dict = {'GM': 'Gaussian Mixtures',
                               'KDE': 'Kernel Density Estimation',
                               None: 'None'}


        #self.evidence_method = 'ti'
        self.evidence_method = 'hybrid'


    @property
    def sampler_setup(self):
        return SamplerSetup(*self.engine_config['setup'])


class emp_scribe(object):
    def _temp_directory(self, loc=None):
        """Keep generated scripts and kernels together at the run level."""
        return get_run_temp_directory(loc if loc is not None else self.saveplace)

    def _temp_script_path(self):
        return self._temp_directory() / self.temp_script

    def _backend_path(self, extension):
        folder = self._scratch_directory or Path(self.saveplace) / 'restore' / 'backends'
        return (folder / (self.backend_name + extension)).resolve()

    def write_script(self):
        self._init_write_script()
        if self.switch_celerite:
            self._write_kernels(self.saveplace)

        parallel = (self.engine__.__name__ == 'reddemcee'
                    and self.engine_config.get('vectorise')
                    and self.engine_config.get('vectorise_workers', 1) > 1)
        # Keep the DataFrame path for custom/legacy models that need pandas.
        mapped_rv = (parallel and self.switch_RV and not self.switch_celerite
                     and (not self.switch_AM or self._joint_settings)
                     and all(b.model_script == 'offset00.model' for b in self.model if b.type_ == 'Offset')
                     and all(b.type_ in ('Keplerian', 'Offset', 'Jitter', 'AstrometryOffset',
                                         'AstrometryJitter', 'JointAstrometry') for b in self.model))
        with open(self._temp_script_path(), 'w') as f:
            if parallel:
                f.write('''from multiprocessing import current_process, parent_process
_likelihood_worker = (__name__ != '__main__' and
                      (__name__ == '__mp_main__' or parent_process() is not None
                       or getattr(current_process(), '_inheriting', False)))
''')
                f.write(f'_mapped_rv_worker = _likelihood_worker and {bool(mapped_rv)}\n')
            f.write(Path(get_support(f'init_{self.engine__.__name__}.scr')).read_text())
            self.debug.debug_script(f,
f'''import time
debug_timer = {self.time_init}
print('{self.temp_script}   : INIT | ', time.time()-debug_timer)''')

            # Dependencies
            self._set_dependencies_constants(f, parallel=parallel)

            # Set Logging Level
            self._set_logging_level(f)

            ## MODEL
            source = self.model.write_model(loc=self.saveplace, mapped_rv=mapped_rv,
                                            mapped_joint=parallel)
            f.write(Path(source).read_text())
            self._write_likelihood(f)

            if parallel:
                # Importing a likelihood in a spawned process must not build
                # initial walkers, import priors or touch the HDF writer.
                driver = io.StringIO()
                self._write_sampler_driver(driver)
                f.write('\nif not _likelihood_worker:\n')
                f.write(textwrap.indent(driver.getvalue(), '    '))
            else:
                self._write_sampler_driver(f)

    def _write_sampler_driver(self, f):
        self._write_prior(f)

        self._set_multiprocessing(f)

        self._set_qol_constants(f)

        self._set_backends(f)

        self._set_pos0(f)

        getattr(self, f'_set_sampler_{self.engine__.__name__}')(f)

        self._set_run(f)

        self._save_backend(f)
        #self._save_pkl(f)

        f.write(open(get_support('run_main.scr')).read())


    def _write_prior(self, f):
        getattr(self, f'_write_prior_{self.engine__.__name__}')(f)
        if getattr(self, 'engine_config', {}).get('vectorise', False):
            from .support.vectorised.generation import write_prior
            write_prior(self, f)


    def _write_prior_reddemcee(self, f):
        for prior_script in os.listdir(get_support('priors')):
            f.write(open(get_support(f'priors/{prior_script}')).read())
            f.write('''
''')

        f.write('''
from astroemperor.param_repo import ParameterLayout
_prior_parameter_layout = ParameterLayout(mod_fixed_) if len(mod_fixed_) else None

def my_prior(theta):
    if _prior_parameter_layout is not None:
        theta = _prior_parameter_layout.expand(theta, allow_full=False, dtype=None)
    lp = 0.
''')
        # TODO replace with cpointer
        count = 0
        for b in self.model:
            for p in b[b.C_]:
                f.write(f'''
    lp += {p.prior}(theta[{self.model.C_[count]}], {p.limits}, {p.prargs})
''')
                count += 1
            f.write('''
    if lp == -np.inf:
        return lp

''')


            for p in b.additional_parameters:
                if p.has_prior:
                    if p.name[:3] == 'Amp':
                        f.write('''
    x = theta[{0}][1]**2 + theta[{0}][2]**2
    '''.format(b.slice))

                    elif p.name[:3] == 'Ecc':
                        f.write('''
    x = theta[{0}][3]**2 + theta[{0}][4]**2
'''.format(b.slice))

                    elif p.name == 'Hill' and p.prargs[0] > 1:
                        f.write(f'''
    b_len = {len(b)}
    kplanets = {p.prargs[0]}
''')
                        f.write(open(get_support(f'PAE/0{b.parameterisation}.pae')).read())


                    elif p.name[:3] == 'Inc1':
                        f.write('''
    Inc1 = theta[5]
    Inc2 = theta[12]
    if Inc1 - Inc2 < 0:
        lp += -np.inf
    if Inc1 + Inc2 > np.pi:
        lp += -np.inf
''')                 


                    else:
                        continue

                    f.write('''
    lp += {}(x, {}, {})
'''.format(p.prior, p.limits, p.prargs))


        f.write('''

    return lp


''')

        
    def _write_prior_dynesty(self, f):
        if self._joint_settings:
            self._write_prior_reddemcee(f)
            f.write('log_prior = my_prior\n')
        # this should go on constants
        f.write(f'''
from scipy.stats import truncnorm
ptformargs = {self.ptformargs0}
''')

        # TODO fixed params!
        # TODO make it priors
        
        f.write('''
def my_prior(theta):
    x = np.array(theta)
''')
        for b in self.model:
            for p in b[b.C_]:
                if p.prior == 'Uniform':
#                    if (p.is_circular and
#                        p.ptformargs[0]==np.pi and
#                        p.ptformargs[1]==np.pi):
#                            f.write(f'''
#    x[{p.cpointer}] =  (x[{p.cpointer}] % 1.) * 2 * np.pi
#''')
#                    else:
                    f.write(f'''
    a, b = {p.ptformargs}
    x[{p.cpointer}] =  a * (2. * x[{p.cpointer}] - 1) + b
''')
                elif p.prior == 'Normal':
                    f.write(f'''
    low, high = {p.limits}  # lower and upper bounds
    m, s, _ = {p.prargs}  # mean and standard deviation
    low_n, high_n = (low - m) / s, (high - m) / s  # standardize
    x[{p.cpointer}] = truncnorm.ppf(theta[{p.cpointer}], low_n, high_n, loc=m, scale=s)
''')
                    
                elif p.prior == 'Beta':
                    raise NotImplementedError('Dynesty Beta prior transforms are not implemented')
                elif p.prior == 'Isotropic':
                    f.write(f'''
    low, high = {p.limits}
    x[{p.cpointer}] = np.arccos((1.0 - x[{p.cpointer}]) * np.cos(low)
                               + x[{p.cpointer}] * np.cos(high))
''')
                elif p.prior == 'LogUniform':
                    f.write(f'''
    low, high = {p.limits}
    x[{p.cpointer}] = np.exp((1.0 - x[{p.cpointer}]) * np.log(low)
                            + x[{p.cpointer}] * np.log(high))
''')
                # PERIOD AS LOG
                # add fking jeffries
                elif p.prior == 'Jeffreys':
                    f.write(f'''
#    low, high = {p.limits}
#    #x[{p.cpointer}] = np.exp(low + x[{p.cpointer}] * (high - low))
#    x[{p.cpointer}] = low * np.exp(x[{p.cpointer}] * np.log(high / low))  # Jeffreys
    a, b = {p.ptformargs}
    x[{p.cpointer}] =  a * (2. * x[{p.cpointer}] - 1) + b
''')
                    

        f.write('''              
    return x


''')


    def _write_likelihood(self, f):
        self._write_scalar_likelihood(f)
        if getattr(self, 'engine_config', {}).get('vectorise', False):
            from .support.vectorised.generation import write_likelihood
            write_likelihood(self, f)

    def _write_scalar_likelihood(self, f):
        f.write('from astroemperor.likelihoods import gaussian_rv_log_density\n')
        if self.switch_celerite:
            f.write("_gp_likelihood_model = globals().get('_compute_gp', my_model)\n")
        if self._joint_settings:
            f.write('''
def loglike_RV(theta):
''')
            if self.switch_celerite:
                f.write('    _gp_likelihood_model(theta)\n    return gp_.log_likelihood(Y_)\n')
            else:
                f.write('''
    model, variance = my_model(theta)
    return gaussian_rv_log_density(Y_, model, variance, validate=True)
''')
            f.write('''
def my_likelihood(theta):
    astrometry = loglike_AM(theta)
    return astrometry + loglike_RV(theta) if np.isfinite(astrometry) else -np.inf
''')
            return
        if self.switch_AM:
            f.write('''\ndef my_likelihood(theta):
    ll = loglike_AM(theta)
''')
            if self.switch_RV:
                if self.switch_celerite:
                    f.write('''    _gp_likelihood_model(theta)
    ll += gp_.log_likelihood(Y_)
''')
                else:
                    f.write('''    model, err2 = my_model(theta)
    ll += gaussian_rv_log_density(Y_, model, err2)
''')
            f.write('    return ll\n\n')
            return
        elif self.switch_celerite:
            aux_str = '02'
        else:
            aux_str = '00'
        
        f.write(open(get_support(f'likelihoods/{aux_str}.like')).read())


    def _init_write_script(self):
        self.debug(f'write_script() : INIT | {time.time()-self.time_init}')
        self.dir_work = os.path.dirname(os.path.realpath(__file__))
        self.dir_save = self.saveplace

        self.script_pool_opt = get_support(f'pools/0{self.multiprocess_method}.pool')
        ## START SCRIPT
        self.debug(f'write_script() : open({self.temp_script}, w) | {time.time()-self.time_init}')        


    def _write_kernels(self, loc):
        directory = self._temp_directory(loc)
        run_name = directory.parent.name
        if not run_name.startswith('run_'):
            run_name = getattr(self, 'saveplace_run', 'run_1')
        self.temp_kernels = tuple(
            directory / f'temp_kernel_{self.starname}_{run_name}_{tail}'
            for tail in ('00', '01')
        )
        writer = (self._write_kernel_spe if self.my_kernel['terms'][0] == 'GonzRotationTerm'
                  else self._write_kernel)
        writer()
        writer(in_func=True)
        self.model.temp_kernels = self.temp_kernels

    def _write_kernel(self, in_func=False):
        indentation = '    ' if in_func else ''
        parameter_index = 0
        lines = []
        for term_index, (name, parameters) in enumerate(zip(
                self.my_kernel['terms'], self.my_kernel['params'])):
            if not supported_kernel(name):
                raise ValueError(f'Unknown kernel term: {name}')
            arguments = []
            for key, value in parameters.items():
                expression = (f'theta_gp[{parameter_index}]' if in_func else '1.0') if value is None else repr(value)
                arguments.append(f'{key}={expression}')
                parameter_index += 1
            assignment = '=' if term_index == 0 else '+='
            lines.append(f'{indentation}kernel {assignment} cterms.{name}({", ".join(arguments)})')
        if in_func:
            lines.append('    gp_.kernel = kernel')
        with open(self.temp_kernels[int(in_func)], 'w') as stream:
            stream.write('\n' + '\n'.join(lines) + '\n\n')


    def _write_kernel_spe(self, in_func=False):
        if in_func:
            with open(self.temp_kernels[1], 'w') as f:
                f.write(f'''
    #S0_1 = theta_gp[2] * theta_gp[0] ** 2 / (2*theta_gp[1]*np.pi**2)
    #S0_2 = theta_gp[3] * theta_gp[0] ** 2 / (8*theta_gp[1]*np.pi**2)
                        
    kernel = cterms.SHOTerm(S0=theta_gp[2], rho=theta_gp[0], tau=theta_gp[1])
    kernel += cterms.SHOTerm(S0=theta_gp[3], rho=theta_gp[0]*0.5, tau=theta_gp[1])
    gp_.kernel = kernel
''')
        else:
            with open(self.temp_kernels[0], 'w') as f:
                f.write(f'''
kernel = cterms.SHOTerm(S0=1, rho=4., tau=8.)
kernel += cterms.SHOTerm(S0=1, rho=2., tau=8.)
''')           


    def _set_dependencies_constants(self, f, parallel=False):
        # clean dependencies
        self.general_dependencies = np.unique(self.general_dependencies).tolist()
        self.model_dependencies = self.model.get_dependencies().tolist()
        
        self.model_constants = self.model.get_constants()
        # PRIORS
        my_priors = self.model.get_attr_param('prior', flat=True)
        my_priors += [p.prior for b in self.model for p in b.additional_parameters if p.has_prior]
        if 'Hill' in my_priors:
            self.model_dependencies.append('from astroemperor.math_utils import cps')
        if self.engine__.__name__== 'reddemcee':
            # TODO test this works properly
            if 'Beta' in my_priors:
                self.model_dependencies.append('from scipy.stats import beta as betapdf')

        if self.engine__.__name__== 'dynesty':
            # TODO test this works properly
            if 'Beta' in my_priors:
                self.model_dependencies.append('from scipy.stats import beta')
            if 'Normal' in my_priors:
                self.model_dependencies.append('from scipy.stats import truncnorm')



        ## DEPENDENCIES
        self.all_dependencies = self.general_dependencies + self.model_dependencies
        for d in self.all_dependencies:
            if parallel and d in ('import emcee', 'import reddemcee', 'from scipy.stats import beta as betapdf'):
                d = 'if not _likelihood_worker: ' + d
            f.write(f'''
{d}''')
        
        f.write(f'''
''')
        ## CONSTANTS
        for c in self.model_constants:
            f.write(f'''{c} = {self.model_constants[c]}
''')

        # The mixture registry must exist before adding fitted estimators.
        self._set_gm_for_prior(f)

        if self.engine__.__name__ == 'dynesty':
            f.write(f'''
ptformargs = {self.ptformargs0}
''')


    def _set_gm_for_prior(self, f):
        parameters = [p for b in self.model for p in b[b.C_]]
        parameters += [p for b in self.model for p in b.additional_parameters if p.has_prior]
        parameters = [p for p in parameters if p.prior == 'GaussianMixture']
        if not parameters:
            return
        f.write('\nfrom sklearn.mixture import GaussianMixture as skl_gm\n')
        attributes = ['weights_', 'means_', 'covariances_', 'precisions_',
                      'precisions_cholesky_', 'converged_', 'n_iter_',
                      'lower_bound_', 'n_features_in_']
        for parameter in parameters:
            key = parameter.prargs[0]
            mixture = parameter.GM_parameter
            f.write(f'gaussian_mixture_objects[{key}] = skl_gm('
                    f'n_components={mixture.n_components}, '
                    f'covariance_type={mixture.covariance_type!r})\n')
            for attribute in attributes:
                value = getattr(mixture, attribute)
                expression = f'np.array({value.tolist()!r})' if isinstance(value, np.ndarray) else repr(value)
                f.write(f'setattr(gaussian_mixture_objects[{key}], '
                        f'{attribute!r}, {expression})\n')


    def _set_logging_level(self, f):
        if self.engine__.__name__ == 'reddemcee':
            f.write(f'''
logging.getLogger('emcee').setLevel('{self.run_config['logger_level']}')
logging.getLogger('reddemcee').setLevel('{self.run_config['logger_level']}')
''')


    def _set_multiprocessing(self, f):
        if self.engine_config.get('vectorise', False):
            # Vectorised workers are managed by reddemcee, not the scalar pool.
            f.write('\nmypool = None\n')
            return
        # TODO test different mp schemes
        if self.debug.debugging:
            f.write('''
print('write_script() : import multiprocessing pool | ', time.time()-debug_timer)
''')
        
        if self.engine__.__name__ in ['reddemcee', 'dynesty']:
            aux_args = self.cores__
            if self.multiprocess_method == 1:
                aux_args = self.cores__, False
                if _PLATFORM_SYSTEM == 'Darwin':
                    aux_args = self.cores__, True
                
            f.write(open(self.script_pool_opt).read().format(aux_args))

        #if self.engine__.__name__ == 'dynesty':
            # TODO this goes in engine config
            #self.dynesty_pool_bool = False
            #if self.multiprocess_method:
            #    self.dynesty_pool_bool = True


    def _set_qol_constants(self, f):
        if self.engine__.__name__ == 'reddemcee':
            betas0 = self.engine_config['betas']
            ntemps, nwalkers, nsweeps, nsteps = self.sampler_setup

            if betas0 is not None:
                aux_betas_str = repr([float(beta) for beta in betas0])
            else:
                aux_betas_str = 'None'

            
            f.write(f'''

ntemps, nwalkers, nsweeps, nsteps = {ntemps}, {nwalkers}, {nsweeps}, {nsteps}
setup = ntemps, nwalkers, nsweeps, nsteps
ndim = {self.model.ndim__}
betas = {aux_betas_str}
progress = {self.engine_config['progress']}

''')
        elif self.engine__.__name__ == 'dynesty':
            f.write(f'''

ndim = {self.model.ndim__}
''')           


    def _set_backends(self, f):
        if self.backend_bool is None:
            self.backend_bool = True
        if self.backend_name is None:
            self.backend_name = f'{self.starname}_{self.saveplace_run}'

        if self.backend_bool:
            if self.engine__.__name__ == 'reddemcee':
                f.write(f'''
from reddemcee.hdf import PTHDFBackend

from multiprocessing import current_process, parent_process

# During spawn the likelihood module is imported while unpickling the
# worker, before parent_process() is set. Never open the writer there.
my_backend = None
_in_worker = getattr(current_process(), '_inheriting', False) or parent_process() is not None
if __name__ == '__main__' or (__name__ != '__mp_main__' and not _in_worker):
    my_backend = PTHDFBackend({str(self._backend_path('.h5'))!r})
if __name__ == '__main__':
    from astroemperor.postprocess import prepare_backend
    # Importing this script after sampling must preserve its stored chains.
    my_backend.reset(ntemps, nwalkers, ndim,
                     tsw_hist={self.engine_config["tsw_history"]},
                     smd_hist={self.engine_config["smd_history"]})
    prepare_backend(my_backend)
''')
        else:
            f.write('''
my_backend = None
''')


    def _set_sampler_reddemcee(self, f):
        options = self._reddemcee_sampler_options()
        move_arg = ''
        if 'moves' in options:
            # Rebuild fresh moves in the subprocess, not their object reprs.
            options.pop('moves')
            f.write('from astroemperor.configuration import reddemcee_moves\n')
            move_arg = f"moves=reddemcee_moves({self.engine_config['moves']!r}), "
        f.write(f'''
sampler = reddemcee.PTSampler(nwalkers,
                             ndim,
                             my_likelihood,
                             my_prior,
                             ntemps=ntemps,
                             pool=mypool,
                             backend=my_backend,
                             betas=betas,
                             {move_arg}**{options!r}
                             )

''')
        self._set_sampler_D_(f)

    def _reddemcee_sampler_options(self):
        options = {key: self.engine_config[key] for key in (
            'tsw_history', 'smd_history', 'adapt_tau', 'adapt_nu', 'adapt_mode')}
        if self.engine_config.get('moves') is not None:
            from .configuration import reddemcee_moves
            options['moves'] = reddemcee_moves(self.engine_config['moves'])
        options['vectorise'] = self.engine_config['vectorise']
        options.update({key: self.engine_config.get(key, default) for key, default in (
            ('batch_temperatures', False), ('jit', False), ('seed', None),
            ('vectorise_workers', 1))})
        return options

    def _set_sampler_D_(self, f):
        limits = np.array(self.model.get_attr_param('limits',
                                                    flat=True))[self.model.C_]
        D_ = np.diff(limits).flatten()
        f.write(f'''
sampler.D_ = np.array({np.array2string(D_, separator=', ')})

''')


    def _set_sampler_dynesty(self, f):
        config = {key: value for key, value in self.engine_config.items() if value is not None}
        f.write(f'''
sampler = dynesty.DynamicNestedSampler(my_likelihood,
                                       my_prior,
                                       ndim,
                                       pool=mypool,
                                       **{config})

''')


    def _set_pos0(self, f):
        if self.engine__.__name__ == 'dynesty':
            return
        self.debug.debug_script(f, f'print("{self.temp_script}   : set_init()  pos0 | time.time()-debug_timer")')

        seed = self.engine_config.get('seed')
        initial_random = 'np.random' if seed is None else f'np.random.default_rng({seed!r})'
        f.write(f'\n_initial_random = {initial_random}\n')
        f.write('''
def set_init():
    pos = np.zeros((ntemps, nwalkers, ndim))

    for t in range(ntemps):
        j = 0
''')

        for b in self.model:
            for p in b[b.C_]:
                r = 0.707 if p.is_hou else 1

                b = p.limits[0] if p.init_pos[0] is None else np.round(p.init_pos[0], 8)

                a = p.limits[1] if p.init_pos[1] is None else np.round(p.init_pos[1], 8)

                f.write(f'''
        m = ({a} + {b}) / 2
        r = ({a} - {b}) / 2 * {r}
        dist = np.sort(_initial_random.uniform(0, 1, nwalkers))
        pos[t][:, j] = r * (2 * dist - 1) + m
        _initial_random.shuffle(pos[t, :, j])
        j += 1

''')

        f.write('''
    return pos


''')

        # The previous model supplies coordinates only. Evaluate the destination
        # prior for every row, including inherited walkers with changed bounds.
        f.write('''
def test_init(max_repeats=100):
    p0 = set_init()
''')
        if self._tempered_start is not None:
            shared, path = self._tempered_start
            f.write(f'    p0[:, :, {shared!r}] = np.load({path!r}, allow_pickle=False)\n')
        f.write('''
    for repeat_number in range(max_repeats + 1):
        flat = p0.reshape(ntemps * nwalkers, ndim)
''')
        if self.engine_config.get('vectorise', False):
            f.write('        bad = ~np.isfinite(my_prior(flat))\n')
        else:
            f.write('        bad = ~np.isfinite([my_prior(row) for row in flat])\n')
        f.write('''
        bad = bad.reshape(ntemps, nwalkers)
        if not bad.any():
            return p0
        if repeat_number < max_repeats:
            proposed = set_init()
            p0[bad] = proposed[bad]
    raise ValueError('Could not find finite-prior initial positions after retries')

p1 = test_init()
''')

    def _set_run(self, f):
        self.debug.debug_script(f, f'print("{self.temp_script}   : run __main__ | time.time()-debug_timer")')

        # TODO restructure this
        if self.engine__.__name__ == 'reddemcee':
            adapt_batches = self.run_config['adaptation_batches']
            adapt_nsweeps = self.run_config['adaptation_nsweeps']
            if (adapt_batches and adapt_nsweeps):
                f.write(f'''
adaptation_batches = {adapt_batches}
adaptation_nsweeps = {adapt_nsweeps}

# freeze1
adaptation_batches = 1
adaptation_nsweeps = {self.reddemcee_discard}

''')
                self.endit_script = 'endit_freeze1.scr'
            else:
                self.endit_script = 'endit_reddemcee.scr'
            
            f.write(open(get_support(self.endit_script)).read())

        if self.engine__.__name__ == 'dynesty':
            nested_args = ''.join(
                f'{key} = {self.run_config[key]}, '
                for key in [*self.run_config]
            )
            f.write(open(get_support('endit_dynesty.scr')).read().format(nested_args))
  

    def _save_pkl(self, f):
        f.write(open(get_support('save_metadata.scr')).read().format(f'{self.saveplace}/restore/'))


    def _save_backend(self, f):
        # Dynesty always needs a results pickle; only reddemcee streams to disk.
        if self.engine__.__name__ == 'reddemcee' and not self.backend_bool:
            f.write(f'''
    from reddemcee.hdf import PTHDFBackend

    saver = PTHDFBackend({str(self._backend_path('.h5'))!r})
    saver.reset(ntemps, nwalkers, ndim,
                tsw_hist={self.engine_config["tsw_history"]},
                smd_hist={self.engine_config["smd_history"]})

    from astroemperor.postprocess import prepare_backend
    prepare_backend(saver)
    ntot = sampler.backend.iteration
    saver.grow(ntot)
    saver.random_state = sampler.backend.random_state
    with saver.open("a") as f:
        g = f[saver.name]
        g.attrs["iteration"] = ntot
        g.attrs["seeded"] = getattr(sampler.backend, "seeded", False)
        g["ts_accepted"][:] = sampler.backend.ts_accepted


        if sampler.backend.tsw_history_bool:
            g["tsw_history"].resize(ntot, axis=0)
            g["tsw_history"][:] = sampler.backend.tsw_history

        if sampler.backend.smd_history_bool:
            g["smd_history"].resize(ntot, axis=0)
            g["smd_history"][:] = sampler.backend.smd_history


    ntot = sampler.backend[0].iteration
    for t in range(ntemps):
        saver[t].grow(ntot, None)

        with saver[t].open("a") as f:
            g = f[saver[t].name]
            g.attrs["iteration"] = ntot

            g["chain"][:, :, :] = sampler.backend[t].get_chain()
            g["log_like"][:, :] = sampler.backend[t].get_log_like()
            g["log_prob"][:, :] = sampler.backend[t].get_log_prob()
            g["beta_history"][:] = sampler.backend[t].get_betas()
            g["accepted"][:] = sampler.backend[t].accepted
''')


        elif self.engine__.__name__ == 'dynesty':
            f.write(f'''
    with open({str(self._backend_path('.pkl'))!r},'wb') as md_save:
        pickle.dump(sampler.results, md_save)
''')


    def _load_sampler(self):
        self.debug(f'run  : _load_sampler() | {time.time()-self.time_init}')
        getattr(self, f'_load_sampler_{self.engine__.__name__}')()


    def _load_sampler_reddemcee(self):
        '''Loads temporary model script and Backends'''
        self._load_script_models()

        from .posterior_samples import AnalysisBackend

        ntemps, nwalkers, nsweeps, nsteps = self.sampler_setup
        reader = AnalysisBackend(self._backend_path('.h5'))


        from .warm_start import save_ensemble
        state = reader.get_last_sample()
        self.ensemble_path = save_ensemble(self, state)
        self._warm_start_path = None
        self.betas = state.betas.tolist()
        if self.inherit_betas:
            self.engine_config["betas"] = self.betas.copy()
        self.engine_config["ntemps"] = len(self.betas)


        self.sampler = self.engine__.PTSampler(nwalkers,
                                 self.model.ndim__,
                                 self.temp_like_func,
                                 self.temp_prior_func,
                                 ntemps=ntemps,
                                 pool=None,
                                 backend=reader,
                                 betas=self.betas,
                                 **self._reddemcee_sampler_options(),
                                 )
                             

    def _load_sampler_dynesty(self):
        self._load_script_models()

        import pickle
        with open(f'{self.saveplace}/restore/backends/{self.backend_name}.pkl', 'rb') as sampler_metadata:
            self.sampler = pickle.load(sampler_metadata)


    def _load_script_models(self):
        # Different simulations can generate the same script basename under
        # different output directories. Reloading that shared module would also
        # change the globals used by a previous simulation's likelihood.
        module = load_generated_module(self._temp_script_path(), prefix='_astroemperor_model_')
        self._temp_model_module = module
        if self._joint_settings:
            self._joint_sampled_model = self.model

        self.temp_model_func = getattr(module, 'my_model', None) if self.switch_RV else None
        self.temp_like_func = module.my_likelihood
        self.temp_prior_func = module.my_prior
        self.temp_am_components_func = getattr(module, 'loglike_AM_components', None)


class emp_painter(object):
    def _init_plot_config(self):
        axhline_kwargs = {'color':'gray', 'linewidth':2}
        errorbar_kwargs = {'marker':'o', 'ls':'', 'alpha':1.0, 'lw':1}
        fonts_kwargs = {}

        self.plot_all = {'plot':True,
                         'saveloc':'',
                         'paper_mode':True,
                         'time_to_plot':0,
                         'logger_level':'ERROR',
                         'format':'png'

                         }

        self.plot_posteriors = {'modes':[0],
                                'dtp':None,
                                'temps':[0],
                                'max_points':100_000,
                                'name':'plot_posteriors',
                                'scatter_kwargs':{'alpha':0.7,
                                                  's':10},
                                'hexbin_kwargs':{'gridsize':(60,10),
                                                 'mincnt':1},
                                'chain_kwargs':{'marker':'o',
                                                'markersize':2,
                                                'alpha':0.2,
                                                'lw':0},
                                'vlines_kwargs':{'lw':4,
                                                 'alpha':0.75},
                                'legend_kwargs':{'framealpha':0,
                                                 'loc':1,
                                                 'fontsize':28},
                                'label_kwargs':{'fontsize':44},
                                'tick_params_kwargs':{'labelsize':40},
                                'colorbar_kwargs':{'fontsize':28},
                                'function':super_plots,
                                'nice_name':'Plotting Posterior Scatter Plot',                         
                                }
        
        self.plot_histograms = {'plot':False,
                                'axis_fs':18,
                                'title_fs':24,
                                'temps':None,
                                'name':'plot_histograms',
                                'function':plot_histograms,
                                'nice_name':'Plotting Histograms Plot',
                                }
        
        self.plot_keplerian_model = {'hist':True,
                                     'paper_mode':True,
                                     'uncertain':False,
                                     'errors':True,
                                     'periodogram':True,
                                     'gC':0,
                                     'use_c':False,
                                     'celerite':False,
                                     'axhline_kwargs':axhline_kwargs,
                                     'errorbar_kwargs':errorbar_kwargs,
                                     'fonts':fonts_kwargs,
                                     'name':'plot_keplerian_model',
                                     'function':plot_KeplerianModel,
                                     'nice_name':'Plotting Keplerian Models',
                                    }

        self.plot_astrometric_model = {**default_plot_options(),
                                       'celerite':False,
                                       'fonts':fonts_kwargs,
                                       'name':'plot_astrometric_model',
                                       'function':plot_AstrometricModel,
                                       'nice_name':'Plotting Astrometric Model',
                                       }

        self.plot_hipparcos = {
            **self.plot_astrometric_model,
            'binning': dict(self.plot_astrometric_model['binning']),
            'name': 'plot_hipparcos',
            'function': plot_hipparcos,
            'nice_name': 'Plotting Hipparcos IAD Model',
        }
        self.plot_gdr4 = {
            **self.plot_astrometric_model,
            'binning': dict(self.plot_astrometric_model['binning']),
            'name': 'plot_gdr4',
            'function': plot_gdr4,
            'nice_name': 'Plotting GDR4 IAD Model',
        }

        

        self.plot_betas = {'title_fs':24,
                           'xaxis_fs':18,
                           'yaxis_fs':18,
                           'name':'plot_betas',
                           'function':plot_betas,
                           'nice_name':'Plotting E[log L](beta) Plot',
                           
                           }

        self.plot_rates = {'title_fs':24,
                           'xaxis_fs':18,
                           'yaxis_fs':18,
                           'window':1,
                           'name':'plot_rates',
                           'function':plot_rates,
                           'nice_name':'Plotting Temperature Rates',
                           
                           }

        self.plot_beta_density = {'name':'plot_beta_density',
                                  'function':plot_beta_density,
                                  'nice_name':'Plotting Beta Density',
                                  }

        self.plot_trace = {'modes':[0, 1, 2, 3],
                           'temps':None,
                           'name':'plot_trace',
                           'function':plot_trace2,
                           'nice_name':'PLOT ARVIZ',
                           }
        
        self.plot_corner_dfm = {'temps':[0],
                                'max_points':100_000,
                                'name':'plot_corner_dfm',
                                'function':plot_corner_dfm,
                                'nice_name':'PLOT CORNER DFM',
                                }


        self.plot_periodogram = {'name':'plot_periodogram',
                                 'nice_name':'Plotting Periodogram',
                                }
        
        self.plot_gaussian_mixtures = {'plot':False,
                                       'sig_factor':4,
                                       'plot_title':None,
                                       'plot_ylabel':None,
                                       'fill_cor':0,
                                       'plot_name':'',
                                       'temps':None,
                                       'name':'plot_gaussian_mixtures',
                                       'nice_name':'Plotting Gaussian Mixtures',
                                       'format':'png',
                                     }

        self.parameter_histograms = False
        self.corner = (np.array(self.plot_trace['modes']) == 3).any()


        # TODO is this still used? if not, DEL
        self.save_chains = None #  [0]
        self.save_likelihoods = [0]
        self.save_posteriors = [0]


    def run_plot_routines(self):
        try:
            return self._run_plot_routines_impl()
        finally:
            # Posterior pools are joined by canvas; release remaining figures
            # and temporary plotting references before another model starts.
            from matplotlib import pyplot
            pyplot.close('all')
            gc.collect()

    def _run_plot_routines_impl(self):
        self._plot_routines_check()

        res_max = self.model.get_attr_param('value_max', flat=True)

        #self.plot_gaussian_mixtures['name'] = 'plot_GM_Estimator'
        #self.plot_periodogram['name'] = 'plot_periodogram'

        if self.engine__.__name__ == 'reddemcee':
            setup = self.engine_config['setup']

            plot_betas_betas_last = self.sampler.betas
            rates = self._plot_is_enabled(self.plot_rates)
            ladder = self._plot_is_enabled(self.plot_betas)
            plot_betas_betas_full = self.sampler.get_betas() if rates else None
            plot_betas_tsw_full = self.sampler.get_tsw() if rates else None
            plot_betas_smd_full = self.sampler.get_smd() if rates else None
            plot_betas_betas_disc = None
            if ladder:
                # Both figures share the same history, with different burn-in.
                plot_betas_betas_disc = (plot_betas_betas_full[:, self.reddemcee_discard:]
                                         if rates else self.sampler.get_betas(discard=self.reddemcee_discard))

            plot_trace_backend = self.sampler.backend[0]

        if self.engine__.__name__ == 'dynesty':
            setup = [1, 0, 0, 0]
            plot_betas_betas_last = None
            plot_betas_betas_disc = None
            plot_betas_betas_full = None
            plot_betas_tsw_full = None
            plot_betas_smd_full = None

            plot_trace_backend = self.sampler


        my_plot_kwargs = {
            'plot_posteriors':{'chains':self.chain,
                               'posts':self.posts,
                               #'options':self.plot_posteriors,
                               'my_model':self.model,
                               'ncores':self.cores__,
                               },
            'plot_histograms':{'chains':self.chain,
                               'posts':self.posts,
                               #'options':self.plot_histograms,
                               'my_model':self.model,
                               'ncores':self.cores__,
                               },
            'plot_keplerian_model':{'model_':self.model
                                   },
            'plot_astrometric_model':{'model_':self.model,
                                      'input_theta':repr(np.asarray(self.fit_max).tolist())
                                      },
            'plot_hipparcos': {'model_': self.model,
                               'input_theta': np.asarray(self.fit_max)},
            'plot_gdr4': {'model_': self.model,
                          'input_theta': np.asarray(self.fit_max)},
            'plot_betas':{'betas':plot_betas_betas_disc,
                          'logls':((self._mean_log_likes if getattr(self, '_mean_log_likes', None) is not None
                                    else np.array([np.mean(row) for row in self.likes]))
                                   if plot_betas_betas_disc is not None else None),
                          'Z':self.evidence,
                          #'options':self.plot_betas,
                          'setup':setup,
                          },

            'plot_rates':{'betas':plot_betas_betas_full,
                          'tsw':plot_betas_tsw_full,
                          'smd':plot_betas_smd_full,
                          'setup':setup,
                          'run_config':self.run_config,
                          },
            'plot_trace':{'sampler':plot_trace_backend,
                          'eng_name':self.engine__.__name__,
                          'my_model':self.model,
                          },
            'plot_corner_dfm':{'sampler':plot_trace_backend,
                               'eng_name':self.engine__.__name__,
                               'my_model':self.model,
                               },
            'plot_beta_density':{'betas':plot_betas_betas_last},

                          }

        # TODO test arviz... again
        for plot_func in self.plot_all_list:
            time_plot_init = time.time()
            plot_name = plot_func['name']
            if plot_name not in ['plot_gaussian_mixtures', 'plot_periodogram']:
                if self._plot_is_enabled(plot_func):
                    specification = PlotSpecification.from_options(plot_func)
                    self.debug(f'run_plot_routines() : {plot_name} | {time.time()-self.time_init}')

                    self.logger('\n', save=False)
                    self.logger(specification.nice_name, center=True, c='green', save=False)

                    specification.function(options=plot_func,
                                          **my_plot_kwargs[plot_name])

                plot_func['time_to_plot'] = time.time() - time_plot_init    

        time_plot_init = time.time()


        if self.plot_gaussian_mixtures['plot'] and self.gaussian_mixtures_fit:
            self._plot_GM_per_block()

        self.time_plot_gm = time.time() - time_plot_init
        gc.collect()

    def _plot_is_enabled(self, options):
        """Route astrometry figures without changing the user's plot switches."""
        if not options.get('plot', self.plot_all['plot']):
            return False
        name = options['name']
        if name == 'plot_keplerian_model':
            return bool(self.switch_RV)
        am = getattr(self.model, 'data_AM', None) or getattr(self, 'data_AM', None) or {}
        joint = am.get('joint_astrometry')
        if joint and name in ('plot_hipparcos', 'plot_gdr4', 'plot_astrometric_model'):
            return (name == 'plot_gdr4'
                    or (name == 'plot_astrometric_model' and joint['mode'] != 'GDR4_ONLY'))
        iad = am.get('iad_sources', {})
        catalogues = am.get('catalog_sources', {})
        if name in ('plot_hipparcos', 'plot_gdr4'):
            source = 'HIPP2' if name == 'plot_hipparcos' else 'GDR4'
            return source in iad
        if name == 'plot_astrometric_model':
            # The combined legacy view requires Hipparcos plus both Gaia catalogues.
            if ('GDR4' in iad or 'HIPP2' not in iad
                    or not {'GDR2', 'GDR3'}.issubset(catalogues)):
                return False
            return all(block.astrometry_bool for block in self.model
                       if block.type_ == 'Keplerian')
        return True


    def _plot_GM_per_block(self):
        self.debug(f'postprocess() : PLOT GM | {time.time()-self.time_init}')

        self.logger('\n', save=False)
        self.logger(self.plot_gaussian_mixtures['nice_name'], center=True, c='green', save=False)
        pbar_tot = np.sum([b.ndim_ + len(b.additional_parameters) for b in self.model])

        pbar = tqdm(total=pbar_tot)
        for b in self.model:
            self.plot_gaussian_mixtures['fill_cor'] = b.bnumber_-1
            for p in b[b.C_]:
                self.plot_gaussian_mixtures['plot_name'] = f'{b.bnumber_} {p.GM_parameter.name}'

                plot_GM_Estimator(p.GM_parameter,
                                  options=self.plot_gaussian_mixtures)

                pbar.update(1)

            for p in b.additional_parameters:
                if p.has_posterior:
                    self.plot_gaussian_mixtures['plot_name'] = f'{b.bnumber_} {p.GM_parameter.name}'
                    plot_GM_Estimator(p.GM_parameter,
                                    options=self.plot_gaussian_mixtures)
                pbar.update(1)
        pbar.close()


    def _plot_routines_check(self):
        for pi in self.plot_all_list:
            if pi['name'] == 'plot_keplerian_model':
                pi['use_c'] = self.use_c
                pi['celerite'] = self.switch_celerite
                pi['common_t'] = self.my_data_common_t


            if pi['name'] in ('plot_astrometric_model', 'plot_hipparcos', 'plot_gdr4'):
                pi['tail'] = self.backend_name



        if self.engine__.__name__ == 'reddemcee':
            for pi in self.plot_all_list:
                if pi['name'] in ['plot_posteriors', 'plot_histograms']:
                    valid_temps = np.arange(self.engine_config['setup'][0])
                    if pi['temps'] is None:
                        pi['temps'] = valid_temps
                    elif not np.all([t in valid_temps for t in pi['temps']]):
                        pi['temps'] = valid_temps


                if pi['name'] == 'plot_trace':
                    if self.FPTS:
                        pi['plot'] = False
                    else:
                        pi['temps'] = 0
                        pi['burnin'] = self.reddemcee_discard
                        pi['thin'] = self.reddemcee_thin

                if pi['name'] == 'plot_corner_dfm':
                    if self.FPTS:
                        pi['plot'] = False
                    else:
                        pi['temps'] = 0
                        pi['burnin'] = self.reddemcee_discard
                        pi['thin'] = self.reddemcee_thin

        if self.engine__.__name__ == 'dynesty':
            self.plot_posteriors['chain_alpha'] = 1.0
            for pi in self.plot_all_list:
                if pi['name'] in ['plot_posteriors', 'plot_histograms']:
                    pi['temps'] = np.arange(1)

                if pi['name'] in ['plot_betas',
                                  'plot_rates',
                                  'plot_beta_density']:
                    pi['plot'] = False

                if pi['name'] == 'plot_trace':
                    pi['temps'] = 0
                    pi['burnin'] = 0
                    pi['thin'] = 1

                if pi['name'] == 'plot_corner_dfm':
                    pi['temps'] = 0
                    pi['burnin'] = 0
                    pi['thin'] = 1        
            

class emp_stats(object):
    def _init_criteria(self):
        self._crit_dict = {'chi2':self.foobarmin,
                           'chi2_red':self.foobarmin,
                           'AIC':self.foobarmin,
                           'BIC':self.foobarmin,
                           'DIC':self.foobarmin,
                           'HQIC':self.foobarmin,
                           'RMSE':self.foobarmin,
                           'post_max':self.foobarmax,
                           'like_max':self.foobarmax,
                           'BayesFactor':self.foobarmax,
                           'Evidence':self.foobarmax,
                           'Pass':self.foobarpass}

        self._crit_tolerance = 5
        self._crit_current = 'BIC'
        self._crit_compare_f = self.foobarmin
        self._crit_msg = ''

    def set_comparison_criteria(self, val):
        if val in [*self._crit_dict]:
            self._crit_current = val
            self._crit_compare_f = self._crit_dict[val]

        self.logger(f'Comparison Criteria set to {val}')
        

    def set_tolerance(self, val):
        self._crit_tolerance = val
        self.logger(f'Comparison Criteria Tolerance set to {val}')

    def foobarmin(self, new, old):
        new_d = np.round(new, 3)  # new
        old_d = np.round(old, 3)  # old

        self.logger(f'\n(Past {self._crit_current}) - (Present {self._crit_current}) > 5', c='blue')
        self._crit_msg = f'{old_d} - {new_d} > {self._crit_tolerance}'

        return old - new > self._crit_tolerance

    def foobarmax(self, new, old):
        new_d = np.round(new, 3)
        old_d = np.round(old, 3)

        self.logger(f'\npresent {self._crit_current} - past {self._crit_current} > 5', c='blue')
        self._crit_msg = f'{new_d} - {old_d} > {self._crit_tolerance}'

        return new - old > self._crit_tolerance

    def foobarpass(self, new, old):
        self._crit_msg = 'Criteria set to PASS'
        return True

    def criteria_compare(self, new, old):
        return self._crit_compare_f(new, old)

    def _stat_holder_update(self):
        self.stats_old_like_max = self.like_max
        self.stats_old_post_max = self.post_max
        self.stats_old_chi2 = self.chi2
        self.stats_old_AIC = self.AIC
        self.stats_old_BIC = self.BIC
        self.stats_old_DIC = self.DIC
        self.stats_old_HQIC = self.HQIC
        self.stats_old_RMSE = self.RMSE
        self.stats_old_RMSi = self.RMSi
        self.stats_old_Weights = self.Weights
        self.stats_old_BayesFactor = self.BayesFactor
        self.stats_old_Evidence = self.evidence[0]

    def _stats_calculate_statistics(self, residuals=None, err2=None):
        self.am_diagnostics = {}
        if self.switch_AM:
            self.am_diagnostics = self.temp_am_components_func(
                self.ajuste, return_diagnostics=True)
        self.chi2 = float(sum(source['chi2'] for source in self.am_diagnostics.values()))
        self.likelihood_components = {
            name: float(source['loglike']) for name, source in self.am_diagnostics.items()}
        if residuals is not None:
            self.chi2 += float(np.sum(residuals**2 / err2))
            self.RMSE = float(np.sqrt(np.mean(residuals**2)))
            flags = self.my_data['Flag'].values
            self.RMSi = [float(np.sqrt(np.mean(residuals[flags == i + 1]**2)))
                         for i in range(self.nins__)]
            weights = np.asarray([np.sum(flags == i + 1) / self.RMSi[i]**2
                                  if self.RMSi[i] > 0 else 0.0 for i in range(self.nins__)])
            self.Total_Weight = float(weights.sum())
            self.Weights = weights / self.Total_Weight if self.Total_Weight else weights
        else:
            # RV RMS diagnostics have no single physical unit across the
            # catalogue position/parallax/proper-motion residual dimensions.
            self.RMSE = np.nan
            self.RMSi, self.Weights = [], np.empty(0)
            self.Total_Weight = 0.0
        self.dof = self.model.ndata - self.model.ndim__
        self.chi2_red = self.chi2 / self.dof if self.dof > 0 else np.nan

        self.AIC = 2 * self.model.ndim__ - 2 * self.like_max
        self.BIC = np.log(self.model.ndata) * self.model.ndim__ - 2 * self.like_max

        self.DIC = -2 * self.temp_like_func(self.fit_mean) + self.dic_aux

        self.Evidence = self.evidence[0]
        self.post_true = self.post_max - self.Evidence
        self.BayesFactor = np.nan if self._joint_settings else self.like_max - self.Evidence

        self.HQIC = (2 * self.model.ndim__ * np.log(np.log(self.model.ndata)) - 2 * self.like_max
                     if self.model.ndata > 1 else np.nan)


class model_manager(object):
    def add_keplerian(self):  # sourcery skip: remove-pass-body
        code = planet_parameterisation(self.keplerian_parameterisation, self.kplanets__ + 1)
        if self._joint_settings and self.use_c:
            raise ValueError('Joint Gaia DR4 modelling requires use_c=False')
        self.kplanets__ += 1
        if self.switch_inclination:
            kb = AstrometryKeplerianBlock(code,
                                          self.kplanets__,
                                          self.use_c)
            if self._joint_settings:
                kb.math_display_ = r'K ⋅ [cos(ν + ω) + e ⋅ cos(ω)] with a shared primary reflex orbit'

        else:
            kb = KeplerianBlock(code,
                                self.kplanets__,
                                self.use_c)


        prargs = [self.eccentricity_limits, self.eccentricity_prargs]
        kw = {'prargs':prargs, 'dynamics':self.switch_dynamics,
              'kplan':self.kplanets__, 'starmass':self.starmass,
              'starmass_err':self.starmass_err,
              'dynamics_already_included':self.dynamics_already_included,
              'orbital_limits': self.astrometry_orbit_limits,
              'conditions': self.conds}
        
        # I like to insert in a specific position :s
        #self._limits_append_block(kb, kwargs=kw)
        
        self.SmartSetter(kb, **kw)  # sets limits and returns <extra_priors>
        self.blocks__.insert((self.kplanets__ - 1), kb)
        self.logger._add_block_message(kb.type_, kb.name_)


    def add_offset(self):
        ib = OffsetBlock(self.nins__)
        self._limits_append_block(ib)


    def add_jitter(self):
        ib = JitterBlock(self.nins__)
        jitter_args = [self.jitter_limits, self.jitter_prargs]
        self._limits_append_block(ib, args=jitter_args)


    def add_moav(self):
        ib = MOAVBlock(self.nins__, self.moav)
        
        self._limits_append_block(ib)

    def add_sai(self):
        if self.switch_SA_pro:
            self.cornum_signals = 1
            self.cornum_pro = 1

            ib = SAIPROBlock(self.cornum_signals, self.cornum_pro)
            ib.cornum_pro = self.cornum_pro
            self._limits_append_block(ib)
        else:    
            ib = SAIBlock(self.nins__, sa=self.cornums)
            ib.cornums = self.cornums
            self._limits_append_block(ib)


    def add_acceleration(self):
        ab = AccelerationBlock(self.acceleration, accel_unit=self.accel_unit)
        self._limits_append_block(ab)


    def add_sinusoid(self):
        sb = SinusoidBlock(self.sinusoid)
        self._limits_append_block(sb)

    def add_magnetic_cycle(self):
        sb = MagneticCycleBlock(self.magnetic_cycle)
        self._limits_append_block(sb)


    def add_celerite(self):
        kw = self.my_kernel
        ib = CeleriteBlock(nins=self.nins__, my_kernel=kw)
        
        self.SmartSetter(ib, *[], **kw)
        self.blocks__.append(ib)
        self.logger._add_block_message(ib.type_, ib.name_)



    def add_jitter_am(self):
        sources = []
        if 'HIPP2' in self.data_AM['iad_sources']:
            sources.append('HIPP2')
        if self.data_AM['catalog_sources']:
            sources.append('CATALOGUES')
        if 'GDR4' in self.data_AM['iad_sources']:
            sources.append('GDR4')
        ib = AstrometryJitterBlock(sources=sources)
        self._limits_append_block(ib)


    def add_offset_am(self):
        # TODO proper offset args
        ib = AstrometryOffsetBlock(5)
        self._limits_append_block(ib)


    def _limits_append_block(self, block, args=None, kwargs=None):
        if args is None:
            args = []
        if kwargs is None:
            kwargs = {}
        self.SmartSetter(block, *args, **kwargs)
        self.blocks__.append(block)
        self.logger._add_block_message(block.type_, block.name_)


class emp_counsil(object):
    def postprocess(self):
        started = time.perf_counter()
        self.postprocess_timings = {}
        self._postprocess_clock = []
        self._post_cache = {}
        self._mean_log_likes = None
        try:
            with stage(self, 'setup'):
                self._postprocess_setup()
            with stage(self, 'samples_and_filter'):
                self._postprocess_set_samples()
            with stage(self, 'fit_summaries'):
                self._get_fit()
            with stage(self, 'statistics'):
                self._calculate_statistics()
                self._set_p_values()
            with stage(self, 'derived_parameters'):
                self._set_additional_parameters()
            with stage(self, 'posterior_fits'):
                self._set_posteriors()
            with stage(self, 'logs_and_tables'):
                self._print_posteriors()
                self._print_postproc_log()
                self._save_chain_summary()
                self._save_latex()
            if self.pre_analysis:
                with stage(self, 'activity'):
                    self._activity_postprocess()
            if self._joint_settings:
                with stage(self, 'joint_report'):
                    report = self.joint_astrometry_report(self.ajuste)
                    with open(Path(self.saveplace) / 'restore' / 'joint_astrometry.json', 'w') as stream:
                        json.dump(report, stream, indent=2, default=_report_value)
                    for dataset, value in report['log_likelihood'].items():
                        self.logger(f'{dataset} log likelihood = {value:.6f}')
            if getattr(self, 'result_storage', 'none') != 'none':
                with stage(self, 'snapshot'):
                    self.save_results()
        finally:
            del self._post_cache, self._postprocess_clock
        self.time_postprocess = time.perf_counter() - started
        with (Path(self.saveplace) / 'restore/postprocess_timings.json').open('w') as stream:
            json.dump(dict(total_wall_s=self.time_postprocess,
                           scratch=getattr(self, '_scratch_directory', None) is not None,
                           stages=self.postprocess_timings), stream, indent=2)
        if getattr(self, '_cloak_managed_run', False):
            from .cloak.run_lifecycle import finish_cloak_run
            finish_cloak_run(self)


    def _postprocess_setup(self):
        getattr(self, f'_postprocess_setup_{self.engine__.__name__}')()
    

    def _postprocess_setup_reddemcee(self):
        from emcee.autocorr import AutocorrError
        from reddemcee import PTSampler

        from reddemcee.hdf import PTHDFBackend
        # CLOAK can remove its files during postprocess and must keep the
        # returned samples usable. Custom adapters retain their own API.
        backend = getattr(self.sampler, 'backend', None)
        if (isinstance(self.sampler, PTSampler) and isinstance(backend, PTHDFBackend)
                and getattr(self, 'run_config', {}).get('stream_postprocess', True)
                and not getattr(self, '_cloak_managed_run', False)):
            options = dict(discard=self.reddemcee_discard, thin=self.reddemcee_thin)
            self.autocorr_time = []
            workers = min(getattr(self, 'engine_config', {}).get('vectorise_workers') or 1, 4)
            for t, part in enumerate(backend):
                with stage(self, 'chain_read'):
                    chain = part.get_chain(**options)
                with stage(self, 'autocorrelation'):
                    self.autocorr_time.append(ensemble_autocorr_time(
                        chain, self.reddemcee_thin, workers=workers))
                if t == 0:
                    self._cold_chain = chain.reshape(-1, chain.shape[-1])
                del chain
            self.autocorr_time_warn = False
            return

        if isinstance(self.sampler, PTSampler):
            # Retain the walker axis for diagnostics before flattening the same
            # data for reporting. Do this before any posterior-based filtering.
            chain = self.sampler.get_chain(discard=self.reddemcee_discard,
                                           thin=self.reddemcee_thin)
            self.autocorr_time = [ensemble_autocorr_time(t, self.reddemcee_thin)
                                  for t in chain]
            self.autocorr_time_warn = False
            self._retained_chain = chain.reshape(len(chain), -1, chain.shape[-1])
            return

        # Keep the diagnostic contract of custom sampler adapters.
        try:
            self.autocorr_time = self.sampler.get_autocorr_time(discard=self.reddemcee_discard,
                                                                thin=self.reddemcee_thin,
                                                                quiet=True,)
            self.autocorr_time_warn = False
        except AutocorrError:
            self.autocorr_time_warn = True
            self.autocorr_time = self.sampler.get_autocorr_time(discard=self.reddemcee_discard,
                                                                thin=self.reddemcee_thin,
                                                                quiet=True,
                                                                tol=0,)
        

    def _postprocess_setup_dynesty(self):
        """Dynesty results need no backend-specific setup before extraction."""
        return None


    def _postprocess_set_samples(self):
        getattr(self, f'_postprocess_set_samples_{self.engine__.__name__}')()
        

    def _postprocess_set_samples_reddemcee(self):
        ntemps = self.sampler_setup.ntemps
        self.reddemcee_dict = {'discard':self.reddemcee_discard,
                               'thin':self.reddemcee_thin,
                               'flat':True}

        cold = vars(self).pop('_cold_chain', None)
        if cold is None:
            self._eager_reddemcee_samples(ntemps)
        cache = getattr(self, '_post_cache', None) if cold is not None else None
        if self.switch_evidence:
            with stage(self, 'evidence'):
                if cache is not None and hasattr(self.sampler.backend, 'capture'):
                    # Catch the native estimator's raw production likelihoods,
                    # without changing its input selection or numerical method.
                    with self.sampler.backend.capture(self, cache):
                        self.evidence = self._estimate_evidence()
                else:
                    self.evidence = self._estimate_evidence()
        if cold is not None:
            from .posterior_samples import read_temperatures
            if cache is not None and self.result_storage == 'auto' and self.cherry['cherry']:
                cache['snapshot_walkers'] = self.sampler_setup.nwalkers
            self.chain, self.likes, self.posts = read_temperatures(
                self.sampler.backend, cold, self.reddemcee_dict, self.cherry, cache=cache, sim=self)
            if cache is not None:
                self._mean_log_likes = cache.pop('means', None)
                if self.result_storage in ('light', 'none') or not self.report_config.get('diagnostics', True):
                    cache.pop('production', None)

        self.best_loc_post = np.argmax(self.posts[0])
        self.best_loc_like = np.argmax(self.likes[0])

    def _eager_reddemcee_samples(self, ntemps):
        raw_chain0 = vars(self).pop('_retained_chain', None)
        if raw_chain0 is None:
            raw_chain0 = self.sampler.get_chain(**self.reddemcee_dict)
        raw_likes0 = self.sampler.get_log_like(**self.reddemcee_dict)
        raw_posts0 = self.sampler.get_log_prob(**self.reddemcee_dict)

        if self.cherry['cherry']:
            self.chain = np.empty(ntemps, dtype=object)
            self.likes = np.empty(ntemps, dtype=object)
            self.posts = np.empty(ntemps, dtype=object)

            for t in range(ntemps):
                if self.cherry['median']:
                    mask = raw_posts0[t] > np.median(raw_posts0[t])
                elif self.cherry['diff']:
                    mask = np.max(raw_posts0[t]) - raw_posts0[t] <= self.cherry['diff']

                self.chain[t] = raw_chain0[t][mask]
                self.likes[t] = raw_likes0[t][mask]
                self.posts[t] = raw_posts0[t][mask]

        else:
            self.chain = raw_chain0
            self.likes = raw_likes0
            self.posts = raw_posts0

    def _estimate_evidence(self):
        attempts = (
            (self.evidence_method, {}, self.evidence_method),
            ('ti', {}, 'TI+'),
            ('ti', {'pchip': False}, 'classic TI'),
        )
        for index, (method, options, label) in enumerate(attempts):
            final = index == len(attempts) - 1
            try:
                estimate = getattr(self.sampler, f'get_evidence_{method}')(
                    discard=self.reddemcee_discard, **options)
            except (AttributeError, ValueError, RuntimeError, IndexError,
                    FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError):
                if final:
                    raise
            else:
                if estimate[0] != -np.inf or final:
                    self._evidence_estimator = label
                    return estimate[0], estimate[1]
            fallback = attempts[index + 1][2]
            print(f'Are you running a short chain? Evidence with {label} failed! '
                  f'Trying fallback to {fallback}.')


    def _postprocess_set_samples_dynesty(self):
        if self.switch_evidence:
            self.evidence = (self.sampler['logz'][-1], self.sampler['logzerr'][-1])

        if self._joint_settings:
            from dynesty.utils import resample_equal
            weights = np.exp(self.sampler.logwt - self.sampler.logz[-1])
            indices = resample_equal(np.arange(weights.size), weights / weights.sum(),
                                     rstate=np.random.default_rng(0))
            self.chain = [self.sampler.samples[indices]]
            self.likes = [self.sampler.logl[indices]]
            self.posts = [self.likes[0] + np.array([
                self._temp_model_module.log_prior(theta) for theta in self.chain[0]])]
            self.best_loc_post = np.argmax(self.posts[0])
            self.best_loc_like = np.argmax(self.likes[0])
            return
        self.chain = [self.sampler['samples']]
        self.likes = [self.sampler['logl']]
        self.posts = [self.sampler['logl'] - self.evidence[0]]

        self.best_loc_post = -1
        self.best_loc_like = -1

    def _get_fit(self):
        getattr(self, f'_get_fit_{self.engine__.__name__}')()


    def _summarize_fit(self, intervals=None):
        self.post_max = self.posts[0][self.best_loc_post]
        self.like_max = self.likes[0][self.best_loc_like if self._joint_settings else self.best_loc_post]
        self.prior_max_post = self.post_max - self.likes[0][self.best_loc_post]

        self.sigmas = np.std(self.chain[0], axis=0)

        self.fit_max = self.chain[0][self.best_loc_post].copy()
        self.fit_mean = np.mean(self.chain[0], axis=0)
        if intervals is None:
            self.fit_median, intervals, self.fit_q16_q84, self.fit_hdi68 = median_and_intervals(
                self.chain[0], CONFIDENCE_MASSES, report_bounds=True)
        else:
            # Non-joint dynesty samples here are not equal-weight posterior draws.
            self.fit_q16_q84 = self.fit_hdi68 = None
            self.fit_median = np.median(self.chain[0], axis=0)
        for level, (low, high) in enumerate(intervals, 1):
            setattr(self, f'fit_low{level}', low)
            setattr(self, f'fit_high{level}', high)


        self.fit_maxlike = self.chain[0][self.best_loc_like].copy()

        if self.use_fit == 'max_post':
            self.ajuste = self.fit_max
        elif self.use_fit == 'max_like':
            self.ajuste = self.fit_maxlike
        elif self.use_fit == 'mean':
            self.ajuste = self.fit_mean
        elif self.use_fit == 'median':
            self.ajuste = self.fit_median
        else:
            self.logger(f'Input error in use_fit = {self.use_fit}')
            self.ajuste = self.fit_max

    def _get_fit_reddemcee(self):
        self._summarize_fit()


    def _get_fit_dynesty(self):
        if self._joint_settings:
            self._summarize_fit()
            return
        from dynesty.utils import quantile

        samples = self.sampler.samples
        weights = np.exp(self.sampler.logwt - self.sampler.logz[-1])
        weights /= np.sum(weights)
        quantiles = np.array([
            quantile(samples[:, index], [0.16, 0.84, 0.1, 0.9, 0.05, 0.95], weights)
            for index in range(samples.shape[1])])
        intervals = [(quantiles[:, index], quantiles[:, index + 1])
                     for index in range(0, 6, 2)]
        self._summarize_fit(intervals)


    def _calculate_statistics(self):
        self.dic_aux = np.var(-2 * self.likes[0])
        residuals, err2 = None, None
        gp_chi2 = None
        if self.switch_RV:
            ymod, err2 = self.temp_model_func(self.ajuste)
            residuals = self.my_data['RV'].values - ymod
            self._result_rv = (ymod, residuals, err2)
            if self._joint_settings and self.switch_celerite:
                module = self._temp_model_module
                gp_mean, _ = module.my_model_support(self.ajuste)
                gp_residual = self.my_data['RV'].to_numpy() - gp_mean
                gp_chi2 = float(gp_residual @ module.gp_.apply_inverse(gp_residual))

            res_table = self.my_data.to_numpy(copy=True).T
            res_table[1] = residuals

            np.savetxt(f'{self.saveplace}/restore/residuals.dat',
                        res_table)

        self._stats_calculate_statistics(residuals, err2)
        if gp_chi2 is not None:
            self.chi2 += gp_chi2 - np.sum(residuals**2 / err2)
            self.chi2_red = self.chi2 / self.dof if self.dof > 0 else np.nan
        if self._joint_settings:
            self.likelihood_components['RV'] = float(self._temp_model_module.loglike_RV(self.ajuste))


    def _set_p_values(self):
        for b in self.blocks__:
            for p in b[b.C_]:
                self._update_p_free(p)
            
            for p in b[b.A_]:
                self._update_p_fixed(p)


    def _set_additional_parameters(self):
        # TODO clean this up, looks awful
        # probably use get_PAE method from model
        self.sma = []
        self.mm = []

        self.sma_sig = []
        self.mm_sig = []

        #extra_names = []
        extra_chains = []

        # Get extra chains

        ch0 = self.chain[0]
        n_samp = len(ch0)
        ch0_T = ch0.T  # shape: (n_params, n_samp)
        # Keep mass uncertainty independent of walker initialization and proposals.
        seed = self.engine_config.get('seed')
        mass_rng = np.random if seed is None else np.random.default_rng([seed, 1])
        stellar_mass_samples = self.starmass
        if self._joint_settings and self.starmass and self.starmass_err:
            logarithmic_sigma = np.sqrt(np.log1p((self.starmass_err / self.starmass) ** 2))
            logarithmic_mean = np.log(self.starmass) - 0.5 * logarithmic_sigma ** 2
            stellar_mass_samples = mass_rng.lognormal(logarithmic_mean, logarithmic_sigma, n_samp)

        def _param_vector_for_block(block):
            """Return the per-block sampled/fixed parameters in the legacy index layout."""
            n_base = 5
            n_ast = 2 if block.astrometry_bool else 0
            vec = [None] * (n_base + n_ast)

            # Sampled params (from chain)
            for p in block[block.C_]:
                vec[p.C_] = ch0_T[p.cpointer]

            # Fixed/analytic params
            for p in block[block.A_]:
                vec[p.A_] = np.full(n_samp, p.value, dtype=float)

            return vec

        def _append_extra(chains):
            """Append one or many chains to `extra_chains`."""
            if chains is None:
                return
            if isinstance(chains, (list, tuple)):
                extra_chains.extend(chains)
            else:
                extra_chains.append(chains)

        # Retrieve Planet Signatures
        for b in self.model:
            if b.type_ != 'Keplerian':
                continue

            vec = _param_vector_for_block(b)

            # Convenience: inclination chain is always the penultimate element when astrometry is on
            inc0 = inc_ = None
            # These are the three things we ultimately need for cps:
            per0 = A0 = ecc0 = None
            per_ = A_ = ecc_ = None

            if b.astrometry_bool:
                # Convention in this codebase: inclination, Omega are the last two values
                vals = b.get_attr("value")
                inc0 = vals[-2]
                inc_ = vec[-2]

            # Handle parameterisation
            par = b.parameterisation

            if par in (0, 5):
                # Direct: (P, K, phase, e, ω [, i, Ω])
                if b.astrometry_bool:
                    per0, A0, _, ecc0, _, _, _ = b.get_attr("value")
                    per_, A_, _, ecc_, _, _, _ = vec
                else:
                    per0, A0, _, ecc0, _ = b.get_attr("value")
                    per_, A_, _, ecc_, _ = vec

            elif par == 1:
                # (P, K, phase, S, C) with S,C -> e,ω
                per0, A0, _, S0, C0 = b.get_attr("value")[:5]
                per_, A_, _, S_, C_ = vec[:5]

                ecc0, _ = delinearize(S0, C0)
                ecc_, w_ = adelinearize(S_, C_)

                _append_extra([ecc_, w_])  # Eccentricity, Longitude_Periastron

            elif par == 2:
                # (logP, As, Ac, S, C) with:
                #   P = exp(logP)
                #   (As,Ac) -> (K, phase)
                #   (S,C)   -> (e, ω)
                P0, As0, Ac0, S0, C0 = b.get_attr("value")[:5]
                P_, As_, Ac_, S_, C_ = vec[:5]

                per0 = np.exp(P0)
                per_ = np.exp(P_)

                A0, _ = delinearize(As0, Ac0)
                ecc0, _ = delinearize(S0, C0)

                A_, phase_ = adelinearize(As_, Ac_)
                ecc_, w_ = adelinearize(S_, C_)

                _append_extra([per_, A_, phase_, ecc_, w_])  # Period, Amplitude, Phase, e, ω

            elif par == 3:
                # (P, K, t0, e, ω)
                per0, A0, _, ecc0, _ = b.get_attr("value")[:5]
                per_, A_, _, ecc_, _ = vec[:5]

            elif par == 4:
                # (P, K, t0, S, C) with S,C -> e,ω
                per0, A0, _, S0, C0 = b.get_attr("value")[:5]
                per_, A_, _, S_, C_ = vec[:5]

                ecc0, _ = delinearize(S0, C0)
                ecc_, w_ = adelinearize(S_, C_)

                _append_extra([ecc_, w_])  # e, ω

            elif par == 6:
                # (logP, K, phase, e, ω) with P = exp(logP)
                logP0, A0, _, ecc0, _ = b.get_attr("value")[:5]
                logP_, A_, _, ecc_, _ = vec[:5]

                per0 = np.exp(logP0)
                per_ = np.exp(logP_)

                _append_extra([per_])  # Period

            elif par == 7:
                # (logP, K, phase, S, C) with P=exp(logP) and S,C -> e,ω
                P0, A0, _, S0, C0 = b.get_attr("value")[:5]
                P_, A_, _, S_, C_ = vec[:5]

                per0 = np.exp(P0)
                per_ = np.exp(P_)

                ecc0, _ = delinearize(S0, C0)
                ecc_, w_ = adelinearize(S_, C_)

                _append_extra([per_, ecc_, w_])  # Period, e, ω


            if self.starmass:
                if self._joint_settings:
                    sma0, mm0 = companion_mass_and_axis(per0, A0, ecc0, inc0, self.starmass)
                    sma_, mm_ = companion_mass_and_axis(per_, A_, ecc_, inc_, stellar_mass_samples)
                else:
                    sma0, mm0 = cps(per0, A0, ecc0, self.starmass)
                    sma_, mm_ = cps(per_, A_, ecc_, self.starmass, self.starmass_err, rng=mass_rng)
                    if b.astrometry_bool and inc0 is not None:
                        mm0 = mm0 / np.sin(inc0)
                        mm_ = mm_ / np.sin(inc_)
                if b.astrometry_bool and inc0 is not None:
                    for parameter in b.additional_parameters:
                        if parameter.name.startswith('Minimum Mass '):
                            parameter.name = parameter.name.replace('Minimum ', '', 1)

                # Store summaries (now consistent with names)
                self.sma.append(sma0)
                self.mm.append(mm0)
                self.sma_sig.append(float(np.std(sma_)))
                self.mm_sig.append(float(np.std(mm_)))

                # And expose full posteriors as additional-parameter chains
                _append_extra([sma_, mm_])  # Semi-Major Axis, Minimum/True Mass

        jj = 0
        for b in self.model:
            for p in b.additional_parameters:
                if p.has_posterior:
                    ch = extra_chains[jj]
                    self._update_p_extra(p, ch)
                    jj += 1

        self.extra_chains = extra_chains


    def _update_p_free(self, p):
        index = p.cpointer
        summary = {
            'value_max': self.fit_max[index],
            'value_mean': self.fit_mean[index],
            'value_median': self.fit_median[index],
            'value_max_lk': self.fit_maxlike[index],
            'q16_q84': None if self.fit_q16_q84 is None else self.fit_q16_q84[:, index],
            'hdi68': None if self.fit_hdi68 is None else self.fit_hdi68[:, index],
        }
        for level in range(1, len(CONFIDENCE_MASSES) + 1):
            summary[f'value_low{level}'] = getattr(self, f'fit_low{level}')[index]
            summary[f'value_high{level}'] = getattr(self, f'fit_high{level}')[index]
        assign_parameter_summary(p, self.ajuste[index], self.sigmas[index], summary)


    def _update_p_fixed(self, p):
        p.sigma = np.nan
        p.value_max = p.value
        p.value_mean = p.value
        p.value_median = p.value

        p.value_max_lk = p.value

        p.value_low1, p.value_high1 = np.nan, np.nan
        p.value_low2, p.value_high2 = np.nan, np.nan
        p.value_low3, p.value_high3 = np.nan, np.nan
        p.value_range = [np.nan, np.nan]


    def _update_p_extra(self, p, ch):
        medians, intervals, quantiles, hdi = median_and_intervals(
            ch[:, None], CONFIDENCE_MASSES, report_bounds=True)
        summary = {
            'value_max': ch[self.best_loc_post],
            'value_mean': np.mean(ch),
            'value_median': medians[0],
            'value_max_lk': ch[self.best_loc_like],
            'q16_q84': quantiles[:, 0],
            'hdi68': hdi[:, 0],
        }
        for level, (low, high) in enumerate(intervals[:, :, 0], 1):
            summary[f'value_low{level}'] = low
            summary[f'value_high{level}'] = high
        assign_parameter_summary(p, ch[self.best_loc_post], np.std(ch), summary)


    def _set_posteriors(self):
        if self.posterior_fit_method == 'GM' and self.gaussian_mixtures_fit:
            self._set_gaussian_mixtures(self.chain[0], self.extra_chains)
            for block in self.blocks__:
                parameters = list(block[block.C_])
                parameters.extend(parameter for parameter in block.additional_parameters
                                  if parameter.has_posterior)
                for parameter in parameters:
                    parameter.posterior = parameter.GM_parameter
                    display = format_mixture_posterior(parameter.GM_parameter)
                    if display is None:
                        print('Something really weird is going on! Error 110.')
                    else:
                        parameter.display_posterior = display
                for parameter in block[block.A_]:
                    parameter.posterior = parameter.GM_parameter
                    parameter.display_posterior = '~𝛿 (x - {p.value})'


    def _set_gaussian_mixtures(self, cold_chain, extra_chains):
        time_gm_init = time.time()
        seed = self.engine_config.get('seed')
        # sklearn accepts RandomState, not Generator. Share this private stream
        # across fits without changing NumPy's global state.
        random_state = None if seed is None else np.random.RandomState([seed, 2])
        estimator = GM_Estimator(random_state=random_state)
        self.logger('Calculating Gaussian Mixtures', center=True, c='green', save=False)

        pbartot = np.sum([b.ndim_ + len(b.additional_parameters) for b in self.model])
        pbar = tqdm(total=pbartot)
        
        for b in self.blocks__:
            for p in b[b.C_]:
                p.GM_parameter = estimator.estimate(cold_chain[:, p.cpointer], p.name, p.unit)
                pbar.update(1)
            for p in b[b.A_]:
                p.GM_parameter = p.value
                
        # ADDITIONAL PARAMETERS
        jj = 0
        for b in self.model:
            for p in b.additional_parameters:
                if p.has_posterior:
                    ch = extra_chains[jj]
                    p.GM_parameter = estimator.estimate(ch, p.display_name, p.unit)
                    jj += 1
                    pbar.update(1)

        pbar.close()
        self.time_calc_gm = time.time() - time_gm_init


    def _print_posteriors(self):
        self.debug(f'postprocess() : PRINT POSTERIORS | {time.time()-self.time_init}')
        self.logger._add_subtitle('Best Fit', postprocess=True)

        titles = ['Parameter', 'Value(max)', 'Range(±σ)', 'Prior', 'Limits']
        formatters = {'value_max': lambda col: np.round(col, self.rounder_display),
                      'value_range': lambda col: np.round(col, self.rounder_display),
                      'limits': lambda col: np.round(col, self.rounder_display)}

        attrs = ['name', 'value_max', 'value_range', 'display_prior', 'limits']
        per_block_rows = []
        for b in self.model:
            to_tab0 = b.get_attr(attrs)
            cols_str = []

            if len(b.additional_parameters):
                mask = [x.has_posterior for x in b.additional_parameters]
                for p in np.array(b.additional_parameters)[mask]:
                    p.display_prior = ''
                    for j in range(len(attrs)):
                        to_tab0[j] += [getattr(p, attrs[j])]

            to_tab0[2] = (np.array(to_tab0[2]).T - np.array(to_tab0[1])).T

            for a, col in zip(attrs, to_tab0):
                f = formatters.get(a, None)
                if f is not None:
                    col = f(col)
                cols_str.append([self.logger.stringify(v, round_ndigits=self.rounder_display) for v in col])
            rows = list(zip(*cols_str))
            per_block_rows.append(rows)

        # Column widths across all blocks (and header titles)
        ncol = len(attrs)
        widths = [len(titles[j]) for j in range(ncol)]
        for rows in per_block_rows:
            for row in rows:
                for j, cell in enumerate(row):
                    widths[j] = max(widths[j], len(cell))


        def pad_headers(hdrs):
            return [f"{h:<{widths[j]}}" for j, h in enumerate(hdrs)]

        blank_headers = [""] * ncol

        # --- Print ---
        first = True
        for rows in per_block_rows:
            hdrs = titles if first else blank_headers

            self.logger(tabulate(rows, headers=pad_headers(hdrs)))
            first = False



    def _print_postproc_log(self):
        self._print_1_basic_info()

        self._print_2_run_info()

        self._print_3_statistics()


    def _print_1_basic_info(self):
        self.logger._add_subtitle('Run Info', double=True, postprocess=True)
        # LOGGER
        if self.engine__.__name__ == 'reddemcee':
            setup_info = 'Temps, Walkers, Sweeps, Steps  : '
            setup_info2 = str(self.engine_config['setup'])
            size_info = ([self.chain.sample_count(t) for t in range(len(self.chain))]
                         if hasattr(self.chain, 'sample_count') else [len(c) for c in self.chain])
        elif self.engine__.__name__ == 'dynesty':
            setup_info = 'Live Points                       : '
            setup_info2 = list(self.sampler['batch_nlive'])
            size_info = self.sampler['niter']

        tabh_1 = ['Info                             ', 'Value                       ']
        tab_1 =    [['Star Name                      : ', self.starname],
                    ['The sample sizes are           : ', size_info],
                    [setup_info, setup_info2],
                    ['Model used is                  : ', str(self.model)],
                    ['N data                         : ', self.model.ndata],
                    ['t0 epoch is                    : ', self.my_data_common_t],
                    ['Number of Dimensions           : ', self.model.ndim__],
                    ['Degrees of Freedom             : ', self.dof]
                    ]

        self.logger.line()

        self.logger(tabulate(tab_1, headers=tabh_1))
        self.logger._add_subtitle('----------------------------------------', center=False)


    def _print_2_run_info(self):
        if self.engine__.__name__ != 'reddemcee':
            return
        adapt_ts = self.engine_config['adapt_tau']
        adapt_ra = self.engine_config['adapt_nu']
        adapt_sc = self.engine_config['adapt_mode']

        # TODO acceptance fraction with discard!!
        discard0 = self.reddemcee_discard
        nsteps0 = self.sampler_setup.nsteps

        mean_af = np.mean(self.sampler.acceptance_fraction, axis=1)

        self.logger('\nDecay Timescale, Rate, Scheme   :   ' + f'{adapt_ts}, {adapt_ra}, {adapt_sc}', save_extra_n=True)
        self.logger('\nBeta Detail                     :   ' + '[' + ', '.join('{:.4}'.format(x) for x in self.sampler.betas) + ']', save_extra_n=True)
        if getattr(self, '_mean_log_likes', None) is None:
            with stage(self, 'mean_log_likes'):
                self._mean_log_likes = np.array([np.mean(row) for row in self.likes])
        self.logger('\nMean Logl Detail                :   ' + '[' + ', '.join('{:.3f}'.format(x) for x in self._mean_log_likes) + ']', save_extra_n=True)
        self.logger('\nMean Acceptance Fraction        :   ' + '[' + ', '.join('{:.3f}'.format(x) for x in mean_af) + ']', save_extra_n=True)
        self.logger('\nAutocorrelation Time            :   ' + '[' + ', '.join('{:.3f}'.format(x) for x in self.autocorr_time[0]) + ']', save_extra_n=True)

        if self.engine_config['tsw_history']:
            mean_tsw = np.mean(self.sampler.get_tsw(discard=discard0//nsteps0), axis=0)
            self.logger('\nTemperature Swap Rate           :   ' + '[' + ', '.join('{:.3f}'.format(x) for x in mean_tsw) + ']', save_extra_n=True)
        if self.engine_config['smd_history']:
            mean_smd = np.mean(self.sampler.get_smd(discard=discard0//nsteps0), axis=0)
            self.logger('\nMean Swap Distance              :   ' + '[' + ', '.join('{:.3f}'.format(x) for x in mean_smd) + ']', save_extra_n=True)
            

    def _print_3_statistics(self):
        attributes = list(CONSOLE_STATISTICS)
        if self.switch_evidence:
            attributes.insert(0, 'evidence')
        if not self._joint_settings:
            attributes.append('BayesFactor')
        rows = statistic_rows(self, attributes)
        self.logger._add_subtitle('Statistical Details', double=True, postprocess=True)
        self.logger(tabulate(rows, headers=['Statistic                 ', 'Value']))
        self.logger.dline()


    def _save_log(self):
        if self.save_log:
            self.logger.saveto(self.saveplace,
                               name=f"_{self.saveplace_run.split('_')[-1]}_{self.starname}")


    def _save_simple_log(self):
        if not self.save_log_simple:
            return

        self._save_simple_stats()

        self._save_simple_fit()


    def _save_simple_stats(self):
        rows = statistic_rows(self, DATA_STATISTICS, output='data')
        np.savetxt(f'{self.saveplace}/tables/stats.dat', rows,
                   fmt='%s', delimiter='\t')
        latex_rows = statistic_rows(self, LATEX_STATISTICS, output='latex')
        columns = adjust_table_tex([np.array(column) for column in zip(*latex_rows)], rounder=12)
        frame = pd.DataFrame(np.array(columns).T, columns=['Stat', 'Value'])
        with open(f'{self.saveplace}/tables/stats.tex', 'w') as stream:
            stream.write(frame.to_latex(index=False, escape=False))


    def _save_simple_fit(self):
        simple_log = np.array(self.model.get_attr_param('name', flat=True))
        simple_log = np.vstack([simple_log,
                                ['{:.3f}'.format(x) for x in np.array(self.model.get_attr_param('value', flat=True))]
                                ])

        np.savetxt(f'{self.saveplace}/best_fit.dat', simple_log.T, fmt='%s', delimiter='\t')


    def _save_chain_summary(self):
        ordinary = list(iter_report_parameters(self.model, include_additional=False))
        width = max(len(parameter.name) for parameter in ordinary)
        attributes, headers = zip(*CHAIN_SUMMARY_COLUMNS)
        rows = []
        for parameter in iter_report_parameters(self.model):
            row = [parameter.name.ljust(width)]
            row.extend(np.round(getattr(parameter, attribute), 8)
                       for attribute in attributes[1:])
            rows.append(row)
        np.savetxt(f'{self.saveplace}/tables/chain_summary.dat',
                   np.vstack([headers, rows]), fmt='%s', delimiter='\t')


    def _save_latex(self):
        parameters = list(iter_report_parameters(self.model))
        par_box_names, ranges, values = parameter_columns(
            parameters, ('name', 'value_range', 'value_max'))
        par_box_names = np.asarray(par_box_names)
        v0 = np.asarray(ranges)[:, 0]
        v1 = np.asarray(values)
        v2 = np.asarray(ranges)[:, 1]

        par_box = [par_box_names,
                    v0,
                    v1,
                    v2,
                    ]    
        par_box = adjust_table_tex(par_box, rounder=16)

        pb_header = ['Parameter',
                        'lower    ',
                        'value    ',
                        'higher   ']

        df0 = pd.DataFrame(np.array(par_box).T, columns=pb_header)

        df0.to_csv(f'{self.saveplace}/tables/param_minimal.dat',
                    sep='\t',
                    index=False)


        df0['value    '] = np.round(v1, self.rounder_math)
        df0['higher'] = np.round(v2-v1, self.rounder_math)
        df0['lower'] = np.round(v1-v0, self.rounder_math)

        df0['Value'] = df0.apply(lambda row: f"${row['value    ']}^{{+{row['higher']}}}_{{-{row['lower']}}}$", axis=1)

        # save latex
        df_latex = df0[['Parameter', 'Value']]

        latex_table = df_latex.to_latex(index=False, escape=False)

        with open(f'{self.saveplace}/tables/values.tex', 'w') as f:
            f.write(latex_table)


    def _get_time_table(self):
        label_width = 27
        self.logger.dline()
        self.logger('Time Table', save_extra_n=True)
        self.logger.message_width("Time RUN", f": {sec_to_clock(self.time_run)}", label_width)
        self.logger.message_width("Time POSTPROCESS", f": {sec_to_clock(self.time_postprocess)}", label_width)
        for name, elapsed in getattr(self, 'postprocess_timings', {}).items():
            self.logger.message_width(f"  {name}", f": {elapsed['wall_s']:.3f}s wall / {elapsed['cpu_s']:.3f}s CPU", label_width)
        self.logger.message_width("Time CALCULATE GM", f": {sec_to_clock(self.time_calc_gm)}", label_width)


        for plot_dict in self.plot_all_list:
            if plot_dict['time_to_plot']:
                self.logger.message_width(f"Time {plot_dict['name']}", f": {sec_to_clock(plot_dict['time_to_plot'])}", label_width)


class Simulation(emp_retainer, model_manager,
                 emp_painter, emp_scribe, emp_stats, emp_counsil, ActivityWorkflow):
    def __init__(self):
        self.time_init = time.time()

        self._init_default_config()
    
        self.logger = reddlog()

        self._init_others_config()

        self._init_model_config()

        self._init_plot_config()

        self._init_postprocess_config()

        self._init_criteria()
        self._stat_holder_update()

        self._init_activity_config()


    @property
    def hipparcos(self):
        """Deprecated compatibility input; use astrometry_mode instead."""
        return self._hipparcos_compat

    @hipparcos.setter
    def hipparcos(self, value):
        import warnings
        if value is not None:
            warnings.warn('sim.hipparcos is deprecated; use sim.astrometry_mode',
                          DeprecationWarning, stacklevel=2)
        self._hipparcos_compat = value

    def load_data(self, folder_name):
        """Load selected measurements and their astrometric reference metadata.

        ``astrometry_mode`` selects ``GOST`` (legacy Hip2 + Gaia DR2/DR3),
        ``GDR4_ONLY`` (Gaia DR4 without Hipparcos), ``GDR4_HIAD`` or
        ``GDR4_HCAT``. Hipparcos IAD and its catalogue refit share the fixed
        BMB23 recalibration. Joint inputs are discovered locally. In
        ``GDR4_HCAT`` and ``GDR4_HIAD``, headerless Hip2 IAD is assumed to be
        an HTOF export needing recalibration, with its native reference supplied by the
        HIPP2 catalogue solution and times reconstructed from native epochs
        at J1991.25 TT by default. Loader metadata remains optional for this
        input, with explicit options in ``astrometry_iad_options['HIPP2']``
        or ``AM/astrometry.json`` and prepared-object overrides in
        ``joint_astrometry_inputs``. Missing files identify the selected mode.
        With vectorised reddemcee, ``astrometry_backend='numba'`` enables the
        compiled Gaia and Hipparcos trajectories in all three GDR4 modes.
        The Hipparcos catalogue uses its full five-parameter covariance.
        Dense or calibrated epoch terms use NumPy per mission. Install the
        ``numba`` extra to enable it; NumPy remains the default backend.
        GDR4 uses approximate, baseline-covariance-weighted transit means
        by default. Set ``gdr4_transit_binning=False`` before loading to fit
        individual CCDs instead (also required for transit acceleration).
        The original GDR4 input is unchanged. CCD jitter and calibration are
        propagated through the binning transform; within-transit scatter is
        discarded. This takes precedence over transit orbital acceleration.
        Set ``gdr4_transit_acceleration=True`` before loading to prepare a
        reusable transit-centred orbital grid. This retains all CCD epochs,
        scan geometry and noise terms; it does not bin likelihood observations.
        Local reconstruction falls back to full Kepler solves when necessary.
        ``rv_time_scale`` determines the orbital clock; native catalogue and
        reference/space-motion epochs retain their own timing conventions.

        ``astrometry_data`` selects HIPP2 IAD, Gaia catalogues, and GDR4 IAD;
        with ``astrometry_mode=None``, ``astrometry_data=None`` prefers GDR4 IAD
        with available HIPP2 IAD, otherwise selecting
        the DR2/DR3 catalogue path when GOST is present.
        Raw ``*_gdr4.csv`` takes precedence over compatibility ``*_gdr4.abs``;
        its CCD arrays, quality filters and absolute AL convention are prepared
        internally using ``astrometry_iad_options['GDR4']``.
        ``astrometry_solutions`` supplies named reference solutions, while
        ``astrometry_reference`` chooses the shared fit reference.
        """
        plan = self._resolve_astrometry_load(folder_name)
        wrapper = DataWrapper(
            folder_name, read_loc=self.read_loc,
            activity_config=self.pre_analysis_config.get('input', {}) if self.pre_analysis else None,
            include=plan.include, astrometry_data=plan.selection,
            astrometry_solutions=self.astrometry_solutions,
            astrometry_iad_options=self.astrometry_iad_options,
            astrometry_reference=plan.reference)
        self._apply_astrometry_load_plan(plan, folder_name, wrapper)
        self.logger('\n')

        for m in self.data_wrapper:
            setattr(self, f"switch_{m['KEY']}", bool(m['use']))
            if m['use']:
                self.logger(m['logger_msg'], center=True, c='blue')
            self.logger('\n')

        self.my_data = None
        self.nins__ = 0
        self.cornums = []
        self.my_data_common_t = self.data_wrapper['AM'].get('common_t')
        if self.switch_RV:
            self._load_data_RV()

        if plan.mode is not None:
            if not self.switch_RV:
                raise ValueError('Joint Gaia DR4 modelling requires RV measurements')
            rv_times = self.my_data['BJD'].to_numpy(dtype=float)
            phase_epoch = float(self.my_data_common_t)
            if not isinstance(self.gdr4_transit_binning, (bool, np.bool_)):
                raise ValueError('gdr4_transit_binning must be a boolean')
            datasets = dict(plan.datasets)
            if self.gdr4_transit_binning:
                from .astrometry.transit_binning import bin_gdr4_transits
                datasets['Gaia DR4'] = bin_gdr4_transits(datasets['Gaia DR4'])
            self._joint_settings = dict(mode=plan.mode, datasets=datasets, reference=plan.anchor,
                                        reference_metadata=dict(self.astrometry_reference),
                                        rv_time_scale=self.rv_time_scale,
                                        phase_epoch=phase_epoch, rv_times=rv_times)
            if not isinstance(self.gdr4_transit_acceleration, (bool, np.bool_)):
                raise ValueError('gdr4_transit_acceleration must be a boolean')
            if self.gdr4_transit_acceleration and not self.gdr4_transit_binning:
                from .astrometry.transit_orbits import TransitOrbitGrid
                from .astrometry.joint_astrometry import elapsed_in_scale
                epochs = plan.datasets['Gaia DR4']
                self._joint_settings['gdr4_transit_grid'] = TransitOrbitGrid(
                    elapsed_in_scale(epochs.times, phase_epoch, self.rv_time_scale), epochs.transit_id)
            self.data_wrapper['AM'].update(use=True, joint_astrometry=self._joint_settings)
            self.switch_AM = True
            self.logger(f'Astrometry mode = {plan.mode}. Measurements = RV, ' + ', '.join(plan.datasets))

        elif self.switch_AM and self.astrometric_noise:
            raise ValueError('Automatic legacy astrometry uses legacy noise parameters; '
                             'select an explicit joint astrometry_mode to use astrometric_noise')

        self.data_wrapper['AM']['orbit_time_scale'] = self.rv_time_scale
        self.data_wrapper['AM']['astrometry_mode'] = plan.selected_mode

        self.switch_inclination = bool(self.switch_AM)
        self.data_AM = self.data_wrapper['AM'] if self.switch_AM else None

        # TODO: make sure inputs correspond with RV|AM|PM
        self.SmartSetter = SmartSetter(self.my_data, data_AM=self.data_AM)
        if self.pre_analysis:
            self.run_pre_analysis()


    def _resolve_astrometry_load(self, folder_name):
        """Validate selections and resolve inputs without replacing loaded state."""
        validate_time_scale(self.rv_time_scale)
        selected_mode = self.astrometry_mode
        if self.hipparcos is not None:
            if not isinstance(self.hipparcos, dict) or set(self.hipparcos) != {'mode'}:
                raise ValueError('hipparcos must contain one mode field; use astrometry_mode')
            legacy_mode = self.hipparcos['mode']
            if (selected_mode is not None
                    and validate_astrometry_mode(selected_mode, allow_gost=True)
                    != (validate_astrometry_mode(legacy_mode, allow_gost=True)
                        if legacy_mode is not None else None)):
                raise ValueError('Conflicting astrometry_mode and deprecated hipparcos.mode')
            selected_mode = legacy_mode
        if selected_mode is not None:
            selected_mode = validate_astrometry_mode(selected_mode, allow_gost=True)
        if self.blocks__ and (self._joint_settings or selected_mode is not None):
            raise ValueError('Use a new Simulation to load data after building a joint model')
        mode = None
        datasets = anchor = None
        resolved, automatic = {}, {}
        automatic_reference = None
        if not isinstance(self.joint_astrometry_inputs, dict):
            raise ValueError('joint_astrometry_inputs must be a mapping')
        supplied = {key: value for key, value in self.joint_astrometry_inputs.items()
                    if key not in self._automatic_joint_inputs
                    or value is not self._automatic_joint_inputs[key]}
        supplied_reference = self.astrometry_reference
        if supplied_reference is self._automatic_astrometry_reference:
            supplied_reference = None
        selection = self.astrometry_data
        include = self.include_data
        directory = Path(self.read_loc) / 'datafiles' / folder_name / 'AM'
        if selected_mode == 'GOST':
            if supplied:
                raise ValueError('astrometry_mode=GOST and joint_astrometry_inputs are mutually exclusive')
            if selection and DataWrapper._am_selection(selection) != DataWrapper._am_selection(GOST_SELECTION):
                raise ValueError('astrometry_mode=GOST conflicts with astrometry_data')
            require_gost_files(directory)
            if self.astrometric_noise:
                raise ValueError('astrometry_mode=GOST uses legacy noise parameters; '
                                 'astrometric_noise overrides are supported only in joint modes. '
                                 'Its Gaia catalogue noise is a dimensionless covariance scale.')
            selection = dict(GOST_SELECTION)
            include = ['RV', 'AM']
        elif selected_mode is not None:
            if self.astrometry_data:
                raise ValueError('astrometry_mode and legacy astrometry_data selections are mutually exclusive')
            if not {'RV', 'AM'}.issubset(self.include_data):
                raise ValueError('astrometry_mode requires both RV and AM in include_data')
            mode = selected_mode
            datasets, resolved, automatic, anchor_metadata = resolve_joint_inputs(
                directory, mode, supplied, supplied_reference, self.astrometry_solutions,
                self.astrometry_iad_options)
            anchor = reference_state(anchor_metadata)
            automatic_reference = anchor_metadata if supplied_reference is None else None
            include = ('RV',)
        elif supplied:
            raise ValueError('Set astrometry_mode to activate joint_astrometry_inputs')
        resolved_reference = supplied_reference if mode is None else anchor_metadata
        return AstrometryLoadPlan(selected_mode, mode, include, selection, datasets,
                                  anchor, resolved_reference, resolved, automatic,
                                  automatic_reference)



    def _apply_astrometry_load_plan(self, plan, folder_name, wrapper):
        self.starname = folder_name
        self.astrometry_mode = plan.selected_mode
        self.data_wrapper = wrapper
        self._joint_settings = None
        self.joint_astrometry_inputs = plan.inputs
        self._automatic_joint_inputs = plan.automatic_inputs
        self.astrometry_reference = plan.reference
        self._automatic_astrometry_reference = plan.automatic_reference


    def _load_data_RV(self):
        if not self.switch_RV:
            return
        
        dw_labels = self.data_wrapper['RV']['labels']
        if len(dw_labels) > 0:
            self.nins__ = len(dw_labels)

        if self.instrument_names_RV is None:
            self.instrument_names_RV = []
            prefix = str(self.starname) + '_'
            for filename in dw_labels:
                path = Path(filename)
                label = filename
                if path.suffix == '.vels' and path.stem.startswith(prefix):
                    number, separator, tag = path.stem[len(prefix):].partition('_')
                    if number.isdecimal() and separator and tag:
                        label = tag
                self.instrument_names_RV.append(label)

        self.my_data = self.data_wrapper.get_data__()
        self.my_data_common_t = self.data_wrapper['RV']['common_t']

        #self.my_data_reduc = self.my_data.values[:, 0:3].T

        self.cornums = self.data_wrapper['RV']['nsai']

        if not self.switch_SA:
            self.my_data = self.my_data[['BJD', 'RV', 'eRV', 'Flag']]
            self.cornums = [0 for _ in self.cornums]


    def set_engine(self, eng):
        setattr(self, f'{eng}_config', {'name':eng})

        if eng == 'emcee':
            import emcee
            self.engine__ = emcee

        elif eng == 'dynesty':
            import dynesty
            self.engine__ = dynesty
            self.engine_config = {'nlive':None,
                                  'bound':'multi',
                                  'sample':'auto'}

        elif eng == 'dynesty_dynamic':
            self._set_engine_dynesty()
            

        elif eng == 'pymc3':
            import pymc3 as pm
            self.engine__ = pm
 
        elif eng == 'reddemcee':
            self._set_engine_reddemcee()


        else:
            print(f'Failed to set {eng} as engine.')


    def _set_engine_dynesty(self):
        import dynesty
        self.engine__ = dynesty
        self.engine__args = 'dynamic'
        self.general_dependencies.append('import dynesty')
        self.engine_config = {'nlive':None,
                                'bound':'multi',
                                'sample':'auto'}
        
        self.run_config = {'maxiter':None,
                           'maxcall':None,
                           'dlogz_init':0.01,
                           'print_progress':True}


    def _set_engine_reddemcee(self):
        import reddemcee
        self.engine__ = reddemcee
        self.general_dependencies.extend(['import reddemcee',
                                          'import emcee',
                                          'import logging'])
        if self.FPTS:
            self.general_dependencies.extend(['import astroemperor.fpts as fpts'])


        self.engine_config = {'setup':np.array([5, 100, 500, 2]),
                              'vectorise':True,
                              'vectorise_workers':1,
                              'batch_temperatures':True,
                              'jit':False,
                              'seed':None,
                              'gp_chunk_size':1024,
                              'gp_solver':'celerite',
                              'ntemps':5,
                              'betas':None,
                              'moves':None,
                              'tsw_history':True,
                              'smd_history':True,
                              'adapt_tau':1000,
                              'adapt_nu':1,
                              'adapt_mode':'SAR',
                              'progress':True,
                              }
        # TODO burnin in int is for sweeps, should be in niter
        self.run_config = {'burnin':None,
                           'adaptation_batches':None,
                           'adaptation_nsweeps':None,
                           'thin':1,
                           #'discard':0.5,
                           'logger_level':'CRITICAL',
                            }
        

    def update_model(self):
        if self._joint_settings:
            for block in self.blocks__:
                if block.type_ == 'JointAstrometry':
                    for parameter in block:
                        validate_joint_noise_parameter(parameter)
                        if (getattr(parameter, 'noise_kind', None) == 'jitter'
                                and parameter.noise_mission == 'gaia'
                                and self._joint_settings['datasets']['Gaia DR4'].provenance.get(
                                    'agis_excess_noise_policy') == 'baseline'
                                and parameter.fixed != 0.0):
                            raise ValueError('Gaia AGIS excess noise in the baseline requires fixed zero Gaia jitter')
        self.model = ReddModel(self.blocks__,
                               data_RV=self.my_data,
                               data_AM=self.data_AM)
        self.model.target_name = self.starname
        self.model.output_base = self.save_loc
        self.model.instrument_names_RV = self.instrument_names_RV
        self.model.refresh__()

        if self.switch_AM:
            self.model.switch_AM = True
            self.model.data_wrapper = self.data_wrapper
            self.model.starmass = self.starmass

        # additional dependencies?
        # TODO add beta, and some for dynesty
        # additional constants?
        # TODO set this in just one place
        #self.model_constants['A_'] = list(self.model.A_)
        #self.model_constants['mod_fixed_'] = list(self.model.mod_fixed)
        #self.model_constants['cornums'] = list(self.cornums)

        #self.model.model_constants['cornums'] = list(self.cornums)

    def prepare_joint_model(self, n_planets=1):
        """Build and return the configured joint model without starting a sampler."""
        if not self._joint_settings:
            raise ValueError('Load data with astrometry_mode before preparing a joint model')
        if not isinstance(n_planets, (int, np.integer)) or n_planets < 0:
            raise ValueError('n_planets must be a nonnegative integer')
        if self.blocks__ and self._joint_prepared_nplanets != n_planets:
            raise ValueError('Use a new Simulation to prepare a different initial planet count')
        self.k_start = n_planets
        self._autorun_add_blocks()
        self._joint_prepared_nplanets = n_planets
        self.apply_conditions()
        self.update_model()
        return self.model

    def joint_astrometry_report(self, theta=None):
        """Return provenance, parameter priors and component likelihoods at a free vector."""
        settings = self._joint_settings
        if not settings or not isinstance(self.model, ReddModel):
            raise ValueError('Prepare or sample the joint model before requesting its report')
        if theta is None:
            theta = getattr(self, 'fit_max', None)
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.model.ndim__,):
            raise ValueError('Pass one value per free parameter, in model order')

        # Deterministic evaluations execute the same model and likelihood
        # source used by both samplers.
        if getattr(self, '_joint_sampled_model', None) is self.model:
            runtime = vars(self._temp_model_module)
        else:
            from io import StringIO
            runtime = {'np': np, 'pd': pd}
            if self.saveplace is None:
                self.saveplace = create_directory_structure(
                    self.starname, base_path=self.save_loc, k=self.kplanets__)
                self._reserved_saveplace = self.saveplace
            generated = Path(self.model.write_model(self.saveplace, tail='_report')).read_text()
            constants = '\n'.join(f'{k} = {v}' for k, v in self.model.get_constants().items())
            dependencies = '\n'.join(self.model.get_dependencies())
            likelihood = StringIO()
            self._write_likelihood(likelihood)
            exec('\n'.join((dependencies, constants, generated, likelihood.getvalue())), runtime)

        components = runtime['loglike_AM_components'](theta, return_diagnostics=True)
        datasets = {'RV': {'ndata': len(self.my_data), 'files': self.data_wrapper['RV']['labels'],
                           'time_scale': settings['rv_time_scale'], 'instrument_names': self.instrument_names_RV,
                           'observation_hash': sha256(self.my_data.to_csv(index=False).encode()).hexdigest()}}
        datasets.update({name: term.describe() for name, term in runtime['joint_astrometry'].terms.items()})
        values = {'RV': float(runtime['loglike_RV'](theta))}
        values.update({name: info['loglike'] for name, info in components.items()})
        parameters = [
            {'name': p.name, 'unit': p.unit, 'prior': p.prior,
             'limits': p.limits if p.fixed is None else None, 'prior_args': p.prargs,
             'fixed': p.fixed is not None,
             'value': float(theta[p.cpointer]) if p.fixed is None else float(p.fixed)}
            for block in self.model for p in block
        ]
        return {'mode': settings['mode'], 'datasets': datasets, 'parameters': parameters,
                'reference': settings['reference_metadata'],
                'phase_epoch_jd': settings['phase_epoch'],
                'orbit_time_scale': settings['rv_time_scale'],
                'log_likelihood': values,
                'log_evidence': list(self.evidence) if np.isfinite(self.evidence).all() else None,
                'astrometric_noise': {
                    name: {key: info[key] for key in ('jitter_mas', 'error_scale', 'failure')}
                    for name, info in components.items()
                }}

    def sampling_diagnostics(self, *, burnin=None, thin=None):
        """Inspect the latest postprocessed model after backend cleanup."""
        from . import restore
        if not self.saveplace:
            raise ValueError('No saved model; run postprocess() first')
        return restore(self.saveplace).sampling_diagnostics(burnin=burnin, thin=thin)

    def report(self, output=None, **options):
        """Render the target after postprocessing, independently of live backends."""
        from .target_report import report
        if not self.saveplace:
            raise ValueError('No saved model; run postprocess() first')
        config = {**self.report_config, **options}
        config.pop('enabled', None)
        self.report_path = report(Path(self.saveplace).parent, output, **config)
        return self.report_path

    def save_results(self):
        """Save the completed model before releasing its sampling backend."""
        from .result_storage import save_results
        return save_results(self)

    def predict(self, times=None, observable='RV', samples=1000, **options):
        """Predict from the most recently postprocessed model."""
        from . import restore
        if not self.saveplace:
            raise ValueError('No saved model; run postprocess() first')
        return restore(self.saveplace).predict(times, observable, samples, **options)

    def plot(self, name, **options):
        """Replot the most recently saved model, including after autorun."""
        from . import restore
        if not self.saveplace:
            raise ValueError('No saved model; run postprocess() first')
        return restore(self.saveplace).plot(name, **options)

    def warm_start(self, source, k=None):
        """Warm-start the next reddemcee model from a run, model, Results or NPZ.

        For a run directory, k selects the source model (default: highest
        available ensemble). Configure the destination data and priors normally.
        The sampler recomputes all log densities and starts a fresh adaptation.
        """
        from .warm_start import ensemble_path
        self._warm_start_path = ensemble_path(source, k)
        return self

    def autorun(self, k_start=0, k_end=10):
        self.k_start = k_start
        self.k_end = k_end

        self._autorun_check()

        while self.k_start <= self.k_end:
            self._autorun_add_blocks()

            self._stat_holder_update()

            self.run()  # also loads

            self.postprocess()

            self.run_plot_routines()
            
            self._get_time_table()

            self._save_simple_log()
            self._save_log()

            self.k_start += 1

            # free some memory
            self._delete_backends()
            self._clear_samples()

            if self._check_continue_run():
                self.logger.end_run_message()
                break

            self.logger.next_run_message()
            #self.logger._add_subtitle('~~~~~~~~~~~~~~~')
            if self.engine__.__name__ != 'reddemcee' or self.initialisation == 'smart':
                self._set_init_pos()
            elif self.initialisation == 'tempered':
                self._warm_start_path = self.ensemble_path

            if not self._joint_settings:
                self._constrain_next_run()

            self._load_next_model()



            # CLEAN RUNS
            # CLEAN LOGS! or make a clear separator

        if self.report_config.get('enabled') and self.saveplace:
            self.report()


    def run(self):
        time_run_init = time.time()

        self._prepare_run()

        self.prerun_logger()

        self._run_engine_specific()  # also loads

        # move the run files
        self._run_clean()

        # Load the sampler
        self._load_sampler()

        self.time_run = time.time() - time_run_init


    def _prepare_run(self):
        from .result_storage import storage_level
        storage_level(self)  # Reject invalid retention settings before sampling.
        if not (self.switch_RV or self.switch_AM):
            raise ValueError('No RV or astrometry measurements are enabled')
        if getattr(self, '_cloak_managed_run', False):
            self._cloak_run_finalizations = {}
        self.debug.debug_snapshot()
        self.debug(f'run  : begin | {time.time()-self.time_init}')

        if self.constrain['method'] not in self.constrain['known_methods']:
            msg = f"Invalid constrain[method] = {self.constrain['method']}"
            raise SyntaxError(msg)

        if self.constrain['method'] == 'GM' and not self.gaussian_mixtures_fit:
            msg = "Invalid constrain[method] = GM with .gaussian_mixtures_fit = False"
            raise SyntaxError(msg)

        # PRE-CLEAN
        self.sampler = None
        # BURN-IN and THIN

        reserved = getattr(self, '_reserved_saveplace', None)
        self.saveplace = reserved or create_directory_structure(
            self.starname, base_path=self.save_loc, k=self.kplanets__, first=self.switch_first_run)
        self._reserved_saveplace = None
        self.saveplace_run = self.saveplace.split('/')[-2]
        # Merge general plot dict with each 
        for plot_dict in self.plot_all_list:
            getattr(self, plot_dict['name'])['saveloc'] = self.saveplace
            setattr(self, plot_dict['name'], {**self.plot_all, **getattr(self, plot_dict['name'])})

        self.temp_script = f'temp_script_{self.starname}_{self.saveplace_run}.py'

        self.apply_conditions()
        if self.pre_analysis:
            self._activity_prepare_initialization()
            self._activity_capture_priors()
        self.update_model()

        getattr(self, f'_prepare_run_{self.engine__.__name__}')()
        

    def _prepare_run_reddemcee(self):
        from .warm_start import prepare_start
        prepare_start(self)
        from .postprocess import scratch_directory
        self._scratch_directory = scratch_directory(self)
        if self._scratch_directory:
            self.logger(f'Temporary sampler files: {self._scratch_directory}')
        betas = self.engine_config.get('betas')
        self._initial_betas = None if betas is None else list(betas)
        ntemps, nwalkers, nsweeps, nsteps = self.sampler_setup
        niter = int(nsteps * nsweeps)
        if type(self.run_config['burnin']) == float:
            self.reddemcee_discard = int(self.run_config['burnin']*niter)
        elif type(self.run_config['burnin']) == int:
            self.reddemcee_discard = self.run_config['burnin']
        elif self.run_config['burnin'] is None:
            self.reddemcee_discard = 0


        self.reddemcee_thin = self.run_config['thin']


    def _prepare_run_dynesty(self):
        if self._warm_start_path is not None:
            raise ValueError('Tempered warm starts require reddemcee')
        # TODO: ptformargs here!
        # TODO: add other priors?
        self.ptformargs0 = []
        self.ptformargs1 = []
        for b in self.blocks__:
            for p in b[b.C_]:
                if self._joint_settings and p.prior not in (
                        'Uniform', 'Normal', 'Isotropic', 'Jeffreys', 'LogUniform'):
                    raise ValueError(f'Dynesty does not support the {p.prior} prior for {p.name}')
                # PERIOD AS LOG

                if p.ptformargs == None:
                    l, h = p.limits
                    p.ptformargs = [(h-l)/2., (h+l)/2.]
                    if b.parameterisation in [1, 2, 4, 7]:
                        if p.name[:3] == 'Ecc' and p.ptformargs[0] > 0.707:
                            p.ptformargs[0] = 0.707
                else:
                    s, c = p.ptformargs
                    p.limits = [c-s, c+s]
                self.ptformargs0.append(p.ptformargs)


    def _run_engine_specific(self):
        self.debug(f'run  : init sampler | {time.time()-self.time_init}')
        getattr(self, f'_run_engine_{self.engine__.__name__}')()


    def _run_engine_reddemcee(self):
        '''Writes the script based on Model object.
        Loads the written model for... plotting?
        Runs the script.
        Loads the sampler from script to emp.
        '''
        # Constants for run
        ntemps, nwalkers, nsweeps, nsteps = self.sampler_setup
        
        # Assert
        if self.switch_RV:
            assert self.nins__ == len(self.instrument_names_RV), f'instrument_names should have {self.nins__} items'
        if self.engine_config['betas'] is not None:
            assert len(self.engine_config['betas']) == ntemps, f'betas should have {ntemps} items'
        # Write Script
        
        self.debug(f'run  : write_script() | {time.time()-self.time_init}')
        self.write_script()
        

        # Run Script
        self.debug(f'run  : os <run temp_script.py> | {time.time()-self.time_init}')
        self.logger('Generating Samples', center=True, save=False, c='green', attrs=['reverse'])
        self.logger.line()
        if self._joint_settings:
            run_subprocess([sys.executable, str(self._temp_script_path())], check=True)
        else:
            run_subprocess(['ipython', str(self._temp_script_path())], check=True)


    def _run_engine_dynesty(self):
        self.write_script()

        # RUN SAMPLER
        if self._joint_settings:
            run_subprocess([sys.executable, str(self._temp_script_path())], check=True)
        else:
            run_subprocess(['ipython', str(self._temp_script_path())], check=True)

        
    def _run_clean(self):
        # Generated files and backends are written directly to their destinations.
        self.debug(f'clean_run() : CLEANING.. | {time.time()-self.time_init}')
        gc.collect()


    def _autorun_check(self):
        self.debug(f'run_auto : INIT run_auto | {time.time()-self.time_init}')
        assert self.k_start <= self.k_end, f'Invalid keplerian starting point: ({self.k_start}, {self.k_end})'
        if self._joint_settings and self._crit_current == 'BayesFactor':
            raise ValueError('Choose Evidence or another supported statistic for within-mode model comparisons')


    def _autorun_add_blocks(self):
        if self.switch_first_run:
            if self._joint_prepared_nplanets is not None:
                if self._joint_prepared_nplanets != self.k_start:
                    raise ValueError('Start autorun at the planet count used by prepare_joint_model')
                return
            if self._joint_settings and self.switch_dynamics:
                raise ValueError('Joint Gaia DR4 modelling uses independent Keplerians; disable switch_dynamics')
            if self._joint_settings:
                joint_blocks = JointAstrometryParameters(
                    self._joint_settings['reference_metadata'], self._joint_settings['datasets'],
                    self.astrometric_noise)
            if self.switch_RV:
                self._autorun_add_RV_ins()

            if (self.switch_RV or self.switch_AM) and self.k_start > 0:
                for _ in range(self.k_start):
                    self.add_keplerian()

            if self.switch_AM:
                if self._joint_settings:
                    self.blocks__.extend(joint_blocks)
                else:
                    self.add_offset_am()
                    self.add_jitter_am()


    def _autorun_add_RV_ins(self):
        if self.acceleration:
            self.add_acceleration()

        self.add_offset()

        if self.switch_jitter:
            self.add_jitter()

        if self.moav['order']:
            self.add_moav()

        if self.switch_celerite:
            self.add_celerite()
                
        if self.switch_SA and np.sum(self.cornums) > 0:
            self.add_sai()

        if self.sinusoid:
            self.add_sinusoid()

        if self.magnetic_cycle:
            self.add_magnetic_cycle()



    def _check_continue_run(self):
        new_crit = getattr(self, f'{self._crit_current}')
        old_crit = getattr(self, f'stats_old_{self._crit_current}')
        if self.criteria_compare(new_crit, old_crit):
            self.logger(f'\n {self._crit_current} condition met!!', c='green', attrs=['bold'])
            self.logger(self._crit_msg, c='blue')
        else:
            self.logger('\nBIC condition not met', c='red')
            self.logger(self._crit_msg, c='blue')
            return True

        if self.k_start > self.k_end:
            return True
        
        return False


    def _set_init_pos(self):
        for b in self.blocks__:
            if b.type_ == 'Keplerian':
                for p in b[b.C_]:
                    p.init_pos = p.value_range


    def _delete_backends(self):
        """Remove only the current model's backend files after postprocessing."""
        if self.save_backends or self.result_storage == 'full':
            return
        from .cloak.run_cleanup import _backend_files, _directory

        restore = Path(self.saveplace) / 'restore'
        _directory(restore)
        folder = self._scratch_directory or restore / 'backends'
        _directory(folder)
        paths, _ = _backend_files(self, folder)
        for path in paths:
            path.unlink(missing_ok=True)
        if self._scratch_directory:
            if folder.exists() and not any(folder.iterdir()):
                folder.rmdir()
            self._scratch_directory = None


    def _clear_samples(self):
        getattr(self, f'_clear_samples_{self.engine__.__name__}')()
        

    def _clear_samples_reddemcee(self):
        ntemps = self.sampler_setup.ntemps
        self.chain = np.empty(ntemps, dtype=object)
        self.likes = np.empty(ntemps, dtype=object)
        self.posts = np.empty(ntemps, dtype=object)

    def _clear_samples_dynesty(self):
        ntemps = 1
        self.chain = np.empty(ntemps, dtype=object)
        self.likes = np.empty(ntemps, dtype=object)
        self.posts = np.empty(ntemps, dtype=object)


    def _constrain_next_run(self):
        # TODO constrain options as dict
        constrain_method = self.constrain['method']
        if constrain_method=='None':
            return
        if constrain_method in self.constrain['known_methods']:
            getattr(self, f'_apply_constrain_{constrain_method}')()
        else:
            print(f'ERROR: Constrain method {constrain_method} not identified')


    def _apply_constrain_sigma(self):
        for block, parameter in self._iter_constraint_parameters():
            width = self.constrain['sigma'] * parameter.sigma
            self._apply_constraint_bounds(block, parameter,
                                          parameter.value - width, parameter.value + width)

    def _iter_constraint_parameters(self):
        for block in self.blocks__:
            if block.type_ in self.constrain['types']:
                for parameter in block[block.C_]:
                    yield block, parameter

    def _apply_constraint_bounds(self, block, parameter, low, high):
        high = min(high, parameter.limits[1])
        if low < parameter.limits[0] or block.type_ == 'Jitter':
            low = parameter.limits[0]
        if (high - low) / abs(parameter.value) < self.constrain['tol']:
            print(f'Not further constraining {parameter.name}.')
        else:
            self.add_condition([parameter.name, 'limits', [low, high]])


    def _apply_constrain_GM(self):
        # TODO replace count with p.cpoint?
        count = 0
        for b in self.blocks__:
            if b.type_ in self.constrain['types']:
                for p in b[b.C_]:
                    if p.GM_parameter.n_components == 1:
                        prarg0 = [p.GM_parameter.means[0], p.GM_parameter.sigmas[0]]

                        self.add_condition([p.name, 'prior', 'Normal'])
                        self.add_condition([p.name, 'prargs', prarg0])

                    elif p.GM_parameter.n_components > 1:
                        self.add_condition([p.name, 'prior', 'GaussianMixture'])
                        self.add_condition([p.name, 'prargs', [self.model.C_[count]]])
                    count += 1


    def _apply_constrain_range(self):
        for block, parameter in self._iter_constraint_parameters():
            level = self.constrain['sigma']
            self._apply_constraint_bounds(
                block, parameter, getattr(parameter, f'value_low{level}'),
                getattr(parameter, f'value_high{level}'))


    def _load_next_model(self):
        # TODO prepare for astrometry
        # TODO add custom list option
        if self.switch_RV or self.switch_AM:
            self.add_keplerian()

        self.update_model()


    def apply_conditions(self):
        applied = []
        for b in self.blocks__:
            for p in b:
                for c in self.conds:
                    if p.name == c[0]:
                        setattr(p, c[1], c[2])
                        if c not in applied:
                            applied.append(c)
                            self.logger._apply_condition_message(c)

        self.logger.line()
        applied.sort()
        applied = [applied for applied,_ in itertools.groupby(applied)]

        for ap in applied[::-1]:
            self.conds.remove(ap)


    def add_condition(self, cond):
        self.conds.append(cond)


    def prerun_logger(self):
        if self.switch_first_run:
            self._prerun_logger_first()

        self.logger._add_subtitle('Pre-Run Info', postprocess=True)

        self.logger.log_blocks_table(self.model,
                                     attrs=("name", "display_prior", "limits"),
                                     titles=("Parameter", "Prior", "Limits"),
                                     formatters={"limits": lambda col: np.round(col, 3),
                                                 },
                                     round_ndigits=self.rounder_display)

        # logger math models
        self.logger.dline()
        for b in self.model:
            self.logger(f'Math for {b.name_}: ', c='yellow', )
            self.logger(f'{b.math_display_}', center=True, c='yellow', save_extra_n=True)


    def _prerun_logger_first(self):
        label_width = 29
        dyn_crit = 'Hill Stability' if self.switch_dynamics else 'None'

        self.logger('~~ Setup Info ~~', center=True, c='blue', attrs=['reverse'])
        self.logger.line()

        self.logger.message_width('Current Engine is', f"{self.engine__.__name__} {self.engine__.__version__}", label_width)
        self.logger.message_width('Number of cores is', f"{self.cores__}", label_width)
        self.logger.message_width('Save location is', self.saveplace, label_width)

        self.logger.message_width('Dynamical Criteria is', dyn_crit, label_width)
        self.logger.message_width('Posterior fit method is', self.posterior_dict[self.posterior_fit_method], label_width)
        self.logger.message_width('Limits constrain method is', self.constrain['method'], label_width)
        self.logger.message_width('Model Selection method is', self._crit_current, label_width)

        self.logger.line()
        self.logger('~~ Automatically Saving ~~', center=True, c='blue', attrs=['reverse'])
        self.logger.line()


        saving0_ = ['Logger       ',
                    'Samples      ',
                    'Posteriors   ',
                    'Likelihoods  ',
                    'Plots: Posteriors           ',
                    'Plots: Keplerian Model      ',
                    'Plots: Gaussian Mixture     ',
                    'Plots: Parameter Histograms ',
                    'Plots: Corner               ']


        # self.plot_all_list
        checks0 = [self.save_log,
                   self.save_chains,
                   self.save_posteriors,
                   self.save_likelihoods,
                   self.plot_all_list[0]['plot'],  # posteriors
                   self.plot_all_list[2]['plot'],  # kep model
                   self.plot_all_list[7]['plot'],  # GM
                   self.plot_all_list[1]['plot'],  # histograms
                   self.corner
                   ]

        for i in range(len(checks0)):
            self.logger.check(saving0_[i], checks0[i])

        self.switch_first_run = False


    @property
    def plot_all_list(self):
        return [
            self.plot_posteriors,       # 0
            self.plot_histograms,       # 1
            self.plot_keplerian_model,  # 2
            self.plot_periodogram,
            self.plot_betas,            # 4
            self.plot_beta_density,
            self.plot_rates,            # 6
            self.plot_gaussian_mixtures,
            self.plot_trace,            # 8
            self.plot_corner_dfm,
            self.plot_astrometric_model,
            self.plot_hipparcos,
            self.plot_gdr4,
        ]


#
