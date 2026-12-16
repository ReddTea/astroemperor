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
import pickle
from pathlib import Path
from .qol_utils import get_support, get_run_temp_directory, create_directory_structure
from scipy.stats import norm
from .param_repo import ParameterLayout
from .param_repo import format_mixture_prior


def _prepare_parameter_prior(parameter):
    """Prepare the shared normalization arguments of supported priors."""
    if parameter.prior == 'Uniform':
        low, high = parameter.limits
        parameter.prargs = np.log(1 / (high - low))
    elif parameter.prior == 'Normal':
        low, high = parameter.limits
        mean, sigma = parameter.prargs[:2]
        a, b = (low - mean) / sigma, (high - mean) / sigma
        log_normalisation = np.log(norm.cdf(b) - norm.cdf(a))
        parameter.prargs = [mean, sigma, log_normalisation]
    elif parameter.prior == 'Isotropic':
        low, high = parameter.limits
        parameter.prargs = np.log(0.5 * (np.cos(low) - np.cos(high)))


def _collect_parameter_attributes(parameters, names):
    """Keep single-attribute arrays and multi-attribute lists consistent."""
    if isinstance(names, str):
        return np.array([getattr(parameter, names) for parameter in parameters])
    try:
        names = iter(names)
    except TypeError as exc:
        raise TypeError('Attribute names must be a string or iterable of strings') from exc
    return [[getattr(parameter, name) for parameter in parameters] for name in names]


class Parameter(object):
    def __init__(self, attributes_dict: dict):
        '''
        value, prior, limits, type, name, prargs, ptformargs,
        fixed, sigma, GM_parameter, posterior
        '''
        self.name = None

        for attr in attributes_dict:
            setattr(self, attr, attributes_dict[attr])

    def __str__(self):
        return self.name

    def __repr__(self):
        return str(self.name)
    

class Parameter_Block(object):
    def __init__(self, params, attributes_dict: dict):
        self.list_ = np.array(params)

        self.int1 = 1
        self.int2 = 1
        self.bool1 = True
        self.bool2 = True


        empty_lists = ['extra_args', 'additional_priors',
                       'additional_parameters',
                       'dependencies',
                       'A_', 'C_', 'gC_', 'gA_']

        for attribute in empty_lists:
            setattr(self, attribute, [])

        for attr in attributes_dict:
            setattr(self, attr, attributes_dict[attr])

        self.refresh_block()


    def refresh_block(self):
        self.b_fixed = self.get_attr('fixed')
        self.layout = ParameterLayout(self.b_fixed)
        self.not_fixed_bool = self.layout.free_mask

        ndim = len(self)

        self.C_ = self.layout.free_indices
        self.A_ = self.layout.fixed_indices
        

        # Handle fixed values
        self.ndim_ = self._handle_fixed_params(ndim)



    def _handle_fixed_params(self, ndim):
        for fixed_param in self[self.A_]:
            fixed_param.value = fixed_param.fixed
            fixed_param.prior = 'Fixed'
            fixed_param.limits = [np.nan, np.nan]
            ndim -= 1       
        return ndim


    def _check_prargs(self):
        for parameter in self:
            _prepare_parameter_prior(parameter)

    def _check_additional_prargs(self):
        for parameter in self.additional_parameters:
            if parameter.has_prior:
                _prepare_parameter_prior(parameter)


    def _add_display_prior(self):
        for param in self:
            if param.prior == 'Uniform':
                param.display_prior = '~𝓤 ({}, {})'.format(*np.round(param.limits, 3))
            elif param.prior == 'Normal':
                param.display_prior = '~𝓝 ({}, {})'.format(*np.round(param.prargs, 3))
            elif param.prior == 'GaussianMixture':
                param.display_prior = format_mixture_prior(param.GM_parameter)
            elif param.prior == 'Beta':
                param.display_prior = '~𝛽 ({}, {})'.format(*np.round(param.prargs, 3))
            elif param.prior == 'Fixed':
                param.display_prior = f'~𝛿 (x - {param.value})'
            elif param.prior == 'Jeffreys':
                param.display_prior = '~J ({}, {})'.format(*np.round(param.limits, 3))
            elif param.prior == 'LogUniform':
                param.display_prior = f'LogUniform {param.limits}'

            elif param.prior == 'Isotropic':
                param.display_prior = '~I ({}, {})'.format(*np.round(param.limits, 3))


            else:
                param.display_prior = f'Method not built for {param.prior}'


    def add_additional_priors(self, additional_priors):
        for prior in additional_priors:
            self.additional_priors.append(prior)
        self.additional_priors_bool = True


    def add_additional_parameters(self, addi_param):
        self.additional_parameters.append(addi_param)


    def write_model(self, f, **render_arguments):
        write_args = [render_arguments[a] if a in render_arguments else getattr(self, a)
                      for a in self.write_args]
        with open(get_support(f'models/{self.model_script}')) as template:
            f.write('\n' + template.read().format(*write_args) + '\n')


    def get_attr(self, call):
        return _collect_parameter_attributes(self, call)


    def get_additional_attr(self, call):
        return _collect_parameter_attributes(self.additional_parameters, call)


    def set_attr(self, call, val, silent=False):
        x = ''
        for i in range(len(self)):
            setattr(self[i], call, val[i])
            if not silent:
                x += '{0} {1} set to {2}\n'.format(self[i], call, val[i])
        return x


    def __repr__(self):
        return f'{self.name_}({self.ndim_}): {list(self)}'


    def __len__(self):
        return len(self.list_)

    def __iter__(self):
        return iter(self.list_)
    

    def __getitem__(self, n):
        return self.list_[n]


    def __str__(self):
        return self.name_

import pandas as pd

class ReddModel(object):
    def __init__(self, bloques, data_RV=None, data_AM=None, data_PM=None):
        self.switch_RV = False
        self.switch_PM = False
        self.switch_AM = False
        self.ndata_RV = 0
        self.ndata_am = 0
        self.ndata = 0

        self._init_blocks(bloques)

        self._init_data_RV(data_RV)

        self._init_data_AM(data_AM)

        if data_PM is not None:
            self._init_data_PM(data_PM)
        

        self.mod_fixed = np.array(self.get_attr_param('fixed', flat=True))
        self.model_script_no = 0
        self.ndim__ = np.sum(self.get_attr_block('ndim_'))
        self.dependencies = []

    def refresh__(self):
        """Refresh block slices, parameter indices and prior metadata in order."""
        block_length = self._refresh_block_slices()
        self._refresh_additional_priors()
        self._refresh_parameter_indices(block_length)
        self._prepare_block_priors()
        self._refresh_constants()

    def _refresh_block_slices(self):
        """Classify blocks and assign full/free slices in their model order."""
        self.bloques_model = []
        self.bloques_data = []
        #self.bloques_error = []
        self.cornums = None
        self.kplan__ = 0
        self.nins__ = 0
        self.ndim__ = 0

        # Update Slices And Sorts Blocks

        blen = 0  # len(b)
        for i, b in enumerate(self):
            b.refresh_block()
            b.bnumber_ = int(i)

            if b.class_ == 'Data':
                self.bloques_data.append(b)
            elif b.class_ == 'Model':
                self.bloques_model.append(b)
            else:
                print(f'{b.class_ =}')

            # update nsai
            if b.type_ == 'StellarActivity':
                self.cornums = b.cornums

            b.slice = slice(blen, blen+len(b))
            b.slice_true = slice(self.ndim__, self.ndim__+b.ndim_)
            b.cpointer = np.arange(self.ndim__, self.ndim__+b.ndim_)

            blen += len(b)
            self.ndim__ += b.ndim_

        self.kplan__ = np.sum(np.array(self.get_attr_block('type_')) == 'Keplerian')
        for b in self:
            if b.type_ == 'Offset':
                self.nins__ = len(b)
        #self.nins__ = np.sum(np.array(self.get_attr_block('type_')) == 'Offset')
        return blen

    def _refresh_additional_priors(self):
        # Handle additional Priors
        for b in self.bloques_model:
            if b.dynamics_bool:
                for extra in b.additional_priors:
                    if extra[0] == 'Hill':
                        extra[3][0] = self.kplan__

    def _refresh_parameter_indices(self, blen):
        """Assign local and global fixed/free indices used by generated models."""
        # Update indexing
        self.layout = ParameterLayout(self.mod_fixed)
        self.C_ = self.layout.free_indices
        self.A_ = self.layout.fixed_indices


        j = 0
        for b in self:
            indices = np.arange(blen)[b.slice]
            b.gC_ = indices[b.C_]
            b.gA_ = indices[b.A_]

            for i, p in enumerate(b[b.C_]):
                p.cpointer = j
                p.C_ = b.C_[i]
                p.gC_ = b.gC_[i]
                p.A_ = None
                p.gA_ = None
                j += 1

            for i, p in enumerate(b[b.A_]):
                p.cpointer = None
                p.gC_ = None
                p.gA_ = b.gA_[i]

                p.C_ = None
                p.A_ = b.A_[i]

    def _prepare_block_priors(self):
        # Add display priors
        for b in self:
            b._add_display_prior()

        # Checks prargs
        for b in self:
            b._check_prargs()
            b._check_additional_prargs()

    def _refresh_constants(self):
        self.model_constants = {'nan':'np.nan',
                                'gaussian_mixture_objects':'dict()',
                                'A_':self.A_,
                                'mod_fixed_':self.mod_fixed,
                                'cornums':self.cornums,
                                }

    def write_model(self, loc=None, tail='', *, mapped_rv=False, mapped_joint=False):  # sourcery skip: remove-empty-nested-block, remove-redundant-if
        if loc is None:
            loc = getattr(self, 'output_location', None)
            if loc is None:
                loc = create_directory_structure(
                    getattr(self, 'target_name', 'model'),
                    base_path=getattr(self, 'output_base', ''), k=self.kplan__)
        self.output_location = Path(loc).resolve()
        saveloc = str(get_run_temp_directory(loc)) + '/'
        if self.output_location.name.startswith('k') and self.output_location.name[1:].isdigit():
            tail = '_' + self.output_location.name + tail

        if self.switch_RV:
            self.data.to_csv(f'{saveloc}temp_data{tail}.csv')
        
        if self.switch_AM and not self.joint_astrometry:
            self._save_data_AM(saveloc, tail)

        fname = f'{saveloc}temp_model_{self.model_script_no}{tail}.py'

        model_func_name = 'my_model'
        with open(fname, 'w') as f:
            if self.switch_RV:
                self._write_data_RV(f, saveloc, tail, mapped_rv)

            if self.joint_astrometry:
                self._write_joint_astrometry(f, saveloc, tail, mapped_joint)
            elif self.switch_AM:
               self._write_data_AM(f, saveloc, tail)

            if self.switch_PM:
                # TODO method here
                pass

            # Init Models
    
            if self.switch_RV:
                self.switch_RV_celerite = False
                for b in self:
                    if b.type_ == 'Celerite2':
                        self.switch_RV_celerite = True
                        self.rv_gp_slice = b.slice
                        model_func_name = 'my_model_support'

                self._write_model_RV(f, model_func_name)
                self._write_model_RV_GP(f)

            if self.switch_AM and not self.joint_astrometry:
                self._write_model_AM(f)


        self.model_script_no += 1
        return fname


    def _write_data_RV(self, f, saveloc, tail, mapped=False):
        csv = saveloc + 'temp_data' + tail + '.csv'
        if mapped:
            import pandas as pd
            # Parse the same CSV as the parent to preserve floating point
            # round trips. All workers share the resulting read-only pages.
            table = pd.read_csv(csv, index_col=0)
            path = saveloc + 'worker_rv' + tail + '.npy'
            np.save(path, table[['BJD', 'RV', 'eRV', 'Flag']].to_records(index=False),
                    allow_pickle=False)
            f.write(f'''
if globals().get('_mapped_rv_worker', False):
    _rv_data = np.load({path!r}, mmap_mode='r', allow_pickle=False)
    X_, Y_, YERR_, _rv_flags = (_rv_data[k] for k in ('BJD', 'RV', 'eRV', 'Flag'))
else:
''')
        import textwrap
        f.write(textwrap.indent(f'''
my_data = pd.read_csv({csv!r}, index_col=0)
X_ = my_data['BJD'].values
Y_ = my_data['RV'].values
YERR_ = my_data['eRV'].values
_rv_flags = my_data['Flag'].values if 'Flag' in my_data else None
''', '    ' if mapped else ''))
        f.write('''
ndat = len(X_)
X_day = X_
X_year = X_ / 365.25
''')
        for n in range(self.nins__):
            f.write(f'''
mask{n+1} = _rv_flags == {n+1}
ndat{n+1} = np.sum(mask{n+1})
''')
        sum_cornums = np.sum(self.cornums) or 0
        if sum_cornums > 0:
            sai_count = 1
            for n in range(self.nins__):
                for _ in range(self.cornums[n]):
                    f.write(f'''
SAI{sai_count}_ = my_data.iloc[:, {3+sai_count}].values
''')
                    sai_count += 1

    def _save_data_AM(self, saveloc, tail):
        import json
        import os

        def metadata_value(value):
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, np.ndarray):
                return metadata_value(value.tolist())
            if isinstance(value, dict):
                return {key: metadata_value(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [metadata_value(item) for item in value]
            if isinstance(value, os.PathLike):
                return os.fspath(value)
            return value

        def reference_values(solution):
            return [float(solution[key]) for key in ('ra', 'dec', 'parallax', 'pmra', 'pmdec')] + [
                float(solution.get('radial_velocity', 0.0))]

        fit = self.data_AM['fit_reference']
        metadata = {
            'fit_values': reference_values(fit), 'fit_epoch': float(fit['ref_epoch']),
            'reference_rows': [], 'reference_names': [], 'iad_sources': {},
            'catalog_sources': {}, 'common_t': float(self.common_t),
            'orbit_time_scale': self.data_AM.get('orbit_time_scale', 'tcb'),
            'projection_reference': self.data_AM.get('projection_reference') or {
                'ra': float(fit['ra']), 'dec': float(fit['dec'])},
            'perspective_rv_assumed_zero': 'radial_velocity' not in fit,
        }
        for name in ('HIPP2', 'GDR2', 'GDR3', 'GDR4'):
            if name in self.data_AM['reference_solutions']:
                solution = self.data_AM['reference_solutions'][name]
                metadata['reference_names'].append(name)
                metadata['reference_rows'].append([float(solution['ref_epoch'])] + reference_values(solution))
        fit_name = self.data_AM.get('fit_reference_name')
        if fit_name in metadata['reference_names']:
            metadata['fit_index'] = metadata['reference_names'].index(fit_name)
        else:
            metadata['fit_index'] = len(metadata['reference_rows'])
            metadata['reference_names'].append('FIT_REFERENCE')
            metadata['reference_rows'].append([metadata['fit_epoch']] + metadata['fit_values'])

        if not self.AM_hg123.empty:
            self.AM_hg123.to_csv(f'{saveloc}temp_hg123{tail}.csv')
        for name, source in self.data_AM['iad_sources'].items():
            filename = f'temp_{"hipp" if name == "HIPP2" else "gdr4"}{tail}.csv'
            source['data'].to_csv(saveloc + filename)
            solution = source.get('reduction_reference')
            metadata['iad_sources'][name] = {
                'filename': filename, 'observation_kind': source.get('observation_kind', 'residual'),
                'reference': reference_values(solution) if solution else None,
                'ref_epoch': float(solution['ref_epoch']) if solution else None,
                'tangent_reference': source.get('tangent_reference'),
                'epoch_origin': float(source['epoch_origin']),
                'ndata': len(source['data']),
            }
            description = metadata['iad_sources'][name]
            # Preserve the raw reader's identity, preparation and plotting
            # choices without copying its audit dataframes into every worker.
            for key in ('input_format', 'input_filename', 'input_path', 'source_id',
                        'time_scale', 'display_binning', 'processing',
                        'quality_filters', 'provenance'):
                if key in source:
                    description[key] = metadata_value(source[key])
            # Gaia IDs and nanosecond counters can exceed float64's exact
            # integer range. Keep their original integer dtype on CSV reload.
            description['integer_dtypes'] = {
                column: str(source['data'][column].dtype)
                for column in ('IORB', 'source_id', 'transit_id', 'solution_id',
                               'obs_time_tcb')
                if column in source['data']
                and pd.api.types.is_integer_dtype(source['data'][column].dtype)}
        if self.AM_cats:
            self.AM_gost.to_csv(f'{saveloc}temp_gost{tail}.csv')
            self.AM_astro.to_csv(f'{saveloc}temp_astro{tail}.csv')
            np.save(f'{saveloc}temp_AM_inv_COV{tail}', self.AM_inv_COV)
            np.savetxt(f'{saveloc}temp_AM_log_det_COV{tail}.csv', self.AM_log_det_COV)
        for name, source in self.data_AM['catalog_sources'].items():
            filename = f'temp_AM_catalog_{name}{tail}.npz'
            np.savez(saveloc + filename, observed=source['observed'], mask=source['mask'],
                     covariance=source['covariance'], inv_covariance=source['inv_covariance'],
                     log_det_covariance=source['log_det_covariance'], GSV=source['GSV'])
            metadata['catalog_sources'][name] = {
                'filename': filename, 'epoch': float(source['epoch']),
                'row': int(source['row']), 'cov_idx': int(source['cov_idx']), 'ndata': 5,
            }
        # The metadata contains only normalized values required by the model.
        metadata['projection_reference'] = {
            key: float(value) for key, value in metadata['projection_reference'].items()
            if key in ('ra', 'dec', 'tangent_dec')}
        with open(f'{saveloc}temp_AM_metadata{tail}.json', 'w') as stream:
            json.dump(metadata, stream, allow_nan=False)

    def _write_data_AM(self, f, saveloc, tail):
        with open(get_support('astrometry/constants.scr')) as stream:
            f.write(stream.read())
        f.write(f'''
import json
from astroemperor.astrometry.joint_astrometry import elapsed_in_scale
with open({(saveloc + 'temp_AM_metadata' + tail + '.json')!r}) as _metadata_file:
    AM_METADATA = json.load(_metadata_file)
_AM_DATA_PATH = {saveloc!r}
AM_cats_ = list(AM_METADATA['catalog_sources'])
AM_catalogs_ = np.asarray(AM_METADATA['reference_rows'], dtype=float)
AM_iref_ = AM_METADATA['fit_index']
AM_catalogs_times = AM_catalogs_[:, 0]
AM_ref_epoch_ = AM_METADATA['fit_epoch']
AM_catalogs_times_refed = AM_catalogs_times - AM_ref_epoch_
AM_catalogs_obs_ref = np.asarray(AM_METADATA['fit_values'], dtype=float)
AM_PLX_ref = AM_catalogs_obs_ref[2]
AM_PROJECTION_REFERENCE = AM_METADATA['projection_reference']
common_t = AM_METADATA['common_t']
AM_ORBIT_TIME_SCALE = AM_METADATA.get('orbit_time_scale', 'tcb')
IAD_SOURCES = {{}}
CATALOG_SOURCES = {{}}
SOURCE_SLICES = {{}}
_time_parts = []
_orbit_parts = []
_time_offset = 0
for _name, _description in AM_METADATA['iad_sources'].items():
    _source = dict(_description)
    _source['data'] = pd.read_csv(_AM_DATA_PATH + _source['filename'], index_col=0,
                                  dtype=_source.get('integer_dtypes', {{}}))
    _times = _source['data']['BJD'].values
    _source['slice'] = SOURCE_SLICES[_name] = slice(_time_offset, _time_offset + len(_times))
    _time_parts.append(_times)
    _orbit_parts.append(elapsed_in_scale(_times, common_t, AM_ORBIT_TIME_SCALE,
                                        _source.get('time_scale', 'tcb')))
    _time_offset += len(_times)
    if _source['reference'] is not None:
        _source['reference'] = np.asarray(_source['reference'], dtype=float)
    IAD_SOURCES[_name] = _source
for _name, _description in AM_METADATA['catalog_sources'].items():
    _source = dict(_description)
    with np.load(_AM_DATA_PATH + _source['filename']) as _catalog_file:
        _source.update({{key: _catalog_file[key].copy() for key in _catalog_file.files}})
    _source['log_det_covariance'] = float(_source['log_det_covariance'])
    CATALOG_SOURCES[_name] = _source
data_iad_gost = (pd.read_csv(_AM_DATA_PATH + 'temp_gost{tail}.csv', index_col=0)
                 if CATALOG_SOURCES else pd.DataFrame(columns=['BJD', 'CPSI', 'SPSI', 'parf']))
time_iad_gost = data_iad_gost['BJD'].to_numpy(dtype=float)
if CATALOG_SOURCES:
    SOURCE_SLICES['GOST'] = slice(_time_offset, _time_offset + len(time_iad_gost))
    _time_parts.append(time_iad_gost)
    _orbit_parts.append(elapsed_in_scale(time_iad_gost, common_t, AM_ORBIT_TIME_SCALE))
time_iad_all = np.concatenate(_time_parts)
AM_ORBIT_ELAPSED = np.concatenate(_orbit_parts)
N_IAD = len(time_iad_all)
N_GOST = len(time_iad_gost)
_empty_iad = pd.DataFrame(columns=['BJD', 'IORB', 'EPOCH', 'PARF', 'CPSI', 'SPSI', 'RES', 'SRES'])
data_iad_hipp = IAD_SOURCES['HIPP2']['data'] if 'HIPP2' in IAD_SOURCES else _empty_iad.copy()
data_iad_gdr4 = IAD_SOURCES['GDR4']['data'] if 'GDR4' in IAD_SOURCES else _empty_iad.copy()
N_HIPP, N_GDR4 = len(data_iad_hipp), len(data_iad_gdr4)
time_iad_hipp = data_iad_hipp['BJD'].to_numpy(dtype=float)
time_iad_gost_refed = time_iad_gost - AM_ref_epoch_
CPSI_HIPP_ = data_iad_hipp['CPSI'].to_numpy(dtype=float)
SPSI_HIPP_ = data_iad_hipp['SPSI'].to_numpy(dtype=float)
EPOCH_HIPP_ = data_iad_hipp['EPOCH'].to_numpy(dtype=float)
PARF_HIPP_ = data_iad_hipp['PARF'].to_numpy(dtype=float)
RES_HIPP_ = data_iad_hipp['RES'].to_numpy(dtype=float)
SRES_HIPP_ = data_iad_hipp['SRES'].to_numpy(dtype=float)
CPSI_GOST_ = data_iad_gost['CPSI'].to_numpy(dtype=float)
SPSI_GOST_ = data_iad_gost['SPSI'].to_numpy(dtype=float)
PARF_GOST_ = data_iad_gost['parf'].to_numpy(dtype=float)
AM_GSV = {{name: source['GSV'] for name, source in CATALOG_SOURCES.items()}}
GAIA_CATS = {{name: {{'mask': source['mask'], 'row': source['row'], 'cov_idx': source['cov_idx']}}
             for name, source in CATALOG_SOURCES.items()}}
mask_GDR2 = CATALOG_SOURCES['GDR2']['mask'] if 'GDR2' in CATALOG_SOURCES else np.zeros(N_GOST, dtype=bool)
mask_GDR3 = CATALOG_SOURCES['GDR3']['mask'] if 'GDR3' in CATALOG_SOURCES else np.zeros(N_GOST, dtype=bool)
if CATALOG_SOURCES:
    AM_astro_gost = pd.read_csv(_AM_DATA_PATH + 'temp_astro{tail}.csv', index_col=0)
    AM_inv_COV = np.load(_AM_DATA_PATH + 'temp_AM_inv_COV{tail}.npy')
    AM_log_det_COV = np.atleast_1d(np.loadtxt(_AM_DATA_PATH + 'temp_AM_log_det_COV{tail}.csv'))
else:
    AM_astro_gost = pd.DataFrame()
    AM_inv_COV = np.empty((0, 5, 5))
    AM_log_det_COV = np.empty(0)
''')
        if not self.AM_hg123.empty:
            f.write(f"data_hg123 = pd.read_csv({(saveloc + 'temp_hg123' + tail + '.csv')!r}, index_col=0)\n")
        else:
            f.write("data_hg123 = pd.DataFrame(AM_catalogs_, columns=['ref_epoch', 'ra', 'dec', 'parallax', 'pmra', 'pmdec', 'radial_velocity'])\n")





    def _write_instrument_block(self, stream, block):
        for instrument in range(1, self.nins__ + 1):
            block.write_model(stream, number_=instrument)

    @property
    def orbit_transforms(self):
        return [(b.slice, b.parameterisation) for b in self if b.type_ == 'Keplerian'
                and b.astrometry_bool and b.parameterisation not in (0, 5)]

    def _write_model_RV(self, f, model_func_name):
        f.write(f'''

from astroemperor.param_repo import ParameterLayout, physical_orbit_parameters
_rv_parameter_layout = ParameterLayout(mod_fixed_)
_rv_orbit_transforms = {self.orbit_transforms!r}

def {model_func_name}(theta):
    theta = (_rv_parameter_layout.expand(theta, dtype=None) if _rv_parameter_layout.nfull
             else np.asarray(theta))

    model0 = np.zeros(ndat)
    err20 = YERR_ ** 2
''')

        if self.orbit_transforms:
            f.write('    theta = physical_orbit_parameters(theta, _rv_orbit_transforms)\n')
        if self.joint_astrometry:
            f.write('    model0 += joint_rv_barycentric(theta)\n')

        for b in self:
            if b.type_ == 'Keplerian':
                if self.joint_astrometry:
                    f.write(f'    model0 += orbital_rv(theta[{b.slice!r}])\n')
                    continue
                b.write_model(f)

            elif b.type_ in ('Offset', 'Jitter'):
                self._write_instrument_block(f, b)

            elif b.type_ in ('Sinusoid', 'MagneticCycle', 'Acceleration'):
                b.write_model(f)

            elif b.type_ == 'StellarActivity':
                f.write(f'''
    theta_sa = theta[{b.slice}]
''')
                sai_count = 1
                for n in range(self.nins__):
                    for _ in range(self.cornums[n]):
                        b.write_model(f, number_=sai_count)
                        sai_count += 1

            elif b.type_ == 'StellarActivityPRO':
                f.write(f'''
    theta_sa = theta[{b.slice}]
''')
                                


            elif b.type_ == 'MOAV':
                f.write('''
    # add residuals for moav
    residuals = Y_ - model0

''')
                if b.is_global:
                    b.write_model(f)

                else:
                    self._write_instrument_block(f, b)

        f.write('''
    return model0, err20


''')


    def _write_model_RV_GP(self, f):
        if not self.switch_RV_celerite:
            return
        f.write('''

''')
        if self.switch_plot:
            f.write(open(get_support('kernels/00plot.kernel')).read())
        else:
            kernel_string0, kernel_string1 = (
                Path(filename).read_text() for filename in self.temp_kernels
            )
            f.write(open(get_support('kernels/00.kernel')).read().format(kernel_string0,
                                                                        kernel_string1,
                                                                        self.rv_gp_slice))


    def _write_joint_astrometry(self, f, saveloc, tail, mapped=False):
        from .astrometry.joint_astrometry import JointAstrometry

        settings = self.joint_astrometry
        offset = next(block for block in self if block.type_ == 'AstrometryOffset')
        block = next(block for block in self if block.type_ == 'JointAstrometry')
        noise_indices = {
            (parameter.noise_mission, parameter.noise_kind): block.slice.start + i
            for i, parameter in enumerate(block)
            if getattr(parameter, 'noise_kind', None) in ('jitter', 'error_scale')
        }
        indices = {}
        for dataset in settings['datasets']:
            mission = 'gaia' if dataset == 'Gaia DR4' else 'hipparcos'
            indices[dataset] = tuple(noise_indices[mission, kind]
                                     for kind in ('jitter', 'error_scale'))
        runtime = JointAstrometry(
            settings['datasets'], settings['reference'], settings['phase_epoch'], offset.slice,
            block.slice.start, indices, [b.slice for b in self if b.type_ == 'Keplerian'],
            orbit_time_scale=settings['rv_time_scale'])
        runtime.orbit_transforms = self.orbit_transforms
        grid = settings.get('gdr4_transit_grid')
        if grid is not None:
            runtime.terms['Gaia DR4'].transit_orbit_grid = grid
        filename = f'{saveloc}joint_astrometry{tail}.pkl'
        with open(filename, 'wb') as stream:
            pickle.dump(runtime, stream)
        f.write('''
import pickle
from astroemperor.param_repo import ParameterLayout
_joint_parameter_layout = ParameterLayout(mod_fixed_)
''')
        if mapped:
            import joblib
            # Protocol-independent memory mapping for nested numerical
            # arrays. Keep the original pickle for reports and reloads.
            shared = filename + '.joblib'
            joblib.dump(runtime, shared, compress=0)
            f.write(f'''
if globals().get('_likelihood_worker', False):
    import joblib
    joint_astrometry = joblib.load({shared!r}, mmap_mode='r')
else:
''')
        prefix = '    ' if mapped else ''
        f.write(f'''
{prefix}with open({filename!r}, 'rb') as stream:
{prefix}    joint_astrometry = pickle.load(stream)

joint_rv_times = np.array({np.asarray(settings['rv_times'], dtype=float).tolist()!r}, dtype=float)


def loglike_AM_components(theta, return_diagnostics=False):
    expanded = _joint_parameter_layout.expand(theta, allow_full=False)
    return joint_astrometry.components(expanded, return_diagnostics)


def loglike_AM(theta):
    return sum(loglike_AM_components(theta).values())
''')
        # Bind this run's physical RV epochs once, outside the likelihood loop.
        with open(get_support('astrometry/orbital_rv.scr')) as stream:
            f.write(stream.read())
        with open(get_support('astrometry/joint_rv.scr')) as stream:
            f.write(stream.read())

    def _write_model_AM(self, f):
        offset = next((block for block in self if block.type_ == 'AstrometryOffset'), None)
        jitter = next((block for block in self if block.type_ == 'AstrometryJitter'), None)
        if offset is None or jitter is None:
            raise ValueError('Astrometry requires offset and active-source jitter blocks')
        indices = {name: jitter.slice.start + index
                   for index, name in enumerate(jitter.jitter_sources)
                   if jitter[index].noise_kind == 'jitter'}
        scalar_indices = {name: jitter.slice.start + index
                          for index, name in enumerate(jitter.jitter_sources)
                          if jitter[index].noise_kind == 'error_scale'}
        required = set(self.data_AM['iad_sources'])
        if self.AM_cats:
            required.add('CATALOGUES')
        if set(indices) | set(scalar_indices) != required:
            raise ValueError('Astrometry jitter sources do not match the selected measurements')
        kepler_slices = [block.slice for block in self if block.type_ == 'Keplerian']
        f.write(f'\nAM_OFFSET_SLICE = {offset.slice!r}\n')
        f.write(f'AM_KEPLER_SLICES = {kepler_slices!r}\n')
        f.write(f'AM_ORBIT_TRANSFORMS = {self.orbit_transforms!r}\n')
        f.write(f'AM_JITTER_INDICES = {indices!r}\n')
        f.write(f'AM_SCALAR_INDICES = {scalar_indices!r}\n')
        with open(get_support('astrometry/model.scr')) as stream:
            f.write(stream.read())




    def display_math(self):
        return ' + '.join(self.get_attr_block('math_display_'))    


    def _init_blocks(self, bloques):
        self.bloques = bloques
        self.bloques_model = []
        self.bloques_data = []
        #self.bloques_error = []


    def _init_data_RV(self, data):
        # TODO handle through DataHandler object
        if data is None:
            return
        self.data = data

        self.x = self.data['BJD'].values
        self.y = self.data['RV'].values
        self.yerr = self.data['eRV'].values

        self.ndata_RV = len(self.x)
        self.ndata = self.ndata_RV + self.ndata_am
        self.switch_plot = False

        self.switch_RV = True
        

    def _init_data_AM(self, data_AM):
        self.joint_astrometry = None
        if data_AM is None or not data_AM.get('use', True):
            return
        self.data_AM = data_AM
        self.joint_astrometry = data_AM.get('joint_astrometry')
        if self.joint_astrometry:
            self.ndata_am = sum(dataset.observed.size
                                for dataset in self.joint_astrometry['datasets'].values())
            self.ndata = self.ndata_RV + self.ndata_am
            self.switch_AM = True
            return
        self.AM_hg123 = data_AM['df_hg123']
        self.AM_hipp = data_AM['df_hipp']
        self.AM_gost = data_AM['df_gost']
        self.AM_astro = data_AM['df_astro']
        self.AM_cats = list(data_AM['catalog_sources'])
        self.common_t = data_AM['common_t']
        self.AM_GSV = data_AM['AM_GSV']
        self.AM_inv_COV = data_AM['AM_inv_COV']
        self.AM_log_det_COV = data_AM['AM_log_det_COV']
        self.mask_GDR2 = data_AM['mask_GDR2']
        self.mask_GDR3 = data_AM['mask_GDR3']
        self.ndata_am = sum(len(source['data']) for source in data_AM['iad_sources'].values()) + 5 * len(self.AM_cats)
        self.ndata = self.ndata_RV + self.ndata_am
        self.switch_AM = bool(self.ndata_am)



    def _init_data_PM(self, data_PM):
        # TODO handle through DataHandler object
        pass


    def get_dependencies(self):
        arr = self.get_attr_block('dependencies')
        flattened = [item for sublist in arr for item in sublist]
        flattened += self.dependencies

        return np.unique(flattened)


    def get_constants(self):
        for c in self.model_constants:
            if type(self.model_constants[c])==np.ndarray:
                self.model_constants[c] = list(self.model_constants[c])

        return self.model_constants


    def get_attr_param(self, call, flat=False):
        a = [b.get_attr(call) for b in self]
        if flat:
            a = [item for sublist in a for item in sublist]
        return a


    def get_attr_block(self, call):
        return [getattr(b, call) for b in self]


    def __getitem__(self, n):
        return self.bloques[n]

    def __iter__(self):
        return iter(self.bloques)

    def __repr__(self):
        return f"{self.get_attr_block('name_')}({self.ndim__})"
