import os
import sys
from pathlib import Path
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location

import pandas as pd
import numpy as np
import tracemalloc
from termcolor import colored
from sklearn.mixture import GaussianMixture
from contextlib import contextmanager
from tabulate import tabulate
from .globals import _OS_ROOT, terminal_width
from .astrometry.gaia_iad import export_gaia_iad, read_gaia_epoch_csv, read_gaia_iad_metadata
from .astrometry.astrometry_geometry import validate_tangent_origin
from .astrometry.catalogue_inputs import (
    read_catalogue_table, gaia_reference_id, newest_catalogue_reference,
)
from .globals import DAYS_PER_YEAR, MAS_PER_DEG


def get_support(path):
    return os.path.join(_OS_ROOT, 'support', path)


def get_run_temp_directory(location):
    """Resolve the shared temporary directory from a run or model output path."""
    output = Path(location).resolve()
    if output.name.startswith('k') and output.name[1:].isdigit():
        output = output.parent
    directory = output / 'temp'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_generated_module(filename, prefix='_astroemperor_generated_'):
    """Load generated source by path without changing sys.path or writing pyc files."""
    filename = str(Path(filename).resolve())
    name = prefix + sha256(filename.encode()).hexdigest()[:20]
    spec = spec_from_file_location(name, filename)
    module = module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(Path(filename).read_text(), filename, 'exec'), module.__dict__)
    except Exception:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


class DataWrapper(object):
    ASTROMETRY_KEYS = ('ra', 'dec', 'parallax', 'pmra', 'pmdec')
    IAD_COLUMNS = ('BJD', 'EPOCH', 'PARF', 'CPSI', 'SPSI', 'RES', 'SRES')
    GAIA_CATALOGUES = ('GDR2', 'GDR3')

    def __init__(self, target_name, read_loc='', include=None,
                 astrometry_data=None, astrometry_reference=None,
                 astrometry_solutions=None, astrometry_iad_options=None,
                 activity_config=None):
        """Load selected observations independently of their reference metadata.

        ``astrometry_data=None`` prefers raw GDR4 CSV (or legacy IAD), adding HIPP2 when present;
        without GDR4, GOST selects the DR2/DR3 catalogue path. Explicit selections
        use hipp2_iad/gdr4_iad booleans and a catalogues sequence.
        Reference solutions contain ref_epoch (JD), ra/dec (degrees), parallax
        (mas), and pmra/pmdec (mas/year). pmra includes cos(dec).
        """
        self.target_name = target_name
        if activity_config is not None and not isinstance(activity_config, dict):
            raise ValueError('activity_config must be None or a mapping')
        # None keeps the complete legacy reader path, including its headerless
        # input and normalization semantics. An empty mapping explicitly opts in.
        self.activity_config = activity_config
        self.astrometry_data = self._am_selection(astrometry_data)
        self.astrometry_reference = astrometry_reference
        if astrometry_iad_options is not None and not isinstance(astrometry_iad_options, dict):
            raise ValueError('astrometry_iad_options must be a mapping of IAD source options')
        self.astrometry_iad_options = {}
        for name, options in (astrometry_iad_options or {}).items():
            name = self._am_name(name)
            if name not in ('HIPP2', 'GDR4') or not isinstance(options, dict):
                raise ValueError('IAD options must name HIPP2 or GDR4 and contain a mapping')
            options = dict(options)
            kind = options.get('observation_kind', 'residual')
            if kind not in ('residual', 'along_scan_position'):
                raise ValueError('Unknown IAD observation_kind for ' + name)
            # Raw Gaia CSV supplies its own observation kind and tangent point.
            # Leave an omitted kind unset until the selected input is known.
            if kind == 'along_scan_position' and (name != 'GDR4' or 'ra0' in options or 'dec0' in options):
                ra, dec = self._iad_tangent_origin(name, options)
                options.update(ra0=ra, dec0=dec)
            self.astrometry_iad_options[name] = options
        if astrometry_solutions is not None and not isinstance(astrometry_solutions, dict):
            raise ValueError('astrometry_solutions must be a mapping of named solutions')
        self.astrometry_solutions = {}
        for name, solution in (astrometry_solutions or {}).items():
            key = self._am_name(name)
            if key in self.astrometry_solutions:
                raise ValueError('Duplicate astrometric reference solution: ' + key)
            if not isinstance(solution, dict):
                raise ValueError('Reference solution for ' + key + ' must be a mapping')
            self.astrometry_solutions[key] = dict(solution)
        self.modes = {'RV':{'PATH':f'{read_loc}datafiles/{self.target_name}/RV/',
                            'KEY':'RV',
                            },
                      'PM':{'PATH':f'{read_loc}datafiles/{self.target_name}/PM/',
                            'KEY':'PM',
                            },
                      'AM':{'PATH':f'{read_loc}datafiles/{self.target_name}/AM/',
                            'KEY':'AM',
                            },
                      }

        self.RV_empty_lists = ['ndata', 'ncols', 'nsai', 'data', 'labels',
                               'RV_sets']
        
        self.PM_empty_lists = []

        self.AM_empty_lists = ['AM_labels', 'AM_sets']

        self.include = tuple(include or ())

        self.activate()


    def activate(self):
        for m in self:
            m['use'] = False
            m['filenames'] = []
            m['logger_msg'] = ''
            for attribute in getattr(self, f"{m['KEY']}_empty_lists"):
                m[attribute] = []
            if m['KEY'] == 'AM':
                self.AM_set_data_constants()
            if m['KEY'] not in self.include:
                continue
            p = m['PATH']
            if os.path.isdir(p):
                m['filenames'] = [fn for fn in sorted(os.listdir(p))
                                  if not fn.startswith('.') and os.path.isfile(os.path.join(p, fn))]
            if m['KEY'] == 'AM':
                # Explicit requests must be validated even when AM/ is absent.
                m['logger_msg'] = self.mk_AM()
                continue
            m['use'] = bool(m['filenames'])
            if m['use']:
                m['logger_msg'] = getattr(self, f"mk_{m['KEY']}")()

    @staticmethod
    def _am_name(name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Astrometric solution names must be nonempty strings')
        name = name.strip().upper()
        return {'HIP': 'HIPP2', 'HIP2': 'HIPP2', 'HIPP': 'HIPP2'}.get(name, name)

    @classmethod
    def _am_selection(cls, selection):
        if selection is None:
            return None
        if not isinstance(selection, dict):
            raise ValueError('astrometry_data must be None or a component mapping')
        unknown = set(selection) - {'hipp2_iad', 'catalogues', 'gdr4_iad'}
        if unknown:
            raise ValueError('Unknown astrometry_data keys: ' + ', '.join(sorted(unknown)))
        result = {}
        for key in ('hipp2_iad', 'gdr4_iad'):
            value = selection.get(key, False)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(key + ' must be a boolean')
            result[key] = bool(value)
        cats = selection.get('catalogues', ())
        if isinstance(cats, str) or not isinstance(cats, (list, tuple)):
            raise ValueError('catalogues must be a list or tuple of GDR2/GDR3 names')
        cats = tuple(cls._am_name(cat) for cat in cats)
        if len(set(cats)) != len(cats) or set(cats) - set(cls.GAIA_CATALOGUES):
            raise ValueError('catalogues must contain GDR2 and/or GDR3 without duplicates')
        result['catalogues'] = tuple(cat for cat in cls.GAIA_CATALOGUES if cat in cats)
        return result
        

    def mk_RV(self):
        if self.activity_config is not None:
            return self._mk_RV_diagnostics()
        m = self['RV']
        str2prt = ''
        for file in m['filenames']:
            data = np.loadtxt('{0}{1}'.format(m['PATH'], file), ndmin=2)
            ndat, ncol = data.shape

            m['ndata'].append(ndat)
            m['ncols'].append(ncol)
            m['labels'].append(file)

            names = ['BJD', 'RV', 'eRV']

            # identify and name SAI
            nsa = ncol - 3
            if nsa > 0:
                names.extend(f"Staract {len(m['ndata'])} {j}" for j in range(nsa))

            m['nsai'].append(nsa)

            # make dataframe
            df = pd.DataFrame(data, columns=names)
            
            if abs(df.mean()['RV']) > 1e-6:
                df['RV'] -= df.mean()['RV']

            for nam in names:
                if nam[:3] == 'Sta':
                    #if abs(df.mean()[nam]) > 1e-6:
                    df[nam] -= df.mean()[nam]
                    df[nam] = (df[nam] - df.min()[nam]) /(df.max()[nam]-df.min()[nam]) * (df.max()['RV'] - df.min()['RV']) + df.min()['RV']
                    #df[nam] = df[nam] / (df.max()[nam] - df.min()[nam])

            # create another column containing flags for the instrument
            df.insert(loc=3, column='Flag', value=np.ones(ndat, int) * len(m['ndata']))
            
            m['data'].append(df)
            str2prt += f'\nReading data from {file}'

        return str2prt


    def _mk_RV_diagnostics(self):
        """Preserve raw activity data outside the positional fitting frame."""
        from .cloak.activity_inputs import read_activity_rv

        m = self['RV']
        m['diagnostics'] = []
        message = ''
        for instrument, filename in enumerate(m['filenames'], 1):
            diagnostic, indices = read_activity_rv(
                os.path.join(m['PATH'], filename), instrument, self.activity_config)
            m['diagnostics'].append(diagnostic)
            row_indices = diagnostic['model_row_indices']
            if not len(row_indices):
                raise ValueError('No finite RV observations with positive errors in ' + filename)
            rv = diagnostic['rv'][row_indices].copy()
            rv -= np.mean(rv)
            columns = {'BJD': diagnostic['time'][row_indices],
                       'RV': rv, 'eRV': diagnostic['rv_error'][row_indices],
                       'Flag': np.full(len(row_indices), instrument, dtype=int)}
            for j, entry in enumerate(indices):
                raw = entry['values'][row_indices]
                span = np.ptp(raw)
                # Diagnostics retain the original units; this frame preserves
                # the legacy SA range normalization for eligible regressors.
                columns['Staract {} {}'.format(instrument, j)] = (
                    (raw - np.min(raw)) / span * np.ptp(rv) + np.min(rv))
                entry['model_column'] = 'Staract {} {}'.format(instrument, j)
            frame = pd.DataFrame(columns, index=row_indices)
            m['data'].append(frame)
            m['ndata'].append(len(row_indices))
            m['ncols'].append(3 + len(indices))
            m['nsai'].append(len(indices))
            m['labels'].append(filename)
            message += '\nReading data from ' + filename
        self.diagnostic_data = m['diagnostics']
        return message


    def mk_AM(self):
        m = self['AM']
        message = self.AM_load_files()
        if m['use']:
            self.AM_process_data()
            times = [source['data']['BJD'].values for source in m['iad_sources'].values()]
            if m['AM_cata']:
                times.append(m['df_gost']['BJD'].values)
            m['common_t'] = min(float(t.min()) for t in times)
        return message


    def AM_process_data(self):
        m = self['AM']
        self.astrometry_hg123()
        if m['AM_hipp']:
            self.astrometry_hipp()
        if m['AM_gdr4']:
            self.astrometry_gdr4_iad()
        if m['AM_cata']:
            self.astrometry_astro()
            self.astrometry_gost()


    def AM_load_files(self):
        m = self['AM']
        inventory = self._am_file_inventory()
        loaded = []
        selection, identifier, options = self._select_am_inputs(inventory)
        if not (selection['hipp2_iad'] or selection['gdr4_iad'] or selection['catalogues']):
            m['selection'] = dict(selection)
            return ''
        self._prepare_gdr4_input(inventory, loaded, selection, identifier, options)
        solutions, anchor, required = self._am_reference_inputs(inventory, loaded, selection)
        self._configure_am_references(selection, solutions, anchor, required)
        self._load_am_measurements(inventory, loaded, identifier, solutions)
        return ''.join('\nReading data from ' + filename for filename in loaded)

    def _am_file_inventory(self):
        m = self['AM']
        inventory = {}
        for file in m['filenames']:
            identifier = file.split('_')[-1]
            inventory.setdefault(identifier, []).append(file)
        m['available'] = {key: tuple(files) for key, files in inventory.items()}
        return inventory


    def _load_am_table(self, inventory, loaded, identifier, whitespace=True):
        m = self['AM']
        files = inventory.get(identifier, ())
        if len(files) != 1:
            raise ValueError('Expected one ' + identifier + ' file in ' + m['PATH'])
        filename = files[0]
        loaded.append(filename)
        frame = pd.read_csv(os.path.join(m['PATH'], filename),
                            sep=r'\s+' if whitespace else ',',
                            comment='#',
                            dtype={'ID': str, 'source_id': str}
                            if identifier in ('hipgaia.hg123', 'catalogue.hg234') else None)
        frame.columns = frame.columns.astype(str).str.strip()
        return frame


    def _select_am_inputs(self, inventory):
        gdr4_options = self.astrometry_iad_options.get('GDR4', {})
        input_format = gdr4_options.get('input_format', 'auto')
        if input_format not in ('auto', 'csv', 'abs'):
            raise ValueError('GDR4 input_format must be auto, csv, or abs')
        gdr4_identifier = ('gdr4.csv' if input_format == 'csv' or (
            input_format == 'auto' and inventory.get('gdr4.csv')) else 'gdr4.abs')

        selection = self.astrometry_data
        if selection is None:
            has_gdr4 = bool(inventory.get(gdr4_identifier))
            selection = {
                'hipp2_iad': bool(inventory.get('hip2.abs') or inventory.get('hip2r.abs')),
                'gdr4_iad': has_gdr4,
                'catalogues': self.GAIA_CATALOGUES if not has_gdr4 and inventory.get('gost.csv') else (),
            }
        return selection, gdr4_identifier, gdr4_options


    def _prepare_gdr4_input(self, inventory, loaded, selection, gdr4_identifier, gdr4_options):
        m = self['AM']
        # Normalize raw measurements before resolving references: unlike .abs
        # residuals, centroid_pos_al needs a physical fit anchor, not a GDR4
        # reduction solution. The CSV's origin always remains authoritative.
        if selection['gdr4_iad']:
            if gdr4_identifier == 'gdr4.csv':
                files = inventory.get(gdr4_identifier, ())
                if len(files) != 1:
                    raise ValueError('Expected one gdr4.csv file in ' + m['PATH'])
                filename = files[0]
                reader_options = {key: value for key, value in gdr4_options.items()
                                  if key != 'input_format'}
                prepared = read_gaia_epoch_csv(os.path.join(m['PATH'], filename), reader_options)
                loaded.append(filename)
                m['gdr4_preparation'] = prepared
                m['df_gdr4'] = prepared['data']
                self.astrometry_iad_options['GDR4'] = dict(
                    gdr4_options, observation_kind='along_scan_position',
                    ra0=prepared['tangent_reference']['ra'],
                    dec0=prepared['tangent_reference']['dec'], time_scale='tcb',
                    epoch_origin=prepared['epoch_origin'])
            else:
                files = inventory.get(gdr4_identifier, ())
                if len(files) == 1:
                    sidecar = os.path.join(m['PATH'], files[0] + '.meta.json')
                    if os.path.isfile(sidecar):
                        preparation = read_gaia_iad_metadata(os.path.join(m['PATH'], files[0]))
                        if not isinstance(preparation, dict):
                            raise ValueError('GDR4 compatibility metadata must be a mapping')
                        metadata_options = {key: preparation[key] for key in (
                            'observation_kind', 'ra0', 'dec0', 'time_scale',
                            'epoch_origin', 'display_binning') if key in preparation}
                        for key, value in metadata_options.items():
                            if key in gdr4_options and gdr4_options[key] != value:
                                raise ValueError('GDR4 option conflicts with compatibility metadata: ' + key)
                        self.astrometry_iad_options['GDR4'] = dict(metadata_options, **gdr4_options)
                        m['gdr4_preparation'] = preparation


    def _is_absolute_iad(self, name):
        return self.astrometry_iad_options.get(name, {}).get('observation_kind') == 'along_scan_position'


    def _am_reference_inputs(self, inventory, loaded, selection):
        m = self['AM']
        solutions = dict(self.astrometry_solutions)
        required = set()
        required.update(selection['catalogues'])
        required.update(name for name, key in (('HIPP2', 'hipp2_iad'), ('GDR4', 'gdr4_iad'))
                        if selection[key] and not self._is_absolute_iad(name))
        anchor = self.astrometry_reference
        if isinstance(anchor, str):
            required.add(self._am_name(anchor))
        elif anchor is not None and not isinstance(anchor, dict):
            raise ValueError('astrometry_reference must be a solution name, mapping, or None')

        absolute_requested = any(self._is_absolute_iad(name) and selection[key]
                                 for name, key in (('HIPP2', 'hipp2_iad'), ('GDR4', 'gdr4_iad')))
        need_anchor = absolute_requested and anchor is None and not solutions
        need_table = bool(selection['catalogues']) or bool(required - set(solutions)) or need_anchor
        # A present hg234 table owns the default reference even when the
        # selected measurements still use older catalogue solutions.
        preferred = bool(inventory.get('hipgaia.catalogues') or inventory.get('catalogue.hg234'))
        need_table = need_table or (anchor is None and preferred)
        identifier = next((name for name in ('hipgaia.catalogues', 'catalogue.hg234', 'hipgaia.hg123')
                           if inventory.get(name)), 'hipgaia.catalogues')
        if need_table and inventory.get(identifier):
            files = inventory[identifier]
            if len(files) != 1:
                raise ValueError('Expected one ' + identifier + ' file in ' + m['PATH'])
            filename = files[0]
            frame, names = read_catalogue_table(os.path.join(m['PATH'], filename))
            loaded.append(filename)
            m['df_hg123'] = frame
            m['catalogue_path'] = os.path.join(m['PATH'], filename)
            m['catalogue_identifier'] = identifier
            m['catalog_rows'] = {name: index for index, name in enumerate(names)}
            for name, row in zip(names, frame.to_dict('records')):
                if name not in solutions:
                    solutions[name] = row
        if anchor is None:
            anchor = newest_catalogue_reference(solutions, include_hipparcos=True)
            if anchor is not None:
                required.add(anchor)

        return solutions, anchor, required


    def _configure_am_references(self, selection, solutions, anchor, required):
        m = self['AM']
        m['selection'] = dict(selection)
        m['cats'] = list(selection['catalogues'])
        m['AM_hipp'] = selection['hipp2_iad']
        m['AM_gdr4'] = selection['gdr4_iad']
        m['AM_cata'] = m['AM_astro'] = m['AM_gost'] = bool(m['cats'])
        m['use'] = bool(m['AM_hipp'] or m['AM_gdr4'] or m['AM_cata'])

        if anchor is None and not required:
            anchor = next((name for name in ('GDR4', 'GDR3', 'GDR2', 'HIPP2') if name in solutions), None)
            if anchor is None:
                raise ValueError('Absolute along-scan data require a physical astrometry_reference solution')
            required.add(anchor)
        for name in required:
            if name not in solutions:
                if name == 'GDR4':
                    raise ValueError(
                        'Missing GDR4 input metadata: set astrometry_iad_options["GDR4"] '
                        'with observation_kind="along_scan_position", ra0 and dec0 for '
                        'measured AL positions, or supply astrometry_solutions["GDR4"] '
                        'for residual IAD')
                raise ValueError('Missing reference solution for ' + name + '; supply astrometry_solutions')
            solutions[name] = self._am_solution(name, solutions[name])
        m['reference_solutions'] = {name: self._am_solution(name, solution)
                                    for name, solution in solutions.items() if name in required}
        if isinstance(anchor, dict):
            m['fit_reference'] = self._am_solution('fit reference', anchor)
        else:
            if anchor is None:
                anchor = next(name for name in ('GDR4', 'GDR3', 'GDR2', 'HIPP2') if name in required)
            anchor = self._am_name(anchor)
            m['fit_reference'] = dict(m['reference_solutions'][anchor])
            m['fit_reference_name'] = anchor


    def _load_am_measurements(self, inventory, loaded, gdr4_identifier, solutions):
        m = self['AM']
        for name, key, identifier in (('HIPP2', 'df_hipp', 'hip2.abs'), ('GDR4', 'df_gdr4', 'gdr4.abs')):
            if (name == 'HIPP2' and m['AM_hipp']) or (name == 'GDR4' and m['AM_gdr4']):
                if name == 'HIPP2' and not inventory.get(identifier):
                    identifier = 'hip2r.abs'
                if name != 'GDR4' or gdr4_identifier != 'gdr4.csv':
                    m[key] = self._load_am_table(inventory, loaded, identifier)
                if name == 'HIPP2':
                    m['hipp_input_path'] = os.path.join(m['PATH'], inventory[identifier][0])
        if m['AM_gdr4'] and m.get('gdr4_preparation'):
            # Earlier Gaia release IDs are not a DR4 crossmatch, even when the
            # integers happen to agree. Only DR4 metadata or an explicit
            # gdr4_source_id establishes that association.
            identity = self._validate_gaia_source(
                m['gdr4_preparation'], m['fit_reference'], m['fit_reference_name'])
            if 'GDR4' in solutions:
                identity = self._validate_gaia_source(
                    m['gdr4_preparation'], solutions['GDR4'], 'GDR4') or identity
            m['gaia_reference_identity'] = 'verified' if identity else 'unresolved'
        if m['AM_cata']:
            missing = set(m['cats']) - set(m['catalog_rows'])
            if missing:
                raise ValueError('Missing catalogue measurements for ' + ', '.join(sorted(missing)))
            m['df_gost'] = self._load_am_table(inventory, loaded, 'gost.csv', whitespace=False)

    def export_gdr4_iad(self, path):
        """Export prepared raw Gaia CCDs as .abs plus absolute-position metadata."""
        preparation = self['AM'].get('gdr4_preparation')
        if not preparation or 'data' not in preparation:
            raise ValueError('Load a raw GDR4 CSV before exporting compatibility IAD')
        return export_gaia_iad(preparation, path)

    @staticmethod
    def _validate_gaia_source(preparation, reference, reference_name=None):
        source_id = preparation.get('source_id')
        reference_id = gaia_reference_id(reference, reference_name, require_older_association=False)
        if source_id is not None and reference_id is not None:
            if reference_id != int(source_id):
                raise ValueError('Gaia CSV source_id ' + str(source_id)
                                 + ' does not match the reference source_id '
                                 + str(reference_id))
            return True
        return False

    def _am_solution(self, name, solution):
        if not isinstance(solution, dict):
            raise ValueError('Reference solution for ' + name + ' must be a mapping')
        result = dict(solution)
        required = ('ref_epoch',) + self.ASTROMETRY_KEYS
        try:
            values = np.asarray([result[key] for key in required], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Reference solution for ' + name + ' requires numeric ' + ', '.join(required)) from exc
        if not np.isfinite(values).all() or not -90 <= values[2] <= 90:
            raise ValueError('Invalid reference solution for ' + name)
        result.update(zip(required, values))
        if 'radial_velocity' in result:
            if result['radial_velocity'] is None or pd.isna(result['radial_velocity']):
                result.pop('radial_velocity')
            else:
                try:
                    result['radial_velocity'] = float(result['radial_velocity'])
                except (TypeError, ValueError) as exc:
                    raise ValueError('Invalid radial_velocity for ' + name) from exc
                if not np.isfinite(result['radial_velocity']):
                    raise ValueError('Invalid radial_velocity for ' + name)
        return result


    def mk_PM(self):
        raise NotImplementedError('Proper-motion observation loading is not implemented')


    def get_data__(self, sortby='BJD'):
        m = self['RV']
        df = pd.concat(m['data']).sort_values(sortby)
        m['common_t'] = df['BJD'].min()
        self['AM']['common_t'] = m['common_t']  # also pass to AM data
        df['BJD'] -= m['common_t']
        return df.fillna(0)


    def AM_set_data_constants(self):
        m = self['AM']
        for flag in ('AM_cata', 'AM_gost', 'AM_astro', 'AM_hipp', 'AM_gdr4', 'AM_relAst'):
            m[flag] = False
        for key in ('df_hg123', 'df_hipp', 'df_gdr4', 'df_gost', 'df_astro'):
            m[key] = pd.DataFrame()
        for key in ('available', 'selection', 'catalog_rows', 'reference_solutions',
                    'iad_sources', 'catalog_sources', 'AM_coeffs', 'AM_GSV', 'masks', '_dead_raw'):
            m[key] = {}
        m['cats'] = []
        m['fit_reference'] = None
        m['gdr4_preparation'] = None
        m['fit_reference_name'] = None
        m['catalogue_path'] = None
        m['catalogue_identifier'] = None
        m['gaia_reference_identity'] = 'unresolved'
        m['common_t'] = None
        m['AM_iref_'] = None
        m['AM_catalogs_'] = pd.DataFrame()
        m['AM_inv_COV'] = np.empty((0, 5, 5))
        m['AM_log_det_COV'] = np.empty(0)
        for cat in self.GAIA_CATALOGUES:
            m['mask_' + cat] = np.empty(0, dtype=bool)
            m['dead_' + cat.lower()] = pd.DataFrame(columns=['start', 'end'])
        m['projection_reference'] = None
        m['hipp_epoch'] = 2448348.75
        m['AM_GDR1_ref_ep'] = 2457023.5
        m['AM_GDR2_ref_ep'] = 2457206
        m['gdr2_baseline'] = 2457532
        m['AM_GDR3_ref_ep'] = 2457388.5
        m['gdr3_baseline'] = 2457902
        m['AM_GDR4_ref_ep'] = 2457936.875  # J2017.5, JD in TCB
        m['gdr4_baseline'] = 2458869


    def astrometry_hg123(self):
        m = self['AM']
        # Compatibility views for the existing generated model. Named reference
        # metadata remains authoritative for independently selected inputs.
        frame = m['df_hg123']
        if not frame.empty:
            columns = ['ref_epoch'] + list(self.ASTROMETRY_KEYS) + ['radial_velocity']
            m['AM_catalogs_'] = frame.reindex(columns=columns).copy()
            m['AM_iref_'] = m['catalog_rows'].get(m['fit_reference_name'])


    def astrometry_astro(self):
        m = self['AM']
        indices = [m['catalog_rows'][cat] for cat in m['cats']]
        frame = m['df_hg123'].iloc[indices][list(self.ASTROMETRY_KEYS)].astype(float).copy()
        anchor = m['fit_reference']
        dec = anchor['dec']
        m['projection_reference'] = dict(anchor, tangent_dec=float(dec))
        frame['ra'] = (frame['ra'] - anchor['ra']) * np.cos(np.deg2rad(dec)) * MAS_PER_DEG
        frame['dec'] = (frame['dec'] - anchor['dec']) * MAS_PER_DEG
        frame.rename(columns={'ra': 'dra', 'dec': 'ddec'}, inplace=True)
        m['df_astro'] = frame.reset_index(drop=True)
        for index, cat in enumerate(m['cats']):
            solution = m['reference_solutions'][cat]
            m['catalog_sources'][cat] = {
                'observed': m['df_astro'].iloc[index].to_numpy(dtype=float),
                'solution': dict(solution),
                'epoch': float(solution['ref_epoch']),
                'row': index,
            }
            m[f'AM_{cat}_ref_ep'] = float(solution['ref_epoch'])


    def astrometry_hipp(self):
        from .astrometry.astrometry_inputs import _load_hipparcos_iad_input
        from .astrometry.joint_hipparcos import _hip2_header

        m = self['AM']
        path = Path(m['hipp_input_path'])
        options = {'path': path.name}
        explicit = self.astrometry_iad_options.get('HIPP2', {})
        # New EMPRESS inputs carry the original/recalibrated state and native
        # timing inline. Older files must declare those conventions explicitly.
        if _hip2_header(path) is None:
            missing = {'source', 'time_scale', 'input_state'} - set(explicit)
            if missing:
                raise ValueError('Headerless Hipparcos input requires astrometry_iad_options["HIPP2"] '
                                 'metadata ' + ', '.join(sorted(missing)))
            native = m['reference_solutions']['HIPP2']
            reference = {name: native[name] for name in (
                'ra', 'dec', 'parallax', 'pmra', 'pmdec', 'ref_epoch', 'frame',
                'solution_type', 'accra', 'accdec', 'jerkra', 'jerkdec', 'time_scale')
                         if name in native}
            reference.setdefault('frame', 'Hipparcos-2')
            reference.setdefault('solution_type', 5)
            options['reference'] = reference
        for name in ('reference', 'source', 'time_scale', 'input_state',
                     'published_error_scale', 'covariance', 'calibration', 'reference_extra_al',
                     'use_native_epochs'):
            if name in explicit:
                options[name] = explicit[name]
        epochs = _load_hipparcos_iad_input(path.parent, 'GOST', {'hipparcos': options})
        if epochs.covariance.ndim != 1 or epochs.calibration is not None:
            raise ValueError('Legacy Hipparcos requires diagonal epoch covariance without external calibration')
        reference = dict(epochs.provenance.get('original_reference',
                                              m['reference_solutions']['HIPP2']))
        reference.update(ra=epochs.tangent_point[0], dec=epochs.tangent_point[1],
                         ref_epoch=epochs.provenance['reference_epoch'])
        years = epochs.metadata['native_years']
        original_path = (epochs.scan_ra * years * reference['pmra']
                         + epochs.scan_dec * years * reference['pmdec']
                         + epochs.parallax_factor * reference['parallax'])
        # Express the exact recalibrated observations against the legacy
        # native tangent/reference; do not drop the refit's position offsets.
        m['df_hipp'] = pd.DataFrame({
            'BJD': epochs.times, 'EPOCH': years, 'PARF': epochs.parallax_factor,
            'CPSI': epochs.scan_ra, 'SPSI': epochs.scan_dec,
            'RES': epochs.observed + epochs.reference_al - original_path,
            'SRES': np.sqrt(epochs.covariance),
        })
        if epochs.transit_id is not None:
            m['df_hipp']['IORB'] = epochs.transit_id
        m['reference_solutions']['HIPP2'] = reference
        m['hipparcos_preparation'] = epochs
        self._astrometry_iad('HIPP2', 'df_hipp')
        m['iad_sources']['HIPP2'].update(time_scale='tcb', provenance=epochs.provenance,
                                        epoch_origin=epochs.provenance['reference_epoch'])

    def astrometry_gdr4_iad(self):
        self._astrometry_iad('GDR4', 'df_gdr4')

    @staticmethod
    def _iad_tangent_origin(name, options):
        try:
            ra = float(options['ra0'])
            dec = float(options['dec0'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(name + ' along-scan positions require numeric ra0 and dec0') from exc
        try:
            return validate_tangent_origin(ra, dec, require_ra_range=False)
        except ValueError as exc:
            raise ValueError('Invalid along-scan tangent origin for ' + name) from exc

    def _astrometry_iad(self, name, key):
        m = self['AM']
        frame = m[key].copy()
        missing = set(self.IAD_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(name + ' IAD is missing columns: ' + ', '.join(sorted(missing)))
        if frame.empty:
            raise ValueError(name + ' IAD contains no observations')
        try:
            frame[list(self.IAD_COLUMNS)] = frame[list(self.IAD_COLUMNS)].astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(name + ' IAD columns must be numeric') from exc
        if not np.isfinite(frame[list(self.IAD_COLUMNS)].values).all():
            raise ValueError(name + ' IAD must contain finite values')
        if (frame['SRES'] <= 0).any():
            raise ValueError(name + ' IAD SRES must be positive')
        if 'EXCESS_NOISE' in frame:
            try:
                frame['EXCESS_NOISE'] = frame['EXCESS_NOISE'].astype(float)
            except (ValueError, TypeError) as exc:
                raise ValueError(name + ' IAD EXCESS_NOISE must be numeric') from exc
            if not np.isfinite(frame['EXCESS_NOISE']).all() or (frame['EXCESS_NOISE'] < 0).any():
                raise ValueError(name + ' IAD EXCESS_NOISE must be finite and nonnegative')
        if not np.allclose(frame['CPSI']**2 + frame['SPSI']**2, 1, atol=1e-3, rtol=0):
            raise ValueError(name + ' IAD CPSI/SPSI must be unit scan directions')
        origins = frame['BJD'].values - DAYS_PER_YEAR * frame['EPOCH'].values
        # Legacy HIP files use rounded/calendar-year EPOCH values. Preserve the
        # input convention, allowing their sub-day spread rather than rewriting it.
        spread = float(np.ptp(origins))
        if spread > 1.0:
            raise ValueError(name + ' IAD EPOCH must be years consistent with BJD')
        options = self.astrometry_iad_options.get(name, {})
        kind = options.get('observation_kind', 'residual')
        if kind not in ('residual', 'along_scan_position'):
            raise ValueError('Unknown IAD observation_kind for ' + name)
        if kind == 'along_scan_position':
            self._iad_tangent_origin(name, options)
        reference = m['reference_solutions'].get(name) if kind == 'residual' else None
        origin_metadata = dict(reference or {}, **options)
        origin = float(origin_metadata.get('epoch_origin', np.median(origins)))
        if not np.isfinite(origin) or np.max(np.abs(origins - origin)) > 1.0:
            raise ValueError(name + ' IAD epoch_origin is inconsistent with BJD/EPOCH')
        m[key] = frame.reset_index(drop=True)
        m['iad_sources'][name] = {
            'data': m[key],
            'reduction_reference': dict(reference) if reference is not None else None,
            'observation_kind': kind,
            'tangent_reference': {'ra': options['ra0'], 'dec': options['dec0']} if kind == 'along_scan_position' else None,
            'epoch_origin': origin,
            'time_scale': options.get('time_scale', 'tcb'),
            'epoch_origin_spread_days': spread,
            'epoch_origin_inferred': 'epoch_origin' not in origin_metadata,
            'scan_convention': 'CPSI_RA_SPSI_DEC',
        }
        if name == 'GDR4' and m.get('gdr4_preparation'):
            preparation = m['gdr4_preparation']
            source = m['iad_sources'][name]
            source.update({field: preparation[field] for field in (
                'raw', 'ccd_data', 'processing', 'source_id', 'input_format',
                'input_filename', 'input_path', 'display_binning', 'time_scale')
                if field in preparation})


    def astrometry_gost(self):
        self.astrometry_gost_readable_()

        self.astrometry_gost_filter()

        self.astrometry_validate_epochs()

        self.astrometry_gost_transform()

        self.astrometry_gost_coef()
        
        self.astrometry_gost_gaia_sol_vec()

        self.astrometry_construct_covariance()




    def astrometry_gost_readable_(self):
        m = self['AM']
        if isinstance(m['df_gost'], pd.DataFrame):
            A = 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'
            B = 'scanAngle[rad]'
            C = 'parallaxFactorAlongScan'
            D = 'parallaxFactorAcrossScan'
            column_mapping = {A: 'BJD',
                              B: 'psi',
                              C: 'parf',
                              D: 'parx',
                              'ra[rad]':'RA',
                              'dec[rad]':'DEC',
                              }
            
            m['df_gost'] = m['df_gost'].rename(columns=column_mapping)
        frame = m['df_gost']
        required = ['BJD', 'psi', 'parf']
        if not set(required).issubset(frame.columns):
            raise ValueError('GOST requires BJD, psi and parf columns (or the original GOST headers)')
        # Across-scan factors are not used by the along-scan catalogue model.
        if 'parx' not in frame:
            frame['parx'] = 0.0
        try:
            frame[required + ['parx']] = frame[required + ['parx']].astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError('GOST scan columns must be numeric') from exc
        if frame.empty or not np.isfinite(frame[required + ['parx']].values).all():
            raise ValueError('GOST requires finite observations')

    def astrometry_gost_filter(self):
        m = self['AM']
        a = m['df_gost']
        end = max(m[f'{cat.lower()}_baseline'] for cat in m['cats'])
        filtered = a[a['BJD'] < end]
        if filtered.empty:
            raise ValueError('No GOST epochs fall within the selected catalogue spans')
        m['df_gost'] = filtered[['BJD', 'psi', 'parf', 'parx']].reset_index(drop=True).copy()

    def astrometry_validate_epochs(self):
        m = self['AM']
        time_iad_gost = m['df_gost'].BJD.values
        gap_files = {'GDR2': 'astrometric_gaps_gaiadr2_08252020.csv',
                     'GDR3': 'astrometric_gaps_gaiaedr3_12232020.csv'}
        for cat in m['cats']:
            if cat not in m['_dead_raw']:
                m['_dead_raw'][cat] = pd.read_csv(get_support('deadtime/' + gap_files[cat]), comment='#')
            dead = m['_dead_raw'][cat].copy()
            for column in ('start', 'end'):
                dead[column] = 2457023.75 + (dead[column] - 1717.6256) * (DAYS_PER_YEAR / 1461)
            m['dead_' + cat.lower()] = dead
            mask = time_iad_gost < m[f'{cat.lower()}_baseline']
            for start, end in dead[['start', 'end']].to_numpy():
                mask &= ~((time_iad_gost >= start) & (time_iad_gost <= end))
            m['masks'][cat] = m['mask_' + cat] = mask
            m['catalog_sources'][cat]['mask'] = mask

    def astrometry_gost_transform(self):
        m = self['AM']
        m['df_gost']['CPSI'] = np.cos(m['df_gost']['psi'].values)
        m['df_gost']['SPSI'] = np.sin(m['df_gost']['psi'].values)

    def astrometry_gost_epochs_legacy(self):
        m = self['AM']
        m0 = m['df_gost']
        if isinstance(m0, pd.DataFrame):
            t = m0.BJD.values

            m['gdr1_epoch'] = [self.time_all_2jd('2014-07-25 10:30:00'),
                            self.time_all_2jd('2015-09-16 16:00:00')]
            m['gdr2_epoch'] = [self.time_all_2jd('2014-07-25 10:30:00'),
                            self.time_all_2jd('2016-05-23 11:35:00')]
            m['gdr3_epoch'] = [self.time_all_2jd('2014-07-25 10:30:00'),
                            self.time_all_2jd('2017-05-28 08:44:00')]

            m['mask_hipp'] = (m['hipp_epoch'] <= t) & (t <= m['gdr1_epoch'][0])
            m['mask_gdr1'] = (m['gdr1_epoch'][0] <= t) & (t<= m['gdr1_epoch'][1])
            m['mask_gdr2'] = (m['gdr2_epoch'][0] <= t) & (t<= m['gdr2_epoch'][1])
            m['mask_gdr3'] = (m['gdr3_epoch'][0] <= t) & (t<= m['gdr3_epoch'][1])

            m['a1'], m['a2'], m['a3'], m['a4'], m['a5'] = [], [], [], [], []
    
    def astrometry_gost_coef(self):
        m = self['AM']
        m['AM_coeffs'] = dict()
        for cat in m['cats']:
            mask = m[f'mask_{cat}']
            dgost = m['df_gost'][mask]
            ref_ep = m[f'AM_{cat}_ref_ep']
            
            dgost_time = dgost['BJD'].values - ref_ep
            time_factor = dgost_time / DAYS_PER_YEAR

            sin_psi = dgost['SPSI'].values
            cos_psi = dgost['CPSI'].values

            m['AM_coeffs'][cat] = dict([
                        ('a1', sin_psi),
                        ('a2', cos_psi),
                        ('a3', dgost['parf'].values),
                        ('a4', time_factor * sin_psi),
                        ('a5', time_factor * cos_psi)
                        ])

    def astrometry_gost_gaia_sol_vec(self):
        m = self['AM']
        m['AM_GSV'] = dict()

        for cat in m['cats']:
            coeffs = m['AM_coeffs'][cat]
            XX_dr = np.column_stack([
                    coeffs['a1'],
                    coeffs['a2'],
                    coeffs['a3'],
                    coeffs['a4'],
                    coeffs['a5']
            ])
            if np.linalg.matrix_rank(XX_dr) < 5:
                raise ValueError('Insufficient independent GOST scans for ' + cat)
            solution_vector = np.linalg.pinv(XX_dr)
            #solution_vector = np.linalg.inv(XX_dr.T@XX_dr).astype(float)@XX_dr.T
            m['AM_GSV'][cat] = solution_vector
            m['catalog_sources'][cat]['GSV'] = solution_vector


    def astrometry_construct_covariance(self):
        m = self['AM']
        selected = m['df_hg123'].iloc[[m['catalog_rows'][cat] for cat in m['cats']]]
        covariances = self._construct_cov(selected)
        for cat, covariance in zip(m['cats'], covariances):
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise ValueError('Covariance matrix for ' + cat + ' is not positive definite') from exc
            m['catalog_sources'][cat].update(
                covariance=covariance,
                inv_covariance=np.linalg.inv(covariance),
                log_det_covariance=float(np.linalg.slogdet(covariance)[1]))
        # Preserve the existing [HIP, DR2, DR3] aliases for the legacy model path.
        # Independent inputs use the named catalog_sources entries instead.
        legacy = (m['catalog_rows'] == {'HIPP2': 0, 'GDR2': 1, 'GDR3': 2}
                  and m['AM_hipp'] and m['cats'] == ['GDR2', 'GDR3'])
        inverses = [m['catalog_sources'][cat]['inv_covariance'] for cat in m['cats']]
        log_dets = [m['catalog_sources'][cat]['log_det_covariance'] for cat in m['cats']]
        if legacy:
            # HIP's catalogue covariance is optional reference metadata, not an
            # input requirement for its IAD likelihood. Keep its old array slot.
            hip_inverse, hip_log_det = np.full((5, 5), np.nan), np.nan
            try:
                hip_covariance = self._construct_cov(m['df_hg123'].iloc[:1])[0]
                np.linalg.cholesky(hip_covariance)
                hip_inverse = np.linalg.inv(hip_covariance)
                hip_log_det = float(np.linalg.slogdet(hip_covariance)[1])
            except (ValueError, np.linalg.LinAlgError):
                pass
            inverses.insert(0, hip_inverse)
            log_dets.insert(0, hip_log_det)
        m['AM_inv_COV'] = np.asarray(inverses)
        m['AM_log_det_COV'] = np.asarray(log_dets)
        for index, cat in enumerate(m['cats'], start=int(legacy)):
            m['catalog_sources'][cat]['cov_idx'] = index


    def _construct_cov(self, catalog_data):
        keys = ['ra', 'dec', 'parallax', 'pmra', 'pmdec']
        required = [key + '_error' for key in keys]
        required += [keys[i] + '_' + keys[j] + '_cov'
                     for i in range(5) for j in range(i + 1, 5)]
        missing = set(required) - set(catalog_data.columns)
        if missing:
            raise ValueError('Catalogue covariance is missing columns: ' + ', '.join(sorted(missing)))
        try:
            catalog_data = catalog_data[required].astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError('Catalogue uncertainties and covariances must be numeric') from exc
        num_entries = len(catalog_data)
        cov_matrices = np.zeros((num_entries, 5, 5), dtype=float)

        for idx, (_, row) in enumerate(catalog_data.iterrows()):
            cov_matrix = np.zeros((5, 5), dtype=float)
            for i, key_i in enumerate(keys):
                error_key = f'{key_i}_error'
                if not np.isfinite(row[error_key]) or row[error_key] <= 0:
                    raise ValueError('Catalogue uncertainty ' + error_key + ' must be finite and positive')
                cov_matrix[i, i] = row[error_key] ** 2
                for j in range(i + 1, 5):
                    key_j = keys[j]
                    cov_key = f'{key_i}_{key_j}_cov'
                    cov_value = row[cov_key]
                    cov_matrix[i, j] = cov_matrix[j, i] = cov_value
            if not np.isfinite(cov_matrix).all() or (np.diag(cov_matrix) <= 0).any():
                raise ValueError('Catalogue covariance requires finite values and positive errors')
            cov_matrices[idx] = cov_matrix

        return cov_matrices        



    def time_all_2jd(self, time_str, fmt='iso'):
        from astropy.time import Time as AstroTime
        t = AstroTime(time_str, format=fmt)
        return t.to_value('jd')


    def __repr__(self):
        x = ''
        for p in self:
            x += f'{p}\n'
        return x


    def __getitem__(self, string):
        return self.modes[string]


    def __iter__(self):
        for key in self.modes:
            yield self.modes[key]


class reddlog(object):
    def __init__(self):
        self.log = ''
        self.terminal_width = terminal_width()
        self.baddies_list = ["\x1b[", '0m', '1m', '4m', '7m', '31m', '32m']

        self.start_message()


    def saveto(self, location, name=''):
        np.savetxt(f'{location}/log{name}.dat', np.array([self.log]), fmt='%100s')


    def start_message(self):
        self('   ', center=True, save=False, c='green', attrs=['bold', 'reverse'])
        self('~~ Simulation Successfully Initialized ~~', center=True, save=False, c='green', attrs=['bold', 'reverse'])
        self('   ', center=True, save=False, c='green', attrs=['bold', 'reverse'])
    

    def end_run_message(self):
        self._centered_mag_message('~~ End of the Run ~~')


    def next_run_message(self):
        self._centered_mag_message('~~ Proceeding with the next run ! ~~')


    def _centered_mag_message(self, arg0):
        self.line()
        self('   ', center=True, c='magenta', attrs=['bold', 'reverse'])
        self(arg0, center=True, c='magenta', attrs=['bold', 'reverse'])
        self('   ', center=True, c='magenta', attrs=['bold', 'reverse'])
        self.line()


    def _add_block_message(self, block_type, block_name):
        msg = '{} {}, {}'.format(colored(block_type, 'green', attrs=['bold']),
                                 colored('block added', 'green'),
                                 colored(block_name, 'green'))
        msg = f'                              {msg}'
        self(msg, center=True)
        self.line()


    def _add_subtitle(self, msg, double=False, postprocess=False, center=True):
        if double:
            self.line()
        self.line()
        if postprocess:
            self(f'~~ {msg} ~~', center=center, c='yellow', attrs=['bold', 'reverse'])
        else:
            self(f'{msg}', center=center)
        self.line()
        if double:
            self.line()


    def check(self, msg, cond):
        box = colored('✘', attrs=['reverse'], color='red')
        if cond:
            box = colored('✔', attrs=['reverse'], color='green')
        self(f'{msg}: {box}', c='blue', save_extra_n=True)


    def _apply_condition_message(self, c):
        msg = '\nCondition applied: Parameter {} attribute {} set to {}'.format(
                    colored(c[0], attrs=['underline']),
                    colored(c[1], attrs=['underline']),
                    colored(c[2], attrs=['underline']))
        self(msg)


    def message_width(self, msg, val, width):
        self(f"{msg:<{width}}" + colored(val, attrs=['bold']), c='blue', save_extra_n=True)


    def stringify(self, x, round_ndigits=3):
        """Return a nice string for scalars / arrays / strings."""
        if isinstance(x, np.ndarray):
            x = np.round(x.astype(float), round_ndigits) if np.issubdtype(x.dtype, np.number) else x
            return np.array2string(
                x,
                separator=", ",
                formatter={"float_kind": lambda v: f"{v:.{round_ndigits}f}".rstrip("0").rstrip(".")}
            )
        if isinstance(x, (float, np.floating)):
            s = f"{float(x):.{round_ndigits}f}".rstrip("0").rstrip(".")
            return s if s else "0"
        return str(x)
    

    def log_blocks_table(self, model,
                         attrs=("name", "display_prior", "limits"),
                         titles=None,
                         formatters=None,
                         round_ndigits=3):
        attrs = list(attrs)
        titles = list(titles) if titles is not None else [a.replace("_", " ").title() for a in attrs]
        formatters = formatters or {}

        # --- First pass: gather all rows for all blocks (as strings) ---
        per_block_rows = []
        for b in model:
            cols = b.get_attr(attrs)  # [names, priors, limits]
            # apply formatters per column, then stringify per cell
            cols_str = []

            '''
            if len(b.additional_parameters):
                mask = [x.has_posterior for x in b.additional_parameters]
                for p in np.array(b.additional_parameters)[mask]:
                    for i in range(len(cols)):
                        cols[i].append(getattr(p, attrs[i]))
            '''

            for a, col in zip(attrs, cols):
                f = formatters.get(a, None)
                if f is not None:
                    col = f(col)
                cols_str.append([self.stringify(v, round_ndigits=round_ndigits) for v in col])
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

            self(tabulate(rows, headers=pad_headers(hdrs)))
            first = False



    def line(self, *args):
        self('\n', *args)

    def dline(self):
        self.line()
        self.line()
    
    def help(self):
        print('Colors: grey, red, green, yellow, blue, magenta, cyan, white')
        print('On_Colors: on_<color>')
        print('Attrs: bold, dark, underline, blink, reverse, concealed')


    def __call__(self, msg, center=False, save=True, c=None,
                 oc=None, attrs=None, save_extra_n=False):
        if attrs is None:
            attrs = []
        if 'reversed' in attrs:
            self.line()
        if save:
            msg0 = msg
            if save_extra_n:
                msg0 += '\n'
            for b in self.baddies_list:
                msg0 = msg0.replace(b, '')

            self.log += msg0
        if center:
            msg = msg.center(self.terminal_width)
        if c:
            msg = colored(msg, c, oc, attrs)

        print(msg)


class Debugger(object):
    def __init__(self):
        self.debugging = False
        self.initialized = False

        
    def debug_script(self, f, msg):
        if self.debugging:
            f.write(f'''
{msg}
''')

    def debug_snapshot(self):
        if self.debugging:
            self._check_trace()

            snapshot = tracemalloc.take_snapshot()
            top_stats = snapshot.statistics('lineno')

            print("----[ Top 30 ]----")
            for stat in top_stats[:30]:
                print(stat)
            print("----[ Top 30 ]----")


    def _check_trace(self):
        if not self.initialized:
            tracemalloc.start()
            self.initialized = True


    def __call__(self, msg):
        if self.debugging:
            print(msg)


class GaussianMixture_addon(GaussianMixture):
    def __init__(self, name, unit, **kw):
        # this one is per parameter
        self.name = name
        self.unit = unit
        if self.unit is None:
            self.unit = ''
        self.means = None
        self.covariances = None
        self.sigmas = None
        self.weights = None
        self.mixture_mean = None
        self.mixture_variance = None
        self.mixture_sigma = None
        super().__init__(**kw)

    def update(self):
        self.means = self.means_.flatten()
        self.covariances = self.covariances_.flatten()
        self.sigmas = np.sqrt(self.covariances)
        self.weights = self.weights_
        self.mixture_mean = self.Mixture_Mean()
        self.mixture_variance = self.Mixture_Variance()
        self.mixture_sigma = np.sqrt(self.mixture_variance)

    def Mixture_Variance(self):
        s1 = np.sum(self.weights*self.covariances)
        s2 = np.sum(self.weights*self.means**2)
        s3 = np.sum(self.weights*self.means)**2
        return s1 + s2 - s3

    def Mixture_Mean(self):
        return np.sum(self.means*self.weights)


    def __repr__(self):
        return f'{self.means}; {self.sigmas}'


class GM_Estimator:
    def __init__(self, random_state=None):
        self.random_state = random_state
        # This one is per param
        self.gm_estimator = None
        self.max_n_components = 5
        self.BIC0_ = np.inf
        self.BIC_Tolerance = 0
        self.name__ = 'GM_Estimator'


    def estimate(self, chain_p, name, unit):
        comp_bic = self.BIC0_
        gm0 = None
        chain_p = chain_p[:, np.newaxis]

        for n in range(self.max_n_components):
            gm = GaussianMixture_addon(name, unit, n_components=n + 1,
                                       random_state=self.random_state).fit(chain_p)
            gm.update()
            mu = gm.means_
            sel_bic = gm.bic(mu)
            if sel_bic - comp_bic < self.BIC_Tolerance:
                comp_bic = sel_bic
                gm0 = gm
            else:
                break                


        self.gm_estimator = gm0
        return self.gm_estimator



@contextmanager
def nullify_output(suppress_stdout=True, suppress_stderr=True, suppress_stdin=True):
    # Save the original file descriptors
    saved_stdout_fd = os.dup(1)  # FD for stdout
    saved_stderr_fd = os.dup(2)  # FD for stderr
    saved_stdin_fd = os.dup(0)   # FD for stdin

    # Open the null device
    devnull_fd = os.open(os.devnull, os.O_RDWR)

    try:
        if suppress_stdout:
            os.dup2(devnull_fd, 1)  # Replace stdout with devnull
        if suppress_stderr:
            os.dup2(devnull_fd, 2)  # Replace stderr with devnull
        if suppress_stdin:
            os.dup2(devnull_fd, 0)  # Replace stdin with devnull
        yield
    finally:
        if suppress_stdout:
            os.dup2(saved_stdout_fd, 1)  # Restore stdout
            os.close(saved_stdout_fd)
        if suppress_stderr:
            os.dup2(saved_stderr_fd, 2)  # Restore stderr
            os.close(saved_stderr_fd)
        if suppress_stdin:
            os.dup2(saved_stdin_fd, 0)   # Restore stdin
            os.close(saved_stdin_fd)
        os.close(devnull_fd)


def create_directory_structure(name, base_path='', k=0, first=True):
    # Determine unique run path
    aux = 1
    while os.path.exists(f'{base_path}datalogs/{name}/run_{aux}'):
        aux += 1
    
    # Adjust for 'first' condition
    if not first:
        aux -= 1
    
    dr0 = f'{base_path}datalogs/{name}/run_{aux}'

    # Final directory with 'k' parameter
    dr = f'{dr0}/k{k}'

    # Define all subdirectories to create
    subdirectories = ['plots/betas',
                        'plots/histograms',
                        'plots/GMEstimates',
                        'plots/arviz/cornerplots',
                        'plots/arviz/traces',
                        'plots/arviz/normed_posteriors',
                        'plots/arviz/density_intervals',
                        'plots/models/uncertainpy',
                        'plots/posteriors/scatter',
                        'plots/posteriors/hexbin',
                        'plots/posteriors/gaussian',
                        'plots/posteriors/chains',
                        'samples/posteriors',
                        'samples/likelihoods',
                        'samples/chains',
                        'restore/backends',
                        'tables',
                        ]

    # Create the base directory and all specified subdirectories
    os.makedirs(dr, exist_ok=True)
    for subdirectory in subdirectories:
        os.makedirs(os.path.join(dr, subdirectory), exist_ok=True)
    get_run_temp_directory(dr)

    return dr


def adjust_table_tex(to_tab0, rounder=3):
    for j in range(len(to_tab0)):
        if type(to_tab0[j][0]) == str:
            to_tab0[j] = adjust_str_length(to_tab0[j])

        if type(to_tab0[j][0]) in [np.float64, list, np.ndarray]:
            to_tab0[j] = np.round(to_tab0[j], rounder)

    return to_tab0


def adjust_str_length(my_list):
    max_length = max(len(item) for item in my_list)
    return [item.ljust(max_length) for item in my_list]




def mk_table(headers, values):
    """Retain the historical entry point while making its missing result explicit."""
    raise NotImplementedError('Use tabulate or reddlog.log_blocks_table to render tables')


def fold_dataframe(df, per=None):
    if per is None:
        per = 2 * np.pi
    df['BJD'] = df['BJD'] % per
    return df.sort_values('BJD')


def sec_to_clock(seconds):
    # Calculate hours, minutes, and seconds
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = int(seconds % 60)

    # Format the result as hh:mm:ss
    return f'{hours:02d}:{minutes:02d}:{remaining_seconds:02d}'




#
