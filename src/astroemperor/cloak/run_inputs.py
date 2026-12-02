"""Local, provenance-bearing inputs for every CLOAK EMPEROR run.

Instrument labels follow the filenames already consumed by the RV reader.
Modeling mass comes only from an explicitly identified GDR4 catalogue in AM/;
diagnostic stellar sidecars and epoch-based release guesses are not inputs.
"""

from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from ..astrometry.catalogue_inputs import catalogue_name
from .stellar_catalogues import (
    DEFAULT_CONFIG, _physical_fields, _read_rows, _select_rows, _target_specific,
)


def _mode(simulation, name):
    wrapper = getattr(simulation, 'data_wrapper', None)
    if wrapper is None:
        return {}
    try:
        return wrapper[name]
    except (KeyError, TypeError):
        return {}


def _empress_record(simulation):
    binding = getattr(simulation, '_empress_input', None)
    if binding is None:
        return None
    manifest_path = Path(binding['export_root']) / 'manifest.json'
    raw = manifest_path.read_bytes()
    if sha256(raw).hexdigest() != binding['manifest_sha256']:
        raise ValueError('EMPRESS export manifest changed while resolving RV instruments')
    record = json.loads(raw)['targets'][binding['target']]
    if record['folder'] != binding['folder']:
        raise ValueError('EMPRESS target folder changed while resolving RV instruments')
    return record


def _filename_instrument(filename, target):
    stem = Path(filename).stem
    prefix = str(target) + '_'
    if not stem.startswith(prefix):
        return stem
    label = stem[len(prefix):]
    # Local RV files conventionally use <target>_<ordinal>_<instrument>.
    # An ordinal is removed only after the exact target prefix was found.
    label = re.sub(r'^\d+_', '', label, count=1)
    return label or stem


def _instrument_inputs(simulation, record):
    filenames = list(_mode(simulation, 'RV').get('filenames', []))
    if len(filenames) != len(set(filenames)):
        raise ValueError('Loaded RV filenames must be unique')
    if record is None:
        names = [_filename_instrument(filename, simulation.starname) for filename in filenames]
        source = 'loaded RV filename stems; exact target prefix and optional ordinal removed'
    else:
        groups = {}
        display_names = {}
        for dataset in record.get('rv_datasets', []):
            filename, group = dataset.get('filename'), dataset.get('group')
            if not isinstance(filename, str) or not filename or Path(filename).name != filename:
                raise ValueError('EMPRESS RV dataset requires an exact filename')
            if not isinstance(group, str) or not group.strip():
                raise ValueError('EMPRESS RV dataset requires a nonempty instrument group')
            if filename in groups:
                raise ValueError('Duplicate EMPRESS RV dataset filename: ' + filename)
            groups[filename] = group
            if 'display_name' in dataset:
                display_name = dataset['display_name']
                if not isinstance(display_name, str) or not display_name.strip():
                    raise ValueError('EMPRESS RV dataset requires a nonempty display name')
                display_names[filename] = display_name
        if set(groups) != set(filenames):
            raise ValueError('EMPRESS RV dataset filenames do not match the loaded RV read order: '
                             'missing=' + repr(sorted(set(filenames) - set(groups))) + ', '
                             'extra=' + repr(sorted(set(groups) - set(filenames))))
        names = [display_names.get(filename, groups[filename]) for filename in filenames]
        source = 'EMPRESS rv_datasets exact filename mapping'
    read_order = [{'instrument': index, 'filename': filename, 'name': name}
                  for index, (filename, name) in enumerate(zip(filenames, names), 1)]
    if record is not None:
        for entry in read_order:
            if entry['filename'] in display_names:
                # Plot labels are short; keep the scientific group in the audit.
                entry['group'] = groups[entry['filename']]
    return {'source': source, 'filenames': filenames, 'names': names,
            'read_order': read_order}


def _releases(value):
    text = str(value).lower()
    return set(re.findall(r'(?:gaia[ _-]*(?:dr)?|gdr|(?:^|[^a-z0-9])dr)'
                          r'[ _-]*([1-4])(?:\b|_)', text))


def _release_evidence(row, path):
    """Release columns take precedence over a release-bearing filename."""
    evidence = {key: row[key] for key in ('catalogue', 'catalog', 'source_catalog', 'release')
                if key in row and str(row[key]).strip()}
    releases = set().union(*(_releases(value) for value in evidence.values())) if evidence else set()
    if any(catalogue_name(value) in ('HIPP2', 'HIPPARCOS') for value in evidence.values()):
        return False, evidence
    if releases:
        return releases == {'4'}, evidence
    return _releases(path.name) == {'4'}, {'filename': path.name}


def _catalogue_rows(rows, path, target, filename_target=None):
    selected, reason = _select_rows(rows, path, target, {})
    if (reason not in ('target_identifier_mismatch', 'target_name_mismatch')
            and path.suffix.lower() in ('.catalogues', '.hg234')
            and (_target_specific(path, target) or _target_specific(path, filename_target))):
        # The established release-labelled target table has a different Gaia
        # identifier in each release. Its filename, not ID equality, binds it.
        names = []
        for row in rows:
            labels = set()
            for key in ('catalogue', 'catalog', 'source_catalog', 'release'):
                value = row.get(key, '')
                name = catalogue_name(value)
                if name in ('HIPP2', 'GDR2', 'GDR3', 'GDR4'):
                    labels.add(name)
                else:
                    labels.update('GDR' + release for release in _releases(value))
            if len(labels) != 1:
                return selected, reason
            names.append(next(iter(labels)))
        if len(names) == len(set(names)) and 'GDR4' in names:
            return rows, None
    return selected, reason


def _gdr4_mass(directory, target, filename_target=None):
    """Read bounded local catalogues, retaining measurement and source together."""
    report = {'status': 'unavailable', 'value': None, 'uncertainty': None,
              'source': None, 'attempts': []}
    if not directory.is_dir():
        report['reason'] = 'AM_directory_unavailable'
        return report
    paths = []
    for index, path in enumerate(directory.iterdir()):
        if index >= DEFAULT_CONFIG['max_directory_entries']:
            report['directory_inventory_capped'] = True
            break
        if (path.is_file() and not path.name.startswith('.') and path.suffix.lower() in
                ('.catalogues', '.hg234', '.hg123', '.json', '.csv', '.txt', '.tsv', '.abs')):
            paths.append(path)
    paths.sort(key=lambda path: (not bool(_releases(path.name) == {'4'}), path.name))
    report['omitted_files'] = max(0, len(paths) - DEFAULT_CONFIG['max_files'])
    total, candidates = 0, []
    for path in paths[:DEFAULT_CONFIG['max_files']]:
        attempt = {'file': str(path.resolve()), 'status': 'skipped'}
        report['attempts'].append(attempt)
        try:
            size = path.stat().st_size
            limit = min(DEFAULT_CONFIG['max_bytes_per_file'], DEFAULT_CONFIG['max_total_bytes'] - total)
            if size > limit:
                attempt['reason'] = 'catalogue_byte_limit'
                continue
            with path.open('rb') as handle:
                raw = handle.read(limit + 1)
            total += len(raw)
            if len(raw) > limit:
                attempt['reason'] = 'catalogue_byte_limit'
                continue
            rows = _read_rows(path, raw.decode('utf-8-sig'), target, DEFAULT_CONFIG['max_rows'])
            rows, reason = _catalogue_rows(rows, path, target, filename_target)
            if reason:
                attempt['reason'] = reason
                continue
            explicit_dr4 = 0
            for row in rows:
                is_dr4, evidence = _release_evidence(row, path)
                if not is_dr4:
                    continue
                explicit_dr4 += 1
                fields, exclusions = _physical_fields(row, path.resolve(), {}, 'Gaia DR4')
                mass = fields.get('stellar_mass')
                if exclusions:
                    attempt.setdefault('exclusions', []).extend(exclusions)
                if mass is None:
                    continue
                reference = mass['provenance'].get('reference')
                if reference is not None and _releases(reference) - {'4'}:
                    attempt.setdefault('exclusions', []).append('stellar_mass:reference_is_not_GDR4')
                    continue
                mass['provenance']['release_evidence'] = evidence
                mass['provenance']['sha256'] = sha256(raw).hexdigest()
                candidates.append(mass)
                attempt['status'] = 'read'
            if attempt['status'] != 'read':
                attempt['reason'] = ('GDR4_stellar_mass_unavailable' if explicit_dr4 else
                                     'explicit_GDR4_release_required')
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, csv.Error) as exc:
            attempt['reason'] = type(exc).__name__ + ': ' + str(exc)
    if not candidates:
        report['reason'] = 'GDR4_stellar_mass_unavailable'
    elif (len({entry['value'] for entry in candidates}) != 1 or
          len({entry['uncertainty'] for entry in candidates
               if entry['uncertainty'] is not None}) > 1):
        report['reason'] = 'conflicting_GDR4_stellar_mass_measurements'
        report['candidates'] = candidates
    else:
        # Repeated catalogue values may omit a sigma in the reference table.
        # Choose the complete measurement, keeping its own file/hash binding.
        selected = next((entry for entry in candidates if entry['uncertainty'] is not None),
                        candidates[0])
        report.update(status='read', value=selected['value'], uncertainty=selected['uncertainty'],
                      source=selected, matching_sources=len(candidates))
    return report


def apply_run_inputs(simulation, empress_record=None):
    """Fill modeling mass and ordered RV labels on an already loaded Simulation.

    Explicit modeling mass remains authoritative. Catalogue interval endpoints
    are retained in the audit and never converted into a Gaussian uncertainty.
    Repeated calls re-read local inputs and never promote diagnostic metadata.
    """
    record = empress_record if empress_record is not None else _empress_record(simulation)
    instruments = _instrument_inputs(simulation, record)
    am = _mode(simulation, 'AM')
    directory = Path(am.get('PATH') or Path(getattr(simulation, 'read_loc', '')) /
                     'datafiles' / simulation.starname / 'AM')
    binding = getattr(simulation, '_empress_input', None) or {}
    target = binding.get('target', simulation.starname)
    mass = _gdr4_mass(directory, target, simulation.starname)
    explicit_mass = getattr(simulation, '_explicit_starmass', False)
    explicit_uncertainty = getattr(simulation, '_explicit_starmass_err', False)
    if explicit_mass:
        mass['assignment'] = 'explicit Simulation.starmass preserved'
    else:
        simulation.starmass = mass['value']
        simulation._explicit_starmass = False
        if not explicit_uncertainty:
            simulation.starmass_err = mass['uncertainty']
            simulation._explicit_starmass_err = False
        mass['assignment'] = 'GDR4 catalogue' if mass['value'] is not None else 'unavailable'
    mass['assigned_uncertainty'] = simulation.starmass_err
    mass['assigned_uncertainty_source'] = None
    if explicit_uncertainty:
        mass['uncertainty_assignment'] = 'explicit Simulation.starmass_err preserved'
        mass['assigned_uncertainty_source'] = 'Simulation.starmass_err'
    elif explicit_mass:
        mass['uncertainty_assignment'] = 'existing uncertainty preserved with explicit Simulation.starmass'
    else:
        mass['uncertainty_assignment'] = ('GDR4 catalogue' if mass['uncertainty'] is not None
                                          else 'unavailable')
        if mass['source'] is not None:
            mass['assigned_uncertainty_source'] = mass['source']['uncertainty_source']
    simulation.instrument_names_RV = list(instruments['names'])
    audit = {'stellar_mass': mass, 'rv_instruments': instruments}
    simulation._cloak_run_inputs = deepcopy(audit)
    simulation._cloak_stellar_mass_source = (deepcopy(mass['source'])
                                           if mass['assignment'] == 'GDR4 catalogue' else None)
    input_files = getattr(simulation, 'activity_input_files', None)
    if simulation._cloak_stellar_mass_source is not None and isinstance(input_files, list):
        provenance = simulation._cloak_stellar_mass_source['provenance']
        source = {'path': provenance['file'], 'sha256': provenance['sha256']}
        for index, existing in enumerate(input_files):
            if Path(existing['path']).resolve() == Path(source['path']):
                input_files[index] = dict(existing, **source)
                break
        else:
            input_files.append(source)
    return audit
