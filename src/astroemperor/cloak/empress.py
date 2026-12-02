"""Sampler-free handoff from the optional EMPRESS package to CLOAK.

Use the native export generation, not an HTML report or a stellar-only patch,
as ``export_root``. EMPRESS owns schema, checksum, review and readiness checks;
CLOAK owns its diagnostics, metadata sidecars and subsequent bounded search.
"""
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import numpy as np

from .activity_workflow import observation_fingerprint, write_json
from .run_defaults import empress_configuration, parameter_defaults, run_configuration, rv_kmax


def _module(name):
    try:
        return import_module('empress.' + name)
    except ModuleNotFoundError as exc:
        if exc.name == 'empress':
            raise ImportError('Install the optional EMPRESS package (empress >= 0.1) '
                              'in this Python environment to consume its exports') from exc
        raise


def _observations(simulation):
    return {key: simulation.my_data[column].to_numpy(dtype=float)
            for key, column in (('time', 'BJD'), ('rv', 'RV'),
                                ('error', 'eRV'), ('instrument', 'Flag'))}


def verify_empress_source(binding):
    """Revalidate the pinned generation before rebuilding a saved suggestion."""
    if binding.get('schema') != 'cloak-empress-input-v1':
        raise ValueError('Unsupported CLOAK EMPRESS input binding')
    root = Path(binding['export_root']).resolve()
    if sha256((root / 'manifest.json').read_bytes()).hexdigest() != binding['manifest_sha256']:
        raise ValueError('EMPRESS export manifest changed')
    _, _, record, _, _ = _module('automated_emperor').load_export(root, binding['target'])
    if record['folder'] != binding['folder'] or record['starts']['sha256'] != binding['starts_sha256']:
        raise ValueError('EMPRESS target folder or starting-position identity changed')
    return True


def prepare_empress_target(export_root, target, config=None, *, output_directory=None,
                           pre_analysis_config=None, stellar_patch=None,
                           existing_stellar_file=None, selection=None, engine=None,
                           engine_config=None, run_config=None):
    """Verify or prepare an EMPRESS hypothesis without launching inference.

    ``config`` overrides CLOAK's independent-prior/initialization defaults.
    With no config this is a read-only verification, including review holds.
    A configured preparation requires an owned output directory. A stellar patch
    must bind this exact export generation; its values remain metadata, rather
    than assignments to modeling mass or evidence priors. Optional engine/run
    settings are captured for later execution, but no sampler is started here.
    """
    root = Path(export_root).expanduser().resolve()
    selection_receipt = None
    if selection is not None:
        selected = _module('target_selection').load_selection(selection, root)
        if target not in selected['targets']:
            raise ValueError('Target is not in the supplied EMPRESS selection')
        selection_receipt = {'name': selected['name'], 'sha256': selected['sha256'],
                             'path': str(Path(selection).resolve())}
    if config is not None:
        if output_directory is None:
            raise ValueError('EMPRESS preparation requires an owned output_directory')
        directory = Path(output_directory).expanduser().resolve()
        if directory == root or root in directory.parents or directory in root.parents:
            raise ValueError('CLOAK output_directory must be separate from the EMPRESS export')
    record = None
    configuration = None
    requested_mode = None
    if config is not None:
        # Verify membership/checksums before reading the fitting velocities.
        _, _, record, _, datasets = _module('automated_emperor').load_export(root, target)
        centered = []
        held = (record.get('rv_status') == 'blocked'
                or record.get('run_policy', {}).get('eligible') is False
                or any(record.get('review_flags', {}).get(flag) is True
                       for flag in ('rule_out', 'remove_rv')))
        for dataset in ([] if held else datasets):
            values = np.loadtxt(root / dataset['path'], ndmin=2)[:, 1]
            center = float(np.mean(values))
            centered.extend(values - (center if abs(center) > 1e-6 else 0.0))
        configuration = empress_configuration(rv_kmax(centered), config)
        requested_mode = configuration['mode']
        native_configuration = deepcopy(configuration)
        if requested_mode == 'GDR4_ONLY':
            # Older EMPRESS adapters understand RV starts but not this current
            # native joint mode. Its verified RV template is rebuilt below.
            native_configuration['mode'] = 'RV'
    else:
        native_configuration = None
    result = _module('automated_emperor_v2').prepare_target(root, target, native_configuration)
    simulation, audit = result['simulation'], deepcopy(result['audit'])
    if requested_mode == 'GDR4_ONLY':
        audit['native_start_mode'] = audit['mode']
        audit['mode'] = requested_mode
    if configuration is not None:
        audit['independent_configuration'] = deepcopy(configuration)
    if selection_receipt is not None:
        audit['target_selection'] = selection_receipt
    if simulation is None:
        return {'simulation': None, 'audit': audit}

    from .run_inputs import apply_run_inputs
    simulation._empress_input = {'target': target}
    simulation.activity_input_files = []
    apply_run_inputs(simulation, empress_record=record)
    audit['cloak_run_inputs'] = deepcopy(simulation._cloak_run_inputs)
    if requested_mode == 'GDR4_ONLY':
        simulation.astrometry_mode = 'GDR4_ONLY'
        simulation.include_data = ['RV', 'AM']
        # Resolve requested inputs before writing any owned sidecars. Missing
        # DR4 measurements remain blocked, without an implicit RV fallback.
        from ..emp import Simulation
        probe = Simulation()
        for name in ('read_loc', 'include_data', 'astrometry_mode', 'astrometry_reference',
                     'astrometry_solutions', 'astrometry_iad_options', 'rv_time_scale'):
            setattr(probe, name, deepcopy(getattr(simulation, name)))
        try:
            probe._resolve_astrometry_load(simulation.starname)
        except (ValueError, FileNotFoundError) as exc:
            audit.update(mode=requested_mode, status='blocked', model_prepared=False,
                         reason='Requested GDR4_ONLY inputs are unavailable', blockers=[str(exc)])
            return {'simulation': None, 'audit': audit}
    # Starts retain EMPRESS period/amplitude/phase/longitude/offset translation.
    # The requested small-e and sky-orientation intervals are initialization
    # choices, separate from the independent scientific support.
    _, starts = parameter_defaults(simulation)
    for block in simulation.blocks__:
        for parameter in block:
            interval = starts.get(parameter.name)
            if (interval is not None and parameter.fixed is None
                    and parameter.limits[0] <= interval[0] < interval[1] <= parameter.limits[1]):
                parameter.init_pos = interval

    # The native bridge deliberately loads with pre-analysis off. Its prepared
    # model becomes a template for a fresh diagnostic-enabled Simulation below.
    original_fingerprint = observation_fingerprint(_observations(simulation))
    diagnostic_config = deepcopy(pre_analysis_config or {})
    configured_stellar = diagnostic_config.pop('stellar_file', None)
    previous = existing_stellar_file or configured_stellar
    stellar_file = directory / 'stellar_info.json'
    receipt = None
    if stellar_patch is not None:
        # A supplement is not a read_loc and cannot be silently joined to a
        # different generation, even when both contain the same target names.
        _module('stellar_provenance_patch').load_target_patch(
            stellar_patch, target, expected_parent_root=root,
            expected_parent_sha256=audit['export_manifest_sha256'])
        receipt = _module('cloak_stellar_inputs').prepare_stellar_info(
            target, patch_root=stellar_patch, destination=stellar_file,
            existing_file=previous)
    else:
        from .activity_inputs import stellar_information
        if previous is not None:
            previous_path = Path(previous).resolve()
            if previous_path == stellar_file or previous_path == root or root in previous_path.parents:
                raise ValueError('Use a separate existing CLOAK metadata file, not an EMPRESS product')
            metadata = stellar_information(previous_path, save=False)
            if stellar_file.exists():
                raise FileExistsError('CLOAK stellar destination already exists; use a new output_directory')
            write_json(stellar_file, metadata)
        elif stellar_file.exists():
            raise FileExistsError('CLOAK stellar destination already exists; use a new output_directory')
    diagnostic_config.update(stellar_file=str(stellar_file),
                             output_dir=str(directory / 'diagnostics' / 'pre_analysis'))
    simulation.save_loc = str(directory) + '/'
    simulation.pre_analysis = True
    simulation.pre_analysis_config = diagnostic_config
    simulation.constrain['method'] = 'None'
    # The native bridge deliberately unsets the modeling mass. That is distinct
    # from a caller explicitly clearing a diagnostic metadata field.
    if simulation.starmass is None:
        simulation._explicit_starmass = False
    if simulation.starmass_err is None:
        simulation._explicit_starmass_err = False
    profile = run_configuration({
        'engine': engine or 'reddemcee', 'engine_config': engine_config or {},
        'run_config': run_config or {}, 'astrometry_mode': simulation.astrometry_mode})
    simulation.set_engine(profile.pop('engine'))
    for name, value in profile.items():
        current = getattr(simulation, name, None)
        if isinstance(value, dict) and isinstance(current, dict):
            current.update(deepcopy(value))
        else:
            setattr(simulation, name, deepcopy(value))
    count = sum(block.type_ == 'Keplerian' for block in simulation.blocks__)
    simulation.k_start = simulation.k_end = count
    binding = {'schema': 'cloak-empress-input-v1', 'export_root': str(root),
               'target': target, 'folder': audit['folder'], 'mode': audit['mode'],
               'manifest_sha256': audit['export_manifest_sha256'],
               'starts_sha256': audit['starts_sha256'],
               'input_relation': audit.get('input_relation'),
               'preparation': deepcopy(audit)}
    from .empress_seeds import build_seed_bank
    binding['initial_positions_by_count'] = build_seed_bank(root, target, configuration)
    if receipt is not None:
        binding['stellar_patch'] = {key: deepcopy(receipt[key])
                                   for key in ('source_bindings', 'counts')}
        receipt['empress_prepared_sha256'] = receipt['sha256']
        audit['stellar_sidecar'] = receipt
    simulation._empress_input = binding
    # EMPRESS positions are starts, not posterior measurements. Preserve their
    # explicit intervals in the unfitted snapshot rather than exporting a
    # library placeholder as if it were a fitted value.
    for block in simulation.blocks__:
        for parameter in block:
            parameter.value = None
    simulation._activity_capture_priors()
    from .activity_inputs import stellar_information
    simulation.stellar_info = stellar_information(stellar_file, save=False)
    input_paths = {Path(entry['path']) for entry in simulation.activity_input_files}
    input_paths.update(Path(mode['PATH']) / filename
                       for mode in simulation.data_wrapper if mode['use']
                       for filename in mode['filenames'])
    simulation.activity_input_files = [
        {'path': str(path.resolve()), 'sha256': sha256(path.read_bytes()).hexdigest()}
        for path in sorted(input_paths)]
    # Reuse the same fresh-Simulation path as every subsequent search fit. In
    # particular, joint models must never reload data after blocks are built.
    from .search import DEFAULT_CONFIG, _base_suggestion, _conditions, prepare_suggestion
    template = simulation.activity_fit_result()
    if requested_mode == 'GDR4_ONLY':
        # The temporary RV bridge's wrapper contains only RV. The fresh joint
        # model must load the explicitly requested AM stream too.
        template['data']['include_data'] = ['RV', 'AM']
    suggestion = _conditions(_base_suggestion(template, DEFAULT_CONFIG))
    simulation = prepare_suggestion(suggestion, output_directory=directory)
    simulation.apply_conditions()
    simulation.update_model()
    for block in simulation.blocks__:
        for parameter in block:
            parameter.value = None
    simulation._activity_capture_priors()
    audit['cloak_configuration'] = simulation.activity_fit_result()['configuration']
    if observation_fingerprint(_observations(simulation)) != original_fingerprint:
        raise ValueError('CLOAK diagnostic loading changed the EMPRESS fitting observations')
    if receipt is not None:
        # The owned file has passed through CLOAK normalization. Its receipt
        # describes these prepared bytes; immutable patch hashes remain in the
        # source binding, independently of later fitted-offset updates.
        receipt['sha256'] = sha256(stellar_file.read_bytes()).hexdigest()
        receipt['normalization'] = 'CLOAK stellar_information after native diagnostic loading'
    audit['cloak_pre_analysis'] = {'observation_fingerprint': original_fingerprint,
                                  'output_directory': str(directory),
                                  'stellar_file': str(stellar_file), 'sampling_started': False}
    write_json(directory / 'empress_preparation.json', audit)
    simulation.activity_fit_result(directory / 'fit_template.json')
    return {'simulation': simulation, 'audit': audit}


def plan_empress_search(export_root, target, config=None, *, search_config=None, **preparation):
    """Prepare a verified 0K baseline and a normal CLOAK bounded-search bundle.

    Start at 0K and retain CLOAK's residual-guided count policy. Saved EMPRESS
    intervals seed each newly introduced component when available; later fitted
    components retain their posterior starts. Added orbital priors come from
    CLOAK defaults or explicitly declared parameterisation-0 families in config.
    """
    from .search import plan_model_search

    if config is not None and not isinstance(config, dict):
        raise ValueError('A search requires independent EMPRESS preparation config')
    configuration = deepcopy(config or {})
    if configuration.get('branch_path') is not None:
        configuration.setdefault('seed_branch_path', configuration['branch_path'])
    configuration.update(component_count=0, branch_path='baseline')
    search = deepcopy(search_config or {})
    if search.get('new_planet_priors'):
        raise ValueError('Declare orbital priors in config.priors, not a second new_planet_priors mapping')
    # Target-specific KMAX is resolved during preparation; propagate those same
    # declarations to every later count, including numbered caller overrides.
    result = prepare_empress_target(export_root, target, configuration, **preparation)
    simulation = result['simulation']
    if simulation is None:
        return dict(result, bundle=None)
    priors = result['audit']['independent_configuration']['priors']
    families = ('Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude')
    for family in families:
        declaration = priors.get(family)
        if not isinstance(declaration, dict) or not all(key in declaration for key in ('limits', 'prior', 'prargs')):
            raise ValueError('Independent orbital family prior required for ' + family)
        limits = declaration['limits']
        if len(limits) != 2 or not np.isfinite(limits).all() or not limits[0] < limits[1]:
            raise ValueError('Invalid independent orbital support for ' + family)
    # Number-specific declarations remain authoritative when a count is added.
    search['new_planet_priors'] = {key: deepcopy(value) for key, value in priors.items()
                                 if key.rsplit(' ', 1)[0] in families or key in families}
    template = simulation.activity_fit_result()
    bundle = plan_model_search(template, config=search)
    directory = Path(result['audit']['cloak_pre_analysis']['output_directory'])
    write_json(directory / 'search_plan.json', bundle)
    return dict(result, bundle=bundle)
