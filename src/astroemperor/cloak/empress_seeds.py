"""Verified EMPRESS starting intervals for newly introduced CLOAK planets.

The native adapter owns phase/epoch translation and engineering intervals.
This module never changes scientific support, launches inference, or writes to
an EMPRESS generation. Retained planets continue to use their posterior starts.
"""
from copy import deepcopy
from importlib import import_module
import math
from pathlib import Path

import numpy as np

from .run_defaults import empress_configuration, rv_kmax


ORBITAL_FAMILIES = ('Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude')


def _supports(configuration, count):
    limits, excluded = {}, set()
    declarations = configuration['priors']
    widths = configuration['initial_half_widths']
    for number in range(1, count + 1):
        for family in ORBITAL_FAMILIES:
            name = family + ' ' + str(number)
            declaration = declarations.get(name, declarations.get(family))
            if not isinstance(declaration, dict):
                raise ValueError('Independent orbital prior required for ' + name)
            support = declaration.get('limits')
            if (not isinstance(support, (list, tuple)) or len(support) != 2
                    or not np.isfinite(support).all() or support[0] >= support[1]):
                raise ValueError('Invalid independent orbital support for ' + name)
            limits[name] = list(support)
            if declaration.get('fixed') is not None:
                excluded.add(name)
                continue
            width = widths.get(name, widths.get(family))
            if not np.isscalar(width) or not np.isfinite(width) or width <= 0:
                raise ValueError('Positive engineering half-width required for ' + name)
    return limits, excluded


def build_seed_bank(root, target, config):
    """Return JSON-safe ``count -> parameter -> init_pos`` native saved starts.

    Only data-derived saved components are consumed. A search's ``baseline``
    branch does not erase its selected EMPRESS leader: ``seed_branch_path`` can
    select another exact saved branch, or an explicit nonbaseline ``branch_path``
    supplies it. Counts without usable saved starts remain residual-guided.
    """
    source = import_module('empress.automated_emperor')
    root, _, record, handoff, datasets = source.load_export(root, target)
    root = Path(root)
    if not datasets:
        return {}
    loaded, all_times, centered = [], [], []
    for dataset in datasets:
        values = np.loadtxt(root / dataset['path'], ndmin=2)
        if (values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all()
                or np.any(values[:, 2] <= 0)):
            raise ValueError('Native EMPRESS seeds require finite RV time/value/error triples')
        mean = float(np.mean(values[:, 1]))
        center = mean if abs(mean) > 1e-6 else 0.0
        loaded.append({'group': dataset['group'], 'filename': dataset['filename'],
                       'center_mps': center})
        all_times.extend(values[:, 0].tolist())
        centered.extend((values[:, 1] - center).tolist())
    configuration = empress_configuration(rv_kmax(centered), config)
    branch = configuration.get('seed_branch_path')
    if branch is None and configuration.get('branch_path') not in (None, 'baseline'):
        branch = configuration['branch_path']
    if branch is not None:
        handoff = import_module('empress.branch_handoff').select_branch(handoff, branch)
    handoff = deepcopy(handoff)
    # A bank describes actually saved signals. Residual guidance remains the
    # source of new starts once those components have been exhausted.
    handoff['independent_starts'] = []
    distinct = []
    for component in handoff.get('data_derived_components', []):
        period = float(component['period_days'])
        if not math.isfinite(period) or period <= 0:
            raise ValueError('Saved EMPRESS periods must be positive and finite')
        if not any(abs(math.log(period / previous)) < 0.01 for previous in distinct):
            distinct.append(period)
    build = import_module('empress.emperor_wrapper_adapter').build_initialization
    bank = {}
    for count in range(1, len(distinct) + 1):
        limits, excluded = _supports(configuration, count)
        excluded.update('Offset ' + str(number) for number in range(1, len(loaded) + 1))
        try:
            initialization = build(
                handoff, loaded, min(all_times), limits,
                configuration['initial_half_widths'], component_count=count,
                input_relation=record.get('input_relation', 'unknown'),
                excluded_parameters=excluded)
        except ValueError:
            # A saved signal can lie outside an independently chosen support.
            # It supplies no usable start for that count; the prior is intact.
            continue
        starts = {entry['name']: [float(value) for value in entry['init_pos']]
                  for entry in initialization['parameters']
                  if entry['name'].rsplit(' ', 1)[0] in ORBITAL_FAMILIES}
        for number in range(1, count + 1):
            name = 'Eccentricity ' + str(number)
            support = limits[name]
            if name not in excluded and support[0] <= 0.0 < 0.1 <= support[1]:
                starts[name] = [0.0, 0.1]
        bank[str(count)] = starts
    return bank


def apply_empress_seeds(suggestion):
    """Seed only the newest planet, preserving existing planets and priors.

    Call after residual period seeding when introducing an additional planet.
    A usable saved EMPRESS start then takes precedence for that new planet;
    missing counts and intervals outside current support retain residual starts.
    """
    count = suggestion['model']['n_keplerians']
    bank = suggestion.get('data', {}).get('empress', {}).get('initial_positions_by_count', {})
    starts = bank.get(str(count), {})
    for family in ORBITAL_FAMILIES:
        name = family + ' ' + str(count)
        interval = starts.get(name)
        prior = suggestion['prior_conditions'].get(name, {})
        support = prior.get('limits')
        if (prior.get('fixed') is None and interval is not None and support is not None
                and len(interval) == len(support) == 2
                and np.isfinite(interval).all() and np.isfinite(support).all()
                and support[0] <= interval[0] < interval[1] <= support[1]):
            suggestion['initial_positions'][name] = deepcopy(interval)
    return suggestion
