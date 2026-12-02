"""Finish one CLOAK model before removing its owned chain storage.

Plotting and the final diagnostic snapshot still need a live sampler. Cleanup
therefore runs only after both have succeeded; failed processing keeps chains
available for diagnosis and retry. The caller decides whether a run is managed
by CLOAK before invoking this hook.
"""
from copy import deepcopy
from pathlib import Path

from .activity_workflow import write_json


def finish_cloak_run(simulation):
    """Save plots and a final fit snapshot, then clean only this run's chains.

    Repeated calls for the same output directory and backend are idempotent.
    If writing the cleanup receipt fails after cleanup itself succeeded, a
    retry writes that receipt without trying to read the deleted backend.
    In-memory posterior samples remain available to the caller.
    """
    directory = Path(simulation.saveplace).resolve()
    identity = (str(directory), getattr(simulation, 'backend_name', None))
    states = getattr(simulation, '_cloak_run_finalizations', None)
    if states is None:
        states = simulation._cloak_run_finalizations = {}
    state = states.setdefault(identity, {})
    if state.get('finished'):
        return deepcopy(state.get('receipt'))

    if not state.get('plots_saved'):
        simulation.run_plot_routines()
        state['plots_saved'] = True
    if not state.get('snapshot_saved'):
        simulation.activity_fit_result(directory / 'diagnostics' / 'fit_result.json')
        state['snapshot_saved'] = True

    if getattr(simulation, 'delete_chains_after_run', True):
        if not state.get('cleanup_done'):
            from .run_cleanup import cleanup_run_chains
            state['receipt'] = cleanup_run_chains(simulation)
            state['cleanup_done'] = True
        write_json(directory / 'diagnostics' / 'chain_cleanup.json', state['receipt'])
    else:
        state['receipt'] = None
    state['finished'] = True
    return deepcopy(state['receipt'])
