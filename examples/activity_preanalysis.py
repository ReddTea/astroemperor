"""Sampler-free HD55693/HIP54597 example; see docs/user-guide/ug-activity.md.

Run from the repository root:
  python examples/activity_preanalysis.py --output .cache/activity-example

HD55693 uses the tutorial observations. HIP54597 uses the existing local
Private/datafiles copy; pass --hip-root to use another datafiles parent. No
private observations are copied into the example or its documentation.
"""
import argparse
from pathlib import Path

import numpy as np

from astroemperor import Simulation
from astroemperor.controller.activity_controller import fit_cycle_sinusoid, suggest_models
from astroemperor.controller.activity_workflow import write_json


def screening_example(target, root, destination):
    if not (root / 'datafiles' / target / 'RV').is_dir():
        return {'target': target, 'status': 'unavailable',
                'reason': 'Supply a datafiles parent containing this target with --hip-root/--hd-root.'}
    sim = Simulation()
    sim.read_loc = str(root.resolve()) + '/'
    sim.include_data = ['RV']
    sim.pre_analysis = True
    sim.pre_analysis_config = {
        'seed': 42, 'max_frequencies': 6000, 'alias_max_comparisons': 12,
        'stellar_file': str(destination / 'stellar_info.json'),
        'output_dir': str(destination / 'pre_analysis'),
    }
    # No mass, spectral type or rotation period is invented. An existing
    # documented stellar-info file or explicit sim.stellar_information may be
    # supplied here. Headerless HD55693 activity columns remain unknown.
    sim.load_data(target)
    combined = next(series for series in sim.activity_diagnostics['periodograms']
                    if series['kind'] == 'rv' and series['instrument'] == 'combined')
    baseline = np.ptp(sim.my_data['BJD'])
    peaks = [peak for peak in combined['candidates']
             if 1.5 < peak['period'] < baseline and not peak['poorly_resolved']]
    if not peaks:
        return {'target': target, 'status': 'diagnostics_saved',
                'reason': 'No resolved candidate inside the unchanged default Keplerian support.'}
    peak = peaks[0]
    observations = {'time': sim.my_data['BJD'].to_numpy(), 'rv': sim.my_data['RV'].to_numpy(),
                    'error': sim.my_data['eRV'].to_numpy(), 'instrument': sim.my_data['Flag'].to_numpy()}
    point = fit_cycle_sinusoid(observations, peak['period'])
    if point['status'] != 'ok':
        return {'target': target, 'status': 'diagnostics_saved', 'reason': point['reason']}
    # Save a resolved sampling configuration for executable suggestions; this
    # selects an engine but does not instantiate or launch a sampler.
    sim.set_engine('reddemcee')
    # This provisional circular point fit exists only to demonstrate controller
    # serialization. It is not an Emperor posterior or an evidence estimate.
    sim.k_start = 1
    sim._autorun_add_blocks()
    for block in sim.blocks__:
        for parameter in block:
            parameter.value = float(np.mean(parameter.limits))
            if block.type_ == 'Keplerian':
                parameter.value = {
                    'Period': point['period'], 'Amplitude': point['amplitude'],
                    'Phase': point['phase'], 'Eccentricity': 0., 'Longitude': 0.,
                }[parameter.name.split()[0]]
            elif block.type_ == 'Offset':
                parameter.value = 0.
    sim._activity_capture_priors()
    fit = sim.activity_fit_result()
    fit['example_status'] = 'Provisional circular sinusoidal point fit; Emperor sampler not run.'
    fit['run_id'] = target + ':screening_example'
    write_json(destination / 'screening_fit.json', fit)
    bundle = suggest_models(fit, output=destination / 'suggestions.json')
    return {'target': target, 'status': 'advisory_only', 'period': peak['period'],
            'suggestions': len(bundle['suggestions']), 'flags': len(bundle['flags']),
            'directory': str(destination), 'evidence': 'unavailable; no sampling performed'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hd-root', type=Path, default=Path('docs/tutorials'))
    parser.add_argument('--hip-root', type=Path, default=Path('Private'))
    parser.add_argument('--output', type=Path, default=Path('.cache/activity-example'))
    args = parser.parse_args()
    summary = [screening_example(target, root, args.output.resolve() / target)
               for target, root in [('HD55693', args.hd_root), ('HIP54597', args.hip_root)]]
    write_json(args.output / 'example_summary.json', summary)
    for result in summary:
        print(result)


if __name__ == '__main__':
    main()
