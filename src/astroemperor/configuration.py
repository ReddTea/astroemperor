"""Named views of public configuration mappings and resolved loading state."""

from typing import NamedTuple


def reddemcee_moves(specs):
    """Build a weighted move schedule from serialisable engine settings."""
    import math
    from reddemcee.moves import DifferentialEvolutionMove, StretchMove

    factories = {'stretch': StretchMove, 'de': DifferentialEvolutionMove}
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ValueError("moves must be a nonempty list of move settings")
    schedule = []
    for spec in specs:
        if isinstance(spec, dict) and spec.get('name') == 'snooker':
            from reddemcee.moves import DESnookerMove
            factories['snooker'] = DESnookerMove
        if not isinstance(spec, dict) or spec.get('name') not in factories:
            raise ValueError("Specify each move as a dict with name 'stretch', 'de' or 'snooker'")
        options = spec.copy()
        factory = factories[options.pop('name')]
        weight = float(options.pop('weight', 1.))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Move weights must be finite and positive")
        schedule.append((factory(**options), weight))
    return schedule


class SamplerSetup(NamedTuple):
    ntemps: int
    nwalkers: int
    nsweeps: int
    nsteps: int


class PlotSpecification(NamedTuple):
    name: str
    function: object
    nice_name: str

    @classmethod
    def from_options(cls, options):
        return cls(options['name'], options.get('function'), options['nice_name'])


class AstrometryLoadPlan(NamedTuple):
    selected_mode: object
    mode: object
    include: object
    selection: object
    datasets: object
    anchor: object
    reference: object
    inputs: dict
    automatic_inputs: dict
    automatic_reference: object
