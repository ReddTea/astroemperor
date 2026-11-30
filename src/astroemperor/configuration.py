"""Named views of public configuration mappings and resolved loading state."""

from typing import NamedTuple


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
