# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Metadata about the package
__version__ = '1.3.1'
__name__ = 'astroemperor'
__url__ = "https://astroemperor.readthedocs.io"

def __getattr__(name):
    # Generated likelihoods import numerical submodules, not the simulation,
    # plotting, reporting or model-building stack.
    if name == 'Collection':
        from .collection import Collection
        return Collection
    if name == 'Simulation':
        from .emp import Simulation
        import sys
        sys.modules[__name__].Simulation = Simulation
        return Simulation
    raise AttributeError(name)



def _register_legacy_imports():
    """Keep historical imports and pickle references usable after module moves.

    Optional mission loaders and plotting modules stay lazy, as they were
    before the move. New code and new pickles use the canonical locations.
    """
    from importlib import import_module
    from importlib.machinery import ModuleSpec
    import sys
    from types import ModuleType

    destinations = {
        'parameter_formats': 'param_repo',
        'parameter_layout': 'param_repo',
        'units': 'globals',
        **{name: 'astrometry.' + name for name in (
            'gaia_iad', 'joint_astrometry', 'joint_gaia', 'joint_hipparcos',
            'astrometry_geometry', 'astrometry_inputs', 'astrometry_plotting')},
        **{name: 'cloak.' + name for name in (
            'activity', 'activity_inputs',
            'activity_workflow', 'stellar_catalogues', 'stellar_enrichment',
            'stellar_simbad')},
        'activity_controller': 'cloak.search',
    }

    # The former controller package is an alias, not a second copy of CLOAK.
    # Keep nested imports and serialized ActivityWorkflow references usable.
    cloak = import_module(__name__ + '.cloak')
    sys.modules[__name__ + '.controller'] = cloak
    setattr(sys.modules[__name__], 'controller', cloak)
    for name in ('activity', 'activity_controller', 'activity_inputs',
                 'activity_workflow', 'stellar_catalogues',
                 'stellar_enrichment', 'stellar_simbad'):
        destinations['controller.' + name] = destinations[name]

    def register(name, destination):
        old_name = __name__ + '.' + name
        new_name = __name__ + '.' + destination
        parent_name, _, attribute_name = old_name.rpartition('.')
        module = sys.modules.get(new_name)
        if module is None:
            module = ModuleType(old_name, 'Compatibility alias for ' + new_name)
            module.__package__ = parent_name
            module.__spec__ = ModuleSpec(old_name, loader=None)

            def resolve(attribute):
                # Introspection probes module metadata during dependency imports.
                # Those probes must not initialize other optional modules.
                if attribute.startswith('__') and attribute != '__all__':
                    raise AttributeError(attribute)
                canonical = import_module(new_name)
                module.__dict__.pop('__getattr__', None)
                module.__dict__.update(vars(canonical))
                sys.modules[old_name] = canonical
                setattr(sys.modules[parent_name], attribute_name, canonical)
                return getattr(canonical, attribute)

            module.__getattr__ = resolve
        sys.modules[old_name] = module
        setattr(sys.modules[parent_name], attribute_name, module)

    for name, destination in destinations.items():
        register(name, destination)


_register_legacy_imports()
del _register_legacy_imports

def restore(path, k=None):
    """Open a saved run or kN model without importing generated code."""
    from .results import Results
    return Results(path, k=k)


def report(path, output=None, **options):
    """Build a standalone scientific report from a target, run or model."""
    from .target_report import report as build
    return build(path, output, **options)


__all__ = ['Simulation', 'restore', 'Collection', 'report']
