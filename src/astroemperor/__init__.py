# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Metadata about the package
__version__ = '1.1'
__name__ = 'astroemperor'
__url__ = "https://astroemperor.readthedocs.io"

from .emp import Simulation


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
        **{name: 'controller.' + name for name in (
            'activity', 'activity_controller', 'activity_inputs',
            'activity_workflow', 'stellar_catalogues', 'stellar_enrichment',
            'stellar_simbad')},
    }

    def register(name, destination):
        old_name = __name__ + '.' + name
        new_name = __name__ + '.' + destination
        module = sys.modules.get(new_name)
        if module is None:
            module = ModuleType(old_name, 'Compatibility alias for ' + new_name)
            module.__package__ = __name__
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
                setattr(sys.modules[__name__], name, canonical)
                return getattr(canonical, attribute)

            module.__getattr__ = resolve
        sys.modules[old_name] = module
        setattr(sys.modules[__name__], name, module)

    for name, destination in destinations.items():
        register(name, destination)


_register_legacy_imports()
del _register_legacy_imports

__all__ = ['Simulation']
