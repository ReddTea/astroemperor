"""Shared kernel names, parameter order and default prior bounds."""


KERNEL_PARAMETER_NAMES = {
    'RealTerm': ('a', 'c'),
    'Matern32Term': ('sigma', 'rho'),
    'RotationTerm': ('period', 'sigma', 'Q0', 'dQ', 'f'),
    'SHOTerm': None,  # The selected equivalent SHO coordinates define their order.
    'GonzRotationTerm': ('rho', 'tau', 'A1', 'A2'),
}


def supported_kernel(name):
    return name in KERNEL_PARAMETER_NAMES


def kernel_parameter_names(name, supplied=None):
    """Return factory parameter order, retaining the selected SHO coordinates.

    Runtime writers must continue iterating their supplied parameter mapping:
    its insertion order also determines theta's GP block layout.
    """
    names = KERNEL_PARAMETER_NAMES[name]
    return tuple(supplied) if names is None else names


def default_kernel_bounds(parameter_name):
    """Return fresh bounds for a free kernel parameter."""
    return [1e-5, 1 if parameter_name == 'f' else 5]


def supports_vectorised_kernel(specification):
    """Check the existing batch-kernel contracts without reordering mappings."""
    terms = specification.get('terms', [])
    parameters = specification.get('params', [])
    if not terms or len(terms) != len(parameters):
        return False
    for name, params in zip(terms, parameters):
        if not supported_kernel(name):
            return False
        keys = set(params)
        if name == 'SHOTerm':
            if (len(keys & {'w0', 'rho'}) != 1 or len(keys & {'Q', 'tau'}) != 1
                    or len(keys & {'S0', 'sigma'}) != 1
                    or keys - {'w0', 'rho', 'Q', 'tau', 'S0', 'sigma', 'eps'}):
                return False
        elif keys != set(kernel_parameter_names(name)):
            return False
    # The scalar Gonz kernel consumes the whole GP block.
    return 'GonzRotationTerm' not in terms or terms == ['GonzRotationTerm']
