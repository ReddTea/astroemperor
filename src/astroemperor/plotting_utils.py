"""Small axis-formatting operations shared by plotting entry points."""


def temperature_colors(ntemps):
    """EMPEROR's cold-to-hot colour scale; pairs use their colder endpoint."""
    import matplotlib
    import numpy as np
    return matplotlib.colormaps['plasma'](np.linspace(0, .85, ntemps))


def set_spine_width(axes, linewidth):
    """Apply one frame width to each supplied axis."""
    for axis in axes:
        for spine in axis.spines.values():
            spine.set_linewidth(linewidth)


def format_sky_axis(axis, adjustable):
    """Use equal sky coordinates with right ascension increasing leftward."""
    axis.set_aspect('equal', adjustable=adjustable)
    axis.autoscale_view()
    axis.invert_xaxis()
