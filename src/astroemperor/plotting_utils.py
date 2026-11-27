"""Small axis-formatting operations shared by plotting entry points."""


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
