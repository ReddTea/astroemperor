"""Platform information and quiet terminal/environment detection."""

import os
import sys
import platform
import multiprocessing

import numpy as np


def terminal_width(default=80):
    try:
        return os.get_terminal_size().columns
    except OSError:
        try:
            if 'pandas' not in sys.modules:
                return default
            return sys.modules['pandas'].get_option('display.width')
        except (ImportError, KeyError, ValueError):
            return default


def shell_environment(shell=None):
    if shell is None:
        try:
            shell = get_ipython()
        except NameError:
            return 'python-terminal'
    if shell is None:
        return 'python-terminal'
    shell_type = type(shell)
    if shell_type.__name__ == 'ZMQInteractiveShell':
        return 'jupyter-notebook'
    if shell_type.__name__ == 'TerminalInteractiveShell':
        return 'ipython-terminal'
    if shell_type.__module__ == 'google.colab._shell':
        return 'google-colab'
    return 'python-terminal'


_PLATFORM_SYSTEM = platform.system()
_SYS_PLATFORM = sys.platform
_OS_NAME = os.name
_CORES = multiprocessing.cpu_count()
_OS_ROOT = os.path.dirname(__file__)
_TERMINAL_WIDTH = terminal_width()
_SHELL_ENV = shell_environment()


DAYS_PER_YEAR = 365.25
SECONDS_PER_DAY = 86400.0
NANOSECONDS_PER_DAY = 86_400_000_000_000
AU_METRES = 149597870700.0
GRAVITATIONAL_CONSTANT = 6.67430e-11
SOLAR_MASS_KG = 1.98847e30
JUPITER_MASS_KG = 1.89813e27
PC_PER_KPC = 1e3

MAS_PER_DEG = 3.6e6
MAS_PER_DEG_LONG = np.longdouble(MAS_PER_DEG)
MAS_PER_RAD = np.rad2deg(1.0) * MAS_PER_DEG
AUYR_KMS = AU_METRES / 1000.0 / (DAYS_PER_YEAR * SECONDS_PER_DAY)
LOG_2PI = np.log(2.0 * np.pi)

# These rounded conversions are part of the existing legacy model convention.
LEGACY_PC_TO_AU = 206265
LEGACY_MAS_PER_RAD = 206265e3
LEGACY_AUYR_KMS = 4.74047
