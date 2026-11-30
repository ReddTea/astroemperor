"""Shared numerical evaluation for decoded scalar RV models."""

import kepler
import numpy as np


def keplerian_rv(mean_anomaly, amplitude, eccentricity, longitude):
    """Evaluate RV after a template has decoded its orbital parameters."""
    eccentric_anomaly = kepler.solve(mean_anomaly, np.repeat(eccentricity, len(mean_anomaly)))
    true_anomaly = 2.0 * np.arctan(
        np.sqrt((1.0 + eccentricity) / (1.0 - eccentricity)) * np.tan(eccentric_anomaly / 2.0)
    )
    return amplitude * (np.cos(true_anomaly + longitude) + eccentricity * np.cos(longitude))
