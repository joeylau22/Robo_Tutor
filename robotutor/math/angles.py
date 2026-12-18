"""Angle wrapping.

wrap_angle maps radians onto the half-open interval [-pi, pi). The value pi
lands on -pi. Non-angular quantities must not be passed to this function.
"""

from __future__ import annotations

import math

import numpy as np

INTERVAL = "[-pi, pi)"


def wrap_angle(angle):
    array = np.asarray(angle, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError("angles must be finite")
    wrapped = np.mod(array + math.pi, 2.0 * math.pi) - math.pi
    if np.isscalar(angle) or getattr(angle, "shape", None) == ():
        return float(wrapped)
    return wrapped
