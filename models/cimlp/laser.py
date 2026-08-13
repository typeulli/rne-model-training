"""Geometry of the moving laser beam, used to gate the network output.

A copy of ``models/cgmlp/laser.py`` with the envelope replaced: where that module
puts a Gaussian on the beam, this puts a soft-cored inverse distance,
``sigma / r``. Nothing else changes -- in particular nothing here mentions the
laser power, since the beam's *position* is what the gate is built from and that
is a function of time alone, so the gate crosses over to the control model
unchanged. Kept as a copy rather than an import so an experiment on one model
cannot shift the other underneath it.

``BEAM_RADIUS``, ``LASER_START_X``, ``LASER_Y`` and ``SCAN_SPEED`` are recovered
from the data by ``python calibrate.py``.

Every quantity is SI (metres, seconds).
"""

from __future__ import annotations

import torch
from torch import Tensor

MM = 1.0e-3

# ---------------------------------------------------------------------------
# Fitted jointly across all seven powers by `python calibrate.py`.
# ---------------------------------------------------------------------------
BEAM_RADIUS = 1.6971 * MM  # r_b [m]
LASER_START_X = 4.8683 * MM
LASER_Y = 4.9929 * MM
SCAN_SPEED = 10.0000 * MM  # [m s^-1]

# Not fitted: the beam scans the top face of the exported domain, z = z_max.
LASER_Z = 6.0000 * MM

# The `sigma` of `radial_gate`, doing two jobs at once: it removes the 1/r
# singularity at the beam centre, and being the beam radius it is also the
# length over which the envelope falls to half its peak.
SOFT_CORE = BEAM_RADIUS  # sigma [m]


def beam_centre_x(t: Tensor | float) -> Tensor | float:
    """``x_l(t) = LASER_START_X + SCAN_SPEED * t``, the beam centre at time ``t``."""
    return LASER_START_X + SCAN_SPEED * t


def radial_gate(coords: Tensor, soft_core: Tensor | float = SOFT_CORE) -> Tensor:
    """``[batch, 1]`` unit-peak ``sigma / r`` envelope around the beam.

    ``G(x, y, z, t) = sigma / r``,  ``r = sqrt(xi^2 + (y - y_l)^2 + (z - z_l)^2 + sigma^2)``

    with ``xi = x - x_l(t)`` and ``sigma`` the ``soft_core``. The ``sigma^2`` under
    the root is what keeps ``1/r`` finite at the source; it also fixes the peak at
    ``sigma / sigma = 1`` on the beam centre, so the gate is unit-peak like the
    Gaussian it replaces and ``p`` means the same thing in both.

    Unlike the Gaussian it is symmetric about the beam in the same way but decays
    algebraically rather than exponentially, so it reaches much further: at one
    beam radius out it is 0.71 against the Gaussian's 0.14, and at four radii
    0.24 against 1.3e-14.
    """
    x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
    xi = x - beam_centre_x(t)
    radius = torch.sqrt(
        xi**2 + (y - LASER_Y) ** 2 + (z - LASER_Z) ** 2 + soft_core**2
    )
    return soft_core / radius
