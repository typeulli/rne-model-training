"""Geometry of the moving laser beam, used to gate the network output.

A copy of ``models/cimlp/laser.py`` with one factor added. That module puts a
soft-cored inverse distance on the beam, ``sigma / sqrt(r^2 + sigma^2)``; this
multiplies it by Rosenthal's exponential:

    ``e(x, y, z, t) = sigma * exp[-v (R + xi) / (2 alpha)] / sqrt(R^2 + sigma^2)``

with ``xi = x - x_l(t)``, ``R = sqrt(xi^2 + (y - y_l)^2 + (z - z_l)^2)`` the
**true** point-source radius, ``v`` the scan speed and ``alpha`` the diffusivity.
Nothing else changes, so the pair ``cemlp`` / ``cimlp`` isolates exactly one
thing: what the travelling source's exponential is worth on top of an envelope
that is otherwise the same.

Where the soft core goes, and where it does not
-----------------------------------------------
``sigma`` sits **only under the divisor's root**, which is the one place ``1/R``
would diverge. The exponent takes ``R`` bare. That is deliberate and it is the
same choice :mod:`models.cjjmlp.laser` sets out at length: soften ``R`` inside the
exponent as well and ``R_soft + xi`` stops vanishing behind the beam, which drags
the envelope's maximum ``v sigma^2 / (4 alpha)`` -- 3.0 mm at the shipped
constants -- back into the wake. With the bare radius in the exponent,
``R + xi = 0`` identically behind the beam on the centre line, so:

* **the peak is exactly 1, exactly on the beam.** ``R = 0`` there, the exponential
  is ``exp(0)``, and the divisor is ``sigma``. No numerical sweep normalises this
  gate -- ``sigma`` in the numerator is the whole normalisation, as it is in
  ``cimlp``.
* **behind the beam the gate is ``cimlp``'s exactly.** The exponential is 1 on the
  centre line, leaving ``sigma / sqrt(xi^2 + sigma^2)``: the same algebraic tail,
  untouched.
* **ahead of the beam it is cut off.** ``R ~ +xi`` there, so the exponent is
  ``-v xi / alpha`` and the envelope dies over ``alpha / v`` = 0.239 mm, which on
  this grid is one cell.

So the difference between this gate and ``cimlp``'s is entirely in front of the
beam and off to the sides, and behind it there is no difference at all. That is
the asymmetry Rosenthal's solution carries and a symmetric ``1/r`` does not.

What is *not* here
------------------
**No image sources.** ``cjmlp`` and ``cjjmlp`` sum copies of the source at
``z = 2 n d`` with alternating signs so that the plate's insulated top and
ambient-held bottom are satisfied exactly. This is the bare ``n = 0`` term. The
two boundary conditions are therefore *not* met by this envelope -- which costs
nothing at the top face, where the images are what enforce a condition the single
source nearly satisfies anyway, and does mean the gate does not know the plate has
a bottom. Adding the sum back is what ``cjjmlp`` already is; keeping it out is
what makes this a one-factor change from ``cimlp`` rather than a second model of
the plate.

**No amplitude.** ``Q`` and ``k`` do not appear. They set only the scale, and the
gate is normalised to a unit peak exactly as ``cimlp``'s and ``cgmlp``'s are: the
amplitude is what the network and its ``dT`` scale already carry.

Nothing here mentions the laser power -- the beam's *position* is what the gate is
built from, and that is a function of time alone -- so the gate crosses over to
the control model unchanged. Kept as a copy rather than an import so an experiment
on one model cannot shift the other underneath it.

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
SCAN_SPEED = 10.0000 * MM  # v [m s^-1]

# alpha = k / (rho c_p), fitted at correlation 0.979 against the interior
# Laplacian; the same number `models/cjmlp/laser.py` uses, and the one
# `models/cpimlp/loss.py` sets `conductivity` from.
DIFFUSIVITY = 2.3935e-6  # alpha [m^2 s^-1]

# Not fitted: the beam scans the top face of the exported domain, z = z_max.
LASER_Z = 6.0000 * MM

# The `sigma` of `exponential_gate`, doing two jobs at once, both of them in the
# divisor: it removes the 1/R singularity at the beam centre, and being the beam
# radius it is the length over which the algebraic part of the envelope falls to
# 1/sqrt(2). It does *not* set the decay ahead of the beam -- that is alpha / v,
# and it is 0.239 mm however wide the soft core is.
SOFT_CORE = BEAM_RADIUS  # sigma [m]


def beam_centre_x(t: Tensor | float) -> Tensor | float:
    """``x_l(t) = LASER_START_X + SCAN_SPEED * t``, the beam centre at time ``t``."""
    return LASER_START_X + SCAN_SPEED * t


def exponential_gate(
    coords: Tensor,
    soft_core: Tensor | float = SOFT_CORE,
    diffusivity: Tensor | float = DIFFUSIVITY,
) -> Tensor:
    """``[batch, 1]`` unit-peak Rosenthal envelope around the beam.

    ``e(x, y, z, t) = sigma * exp[-v (R + xi) / (2 alpha)] / sqrt(R^2 + sigma^2)``

    with ``xi = x - x_l(t)``, ``R = sqrt(xi^2 + (y - y_l)^2 + (z - z_l)^2)`` and
    ``sigma`` the ``soft_core``. ``coords`` is ``[batch, 4]`` of ``(x, y, z, t)``
    in metres and seconds; the result is dimensionless, 1 on the beam centre and
    falling to 0 away from it, so it stands in the same role and on the same scale
    as ``cimlp``'s ``sigma / r`` and ``cgmlp``'s Gaussian, and ``p`` means the same
    thing in all three.

    The exponent is never positive -- ``R >= |xi|`` by construction, so
    ``R + xi >= 0`` -- and no term can overflow. Far ahead of the beam it
    underflows to zero, which is the right answer there and is what the learnable
    floor ``p`` of ``G = e + p`` is for: unlike ``cimlp``'s envelope, which bottoms
    out at 0.042 in the far corner of a 40 mm plate, this one really does reach
    zero, and the floor is then the only thing under the quotient.
    """
    x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
    xi = x - beam_centre_x(t)
    radius = torch.sqrt(xi**2 + (y - LASER_Y) ** 2 + (z - LASER_Z) ** 2)
    decay = torch.exp(-SCAN_SPEED * (radius + xi) / (2.0 * diffusivity))
    return soft_core * decay / torch.sqrt(radius**2 + soft_core**2)
