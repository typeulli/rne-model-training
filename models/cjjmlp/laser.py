"""The moving-source field CJJMLP gates its output with, softened in one place only.

``models/cjmlp/laser.py`` softens the point source by replacing the radius with
``sqrt(xi^2 + y^2 + z^2 + sigma^2)`` **everywhere it appears** -- in the ``1/r``
that would otherwise diverge, and inside the exponent ``exp[-v (r + xi) / (2 alpha)]``
as well. The first is necessary; the second is not, and it has a consequence that
is easy to miss.

Behind a true point source, ``r = |xi|`` exactly, so ``r + xi = 0`` and the
exponential is 1: there is no decay at all in the wake, and what is left is the
``1/r`` tail. Soften ``r`` inside the exponent and that stops being true. For
``|xi| >> sigma``,

    ``r_soft + xi = sqrt(xi^2 + sigma^2) - |xi| ~ sigma^2 / (2 |xi|)``

so the exponent becomes ``-v sigma^2 / (4 alpha |xi|)``: a suppression that is
strongest *at* the beam and relaxes away from it. That is a factor which grows
with distance behind the beam, multiplying a ``1/r`` that shrinks with it, and the
maximum of the product lands where they balance,

    ``|xi|_peak ~ v sigma^2 / (4 alpha)``

-- **quadratic in the soft core**. With the shipped ``sigma`` = 1.6971 mm,
``v`` = 10 mm/s and ``alpha`` = 2.3935e-6 m^2/s that is 3.0 mm, and a fine sweep
of ``cjmlp``'s own gate puts it at 3.20 mm. The solver's field peaks 0.12 mm
behind the beam on this grid. So ``cjmlp``'s envelope is misaligned with the field
it is meant to resemble by nearly two beam radii, and the misalignment is not a
choice -- it is a side effect of a soft core that was picked for smoothness.

``models/cjmlp/laser.py`` never claims otherwise; its ``_peak`` docstring records
that a soft core of a few mm "puts it 3.2 mm back". But it does mean ``sigma``
controls two things at once -- how smooth the gate is, and where it peaks -- and
they cannot be set independently.

This module separates them. The soft core stays in the denominator, where it is
what stops ``1/r`` diverging, and the exponent takes the **true point-source
radius**:

    ``sum_n (-1)^n exp[-v (R_n + xi) / (2 alpha)] / sqrt(R_n^2 + sigma^2)``
    ``R_n = sqrt(xi^2 + y^2 + (z - 2 n d)^2)``

With that, behind the beam on the centre line ``R_0 + xi`` is identically zero,
the exponential is 1, and the whole expression is the monotonically falling
``1/sqrt(xi^2 + sigma^2)``. **The maximum sits exactly on the beam, for every
``sigma``.** ``sigma`` now sets only how sharp the peak is, which is what it was
meant to do.

What is preserved, and why
--------------------------
The two boundary conditions survive intact, and it is worth saying why rather
than trusting it. Both radii -- ``R_n`` and its softened partner -- are **even in
the depth offset**, and the alternating signs are untouched. So:

* **Insulated top** (``dT/dz = 0`` at the heated face): images at ``+2nd`` and
  ``-2nd`` share a sign and are mirror images in ``z``, so their ``z``-derivatives
  cancel there term by term, whatever the radius is a function of.
* **Ambient bottom** (``T = T_inf`` at ``z = 0``): the terms ``n`` and ``-n-1``
  carry opposite signs and equal offsets in magnitude, so they cancel exactly.

Both arguments use only evenness and the sign pattern, neither of which this
module changes.

The exponent is still never positive: ``R_n >= |xi|`` holds for the true radius
just as it did for the softened one, so ``R_n + xi >= 0`` and no term can
overflow. Terms far ahead of the beam still underflow to zero, which is the right
answer for them.

What this changes about the *shape*, so it is not a surprise later: the peak moves
forward by 3.2 mm onto the beam, and, because it is no longer suppressed, the wake
is much weaker **relative to** that peak. Twenty millimetres behind the beam
``cjmlp``'s gate is at 0.40 of its own maximum and this one is at 0.085. Whether
that trades well is a question for a training run, not for this docstring --
``models/cjmlp/laser.py`` records at length that the better-looking gate is
repeatedly the worse factor, and nothing here repeals that.

Constants are ``cjmlp``'s, which are the ones ``python calibrate.py`` recovered
from the data; every quantity is SI.
"""

from __future__ import annotations

import torch
from torch import Tensor

MM = 1.0e-3

# ---------------------------------------------------------------------------
# Fitted jointly across all seven powers by `python calibrate.py`.
# ---------------------------------------------------------------------------
BEAM_RADIUS = 1.6971 * MM  # r_b [m], the 1/e^2 spot -- the `sigma` of the soft core
LASER_START_X = 4.8683 * MM
LASER_Y = 4.9929 * MM
SCAN_SPEED = 10.0000 * MM  # v [m s^-1]

# alpha = k / (rho c_p), fitted at correlation 0.979 against the interior
# Laplacian; see models/cpimlp/loss.py, where the same number sets `conductivity`.
DIFFUSIVITY = 2.3935e-6  # alpha [m^2 s^-1]

# The soft core, now doing one job instead of two: it sets how sharp the peak is
# and nothing else. `cjmlp` inherited this value from a sweep in which it also
# set the peak's position, so it is a reasonable starting point rather than a
# settled one -- `--soft-core` is worth re-sweeping for this gate.
SOFT_CORE = BEAM_RADIUS  # sigma [m]

# Not fitted: the geometry of the exported domain. The beam scans z = z_max and
# the solver holds z = 0 at ambient, so the plate is `THICKNESS` thick and its
# heated face is at `LASER_Z`.
LASER_Z = 6.0000 * MM
THICKNESS = 6.0000 * MM  # d [m]

# Terms kept either side of n = 0. The images sit 2d = 12 mm apart and the field
# decays over alpha/v = 0.24 mm, so they are individually negligible -- but they
# are what makes T vanish on the bottom face, where the real source is just as
# negligible, so the cancellation there is exact regardless of how small both are.
IMAGES = 3

# The true radius is exactly zero at the beam centre, where the exponent it feeds
# is zero too, so the *value* is well defined there. Its derivative is not, and
# `torch.sqrt` at zero returns an infinite gradient. This floor is 1e-15 m -- far
# below any length in this problem and below float32's resolution at these
# magnitudes -- so it changes no value and only keeps a gradient finite for any
# caller that asks for one. It is not a soft core.
_RADIUS_FLOOR = 1.0e-30  # [m^2], applied to the squared radius


def beam_centre_x(t: Tensor | float) -> Tensor | float:
    """``x_l(t) = LASER_START_X + SCAN_SPEED * t``, the beam centre at time ``t``."""
    return LASER_START_X + SCAN_SPEED * t


def _series(
    xi: Tensor,
    y: Tensor,
    depth: Tensor,
    speed: Tensor | float,
    diffusivity: Tensor | float,
    soft_core: Tensor | float,
    thickness: Tensor | float,
    images: int,
) -> Tensor:
    """``sum_n (-1)^n exp[-v (R_n + xi) / (2 alpha)] / sqrt(R_n^2 + sigma^2)``, in ``m^-1``.

    ``depth`` is measured from the heated face, so it runs from 0 down to ``-d``.

    The one difference from :func:`models.cjmlp.laser._series`: the exponent takes
    ``R_n``, the true point-source radius, and only the divisor is softened. See
    the module docstring for why -- in one line, softening the exponent moves the
    maximum ``v sigma^2 / (4 alpha)`` behind the beam, and nothing wants it there.
    """
    order = torch.arange(-images, images + 1, device=xi.device)
    sign = (1 - 2 * (order % 2)).to(xi.dtype)  # +1, -1, +1, ... about n = 0
    offset = depth - 2.0 * thickness * order.to(xi.dtype)  # [batch, 2*images+1]

    squared = xi**2 + y**2 + offset**2
    # The point source itself, for the exponent. `R_n >= |xi|`, so `R_n + xi >= 0`
    # and the exponent is never positive.
    radius = torch.sqrt(squared.clamp_min(_RADIUS_FLOOR))
    # Softened, for the divisor -- the only place the divergence is.
    divisor = torch.sqrt(squared + soft_core**2)

    return (
        sign * torch.exp(-speed * (radius + xi) / (2.0 * diffusivity)) / divisor
    ).sum(dim=-1, keepdim=True)


_PEAK: dict[tuple[float, float, float, int], float] = {}


def _peak(
    diffusivity: Tensor | float,
    soft_core: Tensor | float,
    thickness: Tensor | float,
    images: int,
) -> float:
    """The series' maximum, which normalises the gate to a unit peak.

    Here the maximum is at ``xi = 0`` analytically -- behind the beam the
    exponential is 1 and ``1/sqrt(xi^2 + sigma^2)`` only falls, ahead of it both
    factors fall -- so unlike ``cjmlp`` this could be evaluated in closed form.
    The sweep is kept anyway, at the same resolution and over the same window, so
    that the two modules normalise by the same procedure and a difference between
    their gates is a difference of physics rather than of bookkeeping. It also
    stays correct if someone later gives the images a spacing at which ``xi = 0``
    is no longer the argmax.

    Cached against the constants that produced it, so every call after the first
    is a dict lookup. Being a plain float it carries no gradient; nothing needs
    one today.
    """
    key = (float(diffusivity), float(soft_core), float(thickness), int(images))
    if key not in _PEAK:
        # The same window `cjmlp` sweeps. It contains xi = 0 exactly (the step is
        # 5 um and the window starts at -20 mm), which is where this maximum is.
        offsets = torch.linspace(-0.020, 0.002, 4401, dtype=torch.float64).reshape(-1, 1)
        zeros = torch.zeros_like(offsets)
        # `key`, not the arguments: the constants arrive as buffers, which live on
        # the training device, and this sweep is a CPU one.
        values = _series(offsets, zeros, zeros, SCAN_SPEED, *key[:3], images)
        _PEAK[key] = float(values.max())
    return _PEAK[key]


def moving_source(
    coords: Tensor,
    diffusivity: Tensor | float = DIFFUSIVITY,
    soft_core: Tensor | float = SOFT_CORE,
    thickness: Tensor | float = THICKNESS,
    images: int = IMAGES,
) -> Tensor:
    """``[batch, 1]``: the moving-source field, normalised to a unit peak.

    ``coords`` is ``[batch, 4]`` of ``(x, y, z, t)`` in metres and seconds. The
    result is a dimensionless envelope in the same role, and on the same scale, as
    ``cgmlp``'s unit-peak Gaussian and ``cjmlp``'s softened one -- 1 at its
    maximum and falling to 0 away from the beam -- so ``G = j + p`` means exactly
    what it means there.

    Where this differs from ``cjmlp`` is that its maximum sits **on** the beam
    rather than 3.20 mm behind it, because the soft core no longer appears in the
    exponent. The solver's own peak is 0.12 mm behind the beam on the shipped
    grid, so the residual misalignment is under half a cell.
    """
    x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
    shifted = x - beam_centre_x(t)
    depth = z - LASER_Z

    field = _series(
        shifted,
        y - LASER_Y,
        depth,
        SCAN_SPEED,
        diffusivity,
        soft_core,
        thickness,
        images,
    )
    return field / _peak(diffusivity, soft_core, thickness, images)
