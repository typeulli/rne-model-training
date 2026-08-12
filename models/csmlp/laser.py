"""The moving-source field CSMLP gates with, from a source that has a size.

``models/cjmlp/laser.py`` gates with Rosenthal's solution for a *point* source.
That is the Green's function of the problem, not the problem: the beam is a
Gaussian spot of radius ``r_b`` = 1.70 mm on the top face, and the field it makes
is the Green's function **convolved with that intensity distribution**. ``cjmlp``
approximates the convolution by softening the radius,
``r -> sqrt(r^2 + sigma^2)``, which is a different function and brings two
problems of its own.

This module does the convolution instead. Point sources are placed across the
spot -- ahead of the beam, behind it and to either side -- each carrying the
share of the laser's power that lands there, and their fields are summed:

    ``j_s(xi, y, z) = sum_q w_q * j_point(xi - a_q, y - b_q, z)``
    ``w_q ~ exp[-2 (a_q^2 + b_q^2) / r_b^2]``,  ``sum_q w_q = 1``

The whole spot travels with the beam, so in the beam frame the offsets
``(a_q, b_q)`` are fixed and the convolution is a static one. Sources sit on the
heated face; the beam deposits there and nowhere else.

Why this is worth doing
-----------------------
Two defects of the softened point source come from the same place, and the
convolution removes both because it is what the softening was standing in for.

**The peak sits in the wrong spot.** Softening ``r`` inside the exponent
introduces a suppression ``exp[-v sigma^2 / (4 alpha |xi|)]`` that is strongest at
the beam and relaxes behind it, so the maximum lands at ``v sigma^2 / (4 alpha)``
-- 3.20 mm behind the beam at ``cjmlp``'s ``sigma``, against a solver field that
peaks 0.12 mm behind. Here the exponent keeps the true radius of each point
source, so nothing is displaced; the lag that remains is the physical one the
sources themselves produce.

**The leading edge is a cliff if you simply stop softening.** :mod:`models.cjjmlp`
removes the soft core from the exponent alone, and on the centre line ahead of a
point source ``R + xi = 2 xi`` exactly, so the gate decays over the bare
diffusion length ``alpha/v`` = 0.239 mm -- one grid cell. It falls from 1.00 to
0.35 across that cell, the product of gate and network overshoots there by 270 K,
and ``cjjmlp`` scores 1.734 K against ``cjmlp``'s 1.046 K. A distributed source
has no such edge: every source has its own steep front, but they sit at different
``a_q`` spread over ``r_b``, so the sum climbs over the spot's width rather than
over ``alpha/v``.

So this gate is meant to be ``cjjmlp``'s peak alignment without ``cjjmlp``'s
cliff, by construction rather than by tuning. Whether that trains better is a
question for a run; ``models/cjmlp/laser.py`` records at length that the envelope
which resembles the field more closely is repeatedly the one that trains worse,
and nothing here repeals that.

Quadrature
----------
A **uniform** grid over the spot, out to ``EXTENT`` beam radii, weighted by the
laser's own intensity. Gauss-Hermite is the obvious rule for a Gaussian weight
and it is the wrong one here; :func:`source_nodes` records why, and what it costs
(a 5-node rule sat 0.57 away from a 13-node one on a unit-peak scale, because
neither had converged on anything).

The soft core is **derived, not chosen**: each node stands in for a patch of area
``h^2``, and ``sigma = h / (2 sqrt(pi))`` is the value at which a node reproduces
its patch's own contribution. It shrinks with the grid, so the sum converges on
the convolution rather than on the regulariser.

Convergence, and why the default is ``--quadrature 25``. The two properties that
matter are where the gate peaks and how steeply its leading edge falls, measured
one 0.25 mm grid cell ahead of the beam::

    n   sources   h [mm]   sigma    peak lag    one cell ahead   |diff| vs n=49
    5        25    1.697   0.479     0.000 mm            0.343        0.538
    9        81    0.849   0.239     0.000 mm            0.455        0.368
    17      289    0.424   0.120     0.425 mm            0.677        0.193
    25      625    0.283   0.080     0.565 mm            0.849        0.123
    33     1089    0.212   0.060     0.425 mm            0.827        0.086
    49     2401    0.141   0.040     0.425 mm            0.842        --

    for comparison: cjmlp  3.195 mm lag, 0.565 ahead
                    cjjmlp 0.000 mm lag, 0.348 ahead  (the cliff)
                    solver          0.12 mm lag

Both properties settle by ``n = 25`` even though the pointwise sum is still
drifting: the shape is converged long before the value is, and a gate is a shape.
Going finer costs quadratically for a correction the network absorbs into ``p``.

What is preserved
-----------------
The two boundary conditions survive, for the same reason they do in ``cjmlp``:
every term is even in the depth offset and the alternating signs are untouched,
so images either side of the top face cancel in ``d/dz`` and images either side
of the bottom face cancel in value. Summing over quadrature nodes is a positive
weighted sum of terms that each satisfy them, so the sum does too.

The exponent is still never positive -- ``R_q >= |xi - a_q|`` for every node --
so no term can overflow, and nodes far ahead of the beam underflow to zero.

What the solution still does not have, unchanged from ``cjmlp``: no convection or
radiation from the top face, an infinitely wide plate, and a steady state in the
beam frame. Those remain what ``p``, the bias and the network supply.

Constants are ``cjmlp``'s, recovered from the data by ``python calibrate.py``;
every quantity is SI.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

MM = 1.0e-3

# ---------------------------------------------------------------------------
# Fitted jointly across all seven powers by `python calibrate.py`.
# ---------------------------------------------------------------------------
BEAM_RADIUS = 1.6971 * MM  # r_b [m], the 1/e^2 spot -- here the source's extent
LASER_START_X = 4.8683 * MM
LASER_Y = 4.9929 * MM
SCAN_SPEED = 10.0000 * MM  # v [m s^-1]

# alpha = k / (rho c_p), fitted at correlation 0.979 against the interior
# Laplacian; see models/cpimlp/loss.py.
DIFFUSIVITY = 2.3935e-6  # alpha [m^2 s^-1]

# The soft core is not a constant here: `source_nodes` derives it from the grid
# spacing, because it stands for a node's own patch rather than for the beam.

# Sources per in-plane axis; the grid is square so this squares. See the module
# docstring for the convergence table that settles it.
QUADRATURE = 25

# Sources evaluated at once. Only a memory knob -- the sum is the same however
# it is blocked.
_SOURCE_BLOCK = 64

# Not fitted: the geometry of the exported domain.
LASER_Z = 6.0000 * MM
THICKNESS = 6.0000 * MM  # d [m]

# Terms kept either side of n = 0, as in cjmlp.
IMAGES = 3


def beam_centre_x(t: Tensor | float) -> Tensor | float:
    """``x_l(t) = LASER_START_X + SCAN_SPEED * t``, the beam centre at time ``t``."""
    return LASER_START_X + SCAN_SPEED * t


_NODES: dict[tuple[float, int, float], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

# The spot is sampled out to this many beam radii. The intensity there is
# exp(-8) = 3.4e-4 of the centre, so what is left outside is negligible against
# the quadrature error of any grid coarse enough to be worth running.
EXTENT = 2.0


def source_nodes(
    beam_radius: Tensor | float = BEAM_RADIUS, quadrature: int = QUADRATURE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """``(a, b, w, sigma)``: source offsets [m], their power shares, and the core.

    A **uniform** grid, not a Gauss-Hermite rule. Gauss-Hermite is the natural
    quadrature for a Gaussian weight and it is the wrong one here, because the
    integrand carries the ``1/R`` of a point source and Gauss-Hermite cannot
    integrate a singularity: with a node sitting on the query point the sum is
    dominated by that one node's regularised spike, the answer moves with the
    regulariser instead of converging, and the result is the point source again
    wearing a different soft core. Measured, a 5-point rule differed from a
    13-point one by 0.57 on a unit-peak scale.

    A uniform grid fixes it because each node can be given the soft core that
    represents *its own patch*. A patch of area ``h^2`` has the same area as a
    disc of radius ``a = h / sqrt(pi)``, and the self-contribution of a uniform
    disc, ``2 pi a``, equals the regularised point value ``h^2 / sigma`` at
    ``sigma = a / 2``. So

        ``sigma = h / (2 sqrt(pi))``

    is not a tuning knob: it is what makes one node stand in for its patch. It
    shrinks as the grid refines, so the sum converges on the true convolution
    rather than on whatever the regulariser was set to.
    """
    key = (float(beam_radius), int(quadrature), EXTENT)
    if key not in _NODES:
        reach = EXTENT * float(beam_radius)
        offsets = np.linspace(-reach, reach, int(quadrature))
        spacing = offsets[1] - offsets[0] if len(offsets) > 1 else 2.0 * reach
        a, b = np.meshgrid(offsets, offsets, indexing="ij")
        weights = np.exp(-2.0 * (a**2 + b**2) / float(beam_radius) ** 2).ravel()
        _NODES[key] = (a.ravel(), b.ravel(), weights / weights.sum(),
                       spacing / (2.0 * np.sqrt(np.pi)))
    return _NODES[key]


def _series(
    xi: Tensor,
    y: Tensor,
    depth: Tensor,
    speed: Tensor | float,
    diffusivity: Tensor | float,
    thickness: Tensor | float,
    images: int,
    beam_radius: Tensor | float,
    quadrature: int,
) -> Tensor:
    """``sum_q w_q sum_n (-1)^n exp[-v (R + xi_q) / (2 alpha)] / sqrt(R^2 + sigma^2)``.

    ``[batch, 1]`` in ``m^-1``. ``depth`` is measured from the heated face, so it
    runs from 0 down to ``-d``. The sum runs over ``quadrature^2`` source
    positions across the spot and ``2 * images + 1`` mirror images in depth; the
    intermediate is ``[batch, sources, images]``, which is why callers on the
    full grid should chunk.
    """
    a, b, w, sigma = source_nodes(beam_radius, quadrature)
    order = torch.arange(-images, images + 1, device=xi.device)
    sign = (1 - 2 * (order % 2)).to(xi.dtype).reshape(1, 1, -1)
    depth_offset = depth.reshape(-1, 1, 1) - 2.0 * thickness * order.to(xi.dtype).reshape(1, 1, -1)

    total = torch.zeros_like(xi.reshape(-1, 1))
    # Chunked over sources: the full intermediate is [batch, sources, images], and
    # at the default 625 sources a training batch of 8192 would ask for a gigabyte
    # of it. Accumulating in blocks costs nothing in arithmetic and bounds the
    # memory at `block` sources' worth.
    for start in range(0, len(w), _SOURCE_BLOCK):
        stop = start + _SOURCE_BLOCK
        offs_a = torch.as_tensor(a[start:stop], dtype=xi.dtype, device=xi.device).reshape(1, -1, 1)
        offs_b = torch.as_tensor(b[start:stop], dtype=xi.dtype, device=xi.device).reshape(1, -1, 1)
        share = torch.as_tensor(w[start:stop], dtype=xi.dtype, device=xi.device).reshape(1, -1, 1)

        shifted = xi.reshape(-1, 1, 1) - offs_a
        lateral = y.reshape(-1, 1, 1) - offs_b
        squared = shifted**2 + lateral**2 + depth_offset**2

        # True radius in the exponent -- nothing displaces a source's own peak.
        radius = torch.sqrt(squared)
        # Softened in the divisor only, by the node's own patch radius.
        divisor = torch.sqrt(squared + sigma**2)

        term = sign * torch.exp(-speed * (radius + shifted) / (2.0 * diffusivity)) / divisor
        total = total + (share * term).sum(dim=(1, 2)).reshape(-1, 1)
    return total


_PEAK: dict[tuple[float, float, int, float, int], float] = {}


def _peak(
    diffusivity: Tensor | float,
    thickness: Tensor | float,
    images: int,
    beam_radius: Tensor | float,
    quadrature: int,
) -> float:
    """The series' maximum, which normalises the gate to a unit peak.

    Swept rather than solved: the maximum of a sum of displaced point sources has
    no closed form, and where it lands depends on the spot size as well as on
    ``v / (2 alpha)``. The window and resolution are ``cjmlp``'s, so the two
    modules normalise by the same procedure and a difference between their gates
    is a difference of physics rather than of bookkeeping.

    Cached against every constant that changes the shape, and computed in float64
    on the CPU because the constants arrive as buffers that live on the training
    device.
    """
    key = (float(diffusivity), float(thickness), int(images),
           float(beam_radius), int(quadrature))
    if key not in _PEAK:
        offsets = torch.linspace(-0.020, 0.002, 4401, dtype=torch.float64).reshape(-1, 1)
        zeros = torch.zeros_like(offsets)
        values = _series(offsets, zeros, zeros, SCAN_SPEED, key[0], key[1],
                         images, key[3], quadrature)
        _PEAK[key] = float(values.max())
    return _PEAK[key]


def moving_source(
    coords: Tensor,
    diffusivity: Tensor | float = DIFFUSIVITY,
    thickness: Tensor | float = THICKNESS,
    images: int = IMAGES,
    beam_radius: Tensor | float = BEAM_RADIUS,
    quadrature: int = QUADRATURE,
) -> Tensor:
    """``[batch, 1]``: the distributed moving-source field, normalised to a unit peak.

    ``coords`` is ``[batch, 4]`` of ``(x, y, z, t)`` in metres and seconds. The
    result is a dimensionless envelope in the same role, and on the same scale, as
    ``cgmlp``'s Gaussian and ``cjmlp``'s point source -- 1 at its maximum, falling
    to 0 away from the beam -- so ``G = j_s + p`` means exactly what it means
    there.
    """
    x, y, z, t = coords[:, 0:1], coords[:, 1:2], coords[:, 2:3], coords[:, 3:4]
    field = _series(
        x - beam_centre_x(t),
        y - LASER_Y,
        z - LASER_Z,
        SCAN_SPEED,
        diffusivity,
        thickness,
        images,
        beam_radius,
        quadrature,
    )
    return field / _peak(diffusivity, thickness, images, beam_radius, quadrature)
