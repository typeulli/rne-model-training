"""The analytic envelope a SegCell's field is gated by, read in the segment's own frame.

``cjmlp`` and ``cimlp`` multiply a dense stack by a fixed envelope on the beam and
put a learned floor ``p`` under it, ``T_hat = T_amb + dT (net * G + b)`` with
``G = g + p``. A SegCell's field takes the same form, segment by segment:

    SegCell(S) = <b, t> * (g + p) + b_0     a lit straight move
    SegCell(S) = <b, t> + b_0               a dark move or a turn

A lit move's beam is where its heating has brought it -- ``travelled`` along the
heading from the start, on the top face -- so ``g`` reads each node by

    xi   = a - travelled     distance ahead of the beam, mm
    c                        distance to its left, mm (the beam is on the line)
    zeta = z - z_top         depth below the heated face, mm (<= 0)

and is one of the two envelopes of the gated MLPs:

``rosenthal``  ``cjmlp``'s (:func:`models.cjmlp.laser.moving_source`): Rosenthal's
               travelling point source at the segment's own speed ``v``, imaged at
               ``zeta = 2 n d`` with signs ``(-1)^n`` so the top face is insulated and
               the bottom one ambient, ``sigma`` under every root,

                   ``sum_n (-1)^n exp[-v (r_n + xi) / (2 alpha)] / r_n``
                   ``r_n = sqrt(xi^2 + c^2 + (zeta - 2 n d)^2 + sigma^2)``

               divided by its maximum on the surface centre line, which sits about
               2 mm behind the beam at the corpus's constants.
``radial``     ``cimlp``'s (:func:`models.cimlp.laser.radial_gate`):
               ``sigma / sqrt(xi^2 + c^2 + zeta^2 + sigma^2)``, symmetric about the
               beam and 1 on it.

A dark move has no source and a turn takes no time, so their field is ambient and
there is nothing to gate: both keep the ungated form, as :mod:`models._segwindow`
gives them no window.

The constants are the corpus's own, read off its ``config.json`` by
:func:`gate_config` -- ``alpha`` the transition's diffusivity, ``sigma`` the beam
radius, ``d`` the plate thickness -- not the ones ``calibrate.py`` fitted to the
175 W line corpus for ``cjmlp``. They ride in the checkpoint's architecture (SI, like
the rest of it), so a model is rebuilt with the envelope it was trained under. The
formulas are copies, not imports, for the reason the gated MLPs' ``laser.py``
modules are: an experiment on one cannot move the other.

Nothing here depends on the power; the branch still carries it.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .sdon.segments import STRAIGHT

KINDS = ("rosenthal", "radial")

# Image terms kept either side of the real source, as many as cjmlp keeps.
IMAGES = 3

# The surface centre line the Rosenthal envelope's maximum is found on, mm ahead of
# the beam: cjmlp's 5 um sweep over [-20, 2] mm.
PEAK_SWEEP = (-20.0, 2.0, 4401)


def gate_config(kind: str, config: dict, diffusivity: float) -> dict:
    """The ``gate`` entry of a SegNet's architecture: ``kind`` with a run's ``config.json`` constants (SI).

    ``diffusivity`` (m^2/s) is the transition's, which the trainer has already read
    off the same ``config``.
    """
    if kind not in KINDS:
        raise ValueError(f"gate must be one of {KINDS}, got {kind!r}")
    gate = {"kind": kind, "soft_core": float(config["beam"]["radius_mm"]) * 1e-3}
    if kind == "rosenthal":
        gate["diffusivity"] = float(diffusivity)
        gate["thickness"] = float(config["domain_mm"][2]) * 1e-3
        gate["images"] = IMAGES
    return gate


def _series(ahead: Tensor, plane: Tensor, zeta: Tensor | float, rate: Tensor, thickness: float,
            images: int) -> Tensor:
    """``sum_n (-1)^n exp[-rate (r_n + xi)] / r_n``, ``r_n = sqrt(plane + (zeta - 2 n d)^2)``.

    ``ahead`` is ``xi`` and ``plane`` is ``xi^2 + c^2 + sigma^2``; everything
    broadcasts. The exponent is never positive (``r_n >= |xi|``), so no term can
    overflow, and far ahead of the beam they underflow to 0.
    """
    total = 0.0
    for n in range(-images, images + 1):
        radius = torch.sqrt(plane + (zeta - 2.0 * thickness * n) ** 2)
        term = torch.exp(-rate * (radius + ahead)) / radius
        total = total + term if n % 2 == 0 else total - term
    return total


def envelope(kind: Tensor, theta: Tensor, norm: dict, node_x: Tensor, node_y: Tensor,
             depth: Tensor, gate: dict) -> tuple[Tensor, Tensor]:
    """``(g [S, X, Y, Z], lit [S])``: ``gate``'s envelope at the nodes ``node_x x node_y x depth``.

    ``node_x [S or 1, X]`` and ``node_y [S or 1, Y]`` are plate coordinates and
    ``depth [Z]`` the depth below the top face, all mm; ``norm`` is the normalisation
    dict ``theta`` was scaled by. ``lit`` marks the rows that are gated, the lit
    straight moves; the other rows of ``g`` are finite and unused.
    """
    lit = (kind == STRAIGHT) & (theta[:, 6] > 0.5)
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    x0 = theta[:, 0] * hx + cx
    y0 = theta[:, 1] * hy + cy
    ux, uy = theta[:, 2, None, None], theta[:, 3, None, None]
    dx = node_x[:, :, None] - x0[:, None, None]  # [S, X, 1]
    dy = node_y[:, None, :] - y0[:, None, None]  # [S, 1, Y]
    # A row that is not gated is read as standing still at its start, which keeps it finite.
    travelled = torch.where(lit, theta[:, 4] * norm["length_mm"], 0.0)
    ahead = (dx * ux + dy * uy - travelled[:, None, None])[..., None]  # xi [S, X, Y, 1]
    left = (dy * ux - dx * uy)[..., None]
    sigma = float(gate["soft_core"]) * 1e3
    plane = ahead**2 + left**2 + sigma**2
    if gate["kind"] == "radial":
        return sigma / torch.sqrt(plane + depth**2), lit

    alpha = float(gate["diffusivity"]) * 1e6  # mm^2/s
    thickness = float(gate["thickness"]) * 1e3
    images = int(gate["images"])
    rate = torch.where(lit, theta[:, 5] * norm["max_speed"], 0.0) / (2.0 * alpha)  # v / 2 alpha, 1/mm
    field = _series(ahead, plane, depth, rate[:, None, None, None], thickness, images)
    # The maximum has no closed form; it is swept for on the device, row by row, since
    # it moves with the speed -- no host read, so a CUDA graph can hold it.
    line = torch.linspace(*PEAK_SWEEP[:2], PEAK_SWEEP[2], device=theta.device, dtype=theta.dtype)
    peak = _series(line, line**2 + sigma**2, 0.0, rate[:, None], thickness, images).amax(1)
    return field / peak[:, None, None, None], lit
