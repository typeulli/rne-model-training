"""The heat-kernel basis a lit straight move's field is read out on, and the weights it is read with.

A lit straight move heated alone from ambient, on a body without edges, makes the
field Duhamel's formula gives: every instant's beam spot, spread by the time since
it was laid. The spot is ``exp(-2 r^2 / sigma^2) = exp(-r^2 / (4 nu_0))``,
``nu_0 = sigma^2 / 8``, and spreading for a time ``u`` turns a Gaussian into a
Gaussian -- the heat semigroup is the Weierstrass transform, ``W_{alpha u}[G_nu] =
G_{nu + alpha u}`` -- so::

    dT(r, tau) = (eta / rho c_p) int_0^tau P(tau - u) G(r - r_b(tau - u); nu_0 + alpha u) du

``G`` a unit heat kernel in the plane, and in depth one of its own (the beam is a
flux on the top face). Cut the age ``u`` into ``J`` bins and the integral is a sum
of ``J`` Gaussians, one per bin, each with its own exponent coefficient
``lambda = 1 / (4 nu)`` -- the frequency a gaussian SegCell's latent component
``j`` stands for (:class:`models.segnet.model.SegCell`)::

    F(r) = sum_j chi_j G_j(r) w_j m_j(r) + b_0

``G_j`` is bin ``j``'s Gaussian (:func:`basis`), ``chi_j`` whether the segment is
old enough to have heat that age, ``w_j`` its weight and ``m_j`` the trunk's
correction.

The bins
--------
Their edges are log-uniform in the depth spread ``nu_z = nu_z0 + alpha u``, from
age 0 to the longest heating time the corpus holds. Heat just laid sits in a layer
about a node thick (``nu_z0 = dz^2 / 8``) and thickens fastest at first, so the
edges are densest at small ages, where a Gaussian changes most from one to the
next. Each bin's Gaussian is laid at the middle of the part of it the segment has
covered, so a bin the heating time falls inside is a partial one, and the last
bin runs to the heating time if that is longer than the corpus's longest.

The basis
---------
``G_j(x, y, zeta) = X_j(x) Y_j(y) Z_j(zeta)``, separable:

``X_j, Y_j``  unit Gaussians of variance ``2 nu_j`` about where the beam was ``u_j``
              ago, mirrored in the plate's sides (zero flux) ``SIDE_IMAGES`` times
              over, so a segment near an edge keeps the heat the edge sends back.
``Z_j``       ``2 sum_n (-1)^n g(zeta - 2 n d; nu_z,j)`` -- the top face insulated
              (the factor 2 is the source's own image) and the bottom held at
              ambient, as :mod:`models._seggate`'s Rosenthal envelope images it.

Units inside are mm and s: ``G_j`` in mm^-3, a weight in K mm^3. The free-space
weights are the power history, binned::

    w0_j = (eta / rho c_p) int_{bin j} P(tau - u) du = W_j q_j,   W_j = eta P_max dbin_j / rho c_p

``q_j`` (:func:`source_weights`) the mean of ``p = P / P_max`` over the bin as far as
the segment has covered it -- what the gaussian branch reads -- and ``W_j``
(:func:`weight_unit`) what one full bin at ``P_max`` deposits.

They are the Rosenthal solution's own weights on this basis, for the segment's own
heating time and power history and a Gaussian beam. A cell with ``free`` in its
``weier`` entry (``--weier-free``) reads its branch as the ratio to them, ``w_j =
W_j q_j (1 + MLP_w(q)_j)``, starting at 1. Over the corpus the fitted ratio ``w*_j /
w0_j`` of a full bin moves by a few percent from snapshot to snapshot, where
``w*_j / W_j`` moves by about half: most of what the branch would otherwise learn is
the power itself. The youngest bins' ratios are large and of both signs (+18, +4,
-2, -3, -1 for bins 0-4) but the same in every snapshot. ``free`` is not part of the
basis, so the targets are the same.

The targets
-----------
``scripts/make_weier_targets.py`` fits each training snapshot's own weights by
least squares on the basis (:func:`fit_weights`): the right-hand side
``<G_j, dT>`` is the Weierstrass transform of the stored field at bin ``j``'s
spread, read at its centre. Neighbouring Gaussians are nearly alike, so the
normal equations get a ridge. It also stores each bin's horizon energy
(:func:`horizon_energy`), what a unit error in that weight leaves in the field
over the time the heat semigroup carries it, which weighs the fit of the
branch to those weights (:func:`weight_loss`).

The constants are the corpus's own, read off its ``config.json`` by
:func:`weier_config` and kept in the checkpoint's architecture (SI, like the rest
of it). The leading underscore keeps this file out of ``models.available_models()``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from .sdon.model import ambient_bottom_eigenbasis, neumann_eigenbasis
from .sdon.segments import STRAIGHT

# Each run's fitted weights, written beside its data by scripts/make_weier_targets.py.
TARGET_FILE = "data_varP_weier.npz"
# Orders of mirror images across the plate's sides, in x and in y.
SIDE_IMAGES = 1
# Image terms kept either side of the real source in depth, as _seggate keeps.
DEPTH_IMAGES = 3


def weier_config(count: int, config: dict, diffusivity: float, longest: float,
                 max_power: float) -> dict:
    """The ``weier`` entry of a SegNet's architecture: ``count`` bins with a run's ``config.json`` constants (SI).

    ``diffusivity`` (m^2/s) is the transition's, ``longest`` (s) the longest heating
    time the corpus stores and ``max_power`` (W) what ``p`` is a fraction of.
    """
    if count < 1:
        raise ValueError(f"the basis needs at least one bin, got {count}")
    spacing = float(config["ele_size_mm"]) * 1e-3
    surface = spacing**2 / 8.0
    ratio = (surface + diffusivity * longest) / surface
    edges = [surface * (ratio ** (j / count) - 1.0) / diffusivity for j in range(count + 1)]
    edges[0] = 0.0
    edges[-1] = float(longest)
    material = config["material"]
    return {
        "edges": edges,
        "diffusivity": float(diffusivity),
        "beam_radius": float(config["beam"]["radius_mm"]) * 1e-3,
        "surface_spread": surface,
        "plate": [float(d) * 1e-3 for d in config["domain_mm"]],
        "absorptivity": float(material["eta"]),
        "heat_capacity": float(material["rho_g_mm3"]) * float(material["Cp_J_gK"]) * 1e9,
        "max_power": float(max_power),
        "side_images": SIDE_IMAGES,
        "depth_images": DEPTH_IMAGES,
    }


def bin_count(weier: dict) -> int:
    return len(weier["edges"]) - 1


# Each basis's bin edges on each device, made once: a copy from the host is not allowed
# while a CUDA graph is captured, and the trainers run a step before they capture one.
_EDGES: dict[tuple, Tensor] = {}


def _edges(weier: dict, device, dtype) -> Tensor:
    """``[J + 1]`` of the bin edges, s, on ``device``."""
    key = (tuple(weier["edges"]), str(device), dtype)
    if key not in _EDGES:
        _EDGES[key] = torch.as_tensor(weier["edges"], device=device, dtype=dtype)
    return _EDGES[key]


def heating_time(kind: Tensor, theta: Tensor, norm: dict) -> tuple[Tensor, Tensor]:
    """``(tau [S] s, lit [S])``: each lit straight move's heating time, 0 on every other row."""
    lit = (kind == STRAIGHT) & (theta[:, 6] > 0.5)
    travelled = theta[:, 4] * norm["length_mm"]
    speed = torch.where(lit, theta[:, 5] * norm["max_speed"], torch.ones_like(travelled))
    return torch.where(lit, travelled / speed, torch.zeros_like(travelled)), lit


def bins(tau: Tensor, weier: dict) -> tuple[Tensor, Tensor, Tensor]:
    """``(age, lower, upper)``, each ``[S, J]`` s: where in each bin its Gaussian sits, and the part covered.

    The covered part of bin ``j`` is ``[lower, upper]``, empty (``upper <= lower``)
    for a bin older than the segment; ``age`` is its middle, or the bin's start
    when it is empty, so every row stays finite.
    """
    edges = _edges(weier, tau.device, tau.dtype)
    lower = edges[:-1].expand(tau.numel(), -1)
    upper = torch.minimum(edges[1:], tau[:, None])
    upper = torch.cat([upper[:, :-1], tau[:, None]], 1)  # the last bin runs on to tau
    covered = upper > lower
    age = torch.where(covered, 0.5 * (lower + upper), lower)
    return age, lower, torch.where(covered, upper, lower)


def reached(kind: Tensor, theta: Tensor, norm: dict, weier: dict) -> Tensor:
    """``[S, J]`` bool: the bins a lit straight move has heat in; none on any other row."""
    tau, lit = heating_time(kind, theta, norm)
    _, lower, upper = bins(tau, weier)
    return (upper > lower) & lit[:, None]


def _cumulative(power: Tensor, tau: Tensor, s: Tensor) -> Tensor:
    """``[S, M]`` of ``int_0^s p``, ``p`` piecewise linear between its ``P`` evenly spaced instants of ``[0, tau]``."""
    intervals = power.size(1) - 1
    step = tau / intervals
    position = (s / step.clamp_min(1e-12)[:, None]).clamp(0.0, float(intervals))
    lower = position.floor().clamp(max=intervals - 1).long()
    frac = position - lower.to(position.dtype)
    trapezoid = torch.cat([power.new_zeros(power.size(0), 1),
                           torch.cumsum(0.5 * (power[:, :-1] + power[:, 1:]), 1)], 1)
    p0, p1 = power.gather(1, lower), power.gather(1, lower + 1)
    return step[:, None] * (trapezoid.gather(1, lower) + p0 * frac + 0.5 * (p1 - p0) * frac * frac)


def source_weights(power: Tensor, tau: Tensor, weier: dict) -> Tensor:
    """``q [S, J]``: the mean of ``p`` over each bin, as far as the segment has covered it.

    ``power [S, P]`` is ``p`` at the ``P`` evenly spaced instants of the segment's
    own interval ``[0, tau]``, as the branch reads it. Heat of age ``u`` was laid at
    ``tau - u``, so bin ``j`` holds ``int_{lower}^{upper} p(tau - u) du`` over its
    full width; 0 for a bin the segment has not reached.
    """
    _, lower, upper = bins(tau, weier)
    edges = _edges(weier, tau.device, tau.dtype)
    width = edges[1:] - edges[:-1]
    since = tau[:, None]
    held = _cumulative(power, tau, since - lower) - _cumulative(power, tau, since - upper)
    return held / width


def weight_unit(weier: dict, device=None, dtype=None) -> Tensor:
    """``W [J]`` K mm^3: what one full bin at ``P_max`` deposits in free space, ``eta P_max dbin / rho c_p``."""
    edges = torch.as_tensor(weier["edges"], device=device, dtype=dtype or torch.get_default_dtype())
    capacity = float(weier["heat_capacity"]) * 1e-9  # J / (mm^3 K)
    return float(weier["absorptivity"]) * float(weier["max_power"]) * (edges[1:] - edges[:-1]) / capacity


def _kernel(distance: Tensor, spread: Tensor) -> Tensor:
    """The unit 1-D heat kernel of variance ``2 spread`` at ``distance``."""
    return torch.exp(-distance**2 / (4.0 * spread)) / torch.sqrt(4.0 * math.pi * spread)


def factors(kind: Tensor, theta: Tensor, norm: dict, node_x: Tensor, node_y: Tensor,
            depth: Tensor, weier: dict) -> tuple[Tensor, Tensor, Tensor]:
    """``(X [S, J, X], Y [S, J, Y], Z [S, J, Z])``: the three factors of every row's ``G_j``, mm^-1 each.

    ``node_x [S or 1, X]`` and ``node_y [S or 1, Y]`` are plate coordinates and
    ``depth [Z]`` the depth below the top face, all mm. ``X`` is 0 for a bin the
    segment has not reached, and on every row but a lit straight move, so their
    ``G`` is 0 and finite.
    """
    tau, lit = heating_time(kind, theta, norm)
    age, _, _ = bins(tau, weier)
    alpha = float(weier["diffusivity"]) * 1e6  # mm^2/s
    beam = float(weier["beam_radius"]) * 1e3
    spread = beam**2 / 8.0 + alpha * age  # [S, J] mm^2
    spread_z = float(weier["surface_spread"]) * 1e6 + alpha * age
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    x0 = theta[:, 0] * hx + cx
    y0 = theta[:, 1] * hy + cy
    travelled = torch.where(lit, theta[:, 4] * norm["length_mm"], torch.zeros_like(x0))
    speed = torch.where(lit, theta[:, 5] * norm["max_speed"], torch.zeros_like(x0))
    # Where the beam was `age` ago, along the heading from the start.
    along = travelled[:, None] - speed[:, None] * age
    centre_x = x0[:, None] + theta[:, 2, None] * along
    centre_y = y0[:, None] + theta[:, 3, None] * along

    width, height, thickness = (float(d) * 1e3 for d in weier["plate"])
    orders = range(-int(weier["side_images"]), int(weier["side_images"]) + 1)

    def mirrored(nodes: Tensor, centre: Tensor, extent: float) -> Tensor:
        nodes = nodes[:, None, :]
        total = 0.0
        for k in orders:
            for image in (2.0 * k * extent + centre, 2.0 * k * extent - centre):
                total = total + _kernel(nodes - image[:, :, None], spread[:, :, None])
        return total

    has_heat = reached(kind, theta, norm, weier)
    along_x = mirrored(node_x, centre_x, width) * has_heat[:, :, None].to(x0.dtype)
    along_y = mirrored(node_y, centre_y, height)
    images = int(weier["depth_images"])
    below = 0.0
    for n in range(-images, images + 1):
        term = _kernel(depth[None, None, :] - 2.0 * n * thickness, spread_z[:, :, None])
        below = below + term if n % 2 == 0 else below - term
    return along_x, along_y, 2.0 * below


def expand(along_x: Tensor, along_y: Tensor, below: Tensor) -> Tensor:
    """``[S, X*Y*Z, J]``: :func:`factors`' three multiplied out over their nodes, ``z`` fastest, as the grid is laid."""
    plane = along_x.transpose(1, 2)[:, :, None, :] * along_y.transpose(1, 2)[:, None, :, :]
    field = plane[:, :, :, None, :] * below.transpose(1, 2)[:, None, None, :, :]
    return field.reshape(field.size(0), -1, field.size(-1))


def basis(kind: Tensor, theta: Tensor, norm: dict, node_x: Tensor, node_y: Tensor,
          depth: Tensor, weier: dict) -> Tensor:
    """``[S, X*Y*Z, J]`` of ``G_j`` (mm^-3) at the nodes ``node_x x node_y x depth``."""
    return expand(*factors(kind, theta, norm, node_x, node_y, depth, weier))


def plate_volume(weier: dict) -> float:
    """mm^3."""
    return float(np.prod([d * 1e3 for d in weier["plate"]]))


def weight_loss(branch: Tensor, wanted: Tensor, kappa: Tensor, weier: dict, scale: float) -> Tensor:
    """Mean over rows of ``sum_j kappa_j (w_j - w*_j)^2 / V`` in units of ``scale``, as the data term is.

    ``branch [B, J]`` is the cell's weights in its own units (K mm^3 / ``scale``),
    ``wanted [B, J]`` the fitted ones (K mm^3) and ``kappa [B, J]`` their horizon
    energies (mm^-3), so each row is the mean square, over the plate and the
    horizon, of the field a weight error leaves behind.
    """
    error = branch - wanted / scale
    return (kappa * error.pow(2)).sum(1).mean() / plate_volume(weier)


# -- the targets (scripts/make_weier_targets.py) --------------------------------------


def trapezoid_weights(shape, dtype=torch.float64, device=None) -> Tensor:
    """``[nx*ny*nz]`` of the trapezoidal rule's node weights on the grid, ``z`` fastest."""
    axes = []
    for count in shape:
        w = torch.ones(count, dtype=dtype, device=device)
        w[0] = w[-1] = 0.5
        axes.append(w)
    return (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).reshape(-1)


def fit_weights(field: Tensor, rise: Tensor, quadrature: Tensor, reached: Tensor,
                ridge: float) -> Tensor:
    """``w* [S, J]`` K mm^3: the ridge least-squares weights of ``rise`` on ``field``.

    ``field [S, N, J]`` is :func:`basis` on the whole grid, ``rise [S, N]`` the stored
    ``T - T_amb``, ``quadrature [N]`` the node volumes (mm^3) the inner products are
    taken with and ``reached [S, J]`` the bins the segment has heat in; the rest get
    0. The ridge is relative, ``ridge * diag(M)``.
    """
    weighted = field * quadrature[None, :, None]
    gram = weighted.transpose(1, 2) @ field  # [S, J, J]
    right = (weighted * rise[:, :, None]).sum(1)  # [S, J]: the Weierstrass transform at each centre
    diagonal = torch.diagonal(gram, dim1=1, dim2=2)
    gram = gram + torch.diag_embed(ridge * diagonal + (~reached).to(gram.dtype))
    weights = torch.linalg.solve(gram, right[:, :, None]).squeeze(-1)
    return weights * reached.to(weights.dtype)


class HorizonEnergy:
    """:func:`horizon_energy` with the plate's eigenbases built once (mm units)."""

    def __init__(self, shape, spacing_mm: float, diffusivity_mm2: float, horizon: float,
                 dtype=torch.float64, device=None) -> None:
        nx, ny, nz = shape
        bases = [neumann_eigenbasis(nx, spacing_mm), neumann_eigenbasis(ny, spacing_mm),
                 ambient_bottom_eigenbasis(nz, spacing_mm)]
        self.forward = [torch.as_tensor(f, dtype=dtype, device=device) for f, _, _ in bases]
        rate = (diffusivity_mm2
                * (bases[0][2][:, None, None] + bases[1][2][None, :, None] + bases[2][2][None, None, :]))
        decay = 2.0 * rate * horizon  # <= 0
        safe = np.where(decay < 0.0, decay, -1.0)
        mean = np.where(decay < 0.0, -np.expm1(safe) / -safe, 1.0)
        self.mean = torch.as_tensor(mean, dtype=dtype, device=device)  # [nx, ny, mz]
        self.volume = spacing_mm**3

    def __call__(self, along_x: Tensor, along_y: Tensor, below: Tensor) -> Tensor:
        """``kappa [S, J]`` mm^-3 from :func:`factors` on the whole grid, ``z`` running bottom to top."""
        fx, fy, fz = self.forward
        x = torch.einsum("ai,sji->sja", fx, along_x).pow(2)
        y = torch.einsum("bi,sji->sjb", fy, along_y).pow(2)
        z = torch.einsum("ci,sji->sjc", fz, below).pow(2)
        return self.volume * torch.einsum("sja,sjb,sjc,abc->sj", x, y, z, self.mean)


def horizon_energy(along_x: Tensor, along_y: Tensor, below: Tensor, shape, spacing_mm: float,
                   diffusivity_mm2: float, horizon: float) -> Tensor:
    """``kappa_j = (1 / H) int_0^H ||e^{alpha h Laplacian} G_j||^2 dh`` (mm^-3), on the plate's own Laplacian.

    The transition's eigenbases (:class:`models.sdon.model.HeatSemigroup`, sides and
    top at zero flux, bottom at ambient) are orthonormal under the trapezoidal node
    weights, so the norm is the sum of the squared mode coefficients, each decaying
    as ``exp(2 alpha lambda h)``; the mean over ``[0, H]`` is closed-form. ``G_j``
    separates, so do its coefficients.
    """
    return HorizonEnergy(shape, spacing_mm, diffusivity_mm2, horizon, along_x.dtype,
                         along_x.device)(along_x, along_y, below)
