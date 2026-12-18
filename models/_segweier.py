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

The discrete basis
------------------
A ``weier`` entry with ``"basis": "discrete"`` (:func:`discrete_config`,
``--weier-basis``) is the solver's own Green function instead of the continuous
one: its 7-point Laplacian with ghost-node faces, convection on the top and the
sides, the bottom held at ambient, and its Heun step. Instant ``m`` of a step's
source reaches step ``N`` as ``(dt/2) A^{a-1} (I + alpha dt L)`` (first stage,
``a >= 1``) and ``(dt/2) A^a`` (second, ``a <= N-1``), ``a = N - m`` its age in
steps and ``A = I + alpha dt L + (alpha dt L)^2 / 2``. ``L`` splits into one 1-D
Robin operator per axis, each diagonal in its own modes (:func:`robin_eigenbasis`),
so a factor is ``inverse . (mode multiplier * forward . source)``, the multiplier
``g(z)^{a-1} (1 + z)`` or ``g(z)^a``, ``g(z) = 1 + z + z^2/2``, ``z = alpha dt
lambda``. Heun's terms across axes are dropped: a few mK on the corpus.

The bins are whole steps of age (:func:`discrete_ages`), log-uniform in ``nu_z`` as
before but never narrower than a step. A bin is read at its stages' mean ages, its
multiplier the mean of the two stages' weighted by how many instants each has
(fractional powers as ``exp(a log g)``), its centre where the beam was at the mean
age of all of them. ``q`` sums ``p`` over the bin's Heun instants, each ``dt/2``, ``p``
linear between its samples, so ``W q`` is exactly the heat the bin holds.

The top face also radiates, ``eps sigma (T^4 - T_amb^4)``. That is a second source,
one fixed shape about the beam in the heading's frame (``"radiation"``, found by
``scripts/make_weier_basis.py``: the leading eigenvector of the pooled beam-frame
radiation of a quarter of the corpus, kept as two separable terms ``sum_l u_l(along)
v_l(across)``) times an amplitude per stage. Its kernels ``G^R_j`` are the same
1-D responses of that shape, so each bin has two kernels: ``F = sum_j (G^L_j w^L_j +
G^R_j w^R_j) m_j + b_0``. A heading off the axes is read as the nearest axis's.
The targets are physics, not fitted (``data_varP_weier_basis.npz``): ``w^L*`` the
power the bin holds, ``w^R*`` the radiation's projection on the shape, stage by
stage.

With ``rank`` R in the entry (``--weier-rank``) the radiation's ``J`` ratios
``w^R / (W q)`` are kept to an R-dimensional subspace, the top R directions of the
training snapshots' ``w^R* / w^L*`` (:func:`rank_basis`, the masked PCA
``figures/weier/basis/rank_sweep_basis.py`` swept), and the laser's weights are
``W q`` itself.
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
    if is_discrete(weier):
        return _discrete_reached(kind, theta, norm, weier)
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
    full width; 0 for a bin the segment has not reached. On a discrete basis the
    integral is the sum over the bin's Heun instants (:func:`_discrete_source`).
    """
    if is_discrete(weier):
        return _discrete_source(power, tau, weier)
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

    On a discrete basis the nodes must be grid nodes, and the factors are five,
    :func:`_discrete_factors`'.
    """
    if is_discrete(weier):
        return _discrete_factors(kind, theta, norm, node_x, node_y, depth, weier)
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
    """``[S, X*Y*Z, J]`` of ``G_j`` (mm^-3) at the nodes ``node_x x node_y x depth``;
    ``[S, X*Y*Z, 2J]``, the laser's kernels and then the radiation's, on a discrete basis."""
    if is_discrete(weier):
        return expand_discrete(*factors(kind, theta, norm, node_x, node_y, depth, weier))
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


# -- the discrete basis (--weier-basis) ------------------------------------------------

# Each run's physics weights on the discrete basis, written beside its data by
# scripts/make_weier_basis.py, and the radiation shape it finds, beside the runs.
BASIS_TARGET_FILE = "data_varP_weier_basis.npz"
SHAPE_FILE = "weier_basis_shape.npz"
# tau / dt, read back from theta, falls a hair either side of a whole step: within this
# the step counts as reached.
STEP_SLACK = 1e-3


def is_discrete(weier: dict) -> bool:
    return weier.get("basis") == "discrete"


def discrete_ages(count: int, oldest: int, surface: float, diffusivity: float,
                  step: float) -> list[int]:
    """``J + 1`` bin edges in whole steps of age, from 0 to ``oldest + 1``.

    Log-uniform in ``nu_z = surface + diffusivity * u`` (SI), as :func:`weier_config`'s,
    rounded to the nearest step, but a step wide at the least: the first ``k`` bins are
    a step each, ``k`` the smallest for which the other ``J - k``, log-uniform from age
    ``k`` on, are all a step apart or more.
    """
    end = int(oldest) + 1
    if not 1 <= count <= end:
        raise ValueError(f"{count} bins of a step or more do not fit in {end} steps of age")
    for single in range(count):
        low = surface + diffusivity * single * step
        high = surface + diffusivity * end * step
        rest = count - single
        edges = list(range(single + 1))
        for i in range(1, rest):
            spread = low * (high / low) ** (i / rest)
            edges.append(int(math.floor((spread - surface) / (diffusivity * step) + 0.5)))
        edges.append(end)
        if all(b - a >= 1 for a, b in zip(edges, edges[1:])):
            return edges
    raise AssertionError("unreachable: a step per bin always fits")


def load_shape(file) -> dict:
    """The ``radiation`` entry of a discrete ``weier``: ``scripts/make_weier_basis.py``'s shape (SI)."""
    table = np.load(file)
    return {
        "terms": int(table["along"].shape[0]),
        "fine": float(table["fine"]),
        "along_start": float(table["along_start"]),
        "across_start": float(table["across_start"]),
        "along": np.asarray(table["along"], dtype=float).tolist(),
        "across": np.asarray(table["across"], dtype=float).tolist(),
    }


def discrete_config(count: int, config: dict, diffusivity: float, longest: float,
                    max_power: float, shape: dict) -> dict:
    """The ``weier`` entry of a discrete basis: ``count`` bins, a run's ``config.json`` constants, ``shape`` (SI).

    ``diffusivity``, ``longest`` and ``max_power`` as :func:`weier_config`'s; ``shape``
    is :func:`load_shape`'s. The trainer adds each bin's mean radiation-to-laser
    ratio over its training snapshots as ``radiation["ratio"]``.
    """
    step = float(config["dt_s"])
    spacing = float(config["ele_size_mm"]) * 1e-3
    surface = spacing**2 / 8.0
    ages = discrete_ages(count, int(round(longest / step)), surface, diffusivity, step)
    material = config["material"]
    grid = config["grid"]
    return {
        "basis": "discrete",
        "edges": [a * step for a in ages],
        "ages": ages,
        "step": step,
        "diffusivity": float(diffusivity),
        "beam_radius": float(config["beam"]["radius_mm"]) * 1e-3,
        "surface_spread": surface,
        "plate": [float(d) * 1e-3 for d in config["domain_mm"]],
        "grid": [int(grid[a]) for a in ("nx", "ny", "nz")],
        "spacing": spacing,
        # h / k, 1/m: the ghost row's Robin term.
        "convection": float(material["h_W_mm2K"]) / float(material["k_W_mmK"]) * 1e3,
        "absorptivity": float(material["eta"]),
        "heat_capacity": float(material["rho_g_mm3"]) * float(material["Cp_J_gK"]) * 1e9,
        "max_power": float(max_power),
        "radiation": dict(shape),
    }


def robin_eigenbasis(count: int, spacing: float, robin: float,
                     ends: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(forward [M, count], inverse [count, M], eigenvalues [M])`` of the solver's 1-D ghost-node Laplacian.

    ``robin`` is ``2 h dx / k``, taken off the diagonal at a convective end. ``ends``
    is ``"both"`` (x, y: both ends convective) or ``"top"`` (z: node 0 held at ambient,
    the last node convective). The modes are orthonormal under the trapezoidal node
    weights, as :func:`models.sdon.model.neumann_eigenbasis`' are.
    """
    if ends == "both":
        size, offset = count, 0
    elif ends == "top":
        size, offset = count - 1, 1
    else:
        raise ValueError(f"ends is 'both' or 'top', not {ends!r}")
    lap = np.zeros((size, size))
    for i in range(size):
        lap[i, i] = -2.0
        if i > 0:
            lap[i, i - 1] = 1.0
        if i < size - 1:
            lap[i, i + 1] = 1.0
    if ends == "both":
        lap[0, 1] = 2.0
        lap[0, 0] -= robin
    lap[-1, -2] = 2.0
    lap[-1, -1] -= robin
    lap /= spacing**2
    weights = np.ones(size)
    if ends == "both":
        weights[0] = 0.5
    weights[-1] = 0.5
    root = np.sqrt(weights)
    symmetric = root[:, None] * lap / root[None, :]
    eigenvalues, vectors = np.linalg.eigh(0.5 * (symmetric + symmetric.T))
    forward = np.zeros((size, count))
    forward[:, offset:] = vectors.T * root[None, :]
    inverse = np.zeros((count, size))
    inverse[offset:, :] = vectors / root[:, None]
    return forward, inverse, eigenvalues


# Each discrete basis's tables on each device, made once, keyed by the entry itself (a
# cell keeps its own for life): a copy from the host is not allowed while a CUDA graph is
# captured, and the trainers run a step before they capture one.
_DISCRETE: dict[tuple, tuple[dict, dict]] = {}


def _discrete_tables(weier: dict, device, dtype) -> dict[str, Tensor]:
    """The axes' modes (mm), their Heun multipliers' pieces, the bins' ages and the shape's profiles."""
    key = (id(weier), str(device), dtype)
    hit = _DISCRETE.get(key)
    if hit is not None and hit[0] is weier:
        return hit[1]
    nx, ny, nz = weier["grid"]
    spacing = float(weier["spacing"]) * 1e3
    robin = 2.0 * float(weier["convection"]) * 1e-3 * spacing
    rate = float(weier["diffusivity"]) * 1e6 * float(weier["step"])  # alpha dt, mm^2
    tables = {}
    for axis, count, ends in (("x", nx, "both"), ("y", ny, "both"), ("z", nz, "top")):
        forward, inverse, eigenvalues = robin_eigenbasis(count, spacing, robin, ends)
        z = rate * eigenvalues
        tables[f"forward_{axis}"] = forward
        tables[f"inverse_{axis}"] = inverse
        tables[f"one_{axis}"] = 1.0 + z
        tables[f"log_{axis}"] = np.log(1.0 + z + 0.5 * z * z)
    # The flux on the top face enters the top node as 2 / dz of it.
    tables["top"] = tables["forward_z"][:, -1] * (2.0 / spacing)
    tables["nodes_x"] = np.arange(nx) * spacing
    tables["nodes_y"] = np.arange(ny) * spacing
    ages = np.asarray(weier["ages"], dtype=float)
    tables["ages"] = ages
    tables["width"] = ages[1:] - ages[:-1]
    shape = weier["radiation"]
    tables["along"] = np.asarray(shape["along"]) * 1e-3  # mm^-1
    tables["across"] = np.asarray(shape["across"]) * 1e-3
    tables = {name: torch.as_tensor(value, device=device, dtype=dtype) for name, value in tables.items()}
    _DISCRETE[key] = (weier, tables)
    return tables


def _stages(tau: Tensor, weier: dict, tables: dict) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """``((lo, hi), (lo, hi))``, each ``[S, J]``: the whole ages bin ``j`` holds Heun's first and second stage at.

    A heating time of ``A`` steps (``tau / dt`` within :data:`STEP_SLACK`) has its first
    stages at ages ``1 .. A`` and its second at ``0 .. A - 1``; the last bin runs on to
    ``A``. A stage is empty in a bin when ``hi < lo``.
    """
    oldest = torch.floor(tau / float(weier["step"]) + STEP_SLACK)[:, None]
    ages = tables["ages"]
    lo = ages[:-1].expand(tau.numel(), -1)
    hi = torch.minimum(ages[1:] - 1.0, oldest)
    hi = torch.cat([hi[:, :-1], oldest], 1)
    return (lo.clamp_min(1.0), hi), (lo, torch.minimum(hi, oldest - 1.0))


def _count(stage: tuple[Tensor, Tensor]) -> Tensor:
    lo, hi = stage
    return (hi - lo + 1.0).clamp_min(0.0)


def _mean(stage: tuple[Tensor, Tensor], empty: float) -> Tensor:
    lo, hi = stage
    return torch.where(hi >= lo, 0.5 * (lo + hi), torch.full_like(lo, empty))


def _discrete_reached(kind: Tensor, theta: Tensor, norm: dict, weier: dict) -> Tensor:
    tau, lit = heating_time(kind, theta, norm)
    first, second = _stages(tau, weier, _discrete_tables(weier, tau.device, tau.dtype))
    return (_count(first) + _count(second) > 0) & lit[:, None]


def _age_sum(power: Tensor, steps: Tensor, stage: tuple[Tensor, Tensor]) -> Tensor:
    """``[S, J]`` of ``sum_a p(tau - a dt)`` over the whole ages ``a`` of ``stage``.

    ``p`` is linear between its ``P`` evenly spaced samples of ``[0, tau]`` and
    ``steps [S]`` is ``tau / dt``; each piece's part of the range is summed in closed
    form, so the sum is exact however many ages it has.
    """
    lo, hi = (part[:, :, None] for part in stage)
    pieces = power.size(1) - 1
    piece = torch.arange(pieces, device=power.device, dtype=power.dtype)
    span = steps.clamp_min(1.0)[:, None, None]
    # Piece i (s in [i, i + 1] tau / pieces) holds the ages in [first, last]; the oldest
    # piece also the age A itself.
    first = torch.ceil(span * (pieces - 1 - piece) / pieces)
    last = torch.where(piece == 0, torch.full_like(first, math.inf),
                       torch.ceil(span * (pieces - piece) / pieces) - 1.0)
    start, stop = torch.maximum(lo, first), torch.minimum(hi, last)
    count = (stop - start + 1.0).clamp_min(0.0)
    p0, p1 = power[:, None, :-1], power[:, None, 1:]
    # p at age a in piece i: p_i + (p_{i+1} - p_i) (pieces (A - a) / A - i).
    constant = p0 + (p1 - p0) * (pieces - piece)
    slope = (p1 - p0) * pieces / span
    return (count * constant - slope * 0.5 * count * (start + stop)).sum(-1)


def _discrete_source(power: Tensor, tau: Tensor, weier: dict) -> Tensor:
    """``q [S, J]``: ``sum (dt/2) p`` over each bin's Heun instants, over its full width ``dbin_j``."""
    tables = _discrete_tables(weier, tau.device, tau.dtype)
    first, second = _stages(tau, weier, tables)
    steps = tau / float(weier["step"])
    held = _age_sum(power, steps, first) + _age_sum(power, steps, second)
    return held / (2.0 * tables["width"])


def _multiplier(tables: dict, axis: str, first: tuple, second: tuple) -> Tensor:
    """``[S, J, M]``: a bin's mode multiplier along ``axis``, its two stages' at their mean ages, by count."""
    log_g, one = tables[f"log_{axis}"], tables[f"one_{axis}"]
    n1, n2 = _count(first), _count(second)
    stage1 = torch.exp((_mean(first, 1.0) - 1.0)[..., None] * log_g) * one
    stage2 = torch.exp(_mean(second, 0.0)[..., None] * log_g)
    return (n1[..., None] * stage1 + n2[..., None] * stage2) / (n1 + n2).clamp_min(1.0)[..., None]


def _lookup(table: Tensor, start: float, fine: float, offset: Tensor) -> Tensor:
    """``[..., L, n]``: the profiles ``table [L, F]`` (from ``start``, ``fine`` apart) at ``offset [..., n]``, 0 outside."""
    position = (offset - start) / fine
    inside = (position >= 0.0) & (position <= table.size(1) - 1)
    lower = position.floor().clamp(0, table.size(1) - 2)
    frac = (position - lower).clamp(0.0, 1.0)
    index = lower.long()
    rows = table.T  # [F, L]
    value = (1.0 - frac)[..., None] * rows[index] + frac[..., None] * rows[index + 1]
    return (value * inside[..., None].to(value.dtype)).transpose(-1, -2)


def radiation_profiles(weier: dict, tables: dict, heading_x: Tensor, heading_y: Tensor,
                       centre_x: Tensor, centre_y: Tensor) -> tuple[Tensor, Tensor]:
    """``(x [S, K, L, nx], y [S, K, L, ny])`` mm^-1: the shape's terms about ``centre [S, K]`` (mm), whole axes.

    The shape is ``sum_l u_l(along) v_l(across)``, ``across`` to the heading's left. The
    heading ``[S]`` is read as the nearest axis, so each term splits into one profile
    along x and one along y.
    """
    shape = weier["radiation"]
    fine = float(shape["fine"]) * 1e3
    along_start = float(shape["along_start"]) * 1e3
    across_start = float(shape["across_start"]) * 1e3
    on_x = heading_x.abs() >= heading_y.abs()
    sign = torch.where(on_x, torch.sign(heading_x), torch.sign(heading_y))[:, None, None]
    dx = tables["nodes_x"] - centre_x[..., None]
    dy = tables["nodes_y"] - centre_y[..., None]
    # Along +-x: along = sign dx, across = sign dy. Along +-y: along = sign dy, across = -sign dx.
    pick = on_x[:, None, None, None]
    along_x = _lookup(tables["along"], along_start, fine, sign * dx)
    across_x = _lookup(tables["across"], across_start, fine, -sign * dx)
    across_y = _lookup(tables["across"], across_start, fine, sign * dy)
    along_y = _lookup(tables["along"], along_start, fine, sign * dy)
    return torch.where(pick, along_x, across_x), torch.where(pick, across_y, along_y)


def _discrete_factors(kind: Tensor, theta: Tensor, norm: dict, node_x: Tensor, node_y: Tensor,
                      depth: Tensor, weier: dict) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(laser x [S, J, X], laser y [S, J, Y], radiation x [S, J, L, X], radiation y [S, J, L, Y],
    z [S, J, Z])``, mm^-1 each: :func:`factors` on the solver's own Green function.

    Each is the axis's response to its source profile -- the beam's Gaussian, the
    shape's terms, the top face's flux -- after the bin's ages: computed on the whole
    axis and read at the grid nodes asked. 0 on a bin with no heat, and on every row
    but a lit straight move.
    """
    tables = _discrete_tables(weier, theta.device, theta.dtype)
    tau, lit = heating_time(kind, theta, norm)
    first, second = _stages(tau, weier, tables)
    n1, n2 = _count(first), _count(second)
    mean = (n1 * _mean(first, 1.0) + n2 * _mean(second, 0.0)) / (n1 + n2).clamp_min(1.0)
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    x0 = theta[:, 0] * hx + cx
    y0 = theta[:, 1] * hy + cy
    travelled = torch.where(lit, theta[:, 4] * norm["length_mm"], torch.zeros_like(x0))
    speed = torch.where(lit, theta[:, 5] * norm["max_speed"], torch.zeros_like(x0))
    # Where the beam was at the bin's mean age, along the heading from the start.
    along = travelled[:, None] - speed[:, None] * mean * float(weier["step"])
    centre_x = x0[:, None] + theta[:, 2, None] * along
    centre_y = y0[:, None] + theta[:, 3, None] * along

    beam = float(weier["beam_radius"]) * 1e3
    peak = math.sqrt(2.0 / (math.pi * beam**2))
    laser_x = peak * torch.exp(-2.0 * (tables["nodes_x"] - centre_x[..., None]) ** 2 / beam**2)
    laser_y = peak * torch.exp(-2.0 * (tables["nodes_y"] - centre_y[..., None]) ** 2 / beam**2)
    shape_x, shape_y = radiation_profiles(weier, tables, theta[:, 2], theta[:, 3], centre_x, centre_y)

    def respond(axis: str, source: Tensor, multiplier: Tensor) -> Tensor:
        modes = source @ tables[f"forward_{axis}"].T
        return (modes * multiplier) @ tables[f"inverse_{axis}"].T

    mx = _multiplier(tables, "x", first, second)
    my = _multiplier(tables, "y", first, second)
    mz = _multiplier(tables, "z", first, second)
    laser_x, laser_y = respond("x", laser_x, mx), respond("y", laser_y, my)
    shape_x, shape_y = respond("x", shape_x, mx[:, :, None]), respond("y", shape_y, my[:, :, None])
    below = (mz * tables["top"]) @ tables["inverse_z"].T  # [S, J, nz]

    spacing = float(weier["spacing"]) * 1e3
    nz = int(weier["grid"][2])
    rows, count = laser_x.shape[:2]
    ix = torch.round(node_x / spacing).long()[:, None, :]
    iy = torch.round(node_y / spacing).long()[:, None, :]
    terms = shape_x.size(2)
    laser_x = laser_x.gather(2, ix.expand(rows, count, -1))
    laser_y = laser_y.gather(2, iy.expand(rows, count, -1))
    shape_x = shape_x.gather(3, ix[:, :, None, :].expand(rows, count, terms, -1))
    shape_y = shape_y.gather(3, iy[:, :, None, :].expand(rows, count, terms, -1))
    below = below.index_select(2, (nz - 1) - torch.round(depth / spacing).long())
    return laser_x, laser_y, shape_x, shape_y, below


def expand_discrete(laser_x: Tensor, laser_y: Tensor, shape_x: Tensor, shape_y: Tensor,
                    below: Tensor) -> Tensor:
    """``[S, X*Y*Z, 2J]``: :func:`_discrete_factors`' multiplied out, the laser's ``J`` kernels then the radiation's."""
    laser = expand(laser_x, laser_y, below)
    radiation = sum(expand(shape_x[:, :, l], shape_y[:, :, l], below) for l in range(shape_x.size(2)))
    return torch.cat([laser, radiation], 2)


def rank_basis(values: Tensor, mask: Tensor, rank: int, iterations: int = 200) -> Tensor:
    """``[J, rank]`` float64, orthonormal: the top ``rank`` uncentred principal directions of ``values [S, J]``.

    The entries off ``mask`` are missing, filled by EM as ``rank_sweep_basis.py``'s
    ``masked_pca`` fills them: the rank-``rank`` reconstruction, then the top
    eigenvectors of the filled Gram, ``iterations`` times over. Each column's largest
    entry is made positive, so the basis does not depend on the eigensolver's signs.
    """
    x = torch.where(mask, values, torch.zeros_like(values)).double()
    filled = x
    for _ in range(iterations):
        top = torch.linalg.eigh(filled.T @ filled)[1].flip(-1)[:, :rank]
        filled = torch.where(mask, x, (filled @ top) @ top.T)
    top = torch.linalg.eigh(filled.T @ filled)[1].flip(-1)[:, :rank]
    return top * top.gather(0, top.abs().argmax(0, keepdim=True)).sign()


class DiscreteHorizonEnergy:
    """:class:`HorizonEnergy` on a discrete basis: the solver's own Robin modes, both families' kernels."""

    def __init__(self, weier: dict, horizon: float, dtype=torch.float64, device=None) -> None:
        nx, ny, nz = weier["grid"]
        spacing = float(weier["spacing"]) * 1e3
        robin = 2.0 * float(weier["convection"]) * 1e-3 * spacing
        bases = [robin_eigenbasis(nx, spacing, robin, "both"), robin_eigenbasis(ny, spacing, robin, "both"),
                 robin_eigenbasis(nz, spacing, robin, "top")]
        self.forward = [torch.as_tensor(f, dtype=dtype, device=device) for f, _, _ in bases]
        rate = (float(weier["diffusivity"]) * 1e6
                * (bases[0][2][:, None, None] + bases[1][2][None, :, None] + bases[2][2][None, None, :]))
        decay = 2.0 * rate * horizon  # < 0
        safe = np.where(decay < 0.0, decay, -1.0)
        mean = np.where(decay < 0.0, -np.expm1(safe) / -safe, 1.0)
        self.mean = torch.as_tensor(mean, dtype=dtype, device=device)  # [nx, ny, nz - 1]
        self.volume = spacing**3

    def __call__(self, laser_x: Tensor, laser_y: Tensor, shape_x: Tensor, shape_y: Tensor,
                 below: Tensor) -> Tensor:
        """``kappa [S, 2J]`` mm^-3 from :func:`_discrete_factors` on the whole grid: the laser's, then the radiation's."""
        fx, fy, fz = self.forward
        z = torch.einsum("ci,sji->sjc", fz, below).pow(2)

        def family(along_x: Tensor, along_y: Tensor) -> Tensor:
            x = torch.einsum("ai,sjli->sjla", fx, along_x)
            y = torch.einsum("bi,sjli->sjlb", fy, along_y)
            plane = torch.einsum("sjla,sjlb->sjab", x, y).pow(2)
            return self.volume * torch.einsum("sjab,sjc,abc->sj", plane, z, self.mean)

        return torch.cat([family(laser_x[:, :, None], laser_y[:, :, None]), family(shape_x, shape_y)], 1)
