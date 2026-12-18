"""The final SegNet pair with an ``ARC`` motion type: one new ``E_L`` row and ``MLP_z^(arc)`` per half.

:func:`add_arc` turns a loaded :class:`~models.segnet.model.SegNet` (the ceded base) or
:class:`~models.pksegnet.model.PkSegNet` (the patch) into its arc-aware version in
place: its cell's class becomes :class:`ArcSegCell` or :class:`ArcPkSegCell` and gains
two trainable things, nothing else changing --

``arc_code``   ``E_L(arc)``, started as a copy of ``E_L(straight)``
``mlp_z_arc``  ``MLP_z^(arc)`` on ``[E_L(arc); theta[:8]]``, started as a copy of the
               straight move's ``MLP_z`` with a zero column for the curvature, so an arc
               starts with the condition a straight move of the same start, heading,
               length, speed and power has.

An arc move is read as a straight one everywhere but where the geometry differs, which
is computed, not learned:

* its heat kernels sit where the beam was on the arc (:func:`arc_factors`), not on the
  tangent; :func:`models._segweier.factors` otherwise, the same arithmetic;
* it is lit, and read out on the kernels, as a lit straight move is (heating time,
  ``q``, the readout's choice of branch);
* the trunk reads it in its start frame, as a straight move's (``a_par, a_perp`` from
  the start along and across the start heading);
* the patch's ``E_b`` reads the distance to the beam along the beam's *current*
  heading, ``(r - r_b) . u_b`` -- exactly ``a_par - d`` on a straight move, the value it
  reads now (:func:`beam_frame`) -- and its blend window and box sit about the beam on
  the arc (:func:`arc_window_weight`).

On every straight and rotation row each of these is the original expression, picked
by ``torch.where``, so a path without arcs gives the original pair's numbers.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from .._segresidual import BlendedSegNet
from .._segweier import _kernel, bins, expand, heating_time, reached
from ..pksegnet.model import PkSegCell
from ..sdon.segments import STRAIGHT
from ..segnet.model import SegCell, _interpolate
from .moves import ARC, ARC_DIMS, KAPPA_SCALE


def as_straight(kind: Tensor) -> Tensor:
    """``kind`` with every arc row read as a straight one."""
    return kind.masked_fill(kind == ARC, STRAIGHT)


def arc_offset(c: Tensor, s: Tensor, kappa: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """``(dx, dy)`` mm from the start after arc length ``d`` at curvature ``kappa`` (1/mm, nonzero)."""
    phi = kappa * d
    forward = torch.sin(phi) / kappa
    left = 2.0 * torch.sin(0.5 * phi) ** 2 / kappa
    return c * forward - s * left, s * forward + c * left


def curvature(theta: Tensor) -> tuple[Tensor, Tensor]:
    """``(kappa [S] 1/mm, curved [S] bool)``; ``kappa`` 1 on a row without curvature, so it divides safely."""
    kappa = theta[:, 7] / KAPPA_SCALE
    curved = kappa != 0
    return torch.where(curved, kappa, torch.ones_like(kappa)), curved


def beam_frame(kind: Tensor, theta: Tensor, norm: dict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``(x, y, ux, uy)``, each ``[S]``: an arc move's beam and its heading there; the start heading
    and the travelled point on its line for a straight move; the node and the out-heading for a turn."""
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    x0 = theta[:, 0] * hx + cx
    y0 = theta[:, 1] * hy + cy
    travelled = theta[:, 4] * norm["length_mm"]
    kappa, _ = curvature(theta)
    arc = kind == ARC
    dx, dy = arc_offset(theta[:, 2], theta[:, 3], kappa, travelled)
    phi = kappa * travelled
    ux_arc = theta[:, 2] * torch.cos(phi) - theta[:, 3] * torch.sin(phi)
    uy_arc = theta[:, 3] * torch.cos(phi) + theta[:, 2] * torch.sin(phi)
    straight = kind == STRAIGHT
    ux = torch.where(arc, ux_arc, torch.where(straight, theta[:, 2], theta[:, 4]))
    uy = torch.where(arc, uy_arc, torch.where(straight, theta[:, 3], theta[:, 5]))
    return (torch.where(arc, x0 + dx, x0 + theta[:, 2] * travelled),
            torch.where(arc, y0 + dy, y0 + theta[:, 3] * travelled), ux, uy)


def arc_window_weight(kind: Tensor, theta: Tensor, norm: dict, grid_x: Tensor, grid_y: Tensor,
                      depth: int, band: tuple[float, float]) -> Tensor:
    """:func:`models._segwindow.window_weight` with an arc move's beam on its arc, and its window lit."""
    inner, outer = float(band[0]) * 1e3, float(band[1]) * 1e3
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    travelled = theta[:, 4] * norm["length_mm"]
    beam_x = theta[:, 0] * hx + cx + theta[:, 2] * travelled
    beam_y = theta[:, 1] * hy + cy + theta[:, 3] * travelled
    arc = kind == ARC
    arc_x, arc_y, _, _ = beam_frame(kind, theta, norm)
    beam_x = torch.where(arc, arc_x, beam_x)
    beam_y = torch.where(arc, arc_y, beam_y)
    distance = ((grid_x[None, :, None] - beam_x[:, None, None]) ** 2
                + (grid_y[None, None, :] - beam_y[:, None, None]) ** 2).sqrt()  # [S, nx, ny]
    s = ((outer - distance) / (outer - inner)).clamp(0.0, 1.0)
    weight = s * s * (3.0 - 2.0 * s)
    lit = ((kind == STRAIGHT) | arc) & (theta[:, 6] > 0.5)
    weight = weight * lit[:, None, None].to(weight.dtype)
    return weight[..., None].expand(-1, -1, -1, int(depth)).reshape(kind.numel(), -1)


def arc_factors(kind: Tensor, theta: Tensor, norm: dict, node_x: Tensor, node_y: Tensor,
                depth: Tensor, weier: dict) -> tuple[Tensor, Tensor, Tensor]:
    """:func:`models._segweier.factors` (continuous basis) with each curved row's kernels on its arc.

    ``kind`` reads an arc move as straight (:func:`as_straight`); the curvature column
    ``theta[:, 7]`` says which rows are curved. A row without curvature is the original
    arithmetic, term for term.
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
    # Where the beam was `age` ago: along the heading from the start, or along the arc.
    along = travelled[:, None] - speed[:, None] * age
    centre_x = x0[:, None] + theta[:, 2, None] * along
    centre_y = y0[:, None] + theta[:, 3, None] * along
    kappa, curved = curvature(theta)
    dx, dy = arc_offset(theta[:, 2, None], theta[:, 3, None], kappa[:, None], along)
    centre_x = torch.where(curved[:, None], x0[:, None] + dx, centre_x)
    centre_y = torch.where(curved[:, None], y0[:, None] + dy, centre_y)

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


class ArcCellMixin:
    """What both halves' cells gain: the arc's condition, and its kernels on the arc."""

    def add_arc_parameters(self) -> None:
        """``arc_code`` and ``mlp_z_arc``, started from the straight move's own (see the module docstring)."""
        straight = self.mlp_z[STRAIGHT]
        first = straight[0]
        if first.in_features != self.embed_l.embedding_dim + ARC_DIMS - 1:
            raise ValueError(f"MLP_z(straight) reads {first.in_features} inputs, expected "
                             f"{self.embed_l.embedding_dim} + 7")
        self.arc_code = nn.Parameter(self.embed_l.weight[STRAIGHT].detach().clone())
        arc = copy.deepcopy(straight)
        widened = nn.Linear(first.in_features + 1, first.out_features).to(first.weight)
        with torch.no_grad():
            widened.weight.zero_()
            widened.weight[:, : first.in_features].copy_(first.weight)
            widened.bias.copy_(first.bias)
        arc[0] = widened
        self.mlp_z_arc = arc

    def arc_parameters(self) -> list[nn.Parameter]:
        return [self.arc_code, *self.mlp_z_arc.parameters()]

    def condition(self, kind: Tensor, theta: Tensor) -> Tensor:
        """``z``, the arc rows' from ``MLP_z^(arc)([E_L(arc); theta[:8]])``, the rest as before."""
        z = super().condition(kind, theta)
        code = self.arc_code.expand(kind.numel(), -1)
        out = self.mlp_z_arc(torch.cat([code, theta[:, :ARC_DIMS]], dim=1))
        return torch.where((kind == ARC)[:, None], out, z)

    def codes(self, kind: Tensor, theta: Tensor, power: Tensor,
              time_index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """:meth:`SegCell.codes`, the condition read with the arc type, the branch with the arc as straight."""
        gamma, beta = self.film.codes(self.condition(kind, theta))
        beta = beta + gamma * self.time_features(time_index)
        b = self.mlp_b(power)
        if self.weier is not None:
            b = self.weier_branch(as_straight(kind), theta, power, b)
        return gamma, beta, b

    def local_factors(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        return super().local_factors(as_straight(kind), theta)

    def gaussian_factor(self, kind: Tensor, theta: Tensor, node_x: Tensor | None = None,
                        node_y: Tensor | None = None) -> Tensor:
        if node_x is None:
            node_x, node_y = self.grid_x[None], self.grid_y[None]
        if self.weier_discrete:
            raise NotImplementedError("arc kernels are written for the continuous basis only")
        return expand(*arc_factors(as_straight(kind), theta, self.normalisation, node_x, node_y,
                                   self.weier_depth, self.weier))

    def gaussian_readout(self, kind: Tensor, theta: Tensor, trunk: Tensor, b: Tensor,
                         basis: Tensor | None = None) -> Tensor:
        return super().gaussian_readout(as_straight(kind), theta, trunk, b, basis)


class ArcSegCell(ArcCellMixin, SegCell):
    """The ceded base's cell with the arc type."""


class ArcPkSegCell(ArcCellMixin, PkSegCell):
    """The patch's cell with the arc type: ``E_b`` along the beam's current heading, the box on the arc."""

    def _beam_coordinate(self, kind: Tensor, theta: Tensor, dx: Tensor, dy: Tensor) -> Tensor:
        """``[S, X, Y]`` mm ahead of the beam, from ``dx, dy`` (nodes minus start, broadcast ``[S, X, Y]``).

        A straight move and a turn read ``a_par - travelled`` as :class:`PkSegCell` does; an
        arc move ``(r - r_b) . u_b``.
        """
        straight = kind == STRAIGHT
        ux = torch.where(straight, theta[:, 2], theta[:, 4])[:, None, None]
        uy = torch.where(straight, theta[:, 3], theta[:, 5])[:, None, None]
        along = dx * ux + dy * uy
        travelled = torch.where(straight, theta[:, 4] * self.normalisation["length_mm"],
                                torch.zeros_like(theta[:, 4]))
        line = along - travelled[:, None, None]
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        bx, by, bux, buy = beam_frame(kind, theta, self.normalisation)
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        arc = ((dx - (bx - x0)[:, None, None]) * bux[:, None, None]
               + (dy - (by - y0)[:, None, None]) * buy[:, None, None])
        return torch.where((kind == ARC)[:, None, None], arc, line)

    def local_factors(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        """:class:`PkSegCell`'s ``(plane, depth)``: SegCell's in the start frame, plus ``E_b``."""
        plane, depth = SegCell.local_factors(self, as_straight(kind), theta)
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        dx = self.grid_x[None, :, None] - x0[:, None, None]
        dy = self.grid_y[None, None, :] - y0[:, None, None]
        d = self.embed_z.embedding_dim
        t_beam = self.embed_b.weight @ self.w_x.weight[:, 4 * d : 5 * d].T
        beam = _interpolate(t_beam, self._beam_coordinate(kind, theta, dx, dy) / self.spacing_mm
                            + self.beam_offset)  # [S, nx, ny, K]
        return plane + beam, depth

    def box_origin(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        """:meth:`PkSegCell.box_origin` about the beam on the arc for an arc move."""
        nx, ny, _ = self.grid_shape
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        travelled = theta[:, 4] * self.normalisation["length_mm"]
        beam_x = theta[:, 0] * hx + cx + theta[:, 2] * travelled
        beam_y = theta[:, 1] * hy + cy + theta[:, 3] * travelled
        arc = kind == ARC
        arc_x, arc_y, _, _ = beam_frame(kind, theta, self.normalisation)
        beam_x = torch.where(arc, arc_x, beam_x)
        beam_y = torch.where(arc, arc_y, beam_y)
        width = self.box_width
        ix0 = (torch.round(beam_x / self.spacing_mm).long() - self.beam_offset).clamp(0, nx - width)
        iy0 = (torch.round(beam_y / self.spacing_mm).long() - self.beam_offset).clamp(0, ny - width)
        return ix0, iy0

    def box_factors(self, kind: Tensor, theta: Tensor, ix0: Tensor,
                    iy0: Tensor) -> tuple[Tensor, Tensor]:
        """:meth:`PkSegCell.box_factors` with the arc read in its start frame and ``E_b`` as above."""
        width = self.box_width
        steps = torch.arange(width, device=theta.device)
        box_x = self.grid_x[ix0[:, None] + steps]  # [S, w]
        box_y = self.grid_y[iy0[:, None] + steps]
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        straight = as_straight(kind) == STRAIGHT
        ux = torch.where(straight, theta[:, 2], theta[:, 4])[:, None, None]
        uy = torch.where(straight, theta[:, 3], theta[:, 5])[:, None, None]
        dx = box_x[:, :, None] - x0[:, None, None]  # [S, w, 1]
        dy = box_y[:, None, :] - y0[:, None, None]  # [S, 1, w]
        along = dx * ux + dy * uy  # [S, w, w]
        across = dy * ux - dx * uy

        d = self.embed_z.embedding_dim
        w = self.w_x.weight
        t_along = self.embed_a.weight @ w[:, 0:d].T
        t_across = self.embed_c.weight @ w[:, d : 2 * d].T
        t_depth = self.embed_z.weight @ w[:, 2 * d : 3 * d].T  # [nz, K]
        offset = self.reach_mm / self.spacing_mm
        plane = (_interpolate(t_along, along / self.spacing_mm + offset)
                 + _interpolate(t_across, across / self.spacing_mm + offset))  # [S, w, w, K]

        t_beam = self.embed_b.weight @ w[:, 4 * d : 5 * d].T
        dx, dy = dx.expand(-1, -1, width), dy.expand(-1, width, -1)
        beam = _interpolate(t_beam, self._beam_coordinate(kind, theta, dx, dy) / self.spacing_mm
                            + self.beam_offset)  # [S, w, w, K]
        return plane + beam, t_depth


def add_arc(model: nn.Module) -> nn.Module:
    """``model`` (a loaded SegNet or PkSegNet) made arc-aware in place; its own weights are left as they are."""
    cell = model.segcell
    if isinstance(cell, ArcCellMixin):
        return model
    if cell.weier is None or cell.weier_discrete or not cell.weier_free:
        raise ValueError("the arc cells are written for the continuous, free gaussian readout")
    cell.__class__ = ArcPkSegCell if isinstance(cell, PkSegCell) else ArcSegCell
    cell.add_arc_parameters()
    return model


def freeze_all_but_arc(model: nn.Module) -> list[nn.Parameter]:
    """Every parameter of ``model`` frozen but its cell's arc ones, which are returned."""
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = model.segcell.arc_parameters()
    for p in trainable:
        p.requires_grad_(True)
    return trainable


def arc_state(model: nn.Module) -> dict[str, Tensor]:
    """The arc parameters alone, as a fine-tuning checkpoint keeps them."""
    cell = model.segcell
    return {"arc_code": cell.arc_code.detach().cpu().clone(),
            **{f"mlp_z_arc.{k}": v.detach().cpu().clone() for k, v in cell.mlp_z_arc.state_dict().items()}}


def load_arc_state(model: nn.Module, state: dict[str, Tensor]) -> None:
    cell = model.segcell
    with torch.no_grad():
        cell.arc_code.copy_(state["arc_code"])
    cell.mlp_z_arc.load_state_dict({k[len("mlp_z_arc."):]: v for k, v in state.items()
                                    if k.startswith("mlp_z_arc.")})


class ArcBlendedSegNet(BlendedSegNet):
    """:class:`~models._segresidual.BlendedSegNet` with the window about an arc move's beam on its arc."""

    def blend(self, base: Tensor, kind: Tensor, theta: Tensor, power: Tensor, owner: Tensor,
              index: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        patch, cell = self.patch, self.patch.segcell
        nx, ny, nz = cell.grid_shape
        origin = cell.box_origin(kind, theta)
        boxed = patch.box_fields(kind, theta, power, index, *origin)
        weight = patch.crop_box(arc_window_weight(kind, theta, self.base.normalisation, cell.grid_x,
                                                  cell.grid_y, nz, patch.band), *origin)
        width = cell.box_width
        steps = torch.arange(width, device=theta.device)
        delta = torch.zeros(base.shape[0], nx, ny, nz, device=base.device, dtype=base.dtype)
        delta = delta.index_put(
            (owner[:, None, None], (origin[0][:, None] + steps)[:, :, None],
             (origin[1][:, None] + steps)[:, None, :]),
            (weight * (boxed - patch.crop_box(base[owner], *origin))).view(-1, width, width, nz),
            accumulate=True)
        return base + delta.view(base.shape[0], -1), boxed, origin


__all__ = ["ARC", "ArcBlendedSegNet", "ArcPkSegCell", "ArcSegCell", "add_arc", "arc_factors",
           "arc_state", "arc_window_weight", "as_straight", "beam_frame", "freeze_all_but_arc",
           "load_arc_state"]
