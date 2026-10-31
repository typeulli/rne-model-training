"""PkSegCell -- a SegCell that also reads where a node is from the beam, for the melt pool alone.

SegNet's SegCell reads a node by its distance ahead of the segment's *start*,
``a``. That is the right frame for what stays put while a segment heats -- the
young spot's rear edge, pinned to where the laser came on -- and the wrong one for
what moves with the beam, the pool and its front, which sit at ``a = travelled``
and slide along the ``E_a`` table as the segment heats. The SegCell has only a
uniform shift (``E_tau`` folded into ``beta``) to move them with. Trained with the
early snapshots it put a step in ``E_a`` 0.9 mm behind the start -- read, not
proven, as holding that edge still while the shift moves the rest -- and the step
shows as a false hot stripe (``scripts/segnet_video.py``'s figures).

This cell is asked only near the beam (:mod:`models._segwindow`), and reads both:

    x = W_x [E_a(a); E_c(c); E_z(iz); E_tau(tau); E_b(a - travelled)]

``E_b`` is a table over the distance ahead of the beam, ``[-outer, outer]`` at the
grid spacing (the window reaches no farther), read by linear interpolation like
``E_a``. ``c`` is the same in both frames: the beam is on the segment's line.
Everything else is :class:`~models.segnet.model.SegCell`'s.

Training fits it only inside the window, so it runs it only on the box of nodes about
each beam that holds the window (:meth:`PkSegNet.box_fields`); the agent runs the
whole grid, as SegNet's does.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn

from ..sdon.model import smooth_table
from ..sdon.segments import STRAIGHT
from ..segnet.model import SegCell, SegNet, _interpolate


class PkSegCell(SegCell):
    """A :class:`SegCell` with the ``E_b`` block. See the module docstring."""

    def __init__(
        self,
        grid_shape: Sequence[int],
        spacing: float,
        steps: int,
        power_samples: int,
        normalisation: dict,
        embed_dim: int,
        type_dim: int,
        latent_dim: int,
        z_dim: int,
        hidden_straight: Sequence[int],
        hidden_rotation: Sequence[int],
        hidden_branch: Sequence[int],
        activation: type[nn.Module],
        smooth_init: bool,
        band: tuple[float, float],
        gate: dict | None = None,
        weier: dict | None = None,
        temperature_scale: float = 1.0,
    ) -> None:
        super().__init__(grid_shape, spacing, steps, power_samples, normalisation, embed_dim,
                         type_dim, latent_dim, z_dim, hidden_straight, hidden_rotation,
                         hidden_branch, activation, smooth_init, gate=gate, weier=weier,
                         temperature_scale=temperature_scale)
        self.beam_offset = int(math.ceil(float(band[1]) * 1e3 / self.spacing_mm))
        self.embed_b = nn.Embedding(2 * self.beam_offset + 1, embed_dim)
        if smooth_init:
            with torch.no_grad():
                self.embed_b.weight.copy_(torch.tensor(smooth_table(*self.embed_b.weight.shape)))
        # W_x gains the E_b columns, after E_tau's, so `time_features` reads the same block.
        self.w_x = nn.Linear(5 * embed_dim, latent_dim, bias=False)

    def embedding_parameters(self) -> list[nn.Parameter]:
        return super().embedding_parameters() + [self.embed_b.weight]

    def local_factors(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        """SegCell's ``(plane, depth)`` with ``E_b`` added to the plane, across which alone it varies."""
        plane, depth = super().local_factors(kind, theta)

        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        straight = kind == STRAIGHT
        ux = torch.where(straight, theta[:, 2], theta[:, 4])[:, None, None]
        uy = torch.where(straight, theta[:, 3], theta[:, 5])[:, None, None]
        along = ((self.grid_x[None, :, None] - x0[:, None, None]) * ux
                 + (self.grid_y[None, None, :] - y0[:, None, None]) * uy)  # [S, nx, ny]
        # A turn has no beam of its own; it reads its node as the beam.
        travelled = torch.where(straight, theta[:, 4] * self.normalisation["length_mm"],
                                torch.zeros_like(theta[:, 4]))
        d = self.embed_z.embedding_dim
        t_beam = self.embed_b.weight @ self.w_x.weight[:, 4 * d : 5 * d].T
        beam = _interpolate(t_beam, (along - travelled[:, None, None]) / self.spacing_mm
                            + self.beam_offset)  # [S, nx, ny, K]
        return plane + beam, depth

    # -- the box about a beam, which is all training needs -----------------------

    @property
    def box_width(self) -> int:
        """Nodes along x and along y of the box about a beam that holds its whole window."""
        return 2 * self.beam_offset + 1

    def box_origin(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        """``(ix0, iy0)``, each ``[S]``: the first node of each segment's box, shifted onto the plate.

        The box is ``box_width`` nodes about the node nearest the beam (placed as
        :func:`models._segwindow.window_weight` places it), so every node nearer the
        beam than ``band[1]`` is inside it; a box that would leave the plate is moved
        back on, which only adds nodes on the far side.
        """
        nx, ny, _ = self.grid_shape
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        travelled = theta[:, 4] * self.normalisation["length_mm"]
        beam_x = theta[:, 0] * hx + cx + theta[:, 2] * travelled
        beam_y = theta[:, 1] * hy + cy + theta[:, 3] * travelled
        width = self.box_width
        ix0 = (torch.round(beam_x / self.spacing_mm).long() - self.beam_offset).clamp(0, nx - width)
        iy0 = (torch.round(beam_y / self.spacing_mm).long() - self.beam_offset).clamp(0, ny - width)
        return ix0, iy0

    def box_factors(self, kind: Tensor, theta: Tensor, ix0: Tensor,
                    iy0: Tensor) -> tuple[Tensor, Tensor]:
        """``(plane [S, w, w, K], depth [nz, K])``: :meth:`local_factors` on each segment's own box only.

        The same arithmetic in the same order -- SegCell's ``E_a, E_c`` blocks, then
        ``E_b`` -- on the box's node coordinates instead of the whole grid's.
        """
        width = self.box_width
        steps = torch.arange(width, device=theta.device)
        box_x = self.grid_x[ix0[:, None] + steps]  # [S, w]
        box_y = self.grid_y[iy0[:, None] + steps]
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        straight = kind == STRAIGHT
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

        travelled = torch.where(straight, theta[:, 4] * self.normalisation["length_mm"],
                                torch.zeros_like(theta[:, 4]))
        t_beam = self.embed_b.weight @ w[:, 4 * d : 5 * d].T
        beam = _interpolate(t_beam, (along - travelled[:, None, None]) / self.spacing_mm
                            + self.beam_offset)  # [S, w, w, K]
        return plane + beam, t_depth

    def box_gate(self, kind: Tensor, theta: Tensor, ix0: Tensor, iy0: Tensor) -> Tensor | None:
        """``[S, w*w*nz]``: :meth:`gate_factor` on each segment's own box; None on an ungated cell."""
        if self.gate is None:
            return None
        steps = torch.arange(self.box_width, device=theta.device)
        return self.gate_factor(kind, theta, self.grid_x[ix0[:, None] + steps],
                                self.grid_y[iy0[:, None] + steps])

    def box_gaussians(self, kind: Tensor, theta: Tensor, ix0: Tensor, iy0: Tensor) -> Tensor | None:
        """``[S, w*w*nz, J]``: :meth:`gaussian_factor` on each segment's own box; None on a cell without one."""
        if self.weier is None:
            return None
        steps = torch.arange(self.box_width, device=theta.device)
        return self.gaussian_factor(kind, theta, self.grid_x[ix0[:, None] + steps],
                                    self.grid_y[iy0[:, None] + steps])


class PkSegNet(SegNet):
    """:class:`SegNet` with a :class:`PkSegCell`; ``band`` (m) is the window it is asked inside."""

    def __init__(
        self,
        grid_shape: Sequence[int],
        steps: int,
        spacing: float,
        diffusivity: float,
        power_samples: int,
        normalisation: dict,
        snapshot_dt: float,
        band: tuple[float, float],
        embed_dim: int = 16,
        type_dim: int = 8,
        latent_dim: int = 64,
        z_dim: int = 64,
        hidden_layers: Sequence[int] = (64, 64, 64),
        activation: type[nn.Module] = nn.Tanh,
        smooth_init: bool = False,
        hidden_straight: Sequence[int] | None = None,
        hidden_rotation: Sequence[int] | None = None,
        hidden_branch: Sequence[int] | None = None,
        gate: dict | None = None,
        weier: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(grid_shape, steps, spacing, diffusivity, power_samples, normalisation,
                         snapshot_dt, embed_dim=embed_dim, type_dim=type_dim, latent_dim=latent_dim,
                         z_dim=z_dim, hidden_layers=hidden_layers, activation=activation,
                         smooth_init=smooth_init, hidden_straight=hidden_straight,
                         hidden_rotation=hidden_rotation, hidden_branch=hidden_branch, gate=gate,
                         weier=weier, **kwargs)
        self.band = (float(band[0]), float(band[1]))
        hidden = [int(h) for h in hidden_layers]
        self.segcell = PkSegCell(
            self.grid_shape, spacing, self.steps, self.power_samples, self.normalisation,
            embed_dim, type_dim, latent_dim, z_dim,
            hidden_straight if hidden_straight is not None else hidden,
            hidden_rotation if hidden_rotation is not None else hidden,
            hidden_branch if hidden_branch is not None else hidden,
            activation, smooth_init, self.band, gate=gate, weier=weier,
            temperature_scale=float(self.temperature_scale),
        )

    def box_fields(self, kind: Tensor, theta: Tensor, power: Tensor, time_index: Tensor,
                   ix0: Tensor, iy0: Tensor) -> Tensor:
        """``[S, w*w*nz]`` in K: each segment heated alone, on its own box only.

        What :meth:`forward` gives for one segment heated alone, cut to the box from
        :meth:`PkSegCell.box_origin` -- without the rest of the grid, which the patch
        is never fitted or scored on. Training's view; the agent uses the whole grid.
        """
        cell = self.segcell
        gamma, beta, branch = cell.codes(kind, theta, power, time_index)
        field = cell.field(kind, theta, gamma, beta, branch, cell.box_factors(kind, theta, ix0, iy0),
                           cell.box_gate(kind, theta, ix0, iy0), cell.box_gaussians(kind, theta, ix0, iy0))
        return self.temperature_offset + self.temperature_scale * field

    def crop_box(self, values: Tensor, ix0: Tensor, iy0: Tensor) -> Tensor:
        """``[S, w*w*nz]``: each row of the whole-grid ``values [S, nx*ny*nz]`` on its segment's box."""
        nx, ny, nz = self.grid_shape
        steps = torch.arange(self.segcell.box_width, device=values.device)
        rows = torch.arange(values.size(0), device=values.device)[:, None, None]
        grid = values.view(-1, nx, ny, nz)
        box = grid[rows, (ix0[:, None] + steps)[:, :, None], (iy0[:, None] + steps)[:, None, :]]
        return box.reshape(values.size(0), -1)
