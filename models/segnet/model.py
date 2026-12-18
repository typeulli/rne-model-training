"""SegNet -- the model of ``미팅자료/SegNet.pdf``, in its three parts.

``FiLM``     ``tanh(gamma(z) * x + beta(z))``: the condition ``z`` modulates the
             feature ``x`` element-wise.
``SegCell``  one segment -> its field on the plate grid, ``<b, t> + b_0``. The trunk
             ``t = FiLM(x, z)`` reads a grid node, the branch ``b = MLP_b(p)`` the
             segment's power.
``SegNet``   one SegCell per segment, all sharing their parameters, each field
             carried forward by the heat semigroup ``e^{alpha t_n Laplacian}`` and summed:

    SegNet(X) = sum_{n < N} e^{alpha t_n Laplacian} SegCell(S_n) + SegCell(S_N)

The SegCell's trunk reads each node in the segment's own frame, not the plate's.
A segment heated alone makes, away from the plate's edges, the same field
wherever it is laid and whichever way it points: the field is a shape that moves
and turns with the segment. So the node is read as::

    a = (r - r0) . u           distance ahead of the segment's start, mm
    c = (r - r0) . u_perp      distance to its left, mm
    x = W_x [E_a(a); E_c(c); E_z(iz); E_tau(tau)]

``r0`` is the segment's start (a turn: its node) and ``u`` its heading (a turn:
the heading it turns to), both read off ``theta``. ``a`` and ``c`` fall between
grid nodes for a start that is not on one or a heading that is not axis-aligned,
so ``E_a`` and ``E_c`` are tables over ``[-reach, reach]`` at the grid spacing,
read by linear interpolation; ``reach`` is the plate's diagonal, the farthest any
node can be from any start. ``tau`` is the segment's own heating time. Where the
plate's edges are is still known to the SegCell through ``theta``'s start
position, which fixes every edge distance.

The condition is ``z = MLP_z^{(j)}([E_L(j); theta])``, one MLP per motion type ``j``
(straight, rotation). ``E_a, E_c, E_z, E_tau, E_L`` are left out of the parameter
count the comparison with ``pdon`` is made at. The transition and the segment
bookkeeping are :mod:`models.sdon`'s.

With a ``gate`` (:mod:`models._seggate`) a lit straight move's field is
``<b, t> * (g + p) + b_0``: ``g`` a fixed envelope on the segment's beam, as
``cjmlp`` and ``cimlp`` gate theirs, and ``p`` a learned floor. Without one, the
default, the SegCell is the ungated one above.

With ``weier`` (:mod:`models._segweier`) a lit straight move is read out on ``J``
heat kernels instead of by the inner product, one per age bin of its heat, the
latent width being ``J``::

    w = W * MLP_w(q)                 q: the power history, binned by age
    m = 1 + s * tanh(gamma * x + beta)
    F = sum_j G_j(r) w_j m_j(r) + b_0

The branch's component ``j`` is the weight of bin ``j``'s Gaussian, the trunk's a
correction to it at each node, and the two are multiplied component by component
(Hadamard) before the Gaussians are summed. ``s`` starts at 0, so ``m`` at 1. A
dark move or a turn keeps ``<b, t> + b_0`` with ``b = MLP_b(p)``. A cell takes a
gate or ``weier``, not both.

With ``free`` in the ``weier`` entry the branch gives each weight as its ratio to
the free-space one ``W q``, the heat the bin holds::

    w = W q (1 + MLP_w(q))

``MLP_w``'s last layer starts at 0, so ``w`` starts at ``W q`` and the field at the
free-space one, ``sum_j G_j W_j q_j``.

On a discrete basis (``"basis": "discrete"``, the solver's own Green function) each
bin has a laser kernel and a radiation kernel, both read with the same trunk::

    w^L = W q (1 + MLP_w(q))         w^R = W q (rho + MLP_rad(q))
    F = sum_j (G^L_j w^L_j + G^R_j w^R_j) m_j + b_0

``rho`` each bin's mean radiation-to-laser ratio over the training snapshots, both
MLPs' last layers started at 0, so the field starts at the physics one with the
corpus's mean radiation.

With ``rank`` R in a discrete entry the laser's weights are ``W q`` itself and the
radiation's ratios are kept to R directions ``P [J, R]`` of the training snapshots'
(:func:`models._segweier.rank_basis`), their amplitudes the SegNet's own branch and
trunk, multiplied component by component::

    a(r) = (N b) * (M t(r))          b = MLP_b(p),  t = tanh(gamma * x + beta)
    w^R(r) = W q P (a0 + a(r))       a0 = P^T rho
    F = sum_j G^L_j W_j q_j + sum_k H_k(r) (a0 + a(r))_k + b_0,   H_k = sum_j G^R_j W_j q_j P_jk

``N, M [R, K]``, ``N`` started at 0, so the field starts at the physics one with
``rho``'s projection on ``P``. ``P`` and ``a0`` are the trainer's (:meth:`SegCell.set_rank_basis`),
kept in the state dict.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .._seggate import envelope
from .._segweier import basis as gaussian_basis
from .._segweier import bin_count, factors, heating_time, is_discrete, source_weights, weight_unit
from ..sdon.model import AMBIENT_TEMPERATURE, HeatSemigroup, _mlp, smooth_table
from ..sdon.segments import MOTION_TYPES, ROTATION, STRAIGHT, THETA_DIMS


def _interpolate(table: Tensor, position: Tensor) -> Tensor:
    """``table [R, K]`` read at fractional row ``position [...]`` -> ``[..., K]``."""
    rows = table.size(0)
    position = position.clamp(0, rows - 1)
    lower = position.floor().long().clamp(max=rows - 1)
    upper = (lower + 1).clamp(max=rows - 1)
    frac = (position - lower.to(position.dtype))[..., None]
    return (1.0 - frac) * table[lower] + frac * table[upper]


class FiLM(nn.Module):
    """``tanh(gamma * x + beta)`` with ``gamma = W_gamma z + c_gamma``, ``beta = W_beta z + c_beta``."""

    def __init__(self, z_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.gamma = nn.Linear(z_dim, latent_dim)
        self.beta = nn.Linear(z_dim, latent_dim)
        # Starts as the identity modulation, gamma = 1, as is usual.
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)

    def codes(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """``(gamma, beta)``, each ``[S, K]``, for conditions ``z [S, z_dim]``."""
        return self.gamma(z), self.beta(z)

    @staticmethod
    def modulate(x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        """``[S, N, K]`` of ``tanh(gamma * x + beta)``; ``x [S, N, K]``, ``gamma, beta [S, K]``."""
        return torch.tanh(gamma[:, None, :] * x + beta[:, None, :])

    @staticmethod
    def modulate_split(plane: Tensor, depth: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        """:meth:`modulate` of ``x = plane + depth`` over the grid, ``[S, nx*ny*nz, K]``.

        ``plane [S, nx, ny, K]`` (or ``[1, nx, ny, K]``, shared by every row) and
        ``depth [nz, K]``. ``gamma * (plane + depth) + beta = (gamma * plane + beta) +
        gamma * depth``, so both products are taken on the factors, and only the sum
        and the ``tanh`` on the whole grid.
        """
        in_plane = torch.addcmul(beta[:, None, None, :], gamma[:, None, None, :], plane)
        in_depth = gamma[:, None, :] * depth[None]  # [S, nz, K]
        trunk = (in_plane[:, :, :, None, :] + in_depth[:, None, None, :, :]).tanh_()
        return trunk.reshape(in_plane.size(0), -1, in_plane.size(-1))

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        return self.modulate(x, *self.codes(z))


class SegCell(nn.Module):
    """One segment -> its dimensionless field ``[N]`` on the grid. See the module docstring."""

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
        gate: dict | None = None,
        weier: dict | None = None,
        temperature_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.grid_shape = tuple(int(n) for n in grid_shape)
        self.normalisation = dict(normalisation)
        self.latent_dim = int(latent_dim)
        self.spacing_mm = float(spacing) * 1e3
        nx, ny, nz = self.grid_shape
        self.reach_mm = math.hypot((nx - 1) * self.spacing_mm, (ny - 1) * self.spacing_mm)
        rows = int(math.ceil(2.0 * self.reach_mm / self.spacing_mm)) + 1

        # -- trunk: embeddings (excluded from the parameter comparison) --------
        self.embed_a = nn.Embedding(rows, embed_dim)
        self.embed_c = nn.Embedding(rows, embed_dim)
        self.embed_z = nn.Embedding(nz, embed_dim)
        self.embed_tau = nn.Embedding(int(steps), embed_dim)
        self.embed_l = nn.Embedding(len(MOTION_TYPES), type_dim)
        if smooth_init:
            with torch.no_grad():
                for table in (self.embed_a, self.embed_c, self.embed_z, self.embed_tau):
                    table.weight.copy_(torch.tensor(smooth_table(*table.weight.shape)))

        # -- trunk: W_x, MLP_z per motion type, FiLM ------------------------------
        self.w_x = nn.Linear(4 * embed_dim, latent_dim, bias=False)
        widths = {STRAIGHT: hidden_straight, ROTATION: hidden_rotation}
        self.mlp_z = nn.ModuleList(
            _mlp(type_dim + THETA_DIMS[kind], [int(h) for h in widths[kind]], z_dim, activation)
            for kind in (STRAIGHT, ROTATION)
        )
        self.film = FiLM(z_dim, latent_dim)

        # -- branch and output ----------------------------------------------------
        self.mlp_b = _mlp(int(power_samples), [int(h) for h in hidden_branch], latent_dim, activation)
        self.b_0 = nn.Parameter(torch.zeros(1))

        self.register_buffer("grid_x", torch.arange(nx, dtype=torch.float32) * self.spacing_mm)
        self.register_buffer("grid_y", torch.arange(ny, dtype=torch.float32) * self.spacing_mm)

        # -- the gate, if any (models/_seggate.py) --------------------------------
        self.gate = dict(gate) if gate else None
        if self.gate is not None:
            # The `p` of `g + p`, started where cjmlp and cimlp start theirs.
            self.gate_offset = nn.Parameter(torch.tensor(0.5))
            self.register_buffer("grid_depth", (torch.arange(nz, dtype=torch.float32) - (nz - 1))
                                 * self.spacing_mm, persistent=False)

        # -- the gaussian readout, if any (models/_segweier.py) -----------------
        self.weier = dict(weier) if weier else None
        if self.weier is not None:
            if self.gate is not None:
                raise ValueError("a SegCell takes a gate or a gaussian readout, not both")
            bins = bin_count(self.weier)
            if bins != self.latent_dim:
                raise ValueError(f"the gaussian readout has {bins} bins, so the latent width must be "
                                 f"{bins}, not {self.latent_dim}")
            self.weier_rank = int(self.weier.get("rank", 0))
            if self.weier_rank:
                # A rank readout: no MLP_w, MLP_rad or s. N (the branch's) starts at 0, so the
                # amplitudes start at a0; M (the trunk's) at random. P and a0 are the trainer's.
                if not is_discrete(self.weier):
                    raise ValueError("a rank readout needs a discrete basis")
                self.weier_free = False
                self.weier_discrete = True
                self.rank_branch = nn.Linear(self.latent_dim, self.weier_rank, bias=False)
                nn.init.zeros_(self.rank_branch.weight)
                self.rank_trunk = nn.Linear(self.latent_dim, self.weier_rank, bias=False)
                self.register_buffer("weier_modes", torch.zeros(bins, self.weier_rank))
                self.register_buffer("weier_offset", torch.zeros(self.weier_rank))
            else:
                self.mlp_w = _mlp(bins, [int(h) for h in hidden_branch], bins, activation)
                # With `free`, MLP_w is the ratio's correction, its last layer started at 0 so that
                # w starts at W q.
                self.weier_free = bool(self.weier.get("free", False))
                if self.weier_free:
                    nn.init.zeros_(self.mlp_w[-1].weight)
                    nn.init.zeros_(self.mlp_w[-1].bias)
                # A discrete basis gives both families' weights as ratios to W q, each correction
                # started at 0: the laser's at 1, the radiation's at its corpus mean.
                self.weier_discrete = is_discrete(self.weier)
                if self.weier_discrete:
                    if "ratio" not in self.weier["radiation"]:
                        raise ValueError("a discrete gaussian readout needs the radiation's ratio "
                                         "(weier['radiation']['ratio']), which the trainer sets")
                    nn.init.zeros_(self.mlp_w[-1].weight)
                    nn.init.zeros_(self.mlp_w[-1].bias)
                    self.mlp_rad = _mlp(bins, [int(h) for h in hidden_branch], bins, activation)
                    nn.init.zeros_(self.mlp_rad[-1].weight)
                    nn.init.zeros_(self.mlp_rad[-1].bias)
                    self.register_buffer("weier_ratio", torch.tensor(self.weier["radiation"]["ratio"],
                                                                     dtype=torch.float32), persistent=False)
                # The `s` of `m = 1 + s * tanh(...)`, started at 0 so that m starts at 1.
                self.weier_scale = nn.Parameter(torch.zeros(bins))
            # W_j in the field's units, and each layer's depth below the top face (mm).
            self.register_buffer("weier_unit", weight_unit(self.weier) / float(temperature_scale),
                                 persistent=False)
            self.register_buffer("weier_depth", ((nz - 1) - torch.arange(nz, dtype=torch.float32))
                                 * self.spacing_mm, persistent=False)

    def embedding_parameters(self) -> list[nn.Parameter]:
        return [m.weight for m in (self.embed_a, self.embed_c, self.embed_z,
                                   self.embed_tau, self.embed_l)]

    @torch.no_grad()
    def set_rank_basis(self, modes: Tensor, offset: Tensor) -> None:
        """A rank readout's ``P [J, R]`` and ``a0 [R]``, found by the trainer on its training snapshots."""
        self.weier_modes.copy_(modes)
        self.weier_offset.copy_(offset)

    # -- pieces -----------------------------------------------------------------

    def condition(self, kind: Tensor, theta: Tensor) -> Tensor:
        """``z [S, z_dim]`` of ``MLP_z^{(j)}([E_L(j); theta])`` for a table of segments.

        Each motion's MLP is run on every row and ``torch.where`` keeps its own rows:
        picking the rows out first would wait on the device to count them. Each
        MLP's gradient still comes from its own rows only.
        """
        z = theta.new_zeros(kind.numel(), self.film.gamma.in_features)
        for motion in (STRAIGHT, ROTATION):
            code = self.embed_l.weight[motion].expand(kind.numel(), -1)
            out = self.mlp_z[motion](torch.cat([code, theta[:, : THETA_DIMS[motion]]], dim=1))
            z = torch.where((kind == motion)[:, None], out, z)
        return z

    def time_features(self, time_index: Tensor) -> Tensor:
        """``[S, K]``: the ``E_tau`` block of ``x``, interpolated between snapshots."""
        d = self.embed_z.embedding_dim
        table = self.embed_tau.weight @ self.w_x.weight[:, 3 * d : 4 * d].T
        return _interpolate(table, time_index)

    def local_factors(self, kind: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
        """``(plane [S, nx, ny, K], depth [nz, K])``: the ``E_a, E_c`` and the ``E_z`` blocks of ``x``.

        ``x`` at node ``(i, j, k)`` of segment ``s`` is ``plane[s, i, j] + depth[k]``. It is
        kept as the two, not broadcast over the grid, so that FiLM takes its products on
        them (:meth:`FiLM.modulate_split`).
        """
        (cx, cy), (hx, hy) = self.normalisation["centre_mm"], self.normalisation["half_mm"]
        x0 = theta[:, 0] * hx + cx
        y0 = theta[:, 1] * hy + cy
        straight = kind == STRAIGHT
        ux = torch.where(straight, theta[:, 2], theta[:, 4])[:, None, None]
        uy = torch.where(straight, theta[:, 3], theta[:, 5])[:, None, None]
        dx = self.grid_x[None, :, None] - x0[:, None, None]  # [S, nx, 1]
        dy = self.grid_y[None, None, :] - y0[:, None, None]  # [S, 1, ny]
        along = dx * ux + dy * uy  # [S, nx, ny]
        across = dy * ux - dx * uy

        d = self.embed_z.embedding_dim
        w = self.w_x.weight
        t_along = self.embed_a.weight @ w[:, 0:d].T
        t_across = self.embed_c.weight @ w[:, d : 2 * d].T
        t_depth = self.embed_z.weight @ w[:, 2 * d : 3 * d].T  # [nz, K]
        offset = self.reach_mm / self.spacing_mm
        plane = (_interpolate(t_along, along / self.spacing_mm + offset)
                 + _interpolate(t_across, across / self.spacing_mm + offset))  # [S, nx, ny, K]
        return plane, t_depth

    def codes(self, kind: Tensor, theta: Tensor, power: Tensor,
              time_index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(gamma, beta, b)``, each ``[S, K]``; the time block of ``x`` is folded into ``beta``.

        ``x`` splits into a node part and a time part, the same for every node, so
        ``gamma * (x_node + x_time) + beta = gamma * x_node + (beta + gamma * x_time)``.
        """
        gamma, beta = self.film.codes(self.condition(kind, theta))
        beta = beta + gamma * self.time_features(time_index)
        b = self.mlp_b(power)
        if self.weier is not None:
            b = self.weier_branch(kind, theta, power, b)
        return gamma, beta, b

    def weier_branch(self, kind: Tensor, theta: Tensor, power: Tensor, b: Tensor) -> Tensor:
        """``b [S, K]`` with each lit straight move's row replaced by its gaussian weights ``W * MLP_w(q)``,
        or ``W q (1 + MLP_w(q))`` with ``free``.

        In the field's units (K mm^3 over the temperature scale), so that ``sum_j G_j w_j``
        is the field the SegCell returns.

        On a discrete basis ``b`` is ``[S, 2K]``: a lit row's laser weights ``W q (1 +
        MLP_w(q))`` then its radiation weights ``W q (rho + MLP_rad(q))``, ``rho`` each bin's
        corpus ratio; every other row's ``b`` and then 0.

        On a rank readout ``b`` is ``[S, 2K]`` too: every row's own ``b``, then a lit row's
        ``W q`` and every other row's 0.
        """
        tau, lit = heating_time(kind, theta, self.normalisation)
        q = source_weights(power, tau, self.weier)
        if self.weier_rank:
            return torch.cat([b, torch.where(lit[:, None], self.weier_unit * q, torch.zeros_like(q))], 1)
        if self.weier_discrete:
            free = self.weier_unit * q
            weights = torch.cat([free * (1.0 + self.mlp_w(q)),
                                 free * (self.weier_ratio + self.mlp_rad(q))], 1)
            return torch.where(lit[:, None], weights, torch.cat([b, torch.zeros_like(b)], 1))
        if self.weier_free:
            weights = self.weier_unit * q * (1.0 + self.mlp_w(q))
        else:
            weights = self.weier_unit * self.mlp_w(q)
        return torch.where(lit[:, None], weights, b)

    def gaussian_factor(self, kind: Tensor, theta: Tensor, node_x: Tensor | None = None,
                        node_y: Tensor | None = None) -> Tensor:
        """``[S, X*Y*nz, J]``: the heat kernels a lit straight move is read out on, 0 on the other rows.

        ``node_x [S, X]`` and ``node_y [S, Y]`` (mm) are the nodes asked, the whole grid
        when not given. On a discrete basis, the kernels' five factors
        (:func:`models._segweier.factors`) instead: the readout weighs them before it
        multiplies them out.
        """
        if node_x is None:
            node_x, node_y = self.grid_x[None], self.grid_y[None]
        if self.weier_discrete:
            return factors(kind, theta, self.normalisation, node_x, node_y, self.weier_depth,
                           self.weier)
        return gaussian_basis(kind, theta, self.normalisation, node_x, node_y, self.weier_depth,
                              self.weier)

    def gaussian_readout(self, kind: Tensor, theta: Tensor, trunk: Tensor, b: Tensor,
                         basis: Tensor | None = None) -> Tensor:
        """``[S, N]``: ``sum_j G_j b_j (1 + s_j t_j)`` on a lit straight move, ``<b, t>`` on the rest.

        ``trunk [S, N, J]`` is ``tanh(gamma * x + beta)`` and ``basis`` :meth:`gaussian_factor`'s
        kernels, computed here when not given. A discrete basis reads a lit move with
        :meth:`_discrete_readout`, or :meth:`_rank_readout` on a rank readout.
        """
        if basis is None:
            basis = self.gaussian_factor(kind, theta)
        lit = (kind == STRAIGHT) & (theta[:, 6] > 0.5)
        if self.weier_discrete:
            readout = self._rank_readout if self.weier_rank else self._discrete_readout
            return torch.where(lit[:, None], readout(trunk, b, basis),
                               torch.bmm(trunk, b[:, : self.latent_dim, None]).squeeze(-1))
        inner = torch.bmm(trunk, b[:, :, None])
        gaussian = (torch.bmm(basis, b[:, :, None])
                    + torch.bmm(basis * trunk, (self.weier_scale * b)[:, :, None]))
        return torch.where(lit[:, None], gaussian.squeeze(-1), inner.squeeze(-1))

    def _discrete_readout(self, trunk: Tensor, b: Tensor, basis: tuple) -> Tensor:
        """``[S, N]``: ``sum_j (G^L_j w^L_j + G^R_j w^R_j) (1 + s_j t_j)``, both families sharing ``t``.

        Each bin's two kernels are weighed on their plane factors and summed before
        they are multiplied out over the depth, so only one ``[S, N, J]`` is made.
        """
        laser_x, laser_y, shape_x, shape_y, below = basis
        count = self.latent_dim
        plane = (torch.einsum("sjx,sjy->sxyj", laser_x * b[:, :count, None], laser_y)
                 + torch.einsum("sjlx,sjly->sxyj", shape_x * b[:, count:, None, None], shape_y))
        weighted = (plane[:, :, :, None, :] * below.transpose(1, 2)[:, None, None, :, :])
        weighted = weighted.reshape(weighted.size(0), -1, count)
        return weighted.sum(-1) + torch.bmm(weighted * trunk, self.weier_scale.expand(
            weighted.size(0), -1)[:, :, None]).squeeze(-1)

    def _rank_readout(self, trunk: Tensor, b: Tensor, basis: tuple) -> Tensor:
        """``[S, N]``: ``sum_j G^L_j W_j q_j + sum_k H_k (a0 + (N b) (M t))_k``, ``H_k = sum_j G^R_j W_j q_j P_jk``.

        Both families are weighed by ``W q`` on their plane factors; the radiation's
        bins are folded into the ``R`` directions on the depth factor, so the largest
        piece made is ``[S, N, R]``.
        """
        laser_x, laser_y, shape_x, shape_y, below = basis
        count = self.latent_dim
        free = b[:, count:]
        rows, depth = below.size(0), below.size(2)
        laser = torch.einsum("sjx,sjy->sxyj", laser_x * free[:, :, None], laser_y)
        radiation = torch.einsum("sjlx,sjly->sxyj", shape_x * free[:, :, None, None], shape_y)
        plane = laser.size(1) * laser.size(2)
        field = torch.bmm(laser.reshape(rows, plane, count), below).reshape(rows, -1)
        folded = (below[:, :, :, None] * self.weier_modes[None, :, None, :]).reshape(rows, count, -1)
        modes = torch.bmm(radiation.reshape(rows, plane, count), folded).reshape(
            rows, plane * depth, self.weier_rank)
        amplitude = self.weier_offset + self.rank_branch(b[:, :count])[:, None, :] * self.rank_trunk(trunk)
        return field + (modes * amplitude).sum(-1)

    def gate_factor(self, kind: Tensor, theta: Tensor, node_x: Tensor | None = None,
                    node_y: Tensor | None = None) -> Tensor | None:
        """``[S, X*Y*nz]``: what ``<b, FiLM>`` is multiplied by -- ``g + p`` on a lit straight
        move, 1 on the rest -- or None on an ungated cell.

        ``node_x [S, X]`` and ``node_y [S, Y]`` (mm) are the nodes asked, the whole grid
        when not given.
        """
        if self.gate is None:
            return None
        if node_x is None:
            node_x, node_y = self.grid_x[None], self.grid_y[None]
        g, lit = envelope(kind, theta, self.normalisation, node_x, node_y, self.grid_depth, self.gate)
        g = g.reshape(kind.numel(), -1)
        return torch.where(lit[:, None], g + self.gate_offset, torch.ones_like(g))

    def field(self, kind: Tensor, theta: Tensor, gamma: Tensor, beta: Tensor, b: Tensor,
              features: tuple[Tensor, Tensor] | None = None, gate: Tensor | None = None,
              basis: Tensor | None = None) -> Tensor:
        """``[S, nx*ny*nz]`` of ``<b, FiLM> + b_0`` from :meth:`codes`, ``<b, FiLM>`` times
        :meth:`gate_factor` on a gated cell, :meth:`gaussian_readout` on a gaussian one.

        ``features`` is :meth:`local_factors`'s pair, ``gate`` :meth:`gate_factor`'s
        factor and ``basis`` :meth:`gaussian_factor`'s kernels, each computed here when
        not given.
        """
        plane, depth = self.local_factors(kind, theta) if features is None else features
        trunk = self.film.modulate_split(plane, depth, gamma, beta)
        if self.weier is not None:
            return self.gaussian_readout(kind, theta, trunk, b, basis) + self.b_0
        out = torch.bmm(trunk, b[:, :, None]).squeeze(-1)
        if gate is None:
            gate = self.gate_factor(kind, theta)
        if gate is not None:
            out = out * gate
        return out + self.b_0

    def forward(self, kind: Tensor, theta: Tensor, power: Tensor, time_index: Tensor,
                features: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """``[S, nx*ny*nz]``: each segment's field, heated alone from ambient."""
        return self.field(kind, theta, *self.codes(kind, theta, power, time_index), features)


class SegNet(nn.Module):
    """One shared SegCell per segment + heat-semigroup transitions. See the module docstring."""

    temperature_offset: Tensor
    temperature_scale: Tensor

    def __init__(
        self,
        grid_shape: Sequence[int],
        steps: int,
        spacing: float,
        diffusivity: float,
        power_samples: int,
        normalisation: dict,
        snapshot_dt: float,
        embed_dim: int = 16,
        type_dim: int = 8,
        latent_dim: int = 64,
        z_dim: int = 64,
        hidden_layers: Sequence[int] = (64, 64, 64),
        activation: type[nn.Module] = nn.Tanh,
        temperature_offset: float = AMBIENT_TEMPERATURE,
        temperature_scale: float = 1.0,
        segment_chunk: int = 32,
        smooth_init: bool = False,
        time_mode: str = "segment",
        bottom: str = "zero_flux",
        hidden_straight: Sequence[int] | None = None,
        hidden_rotation: Sequence[int] | None = None,
        hidden_branch: Sequence[int] | None = None,
        gate: dict | None = None,
        weier: dict | None = None,
    ) -> None:
        super().__init__()
        if time_mode != "segment":
            raise ValueError("SegNet reads each segment on its own, so time_mode must be 'segment'")
        self.grid_shape = tuple(int(n) for n in grid_shape)
        self.steps = int(steps)
        self.power_samples = int(power_samples)
        self.normalisation = dict(normalisation)
        self.snapshot_dt = float(snapshot_dt)
        self.latent_dim = int(latent_dim)
        self.segment_chunk = int(segment_chunk)
        self.time_mode = time_mode
        hidden = [int(h) for h in hidden_layers]

        self.segcell = SegCell(
            self.grid_shape, spacing, self.steps, self.power_samples, self.normalisation,
            embed_dim, type_dim, latent_dim, z_dim,
            hidden_straight if hidden_straight is not None else hidden,
            hidden_rotation if hidden_rotation is not None else hidden,
            hidden_branch if hidden_branch is not None else hidden,
            activation, smooth_init, gate=gate, weier=weier, temperature_scale=temperature_scale,
        )
        self.transition = HeatSemigroup(self.grid_shape, spacing, diffusivity, bottom)
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))

    # -- bookkeeping ----------------------------------------------------------

    def embedding_parameters(self) -> list[nn.Parameter]:
        return self.segcell.embedding_parameters()

    def count_parameters(self) -> tuple[int, int]:
        """``(non_embedding, embedding)`` trainable parameter counts."""
        embedding = {id(p) for p in self.embedding_parameters()}
        rest = sum(p.numel() for p in self.parameters() if id(p) not in embedding)
        return rest, sum(p.numel() for p in self.embedding_parameters())

    # -- the model ----------------------------------------------------------

    def forward(
        self,
        kind: Tensor,
        theta: Tensor,
        power: Tensor,
        elapsed: Tensor,
        owner: Tensor,
        time_index: Tensor,
        batch_size: int | None = None,
    ) -> Tensor:
        """Whole-grid temperature for ``B`` queries, ``[B, nx*ny*nz]`` in K.

        ``kind [S]``, ``theta [S, 7]``, ``power [S, NP+1]``, ``elapsed [S]`` describe
        every segment of every query; ``owner [S]`` says which query each belongs
        to; ``time_index [S]`` is each segment's heating time in snapshots, and
        ``batch_size`` gives ``B``. A query with no segments (``t = 0``) is ambient.
        """
        if batch_size is None:
            raise ValueError("SegNet needs batch_size")
        nodes = int(np.prod(self.grid_shape))
        cell = self.segcell
        out = torch.zeros(int(batch_size), nodes, device=theta.device, dtype=cell.b_0.dtype)
        if kind.numel() == 0:
            return self.temperature_offset + self.temperature_scale * out

        gamma, beta, b = cell.codes(kind, theta, power, time_index)

        for start in range(0, kind.numel(), self.segment_chunk):
            part = slice(start, start + self.segment_chunk)
            fields = cell.field(kind[part], theta[part], gamma[part], beta[part], b[part])

            wait = elapsed[part]
            moving = wait > 0
            if moving.any():
                carried = self.transition(
                    fields[moving].view(-1, *self.grid_shape), wait[moving]
                ).reshape(-1, nodes)
                fields = fields.clone()
                fields[moving] = carried
            out = out.index_add(0, owner[part], fields)

        return self.temperature_offset + self.temperature_scale * out

    def heated_alone(
        self,
        kind: Tensor,
        theta: Tensor,
        power: Tensor,
        owner: Tensor,
        time_index: Tensor,
        batch_size: int,
    ) -> Tensor:
        """:meth:`forward` for segments only just heated (every ``elapsed`` 0), as in training.

        The same arithmetic in the same order, without the transition such a segment
        never takes -- and so without the device read ``forward`` makes to find that
        out, which lets a training step be captured in a CUDA graph (``--cuda-graph``).
        """
        nodes = int(np.prod(self.grid_shape))
        cell = self.segcell
        out = torch.zeros(int(batch_size), nodes, device=theta.device, dtype=cell.b_0.dtype)
        if kind.numel() == 0:
            return self.temperature_offset + self.temperature_scale * out

        gamma, beta, b = cell.codes(kind, theta, power, time_index)

        for start in range(0, kind.numel(), self.segment_chunk):
            part = slice(start, start + self.segment_chunk)
            fields = cell.field(kind[part], theta[part], gamma[part], beta[part], b[part])
            out = out.index_add(0, owner[part], fields)

        return self.temperature_offset + self.temperature_scale * out
