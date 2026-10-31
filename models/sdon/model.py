"""SDoN -- the segment DeepONet of ``미팅자료/New_Model_Suggestion.pdf``.

A path is cut into segments (:mod:`.segments`); one SegCell, shared by all of
them, turns each segment into a temperature field on the plate grid; each field
is carried forward to the query time by the heat semigroup; and the carried
fields are summed. The whole of that is the SegNet:

    SegNet(X) = sum_{n < N} e^{alpha t_n Laplacian} SegCell(S_n) + SegCell(S_N)

``S_1 .. S_{N-1}`` are the finished segments, in the order they were laid, and
``t_n`` is how long ago segment ``n`` ended; ``S_N`` is the move in progress,
which passes through unchanged. The sum is the superposition a
linear heat equation allows: each segment's heat, once deposited, only diffuses.

SegCell
-------
A DeepONet whose trunk is a grid point conditioned on a segment::

    x     = W [E_x(ix); E_y(iy); E_z(iz); E_t(it)]      one linear map, no bias
    z     = MLP_z^{type}([E_L(type); theta])             one MLP per motion type
    trunk = tanh(gamma(z) * x + beta(z))                 FiLM
    b     = MLP_b(p)                                     p: power at NP + 1 instants
    u     = <b, trunk> + b_0

``E_x, E_y, E_z, E_t, E_L`` are embedding tables and are left out of the
parameter count the comparison with ``don`` is made at.

Because ``W`` acts on a concatenation, ``x`` splits into a sum of per-axis
terms. :meth:`SDoN.coordinate_features` uses that to build the whole grid's
``x`` from four small tables instead of one row per node, and folds the time
term into FiLM's shift, since it is the same for every node of a snapshot.

The transition
--------------
``e^{alpha t Laplacian}`` is the solution operator of ``dv/dt = alpha Laplacian v``.
On the plate it is taken for the grid's own discrete Laplacian -- the 7-point
stencil the solver uses -- and applied exactly through its eigenbasis. The
operator is separable, so the eigenbasis is three small 1-D ones.
``alpha`` is the material's diffusivity, fixed.

The four sides and the top have zero flux. The bottom is ``bottom``:
``"zero_flux"`` like the rest (:func:`neumann_eigenbasis`), or ``"ambient"`` --
held at ambient, as ``heat_torch.py`` holds it (:func:`ambient_bottom_eigenbasis`).
The solver's is the second, and the difference is not small: summing the true
single-segment fields of ``data/toolpath`` with zero flux below keeps nearly
twice the heat the plate actually has by t = 10 s (24 K RMSE), while an ambient
bottom reproduces the whole-path field to 0.6 K. ``"zero_flux"`` is the default
only so checkpoints trained before the option existed load as they were.

Options
-------
``smooth_init``  start ``E_x, E_y, E_z, E_t`` as low-frequency cosines of their
                 index instead of N(0, 1), so neighbouring grid indices begin with
                 neighbouring features (:func:`smooth_table`).
``hidden_straight``, ``hidden_rotation``, ``hidden_branch``
                 hidden widths of the two ``MLP_z`` and of ``MLP_b``, each
                 defaulting to ``hidden_layers``.
``time_mode``    what ``E_t`` is indexed by. ``"query"``: the query's snapshot, the
                 same for every segment of a query. ``"segment"``: each segment's
                 own heating time -- how long its laser had been on when its field
                 is taken -- which is what a SegCell fitted to segments heated alone
                 (``models/sdon_seg``) was trained on.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .segments import MOTION_TYPES, ROTATION, STRAIGHT, THETA_DIMS

AMBIENT_TEMPERATURE = 298.0


def _mlp(
    input_dim: int,
    hidden: Sequence[int],
    output_dim: int,
    activation: type[nn.Module],
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = input_dim
    for size in hidden:
        layers += [nn.Linear(width, size), activation()]
        width = size
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


def neumann_eigenbasis(count: int, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(forward, inverse, eigenvalues)`` of the 1-D zero-flux Laplacian on ``count`` nodes.

    The operator is ``(u[i-1] - 2 u[i] + u[i+1]) / h^2`` with a mirrored ghost
    node at each end, so the end rows read ``2 (u[1] - u[0]) / h^2``. It is not
    symmetric, but it is self-adjoint under the trapezoidal weights ``w = (1/2,
    1, ..., 1, 1/2)``, so ``D^{1/2} L D^{-1/2}`` is and has an orthonormal
    eigenbasis ``Q``. Then ``L = G diag(lambda) F`` with ``F = Q^T D^{1/2}`` and
    ``G = D^{-1/2} Q``, ``G F = I``.
    """
    lap = np.zeros((count, count))
    for i in range(count):
        lap[i, i] = -2.0
        if i > 0:
            lap[i, i - 1] = 1.0
        if i < count - 1:
            lap[i, i + 1] = 1.0
    lap[0, 1] = 2.0
    lap[-1, -2] = 2.0
    lap /= spacing**2

    weights = np.ones(count)
    weights[0] = weights[-1] = 0.5
    root = np.sqrt(weights)
    symmetric = root[:, None] * lap / root[None, :]
    symmetric = 0.5 * (symmetric + symmetric.T)  # exact up to rounding
    eigenvalues, q = np.linalg.eigh(symmetric)
    eigenvalues = np.minimum(eigenvalues, 0.0)  # the constant mode is 0, not +1e-12

    forward = q.T * root[None, :]
    inverse = q / root[:, None]
    return forward, inverse, eigenvalues


def ambient_bottom_eigenbasis(count: int, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`neumann_eigenbasis` along ``z`` with node 0 held at 0 (ambient) instead.

    The unknowns are nodes ``1 .. count - 1``; node 1 sees node 0 as 0, the top
    keeps its mirrored ghost. ``forward`` is ``[count - 1, count]`` with a zero
    first column and ``inverse`` is ``[count, count - 1]`` with a zero first row,
    so the bottom stays at 0 after the transition whatever it was before.
    """
    m = count - 1
    lap = np.zeros((m, m))
    for i in range(m):
        lap[i, i] = -2.0
        if i > 0:
            lap[i, i - 1] = 1.0
        if i < m - 1:
            lap[i, i + 1] = 1.0
    lap[-1, -2] = 2.0
    lap /= spacing**2
    weights = np.ones(m)
    weights[-1] = 0.5
    root = np.sqrt(weights)
    symmetric = root[:, None] * lap / root[None, :]
    symmetric = 0.5 * (symmetric + symmetric.T)
    eigenvalues, q = np.linalg.eigh(symmetric)
    forward = np.zeros((m, count))
    forward[:, 1:] = q.T * root[None, :]
    inverse = np.zeros((count, m))
    inverse[1:, :] = q / root[:, None]
    return forward, inverse, eigenvalues


BOTTOMS = ("zero_flux", "ambient")


class HeatSemigroup(nn.Module):
    """``e^{alpha t Laplacian}`` on an ``(nx, ny, nz)`` grid, one ``t`` per field."""

    def __init__(self, shape: Sequence[int], spacing: float, diffusivity: float,
                 bottom: str = "zero_flux") -> None:
        super().__init__()
        if bottom not in BOTTOMS:
            raise ValueError(f"bottom must be one of {BOTTOMS}, got {bottom!r}")
        self.shape = tuple(int(n) for n in shape)
        self.diffusivity = float(diffusivity)
        self.bottom = bottom
        spectrum = 0.0
        for axis, count in zip("xyz", self.shape):
            basis = (ambient_bottom_eigenbasis if axis == "z" and bottom == "ambient"
                     else neumann_eigenbasis)
            forward, inverse, eigenvalues = basis(count, spacing)
            self.register_buffer(f"forward_{axis}", torch.tensor(forward, dtype=torch.float32))
            self.register_buffer(f"inverse_{axis}", torch.tensor(inverse, dtype=torch.float32))
            spectrum = np.add.outer(spectrum, eigenvalues) if axis != "x" else eigenvalues
        # [nx, ny, modes_z]: the eigenvalue of each separable mode
        self.register_buffer("spectrum", torch.tensor(spectrum, dtype=torch.float32))

    def forward(self, fields: Tensor, elapsed: Tensor) -> Tensor:
        """``fields [S, nx, ny, nz]``, ``elapsed [S]`` in s -> the fields ``elapsed`` later."""
        modes = torch.einsum("ai,sijk->sajk", self.forward_x, fields)
        modes = torch.einsum("bj,sajk->sabk", self.forward_y, modes)
        modes = torch.einsum("ck,sabk->sabc", self.forward_z, modes)
        decay = torch.exp(
            (self.diffusivity * elapsed)[:, None, None, None] * self.spectrum[None]
        )
        modes = modes * decay
        modes = torch.einsum("ia,sabc->sibc", self.inverse_x, modes)
        modes = torch.einsum("jb,sibc->sijc", self.inverse_y, modes)
        return torch.einsum("kc,sijc->sijk", self.inverse_z, modes)


def smooth_table(rows: int, cols: int) -> np.ndarray:
    """``[rows, cols]`` of ``sqrt(2) cos(pi f_k (i + 1/2) / rows)``, low frequencies only.

    Column ``k`` is a cosine of the index at frequency ``f_k``, spread evenly from
    0 (a constant column, set to 1) up to ``min(cols - 1, (rows - 1) / 2)`` half-waves
    over the table -- at most one full wave every four indices, so adjacent rows
    are close. The ``sqrt(2)`` gives each column unit mean square, the scale
    ``nn.Embedding``'s N(0, 1) start has.
    """
    top = min(cols - 1, (rows - 1) / 2)
    freq = np.linspace(0.0, top, cols)
    index = np.arange(rows)[:, None] + 0.5
    table = np.sqrt(2.0) * np.cos(np.pi * freq[None, :] * index / rows)
    table[:, 0] = 1.0
    return table


def _film_field(features: Tensor, gamma: Tensor, beta: Tensor, branch: Tensor) -> Tensor:
    """``[S, N]`` of ``sum_k branch[s,k] tanh(gamma[s,k] features[i,k] + beta[s,k])``."""
    trunk = torch.tanh(gamma[:, None, :] * features[None] + beta[:, None, :])
    return torch.bmm(trunk, branch[:, :, None]).squeeze(-1)


class SDoN(nn.Module):
    """The SegNet: one shared SegCell + heat-semigroup transitions. See the module docstring."""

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
        time_mode: str = "query",
        bottom: str = "zero_flux",
        hidden_straight: Sequence[int] | None = None,
        hidden_rotation: Sequence[int] | None = None,
        hidden_branch: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.grid_shape = tuple(int(n) for n in grid_shape)
        self.steps = int(steps)
        self.power_samples = int(power_samples)
        self.normalisation = dict(normalisation)
        self.snapshot_dt = float(snapshot_dt)
        self.latent_dim = int(latent_dim)
        self.segment_chunk = int(segment_chunk)
        if time_mode not in ("query", "segment"):
            raise ValueError(f"time_mode must be 'query' or 'segment', got {time_mode!r}")
        self.time_mode = time_mode
        hidden = [int(h) for h in hidden_layers]

        nx, ny, nz = self.grid_shape
        # -- embeddings (excluded from the parameter comparison) -------------
        self.embed_x = nn.Embedding(nx, embed_dim)
        self.embed_y = nn.Embedding(ny, embed_dim)
        self.embed_z = nn.Embedding(nz, embed_dim)
        self.embed_t = nn.Embedding(self.steps, embed_dim)
        self.embed_type = nn.Embedding(len(MOTION_TYPES), type_dim)
        if smooth_init:
            with torch.no_grad():
                for table in (self.embed_x, self.embed_y, self.embed_z, self.embed_t):
                    rows, cols = table.weight.shape
                    table.weight.copy_(torch.tensor(smooth_table(rows, cols)))

        # -- the rest ---------------------------------------------------------
        self.coord_proj = nn.Linear(4 * embed_dim, latent_dim, bias=False)
        widths = {
            STRAIGHT: [int(h) for h in hidden_straight] if hidden_straight is not None else hidden,
            ROTATION: [int(h) for h in hidden_rotation] if hidden_rotation is not None else hidden,
        }
        self.mlp_z = nn.ModuleList(
            _mlp(type_dim + THETA_DIMS[kind], widths[kind], z_dim, activation)
            for kind in (STRAIGHT, ROTATION)
        )
        self.film_gamma = nn.Linear(z_dim, latent_dim)
        self.film_beta = nn.Linear(z_dim, latent_dim)
        branch_hidden = [int(h) for h in hidden_branch] if hidden_branch is not None else hidden
        self.mlp_b = _mlp(self.power_samples, branch_hidden, latent_dim, activation)
        self.bias = nn.Parameter(torch.zeros(1))

        # FiLM starts as the identity modulation, gamma = 1, as is usual.
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.ones_(self.film_gamma.bias)

        self.transition = HeatSemigroup(self.grid_shape, spacing, diffusivity, bottom)
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))

    # -- bookkeeping ----------------------------------------------------------

    def embedding_parameters(self) -> list[nn.Parameter]:
        return [
            m.weight
            for m in (self.embed_x, self.embed_y, self.embed_z, self.embed_t, self.embed_type)
        ]

    def count_parameters(self) -> tuple[int, int]:
        """``(non_embedding, embedding)`` trainable parameter counts."""
        embedding = {id(p) for p in self.embedding_parameters()}
        rest = sum(p.numel() for p in self.parameters() if id(p) not in embedding)
        return rest, sum(p.numel() for p in self.embedding_parameters())

    # -- pieces -----------------------------------------------------------------

    def coordinate_features(self, time_index: Tensor) -> tuple[Tensor, Tensor]:
        """``(space [nx*ny*nz, K], time [B, K])`` with ``x = space[i] + time[b]``.

        ``time_index`` may be fractional; the time embedding is then linearly
        interpolated between the two snapshots either side, which is exact on
        the corpus's own snapshot times.
        """
        d = self.embed_x.embedding_dim
        w = self.coord_proj.weight  # [K, 4d]
        ax = self.embed_x.weight @ w[:, 0 * d : 1 * d].T  # [nx, K]
        ay = self.embed_y.weight @ w[:, 1 * d : 2 * d].T
        az = self.embed_z.weight @ w[:, 2 * d : 3 * d].T
        space = (ax[:, None, None, :] + ay[None, :, None, :] + az[None, None, :, :])
        space = space.reshape(-1, self.latent_dim)

        index = time_index.clamp(0, self.steps - 1)
        lower = index.floor().long().clamp(max=self.steps - 1)
        upper = (lower + 1).clamp(max=self.steps - 1)
        frac = (index - lower.to(index.dtype))[:, None]
        table = self.embed_t.weight @ w[:, 3 * d : 4 * d].T  # [T, K]
        time = (1.0 - frac) * table[lower] + frac * table[upper]
        return space, time

    def segment_codes(
        self, kind: Tensor, theta: Tensor, power: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``(gamma, beta, b)``, each ``[S, K]``, for a table of segments."""
        z = theta.new_empty(kind.numel(), self.film_gamma.in_features)
        for motion in (STRAIGHT, ROTATION):
            rows = kind == motion
            if rows.any():
                code = self.embed_type.weight[motion].expand(int(rows.sum()), -1)
                z[rows] = self.mlp_z[motion](
                    torch.cat([code, theta[rows, : THETA_DIMS[motion]]], dim=1)
                )
        return self.film_gamma(z), self.film_beta(z), self.mlp_b(power)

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
        to. ``time_index`` is ``[B]``, each query's snapshot index, when
        ``time_mode == "query"``, and ``[S]``, each segment's heating time in
        snapshots, when it is ``"segment"`` -- then ``batch_size`` gives ``B``. A
        query with no segments (``t = 0``) is ambient.
        """
        if self.time_mode == "segment":
            if batch_size is None:
                raise ValueError("time_mode='segment' needs batch_size")
            batch = int(batch_size)
        else:
            batch = time_index.numel()
        nodes = int(np.prod(self.grid_shape))
        out = torch.zeros(batch, nodes, device=time_index.device, dtype=self.bias.dtype)
        if kind.numel() == 0:
            return self.temperature_offset + self.temperature_scale * out

        space, time = self.coordinate_features(time_index)
        gamma, beta, branch = self.segment_codes(kind, theta, power)
        per_segment = time if self.time_mode == "segment" else time[owner]
        beta = beta + gamma * per_segment  # gamma * (space + time) + beta

        for start in range(0, kind.numel(), self.segment_chunk):
            stop = start + self.segment_chunk
            fields = _film_field(
                space, gamma[start:stop], beta[start:stop], branch[start:stop]
            ) + self.bias

            wait = elapsed[start:stop]
            moving = wait > 0
            if moving.any():
                carried = self.transition(
                    fields[moving].view(-1, *self.grid_shape), wait[moving]
                ).reshape(-1, nodes)
                fields = fields.clone()
                fields[moving] = carried
            out = out.index_add(0, owner[start:stop], fields)

        return self.temperature_offset + self.temperature_scale * out
