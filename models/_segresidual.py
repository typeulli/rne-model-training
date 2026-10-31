"""The physics term for a SegCell: the solver's own step, asked between two of its heating times.

The single-segment corpus was made by ``rne-kaist/simulation/heat_torch.py`` -- a
7-point difference on the very grid the SegCell answers on, stepped by Heun every
``dt_s`` (0.0025 s). So the residual here is not the continuous heat equation
differentiated through the network (the SegCell reads depth as a table index and
in-plane position off linearly interpolated tables, so there is no Laplacian to
take at a node), but that step itself::

    R(t) = F(t + dt) - Heun(F(t), t)

with the solver's ``rhs_temperature`` -- conduction, the laser and convection and
radiation on the faces through its ghost nodes, the bottom held at ambient --
imported, not copied. On the solver's own fields ``R`` is zero to rounding, so the
term cannot pull against the data term; and ``t`` is drawn from the solver's step
grid of the training runs, since only there is the true field on the solver's
path. Each draw is a training run and a step ``n`` of it with both ``n dt`` and
``(n + 1) dt`` inside its heating; at ``n = 0`` the field before the step is the
ambient start, so the term carries the initial condition too.

``F`` is the field the agent hands the transition for one segment heated alone:
a ceded SegNet with its PkSegNet patch blended in (:class:`BlendedSegNet`), which
answers for every node, so ``R`` is scored on the whole grid.

``R`` is scaled as ``pimlp``'s conduction residual is (``ResidualScales``):
``rho c_p R / dt`` over ``rho c_p dT / t_scale``, ``dT`` the corpus's largest rise
and ``t_scale`` its longest heating time.

For a CUDA graph (``pksegnet_joint --cuda-graph``) the same pairs, from the same
draws, come as one flat tensor of fixed size (:meth:`SolverResidual.pack`): a row
for each of the ``2 * batch`` fields, the one at ``t = 0`` a copy of its pair's
other row that is then set to ambient, and the beam's centre and amplitude at both
instants of each pair's step, so all pairs are stepped at once
(:mod:`models._heatgraph`) with nothing read back.

The leading underscore keeps this file out of ``models.available_models()``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from . import _heatgraph
from ._pathdon import Toolpath  # also puts the solver's directory on sys.path
from ._segwindow import window_weight
from ._varpower import PowerSchedule
from .sdon.model import AMBIENT_TEMPERATURE
from .sdon.segments import STRAIGHT, THETA_DIMS, Normalisation, heating_times, segments_at

import heat_torch  # noqa: E402


class BlendedSegNet:
    """A ceded SegNet with its PkSegNet patch blended in, for segments heated alone.

    :class:`~models.pksegnet.agent.PkSegNetAgent`'s blend, ``F_base + w (F_patch -
    F_base)`` with ``w`` from :func:`models._segwindow.window_weight`, with the patch
    run on each beam's box only (:meth:`~models.pksegnet.model.PkSegNet.box_fields`):
    the box holds every node with ``w > 0``, so outside it the field is the base's.
    Each segment must be alone under its owner, as every training row and draw is.
    """

    def __init__(self, base: torch.nn.Module, patch: torch.nn.Module) -> None:
        self.base, self.patch = base, patch

    def blend(self, base: Tensor, kind: Tensor, theta: Tensor, power: Tensor, owner: Tensor,
              index: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """``(blended [B, N], patch on its boxes [S, w*w*nz], box origins)`` from the base's ``[B, N]``."""
        patch, cell = self.patch, self.patch.segcell
        nx, ny, nz = cell.grid_shape
        origin = cell.box_origin(kind, theta)
        boxed = patch.box_fields(kind, theta, power, index, *origin)
        weight = patch.crop_box(window_weight(kind, theta, self.base.normalisation, cell.grid_x,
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

    def heated_alone(self, kind: Tensor, theta: Tensor, power: Tensor, owner: Tensor,
                     index: Tensor, batch_size: int) -> Tensor:
        """``[batch_size, N]`` in K, as :meth:`~models.segnet.model.SegNet.heated_alone` gives it."""
        base = self.base.heated_alone(kind, theta, power, owner, index, batch_size)
        if kind.numel() == 0:
            return base
        return self.blend(base, kind, theta, power, owner, index)[0]


class SolverResidual:
    """Draws ``(run, step)`` pairs from the given runs and scores a model's step there."""

    def __init__(self, runs: Sequence[Path], config: dict, shape: Sequence[int], samples: int,
                 norm: Normalisation, max_power: float, snap_dt: float, temperature_rise: float,
                 time_scale: float, batch: int, seed: int, device: torch.device,
                 dtype: torch.dtype) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.samples = int(samples)
        self.norm = norm
        self.max_power = float(max_power)
        self.snap_dt = float(snap_dt)
        self.batch = int(batch)
        self.device, self.dtype = device, dtype
        self.rng = np.random.default_rng(seed)

        material = config["material"]
        self.rho, self.cp, self.k, self.h, self.eta, self.emiss = (
            float(material[key]) for key in
            ("rho_g_mm3", "Cp_J_gK", "k_W_mmK", "h_W_mm2K", "eta", "emissivity"))
        self.alpha = self.k / (self.rho * self.cp)
        self.ele = float(config["ele_size_mm"])
        self.dt = float(config["dt_s"])
        self.amplitude = 2.0 * self.eta / (math.pi * heat_torch.R_BEAM**2)
        x, y, _ = heat_torch.make_grid(config["domain_mm"], self.ele, device, dtype)
        self.xg, self.yg = x.view(-1, 1), y.view(1, -1)
        self.bottom = torch.zeros(self.shape[2], dtype=torch.bool, device=device)
        self.bottom[0] = True
        self.scale = float(time_scale) / (self.dt * float(temperature_rise))

        # Each run's path, its power P(t) in W, and how many steps fit in its heating.
        self.paths, self.levels, counts = [], [], []
        for run in runs:
            own = json.loads((run / "config.json").read_text())
            for key in ("material", "dt_s", "ele_size_mm", "domain_mm"):
                if own[key] != config[key]:
                    raise ValueError(f"{run.name}: {key} differs from the corpus's first run")
            path = Toolpath.load(run / "toolpath.json")
            if (run / "power.json").exists():
                level = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
            else:
                constant = float(own["powers_W"][0])
                level = lambda t, p=constant: np.full(np.shape(t), p)
            heating = min(path.duration, float(own["total_t_s"]))
            self.paths.append(path)
            self.levels.append(level)
            counts.append(int(math.floor(heating / self.dt + 1e-6)))
        self.counts = np.asarray(counts)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])

        # pack(): theta, power, time index and ambient flag of each of the 2 * batch fields
        # (the pairs' earlier ones first), then the beam's x, y and amplitude at both
        # instants of each pair's step.
        rows = 2 * self.batch
        self.layout = {"theta": (rows, THETA_DIMS[STRAIGHT]), "power": (rows, self.samples),
                       "index": (rows,), "start": (rows,), "beam": (2, self.batch, 3)}
        self.pack_size = sum(math.prod(shape) for shape in self.layout.values())
        self.kind = torch.full((rows,), STRAIGHT, device=device, dtype=torch.long)
        self.owner = torch.arange(rows, device=device)
        self.host, self.sent, self.slot = None, [None, None], 0

    # -- drawing ----------------------------------------------------------------

    def _segment(self, run: int, time: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        """``(theta [7], power [samples] / max, time index)`` of run ``run`` at ``time``; ``None`` at 0."""
        kind, theta, lit, _ = segments_at(self.paths[run], time, self.samples, self.norm,
                                          self.levels[run])
        if len(kind) == 0:
            return None
        if len(kind) != 1 or kind[0] != STRAIGHT:
            raise ValueError(f"run {run} at {time} s is not one straight segment")
        return theta[0], lit[0] / self.max_power, heating_times(kind, theta, self.norm)[0] / self.snap_dt

    def draw(self) -> tuple:
        """One step's draws: SegNet inputs for both times of each pair, and the pairs' times."""
        picks = self.rng.integers(self.offsets[-1], size=self.batch)
        runs = np.searchsorted(self.offsets, picks, side="right") - 1
        steps = picks - self.offsets[runs]
        rows_theta, rows_power, rows_index, rows_owner = [], [], [], []
        for i, (run, n) in enumerate(zip(runs, steps)):
            for owner, time in ((i, n * self.dt), (self.batch + i, (n + 1) * self.dt)):
                segment = self._segment(int(run), float(time))
                if segment is None:
                    continue  # t = 0: the field is the ambient start
                rows_theta.append(segment[0])
                rows_power.append(segment[1])
                rows_index.append(segment[2])
                rows_owner.append(owner)
        tensor = lambda rows, dtype=None: torch.as_tensor(
            np.asarray(rows), device=self.device, dtype=dtype or self.dtype)
        kind = torch.full((len(rows_owner),), STRAIGHT, device=self.device, dtype=torch.long)
        times = [(int(r), float(n * self.dt)) for r, n in zip(runs, steps)]
        return (kind, tensor(rows_theta), tensor(rows_power), tensor(rows_owner, torch.long),
                tensor(rows_index), times)

    # -- scoring ----------------------------------------------------------------

    def step(self, field: Tensor, time: float, run: int) -> Tensor:
        """``[1, nx, ny, nz]`` at ``time`` -> one solver step later, as ``solve_varP`` takes it."""
        path, level = self.paths[run], self.levels[run]

        def rhs(T: Tensor, t: float) -> Tensor:
            return heat_torch.rhs_temperature(
                T, t, self.xg, self.yg, self.amplitude * float(level(t)), self.alpha, self.k,
                self.h, self.eta, self.emiss, self.ele, self.ele, self.ele, path)

        k1 = rhs(field, time)
        predicted = (field + self.dt * k1).masked_fill(self.bottom, heat_torch.T_AMB)
        k2 = rhs(predicted, time + self.dt)
        return (field + 0.5 * self.dt * (k1 + k2)).masked_fill(self.bottom, heat_torch.T_AMB)

    def residual(self, model, drawn: tuple) -> Tensor:
        """Scaled ``R`` ``[batch, nx, ny, nz]`` of ``model`` (anything with ``heated_alone``) at ``drawn``."""
        kind, theta, power, owner, index, times = drawn
        fields = model.heated_alone(kind, theta, power, owner, index, 2 * self.batch)
        fields = fields.view(2 * self.batch, *self.shape)
        stepped = torch.cat([self.step(fields[i : i + 1], time, run)
                             for i, (run, time) in enumerate(times)])
        return (fields[self.batch :] - stepped) * self.scale

    def loss(self, model, drawn: tuple) -> Tensor:
        """Mean squared scaled ``R`` over every node of ``drawn`` (from :meth:`draw`)."""
        return self.residual(model, drawn).pow(2).mean()

    # -- fixed size, for a CUDA graph -------------------------------------------

    def pack(self) -> np.ndarray:
        """:meth:`draw`'s pairs, from the same draws, flat as :meth:`unpack` reads them."""
        picks = self.rng.integers(self.offsets[-1], size=self.batch)
        runs = np.searchsorted(self.offsets, picks, side="right") - 1
        steps = picks - self.offsets[runs]
        theta, power, index, start, beam = (np.zeros(shape) for shape in self.layout.values())
        for i, (run, n) in enumerate(zip(runs, steps)):
            run = int(run)
            later = self._segment(run, float((n + 1) * self.dt))
            if later is None:
                raise ValueError(f"run {run} has no segment at {(n + 1) * self.dt} s")
            for row, segment in ((i, self._segment(run, float(n * self.dt))), (self.batch + i, later)):
                if segment is None:
                    segment, start[row] = later, 1.0  # t = 0: set to the ambient start
                theta[row], power[row], index[row] = segment
            time = float(n * self.dt)
            for j, t in enumerate((time, time + self.dt)):
                x, y, firing = self.paths[run].position(t)
                beam[j, i] = (float(x), float(y),
                              self.amplitude * float(self.levels[run](t)) if firing else 0.0)
        dtype = torch.empty(0, dtype=self.dtype).numpy().dtype
        return np.concatenate([part.ravel() for part in (theta, power, index, start, beam)]).astype(dtype)

    def unpack(self, packed: Tensor) -> tuple[Tensor, ...]:
        """``(theta, power, index, start, beam)`` views of a :meth:`pack` on the device."""
        parts, offset = [], 0
        for shape in self.layout.values():
            size = math.prod(shape)
            parts.append(packed[offset : offset + size].view(shape))
            offset += size
        return tuple(parts)

    def draw_into(self, packed: Tensor) -> None:
        """A :meth:`pack` sent to ``packed`` without waiting for the device.

        Through two pinned buffers, each filled again once its last send is done.
        """
        if self.host is None:
            self.host = [torch.empty(self.pack_size, dtype=self.dtype, pin_memory=True)
                         for _ in range(2)]
        slot, self.slot = self.slot, 1 - self.slot
        if self.sent[slot] is not None:
            self.sent[slot].synchronize()
        self.host[slot].numpy()[:] = self.pack()
        packed.copy_(self.host[slot], non_blocking=True)
        self.sent[slot] = torch.cuda.Event()
        self.sent[slot].record()

    def packed_residual(self, model, packed: Tensor) -> Tensor:
        """:meth:`residual` at a :meth:`pack` on the device: every pair stepped at once, nothing read back."""
        theta, power, index, start, beam = self.unpack(packed)
        rows = 2 * self.batch
        fields = model.heated_alone(self.kind, theta, power, self.owner, index, rows)
        fields = torch.where(start[:, None] > 0, AMBIENT_TEMPERATURE, fields).view(rows, *self.shape)
        earlier, later = fields[: self.batch], fields[self.batch :]

        def rhs(T: Tensor, instant: int) -> Tensor:
            x, y, amp = (value.view(-1, 1, 1) for value in beam[instant].unbind(-1))
            return _heatgraph.rhs_temperature(T, self.xg, self.yg, x, y, amp, self.alpha, self.k,
                                              self.h, self.eta, self.emiss, self.ele, self.ele,
                                              self.ele)

        k1 = rhs(earlier, 0)
        predicted = (earlier + self.dt * k1).masked_fill(self.bottom, heat_torch.T_AMB)
        k2 = rhs(predicted, 1)
        stepped = (earlier + 0.5 * self.dt * (k1 + k2)).masked_fill(self.bottom, heat_torch.T_AMB)
        return (later - stepped) * self.scale

    def packed_loss(self, model, packed: Tensor) -> Tensor:
        """:meth:`loss` at a :meth:`pack` on the device."""
        return self.packed_residual(model, packed).pow(2).mean()
