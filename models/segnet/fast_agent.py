"""SegNet's agent, batched over query times: :mod:`.agent` with the per-query overhead removed.

:class:`~models.segnet.agent.SegNetAgent` answers one time at a time, and profiling
it showed where a snapshot's 2.5 ms went: a third on the one-row ``MLP_z`` /
``MLP_b`` / FiLM codes of the move in progress -- a few flops, but twenty-odd
kernel launches and a GPU -> CPU sync inside ``SegCell.condition`` -- and another
sixth on building that move with ``segments_at`` in Python and copying it to the
GPU. The arithmetic that has to happen per snapshot is only the trunk over the
grid and one inverse transform. This agent keeps the same caches and removes the
rest by answering *all* the requested times together:

* the move in progress at every time is written down directly -- ``travelled =
  speed * tau``, the power read off the schedule at its NP + 1 instants -- as one
  array for all times, one host -> device copy;
* its codes come from one ``MLP_z`` / ``MLP_b`` / FiLM call per segment for every
  time that falls on that segment (called straight on ``mlp_z[STRAIGHT]``: the move
  in progress is always a straight one, so no mask, no sync);
* the finished segments' running sum is advanced time by time in mode space and
  all the sums are brought back to the grid in one batched inverse transform;
* ``tanh(gamma * x + beta)`` takes its products on ``x``'s plane and depth factors,
  before they are broadcast over the grid (:meth:`FiLM.modulate_split`).

Same answers as :class:`SegNetAgent` (``scripts/benchmark_agents.py`` checks);
``predict_at`` / ``predict_of`` as there, the power read from the agent's schedule.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from agent import ArrayLike, BaseAgent
from utils import load_checkpoint, resolve_device

from .._pathdon import Toolpath
from .._varpower import PowerSchedule
from ..sdon.segments import STRAIGHT, TIME_TOLERANCE, Normalisation, heating_times, segments_at
from .model import SegNet


class FastSegNetAgent(BaseAgent):
    def __init__(self, model: SegNet, path: Toolpath, power: PowerSchedule | float,
                 max_power: float, bounds: Tensor, shape: tuple[int, int, int],
                 device: torch.device | str = "cpu", time_chunk: int = 8,
                 field_cache: int = 256) -> None:
        dtype = next(model.parameters()).dtype
        super().__init__(bounds, shape=shape, device=device, dtype=dtype)
        self.model = model.to(self.device).eval()
        self.path = path
        self.power: Callable = (power if callable(power)
                                else (lambda t, p=float(power): np.full_like(np.asarray(t, float), p)))
        self.max_power = float(max_power)
        self.norm = Normalisation.from_dict(model.normalisation)
        self.samples = model.power_samples
        self.grid_shape = tuple(model.grid_shape)
        self.nodes = int(np.prod(self.grid_shape))
        self.time_chunk = time_chunk
        tr = model.transition
        self.spectrum = tr.spectrum * tr.diffusivity

        # Every segment finished, as in SegNetAgent; their fields go straight into
        # mode space, all of them, once.
        kind, theta, lit, _ = segments_at(path, path.duration + 1.0, self.samples, self.norm, self.power)
        self.ends = np.asarray([e for k in range(len(path.on))
                                for e in ((path.t_nodes[k],) if k > 0 else ()) + (path.t_nodes[k + 1],)])
        with torch.no_grad():
            fields = [self._segment_fields(self._t(kind[i:i + 8], torch.long), self._t(theta[i:i + 8]),
                                           self._t(lit[i:i + 8]) / self.max_power,
                                           self._t(heating_times(kind[i:i + 8], theta[i:i + 8], self.norm)
                                                   / model.snapshot_dt))
                      for i in range(0, len(kind), 8)]
            self.modes = self._to_modes(torch.cat(fields))  # [S, nx, ny, mz]

        # Per straight segment: where it starts, its heading, speed, on-flag, and
        # the start of its theta row (only `travelled` changes along it).
        self.theta_start = theta[kind == STRAIGHT].copy()
        self.decay_cache: dict[float, Tensor] = {}
        self.features: tuple[int, tuple[Tensor, Tensor]] | None = None
        self.fields: OrderedDict[float, Tensor] = OrderedDict()
        self.field_cache = field_cache

    # -- helpers ---------------------------------------------------------------

    def _t(self, a, dtype=None) -> Tensor:
        return torch.as_tensor(np.asarray(a), device=self.device, dtype=dtype or self.dtype)

    def _to_modes(self, fields: Tensor) -> Tensor:
        tr = self.model.transition
        m = torch.einsum("ai,sijk->sajk", tr.forward_x, fields.view(-1, *self.grid_shape))
        m = torch.einsum("bj,sajk->sabk", tr.forward_y, m)
        return torch.einsum("ck,sabk->sabc", tr.forward_z, m)

    def _from_modes(self, modes: Tensor) -> Tensor:
        tr = self.model.transition
        f = torch.einsum("ia,sabc->sibc", tr.inverse_x, modes)
        f = torch.einsum("jb,sibc->sijc", tr.inverse_y, f)
        return torch.einsum("kc,sijc->sijk", tr.inverse_z, f).reshape(modes.size(0), -1)

    def _decay(self, dt: float) -> Tensor:
        key = round(dt, 9)
        if key not in self.decay_cache:
            if len(self.decay_cache) > 512:
                self.decay_cache.clear()
            self.decay_cache[key] = torch.exp(self.spectrum * key)
        return self.decay_cache[key]

    def _trunk(self, features: tuple[Tensor, Tensor], gamma: Tensor, beta: Tensor,
               branch: Tensor, theta: Tensor) -> Tensor:
        """``[B, N]`` of ``<branch, tanh(gamma * x + beta)> + b_0``, the product times
        :meth:`SegCell.gate_factor` on a gated cell, :meth:`SegCell.gaussian_readout` on a
        gaussian one; ``features`` one straight move's ``(plane [nx, ny, K], depth [nz, K])``,
        as :meth:`SegCell.local_factors` gives them, and ``theta [B, 7]`` its rows, which
        differ in ``travelled`` alone."""
        cell = self.model.segcell
        plane, depth = features
        trunk = cell.film.modulate_split(plane[None], depth, gamma, beta)
        if cell.weier is not None:
            kind = torch.full((theta.size(0),), STRAIGHT, device=theta.device, dtype=torch.long)
            return cell.gaussian_readout(kind, theta, trunk, branch) + cell.b_0
        out = torch.bmm(trunk, branch[:, :, None]).squeeze(-1)
        if cell.gate is not None:
            kind = torch.full((theta.size(0),), STRAIGHT, device=theta.device, dtype=torch.long)
            out = out * cell.gate_factor(kind, theta)
        return out + cell.b_0

    def _segment_fields(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        """Finished-segment SegCell fields ``[S, N]``, each in its own frame (construction only)."""
        cell = self.model.segcell
        return cell.field(kind, theta, *cell.codes(kind, theta, p, index))

    def _straight_codes(self, theta: Tensor, p: Tensor, index: Tensor):
        cell = self.model.segcell
        code = cell.embed_l.weight[STRAIGHT].expand(theta.size(0), -1)
        z = cell.mlp_z[STRAIGHT](torch.cat([code, theta], dim=1))
        gamma, beta = cell.film.codes(z)
        branch = cell.mlp_b(p)
        if cell.weier is not None:
            kind = torch.full((theta.size(0),), STRAIGHT, device=theta.device, dtype=torch.long)
            branch = cell.weier_branch(kind, theta, p, branch)
        return gamma, beta + gamma * cell.time_features(index), branch

    # -- the fields -------------------------------------------------------------

    @torch.no_grad()
    def fields_at(self, times) -> Tensor:
        """``[T, nx*ny*nz]`` temperature in K at ``times`` (any order)."""
        times = np.asarray(times, dtype=float)
        out = torch.empty(len(times), self.nodes, device=self.device, dtype=self.dtype)
        todo = []
        for i, t in enumerate(times):
            key = round(float(t), 9)
            if key in self.fields:
                out[i] = self.fields[key]
            else:
                todo.append(i)
        if not todo:
            return out
        order = np.asarray(todo)[np.argsort(times[todo], kind="stable")]
        for start in range(0, len(order), self.time_chunk):
            rows = order[start : start + self.time_chunk]
            out[torch.as_tensor(rows, device=self.device)] = self._compute(times[rows])
        for i in todo:
            self.fields[round(float(times[i]), 9)] = out[i]
        while len(self.fields) > self.field_cache:
            self.fields.popitem(last=False)
        return out

    def _compute(self, times: np.ndarray) -> Tensor:
        """``[T, N]`` in K for increasing ``times``."""
        m, path = self.model, self.path
        T = len(times)

        # Finished segments: advance one running sum through the times, then one
        # batched inverse transform for all of them.
        finished = np.searchsorted(self.ends, times + TIME_TOLERANCE, side="right")
        sums, running, done, last = [], None, 0, None
        for t, f in zip(times, finished):
            if running is not None:
                running = running * self._decay(t - last)
            for n in range(done, int(f)):
                term = self._decay(max(t - self.ends[n], 0.0)) * self.modes[n]
                running = term if running is None else running + term
            done, last = int(f), t
            sums.append(running if running is not None else torch.zeros_like(self.spectrum))
        total = self._from_modes(torch.stack(sums))

        # The move in progress, written down for every time at once.
        k = np.searchsorted(path.t_nodes, times - TIME_TOLERANCE, side="right") - 1
        live = (k >= 0) & (k < len(path.on))
        live &= np.where(live, path.t_nodes[np.clip(k + 1, 0, len(path.t_nodes) - 1)] > times + TIME_TOLERANCE, False)
        live &= np.where(live, path.t_nodes[np.clip(k, 0, len(path.t_nodes) - 1)] < times - TIME_TOLERANCE, False)
        if live.any():
            rows = np.flatnonzero(live)
            seg = k[rows]
            t0 = path.t_nodes[seg]
            tau = times[rows] - t0
            theta = self.theta_start[seg].copy()
            theta[:, 4] = path.speed[seg] * tau / self.norm.length_mm
            instants = t0[:, None] + tau[:, None] * np.linspace(0.0, 1.0, self.samples)[None]
            p = np.asarray(self.power(instants), dtype=float) * path.on[seg][:, None] / self.max_power
            index = tau / m.snapshot_dt
            theta_t, p_t, index_t = self._t(theta), self._t(p), self._t(index)
            gamma, beta, branch = self._straight_codes(theta_t, p_t, index_t)
            for s in np.unique(seg):
                group = np.flatnonzero(seg == s)
                if self.features is None or self.features[0] != s:
                    kind_s = torch.tensor([STRAIGHT], device=self.device)
                    plane, depth = m.segcell.local_factors(kind_s, theta_t[group[:1]])
                    self.features = (int(s), (plane[0], depth))
                g = torch.as_tensor(group, device=self.device)
                total[torch.as_tensor(rows[group], device=self.device)] += self._trunk(
                    self.features[1], gamma[g], beta[g], branch[g], theta_t[g])
        return m.temperature_offset + m.temperature_scale * total

    # -- the contract --------------------------------------------------------------

    @torch.no_grad()
    def predict_at(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=5, name="predict_at")
        times, groups = torch.unique(inputs[:, 3], return_inverse=True)
        fields = self.fields_at(times.cpu().numpy())
        nx, ny, nz = self.grid_shape
        volumes = fields.view(-1, nx, ny, nz).permute(0, 3, 2, 1)[:, None]  # [T, 1, D, H, W]
        lower, upper = self.bounds[:3, 0], self.bounds[:3, 1]
        where = 2.0 * (inputs[:, 0:3] - lower) / (upper - lower) - 1.0
        out = torch.empty(inputs.size(0), 1, device=self.device, dtype=self.dtype)
        for g in range(len(times)):
            rows = groups == g
            out[rows] = F.grid_sample(volumes[g : g + 1], where[rows].view(1, -1, 1, 1, 3),
                                      mode="bilinear", align_corners=True).view(-1, 1)
        return out

    @torch.no_grad()
    def predict_of(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=2, name="predict_of")
        nx, ny, nz = self.grid_shape
        if tuple(self.shape) != (nz, ny, nx):
            return super().predict_of(inputs)
        fields = self.fields_at(inputs[:, 0].cpu().numpy())
        return fields.view(-1, nx, ny, nz).permute(0, 3, 2, 1).unsqueeze(1)


def build_agent(checkpoint: Path, toolpath: Path | Toolpath, power: Path | PowerSchedule | float,
                shape: tuple[int, int, int] | None = None,
                device: torch.device | str | None = None) -> FastSegNetAgent:
    """Rebuild SegNet and fix it to one toolpath and one power history (schedule file or watts)."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    payload = load_checkpoint(checkpoint, map_location=device)
    model = SegNet(**payload["architecture"])
    model.load_state_dict(payload["model"])
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    if isinstance(power, (str, Path)):
        power = PowerSchedule.from_dict(json.loads(Path(power).read_text()))
    return FastSegNetAgent(model, path, power, float(payload["max_power"]), payload["bounds"],
                          shape=tuple(shape or payload["field_shape"]), device=device)
