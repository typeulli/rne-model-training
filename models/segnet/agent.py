"""SegNet behind the shared agent contract, with everything a fixed path allows cached.

An agent is one trained network *at* one toolpath and one power history (a
``PowerSchedule`` or a constant power). With both fixed, almost all of the work
in :meth:`SegNet.forward` is the same from one query to the next:

``segment cache``   A finished segment's SegCell field -- ``MLP_z``, ``MLP_b``, FiLM
                    and all -- depends on nothing but the path and the power, so
                    each is computed once, the first time a query needs it.
``transition``      That field is kept in the heat semigroup's eigenbasis. At time
                    ``t`` the finished segments contribute
                    ``sum_n exp(alpha (t - t_n) lambda) M_n``, one inverse transform
                    for all of them. Queried in increasing time the running sum is
                    only rescaled by ``exp(alpha dt lambda)`` and topped up with the
                    segments finished since, so a query costs the same however
                    many segments lie behind it; the decay factors are cached by
                    ``dt``.
``current segment`` Only the move in progress is evaluated per query; its
                    segment-frame features depend on where it lies, not how far
                    along it is, and are kept while the query stays on it.
``field cache``     The last few whole-grid answers, keyed by time, so asking for
                    other points at the same instant only interpolates.

The arithmetic is :meth:`SegNet.forward`'s, rearranged by linearity; it agrees
with it to float32 rounding (``scripts/benchmark_path_inference.py`` checks).

``predict_at`` takes the usual ``[B, 5]`` of ``(x, y, z, t, P)`` but reads the power
from the agent's schedule, not from the ``P`` column: a history cannot be passed
one number at a time.

    from models.segnet.agent import build_agent
    agent = build_agent(checkpoint, toolpath="data/train_varP_snap0.1/raster_s6/toolpath.json",
                        power="data/train_varP_snap0.1/raster_s6/power.json")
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
from ..sdon.segments import TIME_TOLERANCE, Normalisation, heating_times, segments_at
from .model import SegNet


class SegNetAgent(BaseAgent):
    def __init__(self, model: SegNet, path: Toolpath, power: PowerSchedule | float,
                 max_power: float, bounds: Tensor, shape: tuple[int, int, int],
                 device: torch.device | str = "cpu", field_cache: int = 4) -> None:
        dtype = next(model.parameters()).dtype
        super().__init__(bounds, shape=shape, device=device, dtype=dtype)
        self.model = model.to(self.device).eval()
        self.path = path
        self.power: Callable = (power if callable(power)
                                else (lambda t, p=float(power): np.full_like(np.asarray(t, float), p)))
        self.max_power = float(max_power)
        self.norm = Normalisation.from_dict(model.normalisation)
        self.samples = model.power_samples
        self.nodes = int(np.prod(model.grid_shape))

        # Every segment of the path as it is once finished, and when it finished.
        # `segments_at` lists them straight, turn, straight, ... in this order.
        kind, theta, lit, _ = segments_at(path, path.duration + 1.0, self.samples, self.norm,
                                          self.power)
        ends = []
        for k in range(len(path.on)):
            if k > 0:
                ends.append(path.t_nodes[k])  # the turn into segment k
            ends.append(path.t_nodes[k + 1])  # segment k itself
        self.ends = np.asarray(ends, dtype=float)
        self.kind = self._tensor(kind, torch.long)
        self.theta = self._tensor(theta)
        self.p = self._tensor(lit) / self.max_power
        self.index = self._tensor(heating_times(kind, theta, self.norm) / model.snapshot_dt)

        self.modes: list[Tensor] = []  # M_n, filled in order as queries reach them
        self.state: tuple[float, int, Tensor] | None = None  # (t, finished, running sum)
        self.decay_cache: OrderedDict[float, Tensor] = OrderedDict()
        self.current: tuple[int, Tensor] | None = None  # (segment k, its features)
        self.fields: OrderedDict[float, Tensor] = OrderedDict()
        self.field_cache = field_cache
        tr = model.transition
        self.spectrum = tr.spectrum * tr.diffusivity  # alpha * lambda

    # -- helpers -------------------------------------------------------------------

    def _tensor(self, a, dtype=None) -> Tensor:
        return torch.as_tensor(np.asarray(a), device=self.device, dtype=dtype or self.dtype)

    def _to_modes(self, field: Tensor) -> Tensor:
        tr = self.model.transition
        m = torch.einsum("ai,ijk->ajk", tr.forward_x, field.view(*self.model.grid_shape))
        m = torch.einsum("bj,ajk->abk", tr.forward_y, m)
        return torch.einsum("ck,abk->abc", tr.forward_z, m)

    def _from_modes(self, modes: Tensor) -> Tensor:
        tr = self.model.transition
        f = torch.einsum("ia,abc->ibc", tr.inverse_x, modes)
        f = torch.einsum("jb,ibc->ijc", tr.inverse_y, f)
        return torch.einsum("kc,ijc->ijk", tr.inverse_z, f).reshape(-1)

    def _decay(self, dt: float) -> Tensor:
        key = round(dt, 9)
        if key not in self.decay_cache:
            self.decay_cache[key] = torch.exp(self.spectrum * key)
            if len(self.decay_cache) > 256:
                self.decay_cache.popitem(last=False)
        return self.decay_cache[key]

    def _segcell(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor,
                features: Tensor | None = None) -> Tensor:
        """One segment's SegCell field ``[N]`` (dimensionless, before ``T_scale``)."""
        return self.model.segcell(kind, theta, p, index, features).view(-1)

    def _finished_modes(self, n: int) -> Tensor:
        while len(self.modes) <= n:
            i = len(self.modes)
            part = slice(i, i + 1)
            field = self._segcell(self.kind[part], self.theta[part], self.p[part], self.index[part])
            self.modes.append(self._to_modes(field))
        return self.modes[n]

    # -- the field ------------------------------------------------------------------

    @torch.no_grad()
    def field(self, time: float) -> Tensor:
        """``[nx*ny*nz]`` temperature in K at ``time`` on the model's grid."""
        key = round(float(time), 9)
        if key in self.fields:
            self.fields.move_to_end(key)
            return self.fields[key]

        finished = int(np.searchsorted(self.ends, time + TIME_TOLERANCE, side="right"))
        if self.state is not None and time >= self.state[0]:
            t0, done, running = self.state
            running = running * self._decay(time - t0)
        else:
            done, running = 0, torch.zeros_like(self.spectrum)
        for n in range(done, finished):
            running = running + self._decay(max(time - self.ends[n], 0.0)) * self._finished_modes(n)
        self.state = (float(time), finished, running)
        total = self._from_modes(running) if finished else torch.zeros(self.nodes, device=self.device)

        # The move in progress, if the query falls inside one.
        k = int(np.searchsorted(self.path.t_nodes, time - TIME_TOLERANCE, side="right")) - 1
        if 0 <= k < len(self.path.on) and self.path.t_nodes[k + 1] > time + TIME_TOLERANCE \
                and self.path.t_nodes[k] < time - TIME_TOLERANCE:
            kind, theta, lit, _ = segments_at(self.path, float(time), self.samples, self.norm,
                                              self.power)
            kind, theta, lit = kind[-1:], theta[-1:], lit[-1:]
            kind_t, theta_t = self._tensor(kind, torch.long), self._tensor(theta)
            if self.current is None or self.current[0] != k:
                self.current = (k, self.model.segcell.local_factors(kind_t, theta_t))
            index = self._tensor(heating_times(kind, theta, self.norm) / self.model.snapshot_dt)
            total = total + self._segcell(kind_t, theta_t, self._tensor(lit) / self.max_power,
                                         index, self.current[1])

        result = self.model.temperature_offset + self.model.temperature_scale * total
        self.fields[key] = result
        if len(self.fields) > self.field_cache:
            self.fields.popitem(last=False)
        return result

    # -- the contract ------------------------------------------------------------------

    @torch.no_grad()
    def predict_at(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=5, name="predict_at")
        out = torch.empty(inputs.size(0), 1, device=self.device, dtype=self.dtype)
        lower, upper = self.bounds[:3, 0], self.bounds[:3, 1]
        times, groups = torch.unique(inputs[:, 3], return_inverse=True)
        for g, time in enumerate(times.tolist()):
            rows = groups == g
            volume = self.field(time).view(*self.model.grid_shape).permute(2, 1, 0)[None, None]
            where = 2.0 * (inputs[rows, 0:3] - lower) / (upper - lower) - 1.0
            out[rows] = F.grid_sample(volume, where.view(1, -1, 1, 1, 3), mode="bilinear",
                                      align_corners=True).view(-1, 1)
        return out

    @torch.no_grad()
    def predict_of(self, inputs: ArrayLike) -> Tensor:
        """On the model's own grid the fields are returned as they are, no interpolation."""
        inputs = self._as_tensor(inputs, columns=2, name="predict_of")
        nx, ny, nz = self.model.grid_shape
        if tuple(self.shape) != (nz, ny, nx):
            return super().predict_of(inputs)
        return torch.stack([self.field(float(t)).view(nx, ny, nz).permute(2, 1, 0)
                            for t in inputs[:, 0].tolist()]).unsqueeze(1)


def build_agent(checkpoint: Path, toolpath: Path | Toolpath, power: Path | PowerSchedule | float,
                shape: tuple[int, int, int] | None = None,
                device: torch.device | str | None = None) -> SegNetAgent:
    """Rebuild SegNet and fix it to one toolpath and one power history (schedule file or watts)."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    payload = load_checkpoint(checkpoint, map_location=device)
    model = SegNet(**payload["architecture"])
    model.load_state_dict(payload["model"])
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    if isinstance(power, (str, Path)):
        power = PowerSchedule.from_dict(json.loads(Path(power).read_text()))
    model.segment_chunk = min(model.segment_chunk, 8)
    return SegNetAgent(model, path, power, float(payload["max_power"]), payload["bounds"],
                      shape=tuple(shape or payload["field_shape"]), device=device)
