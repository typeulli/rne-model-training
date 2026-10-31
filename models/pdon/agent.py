"""PDoN behind the shared agent contract, with what a fixed path and power history allow cached.

An agent is the trained network *at* one toolpath and one power history. Then:

``branch``      ``branch_net`` of ``(x_l, y_l, P_delivered)`` at the sensors is the same
                for every query, so it is evaluated once and kept as one vector ``b``.
``first layer`` The trunk's first layer is affine in ``(x, y, z, t)``, so on the grid
                its ``(x, y, z)`` part is one fixed ``[N, width]`` table; a snapshot
                only adds ``t`` times a column. The grid is never rebuilt per time.
``batching``    Requested times are answered ``time_chunk`` at a time through the
                remaining layers in one pass, activations updated in place.

Queries off the grid (``predict_at``) go through the full trunk per point, with
the cached ``b``. The ``P`` column of ``predict_at``'s input is ignored: the power
comes from the agent's schedule.

    from models.pdon.agent import build_agent
    agent = build_agent(checkpoint, toolpath="data/train_varP_snap0.1/raster_s6/toolpath.json",
                        power="data/train_varP_snap0.1/raster_s6/power.json")
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from agent import ArrayLike, BaseAgent
from utils import load_checkpoint, resolve_device

from .._pathdon import PathDeepONet, Toolpath
from .._varpower import PowerSchedule
from .train import power_branch


class PDoNAgent(BaseAgent):
    def __init__(self, model: PathDeepONet, path: Toolpath, power: PowerSchedule | float,
                 sensors: np.ndarray, bounds: Tensor, shape: tuple[int, int, int],
                 device: torch.device | str = "cpu", time_chunk: int = 8) -> None:
        dtype = next(model.parameters()).dtype
        super().__init__(bounds, shape=shape, device=device, dtype=dtype)
        if model.gate is not None:
            raise ValueError("PDoNAgent is for the ungated pdon network")
        self.model = model.to(self.device).eval()
        self.path = path
        schedule = power if callable(power) else PowerSchedule([0.0], [0.0], [0.0], p_min=float(power),
                                                                  p_max=float(power))
        self.time_chunk = time_chunk
        with torch.no_grad():
            branch = torch.as_tensor(power_branch(path, schedule, np.asarray(sensors)),
                                     device=self.device, dtype=dtype)[None]
            self.b = model.branch_net((branch - model.branch_mean) / model.branch_scale)[0]

            first = model.trunk_net[0]
            assert isinstance(first, nn.Linear) and first.in_features == 4
            self.rest = list(model.trunk_net)[1:]
            # the grid in (D, H, W) = (z, y, x) order, as predict_of returns it
            xyz = self.grid  # [D*H*W, 3] SI
            mean, scale = model.coord_mean[0], model.coord_scale[0]
            self.space = ((xyz - mean[:3]) / scale[:3]) @ first.weight[:, :3].T + first.bias
            self.t_column = first.weight[:, 3] / scale[3]
            self.t_offset = mean[3]

    def _finish(self, h: Tensor) -> Tensor:
        for layer in self.rest:
            h = h.tanh_() if isinstance(layer, nn.Tanh) else layer(h)
        m = self.model
        return m.temperature_offset + m.temperature_scale * (h @ self.b + m.bias)

    @torch.no_grad()
    def fields_at(self, times) -> Tensor:
        """``[T, D*H*W]`` temperature in K on the agent's grid."""
        times = torch.as_tensor(np.asarray(times, dtype=float), device=self.device, dtype=self.dtype)
        out = []
        for start in range(0, times.numel(), self.time_chunk):
            t = times[start : start + self.time_chunk]
            h = self.space[None] + (t - self.t_offset)[:, None, None] * self.t_column[None, None]
            out.append(self._finish(h))
        return torch.cat(out)

    @torch.no_grad()
    def predict_of(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=2, name="predict_of")
        depth, height, width = self.shape
        return self.fields_at(inputs[:, 0].cpu().numpy()).view(-1, 1, depth, height, width)

    @torch.no_grad()
    def predict_at(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=5, name="predict_at")
        m = self.model
        out = []
        for start in range(0, inputs.size(0), self.chunk):
            coords = inputs[start : start + self.chunk, 0:4]
            h = m.trunk_net[0]((coords - m.coord_mean) / m.coord_scale)
            out.append(self._finish(h)[:, None])
        return torch.cat(out)


def build_agent(checkpoint: Path, toolpath: Path | Toolpath, power: Path | PowerSchedule | float,
                shape: tuple[int, int, int] | None = None,
                device: torch.device | str | None = None) -> PDoNAgent:
    """Rebuild PDoN and fix it to one toolpath and one power history (schedule file or watts)."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    payload = load_checkpoint(checkpoint, map_location=device)
    model = PathDeepONet(**payload["architecture"])
    model.load_state_dict(payload["model"])
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    if isinstance(power, (str, Path)):
        power = PowerSchedule.from_dict(json.loads(Path(power).read_text()))
    return PDoNAgent(model, path, power, np.asarray(payload["sensors"]), payload["bounds"],
                     shape=tuple(shape or payload["field_shape"]), device=device)
