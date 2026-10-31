"""SDoN behind the shared :class:`~agent.BaseAgent` inference contract.

SDoN predicts a whole grid at a time, so ``predict_at`` groups its queries by
``(t, P)``, predicts one grid per group and reads the queried points off it by
trilinear interpolation (exact on the nodes). As with ``don``, the toolpath is
not in the ``[B, 5]`` signature and is fixed when the agent is built.

    from models.sdon import build_agent
    agent = build_agent(checkpoint, toolpath="data/toolpath/spiral/toolpath.json")
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from agent import ArrayLike, BaseAgent
from utils import load_checkpoint, resolve_device

from .._pathdon import DEFAULT_TOOLPATH_DIR, Toolpath
from .model import SDoN
from .segments import Normalisation, heating_times, segments_at

MODEL_NAME = "sdon"


class SegmentAgent(BaseAgent):
    """One trained SDoN plus one toolpath."""

    def __init__(self, model: SDoN, path: Toolpath, max_power: float, bounds: Tensor,
                 shape: tuple[int, int, int], device: torch.device | str = "cpu") -> None:
        dtype = next(model.parameters()).dtype
        super().__init__(bounds, shape=shape, device=device, dtype=dtype)
        self.model = model.to(self.device).eval()
        self.path = path
        self.max_power = float(max_power)
        self.norm = Normalisation.from_dict(model.normalisation)

    @torch.no_grad()
    def grid_at(self, time: float, power: float) -> Tensor:
        """``[nx, ny, nz]`` temperature in K on the training grid."""
        kind, theta, lit, elapsed = segments_at(
            self.path, time, self.model.power_samples, self.norm
        )
        as_tensor = lambda a, dt=self.dtype: torch.as_tensor(a, device=self.device, dtype=dt)
        if self.model.time_mode == "segment":
            index = heating_times(kind, theta, self.norm) / self.model.snapshot_dt
        else:
            index = [time / self.model.snapshot_dt]
        field = self.model(
            as_tensor(kind, torch.long),
            as_tensor(theta),
            as_tensor(lit) * (power / self.max_power),
            as_tensor(elapsed),
            torch.zeros(len(kind), device=self.device, dtype=torch.long),
            as_tensor(index),
            1,
        )
        return field.view(*self.model.grid_shape)

    @torch.no_grad()
    def predict_at(self, inputs: ArrayLike) -> Tensor:
        inputs = self._as_tensor(inputs, columns=5, name="predict_at")
        out = torch.empty(inputs.size(0), 1, device=self.device, dtype=self.dtype)
        lower, upper = self.bounds[:3, 0], self.bounds[:3, 1]
        keys, groups = torch.unique(inputs[:, 3:5], dim=0, return_inverse=True)
        for g, (time, power) in enumerate(keys.tolist()):
            rows = groups == g
            # grid_sample wants [N, C, D, H, W] with D = z, H = y, W = x, and the
            # sample points as (x, y, z) in [-1, 1].
            volume = self.grid_at(time, power).permute(2, 1, 0)[None, None]
            where = 2.0 * (inputs[rows, 0:3] - lower) / (upper - lower) - 1.0
            sampled = F.grid_sample(volume, where.view(1, -1, 1, 1, 3),
                                    mode="bilinear", align_corners=True)
            out[rows] = sampled.view(-1, 1)
        return out


def build_agent(
    checkpoint: Path,
    toolpath: Path | Toolpath | None = None,
    shape: tuple[int, int, int] | None = None,
    device: torch.device | str | None = None,
) -> SegmentAgent:
    """Rebuild SDoN from the architecture stored alongside its weights."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    payload = load_checkpoint(checkpoint, map_location=device)
    if toolpath is None:
        toolpath = sorted(DEFAULT_TOOLPATH_DIR.iterdir())[0] / "toolpath.json"
        warnings.warn(
            f"{MODEL_NAME}: no toolpath given, defaulting to {toolpath.parent.name}; "
            f"pass toolpath= explicitly when comparing against a field.",
            stacklevel=2,
        )
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    model = SDoN(**payload["architecture"])
    model.load_state_dict(payload["model"])
    return SegmentAgent(
        model, path, float(payload["max_power"]), payload["bounds"],
        shape=tuple(shape or payload["field_shape"]), device=device,
    )
