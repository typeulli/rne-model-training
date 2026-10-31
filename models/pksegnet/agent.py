"""PkSegNet behind the shared agent contract: a ceded SegNet and its patch, blended per segment.

Every segment's field is put together before the heat semigroup sees it::

    F = F_base + w (F_patch - F_base)

with ``w`` from :func:`models._segwindow.window_weight` -- 1 near the segment's
beam, 0 beyond the band, a smoothstep across it -- so the transition carries one
complete field per segment, finished or in progress, as SegNet's does. Only a lit
straight move has a window; the patch is not run for anything else.

Built on :class:`~models.segnet.fast_agent.FastSegNetAgent` (all requested times at
once), overriding the two places a segment's field is made: the finished
segments' fields, built once, and the move in progress at each time.

    from models.pksegnet.agent import build_agent
    agent = build_agent(ceded_ckpt, patch_ckpt, run / "toolpath.json", run / "power.json")
    fields = agent.fields_at(times)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from utils import load_checkpoint, resolve_device

from .._pathdon import Toolpath
from .._segwindow import window_weight
from .._varpower import PowerSchedule
from ..sdon.segments import STRAIGHT, TIME_TOLERANCE
from ..segnet.fast_agent import FastSegNetAgent
from ..segnet.model import SegNet
from .model import PkSegNet

MODEL_NAME = "pksegnet"

# What the base and the patch must agree on for their fields to be mixed node by node.
SHARED = ("grid_shape", "spacing", "steps", "diffusivity", "power_samples", "normalisation",
          "snapshot_dt", "temperature_offset", "temperature_scale", "bottom")


class PkSegNetAgent(FastSegNetAgent):
    def __init__(self, model: SegNet, patch: PkSegNet, path: Toolpath, power, max_power: float,
                 bounds: Tensor, shape: tuple[int, int, int], device: torch.device | str = "cpu",
                 **kwargs) -> None:
        # Set first: the base class builds every finished segment's field, through
        # `_segment_fields`, inside its own __init__.
        self.patch_model = patch.to(torch.device(device)).eval()
        self.band = patch.band
        super().__init__(model, path, power, max_power, bounds, shape, device=device, **kwargs)

    def _blend(self, base: Tensor, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        """``base + w (patch - base)`` for these segments' dimensionless fields ``[S, N]``."""
        cell = self.model.segcell
        weight = window_weight(kind, theta, self.model.normalisation, cell.grid_x, cell.grid_y,
                               self.grid_shape[2], self.band)
        rows = torch.nonzero(weight.amax(1) > 0).squeeze(1)
        if rows.numel() == 0:
            return base
        patch = self.patch_model.segcell(kind[rows], theta[rows], p[rows], index[rows])
        out = base.clone()
        out[rows] = base[rows] + weight[rows] * (patch - base[rows])
        return out

    def _segment_fields(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        return self._blend(super()._segment_fields(kind, theta, p, index), kind, theta, p, index)

    def _compute(self, times: np.ndarray) -> Tensor:
        """``[T, N]`` in K for increasing ``times``; the base class's, with the move in progress blended."""
        m, path = self.model, self.path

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
                field = self._trunk(self.features[1], gamma[g], beta[g], branch[g], theta_t[g])
                kind_g = torch.full((len(group),), STRAIGHT, device=self.device, dtype=torch.long)
                total[torch.as_tensor(rows[group], device=self.device)] += self._blend(
                    field, kind_g, theta_t[g], p_t[g], index_t[g])
        return m.temperature_offset + m.temperature_scale * total


def build_agent(ceded: Path, patch: Path, toolpath: Path | Toolpath,
                power: Path | PowerSchedule | float, shape: tuple[int, int, int] | None = None,
                device: torch.device | str | None = None) -> PkSegNetAgent:
    """A ceded SegNet and a PkSegNet fixed to one toolpath and power history, checked to fit together."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    base_payload = load_checkpoint(ceded, map_location=device)
    patch_payload = load_checkpoint(patch, map_location=device)
    if base_payload.get("region") != "ceded":
        raise ValueError(f"{Path(ceded).name} is not a ceded SegNet; train it with --cede-band")
    if patch_payload.get("region") != "patch":
        raise ValueError(f"{Path(patch).name} is not a PkSegNet patch")
    if not np.allclose(base_payload["band"], patch_payload["band"], rtol=0.0, atol=1e-12):
        raise ValueError(f"the base ceded the band {base_payload['band']} m but the patch covers "
                         f"{patch_payload['band']} m; they must match")
    a, b = base_payload["architecture"], patch_payload["architecture"]
    for key in SHARED:
        if a.get(key) != b.get(key):
            raise ValueError(f"base and patch differ in {key}: {a.get(key)} vs {b.get(key)}")
    if float(base_payload["max_power"]) != float(patch_payload["max_power"]):
        raise ValueError("base and patch scale the power by different max_power")

    model = SegNet(**a)
    model.load_state_dict(base_payload["model"])
    pk = PkSegNet(**b)
    pk.load_state_dict(patch_payload["model"])
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    if isinstance(power, (str, Path)):
        power = PowerSchedule.from_dict(json.loads(Path(power).read_text()))
    return PkSegNetAgent(model, pk, path, power, float(base_payload["max_power"]),
                         base_payload["bounds"], shape=tuple(shape or base_payload["field_shape"]),
                         device=device)
