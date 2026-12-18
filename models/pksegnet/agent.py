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
import weakref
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


# CUDA graphs captured by :meth:`PkSegNetAgent._replay`, per base model and shared by
# every agent built on the same pair of model objects: they read only the two models'
# weights, so another path reuses them. They go with the model.
_GRAPHS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# One warm-up stream per device: cuBLAS keeps a workspace for every stream it meets.
_WARMUP: dict[str, torch.cuda.Stream] = {}


class PkSegNetAgent(FastSegNetAgent):
    def __init__(self, model: SegNet, patch: PkSegNet, path: Toolpath, power, max_power: float,
                 bounds: Tensor, shape: tuple[int, int, int], device: torch.device | str = "cpu",
                 graphs: bool = True, **kwargs) -> None:
        # Set first: the base class builds every finished segment's field, through
        # `_segment_fields`, inside its own __init__.
        self.patch_model = patch.to(torch.device(device)).eval()
        self.band = patch.band
        self.graphs = graphs and torch.device(device).type == "cuda"
        super().__init__(model, path, power, max_power, bounds, shape, device=device, **kwargs)

        # The finished segments' sum at each end, in mode space: row n holds the first
        # n segments, each decayed to the n-th end, so the sum at any later time is
        # one decay of one row.
        with torch.no_grad():
            sums = [torch.zeros_like(self.spectrum)]
            for n in range(len(self.ends)):
                gap = self.ends[n] - self.ends[n - 1] if n else 0.0
                sums.append(sums[-1] * self._decay(gap) + self.modes[n])
            self.cumulative = torch.stack(sums)  # [S + 1, nx, ny, mz]

    def _replay(self, name: str, fn, *inputs: Tensor) -> Tensor:
        """``fn(*inputs)``; on a GPU, outside autograd, replayed from a CUDA graph captured
        the first time these shapes are asked, so its few hundred small kernels go in one launch."""
        if not self.graphs or torch.is_grad_enabled():  # a graph carries no gradient
            return fn(*inputs)
        graphs = _GRAPHS.setdefault(self.model, {})
        key = (name, str(self.device), tuple((tuple(t.shape), t.dtype) for t in inputs))
        if key not in graphs or graphs[key][3]() is not self.patch_model:
            static = [t.clone() for t in inputs]
            if str(self.device) not in _WARMUP:
                _WARMUP[str(self.device)] = torch.cuda.Stream(self.device)
            side = _WARMUP[str(self.device)]
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    fn(*static)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn(*static)
            graphs[key] = (graph, static, out, weakref.ref(self.patch_model))
        graph, static, out, _ = graphs[key]
        for buffer, value in zip(static, inputs):
            buffer.copy_(value)
        graph.replay()
        return out.clone()

    def _blend(self, base: Tensor, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        """``base + w (patch - base)`` for these segments' dimensionless fields ``[S, N]``.

        The patch is made on each segment's box only (:meth:`PkSegCell.box_origin`),
        which holds every node with ``w > 0``; everywhere else the field is ``base``.
        """
        cell, patch = self.model.segcell, self.patch_model
        pcell = patch.segcell
        ix0, iy0 = pcell.box_origin(kind, theta)
        weight = patch.crop_box(window_weight(kind, theta, self.model.normalisation, cell.grid_x,
                                              cell.grid_y, self.grid_shape[2], self.band), ix0, iy0)
        field = pcell.field(kind, theta, *pcell.codes(kind, theta, p, index),
                            pcell.box_factors(kind, theta, ix0, iy0), pcell.box_gate(kind, theta, ix0, iy0),
                            pcell.box_gaussians(kind, theta, ix0, iy0))
        box = patch.crop_box(base, ix0, iy0)
        mixed = torch.where(weight > 0, box + weight * (field - box), box)

        nx, ny, nz = self.grid_shape
        width = pcell.box_width
        steps = torch.arange(width, device=base.device)
        rows = torch.arange(base.size(0), device=base.device)[:, None, None]
        out = base.clone()
        out.view(-1, nx, ny, nz)[rows, (ix0[:, None] + steps)[:, :, None],
                                 (iy0[:, None] + steps)[:, None, :]] = mixed.view(-1, width, width, nz)
        return out

    def _finished_cell(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        cell = self.model.segcell
        return self._blend(cell.field(kind, theta, *cell.codes(kind, theta, p, index)), kind, theta, p, index)

    def _segment_fields(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        rows = kind.numel()
        pad = (-rows) % 8 if self.graphs else 0  # the base class asks 8 at a time: one graph
        if pad:
            kind, theta, p, index = (torch.cat([t, t[:1].expand(pad, *t.shape[1:])])
                                     for t in (kind, theta, p, index))
        return self._replay("finished", self._finished_cell, kind, theta, p, index)[:rows]

    def _live_cell(self, theta: Tensor, p: Tensor, index: Tensor, live: Tensor) -> Tensor:
        """``[B, N]``: the straight move in progress at each row, blended; 0 on a row with none."""
        cell = self.model.segcell
        kind = torch.full((theta.size(0),), STRAIGHT, device=theta.device, dtype=torch.long)
        gamma, beta, branch = self._straight_codes(theta, p, index)
        field = self._blend(cell.field(kind, theta, gamma, beta, branch, cell.local_factors(kind, theta)),
                            kind, theta, p, index)
        return torch.where(live[:, None] > 0.5, field, torch.zeros_like(field))

    def _finished(self, times: np.ndarray) -> Tensor:
        """``[T, N]``: the finished segments' sum at each time, dimensionless."""
        count = np.searchsorted(self.ends, times + TIME_TOLERANCE, side="right")
        since = np.where(count > 0, times - self.ends[np.maximum(count - 1, 0)], 0.0).clip(min=0.0)
        decay = torch.exp(self.spectrum * self._t(since)[:, None, None, None])
        return self._from_modes(decay * self.cumulative[self._t(count, torch.long)])

    def _compute(self, times: np.ndarray) -> Tensor:
        """``[T, N]`` in K for increasing ``times``; the move in progress blended."""
        m, path = self.model, self.path
        total = self._finished(times)

        k = np.searchsorted(path.t_nodes, times - TIME_TOLERANCE, side="right") - 1
        live = (k >= 0) & (k < len(path.on))
        live &= np.where(live, path.t_nodes[np.clip(k + 1, 0, len(path.t_nodes) - 1)] > times + TIME_TOLERANCE, False)
        live &= np.where(live, path.t_nodes[np.clip(k, 0, len(path.t_nodes) - 1)] < times - TIME_TOLERANCE, False)
        if live.any():
            # Every row is given a move -- a time with none borrows the first live
            # one's and is masked out -- so the work has one shape for any times.
            count = len(times)
            size = count if not self.graphs or count == 1 else max(count, self.time_chunk)
            source = np.where(live, np.arange(count), np.flatnonzero(live)[0])
            source = np.concatenate([source, np.full(size - count, source[0])])
            seg = k[source]
            t0 = path.t_nodes[seg]
            tau = times[source] - t0
            theta = self.theta_start[seg].copy()
            theta[:, 4] = path.speed[seg] * tau / self.norm.length_mm
            instants = t0[:, None] + tau[:, None] * np.linspace(0.0, 1.0, self.samples)[None]
            p = np.asarray(self.power(instants), dtype=float) * path.on[seg][:, None] / self.max_power
            mask = np.concatenate([live, np.zeros(size - count, dtype=bool)])
            total = total + self._replay("live", self._live_cell, self._t(theta), self._t(p),
                                         self._t(tau / m.snapshot_dt), self._t(mask))[:count]
        return m.temperature_offset + m.temperature_scale * total


# The pairs `build_agent` has loaded, by checkpoint files and device: a script that builds
# an agent per path gets the same two model objects every time, and with them the CUDA
# graphs captured for them (`_GRAPHS`), instead of loading and capturing again. A
# checkpoint rewritten since (another modification time) is loaded again.
_PAIRS: dict[tuple, tuple] = {}


def build_agent(ceded: Path, patch: Path, toolpath: Path | Toolpath,
                power: Path | PowerSchedule | float, shape: tuple[int, int, int] | None = None,
                device: torch.device | str | None = None) -> PkSegNetAgent:
    """A ceded SegNet and a PkSegNet fixed to one toolpath and power history, checked to fit together.

    Agents built on the same two checkpoints share the loaded models: don't change their weights."""
    device = resolve_device(device) if not isinstance(device, torch.device) else device
    files = tuple(Path(f).resolve() for f in (ceded, patch))
    key, stamp = (files, str(device)), tuple(f.stat().st_mtime_ns for f in files)
    if key not in _PAIRS or _PAIRS[key][0] != stamp:
        _PAIRS[key] = (stamp, *_load_pair(ceded, patch, device))
    _, model, pk, max_power, bounds, field_shape = _PAIRS[key]
    path = toolpath if isinstance(toolpath, Toolpath) else Toolpath.load(Path(toolpath))
    if isinstance(power, (str, Path)):
        power = PowerSchedule.from_dict(json.loads(Path(power).read_text()))
    return PkSegNetAgent(model, pk, path, power, max_power, bounds, shape=tuple(shape or field_shape),
                         device=device)


def _load_pair(ceded: Path, patch: Path, device: torch.device) -> tuple:
    """``(model, pk, max_power, bounds, field_shape)`` from the two checkpoints, checked to fit together."""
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
    return model, pk, float(base_payload["max_power"]), base_payload["bounds"], base_payload["field_shape"]
