"""The blended field of a whole :class:`~models._arcseg.moves.MovePath`: the pair's agent, arcs included.

:class:`~models.pksegnet.agent.PkSegNetAgent`'s sum -- every finished segment's blended
field built once and carried in mode space, the move in progress made at each asked
time -- over the segments of :func:`models._arcseg.moves.segments_at` instead of a
polyline's. The move in progress may be straight or an arc, so its field is made by the
cell's own ``codes`` and ``field`` rather than the straight-only shortcut of
:class:`~models.segnet.fast_agent.FastSegNetAgent`; the numbers are the same to
rounding. ``fields_at``, ``predict_at`` and ``predict_of`` are that agent's.

    base, patch, info = load_pair(ceded_ckpt, patch_ckpt, device, arc=finetuned_ckpt)
    agent = ArcPairAgent(base, patch, MovePath.load(run / "arcpath.json"), schedule, info, device)
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from agent import BaseAgent
from utils import load_checkpoint

from ..pksegnet.agent import SHARED
from ..pksegnet.model import PkSegNet
from ..segnet.fast_agent import FastSegNetAgent
from ..segnet.model import SegNet
from ..sdon.segments import STRAIGHT, TIME_TOLERANCE, Normalisation
from .model import add_arc, arc_window_weight, load_arc_state
from .moves import ARC, KAPPA_SCALE, THETA_WIDTH, MovePath, heating_times, segments_at

# The pair the fine-tuning starts from: the final SegNet (ceded base) and its PkSegNet patch.
FINAL_RUN = "varP-early-ceded-edge-offgrid-joint-pinn1e-5-weier32-free-20261029-141915"


def load_pair(ceded: Path, patch: Path, device: torch.device, arc: Path | None = None
              ) -> tuple[SegNet, PkSegNet, dict]:
    """The pair, read only, made arc-aware; with ``arc`` (a fine-tuning checkpoint) its arc weights loaded.

    Returns ``(base, patch, info)``, ``info`` holding what an agent needs: ``max_power``,
    ``bounds`` and ``field_shape``.
    """
    base_payload = load_checkpoint(ceded, map_location=device)
    patch_payload = load_checkpoint(patch, map_location=device)
    a, b = base_payload["architecture"], patch_payload["architecture"]
    for key in SHARED:
        if a.get(key) != b.get(key):
            raise ValueError(f"base and patch differ in {key}: {a.get(key)} vs {b.get(key)}")
    base = SegNet(**a).to(device)
    base.load_state_dict(base_payload["model"])
    pk = PkSegNet(**b).to(device)
    pk.load_state_dict(patch_payload["model"])
    add_arc(base)
    add_arc(pk)
    if arc is not None:
        state = torch.load(arc, map_location="cpu", weights_only=False)
        load_arc_state(base, state["base"])
        load_arc_state(pk, state["patch"])
    info = {"max_power": float(base_payload["max_power"]), "bounds": base_payload["bounds"],
            "field_shape": tuple(base_payload["field_shape"])}
    return base.eval(), pk.eval(), info


class ArcPairAgent(FastSegNetAgent):
    """The blend of an arc-aware base and patch, fixed to one move path and one power history."""

    def __init__(self, model: SegNet, patch: PkSegNet, path: MovePath, power, info: dict,
                 device: torch.device | str = "cpu", time_chunk: int = 8, field_cache: int = 256) -> None:
        dtype = next(model.parameters()).dtype
        BaseAgent.__init__(self, info["bounds"], shape=tuple(info["field_shape"]), device=device,
                           dtype=dtype)
        self.model = model.to(self.device).eval()
        self.patch_model = patch.to(self.device).eval()
        self.band = patch.band
        self.path = path
        self.power = power if callable(power) else (lambda t, p=float(power): np.full_like(np.asarray(t, float), p))
        self.max_power = float(info["max_power"])
        self.norm = Normalisation.from_dict(model.normalisation)
        self.samples = model.power_samples
        self.grid_shape = tuple(model.grid_shape)
        self.nodes = int(np.prod(self.grid_shape))
        self.time_chunk = time_chunk
        tr = model.transition
        self.spectrum = tr.spectrum * tr.diffusivity

        # Every segment, finished, into mode space once.
        kind, theta, lit, _, self.ends = segments_at(path, path.duration + 1.0, self.samples, self.norm,
                                                     self.power, with_ends=True)
        with torch.no_grad():
            fields = [self._segment_fields(self._t(kind[i:i + 8], torch.long), self._t(theta[i:i + 8]),
                                           self._t(lit[i:i + 8]) / self.max_power,
                                           self._t(heating_times(kind[i:i + 8], theta[i:i + 8], self.norm)
                                                   / model.snapshot_dt))
                      for i in range(0, len(kind), 8)]
            self.modes = self._to_modes(torch.cat(fields))

        # Each move's theta row with nothing travelled yet; only `travelled` changes along it.
        (cx, cy), (hx, hy) = self.norm.centre_mm, self.norm.half_mm
        self.theta_start = np.array([[(m.x0 - cx) / hx, (m.y0 - cy) / hy, m.c, m.s, 0.0,
                                      m.speed / self.norm.max_speed, float(m.on), m.kappa * KAPPA_SCALE]
                                     for m in path.moves]).reshape(-1, THETA_WIDTH)
        self.kind_of = np.array([ARC if m.is_arc else STRAIGHT for m in path.moves], dtype=np.int64)
        self.decay_cache: dict[float, Tensor] = {}
        self.fields: OrderedDict[float, Tensor] = OrderedDict()
        self.field_cache = field_cache

    def _blend(self, base: Tensor, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        """``base + w (patch - base)`` for these segments' dimensionless fields ``[S, N]``."""
        cell = self.model.segcell
        weight = arc_window_weight(kind, theta, self.model.normalisation, cell.grid_x, cell.grid_y,
                                   self.grid_shape[2], self.band)
        rows = torch.nonzero(weight.amax(1) > 0).squeeze(1)
        if rows.numel() == 0:
            return base
        patch = self.patch_model.segcell(kind[rows], theta[rows], p[rows], index[rows])
        out = base.clone()
        out[rows] = base[rows] + weight[rows] * (patch - base[rows])
        return out

    def _segment_fields(self, kind: Tensor, theta: Tensor, p: Tensor, index: Tensor) -> Tensor:
        cell = self.model.segcell
        return self._blend(cell.field(kind, theta, *cell.codes(kind, theta, p, index)), kind, theta, p, index)

    def _compute(self, times: np.ndarray) -> Tensor:
        """``[T, N]`` in K for increasing ``times``."""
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

        live = [path.live(float(t)) for t in times]
        rows = np.array([i for i, k in enumerate(live) if k is not None], dtype=np.int64)
        if rows.size:
            seg = np.array([live[i] for i in rows], dtype=np.int64)
            t0 = path.t_nodes[seg]
            tau = times[rows] - t0
            theta = self.theta_start[seg].copy()
            theta[:, 4] = path.speed[seg] * tau / self.norm.length_mm
            instants = t0[:, None] + tau[:, None] * np.linspace(0.0, 1.0, self.samples)[None]
            p = np.asarray(self.power(instants), dtype=float) * path.on[seg][:, None] / self.max_power
            kind_t = self._t(self.kind_of[seg], torch.long)
            total[torch.as_tensor(rows, device=self.device)] += self._segment_fields(
                kind_t, self._t(theta), self._t(p), self._t(tau / m.snapshot_dt))
        return m.temperature_offset + m.temperature_scale * total

