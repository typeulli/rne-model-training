"""The arc corpus as the fine-tuning reads it, and the solver-step residual on its runs.

:class:`ArcRuns` is :class:`models.sdon_seg.train.SegmentRuns` for ``data/curve/train_arc``
(``scripts/curve/make_curve_dataset.py arcs``): every stored snapshot of every run -- the
0.1 s, early, off-grid and end ones, all in one ``T_float32.npy`` -- as one ``ARC`` row,
the fields memory-mapped and sent a batch at a time. Runs are held out whole, chosen as
``SegmentRuns`` chooses them.

:class:`ArcSolverResidual` is :class:`models._segresidual.SolverResidual` on those runs:
the solver steps the polyline it was given (``toolpath.json``), the model reads the
run's arc (``arcpath.json``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .._segresidual import SolverResidual
from .._varpower import PowerSchedule
from ..sdon.segments import Normalisation
from .moves import ARC, THETA_WIDTH, MovePath, heating_times, segments_at


class ArcRuns:
    """Every snapshot of every single-arc run; ``inputs`` and ``batch`` as ``SegmentRuns`` gives them."""

    storage = "disk"  # the fields stay memory-mapped, as models.sdon_seg.train.Prefetch reads them

    def __init__(self, directory: Path, samples: int, norm: Normalisation, max_power: float,
                 val_fraction: float, seed: int, device: torch.device, dtype: torch.dtype) -> None:
        runs = sorted(p for p in Path(directory).iterdir() if (p / "config.json").exists())
        if not runs:
            raise FileNotFoundError(f"no solver runs under {directory}")
        self.config = json.loads((runs[0] / "config.json").read_text())
        grid = self.config["grid"]
        self.shape = (grid["nx"], grid["ny"], grid["nz"])
        nodes = int(np.prod(self.shape))
        self.snap_dt = float(self.config["snap_dt_s"])
        self.device, self.dtype = device, dtype

        order = np.random.default_rng(seed).permutation(len(runs))
        held = set(order[: max(1, int(round(val_fraction * len(runs))))].tolist())

        self.fields: list[np.ndarray] = []
        rows_theta, rows_power, rows_tau, self.ref = [], [], [], []
        self.train_rows: list[int] = []
        self.val_rows: list[int] = []
        for r, run in enumerate(runs):
            config = json.loads((run / "config.json").read_text())
            for key in ("domain_mm", "snap_dt_s", "ele_size_mm", "dt_s", "material"):
                if config.get(key) != self.config.get(key):
                    raise ValueError(f"{run.name}: {key} differs from {runs[0].name}")
            moves = MovePath.load(run / "arcpath.json")
            schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
            times = np.load(run / "times.npy")
            field = np.load(run / "T_float32.npy", mmap_mode="r")
            if field.shape != (len(times), nodes):
                raise ValueError(f"{run.name}: fields are {field.shape}, expected {(len(times), nodes)}")
            self.fields.append(field)
            for k, time in enumerate(times):
                kind, theta, lit, _ = segments_at(moves, float(time), samples, norm, schedule)
                if len(kind) != 1 or kind[0] != ARC:
                    raise ValueError(f"{run.name} at {time} s is not one arc")
                index = len(self.ref)
                rows_theta.append(theta[0])
                rows_power.append(lit[0])
                rows_tau.append(heating_times(kind, theta, norm)[0])
                self.ref.append((r, k))
                (self.val_rows if r in held else self.train_rows).append(index)

        self.theta = torch.as_tensor(np.stack(rows_theta), device=device, dtype=dtype)
        self.power_profile = torch.as_tensor(np.stack(rows_power) / max_power, device=device, dtype=dtype)
        self.tau = torch.as_tensor(rows_tau, device=device, dtype=dtype)
        self.runs = runs
        self.held = held

    def inputs(self, index: Tensor) -> tuple:
        count = index.numel()
        return (
            torch.full((count,), ARC, device=self.device, dtype=torch.long),
            self.theta[index],
            self.power_profile[index],
            torch.zeros(count, device=self.device, dtype=self.dtype),
            torch.arange(count, device=self.device),
            self.tau[index] / self.snap_dt,
            count,
        )

    def batch(self, rows: list[int]) -> tuple[tuple, Tensor]:
        inputs = self.inputs(torch.as_tensor(rows, device=self.device))
        target = torch.as_tensor(np.stack([self.fields[r][k] for r, k in (self.ref[i] for i in rows)]),
                                 device=self.device).to(self.dtype)
        return inputs, target


class ArcSolverResidual(SolverResidual):
    """:class:`SolverResidual` drawing from single-arc runs: each draw's segments are one ``ARC`` row."""

    def __init__(self, runs, *args, **kwargs) -> None:
        super().__init__(runs, *args, **kwargs)
        self.moves = [MovePath.load(run / "arcpath.json") for run in runs]
        # pack() and packed_residual() (the --cuda-graph path) with an arc's 8 theta columns.
        rows = 2 * self.batch
        self.layout["theta"] = (rows, THETA_WIDTH)
        self.pack_size = sum(math.prod(shape) for shape in self.layout.values())
        self.kind = torch.full((rows,), ARC, device=self.device, dtype=torch.long)

    def _segment(self, run: int, time: float):
        kind, theta, lit, _ = segments_at(self.moves[run], time, self.samples, self.norm, self.levels[run])
        if len(kind) == 0:
            return None
        if len(kind) != 1 or kind[0] != ARC:
            raise ValueError(f"run {run} at {time} s is not one arc")
        return theta[0], lit[0] / self.max_power, heating_times(kind, theta, self.norm)[0] / self.snap_dt

    def draw(self) -> tuple:
        """:meth:`SolverResidual.draw` with the rows read as arcs."""
        kind, theta, power, owner, index, times = super().draw()
        return (torch.full_like(kind, ARC), theta, power, owner, index, times)
