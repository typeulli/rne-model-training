"""Train SDoN's SegCell on segments heated alone, then use it as the whole model.

Invoked through the top-level dispatcher::

    python train.py sdon_seg --iterations 140000
    python train.py sdon_seg --help

``sdon`` fits the *sum* -- every segment's SegCell output, carried forward by the
heat semigroup and added up -- against whole-path fields, and leaves the SegCell
free to split that sum among the segments however it likes. Here the SegCell is
fitted to the thing it is meant to be: the field one segment produces on its own
(``scripts/make_segment_dataset.py`` writes it -- random axis-aligned straight
segments at 175 W, heated from ambient, stored every 0.1 s). The whole-path model
is then the same sum as ``sdon``'s with this SegCell in it, and is scored on
``data/toolpath`` by ``scripts/compare_sdon_don.py``; it never sees a whole-path
field while training.

Two things the segment runs cannot show are added by construction, because the
physics answers them exactly: a straight move with the laser off, and a turn in
place, deposit no heat, so their field is ambient. Each step mixes
``--zero-samples`` of them -- random headings, positions and lengths -- in with
the real snapshots, so the SegCell has seen what it will be asked in the sum.

``E_t`` here is each segment's own heating time (``time_mode="segment"``), which
is what a segment heated alone depends on. The embedding tables start smooth
(``smooth_init``) unless ``--no-smooth-init``.

The runs may hold the power constant (``data/train_seg_175W_snap0.1``) or let it
drift (``data/train_seg_varP_snap0.1``, written by ``make_varP_dataset.py``,
recognised by the ``power.json`` in each run): then ``p`` is the delivered power
at the NP + 1 instants of the segment, read off the run's own schedule.

``--early-snapshots`` adds each run's ``data_varP_early.npz`` (``make_varP_dataset.py
early``): the snapshots inside its first 0.1 s, which the 0.1 s corpus never
stores, so a lit segment younger than one snapshot is seen lit and not only
through the no-heat samples. They are drawn like every other snapshot; ``E_t``
keeps its row per 0.1 s snapshot and reads them between its first two rows.

``--offgrid-snapshots`` adds each run's ``data_varP_offgrid.npz`` (``make_varP_dataset.py
offgrid``): snapshots between the later 0.1 s ones, since a move in a path starts at
any time and is asked for its field between them too. They are drawn like every
other snapshot, and ``E_t`` reads them between its rows the same way.

The transition's bottom face is ``--bottom``, ambient by default, as the solver
holds it (see :mod:`models.sdon.model`).

``--cede-band INNER OUTER`` (m) fits a base that ``models/pksegnet`` is blended
over: a lit segment's nodes nearer its beam than ``INNER`` are left out of the
loss, and the band out to ``OUTER``, where the two are mixed, is kept
(:mod:`models._segwindow`). The no-heat segments have no window and are fitted
whole. ``models/pksegnet`` runs this loop with ``patch=True``: ``--band INNER
OUTER`` is required and the loss sees only the nodes nearer the beam than
``OUTER``, with no no-heat segments, since the patch never answers for them; the
model is run only on the box of nodes about each beam that holds those
(:meth:`models.pksegnet.model.PkSegNet.box_fields`).
Either way the val RMSE that selects the checkpoint is over the same nodes.

``--gate {rosenthal,radial}`` multiplies each lit straight move's field by a fixed
envelope on its beam plus a learned floor, ``<b, t> * (g + p) + b_0``, as ``cjmlp``
and ``cimlp`` gate theirs (:mod:`models._seggate`): Rosenthal's travelling source or
the soft-cored ``sigma / r``, with the corpus's own constants. Base and patch alike;
dark moves and turns are left ungated. Without it, the default, the model is the
ungated one.

``--weier J`` reads each lit straight move out on ``J`` heat kernels, one per age bin
of its heat, instead of by the inner product (:mod:`models._segweier`): the branch
gives each kernel's weight from the binned power history, the trunk a correction to
it at each node, the two multiplied component by component, ``sum_j G_j w_j (1 +
s_j t_j) + b_0``. ``--latent-dim`` must be ``J``. Each step also fits the branch to
the weights ``scripts/make_weier_targets.py`` fitted to each snapshot
(``data_varP_weier.npz``), weighted by each bin's horizon energy and by
``--weier-weight`` (``loss/weier``; on the held-out snapshots, ``val/weier``). Base
and patch alike, dark moves and turns left as they are; not with ``--gate``.
``--weier-free`` has the branch give each weight as its ratio to the free-space one,
``W q (1 + MLP_w(q))``, started at 1, so the field starts as the free-space one; the
fit is still of the weights themselves, to the same targets.
``--weier-basis`` reads on the solver's own Green function instead (``"basis":
"discrete"``): whole-step age bins, each with a laser and a radiation kernel, the
radiation's shape ``weier_basis_shape.npz`` beside the runs and the targets each run's
``data_varP_weier_basis.npz`` (``scripts/make_weier_basis.py``), physics rather than a
fit, ``[2J]`` a snapshot. Both weights are ratios to ``W q``, the radiation's started
at each bin's ratio over the training snapshots, so the field starts at the physics
one. Not with ``--weier-free``, which it already is.
``--weier-rank R`` (with ``--weier-basis``) fixes the laser's weights at ``W q`` and
keeps the radiation's ratios to the top R directions ``P`` of the training snapshots'
``w^R* / w^L*`` (:func:`models._segweier.rank_basis`, found at setup and kept in the
checkpoint), their amplitudes ``P^T rho + (N b) (M t)`` from the SegNet's own branch
and trunk (:class:`models.segnet.model.SegCell`). No branch fit: ``--weier-weight``
is unused.

Selection is on whole segments held out of training (``--val-fraction`` of the
runs), never on ``data/toolpath``.

``--field-storage disk`` keeps the snapshots' fields off the device, for a corpus
too large to sit there whole. Each run's fields, in the order training reads them,
are written once to a float32 copy beside it (``T_float32.npy``, with ``_early``
and ``_offgrid`` in the name for the snapshots those flags add), rewritten when
older than the data or the wrong shape, and memory-mapped; each step sends only its batch to the
device. The values, and so the run, are the same as with the default ``device``.

``--cuda-graph`` records a training step once, as two CUDA graphs, and replays them,
so the host sends a handful of launches a step instead of every kernel -- what bounds
the step on a fast GPU. The val score is replayed the same way (:class:`GraphScore`).
It needs a CUDA device, Adam and a SegNet (``heated_alone``). The batches are the
ones the plain loop draws, in the same order; the numbers agree with it to rounding,
not bit for bit.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import DATA_ROOT, MM
from utils import (
    DEFAULT_LOG_DIR,
    BestCheckpoint,
    add_optimizer_args,
    build_optimizer,
    make_run_name,
    resolve_checkpoint_path,
    resolve_device,
    resolve_lr,
    resolve_run_dir,
    seed_everything,
)

from .. import _pathdon
from .._pathdon import ScaledMSELoss, Toolpath
from .._seggate import KINDS as GATE_KINDS
from .._seggate import gate_config
from .._segweier import BASIS_TARGET_FILE as WEIER_BASIS_FILE
from .._segweier import SHAPE_FILE as WEIER_SHAPE_FILE
from .._segweier import TARGET_FILE as WEIER_FILE
from .._segweier import discrete_config, is_discrete, load_shape, rank_basis, weier_config, weight_loss
from .._segwindow import window_weight
from .._varpower import PowerSchedule
from ..sdon.model import AMBIENT_TEMPERATURE, SDoN
from ..sdon.segments import (
    ROTATION,
    STRAIGHT,
    THETA_WIDTH,
    Normalisation,
    heating_times,
    segments_at,
)

MODEL_NAME = "sdon_seg"
DEFAULT_DATA_DIR = DATA_ROOT / "train_seg_175W_snap0.1"
EARLY_FILE = "data_varP_early.npz"
OFFGRID_FILE = "data_varP_offgrid.npz"


def disk_fields(run: Path, sources: list[Path], shape: tuple[int, int], name: str, build) -> np.ndarray:
    """``run``'s fields memory-mapped from their float32 copy ``name``, written by ``build()`` if stale."""
    cache = run / name
    fresh = (cache.exists() and cache.stat().st_mtime >= max(p.stat().st_mtime for p in sources)
             and np.load(cache, mmap_mode="r").shape == shape)
    if not fresh:
        field = build()
        if field.shape != shape or field.dtype != np.float32:
            raise ValueError(f"{run.name}: fields are {field.shape} {field.dtype}, expected {shape} float32")
        staging = cache.with_name(f"tmp_{cache.name}")
        np.save(staging, field)
        staging.replace(cache)
    return np.load(cache, mmap_mode="r")


class SegmentRuns:
    """Every snapshot of every single-segment run, on the device or memory-mapped from disk."""

    def __init__(self, directory: Path, samples: int, norm: Normalisation, max_power: float,
                 val_fraction: float, seed: int, device: torch.device, dtype: torch.dtype,
                 early: bool = False, storage: str = "device", offgrid: bool = False) -> None:
        runs = sorted(p for p in directory.iterdir() if (p / "config.json").exists())
        if not runs:
            raise FileNotFoundError(f"no solver runs under {directory}")
        self.config = json.loads((runs[0] / "config.json").read_text())
        # A constant-power corpus names its one power; a varying one names none
        # and carries a schedule per run instead.
        self.varying = (runs[0] / "power.json").exists()
        self.power = None if self.varying else float(self.config["powers_W"][0])
        self.snap_dt = float(self.config["snap_dt_s"])
        grid = self.config["grid"]
        self.shape = (grid["nx"], grid["ny"], grid["nz"])
        nodes = int(np.prod(self.shape))
        self.device, self.dtype = device, dtype
        self.storage = storage

        order = np.random.default_rng(seed).permutation(len(runs))
        held = set(order[: max(1, int(round(val_fraction * len(runs))))].tolist())

        self.fields: list[Tensor] = []
        # Each run's snapshot times, in the order of its fields (row (r, k) is at [r][k]).
        self.snapshot_times: list[np.ndarray] = []
        steps, self.early_snapshots, self.offgrid_snapshots = 0, 0, 0
        # The snapshots each flag adds: (file, the make_varP_dataset.py kind that writes it).
        added = [part for part, wanted in (((EARLY_FILE, "early"), early),
                                           ((OFFGRID_FILE, "offgrid"), offgrid)) if wanted]
        cache = "T_float32" + "".join(f"_{kind}" for _, kind in added) + ".npy"
        rows_theta, rows_lit, rows_tau, rows_ref = [], [], [], []
        self.train_rows: list[int] = []
        self.val_rows: list[int] = []
        for r, run in enumerate(runs):
            config = json.loads((run / "config.json").read_text())
            same = {key: config.get(key) == self.config.get(key)
                    for key in ("domain_mm", "snap_dt_s", "powers_W", "ele_size_mm")}
            same["grid"] = all(config["grid"][a] == grid[a] for a in ("nx", "ny", "nz"))
            for key, ok in same.items():
                if not ok:
                    raise ValueError(f"{run.name}: {key} differs from {runs[0].name}")
            path = Toolpath.load(run / "toolpath.json")
            schedule = (PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
                        if self.varying else None)
            name = "data_varP.npy" if self.varying else f"data_{int(self.power)}W.npy"
            data = np.load(run / name, mmap_mode="r")
            times = np.unique(data[:, 3])
            stored = len(times)
            # E_t has a row per stored snapshot; the early and off-grid ones fall between them.
            steps = max(steps, len(times))
            extras = []
            for file, kind in added:
                if not (run / file).exists():
                    raise FileNotFoundError(f"{run / file} missing: run "
                                            f"scripts/make_varP_dataset.py {kind} first")
                extras.append(np.load(run / file))
                count = len(extras[-1]["times"])
                if kind == "early":
                    self.early_snapshots += count
                else:
                    self.offgrid_snapshots += count
            if extras:
                times = np.concatenate([times, *(extra["times"] for extra in extras)])
                order = np.argsort(times, kind="stable")
                times = times[order]
            self.snapshot_times.append(times)
            if storage == "disk":
                def build() -> np.ndarray:
                    field = np.ascontiguousarray(data[:, 5], dtype=np.float32).reshape(stored, nodes)
                    return (np.concatenate([field, *(extra["T"] for extra in extras)])[order]
                            if extras else field)
                sources = [run / name] + [run / file for file, _ in added]
                self.fields.append(disk_fields(run, sources, (len(times), nodes), cache, build))
            else:
                field = torch.as_tensor(
                    np.ascontiguousarray(data[:, 5], dtype=np.float32), device=device
                ).to(dtype).view(stored, nodes)
                if extras:
                    field = torch.cat([field, *(torch.as_tensor(extra["T"], device=device).to(dtype)
                                                for extra in extras)])
                    field = field[torch.as_tensor(order, device=device)]
                self.fields.append(field)
            for k, time in enumerate(times):
                kind, theta, lit, _ = segments_at(path, float(time), samples, norm, schedule)
                if len(kind) == 0:
                    continue  # t = 0: nothing has happened, and the model says ambient
                if len(kind) != 1 or kind[0] != STRAIGHT:
                    raise ValueError(f"{run.name} at {time} s is not one straight segment")
                index = len(rows_ref)
                rows_theta.append(theta[0])
                # `lit` is the on-flag for a constant power, the power in W for a schedule.
                rows_lit.append(lit[0] * (1.0 if self.varying else self.power))
                rows_tau.append(heating_times(kind, theta, norm)[0])
                rows_ref.append((r, k))
                (self.val_rows if r in held else self.train_rows).append(index)
            print(f"[data] {run.name}  {path.length[0]:4.1f} mm  {len(times):2d} snapshots"
                  f"{'   (val)' if r in held else ''}")

        self.theta = torch.as_tensor(np.stack(rows_theta), device=device, dtype=dtype)
        self.power_profile = torch.as_tensor(
            np.stack(rows_lit) / max_power, device=device, dtype=dtype)
        self.power_range = (float(self.power_profile.max()) if self.power is not None
                            else float(self.config["power_schedule"]["p_min_W"]) / max_power,
                            float(self.power_profile.max()) if self.power is not None
                            else float(self.config["power_schedule"]["p_max_W"]) / max_power)
        self.tau = torch.as_tensor(rows_tau, device=device, dtype=dtype)
        self.ref = rows_ref
        self.steps = steps
        self.max_rise = max(float(f.max()) for f in self.fields) - AMBIENT_TEMPERATURE
        self.runs = runs
        self.held = held

    def load_weier(self, weier: dict) -> dict:
        """Each snapshot row's fitted weights and horizon energies, ``weier_target`` / ``weier_kappa`` ``[rows, J]``.

        Read off each run's ``data_varP_weier.npz`` (``scripts/make_weier_targets.py``),
        whose basis must be ``weier``; returns the ridge and horizon they were fitted with.

        On a discrete basis they are ``data_varP_weier_basis.npz``'s physics weights
        (``scripts/make_weier_basis.py``), ``[rows, 2J]``: the laser's then the
        radiation's, as their horizon energies; returns the horizon.
        """
        targets, kappas, fitted = [], [], None
        tables = {}
        for r, k in self.ref:
            if r not in tables and is_discrete(weier):
                file = self.runs[r] / WEIER_BASIS_FILE
                if not file.exists():
                    raise FileNotFoundError(f"{file} missing: run scripts/make_weier_basis.py "
                                            f"--bins {len(weier['edges']) - 1} first")
                table = np.load(file)
                settings = json.loads(str(table["config"]))
                if settings["weier"] != weier:
                    raise ValueError(f"{file} was made on another basis than this run's; "
                                     "rerun scripts/make_weier_basis.py")
                setting = {"horizon": settings["horizon"]}
                if fitted is not None and setting != fitted:
                    raise ValueError(f"{file} was made with {setting}, other runs with {fitted}")
                fitted = setting
                tables[r] = (table["times"], np.concatenate([table["laser"], table["radiation"]], 1),
                             table["kappa"])
            if r not in tables:
                file = self.runs[r] / WEIER_FILE
                if not file.exists():
                    raise FileNotFoundError(f"{file} missing: run scripts/make_weier_targets.py "
                                            f"--bins {len(weier['edges']) - 1} first")
                table = np.load(file)
                settings = json.loads(str(table["config"]))
                if settings["weier"] != weier:
                    raise ValueError(f"{file} was fitted on another basis than this run's; "
                                     "rerun scripts/make_weier_targets.py")
                setting = {"ridge": settings["ridge"], "horizon": settings["horizon"]}
                if fitted is not None and setting != fitted:
                    raise ValueError(f"{file} was fitted with {setting}, other runs with {fitted}")
                fitted = setting
                tables[r] = (table["times"], table["weights"], table["kappa"])
            times, weights, kappa = tables[r]
            j = int(np.argmin(np.abs(times - self.snapshot_times[r][k])))
            if abs(times[j] - self.snapshot_times[r][k]) > 1e-6:
                raise ValueError(f"{self.runs[r].name}: no fitted weights at "
                                 f"{self.snapshot_times[r][k]} s; rerun scripts/make_weier_targets.py")
            targets.append(weights[j])
            kappas.append(kappa[j])
        self.weier_target = torch.as_tensor(np.stack(targets), device=self.device, dtype=self.dtype)
        self.weier_kappa = torch.as_tensor(np.stack(kappas), device=self.device, dtype=self.dtype)
        return fitted

    def radiation_ratio(self, count: int) -> list[float]:
        """Each bin's ``sum w^R* / sum w^L*`` over the training snapshots (``--weier-basis``'s ``rho``), 0 where no laser heat."""
        wanted = self.weier_target[torch.as_tensor(self.train_rows, device=self.device)].double()
        laser, radiation = wanted[:, :count].sum(0), wanted[:, count:].sum(0)
        return torch.where(laser > 0, radiation / laser.clamp_min(1e-30), torch.zeros_like(laser)).tolist()

    def radiation_modes(self, count: int, rank: int) -> tuple[Tensor, Tensor]:
        """``--weier-rank``'s ``(P [J, R], a0 [R])``, float64 on the CPU: :func:`models._segweier.rank_basis`
        of the training snapshots' ``w^R* / w^L*``, missing where a bin holds no laser heat, and
        ``a0 = P^T rho`` (:meth:`radiation_ratio`)."""
        wanted = self.weier_target[torch.as_tensor(self.train_rows, device=self.device)].double().cpu()
        laser, radiation = wanted[:, :count], wanted[:, count:]
        held = laser > 0
        ratio = torch.where(held, radiation / torch.where(held, laser, torch.ones_like(laser)),
                            torch.zeros_like(laser))
        modes = rank_basis(ratio, held, rank)
        return modes, modes.T @ torch.tensor(self.radiation_ratio(count), dtype=torch.float64)

    def inputs(self, index: Tensor) -> tuple:
        """The model inputs for snapshot rows ``index``, a long tensor on the device."""
        count = index.numel()
        return (
            torch.full((count,), STRAIGHT, device=self.device, dtype=torch.long),
            self.theta[index],
            self.power_profile[index],
            torch.zeros(count, device=self.device, dtype=self.dtype),
            torch.arange(count, device=self.device),
            self.tau[index] / self.snap_dt,
            count,
        )

    def batch(self, rows: list[int]) -> tuple[tuple, Tensor]:
        """``(model inputs, target [B, nodes])`` for these snapshot rows."""
        inputs = self.inputs(torch.as_tensor(rows, device=self.device))
        pairs = [self.ref[i] for i in rows]
        if self.storage == "disk":
            target = torch.as_tensor(np.stack([self.fields[r][k] for r, k in pairs]),
                                     device=self.device).to(self.dtype)
        else:
            target = torch.stack([self.fields[r][k] for r, k in pairs])
        return inputs, target


class Prefetch:
    """The training loop's batches, each step's target read off disk while the step before runs.

    ``put(index)`` takes a step's drawn rows, still on the device. A worker thread
    waits for their copy to the host -- that copy only, not the step queued after
    it -- and, with ``--field-storage disk``, copies their fields into one of two
    pinned buffers once that buffer's last send to the device is done. ``get()``
    then returns ``(inputs, target)`` as :meth:`SegmentRuns.batch` would for the
    same rows, the target sent with ``non_blocking``. The training thread never
    waits for the device here.
    """

    def __init__(self, runs: SegmentRuns, batch: int) -> None:
        self.runs = runs
        self.cuda = runs.device.type == "cuda"
        nodes = int(np.prod(runs.shape))
        self.rows = [torch.empty(batch, dtype=torch.long, pin_memory=self.cuda) for _ in range(2)]
        self.host = ([torch.empty(batch, nodes, dtype=torch.float32, pin_memory=self.cuda)
                      for _ in range(2)] if runs.storage == "disk" else None)
        self.sent: list = [None, None]  # each buffer's last send to the device
        self.slot = 0
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1)

    def _mark(self):
        """An event at this point of the device's queue (``None`` off CUDA, where nothing is queued)."""
        if not self.cuda:
            return None
        event = torch.cuda.Event()
        event.record()
        return event

    def put(self, index: Tensor) -> None:
        slot, self.slot = self.slot, 1 - self.slot
        self.rows[slot].copy_(index, non_blocking=self.cuda)
        copied, sent = self._mark(), self.sent[slot]

        def read() -> list[int]:
            for event in (copied, sent):
                if event is not None:
                    event.synchronize()
            rows = self.rows[slot].tolist()
            if self.host is not None:
                for out, i in zip(self.host[slot].numpy(), rows):
                    r, k = self.runs.ref[i]
                    out[...] = self.runs.fields[r][k]
            return rows

        self.pending = (slot, index, self.worker.submit(read))

    def get(self) -> tuple[tuple, Tensor]:
        slot, index, job = self.pending
        rows = job.result()
        if self.host is None:
            target = torch.stack([self.runs.fields[r][k] for r, k in (self.runs.ref[i] for i in rows)])
        else:
            target = self.host[slot].to(self.runs.device, self.runs.dtype,
                                        non_blocking=self.cuda, copy=True)
            self.sent[slot] = self._mark()
        return self.runs.inputs(index), target

    def get_into(self, index: Tensor, target: Tensor) -> None:
        """:meth:`get` into fixed buffers, for ``--cuda-graph``: the rows into ``index``, their fields into ``target``."""
        slot, rows_on_device, job = self.pending
        rows = job.result()
        if self.host is None:
            torch.stack([self.runs.fields[r][k] for r, k in (self.runs.ref[i] for i in rows)], out=target)
        else:
            target.copy_(self.host[slot], non_blocking=self.cuda)
            self.sent[slot] = self._mark()
        index.copy_(rows_on_device)

    def close(self) -> None:
        self.worker.shutdown()


def zero_segments(count: int, norm: Normalisation, area: tuple[float, float], jump_speed: float,
                  max_jump: float, power_range: tuple[float, float], snap_dt: float,
                  generator: torch.Generator, device: torch.device, dtype: torch.dtype):
    """``count`` segments that deposit no heat -- half dark moves, half turns -- as model inputs.

    Headings are uniform over the circle (``data/toolpath``'s dark returns are
    diagonal), positions uniform over ``area``. A dark move runs at
    ``jump_speed`` for up to ``max_jump`` mm and is taken part-way through; a
    turn is instantaneous, and is lit or not at random, since a turn inherits
    whatever the next move's laser is doing; lit, its power is drawn from
    ``power_range`` (fractions of ``P_max``).
    """
    u = lambda *shape: torch.rand(*shape, generator=generator, device=device, dtype=dtype)
    (cx, cy), (hx, hy) = norm.centre_mm, norm.half_mm
    lo, hi = area
    x, y = lo + (hi - lo) * u(count), lo + (hi - lo) * u(count)
    a1, a2 = 2 * math.pi * u(count), 2 * math.pi * u(count)
    dark = torch.arange(count, device=device) < (count + 1) // 2

    theta = torch.zeros(count, THETA_WIDTH, device=device, dtype=dtype)
    theta[:, 0], theta[:, 1] = (x - cx) / hx, (y - cy) / hy
    theta[:, 2], theta[:, 3] = torch.cos(a1), torch.sin(a1)
    travelled = max_jump * u(count)
    straight = torch.stack([travelled / norm.length_mm,
                            torch.full_like(x, jump_speed / norm.max_speed),
                            torch.zeros_like(x)], 1)
    turn = torch.stack([torch.cos(a2), torch.sin(a2), torch.zeros_like(x)], 1)
    theta[:, 4:7] = torch.where(dark[:, None], straight, turn)

    kind = torch.where(dark, STRAIGHT, ROTATION)
    lo, hi = power_range
    lit_turn = (u(count) < 0.5).to(dtype) * (lo + (hi - lo) * u(count))
    power = torch.where(dark, torch.zeros_like(x), lit_turn)
    tau = torch.where(dark, travelled / jump_speed, torch.zeros_like(x))
    return kind, theta, power, tau / snap_dt


@torch.no_grad()
def score(model: SDoN, runs: SegmentRuns, rows: list[int], chunk: int = 8,
          region=None, box: bool = False) -> dict[str, float]:
    """RMSE, MAE and max in K; ``region(kind, theta)`` -> ``[S, nodes]`` bool keeps only those nodes.

    ``box`` runs a PkSegNet on each beam's box only (``box_fields``), which holds every
    node its ``region`` keeps, so the numbers are the whole grid's.
    """
    totals = torch.zeros(4, device=runs.device, dtype=torch.float64)
    for start in range(0, len(rows), chunk):
        inputs, target = runs.batch(rows[start : start + chunk])
        if box:
            kind, theta, power, _, _, index, _ = inputs
            origin = model.segcell.box_origin(kind, theta)
            error = (model.box_fields(kind, theta, power, index, *origin)
                     - model.crop_box(target, *origin)).double()
        else:
            error = (model(*inputs) - target).double()
        if region is not None:
            kept = region(inputs[0], inputs[1])
            error = error[model.crop_box(kept, *origin) if box else kept]
            if error.numel() == 0:
                continue
        totals[0] += error.pow(2).sum(); totals[1] += error.abs().sum()
        totals[2] = torch.maximum(totals[2], error.abs().max()); totals[3] += error.numel()
    squared, absolute, worst, seen = totals.tolist()
    return {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}


class GraphScore:
    """:func:`score` for ``--cuda-graph``: one chunk captured as a CUDA graph, replayed over the rows.

    The rows' fields go to the device once (the val rows' are about 1.1 GB) and their
    inputs are gathered once. Every chunk is ``chunk`` rows -- the last one filled up
    with copies of the final row, weighted 0 -- and its errors are summed under the
    node mask rather than picked out by it, so nothing is read back until the totals.
    A SegNet runs as ``heated_alone`` (each row is one segment heated alone, as in
    :func:`score`), a PkSegNet on its boxes with ``box``.
    """

    def __init__(self, model: torch.nn.Module, runs: SegmentRuns, rows: list[int], chunk: int = 8,
                 region=None, box: bool = False) -> None:
        device = runs.device
        count = len(rows)
        self.target = torch.empty(count, int(np.prod(runs.shape)), device=device, dtype=runs.dtype)
        for start in range(0, count, chunk):
            self.target[start : start + chunk] = runs.batch(rows[start : start + chunk])[1]
        kind, theta, power, _, _, time_index, _ = runs.inputs(torch.as_tensor(rows, device=device))
        self.inputs = (kind, theta, power, time_index)
        chunks = -(-count // chunk)
        position = torch.arange(chunks * chunk, device=device)
        self.table = position.clamp(max=count - 1).view(chunks, chunk)
        self.weight = (position < count).to(torch.float64).view(chunks, chunk)
        self.rows = torch.zeros(chunk, dtype=torch.long, device=device)
        self.kept = torch.zeros(chunk, dtype=torch.float64, device=device)
        self.owner = torch.arange(chunk, device=device)
        self.totals = torch.zeros(4, device=device, dtype=torch.float64)

        def one_chunk() -> None:
            kind, theta, power, time_index = (x[self.rows] for x in self.inputs)
            target = self.target[self.rows]
            mask = self.kept[:, None]
            if box:
                origin = model.segcell.box_origin(kind, theta)
                error = (model.box_fields(kind, theta, power, time_index, *origin)
                         - model.crop_box(target, *origin)).double()
                if region is not None:
                    mask = mask * model.crop_box(region(kind, theta), *origin)
            else:
                error = (model.heated_alone(kind, theta, power, self.owner, time_index, chunk)
                         - target).double()
                if region is not None:
                    mask = mask * region(kind, theta)
            mask = mask.expand_as(error)
            self.totals[0] += (error.pow(2) * mask).sum()
            self.totals[1] += (error.abs() * mask).sum()
            self.totals[2] = torch.maximum(self.totals[2], (error.abs() * mask).max())
            self.totals[3] += mask.sum()

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(2):
                one_chunk()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            one_chunk()

    @torch.no_grad()
    def __call__(self) -> dict[str, float]:
        """RMSE, MAE and max in K, as :func:`score` gives them."""
        self.totals.zero_()
        for rows, weight in zip(self.table, self.weight):
            self.rows.copy_(rows)
            self.kept.copy_(weight)
            self.graph.replay()
        squared, absolute, worst, seen = self.totals.tolist()
        return {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}


def parse_args(argv: list[str] | None, model_name: str = MODEL_NAME,
               patch: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"train.py {model_name}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="fraction of the segment runs held out whole")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="NP: the power is read at NP + 1 instants of each segment")
    parser.add_argument("--max-power", type=float, default=250.0,
                        help="p = P / this; must be data/toolpath's largest power for the "
                             "whole-path evaluation to hand the SegCell the same p")
    parser.add_argument("--max-speed", type=float, default=30.0,
                        help="speed normalisation; data/toolpath's jump speed")
    parser.add_argument("--jump-speed", type=float, default=30.0,
                        help="speed of the synthetic dark moves, mm/s")
    parser.add_argument("--max-jump", type=float, default=15.0,
                        help="longest synthetic dark move, mm")
    parser.add_argument("--area", type=float, nargs=2, default=[3.0, 17.0],
                        help="where synthetic dark moves and turns are placed, mm")
    parser.add_argument("--early-snapshots", action="store_true",
                        help=f"also train on each run's {EARLY_FILE} (make_varP_dataset.py "
                             "early), the snapshots inside its first 0.1 s, drawn like the rest")
    parser.add_argument("--offgrid-snapshots", action="store_true",
                        help=f"also train on each run's {OFFGRID_FILE} (make_varP_dataset.py "
                             "offgrid), snapshots between the later 0.1 s ones, drawn like the rest")
    parser.add_argument("--field-storage", choices=("device", "disk"), default="device",
                        help="where the snapshots' fields live: all on the training device, or "
                             "memory-mapped from a float32 copy beside each run (T_float32*.npy, "
                             "written on first use), each step sending only its batch")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="replay each training step and val chunk as a CUDA graph (CUDA, adam, "
                             "SegNet or PkSegNet); the same batches, agreeing with the plain loop "
                             "to rounding")
    parser.add_argument("--gate", choices=GATE_KINDS, default=None,
                        help="gate each lit straight move's field by an envelope on its beam plus "
                             "a learned floor (models/_seggate.py): rosenthal, cjmlp's moving "
                             "source, or radial, cimlp's sigma / r (default: ungated)")
    parser.add_argument("--weier", type=int, default=None, metavar="J",
                        help="read each lit straight move out on J heat kernels, one per age bin, "
                             "branch and trunk multiplied component by component "
                             "(models/_segweier.py); needs --latent-dim J and "
                             f"scripts/make_weier_targets.py's {WEIER_FILE} (default: off)")
    parser.add_argument("--weier-weight", type=float, default=1.0,
                        help="weight of the branch's fit to the fitted kernel weights (--weier)")
    parser.add_argument("--weier-free", action="store_true",
                        help="give each kernel's weight as its ratio to the free-space one, "
                             "W q (1 + MLP_w(q)), starting at the free-space field (--weier)")
    parser.add_argument("--weier-basis", action="store_true",
                        help="read on the solver's own Green function instead, a laser and a "
                             "radiation kernel per whole-step age bin, both weights as ratios to "
                             "W q (models/_segweier.py); needs --weier and scripts/make_weier_basis.py's "
                             f"{WEIER_SHAPE_FILE} and {WEIER_BASIS_FILE}")
    parser.add_argument("--weier-rank", type=int, default=None, metavar="R",
                        help="fix the laser's weights at W q and keep the radiation's ratios to the "
                             "top R directions of the training snapshots', amplitudes (N b)(M t) "
                             "from the branch and trunk; no branch fit (--weier-basis)")
    if patch:
        parser.add_argument("--band", type=float, nargs=2, required=True, metavar=("INNER", "OUTER"),
                            help="the blend band about each lit segment's beam, m; the loss sees "
                                 "only the nodes nearer the beam than OUTER")
    else:
        parser.add_argument("--cede-band", type=float, nargs=2, default=None,
                            metavar=("INNER", "OUTER"),
                            help="leave a lit segment's nodes nearer its beam than INNER (m) to a "
                                 "pksegnet patch blended in over INNER..OUTER (default: fit the "
                                 "whole field)")
    parser.add_argument("--iterations", type=int, default=40000)
    add_optimizer_args(parser)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                        help="hidden widths of every MLP not given its own below")
    parser.add_argument("--hidden-straight", type=int, nargs="+", default=None,
                        help="MLP_z for straight moves (default: --hidden)")
    parser.add_argument("--hidden-rotation", type=int, nargs="+", default=None,
                        help="MLP_z for turns (default: --hidden)")
    parser.add_argument("--hidden-branch", type=int, nargs="+", default=None,
                        help="MLP_b (default: --hidden)")
    parser.add_argument("--bottom", choices=("ambient", "zero_flux"), default="ambient",
                        help="the transition's bottom face; the solver holds it at ambient")
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--z-dim", type=int, default=37)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--type-dim", type=int, default=8)
    parser.add_argument("--no-smooth-init", action="store_true",
                        help="start the embedding tables at N(0, 1) instead of smooth cosines")
    parser.add_argument("--batch-snapshots", type=int, default=4,
                        help="real single-segment snapshots per step")
    parser.add_argument("--zero-samples", type=int, default=2,
                        help="synthetic no-heat segments (dark moves, turns) per step")
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--scalar-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--logdir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, model_name: str = MODEL_NAME,
         model_class: type[SDoN] = SDoN, patch: bool = False) -> None:
    """Fit ``model_class`` (``SDoN``, or a class with its constructor and call) to single segments.

    ``models/segnet`` reuses this loop with its own class and name; nothing else differs.
    ``models/pksegnet`` reuses it with ``patch=True``: only the nodes near each beam.
    """
    args = parse_args(argv, model_name, patch)
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    first = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())[0]
    config = json.loads((first / "config.json").read_text())
    domain = config["domain_mm"]
    norm = Normalisation(
        centre_mm=(domain[0] / 2, domain[1] / 2), half_mm=(domain[0] / 2, domain[1] / 2),
        length_mm=float(max(domain[0], domain[1])), max_speed=args.max_speed,
    )
    power_samples = args.np_ + 1
    runs = SegmentRuns(args.data_dir, power_samples, norm, args.max_power,
                       args.val_fraction, args.seed, device, dtype, early=args.early_snapshots,
                       storage=args.field_storage, offgrid=args.offgrid_snapshots)
    nodes = int(np.prod(runs.shape))

    # The window: which nodes of a lit segment this model is fitted on and scored by.
    band = tuple(args.band) if patch else (tuple(args.cede_band) if args.cede_band else None)
    if band is not None and not 0.0 < band[0] < band[1]:
        raise SystemExit(f"the band must be 0 < INNER < OUTER (m), got {band}")
    region_name = "patch" if patch else ("ceded" if band else None)
    if patch:
        args.zero_samples = 0  # the patch never answers for a dark move or a turn
    grid_x = torch.arange(runs.shape[0], device=device, dtype=dtype) * float(config["ele_size_mm"])
    grid_y = torch.arange(runs.shape[1], device=device, dtype=dtype) * float(config["ele_size_mm"])

    def region(kind: Tensor, theta: Tensor) -> Tensor:
        """``[S, nodes]`` bool: the patch's side of the band and the band, or the base's and the band."""
        weight = window_weight(kind, theta, norm.as_dict(), grid_x, grid_y, runs.shape[2], band)
        return weight > 0 if patch else weight < 1

    region_of = region if region_name else None
    material = config["material"]
    diffusivity = material["k_W_mmK"] / (material["rho_g_mm3"] * material["Cp_J_gK"]) * MM**2

    architecture = dict(
        grid_shape=runs.shape,
        steps=runs.steps,
        spacing=config["ele_size_mm"] * MM,
        diffusivity=diffusivity,
        power_samples=power_samples,
        normalisation=norm.as_dict(),
        snapshot_dt=runs.snap_dt,
        embed_dim=args.embed_dim,
        type_dim=args.type_dim,
        latent_dim=args.latent_dim,
        z_dim=args.z_dim,
        hidden_layers=tuple(args.hidden),
        temperature_offset=AMBIENT_TEMPERATURE,
        temperature_scale=runs.max_rise,
        smooth_init=not args.no_smooth_init,
        time_mode="segment",
        bottom=args.bottom,
        hidden_straight=tuple(args.hidden_straight) if args.hidden_straight else None,
        hidden_rotation=tuple(args.hidden_rotation) if args.hidden_rotation else None,
        hidden_branch=tuple(args.hidden_branch) if args.hidden_branch else None,
    )
    if patch:
        architecture["band"] = band
    if args.gate:
        if not hasattr(model_class, "heated_alone"):
            raise SystemExit("--gate needs a SegNet or PkSegNet")
        architecture["gate"] = gate_config(args.gate, config, diffusivity)
    weier = weier_fit = None
    if args.weier_free and not args.weier:
        raise SystemExit("--weier-free needs --weier")
    if args.weier_basis and not args.weier:
        raise SystemExit("--weier-basis needs --weier")
    if args.weier_basis and args.weier_free:
        raise SystemExit("--weier-basis gives its weights as ratios to W q already; drop --weier-free")
    if args.weier_rank is not None and not args.weier_basis:
        raise SystemExit("--weier-rank needs --weier-basis")
    if args.weier_rank is not None and not 1 <= args.weier_rank <= args.weier:
        raise SystemExit(f"--weier-rank must be 1 .. {args.weier} (--weier)")
    # The branch's fit to the targets: on with --weier, but not on a rank readout.
    fit_weier = bool(args.weier) and not args.weier_rank
    modes = None
    if args.weier:
        if args.gate:
            raise SystemExit("--weier and --gate both rewrite a lit straight move's readout; pick one")
        if not hasattr(model_class, "heated_alone"):
            raise SystemExit("--weier needs a SegNet or PkSegNet")
        if args.latent_dim != args.weier:
            raise SystemExit(f"--weier {args.weier} makes each latent component a bin: "
                             f"pass --latent-dim {args.weier}")
        if args.weier_basis:
            shape = args.data_dir / WEIER_SHAPE_FILE
            if not shape.exists():
                raise SystemExit(f"{shape} missing: run scripts/make_weier_basis.py first")
            weier = discrete_config(args.weier, config, diffusivity, (runs.steps - 1) * runs.snap_dt,
                                    args.max_power, load_shape(shape))
        else:
            weier = weier_config(args.weier, config, diffusivity, (runs.steps - 1) * runs.snap_dt,
                                 args.max_power)
        weier_fit = runs.load_weier(weier)
        if args.weier_free:
            # Added once the targets are read: their basis is the same either way.
            weier["free"] = True
        if args.weier_basis:
            # Added once the targets are read, from this run's own training snapshots.
            weier["radiation"]["ratio"] = runs.radiation_ratio(args.weier)
        if args.weier_rank:
            weier["rank"] = args.weier_rank
            started = time.time()
            modes = runs.radiation_modes(args.weier, args.weier_rank)
            modes_time = time.time() - started
        architecture["weier"] = weier
    model = model_class(**architecture).to(device=device, dtype=dtype)
    if modes is not None:
        model.segcell.set_rank_basis(*modes)
    criterion = ScaledMSELoss(scale=runs.max_rise)
    rest, embedding = model.count_parameters()

    learning_rate = (
        resolve_lr(args) if args.lr is not None or args.optimizer != "adam"
        else _pathdon.DEFAULT_LR
    )
    # Fused Adam skips a non-finite step on the device (optimizer.found_inf), so the
    # loop never waits for the GPU to decide it.
    fused = device.type == "cuda" and args.optimizer != "lbfgs"
    if args.cuda_graph and not (device.type == "cuda" and args.optimizer == "adam"
                                and hasattr(model, "heated_alone")):
        raise SystemExit("--cuda-graph needs a CUDA device, --optimizer adam and a SegNet or PkSegNet")
    # Under --cuda-graph Adam reads its lr off the device (a graph would keep the float it
    # was captured with); the schedule runs on a stand-in, whose float lr fills it each step.
    lr_value = torch.tensor(learning_rate, device=device) if args.cuda_graph else learning_rate
    optimizer = build_optimizer(model.parameters(), args, lr_value, fused=fused,
                                capturable=args.cuda_graph)
    use_lbfgs = args.optimizer == "lbfgs"
    scheduled = (torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=learning_rate)
                 if args.cuda_graph else optimizer)
    scheduler = (
        None if use_lbfgs
        else torch.optim.lr_scheduler.CosineAnnealingLR(scheduled, T_max=args.iterations)
    )

    run_name = args.run_name or make_run_name(model_name, args.tag)
    run_dir = resolve_run_dir(args.logdir, run_name)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, model_name, run_name)
    best = BestCheckpoint(checkpoint_path, mode="min")
    writer = SummaryWriter(log_dir=str(run_dir))

    zero_args = dict(norm=norm, area=tuple(args.area), jump_speed=args.jump_speed,
                     max_jump=args.max_jump, power_range=runs.power_range, snap_dt=runs.snap_dt,
                     device=device, dtype=dtype)
    # A fixed set of no-heat segments, drawn once, to report how close to ambient
    # the SegCell keeps them.
    probe = zero_segments(64, generator=torch.Generator(device=device).manual_seed(args.seed + 1),
                          **zero_args)

    @torch.no_grad()
    def zero_error() -> float:
        kind, theta, power, index = probe
        count = kind.numel()
        predicted = model(kind, theta, power[:, None].expand(-1, power_samples),
                          torch.zeros(count, device=device, dtype=dtype),
                          torch.arange(count, device=device), index, count)
        return float((predicted - AMBIENT_TEMPERATURE).abs().mean())

    @torch.no_grad()
    def weier_error() -> float:
        """The branch's fit to the fitted kernel weights over the held-out snapshots, as ``loss/weier`` has it."""
        index = torch.as_tensor(runs.val_rows, device=device)
        kind, theta, power, _, _, time_index, _ = runs.inputs(index)
        branch = model.segcell.codes(kind, theta, power, time_index)[2]
        return float(weight_loss(branch, runs.weier_target[index], runs.weier_kappa[index], weier,
                                 runs.max_rise))

    print(f"[setup] tensorboard run -> {run_dir}")
    print(f"[setup] checkpoint      -> {checkpoint_path}")
    print(f"[setup] device={device} params: {rest} non-embedding + {embedding} embedding "
          f"= {rest + embedding}  smooth_init={not args.no_smooth_init}  time_mode=segment")
    power_note = "P(t) varying" if runs.varying else f"{runs.power:g} W"
    print(f"[setup] {len(runs.runs)} segment runs at {power_note} "
          f"({len(runs.held)} held out); {len(runs.train_rows)} train / "
          f"{len(runs.val_rows)} val snapshots; steps={runs.steps} (dt={runs.snap_dt:g} s)")
    if args.early_snapshots:
        print(f"[setup] of those, {runs.early_snapshots} early snapshots from {EARLY_FILE} "
              f"(inside the first {runs.snap_dt:g} s), drawn like the rest")
    if args.offgrid_snapshots:
        print(f"[setup] of those, {runs.offgrid_snapshots} off-grid snapshots from {OFFGRID_FILE} "
              f"(between the later {runs.snap_dt:g} s ones), drawn like the rest")
    field_gb = sum(int(np.prod(f.shape)) for f in runs.fields) * 4 / 2**30
    print(f"[setup] fields: {field_gb:.2f} GB "
          + ("memory-mapped from T_float32*.npy, a batch at a time to the device"
             if runs.storage == "disk" else f"on {device}"))
    print(f"[setup] grid={runs.shape}  alpha={diffusivity:.4g} m^2/s  bottom={args.bottom}  "
          f"T_rise={runs.max_rise:.1f} K  p in [{runs.power_range[0]:.3f}, {runs.power_range[1]:.3f}]")
    print(f"[setup] batch={args.batch_snapshots} real + {args.zero_samples} no-heat segments  "
          f"{args.iterations} iterations  lr={learning_rate:g}")
    if region_name == "patch":
        print(f"[setup] patch: loss and val on lit nodes nearer the beam than {band[1] * 1e3:g} mm "
              f"(blended over {band[0] * 1e3:g}..{band[1] * 1e3:g} mm); no no-heat segments")
        width = model.segcell.box_width
        print(f"[setup] patch: run on the {width}x{width} box about each beam only "
              f"({width * width * runs.shape[2]} of {nodes} nodes)")
    elif region_name == "ceded":
        print(f"[setup] ceded: loss and val leave out lit nodes nearer the beam than "
              f"{band[0] * 1e3:g} mm (blended over {band[0] * 1e3:g}..{band[1] * 1e3:g} mm)")
    if args.gate:
        gate = architecture["gate"]
        print(f"[setup] gate: {gate['kind']} on lit straight moves, sigma={gate['soft_core'] * 1e3:g} mm"
              + (f", alpha={gate['diffusivity']:.4g} m^2/s, d={gate['thickness'] * 1e3:g} mm, "
                 f"{gate['images']} images either side" if gate["kind"] == "rosenthal" else "")
              + f"; floor p starts at {float(model.segcell.gate_offset):g}")
    if weier and args.weier_rank:
        rho = torch.tensor(weier["radiation"]["ratio"], dtype=torch.float64)
        lost = float((rho - modes[0] @ modes[1]).norm() / rho.norm())
        print(f"[setup] weier: {args.weier} age bins on lit straight moves, the solver's own Green "
              f"function, a laser and a radiation kernel each; ages {weier['ages'][1]} .. "
              f"{weier['ages'][-1]} steps ({weier['edges'][-1]:.3g} s); laser weights W q, the "
              f"radiation's W q P (a0 + (N b)(M t)) on {args.weier_rank} directions of the training "
              f"snapshots' ratios ({modes_time:.1f} s); |rho - P P^T rho| / |rho| = {lost:.3g}; "
              f"no branch fit (--weier-weight unused)")
    elif weier and args.weier_basis:
        ratio = weier["radiation"]["ratio"]
        print(f"[setup] weier: {args.weier} age bins on lit straight moves, the solver's own Green "
              f"function, a laser and a radiation kernel each; ages {weier['ages'][1]} .. "
              f"{weier['ages'][-1]} steps ({weier['edges'][-1]:.3g} s); branch fitted to "
              f"{WEIER_BASIS_FILE} x {args.weier_weight:g} (horizon {weier_fit['horizon']:.3f} s); "
              f"weights as ratios to W q, the radiation's from its corpus ratio "
              f"({min(ratio):.3g} .. {max(ratio):.3g})")
    elif weier:
        edges = weier["edges"]
        print(f"[setup] weier: {args.weier} heat kernels on lit straight moves, age bins "
              f"{edges[1]:.3g} .. {edges[-1]:.3g} s (log-uniform in depth spread); branch fitted to "
              f"{WEIER_FILE} x {args.weier_weight:g} (ridge {weier_fit['ridge']:g}, horizon "
              f"{weier_fit['horizon']:.3f} s)"
              + ("; weights as ratios to the free-space ones, W q (1 + MLP_w(q))"
                 if args.weier_free else ""))

    progress = tqdm(range(1, args.iterations + 1), desc=model_name, unit="it",
                    disable=args.no_progress, dynamic_ncols=True)
    grad_norm = 0.0
    skipped = torch.zeros((), dtype=torch.long, device=device)
    train_rows = torch.as_tensor(runs.train_rows, device=device)

    def draw() -> Tensor:
        return train_rows[torch.randint(len(runs.train_rows), (args.batch_snapshots,),
                                        generator=generator, device=device)]

    scorer = None
    if args.cuda_graph:
        # The step as two CUDA graphs: one makes the batch (and draws the no-heat segments),
        # the other fits it. The next step's rows are drawn between them, where the plain
        # loop below draws them, so the generator hands out the same batches.
        step_index = torch.zeros(args.batch_snapshots, dtype=torch.long, device=device)
        step_target = torch.full((args.batch_snapshots, nodes), AMBIENT_TEMPERATURE,
                                 device=device, dtype=dtype)
        step_loss = torch.zeros((), device=device, dtype=dtype)
        step_norm = torch.zeros((), device=device, dtype=dtype)
        step_weier = torch.zeros((), device=device, dtype=dtype)

        def make_batch() -> tuple:
            kind, theta, power, _, owner, index, count = runs.inputs(step_index)
            target = step_target
            aux = (runs.weier_target[step_index], runs.weier_kappa[step_index]) if fit_weier else None
            if args.zero_samples:
                zk, zt, zp, zi = zero_segments(args.zero_samples, generator=generator, **zero_args)
                kind = torch.cat([kind, zk]); theta = torch.cat([theta, zt])
                power = torch.cat([power, zp[:, None].expand(-1, power_samples)])
                owner = torch.cat([owner, count + torch.arange(args.zero_samples, device=device)])
                index = torch.cat([index, zi])
                target = torch.cat([target, torch.full((args.zero_samples, nodes),
                                                       AMBIENT_TEMPERATURE, device=device)])
                count += args.zero_samples
            keep = region_of(kind, theta).to(dtype) if region_of else None
            origin = None
            if patch:
                origin = model.segcell.box_origin(kind, theta)
                target, keep = model.crop_box(target, *origin), model.crop_box(keep, *origin)
            return kind, theta, power, owner, index, count, target, keep, origin, aux

        def fit(batch: tuple) -> None:
            kind, theta, power, owner, index, count, target, keep, origin, aux = batch
            predicted = (model.box_fields(kind, theta, power, index, *origin) if patch
                         else model.heated_alone(kind, theta, power, owner, index, count))
            if keep is None:
                loss = criterion(predicted, target)
            else:
                loss = ((((predicted - target) / runs.max_rise).pow(2) * keep).sum()
                        / keep.sum().clamp_min(1.0))
            total = loss
            if aux is not None:
                # The real snapshots come first; the no-heat segments have no fitted weights.
                real = slice(0, args.batch_snapshots)
                branch = model.segcell.codes(kind[real], theta[real], power[real], index[real])[2]
                weier_loss = weight_loss(branch, *aux, weier, runs.max_rise)
                total = loss + args.weier_weight * weier_loss
                step_weier.copy_(weier_loss.detach())
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            finite = torch.isfinite(norm) & torch.isfinite(total)
            optimizer.found_inf = (~finite).float()
            optimizer.step()
            skipped.add_(~finite)
            step_loss.copy_(loss.detach())
            step_norm.copy_(norm)

        # Warm up off the graph (cuBLAS, Adam's state), then put back all that moved.
        weights = [p.detach().clone() for p in model.parameters()]
        drawn = generator.get_state()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                fit(make_batch())
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for p, w in zip(model.parameters(), weights):
                p.copy_(w)
            for state in optimizer.state.values():
                for value in state.values():
                    value.zero_()
        skipped.zero_()
        del weights
        make_graph, fit_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        if args.zero_samples:
            make_graph.register_generator_state(generator)
        with torch.cuda.graph(make_graph):
            batch = make_batch()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(fit_graph):
            fit(batch)
        generator.set_state(drawn)
        scorer = GraphScore(model, runs, runs.val_rows, region=region_of, box=patch)
        print(f"[setup] cuda graph: training step and val chunks captured "
              f"({torch.cuda.memory_reserved(device) / 2**30:.1f} GB reserved)")

    prefetch = Prefetch(runs, args.batch_snapshots)
    upcoming = draw()
    prefetch.put(upcoming)
    weier_loss = None
    for iteration in progress:
        model.train()
        if args.cuda_graph:
            prefetch.get_into(step_index, step_target)
            make_graph.replay()
            if iteration < args.iterations:
                prefetch.put(draw())
            fit_graph.replay()
            loss, grad_norm, weier_loss = step_loss, step_norm, step_weier
            scheduled.step()
            scheduler.step()
            lr_value.fill_(scheduler.get_last_lr()[0])
        else:
            (kind, theta, power, elapsed, owner, index, count), target = prefetch.get()
            batch_rows = upcoming
            if args.zero_samples:
                zk, zt, zp, zi = zero_segments(args.zero_samples, generator=generator, **zero_args)
                kind = torch.cat([kind, zk]); theta = torch.cat([theta, zt])
                power = torch.cat([power, zp[:, None].expand(-1, power_samples)])
                elapsed = torch.cat([elapsed, torch.zeros_like(zi)])
                owner = torch.cat([owner, count + torch.arange(args.zero_samples, device=device)])
                index = torch.cat([index, zi])
                target = torch.cat([target, torch.full((args.zero_samples, nodes),
                                                       AMBIENT_TEMPERATURE, device=device)])
                count += args.zero_samples
            # The next step's rows, drawn after this step's no-heat segments as they always
            # were, so the generator hands out the same batches.
            if iteration < args.iterations:
                upcoming = draw()
                prefetch.put(upcoming)
            inputs = (kind, theta, power, elapsed, owner, index, count)
            keep = region_of(kind, theta).to(dtype) if region_of else None
            if patch:
                # Only each beam's box: it holds every node the patch's loss keeps.
                origin = model.segcell.box_origin(kind, theta)
                target, keep = model.crop_box(target, *origin), model.crop_box(keep, *origin)

            def closure():
                nonlocal grad_norm, data_loss, weier_loss
                optimizer.zero_grad(set_to_none=True)
                predicted = (model.box_fields(kind, theta, power, index, *origin) if patch
                             else model(*inputs))
                if keep is None:
                    loss = criterion(predicted, target)
                else:
                    loss = ((((predicted - target) / runs.max_rise).pow(2) * keep).sum()
                            / keep.sum().clamp_min(1.0))
                total = data_loss = loss
                if fit_weier:
                    # The real snapshots come first; the no-heat segments have no fitted weights.
                    real = slice(0, args.batch_snapshots)
                    branch = model.segcell.codes(kind[real], theta[real], power[real], index[real])[2]
                    weier_loss = weight_loss(branch, runs.weier_target[batch_rows],
                                             runs.weier_kappa[batch_rows], weier, runs.max_rise)
                    total = loss + args.weier_weight * weier_loss
                total.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                return total

            data_loss = None
            if use_lbfgs:
                loss = optimizer.step(closure)
            else:
                loss = closure()
                finite = torch.isfinite(grad_norm) & torch.isfinite(loss)
                if fused:
                    optimizer.found_inf = (~finite).float()  # 1: Adam leaves the step undone
                    optimizer.step()
                elif finite:
                    optimizer.step()
                skipped += ~finite
                scheduler.step()
            if fit_weier:
                loss = data_loss  # what loss/data logs; the weights' fit is loss/weier

        if iteration % args.scalar_every == 0 or iteration == 1:
            value = loss.detach().item()
            writer.add_scalar("loss/data", value, iteration)
            if fit_weier:
                writer.add_scalar("loss/weier", float(weier_loss), iteration)
            writer.add_scalar("grad_norm", float(grad_norm), iteration)
            current = learning_rate if scheduler is None else scheduler.get_last_lr()[0]
            writer.add_scalar("lr", current, iteration)
            progress.set_postfix(loss=f"{value:.3e}", best=f"{best.best:.2f}K")

        if iteration % args.log_every == 0 or iteration == 1:
            model.eval()
            val = scorer() if scorer else score(model, runs, runs.val_rows, region=region_of, box=patch)
            zero = float("nan") if patch else zero_error()
            writer.add_scalar("val/rmse", val["rmse"], iteration)
            writer.add_scalar("val/mae", val["mae"], iteration)
            writer.add_scalar("val/max_error", val["max"], iteration)
            if not patch:
                writer.add_scalar("zero/mae", zero, iteration)
            fitted = weier_error() if fit_weier else None
            if fit_weier:
                writer.add_scalar("val/weier", fitted, iteration)
            progress.write(
                f"[{iteration:6d}] data={loss.detach().item():.4e} |grad|={float(grad_norm):8.2e} "
                f"| val seg RMSE={val['rmse']:7.3f}K MAE={val['mae']:6.3f}K "
                f"(max {val['max']:7.1f}K) | no-heat MAE={zero:6.3f}K"
                f"{f' | weier={float(weier_loss):.3e} val={fitted:.3e}' if fit_weier else ''}"
                f"{f'  skipped={int(skipped)}' if skipped else ''}"
            )
            best.update(
                val["rmse"],
                {
                    "model": model.state_dict(),
                    "architecture": architecture,
                    "bounds": torch.tensor([[0.0, domain[0] * MM], [0.0, domain[1] * MM],
                                            [0.0, domain[2] * MM],
                                            [0.0, (runs.steps - 1) * runs.snap_dt]]),
                    "field_shape": (runs.shape[2], runs.shape[1], runs.shape[0]),
                    "val_rmse": val["rmse"],
                    # Not a held-out power of *this* training -- it saw 175 W
                    # segments -- but the power the whole-path fields it is scored
                    # on (and that don and sdon held out) were run at.
                    "holdout_power": runs.power,
                    "varying_power": runs.varying,
                    "early_snapshots": args.early_snapshots,
                    "offgrid_snapshots": args.offgrid_snapshots,
                    "region": region_name,
                    "band": list(band) if band else None,
                    "model_class": model_class.__name__,
                    "max_power": args.max_power,
                    "params_non_embedding": rest,
                    "params_embedding": embedding,
                    **({"weier_loss": {"weight": args.weier_weight, **weier_fit}} if fit_weier else {}),
                },
                step=iteration,
            )

    progress.close()
    prefetch.close()
    val = scorer() if scorer else score(model, runs, runs.val_rows, region=region_of, box=patch)
    writer.add_hparams(
        {"optimizer": args.optimizer, "lr": learning_rate, "iterations": args.iterations,
         "hidden": str(tuple(args.hidden)), "latent_dim": args.latent_dim, "z_dim": args.z_dim,
         "embed_dim": args.embed_dim, "power_samples": power_samples,
         "smooth_init": not args.no_smooth_init, "batch": args.batch_snapshots,
         "bottom": args.bottom,
         "hidden_straight": str(args.hidden_straight), "hidden_rotation": str(args.hidden_rotation),
         "hidden_branch": str(args.hidden_branch),
         "zero_samples": args.zero_samples, "early_snapshots": args.early_snapshots,
         "offgrid_snapshots": args.offgrid_snapshots,
         "region": str(region_name), "band": str(band),
         **({"cuda_graph": True} if args.cuda_graph else {}),
         **({"weier": args.weier, "weier_weight": args.weier_weight} if weier else {}),
         **({"weier_free": True} if args.weier_free else {}),
         **({"weier_basis": True} if args.weier_basis else {}),
         **({"weier_rank": args.weier_rank} if args.weier_rank else {})},
        {"hparam/val_rmse": best.best},
    )
    writer.close()
    print(f"[done] final val seg RMSE {val['rmse']:.3f} K  MAE {val['mae']:.3f} K  "
          f"no-heat MAE {float('nan') if patch else zero_error():.3f} K")
    print(f"[done] best val seg RMSE {best.best:.3f} K at step {best.step} -> {checkpoint_path}")
