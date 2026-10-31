"""Build the time-varying-power corpora: ``train_varP_snap0.1`` and ``train_seg_varP_snap0.1``.

``rne-kaist/simulation/heat_torch.py`` holds each run's power constant. Its
right-hand side, ``rhs_temperature``, takes the laser amplitude as an argument,
so this file re-steps the same scheme -- same Heun predictor/corrector, same
ghost-node boundaries, same Dirichlet bottom -- handing it the amplitude of
``P(t)`` at every evaluation instant. The solver itself is imported, not edited:
the physics is its, only the power is new (:mod:`models._varpower`). So is
whether the beam fires in each stage of a step: that of the move the stage
belongs to (:class:`StagePath`), so that a switch on the step grid falls where
the path puts it.

Three corpora, same 20 x 20 x 6 mm plate and grid as ``data/toolpath``, 0.1 s
snapshots:

``path``  the four ``data/toolpath`` scan patterns, exactly as they are, each run
          under ``--schedules`` random power curves starting at t = 0. Per
          pattern the last ``--holdout`` schedules are marked held out in the
          manifest: the comparison is made on them, and nothing trains on them.
``seg``   ``--count`` random axis-aligned straight segments (the sampler of
          ``make_segment_dataset.py``), each heated alone from ambient under a
          power curve entered at a random point of itself, stored from the moment
          the laser comes on to the moment the segment ends.
``unseen`` paths that are in neither of the above, for testing only, one fresh
          power curve each: four variants of the patterns (serpentine with its
          tracks along y, raster along x, the spiral unwound outwards, nested Ls
          4 mm apart) and ``--random-paths`` random polylines -- axis-aligned lit
          moves of 2 to 14 mm, now and then a dark jump anywhere -- all at most
          ``--max-duration`` long, inside the time span the trained models know.
          Every run is marked held out.
``patseg`` the lit segments of the four ``train_varP`` patterns, each heated alone
          under the stretch of each *train* power curve (s0..s5, never the held-out
          ones) that it saw in its whole-path run, written next to the random
          segments as ``seg_<pattern>_s<k>_<jj>`` (``jj`` the segment's index in the
          path) with their own ``manifest_pattern_segments.json``; the random
          segments' ``manifest.json`` is left as it was.
``early``  the inside of every segment run's first snapshot interval, which the
          0.1 s snapshots never show: each run of ``--source`` (default
          ``data/train_seg_varP_snap0.1``) re-solved from ambient over its first
          0.1 s, same segment and power curve, with a snapshot every 0.01 s. The
          ones strictly inside go to ``data_varP_early.npz`` next to the run's
          ``data_varP.npy`` -- ``times``, the delivered ``P``, and ``T`` as float32
          ``[9, nodes]`` -- once the re-solve reproduces the stored 0.1 s snapshot.
``edge``  segments that run to the far side of the scan area. The room behind a
          segment's start plus its length is at most that far side, and ``seg``,
          which draws the length first and then the start anywhere it fits, comes
          near the limit only rarely: there the field far behind a start that has
          been travelling a while goes unseen. For each heading and each
          whole-millimetre length, ``--per-length`` segments end ``U(0, --end-band)``
          mm short of the far side of ``--area``, each under a power curve entered at
          a random point of itself, as ``seg``'s are. Written next to the random
          segments as ``seg_edge_<nnn>`` with their own ``manifest_edge_segments.json``;
          run ``early`` after it.
``offgrid`` the inside of every later snapshot interval, which the 0.1 s snapshots
          never show either: a move that starts at an arbitrary time is asked for
          its field at heating times between them. Each run of ``--source`` re-solved
          from ambient over its whole heating, same segment and power curve; every
          0.1 s interval after the first (the last one only as far as the heating
          goes) is cut into ``--per-interval`` equal parts and one solver step drawn
          in each, never a 0.1 s one. Those go to ``data_varP_offgrid.npz`` --
          ``times``, the delivered ``P``, and ``T`` as float32 ``[n, nodes]`` -- once
          the re-solve reproduces every stored snapshot. The draw is seeded by
          ``--seed`` and the run's name, so it does not depend on which runs are done.

    python scripts/make_varP_dataset.py path     # -> data/train_varP_snap0.1
    python scripts/make_varP_dataset.py seg      # -> data/train_seg_varP_snap0.1
    python scripts/make_varP_dataset.py unseen   # -> data/test_unseen_varP_snap0.1
    python scripts/make_varP_dataset.py patseg   # -> data/train_seg_varP_snap0.1/seg_raster_s0_00, ...
    python scripts/make_varP_dataset.py edge     # -> data/train_seg_varP_snap0.1/seg_edge_000, ...
    python scripts/make_varP_dataset.py early    # -> data/train_seg_varP_snap0.1/*/data_varP_early.npz
    python scripts/make_varP_dataset.py offgrid  # -> data/train_seg_varP_snap0.1/*/data_varP_offgrid.npz

Every invocation appends a line to ``generation_log.jsonl`` in the directory it
writes (``--source`` for ``early`` and ``offgrid``): the command line, every resolved argument,
the data files it wrote, how it ended, the git state of this repository and of
``rne-kaist``, the library versions and the SHA-256 of the code that made the
data. That code -- this file, the sampler and power curves it imports, the
toolpath module and the solver -- and the base ``config.json`` are copied once per
distinct version to ``generation_src/<hash>/`` beside the log, since not all of it
is under version control.

A run directory holds ``toolpath.json``, ``power.json`` (the schedule),
``config.json`` and ``data_varP.npy``: ``[x, y, z, t, P, T]`` rows in the usual
order (``t`` outermost, then ``meshgrid(x, y, z, 'ij')``), where ``P`` is the
power *delivered* at that snapshot -- the schedule where the laser fires, 0 where
it does not. Finished runs are kept on a rerun. Every kind but ``unseen`` shows a
tqdm bar with an ETA, counting the finished runs as done from the start, so the
rate and the ETA are those of the runs being made. ``--cuda-graph`` replays each
solver step as one CUDA graph, for a GPU the kernel launches hold back; the data
is the same to the bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import torch
from tqdm import tqdm

from dataset import DATA_ROOT
from models import _heatgraph
from models._pathdon import DEFAULT_TOOLPATH_DIR, SIMULATION, Toolpath
from models._varpower import PowerSchedule

if str(SIMULATION) not in sys.path:
    sys.path.insert(0, str(SIMULATION))
import heat_torch  # noqa: E402
import toolpath  # noqa: E402

from make_segment_dataset import sample_segment  # noqa: E402

PATTERNS = ("nested_l", "raster", "serpentine", "spiral")
DATA_FILE = "data_varP.npy"
EARLY_FILE = "data_varP_early.npz"
EARLY_DT = 0.01
EARLY_TOLERANCE_K = 1e-6
OFFGRID_FILE = "data_varP_offgrid.npz"
LOG_FILE = "generation_log.jsonl"
# Where each kind writes, under DATA_ROOT, when --out (--source for early, offgrid) is not given.
DEFAULT_OUT = {"path": "train_varP_snap0.1", "seg": "train_seg_varP_snap0.1",
               "unseen": "test_unseen_varP_snap0.1", "patseg": "train_seg_varP_snap0.1",
               "edge": "train_seg_varP_snap0.1", "early": "train_seg_varP_snap0.1",
               "offgrid": "train_seg_varP_snap0.1"}
# The code that makes the data, copied next to it by every invocation.
SOURCES = (Path(__file__).resolve(), PROJECT_ROOT / "scripts" / "make_segment_dataset.py",
           PROJECT_ROOT / "models" / "_varpower.py", PROJECT_ROOT / "models" / "_pathdon.py",
           PROJECT_ROOT / "models" / "_heatgraph.py",
           SIMULATION / "heat_torch.py", SIMULATION / "toolpath.py")
# s: how far inside its step a stage looks for its move; far under a step, far over the
# rounding of n * dt.
STAGE_EPS = 1e-7


class StagePath:
    """``path`` as one Heun stage of the step ``[t, t + dt]`` sees it.

    ``path.position`` at a node's own time gives the move that starts there, so a step
    ending on a lit -> dark node had the beam lit in its first stage and dark in its
    second: half that step's heat went missing, and every switch on the step grid
    acted ``dt / 2`` early. Here the first stage (``"start"``) fires as the move that
    starts at ``t`` does, the second (``"end"``) as the move that ends at ``t + dt``, and
    outside the scan the beam is off. The centre is the path's own.
    """

    def __init__(self, path: Toolpath, side: str) -> None:
        self.path = path
        self.shift = STAGE_EPS if side == "start" else -STAGE_EPS

    def position(self, t):
        beam_x, beam_y, _ = self.path.position(t)
        q = float(t) + self.shift
        i = int(np.clip(np.searchsorted(self.path.t_nodes, q, side="right") - 1, 0,
                        len(self.path.on) - 1))
        return beam_x, beam_y, bool(self.path.on[i]) and 0.0 <= q <= self.path.duration


def solve_varP(schedules, path, domain, ele, dt, total_t, snap_dt, material,
               device="cuda", sink=None, cuda_graph=False):
    """``heat_torch.solve`` with ``P`` a function of time, one schedule per batch row.

    Each stage fires as the move it belongs to does (:class:`StagePath`).
    ``cuda_graph`` records one Heun step as a CUDA graph and replays it, instead of
    launching its kernels every step: the beam's centre and each row's amplitude at
    both instants of every step are worked out first, by the calls the plain loop
    makes, and read off the device by step (:mod:`models._heatgraph`). The fields are
    the plain loop's to the bit.
    """
    rho, cp, k, h, eta, emiss = (material[key] for key in
                                 ("rho_g_mm3", "Cp_J_gK", "k_W_mmK", "h_W_mm2K", "eta", "emissivity"))
    alpha = k / (rho * cp)
    assert dt < ele**2 / (6.0 * alpha), "explicit diffusion stepping unstable"
    dtype = torch.float64
    x, y, z = heat_torch.make_grid(domain, ele, device, dtype)
    nx, ny, nz = len(x), len(y), len(z)
    B = len(schedules)
    T = torch.full((B, nx, ny, nz), heat_torch.T_AMB, device=device, dtype=dtype)
    xg, yg = x.view(nx, 1), y.view(1, ny)
    scale = 2.0 * eta / (math.pi * heat_torch.R_BEAM**2)

    def amp(t: float) -> torch.Tensor:
        power = [float(s(t)) for s in schedules]
        return scale * torch.tensor(power, device=device, dtype=dtype).view(B, 1, 1)

    nsnaps, nsteps, snap_every = heat_torch.snapshot_plan(total_t, dt, snap_dt)
    first, second = StagePath(path, "start"), StagePath(path, "end")
    sink(0, 0.0, T)
    si = 1
    if cuda_graph:
        # The beam's centre and the rows' amplitudes at n dt and n dt + dt, 0 where the
        # beam does not fire, as rhs_temperature and amp() find them.
        beam = np.zeros((nsteps, 2, 2))
        level = np.zeros((nsteps, 2, B))
        for n in range(nsteps):
            t = n * dt
            for j, (when, stage) in enumerate(((t, first), (t + dt, second))):
                beam_x, beam_y, firing = stage.position(when)
                beam[n, j] = float(beam_x), float(beam_y)
                if firing:
                    level[n, j] = scale * np.array([float(s(when)) for s in schedules])
        beam = torch.as_tensor(beam, device=device, dtype=dtype)
        level = torch.as_tensor(level, device=device, dtype=dtype).view(nsteps, 2, B, 1, 1)
        counter = torch.zeros(1, dtype=torch.long, device=device)

        def heun() -> None:
            (x1, y1), (x2, y2) = beam.index_select(0, counter)[0]
            a1, a2 = level.index_select(0, counter)[0]
            k1 = _heatgraph.rhs_temperature(T, xg, yg, x1, y1, a1, alpha, k, h, eta, emiss,
                                            ele, ele, ele)
            T_pred = T + dt * k1
            T_pred[:, :, :, 0] = heat_torch.T_AMB
            k2 = _heatgraph.rhs_temperature(T_pred, xg, yg, x2, y2, a2, alpha, k, h, eta, emiss,
                                            ele, ele, ele)
            T.copy_(T + 0.5 * dt * (k1 + k2))
            T[:, :, :, 0] = heat_torch.T_AMB
            counter.add_(1)

        # One step off the graph first, then undone: T was ambient and the counter 0.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            heun()
        torch.cuda.current_stream().wait_stream(side)
        T.fill_(heat_torch.T_AMB)
        counter.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            heun()
        for n in range(nsteps):
            graph.replay()
            if (n + 1) % snap_every == 0 and si < nsnaps:
                sink(si, (n + 1) * dt, T)
                si += 1
        return nsnaps
    for n in range(nsteps):
        t = n * dt
        k1 = heat_torch.rhs_temperature(T, t, xg, yg, amp(t), alpha, k, h, eta, emiss,
                                        ele, ele, ele, first)
        T_pred = T + dt * k1
        T_pred[:, :, :, 0] = heat_torch.T_AMB
        k2 = heat_torch.rhs_temperature(T_pred, t + dt, xg, yg, amp(t + dt), alpha, k, h, eta,
                                        emiss, ele, ele, ele, second)
        T = T + 0.5 * dt * (k1 + k2)
        T[:, :, :, 0] = heat_torch.T_AMB
        if (n + 1) % snap_every == 0 and si < nsnaps:
            sink(si, (n + 1) * dt, T)
            si += 1
    return nsnaps


class Writer:
    """One ``data_varP.npy`` per batch row, filled a snapshot at a time."""

    def __init__(self, outdirs, schedules, path, domain, ele, nsnaps) -> None:
        gx, gy, gz = heat_torch.make_grid(domain, ele, "cpu", torch.float64)
        X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
        self.coords = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1).numpy()
        self.N = self.coords.shape[0]
        self.schedules, self.path = schedules, path
        self.out = [np.lib.format.open_memmap(d / DATA_FILE, mode="w+", dtype=np.float64,
                                              shape=(nsnaps * self.N, 6)) for d in outdirs]

    def __call__(self, index: int, t: float, T) -> None:
        field = T.cpu().numpy()
        for b, out in enumerate(self.out):
            block = out[index * self.N : (index + 1) * self.N]
            block[:, 0:3] = self.coords
            block[:, 3] = t
            block[:, 4] = float(self.schedules[b].delivered(self.path, t))
            block[:, 5] = field[b].reshape(-1)

    def close(self) -> None:
        for out in self.out:
            out.flush()
        self.out = []


def write_run_files(run: Path, path: Toolpath, schedule: PowerSchedule, config: dict,
                    total_t: float, snap_dt: float, nsnaps: int) -> None:
    path.save(run / "toolpath.json")
    (run / "power.json").write_text(json.dumps(schedule.to_dict(), indent=2))
    nx, ny, nz = (int(round(L / config["ele_size_mm"])) + 1 for L in config["domain_mm"])
    (run / "config.json").write_text(json.dumps({
        "solver": "make_varP_dataset.py (heat_torch.rhs_temperature, P(t) per step)",
        "scheme": "7-point finite difference, Heun in time",
        "powers_W": None,
        "power_schedule": schedule.to_dict(),
        "grid": {"nx": nx, "ny": ny, "nz": nz, "nt": nsnaps},
        "ele_size_mm": config["ele_size_mm"],
        "dt_s": config["dt_s"],
        "total_t_s": total_t,
        "snap_dt_s": snap_dt,
        "domain_mm": config["domain_mm"],
        "beam": {"radius_mm": heat_torch.R_BEAM, "toolpath": path.to_dict()},
        "material": config["material"],
        "T_ambient_K": heat_torch.T_AMB,
    }, indent=2))


def done(run: Path) -> bool:
    return (run / "config.json").exists() and (run / DATA_FILE).exists()


def build_paths(args, base: dict) -> None:
    out = args.out or DATA_ROOT / "train_varP_snap0.1"
    rng = np.random.default_rng(args.seed)
    manifest = {"kind": "whole paths, time-varying power", "seed": args.seed,
                "snap_dt_s": args.snap_dt, "power_range_W": [args.p_min, args.p_max], "runs": []}
    made = sum(all(done(out / f"{p}_s{i}") for i in range(args.schedules)) for p in PATTERNS)
    bar = tqdm(total=len(PATTERNS), initial=made, desc=args.kind, unit="pattern", dynamic_ncols=True)
    for pattern in PATTERNS:
        path = Toolpath.load(DEFAULT_TOOLPATH_DIR / pattern / "toolpath.json")
        schedules = [PowerSchedule.sample(rng, args.components, tuple(args.freq), 0.0,
                                          args.p_min, args.p_max) for _ in range(args.schedules)]
        runs = [out / f"{pattern}_s{i}" for i in range(args.schedules)]
        for i, run in enumerate(runs):
            split = "holdout" if i >= args.schedules - args.holdout else "train"
            manifest["runs"].append({"run": run.name, "pattern": pattern, "schedule": i,
                                     "split": split})
        if all(done(r) for r in runs):
            bar.write(f"[skip] {pattern}: all {len(runs)} runs already solved")
            continue
        total_t = path.duration
        nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
        for run, schedule in zip(runs, schedules):
            run.mkdir(parents=True, exist_ok=True)
        writer = Writer(runs, schedules, path, base["domain_mm"], base["ele_size_mm"], nsnaps)
        started = time.time()
        solve_varP(schedules, path, base["domain_mm"], base["ele_size_mm"], base["dt_s"],
                   total_t, args.snap_dt, base["material"], args.device, sink=writer,
                   cuda_graph=args.cuda_graph)
        writer.close()
        for run, schedule in zip(runs, schedules):
            write_run_files(run, path, schedule, base, total_t, args.snap_dt, nsnaps)
        bar.write(f"[run] {pattern}: {len(runs)} schedules x {nsnaps} snapshots "
                  f"({time.time() - started:.0f} s)")
        bar.update()
    bar.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] -> {out}")


def build_segments(args, base: dict) -> None:
    out = args.out or DATA_ROOT / "train_seg_varP_snap0.1"
    rng = np.random.default_rng(args.seed)
    lengths = np.arange(args.lengths[0], args.lengths[1] + 1, dtype=float)
    manifest = {"kind": "single segments heated alone, time-varying power", "seed": args.seed,
                "speed_mm_s": args.speed, "area_mm": args.area, "snap_dt_s": args.snap_dt,
                "power_range_W": [args.p_min, args.p_max], "segments": []}
    made = sum(done(out / f"seg_{index:03d}") for index in range(args.count))
    bar = tqdm(total=args.count, initial=made, desc=args.kind, unit="run", dynamic_ncols=True)
    for index in range(args.count):
        segment = sample_segment(rng, tuple(args.area), lengths)
        schedule = PowerSchedule.sample(rng, args.components, tuple(args.freq),
                                        rng.uniform(0.0, args.max_offset), args.p_min, args.p_max)
        run = out / f"seg_{index:03d}"
        segment = {"run": run.name, **segment,
                   "duration_s": round(segment["length_mm"] / args.speed, 9),
                   "power_offset_s": schedule.offset}
        manifest["segments"].append(segment)
        if done(run):
            continue
        path = Toolpath(run.name, np.array([segment["start_mm"], segment["end_mm"]]),
                        np.array([True]), np.array([args.speed]),
                        {"pattern": "segment", "direction": segment["direction"],
                         "note": "one lit straight segment, heated alone, P(t) varying"})
        run.mkdir(parents=True, exist_ok=True)
        total_t = path.duration
        nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
        writer = Writer([run], [schedule], path, base["domain_mm"], base["ele_size_mm"], nsnaps)
        solve_varP([schedule], path, base["domain_mm"], base["ele_size_mm"], base["dt_s"],
                   total_t, args.snap_dt, base["material"], args.device, sink=writer,
                   cuda_graph=args.cuda_graph)
        writer.close()
        write_run_files(run, path, schedule, base, total_t, args.snap_dt, nsnaps)
        bar.write(f"[run] {run.name}  {segment['direction']} {segment['length_mm']:g} mm  "
                  f"P {schedule(np.array([0.0, total_t])).round(0).tolist()} W")
        bar.update()
    bar.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {args.count} segments -> {out}")


AXES = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def random_polyline(name: str, rng: np.random.Generator, area, speed: float, jump_speed: float,
                    max_duration: float, jump_chance: float = 0.25) -> Toolpath:
    """Axis-aligned lit moves of 2-14 mm, each turning off the last, with occasional dark jumps.

    A lit move picks a heading other than the one it arrives on (so every node is
    a real turn) among those with at least 2 mm of room, then a whole number of
    millimetres that fits. After a lit move, with probability ``jump_chance``,
    the head instead jumps dark to a random point of the area. Stops before the
    next move would pass ``max_duration``.
    """
    lo, hi = area
    x, y = (float(v) for v in rng.uniform(lo, hi, size=2))
    nodes, on, speeds = [(x, y)], [], []
    t, heading = 0.0, None
    while True:
        if on and on[-1] and rng.random() < jump_chance:
            nx_, ny_ = (float(v) for v in rng.uniform(lo, hi, size=2))
            dt = float(np.hypot(nx_ - x, ny_ - y)) / jump_speed
            if t + dt > max_duration:
                break
            nodes.append((nx_, ny_)); on.append(False); speeds.append(jump_speed)
            x, y, t, heading = nx_, ny_, t + dt, None
            continue
        room = {d: ((hi - x) if v[0] > 0 else (x - lo)) if v[0] else ((hi - y) if v[1] > 0 else (y - lo))
                for d, v in AXES.items()}
        options = [d for d in AXES if d != heading and room[d] >= 2.0]
        d = options[int(rng.integers(len(options)))]
        length = float(rng.integers(2, int(min(14.0, np.floor(room[d]))) + 1))
        dt = length / speed
        if t + dt > max_duration:
            break
        x, y = x + AXES[d][0] * length, y + AXES[d][1] * length
        nodes.append((x, y)); on.append(True); speeds.append(speed)
        t, heading = t + dt, d
    return Toolpath(name, np.array(nodes), np.array(on), np.array(speeds),
                    {"pattern": "random_polyline", "note": "unseen test path"})


def build_unseen(args, base: dict) -> None:
    out = args.out or DATA_ROOT / "test_unseen_varP_snap0.1"
    rng = np.random.default_rng(args.seed)
    bbox = toolpath.scan_area(base["domain_mm"][:2], 3.0)
    speed, jump = 10.0, 30.0
    paths = [
        ("serpentine_y", toolpath.serpentine(bbox, 3.0, speed, jump, axis="y")),
        ("raster_x", toolpath.raster(bbox, 3.0, speed, jump, axis="x")),
        ("spiral_out", toolpath.spiral(bbox, 3.0, speed, jump, direction="outward")),
        ("nested_l_h4", toolpath.nested_l(bbox, 4.0, speed, jump)),
    ]
    paths += [(f"random_{i}", random_polyline(f"random_{i}", rng, tuple(args.area), speed, jump,
                                               args.max_duration))
              for i in range(args.random_paths)]
    manifest = {"kind": "unseen test paths, time-varying power", "seed": args.seed,
                "snap_dt_s": args.snap_dt, "power_range_W": [args.p_min, args.p_max], "runs": []}
    for name, path in paths:
        if path.duration > args.max_duration + 0.3:
            raise SystemExit(f"{name} lasts {path.duration:.2f} s, past --max-duration")
        schedule = PowerSchedule.sample(rng, args.components, tuple(args.freq), 0.0,
                                        args.p_min, args.p_max)
        run = out / name
        manifest["runs"].append({"run": name, "pattern": name, "schedule": 0, "split": "holdout",
                                 "duration_s": round(path.duration, 6),
                                 "lit_segments": int(path.on.sum()), "segments": len(path.on)})
        if done(run):
            continue
        run.mkdir(parents=True, exist_ok=True)
        total_t = path.duration
        nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
        started = time.time()
        writer = Writer([run], [schedule], path, base["domain_mm"], base["ele_size_mm"], nsnaps)
        solve_varP([schedule], path, base["domain_mm"], base["ele_size_mm"], base["dt_s"],
                   total_t, args.snap_dt, base["material"], args.device, sink=writer,
                   cuda_graph=args.cuda_graph)
        writer.close()
        write_run_files(run, path, schedule, base, total_t, args.snap_dt, nsnaps)
        print(f"[run] {name}: {len(path.on)} segments ({int(path.on.sum())} lit), "
              f"{path.duration:.2f} s, {nsnaps} snapshots ({time.time() - started:.0f} s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(paths)} unseen paths -> {out}")


def build_pattern_segments(args, base: dict) -> None:
    out = args.out or DATA_ROOT / "train_seg_varP_snap0.1"
    source = args.source or DATA_ROOT / "train_varP_snap0.1"
    members: dict[str, list[dict]] = {}
    for entry in json.loads((source / "manifest.json").read_text())["runs"]:
        if entry["split"] == "train":  # the held-out curves stay unseen
            members.setdefault(entry["pattern"], []).append(entry)
    manifest = {"kind": "segments of the train_varP patterns, each heated alone under its "
                        "own stretch of each train power curve",
                "source": str(source), "snap_dt_s": args.snap_dt, "runs": []}
    lit = {pattern: np.flatnonzero(Toolpath.load(source / entries[0]["run"] / "toolpath.json").on)
           for pattern, entries in members.items()}
    made = sum(all(done(out / f"seg_{pattern}_s{e['schedule']}_{j:02d}") for e in members[pattern])
               for pattern, js in lit.items() for j in js)
    bar = tqdm(total=sum(len(js) for js in lit.values()), initial=made, desc=args.kind,
               unit="segment", dynamic_ncols=True)
    for pattern, entries in members.items():
        path = Toolpath.load(source / entries[0]["run"] / "toolpath.json")
        curves = [PowerSchedule.from_dict(json.loads((source / e["run"] / "power.json").read_text()))
                  for e in entries]
        for j in np.flatnonzero(path.on):
            t0 = float(path.t_nodes[j])
            segment = Toolpath(f"seg_{pattern}_{j:02d}", np.array([path.nodes[j], path.nodes[j + 1]]),
                               np.array([True]), np.array([path.speed[j]]),
                               {"pattern": "pattern_segment", "source_pattern": pattern,
                                "segment_index": int(j), "t_start_s": t0,
                                "note": "one lit segment of a train_varP pattern, heated alone"})
            # The segment's own clock starts at 0, so each curve is entered t0 in.
            shifted = [PowerSchedule(c.freqs, c.amps, c.phases, c.offset + t0, c.p_min, c.p_max,
                                     {"source_run": e["run"], "segment_index": int(j), "t_start_s": t0})
                       for c, e in zip(curves, entries)]
            dirs = [out / f"seg_{pattern}_s{e['schedule']}_{j:02d}" for e in entries]
            for d, e in zip(dirs, entries):
                manifest["runs"].append({"run": d.name, "source_run": e["run"], "pattern": pattern,
                                         "schedule": e["schedule"], "segment_index": int(j),
                                         "t_start_s": round(t0, 6),
                                         "length_mm": round(float(path.length[j]), 6),
                                         "duration_s": round(segment.duration, 6)})
            if all(done(d) for d in dirs):
                continue
            for d in dirs:
                d.mkdir(parents=True, exist_ok=True)
            total_t = segment.duration
            nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
            writer = Writer(dirs, shifted, segment, base["domain_mm"], base["ele_size_mm"], nsnaps)
            solve_varP(shifted, segment, base["domain_mm"], base["ele_size_mm"], base["dt_s"],
                       total_t, args.snap_dt, base["material"], args.device, sink=writer,
                       cuda_graph=args.cuda_graph)
            writer.close()
            for d, curve in zip(dirs, shifted):
                write_run_files(d, segment, curve, base, total_t, args.snap_dt, nsnaps)
            bar.write(f"[run] {pattern} segment {j:02d}: {path.length[j]:.1f} mm, {len(dirs)} curves, "
                      f"{nsnaps} snapshots")
            bar.update()
    bar.close()
    (out / "manifest_pattern_segments.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(manifest['runs'])} pattern segments -> {out}")


def edge_segment(rng: np.random.Generator, area: tuple[float, float], heading: str,
                 length: float, end_band: float) -> dict:
    """A ``length`` mm segment along ``heading`` ending ``U(0, end_band)`` mm short of ``area``'s far side.

    The room behind its start plus its length then reaches the far side, less that
    gap. Across the heading the start is anywhere in ``area``.
    """
    lo, hi = area
    if length > hi - lo:
        raise SystemExit(f"a {length:g} mm segment does not fit in {area} mm")
    gap = float(rng.uniform(0.0, min(end_band, hi - lo - length)))
    along = hi - gap - length
    across = float(rng.uniform(lo, hi))
    dx, dy = AXES[heading]
    if dx:
        x0, y0 = (along if dx > 0 else hi - (along - lo)), across
    else:
        x0, y0 = across, (along if dy > 0 else hi - (along - lo))
    x1, y1 = x0 + dx * length, y0 + dy * length
    assert lo - 1e-9 <= min(x0, x1, y0, y1) and max(x0, x1, y0, y1) <= hi + 1e-9
    return {"direction": heading, "length_mm": length, "end_gap_mm": round(gap, 6),
            "start_mm": [round(float(x0), 6), round(float(y0), 6)],
            "end_mm": [round(float(x1), 6), round(float(y1), 6)]}


def build_edge_segments(args, base: dict) -> None:
    out = args.out or DATA_ROOT / "train_seg_varP_snap0.1"
    rng = np.random.default_rng(args.seed)
    lengths = np.arange(args.lengths[0], args.lengths[1] + 1, dtype=float)
    manifest = {"kind": "single segments heated alone, time-varying power, each ending at the far "
                        "side of the scan area",
                "seed": args.seed, "speed_mm_s": args.speed, "area_mm": args.area,
                "lengths_mm": lengths.tolist(), "per_length": args.per_length,
                "end_band_mm": args.end_band, "snap_dt_s": args.snap_dt,
                "power_range_W": [args.p_min, args.p_max], "segments": []}
    index = 0
    total = args.per_length * len(AXES) * len(lengths)
    made = sum(done(out / f"seg_edge_{i:03d}") for i in range(total))
    bar = tqdm(total=total, initial=made, desc=args.kind, unit="run", dynamic_ncols=True)
    # Repeats outermost, so a larger --per-length appends runs and keeps the earlier ones.
    for _ in range(args.per_length):
        for heading in AXES:
            for length in lengths:
                segment = edge_segment(rng, tuple(args.area), heading, float(length), args.end_band)
                schedule = PowerSchedule.sample(rng, args.components, tuple(args.freq),
                                                rng.uniform(0.0, args.max_offset), args.p_min, args.p_max)
                run = out / f"seg_edge_{index:03d}"
                index += 1
                segment = {"run": run.name, **segment,
                           "duration_s": round(segment["length_mm"] / args.speed, 9),
                           "power_offset_s": schedule.offset}
                manifest["segments"].append(segment)
                if done(run):
                    continue
                path = Toolpath(run.name, np.array([segment["start_mm"], segment["end_mm"]]),
                                np.array([True]), np.array([args.speed]),
                                {"pattern": "edge_segment", "direction": heading,
                                 "note": "one lit straight segment ending at the far side of the "
                                         "scan area, heated alone, P(t) varying"})
                run.mkdir(parents=True, exist_ok=True)
                total_t = path.duration
                nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
                writer = Writer([run], [schedule], path, base["domain_mm"], base["ele_size_mm"], nsnaps)
                solve_varP([schedule], path, base["domain_mm"], base["ele_size_mm"], base["dt_s"],
                           total_t, args.snap_dt, base["material"], args.device, sink=writer,
                           cuda_graph=args.cuda_graph)
                writer.close()
                write_run_files(run, path, schedule, base, total_t, args.snap_dt, nsnaps)
                bar.write(f"[run] {run.name}  {heading} {length:g} mm from {segment['start_mm']}, "
                          f"{segment['end_gap_mm']:.3f} mm short  "
                          f"P {schedule(np.array([0.0, total_t])).round(0).tolist()} W")
                bar.update()
    bar.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest_edge_segments.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {index} edge segments -> {out}")


def build_early(args, base: dict) -> None:
    source = args.source or DATA_ROOT / "train_seg_varP_snap0.1"
    runs = sorted(p for p in source.iterdir() if (p / "config.json").exists())
    if not runs:
        raise SystemExit(f"no solver runs under {source}")
    written = 0
    bar = tqdm(total=len(runs), initial=sum((run / EARLY_FILE).exists() for run in runs),
               desc=args.kind, unit="run", dynamic_ncols=True)
    for run in runs:
        if (run / EARLY_FILE).exists():
            continue
        # The run's own settings, so the re-solve is the run's first 0.1 s exactly.
        config = json.loads((run / "config.json").read_text())
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        span = float(config["snap_dt_s"])
        if path.duration < span:
            raise SystemExit(f"{run.name} lasts {path.duration:g} s, under one {span:g} s snapshot")
        nsnaps, _, _ = heat_torch.snapshot_plan(span, config["dt_s"], EARLY_DT)
        times, fields = [], []

        def sink(index: int, t: float, T) -> None:
            if index > 0:
                times.append(t)
                fields.append(T[0].reshape(-1).cpu().numpy())

        started = time.time()
        solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], config["dt_s"],
                   span, EARLY_DT, config["material"], args.device, sink=sink,
                   cuda_graph=args.cuda_graph)
        if len(times) != nsnaps - 1 or abs(times[-1] - span) > 1e-9:
            raise SystemExit(f"{run.name}: re-solve ended at {times[-1]:g} s, not {span:g} s")
        data = np.load(run / DATA_FILE, mmap_mode="r")
        nodes = fields[-1].size
        stored = np.flatnonzero(np.abs(data[::nodes, 3] - span) < 1e-9)
        if len(stored) != 1:
            raise SystemExit(f"{run.name}: no {span:g} s snapshot in {DATA_FILE}")
        k = int(stored[0])
        mismatch = float(np.abs(fields[-1] - data[k * nodes : (k + 1) * nodes, 5]).max())
        if mismatch > EARLY_TOLERANCE_K:
            raise SystemExit(f"{run.name}: re-solve is {mismatch:.3g} K off the stored {span:g} s "
                             f"snapshot")
        inside = slice(0, -1)
        tmp = run / f"tmp_{EARLY_FILE}"
        np.savez(tmp, times=np.array(times[inside]),
                 P=np.array([float(schedule.delivered(path, t)) for t in times[inside]]),
                 T=np.stack(fields[inside]).astype(np.float32))
        tmp.replace(run / EARLY_FILE)
        written += 1
        bar.write(f"[run] {run.name}: {len(times) - 1} snapshots in (0, {span:g}) s, "
                  f"{span:g} s off by {mismatch:.1e} K ({time.time() - started:.1f} s)")
        bar.update()
    bar.close()
    print(f"[done] {written} written, {len(runs) - written} already there -> {source}/*/{EARLY_FILE}")


def offgrid_steps(rng: np.random.Generator, nsteps: int, snap_every: int, parts: int) -> list[int]:
    """Solver steps inside every snapshot interval after the first, ``parts`` per interval, none on a snapshot.

    Interval ``k`` is steps ``k * snap_every + 1 .. (k + 1) * snap_every - 1``, cut off at
    ``nsteps`` when the heating ends inside it, and split into ``parts`` equal runs of
    steps, one drawn uniformly from each (fewer when the interval has fewer steps).
    """
    chosen = []
    for k in range(1, -(-nsteps // snap_every)):
        first, last = k * snap_every + 1, min((k + 1) * snap_every - 1, nsteps)
        if last < first:
            continue
        edges = np.linspace(first, last + 1, min(parts, last - first + 1) + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            chosen.append(int(rng.integers(math.ceil(lo), math.ceil(hi))))
    return chosen


def build_offgrid(args, base: dict) -> None:
    source = args.source or DATA_ROOT / "train_seg_varP_snap0.1"
    runs = sorted(p for p in source.iterdir() if (p / "config.json").exists())
    if not runs:
        raise SystemExit(f"no solver runs under {source}")
    written = 0
    bar = tqdm(total=len(runs), initial=sum((run / OFFGRID_FILE).exists() for run in runs),
               desc=args.kind, unit="run", dynamic_ncols=True)
    for run in runs:
        if (run / OFFGRID_FILE).exists():
            continue
        # The run's own settings, so the re-solve is the run itself, step for step.
        config = json.loads((run / "config.json").read_text())
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        dt, total = float(config["dt_s"]), float(config["total_t_s"])
        _, nsteps, snap_every = heat_torch.snapshot_plan(total, dt, float(config["snap_dt_s"]))
        rng = np.random.default_rng([args.seed, zlib.crc32(run.name.encode())])
        wanted = set(offgrid_steps(rng, nsteps, snap_every, args.per_interval))
        data = np.load(run / DATA_FILE, mmap_mode="r")
        nodes = int(data.shape[0] // (nsteps // snap_every + 1))
        times, fields, checked, mismatch = [], [], 0, 0.0

        def sink(index: int, t: float, T) -> None:
            nonlocal checked, mismatch
            if index in wanted:
                times.append(t)
                fields.append(T[0].reshape(-1).cpu().numpy())
            elif index > 0 and index % snap_every == 0:
                k = index // snap_every
                stored = data[k * nodes : (k + 1) * nodes, 5]
                mismatch = max(mismatch, float(np.abs(T[0].reshape(-1).cpu().numpy() - stored).max()))
                checked += 1

        started = time.time()
        # A snapshot every solver step, so any step can be kept; the sink keeps the drawn ones
        # and checks the stored 0.1 s ones against data_varP.npy.
        solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], dt, total, dt,
                   config["material"], args.device, sink=sink,
                   cuda_graph=args.cuda_graph)
        if len(times) != len(wanted):
            raise SystemExit(f"{run.name}: kept {len(times)} of {len(wanted)} drawn steps")
        if checked != nsteps // snap_every or mismatch > EARLY_TOLERANCE_K:
            raise SystemExit(f"{run.name}: re-solve is {mismatch:.3g} K off the stored snapshots "
                             f"({checked} checked)")
        tmp = run / f"tmp_{OFFGRID_FILE}"
        np.savez(tmp, times=np.array(times),
                 P=np.array([float(schedule.delivered(path, t)) for t in times]),
                 T=np.stack(fields).astype(np.float32))
        tmp.replace(run / OFFGRID_FILE)
        written += 1
        bar.write(f"[run] {run.name}: {len(times)} snapshots between the {config['snap_dt_s']:g} s ones, "
                  f"{checked} stored ones off by {mismatch:.1e} K ({time.time() - started:.1f} s)")
        bar.update()
    bar.close()
    print(f"[done] {written} written, {len(runs) - written} already there -> {source}/*/{OFFGRID_FILE}")


def git_state(directory: Path) -> dict | None:
    """``HEAD`` of the repository holding ``directory`` and whether its work tree differs, or ``None``."""
    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(directory), *command], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return {"repo": git("rev-parse", "--show-toplevel"), "head": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def stored_files(target: Path) -> dict[str, float]:
    """``<run>/<file>`` -> modification time, for every data file of every run under ``target``."""
    if not target.exists():
        return {}
    return {f"{p.parent.name}/{p.name}": p.stat().st_mtime
            for name in (DATA_FILE, EARLY_FILE, OFFGRID_FILE) for p in target.glob(f"*/{name}")}


def copy_sources(target: Path, base_path: Path) -> tuple[str, dict[str, str]]:
    """Copy the generating code and the base config to ``generation_src/<hash>/`` once per version."""
    files = {p.name: p for p in SOURCES} | {"base_config.json": base_path}
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()}
    version = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()[:16]
    copy = target / "generation_src" / version
    if not copy.exists():
        staging = copy.with_name(f"tmp_{version}")
        staging.mkdir(parents=True, exist_ok=True)
        for name, p in files.items():
            shutil.copy2(p, staging / name)
        staging.replace(copy)
    return f"generation_src/{version}", hashes


def record_generation(args, target: Path, base_path: Path, started: float,
                      before: dict[str, float], status: str) -> None:
    """Append what this invocation did, and with what, to ``target / LOG_FILE``."""
    after = stored_files(target)
    copy, hashes = copy_sources(target, base_path)
    entry = {
        "kind": args.kind,
        "status": status,
        "started": datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds"),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "written": sorted(k for k, t in after.items() if before.get(k) != t),
        "git": {"rne-model-training": git_state(PROJECT_ROOT), "rne-kaist": git_state(SIMULATION)},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "base_config": str(base_path),
        "sources_sha256": hashes,
        "source_copy": copy,
    }
    with open(target / LOG_FILE, "a", encoding="utf-8") as log:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[log] {status} -> {target / LOG_FILE} (code: {copy})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("path", "seg", "unseen", "patseg", "edge", "early", "offgrid"))
    parser.add_argument("--source", type=Path, default=None,
                        help="patseg: the whole-path corpus whose segments to cut "
                             "(default: data/train_varP_snap0.1); early, offgrid: the segment "
                             "corpus whose snapshot intervals to fill in "
                             "(default: data/train_seg_varP_snap0.1)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="default: 1 for path, 2 for seg, 3 for unseen")
    parser.add_argument("--random-paths", type=int, default=4, help="unseen: random polylines")
    parser.add_argument("--max-duration", type=float, default=10.5,
                        help="unseen: longest path, s (the trained span is 10.78 s)")
    parser.add_argument("--schedules", type=int, default=8, help="path: power curves per pattern")
    parser.add_argument("--holdout", type=int, default=2, help="path: of those, held out")
    parser.add_argument("--count", type=int, default=100, help="seg: number of segments")
    parser.add_argument("--lengths", type=int, nargs=2, default=[2, 14], help="seg, edge: mm, inclusive")
    parser.add_argument("--area", type=float, nargs=2, default=[3.0, 17.0], help="seg, edge: mm")
    parser.add_argument("--speed", type=float, default=10.0, help="seg, edge: mm/s")
    parser.add_argument("--max-offset", type=float, default=11.0,
                        help="seg, edge: a segment enters its power curve at U(0, this) s")
    parser.add_argument("--per-length", type=int, default=1,
                        help="edge: segments per heading and length")
    parser.add_argument("--end-band", type=float, default=1.0,
                        help="edge: a segment ends U(0, this) mm short of the far side of --area")
    parser.add_argument("--per-interval", type=int, default=3,
                        help="offgrid: snapshots drawn per 0.1 s interval, one in each equal part")
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--freq", type=float, nargs=2, default=[0.1, 1.0], help="Hz")
    parser.add_argument("--p-min", type=float, default=100.0)
    parser.add_argument("--p-max", type=float, default=250.0)
    parser.add_argument("--snap-dt", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="replay each solver step as a CUDA graph (fewer launches; the same "
                             "fields to the bit); needs a CUDA --device")
    args = parser.parse_args()
    if args.cuda_graph and torch.device(args.device).type != "cuda":
        raise SystemExit("--cuda-graph needs a CUDA --device")
    if args.seed is None:
        args.seed = {"path": 1, "seg": 2, "unseen": 3, "patseg": 4, "early": 5, "edge": 6,
                     "offgrid": 7}[args.kind]
    # Resolved here rather than in the builder, so the log lands where the data does.
    if args.kind in ("early", "offgrid"):
        args.source = target = args.source or DATA_ROOT / DEFAULT_OUT[args.kind]
    else:
        args.out = target = args.out or DATA_ROOT / DEFAULT_OUT[args.kind]

    # Grid, time step and material are data/toolpath's, so the new runs sit on
    # exactly the plate the old ones do.
    base_path = DEFAULT_TOOLPATH_DIR / PATTERNS[0] / "config.json"
    base = json.loads(base_path.read_text())
    started, before = time.time(), stored_files(target)
    try:
        {"path": build_paths, "seg": build_segments, "unseen": build_unseen,
         "patseg": build_pattern_segments, "edge": build_edge_segments,
         "early": build_early, "offgrid": build_offgrid}[args.kind](args, base)
    except BaseException as error:
        record_generation(args, target, base_path, started, before, f"failed: {error!r}")
        raise
    record_generation(args, target, base_path, started, before, "completed")


if __name__ == "__main__":
    main()
