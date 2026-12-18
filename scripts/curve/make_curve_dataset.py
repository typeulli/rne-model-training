"""Build the arc fine-tuning test's corpus, apart from every other corpus: ``data/curve/``.

``arcs``   ``--count`` random constant-radius arcs, each heated alone from ambient under a
           power curve entered at a random point of itself, as ``make_varP_dataset.py seg``'s
           straight segments are: radius U(1.5, 7) mm, length U(2, min(14, pi R)) mm cut to
           0.1 mm (so at most a half turn, and at most the 1.4 s a SegCell's tables cover),
           left or right, starting along one of the four axes anywhere the whole arc stays
           inside ``--area``, lit, at ``--speed``. One solve per arc keeps every snapshot the
           straight corpus holds across its three files -- every 0.1 s, every 0.01 s inside
           the first 0.1 s (``early``), ``--per-interval`` solver steps inside each later
           0.1 s interval (``offgrid``, drawn as ``make_varP_dataset.py offgrid`` draws them)
           -- and the arc's end. -> ``data/curve/train_arc/arc_<nnn>/``
``paths``  the evaluation paths, each under ``--schedules`` new power curves from t = 0,
           stored every 0.1 s from t = 0, as ``data/test_unseen_varP_snap0.1``'s are:

           ``serpentine_arc``  tracks along x 3 mm apart, turned by R 1.5 mm half circles
                               (a DED rounded turn)
           ``concentric``      circle contours of R 6, 4.5, 3, 1.5 mm about the plate
                               centre, outside in, a dark jump between them
           ``spiral_arc``      half circles of R 1.5, 3, 4.5, 6 mm about two centres 1.5 mm
                               apart, an Archimedean spiral built of arcs
           ``border_raster``   a border with R 2 mm rounded corners, then a raster of 4
                               hatches inside it (an LPBF border + hatch)

           Every arc is split into pieces of at most 180 degrees and 14 mm, whole quarter
           turns where it is one, so every piece starts along an axis as the trained ones
           do (:class:`models._arcseg.moves.PathBuilder`).
           -> ``data/curve/eval_paths/<name>_s<k>/``

The solver is ``make_varP_dataset.py``'s ``solve_varP``, imported, given the path as a
dense polyline (:meth:`models._arcseg.moves.MovePath.to_toolpath`, ``--step-deg`` of turn a
chord, each chord timed as its arc). A run directory holds ``arcpath.json`` (the moves),
``toolpath.json`` (the polyline the solver was given), ``power.json``, ``config.json``,
``times.npy``, ``T_float32.npy`` ``[snapshots, nodes]`` (in the solver's node order) and
``snapshots.json`` (each snapshot's step, kind and delivered power). Finished runs are kept
on a rerun. Each invocation writes the corpus's ``manifest.json`` with its arguments, the
SHA-256 of the code that made the data and the git state.

    python scripts/curve/make_curve_dataset.py arcs    # -> data/curve/train_arc
    python scripts/curve/make_curve_dataset.py paths   # -> data/curve/eval_paths
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
from tqdm import tqdm

from dataset import DATA_ROOT
from make_varP_dataset import (PATTERNS, SOURCES, git_state, offgrid_steps, solve_varP,  # noqa: E402
                               write_run_files)
from models._arcseg.moves import Move, MovePath, PathBuilder
from models._pathdon import DEFAULT_TOOLPATH_DIR, SIMULATION
from models._varpower import PowerSchedule

import heat_torch  # noqa: E402  (make_varP_dataset put the solver on sys.path)

CURVE_ROOT = DATA_ROOT / "curve"
OUT = {"arcs": CURVE_ROOT / "train_arc", "paths": CURVE_ROOT / "eval_paths"}
EARLY_DT = 0.01
CODE = (Path(__file__).resolve(), PROJECT_ROOT / "models" / "_arcseg" / "moves.py", *SOURCES)


def done(run: Path) -> bool:
    return all((run / name).exists() for name in ("config.json", "times.npy", "T_float32.npy",
                                                   "snapshots.json"))


def save_run(run: Path, moves: MovePath, path, schedule: PowerSchedule, base: dict, total_t: float,
             snap_dt: float, nsnaps: int, times: list[float], fields: list[np.ndarray],
             steps: list[int], kinds: list[str]) -> None:
    """Every file of one run; the arrays through a temporary name, so a run is either whole or absent."""
    write_run_files(run, path, schedule, base, total_t, snap_dt, nsnaps)
    moves.save(run / "arcpath.json")
    order = np.argsort(np.asarray(times), kind="stable")
    for name, array in (("T_float32.npy", np.stack(fields).astype(np.float32)[order]),
                        ("times.npy", np.asarray(times, dtype=float)[order])):
        staging = run / f"tmp_{name}"
        np.save(staging, array)
        staging.replace(run / name)
    (run / "snapshots.json").write_text(json.dumps({
        "step": [int(steps[i]) for i in order], "kind": [kinds[i] for i in order],
        "delivered_W": [float(schedule.delivered(path, times[i])) for i in order]}, indent=1))


def sample_arc(rng: np.random.Generator, area: tuple[float, float], speed: float) -> Move:
    lo, hi = area
    while True:
        radius = float(rng.uniform(1.5, 7.0))
        length = math.floor(rng.uniform(2.0, min(14.0, math.pi * radius)) * 10.0) / 10.0
        if length < 2.0:
            continue
        heading = math.radians(90.0 * int(rng.integers(4)))
        c, s = round(math.cos(heading)), round(math.sin(heading))
        left = bool(rng.random() < 0.5)
        x0, y0 = (round(float(v), 3) for v in rng.uniform(lo, hi, size=2))
        move = Move(x0, y0, float(c), float(s), length, (1.0 if left else -1.0) / radius, speed, True)
        xs, ys = move.point(np.linspace(0.0, length, 401))
        if xs.min() >= lo and xs.max() <= hi and ys.min() >= lo and ys.max() <= hi:
            return move


def build_arcs(args, base: dict) -> list[dict]:
    out = OUT["arcs"]
    rng = np.random.default_rng(args.seed)
    dt = float(base["dt_s"])
    snap_every, early_every = int(round(args.snap_dt / dt)), int(round(EARLY_DT / dt))
    runs = []
    made = sum(done(out / f"arc_{i:03d}") for i in range(args.count))
    bar = tqdm(total=args.count, initial=made, desc="arcs", unit="run", dynamic_ncols=True)
    for index in range(args.count):
        move = sample_arc(rng, tuple(args.area), args.speed)
        schedule = PowerSchedule.sample(rng, args.components, tuple(args.freq),
                                        rng.uniform(0.0, args.max_offset), args.p_min, args.p_max)
        run = out / f"arc_{index:03d}"
        radius = 1.0 / abs(move.kappa)
        runs.append({"run": run.name, "radius_mm": radius, "length_mm": move.length,
                     "turn_deg": math.degrees(move.length / radius), "left": move.kappa > 0,
                     "start_mm": [move.x0, move.y0], "heading": [move.c, move.s],
                     "power_offset_s": schedule.offset})
        if done(run):
            continue
        moves = MovePath(run.name, [move], {"pattern": "arc", "note": "one lit arc, heated alone"})
        path = moves.to_toolpath(args.step_deg)
        total_t = path.duration
        nsnaps, nsteps, _ = heat_torch.snapshot_plan(total_t, dt, args.snap_dt)
        # Which solver steps to keep, and as what; a step kept twice is kept as the first.
        wanted: dict[int, str] = {}
        for n in range(snap_every, nsteps + 1, snap_every):
            wanted[n] = "grid"
        for n in range(early_every, min(snap_every, nsteps + 1), early_every):
            wanted.setdefault(n, "early")
        draw = np.random.default_rng([args.seed, zlib.crc32(run.name.encode())])
        for n in offgrid_steps(draw, nsteps, snap_every, args.per_interval):
            wanted.setdefault(n, "offgrid")
        wanted.setdefault(nsteps, "end")
        times, fields, steps, kinds = [], [], [], []

        def sink(step: int, t: float, T) -> None:
            if step in wanted:
                times.append(float(t))
                fields.append(T[0].reshape(-1).cpu().numpy().astype(np.float32))
                steps.append(step)
                kinds.append(wanted[step])

        run.mkdir(parents=True, exist_ok=True)
        # A snapshot every solver step, so any step can be kept.
        solve_varP([schedule], path, base["domain_mm"], base["ele_size_mm"], dt, total_t, dt,
                   base["material"], args.device, sink=sink, cuda_graph=args.cuda_graph)
        if len(times) != len(wanted):
            raise SystemExit(f"{run.name}: kept {len(times)} of {len(wanted)} steps")
        save_run(run, moves, path, schedule, base, total_t, args.snap_dt, nsnaps, times, fields,
                 steps, kinds)
        bar.write(f"[run] {run.name}  R {radius:4.2f} mm  {move.length:4.1f} mm "
                  f"({math.degrees(move.length / radius):5.1f} deg {'L' if move.kappa > 0 else 'R'})  "
                  f"{len(times)} snapshots")
        bar.update()
    bar.close()
    return runs


def eval_paths(speed: float, jump: float) -> dict[str, MovePath]:
    paths = {}

    b = PathBuilder(4.5, 3.0, 0.0)
    for i in range(5):
        b.line(11.0, speed)
        if i < 4:
            b.arc(1.5, 180.0, left=(i % 2 == 0), speed=speed)
    paths["serpentine_arc"] = b.build("serpentine_arc", {"pattern": "serpentine_arc"})

    b = PathBuilder(16.0, 10.0, 90.0)
    for j, radius in enumerate((6.0, 4.5, 3.0, 1.5)):
        if j:
            b.to(10.0 + radius, 10.0, jump).face(90.0)
        b.arc(radius, 360.0, left=True, speed=speed)
    paths["concentric"] = b.build("concentric", {"pattern": "concentric"})

    b = PathBuilder(10.75, 10.0, 90.0)
    for k in range(1, 5):
        b.arc(1.5 * k, 180.0, left=True, speed=speed)
    paths["spiral_arc"] = b.build("spiral_arc", {"pattern": "spiral_arc"})

    b = PathBuilder(5.0, 3.0, 0.0)
    for _ in range(4):
        b.line(10.0, speed).arc(2.0, 90.0, left=True, speed=speed)
    for y in (5.5, 8.5, 11.5, 14.5):
        b.to(5.5, y, jump).face(0.0).line(9.0, speed)
    paths["border_raster"] = b.build("border_raster", {"pattern": "border_raster"})
    return paths


def build_paths(args, base: dict) -> list[dict]:
    out = OUT["paths"]
    rng = np.random.default_rng(args.seed)
    runs = []
    for name, moves in eval_paths(args.speed, args.jump_speed).items():
        lo, hi = args.area
        xs = np.concatenate([m.point(np.linspace(0.0, m.length, 101))[0] for m in moves.moves])
        ys = np.concatenate([m.point(np.linspace(0.0, m.length, 101))[1] for m in moves.moves])
        if xs.min() < lo - 1e-9 or xs.max() > hi + 1e-9 or ys.min() < lo - 1e-9 or ys.max() > hi + 1e-9:
            raise SystemExit(f"{name} leaves the area {args.area}")
        schedules = [PowerSchedule.sample(rng, args.components, tuple(args.freq), 0.0,
                                          args.p_min, args.p_max) for _ in range(args.schedules)]
        dirs = [out / f"{name}_s{k}" for k in range(args.schedules)]
        arcs = sum(m.is_arc for m in moves.moves)
        for k, d in enumerate(dirs):
            runs.append({"run": d.name, "pattern": name, "schedule": k, "split": "holdout",
                         "duration_s": round(moves.duration, 6), "moves": len(moves.moves),
                         "arc_moves": arcs, "lit_moves": int(moves.on.sum())})
        if all(done(d) for d in dirs):
            print(f"[skip] {name}: already solved")
            continue
        path = moves.to_toolpath(args.step_deg)
        total_t = path.duration
        nsnaps, _, _ = heat_torch.snapshot_plan(total_t, base["dt_s"], args.snap_dt)
        times, fields = [], [[] for _ in dirs]

        def sink(index: int, t: float, T) -> None:
            times.append(float(t))
            for row, kept in enumerate(fields):
                kept.append(T[row].reshape(-1).cpu().numpy().astype(np.float32))

        started = time.time()
        solve_varP(schedules, path, base["domain_mm"], base["ele_size_mm"], base["dt_s"], total_t,
                   args.snap_dt, base["material"], args.device, sink=sink, cuda_graph=args.cuda_graph)
        if len(times) != nsnaps:
            raise SystemExit(f"{name}: {len(times)} snapshots, expected {nsnaps}")
        snap_every = int(round(args.snap_dt / base["dt_s"]))
        for d, schedule, kept in zip(dirs, schedules, fields):
            d.mkdir(parents=True, exist_ok=True)
            save_run(d, moves, path, schedule, base, total_t, args.snap_dt, nsnaps, times, kept,
                     [i * snap_every for i in range(nsnaps)], ["grid"] * nsnaps)
        print(f"[run] {name}: {len(moves.moves)} moves ({arcs} arcs), {len(path.on)} polyline chords, "
              f"{moves.duration:.2f} s, {nsnaps} snapshots x {len(dirs)} curves "
              f"({time.time() - started:.0f} s)", flush=True)
    return runs


def sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("arcs", "paths"))
    parser.add_argument("--seed", type=int, default=None, help="default: 21 for arcs, 22 for paths")
    parser.add_argument("--count", type=int, default=200, help="arcs: number of arcs")
    parser.add_argument("--schedules", type=int, default=2, help="paths: power curves per path")
    parser.add_argument("--area", type=float, nargs=2, default=[3.0, 17.0], help="mm")
    parser.add_argument("--speed", type=float, default=10.0, help="lit moves, mm/s")
    parser.add_argument("--jump-speed", type=float, default=30.0, help="paths: dark jumps, mm/s")
    parser.add_argument("--step-deg", type=float, default=5.0,
                        help="largest turn of one chord of the solver's polyline, degrees")
    parser.add_argument("--max-offset", type=float, default=11.0,
                        help="arcs: where in its power curve an arc starts, U(0, this) s")
    parser.add_argument("--per-interval", type=int, default=3,
                        help="arcs: snapshots drawn per later 0.1 s interval, one in each equal part")
    parser.add_argument("--components", type=int, default=3)
    parser.add_argument("--freq", type=float, nargs=2, default=[0.1, 1.0], help="Hz")
    parser.add_argument("--p-min", type=float, default=100.0)
    parser.add_argument("--p-max", type=float, default=250.0)
    parser.add_argument("--snap-dt", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="replay each solver step as a CUDA graph (the same data to the bit)")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = {"arcs": 21, "paths": 22}[args.kind]
    out = OUT[args.kind]
    out.mkdir(parents=True, exist_ok=True)
    # The plate, grid, time step and material of data/toolpath, as make_varP_dataset.py takes them.
    base_path = DEFAULT_TOOLPATH_DIR / PATTERNS[0] / "config.json"
    base = json.loads(base_path.read_text())
    started = time.time()
    runs = (build_arcs if args.kind == "arcs" else build_paths)(args, base)
    manifest = {
        "kind": {"arcs": "single constant-radius arcs heated alone, time-varying power",
                 "paths": "curved evaluation paths, time-varying power"}[args.kind],
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "base_config": str(base_path),
        "code_sha256": {str(f.relative_to(f.parents[2] if f.is_relative_to(SIMULATION) else PROJECT_ROOT)): sha256(f)
                        for f in CODE},
        "git": {"rne-model-training": git_state(PROJECT_ROOT), "rne-kaist": git_state(SIMULATION)},
        "seconds": round(time.time() - started, 1),
        "runs": runs,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
