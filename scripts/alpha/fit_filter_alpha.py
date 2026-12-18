"""Refit the depth post-filter for another material, as ``filters/fit.py`` fits it for the original one.

The 24 train-split runs of ``train_varP_snap0.1`` are solved again with ``k`` and/or ``rho``
scaled (``make_varP_dataset.solve_varP``, the plain loop), each kept on the device only long
enough to add its statistics -- nothing is written but the filter. The pair predicts each run
with its computed parts switched to that material (``eval_alpha.Pair``, the weights as
trained). ``lam`` is picked by leave-one-shape-out cross-validation and the filter refit on
all 24 runs, written to ``checkpoints/filters/fourier-depth-alpha-<variant>-<stamp>.pt``.

    python scripts/alpha/fit_filter_alpha.py rhocp2 --scale-rho 2
    python scripts/alpha/fit_filter_alpha.py k05 --scale-k 0.5
    python scripts/alpha/fit_filter_alpha.py check --check raster_s0    # scales 1: the solve against the stored truth
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "alpha"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval_alpha import Pair  # noqa: E402
from filters.fit import LAMS, shape_of, train_runs  # noqa: E402
from filters.fourier import FourierFilter  # noqa: E402
from make_varP_dataset import heat_torch, solve_varP  # noqa: E402
from models._pathdon import Toolpath  # noqa: E402
from models._varpower import PowerSchedule  # noqa: E402
from models.pksegnet.agent import PkSegNetAgent  # noqa: E402
from utils import DEFAULT_CHECKPOINT_DIR, resolve_device  # noqa: E402


class Collect:
    """A ``solve_varP`` sink that keeps every snapshot on the device, float32, z fastest."""

    def __init__(self, nsnaps: int, nodes: int, device) -> None:
        self.fields = torch.empty(nsnaps, nodes, device=device, dtype=torch.float32)
        self.times = np.zeros(nsnaps)

    def __call__(self, index: int, t: float, T) -> None:
        self.fields[index] = T[0].reshape(-1).to(torch.float32)
        self.times[index] = t


def solve(directory: Path, scale_k: float, scale_rho: float, device) -> tuple[dict, np.ndarray, torch.Tensor]:
    config = json.loads((directory / "config.json").read_text())
    material = dict(config["material"])
    material["k_W_mmK"] *= scale_k
    material["rho_g_mm3"] *= scale_rho
    path = Toolpath.load(directory / "toolpath.json")
    schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
    total_t, snap_dt = float(config["total_t_s"]), float(config["snap_dt_s"])
    nsnaps, _, _ = heat_torch.snapshot_plan(total_t, config["dt_s"], snap_dt)
    nx, ny, nz = (int(round(L / config["ele_size_mm"])) + 1 for L in config["domain_mm"])
    sink = Collect(nsnaps, nx * ny * nz, device)
    solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], config["dt_s"],
               total_t, snap_dt, material, str(device), sink=sink)
    return material, sink.times, sink.fields


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant")
    parser.add_argument("--scale-k", type=float, default=1.0)
    parser.add_argument("--scale-rho", type=float, default=1.0)
    parser.add_argument("--check", type=str, default=None, help="one run: solve it and compare with its stored truth")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR / "filters")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    runs = train_runs()

    if args.check:
        directory = runs[args.check]
        _, times, fields = solve(directory, 1.0, 1.0, device)
        nodes = fields.shape[1]
        rows = np.load(directory / "data_varP.npy", mmap_mode="r")
        stored = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(-1, nodes), device=device)
        print(f"[check] {args.check}: max |solve - stored| {float((fields - stored).abs().max()):.2e} K, "
              f"times match {np.allclose(times, np.asarray(rows[::nodes, 3]), atol=1e-9)}")
        return

    pair = Pair(device)
    offset = float(pair.base["model"]["temperature_offset"])
    shape = tuple(pair.base["field_shape"])
    post, stats, dt = None, {}, None
    for name, directory in runs.items():
        start = time.perf_counter()
        material, times, truth = solve(directory, args.scale_k, args.scale_rho, device)
        path = Toolpath.load(directory / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
        base, patch = pair.models(material)
        agent = PkSegNetAgent(base, patch, path, schedule, float(pair.base["max_power"]), pair.base["bounds"],
                              shape=shape, device=device)
        step = float(np.median(np.diff(times)))
        if post is None:
            dt = step
            post = FourierFilter("depth", shape, offset, dt, 3, device=device)
        elif abs(step - dt) > 1e-6:
            raise SystemExit(f"{name}: snapshots {step:g} s apart, the others {dt:g} s")
        with torch.no_grad():
            predicted = agent.fields_at(times)
        piece = post.statistics(times, predicted, truth)
        have = stats.get(shape_of(name))
        stats[shape_of(name)] = list(piece) if have is None else [h + p for h, p in zip(have, piece)]
        del agent, truth, predicted
        torch.cuda.empty_cache()
        print(f"[{name}] {len(times)} frames, {time.perf_counter() - start:.0f} s", flush=True)

    total = [sum(s[i] for s in stats.values()) for i in range(4)]
    samples = total[3]
    plain = sum(post.sse(post.identity(), *s[:3]) for s in stats.values())
    table = []
    for lam in LAMS:
        error = sum(post.sse(post.solve(total[0] - s[0], total[1] - s[1], lam), *s[:3]) for s in stats.values())
        table.append([lam, math.sqrt(max(error, 0.0) / samples)])
    best = min(table, key=lambda row: row[1])[0]
    post.theta = post.solve(total[0], total[1], best)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"fourier-depth-alpha-{args.variant}-{time.strftime('%Y%m%d-%H%M%S')}.pt"
    torch.save({**post.state(), "lam": best, "cv": table, "cv_plain": math.sqrt(plain / samples),
                "scale_k": args.scale_k, "scale_rho": args.scale_rho, "fit_runs": list(runs),
                "shapes": list(stats)}, out)
    print(f"\nleave-one-shape-out RMSE on the filtered values, no filter {math.sqrt(plain / samples):.4f} K")
    for lam, rmse in table:
        print(f"  lam {lam:7.0e}  {rmse:.4f} K{'   <- picked' if lam == best else ''}")
    print(f"  -> {out}", flush=True)


if __name__ == "__main__":
    main()
