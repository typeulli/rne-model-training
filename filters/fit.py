"""Fit the Fourier post-filters to a ceded SegNet + PkSegNet pair on the train-split whole paths.

The 24 train-split runs of ``train_varP_snap0.1`` (the pair never saw whole paths) give each
kind's statistics, kept per path shape (``nested_l``, ``raster``, ... -- the run name without
its ``_s<seed>``). ``lam`` is picked by leave-one-shape-out cross-validation, scored from the
statistics alone, then each filter is refit on all the runs and written to
``<out-dir>/fourier-<kind>-<tag>-<stamp>.pt`` with its cross-validation table.

    python filters/fit.py --ceded checkpoints/segnet/<ceded>.pt --patch checkpoints/pksegnet/<patch>.pt
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from filters.fourier import KINDS, FourierFilter
from models.pksegnet.agent import build_agent as build_blended
from utils import DEFAULT_CHECKPOINT_DIR, load_checkpoint, resolve_device

DATA = PROJECT_ROOT.parent / "data" / "train_varP_snap0.1"
LAMS = tuple(10.0 ** e for e in range(-9, 1))


def train_runs() -> dict[str, Path]:
    manifest = json.loads((DATA / "manifest.json").read_text())
    return {run["run"]: DATA / run["run"] for run in manifest["runs"] if run["split"] == "train"}


def shape_of(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ceded", type=Path, required=True, help="the ceded SegNet of the pair")
    parser.add_argument("--patch", type=Path, required=True, help="the PkSegNet of the pair")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    parser.add_argument("--lams", type=float, nargs="+", default=list(LAMS),
                        help="ridge strengths to cross-validate (default: 1e-9 ... 1)")
    parser.add_argument("--M", type=int, default=3, help="frames each side for the time filters (default: 3)")
    parser.add_argument("--tag", type=str, default="offgrid", help="names the pair in the file name")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR / "filters")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    offset = float(load_checkpoint(args.ceded, map_location="cpu")["model"]["temperature_offset"])
    runs = train_runs()
    stats: dict[str, dict[str, list]] = {kind: {} for kind in args.kinds}
    filters: dict[str, FourierFilter] = {}
    dt = None
    for name, directory in runs.items():
        t0 = time.time()
        agent = build_blended(args.ceded, args.patch, directory / "toolpath.json", directory / "power.json",
                              device=device)
        nx, ny, nz = agent.grid_shape
        nodes = nx * ny * nz
        rows = np.load(directory / "data_varP.npy", mmap_mode="r")
        times = np.asarray(rows[::nodes, 3], dtype=float)
        step = float(np.median(np.diff(times)))
        if dt is None:
            dt = step
            filters = {kind: FourierFilter(kind, (nx, ny, nz), offset, dt, args.M, device=device)
                       for kind in args.kinds}
        elif abs(step - dt) > 1e-6:
            raise SystemExit(f"{name}: snapshots {step:g} s apart, the others {dt:g} s")
        truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes), device=device)
        with torch.no_grad():
            predicted = agent.fields_at(times)
        for kind, post in filters.items():
            piece = post.statistics(times, predicted, truth)
            have = stats[kind].get(shape_of(name))
            stats[kind][shape_of(name)] = list(piece) if have is None else [h + p for h, p in zip(have, piece)]
        del agent, truth, predicted
        torch.cuda.empty_cache()
        print(f"[{name}] {len(times)} frames, {time.time() - t0:.0f} s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for kind, post in filters.items():
        shapes = stats[kind]
        total = [sum(s[i] for s in shapes.values()) for i in range(4)]
        samples = total[3]
        plain = sum(post.sse(post.identity(), *s[:3]) for s in shapes.values())
        table = []
        for lam in args.lams:
            error = sum(post.sse(post.solve(total[0] - s[0], total[1] - s[1], lam), *s[:3]) for s in shapes.values())
            table.append([lam, math.sqrt(max(error, 0.0) / samples)])
        best = min(table, key=lambda row: row[1])[0]
        post.theta = post.solve(total[0], total[1], best)
        out = args.out_dir / f"fourier-{kind}-{args.tag}-{stamp}.pt"
        torch.save({**post.state(), "lam": best, "cv": table, "cv_plain": math.sqrt(plain / samples),
                    "ceded": str(args.ceded), "patch": str(args.patch), "fit_runs": list(runs),
                    "shapes": list(shapes)}, out)
        print(f"\n{kind}: leave-one-shape-out RMSE on the filtered values, no filter {math.sqrt(plain / samples):.4f} K")
        for lam, rmse in table:
            print(f"  lam {lam:7.0e}  {rmse:.4f} K{'   <- picked' if lam == best else ''}")
        print(f"  -> {out}", flush=True)


if __name__ == "__main__":
    main()
