"""The solver-step residual of fine-tuned arc pairs on the held-out arc runs, over every solver step.

``R(t) = F(t + dt) - Heun(F(t), t)`` (:mod:`models._segresidual`) of the blended field of
one arc heated alone, in K a step, at every ``(run, solver step n)`` pair -- all of them,
not a sample, so no single pair decides the number -- of the held-out runs (the ones the
fine-tuning validated on, each checkpoint's ``val_runs``, the same for every seed-42 run)
and, separately, of the training runs (the ones its physics term drew from). With
``--start`` the arc pair at its starting point (the straight move's weights copied) is
scored too, for reference.

Reported per model: the root mean square over every node of every pair (what
``pksegnet_joint``'s ``val/residual_K`` is, over its sample), the same without the first
step (``n = 0``, the step out of the ambient start), the largest |R| at any node, and the
share of the sum of squares from the worst pair.

    python scripts/curve/residual_curve.py --arc A.pt B.pt --label lambda0 pinn --start
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from dataset import DATA_ROOT
from models._arcseg.agent import FINAL_RUN, load_pair
from models._arcseg.data import ArcSolverResidual
from models._arcseg.model import ArcBlendedSegNet
from models._arcseg.moves import ARC
from models.sdon.segments import Normalisation
from utils import DEFAULT_FIGURES_DIR, resolve_device

CEDED = PROJECT_ROOT / "checkpoints" / "segnet" / f"segnet-{FINAL_RUN}.pt"
PATCH = PROJECT_ROOT / "checkpoints" / "pksegnet" / f"pksegnet-{FINAL_RUN}.pt"


def pairs_input(res: ArcSolverResidual, chunk: list[tuple[int, int]]) -> tuple:
    """:meth:`SolverResidual.draw`'s tuple for these ``(run, n)`` pairs, ``len(chunk) == res.batch``."""
    rows_theta, rows_power, rows_index, rows_owner = [], [], [], []
    for i, (run, n) in enumerate(chunk):
        for owner, time in ((i, n * res.dt), (res.batch + i, (n + 1) * res.dt)):
            segment = res._segment(run, float(time))
            if segment is None:
                continue  # t = 0: the field is the ambient start
            rows_theta.append(segment[0])
            rows_power.append(segment[1])
            rows_index.append(segment[2])
            rows_owner.append(owner)
    tensor = lambda rows, dtype=None: torch.as_tensor(np.asarray(rows), device=res.device,
                                                      dtype=dtype or res.dtype)
    kind = torch.full((len(rows_owner),), ARC, device=res.device, dtype=torch.long)
    times = [(int(run), float(n * res.dt)) for run, n in chunk]
    return (kind, tensor(rows_theta), tensor(rows_power), tensor(rows_owner, torch.long),
            tensor(rows_index), times)


@torch.no_grad()
def score(blend: ArcBlendedSegNet, res: ArcSolverResidual, pairs: list[tuple[int, int]]) -> dict:
    squares = np.zeros(len(pairs))
    worst = 0.0
    nodes = int(np.prod(res.shape))
    for start in range(0, len(pairs), res.batch):
        chunk = pairs[start : start + res.batch]
        real = len(chunk)
        chunk = chunk + [chunk[-1]] * (res.batch - real)  # filled up, the copies not counted
        residual = res.residual(blend, pairs_input(res, chunk))[:real] / res.scale  # K a step
        squares[start : start + real] = residual.double().pow(2).flatten(1).sum(1).cpu().numpy()
        worst = max(worst, float(residual.abs().max()))
    first = np.array([n == 0 for _, n in pairs])
    return {
        "rms_K": math.sqrt(squares.sum() / (len(pairs) * nodes)),
        "rms_K_without_first_step": math.sqrt(squares[~first].sum() / ((~first).sum() * nodes)),
        "max_abs_K": worst,
        "worst_pair_share": float(squares.max() / squares.sum()),
        "worst_pair": list(pairs[int(squares.argmax())]),
        "pairs": len(pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arc", type=Path, nargs="+", required=True, help="fine-tuned arc weights")
    parser.add_argument("--label", nargs="+", default=None, help="a name for each --arc")
    parser.add_argument("--start", action="store_true", help="also score the arc pair's starting point")
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "curve" / "train_arc")
    parser.add_argument("--batch", type=int, default=16, help="pairs a forward pass")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURES_DIR / "eval" / "curve" / "residual.json")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    labels = args.label or [p.stem for p in args.arc]
    if len(labels) != len(args.arc):
        raise SystemExit("give one --label per --arc")
    device = resolve_device(args.device)
    torch.set_default_dtype(torch.float32)

    held = None
    for file in args.arc:
        names = torch.load(file, map_location="cpu", weights_only=False)["val_runs"]
        if held is not None and names != held:
            raise SystemExit(f"{file.name} was validated on other runs")
        held = names
    every = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())  # as ArcRuns lists them
    splits = {"held_out": [p for p in every if p.name in held],
              "train": [p for p in every if p.name not in held]}
    if len(splits["held_out"]) != len(held):
        raise SystemExit(f"not every held-out run is under {args.data_dir}")
    config = json.loads((every[0] / "config.json").read_text())
    grid = config["grid"]

    models = ([("start", None)] if args.start else []) + list(zip(labels, args.arc))
    results, scorers = {split: {} for split in splits}, {}
    for label, file in models:
        base, patch, info = load_pair(CEDED, PATCH, device, arc=file)
        blend = ArcBlendedSegNet(base, patch)
        for split, runs in splits.items():
            if split not in scorers:
                norm = Normalisation.from_dict(base.normalisation)
                res = ArcSolverResidual(runs, config, (grid["nx"], grid["ny"], grid["nz"]), base.power_samples,
                                        norm, info["max_power"], float(config["snap_dt_s"]),
                                        float(base.temperature_scale),
                                        (base.steps - 1) * float(config["snap_dt_s"]),
                                        args.batch, 0, device, torch.float32)
                scorers[split] = (res, [(r, n) for r in range(len(runs)) for n in range(int(res.counts[r]))])
            res, pairs = scorers[split]
            results[split][label] = {"arc": str(file) if file else None, **score(blend, res, pairs)}
            r = results[split][label]
            r["worst_pair"] = [runs[r["worst_pair"][0]].name, r["worst_pair"][1]]
            print(f"[{split} {label}] residual RMS {r['rms_K']:.4f} K/step (without the first step "
                  f"{r['rms_K_without_first_step']:.4f}), max {r['max_abs_K']:.2f} K, worst pair "
                  f"{r['worst_pair']} holds {r['worst_pair_share'] * 100:.1f} % of the squares; "
                  f"{r['pairs']} pairs", flush=True)
        del base, patch, blend
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"held_out_runs": held, "results": results}, indent=2))
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
