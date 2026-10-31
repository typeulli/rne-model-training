"""Score a ``pdon`` and one or more SDoN checkpoints on the same time-varying-power points.

The corpus is rebuilt as ``pdon`` built it -- same directory, seed and validation
fraction, read from the pdon checkpoint -- so the split is the one pdon trained
on, and every model is scored on

* ``val``      every validation point of every train run (pdon has seen the rest
               of each of these runs; an SDoN fitted to single segments has seen
               no whole path at all)
* ``holdout``  every point of every held-out run: power curves no model has seen

reporting RMSE, MAE and max |error| in K, overall and per pattern, with the
parameter counts (SDoN's without its embedding tables).

An SDoN is given each segment's power at its NP + 1 instants from the run's own
schedule (:func:`models.sdon.segments.segments_at` with ``power=``), scaled by the
``max_power`` it was trained with, and its segments' heating times as its
architecture's ``time_mode`` asks.

``--eval-dir`` scores a different directory instead -- e.g. the unseen test paths
of ``make_varP_dataset.py unseen`` -- every run of it, all points, with pdon fed the
sensor grid it was trained on.

    python scripts/compare_pdon_sdon.py --pdon checkpoints/pdon/<run>.pt \\
        --sdon checkpoints/sdon_seg/<run>.pt --out cmp_varP.json
    python scripts/compare_pdon_sdon.py --pdon ... --sdon ... --eval-dir ../data/test_unseen_varP_snap0.1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from models._pathdon import PathDeepONet
from models.pdon.train import VarPowerCorpus
from models.segnet.model import SegNet
from models.sdon.model import SDoN
from models.sdon.segments import Normalisation, heating_times, segments_at
from utils import count_parameters, load_checkpoint, resolve_device


class Tally:
    def __init__(self, device: torch.device) -> None:
        self.device, self.rows = device, {}

    def add(self, key: str, error: torch.Tensor) -> None:
        row = self.rows.setdefault(key, torch.zeros(4, device=self.device, dtype=torch.float64))
        error = error.double()
        row[0] += error.pow(2).sum(); row[1] += error.abs().sum()
        row[2] = torch.maximum(row[2], error.abs().max()); row[3] += error.numel()

    def summary(self) -> dict:
        rows = {k: v.tolist() for k, v in sorted(self.rows.items())}
        total = np.array(list(rows.values()))
        overall = [total[:, 0].sum(), total[:, 1].sum(), total[:, 2].max(), total[:, 3].sum()]
        pack = lambda r: {"rmse": math.sqrt(r[0] / r[3]), "mae": r[1] / r[3], "max": r[2],
                          "points": int(r[3])}
        return {"overall": pack(overall), "patterns": {k: pack(v) for k, v in rows.items()}}


def val_masks(corpus: VarPowerCorpus) -> list[torch.Tensor]:
    nodes = int(np.prod(corpus.shape))
    masks = []
    for condition, index in zip(corpus.train, corpus.val_index):
        mask = torch.zeros(condition["count"], dtype=torch.bool, device=corpus.device)
        mask[index.long()] = True
        masks.append(mask.view(condition["nt"], nodes))
    return masks


@torch.no_grad()
def score_pdon(model: PathDeepONet, corpus: VarPowerCorpus, splits=("val", "holdout"),
               chunk: int = 65536) -> dict:
    out = {}
    for which in splits:
        tally = Tally(corpus.device)
        for condition, index in corpus.points(which):
            for start in range(0, index.numel(), chunk):
                flat = index[start : start + chunk]
                branch = condition["branch"].expand(flat.numel(), -1)
                predicted = model(branch, corpus.decode(condition, flat), None)
                tally.add(condition["pattern"],
                          predicted - condition["field"][flat.long()].unsqueeze(1))
        out[which] = tally.summary()
    return out


@torch.no_grad()
def score_sdon(model: SDoN, payload: dict, corpus: VarPowerCorpus,
               masks: list[torch.Tensor], splits=("val", "holdout")) -> dict:
    arch = payload["architecture"]
    norm = Normalisation.from_dict(arch["normalisation"])
    samples, max_power = arch["power_samples"], float(payload["max_power"])
    nodes = int(np.prod(corpus.shape))
    device = corpus.device
    tensor = lambda a, dt=torch.float32: torch.as_tensor(a, device=device, dtype=dt)
    out = {}
    for which, runs in (("val", corpus.train), ("holdout", corpus.holdout)):
        if which not in splits:
            continue
        tally = Tally(device)
        for r, condition in enumerate(runs):
            times = condition["times"].double().cpu().numpy()
            for step, time in enumerate(times):
                kind, theta, power, elapsed = segments_at(condition["path"], float(time), samples,
                                                          norm, condition["schedule"])
                if arch.get("time_mode", "query") == "segment":
                    index = heating_times(kind, theta, norm) / arch["snapshot_dt"]
                else:
                    index = [time / arch["snapshot_dt"]]
                predicted = model(tensor(kind, torch.long), tensor(theta), tensor(power) / max_power,
                                  tensor(elapsed), torch.zeros(len(kind), device=device, dtype=torch.long),
                                  tensor(index), 1)[0]
                error = predicted - condition["field"][step * nodes : (step + 1) * nodes]
                if which == "val":
                    error = error[masks[r][step]]
                tally.add(condition["pattern"], error)
        out[which] = tally.summary()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdon", type=Path, required=True)
    parser.add_argument("--sdon", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=str, nargs="+", default=None,
                        help="one per --sdon (default: the checkpoint's model directory)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="default: the directory pdon was trained on")
    parser.add_argument("--eval-dir", type=Path, default=None,
                        help="score every run of this directory instead (held-out only)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    labels = args.labels or [p.parent.name for p in args.sdon]
    if len(labels) != len(args.sdon) or len(set(labels) | {"pdon"}) != len(labels) + 1:
        raise SystemExit("need one distinct label per --sdon checkpoint, none of them 'pdon'")

    device = resolve_device(args.device)
    pdon_payload = load_checkpoint(args.pdon, map_location=device)
    data_dir = args.data_dir or Path(pdon_payload["data_dir"])
    torch.manual_seed(pdon_payload["seed"])
    generator = torch.Generator(device=device).manual_seed(pdon_payload["seed"])
    if args.eval_dir is not None:
        data_dir, splits = args.eval_dir, ("holdout",)
        corpus = VarPowerCorpus(data_dir, len(pdon_payload["sensors"]), 0.0, generator, device,
                                torch.float32, pdon_payload["max_power"],
                                sensor_times=np.asarray(pdon_payload["sensors"]),
                                require_train=False)
    else:
        splits = ("holdout", "val")
        corpus = VarPowerCorpus(data_dir, len(pdon_payload["sensors"]), pdon_payload["val_fraction"],
                                generator, device, torch.float32, pdon_payload["max_power"])
    if not np.allclose(corpus.sensors, np.asarray(pdon_payload["sensors"])):
        raise SystemExit("pdon's sensor grid does not match this corpus")
    # Scoring needs the val points, never the train points; on a 12 GB card the
    # 1.6 GB they take is what pushes the SDoN pass into host memory.
    corpus.train_index = None

    pdon = PathDeepONet(**pdon_payload["architecture"]).to(device).eval()
    pdon.load_state_dict(pdon_payload["model"])
    results = {"pdon": {"checkpoint": str(args.pdon), "step": pdon_payload.get("step"),
                        "params": count_parameters(pdon), **score_pdon(pdon, corpus, splits)}}

    masks = val_masks(corpus)
    for label, path in zip(labels, args.sdon):
        payload = load_checkpoint(path, map_location=device)
        arch = payload["architecture"]
        if tuple(arch["grid_shape"]) != tuple(corpus.shape):
            raise SystemExit(f"{label} is on grid {arch['grid_shape']}, the corpus on {corpus.shape}")
        model_class = SegNet if payload.get("model_class") == "SegNet" else SDoN
        model = model_class(**arch).to(device).eval()
        model.load_state_dict(payload["model"])
        # Fewer segments on the grid at once: the same numbers, a quarter of the
        # [segments, nodes, K] working set.
        model.segment_chunk = min(model.segment_chunk, 8)
        torch.cuda.empty_cache()
        rest, embedding = model.count_parameters()
        results[label] = {"checkpoint": str(path), "step": payload.get("step"), "params": rest,
                          "params_embedding": embedding,
                          **score_sdon(model, payload, corpus, masks, splits)}

    names = list(results)
    print(f"\n{data_dir.name}: {len(corpus.train)} train runs, {len(corpus.holdout)} held-out runs")
    print("params: " + "  |  ".join(
        f"{n} {results[n]['params']:,}"
        + (f" (+ {results[n]['params_embedding']:,} embedding)" if "params_embedding" in results[n] else "")
        for n in names) + "\n")
    for metric in ("rmse", "mae", "max"):
        print(f"{metric.upper()} (K)\n")
        print("| split | pattern | points | " + " | ".join(names) + " |")
        print("|---|---|---:|" + "---:|" * len(names))
        for which in splits:
            base = results["pdon"][which]
            for pattern in ["overall", *base["patterns"]]:
                pick = lambda r: r[which]["overall"] if pattern == "overall" else r[which]["patterns"][pattern]
                points = pick(results["pdon"])["points"]
                cells = []
                for n in names:
                    row = pick(results[n])
                    assert row["points"] == points, (n, which, pattern)
                    cells.append(f"{row[metric]:.1f}" if metric == "max" else f"{row[metric]:.3f}")
                print(f"| {which} | {pattern} | {points:,} | " + " | ".join(cells) + " |")
        print()
    if args.out is not None:
        args.out.write_text(json.dumps(results, indent=2))
        print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
