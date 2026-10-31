"""Score a ``don`` checkpoint and one or more SDoN checkpoints on exactly the same points.

Both training loops pick their best checkpoint on their own validation number,
and those two numbers are not computed alike: ``don`` samples 400 000 points per
run with replacement, ``sdon`` takes every one. This script rebuilds the corpus
through :class:`models._pathdon.PathCorpus` with the training seed -- which
reproduces the split both were trained on -- and scores both checkpoints on

* ``val``      every validation point of every trained ``(pattern, power)`` run
* ``holdout``  every point of every run at the held-out power

reporting RMSE, MAE and max |error| in K, overall and per pattern, alongside the
parameter counts the comparison is made at (SDoN's without its embeddings).

``--sdon`` takes any number of ``sdon`` / ``sdon_seg`` checkpoints; each is fed
its segments the way its architecture says (``time_mode``). An ``sdon_seg``
SegCell was fitted to 175 W segments only, so its ``val`` rows -- the other six
powers -- ask it about powers it has never seen.

    python scripts/compare_sdon_don.py --don checkpoints/don/<run>.pt \\
        --sdon checkpoints/sdon/<run>.pt checkpoints/sdon_seg/<run>.pt --out cmp.json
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

from models._pathdon import DEFAULT_TOOLPATH_DIR, PathCorpus, PathDeepONet
from models.sdon.model import SDoN
from models.sdon.segments import Normalisation
from models.sdon.train import SegmentTable, snapshot, train_masks
from utils import count_parameters, load_checkpoint, resolve_device


class Tally:
    """Squared error, absolute error, max and count, per pattern, on the device."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.rows: dict[str, torch.Tensor] = {}

    def add(self, pattern: str, error: torch.Tensor) -> None:
        row = self.rows.setdefault(
            pattern, torch.zeros(4, device=self.device, dtype=torch.float64)
        )
        error = error.double()
        row[0] += error.pow(2).sum()
        row[1] += error.abs().sum()
        row[2] = torch.maximum(row[2], error.abs().max())
        row[3] += error.numel()

    @staticmethod
    def _summary(row: list[float]) -> dict[str, float]:
        squared, absolute, worst, seen = row
        return {"rmse": math.sqrt(squared / seen), "mae": absolute / seen,
                "max": worst, "points": int(seen)}

    def summary(self) -> dict:
        rows = {name: row.tolist() for name, row in sorted(self.rows.items())}
        total = np.array(list(rows.values()))
        overall = [total[:, 0].sum(), total[:, 1].sum(), total[:, 2].max(), total[:, 3].sum()]
        return {"overall": self._summary(overall),
                "patterns": {name: self._summary(row) for name, row in rows.items()}}


@torch.no_grad()
def score_don(model: PathDeepONet, corpus: PathCorpus, chunk: int = 65536) -> dict:
    out = {}
    for which in ("val", "holdout"):
        if which == "val":
            pairs = list(zip(corpus.train, corpus.val_index))
        else:
            pairs = [(c, torch.arange(c.count, device=corpus.device, dtype=torch.int32))
                     for c in corpus.holdout]
        tally = Tally(corpus.device)
        for condition, index in pairs:
            for start in range(0, index.numel(), chunk):
                flat = index[start : start + chunk]
                coords, beam = corpus._decode(condition, flat)
                branch = corpus._branch(condition, flat.numel())
                predicted = model(branch, coords, beam)
                tally.add(condition.pattern,
                          predicted - condition.field[flat.long()].unsqueeze(1))
        out[which] = tally.summary()
    return out


@torch.no_grad()
def score_sdon(model: SDoN, corpus: PathCorpus, table: SegmentTable,
               masks: list[torch.Tensor], chunk: int = 4) -> dict:
    nodes = int(np.prod(corpus.shape))
    out = {}
    for which in ("val", "holdout"):
        samples = table.train if which == "val" else table.holdout
        conditions = corpus.train if which == "val" else corpus.holdout
        tally = Tally(corpus.device)
        for start in range(0, len(samples), chunk):
            block = samples[start : start + chunk]
            for row, sample in zip(model(*table.batch(block)), block):
                condition = conditions[sample.condition]
                error = row - snapshot(condition, sample.step, nodes)
                if which == "val":
                    error = error[~masks[sample.condition][sample.step]]
                tally.add(condition.pattern, error)
        out[which] = tally.summary()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--don", type=Path, required=True)
    parser.add_argument("--sdon", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=str, nargs="+", default=None,
                        help="one per --sdon (default: the checkpoint's model directory)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_TOOLPATH_DIR)
    parser.add_argument("--seed", type=int, default=42, help="the seed both were trained at")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=Path, default=None, help="write the numbers as JSON")
    args = parser.parse_args()

    labels = args.labels or [path.parent.name for path in args.sdon]
    if len(labels) != len(args.sdon) or len(set(labels)) != len(labels):
        raise SystemExit("need one distinct label per --sdon checkpoint")

    device = resolve_device(args.device)
    don_payload = load_checkpoint(args.don, map_location=device)
    holdout = float(don_payload["holdout_power"])
    sdon_payloads = [load_checkpoint(path, map_location=device) for path in args.sdon]
    for label, payload in zip(labels, sdon_payloads):
        if abs(float(payload["holdout_power"]) - holdout) > 1e-9:
            raise SystemExit(f"{label} is scored at a different power from don's holdout")

    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sensors = len(don_payload["sensors"])
    corpus = PathCorpus(args.data_dir, holdout_power=holdout, sensors=sensors,
                        val_fraction=args.val_fraction, generator=generator,
                        device=device, dtype=torch.float32)
    if not np.allclose(corpus.sensors, np.asarray(don_payload["sensors"])):
        raise SystemExit("don's sensor grid does not match this corpus")
    masks = train_masks(corpus)

    don = PathDeepONet(**don_payload["architecture"]).to(device)
    don.load_state_dict(don_payload["model"])
    don.eval()
    results = {"don": {"checkpoint": str(args.don), "step": don_payload.get("step"),
                       "params": count_parameters(don), **score_don(don, corpus)}}

    for label, path, payload in zip(labels, args.sdon, sdon_payloads):
        architecture = payload["architecture"]
        if tuple(architecture["grid_shape"]) != tuple(corpus.shape):
            raise SystemExit(f"{label} was built for grid {architecture['grid_shape']}, "
                             f"the corpus is {corpus.shape}")
        if abs(float(payload["max_power"]) - corpus.max_power) > 1e-9:
            raise SystemExit(f"{label} scales power by {payload['max_power']}, "
                             f"the corpus's largest is {corpus.max_power}")
        model = SDoN(**architecture).to(device)
        model.load_state_dict(payload["model"])
        model.eval()
        table = SegmentTable(corpus, architecture["power_samples"],
                             Normalisation.from_dict(architecture["normalisation"]),
                             device, torch.float32,
                             time_mode=architecture.get("time_mode", "query"),
                             time_step=architecture["snapshot_dt"])
        rest, embedding = model.count_parameters()
        results[label] = {"checkpoint": str(path), "step": payload.get("step"),
                          "params": rest, "params_embedding": embedding,
                          **score_sdon(model, corpus, table, masks)}

    names = list(results)
    print(f"\nholdout {holdout:g} W, seed {args.seed}, val fraction {args.val_fraction}")
    print("params: " + "  |  ".join(
        f"{n} {results[n]['params']:,}"
        + (f" (+ {results[n]['params_embedding']:,} embedding)"
           if "params_embedding" in results[n] else "")
        for n in names) + "\n")
    for metric in ("rmse", "mae", "max"):
        print(f"{metric.upper()} (K)\n")
        print("| split | pattern | points | " + " | ".join(names) + " |")
        print("|---|---|---:|" + "---:|" * len(names))
        for which in ("val", "holdout"):
            base = results["don"][which]
            for pattern in ["overall", *base["patterns"]]:
                pick = lambda r: r[which]["overall"] if pattern == "overall" else r[which]["patterns"][pattern]
                points = pick(results["don"])["points"]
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
