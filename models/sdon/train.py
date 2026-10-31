"""Train SDoN: one shared SegCell per path segment, joined by the heat semigroup.

Invoked through the top-level dispatcher::

    python train.py sdon --iterations 140000
    python train.py sdon --help

The corpus, the split and the held-out power are ``don``'s exactly: the corpus
is loaded through :class:`models._pathdon.PathCorpus` with the same seed, so the
same 10% of points of each ``(pattern, power)`` run are validation and 175 W is
never trained on. What changes is the unit of a batch. ``don`` answers one point
at a time; SDoN answers a whole snapshot -- every node of the grid at one time --
because the transition between segments is an operator on the field, not on a
point. A step therefore draws ``--batch-snapshots`` snapshots, predicts every
node of each, and fits the nodes that belong to the train split.

The default sizes put SDoN within a few parameters of ``don --hidden 64 64 64
--latent-dim 128`` (46,017) once the embedding tables are set aside.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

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
from .._pathdon import DEFAULT_TOOLPATH_DIR, MaskedScaledMSELoss, PathCorpus
from .model import AMBIENT_TEMPERATURE, SDoN
from .segments import THETA_WIDTH, Normalisation, heating_times, segments_at

MODEL_NAME = "sdon"


# ---------------------------------------------------------------------------
# Segments for every snapshot of the corpus
# ---------------------------------------------------------------------------


@dataclass
class Sample:
    """One snapshot of one ``(pattern, power)`` run."""

    condition: int  # index into `corpus.train` or `corpus.holdout`
    step: int  # snapshot index within that run
    key: int  # index into `SegmentTable` rows for this (pattern, step)
    power: float


class SegmentTable:
    """Every ``(pattern, snapshot)``'s segments, on the device, drawn by key.

    The seven powers of one pattern have identical segments except for the
    power profile, which is stored unscaled and multiplied by ``P / P_max`` when
    a batch is assembled.
    """

    def __init__(self, corpus: PathCorpus, samples: int, norm: Normalisation,
                 device: torch.device, dtype: torch.dtype,
                 time_mode: str = "query", time_step: float | None = None) -> None:
        self.max_power = corpus.max_power
        self.device, self.dtype = device, dtype
        # What `SDoN.forward` wants as `time_index`: the snapshot per query, or
        # each segment's heating time in units of `time_step` (see `SDoN`).
        if time_mode == "segment" and time_step is None:
            raise ValueError("time_mode='segment' needs time_step")
        self.time_mode, self.time_step = time_mode, time_step
        keys: dict[tuple[str, int], int] = {}
        kinds, thetas, lits, elapsed, taus, offsets = [], [], [], [], [], [0]

        def key_for(condition) -> list[int]:
            out = []
            for step, time in enumerate(condition.times.double().cpu().numpy()):
                name = (condition.pattern, step)
                if name not in keys:
                    k, th, li, el = segments_at(condition.path, float(time), samples, norm)
                    keys[name] = len(offsets) - 1
                    kinds.append(k); thetas.append(th); lits.append(li); elapsed.append(el)
                    taus.append(heating_times(k, th, norm))
                    offsets.append(offsets[-1] + len(k))
                out.append(keys[name])
            return out

        self.train = [
            Sample(c, step, key, cond.power)
            for c, cond in enumerate(corpus.train)
            for step, key in enumerate(key_for(cond))
        ]
        self.holdout = [
            Sample(c, step, key, cond.power)
            for c, cond in enumerate(corpus.holdout)
            for step, key in enumerate(key_for(cond))
        ]

        cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
        self.kind = torch.as_tensor(cat(kinds, (0,)), device=device, dtype=torch.long)
        self.theta = torch.as_tensor(cat(thetas, (0, THETA_WIDTH)), device=device, dtype=dtype)
        self.lit = torch.as_tensor(cat(lits, (0, samples)), device=device, dtype=dtype)
        self.elapsed = torch.as_tensor(cat(elapsed, (0,)), device=device, dtype=dtype)
        self.tau = torch.as_tensor(cat(taus, (0,)), device=device, dtype=dtype)
        self.offsets = offsets
        self.max_segments = max(b - a for a, b in zip(offsets[:-1], offsets[1:]))

    def count(self, sample: Sample) -> int:
        return self.offsets[sample.key + 1] - self.offsets[sample.key]

    def batch(self, samples: list[Sample]) -> tuple[Tensor, ...]:
        """``(kind, theta, power, elapsed, owner, time_index, batch_size)`` for these snapshots."""
        rows, owner, scale = [], [], []
        for b, sample in enumerate(samples):
            start, stop = self.offsets[sample.key], self.offsets[sample.key + 1]
            rows.append(torch.arange(start, stop, device=self.device))
            owner.append(torch.full((stop - start,), b, device=self.device, dtype=torch.long))
            scale.append(torch.full((stop - start, 1), sample.power / self.max_power,
                                    device=self.device, dtype=self.dtype))
        rows = torch.cat(rows)
        if self.time_mode == "segment":
            time_index = self.tau[rows] / self.time_step
        else:
            time_index = torch.tensor([float(s.step) for s in samples], device=self.device,
                                      dtype=self.dtype)
        return (
            self.kind[rows],
            self.theta[rows],
            self.lit[rows] * torch.cat(scale),
            self.elapsed[rows],
            torch.cat(owner),
            time_index,
            len(samples),
        )


def train_masks(corpus: PathCorpus) -> list[Tensor]:
    """``[nt, nodes]`` bool per train condition: True where the point is in the train split."""
    nodes = int(np.prod(corpus.shape))
    masks = []
    for condition, index in zip(corpus.train, corpus.train_index):
        mask = torch.zeros(condition.count, dtype=torch.bool, device=corpus.device)
        mask[index.long()] = True
        masks.append(mask.view(condition.nt, nodes))
    return masks


def snapshot(condition, step: int, nodes: int) -> Tensor:
    return condition.field[step * nodes : (step + 1) * nodes]


@torch.no_grad()
def score(model: SDoN, corpus: PathCorpus, table: SegmentTable, masks: list[Tensor],
          which: str, chunk: int = 4) -> dict[str, float]:
    """RMSE / MAE / max |error| in K over *every* val (or holdout) point."""
    nodes = int(np.prod(corpus.shape))
    samples = table.train if which == "val" else table.holdout
    conditions = corpus.train if which == "val" else corpus.holdout
    if not samples:
        return {"rmse": float("nan"), "mae": float("nan"), "max": float("nan")}

    # Accumulated on the device and read once: a sync per snapshot costs more
    # than the snapshot does.
    totals = torch.zeros(4, device=corpus.device, dtype=torch.float64)  # sq, abs, max, n
    for start in range(0, len(samples), chunk):
        block = samples[start : start + chunk]
        predicted = model(*table.batch(block))
        for row, sample in zip(predicted, block):
            error = row - snapshot(conditions[sample.condition], sample.step, nodes)
            if which == "val":
                error = error[~masks[sample.condition][sample.step]]
            error = error.double()
            totals[0] += error.pow(2).sum()
            totals[1] += error.abs().sum()
            totals[2] = torch.maximum(totals[2], error.abs().max())
            totals[3] += error.numel()
    squared, absolute, worst, seen = totals.tolist()
    return {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"train.py {MODEL_NAME}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_TOOLPATH_DIR)
    parser.add_argument("--patterns", type=str, nargs="+", default=None)
    parser.add_argument("--holdout", type=float, default=175.0,
                        help="the power held out of training entirely, in W")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="NP: each segment's interval is cut into NP equal parts "
                             "and the laser power is read at the NP + 1 instants")
    parser.add_argument("--iterations", type=int, default=40000)
    add_optimizer_args(parser)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                        help="hidden widths of MLP_z (both) and MLP_b")
    parser.add_argument("--latent-dim", type=int, default=64,
                        help="K: width of x, of the FiLM trunk and of b")
    parser.add_argument("--z-dim", type=int, default=37,
                        help="width of the condition vector z")
    parser.add_argument("--embed-dim", type=int, default=16,
                        help="width of each of E_x, E_y, E_z, E_t")
    parser.add_argument("--bottom", choices=("ambient", "zero_flux"), default="ambient",
                        help="the transition's bottom face; the solver holds it at ambient")
    parser.add_argument("--type-dim", type=int, default=8, help="width of E_L")
    parser.add_argument("--batch-snapshots", type=int, default=1,
                        help="whole-grid snapshots per step")
    parser.add_argument("--segment-chunk", type=int, default=32,
                        help="segments evaluated on the grid at once (memory only)")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--scalar-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--logdir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    # Built exactly as `_pathdon.run` builds it for `don`, so the split is the same.
    corpus = PathCorpus(
        args.data_dir, holdout_power=args.holdout, sensors=_pathdon.DEFAULT_SENSORS,
        val_fraction=args.val_fraction, generator=generator, device=device,
        dtype=dtype, patterns=args.patterns,
    )
    nodes = int(np.prod(corpus.shape))

    runs = sorted({c.pattern for c in corpus.train + corpus.holdout})
    snap_dt = json.loads((args.data_dir / runs[0] / "config.json").read_text())["snap_dt_s"]
    for condition in corpus.train + corpus.holdout:
        expected = np.arange(condition.nt) * snap_dt
        if not np.allclose(condition.times.cpu().numpy(), expected, atol=1e-4):
            raise ValueError(f"{condition.pattern}: snapshots are not on a {snap_dt} s grid")
    steps = max(c.nt for c in corpus.train + corpus.holdout)

    extent = corpus.extent  # mm
    norm = Normalisation(
        centre_mm=(float(extent[0]) / 2, float(extent[1]) / 2),
        half_mm=(float(extent[0]) / 2, float(extent[1]) / 2),
        length_mm=float(max(extent[0], extent[1])),
        max_speed=float(max(c.path.speed.max() for c in corpus.train + corpus.holdout)),
    )
    power_samples = args.np_ + 1
    table = SegmentTable(corpus, power_samples, norm, device, dtype)
    masks = train_masks(corpus)
    trainable = [s for s in table.train if table.count(s) > 0]

    temperature_rise = max(float(c.field.max()) for c in corpus.train) - AMBIENT_TEMPERATURE
    architecture = dict(
        grid_shape=tuple(int(n) for n in corpus.shape),
        steps=steps,
        spacing=corpus.spacing * 1e-3,
        diffusivity=corpus.physics["diffusivity"],
        power_samples=power_samples,
        normalisation=norm.as_dict(),
        snapshot_dt=float(snap_dt),
        embed_dim=args.embed_dim,
        type_dim=args.type_dim,
        latent_dim=args.latent_dim,
        z_dim=args.z_dim,
        hidden_layers=tuple(args.hidden),
        temperature_offset=AMBIENT_TEMPERATURE,
        temperature_scale=temperature_rise,
        segment_chunk=args.segment_chunk,
        bottom=args.bottom,
    )
    model = SDoN(**architecture).to(device=device, dtype=dtype)
    criterion = MaskedScaledMSELoss(scale=temperature_rise)
    rest, embedding = model.count_parameters()

    learning_rate = (
        resolve_lr(args) if args.lr is not None or args.optimizer != "adam"
        else _pathdon.DEFAULT_LR
    )
    optimizer = build_optimizer(model.parameters(), args, learning_rate)
    use_lbfgs = args.optimizer == "lbfgs"
    scheduler = (
        None if use_lbfgs
        else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iterations)
    )

    run_name = args.run_name or make_run_name(MODEL_NAME, args.tag)
    run_dir = resolve_run_dir(args.logdir, run_name)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, MODEL_NAME, run_name)
    best = BestCheckpoint(checkpoint_path, mode="min")
    writer = SummaryWriter(log_dir=str(run_dir))

    print(f"[setup] tensorboard run -> {run_dir}")
    print(f"[setup] checkpoint      -> {checkpoint_path}")
    print(f"[setup] device={device} dtype={dtype} params: {rest} non-embedding "
          f"+ {embedding} embedding = {rest + embedding}")
    print(f"[setup] grid={corpus.shape} spacing={corpus.spacing:g} mm  steps={steps} "
          f"(dt={snap_dt:g} s)  alpha={corpus.physics['diffusivity']:.4g} m^2/s (fixed)")
    print(f"[setup] {len(table.offsets) - 1} (pattern, snapshot) segment lists, "
          f"up to {table.max_segments} segments each; NP={args.np_} -> "
          f"{power_samples} power samples")
    print(f"[setup] train {len(corpus.train)} conditions ({len(trainable)} snapshots "
          f"with segments), holdout {len(corpus.holdout)} at {args.holdout:g} W  "
          f"T_rise={temperature_rise:.1f} K")
    print(f"[setup] batch={args.batch_snapshots} snapshot(s) x {nodes} nodes  "
          f"{args.iterations} iterations  lr={learning_rate:g}")

    progress = tqdm(range(1, args.iterations + 1), desc=MODEL_NAME, unit="it",
                    disable=args.no_progress, dynamic_ncols=True)
    grad_norm, skipped = 0.0, 0

    for iteration in progress:
        model.train()
        draw = torch.randint(len(trainable), (args.batch_snapshots,),
                             generator=generator, device=device).tolist()
        block = [trainable[i] for i in draw]
        inputs = table.batch(block)
        target = torch.stack(
            [snapshot(corpus.train[s.condition], s.step, nodes) for s in block]
        )
        mask = torch.stack([masks[s.condition][s.step] for s in block]).to(dtype)

        def closure():
            nonlocal grad_norm
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*inputs), target, mask)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0))
            return loss

        if use_lbfgs:
            loss = optimizer.step(closure)
        else:
            loss = closure()
            if math.isfinite(grad_norm) and torch.isfinite(loss):
                optimizer.step()
            else:
                skipped += 1
            scheduler.step()

        if iteration % args.scalar_every == 0 or iteration == 1:
            value = loss.detach().item()
            writer.add_scalar("loss/data", value, iteration)
            writer.add_scalar("grad_norm", grad_norm, iteration)
            current = learning_rate if scheduler is None else scheduler.get_last_lr()[0]
            writer.add_scalar("lr", current, iteration)
            progress.set_postfix(loss=f"{value:.3e}", best=f"{best.best:.2f}K")

        if iteration % args.log_every == 0 or iteration == 1:
            model.eval()
            val = score(model, corpus, table, masks, "val")
            held = score(model, corpus, table, masks, "holdout")
            for name, result in (("val", val), ("holdout", held)):
                writer.add_scalar(f"{name}/rmse", result["rmse"], iteration)
                writer.add_scalar(f"{name}/mae", result["mae"], iteration)
                writer.add_scalar(f"{name}/max_error", result["max"], iteration)
            progress.write(
                f"[{iteration:6d}] data={loss.detach().item():.4e} |grad|={grad_norm:8.2e} "
                f"| val={val['rmse']:7.3f}K holdout={held['rmse']:7.3f}K "
                f"(max {held['max']:7.1f}K){f'  skipped={skipped}' if skipped else ''}"
            )
            # Selection on the in-distribution split only, as `don` does.
            best.update(
                val["rmse"],
                {
                    "model": model.state_dict(),
                    "architecture": architecture,
                    "bounds": corpus.domain.bounds.detach().cpu(),
                    "field_shape": (corpus.shape[2], corpus.shape[1], corpus.shape[0]),
                    "val_rmse": val["rmse"],
                    "holdout_rmse": held["rmse"],
                    "holdout_power": args.holdout,
                    "max_power": corpus.max_power,
                    "params_non_embedding": rest,
                    "params_embedding": embedding,
                },
                step=iteration,
            )

    progress.close()
    val = score(model, corpus, table, masks, "val")
    held = score(model, corpus, table, masks, "holdout")
    writer.add_hparams(
        {
            "optimizer": args.optimizer,
            "lr": learning_rate,
            "iterations": args.iterations,
            "hidden": str(tuple(args.hidden)),
            "latent_dim": args.latent_dim,
            "z_dim": args.z_dim,
            "embed_dim": args.embed_dim,
            "power_samples": power_samples,
            "batch_snapshots": args.batch_snapshots,
        },
        {"hparam/val_rmse": best.best, "hparam/holdout_rmse": held["rmse"]},
    )
    writer.close()
    print(f"[done] final val {val['rmse']:.3f} K  holdout {held['rmse']:.3f} K "
          f"(max {held['max']:.1f} K)")
    print(f"[done] best val RMSE {best.best:.3f} K at step {best.step} -> {checkpoint_path}")
    print(f"[done] tensorboard --logdir {args.logdir}")
