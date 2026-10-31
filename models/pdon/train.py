"""Train PDoN: ``don`` with the laser *power* in the branch, sensor by sensor.

Invoked through the top-level dispatcher::

    python train.py pdon --iterations 140000
    python train.py pdon --help

``don``'s branch reads the toolpath at 64 fixed times as ``(x_l, y_l, lit)`` and
appends one number for the power, which is all a run whose power never changes
needs. When the power drifts during the scan (``data/train_varP_snap0.1``, see
:mod:`models._varpower`) one number cannot say when it was high and when low, so
here the third column is the power delivered at that instant instead::

    branch = [(x_l, y_l, P_delivered)(tau_s) for s in sensors]     # 3 * 64 numbers

``P_delivered`` is the schedule where the laser fires and 0 where it does not, so
``lit`` is not lost -- it is the zero. Nothing else changes: the network is
``don``'s :class:`~models._pathdon.PathDeepONet` with no gate, the trunk reads
``(x, y, z, t)``, and the objective, optimiser and schedule are ``don``'s.

The corpus is a directory of ``make_varP_dataset.py path`` runs with a
``manifest.json`` that marks each run ``train`` or ``holdout``. Training draws
from the train runs' train points; the train runs' remaining ``--val-fraction``
of points pick the checkpoint; the holdout runs -- whole power curves never seen --
are scored and never trained on.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import DATA_ROOT, MM, Domain
from utils import (
    DEFAULT_LOG_DIR,
    BestCheckpoint,
    add_optimizer_args,
    build_optimizer,
    count_parameters,
    make_run_name,
    resolve_checkpoint_path,
    resolve_device,
    resolve_lr,
    resolve_run_dir,
    seed_everything,
)

from .. import _pathdon
from .._pathdon import (
    AMBIENT_TEMPERATURE,
    PathCorpus,
    PathDeepONet,
    ScaledMSELoss,
    Toolpath,
    beam_state,
)
from .._varpower import PowerSchedule

MODEL_NAME = "pdon"
DEFAULT_DATA_DIR = DATA_ROOT / "train_varP_snap0.1"
DATA_FILE = "data_varP.npy"


def power_branch(path: Toolpath, schedule: PowerSchedule, sensors: np.ndarray) -> np.ndarray:
    """``[3 * len(sensors)]`` of ``(x_l, y_l, P_delivered)`` at each sensor, SI and W."""
    state = beam_state(path, sensors)
    delivered = schedule.delivered(path, sensors)
    return np.stack([state[:, 0], state[:, 1], delivered], axis=1).reshape(-1)


class VarPowerCorpus:
    """Every run of a ``train_varP`` directory, on the device, split as its manifest says.

    Like :class:`~models._pathdon.PathCorpus`, only ``T`` is held -- coordinates
    are decoded from flat indices -- and the train/val split is over the points of
    each train run, drawn once from ``generator``.
    """

    def __init__(self, directory: Path, sensors: int, val_fraction: float,
                 generator: torch.Generator, device: torch.device, dtype: torch.dtype,
                 max_power: float | None = None, sensor_times: np.ndarray | None = None,
                 require_train: bool = True) -> None:
        """``sensor_times`` overrides the sensor grid -- a trained model must be fed
        the one it was trained on, whatever paths this directory holds -- and
        ``require_train=False`` accepts a directory that is all held out."""
        manifest = json.loads((directory / "manifest.json").read_text())
        self.device, self.dtype = device, dtype
        self.train: list[dict] = []
        self.holdout: list[dict] = []

        entries = manifest["runs"]
        paths = {e["run"]: Toolpath.load(directory / e["run"] / "toolpath.json") for e in entries}
        self.path_span = max(p.duration for p in paths.values())
        self.sensors = (np.asarray(sensor_times, dtype=float) if sensor_times is not None
                        else np.linspace(0.0, self.path_span, sensors))
        first = json.loads((directory / entries[0]["run"] / "config.json").read_text())
        self.physics = PathCorpus._physics(directory / entries[0]["run"])
        range_ = first["power_schedule"]
        self.max_power = float(max_power if max_power is not None else range_["p_max_W"])

        t_max = 0.0
        for entry in entries:
            run = directory / entry["run"]
            schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
            rows = np.load(run / DATA_FILE, mmap_mode="r")
            axes = PathCorpus._axes(rows)
            shape = (axes["x"].size, axes["y"].size, axes["z"].size)
            if not hasattr(self, "shape"):
                self.shape = shape
                self.spacing = float(axes["x"][1] - axes["x"][0])
                self.extent = np.array([axes["x"][-1], axes["y"][-1], axes["z"][-1]])
            elif shape != self.shape:
                raise ValueError(f"{run} is on {shape}, the corpus on {self.shape}")
            t_max = max(t_max, float(axes["t"][-1]))
            path = paths[entry["run"]]
            condition = {
                "name": entry["run"], "pattern": entry["pattern"], "path": path,
                "schedule": schedule, "nt": axes["t"].size,
                "times": torch.as_tensor(axes["t"], device=device, dtype=dtype),
                "field": torch.as_tensor(np.ascontiguousarray(rows[:, 5], dtype=np.float32),
                                         device=device).to(dtype),
                "branch": torch.as_tensor(power_branch(path, schedule, self.sensors),
                                          device=device, dtype=dtype),
            }
            condition["count"] = condition["field"].numel()
            bucket = self.holdout if entry["split"] == "holdout" else self.train
            bucket.append(condition)
            print(f"[data] {entry['run']:14s} {condition['nt']:3d} x "
                  f"{'x'.join(str(n) for n in shape)} = {condition['count']:>9d} pts"
                  f"{'   (holdout)' if bucket is self.holdout else ''}")
        if not self.train and require_train:
            raise ValueError("the manifest marks no run as train")
        self.t_max = t_max

        self.train_index: list[Tensor] = []
        self.val_index: list[Tensor] = []
        for condition in self.train:
            order = torch.randperm(condition["count"], generator=generator, device=device)
            cut = int(round(condition["count"] * (1.0 - val_fraction)))
            self.train_index.append(order[:cut].to(torch.int32))
            self.val_index.append(order[cut:].to(torch.int32))
        self.branch_dim = 3 * len(self.sensors)

    @property
    def domain(self) -> Domain:
        upper = [float(self.extent[0]) * MM, float(self.extent[1]) * MM,
                 float(self.extent[2]) * MM, self.t_max]
        return Domain(torch.tensor([[0.0, hi] for hi in upper]))

    def decode(self, condition: dict, flat: Tensor) -> Tensor:
        """``coords [B, 4]`` of ``(x, y, z, t)`` in SI for flat indices into one run."""
        nx, ny, nz = self.shape
        flat = flat.long()
        iz = flat % nz
        rest = flat // nz
        iy = rest % ny
        rest = rest // ny
        ix = rest % nx
        it = rest // nx
        step = self.spacing * MM
        return torch.stack([ix.to(self.dtype) * step, iy.to(self.dtype) * step,
                            iz.to(self.dtype) * step, condition["times"][it]], dim=1)

    def batch(self, per_condition: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """``(branch, coords, T)``, the same number of points from every train run."""
        branch, coords, temperature = [], [], []
        for condition, index in zip(self.train, self.train_index):
            draw = torch.randint(index.numel(), (per_condition,), generator=generator,
                                 device=self.device)
            flat = index[draw]
            coords.append(self.decode(condition, flat))
            branch.append(condition["branch"].expand(per_condition, -1))
            temperature.append(condition["field"][flat.long()].unsqueeze(1))
        return torch.cat(branch), torch.cat(coords), torch.cat(temperature)

    def points(self, which: str) -> list[tuple[dict, Tensor]]:
        """``(run, flat indices)`` of the val points of every train run, or all of every holdout run."""
        if which == "val":
            return list(zip(self.train, self.val_index))
        if which == "holdout":
            return [(c, torch.arange(c["count"], device=self.device, dtype=torch.int32))
                    for c in self.holdout]
        raise ValueError(f"which must be 'val' or 'holdout', got {which!r}")

    @torch.no_grad()
    def score(self, model: nn.Module, which: str, limit: int | None = 400_000,
              chunk: int = 65536, generator: torch.Generator | None = None) -> dict[str, float]:
        """RMSE / MAE / max in K; ``limit`` points per run (with replacement), ``None`` for all."""
        totals = torch.zeros(4, device=self.device, dtype=torch.float64)
        for condition, index in self.points(which):
            if limit is not None and index.numel() > limit:
                index = index[torch.randint(index.numel(), (limit,), generator=generator,
                                            device=self.device)]
            for start in range(0, index.numel(), chunk):
                flat = index[start : start + chunk]
                branch = condition["branch"].expand(flat.numel(), -1)
                error = (model(branch, self.decode(condition, flat), None)
                         - condition["field"][flat.long()].unsqueeze(1)).double()
                totals[0] += error.pow(2).sum(); totals[1] += error.abs().sum()
                totals[2] = torch.maximum(totals[2], error.abs().max()); totals[3] += error.numel()
        if float(totals[3]) == 0:
            return {"rmse": float("nan"), "mae": float("nan"), "max": float("nan")}
        squared, absolute, worst, seen = totals.tolist()
        return {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"train.py {MODEL_NAME}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--sensors", type=int, default=_pathdon.DEFAULT_SENSORS,
                        help="times the branch reads the path and power at")
    parser.add_argument("--max-power", type=float, default=None,
                        help="power normalisation (default: the schedules' p_max)")
    parser.add_argument("--iterations", type=int, default=40000)
    add_optimizer_args(parser)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                        help="hidden widths of the branch and trunk subnetworks alike")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--batch-data", type=int, default=16392,
                        help="target batch size; rounded to a multiple of the train-run count")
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

    corpus = VarPowerCorpus(args.data_dir, args.sensors, args.val_fraction, generator,
                            device, dtype, args.max_power)
    domain = corpus.domain
    half, centre = domain.half_width.tolist(), domain.center.tolist()
    branch_mean = [centre[0], centre[1], 0.5 * corpus.max_power] * args.sensors
    branch_scale = [half[0], half[1], 0.5 * corpus.max_power] * args.sensors
    temperature_rise = max(float(c["field"].max()) for c in corpus.train) - AMBIENT_TEMPERATURE

    architecture = dict(
        branch_input_dim=corpus.branch_dim,
        gate="none",
        physics=corpus.physics,
        hidden_layers=tuple(args.hidden),
        latent_dim=args.latent_dim,
        coord_mean=centre,
        coord_scale=half,
        branch_mean=branch_mean,
        branch_scale=branch_scale,
        temperature_offset=AMBIENT_TEMPERATURE,
        temperature_scale=temperature_rise,
    )
    model = PathDeepONet(**architecture).to(device=device, dtype=dtype)
    criterion = ScaledMSELoss(scale=temperature_rise)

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
    per_condition = max(1, round(args.batch_data / len(corpus.train)))
    batch_size = per_condition * len(corpus.train)

    run_name = args.run_name or make_run_name(MODEL_NAME, args.tag)
    run_dir = resolve_run_dir(args.logdir, run_name)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, MODEL_NAME, run_name)
    best = BestCheckpoint(checkpoint_path, mode="min")
    writer = SummaryWriter(log_dir=str(run_dir))

    print(f"[setup] tensorboard run -> {run_dir}")
    print(f"[setup] checkpoint      -> {checkpoint_path}")
    print(f"[setup] device={device} params={count_parameters(model)}  "
          f"branch_dim={corpus.branch_dim} ({args.sensors} sensors x (x_l, y_l, P) over "
          f"{corpus.path_span:.2f} s)")
    print(f"[setup] grid={corpus.shape} spacing={corpus.spacing:g} mm  t_max={corpus.t_max:.2f} s  "
          f"P normalised by {corpus.max_power:g} W")
    print(f"[setup] train {len(corpus.train)} runs, holdout {len(corpus.holdout)} runs  "
          f"T_rise={temperature_rise:.1f} K")
    print(f"[setup] batch={batch_size} ({per_condition}/run)  {args.iterations} iterations  "
          f"lr={learning_rate:g}")

    progress = tqdm(range(1, args.iterations + 1), desc=MODEL_NAME, unit="it",
                    disable=args.no_progress, dynamic_ncols=True)
    scoring = torch.Generator(device=device).manual_seed(args.seed + 1)
    grad_norm, skipped = 0.0, 0

    for iteration in progress:
        model.train()
        branch, coords, temperature = corpus.batch(per_condition, generator)

        def closure():
            nonlocal grad_norm
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(branch, coords, None), temperature)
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
            progress.set_postfix(loss=f"{value:.3e}", best=f"{best.best:.1f}K")

        if iteration % args.log_every == 0 or iteration == 1:
            model.eval()
            scoring.manual_seed(args.seed + 1)
            val = corpus.score(model, "val", generator=scoring)
            held = corpus.score(model, "holdout", generator=scoring)
            for name, result in (("val", val), ("holdout", held)):
                writer.add_scalar(f"{name}/rmse", result["rmse"], iteration)
                writer.add_scalar(f"{name}/max_error", result["max"], iteration)
            progress.write(
                f"[{iteration:6d}] data={loss.detach().item():.4e} |grad|={grad_norm:8.2e} "
                f"| val={val['rmse']:7.3f}K holdout={held['rmse']:7.3f}K (max {held['max']:7.1f}K)"
                f"{f'  skipped={skipped}' if skipped else ''}"
            )
            best.update(
                val["rmse"],
                {
                    "model": model.state_dict(),
                    "architecture": architecture,
                    "bounds": domain.bounds.detach().cpu(),
                    "sensors": corpus.sensors.tolist(),
                    "field_shape": (corpus.shape[2], corpus.shape[1], corpus.shape[0]),
                    "val_rmse": val["rmse"],
                    "holdout_rmse": held["rmse"],
                    "max_power": corpus.max_power,
                    "data_dir": str(args.data_dir),
                    "val_fraction": args.val_fraction,
                    "seed": args.seed,
                },
                step=iteration,
            )

    progress.close()
    scoring.manual_seed(args.seed + 1)
    val = corpus.score(model, "val", generator=scoring)
    held = corpus.score(model, "holdout", generator=scoring)
    writer.add_hparams(
        {"optimizer": args.optimizer, "lr": learning_rate, "iterations": args.iterations,
         "hidden": str(tuple(args.hidden)), "latent_dim": args.latent_dim,
         "sensors": args.sensors, "batch": batch_size},
        {"hparam/val_rmse": best.best, "hparam/holdout_rmse": held["rmse"]},
    )
    writer.close()
    print(f"[done] final val {val['rmse']:.3f} K  holdout {held['rmse']:.3f} K "
          f"(max {held['max']:.1f} K)")
    print(f"[done] best val RMSE {best.best:.3f} K at step {best.step} -> {checkpoint_path}")
