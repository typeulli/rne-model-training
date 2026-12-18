"""Fine-tune only the arc type's ``E_L`` row and ``MLP_z^(arc)``, in both halves of the final pair.

The final ceded SegNet and its PkSegNet patch are read (never written) and made
arc-aware (:func:`models._arcseg.model.add_arc`); every one of their own weights is
frozen, and each half's ``arc_code`` and ``mlp_z_arc`` -- started from the straight
move's -- are what train, on the single-arc runs of ``data/curve/train_arc``
(``make_curve_dataset.py arcs``).

The objective is ``pksegnet_joint``'s on those runs, unchanged: each half's data term on
its own nodes (the base where the blend weight is below 1, the patch on its beam's box
where it is above 0), in units of the pair's own temperature scale, and ``--physics-weight``
(default the final model's 1e-5) times the solver-step residual on the blended field, at
``--physics-batch`` (training run, solver step) pairs a step (:class:`models._arcseg.data
.ArcSolverResidual`). Left out, as they cannot reach an arc weight: the no-heat segments
(no arc rows) and the branch fit to the fitted kernel weights (the branch reads ``q`` alone).
Each half has its own Adam, gradient clipping at 1 and cosine schedule, as there.

Validation scores the blend over every node of the held-out runs' snapshots every
``--log-every`` iterations and keeps the best step. The checkpoint
(``checkpoints/arcseg/arcseg-<tag>-<time>.pt``) holds only the arc weights of each half,
with the pair's paths and SHA-256, which are checked unchanged at the end.

``--cuda-graph`` records a training step once, as two CUDA graphs (making the batch,
fitting it), and replays them, as ``pksegnet_joint --cuda-graph`` does: the batches come
through its prefetcher, the residual's pairs as one packed draw, Adam is fused and reads
its lr off the device, and the validation is replayed chunk by chunk. The batches and
pairs are the ones the plain loop draws, in the same order. ``--logdir`` writes TensorBoard
scalars there (``<logdir>/arcseg-<tag>-<time>``): the step's losses, gradient norms and
lr every ``--scalar-every`` steps, the validation every ``--log-every``.

    python scripts/curve/finetune_arc.py --iterations 10000 --cuda-graph --logdir runs --tag arc-ft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import Tensor

from dataset import DATA_ROOT
from models._arcseg.agent import FINAL_RUN, load_pair
from models._arcseg.data import ArcRuns, ArcSolverResidual
from models._arcseg.model import ArcBlendedSegNet, arc_state, arc_window_weight, freeze_all_but_arc
from models._pathdon import DEFAULT_LR
from models.pksegnet_joint.train import GraphScore, masked_loss, score
from models.sdon.model import AMBIENT_TEMPERATURE
from models.sdon.segments import Normalisation
from models.sdon_seg.train import Prefetch
from utils import resolve_device, seed_everything

CEDED = PROJECT_ROOT / "checkpoints" / "segnet" / f"segnet-{FINAL_RUN}.pt"
PATCH = PROJECT_ROOT / "checkpoints" / "pksegnet" / f"pksegnet-{FINAL_RUN}.pt"
OUT_DIR = PROJECT_ROOT / "checkpoints" / "arcseg"


def sha256(file: Path) -> str:
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "curve" / "train_arc")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-snapshots", type=int, default=4)
    parser.add_argument("--physics-weight", type=float, default=1e-5)
    parser.add_argument("--physics-batch", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--scalar-every", type=int, default=25, help="TensorBoard scalars every N steps")
    parser.add_argument("--cuda-graph", action="store_true", help="replay each step as CUDA graphs")
    parser.add_argument("--logdir", type=Path, default=None, help="write TensorBoard scalars under this")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="arc-ft")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    if args.cuda_graph and device.type != "cuda":
        raise SystemExit("--cuda-graph needs a CUDA device")
    seed_everything(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    hashes = {"ceded": sha256(CEDED), "patch": sha256(PATCH)}

    base, patch, info = load_pair(CEDED, PATCH, device)
    trainable = {"base": freeze_all_but_arc(base), "patch": freeze_all_but_arc(patch)}
    models = {"base": base, "patch": patch}
    frozen = {half: sum(p.numel() for p in m.parameters() if not p.requires_grad) for half, m in models.items()}
    counts = {half: sum(p.numel() for p in params) for half, params in trainable.items()}
    norm = Normalisation.from_dict(base.normalisation)
    runs = ArcRuns(args.data_dir, base.power_samples, norm, info["max_power"], args.val_fraction,
                   args.seed, device, dtype)
    if tuple(runs.shape) != tuple(base.grid_shape):
        raise SystemExit(f"the corpus's grid {runs.shape} is not the model's {base.grid_shape}")
    scale = float(base.temperature_scale)  # the pair's own corpus rise: every term in its units
    nz = runs.shape[2]
    cell = patch.segcell

    def region(kind: Tensor, theta: Tensor) -> Tensor:
        return arc_window_weight(kind, theta, base.normalisation, cell.grid_x, cell.grid_y, nz, patch.band)

    blend = ArcBlendedSegNet(base, patch)
    trained_runs = [run for r, run in enumerate(runs.runs) if r not in runs.held]
    physics = (ArcSolverResidual(trained_runs, runs.config, runs.shape, base.power_samples, norm,
                                 info["max_power"], runs.snap_dt, scale, (base.steps - 1) * runs.snap_dt,
                                 args.physics_batch, args.seed, device, dtype)
               if args.physics_weight > 0 else None)
    if args.cuda_graph:
        # Each Adam reads its lr off the device (a graph would keep the float it was captured
        # with); each schedule runs on a stand-in, whose float lr fills it each step.
        lr_values = {half: torch.tensor(args.lr, device=device) for half in models}
        optimizers = {half: torch.optim.Adam(params, lr=lr_values[half], fused=True, capturable=True)
                      for half, params in trainable.items()}
        scheduled = {half: torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=args.lr)
                     for half in models}
    else:
        optimizers = {half: torch.optim.Adam(params, lr=args.lr) for half, params in trainable.items()}
        scheduled = optimizers
    schedulers = {half: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iterations)
                  for half, opt in scheduled.items()}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or OUT_DIR / f"arcseg-{args.tag}-{stamp}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    log_file = out.with_suffix(".log.jsonl")
    writer = None
    if args.logdir is not None:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(args.logdir / f"arcseg-{args.tag}-{stamp}"))
    print(f"[setup] pair: {CEDED.name} / {PATCH.name} (read only)")
    for half in models:
        print(f"[setup] {half}: {counts[half]} trainable (arc_code + mlp_z_arc), {frozen[half]} frozen")
    print(f"[setup] {len(runs.runs)} arc runs ({len(runs.held)} held out); {len(runs.train_rows)} train / "
          f"{len(runs.val_rows)} val snapshots; scale {scale:.1f} K; lr {args.lr:g}; "
          f"{args.iterations} iterations; physics x {args.physics_weight:g}"
          + (f" on {int(physics.counts.sum())} (run, step) pairs" if physics else "")
          + ("; cuda graph" if args.cuda_graph else ""))
    print(f"[setup] -> {out}" + (f"; TensorBoard {writer.log_dir}" if writer else ""))

    train_rows = torch.as_tensor(runs.train_rows, device=device)

    def draw() -> Tensor:
        return train_rows[torch.randint(len(runs.train_rows), (args.batch_snapshots,),
                                        generator=generator, device=device)]

    step_loss = {half: torch.zeros((), device=device, dtype=dtype) for half in models}
    step_norm = {half: torch.zeros((), device=device, dtype=dtype) for half in models}
    step_physics = torch.zeros((), device=device, dtype=dtype)
    skipped = {half: torch.zeros((), dtype=torch.long, device=device) for half in models}

    def fit(kind, theta, power, owner, index, count, origin, weight, target) -> None:
        """One step's losses, backward and Adam steps, nothing read back to the host."""
        loss = {"base": masked_loss(base.heated_alone(kind, theta, power, owner, index, count), target,
                                    (weight < 1).to(dtype), scale),
                "patch": masked_loss(patch.box_fields(kind, theta, power, index, *origin),
                                     patch.crop_box(target, *origin),
                                     patch.crop_box((weight > 0).to(dtype), *origin), scale)}
        total = loss["base"] + loss["patch"]
        if physics:
            physics_loss = (physics.packed_loss(blend, step_pairs) if args.cuda_graph
                            else physics.loss(blend, physics.draw()))
            total = total + args.physics_weight * physics_loss
            step_physics.copy_(physics_loss.detach())
        total.backward()
        for half in models:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable[half], max_norm=1.0)
            finite = torch.isfinite(grad_norm) & torch.isfinite(loss[half])
            if args.cuda_graph:
                optimizers[half].found_inf = (~finite).float()  # fused Adam skips the step on the device
                optimizers[half].step()
            elif bool(finite):
                optimizers[half].step()
            skipped[half].add_(~finite)
            step_loss[half].copy_(loss[half].detach())
            step_norm[half].copy_(grad_norm.detach())

    scorer = None
    if args.cuda_graph:
        nodes = int(np.prod(runs.shape))
        step_index = torch.zeros(args.batch_snapshots, dtype=torch.long, device=device)
        step_target = torch.full((args.batch_snapshots, nodes), AMBIENT_TEMPERATURE, device=device, dtype=dtype)
        step_pairs = torch.zeros(physics.pack_size, device=device, dtype=dtype) if physics else None

        def make_batch() -> tuple:
            kind, theta, power, _, owner, index, count = runs.inputs(step_index)
            return (kind, theta, power, owner, index, count, cell.box_origin(kind, theta),
                    region(kind, theta), step_target)

        # Warm up off the graph (cuBLAS, Adam's state) on one packed draw, then put back all
        # that moved, the residual's generator included.
        weights = {half: [p.detach().clone() for p in params] for half, params in trainable.items()}
        if physics:
            pairs = physics.rng.bit_generator.state
            step_pairs.copy_(torch.as_tensor(physics.pack(), device=device))
            physics.rng.bit_generator.state = pairs
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                fit(*make_batch())
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for half, params in trainable.items():
                for p, w in zip(params, weights[half]):
                    p.copy_(w)
                for state in optimizers[half].state.values():
                    for value in state.values():
                        value.zero_()
        for tally in skipped.values():
            tally.zero_()
        del weights
        make_graph, fit_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(make_graph):
            batch = make_batch()
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(fit_graph):
            fit(*batch)
        scorer = GraphScore(blend, runs, runs.val_rows, region)
        print(f"[setup] cuda graph: training step and val chunks captured "
              f"({torch.cuda.memory_reserved(device) / 2**30:.1f} GB reserved)", flush=True)

    def evaluate() -> dict:
        for m in models.values():
            m.eval()
        return scorer() if scorer else score(blend, runs, runs.val_rows, region)

    def save(best: dict, history: list, finished: bool) -> None:
        payload = {
            "base": best["base"], "patch": best["patch"], "step": best["step"], "val": best["val"],
            "ceded_checkpoint": str(CEDED), "patch_checkpoint": str(PATCH),
            "ceded_sha256": hashes["ceded"], "patch_sha256": hashes["patch"],
            "trainable": counts, "frozen": frozen, "data_dir": str(args.data_dir),
            "val_runs": sorted(runs.runs[r].name for r in runs.held), "history": history,
            "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "finished": finished,
        }
        staging = out.with_name(f"tmp_{out.name}")
        torch.save(payload, staging)
        staging.replace(out)

    def log_val(val: dict, step: int) -> None:
        if writer is None:
            return
        for name, key in (("blend", "val"), ("base", "val_base"), ("patch", "val_patch")):
            writer.add_scalar(f"{key}/rmse", val[name]["rmse"], step)
            writer.add_scalar(f"{key}/max_error", val[name]["max"], step)

    history, started = [], time.time()
    val = evaluate()
    best = {"val": val["blend"]["rmse"], "step": 0, "base": arc_state(base), "patch": arc_state(patch)}
    history.append({"step": 0, "val": val, "seconds": 0.0})
    log_val(val, 0)
    print(f"[     0] val blend RMSE {val['blend']['rmse']:.3f} K (base {val['base']['rmse']:.3f}, "
          f"patch {val['patch']['rmse']:.3f}) -- the copied straight weights", flush=True)
    save(best, history, False)
    running = {"base": torch.zeros((), device=device, dtype=torch.float64),
               "patch": torch.zeros((), device=device, dtype=torch.float64),
               "physics": torch.zeros((), device=device, dtype=torch.float64)}
    started = time.time()
    if args.cuda_graph:
        prefetch = Prefetch(runs, args.batch_snapshots)
        prefetch.put(draw())
    for iteration in range(1, args.iterations + 1):
        if args.cuda_graph:
            prefetch.get_into(step_index, step_target)
            make_graph.replay()
            if iteration < args.iterations:
                prefetch.put(draw())
            if physics:
                physics.draw_into(step_pairs)
            fit_graph.replay()
            for half in models:
                scheduled[half].step()
                schedulers[half].step()
                lr_values[half].fill_(schedulers[half].get_last_lr()[0])
        else:
            rows = draw().tolist()
            (kind, theta, power, _, owner, index, count), target = runs.batch(rows)
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            fit(kind, theta, power, owner, index, count, cell.box_origin(kind, theta), region(kind, theta),
                target)
            for half in models:
                schedulers[half].step()
        running["base"] += step_loss["base"]; running["patch"] += step_loss["patch"]
        running["physics"] += step_physics
        if writer is not None and (iteration % args.scalar_every == 0 or iteration == 1):
            for half in models:
                writer.add_scalar(f"loss/{half}", float(step_loss[half]), iteration)
                writer.add_scalar(f"grad_norm/{half}", float(step_norm[half]), iteration)
            if physics:
                writer.add_scalar("loss/physics", float(step_physics), iteration)
            writer.add_scalar("lr", schedulers["base"].get_last_lr()[0], iteration)

        if iteration % args.log_every == 0:
            val = evaluate()
            mean = {k: float(v) / args.log_every for k, v in running.items()}
            for v in running.values():
                v.zero_()
            entry = {"step": iteration, "val": val, "train": mean,
                     "skipped": {half: int(s) for half, s in skipped.items()},
                     "lr": schedulers["base"].get_last_lr()[0], "seconds": round(time.time() - started, 1)}
            history.append(entry)
            log_val(val, iteration)
            with log_file.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            improved = val["blend"]["rmse"] < best["val"]
            if improved:
                best = {"val": val["blend"]["rmse"], "step": iteration, "base": arc_state(base),
                        "patch": arc_state(patch)}
            save(best, history, False)
            rate = iteration / (time.time() - started)
            print(f"[{iteration:6d}] train base {mean['base']:.3e} patch {mean['patch']:.3e} "
                  f"physics {mean['physics']:.3e} | val blend RMSE {val['blend']['rmse']:.3f} K "
                  f"(base {val['base']['rmse']:.3f}, patch {val['patch']['rmse']:.3f}, max "
                  f"{val['blend']['max']:.1f}){' *' if improved else ''} | {rate:.1f} it/s, "
                  f"{(args.iterations - iteration) / rate / 60:.0f} min left", flush=True)

    if args.cuda_graph:
        prefetch.close()
    if writer is not None:
        writer.close()
    save(best, history, True)
    after = {"ceded": sha256(CEDED), "patch": sha256(PATCH)}
    print(f"[done] best val blend RMSE {best['val']:.3f} K at step {best['step']} -> {out}")
    print(f"[done] pair unchanged: {after == hashes}")
    if after != hashes:
        raise SystemExit("the pair's checkpoints changed on disk")


if __name__ == "__main__":
    main()
