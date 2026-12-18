"""Train PinnDoN: a plain physics-informed DeepONet on SegNet's own segment corpus.

Invoked through the top-level dispatcher::

    python train.py pinn_don --cuda-graph --iterations 279000 --physics-weight 1e-5 \\
        --tag varP-early-edge-offgrid-pinn1e-5

The baseline SegNet is compared with at the same parameter count (120,704 with
the defaults) and the same data: the runs of ``data/train_seg_varP_snap0.1`` --
each straight segment heated alone from ambient, with the early (first 0.1 s) and
off-grid snapshots -- split into train and val by run exactly as ``segnet`` and
``pksegnet_joint`` split them (:class:`models.sdon_seg.train.SegmentRuns`, same
``--seed`` and ``--val-fraction``). No whole path is read, and no post-filter.

The input function is read at fixed sensors, ``--sensor-dt`` apart over
``[0, --horizon]``: ``(x_l, y_l, P_delivered)`` with the positions scaled to
[-1, 1] over the plate and the power over ``--max-power``; past its end a run is
held at its last node, dark. The trunk reads ``(x, y, z, t)`` scaled to [-1, 1]
over the plate and the horizon.

The loss, every term a mean square::

    data      (T - T_solver) / T_scale on --data-points nodes of each of --batch-snapshots
              snapshots (--near-fraction of them within --near-mm of the beam, the rest
              anywhere), plus --zero-samples dark inputs whose field is ambient
    pde       t_s (dT/dt - alpha lap T) / T_scale at --interior points, the continuous
              form of the residual pksegnet_joint scales by t_s / dt (t_s the corpus's
              longest record), weighted by --physics-weight
    top       (k dT/dz - q_laser + h (T - T_amb) + eps sigma (T^4 - T_amb^4)) / q_ref,
              q_laser = 2 eta P / (pi R^2) exp(-2 r^2 / R^2) while the beam fires,
              q_ref its peak at --max-power; --top points
    side      (k dT/dn + h (T - T_amb) + eps sigma (T^4 - T_amb^4)) / q_ref; --side points
    bottom    (T - T_amb) / T_scale; --bottom points
    initial   (T - T_amb) / T_scale at t = 0; --initial points

``top``, ``side`` and ``bottom`` are weighted by ``--boundary-weight``, ``initial`` by
``--initial-weight``. The physics points are on the inputs of the step's snapshots,
at times over the whole horizon (``--heating-fraction`` of them within the run's own
heating, the rest anywhere up to ``--horizon``, so cooling after the segment ends is
constrained too), ``--near-fraction`` of the interior and top ones within
``--near-mm`` of the beam (the interior ones nearer the top). The material, beam
and grid are the corpus's own ``config.json``.

Selection is the val RMSE over every node of every held-out snapshot, every
``--log-every`` steps. ``--cuda-graph`` captures the training step once and
replays it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import DATA_ROOT
from utils import (
    DEFAULT_LOG_DIR,
    BestCheckpoint,
    make_run_name,
    resolve_checkpoint_path,
    resolve_device,
    resolve_run_dir,
    save_checkpoint,
    seed_everything,
)

from .. import _pathdon
from .._pathdon import Toolpath
from .._varpower import PowerSchedule
from ..sdon.segments import Normalisation
from ..sdon_seg.train import Prefetch, SegmentRuns
from .model import PinnDoN

MODEL_NAME = "pinn_don"
DEFAULT_DATA_DIR = DATA_ROOT / "train_seg_varP_snap0.1"
STEFAN_BOLTZMANN = 5.6704e-14  # W / (mm^2 K^4), the solver's
TERMS = ("data", "pde", "top", "side", "bottom", "initial")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--field-storage", choices=("device", "disk"), default="disk",
                        help="where the snapshots' fields are kept (as segnet's --field-storage)")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="runs held out, as segnet's")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-power", type=float, default=250.0, help="W, the power scale")
    parser.add_argument("--max-speed", type=float, default=30.0, help="mm/s (SegmentRuns' inputs only)")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="SegmentRuns' SegNet inputs only; unused by the model")
    parser.add_argument("--horizon", type=float, default=11.0, help="s, the sensors' and trunk's span")
    parser.add_argument("--sensor-dt", type=float, default=0.1, help="s between the branch's sensors")
    parser.add_argument("--branch-hidden", type=int, nargs="+", default=[85, 85, 85])
    parser.add_argument("--trunk-hidden", type=int, nargs="+", default=[113] * 5)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--batch-snapshots", type=int, default=16)
    parser.add_argument("--data-points", type=int, default=2048, help="nodes per snapshot a step")
    parser.add_argument("--zero-samples", type=int, default=2, help="dark inputs a step, field ambient")
    parser.add_argument("--interior", type=int, default=1024, help="PDE points per input a step")
    parser.add_argument("--top", type=int, default=512)
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--bottom", type=int, default=128)
    parser.add_argument("--initial", type=int, default=256)
    parser.add_argument("--near-fraction", type=float, default=0.5)
    parser.add_argument("--near-mm", type=float, default=3.25)
    parser.add_argument("--heating-fraction", type=float, default=0.5)
    parser.add_argument("--physics-weight", type=float, default=1e-5, help="the PDE term's weight")
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--initial-weight", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=None, help=f"default {_pathdon.DEFAULT_LR:g}")
    parser.add_argument("--log-every", type=int, default=1000, help="val, print and checkpoint")
    parser.add_argument("--scalar-every", type=int, default=100)
    parser.add_argument("--val-chunk", type=int, default=4, help="val snapshots a forward pass")
    parser.add_argument("--device", default=None)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    return parser.parse_args(argv)


def grad(out: Tensor, inputs: Tensor) -> Tensor:
    return torch.autograd.grad(out.sum(), inputs, create_graph=True)[0]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    if args.cuda_graph and device.type != "cuda":
        raise SystemExit("--cuda-graph needs a CUDA device")
    seed_everything(args.seed)
    started = time.time()

    first = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())[0]
    config = json.loads((first / "config.json").read_text())
    Lx, Ly, Lz = (float(v) for v in config["domain_mm"])
    norm = Normalisation(centre_mm=(Lx / 2, Ly / 2), half_mm=(Lx / 2, Ly / 2),
                         length_mm=max(Lx, Ly), max_speed=args.max_speed)
    runs = SegmentRuns(args.data_dir, args.np_ + 1, norm, args.max_power, args.val_fraction, args.seed,
                       device, dtype, early=True, storage=args.field_storage, offgrid=True)
    nx, ny, nz = runs.shape
    nodes = nx * ny * nz
    ele = float(config["ele_size_mm"])
    dt = float(config["dt_s"])
    material = config["material"]
    k, h, eta, emiss = (float(material[key]) for key in ("k_W_mmK", "h_W_mm2K", "eta", "emissivity"))
    alpha = k / (float(material["rho_g_mm3"]) * float(material["Cp_J_gK"]))  # mm^2 / s
    ambient = float(config["T_ambient_K"])
    radius = float(config.get("beam", {}).get("radius_mm", 1.5))
    t_scale = (runs.steps - 1) * runs.snap_dt  # pksegnet_joint's time_scale
    rise_scale = runs.max_rise
    horizon = float(args.horizon)
    amp = 2.0 * eta / (math.pi * radius ** 2)  # 1 / mm^2
    q_ref = amp * args.max_power
    sx, sy, sz, st = 2.0 / Lx, 2.0 / Ly, 2.0 / Lz, 2.0 / horizon

    # The grid, checked against the stored node order (x slowest, z fastest).
    gx, gy, gz = (np.arange(n) * ele for n in (nx, ny, nz))
    mm = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    stored = np.asarray(np.load(runs.runs[0] / "data_varP.npy", mmap_mode="r")[:nodes, :3], dtype=float)
    if not np.allclose(stored, mm, atol=1e-6):
        raise SystemExit("the stored node order is not x-major, z-fastest on the config's grid")
    grid = torch.as_tensor(mm * np.array([sx, sy, sz]) - 1.0, device=device, dtype=dtype)

    # Per run: the branch input, the beam at every solver step, the heating time.
    sensors = np.round(np.arange(0.0, horizon + 1e-9, args.sensor_dt), 9)
    S = len(sensors)
    steps = int(round(horizon / dt)) + 1
    instants = np.arange(steps) * dt
    inputs, beams, durations, paths = [], [], [], []
    for r, run in enumerate(runs.runs):
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        x, y, firing = path.position(sensors)
        delivered = schedule(sensors) * np.asarray(firing, dtype=float)
        inputs.append(np.concatenate([np.asarray(x) * sx - 1, np.asarray(y) * sy - 1, delivered / args.max_power]))
        x, y, firing = path.position(instants)
        beams.append(np.stack([x, y, schedule(instants) * np.asarray(firing, dtype=float)], -1))
        durations.append(path.duration)
        paths.append(path)
    row_beam = []
    for r, kk in runs.ref:
        x, y, _ = paths[r].position(np.array([runs.snapshot_times[r][kk]]))
        row_beam.append((float(x[0]), float(y[0])))
    U = torch.as_tensor(np.stack(inputs), device=device, dtype=dtype)               # [runs, 3 S]
    beam_table = torch.as_tensor(np.stack(beams), device=device, dtype=dtype)       # [runs, steps, 3]
    duration = torch.as_tensor(durations, device=device, dtype=dtype)               # [runs]
    row_run = torch.as_tensor([r for r, _ in runs.ref], device=device)
    row_time = torch.as_tensor([runs.snapshot_times[r][kk] for r, kk in runs.ref], device=device, dtype=dtype)
    row_beam = torch.as_tensor(row_beam, device=device, dtype=dtype)                # [rows, 2] mm
    train_rows = torch.as_tensor(runs.train_rows, device=device)
    if float(row_time.max()) > horizon or float(duration.max()) > horizon:
        raise SystemExit(f"a run outlasts --horizon {horizon:g} s")

    architecture = dict(sensors=S, branch_hidden=tuple(args.branch_hidden), trunk_hidden=tuple(args.trunk_hidden),
                        latent_dim=args.latent_dim, temperature_offset=ambient, temperature_scale=rise_scale)
    model = PinnDoN(**architecture).to(device=device, dtype=dtype)
    params = model.count_parameters()

    B, Z, ND = args.batch_snapshots, args.zero_samples, args.data_points
    near_data = int(round(ND * args.near_fraction))
    physics = any(w > 0 for w in (args.physics_weight, args.boundary_weight, args.initial_weight))
    owner_data = torch.arange(B, device=device).repeat_interleave(ND)
    owner_zero = (B + torch.arange(Z, device=device)).repeat_interleave(ND)
    owners = {n: torch.arange(B, device=device).repeat_interleave(n)
              for n in (args.interior, args.top, args.side, args.bottom, args.initial)}

    def rand(*shape: int) -> Tensor:
        return torch.rand(*shape, device=device, dtype=dtype)

    def node_coords(index: Tensor, t: Tensor) -> Tensor:
        """``[B n, 4]`` scaled coordinates of node ``index [B, n]`` at time ``t [B]`` s."""
        ix = torch.div(index, ny * nz, rounding_mode="floor")
        iy = torch.div(index, nz, rounding_mode="floor") % ny
        iz = index % nz
        return torch.stack([ix * (ele * sx) - 1, iy * (ele * sy) - 1, iz * (ele * sz) - 1,
                            (t[:, None] * st - 1).expand(index.shape)], -1).view(-1, 4)

    def near_nodes(centre: Tensor, n: int) -> Tensor:
        """``[B, n]`` nodes within ``--near-mm`` (plane) of ``centre [B, 2]`` mm, any depth."""
        r, a = args.near_mm * rand(B, n).sqrt(), 2 * math.pi * rand(B, n)
        ix = ((centre[:, 0:1] + r * torch.cos(a)) / ele).round().clamp(0, nx - 1).long()
        iy = ((centre[:, 1:2] + r * torch.sin(a)) / ele).round().clamp(0, ny - 1).long()
        iz = torch.randint(nz, (B, n), device=device)
        return ix * (ny * nz) + iy * nz + iz

    def sample_times(heating: Tensor, n: int) -> Tensor:
        """``[B, n]`` s: ``--heating-fraction`` within each run's heating, the rest up to the horizon."""
        u = rand(B, n)
        return torch.where(rand(B, n) < args.heating_fraction, u * heating[:, None], u * horizon)

    def beam_at(run: Tensor, t: Tensor) -> Tensor:
        """``[B, n, 3]`` (x mm, y mm, P_delivered W) of each run at its times ``t [B, n]``."""
        index = (t / dt).round().long().clamp(0, steps - 1)
        return beam_table[run[:, None], index]

    def plane(beam: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor]:
        """``(x, y, near)`` ``[B, n]``: ``--near-fraction`` within ``--near-mm`` of the beam."""
        near = rand(B, n) < args.near_fraction
        r, a = args.near_mm * rand(B, n).sqrt(), 2 * math.pi * rand(B, n)
        x = torch.where(near, (beam[..., 0] + r * torch.cos(a)).clamp(0, Lx), rand(B, n) * Lx)
        y = torch.where(near, (beam[..., 1] + r * torch.sin(a)).clamp(0, Ly), rand(B, n) * Ly)
        return x, y, near

    def scaled(x: Tensor, y: Tensor, z: Tensor, t: Tensor) -> Tensor:
        return torch.stack([x * sx - 1, y * sy - 1, z * sz - 1, t * st - 1], -1).view(-1, 4)

    def surface_loss(T: Tensor) -> Tensor:
        """W / mm^2 leaving through a face by convection and radiation."""
        return h * (T - ambient) + emiss * STEFAN_BOLTZMANN * (T ** 4 - ambient ** 4)

    def losses(rows: Tensor, target: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        run, t_row = row_run[rows], row_time[rows]
        dark = rand(Z, 2) * 2 - 1
        u_dark = torch.cat([dark[:, 0:1].expand(Z, S), dark[:, 1:2].expand(Z, S),
                            torch.zeros(Z, S, device=device, dtype=dtype)], 1)
        b = model.branch(torch.cat([U[run], u_dark]))
        index = torch.cat([torch.randint(nodes, (B, ND - near_data), device=device),
                           near_nodes(row_beam[rows], near_data)], 1)
        wanted = (target.gather(1, index) - ambient) / rise_scale
        error = [model.rise(b, node_coords(index, t_row), owner_data) - wanted.view(-1)]
        if Z:
            error.append(model.rise(b, rand(Z * ND, 4) * 2 - 1, owner_zero))
        terms = {"data": torch.cat(error).pow(2).mean()}
        if physics:
            own, heating = b[:B], duration[run]
            # interior: the heat equation
            n = args.interior
            t = sample_times(heating, n)
            x, y, near = plane(beam_at(run, t), n)
            z = torch.where(near, Lz * (1 - rand(B, n) ** 2), rand(B, n) * Lz)
            X = scaled(x, y, z, t).requires_grad_(True)
            g = grad(model.rise(own, X, owners[n]), X)
            lap = sum(grad(g[:, j], X)[:, j] * s ** 2 for j, s in ((0, sx), (1, sy), (2, sz)))
            terms["pde"] = (t_scale * (g[:, 3] * st - alpha * lap)).pow(2).mean()
            # top: the laser in, convection and radiation out
            n = args.top
            t = sample_times(heating, n)
            beam = beam_at(run, t)
            x, y, _ = plane(beam, n)
            X = scaled(x, y, torch.full_like(x, Lz), t).requires_grad_(True)
            u = model.rise(own, X, owners[n])
            g = grad(u, X)
            T = ambient + rise_scale * u
            q = amp * beam[..., 2] * torch.exp(-2 * ((x - beam[..., 0]) ** 2 + (y - beam[..., 1]) ** 2) / radius ** 2)
            terms["top"] = ((k * rise_scale * sz * g[:, 2] - q.view(-1) + surface_loss(T)) / q_ref).pow(2).mean()
            # the four sides: convection and radiation out
            n = args.side
            t = sample_times(heating, n)
            face = torch.randint(4, (B, n), device=device)
            x = torch.where(face == 0, 0.0, torch.where(face == 1, Lx, rand(B, n) * Lx))
            y = torch.where(face == 2, 0.0, torch.where(face == 3, Ly, rand(B, n) * Ly))
            X = scaled(x, y, rand(B, n) * Lz, t).requires_grad_(True)
            u = model.rise(own, X, owners[n])
            g = grad(u, X)
            face = face.view(-1)
            across = (face >= 2).long()
            outward = torch.where(face % 2 == 1, 1.0, -1.0) * torch.where(across == 0, sx, sy)
            dn = g.gather(1, across[:, None])[:, 0] * outward
            T = ambient + rise_scale * u
            terms["side"] = ((k * rise_scale * dn + surface_loss(T)) / q_ref).pow(2).mean()
            # bottom: held at ambient
            n = args.bottom
            t = sample_times(heating, n)
            X = scaled(rand(B, n) * Lx, rand(B, n) * Ly, torch.zeros(B, n, device=device, dtype=dtype), t)
            terms["bottom"] = model.rise(own, X, owners[n]).pow(2).mean()
            # t = 0: ambient everywhere
            n = args.initial
            X = scaled(rand(B, n) * Lx, rand(B, n) * Ly, rand(B, n) * Lz,
                       torch.zeros(B, n, device=device, dtype=dtype))
            terms["initial"] = model.rise(own, X, owners[n]).pow(2).mean()
            total = (terms["data"] + args.physics_weight * terms["pde"]
                     + args.boundary_weight * (terms["top"] + terms["side"] + terms["bottom"])
                     + args.initial_weight * terms["initial"])
        else:
            total = terms["data"]
        return total, terms

    learning_rate = args.lr if args.lr is not None else _pathdon.DEFAULT_LR
    fused = device.type == "cuda"
    lr_value = torch.tensor(learning_rate, device=device) if args.cuda_graph else learning_rate
    optimizer = (torch.optim.Adam(model.parameters(), lr=lr_value, fused=True, capturable=args.cuda_graph)
                 if fused else torch.optim.Adam(model.parameters(), lr=learning_rate))
    scheduled = (torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=learning_rate)
                 if args.cuda_graph else optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(scheduled, T_max=args.iterations)

    step_rows = torch.zeros(B, dtype=torch.long, device=device)
    step_target = torch.empty(B, nodes, device=device, dtype=dtype)
    logged = torch.zeros(len(TERMS) + 2, device=device)  # total, the terms, |grad|
    skipped = torch.zeros((), device=device)
    zero = torch.zeros((), device=device)

    def fit() -> None:
        total, terms = losses(step_rows, step_target)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        finite = torch.isfinite(norm) & torch.isfinite(total)
        if fused:
            optimizer.found_inf = (~finite).float()  # 1: Adam leaves the step undone
            optimizer.step()
        elif finite:
            optimizer.step()
        skipped.add_(~finite)
        logged.copy_(torch.stack([total.detach(), *(terms.get(name, zero).detach() for name in TERMS), norm]))

    def draw() -> Tensor:
        return train_rows[torch.randint(len(train_rows), (B,), device=device)]

    graph = None
    if args.cuda_graph:
        # Warm up off the graph (cuBLAS, Adam's state) on one drawn batch, then put back all that moved.
        rows = draw()
        step_rows.copy_(rows)
        step_target.copy_(runs.batch(rows.tolist())[1])
        weights = [p.detach().clone() for p in model.parameters()]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                fit()
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for p, w in zip(model.parameters(), weights):
                p.copy_(w)
            for state in optimizer.state.values():
                for value in state.values():
                    value.zero_()
        skipped.zero_()
        del weights
        optimizer.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fit()

    # Val: every node of every held-out snapshot.
    val_rows = torch.as_tensor(runs.val_rows, device=device)
    val_target = torch.empty(len(runs.val_rows), nodes, device=device, dtype=dtype)
    for start in range(0, len(runs.val_rows), 32):
        val_target[start:start + 32] = runs.batch(runs.val_rows[start:start + 32])[1]

    @torch.no_grad()
    def validate() -> dict[str, float]:
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        worst = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, len(val_rows), args.val_chunk):
            rows = val_rows[start:start + args.val_chunk]
            c = len(rows)
            b = model.branch(U[row_run[rows]])
            X = torch.cat([grid.repeat(c, 1), (row_time[rows] * st - 1).repeat_interleave(nodes)[:, None]], 1)
            owner = torch.arange(c, device=device).repeat_interleave(nodes)
            predicted = ambient + rise_scale * model.rise(b, X, owner)
            error = (predicted.view(c, nodes) - val_target[start:start + c]).double()
            totals[0] += error.pow(2).sum()
            totals[1] += error.abs().sum()
            totals[2] += error.numel()
            worst = torch.maximum(worst, error.abs().max())
        squared, absolute, count = totals.tolist()
        return {"rmse": math.sqrt(squared / count), "mae": absolute / count, "max": float(worst)}

    run_name = make_run_name(MODEL_NAME, args.tag)
    writer = SummaryWriter(log_dir=str(resolve_run_dir(args.log_dir, run_name)))
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, MODEL_NAME, run_name)
    best = BestCheckpoint(checkpoint_path, mode="min")
    common = {
        "architecture": architecture,
        "model_class": "PinnDoN",
        "params": params,
        "sensors_s": sensors.tolist(),
        "horizon_s": horizon,
        "max_power": args.max_power,
        "domain_mm": [Lx, Ly, Lz],
        "field_shape": list(runs.shape),
        "early_snapshots": True,
        "offgrid_snapshots": True,
        "held_runs": sorted(runs.runs[r].name for r in runs.held),
        "weights": {"physics": args.physics_weight, "boundary": args.boundary_weight,
                    "initial": args.initial_weight},
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
    }
    print(f"[setup] {MODEL_NAME}: {params:,} parameters  branch {3 * S}-{'-'.join(map(str, args.branch_hidden))}-"
          f"{args.latent_dim}  trunk 4-{'-'.join(map(str, args.trunk_hidden))}-{args.latent_dim}")
    print(f"[setup] {len(runs.runs)} runs ({len(runs.held)} held out), {len(runs.train_rows)} train / "
          f"{len(runs.val_rows)} val snapshots, fields on {args.field_storage}; T_scale {rise_scale:.1f} K, "
          f"t_s {t_scale:g} s, alpha {alpha:.4g} mm^2/s, q_ref {q_ref:.4g} W/mm^2")
    print(f"[setup] a step: {B} snapshots x {ND} nodes + {Z} dark inputs; physics "
          f"{'on' if physics else 'off'} (pde {args.physics_weight:g}, boundary {args.boundary_weight:g}, "
          f"initial {args.initial_weight:g}) at {args.interior}/{args.top}/{args.side}/{args.bottom}/"
          f"{args.initial} points per input; lr {learning_rate:g} cosine over {args.iterations} steps"
          f"{'; cuda graph' if graph else ''}; ready in {time.time() - started:.0f} s")
    print(f"[setup] run {run_name} -> {checkpoint_path}")

    prefetch = Prefetch(runs, B)
    prefetch.put(draw())
    progress = tqdm(range(1, args.iterations + 1), desc=MODEL_NAME, unit="it", mininterval=5.0)
    for iteration in progress:
        model.train()
        prefetch.get_into(step_rows, step_target)
        if iteration < args.iterations:
            prefetch.put(draw())
        if graph is not None:
            graph.replay()
            scheduled.step()
            scheduler.step()
            lr_value.fill_(scheduler.get_last_lr()[0])
        else:
            optimizer.zero_grad(set_to_none=True)
            fit()
            scheduler.step()

        if iteration % args.scalar_every == 0 or iteration == 1:
            values = logged.tolist()
            writer.add_scalar("loss/total", values[0], iteration)
            for name, value in zip(TERMS, values[1:]):
                writer.add_scalar(f"loss/{name}", value, iteration)
            writer.add_scalar("grad_norm", values[-1], iteration)
            writer.add_scalar("lr", scheduler.get_last_lr()[0], iteration)
            progress.set_postfix(data=f"{values[1]:.3e}", pde=f"{values[2]:.2e}", best=f"{best.best:.3f}K")

        if iteration % args.log_every == 0 or iteration == args.iterations:
            model.eval()
            val = validate()
            for key, value in val.items():
                writer.add_scalar(f"val/{key}", value, iteration)
            values = logged.tolist()
            progress.write(f"[{iteration:6d}] " + " ".join(f"{name}={v:.3e}" for name, v in zip(TERMS, values[1:]))
                           + f" |grad|={values[-1]:.2e}" + (f" skipped={int(skipped)}" if skipped else ""))
            progress.write(f"[{iteration:6d}] val RMSE={val['rmse']:.3f}K MAE={val['mae']:.3f}K "
                           f"(max {val['max']:.1f}K)")
            best.update(val["rmse"], {"model": model.state_dict(), **common, "val_rmse": val["rmse"]},
                        step=iteration)

    progress.close()
    prefetch.close()
    model.eval()
    val = validate()
    save_checkpoint(checkpoint_path.with_name(checkpoint_path.stem + "-last.pt"),
                    {"model": model.state_dict(), **common, "val_rmse": val["rmse"], "step": args.iterations})
    print(f"[done] last val RMSE {val['rmse']:.3f} K; best {best.best:.3f} K at step {best.step} -> {checkpoint_path}")
    writer.close()


if __name__ == "__main__":
    main()
