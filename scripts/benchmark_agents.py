"""The path-fixed agents, head to head: PDoNAgent against SegNetAgent and FastSegNetAgent.

One held-out run of ``data/train_varP_snap0.1`` is answered two ways --

``field``   the whole grid at every stored snapshot (``predict_of``)
``points``  ``--points`` random nodes over ``--point-times`` random instants (``predict_at``)

-- by each agent, *cold* (built from the model inside the timing, every cache
filled as it goes) and *warm* (built, then asked again with its answers dropped
but its path caches kept), with TF32 matrix products off and then on for all of
them alike. Agreement is checked: FastSegNetAgent against SegNetAgent, PDoNAgent
against the plain network, both against the solver.

    python scripts/benchmark_agents.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from dataset import DATA_ROOT, MM
from models._pathdon import PathDeepONet, Toolpath
from models._varpower import PowerSchedule
from models.segnet.agent import SegNetAgent
from models.segnet.fast_agent import FastSegNetAgent
from models.segnet.model import SegNet
from models.pdon.agent import PDoNAgent
from models.pdon.train import power_branch
from utils import load_checkpoint

CKPT = PROJECT_ROOT / "checkpoints"


def timed(fn, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - start, torch.cuda.max_memory_allocated(device) / 2**20


def to_file_order(volumes: torch.Tensor) -> torch.Tensor:
    """``[T, 1, D, H, W]`` -> ``[T, nx*ny*nz]`` in the ``.npy``'s own node order."""
    return volumes.squeeze(1).permute(0, 3, 2, 1).reshape(volumes.size(0), -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=DATA_ROOT / "train_varP_snap0.1" / "raster_s6")
    parser.add_argument("--pdon", type=Path, default=CKPT / "pdon/pdon-varP-20260921-225744.pt")
    parser.add_argument("--segnet", type=Path, default=CKPT / "segnet/segnet-varP-20260922-004148.pt")
    parser.add_argument("--points", type=int, default=20000)
    parser.add_argument("--point-times", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = torch.device("cuda")

    path = Toolpath.load(args.run / "toolpath.json")
    schedule = PowerSchedule.from_dict(json.loads((args.run / "power.json").read_text()))
    rows = np.load(args.run / "data_varP.npy", mmap_mode="r")
    times = np.unique(rows[:, 3])
    xs, ys, zs = (np.unique(rows[: rows.shape[0] // len(times), i]) for i in range(3))
    N = len(xs) * len(ys) * len(zs)
    truth = torch.as_tensor(np.ascontiguousarray(rows[:, 5], dtype=np.float32), device=device).view(len(times), N)
    gx, gy, gz = (torch.as_tensor(a * MM, device=device, dtype=torch.float32) for a in (xs, ys, zs))
    X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
    xyz = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
    rng = np.random.default_rng(0)
    point_times = np.sort(rng.uniform(0.0, times[-1], args.point_times))
    probe = torch.cat([xyz[torch.as_tensor(rng.integers(N, size=args.points), device=device)],
                       torch.as_tensor(np.repeat(point_times, args.points // args.point_times),
                                       device=device, dtype=torch.float32)[:, None],
                       torch.zeros(args.points, 1, device=device)], 1)
    query = torch.tensor([[float(t), 0.0] for t in times], device=device)
    print(f"{args.run.name}: {path} | {len(times)} snapshots x {N} nodes | "
          f"{args.points} points over {args.point_times} instants")

    pp = load_checkpoint(args.pdon, device)
    pdon = PathDeepONet(**pp["architecture"]).to(device).eval()
    pdon.load_state_dict(pp["model"])
    mp = load_checkpoint(args.segnet, device)
    segnet = SegNet(**mp["architecture"]).to(device).eval()
    segnet.load_state_dict(mp["model"])
    segnet.segment_chunk = 8

    builders = {
        "pdon agent": lambda: PDoNAgent(pdon, path, schedule, np.asarray(pp["sensors"]), pp["bounds"],
                                        shape=pp["field_shape"], device=device),
        "segnet agent (per time)": lambda: SegNetAgent(segnet, path, schedule, mp["max_power"], mp["bounds"],
                                                     shape=mp["field_shape"], device=device),
        "segnet fast agent": lambda: FastSegNetAgent(segnet, path, schedule, mp["max_power"], mp["bounds"],
                                                   shape=mp["field_shape"], device=device),
    }

    def forget(agent):
        agent.fields.clear() if hasattr(agent, "fields") else None
        if hasattr(agent, "state"):
            agent.state = None

    results = {}
    answers = {}
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        label = "TF32 on" if tf32 else "TF32 off (fp32)"
        print(f"\n--- {label}")
        print(f"  {'agent':24s} {'field cold':>12s} {'field warm':>12s} {'ms/snap warm':>13s} "
              f"{'points cold':>12s} {'us/point':>9s} {'peak MiB':>9s}")
        for name, build in builders.items():
            build().predict_of(query[:3])  # CUDA warm-up of this code path
            holder = {}

            def cold():
                holder["agent"] = build()
                return holder["agent"].predict_of(query)
            out, s_cold, mem = timed(cold, device)
            agent = holder["agent"]
            forget(agent)
            _, s_warm, mem_w = timed(lambda: agent.predict_of(query), device)
            _, s_pts, mem_p = timed(lambda: build().predict_at(probe), device)
            answers[(name, tf32)] = to_file_order(out)
            results.setdefault(label, {})[name] = {
                "field_cold_s": s_cold, "field_warm_s": s_warm, "points_cold_s": s_pts,
                "peak_MiB": max(mem, mem_w, mem_p)}
            print(f"  {name:24s} {s_cold:10.3f} s {s_warm:10.3f} s {s_warm / len(times) * 1e3:11.2f} ms "
                  f"{s_pts:10.3f} s {s_pts / args.points * 1e6:9.2f} {max(mem, mem_w, mem_p):9.0f}")

    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        branch = torch.as_tensor(power_branch(path, schedule, np.asarray(pp["sensors"])),
                                 device=device, dtype=torch.float32)[None]
        plain = torch.stack([torch.cat([pdon(branch.expand(len(c), -1), c, None) for c in
                                        torch.cat([xyz, torch.full((N, 1), float(t), device=device)], 1).split(65536)]).view(-1)
                             for t in times])
    print("\nagreement (max |difference| over all snapshots and nodes)")
    pairs = [("segnet fast vs per-time agent, fp32", answers[("segnet fast agent", False)],
              answers[("segnet agent (per time)", False)]),
             ("pdon agent vs plain network, fp32", answers[("pdon agent", False)], plain),
             ("segnet fast, TF32 vs fp32", answers[("segnet fast agent", True)], answers[("segnet fast agent", False)]),
             ("pdon agent, TF32 vs fp32", answers[("pdon agent", True)], answers[("pdon agent", False)])]
    for name, a, b in pairs:
        d = (a - b).abs().max().item()
        results.setdefault("agreement_max_abs_K", {})[name] = d
        print(f"  {name:40s} {d:.3e} K")
    print("accuracy against the solver on this run")
    for name in ("pdon agent", "segnet fast agent"):
        for tf32 in (False, True):
            err = answers[(name, tf32)] - truth
            print(f"  {name:18s} {'TF32' if tf32 else 'fp32'}  RMSE {err.pow(2).mean().sqrt().item():7.3f} K  "
                  f"MAE {err.abs().mean().item():6.3f} K")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
