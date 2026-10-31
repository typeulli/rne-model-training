"""How fast is one whole path? don / pdon against SegNet, plain and with the cached agent.

One run of ``data/train_varP_snap0.1`` (a held-out power curve by default) is
predicted two ways:

``field``   the whole grid (164 025 nodes) at every stored snapshot -- running the
            path, the way a simulation would be replaced
``points``  ``--points`` random nodes spread over ``--point-times`` random instants

for each of

``don agent``       the repository's ``PathAgent`` for ``don`` (constant 175 W; ``don``
                    cannot take a power history, so this is timing only)
``pdon plain``      ``PathDeepONet`` evaluated per point, branch included
``pdon cached``     the branch evaluated once per path, the trunk per point
``segnet plain``     :meth:`SegNet.forward` over every segment at every snapshot
``segnet agent``     :class:`models.segnet.agent.SegNetAgent`, cold (its caches filled
                    as it goes, construction included) and warm (caches built)

and checks that the agent reproduces ``segnet plain``.

    python scripts/benchmark_path_inference.py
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
from models._pathdon import build_agent as build_path_agent
from models._varpower import PowerSchedule
from models.segnet.agent import SegNetAgent
from models.segnet.model import SegNet
from models.pdon.train import power_branch
from models.sdon.segments import Normalisation, heating_times, segments_at
from utils import load_checkpoint

CKPT = PROJECT_ROOT / "checkpoints"


def timed(fn, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(device)
    return out, time.perf_counter() - start, torch.cuda.max_memory_allocated(device) / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=DATA_ROOT / "train_varP_snap0.1" / "raster_s6")
    parser.add_argument("--don", type=Path, default=CKPT / "don/don-64x3-vs-sdon-20260921-142601.pt")
    parser.add_argument("--pdon", type=Path, default=CKPT / "pdon/pdon-varP-20260921-225744.pt")
    parser.add_argument("--segnet", type=Path, default=CKPT / "segnet/segnet-varP-20260922-004148.pt")
    parser.add_argument("--points", type=int, default=20000)
    parser.add_argument("--point-times", type=int, default=200)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)

    path = Toolpath.load(args.run / "toolpath.json")
    schedule = PowerSchedule.from_dict(json.loads((args.run / "power.json").read_text()))
    rows = np.load(args.run / "data_varP.npy", mmap_mode="r")
    times = np.unique(rows[:, 3])
    xs, ys, zs = (np.unique(rows[: rows.shape[0] // len(times), i]) for i in range(3))
    nx, ny, nz = len(xs), len(ys), len(zs)
    N = nx * ny * nz
    truth = torch.as_tensor(np.ascontiguousarray(rows[:, 5], dtype=np.float32), device=device).view(len(times), N)
    gx, gy, gz = (torch.as_tensor(a * MM, device=device, dtype=torch.float32) for a in (xs, ys, zs))
    X, Y, Z = torch.meshgrid(gx, gy, gz, indexing="ij")
    xyz = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)  # file order
    print(f"{args.run.name}: {path} | {len(times)} snapshots x {N} nodes")

    rng = np.random.default_rng(0)
    point_times = np.sort(rng.uniform(0.0, times[-1], args.point_times))
    probe = torch.cat([xyz[torch.as_tensor(rng.integers(N, size=args.points), device=device)],
                       torch.as_tensor(np.repeat(point_times, args.points // args.point_times),
                                       device=device, dtype=torch.float32)[:, None]], 1)
    results, fields = {}, {}

    def record(name, scenario, seconds, memory, extra=""):
        results.setdefault(name, {})[scenario] = {"seconds": seconds, "peak_MiB": memory}
        per = seconds / (len(times) if scenario == "field" else args.points) * (1e3 if scenario == "field" else 1e6)
        unit = "ms/snapshot" if scenario == "field" else "us/point"
        print(f"  {name:22s} {scenario:6s} {seconds:8.2f} s  ({per:8.2f} {unit})  peak {memory:7.0f} MiB {extra}")

    # ---------------------------------------------------------------- don, repository agent
    don_agent = build_path_agent(args.don, "don", toolpath=path, device=device)
    query = torch.tensor([[float(t), 175.0] for t in times], device=device)
    don_agent.predict_of(query[:1])
    _, s, mem = timed(lambda: don_agent.predict_of(query), device)
    record("don agent", "field", s, mem)
    q5 = torch.cat([probe, torch.full((len(probe), 1), 175.0, device=device)], 1)
    _, s, mem = timed(lambda: don_agent.predict_at(q5), device)
    record("don agent", "points", s, mem)

    # ---------------------------------------------------------------- pdon
    pp = load_checkpoint(args.pdon, device)
    pdon = PathDeepONet(**pp["architecture"]).to(device).eval()
    pdon.load_state_dict(pp["model"])
    branch = torch.as_tensor(power_branch(path, schedule, np.asarray(pp["sensors"])),
                             device=device, dtype=torch.float32)[None]

    @torch.no_grad()
    def pdon_plain(coords):
        out = []
        for start in range(0, len(coords), 65536):
            c = coords[start : start + 65536]
            out.append(pdon(branch.expand(len(c), -1), c, None))
        return torch.cat(out).view(-1)

    @torch.no_grad()
    def pdon_cached(coords, b):
        u = pdon.trunk_net((coords - pdon.coord_mean) / pdon.coord_scale)
        return pdon.temperature_offset + pdon.temperature_scale * (u @ b[0] + pdon.bias)

    def grid_at(t):
        return torch.cat([xyz, torch.full((N, 1), float(t), device=device)], 1)

    with torch.no_grad():
        b_cached = pdon.branch_net((branch - pdon.branch_mean) / pdon.branch_scale)
    pdon_plain(grid_at(times[1]))
    out, s, mem = timed(lambda: torch.stack([pdon_plain(grid_at(t)) for t in times]), device)
    record("pdon plain", "field", s, mem)
    out, s, mem = timed(lambda: torch.stack([pdon_cached(grid_at(t), b_cached) for t in times]), device)
    record("pdon cached", "field", s, mem)
    fields["pdon"] = out
    _, s, mem = timed(lambda: pdon_plain(probe), device)
    record("pdon plain", "points", s, mem)
    _, s, mem = timed(lambda: pdon_cached(probe, b_cached), device)
    record("pdon cached", "points", s, mem)

    # ---------------------------------------------------------------- segnet, plain forward
    mp = load_checkpoint(args.segnet, device)
    arch = mp["architecture"]
    segnet = SegNet(**arch).to(device).eval()
    segnet.load_state_dict(mp["model"])
    segnet.segment_chunk = 8
    norm = Normalisation.from_dict(arch["normalisation"])
    tensor = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), device=device, dtype=dt)

    @torch.no_grad()
    def segnet_plain(t):
        kind, theta, lit, elapsed = segments_at(path, float(t), arch["power_samples"], norm, schedule)
        return segnet(tensor(kind, torch.long), tensor(theta), tensor(lit) / mp["max_power"], tensor(elapsed),
                     torch.zeros(len(kind), device=device, dtype=torch.long),
                     tensor(heating_times(kind, theta, norm) / arch["snapshot_dt"]), 1)[0]

    segnet_plain(times[5])
    out, s, mem = timed(lambda: torch.stack([segnet_plain(t) for t in times]), device)
    record("segnet plain", "field", s, mem)
    fields["segnet plain"] = out

    def segnet_plain_points():
        vals = []
        per = args.points // args.point_times
        for i, t in enumerate(point_times):
            f = segnet_plain(t)
            block = probe[i * per : (i + 1) * per, :3]
            idx = ((block / (float(xs[1] - xs[0]) * MM)).round().long())
            vals.append(f[(idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]])
        return torch.cat(vals)
    _, s, mem = timed(segnet_plain_points, device)
    record("segnet plain", "points", s, mem)

    # ---------------------------------------------------------------- segnet, cached agent
    def new_agent():
        return SegNetAgent(segnet, path, schedule, mp["max_power"], mp["bounds"],
                          shape=mp["field_shape"], device=device)

    agent_q = torch.tensor([[float(t), 0.0] for t in times], device=device)
    new_agent().predict_of(agent_q[:3])  # CUDA warm-up only
    agent = None

    def cold():
        nonlocal agent
        agent = new_agent()
        return agent.predict_of(agent_q)
    out, s, mem = timed(cold, device)
    record("segnet agent (cold)", "field", s, mem, "(construction + filling its caches)")
    fields["segnet agent"] = out.squeeze(1).permute(0, 3, 2, 1).reshape(len(times), N)

    def warm():
        agent.fields.clear(); agent.state = None  # keep the segment caches, drop the answers
        return agent.predict_of(agent_q)
    _, s, mem = timed(warm, device)
    record("segnet agent (warm)", "field", s, mem, "(segment caches already built)")
    _, s, mem = timed(lambda: new_agent().predict_at(torch.cat([probe, torch.zeros(len(probe), 1, device=device)], 1)),
                      device)
    record("segnet agent (cold)", "points", s, mem)

    # ---------------------------------------------------------------- agreement and accuracy
    diff = (fields["segnet agent"] - fields["segnet plain"]).abs().max().item()
    print(f"\nsegnet agent vs plain forward: max |difference| over all {len(times)} snapshots = {diff:.2e} K")
    for name in ("pdon", "segnet plain", "segnet agent"):
        err = fields[name] - truth
        print(f"  {name:12s} vs truth on this run: RMSE {err.pow(2).mean().sqrt().item():7.3f} K  "
              f"MAE {err.abs().mean().item():7.3f} K")
    results["agreement_max_abs_K"] = diff
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
