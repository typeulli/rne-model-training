"""Score PkSegNet (a ceded SegNet with its patch blended in) against SegNet on the 16 evaluation paths.

Every stored snapshot of every path, every node, in K: RMSE and max |error|
overall, and split by where the node is -- within ``--radius`` of the beam of a
lit move in progress (``near``; by default the middle of the blend band) or
anywhere else (``far``; all of a snapshot with no lit move in progress) -- per
path and over all of them. The paths are ``scripts/segnet_video.py``'s.

``--filter`` also scores the blend passed through a post-filter (``filters/fit.py``).

    python scripts/compare_pksegnet.py --ceded checkpoints/segnet/<ceded>.pt \\
        --patch checkpoints/pksegnet/<patch>.pt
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

from filters import FilteredAgent, load_filter
from models._pathdon import Toolpath
from models.pksegnet.agent import build_agent as build_blended
from models.segnet.fast_agent import build_agent
from segnet_video import CHECKPOINT, beam_state, eval_runs  # this script's neighbour
from utils import DEFAULT_FIGURES_DIR, resolve_device

REGIONS = ("all", "near", "far")


class Tally:
    """Squared error, worst error and count per region."""

    def __init__(self) -> None:
        self.rows = {r: [0.0, 0.0, 0] for r in REGIONS}

    def add(self, region: str, error: torch.Tensor) -> None:
        if error.numel() == 0:
            return
        row = self.rows[region]
        row[0] += float(error.double().pow(2).sum())
        row[1] = max(row[1], float(error.abs().max()))
        row[2] += error.numel()

    def merge(self, other: "Tally") -> None:
        for region, (squared, worst, count) in other.rows.items():
            row = self.rows[region]
            row[0] += squared; row[1] = max(row[1], worst); row[2] += count

    def summary(self) -> dict:
        return {r: {"rmse": math.sqrt(s / c) if c else float("nan"), "max": w, "points": c}
                for r, (s, w, c) in self.rows.items()}


@torch.no_grad()
def score_run(directory: Path, agents: dict, radius_mm: float, device: torch.device) -> dict[str, Tally]:
    """One :class:`Tally` per model for one run; ``agents`` maps a name to a ``build(directory)``."""
    path = Toolpath.load(directory / "toolpath.json")
    built = {name: build(directory) for name, build in agents.items()}
    nx, ny, nz = next(iter(built.values())).grid_shape
    nodes = nx * ny * nz
    rows = np.load(directory / "data_varP.npy", mmap_mode="r")
    times = np.asarray(rows[::nodes, 3], dtype=float)
    truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes), device=device)
    xs = np.asarray(rows[0:nodes:ny * nz, 0], dtype=float)
    ys = np.asarray(rows[0:ny * nz:nz, 1], dtype=float)

    near = torch.zeros(len(times), nodes, dtype=torch.bool, device=device)
    for i, t in enumerate(times):
        state, _ = beam_state(path, float(t))
        if state == "lit":
            bx, by, _ = path.position(float(t))
            plane = np.hypot(xs[:, None] - float(bx), ys[None, :] - float(by)) <= radius_mm
            near[i] = torch.as_tensor(np.repeat(plane.reshape(-1), nz), device=device)

    tallies = {}
    for name, agent in built.items():
        error = agent.fields_at(times) - truth
        tally = Tally()
        tally.add("all", error)
        tally.add("near", error[near])
        tally.add("far", error[~near])
        tallies[name] = tally
        del error
    del built, truth
    torch.cuda.empty_cache()
    return tallies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segnet", type=Path, default=CHECKPOINT, help="the SegNet to compare against")
    parser.add_argument("--ceded", type=Path, required=True, help="the ceded SegNet of the blend")
    parser.add_argument("--patch", type=Path, required=True, help="the PkSegNet of the blend")
    parser.add_argument("--radius", type=float, default=3.25,
                        help="mm about the beam of a lit move that counts as near (default: 3.25)")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run names (default: all 16 evaluation paths)")
    parser.add_argument("--filter", type=Path, default=None,
                        help="a post-filter (filters/fit.py): also score the blend passed through it")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURES_DIR / "eval" / "pksegnet" / "compare.json")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    available = eval_runs()
    names = args.runs or list(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown runs {unknown}; have {list(available)}")
    device = resolve_device(args.device)
    agents = {
        "segnet": lambda d: build_agent(args.segnet, d / "toolpath.json", d / "power.json", device=device),
        "pksegnet": lambda d: build_blended(args.ceded, args.patch, d / "toolpath.json", d / "power.json",
                                            device=device),
    }
    if args.filter is not None:
        post = load_filter(args.filter, device)
        agents["pksegnet+filter"] = lambda d: FilteredAgent(agents["pksegnet"](d), post)

    per_run, totals = {}, {name: Tally() for name in agents}
    for name in names:
        tallies = score_run(available[name], agents, args.radius, device)
        per_run[name] = {model: tally.summary() for model, tally in tallies.items()}
        for model, tally in tallies.items():
            totals[model].merge(tally)
        print(f"[{name}] " + "  |  ".join(
            f"{model}: RMSE {s['all']['rmse']:5.2f} K (near {s['near']['rmse']:6.2f}, far {s['far']['rmse']:5.2f})"
            f"  max {s['all']['max']:4.0f} K" for model, s in per_run[name].items()), flush=True)

    overall = {model: tally.summary() for model, tally in totals.items()}
    print(f"\nnear = within {args.radius:g} mm of the beam of a lit move in progress\n")
    for metric in ("rmse", "max"):
        print(f"{metric.upper()} (K)\n")
        print("| run | " + " | ".join(f"{m} {r}" for m in agents for r in REGIONS) + " |")
        print("|---|" + "---:|" * (len(agents) * len(REGIONS)))
        for name, row in [*per_run.items(), ("overall", overall)]:
            cells = [f"{row[m][r][metric]:.2f}" if metric == "rmse" else f"{row[m][r][metric]:.0f}"
                     for m in agents for r in REGIONS]
            print(f"| {name} | " + " | ".join(cells) + " |")
        print()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "segnet": str(args.segnet), "ceded": str(args.ceded), "patch": str(args.patch),
        **({"filter": str(args.filter)} if args.filter is not None else {}),
        "near_radius_mm": args.radius, "overall": overall, "runs": per_run,
    }, indent=2))
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
