"""Score the arc fine-tuning test: the 16 polyline paths (unchanged?) and the curved evaluation paths.

``regress``  the 16 evaluation paths of ``scripts/compare_pksegnet.py``, every stored snapshot
             and node: the original pair's agent (:class:`models.pksegnet.agent.PkSegNetAgent`)
             against the arc-aware pair's (:class:`models._arcseg.agent.ArcPairAgent`, the
             path read as straight moves, with ``--arc`` the fine-tuned arc weights), each
             with and without the depth filter. They must agree.
``curve``    the curved paths of ``data/curve/eval_paths`` (``make_curve_dataset.py paths``):
             (a) the original pair given each path as the solver's dense polyline -- short
             straight moves and turns -- and (c) the arc-aware pair with the fine-tuned arc
             weights given its arc moves; each with and without the filter. ``--arc`` is
             required.

RMSE and max |error| in K over every node, and split into ``near`` (within ``--radius``
of the beam of a lit move in progress) and ``far``, per path and overall.

    python scripts/curve/eval_curve.py regress
    python scripts/curve/eval_curve.py curve --arc checkpoints/arcseg/<run>.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np
import torch

from dataset import DATA_ROOT
from filters import FilteredAgent, load_filter
from models._arcseg.agent import FINAL_RUN, ArcPairAgent, load_pair
from models._arcseg.moves import MovePath
from models._pathdon import Toolpath
from models._varpower import PowerSchedule
from models.pksegnet.agent import build_agent as build_blended
from segnet_video import beam_state, eval_runs
from utils import DEFAULT_FIGURES_DIR, resolve_device

CEDED = PROJECT_ROOT / "checkpoints" / "segnet" / f"segnet-{FINAL_RUN}.pt"
PATCH = PROJECT_ROOT / "checkpoints" / "pksegnet" / f"pksegnet-{FINAL_RUN}.pt"
FILTER = PROJECT_ROOT / "checkpoints" / "filters" / "fourier-depth-joint-pinn1e-5-weier32-free-20261030-032957.pt"
EVAL_PATHS = DATA_ROOT / "curve" / "eval_paths"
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


def near_mask(times: np.ndarray, lit_at, position, xs: np.ndarray, ys: np.ndarray, nz: int,
              radius: float, device) -> torch.Tensor:
    """``[T, nodes]``: within ``radius`` mm of the beam of a lit move in progress."""
    near = torch.zeros(len(times), len(xs) * len(ys) * nz, dtype=torch.bool, device=device)
    for i, t in enumerate(times):
        if lit_at(float(t)):
            bx, by, _ = position(float(t))
            plane = np.hypot(xs[:, None] - float(bx), ys[None, :] - float(by)) <= radius
            near[i] = torch.as_tensor(np.repeat(plane.reshape(-1), nz), device=device)
    return near


def score(agents: dict, times: np.ndarray, truth: torch.Tensor, near: torch.Tensor) -> dict[str, Tally]:
    tallies = {}
    for name, agent in agents.items():
        error = agent.fields_at(times) - truth
        tally = Tally()
        tally.add("all", error)
        tally.add("near", error[near])
        tally.add("far", error[~near])
        tallies[name] = tally
        del error
    return tallies


def report(per_run: dict, totals: dict, names: list[str], radius: float) -> dict:
    overall = {model: tally.summary() for model, tally in totals.items()}
    print(f"\nnear = within {radius:g} mm of the beam of a lit move in progress\n")
    for metric in ("rmse", "max"):
        print(f"{metric.upper()} (K)\n")
        print("| run | " + " | ".join(f"{m} {r}" for m in names for r in REGIONS) + " |")
        print("|---|" + "---:|" * (len(names) * len(REGIONS)))
        for run, row in [*per_run.items(), ("overall", overall)]:
            cells = [f"{row[m][r][metric]:.3f}" if metric == "rmse" else f"{row[m][r][metric]:.1f}"
                     for m in names for r in REGIONS]
            print(f"| {run} | " + " | ".join(cells) + " |")
        print()
    return overall


@torch.no_grad()
def regress(args, device) -> dict:
    base, patch, info = load_pair(CEDED, PATCH, device, arc=args.arc)
    post = load_filter(FILTER, device)
    per_run, totals = {}, None
    for name, directory in eval_runs().items():
        path = Toolpath.load(directory / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
        original = build_blended(CEDED, PATCH, directory / "toolpath.json", directory / "power.json",
                                 device=device)
        arc = ArcPairAgent(base, patch, MovePath.from_toolpath(path), schedule, info, device)
        agents = {"original": original, "arc": arc,
                  "original+filter": FilteredAgent(original, post), "arc+filter": FilteredAgent(arc, post)}
        nx, ny, nz = original.grid_shape
        nodes = nx * ny * nz
        rows = np.load(directory / "data_varP.npy", mmap_mode="r")
        times = np.asarray(rows[::nodes, 3], dtype=float)
        truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes),
                                device=device)
        xs = np.asarray(rows[0:nodes:ny * nz, 0], dtype=float)
        ys = np.asarray(rows[0:ny * nz:nz, 1], dtype=float)
        near = near_mask(times, lambda t: beam_state(path, t)[0] == "lit", path.position, xs, ys, nz,
                         args.radius, device)
        tallies = score(agents, times, truth, near)
        if totals is None:
            totals = {m: Tally() for m in agents}
        per_run[name] = {m: t.summary() for m, t in tallies.items()}
        for m, t in tallies.items():
            totals[m].merge(t)
        gap = float((original.fields_at(times) - arc.fields_at(times)).abs().max())
        per_run[name]["max_gap_original_arc_K"] = gap
        print(f"[{name}] " + "  ".join(f"{m} {s['all']['rmse']:.3f}" for m, s in per_run[name].items()
                                       if isinstance(s, dict)) + f"  |orig - arc| max {gap:.2e} K", flush=True)
        del agents, original, arc, truth
        torch.cuda.empty_cache()
    names = list(totals)
    overall = report({k: {m: v[m] for m in names} for k, v in per_run.items()}, totals, names, args.radius)
    return {"overall": overall, "runs": per_run}


def load_truth(directory: Path, device) -> tuple[np.ndarray, torch.Tensor]:
    times = np.load(directory / "times.npy")
    truth = torch.as_tensor(np.load(directory / "T_float32.npy"), device=device)
    return times, truth


@torch.no_grad()
def curve(args, device) -> dict:
    if args.arc is None:
        raise SystemExit("curve needs --arc, the fine-tuned arc weights")
    tuned_base, tuned_patch, info = load_pair(CEDED, PATCH, device, arc=args.arc)
    post = load_filter(FILTER, device)
    manifest = json.loads((EVAL_PATHS / "manifest.json").read_text())
    per_run, totals = {}, None
    for entry in manifest["runs"]:
        directory = EVAL_PATHS / entry["run"]
        moves = MovePath.load(directory / "arcpath.json")
        schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
        polyline = build_blended(CEDED, PATCH, directory / "toolpath.json", directory / "power.json",
                                 device=device)
        tuned = ArcPairAgent(tuned_base, tuned_patch, moves, schedule, info, device)
        agents = {"a_polyline": polyline, "c_finetuned": tuned,
                  "a_polyline+filter": FilteredAgent(polyline, post),
                  "c_finetuned+filter": FilteredAgent(tuned, post)}
        times, truth = load_truth(directory, device)
        nx, ny, nz = tuned.grid_shape
        grid = np.arange(nx) * 0.25
        near = near_mask(times, lambda t: (k := moves.live(t)) is not None and bool(moves.on[k]),
                         moves.position, grid, np.arange(ny) * 0.25, nz, args.radius, device)
        tallies = score(agents, times, truth, near)
        if totals is None:
            totals = {m: Tally() for m in agents}
        per_run[entry["run"]] = {m: t.summary() for m, t in tallies.items()}
        for m, t in tallies.items():
            totals[m].merge(t)
        print(f"[{entry['run']}] " + "  ".join(f"{m} {s['all']['rmse']:.3f}"
                                               for m, s in per_run[entry["run"]].items()), flush=True)
        del agents, polyline, tuned, truth
        torch.cuda.empty_cache()
    overall = report(per_run, totals, list(totals), args.radius)
    return {"overall": overall, "runs": per_run}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("regress", "curve"))
    parser.add_argument("--arc", type=Path, default=None, help="fine-tuned arc weights (finetune_arc.py)")
    parser.add_argument("--radius", type=float, default=3.25)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    result = (regress if args.kind == "regress" else curve)(args, device)
    out = args.out or DEFAULT_FIGURES_DIR / "eval" / "curve" / f"{args.kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ceded": str(CEDED), "patch": str(PATCH), "filter": str(FILTER),
                               "arc": str(args.arc) if args.arc else None, "near_radius_mm": args.radius,
                               **result}, indent=2))
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
