"""Play SegNet back against the solver on the whole-path varP runs: top face, one video per path.

Frames are the solver's stored snapshots (every ``snap_dt``, 0.1 s here) -- the
only times a whole path has a truth to compare against. Each frame shows the
simulation, SegNet's prediction on the same colour scale, and their signed
difference on a fixed symmetric scale (``--error-range``, clipped beyond it), so
red is over-prediction, blue under, and one frame can be read against the next.

Every panel carries the lit trail so far, the beam, and the start of the move in
progress (a segment's own frame is anchored there). The error panel also marks
the top-face node with the largest error.

The runs are the 8 held-out power curves of ``train_varP_snap0.1`` and the 8
unseen paths of ``test_unseen_varP_snap0.1``; ``--runs`` picks some by name.

``--patch`` plays PkSegNet instead: ``--checkpoint`` is then the ceded SegNet and
the patch is blended over it (:mod:`models.pksegnet.agent`), the move in
progress has its blend band drawn as two circles about the beam, and the videos
land in ``figures/eval/pksegnet``. ``--filter`` (with ``--patch``) passes the blend
through a post-filter (``filters/fit.py``); the videos then land in
``figures/eval/pksegnet_<filter>``.

    python scripts/segnet_video.py
    python scripts/segnet_video.py --runs random_0 raster_s7 --fps 10
    python scripts/segnet_video.py --checkpoint checkpoints/segnet/<ceded>.pt \\
        --patch checkpoints/pksegnet/<patch>.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

from filters import FilteredAgent, FourierFilter, load_filter
from models._pathdon import Toolpath
from models._varpower import PowerSchedule
from models.sdon.segments import TIME_TOLERANCE
from models.pksegnet.agent import build_agent as build_blended
from models.segnet.fast_agent import build_agent
from utils import DEFAULT_FIGURES_DIR, load_checkpoint, resolve_device

DATA = PROJECT_ROOT.parent / "data"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "segnet" / "segnet-varP-early-20261016-085225.pt"
INK = "#52514e"
START = "#00c853"


def eval_runs() -> dict[str, Path]:
    """The held-out power curves of the train corpus, then the unseen paths, by run name."""
    runs = {}
    for corpus, held_only in (("train_varP_snap0.1", True), ("test_unseen_varP_snap0.1", False)):
        manifest = json.loads((DATA / corpus / "manifest.json").read_text())
        for run in manifest["runs"]:
            if not held_only or run["split"] != "train":
                runs[run["run"]] = DATA / corpus / run["run"]
    return runs


def beam_state(path: Toolpath, t: float) -> tuple[str, int | None]:
    """What the beam is doing at ``t``, and the move in progress (None on a node or after the scan)."""
    if t > path.duration + TIME_TOLERANCE:
        return "cooling", None
    k = int(np.searchsorted(path.t_nodes, t - TIME_TOLERANCE, side="right")) - 1
    if k < 0 or k >= len(path.on) or path.t_nodes[k + 1] <= t + TIME_TOLERANCE:
        return "node", None
    return ("lit" if path.on[k] else "dark"), k


@torch.no_grad()
def fields(directory: Path, checkpoint: Path, device: torch.device, patch: Path | None = None,
           post: FourierFilter | None = None) -> dict:
    """Times, top-face truth / prediction / error and per-frame volume metrics for one run.

    With ``patch``, ``checkpoint`` is a ceded SegNet and the prediction is the two blended;
    ``post`` filters the prediction.
    """
    agent = (build_blended(checkpoint, patch, directory / "toolpath.json", directory / "power.json",
                           device=device) if patch is not None
             else build_agent(checkpoint, directory / "toolpath.json", directory / "power.json",
                              device=device))
    if post is not None:
        agent = FilteredAgent(agent, post)
    nx, ny, nz = agent.grid_shape
    nodes = nx * ny * nz
    rows = np.load(directory / "data_varP.npy", mmap_mode="r")
    if rows.shape[0] % nodes:
        raise SystemExit(f"{directory}: {rows.shape[0]} rows is not a whole number of {nodes}-node snapshots")
    times = np.asarray(rows[::nodes, 3], dtype=float)
    truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes), device=device)
    predicted = agent.fields_at(times)
    error = predicted - truth
    top = lambda f: f.view(len(times), nx, ny, nz)[..., -1].cpu().numpy()
    out = {
        "times": times,
        "x": np.asarray(rows[0:nodes:ny * nz, 0], dtype=float),
        "y": np.asarray(rows[0:ny * nz:nz, 1], dtype=float),
        "truth": top(truth), "predicted": top(predicted), "error": top(error),
        "rmse": error.pow(2).mean(1).sqrt().cpu().numpy(),
        "worst": error.abs().amax(1).cpu().numpy(),
        "overall": float(error.double().pow(2).mean().sqrt()),
    }
    del agent, truth, predicted, error
    torch.cuda.empty_cache()
    return out


def render(name: str, path: Toolpath, schedule: PowerSchedule, run: dict, bound: float,
           fps: int, dpi: int, provenance: str, out: Path, label: str = "SegNet",
           band: tuple[float, float] | None = None) -> None:
    """``band`` (m), when given, is drawn as two circles about the beam of a lit move in progress."""
    times, xs, ys = run["times"], run["x"], run["y"]
    h = xs[1] - xs[0]
    extent = [xs[0] - h / 2, xs[-1] + h / 2, ys[0] - h / 2, ys[-1] + h / 2]
    style = dict(origin="lower", extent=extent, aspect="equal", interpolation="nearest")
    field = dict(cmap="inferno", vmin=float(run["truth"].min()), vmax=float(run["truth"].max()))

    figure, axes = plt.subplots(1, 3, figsize=(15.5, 5.6), constrained_layout=True)
    images = [axes[0].imshow(run["truth"][0].T, **style, **field),
              axes[1].imshow(run["predicted"][0].T, **style, **field),
              axes[2].imshow(run["error"][0].T, **style, cmap="RdBu_r", vmin=-bound, vmax=bound)]
    figure.colorbar(images[0], ax=axes[:2].tolist(), label="T [K] on the top face", shrink=0.85)
    figure.colorbar(images[2], ax=axes[2], label=f"{label} - simulation [K], clipped at ±{bound:g}",
                    shrink=0.85, extend="both")
    axes[0].set_title("simulation", fontsize=10)
    axes[1].set_title(label, fontsize=10)
    error_title = axes[2].set_title("", fontsize=10)

    # Sampled once, finely; the trail is a revealed prefix. Dark stretches are NaN
    # so it breaks over them, as in `visualize_don.mark_beam`.
    sample = np.linspace(0.0, path.duration, max(2, int(round(path.duration / 0.01)) + 1))
    tx, ty, lit = path.position(sample)
    tx, ty = np.where(lit, tx, np.nan), np.where(lit, ty, np.nan)
    trails, beams, starts = [], [], []
    for axis, colour in zip(axes, ("white", "white", "#111111")):
        axis.plot(tx, ty, color=colour, alpha=0.18, linewidth=0.9)
        trails.append(axis.plot([], [], color=colour, alpha=0.55, linewidth=1.2)[0])
        beams.append(axis.plot([], [], "o", mfc="none", ms=11, mew=1.6, mec=colour)[0])
        starts.append(axis.plot([], [], "+", ms=12, mew=2.0, color=START)[0])
        axis.set_xlabel("x [mm]", fontsize=9)
        axis.tick_params(labelsize=8, colors=INK)
    axes[0].set_ylabel("y [mm]", fontsize=9)
    turn = np.linspace(0.0, 2.0 * np.pi, 65)
    rings = [(radius * 1e3, axis.plot([], [], color=colour, alpha=0.7, linewidth=0.9, linestyle=(0, (3, 2)))[0])
             for radius in (band or ()) for axis, colour in zip(axes, ("white", "white", "#111111"))]
    (largest,) = axes[2].plot([], [], "s", mfc="none", ms=9, mew=1.4, mec="#111111")
    title = figure.suptitle("", fontsize=11, color=INK, family="monospace")
    figure.supxlabel(provenance, fontsize=7.5, color=INK, family="monospace")

    def update(i: int):
        t = float(times[i])
        state, k = beam_state(path, t)
        for image, key in zip(images, ("truth", "predicted", "error")):
            image.set_data(run[key][i].T)
        shown = sample <= min(t, path.duration)
        bx, by, _ = path.position(t)
        for trail, beam, start in zip(trails, beams, starts):
            trail.set_data(tx[shown], ty[shown])
            beam.set_data([float(bx)], [float(by)])
            beam.set_alpha(1.0 if state == "lit" else 0.5)
            start.set_data(*(([path.nodes[k][0]], [path.nodes[k][1]]) if k is not None else ([], [])))
        for radius, ring in rings:
            ring.set_data(*((float(bx) + radius * np.cos(turn), float(by) + radius * np.sin(turn))
                            if state == "lit" else ([], [])))
        ix, iy = np.unravel_index(int(np.abs(run["error"][i]).argmax()), run["error"][i].shape)
        largest.set_data([xs[ix]], [ys[iy]])
        error_title.set_text(f"{label} - simulation   top max |error| {np.abs(run['error'][i]).max():.0f} K")
        age = f"{t - path.t_nodes[k]:4.2f} s" if k is not None else "   -  "
        power = float(np.asarray(schedule(t))) if state == "lit" else 0.0
        title.set_text(f"{name}   t = {t:5.2f} s   {state:<7}   move age {age}   P = {power:5.1f} W   |   "
                       f"volume RMSE {run['rmse'][i]:5.1f} K   max |error| {run['worst'][i]:4.0f} K")
        return []

    # Lay out once with the first frame's text, then freeze, so the axes do not
    # shift as the titles change length.
    update(0)
    figure.canvas.draw()
    figure.set_layout_engine("none")
    animation = FuncAnimation(figure, update, frames=len(times), blit=False)
    animation.save(out, writer="ffmpeg", fps=fps, dpi=dpi, savefig_kwargs={"facecolor": "white"})
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT,
                        help="a SegNet checkpoint; with --patch, the ceded SegNet it is blended over")
    parser.add_argument("--patch", type=Path, default=None,
                        help="a PkSegNet checkpoint: play the blend instead (default: SegNet alone)")
    parser.add_argument("--filter", type=Path, default=None,
                        help="a post-filter (filters/fit.py) for the blend; needs --patch")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="run names (default: all 16 evaluation paths)")
    parser.add_argument("--fps", type=int, default=5,
                        help="10 is real time at 0.1 s snapshots (default: 5)")
    parser.add_argument("--error-range", type=float, default=300.0,
                        help="K; the error colour scale is ± this, clipped beyond it (default: 300)")
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: figures/eval/segnet, or figures/eval/pksegnet with --patch, "
                             "or figures/eval/pksegnet_<filter> with --filter")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    if args.filter is not None and args.patch is None:
        raise SystemExit("--filter needs --patch: the filters are fit on a ceded SegNet + patch pair")
    if args.out_dir is None:
        args.out_dir = DEFAULT_FIGURES_DIR / "eval" / (f"pksegnet_{args.filter.stem}" if args.filter
                                                       else "pksegnet" if args.patch else "segnet")
    band = tuple(load_checkpoint(args.patch, map_location="cpu")["band"]) if args.patch else None

    available = eval_runs()
    names = args.runs or list(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown runs {unknown}; have {list(available)}")

    device = resolve_device(args.device)
    post = load_filter(args.filter, device) if args.filter is not None else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        directory = available[name]
        path = Toolpath.load(directory / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
        run = fields(directory, args.checkpoint, device, args.patch, post)
        out = args.out_dir / f"{(args.filter or args.patch or args.checkpoint).stem}_{name}_top.mp4"
        models = f"{args.checkpoint.stem} + {args.patch.stem}" if args.patch else args.checkpoint.stem
        if args.filter is not None:
            models += f" + {args.filter.stem}"
        render(name, path, schedule, run, args.error_range, args.fps, args.dpi,
               f"{models}   {directory.parent.name}/{name}", out,
               label="PkSegNet + filter" if args.filter else "PkSegNet" if args.patch else "SegNet", band=band)
        print(f"[{name}] {len(run['times'])} frames, RMSE {run['overall']:.2f} K, "
              f"max |error| {run['worst'].max():.0f} K -> {out}", flush=True)


if __name__ == "__main__":
    main()
