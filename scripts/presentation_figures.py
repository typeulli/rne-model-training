"""The final presentation's remaining figures: SegNet against the Control and the solver.

Models (every prediction passes through its own depth filter):

  segnet    SegNet = SegNet (PINN): joint pinn1e-5 weier32-free, filter ...-20261030-032957
  lambda0   SegNet (lambda = 0): joint weier32-free, filter ...-20261030-032752
  control   the Control: DeepONet inner-product SegCell, joint, lambda = 0, retrained on the fixed
            truth (joint pinn0), filter ...-20261029-022702
  pidon     PI-DeepONet (models/pinn_don, best checkpoint), no filter; the video and pidon_figs steps only

Steps, in order (``all`` runs them all; each later one reads what the earlier ones wrote):

  verify    full-path RMSE of every model on the 16 evaluation paths against the references the
            figures quote; stops if one is off
  compute   the frame of each Task A path (a stored lit time) and its fields: the solver's own
            solve (checked against the stored snapshot), the Control and SegNet
  grid      Task A: temperature_grid.png / .html and panels/<path>__<column>.png
  zoom      Task B: beam_zoom.png / .html, spiral_out about the beam
  paths     Task D: second_data.py's figures for spiral_out and random_1 (a lit and an unlit time)
  contour   Task E, first version: raster_s7 top face over the whole path, SegNet in contour
            bands, contour/raster_s7_top.mp4 / .gif
  video     Task E: the same with PI-DeepONet beside SegNet, in figures/eval's colours,
            video/raster_s7_top_pidon.mp4 / .gif
  pidon_figs  temperature_grid_pidon.png / beam_zoom_pidon.png: the grid and the zoom with
            PI-DeepONet (no filter) in the Control's place, SegNet first, without the side notes
  report  REPORT.md from the json files the steps wrote, then figures/presentation.zip

Task C (the inverse problem) is ``scripts/inverse_power.py``; ``report`` reads its json.

    python scripts/presentation_figures.py [step ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import second_data as sd  # this script's neighbour
from compare_pksegnet import Tally  # this script's neighbour
from filters import FilteredAgent, load_filter
from models._pathdon import Toolpath
from models._varpower import PowerSchedule
from models.pksegnet.agent import build_agent as build_blended
from segnet_video import DATA, beam_state, eval_runs  # this script's neighbour
from utils import DEFAULT_FIGURES_DIR, resolve_device

OUT = DEFAULT_FIGURES_DIR / "presentation"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
MODELS = {
    "segnet": ("varP-early-ceded-edge-offgrid-joint-pinn1e-5-weier32-free-20261029-141915",
               "fourier-depth-joint-pinn1e-5-weier32-free-20261030-032957.pt"),
    "lambda0": ("varP-early-ceded-edge-offgrid-joint-weier32-free-20261029-141903",
                "fourier-depth-joint-weier32-free-20261030-032752.pt"),
    "control": ("varP-early-ceded-edge-offgrid-joint-pinn0-20261028-080155",
                "fourier-depth-joint-pinn0-20261029-022702.pt"),
}
NAMES = {"truth": "Solver", "control": "Control", "segnet": "SegNet", "lambda0": "SegNet (λ=0)"}

# The numbers the slides quote, K: full-path RMSE after the filter (the Control also before it),
# and SegNet's within 3.25 mm of a lit beam over the 16 paths.
REFERENCE = {"segnet": {"raster_s6": 0.172, "spiral_out": 0.202, "random_1": 0.596},
             "control_16": {"filtered": 1.561, "unfiltered": 2.097},
             "segnet_16_near": 0.556}
TOLERANCE = 0.0015  # K: the references are given to three decimals
NEAR_MM = 3.25

GRID_PATHS = {"raster_s6": "trained shape", "spiral_out": "new shape", "random_1": "random path"}
ZOOM_PATH, ZOOM_HALF = "spiral_out", 3.0  # mm
GRID_COLUMNS = (("truth", "Solver"), ("control", "Control"), ("segnet", "SegNet"),
                ("control_err", "Control − Solver"), ("segnet_err", "SegNet − Solver"))
VIDEO_PATH = "raster_s7"
PIDON = CHECKPOINTS / "pinn_don" / "pinn_don-varP-early-edge-offgrid-pinn1e-5-20261107-152915.pt"
PIDON_STEM = f"{VIDEO_PATH}_top_pidon"
# PI-DeepONet's full-path RMSE on raster_s7 (no filter), from its 16-path evaluation, K
PIDON_REFERENCE, PIDON_TOLERANCE = 92.266, 0.01


def agent_for(name: str, run: Path, device: torch.device, filtered: bool = True):
    tag, filt = MODELS[name]
    agent = build_blended(CHECKPOINTS / "segnet" / f"segnet-{tag}.pt", CHECKPOINTS / "pksegnet" / f"pksegnet-{tag}.pt",
                          run / "toolpath.json", run / "power.json", device=device)
    return FilteredAgent(agent, load_filter(CHECKPOINTS / "filters" / filt, device)) if filtered else agent


def stored_fields(run: Path, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """The stored snapshot times and fields ``[T, nodes]`` of ``data_varP.npy`` (memory-mapped)."""
    rows = np.load(run / "data_varP.npy", mmap_mode="r")
    times = np.asarray(rows[::nodes, 3], dtype=float)
    return times, rows


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# -- verify ----------------------------------------------------------------------


@torch.no_grad()
def verify(device: torch.device) -> None:
    """Full-path RMSE of each model on each evaluation path, every stored snapshot and node."""
    runs = eval_runs()
    tallies = {key: {} for key in ("segnet", "lambda0", "control", "control_unfiltered")}
    for name, run in runs.items():
        path = Toolpath.load(run / "toolpath.json")
        control = agent_for("control", run, device, filtered=False)
        nx, ny, nz = control.grid_shape
        nodes = nx * ny * nz
        times, rows = stored_fields(run, nodes)
        truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes), device=device)
        xs = np.asarray(rows[0:nodes:ny * nz, 0], dtype=float)
        ys = np.asarray(rows[0:ny * nz:nz, 1], dtype=float)
        near = torch.zeros(len(times), nodes, dtype=torch.bool, device=device)
        for i, t in enumerate(times):
            if beam_state(path, float(t))[0] == "lit":
                bx, by, _ = path.position(float(t))
                plane = np.hypot(xs[:, None] - float(bx), ys[None, :] - float(by)) <= NEAR_MM
                near[i] = torch.as_tensor(np.repeat(plane.reshape(-1), nz), device=device)

        raw = control.fields_at(times)
        post = load_filter(CHECKPOINTS / "filters" / MODELS["control"][1], device)
        predictions = {"control_unfiltered": raw, "control": post(times, raw)}
        del control
        for key in ("segnet", "lambda0"):
            predictions[key] = agent_for(key, run, device).fields_at(times)
        line = []
        for key, field in predictions.items():
            error = field - truth
            tally = Tally()
            tally.add("all", error)
            tally.add("near", error[near])
            tally.add("far", error[~near])
            tallies[key][name] = tally
            line.append(f"{key} {tally.summary()['all']['rmse']:.3f}")
        del predictions, truth, near
        torch.cuda.empty_cache()
        print(f"[verify] {name}: " + ", ".join(line) + " K", flush=True)

    out = {"models": {k: {"tag": t, "filter": f} for k, (t, f) in MODELS.items()},
           "metric": "RMSE (K) over every stored snapshot (data_varP.npy) and node of a path; near = "
                     f"within {NEAR_MM:g} mm (plane) of the beam of a lit move in progress, every depth; "
                     "the 16-path value pools all paths' squared errors",
           "runs": {}, "overall": {}, "reference": REFERENCE, "checks": []}
    for key, per_run in tallies.items():
        total = Tally()
        for name, tally in per_run.items():
            total.merge(tally)
            out["runs"].setdefault(name, {})[key] = tally.summary()
        out["overall"][key] = total.summary()
        out["overall"][key]["mean_of_paths_rmse"] = float(np.mean([t.summary()["all"]["rmse"] for t in per_run.values()]))

    def check(label: str, value: float, reference: float) -> None:
        ok = abs(value - reference) <= TOLERANCE
        out["checks"].append({"what": label, "value": value, "reference": reference, "ok": ok})
        print(f"[verify] {'ok ' if ok else 'OFF'} {label}: {value:.4f} K (reference {reference:.3f})", flush=True)

    for name, ref in REFERENCE["segnet"].items():
        check(f"SegNet full-path RMSE, {name}", out["runs"][name]["segnet"]["all"]["rmse"], ref)
    check("Control 16-path RMSE, filtered", out["overall"]["control"]["all"]["rmse"], REFERENCE["control_16"]["filtered"])
    check("Control 16-path RMSE, unfiltered", out["overall"]["control_unfiltered"]["all"]["rmse"],
          REFERENCE["control_16"]["unfiltered"])
    check(f"SegNet 16-path RMSE within {NEAR_MM:g} mm of the beam", out["overall"]["segnet"]["near"]["rmse"],
          REFERENCE["segnet_16_near"])
    write_json(OUT / "verify.json", out)
    if not all(c["ok"] for c in out["checks"]):
        raise SystemExit("[verify] a reference does not match: stopping (see verify.json)")
    print(f"[verify] all references match -> {OUT / 'verify.json'}")


# -- compute: the Task A / B frames ---------------------------------------------------


def frame_time(path: Toolpath, times: np.ndarray) -> float:
    """The stored time nearest the middle of the lit move whose middle is nearest the path's
    (ties to the later time), at least 0.2 s into that move and 0.05 s before it ends."""
    moves = [k for k in range(len(path.on)) if path.on[k]]
    middle = lambda k: 0.5 * (path.t_nodes[k] + path.t_nodes[k + 1])
    k = min(moves, key=lambda k: (round(abs(middle(k) - path.duration / 2), 9), -k))
    inside = [t for t in times if path.t_nodes[k] + 0.2 - 1e-9 <= t <= path.t_nodes[k + 1] - 0.05 + 1e-9]
    if not inside:
        raise SystemExit(f"no stored time 0.2 s into move {k + 1}")
    return float(min(inside, key=lambda t: (round(abs(t - middle(k)), 9), -t)))


FRAME_RULE = ("the stored time nearest the middle of the lit move whose middle is nearest the path's "
              "(ties to the later time), at least 0.2 s into that move and 0.05 s before it ends")


def region_stats(error: np.ndarray, mask: np.ndarray | None = None) -> dict:
    e = error if mask is None else error[mask]
    return {"rms_K": float(np.sqrt(np.mean(e.astype(np.float64) ** 2))), "max_abs_K": float(np.abs(e).max()),
            "points": int(e.size)}


@torch.no_grad()
def compute(device: torch.device) -> None:
    """Per Task A path: its frame time, the solver's field there (checked against the stored
    snapshot) and the Control's and SegNet's, with their errors by region."""
    runs, frames, arrays = eval_runs(), {}, {}
    for name, kind in GRID_PATHS.items():
        run = runs[name]
        config = json.loads((run / "config.json").read_text())
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        x, y, z = (a.numpy() for a in sd.heat_torch.make_grid(config["domain_mm"], float(config["ele_size_mm"]),
                                                               "cpu", torch.float64))
        times, _ = stored_fields(run, len(x) * len(y) * len(z))
        t = frame_time(path, times)
        state, move = beam_state(path, t)
        truth = sd.solve_truth(config, path, schedule, np.array([t]), device)[0]
        check = sd.stored_check(run, np.array([t]), truth[None])
        if not check or max(c["max_abs_K"] for c in check.values()) > 1e-3:
            raise SystemExit(f"[compute] {name}: the solve does not reproduce the stored snapshot at {t} s: {check}")
        fields = {"truth": truth}
        for key in ("control", "segnet"):
            fields[key] = agent_for(key, run, device).fields_at(np.array([t])).double().cpu().numpy().reshape(truth.shape)
            torch.cuda.empty_cache()
        bx, by, firing = path.position(t)
        plane = np.hypot(x[:, None] - float(bx), y[None, :] - float(by))
        near = np.repeat((plane <= NEAR_MM)[..., None], len(z), axis=2)
        box = (np.abs(x - float(bx)) <= ZOOM_HALF + 1e-9)[:, None] & (np.abs(y - float(by)) <= ZOOM_HALF + 1e-9)[None, :]
        row = {"kind": kind, "t_s": t, "state": sd.frame_state(path, t, None), "move": None if move is None else move + 1,
               "since_move_start_s": round(t - float(path.t_nodes[move]), 6), "beam_mm": [float(bx), float(by)],
               "stored_check": check, "truth_max_K": float(truth.max()), "truth_top_max_K": float(truth[..., -1].max())}
        for key in ("control", "segnet"):
            e = fields[key] - truth
            row[key] = {"top": region_stats(e[..., -1]), "volume": region_stats(e),
                        "near": region_stats(e, near), "zoom_top": region_stats(e[..., -1], box)}
        frames[name] = row
        for key, f in fields.items():
            arrays[f"{name}__{key}"] = f.astype(np.float32)
        arrays["x"], arrays["y"], arrays["z"] = x, y, z
        print(f"[compute] {name}: t = {t:g} s ({row['state']}), stored check "
              + ", ".join(f"{c['max_abs_K']:.1e} K" for c in check.values())
              + " | " + " | ".join(f"{NAMES[k]} top RMS {row[k]['top']['rms_K']:.3f} max {row[k]['top']['max_abs_K']:.2f} K"
                                   for k in ("control", "segnet")), flush=True)
    np.savez_compressed(OUT / "frames.npz", **arrays)
    write_json(OUT / "frames.json", {"rule": FRAME_RULE,
                                     "regions": {"top": "the top face", "volume": "every node",
                                                 "near": f"nodes within {NEAR_MM:g} mm (plane) of the beam, every depth",
                                                 "zoom_top": f"top-face nodes within ±{ZOOM_HALF:g} mm of the beam in x and y"},
                                     "paths": frames})


# -- plot helpers -------------------------------------------------------------------

FONT = 6.5


def error_bounds(m: float, count: int = 7) -> list[float]:
    """Symmetric 1-2-5 band edges whose outermost is the first at or above ``m``: nothing clips."""
    series = [k * 10.0**e for e in range(-3, 6) for k in (1, 2, 5)]
    top = next(i for i, v in enumerate(series) if v >= m)
    chosen = series[max(0, top - count + 1): top + 1]
    return [-v for v in chosen[::-1]] + chosen


def error_style(bounds: list[float]):
    cmap = sd.discrete("RdBu_r", len(bounds) - 1)
    return cmap, matplotlib.colors.BoundaryNorm(bounds, cmap.N)


def path_so_far(ax, path: Toolpath, t: float, lw: float = 0.35) -> None:
    nodes = np.asarray(path.nodes)
    for k, on in enumerate(path.on):
        t0, t1 = path.t_nodes[k], path.t_nodes[k + 1]
        if t0 >= t:
            break
        end = nodes[k + 1] if t1 <= t else np.asarray(path.position(t)[:2], dtype=float)
        ax.plot([nodes[k][0], end[0]], [nodes[k][1], end[1]], color=sd.INK, lw=lw, ls="-" if on else ":", alpha=0.6)


def beam_mark(ax, path: Toolpath, t: float, size: float = 4.5) -> None:
    """A triangle on the beam: filled when it fires."""
    bx, by, firing = path.position(t)
    ax.plot([float(bx)], [float(by)], ls="none", marker="^", ms=size, mew=0.6,
            color=sd.INK if firing else "none", mec="white" if firing else sd.INK)


def draw_temperature(ax, x, y, f, melt_lw: float = 1.0, iso_lw: float = 0.25):
    bounds, cmap, norm = sd.temperature_norm()
    filled = ax.contourf(x, y, f.T, levels=bounds, cmap=cmap, norm=norm, extend="both")
    lines = [v for v in sd.T_LEVELS[:-2] if f.min() < v < f.max()]
    if lines and iso_lw > 0:
        ax.contour(x, y, f.T, levels=lines, colors="k", linewidths=iso_lw, alpha=0.5)
    if f.max() > sd.SOLIDUS:
        ax.contour(x, y, f.T, levels=[sd.SOLIDUS], colors=sd.MELT, linewidths=melt_lw)
    if f.max() > sd.LIQUIDUS:
        ax.contour(x, y, f.T, levels=[sd.LIQUIDUS], colors=sd.MELT, linewidths=0.7 * melt_lw, linestyles="--")
    return filled


def draw_error(ax, x, y, e, bounds):
    cmap, norm = error_style(bounds)
    return ax.contourf(x, y, e.T, levels=bounds, cmap=cmap, norm=norm)


def plain_axes(ax, x, y, left: bool, bottom: bool, ticks=(0, 10, 20), tucked: bool = True,
               size: float = FONT - 0.5) -> None:
    """Equal axes on the plate; ``tucked`` keeps the end tick labels inside the panel's span, so
    panels set side by side do not run their numbers together."""
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")
    ax.tick_params(labelsize=size, length=2, width=0.5, pad=1.5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    labels = [f"{v:g}" for v in ticks]
    ax.set_xticklabels(labels if bottom else [])
    ax.set_yticklabels(labels if left else [])
    if tucked:
        if bottom:
            ax.get_xticklabels()[0].set_ha("left")
            ax.get_xticklabels()[-1].set_ha("right")
        if left:
            ax.get_yticklabels()[0].set_va("bottom")
            ax.get_yticklabels()[-1].set_va("top")
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color(sd.INK)


def stat_note(ax, e: np.ndarray, where: str = "upper left", size: float = FONT - 1) -> None:
    text = f"RMS {np.sqrt(np.mean(e.astype(np.float64)**2)):.2f} K\nmax {np.abs(e).max():.1f} K"
    xy = {"upper left": (0.03, 0.97, "left", "top"), "lower left": (0.03, 0.03, "left", "bottom")}[where]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=size, color="#222222",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.75})


def temperature_bar(fig, rect, mappable, size: float = FONT) -> None:
    bounds = sd.temperature_norm()[0]
    cax = fig.add_axes(rect)
    # the contour set's own colours without its extend="both" ends: a rectangular bar
    flat = matplotlib.cm.ScalarMappable(norm=mappable.norm, cmap=mappable.cmap)
    bar = fig.colorbar(flat, cax=cax, ticks=bounds, spacing="uniform", extend="neither")
    bar.ax.set_yticklabels([f"{v:g}" + (" sol." if v == sd.SOLIDUS else " liq." if v == sd.LIQUIDUS else "")
                            for v in bounds])
    bar.ax.tick_params(labelsize=size - 1, length=1.5, width=0.4, pad=1)
    bar.outline.set_linewidth(0.4)
    bar.ax.set_title("T (K)", fontsize=size, pad=7, loc="left")


def error_bar(fig, rect, mappable, bounds, size: float = FONT,
              label: str = "model − solver (K), red = model hotter") -> None:
    cax = fig.add_axes(rect)
    # the contour set's own colours without extend="both" ends (draw_error_clipped): a rectangular bar
    flat = matplotlib.cm.ScalarMappable(norm=mappable.norm, cmap=mappable.cmap)
    bar = fig.colorbar(flat, cax=cax, ticks=bounds, spacing="uniform", extend="neither")
    bar.ax.set_yticklabels([f"{v:+g}" for v in bounds])
    bar.ax.tick_params(labelsize=size - 1, length=1.5, width=0.4, pad=1)
    bar.outline.set_linewidth(0.4)
    bar.set_label(label, fontsize=size, labelpad=2)


def frames_data() -> tuple[dict, dict, dict]:
    data = dict(np.load(OUT / "frames.npz"))
    return data, read_json(OUT / "frames.json")["paths"], read_json(OUT / "verify.json")


def bold(name: str) -> str:
    return "$\\bf{" + name.replace("_", "\\_") + "}$"


# -- Task A: the temperature grid ------------------------------------------------------


def grid_fields(data: dict, name: str) -> dict:
    top = {key: data[f"{name}__{key}"][..., -1].astype(np.float64) for key in ("truth", "control", "segnet")}
    top["control_err"] = top["control"] - top["truth"]
    top["segnet_err"] = top["segnet"] - top["truth"]
    return top


def grid(device: torch.device | None = None) -> None:
    data, frames, checks = frames_data()
    x, y = data["x"], data["y"]
    runs = eval_runs()
    tops = {name: grid_fields(data, name) for name in GRID_PATHS}
    m = max(np.abs(tops[n][k]).max() for n in GRID_PATHS for k in ("control_err", "segnet_err"))
    bounds = error_bounds(m)

    # inches: the label column, five square panels in two groups, a colour bar after each group
    s, gap, top_pad, bottom_pad = 1.0, 0.05, 0.22, 0.30
    label_w, bar_gap, bar_w, bar_text_t, bar_text_e, group_gap = 1.2, 0.07, 0.08, 0.52, 0.42, 0.22
    H = top_pad + 3 * s + 2 * gap + bottom_pad
    W = 2.2 * H
    fig = plt.figure(figsize=(W, H), facecolor="white")
    lefts = [label_w + j * (s + gap) for j in range(3)]
    t_bar = lefts[-1] + s + bar_gap
    e0 = t_bar + bar_w + bar_text_t + group_gap
    lefts += [e0, e0 + s + gap]
    e_bar = lefts[-1] + s + bar_gap
    if e_bar + bar_w + bar_text_e > W + 1e-6:
        raise SystemExit(f"grid layout does not fit: {e_bar + bar_w + bar_text_e:.2f} > {W:.2f} in")
    filled_t = filled_e = None
    for r, (name, kind) in enumerate(GRID_PATHS.items()):
        frame, path = frames[name], Toolpath.load(runs[name] / "toolpath.json")
        t = frame["t_s"]
        bottom = bottom_pad + (2 - r) * (s + gap)
        for j, (key, title) in enumerate(GRID_COLUMNS):
            ax = fig.add_axes([lefts[j] / W, bottom / H, s / W, s / H])
            f = tops[name][key]
            if j < 3:
                filled_t = draw_temperature(ax, x, y, f, melt_lw=0.8)
                path_so_far(ax, path, t)
            else:
                filled_e = draw_error(ax, x, y, f, bounds)
                stat_note(ax, f)
            beam_mark(ax, path, t, size=3.5)
            plain_axes(ax, x, y, left=j == 0, bottom=r == 2)
            if r == 0:
                ax.set_title(title, fontsize=FONT + 1, pad=3)
            if r == 2 and j == 0:
                ax.set_xlabel("x (mm)", fontsize=FONT, labelpad=1)
            if j == 0 and r == 1:
                ax.set_ylabel("y (mm)", fontsize=FONT, labelpad=1)
        rmse = {k: checks["runs"][name][k]["all"]["rmse"] for k in ("control", "segnet")}
        fig.text(0.04 / W, (bottom + s / 2) / H,
                 f"{bold(name)}\n({kind})\nt = {t:g} s\n{frame['state']}\n"
                 f"full-path RMSE\n   Control {rmse['control']:.3f} K\n   SegNet {rmse['segnet']:.3f} K",
                 fontsize=FONT, va="center", ha="left", linespacing=1.35, color="#222222")
    bar_bottom, bar_h = bottom_pad + 0.1, 3 * s + 2 * gap - 0.2
    temperature_bar(fig, [t_bar / W, bar_bottom / H, bar_w / W, bar_h / H], filled_t)
    error_bar(fig, [e_bar / W, bar_bottom / H, bar_w / W, bar_h / H], filled_e, bounds)
    fig.savefig(OUT / "temperature_grid.png", dpi=300, facecolor="white")
    plt.close(fig)

    # the fifteen panels alone, all one size, the same colour ranges
    (OUT / "panels").mkdir(exist_ok=True)
    stems = {"truth": "solver", "control": "control", "segnet": "segnet", "control_err": "control_error",
             "segnet_err": "segnet_error"}
    for name in GRID_PATHS:
        frame, path = frames[name], Toolpath.load(runs[name] / "toolpath.json")
        for key, _ in GRID_COLUMNS:
            fig = plt.figure(figsize=(2.2, 2.2), facecolor="white")
            ax = fig.add_axes([0.17, 0.15, 0.78, 0.78])
            f = tops[name][key]
            if key in ("truth", "control", "segnet"):
                draw_temperature(ax, x, y, f, melt_lw=1.0, iso_lw=0.3)
                path_so_far(ax, path, frame["t_s"], lw=0.45)
            else:
                draw_error(ax, x, y, f, bounds)
                stat_note(ax, f)
            beam_mark(ax, path, frame["t_s"], size=5)
            plain_axes(ax, x, y, left=True, bottom=True, tucked=False)
            ax.set_xlabel("x (mm)", fontsize=FONT, labelpad=1)
            ax.set_ylabel("y (mm)", fontsize=FONT, labelpad=1)
            fig.savefig(OUT / "panels" / f"{name}__{stems[key]}.png", dpi=300, facecolor="white")
            plt.close(fig)
    probe = plt.figure()
    pax = probe.add_subplot()
    mappables = {"temperature": draw_temperature(pax, x, y, tops["raster_s6"]["truth"]),
                 "error": draw_error(pax, x, y, tops["raster_s6"]["segnet_err"], bounds)}
    for stem, mappable in mappables.items():
        fig = plt.figure(figsize=(0.9, 2.2), facecolor="white")
        rect = [0.12, 0.05, 0.12, 0.9]
        temperature_bar(fig, rect, mappable) if stem == "temperature" else error_bar(fig, rect, mappable, bounds)
        fig.savefig(OUT / "panels" / f"colorbar_{stem}.png", dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    plt.close(probe)

    html_grid(tops, frames, checks, x, y, bounds)
    write_json(OUT / "task_a.json", {"error_bounds_K": bounds, "error_max_abs_K": float(m),
                                     "panels_top_face": {name: {key: region_stats(tops[name][key])
                                                                for key in ("control_err", "segnet_err")}
                                                         for name in GRID_PATHS}})
    print(f"[grid] error colour range ±{bounds[-1]:g} K (largest |error| {m:.2f} K) -> {OUT / 'temperature_grid.png'}")


# -- HTML -------------------------------------------------------------------------------


def band_value(f: np.ndarray, bounds: list[float], below: float | None = None) -> np.ndarray:
    """A monotone, piecewise-linear map of ``f`` that puts band edge k at k (smooth colouring)."""
    if below is None:
        return np.interp(f, bounds, np.arange(len(bounds), dtype=float))
    lo = [below] + list(bounds) + [bounds[-1] + 1e4]
    return np.interp(f, lo, np.arange(-1, len(bounds) + 1, dtype=float))


def temperature_scale() -> tuple[list, dict]:
    bounds, cmap, _ = sd.temperature_norm()
    colours = [sd.hexcolour(cmap(k)) for k in range(len(bounds) + 1)]
    bar = {"title": {"text": "T (K)"}, "tickvals": list(range(len(bounds))),
           "ticktext": [f"{v:g}" for v in bounds]}
    return sd.stepped(colours), bar


def error_scale(bounds: list[float]) -> tuple[list, dict]:
    cmap, _ = error_style(bounds)
    colours = [sd.hexcolour(cmap(k)) for k in range(len(bounds) - 1)]
    bar = {"title": {"text": "model − solver (K)"}, "tickvals": list(range(len(bounds))),
           "ticktext": [f"{v:+g}" for v in bounds]}
    return sd.stepped(colours), bar


def html_panel(go, f: np.ndarray, x, y, kind: str, bounds: list[float], label: str):
    """The traces of one top-face panel: smooth bands, the melt lines and the hover values."""
    if kind == "T":
        value, axis = band_value(f, sd.temperature_norm()[0], below=sd.T_AMB - 1.0), "coloraxis"
        unit = "T %{customdata:.1f} K"
    else:
        value, axis = band_value(f, bounds), "coloraxis2"
        unit = "error %{customdata:+.2f} K"
    traces = [go.Heatmap(x=x, y=y, z=np.round(value.T, 3), customdata=np.round(f.T, 2), zsmooth="best",
                         coloraxis=axis, hovertemplate=f"x %{{x:.2f}} mm, y %{{y:.2f}} mm<br>{unit}<extra>{label}</extra>")]
    if kind == "T":
        for level, dash, width in ((sd.SOLIDUS, "solid", 2), (sd.LIQUIDUS, "dash", 1.5)):
            if f.max() > level:
                lx, ly = sd.contour_lines(f, level, x, y)
                traces.append(go.Scatter(x=lx, y=ly, mode="lines", line={"color": sd.MELT, "width": width, "dash": dash},
                                         hoverinfo="skip", showlegend=False))
    return traces


def beam_trace(go, path: Toolpath, t: float):
    bx, by, firing = path.position(t)
    return go.Scatter(x=[float(bx)], y=[float(by)], mode="markers", hoverinfo="skip", showlegend=False,
                      marker={"symbol": "triangle-up" if firing else "triangle-up-open", "size": 9,
                              "color": sd.INK, "line": {"color": "white", "width": 1}})


def html_layout(fig, panels: int, bounds: list[float], height: int, width: int, left: int = 150) -> None:
    t_scale, t_bar = temperature_scale()
    e_scale, e_bar = error_scale(bounds)
    nt = len(sd.temperature_norm()[0])
    fig.update_layout(
        template="none", paper_bgcolor="white", plot_bgcolor="white", height=height, width=width,
        margin={"l": left, "r": 120, "t": 60, "b": 40}, font={"size": 11},
        coloraxis={"colorscale": t_scale, "cmin": -1, "cmax": nt,
                   "colorbar": {**t_bar, "x": 1.02, "y": 0.76, "len": 0.48, "thickness": 14}},
        coloraxis2={"colorscale": e_scale, "cmin": 0, "cmax": len(bounds) - 1,
                    "colorbar": {**e_bar, "x": 1.02, "y": 0.24, "len": 0.48, "thickness": 14}})
    for k in range(1, panels + 1):
        suffix = "" if k == 1 else str(k)
        fig.layout[f"yaxis{suffix}"].update(scaleanchor=f"x{suffix}", scaleratio=1, constrain="domain")
        fig.layout[f"xaxis{suffix}"].update(constrain="domain")


def domain_ref(axis: str, k: int) -> str:
    return f"{axis} domain" if k == 1 else f"{axis}{k} domain"


def html_grid(tops: dict, frames: dict, checks: dict, x, y, bounds: list[float]) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    runs = eval_runs()
    fig = make_subplots(rows=3, cols=5, horizontal_spacing=0.015, vertical_spacing=0.04,
                        column_titles=[title for _, title in GRID_COLUMNS])
    for r, (name, kind) in enumerate(GRID_PATHS.items(), start=1):
        frame, path = frames[name], Toolpath.load(runs[name] / "toolpath.json")
        for c, (key, title) in enumerate(GRID_COLUMNS, start=1):
            f = tops[name][key]
            for trace in html_panel(go, f, x, y, "T" if c <= 3 else "E", bounds, f"{name} · {title}"):
                fig.add_trace(trace, row=r, col=c)
            fig.add_trace(beam_trace(go, path, frame["t_s"]), row=r, col=c)
            if c > 3:
                k, st = (r - 1) * 5 + c, region_stats(f)
                fig.add_annotation(text=f"RMS {st['rms_K']:.2f} K<br>max {st['max_abs_K']:.1f} K", showarrow=False,
                                   xref=domain_ref("x", k), yref=domain_ref("y", k), x=0.03, y=0.97,
                                   xanchor="left", yanchor="top", font={"size": 10}, bgcolor="rgba(255,255,255,0.75)")
        rmse = {k: checks["runs"][name][k]["all"]["rmse"] for k in ("control", "segnet")}
        fig.update_yaxes(title={"text": f"<b>{name}</b> ({kind})<br>t = {frame['t_s']:g} s, {frame['state']}<br>"
                                        f"full-path RMSE<br>Control {rmse['control']:.3f} K, SegNet {rmse['segnet']:.3f} K",
                                "font": {"size": 10}}, row=r, col=1)
    html_layout(fig, 15, bounds, height=780, width=1560, left=190)
    fig.update_layout(title={"text": "Top face: solver, Control and SegNet (both after the depth filter); "
                                     f"error colours ±{bounds[-1]:g} K", "x": 0.5, "font": {"size": 13}})
    fig.write_html(OUT / "temperature_grid.html", include_plotlyjs="cdn", full_html=True)


# -- Task B: about the beam -------------------------------------------------------------


def zoom(device: torch.device | None = None) -> None:
    data, frames, checks = frames_data()
    name, frame = ZOOM_PATH, frames[ZOOM_PATH]
    path = Toolpath.load(eval_runs()[name] / "toolpath.json")
    x, y = data["x"], data["y"]
    bx, by = frame["beam_mm"]
    t = frame["t_s"]
    inside = lambda a, c: np.flatnonzero(np.abs(a - c) <= ZOOM_HALF + 1e-9)
    ix, iy = inside(x, bx), inside(y, by)
    # one node more on each side, so the bands run to the window's edge
    sx = slice(max(ix[0] - 1, 0), min(ix[-1] + 2, len(x)))
    sy = slice(max(iy[0] - 1, 0), min(iy[-1] + 2, len(y)))
    tops = {k: v[sx, sy] for k, v in grid_fields(data, name).items()}
    xs, ys = x[sx], y[sy]
    window = lambda f: f[ix[0] - sx.start: ix[-1] - sx.start + 1, iy[0] - sy.start: iy[-1] - sy.start + 1]
    m = max(np.abs(window(tops[k])).max() for k in ("control_err", "segnet_err"))
    bounds = error_bounds(m)
    lim = lambda c, a: (max(c - ZOOM_HALF, a[0]), min(c + ZOOM_HALF, a[-1]))
    ticks = [round(bx + d, 2) for d in (-2, 0, 2)], [round(by + d, 2) for d in (-2, 0, 2)]

    s, gap, row_gap, top_pad, bottom_pad = 1.3, 0.07, 0.25, 0.24, 0.32
    left, bar_gap, bar_w, bar_text = 0.45, 0.07, 0.08, 0.55
    H = top_pad + 2 * s + row_gap + bottom_pad
    W = 2.2 * H
    fig = plt.figure(figsize=(W, H), facecolor="white")
    lefts = [left + j * (s + gap) for j in range(3)]
    bar_x = lefts[-1] + s + bar_gap
    text_x = bar_x + bar_w + bar_text + 0.1
    layout = [[("truth", "Solver"), ("control", "Control"), ("segnet", "SegNet")],
              [(None, ""), ("control_err", "Control − Solver"), ("segnet_err", "SegNet − Solver")]]
    for r, row in enumerate(layout):
        bottom = bottom_pad + (1 - r) * (s + row_gap)
        for j, (key, title) in enumerate(row):
            ax = fig.add_axes([lefts[j] / W, bottom / H, s / W, s / H])
            if key is None:
                truth = window(tops["truth"])
                ax.axis("off")
                note = (f"no melt pool:\nsolver top-face max\n{truth.max():.0f} K < solidus {sd.SOLIDUS:g} K"
                        if truth.max() < sd.SOLIDUS else "")
                if note:
                    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", fontsize=FONT,
                            color=sd.INK, linespacing=1.4)
                else:
                    ax.axis("on")
                    ax.contour(xs, ys, tops["truth"].T, levels=[sd.SOLIDUS], colors=sd.MELT, linewidths=1.2)
                    if truth.max() > sd.LIQUIDUS:
                        ax.contour(xs, ys, tops["truth"].T, levels=[sd.LIQUIDUS], colors=sd.MELT, linewidths=0.9,
                                   linestyles="--")
                    beam_mark(ax, path, t, size=5)
                    ax.set_title("Solver melt pool", fontsize=FONT + 1, pad=3)
                continue
            f = tops[key]
            if r == 0:
                filled_t = draw_temperature(ax, xs, ys, f, melt_lw=1.2, iso_lw=0.4)
            else:
                filled_e = draw_error(ax, xs, ys, f, bounds)
                stat_note(ax, window(f))
            beam_mark(ax, path, t, size=5)
            ax.set_xlim(*lim(bx, x))
            ax.set_ylim(*lim(by, y))
            ax.set_aspect("equal")
            ax.set_xticks(ticks[0])
            ax.set_yticks(ticks[1])
            ax.tick_params(labelsize=FONT - 0.5, length=2, width=0.5, pad=1.5)
            if not (r == 1 or j == 0):
                ax.set_xticklabels([])
            if r == 0 and j > 0:
                ax.set_xticklabels([])
            if j > 0 and not (r == 1 and j == 1):
                ax.set_yticklabels([])
            if r == 0 and j == 0:
                ax.set_xticklabels([])
            if r == 1 and j == 1:
                ax.set_xlabel("x (mm)", fontsize=FONT, labelpad=1)
            if j == 0:
                ax.set_ylabel("y (mm)", fontsize=FONT, labelpad=1)
            ax.set_title(title, fontsize=FONT + 1, pad=3)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color(sd.INK)
        rect = [bar_x / W, (bottom + 0.06) / H, bar_w / W, (s - 0.12) / H]
        if r == 0:
            temperature_bar(fig, rect, filled_t)
        else:
            error_bar(fig, rect, filled_e, bounds, label="model − solver (K)")

    near = {k: frame[k]["near"] for k in ("control", "segnet")}
    reference = checks["overall"]["segnet"]["near"]["rmse"]
    lines = [(f"{bold(name)}", FONT + 0.5), (f"t = {t:g} s, {frame['state']}", FONT),
             (f"window: beam ± {ZOOM_HALF:g} mm, top face", FONT), ("error: red = model hotter", FONT),
             ("", FONT),
             (f"within {NEAR_MM:g} mm of the beam", FONT), ("(every depth), this frame", FONT)]
    y0 = (H - top_pad - 0.1) / H
    for k, (text, size) in enumerate(lines):
        fig.text(text_x / W, y0 - k * 0.15 / H, text, fontsize=size, va="top", ha="left", color="#222222")
    rows_y = y0 - (len(lines) + 0.4) * 0.15 / H
    for k, (label, rms, mx) in enumerate([("", "RMS", "max |e|")] +
                                         [(NAMES[m_], f"{near[m_]['rms_K']:.3f} K", f"{near[m_]['max_abs_K']:.2f} K")
                                          for m_ in ("control", "segnet")]):
        for dx, text in ((0.0, label), (0.62, rms), (1.2, mx)):
            fig.text((text_x + dx) / W, rows_y - k * 0.16 / H, text, fontsize=FONT, va="top", ha="left",
                     color="#222222", weight="bold" if k == 0 else "normal")
    fig.text(text_x / W, rows_y - 3.4 * 0.16 / H,
             f"SegNet over the 16 paths\n(every lit snapshot): {reference:.3f} K", fontsize=FONT - 0.5, va="top",
             ha="left", color=sd.INK, linespacing=1.35)
    fig.savefig(OUT / "beam_zoom.png", dpi=300, facecolor="white")
    plt.close(fig)

    html_zoom(tops, frame, path, xs, ys, bounds, lim(bx, x), lim(by, y), near, reference)
    write_json(OUT / "task_b.json", {
        "path": name, "t_s": t, "state": frame["state"], "beam_mm": frame["beam_mm"],
        "window_mm": ZOOM_HALF, "error_bounds_K": bounds, "error_max_abs_in_window_K": float(m),
        "truth_top_max_in_window_K": float(window(tops["truth"]).max()),
        "near_every_depth": near, "window_top_face": {k: frame[k]["zoom_top"] for k in ("control", "segnet")},
        "segnet_16_path_near_rmse_K": reference})
    print(f"[zoom] {name} t = {t:g} s, error colours ±{bounds[-1]:g} K; within {NEAR_MM:g} mm: "
          + ", ".join(f"{NAMES[k]} {v['rms_K']:.3f} K" for k, v in near.items()) + f" -> {OUT / 'beam_zoom.png'}")


def html_zoom(tops, frame, path, xs, ys, bounds, xr, yr, near, reference) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    titles = ["Solver", "Control", "SegNet", "", "Control − Solver", "SegNet − Solver"]
    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.03, vertical_spacing=0.08, subplot_titles=titles)
    cells = [("truth", 1, 1), ("control", 1, 2), ("segnet", 1, 3), ("control_err", 2, 2), ("segnet_err", 2, 3)]
    for key, r, c in cells:
        f = tops[key]
        for trace in html_panel(go, f, xs, ys, "T" if r == 1 else "E", bounds, titles[(r - 1) * 3 + c - 1]):
            fig.add_trace(trace, row=r, col=c)
        fig.add_trace(beam_trace(go, path, frame["t_s"]), row=r, col=c)
    for k in range(1, 7):
        fig.layout["xaxis" + ("" if k == 1 else str(k))].update(range=list(xr))
        fig.layout["yaxis" + ("" if k == 1 else str(k))].update(range=list(yr))
    fig.layout["xaxis4"].update(visible=False)
    fig.layout["yaxis4"].update(visible=False)
    truth_max = float(tops["truth"].max())
    rows = "<br>".join(f"{NAMES[k]}: RMS {v['rms_K']:.3f} K,<br>max |e| {v['max_abs_K']:.2f} K" for k, v in near.items())
    fig.add_annotation(text=(f"no melt pool:<br>solver top max {truth_max:.0f} K<br>&lt; solidus {sd.SOLIDUS:g} K<br><br>"
                             if truth_max < sd.SOLIDUS else "")
                       + f"within {NEAR_MM:g} mm of the beam,<br>every depth:<br>{rows}<br><br>"
                         f"SegNet, 16 paths: {reference:.3f} K",
                       xref="paper", yref="paper", x=float(np.mean(fig.layout["xaxis4"].domain)),
                       y=float(np.mean(fig.layout["yaxis4"].domain)), xanchor="center", yanchor="middle",
                       showarrow=False, font={"size": 11})
    html_layout(fig, 6, bounds, height=760, width=1080, left=60)
    fig.update_layout(title={"text": f"{ZOOM_PATH}, t = {frame['t_s']:g} s ({frame['state']}): top face, "
                                     f"beam ± {ZOOM_HALF:g} mm", "x": 0.5, "font": {"size": 13}})
    fig.write_html(OUT / "beam_zoom.html", include_plotlyjs="cdn", full_html=True)


# -- Task D: second_data.py's figures on two more paths ------------------------------------

# A lit time (Task A's frame) and an unlit one per path: spiral_out never switches the laser off
# while it scans, so its unlit time is the plate cooling 0.4 s after the scan (solved past the
# stored end); random_1's is in its longest unlit move (move 15, 7.533-7.925 s), the stored time
# nearest its middle that is at least 0.2 s into it.
PATH_TIMES = {"spiral_out": (4.5, 9.6), "random_1": (5.1, 7.8)}


def path_cases() -> dict:
    runs = eval_runs()
    return {f"path_{name}": {"run": runs[name], "times": times, "notes": {}} for name, times in PATH_TIMES.items()}


def paths(device: torch.device) -> None:
    frames = read_json(OUT / "frames.json")["paths"]
    for name, times in PATH_TIMES.items():
        if not np.isclose(times, frames[name]["t_s"], rtol=0, atol=1e-9).any():
            raise SystemExit(f"{name}: Task A's frame {frames[name]['t_s']} s is not among {times}")
    cases = path_cases()
    sd.compute(device, cases, OUT)
    sd.plot(cases, OUT)


# -- Task E: the raster_s7 video, contour bands (first version) ----------------------------


@torch.no_grad()
def contour(device: torch.device) -> None:
    import shutil
    import subprocess
    import tempfile

    import imageio_ffmpeg

    run = eval_runs()[VIDEO_PATH]
    path = Toolpath.load(run / "toolpath.json")
    agent = agent_for("segnet", run, device)
    nx, ny, nz = agent.grid_shape
    times, rows = stored_fields(run, nx * ny * nz)
    truth = np.asarray(rows[:, 5], dtype=np.float64).reshape(len(times), nx, ny, nz)[..., -1]
    model = agent.fields_at(times).double().cpu().numpy().reshape(len(times), nx, ny, nz)[..., -1]
    del agent
    torch.cuda.empty_cache()
    error = model - truth
    config = json.loads((run / "config.json").read_text())
    x, y, _ = (a.numpy() for a in sd.heat_torch.make_grid(config["domain_mm"], float(config["ele_size_mm"]),
                                                           "cpu", torch.float64))
    m = float(np.abs(error).max())
    bounds = error_bounds(m)
    (OUT / "contour").mkdir(exist_ok=True)

    # 1920 x 1080 px at 100 dpi: three square panels, a colour bar after the temperatures and the error
    W, H, s = 19.2, 10.8, 5.0
    left, gap, bar_gap, bar_w, bar_text_t, bar_text_e, group_gap, bottom = 0.85, 0.25, 0.15, 0.18, 1.05, 0.95, 0.35, 2.3
    lefts = [left, left + s + gap]
    t_bar = lefts[1] + s + bar_gap
    lefts.append(t_bar + bar_w + bar_text_t + group_gap)
    e_bar = lefts[2] + s + bar_gap
    if e_bar + bar_w + bar_text_e > W:
        raise SystemExit("video layout does not fit")
    size = 15
    per_frame = []
    with tempfile.TemporaryDirectory(dir=OUT / "contour") as tmp:
        for i, t in enumerate(times):
            fig = plt.figure(figsize=(W, H), facecolor="white")
            axes = [fig.add_axes([lx / W, bottom / H, s / W, s / H]) for lx in lefts]
            filled_t = draw_temperature(axes[0], x, y, truth[i], melt_lw=2.0, iso_lw=0.6)
            draw_temperature(axes[1], x, y, model[i], melt_lw=2.0, iso_lw=0.6)
            filled_e = draw_error(axes[2], x, y, error[i], bounds)
            rms, worst = float(np.sqrt(np.mean(error[i] ** 2))), float(np.abs(error[i]).max())
            per_frame.append({"t_s": float(t), "rms_top_K": rms, "max_abs_top_K": worst})
            for j, (ax, title) in enumerate(zip(axes, ("Solver", "SegNet", "SegNet − Solver"))):
                if j < 2:
                    path_so_far(ax, path, float(t), lw=1.0)
                beam_mark(ax, path, float(t), size=13)
                plain_axes(ax, x, y, left=True, bottom=True, ticks=(0, 5, 10, 15, 20), tucked=False, size=size - 2)
                ax.set_xlabel("x (mm)", fontsize=size - 1)
                ax.set_ylabel("y (mm)", fontsize=size - 1)
                ax.set_title(title, fontsize=size + 4, pad=10)
            axes[2].text(0.03, 0.97, f"RMS {rms:.2f} K\nmax {worst:.1f} K", transform=axes[2].transAxes, ha="left",
                         va="top", fontsize=size, color="#222222",
                         bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "none", "alpha": 0.8})
            bar_rect = lambda lx: [lx / W, (bottom + 0.3) / H, bar_w / W, (s - 0.6) / H]
            temperature_bar(fig, bar_rect(t_bar), filled_t, size=size)
            error_bar(fig, bar_rect(e_bar), filled_e, bounds, size=size, label="SegNet − solver (K), red = hotter")
            state = sd.frame_state(path, float(t), None)
            fig.text(left / W, (bottom + s + 1.75) / H, f"{VIDEO_PATH}, top face", fontsize=size + 9, weight="bold",
                     va="top", color="#222222")
            fig.text(left / W, (bottom + s + 1.05) / H, f"t = {t:4.1f} s   ·   {state}", fontsize=size + 5, va="top",
                     color="#222222")
            fig.text((W - 0.4) / W, 0.5 / H, "SegNet = SegNet (PINN) after its depth filter; solver = stored snapshot",
                     fontsize=size - 3, ha="right", va="bottom", color=sd.INK)
            fig.savefig(Path(tmp) / f"frame_{i:04d}.png", dpi=100, facecolor="white")
            plt.close(fig)
            if i % 20 == 0:
                print(f"[contour] frame {i + 1}/{len(times)}", flush=True)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        pattern = str(Path(tmp) / "frame_%04d.png")
        mp4, gif = OUT / "contour" / f"{VIDEO_PATH}_top.mp4", OUT / "contour" / f"{VIDEO_PATH}_top.gif"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "10", "-i", pattern, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart",
                        str(mp4)], check=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "10", "-i", pattern, "-filter_complex",
                        "[0:v]split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
                        "[b][p]paletteuse=dither=none", "-loop", "0", str(gif)], check=True)
        shutil.copyfile(Path(tmp) / f"frame_{len(times) // 2:04d}.png",
                        OUT / "contour" / f"{VIDEO_PATH}_top_middle_frame.png")
    write_json(OUT / "contour" / "video.json", {
        "path": VIDEO_PATH, "frames": len(times), "fps": 10, "size_px": [1920, 1080],
        "truth": "the stored snapshots (data_varP.npy) of the solver", "model": "SegNet (PINN) after its depth filter",
        "error_bounds_K": bounds, "error_max_abs_top_K": m, "per_frame": per_frame,
        "files": {"mp4_bytes": mp4.stat().st_size, "gif_bytes": gif.stat().st_size}})
    print(f"[contour] {len(times)} frames, error colours ±{bounds[-1]:g} K (largest {m:.2f} K) -> {mp4.name} "
          f"({mp4.stat().st_size / 1e6:.1f} MB), {gif.name} ({gif.stat().st_size / 1e6:.1f} MB)")


# -- Task E: the raster_s7 video with PI-DeepONet, in figures/eval's colours --------------


@torch.no_grad()
def pidon_fields(run: Path, times: np.ndarray, device: torch.device) -> np.ndarray:
    """PI-DeepONet's temperature ``[T, nodes]`` (K) at ``times``: the branch reads the whole path at the
    checkpoint's sensors exactly as training read a segment run (no filter)."""
    from models.pinn_don.model import PinnDoN

    payload = torch.load(PIDON, map_location=device, weights_only=False)
    model = PinnDoN(**payload["architecture"]).to(device).eval()
    model.load_state_dict(payload["model"])
    sensors = np.asarray(payload["sensors_s"])
    horizon, max_power = payload["horizon_s"], payload["max_power"]
    Lx, Ly, Lz = payload["domain_mm"]
    nx, ny, nz = payload["field_shape"]
    nodes = nx * ny * nz
    path = Toolpath.load(run / "toolpath.json")
    schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
    if times.max() > horizon or path.duration > horizon:
        raise SystemExit(f"{run.name} outlasts PI-DeepONet's horizon ({horizon} s)")
    rows = np.load(run / "data_varP.npy", mmap_mode="r")
    mm = np.asarray(rows[:nodes, :3], dtype=float)
    grid = torch.as_tensor(mm * np.array([2 / Lx, 2 / Ly, 2 / Lz]) - 1.0, device=device, dtype=torch.float32)
    x, y, firing = path.position(sensors)
    u = np.concatenate([np.asarray(x) * 2 / Lx - 1, np.asarray(y) * 2 / Ly - 1,
                        schedule(sensors) * np.asarray(firing, dtype=float) / max_power])
    b = model.branch(torch.as_tensor(u, device=device, dtype=torch.float32)[None])
    out = np.empty((len(times), nodes))
    chunk = 4  # snapshots a forward pass
    for start in range(0, len(times), chunk):
        t = torch.as_tensor(times[start:start + chunk], device=device, dtype=torch.float32)
        c = len(t)
        X = torch.cat([grid.repeat(c, 1), (t * 2 / horizon - 1).repeat_interleave(nodes)[:, None]], 1)
        owner = torch.zeros(c * nodes, dtype=torch.long, device=device)
        T = model.temperature_offset + model.temperature_scale * model.rise(b, X, owner)
        out[start:start + c] = T.view(c, nodes).double().cpu().numpy()
    del model, b
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def video(device: torch.device) -> None:
    """2 x 3 frames: Solver | SegNet | PI-DeepONet on top, their errors below (one shared error scale),
    coloured as figures/eval's videos (``segnet_video.py``): inferno over the solver's range, RdBu_r."""
    import shutil
    import subprocess
    import tempfile

    import imageio_ffmpeg

    run = eval_runs()[VIDEO_PATH]
    path = Toolpath.load(run / "toolpath.json")
    agent = agent_for("segnet", run, device)
    nx, ny, nz = agent.grid_shape
    nodes = nx * ny * nz
    times, rows = stored_fields(run, nodes)
    truth = np.asarray(rows[:, 5], dtype=np.float64).reshape(len(times), nodes)
    segnet = agent.fields_at(times).double().cpu().numpy().reshape(len(times), nodes)
    del agent
    torch.cuda.empty_cache()
    pidon = pidon_fields(run, times, device)
    full = {key: float(np.sqrt(np.mean((f - truth) ** 2))) for key, f in (("segnet", segnet), ("pidon", pidon))}
    if abs(full["pidon"] - PIDON_REFERENCE) > PIDON_TOLERANCE:
        raise SystemExit(f"PI-DeepONet full-path RMSE {full['pidon']:.4f} K, expected {PIDON_REFERENCE} K")
    top = lambda f: f.reshape(len(times), nx, ny, nz)[..., -1]
    fields = {"truth": top(truth), "segnet": top(segnet), "pidon": top(pidon)}
    del truth, segnet, pidon
    fields["segnet_err"] = fields["segnet"] - fields["truth"]
    fields["pidon_err"] = fields["pidon"] - fields["truth"]
    xs = np.asarray(rows[0:nodes:ny * nz, 0], dtype=float)
    ys = np.asarray(rows[0:ny * nz:nz, 1], dtype=float)
    m = float(max(np.abs(fields["segnet_err"]).max(), np.abs(fields["pidon_err"]).max()))
    bound = float(math.ceil(m / 100.0) * 100.0)  # shared by both error panels; nothing clips
    vmin, vmax = float(fields["truth"].min()), float(fields["truth"].max())
    beyond = [key for key in ("segnet", "pidon") if fields[key].min() < vmin or fields[key].max() > vmax]
    (OUT / "video").mkdir(exist_ok=True)

    h = xs[1] - xs[0]
    style = dict(origin="lower", extent=[xs[0] - h / 2, xs[-1] + h / 2, ys[0] - h / 2, ys[-1] + h / 2],
                 aspect="equal", interpolation="nearest")
    sample = np.linspace(0.0, path.duration, max(2, int(round(path.duration / 0.01)) + 1))
    tx, ty, lit = path.position(sample)
    tx, ty = np.where(lit, tx, np.nan), np.where(lit, ty, np.nan)

    # 1920 x 1080 px at 100 dpi: two rows of three square panels, a colour bar after each row
    W, H, s, gap, row_gap, bottom = 19.2, 10.8, 3.6, 0.55, 0.95, 0.95
    block = 3 * s + 2 * gap + 0.15 + 0.2 + 1.3
    left = (W - block) / 2
    lefts = [left + k * (s + gap) for k in range(3)]
    bottoms = [bottom + s + row_gap, bottom]
    bar_x = lefts[2] + s + 0.15
    size = 18
    cells = [[("truth", "Solver"), ("segnet", "SegNet"), ("pidon", "PI-DeepONet")],
             [(None, ""), ("segnet_err", "SegNet − Solver"), ("pidon_err", "PI-DeepONet − Solver")]]
    per_frame = []
    with tempfile.TemporaryDirectory(dir=OUT / "video") as tmp:
        for i, t in enumerate(times):
            t = float(t)
            fig = plt.figure(figsize=(W, H), facecolor="white")
            state, _ = beam_state(path, t)
            bx, by, _ = path.position(t)
            shown = sample <= min(t, path.duration)
            images = {}
            for r, row in enumerate(cells):
                for c, (key, title) in enumerate(row):
                    if key is None:
                        continue
                    ax = fig.add_axes([lefts[c] / W, bottoms[r] / H, s / W, s / H])
                    error = key.endswith("_err")
                    images[r] = ax.imshow(fields[key][i].T, **style, **(
                        dict(cmap="RdBu_r", vmin=-bound, vmax=bound) if error else
                        dict(cmap="inferno", vmin=vmin, vmax=vmax)))
                    ink = "#111111" if error else "white"
                    ax.plot(tx, ty, color=ink, alpha=0.18, linewidth=0.9)
                    ax.plot(tx[shown], ty[shown], color=ink, alpha=0.55, linewidth=1.2)
                    ax.plot([float(bx)], [float(by)], "o", mfc="none", ms=11, mew=1.6, mec=ink,
                            alpha=1.0 if state == "lit" else 0.5)
                    ax.set_xlim(xs[0] - h / 2, xs[-1] + h / 2)
                    ax.set_ylim(ys[0] - h / 2, ys[-1] + h / 2)
                    ax.set_xticks((0, 5, 10, 15, 20))
                    ax.set_yticks((0, 5, 10, 15, 20))
                    ax.tick_params(labelsize=size - 3, colors=sd.INK)
                    if r == 1 or c == 0:
                        ax.set_xlabel("x (mm)", fontsize=size - 2)
                    if c == 0 or (r == 1 and c == 1):
                        ax.set_ylabel("y (mm)", fontsize=size - 2)
                    ax.set_title(title, fontsize=size + 2, pad=6)
                    if error:
                        e = fields[key][i]
                        ax.text(0.03, 0.97, f"RMS {np.sqrt(np.mean(e ** 2)):.2f} K\nmax {np.abs(e).max():.1f} K",
                                transform=ax.transAxes, ha="left", va="top", fontsize=size - 2, color="#222222",
                                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "none", "alpha": 0.8})
            per_frame.append({"t_s": t, **{f"{key}_rms_top_K": float(np.sqrt(np.mean(fields[f"{key}_err"][i] ** 2)))
                                           for key in ("segnet", "pidon")},
                              **{f"{key}_max_abs_top_K": float(np.abs(fields[f"{key}_err"][i]).max())
                                 for key in ("segnet", "pidon")}})
            bar_rect = lambda r: [bar_x / W, (bottoms[r] + 0.2) / H, 0.2 / W, (s - 0.4) / H]
            t_bar = fig.colorbar(images[0], cax=fig.add_axes(bar_rect(0)), extend="neither")
            t_bar.set_label("T (K), top face", fontsize=size - 2)
            t_bar.ax.tick_params(labelsize=size - 3)
            e_bar = fig.colorbar(images[1], cax=fig.add_axes(bar_rect(1)))
            e_bar.set_label("model − solver (K), red = hotter", fontsize=size - 2)
            e_bar.ax.tick_params(labelsize=size - 3)
            fig.text(lefts[0] / W, (H - 0.3) / H, f"t = {t:4.1f} s   ·   {sd.frame_state(path, t, None)}",
                     fontsize=size + 5, va="top", color="#222222")
            fig.text((W - 0.4) / W, 0.15 / H,
                     "SegNet = SegNet (PINN) after its depth filter; PI-DeepONet = best checkpoint, no filter; "
                     f"solver = stored snapshot; both error panels share ±{bound:g} K",
                     fontsize=size - 4, ha="right", va="bottom", color=sd.INK)
            fig.savefig(Path(tmp) / f"frame_{i:04d}.png", dpi=100, facecolor="white")
            plt.close(fig)
            if i % 20 == 0:
                print(f"[video] frame {i + 1}/{len(times)}", flush=True)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        pattern = str(Path(tmp) / "frame_%04d.png")
        mp4, gif = OUT / "video" / f"{PIDON_STEM}.mp4", OUT / "video" / f"{PIDON_STEM}.gif"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "10", "-i", pattern, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart",
                        str(mp4)], check=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "10", "-i", pattern, "-filter_complex",
                        "[0:v]split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
                        "[b][p]paletteuse=dither=none", "-loop", "0", str(gif)], check=True)
        shutil.copyfile(Path(tmp) / f"frame_{len(times) // 2:04d}.png", OUT / "video" / f"{PIDON_STEM}_middle_frame.png")
    write_json(OUT / "video" / f"{PIDON_STEM}.json", {
        "path": VIDEO_PATH, "frames": len(times), "fps": 10, "size_px": [1920, 1080],
        "truth": "the stored snapshots (data_varP.npy) of the solver",
        "models": {"segnet": "SegNet (PINN) after its depth filter",
                   "pidon": f"PI-DeepONet {PIDON.name} (best checkpoint), no filter"},
        "colours": {"temperature": "inferno over the solver's top-face range on the whole path",
                    "error": "RdBu_r, symmetric, shared by both error panels"},
        "temperature_range_K": [vmin, vmax], "beyond_temperature_range": beyond,
        "error_range_K": bound, "error_max_abs_top_K": m,
        "full_path_rmse_K": full, "pidon_reference_rmse_K": PIDON_REFERENCE,
        "per_frame": per_frame,
        "files": {"mp4_bytes": mp4.stat().st_size, "gif_bytes": gif.stat().st_size}})
    print(f"[video] {len(times)} frames, full-path RMSE SegNet {full['segnet']:.3f} K, PI-DeepONet {full['pidon']:.3f} K; "
          f"error colours ±{bound:g} K (largest {m:.1f} K) -> {mp4.name} ({mp4.stat().st_size / 1e6:.1f} MB), "
          f"{gif.name} ({gif.stat().st_size / 1e6:.1f} MB)")


# -- Task A's grid and Task B's zoom with PI-DeepONet in the Control's place ---------------

PIDON_TITLE = 9.8  # pt: the model names over the top row, 1.3 x the panel titles (FONT + 1)
PIDON_LABEL = "SegNet (Ours)"


@torch.no_grad()
def pidon_tops(data: dict, frames: dict, device: torch.device) -> dict:
    """PI-DeepONet's top face ``[nx, ny]`` (K) at each Task A frame (no filter)."""
    runs = eval_runs()
    x, y, z = data["x"], data["y"], data["z"]
    nx, ny, nz = len(x), len(y), len(z)
    tops = {}
    for name in GRID_PATHS:
        run = runs[name]
        mm = np.asarray(np.load(run / "data_varP.npy", mmap_mode="r")[:nx * ny * nz, :3], dtype=float)
        mm = mm.reshape(nx, ny, nz, 3)
        if not (np.allclose(mm[:, 0, 0, 0], x) and np.allclose(mm[0, :, 0, 1], y) and np.allclose(mm[0, 0, :, 2], z)):
            raise SystemExit(f"[pidon_figs] {name}: the stored nodes are not in frames.npz's x, y, z order")
        t = frames[name]["t_s"]
        f = pidon_fields(run, np.array([t]), device)[0].reshape(nx, ny, nz)
        tops[name] = f[..., -1]
        e = tops[name] - data[f"{name}__truth"][..., -1].astype(np.float64)
        print(f"[pidon_figs] {name}: t = {t:g} s, PI-DeepONet top RMS {np.sqrt(np.mean(e ** 2)):.2f} K, "
              f"max {np.abs(e).max():.1f} K", flush=True)
    return tops


def draw_error_clipped(ax, x, y, e, bounds):
    """``draw_error`` with the values beyond the outer bands in the end colours."""
    cmap, norm = error_style(bounds)
    return ax.contourf(x, y, e.T, levels=bounds, cmap=cmap, norm=norm, extend="both")


def pidon_fields_top(data: dict, name: str, pidon: np.ndarray) -> dict:
    top = grid_fields(data, name)
    top["pidon"] = pidon
    top["pidon_err"] = pidon - top["truth"]
    return top


def pidon_grid(data: dict, frames: dict, pidon: dict) -> None:
    """temperature_grid.png with PI-DeepONet for the Control, SegNet before it, no path notes on the
    left, and the error bands of temperature_grid.png (PI-DeepONet clips into the end colours)."""
    x, y = data["x"], data["y"]
    runs = eval_runs()
    tops = {name: pidon_fields_top(data, name, pidon[name]) for name in GRID_PATHS}
    m = max(np.abs(tops[n][k]).max() for n in GRID_PATHS for k in ("control_err", "segnet_err"))
    bounds = error_bounds(m)
    columns = (("truth", "Solver"), ("segnet", PIDON_LABEL), ("pidon", "PI-DeepONet"),
               ("segnet_err", f"{PIDON_LABEL} − Solver"), ("pidon_err", "PI-DeepONet − Solver"))

    s, gap, top_pad, bottom_pad = 1.0, 0.05, 0.26, 0.30
    label_w, bar_gap, bar_w, bar_text_t, bar_text_e, group_gap = 0.42, 0.07, 0.08, 0.52, 0.42, 0.22
    H = top_pad + 3 * s + 2 * gap + bottom_pad
    lefts = [label_w + j * (s + gap) for j in range(3)]
    t_bar = lefts[-1] + s + bar_gap
    e0 = t_bar + bar_w + bar_text_t + group_gap
    lefts += [e0, e0 + s + 0.3]  # room between the two long error titles
    e_bar = lefts[-1] + s + bar_gap
    W = e_bar + bar_w + bar_text_e + 0.15
    fig = plt.figure(figsize=(W, H), facecolor="white")
    filled_t = filled_e = None
    for r, name in enumerate(GRID_PATHS):
        path = Toolpath.load(runs[name] / "toolpath.json")
        t = frames[name]["t_s"]
        bottom = bottom_pad + (2 - r) * (s + gap)
        for j, (key, title) in enumerate(columns):
            ax = fig.add_axes([lefts[j] / W, bottom / H, s / W, s / H])
            f = tops[name][key]
            if j < 3:
                filled_t = draw_temperature(ax, x, y, f, melt_lw=0.8)
                path_so_far(ax, path, t)
            else:
                filled_e = draw_error_clipped(ax, x, y, f, bounds)
                stat_note(ax, f)
            beam_mark(ax, path, t, size=3.5)
            plain_axes(ax, x, y, left=j == 0, bottom=r == 2)
            if r == 0:
                ax.set_title(title, fontsize=PIDON_TITLE if j < 3 else FONT + 1, pad=3)
            if r == 2 and j == 0:
                ax.set_xlabel("x (mm)", fontsize=FONT, labelpad=1)
            if j == 0 and r == 1:
                ax.set_ylabel("y (mm)", fontsize=FONT, labelpad=1)
    bar_bottom, bar_h = bottom_pad + 0.1, 3 * s + 2 * gap - 0.2
    temperature_bar(fig, [t_bar / W, bar_bottom / H, bar_w / W, bar_h / H], filled_t)
    error_bar(fig, [e_bar / W, bar_bottom / H, bar_w / W, bar_h / H], filled_e, bounds)
    fig.savefig(OUT / "temperature_grid_pidon.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[pidon_figs] grid: error colours ±{bounds[-1]:g} K -> {OUT / 'temperature_grid_pidon.png'}")


def pidon_zoom(data: dict, frames: dict, pidon: dict) -> None:
    """beam_zoom.png with PI-DeepONet for the Control, SegNet before it, without the notes on the
    right and the no-melt-pool note, and the error bands of beam_zoom.png."""
    name, frame = ZOOM_PATH, frames[ZOOM_PATH]
    path = Toolpath.load(eval_runs()[name] / "toolpath.json")
    x, y = data["x"], data["y"]
    bx, by = frame["beam_mm"]
    t = frame["t_s"]
    inside = lambda a, c: np.flatnonzero(np.abs(a - c) <= ZOOM_HALF + 1e-9)
    ix, iy = inside(x, bx), inside(y, by)
    sx = slice(max(ix[0] - 1, 0), min(ix[-1] + 2, len(x)))
    sy = slice(max(iy[0] - 1, 0), min(iy[-1] + 2, len(y)))
    tops = {k: v[sx, sy] for k, v in pidon_fields_top(data, name, pidon[name]).items()}
    xs, ys = x[sx], y[sy]
    window = lambda f: f[ix[0] - sx.start: ix[-1] - sx.start + 1, iy[0] - sy.start: iy[-1] - sy.start + 1]
    m = max(np.abs(window(tops[k])).max() for k in ("control_err", "segnet_err"))
    bounds = error_bounds(m)
    lim = lambda c, a: (max(c - ZOOM_HALF, a[0]), min(c + ZOOM_HALF, a[-1]))
    ticks = [round(bx + d, 2) for d in (-2, 0, 2)], [round(by + d, 2) for d in (-2, 0, 2)]

    s, gap, row_gap, top_pad, bottom_pad = 1.3, 0.07, 0.25, 0.28, 0.32
    left, bar_gap, bar_w, bar_text = 0.45, 0.07, 0.08, 0.55
    H = top_pad + 2 * s + row_gap + bottom_pad
    lefts = [left + j * (s + gap) for j in range(3)]
    bar_x = lefts[-1] + s + bar_gap
    W = bar_x + bar_w + bar_text + 0.15
    fig = plt.figure(figsize=(W, H), facecolor="white")
    layout = [[("truth", "Solver"), ("segnet", PIDON_LABEL), ("pidon", "PI-DeepONet")],
              [(None, ""), ("segnet_err", f"{PIDON_LABEL} − Solver"), ("pidon_err", "PI-DeepONet − Solver")]]
    for r, row in enumerate(layout):
        bottom = bottom_pad + (1 - r) * (s + row_gap)
        for j, (key, title) in enumerate(row):
            if key is None:
                truth = window(tops["truth"])
                if truth.max() >= sd.SOLIDUS:
                    ax = fig.add_axes([lefts[j] / W, bottom / H, s / W, s / H])
                    ax.contour(xs, ys, tops["truth"].T, levels=[sd.SOLIDUS], colors=sd.MELT, linewidths=1.2)
                    if truth.max() > sd.LIQUIDUS:
                        ax.contour(xs, ys, tops["truth"].T, levels=[sd.LIQUIDUS], colors=sd.MELT, linewidths=0.9,
                                   linestyles="--")
                    beam_mark(ax, path, t, size=5)
                    ax.set_title("Solver melt pool", fontsize=FONT + 1, pad=3)
                continue
            ax = fig.add_axes([lefts[j] / W, bottom / H, s / W, s / H])
            f = tops[key]
            if r == 0:
                filled_t = draw_temperature(ax, xs, ys, f, melt_lw=1.2, iso_lw=0.4)
            else:
                filled_e = draw_error_clipped(ax, xs, ys, f, bounds)
                stat_note(ax, window(f))
            beam_mark(ax, path, t, size=5)
            ax.set_xlim(*lim(bx, x))
            ax.set_ylim(*lim(by, y))
            ax.set_aspect("equal")
            ax.set_xticks(ticks[0])
            ax.set_yticks(ticks[1])
            ax.tick_params(labelsize=FONT - 0.5, length=2, width=0.5, pad=1.5)
            if not (r == 1 or j == 0):
                ax.set_xticklabels([])
            if r == 0 and j > 0:
                ax.set_xticklabels([])
            if j > 0 and not (r == 1 and j == 1):
                ax.set_yticklabels([])
            if r == 0 and j == 0:
                ax.set_xticklabels([])
            if r == 1 and j == 1:
                ax.set_xlabel("x (mm)", fontsize=FONT, labelpad=1)
            if j == 0:
                ax.set_ylabel("y (mm)", fontsize=FONT, labelpad=1)
            ax.set_title(title, fontsize=PIDON_TITLE if r == 0 else FONT + 1, pad=3)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color(sd.INK)
        rect = [bar_x / W, (bottom + 0.06) / H, bar_w / W, (s - 0.12) / H]
        if r == 0:
            temperature_bar(fig, rect, filled_t)
        else:
            error_bar(fig, rect, filled_e, bounds, label="model − solver (K)")
    fig.savefig(OUT / "beam_zoom_pidon.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[pidon_figs] zoom: {name} t = {t:g} s, error colours ±{bounds[-1]:g} K -> {OUT / 'beam_zoom_pidon.png'}")


@torch.no_grad()
def pidon_figs(device: torch.device) -> None:
    data, frames, _ = frames_data()
    pidon = pidon_tops(data, frames, device)
    pidon_grid(data, frames, pidon)
    pidon_zoom(data, frames, pidon)


# -- the report and the archive -----------------------------------------------------------


def files_of(pattern: str) -> list[str]:
    return sorted(p.relative_to(OUT).as_posix() for p in OUT.glob(pattern) if p.is_file())


def report(device: torch.device | None = None) -> None:
    import zipfile

    v = read_json(OUT / "verify.json")
    frames = read_json(OUT / "frames.json")
    a, b = read_json(OUT / "task_a.json"), read_json(OUT / "task_b.json")
    inv_path, d_path, e_path = OUT / "inverse" / "inverse.json", OUT / "summary.json", OUT / "contour" / "video.json"
    p_path = OUT / "video" / f"{PIDON_STEM}.json"
    inv = read_json(inv_path) if inv_path.exists() else None
    d = read_json(d_path) if d_path.exists() else None
    e = read_json(e_path) if e_path.exists() else None
    p = read_json(p_path) if p_path.exists() else None
    L = []
    w = L.append

    w("# SegNet 최종 발표: 남은 그림 (figures/presentation)\n")
    w("`scripts/presentation_figures.py`(작업 A·B·D·E, 이 보고서, zip)와 `scripts/inverse_power.py`(작업 C)로 만들었습니다. "
      "요청서의 `3rd_data/` 자리가 이 폴더입니다. 모든 모델 출력은 각자의 depth 필터를 거친 값입니다.\n")

    w("## 1. 모델과 정답\n")
    w("| 이름 | 체크포인트 태그 | 필터 |\n|---|---|---|")
    for key, label in (("segnet", "SegNet = SegNet (PINN)"), ("lambda0", "SegNet (λ=0)"),
                       ("control", "Control (DeepONet 내적 SegCell, joint, λ=0, truth-fix 재학습)")):
        tag, filt = MODELS[key]
        w(f"| {label} | `{tag}` | `{filt.removesuffix('.pt')}` |")
    w(f"| PI-DeepONet (작업 E 영상만) | `{PIDON.stem}` | 없음 |")
    w("")
    w("- Control 태그는 16경로 RMSE로 확인했습니다(필터 후 "
      f"{v['overall']['control']['all']['rmse']:.4f} K, 필터 전 {v['overall']['control_unfiltered']['all']['rmse']:.4f} K; "
      "요청서 기준 1.561 / 2.097 K).")
    w("- Solver(정답): `scripts/make_varP_dataset.solve_varP`(float64, dt 2.5 ms, 81×81×25 격자). 경로 자료는 "
      "`data/train_varP_snap0.1/raster_s6`, `raster_s7`(학습 경로 모양, 학습에서 뺀 출력 곡선)과 "
      "`data/test_unseen_varP_snap0.1/spiral_out`, `random_1`입니다. 작업 A·B·D의 정답은 해석기로 다시 푼 장이고(저장 스냅숏과 비교함), "
      "작업 E는 저장 스냅숏(`data_varP.npy`) 그대로입니다.\n")

    w("## 2. 작업별 파일\n")
    groups = [("A. 온도 격자", ["temperature_grid.*", "panels/*"]), ("B. 빔 확대", ["beam_zoom.*"]),
              ("C. 역문제", ["inverse/*"]), ("D. 2nd_data 그림, 두 경로", ["path_*/t*/*"]),
              ("E. 영상 (SegNet + PI-DeepONet, figures/eval 색)", ["video/*"]),
              ("E. 영상, 첫 판 (SegNet, 등고선 색)", ["contour/*"]),
              ("공통 자료", ["verify.json", "frames.json", "frames.npz", "task_a.json", "task_b.json", "summary.json",
                         "path_*/fields.npz"])]
    for title, patterns in groups:
        names = [n for p in patterns for n in files_of(p)]
        if not names:
            w(f"- **{title}**: 없음")
            continue
        if len(names) > 8:
            shown = ", ".join(f"`{n}`" for n in names[:4])
            w(f"- **{title}** ({len(names)}개): {shown}, …")
        else:
            w(f"- **{title}**: " + ", ".join(f"`{n}`" for n in names))
    w("- `panels/colorbar_temperature.png`, `panels/colorbar_error.png`는 15개 패널용 색막대(요청 외 추가)입니다. "
      "작업 D는 second_data.py가 프레임마다 그리는 5개 PNG(요청한 3종 + `contour_top.png`, `laplacian_top.png`)와 3개 HTML을 모두 남겼습니다. "
      f"`video/{PIDON_STEM}_middle_frame.png`와 `contour/raster_s7_top_middle_frame.png`는 영상 가운데 프레임의 정지 그림입니다.")
    w("- HTML은 plotly.js를 CDN(`https://cdn.plot.ly/plotly-3.0.1.min.js`)에서 불러오므로 인터넷에 연결된 브라우저에서 파일 하나만으로 열립니다.\n")

    w("## 3. 시각 선택과 stored_check\n")
    w(f"규칙: {frames['rule']}.\n")
    w("| 경로 | 시각 | 상태 | 이동 시작 후 | 빔 (mm) | 정답 윗면 최고 | stored_check (최대 차이) |\n|---|---|---|---|---|---|---|")
    for name, f in frames["paths"].items():
        chk = ", ".join(f"{c['max_abs_K']:.1e} K ({c['file']})" for c in f["stored_check"].values())
        w(f"| {name} | {f['t_s']:g} s | {f['state']} | {f['since_move_start_s']:.3f} s | "
          f"({f['beam_mm'][0]:.2f}, {f['beam_mm'][1]:.2f}) | {f['truth_top_max_K']:.0f} K | {chk} |")
    w("")
    w("raster_s6는 경로 중앙(5.39 s)에서 이동 5와 이동 7의 중앙이 정확히 같은 거리라서 규칙(동률이면 뒤쪽)에 따라 이동 7을 골랐습니다.")
    unmelted = [n for n, f in frames["paths"].items() if f["truth_top_max_K"] < sd.SOLIDUS]
    if unmelted:
        w(f"{', '.join(unmelted)}의 시각에는 정답 윗면 최고온도가 solidus({sd.SOLIDUS:g} K)보다 낮아 **용융풀이 없습니다**.")
    if b["truth_top_max_in_window_K"] < sd.SOLIDUS:
        w("그래서 작업 B 왼쪽 아래 칸은 요청서의 '빈칸' 선택지로 두고 그 사실을 적었습니다.")
    if d is not None:
        w("\n작업 D 시각:\n")
        w("| 사례 | 시각 | 상태 | stored_check |\n|---|---|---|---|")
        for case, c in d["cases"].items():
            for t, row in c["frames"].items():
                chk = c["stored_check"].get(t)
                w(f"| {case} | {t} s | {row['state']} | "
                  + (f"{chk['max_abs_K']:.1e} K ({chk['file']})" if chk else "저장 스냅숏 없음(저장 끝 이후)") + " |")
    w("")

    w("## 4. RMSE 재계산 vs 기준\n")
    w("전 경로 RMSE = 저장된 모든 스냅숏(`data_varP.npy`, 0.1 s 간격)과 모든 격자점의 제곱오차 평균의 제곱근, 필터 후. "
      f"16경로 값은 경로들의 제곱오차를 모두 합쳐 계산한 값입니다. 허용 차이 ±{TOLERANCE} K.\n")
    w("| 항목 | 재계산 (K) | 기준 (K) | 일치 |\n|---|---|---|---|")
    for c in v["checks"]:
        w(f"| {c['what']} | {c['value']:.4f} | {c['reference']:.3f} | {'예' if c['ok'] else '**아니오**'} |")
    w("")
    w("경로별(필터 후, K): \n")
    w("| 경로 | SegNet | SegNet (λ=0) | Control | Control 필터 전 |\n|---|---|---|---|---|")
    for name, row in v["runs"].items():
        w(f"| {name} | {row['segnet']['all']['rmse']:.3f} | {row['lambda0']['all']['rmse']:.3f} | "
          f"{row['control']['all']['rmse']:.3f} | {row['control_unfiltered']['all']['rmse']:.3f} |")
    o = v["overall"]
    w(f"| **16경로** | **{o['segnet']['all']['rmse']:.3f}** | **{o['lambda0']['all']['rmse']:.3f}** | "
      f"**{o['control']['all']['rmse']:.3f}** | **{o['control_unfiltered']['all']['rmse']:.3f}** |\n")

    w("## 5. 작업 A·B 패널 수치\n")
    w(f"작업 A 오차 색 범위: ±{a['error_bounds_K'][-1]:g} K(1-2-5 단계, 가장 큰 |오차| {a['error_max_abs_K']:.2f} K = Control이라 잘리지 않음). "
      "패널 수치는 그림에 보이는 윗면 전체의 값입니다.\n")
    w("| 경로 | 모델 | 윗면 RMS | 윗면 max |e| | 부피 RMS | 빔 3.25 mm 이내 RMS (모든 깊이) | 전 경로 RMSE |\n|---|---|---|---|---|---|---|")
    for name, f in frames["paths"].items():
        for key in ("control", "segnet"):
            w(f"| {name} | {NAMES[key]} | {f[key]['top']['rms_K']:.3f} | {f[key]['top']['max_abs_K']:.2f} | "
              f"{f[key]['volume']['rms_K']:.3f} | {f[key]['near']['rms_K']:.3f} | {v['runs'][name][key]['all']['rmse']:.3f} |")
    w("")
    w(f"작업 B({b['path']}, {b['t_s']:g} s, 빔 ±{b['window_mm']:g} mm 창): 오차 색 범위 ±{b['error_bounds_K'][-1]:g} K "
      f"(창 안 가장 큰 |오차| {b['error_max_abs_in_window_K']:.2f} K).\n")
    w("| 모델 | 빔 3.25 mm 이내 RMS (모든 깊이) | 그 영역 max |e| | 창 안 윗면 RMS | 창 안 윗면 max |e| |\n|---|---|---|---|---|")
    for key in ("control", "segnet"):
        n, z = b["near_every_depth"][key], b["window_top_face"][key]
        w(f"| {NAMES[key]} | {n['rms_K']:.3f} | {n['max_abs_K']:.2f} | {z['rms_K']:.3f} | {z['max_abs_K']:.2f} |")
    w(f"\n참고: SegNet 16경로, 레이저가 켜진 모든 스냅숏의 빔 3.25 mm 이내 RMS = {b['segnet_16_path_near_rmse_K']:.3f} K(기준 0.556 K).\n")

    w("## 6. 작업 C: 역문제\n")
    if inv is None:
        w("실행 결과가 없습니다.\n")
    else:
        order = inv["order"]
        sol = {k: inv["solver"]["runs"][order.index(k)] for k in order}
        seg = inv["segnet"]
        mx, sm = inv["optimise"]["max"], inv["optimise"]["sum"]
        w(f"- 경로 raster_s6 고정. {inv['parameterisation']}. 에너지는 {inv['energy']}로 계산해 E₀ = {inv['E0_J']:.2f} J로 고정"
          "(레이저가 꺼진 구간의 P는 판에 닿지 않으므로 '∫P dt'를 실제로 전달된 에너지로 해석했습니다).")
        w(f"- 목적함수는 저장 스냅숏 시각 {len(inv['times'])}개(0.1 s 간격)의 모든 격자점 위에서 정의했습니다. "
          f"J_max = τ log Σ exp(T/τ), τ = {inv['soft_max_tau_K']:g} K; J_sum = 평균 온도 상승(ΣT와 상수 차이). "
          f"Adam(lr {inv['lr']:g}) {inv['iterations']}회, 기울기는 SegNet(PINN)+필터를 그대로 미분해서 얻었습니다.")
        w(f"- 최적화 시간: J_max {mx['seconds']:.0f} s({mx['seconds_per_iteration']:.2f} s/회), "
          f"J_sum {sm['seconds']:.0f} s({sm['seconds_per_iteration']:.2f} s/회). "
          f"SegNet 순전파만(전 경로 {len(inv['times'])}개 스냅숏): {inv['segnet_forward_s']:.2f} s. "
          f"해석기 한 번 풀기(같은 GPU, float64, 0.1 s 스냅숏): CUDA graph {inv['solver_timing_s'].get('cuda_graph', float('nan')):.1f} s, "
          f"일반 {inv['solver_timing_s'].get('plain', float('nan')):.1f} s.")
        w(f"- 최적 P 범위: J_max {mx['P_range_W'][0]:.1f}–{mx['P_range_W'][1]:.1f} W, 에너지 {mx['energy_J']:.3f} J; "
          f"J_sum {sm['P_range_W'][0]:.1f}–{sm['P_range_W'][1]:.1f} W, 에너지 {sm['energy_J']:.3f} J.\n")
        w("| P(t) | SegNet J_max (soft) | Solver J_max (soft) | 차이 SegNet−Solver | Solver 최고온도 (스냅숏) | Solver 최고온도 (모든 스텝) | SegNet 평균 상승 | Solver 평균 상승 |\n|---|---|---|---|---|---|---|---|")
        for key, label in (("base", "기준 곡선"), ("max", "J_max 최적"), ("sum", "J_sum 최적")):
            w(f"| {label} | {seg[key]['J_max_soft_K']:.2f} | {sol[key]['J_max_soft_K']:.2f} | "
              f"{seg[key]['J_max_soft_K'] - sol[key]['J_max_soft_K']:+.2f} | {sol[key]['max_at_times_K']:.2f} | "
              f"{sol[key]['max_every_step_K']:.2f} | {seg[key]['mean_rise_K']:.4f} | {sol[key]['mean_rise_K']:.4f} |")
        dj_seg = seg["max"]["J_max_soft_K"] - seg["base"]["J_max_soft_K"]
        dj_sol = sol["max"]["J_max_soft_K"] - sol["base"]["J_max_soft_K"]
        dstep = sol["max"]["max_every_step_K"] - sol["base"]["max_every_step_K"]
        ds_seg = seg["sum"]["mean_rise_K"] - seg["base"]["mean_rise_K"]
        ds_sol = sol["sum"]["mean_rise_K"] - sol["base"]["mean_rise_K"]
        w("")
        w(f"- **J_max 감소(해석기 확인)**: {dj_sol:+.2f} K(SegNet 예측 {dj_seg:+.2f} K). 모든 해석기 스텝의 최고온도로 보면 {dstep:+.2f} K. "
          + ("해석기에서도 감소가 그대로 나타나므로 SegNet 안에서만 생긴 개선이 아닙니다." if dj_sol < -1.0
             else "**해석기에서는 감소가 나타나지 않아 실패로 판정합니다.**"))
        w(f"- **J_sum**: 평균 온도 상승 {ds_sol:+.4f} K(해석기, 기준 {sol['base']['mean_rise_K']:.4f} K 대비 "
          f"{100 * ds_sol / sol['base']['mean_rise_K']:+.2f} %), SegNet 예측 {ds_seg:+.4f} K. "
          f"J_sum 최적에서 해석기 J_max는 {sol['sum']['J_max_soft_K'] - sol['base']['J_max_soft_K']:+.2f} K, "
          f"J_max 최적에서 해석기 평균 상승은 {sol['max']['mean_rise_K'] - sol['base']['mean_rise_K']:+.4f} K입니다.")
        w("- 그림: `inverse/power.png`(기준 vs J_max 최적 P, 회색 = 레이저 꺼짐), `inverse/tmax.png`(판 최고온도의 시간 변화, 실선 해석기 매 스텝, 점선 SegNet 0.1 s). 각각 HTML 있음. 모든 수치는 `inverse/inverse.json`.\n")

    w("## 7. 하지 않은 것 / 바꾼 것\n")
    notes = []
    if d is None:
        notes.append("작업 D: 실행하지 않음.")
    if e is None:
        notes.append("작업 E: 실행하지 않음.")
    if e is not None:
        worst = max(e["per_frame"], key=lambda r: r["max_abs_top_K"])
        vpath = Toolpath.load(eval_runs()[e["path"]] / "toolpath.json")
        state, move = beam_state(vpath, worst["t_s"])
        since = f", 이동 {move + 1} 시작 {worst['t_s'] - vpath.t_nodes[move]:.2f} s 뒤" if move is not None else ""
        notes.append(f"작업 E의 오차 최대 프레임은 t = {worst['t_s']:g} s({sd.frame_state(vpath, worst['t_s'], None)}{since}): "
                     f"윗면 max |오차| {worst['max_abs_top_K']:.1f} K, RMS {worst['rms_top_K']:.2f} K. "
                     "이동이 시작된 직후(0.08 s 미만)를 물을 때 생기는 알려진 오차 급증과 같은 경우입니다.")
        notes.append(f"작업 E 첫 판(`contour/`): MP4는 H.264 1920×1080, 10 fps, {e['frames']}프레임"
                     f"({e['files']['mp4_bytes'] / 1e6:.1f} MB). GIF도 1920×1080 그대로({e['files']['gif_bytes'] / 1e6:.1f} MB). "
                     f"오차 색 범위 ±{e['error_bounds_K'][-1]:g} K(전 프레임 윗면 최대 |오차| {e['error_max_abs_top_K']:.2f} K, 잘림 없음).")
    if p is None:
        notes.append("작업 E 영상(`video/`, PI-DeepONet 포함): 실행하지 않음.")
    else:
        f = p["full_path_rmse_K"]
        notes.append(f"작업 E 영상(`video/`): 2×3 배치(위 Solver | SegNet | PI-DeepONet 온도, 아래 빈칸 | 두 오차), "
                     "색은 figures/eval 영상과 같게(온도 inferno, 범위 = 이 경로 정답 윗면의 최저–최고 "
                     f"{p['temperature_range_K'][0]:.0f}–{p['temperature_range_K'][1]:.0f} K; 오차 RdBu_r). "
                     f"두 오차 칸은 같은 범위 ±{p['error_range_K']:g} K(윗면 최대 |오차| {p['error_max_abs_top_K']:.1f} K, 잘림 없음)라서 "
                     "SegNet 오차 칸은 거의 흰색입니다. "
                     f"전 경로 RMSE(모든 격자점): SegNet {f['segnet']:.3f} K, PI-DeepONet {f['pidon']:.3f} K"
                     f"(16경로 평가의 raster_s7 값 {p['pidon_reference_rmse_K']:g} K와 일치). "
                     + ("정답 범위를 벗어난 모델 온도("
                        + ", ".join({"segnet": "SegNet", "pidon": "PI-DeepONet"}[k] for k in p["beyond_temperature_range"])
                        + ")는 색막대 끝 색으로 칠했습니다. "
                        if p["beyond_temperature_range"] else "")
                     + f"MP4 {p['files']['mp4_bytes'] / 1e6:.1f} MB, GIF {p['files']['gif_bytes'] / 1e6:.1f} MB, "
                     f"{p['frames']}프레임 10 fps.")
    if b["truth_top_max_in_window_K"] < sd.SOLIDUS:
        notes.append("작업 B의 '정답 solidus 외곽선' 칸: 그 시각에 용융이 없어 빈칸 + 메모로 대신했습니다.")
    notes.append("작업 C의 '∫P dt = E₀'는 레이저가 켜진 동안 판에 전달된 에너지로 해석했습니다(꺼진 구간의 P는 효과가 없어서, 문자 그대로면 꺼진 구간에 에너지를 버리는 해가 생김).")
    notes.append("작업 A의 지나온 경로(회색 선, 점선 = 레이저 꺼짐)는 온도 패널에만 그렸고 오차 패널에는 빔 삼각형만 그렸습니다.")
    notes.append("압축 파일 `figures/presentation.zip`은 만들었지만 전달(백재원)은 직접 해 주셔야 합니다.")
    for n in notes:
        w(f"- {n}")
    w("")
    w("## 다시 만들기\n")
    w("```\npython scripts/presentation_figures.py verify compute grid zoom\npython scripts/inverse_power.py\n"
      "python scripts/presentation_figures.py paths contour video report\n```")
    text = "\n".join(L) + "\n"
    (OUT / "REPORT.md").write_text(text, encoding="utf-8")
    archive = OUT.parent / "presentation.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, Path("presentation") / p.relative_to(OUT))
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print(f"[report] -> {OUT / 'REPORT.md'}; {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    steps = {"verify": verify, "compute": compute, "grid": grid, "zoom": zoom, "paths": paths, "contour": contour,
             "video": video, "pidon_figs": pidon_figs, "report": report}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", default=["all"], choices=["all", *steps])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    for step in (list(steps) if "all" in args.steps else args.steps):
        started = time.perf_counter()
        steps[step](device)
        print(f"[{step}] {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
