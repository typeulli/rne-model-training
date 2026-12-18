"""Second data of the final pair: isotherms and the heat-flow Laplacian, truth against both models.

Two cases, each a few frames:

  path_raster_s7    the raster path of the held power curves: lit tracks, an unlit return
                    and the plate cooling after the scan (the solve runs past the stored end)
  segment_seg_033   one held lit segment of the segment corpus: at 2.5 ms and 15 ms (solver
                    steps no training run stores) and at 0.2 s

The truth is the corpus's own solve (``make_varP_dataset.solve_varP``), checked against every
stored snapshot it meets. The models are the final pair, each through its own depth filter:

  pinn      SegNet (PINN), joint pinn1e-5 weier32-free, filter ...-20261030-032957
  lambda0   SegNet (lambda = 0), joint weier32-free, filter ...-20261030-032752

The Laplacian is the solver's 7-point operator, ``rhs_temperature / alpha``: the side and top
faces carry their ghost nodes (laser, convection, radiation), so the value is the net heat
flowing into each node over k, ``(dT/dt) / alpha`` in K/mm^2 (positive = inflow). The bottom face
is held at ambient and has none (NaN). A model's Physics Error is the RMS of its Laplacian less
the truth's (K/mm^2), over every node above the bottom, the interior nodes or the top face.

Per frame, in ``figures/2nd_data/<case>/t<time>s/``:

  contour_top.png                  top face, filled isotherms
  contour_surface3d.png / .html    top face as a surface, isotherms projected on the floor
  contour_iso3d.png / .html        isothermal surfaces inside the plate
  laplacian_top.png                top face Laplacian (symlog)
  laplacian_3d.png / .html         the plate's Laplacian, semi-transparent

Each figure: truth | SegNet (PINN) | SegNet (lambda=0) | PINN - truth | lambda=0 - truth (the HTML
files switch between them with buttons; they load plotly.js from its CDN, so they open anywhere with
a network connection). ``summary.json`` holds the errors.

    python scripts/second_data.py            compute, then plot
    python scripts/second_data.py compute    fields and Laplacians -> <case>/fields.npz, summary.json
    python scripts/second_data.py plot       the figures, from the npz files
"""

from __future__ import annotations

import argparse
import json
import math
import sys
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
from matplotlib.colors import BoundaryNorm, ListedColormap, SymLogNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from filters import FilteredAgent, load_filter
from make_varP_dataset import heat_torch, solve_varP  # this script's neighbour
from models._pathdon import Toolpath
from models._varpower import PowerSchedule
from models.pksegnet.agent import build_agent as build_blended
from segnet_video import DATA, beam_state  # this script's neighbour
from utils import DEFAULT_FIGURES_DIR, resolve_device

OUT = DEFAULT_FIGURES_DIR / "2nd_data"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
MODELS = {
    "pinn": ("varP-early-ceded-edge-offgrid-joint-pinn1e-5-weier32-free-20261029-141915",
             "fourier-depth-joint-pinn1e-5-weier32-free-20261030-032957.pt"),
    "lambda0": ("varP-early-ceded-edge-offgrid-joint-weier32-free-20261029-141903",
                "fourier-depth-joint-weier32-free-20261030-032752.pt"),
}
CASES = {
    "path_raster_s7": {"run": DATA / "train_varP_snap0.1" / "raster_s7", "times": (2.7, 5.4, 6.3, 8.1, 11.2),
                       "notes": {}},
    "segment_seg_033": {"run": DATA / "train_seg_varP_snap0.1" / "seg_033", "times": (0.0025, 0.015, 0.2),
                        "notes": {0.0025: "solver step 1, no training data", 0.015: "solver step 6, no training data"}},
}
PANELS = (("truth", "Truth"), ("pinn", "SegNet (PINN)"), ("lambda0", "SegNet (λ=0)"),
          ("pinn_err", "SegNet (PINN) − truth"), ("lambda0_err", "SegNet (λ=0) − truth"))

T_AMB = float(heat_torch.T_AMB)
SOLIDUS, LIQUIDUS = 1878.0, 1928.0  # Ti-6Al-4V, K
RISES = (10, 20, 40, 80, 160, 320, 640, 1280)  # isotherms above ambient, K: doubling
T_LEVELS = [T_AMB + r for r in RISES] + [SOLIDUS, LIQUIDUS]
ISO_LEVELS = [T_AMB + r for r in (10, 40, 160, 640)] + [SOLIDUS]  # every other one, for the 3D shells
MELT = "#00888F"  # the solidus / liquidus lines
INK = "#52514e"


# -- compute -------------------------------------------------------------------


class Operator:
    """The solver's 7-point Laplacian with its face fluxes, ``rhs_temperature / alpha`` (K/mm^2)."""

    def __init__(self, config: dict, path: Toolpath, schedule: PowerSchedule, device: torch.device) -> None:
        m = config["material"]
        self.k, self.h, self.eta, self.emiss = (float(m[key]) for key in
                                                ("k_W_mmK", "h_W_mm2K", "eta", "emissivity"))
        self.alpha = self.k / (float(m["rho_g_mm3"]) * float(m["Cp_J_gK"]))
        self.ele = float(config["ele_size_mm"])
        x, y, _ = heat_torch.make_grid(config["domain_mm"], self.ele, device, torch.float64)
        self.xg, self.yg = x.view(-1, 1), y.view(1, -1)
        self.scale = 2.0 * self.eta / (math.pi * heat_torch.R_BEAM**2)
        self.path, self.schedule, self.device = path, schedule, device

    def __call__(self, field: np.ndarray, t: float) -> np.ndarray:
        T = torch.as_tensor(field, device=self.device, dtype=torch.float64)[None]
        rhs = heat_torch.rhs_temperature(T, float(t), self.xg, self.yg, self.scale * float(self.schedule(t)),
                                         self.alpha, self.k, self.h, self.eta, self.emiss,
                                         self.ele, self.ele, self.ele, self.path)
        lap = (rhs[0] / self.alpha).cpu().numpy()
        lap[..., 0] = np.nan  # Dirichlet bottom
        return lap


def solve_truth(config: dict, path: Toolpath, schedule: PowerSchedule, times: np.ndarray,
                device: torch.device) -> np.ndarray:
    """The solver's field ``[len(times), nx, ny, nz]`` (float64) at ``times``, from ambient."""
    dt = float(config["dt_s"])
    steps = [int(round(t / dt)) for t in times]
    if any(abs(n * dt - t) > 1e-9 for n, t in zip(steps, times)):
        raise SystemExit(f"{times} are not all on the {dt} s step grid")
    kept = {}

    def sink(index: int, t: float, T) -> None:
        n = int(round(t / dt))
        if n in steps:
            kept[n] = T[0].cpu().numpy().copy()

    solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], dt, max(steps) * dt, dt,
               config["material"], device, sink=sink, cuda_graph=device.type == "cuda")
    return np.stack([kept[n] for n in steps])


def stored_check(run: Path, times: np.ndarray, truth: np.ndarray) -> dict:
    """Max |solve - stored| (K) at every frame time some file of ``run`` stores."""
    nodes = truth[0].size
    stored = {}
    rows = np.load(run / "data_varP.npy", mmap_mode="r")
    for i, t in enumerate(np.asarray(rows[::nodes, 3], dtype=float)):
        stored[round(t, 9)] = ("data_varP.npy", lambda i=i: np.asarray(rows[i * nodes:(i + 1) * nodes, 5]))
    for name in ("data_varP_early.npz", "data_varP_offgrid.npz"):
        if (run / name).exists():
            z = np.load(run / name)
            for i, t in enumerate(z["times"]):
                stored[round(float(t), 9)] = (name, lambda z=z, i=i: z["T"][i])
    out = {}
    for t, field in zip(times, truth):
        hit = stored.get(round(float(t), 9))
        if hit is not None:
            out[f"{t:g}"] = {"file": hit[0], "max_abs_K": float(np.abs(field.reshape(-1) - hit[1]()).max())}
    return out


def frame_state(path: Toolpath, t: float, note: str | None) -> str:
    state, move = beam_state(path, t)
    text = {"lit": f"laser on, move {None if move is None else move + 1}",
            "dark": f"laser off, move {None if move is None else move + 1}",
            "cooling": f"laser off, {t - path.duration:.2f} s after the scan",
            "node": "on a node"}[state]
    return f"{text}; {note}" if note else text


def rms(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))


def amax(a: np.ndarray) -> float:
    return float(np.nanmax(np.abs(a)))


@torch.no_grad()
def compute(device: torch.device, cases: dict = CASES, out: Path = OUT) -> None:
    summary = {"models": {name: {"tag": tag, "filter": filt} for name, (tag, filt) in MODELS.items()},
               "laplacian": "rhs_temperature / alpha, K/mm^2; all = every node above the Dirichlet bottom, "
                            "interior = no face node, top = the top face",
               "physics_error": "RMS of the model's Laplacian minus the truth's, K/mm^2, over all / interior / top",
               "cases": {}}
    for case, spec in cases.items():
        run, times = spec["run"], np.asarray(spec["times"], dtype=float)
        config = json.loads((run / "config.json").read_text())
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        print(f"[{case}] solving {run.name} to {times.max():g} s", flush=True)
        fields = {"truth": solve_truth(config, path, schedule, times, device)}
        check = stored_check(run, times, fields["truth"])
        print(f"[{case}] solve vs stored: " + ", ".join(f"{t} s {c['max_abs_K']:.2e} K ({c['file']})"
                                                        for t, c in check.items()), flush=True)
        shape = fields["truth"].shape
        for name, (tag, filt) in MODELS.items():
            agent = FilteredAgent(
                build_blended(CHECKPOINTS / "segnet" / f"segnet-{tag}.pt", CHECKPOINTS / "pksegnet" / f"pksegnet-{tag}.pt",
                              run / "toolpath.json", run / "power.json", device=device),
                load_filter(CHECKPOINTS / "filters" / filt, device))
            if tuple(agent.grid_shape) != shape[1:]:
                raise SystemExit(f"{name}: grid {agent.grid_shape} is not the solver's {shape[1:]}")
            fields[name] = agent.fields_at(times).double().cpu().numpy().reshape(shape)
            del agent
            torch.cuda.empty_cache()
        operator = Operator(config, path, schedule, device)
        laps = {name: np.stack([operator(f, t) for f, t in zip(field, times)]) for name, field in fields.items()}

        frames = {}
        for i, t in enumerate(times):
            truth, lap = fields["truth"][i], laps["truth"][i]
            row = {"state": frame_state(path, float(t), spec["notes"].get(float(t))),
                   "truth": {"T_max_K": float(truth.max()), "lap_rms_all": rms(lap), "lap_rms_top": rms(lap[..., -1])}}
            for name in MODELS:
                e, el = fields[name][i] - truth, laps[name][i] - lap
                row[name] = {"T_rms_all": rms(e), "T_max_all": amax(e), "T_rms_top": rms(e[..., -1]),
                             "T_max_top": amax(e[..., -1]),
                             "physics_error_all": rms(el), "physics_error_interior": rms(el[1:-1, 1:-1, 1:-1]),
                             "physics_error_top": rms(el[..., -1]), "lap_error_max_top": amax(el[..., -1])}
            frames[f"{t:g}"] = row
            print(f"[{case}] t={t:g} s ({row['state']}): " + " | ".join(
                f"{name} T rms {row[name]['T_rms_all']:.3f} max {row[name]['T_max_all']:.1f} K, "
                f"Physics Error {row[name]['physics_error_all']:.2f} (int {row[name]['physics_error_interior']:.2f}) K/mm^2"
                for name in MODELS) + f"  [truth lap rms {row['truth']['lap_rms_all']:.1f}]", flush=True)
        summary["cases"][case] = {"run": str(run.relative_to(DATA)), "stored_check": check, "frames": frames}

        x, y, z = (a.numpy() for a in heat_torch.make_grid(config["domain_mm"], float(config["ele_size_mm"]),
                                                            "cpu", torch.float64))
        (out / case).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / case / "fields.npz", times=times, x=x, y=y, z=z,
                            states=np.array([frames[f"{t:g}"]["state"] for t in times]),
                            **{f"T_{n}": f.astype(np.float32) for n, f in fields.items()},
                            **{f"lap_{n}": f.astype(np.float32) for n, f in laps.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out / 'summary.json'}")


# -- plot helpers ----------------------------------------------------------------


def nice_levels(m: float, count: int = 5) -> list[float]:
    """Symmetric 1-2-5 levels up to ``m``: ``-a_n .. -a_1, a_1 .. a_n`` with ``n <= count``."""
    series = [k * 10.0**e for e in range(-3, 6) for k in (1, 2, 5)]
    chosen = [v for v in series if v <= m][-count:] or [m / 2]
    return [-v for v in chosen[::-1]] + chosen


def discrete(name: str, n: int) -> ListedColormap:
    return ListedColormap(plt.get_cmap(name)(np.linspace(0.0, 1.0, n)))


def temperature_norm():
    """Bands between the isotherms; everything under T_amb + 10 K is the lightest one."""
    bounds = list(T_LEVELS)
    cmap = discrete("YlOrRd", len(bounds) + 1)
    return bounds, cmap, BoundaryNorm(bounds, cmap.N, extend="both")


def error_norm(levels: list[float]):
    cmap = discrete("RdBu_r", len(levels) + 1)
    return cmap, BoundaryNorm(levels, cmap.N, extend="both")


def symlog(values: list[np.ndarray], decades: float):
    """A shared SymLogNorm: top at the largest |value|, linear within ``decades`` below it."""
    top = max(float(np.nanmax(np.abs(v))) for v in values) or 1.0
    return SymLogNorm(linthresh=top * 10.0**-decades, vmin=-top, vmax=top, base=10)


def trail(ax, path: Toolpath, t: float) -> None:
    """The path so far (lit solid, unlit dotted) and the beam (filled when it fires)."""
    nodes = np.asarray(path.nodes)
    for k, on in enumerate(path.on):
        t0, t1 = path.t_nodes[k], path.t_nodes[k + 1]
        if t0 >= t:
            break
        end = nodes[k + 1] if t1 <= t else np.asarray(path.position(t)[:2], dtype=float)
        ax.plot([nodes[k][0], end[0]], [nodes[k][1], end[1]], color=INK, lw=0.7,
                ls="-" if on else ":", alpha=0.7)
    bx, by, firing = path.position(t)
    ax.plot([float(bx)], [float(by)], "+" if firing else "o", ms=8 if firing else 5, color=INK,
            mfc="none", mew=1.2)


def panels(data: dict, i: int, kind: str) -> list[np.ndarray]:
    truth = data[f"{kind}_truth"][i]
    return [truth, data[f"{kind}_pinn"][i], data[f"{kind}_lambda0"][i],
            data[f"{kind}_pinn"][i] - truth, data[f"{kind}_lambda0"][i] - truth]


def figure_row(projection: str | None = None, height: float = 4.3):
    fig = plt.figure(figsize=(21, height), layout="constrained")
    axes = [fig.add_subplot(1, 5, j + 1, projection=projection) for j in range(5)]
    return fig, axes


def figure_3d():
    """Truth and the two models on the top row, the two errors below, colour bars in the sixth cell.

    The order of drawing is the calls' (no depth sorting between artists).
    """
    fig = plt.figure(figsize=(17, 10.5), layout="constrained")
    axes = [fig.add_subplot(2, 3, k, projection="3d", computed_zorder=False) for k in (1, 2, 3, 4, 5)]
    slot = fig.add_subplot(2, 3, 6)
    slot.axis("off")
    return fig, axes, slot


def slot_bar(fig, slot, mappable, row: int, label: str, ticks=None, labels=None) -> None:
    """A horizontal colour bar in the free cell: row 0 for the fields, 1 for the errors."""
    cax = slot.inset_axes([0.08, 0.62 - 0.42 * row, 0.84, 0.07])
    bar = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    if labels is not None:
        bar.ax.set_xticklabels(labels, fontsize=8)
    bar.ax.tick_params(labelsize=8)
    bar.set_label(label, fontsize=9)


def symlog_ticks(norm: SymLogNorm) -> list[float]:
    """0 and +-10^k from one decade above the linear zone up to the top."""
    low, high = math.floor(math.log10(norm.linthresh)) + 1, math.floor(math.log10(norm.vmax))
    return sorted([0.0] + [sign * 10.0**k for k in range(low, high + 1) for sign in (-1, 1)])


def title_of(case: str, t: float, state: str) -> str:
    return f"{case.replace('_', ' ', 1)},  t = {t:g} s  ({state})"


# -- matplotlib --------------------------------------------------------------------


def melt_inset(ax, x, y, f, truth, bounds, cmap, norm, half: float = 1.5) -> None:
    """A 2 half x 2 half mm zoom on the truth's hottest point, in the corner farthest from it."""
    i, j = np.unravel_index(np.argmax(truth), truth.shape)
    cx, cy = float(x[i]), float(y[j])
    corner = [0.60 if cx < x.mean() else 0.02, 0.56 if cy < y.mean() else 0.02, 0.38, 0.38]
    inset = ax.inset_axes(corner)
    inset.contourf(x, y, f.T, levels=bounds, cmap=cmap, norm=norm, extend="both")
    inset.contour(x, y, f.T, levels=T_LEVELS[:-2], colors="k", linewidths=0.4, alpha=0.6)
    inset.contour(x, y, f.T, levels=[SOLIDUS], colors=MELT, linewidths=1.8)
    inset.contour(x, y, f.T, levels=[LIQUIDUS], colors=MELT, linewidths=1.2, linestyles="--")
    inset.set_xlim(cx - half, cx + half)
    inset.set_ylim(cy - half, cy + half)
    inset.set_aspect("equal")
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title(f"{2 * half:g} mm zoom", fontsize=7, pad=2)
    ax.indicate_inset_zoom(inset, edgecolor=INK, alpha=0.8)


def plot_contour_top(data, i, path, title, out: Path) -> None:
    x, y = data["x"], data["y"]
    fields = [f[..., -1] for f in panels(data, i, "T")]
    bounds, cmap, norm = temperature_norm()
    err_levels = nice_levels(max(np.abs(fields[3]).max(), np.abs(fields[4]).max()))
    ecmap, enorm = error_norm(err_levels)
    fig, axes = figure_row()
    for j, (ax, f, (_, label)) in enumerate(zip(axes, fields, PANELS)):
        if j < 3:
            filled = ax.contourf(x, y, f.T, levels=bounds, cmap=cmap, norm=norm, extend="both")
            ax.contour(x, y, f.T, levels=T_LEVELS[:-2], colors="k", linewidths=0.4, alpha=0.6)
            ax.contour(x, y, f.T, levels=[SOLIDUS], colors=MELT, linewidths=1.8)
            ax.contour(x, y, f.T, levels=[LIQUIDUS], colors=MELT, linewidths=1.2, linestyles="--")
            ax.set_title(f"{label}\nmax {f.max():.0f} K", fontsize=10)
            if fields[0].max() > SOLIDUS:
                melt_inset(ax, x, y, f, fields[0], bounds, cmap, norm)
            if j == 2:
                bar = fig.colorbar(filled, ax=axes[:3], shrink=0.85, pad=0.01, ticks=bounds)
                bar.set_label("T (K); teal: solidus 1878, liquidus 1928", fontsize=9)
        else:
            filled = ax.contourf(x, y, f.T, levels=err_levels, cmap=ecmap, norm=enorm, extend="both")
            ax.contour(x, y, f.T, levels=err_levels, colors="k", linewidths=0.3, alpha=0.4,
                       negative_linestyles="solid")
            ax.set_title(f"{label}\nRMS {np.sqrt(np.mean(f**2)):.2f} K, max |e| {np.abs(f).max():.1f} K", fontsize=10)
            if j == 4:
                bar = fig.colorbar(filled, ax=axes[3:], shrink=0.85, pad=0.01, ticks=err_levels)
                bar.set_label("error (K), red = model hotter", fontsize=9)
        trail(ax, path, float(data["times"][i]))
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        if j == 0:
            ax.set_ylabel("y (mm)")
    fig.suptitle(title + "  ·  top face isotherms", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_contour_surface(data, i, title, out: Path) -> None:
    x, y = data["x"], data["y"]
    X, Y = np.meshgrid(x, y, indexing="ij")
    fields = [f[..., -1] for f in panels(data, i, "T")]
    bounds, cmap, norm = temperature_norm()
    m = max(np.abs(fields[3]).max(), np.abs(fields[4]).max())
    err_levels = nice_levels(m)
    ecmap, enorm = error_norm(err_levels)
    top = max(f.max() for f in fields[:3])
    fig, axes, slot = figure_3d()
    for j, (ax, f, (_, label)) in enumerate(zip(axes, fields, PANELS)):
        if j < 3:
            floor, ceil, c, n, levels, lines = T_AMB - 0.8 * (top - T_AMB), top, cmap, norm, bounds, T_LEVELS[:-2]
        else:
            floor, ceil, c, n, levels, lines = -2.6 * m, m, ecmap, enorm, err_levels, err_levels
        # floor first, then the surface over it, then the lines on the surface
        filled = ax.contourf(X, Y, f, levels=levels, zdir="z", offset=floor, cmap=c, norm=n, extend="both",
                             zorder=0)
        ax.contour(X, Y, f, levels=lines, zdir="z", offset=floor, colors="k", linewidths=0.35,
                   negative_linestyles="solid", zorder=1)
        colours = c(n(f))
        colours[..., 3] = 0.8  # the floor shows through
        ax.plot_surface(X, Y, f, facecolors=colours, rstride=1, cstride=1, linewidth=0,
                        antialiased=False, shade=False, zorder=2)
        ax.contour(X, Y, f, levels=lines, colors="k", linewidths=0.35, negative_linestyles="solid", zorder=3)
        if j < 3:
            for level, style in ((SOLIDUS, "-"), (LIQUIDUS, "--")):
                if f.max() > level:
                    for offset, z in ((floor, 1), (None, 4)):
                        ax.contour(X, Y, f, levels=[level], colors=MELT, linewidths=1.6, linestyles=style,
                                   zorder=z, **({"zdir": "z", "offset": offset} if offset is not None else {}))
        if j in (2, 4):
            slot_bar(fig, slot, filled, j // 3, "T (K): T∞ + 10·2ᵏ (lightest < T∞ + 10), solidus 1878 (teal), liquidus 1928 (teal dashed)"
                     if j == 2 else "error (K), red = model hotter", ticks=levels,
                     labels=[f"{v:g}" for v in levels])
        ax.set_zlim(floor, ceil)
        ax.zaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("T (K)" if j < 3 else "error (K)")
        ax.set_box_aspect((1, 1, 0.65), zoom=0.88)
        ax.view_init(elev=28, azim=-58)
        ax.set_title(label, fontsize=11)
    fig.suptitle(title + "\ntop face as a surface, isotherms on it and projected on the floor", fontsize=13)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def shells(volume: np.ndarray, level: float, origin, spacing: float):
    """Marching-cubes triangles of ``volume`` at ``level`` in mm, or None when it never crosses."""
    from skimage.measure import marching_cubes

    if not (np.nanmin(volume) < level < np.nanmax(volume)):
        return None
    verts, faces, _, _ = marching_cubes(volume, level, spacing=(spacing, spacing, spacing))
    return verts + np.asarray(origin), faces


def iso_sets(data, i, box=(slice(None),) * 3) -> tuple[list, list]:
    """Per panel ``[(level, colour, label, (verts, faces))]`` inside ``box``, and the error levels used."""
    fields = [f[box] for f in panels(data, i, "T")]
    origin = (data["x"][box[0]][0], data["y"][box[1]][0], data["z"][box[2]][0])
    spacing = float(data["x"][1] - data["x"][0])
    m = max(np.abs(fields[3]).max(), np.abs(fields[4]).max())
    levels = nice_levels(m, 5)
    pos = [levels[-1], levels[-3] if len(levels) >= 6 else levels[len(levels) // 2]]  # outer and inner shells
    err_levels = sorted({-pos[0], -pos[1], pos[1], pos[0]})
    _, cmap, norm = temperature_norm()
    ecmap, enorm = error_norm(levels)
    sets = []
    for j, f in enumerate(fields):
        rows = []
        if j < 3:
            for level in ISO_LEVELS:
                mesh = shells(f, level, origin, spacing)
                if mesh is not None:
                    colour = MELT if level == SOLIDUS else cmap(norm(level + 1e-6))
                    name = "solidus 1878 K" if level == SOLIDUS else f"T∞ + {level - T_AMB:g} K"
                    rows.append((level, colour, name, mesh))
        else:
            for level in err_levels:
                mesh = shells(f, level, origin, spacing)
                if mesh is not None:
                    rows.append((level, ecmap(enorm(level * (1 + 1e-6))), f"{level:+g} K", mesh))
        sets.append(rows)
    return sets, err_levels


def window(data, i, margin: float = 1.0, least: float = 3.0, depth: float = 2.0) -> tuple[slice, slice, slice]:
    """Node slices of x, y, z around the truth above T_amb + 10 K: padded by ``margin`` mm, at least
    ``2 least`` mm wide and ``depth`` mm deep, always up to the top face, inside the plate."""
    x, y, z = data["x"], data["y"], data["z"]
    I, J, K = np.nonzero(data["T_truth"][i] - T_AMB >= RISES[0])
    if I.size == 0:
        return slice(None), slice(None), slice(None)
    out = []
    for axis, idx in ((x, I), (y, J)):
        lo, hi = axis[idx.min()] - margin, axis[idx.max()] + margin
        mid, half = (lo + hi) / 2, max((hi - lo) / 2, least)
        lo, hi = max(axis[0], mid - half), min(axis[-1], mid + half)
        out.append(slice(int(np.searchsorted(axis, lo - 1e-9)), int(np.searchsorted(axis, hi + 1e-9, side="right"))))
    bottom = max(z[0], min(z[K.min()] - margin, z[-1] - depth))
    out.append(slice(int(np.searchsorted(z, bottom - 1e-9)), None))
    return out[0], out[1], out[2]


def cropped(data, box) -> bool:
    return any(len(data[k][b]) < len(data[k]) for k, b in zip("xyz", box))


def plate_box(ax, data, box=(slice(None),) * 3) -> None:
    x, y, z = data["x"][box[0]], data["y"][box[1]], data["z"][box[2]]
    for a in (x[0], x[-1]):
        for b in (y[0], y[-1]):
            ax.plot([a, a], [b, b], [z[0], z[-1]], color=INK, lw=0.5, alpha=0.6)
    for c in (z[0], z[-1]):
        ax.plot([x[0], x[-1], x[-1], x[0], x[0]], [y[0], y[0], y[-1], y[-1], y[0]], [c] * 5,
                color=INK, lw=0.5, alpha=0.6)


def frame_3d(ax, data, box, bx, by, firing) -> None:
    """Plate (or window) edges, the beam if it is inside, limits and true proportions with z x 1.5."""
    x, y, z = data["x"][box[0]], data["y"][box[1]], data["z"][box[2]]
    plate_box(ax, data, box)
    if x[0] <= float(bx) <= x[-1] and y[0] <= float(by) <= y[-1]:
        ax.plot([float(bx)], [float(by)], [z[-1]], "v", ms=7, mfc=INK if firing else "none", mec=INK)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_zlim(z[0], z[-1])
    ax.set_box_aspect((x[-1] - x[0], y[-1] - y[0], (z[-1] - z[0]) * 1.5), zoom=0.88)


def crop_note(data, box) -> str:
    if not cropped(data, box):
        return ""
    x, y, z = data["x"][box[0]], data["y"][box[1]], data["z"][box[2]]
    return f", window x {x[0]:g}–{x[-1]:g}, y {y[0]:g}–{y[-1]:g}, z {z[0]:g}–{z[-1]:g} mm"


def plot_iso3d(data, i, path, title, out: Path) -> None:
    box = window(data, i)
    sets, err_levels = iso_sets(data, i, box)
    t = float(data["times"][i])
    bx, by, firing = path.position(t)
    fig, axes, slot = figure_3d()
    for j, (ax, rows, (_, label)) in enumerate(zip(axes, sets, PANELS)):
        handles = []
        for level, colour, name, (verts, faces) in rows:
            alpha = 0.55 if (j < 3 and level == SOLIDUS) else 0.22
            ax.add_collection3d(Poly3DCollection(verts[faces], facecolors=colour, edgecolors=colour, linewidths=0, alpha=alpha,
                                                 shade=True))
            handles.append(plt.Rectangle((0, 0), 1, 1, fc=colour, alpha=0.7, label=name))
        frame_3d(ax, data, box, bx, by, firing)
        ax.view_init(elev=24, azim=-58)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_title(label, fontsize=10)
        if handles:
            ax.legend(handles=handles, fontsize=8, loc="upper left", frameon=False)
        elif j >= 3:
            ax.text2D(0.05, 0.92, f"no shell: |error| < {min(abs(v) for v in err_levels):g} K in view",
                      transform=ax.transAxes, fontsize=9, color=INK)
    slot.text(0.05, 0.5, "Temperature panels: T∞ + 10, 40, 160, 640 K and the solidus\n"
              "1878 K (teal, opaque).\nError panels: two symmetric error levels per side\n"
              "(red = model hotter, blue = model colder).\nTriangle: beam (filled when it fires).",
              fontsize=10, va="center", color=INK)
    fig.suptitle(title + f"\nisothermal surfaces (z drawn ×1.5{crop_note(data, box)})", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def lap_norms(fields: list[np.ndarray]):
    return symlog(fields[:3], 3.0), symlog(fields[3:], 2.0)


def plot_laplacian_top(data, i, path, summary_row, title, out: Path) -> None:
    x, y = data["x"], data["y"]
    fields = [f[..., -1] for f in panels(data, i, "lap")]
    fnorm, enorm = lap_norms(fields)
    fig, axes = figure_row()
    for j, (ax, f, (key, label)) in enumerate(zip(axes, fields, PANELS)):
        mesh = ax.pcolormesh(x, y, f.T, cmap="RdBu_r", norm=fnorm if j < 3 else enorm, shading="nearest")
        if j < 3:
            ax.set_title(f"{label}\nRMS {np.sqrt(np.mean(f**2)):.3g} K/mm²", fontsize=10)
        else:
            s = summary_row[key.removesuffix("_err")]
            ax.set_title(f"{label}\nPhysics Error: top {s['physics_error_top']:.3g}, all {s['physics_error_all']:.3g}, "
                         f"interior {s['physics_error_interior']:.3g} K/mm²", fontsize=9)
        if j in (2, 4):
            ticks = symlog_ticks(fnorm if j == 2 else enorm)
            bar = fig.colorbar(mesh, ax=axes[:3] if j == 2 else axes[3:], shrink=0.85, pad=0.01, ticks=ticks)
            bar.ax.set_yticklabels([f"{v:g}" for v in ticks])
            bar.set_label("∇²T (K/mm²), red = net inflow" if j == 2 else "∇² error (K/mm²)", fontsize=9)
        trail(ax, path, float(data["times"][i]))
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        if j == 0:
            ax.set_ylabel("y (mm)")
    fig.suptitle(title + "  ·  top face Laplacian with the face fluxes, (∂T/∂t)/α", fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)


LAP_POINTS = 40000


def voxel_points(f: np.ndarray, norm: SymLogNorm, data, box):
    """The nodes in ``box`` worth drawing (|value| above the linear zone, the strongest LAP_POINTS), RGBA by value."""
    f = f[box]
    values = np.where(np.isfinite(f), f, 0.0)
    weight = np.log10(np.maximum(np.abs(values), 1e-30) / norm.linthresh) / np.log10(norm.vmax / norm.linthresh)
    weight = np.clip(weight, 0.0, 1.0)
    idx = np.flatnonzero(weight > 0.05)
    if idx.size > LAP_POINTS:
        idx = idx[np.argsort(weight.reshape(-1)[idx])[-LAP_POINTS:]]
    idx = idx[np.argsort(weight.reshape(-1)[idx])]
    I, J, K = np.unravel_index(idx, f.shape)
    rgba = plt.get_cmap("RdBu_r")(norm(values.reshape(-1)[idx]))
    rgba[:, 3] = 0.03 + 0.6 * weight.reshape(-1)[idx] ** 2
    return data["x"][box[0]][I], data["y"][box[1]][J], data["z"][box[2]][K], rgba


def plot_laplacian_3d(data, i, path, title, out: Path) -> None:
    fields = panels(data, i, "lap")
    fnorm, enorm = lap_norms(fields)
    t = float(data["times"][i])
    bx, by, firing = path.position(t)
    box = window(data, i)
    fig, axes, slot = figure_3d()
    for j, (ax, f, (_, label)) in enumerate(zip(axes, fields, PANELS)):
        norm = fnorm if j < 3 else enorm
        px, py, pz, rgba = voxel_points(f, norm, data, box)
        ax.scatter(px, py, pz, c=rgba, s=5, marker="s", linewidths=0, depthshade=False)
        frame_3d(ax, data, box, bx, by, firing)
        ax.view_init(elev=24, azim=-58)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_title(label, fontsize=10)
        if j in (2, 4):
            ticks = symlog_ticks(norm)
            slot_bar(fig, slot, plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), j // 3,
                     "∇²T (K/mm²), red = net inflow, blue = net outflow" if j == 2
                     else "∇² error (K/mm²), red = model's inflow too high", ticks=ticks,
                     labels=[f"{v:g}" for v in ticks])
    fig.suptitle(title + f"\nLaplacian in the plate, opacity grows with |value| (z drawn ×1.5{crop_note(data, box)})",
                 fontsize=12)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# -- plotly ------------------------------------------------------------------------


def hexcolour(rgba) -> str:
    r, g, b = (int(round(255 * c)) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def stepped(colours: list[str]) -> list:
    """A plotly colorscale of flat bands, one per colour, over [0, 1]."""
    scale, n = [], len(colours)
    for k, c in enumerate(colours):
        scale += [[k / n, c], [(k + 1) / n, c]]
    return scale


def band_index(values: np.ndarray, bounds: list[float]) -> np.ndarray:
    """0 below ``bounds[0]``, k between bounds k-1 and k, len(bounds) above the last."""
    return np.searchsorted(np.asarray(bounds), values, side="right").astype(np.float32)


def contour_lines(f: np.ndarray, level: float, x: np.ndarray, y: np.ndarray):
    """The ``level`` lines of the top-face ``f`` [nx, ny] as x, y arrays with None gaps."""
    from skimage.measure import find_contours

    xs, ys = [], []
    for line in find_contours(f, level):
        xs += list(np.interp(line[:, 0], np.arange(len(x)), x)) + [None]
        ys += list(np.interp(line[:, 1], np.arange(len(y)), y)) + [None]
    return xs, ys


def scene(z_title: str, aspect: dict) -> dict:
    return {"xaxis": {"title": "x (mm)"}, "yaxis": {"title": "y (mm)"}, "zaxis": {"title": z_title},
            "aspectmode": "manual", "aspectratio": aspect, "uirevision": "keep",
            "camera": {"eye": {"x": -1.25, "y": -1.6, "z": 0.95}}}


def aspect_of(xs, ys, zs) -> dict:
    """True proportions with z x 1.5, the longest side 1."""
    sides = np.array([xs[-1] - xs[0], ys[-1] - ys[0], 1.5 * (zs[-1] - zs[0])], dtype=float)
    sides /= sides.max()
    return {"x": float(sides[0]), "y": float(sides[1]), "z": float(sides[2])}


def beam_marker(go, bx, by, firing, xs, ys, z_top: float):
    """A small marker just above the beam's centre (none when the beam is outside the window)."""
    inside = bool(xs[0] <= float(bx) <= xs[-1] and ys[0] <= float(by) <= ys[-1])
    return go.Scatter3d(x=[float(bx)] if inside else [], y=[float(by)] if inside else [],
                        z=[z_top + 0.1] if inside else [], mode="markers", name="beam", showlegend=inside,
                        marker={"symbol": "diamond" if firing else "diamond-open", "size": 3, "color": INK})


def html_contour_surface(data, i, title, out: Path) -> None:
    import plotly.graph_objects as go

    x, y = data["x"], data["y"]
    fields = [f[..., -1] for f in panels(data, i, "T")]
    bounds, cmap, _ = temperature_norm()
    m = max(np.abs(fields[3]).max(), np.abs(fields[4]).max())
    err_levels = nice_levels(m)
    ecmap, _ = error_norm(err_levels)
    top = max(f.max() for f in fields[:3])
    figures = []
    for j, (f, (_, label)) in enumerate(zip(fields, PANELS)):
        levels = bounds if j < 3 else err_levels
        colours = [hexcolour(cmap(k) if j < 3 else ecmap(k)) for k in range(len(levels) + 1)]
        floor = T_AMB - 0.8 * (top - T_AMB) if j < 3 else -2.6 * m
        ticks = np.arange(1, len(levels) + 1) - 0.5
        traces = [go.Surface(x=x, y=y, z=f.T, surfacecolor=band_index(f.T, levels), colorscale=stepped(colours),
                             cmin=-0.5, cmax=len(levels) + 0.5, showscale=True,
                             colorbar={"title": "T (K)" if j < 3 else "error (K)", "tickvals": list(ticks),
                                       "ticktext": [f"{v:g}" for v in levels]},
                             hovertemplate="x %{x:.2f} mm<br>y %{y:.2f} mm<br>%{z:.2f} K<extra></extra>", name=label)]
        lines = [(lv, "#333333", 1.5, "solid") for lv in (T_LEVELS[:-2] if j < 3 else err_levels)]
        if j < 3:
            lines += [(SOLIDUS, MELT, 5, "solid"), (LIQUIDUS, MELT, 4, "dash")]
        for level, colour, width, dash in lines:
            lx, ly = contour_lines(f, level, x, y)
            if not lx:
                continue
            for z_at in (level, floor):
                traces.append(go.Scatter3d(x=lx, y=ly, z=[None if v is None else z_at for v in lx], mode="lines",
                                           line={"color": colour, "width": width, "dash": dash},
                                           hoverinfo="skip", showlegend=False))
        layout = {"title": {"text": f"{title} · {label}"}, "template": "none", "margin": {"l": 0, "r": 0, "t": 50, "b": 0},
                  "scene": {**scene("T (K)" if j < 3 else "error (K)", {"x": 1, "y": 1, "z": 0.65}),
                            "zaxis": {"title": "T (K)" if j < 3 else "error (K)",
                                      "range": [floor, top if j < 3 else m]}}, "uirevision": "keep"}
        figures.append(go.Figure(traces, layout))
    write_switcher(out, title + " · top face surface, isotherms on the floor", figures,
                   "Isotherms: T∞ + 10·2^k K (gray), solidus 1878 K (teal), liquidus 1928 K (teal dashed); "
                   "the same lines are drawn on the surface and on the floor.")


def html_iso3d(data, i, path, title, out: Path) -> None:
    import plotly.graph_objects as go

    box = window(data, i)
    sets, _ = iso_sets(data, i, box)
    bx, by, firing = path.position(float(data["times"][i]))
    xs, ys, zs = data["x"][box[0]], data["y"][box[1]], data["z"][box[2]]
    zt = float(zs[-1])
    figures = []
    for j, (rows, (_, label)) in enumerate(zip(sets, PANELS)):
        traces = []
        for level, colour, name, (verts, faces) in rows:
            opacity = 0.6 if (j < 3 and level == SOLIDUS) else 0.25
            traces.append(go.Mesh3d(x=verts[:, 0].astype(np.float32), y=verts[:, 1].astype(np.float32),
                                    z=verts[:, 2].astype(np.float32), i=faces[:, 0].astype(np.int32),
                                    j=faces[:, 1].astype(np.int32), k=faces[:, 2].astype(np.int32),
                                    color=colour if isinstance(colour, str) else hexcolour(colour),
                                    opacity=opacity, name=name, showlegend=True, hoverinfo="name"))
        traces.append(beam_marker(go, bx, by, firing, xs, ys, zt))
        layout = {"title": {"text": f"{title} · {label}"}, "template": "none", "margin": {"l": 0, "r": 0, "t": 50, "b": 0},
                  "scene": {**scene("z (mm)", aspect_of(xs, ys, zs)),
                            "xaxis": {"title": "x (mm)", "range": [float(xs[0]), float(xs[-1])]},
                            "yaxis": {"title": "y (mm)", "range": [float(ys[0]), float(ys[-1])]},
                            "zaxis": {"title": "z (mm)", "range": [float(zs[0]), zt]}},
                  "legend": {"x": 0, "y": 1}, "uirevision": "keep"}
        figures.append(go.Figure(traces, layout))
    write_switcher(out, title + f" · isothermal surfaces (z drawn ×1.5{crop_note(data, box)})", figures,
                   "Temperature panels: T∞ + 10, 40, 160, 640 K and the solidus 1878 K (teal). "
                   "Error panels: two symmetric error levels (legend). Click a legend entry to hide a shell.")


def html_laplacian_3d(data, i, path, title, out: Path) -> None:
    import plotly.graph_objects as go

    fields = panels(data, i, "lap")
    fnorm, enorm = lap_norms(fields)
    box = window(data, i)
    xs, ys, zs = data["x"][box[0]], data["y"][box[1]], data["z"][box[2]]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    xyz = [a.reshape(-1).astype(np.float32) for a in (X, Y, Z)]
    bx, by, firing = path.position(float(data["times"][i]))
    figures = []
    for j, (f, (_, label)) in enumerate(zip(fields, PANELS)):
        norm = fnorm if j < 3 else enorm
        c, top = norm.linthresh, norm.vmax
        squash = lambda v: np.sign(v) * np.log10(1.0 + np.abs(v) / c) / np.log10(1.0 + top / c)
        values = squash(np.nan_to_num(f[box], nan=0.0)).reshape(-1).astype(np.float32)
        ticks = [v * s for s in (-1, 1) for v in (top, top / 10, top / 100, c)] + [0.0]
        ticks = sorted(set(ticks))
        volume = go.Volume(x=xyz[0], y=xyz[1], z=xyz[2], value=values, isomin=-1.0, isomax=1.0,
                           surface_count=24, colorscale="RdBu_r", cmin=-1.0, cmax=1.0,
                           opacityscale=[[0.0, 0.85], [0.3, 0.12], [0.45, 0.0], [0.55, 0.0], [0.7, 0.12], [1.0, 0.85]],
                           caps={"x": {"show": False}, "y": {"show": False}, "z": {"show": False}},
                           colorbar={"title": "∇²T (K/mm²)" if j < 3 else "∇² error (K/mm²)",
                                     "tickvals": [float(squash(v)) for v in ticks],
                                     "ticktext": [f"{v:.3g}" for v in ticks]},
                           hoverinfo="skip", name=label)
        beam = beam_marker(go, bx, by, firing, xs, ys, float(zs[-1]))
        layout = {"title": {"text": f"{title} · {label}"}, "template": "none", "margin": {"l": 0, "r": 0, "t": 50, "b": 0},
                  "scene": scene("z (mm)", aspect_of(xs, ys, zs)), "showlegend": False, "uirevision": "keep"}
        figures.append(go.Figure([volume, beam], layout))
    write_switcher(out, title + f" · Laplacian in the plate (symlog colour, opacity grows with |value|; "
                   f"z drawn ×1.5{crop_note(data, box)})", figures,
                   "∇²T is the solver's operator with the face fluxes, (∂T/∂t)/α: red = net heat inflow, "
                   "blue = net outflow. Field panels share one scale, error panels another.", share_xyz=True)


SWITCHER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="{plotly}" charset="utf-8"></script>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 16px; color: #1f1e1c; background: #ffffff; }}
 h1 {{ font-size: 16px; font-weight: 600; margin: 0 0 10px; color:#1f1e1c; }}
 .bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
 .bar button {{ font: inherit; font-size: 13px; padding: 5px 10px; border: 1px solid #d9d7d2; border-radius: 6px;
               background: #fff; color: #1f1e1c; cursor: pointer; }}
 .bar button.on {{ border-color: #00888F; background: #00888F; color: #fff; }}
 #plot {{ width: 100%; height: 78vh; }}
 p {{ font-size: 13px; color: #6b6a66; max-width: 70em; }}
</style></head>
<body>
<h1>{title}</h1>
<div class="bar" id="bar"></div>
<div id="plot"></div>
<p>{note} Drag to rotate; the view stays when switching panels.</p>
<script>
const PANELS = {panels};
const NAMES = {names};
const SHARE = {share};
const gd = document.getElementById('plot');
const bar = document.getElementById('bar');
if (SHARE) {{
  const base = PANELS[0].data[0];
  for (const fig of PANELS.slice(1)) {{ const t = fig.data[0]; t.x = base.x; t.y = base.y; t.z = base.z; }}
}}
function show(i) {{
  Plotly.react(gd, PANELS[i].data, PANELS[i].layout, {{responsive: true}});
  [...bar.children].forEach((b, k) => b.classList.toggle('on', k === i));
}}
NAMES.forEach((name, i) => {{
  const b = document.createElement('button'); b.textContent = name; b.onclick = () => show(i); bar.appendChild(b);
}});
show(0);
</script>
</body></html>
"""


def write_switcher(out: Path, title: str, figures: list, note: str, share_xyz: bool = False) -> None:
    import plotly.io as pio

    dicts = [json.loads(pio.to_json(fig, validate=False)) for fig in figures]
    if share_xyz:
        for d in dicts[1:]:
            for key in ("x", "y", "z"):
                d["data"][0].pop(key, None)
    from plotly.offline import get_plotlyjs_version

    plotly_js = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    out.write_text(SWITCHER.format(title=title, plotly=plotly_js, note=note,
                                   panels=json.dumps(dicts, separators=(",", ":")),
                                   names=json.dumps([label for _, label in PANELS], ensure_ascii=False),
                                   share="true" if share_xyz else "false"), encoding="utf-8")


def plot(cases: dict = CASES, out: Path = OUT) -> None:
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for case, spec in cases.items():
        data = dict(np.load(out / case / "fields.npz"))
        path = Toolpath.load(spec["run"] / "toolpath.json")
        for i, t in enumerate(data["times"]):
            t = float(t)
            frame = out / case / f"t{t:g}s"
            frame.mkdir(parents=True, exist_ok=True)
            row = summary["cases"][case]["frames"][f"{t:g}"]
            title = title_of(case, t, row["state"])
            plot_contour_top(data, i, path, title, frame / "contour_top.png")
            plot_contour_surface(data, i, title, frame / "contour_surface3d.png")
            plot_iso3d(data, i, path, title, frame / "contour_iso3d.png")
            plot_laplacian_top(data, i, path, row, title, frame / "laplacian_top.png")
            plot_laplacian_3d(data, i, path, title, frame / "laplacian_3d.png")
            html_contour_surface(data, i, title, frame / "contour_surface3d.html")
            html_iso3d(data, i, path, title, frame / "contour_iso3d.html")
            html_laplacian_3d(data, i, path, title, frame / "laplacian_3d.html")
            print(f"[{case}] t={t:g} s -> {frame.relative_to(out)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", choices=("all", "compute", "plot"), default="all")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step in ("all", "compute"):
        compute(resolve_device(args.device))
    if args.step in ("all", "plot"):
        plot()


if __name__ == "__main__":
    main()
