"""Task C of the final presentation: an inverse problem solved through SegNet, checked by the solver.

The path is fixed (raster_s6); the laser power P(t) is the unknown. P is a natural cubic spline
``s(t)`` through knots every 0.5 s, put through the corpus's own bound,

    P(t) = 175 + 75 tanh(s(t) + c)          (100 W < P < 250 W)

and ``c`` is set, every step, so the delivered energy -- the solver's own quadrature of P times the
laser's firing flag, ``sum_n dt/2 (P(t_n) on_n + P(t_n + dt) on'_n)`` -- equals the base curve's E0.

Objectives, both over every node and the path's stored 0.1 s snapshot times:

  J_max   the largest temperature, as a log-sum-exp soft maximum ``tau log sum exp(T / tau)``
  J_sum   the mean temperature rise (sum T, up to a constant)

Each is minimised with Adam on the knot values, the gradient taken through SegNet (SegNet (PINN),
the final model, with its depth filter): a differentiable copy of the PkSegNet agent here, built on
its classes, rebuilds every segment's field from the spline at each step (``models/`` untouched).

Then the solver (``make_varP_dataset.solve_varP``, float64) runs the base curve and both optima in
one batch: the improvement counts only if the solver sees it.

Out, in ``figures/presentation/inverse/``: power.png / .html (base vs optimal P), tmax.png / .html
(the hottest node over time, solver solid, SegNet dashed) and inverse.json (every number).

    python scripts/inverse_power.py [--iterations 150] [--device cuda]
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
from scipy.interpolate import CubicSpline

from filters import load_filter
from filters.fourier import FourierFilter
from make_varP_dataset import StagePath, heat_torch, solve_varP  # this script's neighbour
from models._pathdon import Toolpath
from models._varpower import PowerSchedule
from models.pksegnet.agent import PkSegNetAgent, build_agent as build_blended
from models.sdon.segments import STRAIGHT, TIME_TOLERANCE, heating_times, segments_at
from segnet_video import DATA  # this script's neighbour
from utils import DEFAULT_FIGURES_DIR, resolve_device

RUN = DATA / "train_varP_snap0.1" / "raster_s6"
OUT = DEFAULT_FIGURES_DIR / "presentation" / "inverse"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
TAG = "varP-early-ceded-edge-offgrid-joint-pinn1e-5-weier32-free-20261029-141915"
FILTER = "fourier-depth-joint-pinn1e-5-weier32-free-20261030-032957.pt"
KNOT_DT = 0.5  # s
TAU = 2.0  # K, the soft maximum's temperature
P_MID, P_HALF = 175.0, 75.0  # W: the corpus's bound, 100..250 W
CHUNK = 8  # snapshot times per forward / backward pass (the agent's own time_chunk; fields equal to float32 rounding)
INK, BASE, BEST, ALT = "#52514e", "#f1b45d", "#8657ad", "#c4661f"


# -- the power ------------------------------------------------------------------------


class Spline:
    """``s(t)`` through ``knots``; the basis matrices are cached by query array."""

    def __init__(self, knots: np.ndarray) -> None:
        self.knots = knots
        self.basis_fn = CubicSpline(knots, np.eye(len(knots)), bc_type="natural", extrapolate=True)

    def basis(self, t: np.ndarray) -> np.ndarray:
        return self.basis_fn(np.asarray(t, dtype=float).reshape(-1))  # [len(t), J]


class Power:
    """``P(t) = 175 + 75 tanh(B(t) u + c)`` in torch, ``c`` holding the delivered energy at ``E0``."""

    def __init__(self, spline: Spline, u: torch.Tensor, quad_t: np.ndarray, quad_w: np.ndarray, E0: float) -> None:
        self.spline, self.u, self.E0 = spline, u, E0
        self.Bq = torch.as_tensor(spline.basis(quad_t), device=u.device, dtype=torch.float64)
        self.wq = torch.as_tensor(quad_w, device=u.device, dtype=torch.float64)
        self.cache: dict = {}  # basis matrices by query instants (they do not depend on u)
        self.c = None

    def settle(self) -> torch.Tensor:
        """``c`` for the current ``u``: Newton off the graph, then one step on it (exact gradient)."""
        s = self.Bq @ self.u.detach()
        c = torch.zeros((), device=s.device, dtype=torch.float64)
        for _ in range(50):
            th = torch.tanh(s + c)
            g = (self.wq * (P_MID + P_HALF * th)).sum() - self.E0
            dg = (self.wq * P_HALF * (1 - th**2)).sum()
            c = c - g / dg
            if abs(float(g)) < 1e-10 * self.E0:
                break
        s = self.Bq @ self.u
        th = torch.tanh(s + c)
        g = (self.wq * (P_MID + P_HALF * th)).sum() - self.E0
        dg = (self.wq * P_HALF * (1 - th.detach()**2)).sum()
        self.c = c - g / dg.detach()
        return self.c

    def __call__(self, t: np.ndarray) -> torch.Tensor:
        t = np.asarray(t, dtype=float)
        key = (t.shape, t.tobytes())
        if key not in self.cache:
            self.cache[key] = torch.as_tensor(self.spline.basis(t), device=self.u.device, dtype=torch.float64)
        s = self.cache[key] @ self.u + self.c
        return (P_MID + P_HALF * torch.tanh(s)).view(t.shape)

    def numpy(self) -> "FrozenPower":
        return FrozenPower(self.spline, self.u.detach().cpu().numpy().copy(), float(self.c))


class FrozenPower:
    """A fixed spline power as a plain callable (the solver's schedule)."""

    def __init__(self, spline: Spline, u: np.ndarray, c: float) -> None:
        self.spline, self.u, self.c = spline, u, c

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        return (P_MID + P_HALF * np.tanh(self.spline.basis(t) @ self.u + self.c)).reshape(t.shape)


def quadrature(path: Toolpath, dt: float, total: float) -> tuple[np.ndarray, np.ndarray]:
    """Instants and weights of the solver's delivered-energy sum: Heun's two stages per step,
    each with the firing flag its stage sees (``StagePath``)."""
    steps = int(round(total / dt))
    first, second = StagePath(path, "start"), StagePath(path, "end")
    t, w = [], []
    for n in range(steps):
        for when, stage in ((n * dt, first), (n * dt + dt, second)):
            t.append(when)
            w.append(0.5 * dt * float(bool(stage.position(when)[2])))
    return np.asarray(t), np.asarray(w)


# -- SegNet with a differentiable power -------------------------------------------------


class DiffAgent(PkSegNetAgent):
    """The PkSegNet agent with the power a torch function: every segment's field is rebuilt from it."""

    def setup(self, post: FourierFilter) -> None:
        self.post = post
        calls = []

        def record(t):
            calls.append(np.asarray(t, dtype=float))
            return np.asarray(self.power(t), dtype=float)

        kind, theta, lit, _ = segments_at(self.path, self.path.duration + 1.0, self.samples, self.norm, record)
        on = [bool(self.path.on[0])] + [bool(self.path.on[k]) for k in range(1, len(self.path.on)) for _ in (0, 1)]
        if len(calls) != len(kind) or len(on) != len(kind):
            raise SystemExit("segment rows and power calls do not line up")
        instants = np.stack([np.broadcast_to(c, (self.samples,)) for c in calls])
        on = np.asarray(on, dtype=float)
        if not np.allclose(lit, on[:, None] * np.asarray(self.power(instants)), rtol=0, atol=1e-9):
            raise SystemExit("segment power rows are not on-flag x P(instants)")
        self.rows = (self._t(kind, torch.long), self._t(theta), instants, self._t(on),
                     self._t(heating_times(kind, theta, self.norm) / self.model.snapshot_dt))
        self.watts = None

    def set_power(self, watts) -> None:
        """Rebuild the finished segments' modes from ``watts`` (numpy instants -> torch W)."""
        kind, theta, instants, on, index = self.rows
        # cast, then scale: the order FastSegNetAgent's constructor rounds in (bit-identical on the base curve)
        p = (watts(instants) * on[:, None]).to(self.dtype) / self.max_power
        fields = [self._segment_fields(kind[i:i + 8], theta[i:i + 8], p[i:i + 8], index[i:i + 8])
                  for i in range(0, len(kind), 8)]
        self.modes = self._to_modes(torch.cat(fields))
        self.watts = watts

    def filtered(self, times: np.ndarray) -> torch.Tensor:
        """``[T, N]`` K through the depth filter, differentiable in the power."""
        return FourierFilter.__call__.__wrapped__(self.post, times, self._compute(times))

    def _compute(self, times: np.ndarray) -> torch.Tensor:
        """PkSegNetAgent._compute with the move in progress's power from ``self.watts``."""
        m, path = self.model, self.path
        finished = np.searchsorted(self.ends, times + TIME_TOLERANCE, side="right")
        sums, running, done, last = [], None, 0, None
        for t, f in zip(times, finished):
            if running is not None:
                running = running * self._decay(t - last)
            for n in range(done, int(f)):
                term = self._decay(max(t - self.ends[n], 0.0)) * self.modes[n]
                running = term if running is None else running + term
            done, last = int(f), t
            sums.append(running if running is not None else torch.zeros_like(self.spectrum))
        total = self._from_modes(torch.stack(sums))

        k = np.searchsorted(path.t_nodes, times - TIME_TOLERANCE, side="right") - 1
        live = (k >= 0) & (k < len(path.on))
        live &= np.where(live, path.t_nodes[np.clip(k + 1, 0, len(path.t_nodes) - 1)] > times + TIME_TOLERANCE, False)
        live &= np.where(live, path.t_nodes[np.clip(k, 0, len(path.t_nodes) - 1)] < times - TIME_TOLERANCE, False)
        if live.any():
            rows = np.flatnonzero(live)
            seg = k[rows]
            t0 = path.t_nodes[seg]
            tau = times[rows] - t0
            theta = self.theta_start[seg].copy()
            theta[:, 4] = path.speed[seg] * tau / self.norm.length_mm
            instants = t0[:, None] + tau[:, None] * np.linspace(0.0, 1.0, self.samples)[None]
            on = self._t(np.asarray(path.on[seg], dtype=float))
            p_t = (self.watts(instants) * on[:, None] / self.max_power).to(self.dtype)
            index = tau / m.snapshot_dt
            theta_t, index_t = self._t(theta), self._t(index)
            gamma, beta, branch = self._straight_codes(theta_t, p_t, index_t)
            for s in np.unique(seg):
                group = np.flatnonzero(seg == s)
                if self.features is None or self.features[0] != s:
                    kind_s = torch.tensor([STRAIGHT], device=self.device)
                    plane, depth = m.segcell.local_factors(kind_s, theta_t[group[:1]])
                    self.features = (int(s), (plane[0], depth))
                g = torch.as_tensor(group, device=self.device)
                field = self._trunk(self.features[1], gamma[g], beta[g], branch[g], theta_t[g])
                kind_g = torch.full((len(group),), STRAIGHT, device=self.device, dtype=torch.long)
                total = total.index_add(0, torch.as_tensor(rows[group], device=self.device),
                                        self._blend(field, kind_g, theta_t[g], p_t[g], index_t[g]))
        return m.temperature_offset + m.temperature_scale * total


def build(device: torch.device, base: PowerSchedule) -> DiffAgent:
    agent = build_blended(CHECKPOINTS / "segnet" / f"segnet-{TAG}.pt", CHECKPOINTS / "pksegnet" / f"pksegnet-{TAG}.pt",
                          RUN / "toolpath.json", base, device=device)
    agent.__class__ = DiffAgent
    for module in (agent.model, agent.patch_model):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    agent.setup(load_filter(CHECKPOINTS / "filters" / FILTER, device))
    return agent


# -- objectives --------------------------------------------------------------------------


def evaluate(agent: DiffAgent, times: np.ndarray, kind: str, backward: bool) -> dict:
    """J over every node and ``times``; with ``backward``, its gradient lands in the power's leaves.

    Two passes: the value first, off the graph, then chunk by chunk ``sum dJ/dT * T`` backward
    (dJ/dT is the soft-max's weights, or 1/count for the mean), so no more than one chunk's graph
    is held at a time."""
    chunks = [times[i:i + CHUNK] for i in range(0, len(times), CHUNK)]
    with torch.no_grad():
        lse, total, count, peak, per_time = [], 0.0, 0, -math.inf, []
        for ch in chunks:
            T = agent.filtered(ch).double()
            lse.append(torch.logsumexp(T.reshape(-1) / TAU, 0))
            total += float((T - heat_torch.T_AMB).sum())
            count += T.numel()
            peak = max(peak, float(T.max()))
            per_time += T.max(1).values.tolist()
        soft = float(TAU * torch.logsumexp(torch.stack(lse), 0))
        mean_rise = total / count
    if backward:
        for ch in chunks:
            T = agent.filtered(ch).double()
            weight = (torch.exp((T.detach() - soft) / TAU) if kind == "max"
                      else torch.full_like(T, 1.0 / count))
            (weight * T).sum().backward(retain_graph=True)
            del T, weight
    return {"J_max_soft_K": soft, "max_K": peak, "mean_rise_K": mean_rise,
            "J": soft if kind == "max" else mean_rise, "max_per_time_K": per_time}


def optimise(agent: DiffAgent, power: Power, times: np.ndarray, kind: str, iterations: int, lr: float) -> dict:
    opt = torch.optim.Adam([power.u], lr=lr)
    history, best = [], None
    started = time.perf_counter()
    for it in range(iterations + 1):
        opt.zero_grad(set_to_none=True)
        power.settle()
        agent.set_power(power)
        out = evaluate(agent, times, kind, backward=it < iterations)
        row = {"iteration": it, "J": out["J"], "max_K": out["max_K"], "mean_rise_K": out["mean_rise_K"],
               "seconds": time.perf_counter() - started}
        history.append(row)
        if best is None or out["J"] < best["J"]:
            best = {"J": out["J"], "iteration": it, "u": power.u.detach().clone(), "c": float(power.c.detach())}
        if it % 10 == 0 or it == iterations:
            print(f"[{kind}] it {it:3d}: J {out['J']:.3f} K, max {out['max_K']:.1f} K, mean rise "
                  f"{out['mean_rise_K']:.3f} K, {row['seconds']:.0f} s", flush=True)
        if it < iterations:
            opt.step()
        agent.modes = None
        torch.cuda.empty_cache()
    return {"history": history, "best": best, "seconds": time.perf_counter() - started}


# -- the solver --------------------------------------------------------------------------


def solve(config: dict, path: Toolpath, schedules: list, times: np.ndarray, device: torch.device) -> dict:
    """The solver for every schedule at once: the hottest node at every step, and at ``times``
    the soft maximum's pieces and the mean rise, as ``evaluate`` takes them."""
    dt = float(config["dt_s"])
    want = {int(round(t / dt)) for t in times}
    step_max, at = [], {}

    def sink(index: int, t: float, T) -> None:
        n = int(round(t / dt))
        step_max.append(T.reshape(T.shape[0], -1).amax(1))
        if n in want:
            flat = T.reshape(T.shape[0], -1)
            at[n] = (torch.logsumexp(flat / TAU, 1), (flat - heat_torch.T_AMB).sum(1), flat.amax(1))

    total_t = float(np.max(times))
    total_t = max(total_t, path.duration)
    solve_varP(schedules, path, config["domain_mm"], config["ele_size_mm"], dt, total_t, dt, config["material"],
               device, sink=sink, cuda_graph=device.type == "cuda")
    steps = torch.stack(step_max).cpu().numpy()  # [steps + 1, B]
    keys = sorted(at)
    lse = torch.stack([at[n][0] for n in keys])  # [T, B]
    rise = torch.stack([at[n][1] for n in keys])
    peak = torch.stack([at[n][2] for n in keys])
    out = []
    for b in range(len(schedules)):
        out.append({"J_max_soft_K": float(TAU * torch.logsumexp(lse[:, b], 0)),
                    "max_at_times_K": float(peak[:, b].max()), "max_every_step_K": float(steps[:, b].max()),
                    "rise_sum": float(rise[:, b].sum()), "max_per_time_K": peak[:, b].tolist(),
                    "step_max_K": steps[:, b].tolist()})
    return {"runs": out, "step_t": (np.arange(len(steps)) * dt).tolist(), "times": [n * dt for n in keys]}


def solver_timing(config: dict, path: Toolpath, schedule, device: torch.device) -> dict:
    """One plain corpus-style solve (0.1 s snapshots), timed, with and without the CUDA graph."""
    out = {}
    for graph in ((True, False) if device.type == "cuda" else (False,)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], float(config["dt_s"]),
                   path.duration, 0.1, config["material"], device, sink=lambda *a: None, cuda_graph=graph)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out["cuda_graph" if graph else "plain"] = time.perf_counter() - started
    return out


# -- figures ------------------------------------------------------------------------------


def shade_off(ax, path: Toolpath) -> None:
    for k, on in enumerate(path.on):
        if not on:
            ax.axvspan(path.t_nodes[k], path.t_nodes[k + 1], color="#e9e7e3", lw=0, zorder=0)


def plot(result: dict, path: Toolpath, base: PowerSchedule, best: FrozenPower, out: Path) -> None:
    t = np.linspace(0.0, path.duration, 2000)
    fig, ax = plt.subplots(figsize=(5.0, 4.0), layout="constrained")
    shade_off(ax, path)
    ax.axhline(100, color=INK, lw=0.6, ls=":")
    ax.axhline(250, color=INK, lw=0.6, ls=":")
    ax.plot(t, base(t), color=BASE, lw=1.6, label="base")
    ax.plot(t, best(t), color=BEST, lw=1.8, label="optimal (min J_max)")
    ax.set_xlim(0, path.duration)
    ax.set_ylim(90, 280)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("requested power P (W)")
    ax.text(0.01, 0.985, f"raster_s6; gray bands: laser off; dotted: 100 / 250 W bounds\n"
                         f"same delivered energy {result['E0_J']:.1f} J", transform=ax.transAxes, va="top",
            fontsize=7.5, color=INK)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.savefig(out / "power.png", dpi=300, facecolor="white")
    plt.close(fig)

    s = result["solver"]
    step_t = np.asarray(s["step_t"])
    times = np.asarray(result["times"])
    fig, ax = plt.subplots(figsize=(5.0, 4.0), layout="constrained")
    shade_off(ax, path)
    for key, colour, label in (("base", BASE, "base"), ("max", BEST, "optimal")):
        run = s["runs"][result["order"].index(key)]
        seg = result["segnet"][key]
        ax.plot(step_t, run["step_max_K"], color=colour, lw=1.2, label=f"{label}, solver")
        ax.plot(times, seg["max_per_time_K"], color=colour, lw=1.2, ls="--", label=f"{label}, SegNet")
    ax.set_xlim(0, path.duration)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("max over the plate of T (K)")
    ax.set_ylim(250, 2400)
    j = {k: s["runs"][result["order"].index(k)]["max_every_step_K"] for k in ("base", "max")}
    ax.text(0.01, 0.985, f"solver peak: base {j['base']:.0f} K, optimal {j['max']:.0f} K "
                         f"({j['max'] - j['base']:+.0f} K)\nsolid: solver every step; dashed: SegNet every 0.1 s",
            transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, ncol=2)
    fig.savefig(out / "tmax.png", dpi=300, facecolor="white")
    plt.close(fig)
    html(result, path, base, best, out)


def html(result: dict, path: Toolpath, base: PowerSchedule, best: FrozenPower, out: Path) -> None:
    import plotly.graph_objects as go

    shapes = [{"type": "rect", "xref": "x", "yref": "paper", "x0": path.t_nodes[k], "x1": path.t_nodes[k + 1],
               "y0": 0, "y1": 1, "fillcolor": "#e9e7e3", "line": {"width": 0}, "layer": "below"}
              for k, on in enumerate(path.on) if not on]
    t = np.linspace(0.0, path.duration, 2000)
    fig = go.Figure([go.Scatter(x=t, y=base(t), name="base", line={"color": BASE, "width": 2}),
                     go.Scatter(x=t, y=best(t), name="optimal (min J_max)", line={"color": BEST, "width": 2.5})])
    fig.update_layout(template="none", width=750, height=600, shapes=shapes, xaxis_title="t (s)",
                      yaxis={"title": "requested power P (W)", "range": [90, 260]},
                      title=f"raster_s6: base vs optimal P(t), same delivered energy {result['E0_J']:.1f} J "
                            "(gray: laser off)")
    fig.write_html(out / "power.html", include_plotlyjs="cdn")
    s = result["solver"]
    traces = []
    for key, colour, label in (("base", BASE, "base"), ("max", BEST, "optimal")):
        run = s["runs"][result["order"].index(key)]
        traces.append(go.Scatter(x=s["step_t"], y=run["step_max_K"], name=f"{label}, solver",
                                 line={"color": colour, "width": 1.5}))
        traces.append(go.Scatter(x=result["times"], y=result["segnet"][key]["max_per_time_K"], name=f"{label}, SegNet",
                                 line={"color": colour, "width": 1.5, "dash": "dash"}))
    fig = go.Figure(traces)
    fig.update_layout(template="none", width=750, height=600, shapes=shapes, xaxis_title="t (s)",
                      yaxis_title="max over the plate of T (K)",
                      title="raster_s6: hottest node over time (solver every step, SegNet every 0.1 s)")
    fig.write_html(out / "tmax.html", include_plotlyjs="cdn")


# -- main ----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iterations", type=int, default=150, help="Adam steps per objective (default: 150)")
    parser.add_argument("--lr", type=float, default=0.05, help="Adam step on the knot values (default: 0.05)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--plot-only", action="store_true", help="redraw the figures from inverse.json")
    args = parser.parse_args()
    device = resolve_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    config = json.loads((RUN / "config.json").read_text())
    path = Toolpath.load(RUN / "toolpath.json")
    base = PowerSchedule.from_dict(json.loads((RUN / "power.json").read_text()))
    nodes = int(np.prod([len(a) for a in heat_torch.make_grid(config["domain_mm"], float(config["ele_size_mm"]),
                                                               "cpu", torch.float64)]))
    rows = np.load(RUN / "data_varP.npy", mmap_mode="r")
    times = np.asarray(rows[::nodes, 3], dtype=float)
    dt = float(config["dt_s"])
    quad_t, quad_w = quadrature(path, dt, path.duration)
    E0 = float((quad_w * base(quad_t)).sum())
    knots = np.append(np.arange(0.0, path.duration - 1e-9, KNOT_DT), path.duration)
    spline = Spline(knots)
    # start from the base curve: its own tanh argument at the knots
    s_base = np.arctanh(np.clip((base(knots) - P_MID) / P_HALF, -0.999999, 0.999999))
    print(f"raster_s6: {len(times)} snapshots, {len(knots)} knots, E0 = {E0:.3f} J", flush=True)
    if args.plot_only:
        result = json.loads((OUT / "inverse.json").read_text(encoding="utf-8"))
        best = result["optimise"]["max"]
        plot(result, path, base, FrozenPower(spline, np.asarray(best["u"]), best["c"]), OUT)
        print(f"redrew {OUT}")
        return

    agent = build(device, base)
    result = {"run": str(RUN.relative_to(DATA)), "model": {"tag": TAG, "filter": FILTER},
              "parameterisation": f"P = {P_MID:g} + {P_HALF:g} tanh(s(t) + c), s a natural cubic spline, knots every "
                                  f"{KNOT_DT:g} s ({len(knots)}), c fixing the delivered energy",
              "energy": "sum_n dt/2 (P(t_n) on_n + P(t_n + dt) on'_n), the solver's Heun stages",
              "soft_max_tau_K": TAU, "knots_s": knots.tolist(), "E0_J": E0, "times": times.tolist(),
              "iterations": args.iterations, "lr": args.lr, "segnet": {}, "optimise": {}}

    # SegNet on the base curve itself
    started = time.perf_counter()
    with torch.no_grad():
        agent.set_power(lambda t: torch.as_tensor(base(t), device=device, dtype=torch.float64))
        result["segnet"]["base"] = evaluate(agent, times, "max", backward=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    result["segnet_forward_s"] = time.perf_counter() - started

    best = {}
    for kind in ("max", "sum"):
        u = torch.tensor(s_base, device=device, dtype=torch.float64, requires_grad=True)
        power = Power(spline, u, quad_t, quad_w, E0)
        with torch.no_grad():
            power.settle()
            agent.set_power(power)
            start = evaluate(agent, times, kind, backward=False)
        run = optimise(agent, power, times, kind, args.iterations, args.lr)
        frozen = FrozenPower(spline, run["best"]["u"].cpu().numpy(), run["best"]["c"])
        with torch.no_grad():
            agent.set_power(lambda t, f=frozen: torch.as_tensor(f(t), device=device, dtype=torch.float64))
            result["segnet"][kind] = evaluate(agent, times, "max", backward=False)
        energy = float((quad_w * frozen(quad_t)).sum())
        result["optimise"][kind] = {"start": {k: v for k, v in start.items() if k != "max_per_time_K"},
                                    "best_iteration": run["best"]["iteration"], "seconds": run["seconds"],
                                    "seconds_per_iteration": run["seconds"] / (args.iterations + 1),
                                    "u": frozen.u.tolist(), "c": frozen.c, "energy_J": energy,
                                    "P_range_W": [float(frozen(quad_t).min()), float(frozen(quad_t).max())],
                                    "history": run["history"]}
        best[kind] = frozen
        print(f"[{kind}] best iteration {run['best']['iteration']}, {run['seconds']:.0f} s, energy {energy:.3f} J "
              f"(E0 {E0:.3f})", flush=True)

    # the solver: base and both optima in one batch
    order = ["base", "max", "sum"]
    started = time.perf_counter()
    result["solver"] = solve(config, path, [base, best["max"], best["sum"]], times, device)
    result["solver_batch_s"] = time.perf_counter() - started
    result["order"] = order
    result["solver_timing_s"] = solver_timing(config, path, base, device)
    runs = result["solver"]["runs"]
    for b, key in enumerate(order):
        runs[b]["mean_rise_K"] = runs[b].pop("rise_sum") / (len(times) * nodes)
    for key in order:
        seg, sol = result["segnet"][key], runs[order.index(key)]
        print(f"[{key}] SegNet: J_max {seg['J_max_soft_K']:.2f}, max {seg['max_K']:.2f}, mean rise "
              f"{seg['mean_rise_K']:.4f} | solver: J_max {sol['J_max_soft_K']:.2f}, max at snapshots "
              f"{sol['max_at_times_K']:.2f}, every step {sol['max_every_step_K']:.2f}, mean rise {sol['mean_rise_K']:.4f}",
              flush=True)
    (OUT / "inverse.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    plot(result, path, base, best["max"], OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
