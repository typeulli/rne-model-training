"""Make the discrete gaussian basis's radiation shape and every snapshot's physics weights (``--weier-basis``).

A discrete gaussian SegCell (``--weier J --weier-basis``, :mod:`models._segweier`)
reads a lit straight move out on the solver's own Green function: per whole-step
age bin one kernel of the laser and one of the top face's radiation. This makes
what it needs from the corpus, by stepping every run again exactly as the solver
did -- a batch of runs at once, each row its own beam (:func:`models._heatgraph.rhs_temperature`)
-- and checking the fields it steps to against the stored ones bit for bit
(``data_varP.npy``; the float32 ``data_varP_early.npz`` and ``data_varP_offgrid.npz``
to float32).

1. The shape. Every Heun stage's radiative source ``Q_rad / rho c_p`` on the top face
   (from ``T^n`` in the first stage, the predictor in the second) of every
   ``--shape-every``-th run is moved to its beam by a Fourier shift, turned into the
   heading's frame (``--along`` behind to ahead, ``--across`` either side, mm) and
   pooled into one Gram matrix. Its leading eigenvector, scaled to unit integral, is
   the shape; its best ``--terms`` separable terms ``sum_l u_l(along) v_l(across)`` are
   kept, upsampled ``--fine`` times by a cubic spline for reading between nodes.
   -> ``weier_basis_shape.npz`` beside the runs.
2. The targets. Every stage of every run is projected on that shape at its own beam
   (trapezoidal weights in the plane), the amplitude ``c`` a model of the radiation as
   ``c(t)`` times the shape needs. Each snapshot's weights are the stages' sums over
   each bin of age, ``dt / 2`` each: ``w^L*`` of ``eta P / rho c_p``, ``w^R*`` of ``c``.
   With them go each bin's horizon energies (:class:`models._segweier.DiscreteHorizonEnergy`).
   -> each run's ``data_varP_weier_basis.npz``:

``times``            ``[T]`` s, increasing, every snapshot after 0 of every kind
``laser``            ``[T, J]`` ``w^L*``, K mm^3
``radiation``        ``[T, J]`` ``w^R*``, K mm^3 (negative: the face loses heat)
``kappa``            ``[T, 2J]`` horizon energies, the laser's then the radiation's, mm^-3
``stage_laser``      ``[steps, 2]`` ``eta P / rho c_p`` of each step's two stages, K mm^3/s (0 dark)
``stage_radiation``  ``[steps, 2]`` ``c`` of each step's two stages, K mm^3/s
``config``           JSON: the architecture's ``weier`` entry and the horizon, which the
                     trainer checks against its own before it reads the weights

The weights are physics, not a fit, so the fields they make are the check of the
basis itself: ``figures/eval/weier/fit_report_basis.json`` holds, as
``make_weier_targets.py``'s report does, how well ``sum_j (G^L_j w^L*_j + G^R_j
w^R*_j)`` reproduces the stored fields (``physics``), the laser's kernels alone
(``laser_only``), and the field a trainer's SegCell starts from (``initial``: ``W q``
from the 17 power samples, the radiation at each bin's mean ratio over every run).

    python scripts/make_weier_basis.py --bins 32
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

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from dataset import DATA_ROOT, MM
from make_varP_dataset import StagePath, heat_torch  # this script's neighbour
from make_weier_targets import EXTRA_FILES, HEATING_BANDS, add, empty, eval_horizon, snapshots, summary
from models._heatgraph import rhs_temperature
from models._pathdon import Toolpath
from models._segweier import (
    BASIS_TARGET_FILE,
    SHAPE_FILE,
    DiscreteHorizonEnergy,
    _discrete_tables,
    discrete_config,
    expand_discrete,
    factors,
    load_shape,
    radiation_profiles,
    reached,
    source_weights,
    weight_unit,
)
from models._varpower import PowerSchedule
from models.sdon.model import AMBIENT_TEMPERATURE
from models.sdon.segments import STRAIGHT, Normalisation, segments_at
from utils import DEFAULT_FIGURES_DIR, resolve_device

# The Fourier shift's padded plane, nodes, and where in it the beam is moved to, mm.
PAD = 256
ANCHOR_MM = 32.0
FIELDS = ("physics", "laser_only", "initial")


class Corpus:
    """The runs' constants, the solver's grid and the batched re-step."""

    def __init__(self, runs: list[Path], device: torch.device) -> None:
        self.runs = runs
        self.config = json.loads((runs[0] / "config.json").read_text())
        material = self.config["material"]
        self.material = material
        self.rho_cp = material["rho_g_mm3"] * material["Cp_J_gK"]
        self.alpha = material["k_W_mmK"] / self.rho_cp
        self.dt = float(self.config["dt_s"])
        self.ele = float(self.config["ele_size_mm"])
        self.device = device
        x, y, z = heat_torch.make_grid(self.config["domain_mm"], self.ele, device, torch.float64)
        self.shape = (len(x), len(y), len(z))
        self.xg, self.yg = x.view(-1, 1), y.view(1, -1)
        self.scale = 2.0 * material["eta"] / (math.pi * heat_torch.R_BEAM**2)
        self.trapezoid = []
        for count in self.shape[:2]:
            w = torch.ones(count, device=device, dtype=torch.float64)
            w[0] = w[-1] = 0.5
            self.trapezoid.append(w)

    def plan(self, batch: list[Path]) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """``(beam [steps, 2, 2, B] mm, power [steps, 2, B] W, steps per row)``: each step's two stages, as the solver finds them.

        ``power`` is 0 where a stage does not fire, and past a row's end.
        """
        paths = [Toolpath.load(run / "toolpath.json") for run in batch]
        schedules = [PowerSchedule.from_dict(json.loads((run / "power.json").read_text())) for run in batch]
        steps = [int(round(json.loads((run / "config.json").read_text())["total_t_s"] / self.dt))
                 for run in batch]
        beam = np.zeros((max(steps), 2, 2, len(batch)))
        power = np.zeros((max(steps), 2, len(batch)))
        for b, (path, schedule) in enumerate(zip(paths, schedules)):
            first, second = StagePath(path, "start"), StagePath(path, "end")
            for n in range(steps[b]):
                t = n * self.dt
                for j, (when, stage) in enumerate(((t, first), (t + self.dt, second))):
                    beam_x, beam_y, firing = stage.position(when)
                    beam[n, j, :, b] = float(beam_x), float(beam_y)
                    power[n, j, b] = float(schedule(when)) if firing else 0.0
        return beam, power, steps

    def solve(self, batch: list[Path], on_stages, on_step) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Step every run of ``batch`` at once, as ``make_varP_dataset.solve_varP`` does each.

        ``on_stages(n, T, T_pred, beam)`` sees each step's two stage inputs, ``on_step(n + 1,
        T)`` the field after it. Returns :meth:`plan`'s arrays.
        """
        beam_np, power_np, steps = self.plan(batch)
        rows = len(batch)
        beam = torch.as_tensor(beam_np, device=self.device)
        amp = self.scale * torch.as_tensor(power_np, device=self.device)
        m = self.material
        T = torch.full((rows, *self.shape), heat_torch.T_AMB, device=self.device, dtype=torch.float64)
        for n in range(max(steps)):
            (x1, y1), (x2, y2) = (beam[n, j].view(2, rows, 1, 1) for j in range(2))
            k1 = rhs_temperature(T, self.xg, self.yg, x1, y1, amp[n, 0].view(rows, 1, 1), self.alpha,
                                 m["k_W_mmK"], m["h_W_mm2K"], m["eta"], m["emissivity"],
                                 self.ele, self.ele, self.ele)
            T_pred = T + self.dt * k1
            T_pred[:, :, :, 0] = heat_torch.T_AMB
            k2 = rhs_temperature(T_pred, self.xg, self.yg, x2, y2, amp[n, 1].view(rows, 1, 1), self.alpha,
                                 m["k_W_mmK"], m["h_W_mm2K"], m["eta"], m["emissivity"],
                                 self.ele, self.ele, self.ele)
            on_stages(n, T, T_pred, beam[n])
            T = T + 0.5 * self.dt * (k1 + k2)
            T[:, :, :, 0] = heat_torch.T_AMB
            on_step(n + 1, T)
        return beam_np, power_np, steps

    def radiation(self, T: torch.Tensor) -> torch.Tensor:
        """``[B, nx, ny]`` K mm/s: the top face's ``Q_rad / rho c_p``, the solver's radiative flux."""
        top = T[:, :, :, -1]
        return -heat_torch.RBOLTZ * self.material["emissivity"] * (top**4 - heat_torch.T_AMB**4) / self.rho_cp


def heading(run: Path, samples: int, norm: Normalisation, max_power: float) -> tuple[float, float]:
    """The run's one straight move's heading, as ``theta`` gives it."""
    path = Toolpath.load(run / "toolpath.json")
    schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
    _, theta, _, _ = segments_at(path, 0.5 * path.duration, samples, norm, schedule)
    return float(theta[0][2]), float(theta[0][3])


def frame_indices(direction: tuple[float, float], along: np.ndarray, across: np.ndarray, half: int,
                  ele: float) -> tuple[np.ndarray, np.ndarray]:
    """``(ix, iy) [A, C]``: where in the beam-centred plate square (``2 half + 1`` nodes a side) each
    heading-frame window node is, the heading read as the nearest axis."""
    hx, hy = direction
    a, c = np.meshgrid(along, across, indexing="ij")
    # Along +-x: dx = s a, dy = s c. Along +-y: dx = -s c, dy = s a (as models._segweier reads it).
    if abs(hx) >= abs(hy):
        s = math.copysign(1.0, hx)
        dx, dy = s * a, s * c
    else:
        s = math.copysign(1.0, hy)
        dx, dy = -s * c, s * a
    return (np.rint(dx / ele).astype(int) + half, np.rint(dy / ele).astype(int) + half)


def build_shape(corpus: Corpus, runs: list[Path], directions: dict, args) -> dict:
    """Pass 1: the pooled beam-frame Gram of the top face's radiation over ``runs``, and its shape."""
    ele = corpus.ele
    along = np.arange(round(args.along[0] / ele), round(args.along[1] / ele) + 1) * ele
    across = np.arange(-round(args.across / ele), round(args.across / ele) + 1) * ele
    half = int(round(max(abs(args.along[0]), abs(args.along[1]), args.across) / ele))
    size = len(along) * len(across)
    gram = torch.zeros(size, size, device=corpus.device, dtype=torch.float64)
    nx, ny, _ = corpus.shape
    wave = 2 * math.pi * torch.fft.fftfreq(PAD, d=ele, dtype=torch.float64, device=corpus.device)
    anchor = int(round(ANCHOR_MM / ele))
    stages = 0
    started = time.time()
    for start in range(0, len(runs), args.batch):
        batch = runs[start:start + args.batch]
        index = [frame_indices(directions[run.name], along, across, half, ele) for run in batch]
        ix = torch.as_tensor(np.stack([i for i, _ in index]), device=corpus.device)
        iy = torch.as_tensor(np.stack([j for _, j in index]), device=corpus.device)
        rows = torch.arange(len(batch), device=corpus.device)[:, None, None]
        steps_of = torch.as_tensor([int(round(json.loads((run / "config.json").read_text())["total_t_s"]
                                              / corpus.dt)) for run in batch], device=corpus.device)

        def on_stages(n, T, T_pred, beam):
            nonlocal stages
            alive = (n < steps_of).to(torch.float64)[:, None]
            for j, field in ((0, T), (1, T_pred)):
                plane = torch.zeros(len(batch), PAD, PAD, device=corpus.device, dtype=torch.float64)
                plane[:, :nx, :ny] = corpus.radiation(field)
                shift = beam[j].T - ANCHOR_MM  # [B, 2]: the beam goes to the anchor
                angle = wave[None, :, None] * shift[:, 0, None, None] + wave[None, None, :] * shift[:, 1, None, None]
                # Not exp(1j * angle): torch compiles complex exp at run time (NVRTC), which fails on a
                # GPU newer than its NVRTC; polar is prebuilt, and the same to the bit.
                phase = torch.polar(torch.ones_like(angle), angle)
                moved = torch.fft.ifft2(torch.fft.fft2(plane) * phase).real
                square = moved[:, anchor - half:anchor + half + 1, anchor - half:anchor + half + 1]
                window = square[rows, ix, iy].reshape(len(batch), -1) * alive
                gram.addmm_(window.T, window)
            stages += 2 * int(alive.sum())

        corpus.solve(batch, on_stages, lambda n, T: None)
        print(f"[shape] {min(start + args.batch, len(runs))}/{len(runs)} runs  ({time.time() - started:.0f} s)")

    eigenvalues, vectors = torch.linalg.eigh(gram)
    eigenvalues, vectors = eigenvalues.flip(0), vectors.flip(1)
    shape = vectors[:, 0].reshape(len(along), len(across)).cpu().numpy()
    shape /= shape.sum() * ele**2  # unit integral, mm^-2
    u, s, vt = np.linalg.svd(shape)
    terms = args.terms
    profile_along = (u[:, :terms] * np.sqrt(s[:terms])).T  # mm^-1
    profile_across = (vt[:terms] * np.sqrt(s[:terms])[:, None])  # mm^-1
    for l in range(terms):
        if profile_along[l, np.argmax(np.abs(profile_along[l]))] < 0:
            profile_along[l] *= -1.0
            profile_across[l] *= -1.0
    fine = ele / args.fine
    fine_along = np.linspace(along[0], along[-1], (len(along) - 1) * args.fine + 1)
    fine_across = np.linspace(across[0], across[-1], (len(across) - 1) * args.fine + 1)
    up_along = np.stack([CubicSpline(along, p, bc_type="natural")(fine_along) for p in profile_along])
    up_across = np.stack([CubicSpline(across, p, bc_type="natural")(fine_across) for p in profile_across])
    total = float(eigenvalues.clamp_min(0).sum())
    leading = (eigenvalues[:10] / total).cpu().numpy()
    separable = np.cumsum(s**2) / np.sum(s**2)
    info = {
        "runs": [run.name for run in runs],
        "stages": stages,
        "window_mm": {"along": [float(along[0]), float(along[-1])], "across": [float(across[0]),
                                                                              float(across[-1])]},
        "energy_leading": leading.tolist(),
        "separable_energy": separable[:6].tolist(),
        "terms": terms,
        "fine": args.fine,
    }
    file = args.data_dir / SHAPE_FILE
    np.savez(file, along=up_along * 1e3, across=up_across * 1e3, fine=fine * MM,
             along_start=float(along[0]) * MM, across_start=float(across[0]) * MM,
             shape=shape * 1e6, coarse_along=profile_along * 1e3, coarse_across=profile_across * 1e3,
             config=np.array(json.dumps(info)))
    print(f"[shape] {stages} stages from {len(runs)} runs: the leading eigenvector holds "
          f"{leading[0]:.5f} of the pooled energy (next {leading[1]:.2e}); {terms} separable terms "
          f"hold {separable[terms - 1]:.6f} of it  -> {file}")
    return info


def snapshot_times(run: Path) -> np.ndarray:
    """Every snapshot time after 0 of ``run``, increasing, as ``make_weier_targets.snapshots`` orders them."""
    data = np.load(run / "data_varP.npy", mmap_mode="r")
    # A block of rows per snapshot: one row of each block is read, not the whole column.
    times = [np.asarray(data[:: len(data) // int(json.loads((run / "config.json").read_text())["grid"]["nt"]), 3])]
    for file, _ in EXTRA_FILES:
        if (run / file).exists():
            times.append(np.load(run / file)["times"])
    times = np.concatenate(times)
    times = times[np.argsort(times, kind="stable")]
    return times[times > 0]


def binned(values: np.ndarray, snapshot: int, ages: np.ndarray, dt: float) -> np.ndarray:
    """``[J]``: ``dt / 2`` times the sum over each bin of ``values [steps, 2]``'s stages before step ``snapshot``.

    Step ``m``'s first stage is ``snapshot - m`` steps old, its second ``snapshot - m - 1``;
    the last bin runs on.
    """
    m = np.arange(snapshot)
    count = len(ages) - 1
    first = np.clip(np.searchsorted(ages, snapshot - m, side="right") - 1, 0, count - 1)
    second = np.clip(np.searchsorted(ages, snapshot - m - 1, side="right") - 1, 0, count - 1)
    return 0.5 * dt * (np.bincount(first, values[:snapshot, 0], count)
                       + np.bincount(second, values[:snapshot, 1], count))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "train_seg_varP_snap0.1")
    parser.add_argument("--bins", type=int, default=32, help="J, the number of age bins")
    parser.add_argument("--horizon", type=float, default=None,
                        help="H in s (default: the evaluation paths' mean time after a lit move)")
    parser.add_argument("--max-power", type=float, default=250.0,
                        help="p = P / this, as the trainer's --max-power")
    parser.add_argument("--max-speed", type=float, default=30.0,
                        help="speed normalisation, as the trainer's --max-speed")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="NP, as the trainer's: the power is read at NP + 1 instants")
    parser.add_argument("--shape-every", type=int, default=4,
                        help="the shape is pooled over every this-many-th run (default: a quarter)")
    parser.add_argument("--along", type=float, nargs=2, default=[-14.0, 4.0],
                        help="the shape's window along the heading, behind to ahead of the beam, mm")
    parser.add_argument("--across", type=float, default=5.0, help="its half-width across, mm")
    parser.add_argument("--terms", type=int, default=2, help="separable terms the shape is kept as")
    parser.add_argument("--fine", type=int, default=8, help="the profiles' upsampling factor")
    parser.add_argument("--keep-shape", action="store_true",
                        help=f"reuse the {SHAPE_FILE} already there instead of pooling it again")
    parser.add_argument("--near", type=float, default=2.75,
                        help="the report's near-beam radius, mm (the base's INNER)")
    parser.add_argument("--rim", type=float, default=1.0,
                        help="the report's rim: nodes within this of the plate's sides, mm")
    parser.add_argument("--batch", type=int, default=32, help="runs stepped at once")
    parser.add_argument("--chunk", type=int, default=4, help="snapshots reported at once")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="only these runs' targets (default: all; the shape always pools the corpus's)")
    parser.add_argument("--out", type=Path,
                        default=DEFAULT_FIGURES_DIR / "eval" / "weier" / "fit_report_basis.json")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    dtype = torch.float64
    runs = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())
    if not (runs[0] / "power.json").exists():
        raise SystemExit(f"{args.data_dir} is not a varying-power corpus (no power.json)")
    corpus = Corpus(runs, device)
    config = corpus.config
    domain = config["domain_mm"]
    norm = Normalisation(centre_mm=(domain[0] / 2, domain[1] / 2),
                         half_mm=(domain[0] / 2, domain[1] / 2),
                         length_mm=float(max(domain[0], domain[1])), max_speed=args.max_speed)
    samples = args.np_ + 1
    directions = {run.name: heading(run, samples, norm, args.max_power) for run in runs}
    off_axis = [name for name, (hx, hy) in directions.items() if min(abs(hx), abs(hy)) > 1e-6]
    if off_axis:
        print(f"[warn] {len(off_axis)} runs head off the axes, read as the nearest: {off_axis[:5]}")

    # 1. The shape.
    started = time.time()
    if args.keep_shape:
        shape_info = json.loads(str(np.load(args.data_dir / SHAPE_FILE)["config"]))
        print(f"[shape] kept {args.data_dir / SHAPE_FILE}")
    else:
        shape_info = build_shape(corpus, runs[::args.shape_every], directions, args)
    shape_seconds = time.time() - started

    # The constants as the trainer reads them (make_weier_targets.py's).
    material = config["material"]
    diffusivity = material["k_W_mmK"] / (material["rho_g_mm3"] * material["Cp_J_gK"]) * MM**2
    snap_dt = float(config["snap_dt_s"])
    steps = max(int(json.loads((run / "config.json").read_text())["grid"]["nt"]) for run in runs)
    weier = discrete_config(args.bins, config, diffusivity, (steps - 1) * snap_dt, args.max_power,
                            load_shape(args.data_dir / SHAPE_FILE))
    horizon = args.horizon if args.horizon is not None else eval_horizon()
    settings = {"weier": weier, "horizon": horizon}
    if args.runs:
        runs = [run for run in runs if run.name in set(args.runs)]
    ages = np.asarray(weier["ages"])
    tables = _discrete_tables(weier, device, dtype)
    wx, wy = corpus.trapezoid
    print(f"[setup] {len(runs)} runs under {args.data_dir}; J={args.bins} bins, ages {weier['ages'][1]} .. "
          f"{weier['ages'][-1]} steps; H={horizon:.3f} s; device={device}")

    # 2. Every stage's amplitudes, and the bit-for-bit check of the re-step.
    stage = {}
    check = {"grid_max_K": 0.0, "grid_snapshots": 0, "float32_mismatched": 0, "float32_snapshots": 0}
    started = time.time()
    for start in range(0, len(runs), args.batch):
        batch = runs[start:start + args.batch]
        rows = len(batch)
        hx = torch.as_tensor([directions[run.name][0] for run in batch], device=device, dtype=dtype)
        hy = torch.as_tensor([directions[run.name][1] for run in batch], device=device, dtype=dtype)
        amplitude = torch.zeros(max(int(round(json.loads((run / "config.json").read_text())["total_t_s"]
                                               / corpus.dt)) for run in batch), 2, rows,
                                device=device, dtype=dtype)
        # Each stored snapshot by its step: (row, how to read it, kind), the 0.1 s ones read
        # off the memory-mapped file only when their step comes.
        stored = {}
        nodes = int(np.prod(corpus.shape))
        for b, run in enumerate(batch):
            data = np.load(run / "data_varP.npy", mmap_mode="r")
            for i, t in enumerate(np.asarray(data[::nodes, 3])):
                if t > 0:
                    stored.setdefault(int(round(t / corpus.dt)), []).append(
                        (b, lambda data=data, i=i: np.asarray(data[i * nodes:(i + 1) * nodes, 5]), "grid"))
            for file, _ in EXTRA_FILES:
                if (run / file).exists():
                    extra = np.load(run / file)
                    for t, field in zip(extra["times"], extra["T"]):
                        stored.setdefault(int(round(t / corpus.dt)), []).append(
                            (b, lambda field=field: field, "float32"))

        def on_stages(n, T, T_pred, beam):
            for j, field in ((0, T), (1, T_pred)):
                source = corpus.radiation(field)
                px, py = radiation_profiles(weier, tables, hx, hy, beam[j, 0][:, None], beam[j, 1][:, None])
                px, py = px[:, 0], py[:, 0]  # [B, L, n]
                inner = torch.einsum("blx,bxy,bly->b", px * wx, source, py * wy)
                norm2 = (torch.einsum("blx,bmx->blm", px * wx, px)
                         * torch.einsum("bly,bmy->blm", py * wy, py)).sum((1, 2))
                amplitude[n, j] = inner / norm2

        def on_step(n, T):
            for b, read, kind in stored.get(n, ()):
                solved, field = T[b].reshape(-1), read()
                if kind == "grid":
                    diff = float((solved - torch.as_tensor(field, device=device)).abs().max())
                    check["grid_max_K"] = max(check["grid_max_K"], diff)
                    check["grid_snapshots"] += 1
                else:
                    same = torch.equal(solved.float(), torch.as_tensor(field, device=device))
                    check["float32_mismatched"] += 0 if same else 1
                    check["float32_snapshots"] += 1

        _, power, run_steps = corpus.solve(batch, on_stages, on_step)
        amplitude = amplitude.cpu().numpy()
        for b, run in enumerate(batch):
            n = run_steps[b]
            stage[run.name] = (material["eta"] * power[:n, :, b] / corpus.rho_cp, amplitude[:n, :, b])
        print(f"[stages] {min(start + args.batch, len(runs))}/{len(runs)} runs  "
              f"({time.time() - started:.0f} s)  re-step vs stored: grid max |diff| "
              f"{check['grid_max_K']:.1e} K over {check['grid_snapshots']}, float32 mismatched "
              f"{check['float32_mismatched']} of {check['float32_snapshots']}")
    stage_seconds = time.time() - started
    if check["grid_max_K"] != 0.0 or check["float32_mismatched"]:
        print("[warn] the re-step is not the stored data bit for bit")

    # 3. The weights per snapshot, and each bin's mean ratio for the report's starting field.
    targets = {}
    for run in runs:
        times = snapshot_times(run)
        laser_rate, radiation_rate = stage[run.name]
        snaps = [int(round(t / corpus.dt)) for t in times]
        targets[run.name] = (times, np.stack([binned(laser_rate, n, ages, corpus.dt) for n in snaps]),
                             np.stack([binned(radiation_rate, n, ages, corpus.dt) for n in snaps]))
    laser_sum = sum(t[1].sum(0) for t in targets.values())
    radiation_sum = sum(t[2].sum(0) for t in targets.values())
    ratio = np.where(laser_sum > 0, radiation_sum / np.where(laser_sum > 0, laser_sum, 1.0), 0.0)
    ratio_t = torch.as_tensor(ratio, device=device, dtype=dtype)

    # 4. Horizon energies, the files and the report.
    shape = corpus.shape
    nodes = int(np.prod(shape))
    spacing = corpus.ele
    grid_x = torch.arange(shape[0], device=device, dtype=dtype) * spacing
    grid_y = torch.arange(shape[1], device=device, dtype=dtype) * spacing
    depth = (shape[2] - 1 - torch.arange(shape[2], device=device, dtype=dtype)) * spacing
    energy_of = DiscreteHorizonEnergy(weier, horizon, dtype, device)
    unit = weight_unit(weier, device, dtype)
    width, height = domain[0], domain[1]
    edge = torch.minimum(torch.minimum(grid_x[:, None], width - grid_x[:, None]),
                         torch.minimum(grid_y[None, :], height - grid_y[None, :]))
    rim_plane = edge < args.rim
    overall = {name: empty() for name in FIELDS}
    by_kind = {name: {kind: empty() for kind in ("early", "grid", "offgrid")} for name in FIELDS}
    by_heating = {name: {f"{lo:g}-{hi:g}s": empty() for lo, hi in HEATING_BANDS} for name in FIELDS}
    report_runs, worst = {}, []
    q_error = q_total = 0.0
    started = time.time()
    for number, run in enumerate(runs):
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        times, fields, kinds, _ = snapshots(run, nodes)
        keep = times > 0
        times, fields = times[keep], fields[keep]
        kinds = [k for k, kept in zip(kinds, keep) if kept]
        binned_times, laser_all, radiation_all = targets[run.name]
        if not np.array_equal(binned_times, times):
            raise SystemExit(f"{run.name}: snapshot times disagree between the passes")
        theta_rows, power_rows = [], []
        for t in times:
            kind, theta, lit, _ = segments_at(path, float(t), samples, norm, schedule)
            if len(kind) != 1 or kind[0] != STRAIGHT:
                raise SystemExit(f"{run.name} at {t} s is not one straight segment")
            theta_rows.append(theta[0])
            power_rows.append(lit[0] / args.max_power)
        theta_all = torch.as_tensor(np.stack(theta_rows), device=device, dtype=dtype)
        power_all = torch.as_tensor(np.stack(power_rows), device=device, dtype=dtype)
        kappa_out, run_total = [], {name: empty() for name in FIELDS}
        for start in range(0, len(times), args.chunk):
            part = slice(start, start + args.chunk)
            theta, power = theta_all[part], power_all[part]
            kind = torch.full((theta.size(0),), STRAIGHT, device=device, dtype=torch.long)
            rise = torch.as_tensor(fields[part], device=device, dtype=dtype) - AMBIENT_TEMPERATURE
            pieces = factors(kind, theta, norm.as_dict(), grid_x[None], grid_y[None], depth, weier)
            kappa_out.append(energy_of(*pieces).cpu().numpy())
            laser = torch.as_tensor(laser_all[part], device=device, dtype=dtype)
            radiation = torch.as_tensor(radiation_all[part], device=device, dtype=dtype)
            tau = theta[:, 4] * norm.length_mm / (theta[:, 5] * norm.max_speed)
            free = unit * source_weights(power, tau, weier)
            q_error += float((free - laser).abs().sum())
            q_total += float(laser.sum())
            weights = torch.stack([torch.cat([laser, radiation], 1),
                                   torch.cat([laser, torch.zeros_like(radiation)], 1),
                                   torch.cat([free, free * ratio_t], 1)], 2)  # [B, 2J, 3]
            made = expand_discrete(*pieces) @ weights  # [B, N, 3]
            has_heat = reached(kind, theta, norm.as_dict(), weier)

            (cx, cy), (hx_, hy_) = norm.centre_mm, norm.half_mm
            beam_x = theta[:, 0] * hx_ + cx + theta[:, 2] * theta[:, 4] * norm.length_mm
            beam_y = theta[:, 1] * hy_ + cy + theta[:, 3] * theta[:, 4] * norm.length_mm
            distance = torch.hypot(grid_x[None, :, None] - beam_x[:, None, None],
                                   grid_y[None, None, :] - beam_y[:, None, None])
            near = (distance < args.near)[..., None].expand(-1, -1, -1, shape[2]).reshape(len(theta), -1)
            rim = (rim_plane[None] & (distance >= args.near))[..., None].expand(
                -1, -1, -1, shape[2]).reshape(len(theta), -1)
            for f, name in enumerate(FIELDS):
                square = (rise - made[:, :, f]).pow(2)
                wanted = weights[:, :, f]
                for i in range(theta.size(0)):
                    row = {
                        "sse": float(square[i].sum()), "nodes": float(nodes),
                        "sse_near": float(square[i][near[i]].sum()), "nodes_near": float(near[i].sum()),
                        "sse_far": float(square[i][~near[i]].sum()), "nodes_far": float((~near[i]).sum()),
                        "sse_rim": float(square[i][rim[i]].sum()), "nodes_rim": float(rim[i].sum()),
                        "energy": float(rise[i].pow(2).sum()),
                        "negative": float((wanted[i, : args.bins][has_heat[i]] < 0).sum()),
                        "bins": float(has_heat[i].sum()),
                        "fitted_heat": float(wanted[i].sum()), "free_heat": float(free[i].sum()),
                        "max": float((rise[i] - made[i, :, f]).abs().max()),
                    }
                    t, kind_name = float(times[start + i]), kinds[start + i]
                    add(run_total[name], row); add(overall[name], row); add(by_kind[name][kind_name], row)
                    for lo, hi in HEATING_BANDS:
                        if lo <= float(tau[i]) < hi:
                            add(by_heating[name][f"{lo:g}-{hi:g}s"], row)
                    if name == "physics":
                        one = empty(); add(one, row)
                        worst.append({"run": run.name, "time": t, "kind": kind_name,
                                      "heating_time": float(tau[i]), **summary(one)})

        laser_rate, radiation_rate = stage[run.name]
        np.savez(run / BASIS_TARGET_FILE, times=times, laser=laser_all, radiation=radiation_all,
                 kappa=np.concatenate(kappa_out), stage_laser=laser_rate, stage_radiation=radiation_rate,
                 config=np.array(json.dumps(settings)))
        report_runs[run.name] = {name: summary(total) for name, total in run_total.items()}
        s, l = report_runs[run.name]["physics"], report_runs[run.name]["laser_only"]
        print(f"[{number + 1:3d}/{len(runs)}] {run.name}  {len(times):2d} snapshots  physics RMSE "
              f"{s['rmse']:6.4f} K (near {s['rmse_near']:6.4f}, far {s['rmse_far']:6.4f}, rim "
              f"{s['rmse_rim']:6.4f})  max {s['max']:6.3f} K | laser only {l['rmse']:6.4f} K  "
              f"({time.time() - started:.0f} s)")

    worst.sort(key=lambda row: row["rmse"], reverse=True)
    report = {
        "settings": settings,
        "data_dir": str(args.data_dir),
        "near_mm": args.near,
        "rim_mm": args.rim,
        "shape": shape_info,
        "re_step_check": check,
        "radiation_ratio_all_runs": ratio.tolist(),
        "free_vs_laser_relative_l1": q_error / q_total if q_total else float("nan"),
        "seconds": {"shape": shape_seconds, "stages": stage_seconds, "report": time.time() - started},
        **{name: {"overall": summary(overall[name]),
                  "by_kind": {kind: summary(total) for kind, total in by_kind[name].items()
                              if total["snapshots"]},
                  "by_heating_time": {band: summary(total) for band, total in by_heating[name].items()
                                      if total["snapshots"]}}
           for name in FIELDS},
        "worst_snapshots": worst[:20],
        "runs": report_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for name in FIELDS:
        s = report[name]["overall"]
        print(f"[done] {name:10s} {s['snapshots']} snapshots: RMSE {s['rmse']:.4f} K (near "
              f"{s['rmse_near']:.4f}, far {s['rmse_far']:.4f}, rim {s['rmse_rim']:.4f})  max "
              f"{s['max']:.3f} K  explained {s['explained']:.6f}  heat ratio {s['heat_ratio']:.4f}")
    print(f"[done] W q against w^L*: relative L1 {report['free_vs_laser_relative_l1']:.2e}")
    print(f"[done] report -> {args.out}")


if __name__ == "__main__":
    main()
