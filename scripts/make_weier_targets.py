"""Fit every segment snapshot's Gaussian weights, the targets of a gaussian SegCell's branch.

A gaussian SegCell (``--weier J``, :mod:`models._segweier`) reads a lit straight
move out as ``sum_j G_j w_j m_j``: ``J`` heat kernels, one per age bin, each with
its own exponent coefficient. This fits, for every stored snapshot of every run of
a segment corpus, the weights that put the basis alone (``m = 1``) closest to the
stored field -- the ridge least squares whose right-hand side is the field's
Weierstrass transform at each bin's spread, read at its centre
(:func:`models._segweier.fit_weights`) -- and the horizon energy of each bin
(:func:`models._segweier.horizon_energy`), what a unit error in its weight leaves in
the field over ``--horizon`` seconds of the heat semigroup.

Every snapshot after t = 0 is fitted: the 0.1 s ones of ``data_varP.npy`` and, where
a run has them, those of ``data_varP_early.npz`` and ``data_varP_offgrid.npz``.
Each run gets ``data_varP_weier.npz`` beside its data:

``times``    ``[T]`` s, increasing
``weights``  ``[T, J]`` the fitted ``w*``, K mm^3 (0 for a bin the segment has no heat in)
``kappa``    ``[T, J]`` horizon energies, mm^-3
``config``   JSON: the architecture's ``weier`` entry, the ridge and the horizon, which
             the trainer checks against its own before it reads the weights

``--horizon`` defaults to the mean time the 16 evaluation paths
(``scripts/segnet_video.py``'s) still run after each of their lit moves ends -- how
long, on average, the semigroup carries a move's heat forward in the paths the
model is scored on.

The fit is also the check of the basis itself. ``figures/eval/weier/fit_report.json``
holds how well ``sum_j G_j w*_j`` reproduces the stored fields: RMSE overall, nearer
the beam than ``--near`` mm, beyond it, and on the rim (within ``--rim`` mm of the
plate's sides, beyond ``--near``), the largest error, the share of ``sum dT^2``
explained, how many fitted weights are negative and the fitted heat against the
free-space weights' (``sum w* / sum w0``) -- overall, by kind of snapshot, by heating
time, the worst snapshots and per run.

    python scripts/make_weier_targets.py --bins 32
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

from dataset import DATA_ROOT, MM
from models._pathdon import Toolpath
from models._segweier import (
    TARGET_FILE,
    HorizonEnergy,
    expand,
    factors,
    fit_weights,
    reached,
    source_weights,
    trapezoid_weights,
    weier_config,
    weight_unit,
)
from models._varpower import PowerSchedule
from models.sdon.model import AMBIENT_TEMPERATURE
from models.sdon.segments import STRAIGHT, Normalisation, segments_at
from segnet_video import eval_runs  # this script's neighbour
from utils import DEFAULT_FIGURES_DIR, resolve_device

EXTRA_FILES =(("data_varP_early.npz", "early"), ("data_varP_offgrid.npz", "offgrid"))
HEATING_BANDS = ((0.0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, math.inf))
STATS = ("sse", "nodes", "sse_near", "nodes_near", "sse_far", "nodes_far", "sse_rim", "nodes_rim",
         "energy", "negative", "bins", "fitted_heat", "free_heat")


def eval_horizon() -> float:
    """Mean over the evaluation paths' lit moves of how long each path's record runs on after the move ends, s."""
    remaining = []
    for run in eval_runs().values():
        end = float(json.loads((run / "config.json").read_text())["total_t_s"])
        path = Toolpath.load(run / "toolpath.json")
        remaining += [end - path.t_nodes[k + 1] for k in range(len(path.on)) if path.on[k]]
    return float(np.mean(remaining))


def snapshots(run: Path, nodes: int) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """``(times [T], fields [T, nodes] K, kinds, stored)`` of every snapshot of ``run``, in time order."""
    data = np.load(run / "data_varP.npy", mmap_mode="r")
    times = np.unique(data[:, 3])
    stored = len(times)
    fields = [np.ascontiguousarray(data[:, 5], dtype=np.float32).reshape(stored, nodes)]
    kinds = ["grid"] * stored
    times = [times]
    for file, kind in EXTRA_FILES:
        if (run / file).exists():
            extra = np.load(run / file)
            times.append(extra["times"])
            fields.append(np.asarray(extra["T"], dtype=np.float32))
            kinds += [kind] * len(extra["times"])
    times = np.concatenate(times)
    order = np.argsort(times, kind="stable")
    return times[order], np.concatenate(fields)[order], [kinds[i] for i in order], stored


def summary(stats: dict[str, float]) -> dict[str, float]:
    def rmse(sse: str, count: str) -> float:
        return math.sqrt(stats[sse] / stats[count]) if stats[count] else float("nan")

    return {
        "rmse": rmse("sse", "nodes"),
        "rmse_near": rmse("sse_near", "nodes_near"),
        "rmse_far": rmse("sse_far", "nodes_far"),
        "rmse_rim": rmse("sse_rim", "nodes_rim"),
        "max": stats["max"],
        "explained": 1.0 - stats["sse"] / stats["energy"] if stats["energy"] else float("nan"),
        "negative_fraction": stats["negative"] / stats["bins"] if stats["bins"] else float("nan"),
        "heat_ratio": stats["fitted_heat"] / stats["free_heat"] if stats["free_heat"] else float("nan"),
        "snapshots": int(stats["snapshots"]),
    }


def empty() -> dict[str, float]:
    return {**{key: 0.0 for key in STATS}, "max": 0.0, "snapshots": 0}


def add(total: dict[str, float], row: dict[str, float]) -> None:
    for key in STATS:
        total[key] += row[key]
    total["max"] = max(total["max"], row["max"])
    total["snapshots"] += 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "train_seg_varP_snap0.1")
    parser.add_argument("--bins", type=int, default=32, help="J, the number of age bins")
    parser.add_argument("--ridge", type=float, default=1e-4,
                        help="relative ridge on the normal equations, times their diagonal")
    parser.add_argument("--horizon", type=float, default=None,
                        help="H in s (default: the evaluation paths' mean time after a lit move)")
    parser.add_argument("--max-power", type=float, default=250.0,
                        help="p = P / this, as the trainer's --max-power")
    parser.add_argument("--max-speed", type=float, default=30.0,
                        help="speed normalisation, as the trainer's --max-speed")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="NP, as the trainer's: the power is read at NP + 1 instants")
    parser.add_argument("--near", type=float, default=2.75,
                        help="the report's near-beam radius, mm (the base's INNER)")
    parser.add_argument("--rim", type=float, default=1.0,
                        help="the report's rim: nodes within this of the plate's sides, mm")
    parser.add_argument("--chunk", type=int, default=4, help="snapshots fitted at once")
    parser.add_argument("--runs", nargs="+", default=None, help="only these runs (default: all)")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURES_DIR / "eval" / "weier" / "fit_report.json")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    dtype = torch.float64
    runs = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())
    if not (runs[0] / "power.json").exists():
        raise SystemExit(f"{args.data_dir} is not a varying-power corpus (no power.json)")
    # The constants as the trainer reads them: off the first run, its longest heating time
    # the longest stored snapshot of any run.
    config = json.loads((runs[0] / "config.json").read_text())
    material = config["material"]
    diffusivity = material["k_W_mmK"] / (material["rho_g_mm3"] * material["Cp_J_gK"]) * MM**2
    snap_dt = float(config["snap_dt_s"])
    steps = max(int(json.loads((run / "config.json").read_text())["grid"]["nt"]) for run in runs)
    weier = weier_config(args.bins, config, diffusivity, (steps - 1) * snap_dt, args.max_power)
    horizon = args.horizon if args.horizon is not None else eval_horizon()
    settings = {"weier": weier, "ridge": args.ridge, "horizon": horizon}
    if args.runs:
        runs = [run for run in runs if run.name in set(args.runs)]

    domain = config["domain_mm"]
    norm = Normalisation(centre_mm=(domain[0] / 2, domain[1] / 2),
                         half_mm=(domain[0] / 2, domain[1] / 2),
                         length_mm=float(max(domain[0], domain[1])), max_speed=args.max_speed)
    grid = config["grid"]
    shape = (grid["nx"], grid["ny"], grid["nz"])
    nodes = int(np.prod(shape))
    spacing = float(config["ele_size_mm"])
    grid_x = torch.arange(shape[0], device=device, dtype=dtype) * spacing
    grid_y = torch.arange(shape[1], device=device, dtype=dtype) * spacing
    depth = (shape[2] - 1 - torch.arange(shape[2], device=device, dtype=dtype)) * spacing
    quadrature = trapezoid_weights(shape, dtype, device) * spacing**3
    energy_of = HorizonEnergy(shape, spacing, diffusivity / MM**2, horizon, dtype, device)
    unit = weight_unit(weier, device, dtype)
    width, height = domain[0], domain[1]
    edge = torch.minimum(torch.minimum(grid_x[:, None], width - grid_x[:, None]),
                         torch.minimum(grid_y[None, :], height - grid_y[None, :]))  # [nx, ny]
    rim_plane = edge < args.rim
    samples = args.np_ + 1

    print(f"[setup] {len(runs)} runs under {args.data_dir}; J={args.bins} bins, edges "
          f"{weier['edges'][1]:.3g} .. {weier['edges'][-1]:.3g} s; ridge={args.ridge:g}; "
          f"H={horizon:.3f} s; device={device}")

    report_runs, worst, overall = {}, [], empty()
    by_kind = {kind: empty() for kind in ("early", "grid", "offgrid")}
    by_heating = {f"{lo:g}-{hi:g}s": empty() for lo, hi in HEATING_BANDS}
    for number, run in enumerate(runs):
        path = Toolpath.load(run / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((run / "power.json").read_text()))
        times, fields, kinds, stored = snapshots(run, nodes)
        if stored != json.loads((run / "config.json").read_text())["grid"]["nt"]:
            raise SystemExit(f"{run.name}: {stored} stored snapshots, config says otherwise")
        keep = times > 0
        times, fields = times[keep], fields[keep]
        kinds = [k for k, kept in zip(kinds, keep) if kept]
        rows_theta, rows_power = [], []
        for time in times:
            kind, theta, lit, _ = segments_at(path, float(time), samples, norm, schedule)
            if len(kind) != 1 or kind[0] != STRAIGHT:
                raise SystemExit(f"{run.name} at {time} s is not one straight segment")
            rows_theta.append(theta[0])
            rows_power.append(lit[0] / args.max_power)
        theta_all = torch.as_tensor(np.stack(rows_theta), device=device, dtype=dtype)
        power_all = torch.as_tensor(np.stack(rows_power), device=device, dtype=dtype)

        weights_out, kappa_out, run_total = [], [], empty()
        for start in range(0, len(times), args.chunk):
            part = slice(start, start + args.chunk)
            theta, power = theta_all[part], power_all[part]
            kind = torch.full((theta.size(0),), STRAIGHT, device=device, dtype=torch.long)
            rise = torch.as_tensor(fields[part], device=device, dtype=dtype) - AMBIENT_TEMPERATURE
            pieces = factors(kind, theta, norm.as_dict(), grid_x[None], grid_y[None], depth, weier)
            basis = expand(*pieces)
            has_heat = reached(kind, theta, norm.as_dict(), weier)
            fitted = fit_weights(basis, rise, quadrature, has_heat, args.ridge)
            kappa = energy_of(*pieces)
            residual = rise - (basis @ fitted[:, :, None]).squeeze(-1)
            weights_out.append(fitted.cpu().numpy())
            kappa_out.append(kappa.cpu().numpy())

            # The report: where on the plate the basis misses.
            tau = theta[:, 4] * norm.length_mm / (theta[:, 5] * norm.max_speed)
            free = unit * source_weights(power, tau, weier)
            (cx, cy), (hx, hy) = norm.centre_mm, norm.half_mm
            beam_x = theta[:, 0] * hx + cx + theta[:, 2] * theta[:, 4] * norm.length_mm
            beam_y = theta[:, 1] * hy + cy + theta[:, 3] * theta[:, 4] * norm.length_mm
            distance = torch.hypot(grid_x[None, :, None] - beam_x[:, None, None],
                                   grid_y[None, None, :] - beam_y[:, None, None])  # [B, nx, ny]
            near = (distance < args.near)[..., None].expand(-1, -1, -1, shape[2]).reshape(len(theta), -1)
            rim = (rim_plane[None] & (distance >= args.near))[..., None].expand(
                -1, -1, -1, shape[2]).reshape(len(theta), -1)
            square = residual.pow(2)
            for i in range(theta.size(0)):
                row = {
                    "sse": float(square[i].sum()), "nodes": float(nodes),
                    "sse_near": float(square[i][near[i]].sum()), "nodes_near": float(near[i].sum()),
                    "sse_far": float(square[i][~near[i]].sum()), "nodes_far": float((~near[i]).sum()),
                    "sse_rim": float(square[i][rim[i]].sum()), "nodes_rim": float(rim[i].sum()),
                    "energy": float(rise[i].pow(2).sum()),
                    "negative": float((fitted[i][has_heat[i]] < 0).sum()),
                    "bins": float(has_heat[i].sum()),
                    "fitted_heat": float(fitted[i].sum()), "free_heat": float(free[i].sum()),
                    "max": float(residual[i].abs().max()),
                }
                time, kind_name = float(times[start + i]), kinds[start + i]
                add(run_total, row); add(overall, row); add(by_kind[kind_name], row)
                for lo, hi in HEATING_BANDS:
                    if lo <= float(tau[i]) < hi:
                        add(by_heating[f"{lo:g}-{hi:g}s"], row)
                one = empty(); add(one, row)
                worst.append({"run": run.name, "time": time, "kind": kind_name,
                              "heating_time": float(tau[i]), **summary(one)})

        np.savez(run / TARGET_FILE, times=times, weights=np.concatenate(weights_out),
                 kappa=np.concatenate(kappa_out), config=np.array(json.dumps(settings)))
        report_runs[run.name] = summary(run_total)
        s = report_runs[run.name]
        print(f"[{number + 1:3d}/{len(runs)}] {run.name}  {len(times):2d} snapshots  "
              f"RMSE {s['rmse']:6.3f} K (near {s['rmse_near']:6.2f}, far {s['rmse_far']:5.3f}, "
              f"rim {s['rmse_rim']:5.3f})  max {s['max']:6.1f} K  explained {s['explained']:.5f}  "
              f"neg {s['negative_fraction']:.3f}  heat {s['heat_ratio']:.3f}")

    worst.sort(key=lambda row: row["rmse"], reverse=True)
    report = {
        "settings": settings,
        "data_dir": str(args.data_dir),
        "near_mm": args.near,
        "rim_mm": args.rim,
        "overall": summary(overall),
        "by_kind": {kind: summary(total) for kind, total in by_kind.items() if total["snapshots"]},
        "by_heating_time": {band: summary(total) for band, total in by_heating.items()
                            if total["snapshots"]},
        "worst_snapshots": worst[:20],
        "runs": report_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    s = report["overall"]
    print(f"[done] {s['snapshots']} snapshots: RMSE {s['rmse']:.3f} K (near {s['rmse_near']:.2f}, "
          f"far {s['rmse_far']:.3f}, rim {s['rmse_rim']:.3f})  max {s['max']:.1f} K  "
          f"explained {s['explained']:.5f}  negative {s['negative_fraction']:.3f}  "
          f"heat ratio {s['heat_ratio']:.3f}")
    print(f"[done] report -> {args.out}")


if __name__ == "__main__":
    main()
