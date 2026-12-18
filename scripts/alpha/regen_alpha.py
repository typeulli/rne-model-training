"""Re-solve the 16 evaluation paths with the material changed, for the diffusivity transfer test.

Each run of :func:`segnet_video.eval_runs` -- its toolpath, power curve, grid, time step
and snapshot times -- is solved again with ``make_varP_dataset.solve_varP`` (the plain
loop the corpus was made with), only ``k`` and/or ``rho`` scaled. Every run goes to a
new folder; the original data is only read.

    python scripts/alpha/regen_alpha.py rhocp2 --scale-rho 2      # alpha / 2, rho c_p x 2
    python scripts/alpha/regen_alpha.py k05 --scale-k 0.5         # alpha / 2, k / 2
    python scripts/alpha/regen_alpha.py check --runs raster_x --out <scratch>   # scales 1: must reproduce
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from dataset import DATA_ROOT  # noqa: E402
from make_varP_dataset import Writer, done, heat_torch, solve_varP, write_run_files  # noqa: E402
from models._pathdon import Toolpath  # noqa: E402
from models._varpower import PowerSchedule  # noqa: E402
from segnet_video import eval_runs  # noqa: E402

OUT_ROOT = DATA_ROOT / "alpha_test"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", help="name of the new corpus folder")
    parser.add_argument("--scale-k", type=float, default=1.0)
    parser.add_argument("--scale-rho", type=float, default=1.0)
    parser.add_argument("--runs", nargs="*", default=None, help="a subset of the 16 run names")
    parser.add_argument("--out", type=Path, default=None, help=f"default {OUT_ROOT}/<variant>")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = args.out or OUT_ROOT / args.variant
    runs = eval_runs()
    if args.runs:
        runs = {name: runs[name] for name in args.runs}
    sources = {Path(d).resolve() for d in runs.values()}
    if out.resolve() in sources or any(out.resolve() == s.parent for s in sources):
        raise SystemExit(f"{out} is an original corpus; refusing to write there")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"kind": "evaluation paths re-solved with the material scaled",
                "scale_k": args.scale_k, "scale_rho": args.scale_rho, "runs": []}
    for name, source in runs.items():
        config = json.loads((source / "config.json").read_text())
        material = dict(config["material"])
        material["k_W_mmK"] *= args.scale_k
        material["rho_g_mm3"] *= args.scale_rho
        alpha = material["k_W_mmK"] / (material["rho_g_mm3"] * material["Cp_J_gK"])
        config = {**config, "material": material}
        run = out / name
        manifest["runs"].append({"run": name, "source": str(source), "alpha_mm2_s": alpha})
        if done(run):
            print(f"[skip] {name} (done)", flush=True)
            continue
        path = Toolpath.load(source / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((source / "power.json").read_text()))
        total_t, snap_dt = float(config["total_t_s"]), float(config["snap_dt_s"])
        nsnaps, _, _ = heat_torch.snapshot_plan(total_t, config["dt_s"], snap_dt)
        run.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        writer = Writer([run], [schedule], path, config["domain_mm"], config["ele_size_mm"], nsnaps)
        solve_varP([schedule], path, config["domain_mm"], config["ele_size_mm"], config["dt_s"],
                   total_t, snap_dt, material, args.device, sink=writer)
        writer.close()
        write_run_files(run, path, schedule, config, total_t, snap_dt, nsnaps)
        print(f"[run] {name}  alpha {alpha:.4f} mm^2/s  {nsnaps} snapshots  "
              f"{time.perf_counter() - start:.1f} s", flush=True)
    manifest["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(runs)} runs -> {out}", flush=True)


if __name__ == "__main__":
    main()
