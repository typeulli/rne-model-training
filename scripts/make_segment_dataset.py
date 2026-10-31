"""Build ``data/train_seg_175W_snap0.1``: random straight segments, each heated alone.

SDoN's SegCell is meant to be the field one segment produces on its own; the
whole-path field is then the sum of those, each carried forward by the heat
semigroup. This writes the data to fit that directly: every run is a toolpath of
*one* lit straight segment on the same 20 x 20 x 6 mm plate and grid as
``data/toolpath``, solved from ambient by ``rne-kaist/simulation/heat_torch.py``
(called as-is) and stored every 0.1 s from the moment the laser comes on to the
moment the segment ends.

A segment starts anywhere in the scan area the patterns use (``[3, 17]`` mm, the
3 mm margin of ``data/README.md``), points along ``+x``, ``-x``, ``+y`` or ``-y``
-- every lit move in ``data/toolpath`` is axis-aligned -- and is a whole number of
millimetres long, from 2 to 14 mm, so at 10 mm/s it lasts a whole number of
snapshots and its last snapshot is exactly its end.

    python scripts/make_segment_dataset.py                 # 100 segments
    python scripts/make_segment_dataset.py --count 20      # resumable: finished runs are kept

Layout, one run per segment, the same three files as any other run::

    train_seg_175W_snap0.1/
        manifest.json          every segment's geometry, in order
        seg_000/  toolpath.json  config.json  data_175W.npy
        ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from dataset import DATA_ROOT
from models._pathdon import SIMULATION, Toolpath

DIRECTIONS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def sample_segment(rng: np.random.Generator, area: tuple[float, float],
                   lengths: np.ndarray) -> dict:
    """One segment whose both ends lie in ``area`` (mm), every length equally likely.

    The direction and the length are drawn first and the start is then drawn
    from where that segment fits. Drawing the start first and rejecting what
    overhangs would make a long segment rare in proportion to how little room it
    has -- a 14 mm one in a 14 mm area would essentially never be drawn -- and
    14 mm is the commonest lit move in ``data/toolpath``.
    """
    lo, hi = area
    name = rng.choice(list(DIRECTIONS))
    length = float(rng.choice(lengths))
    dx, dy = DIRECTIONS[name]
    along = rng.uniform(lo, hi - length) if length < hi - lo else lo
    across = rng.uniform(lo, hi)
    if dx:
        x0, y0 = (along if dx > 0 else hi - (along - lo)), across
    else:
        x0, y0 = across, (along if dy > 0 else hi - (along - lo))
    x1, y1 = x0 + dx * length, y0 + dy * length
    assert lo - 1e-9 <= min(x0, x1, y0, y1) and max(x0, x1, y0, y1) <= hi + 1e-9
    return {"direction": name, "length_mm": length,
            "start_mm": [round(float(x0), 6), round(float(y0), 6)],
            "end_mm": [round(float(x1), 6), round(float(y1), 6)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "train_seg_175W_snap0.1")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--power", type=float, default=175.0)
    parser.add_argument("--speed", type=float, default=10.0, help="mm/s, as every lit move in data/toolpath")
    parser.add_argument("--lengths", type=int, nargs=2, default=[2, 14], help="mm, inclusive")
    parser.add_argument("--area", type=float, nargs=2, default=[3.0, 17.0], help="mm, both axes")
    parser.add_argument("--domain", type=float, nargs=3, default=[20.0, 20.0, 6.0])
    parser.add_argument("--ele-size", type=float, default=0.25)
    parser.add_argument("--dt", type=float, default=2.5e-3)
    parser.add_argument("--snap-dt", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    lengths = np.arange(args.lengths[0], args.lengths[1] + 1, dtype=float)
    segments = [sample_segment(rng, tuple(args.area), lengths) for _ in range(args.count)]

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"power_W": args.power, "speed_mm_s": args.speed, "seed": args.seed,
                "area_mm": args.area, "domain_mm": args.domain, "snap_dt_s": args.snap_dt,
                "segments": []}
    solver = SIMULATION / "heat_torch.py"
    power_tag = f"{args.power:g}"

    for index, segment in enumerate(segments):
        run = args.out / f"seg_{index:03d}"
        segment = {"run": run.name, **segment,
                   "duration_s": round(segment["length_mm"] / args.speed, 9)}
        manifest["segments"].append(segment)
        if (run / "config.json").exists() and (run / f"data_{power_tag}W.npy").exists():
            print(f"[skip] {run.name} already solved")
            continue

        path = Toolpath(
            name=run.name,
            nodes=np.array([segment["start_mm"], segment["end_mm"]]),
            on=np.array([True]),
            speed=np.array([args.speed]),
            meta={"pattern": "segment", "direction": segment["direction"],
                  "note": "one lit straight segment, heated alone from ambient"},
        )
        path.save(run / "toolpath.json")
        command = [
            sys.executable, str(solver),
            "--powers", str(args.power),
            "--toolpath", str(run / "toolpath.json"),
            "--domain", *(str(v) for v in args.domain),
            "--ele_size", str(args.ele_size),
            "--dt", str(args.dt),
            "--snap_dt", str(args.snap_dt),
            "--outdir", str(run),
            "--device", args.device,
        ]
        print(f"[run] {run.name}  {segment['direction']} {segment['length_mm']:g} mm "
              f"from {segment['start_mm']}", flush=True)
        subprocess.run(command, check=True, cwd=str(SIMULATION.parent),
                       stdout=subprocess.DEVNULL)

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {len(segments)} segments -> {args.out}")


if __name__ == "__main__":
    main()
