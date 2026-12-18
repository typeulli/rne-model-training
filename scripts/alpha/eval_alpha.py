"""Score the final pair on the evaluation paths re-solved with another material (``regen_alpha.py``).

Per corpus, against its own truth, every stored snapshot and node:

``old_alpha``        the pair as trained (kernels and transition at the training alpha)
``new_alpha``        the same weights with the computed parts switched to the corpus's material:
                     the transition's and the kernels' diffusivity and the kernels' heat
                     capacity (``W_j``); the bin edges are kept, so ``q`` means what it did
``physics``          ``new_alpha``'s base with every learned part of the readout off
                     (``w = W q``, ``s = 0``, ``b_0 = 0``, no heat from a dark move or a
                     turn, no patch): the Rosenthal reference alone
``*+filter``         through the depth filter, as trained
``new_alpha+refit``  through a depth filter refit for the corpus's material (``--refit``,
                     ``fit_filter_alpha.py``, fit on the 24 train-split paths, not these)

The weights are only read; the switch is made on in-memory copies of the architecture.

    python scripts/alpha/eval_alpha.py orig rhocp2 k05
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "curve"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dataset import DATA_ROOT  # noqa: E402
from eval_curve import CEDED, FILTER, PATCH, Tally, near_mask, report, score  # noqa: E402
from filters import FilteredAgent, load_filter  # noqa: E402
from models._pathdon import Toolpath  # noqa: E402
from models._varpower import PowerSchedule  # noqa: E402
from models.pksegnet.agent import PkSegNetAgent  # noqa: E402
from models.pksegnet.agent import build_agent as build_blended  # noqa: E402
from models.pksegnet.model import PkSegNet  # noqa: E402
from models.segnet.fast_agent import FastSegNetAgent  # noqa: E402
from models.segnet.model import SegNet  # noqa: E402
from segnet_video import beam_state, eval_runs  # noqa: E402
from utils import load_checkpoint, resolve_device  # noqa: E402

ALPHA_ROOT = DATA_ROOT / "alpha_test"


def corpus(name: str) -> dict[str, Path]:
    if name == "orig":
        return eval_runs()
    manifest = json.loads((ALPHA_ROOT / name / "manifest.json").read_text())
    return {r["run"]: ALPHA_ROOT / name / r["run"] for r in manifest["runs"]}


def switched(architecture: dict, material: dict) -> dict:
    """A copy of ``architecture`` with its computed parts at ``material``'s diffusivity and heat capacity."""
    a = copy.deepcopy(architecture)
    capacity = float(material["rho_g_mm3"]) * float(material["Cp_J_gK"])  # J / (mm^3 K)
    alpha = float(material["k_W_mmK"]) / capacity * 1e-6  # m^2/s
    a["diffusivity"] = alpha
    a["weier"]["diffusivity"] = alpha
    a["weier"]["heat_capacity"] = capacity * 1e9  # J / (m^3 K)
    return a


class Pair:
    """The two checkpoints, read once; models built per material."""

    def __init__(self, device) -> None:
        self.device = device
        self.base = load_checkpoint(CEDED, map_location=device)
        self.patch = load_checkpoint(PATCH, map_location=device)

    def models(self, material: dict, physics: bool = False):
        base = SegNet(**switched(self.base["architecture"], material))
        base.load_state_dict(self.base["model"])
        patch = PkSegNet(**switched(self.patch["architecture"], material))
        patch.load_state_dict(self.patch["model"])
        if physics:
            with torch.no_grad():
                cell = base.segcell
                for layer in (cell.mlp_w[-1], cell.mlp_b[-1]):
                    layer.weight.zero_()
                    layer.bias.zero_()
                cell.weier_scale.zero_()
                cell.b_0.zero_()
        return base, patch

    def agents(self, directory: Path, material: dict, post, refit=None) -> dict:
        path = Toolpath.load(directory / "toolpath.json")
        schedule = PowerSchedule.from_dict(json.loads((directory / "power.json").read_text()))
        common = (float(self.base["max_power"]), self.base["bounds"])
        shape = tuple(self.base["field_shape"])
        old = build_blended(CEDED, PATCH, directory / "toolpath.json", directory / "power.json",
                            device=self.device)
        base, patch = self.models(material)
        new = PkSegNetAgent(base, patch, path, schedule, *common, shape=shape, device=self.device)
        phys, _ = self.models(material, physics=True)
        physics = FastSegNetAgent(phys, path, schedule, *common, shape=shape, device=self.device)
        agents = {"old_alpha": old, "new_alpha": new, "physics": physics,
                  "old_alpha+filter": FilteredAgent(old, post), "new_alpha+filter": FilteredAgent(new, post)}
        if refit is not None:
            agents["new_alpha+refit"] = FilteredAgent(new, refit)
        return agents


@torch.no_grad()
def evaluate(name: str, pair: Pair, post, radius: float, device, only=None, refit=None) -> dict:
    per_run, totals, rise = {}, None, [0.0, 0, 0.0]
    for run, directory in corpus(name).items():
        if only and run not in only:
            continue
        config = json.loads((directory / "config.json").read_text())
        material = config["material"]
        path = Toolpath.load(directory / "toolpath.json")
        agents = pair.agents(directory, material, post, refit)
        nx, ny, nz = agents["old_alpha"].grid_shape
        nodes = nx * ny * nz
        rows = np.load(directory / "data_varP.npy", mmap_mode="r")
        times = np.asarray(rows[::nodes, 3], dtype=float)
        truth = torch.as_tensor(np.asarray(rows[:, 5], dtype=np.float32).reshape(len(times), nodes),
                                device=device)
        xs = np.asarray(rows[0:nodes:ny * nz, 0], dtype=float)
        ys = np.asarray(rows[0:ny * nz:nz, 1], dtype=float)
        near = near_mask(times, lambda t: beam_state(path, t)[0] == "lit", path.position, xs, ys, nz,
                         radius, device)
        tallies = score(agents, times, truth, near)
        if totals is None:
            totals = {m: Tally() for m in agents}
        per_run[run] = {m: t.summary() for m, t in tallies.items()}
        for m, t in tallies.items():
            totals[m].merge(t)
        lifted = truth.double() - float(config["T_ambient_K"])
        rise[0] += float(lifted.pow(2).sum()); rise[1] += lifted.numel(); rise[2] = max(rise[2], float(lifted.max()))
        print(f"[{name}/{run}] " + "  ".join(f"{m} {s['all']['rmse']:.3f}" for m, s in per_run[run].items()),
              flush=True)
        del agents, truth
        torch.cuda.empty_cache()
    print(f"\n== {name}: temperature rise RMS {np.sqrt(rise[0] / rise[1]):.2f} K, max {rise[2]:.0f} K ==")
    overall = report(per_run, totals, list(totals), radius)
    return {"overall": overall, "runs": per_run,
            "rise_rms_K": float(np.sqrt(rise[0] / rise[1])), "rise_max_K": rise[2]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpora", nargs="+", help="orig and/or regen_alpha.py variants")
    parser.add_argument("--radius", type=float, default=3.25)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "figures" / "eval" / "alpha" / "alpha_transfer.json")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--runs", nargs="*", default=None, help="a subset of run names (a quick check)")
    parser.add_argument("--refit", nargs="*", default=[], metavar="CORPUS=FILTER",
                        help="a filter refit for that corpus's material (fit_filter_alpha.py), scored as new_alpha+refit")
    args = parser.parse_args()
    device = resolve_device(args.device)
    pair = Pair(device)
    post = load_filter(FILTER, device)
    refits = {name: load_filter(Path(path), device) for name, path in (item.split("=", 1) for item in args.refit)}
    results = {name: evaluate(name, pair, post, args.radius, device, args.runs, refits.get(name))
               for name in args.corpora}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
