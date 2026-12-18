"""Train a ceded SegNet and its PkSegNet patch together, the physics term on the field they make.

Invoked through the top-level dispatcher::

    python train.py pksegnet_joint --data-dir ../data/train_seg_varP_snap0.1 --field-storage disk \\
        --early-snapshots --offgrid-snapshots --band 2.75e-3 3.75e-3 --iterations 279000 \\
        --hidden-straight 93 93 93 --hidden-rotation 16 --hidden-branch 64 64 64 --z-dim 37 \\
        --physics-weight 1e-5 --tag varP-early-ceded-edge-offgrid-joint-pinn1e-5

Each half is fitted as its own trainer fits it (:mod:`models.sdon_seg.train`): the
base as ``segnet --cede-band``, on a lit segment's nodes but those nearer its beam
than ``INNER`` and on the no-heat segments; the patch as ``pksegnet --band``, on the
nodes nearer the beam than ``OUTER``, run on each beam's box. Both read the same
snapshots each step (the patch skips the no-heat segments, which it never answers
for), and each has its own Adam, gradient clipping and cosine schedule, so neither
half's data term reaches the other's weights, and a non-finite step skips only the
half it came from. The patch starts from the weights ``pksegnet`` at the same
``--seed`` starts from, the base from ``segnet``'s.

``--physics-weight W`` adds the solver's own step (:mod:`models._segresidual`) on the
field the two make together -- ``F_base + w (F_patch - F_base)``, what the agent
hands the transition -- at ``--physics-batch`` (training run, solver step) pairs a
step, on every node. It is the one term both halves answer to: a node in the band
sends its gradient to both, through ``1 - w`` and ``w``. 0, the default, leaves it
out, which makes the run the pair trained side by side -- the baseline for it. The
pairs come from their own generator, so the data batches do not depend on it.

``--val-residual PAIRS`` scores that residual over PAIRS fixed (held-out run, solver
step) pairs with every validation, as ``val/residual`` (the scaled mean square
``loss/physics`` is) and ``val/residual_K`` (its root mean square in K per step), at
any ``--physics-weight``, 0 included.

The residual is also split as the paper's appendix C does
(:class:`~models._segresidual.ResidualTally`), into ``R`` (the term itself), ``PDE``
(interior nodes), ``BC`` (bottom, top and side nodes; and each alone, ``BC_bottom``,
``BC_top``, ``BC_side``) of the pairs with ``n >= 1``, and ``IC`` (every node) of
those with ``n = 0``, so that ``R = lambda_PDE PDE + IC + lambda_BC BC``, the lambdas
the interior's and the faces' shares of the grid. With every ``--scalar-every``:

- ``physics_step/<term>``: the logged step's pairs alone (``R`` is ``loss/physics``);
- ``physics_window/<term>``: the same over every step since the last log;
- ``physics_cond/<term>``: over those steps, the mean over the pairs a term covers
  alone -- ``n = 0`` for IC, ``n >= 1`` for the rest -- and ``pairs``, ``n0_pairs``;
- ``physics_rms_K/<term>``, ``physics_max_K/<term>``: the root mean square and the
  largest ``|R|`` over those pairs' nodes, in K a solver step.

With ``--val-residual``, every validation adds ``val_physics/<term>`` (as
``physics_step/`` has it, over the PAIRS; ``R`` is ``val/residual``) with
``<term>_rms_K`` and ``<term>_max_K``, and ``val_physics_n0/IC``, ``IC_rms_K``,
``IC_max_K`` over the first step of every held-out run, which the PAIRS seldom hold.
A term no pair covers is left out. ``loss/``'s and ``grad_norm/``'s scalars get
``loss_window/``, ``loss_max/``, ``grad_norm_window/`` and ``grad_norm_max/``: their mean
and largest value over every step since the last log. All of them only watch: the
step is the same without them.

``--align-every N`` differentiates each half's terms apart every N iterations -- its
data term, the residual (``pde``) and, with ``--weier``, its branch fit -- on one probe
of snapshots, no-heat segments and residual pairs drawn once from generators of its
own, and logs how they pull (:func:`utils.gradient_alignment`, as ``cpimlp
--align-every`` does: pairwise ``cos_`` and ``dot_``, ``gnorm_`` and
``gnorm_weighted_``, and ``cos_data_physics`` and ``norm_ratio_physics_data``, the data
term against all the others, weighted) under ``align_base/`` and ``align_patch/``.
The gradients are the raw ones, before each half's clipping. It is on, every 1000
iterations, whenever ``--physics-weight`` is above 0, and off at 0 unless asked for;
``--align-curvature`` adds the second-order family (``align_curvature_<half>/``).
Training draws the same batches with it on or off.

Validation scores the blended field over every node of the held-out runs' snapshots
(``val/``) and picks the step by its RMSE. Both halves are saved at that step, each
as its own trainer saves it -- ``checkpoints/segnet/segnet-<tag>-<time>.pt`` (region
``ceded``) and ``checkpoints/pksegnet/pksegnet-<tag>-<time>.pt`` (region ``patch``) --
so :func:`models.pksegnet.agent.build_agent` reads the pair as it reads any. Each
half's own score, over the nodes its trainer scores, is logged beside it
(``val_base/``, ``val_patch/``) and stored as its ``val_rmse``; ``joint`` in each
checkpoint names the other and holds the blend's.

``--gate`` gates both halves alike.

``--weier J`` reads both halves' lit straight moves out on heat kernels, as ``segnet
--weier`` does (:mod:`models.sdon_seg.train`), and fits each half's branch to the
same fitted weights, on the step's snapshots (``loss/weier_base``,
``loss/weier_patch``; held out, ``val/weier_base``, ``val/weier_patch``). A half's
fit counts towards its own step's finite check. Not with ``--gate``. ``--weier-free``
has both halves' branches give their weights as ratios to the free-space ones, as
``segnet --weier-free`` does. ``--weier-basis`` reads both on the solver's own Green
function, laser and radiation kernels, to ``data_varP_weier_basis.npz``'s physics
weights, as ``segnet --weier-basis`` does. ``--weier-rank R`` keeps both halves'
radiation ratios to the same R directions of the training snapshots', as ``segnet
--weier-rank`` does, with no branch fit.

``--cuda-graph`` records a training step once, as two CUDA graphs, and replays them,
as ``segnet --cuda-graph`` does (:mod:`models.sdon_seg.train`): the host sends a
handful of launches a step instead of every kernel. The residual's pairs go to the
device as one fixed-size draw (:meth:`~models._segresidual.SolverResidual.pack`)
and are stepped all at once; the val scores and the val residual are replayed the
same way. It needs a CUDA device. The batches and the pairs are the ones the plain
loop draws, in the same order; the numbers agree with it to rounding, not bit for bit.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import MM
from utils import (
    DEFAULT_LOG_DIR,
    BestCheckpoint,
    alignment_group,
    gradient_alignment,
    make_run_name,
    resolve_checkpoint_path,
    resolve_device,
    resolve_run_dir,
    seed_everything,
)

from .. import _pathdon
from .._seggate import KINDS as GATE_KINDS
from .._seggate import gate_config
from .._segresidual import BlendedSegNet, SolverResidual
from .._segweier import BASIS_TARGET_FILE as WEIER_BASIS_FILE
from .._segweier import SHAPE_FILE as WEIER_SHAPE_FILE
from .._segweier import TARGET_FILE as WEIER_FILE
from .._segweier import discrete_config, load_shape, weier_config, weight_loss
from .._segwindow import window_weight
from ..pksegnet.model import PkSegNet
from ..sdon.model import AMBIENT_TEMPERATURE
from ..sdon.segments import Normalisation
from ..sdon_seg.train import (
    DEFAULT_DATA_DIR,
    EARLY_FILE,
    OFFGRID_FILE,
    Prefetch,
    SegmentRuns,
    zero_segments,
)
from ..segnet.model import SegNet

MODEL_NAME = "pksegnet_joint"
HALVES = ("base", "patch")
# --align-every's default with the physics term on.
ALIGN_EVERY = 1000


class Window:
    """A few scalars' sums and maxima over the steps since the last log, on the device.

    :meth:`add` is in-place on fixed tensors, so a CUDA graph can hold it; the caller
    counts the steps in :attr:`steps`.
    """

    def __init__(self, names: list[str], device: torch.device, dtype: torch.dtype) -> None:
        self.names = list(names)
        self.total = torch.zeros(len(self.names), device=device, dtype=dtype)
        self.peak = torch.full((len(self.names),), -math.inf, device=device, dtype=dtype)
        self.steps = 0

    def add(self, values: Tensor) -> None:
        """Takes in one step's ``values``, in :attr:`names`' order."""
        self.total.add_(values)
        self.peak.copy_(torch.maximum(self.peak, values))

    def read(self) -> list[tuple[str, float, float]]:
        """``(name, mean, max)`` of each scalar over :attr:`steps`."""
        return [(name, total / max(self.steps, 1), peak)
                for name, total, peak in zip(self.names, self.total.tolist(), self.peak.tolist())]

    def reset(self) -> None:
        self.total.zero_()
        self.peak.fill_(-math.inf)
        self.steps = 0


def masked_loss(predicted: Tensor, target: Tensor, keep: Tensor, scale: float) -> Tensor:
    """The data term both trainers use: mean squared error over the kept nodes, in units of ``scale``."""
    return (((predicted - target) / scale).pow(2) * keep).sum() / keep.sum().clamp_min(1.0)


@torch.no_grad()
def score(blend: BlendedSegNet, runs: SegmentRuns, rows: list[int], region, chunk: int = 8
          ) -> dict[str, dict[str, float]]:
    """RMSE, MAE and max in K: the blend over every node, and each half over the nodes its trainer scores.

    ``region(kind, theta)`` is the ``[S, nodes]`` window weight. The base is scored where
    it is below 1 and the patch, on its boxes, where it is above 0, so those two are
    the numbers :func:`models.sdon_seg.train.score` gives each half alone.
    """
    base, patch = blend.base, blend.patch
    totals = {name: torch.zeros(4, device=runs.device, dtype=torch.float64)
              for name in ("blend", *HALVES)}

    def add(name: str, error: Tensor) -> None:
        if error.numel() == 0:
            return
        total = totals[name]
        total[0] += error.pow(2).sum(); total[1] += error.abs().sum()
        total[2] = torch.maximum(total[2], error.abs().max()); total[3] += error.numel()

    for start in range(0, len(rows), chunk):
        inputs, target = runs.batch(rows[start : start + chunk])
        kind, theta, power, _, owner, index, _ = inputs
        fields = base(*inputs)
        weight = region(kind, theta)
        blended, boxed, origin = blend.blend(fields, kind, theta, power, owner, index)
        add("base", (fields - target).double()[weight < 1])
        add("patch", (boxed - patch.crop_box(target, *origin)).double()[patch.crop_box(weight > 0, *origin)])
        add("blend", (blended - target).double())
    out = {}
    for name, total in totals.items():
        squared, absolute, worst, seen = total.tolist()
        out[name] = {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}
    return out


class GraphScore:
    """:func:`score` for ``--cuda-graph``: one chunk captured as a CUDA graph, replayed over the rows.

    As :class:`models.sdon_seg.train.GraphScore` has it: the rows' fields go to the
    device once and their inputs are gathered once, every chunk is ``chunk`` rows --
    the last one filled up with copies of the final row, weighted 0 -- and each error
    is summed under its node mask rather than picked out by it, so nothing is read
    back until the totals. The base runs as ``heated_alone``.
    """

    def __init__(self, blend: BlendedSegNet, runs: SegmentRuns, rows: list[int], region,
                 chunk: int = 8) -> None:
        device = runs.device
        base, patch = blend.base, blend.patch
        count = len(rows)
        self.target = torch.empty(count, int(np.prod(runs.shape)), device=device, dtype=runs.dtype)
        for start in range(0, count, chunk):
            self.target[start : start + chunk] = runs.batch(rows[start : start + chunk])[1]
        kind, theta, power, _, _, time_index, _ = runs.inputs(torch.as_tensor(rows, device=device))
        self.inputs = (kind, theta, power, time_index)
        chunks = -(-count // chunk)
        position = torch.arange(chunks * chunk, device=device)
        self.table = position.clamp(max=count - 1).view(chunks, chunk)
        self.weight = (position < count).to(torch.float64).view(chunks, chunk)
        self.rows = torch.zeros(chunk, dtype=torch.long, device=device)
        self.kept = torch.zeros(chunk, dtype=torch.float64, device=device)
        self.owner = torch.arange(chunk, device=device)
        self.totals = {name: torch.zeros(4, device=device, dtype=torch.float64)
                       for name in ("blend", *HALVES)}

        def add(name: str, error: Tensor, mask: Tensor) -> None:
            mask = mask.expand_as(error)
            total = self.totals[name]
            total[0] += (error.pow(2) * mask).sum(); total[1] += (error.abs() * mask).sum()
            total[2] = torch.maximum(total[2], (error.abs() * mask).max()); total[3] += mask.sum()

        def one_chunk() -> None:
            kind, theta, power, time_index = (x[self.rows] for x in self.inputs)
            target = self.target[self.rows]
            kept = self.kept[:, None]
            fields = base.heated_alone(kind, theta, power, self.owner, time_index, chunk)
            weight = region(kind, theta)
            blended, boxed, origin = blend.blend(fields, kind, theta, power, self.owner, time_index)
            add("base", (fields - target).double(), kept * (weight < 1))
            add("patch", (boxed - patch.crop_box(target, *origin)).double(),
                kept * patch.crop_box(weight > 0, *origin))
            add("blend", (blended - target).double(), kept)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(2):
                one_chunk()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            one_chunk()

    @torch.no_grad()
    def __call__(self) -> dict[str, dict[str, float]]:
        """RMSE, MAE and max in K, as :func:`score` gives them."""
        for total in self.totals.values():
            total.zero_()
        for rows, weight in zip(self.table, self.weight):
            self.rows.copy_(rows)
            self.kept.copy_(weight)
            self.graph.replay()
        out = {}
        for name, total in self.totals.items():
            squared, absolute, worst, seen = total.tolist()
            out[name] = {"rmse": math.sqrt(squared / seen), "mae": absolute / seen, "max": worst}
        return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"train.py {MODEL_NAME}", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="fraction of the segment runs held out whole")
    parser.add_argument("--power-samples", type=int, default=16, dest="np_",
                        help="NP: the power is read at NP + 1 instants of each segment")
    parser.add_argument("--max-power", type=float, default=250.0,
                        help="p = P / this; must be data/toolpath's largest power for the "
                             "whole-path evaluation to hand the SegCell the same p")
    parser.add_argument("--max-speed", type=float, default=30.0,
                        help="speed normalisation; data/toolpath's jump speed")
    parser.add_argument("--jump-speed", type=float, default=30.0,
                        help="speed of the synthetic dark moves, mm/s")
    parser.add_argument("--max-jump", type=float, default=15.0,
                        help="longest synthetic dark move, mm")
    parser.add_argument("--area", type=float, nargs=2, default=[3.0, 17.0],
                        help="where synthetic dark moves and turns are placed, mm")
    parser.add_argument("--early-snapshots", action="store_true",
                        help=f"also train on each run's {EARLY_FILE} (make_varP_dataset.py "
                             "early), the snapshots inside its first 0.1 s, drawn like the rest")
    parser.add_argument("--offgrid-snapshots", action="store_true",
                        help=f"also train on each run's {OFFGRID_FILE} (make_varP_dataset.py "
                             "offgrid), snapshots between the later 0.1 s ones, drawn like the rest")
    parser.add_argument("--field-storage", choices=("device", "disk"), default="device",
                        help="where the snapshots' fields live: all on the training device, or "
                             "memory-mapped from a float32 copy beside each run (T_float32*.npy, "
                             "written on first use), each step sending only its batch")
    parser.add_argument("--gate", choices=GATE_KINDS, default=None,
                        help="gate each lit straight move's field, in both halves, by an envelope "
                             "on its beam plus a learned floor (models/_seggate.py): rosenthal, "
                             "cjmlp's moving source, or radial, cimlp's sigma / r (default: ungated)")
    parser.add_argument("--weier", type=int, default=None, metavar="J",
                        help="read each lit straight move out on J heat kernels, one per age bin, "
                             "in both halves (models/_segweier.py); needs --latent-dim J and "
                             f"scripts/make_weier_targets.py's {WEIER_FILE} (default: off)")
    parser.add_argument("--weier-weight", type=float, default=1.0,
                        help="weight of each half's branch fit to the fitted kernel weights (--weier)")
    parser.add_argument("--weier-free", action="store_true",
                        help="give each kernel's weight as its ratio to the free-space one, "
                             "W q (1 + MLP_w(q)), in both halves, starting at the free-space field "
                             "(--weier)")
    parser.add_argument("--weier-basis", action="store_true",
                        help="read on the solver's own Green function instead, a laser and a "
                             "radiation kernel per whole-step age bin, both weights as ratios to "
                             "W q, in both halves (models/_segweier.py); needs --weier and "
                             f"scripts/make_weier_basis.py's {WEIER_SHAPE_FILE} and {WEIER_BASIS_FILE}")
    parser.add_argument("--weier-rank", type=int, default=None, metavar="R",
                        help="fix the laser's weights at W q and keep the radiation's ratios to the "
                             "top R directions of the training snapshots', amplitudes (N b)(M t) "
                             "from the branch and trunk, in both halves; no branch fit (--weier-basis)")
    parser.add_argument("--band", type=float, nargs=2, required=True, metavar=("INNER", "OUTER"),
                        help="the blend band about each lit segment's beam, m: the base leaves the "
                             "nodes nearer than INNER to the patch, which is fitted nearer than OUTER")
    parser.add_argument("--physics-weight", type=float, default=0.0,
                        help="weight of the solver-step residual on the blended field "
                             "(models/_segresidual.py); 0 leaves it out")
    parser.add_argument("--physics-batch", type=int, default=4,
                        help="(training run, solver step) pairs the residual is asked at per step; "
                             "also the size of each --val-residual draw")
    parser.add_argument("--val-residual", type=int, default=0, metavar="PAIRS",
                        help="score the residual at PAIRS fixed (held-out run, solver step) pairs, "
                             "rounded up to whole --physics-batch draws, with every validation, "
                             "under val/residual; 0 disables it")
    parser.add_argument("--align-every", type=int, default=None, metavar="N",
                        help="every N iterations, differentiate each half's terms (data, the residual "
                             "as pde, weier) apart on a fixed probe and log their cosines and gradient "
                             "norms under align_base/ and align_patch/ (utils.gradient_alignment); "
                             f"0 disables it (default {ALIGN_EVERY} with --physics-weight above 0, "
                             "else 0)")
    parser.add_argument("--align-curvature", action="store_true",
                        help="add the second-order family to --align-every, under "
                             "align_curvature_base/ and align_curvature_patch/")
    parser.add_argument("--iterations", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=None,
                        help=f"Adam's step size, both halves (default {_pathdon.DEFAULT_LR:g})")
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64],
                        help="hidden widths of every MLP not given its own below")
    parser.add_argument("--hidden-straight", type=int, nargs="+", default=None,
                        help="MLP_z for straight moves (default: --hidden)")
    parser.add_argument("--hidden-rotation", type=int, nargs="+", default=None,
                        help="MLP_z for turns (default: --hidden)")
    parser.add_argument("--hidden-branch", type=int, nargs="+", default=None,
                        help="MLP_b (default: --hidden)")
    parser.add_argument("--bottom", choices=("ambient", "zero_flux"), default="ambient",
                        help="the transition's bottom face; the solver holds it at ambient")
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--z-dim", type=int, default=37)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--type-dim", type=int, default=8)
    parser.add_argument("--no-smooth-init", action="store_true",
                        help="start the embedding tables at N(0, 1) instead of smooth cosines")
    parser.add_argument("--batch-snapshots", type=int, default=4,
                        help="real single-segment snapshots per step, shared by both halves")
    parser.add_argument("--zero-samples", type=int, default=2,
                        help="synthetic no-heat segments (dark moves, turns) per step, base only")
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--scalar-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=None,
                        help="where the base is saved (default checkpoints/segnet/segnet-<tag>-<time>.pt)")
    parser.add_argument("--patch-checkpoint", type=Path, default=None,
                        help="where the patch is saved (default "
                             "checkpoints/pksegnet/pksegnet-<tag>-<time>.pt)")
    parser.add_argument("--logdir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="replay each training step, the val scores and the val residual as "
                             "CUDA graphs (a handful of launches a step; needs CUDA)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    first = sorted(p for p in args.data_dir.iterdir() if (p / "config.json").exists())[0]
    config = json.loads((first / "config.json").read_text())
    domain = config["domain_mm"]
    norm = Normalisation(
        centre_mm=(domain[0] / 2, domain[1] / 2), half_mm=(domain[0] / 2, domain[1] / 2),
        length_mm=float(max(domain[0], domain[1])), max_speed=args.max_speed,
    )
    power_samples = args.np_ + 1
    runs = SegmentRuns(args.data_dir, power_samples, norm, args.max_power,
                       args.val_fraction, args.seed, device, dtype, early=args.early_snapshots,
                       storage=args.field_storage, offgrid=args.offgrid_snapshots)
    nodes = int(np.prod(runs.shape))

    band = tuple(args.band)
    if not 0.0 < band[0] < band[1]:
        raise SystemExit(f"the band must be 0 < INNER < OUTER (m), got {band}")
    grid_x = torch.arange(runs.shape[0], device=device, dtype=dtype) * float(config["ele_size_mm"])
    grid_y = torch.arange(runs.shape[1], device=device, dtype=dtype) * float(config["ele_size_mm"])

    def region(kind: Tensor, theta: Tensor) -> Tensor:
        """``[S, nodes]`` window weight: the base is fitted where it is below 1, the patch above 0."""
        return window_weight(kind, theta, norm.as_dict(), grid_x, grid_y, runs.shape[2], band)

    material = config["material"]
    diffusivity = material["k_W_mmK"] / (material["rho_g_mm3"] * material["Cp_J_gK"]) * MM**2

    base_architecture = dict(
        grid_shape=runs.shape,
        steps=runs.steps,
        spacing=config["ele_size_mm"] * MM,
        diffusivity=diffusivity,
        power_samples=power_samples,
        normalisation=norm.as_dict(),
        snapshot_dt=runs.snap_dt,
        embed_dim=args.embed_dim,
        type_dim=args.type_dim,
        latent_dim=args.latent_dim,
        z_dim=args.z_dim,
        hidden_layers=tuple(args.hidden),
        temperature_offset=AMBIENT_TEMPERATURE,
        temperature_scale=runs.max_rise,
        smooth_init=not args.no_smooth_init,
        time_mode="segment",
        bottom=args.bottom,
        hidden_straight=tuple(args.hidden_straight) if args.hidden_straight else None,
        hidden_rotation=tuple(args.hidden_rotation) if args.hidden_rotation else None,
        hidden_branch=tuple(args.hidden_branch) if args.hidden_branch else None,
    )
    patch_architecture = dict(base_architecture, band=band)
    if args.gate:
        gate = gate_config(args.gate, config, diffusivity)
        base_architecture["gate"] = patch_architecture["gate"] = gate
    weier = weier_fit = None
    if args.weier_free and not args.weier:
        raise SystemExit("--weier-free needs --weier")
    if args.weier_basis and not args.weier:
        raise SystemExit("--weier-basis needs --weier")
    if args.weier_basis and args.weier_free:
        raise SystemExit("--weier-basis gives its weights as ratios to W q already; drop --weier-free")
    if args.weier_rank is not None and not args.weier_basis:
        raise SystemExit("--weier-rank needs --weier-basis")
    if args.weier_rank is not None and not 1 <= args.weier_rank <= args.weier:
        raise SystemExit(f"--weier-rank must be 1 .. {args.weier} (--weier)")
    # The branches' fit to the targets: on with --weier, but not on a rank readout.
    fit_weier = bool(args.weier) and not args.weier_rank
    modes = None
    if args.weier:
        if args.gate:
            raise SystemExit("--weier and --gate both rewrite a lit straight move's readout; pick one")
        if args.latent_dim != args.weier:
            raise SystemExit(f"--weier {args.weier} makes each latent component a bin: "
                             f"pass --latent-dim {args.weier}")
        if args.weier_basis:
            shape = args.data_dir / WEIER_SHAPE_FILE
            if not shape.exists():
                raise SystemExit(f"{shape} missing: run scripts/make_weier_basis.py first")
            weier = discrete_config(args.weier, config, diffusivity, (runs.steps - 1) * runs.snap_dt,
                                    args.max_power, load_shape(shape))
        else:
            weier = weier_config(args.weier, config, diffusivity, (runs.steps - 1) * runs.snap_dt,
                                 args.max_power)
        weier_fit = runs.load_weier(weier)
        if args.weier_free:
            # Added once the targets are read: their basis is the same either way.
            weier["free"] = True
        if args.weier_basis:
            # Added once the targets are read, from this run's own training snapshots.
            weier["radiation"]["ratio"] = runs.radiation_ratio(args.weier)
        if args.weier_rank:
            weier["rank"] = args.weier_rank
            started = time.time()
            modes = runs.radiation_modes(args.weier, args.weier_rank)
            modes_time = time.time() - started
        base_architecture["weier"] = patch_architecture["weier"] = weier
    architectures = {"base": base_architecture, "patch": patch_architecture}
    # Each half from the weights its own trainer would start it from at this seed.
    models = {}
    for half, model_class in (("base", SegNet), ("patch", PkSegNet)):
        torch.manual_seed(args.seed)
        models[half] = model_class(**architectures[half]).to(device=device, dtype=dtype)
        if modes is not None:
            models[half].segcell.set_rank_basis(*modes)
    base, patch = models["base"], models["patch"]
    blend = BlendedSegNet(base, patch)
    counts = {half: model.count_parameters() for half, model in models.items()}

    learning_rate = args.lr if args.lr is not None else _pathdon.DEFAULT_LR
    # Fused Adam skips a non-finite step on the device (optimizer.found_inf), so the
    # loop never waits for the GPU to decide it.
    fused = device.type == "cuda"
    if args.cuda_graph and not fused:
        raise SystemExit("--cuda-graph needs a CUDA device")
    # Under --cuda-graph each Adam reads its lr off the device (a graph would keep the float
    # it was captured with); each schedule runs on a stand-in, whose float lr fills it each step.
    lr_values = {half: torch.tensor(learning_rate, device=device) if args.cuda_graph else learning_rate
                 for half in HALVES}
    optimizers = {half: (torch.optim.Adam(model.parameters(), lr=lr_values[half], fused=True,
                                          capturable=args.cuda_graph) if fused
                         else torch.optim.Adam(model.parameters(), lr=learning_rate))
                  for half, model in models.items()}
    scheduled = {half: (torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=learning_rate)
                        if args.cuda_graph else optimizer)
                 for half, optimizer in optimizers.items()}
    schedulers = {half: torch.optim.lr_scheduler.CosineAnnealingLR(scheduled[half],
                                                                   T_max=args.iterations)
                  for half in HALVES}

    # The residual is drawn from the training runs only, never the held-out ones.
    trained = [run for r, run in enumerate(runs.runs) if r not in runs.held]
    held = [run for r, run in enumerate(runs.runs) if r in runs.held]
    residual_args = (runs.config, runs.shape, power_samples, norm, args.max_power, runs.snap_dt,
                     runs.max_rise, (runs.steps - 1) * runs.snap_dt, args.physics_batch)
    physics_weight = args.physics_weight
    physics = (SolverResidual(trained, *residual_args, args.seed, device, dtype)
               if physics_weight > 0 else None)
    held_physics, residual_draws, initial_draws = None, [], []
    if args.val_residual > 0:
        held_physics = SolverResidual(held, *residual_args, args.seed + 4, device, dtype)
        residual_draws = [torch.as_tensor(held_physics.pack(), device=device) if args.cuda_graph
                          else held_physics.draw()
                          for _ in range(math.ceil(args.val_residual / args.physics_batch))]
        # val_physics_n0/'s pairs: every held-out run's first step, taken without the
        # generator, in whole draws, the last filled up with copies weighted 0.
        firsts = held_physics.initial_pairs()
        for start in range(0, len(firsts), args.physics_batch):
            chunk = firsts[start : start + args.physics_batch]
            weight = (torch.arange(args.physics_batch, device=device) < len(chunk)).to(dtype)
            chunk = chunk + [chunk[-1]] * (args.physics_batch - len(chunk))
            initial_draws.append((torch.as_tensor(held_physics.pack(chunk), device=device)
                                  if args.cuda_graph else held_physics.draw(chunk), weight))
        residual_initial = sum(int((held_physics.packed_initial(drawn) if args.cuda_graph
                                    else held_physics.initial(drawn)).sum())
                               for drawn in residual_draws)
    val_tally = held_physics.tally() if held_physics else None
    first_tally = held_physics.tally() if held_physics else None
    align_every = (args.align_every if args.align_every is not None
                   else ALIGN_EVERY if physics_weight > 0 else 0)
    if args.align_curvature and align_every <= 0:
        raise SystemExit("--align-curvature needs --align-every")

    run_name = args.run_name or make_run_name(MODEL_NAME, args.tag)
    run_dir = resolve_run_dir(args.logdir, run_name)
    # The halves are named as their own trainers name them, with this run's tag and time.
    suffix = run_name[len(MODEL_NAME):] if run_name.startswith(f"{MODEL_NAME}-") else f"-{run_name}"
    paths = {"base": resolve_checkpoint_path(args.base_checkpoint, "segnet", f"segnet{suffix}"),
             "patch": resolve_checkpoint_path(args.patch_checkpoint, "pksegnet", f"pksegnet{suffix}")}
    best = {half: BestCheckpoint(path, mode="min") for half, path in paths.items()}
    writer = SummaryWriter(log_dir=str(run_dir))

    zero_args = dict(norm=norm, area=tuple(args.area), jump_speed=args.jump_speed,
                     max_jump=args.max_jump, power_range=runs.power_range, snap_dt=runs.snap_dt,
                     device=device, dtype=dtype)
    # A fixed set of no-heat segments, drawn once, to report how close to ambient
    # the base keeps them.
    probe = zero_segments(64, generator=torch.Generator(device=device).manual_seed(args.seed + 1),
                          **zero_args)

    @torch.no_grad()
    def zero_error() -> float:
        kind, theta, power, index = probe
        count = kind.numel()
        predicted = base(kind, theta, power[:, None].expand(-1, power_samples),
                         torch.zeros(count, device=device, dtype=dtype),
                         torch.arange(count, device=device), index, count)
        return float((predicted - AMBIENT_TEMPERATURE).abs().mean())

    @torch.no_grad()
    def val_residual() -> tuple[float, float, dict, dict]:
        """``(scaled mean square, root mean square in K)`` of the residual over ``residual_draws``,
        and the :meth:`~models._segresidual.ResidualTally.summary` of those pairs and of
        ``initial_draws``' counted ones."""
        total = seen = 0.0
        val_tally.reset()
        first_tally.reset()
        for drawn in residual_draws:
            residual = held_physics.residual(blend, drawn)
            total = total + residual.pow(2).sum()
            seen += residual.numel()
            val_tally.add(held_physics.stats(residual, held_physics.initial(drawn)))
        mean = float(total) / max(seen, 1.0)
        for drawn, weight in initial_draws:
            residual = held_physics.residual(blend, drawn)
            first_tally.add(held_physics.stats(residual, held_physics.initial(drawn)), weight)
        return mean, math.sqrt(mean) / held_physics.scale, val_tally.summary(), first_tally.summary()

    def weier_losses(rows: Tensor, inputs: tuple) -> dict[str, Tensor]:
        """Each half's ``loss/weier_<half>``: its branch on snapshots ``inputs`` (kind, theta, power,
        time index) against the weights fitted to their rows ``rows``."""
        wanted, kappa = runs.weier_target[rows], runs.weier_kappa[rows]
        return {half: weight_loss(model.segcell.codes(*inputs)[2], wanted, kappa, weier, runs.max_rise)
                for half, model in models.items()}

    @torch.no_grad()
    def weier_error() -> dict[str, float]:
        """Each half's fit to the fitted kernel weights over the held-out snapshots, as ``loss/weier_<half>`` has it."""
        index = torch.as_tensor(runs.val_rows, device=device)
        kind, theta, power, _, _, time_index, _ = runs.inputs(index)
        return {half: float(value)
                for half, value in weier_losses(index, (kind, theta, power, time_index)).items()}

    print(f"[setup] tensorboard run -> {run_dir}")
    print(f"[setup] checkpoints     -> {paths['base']}")
    print(f"[setup]                    {paths['patch']}")
    for half, (rest, embedding) in counts.items():
        print(f"[setup] {half}: params {rest} non-embedding + {embedding} embedding = {rest + embedding}")
    print(f"[setup] device={device}  smooth_init={not args.no_smooth_init}  time_mode=segment")
    power_note = "P(t) varying" if runs.varying else f"{runs.power:g} W"
    print(f"[setup] {len(runs.runs)} segment runs at {power_note} "
          f"({len(runs.held)} held out); {len(runs.train_rows)} train / "
          f"{len(runs.val_rows)} val snapshots; steps={runs.steps} (dt={runs.snap_dt:g} s)")
    if args.early_snapshots:
        print(f"[setup] of those, {runs.early_snapshots} early snapshots from {EARLY_FILE} "
              f"(inside the first {runs.snap_dt:g} s), drawn like the rest")
    if args.offgrid_snapshots:
        print(f"[setup] of those, {runs.offgrid_snapshots} off-grid snapshots from {OFFGRID_FILE} "
              f"(between the later {runs.snap_dt:g} s ones), drawn like the rest")
    field_gb = sum(int(np.prod(f.shape)) for f in runs.fields) * 4 / 2**30
    print(f"[setup] fields: {field_gb:.2f} GB "
          + ("memory-mapped from T_float32*.npy, a batch at a time to the device"
             if runs.storage == "disk" else f"on {device}"))
    print(f"[setup] grid={runs.shape}  alpha={diffusivity:.4g} m^2/s  bottom={args.bottom}  "
          f"T_rise={runs.max_rise:.1f} K  p in [{runs.power_range[0]:.3f}, {runs.power_range[1]:.3f}]")
    print(f"[setup] batch={args.batch_snapshots} real (both halves) + {args.zero_samples} no-heat "
          f"segments (base)  {args.iterations} iterations  lr={learning_rate:g}, an Adam each")
    width = patch.segcell.box_width
    print(f"[setup] base: loss and val leave out lit nodes nearer the beam than {band[0] * 1e3:g} mm; "
          f"patch: loss and val on lit nodes nearer than {band[1] * 1e3:g} mm, on the {width}x{width} "
          f"box about each beam ({width * width * runs.shape[2]} of {nodes} nodes)")
    print("[setup] selection: blended field, every node of the held-out snapshots")
    if args.gate:
        print(f"[setup] gate: {gate['kind']} on lit straight moves, both halves, "
              f"sigma={gate['soft_core'] * 1e3:g} mm"
              + (f", alpha={gate['diffusivity']:.4g} m^2/s, d={gate['thickness'] * 1e3:g} mm, "
                 f"{gate['images']} images either side" if gate["kind"] == "rosenthal" else "")
              + f"; floor p starts at {float(base.segcell.gate_offset):g}")
    if weier and args.weier_rank:
        rho = torch.tensor(weier["radiation"]["ratio"], dtype=torch.float64)
        lost = float((rho - modes[0] @ modes[1]).norm() / rho.norm())
        print(f"[setup] weier: {args.weier} age bins on lit straight moves, both halves, the solver's "
              f"own Green function, a laser and a radiation kernel each; ages {weier['ages'][1]} .. "
              f"{weier['ages'][-1]} steps ({weier['edges'][-1]:.3g} s); laser weights W q, the "
              f"radiation's W q P (a0 + (N b)(M t)) on {args.weier_rank} directions of the training "
              f"snapshots' ratios ({modes_time:.1f} s), the same P in both; |rho - P P^T rho| / |rho| = "
              f"{lost:.3g}; no branch fit (--weier-weight unused)")
    elif weier and args.weier_basis:
        ratio = weier["radiation"]["ratio"]
        print(f"[setup] weier: {args.weier} age bins on lit straight moves, both halves, the solver's "
              f"own Green function, a laser and a radiation kernel each; ages {weier['ages'][1]} .. "
              f"{weier['ages'][-1]} steps ({weier['edges'][-1]:.3g} s); each branch fitted to "
              f"{WEIER_BASIS_FILE} x {args.weier_weight:g} (horizon {weier_fit['horizon']:.3f} s); "
              f"weights as ratios to W q, the radiation's from its corpus ratio "
              f"({min(ratio):.3g} .. {max(ratio):.3g})")
    elif weier:
        edges = weier["edges"]
        print(f"[setup] weier: {args.weier} heat kernels on lit straight moves, both halves, age bins "
              f"{edges[1]:.3g} .. {edges[-1]:.3g} s (log-uniform in depth spread); each branch fitted "
              f"to {WEIER_FILE} x {args.weier_weight:g} (ridge {weier_fit['ridge']:g}, horizon "
              f"{weier_fit['horizon']:.3f} s)"
              + ("; weights as ratios to the free-space ones, W q (1 + MLP_w(q))"
                 if args.weier_free else ""))
    if physics:
        print(f"[setup] physics: solver-step residual on the blended field x {physics_weight:g}, "
              f"{args.physics_batch} (run, step) pairs a step from {int(physics.counts.sum())} "
              f"(dt={physics.dt:g} s), scaled by {physics.scale:.4g}")
    split_by = physics or held_physics
    if split_by:
        inner, bottom, top, side = split_by.region_nodes
        grid_nodes = sum(split_by.region_nodes)
        print(f"[setup] physics split: R = lambda_PDE PDE + IC + lambda_BC BC, lambda_PDE = "
              f"{inner}/{grid_nodes}, lambda_BC = {bottom + top + side}/{grid_nodes} "
              f"(bottom {bottom}, top {top}, side {side} nodes)")
    if held_physics:
        print(f"[setup] val residual over {len(residual_draws) * args.physics_batch} held-out pairs "
              f"({residual_initial} at n = 0); val_physics_n0/ over the first step of "
              f"{len(held_physics.initial_pairs())} held-out runs")

    progress = tqdm(range(1, args.iterations + 1), desc=MODEL_NAME, unit="it",
                    disable=args.no_progress, dynamic_ncols=True)
    grad_norm = {half: torch.zeros((), device=device, dtype=dtype) for half in HALVES}
    physics_loss = torch.zeros((), device=device, dtype=dtype)
    # physics_step/'s pairs (the last step's stats), physics_window/ and the rest over the
    # steps since the last log, and the loss/ and grad_norm/ scalars' *_window/ and *_max/.
    physics_stats = torch.zeros(args.physics_batch, 9, device=device, dtype=dtype)
    step_tally = physics.tally() if physics else None
    window_tally = physics.tally() if physics else None
    window = Window([f"loss/{half}" for half in HALVES]
                    + ([f"loss/weier_{half}" for half in HALVES] if fit_weier else [])
                    + [f"grad_norm/{half}" for half in HALVES], device, dtype)

    def window_values(losses: dict, weiers: dict, norms: dict) -> Tensor:
        """One step's :attr:`Window.names` values."""
        return torch.stack([losses[half] for half in HALVES]
                           + ([weiers[half] for half in HALVES] if fit_weier else [])
                           + [norms[half] for half in HALVES]).detach()

    skipped = {half: torch.zeros((), dtype=torch.long, device=device) for half in HALVES}
    train_rows = torch.as_tensor(runs.train_rows, device=device)

    def draw() -> Tensor:
        return train_rows[torch.randint(len(runs.train_rows), (args.batch_snapshots,),
                                        generator=generator, device=device)]

    # The --align-every probe: one step's snapshots, no-heat segments and residual pairs,
    # drawn once on generators of its own, so that it only watches -- training draws the same
    # batches with it on or off -- and only the parameters move between measurements.
    aligned = None
    if align_every > 0:
        align_generator = torch.Generator(device=device).manual_seed(args.seed + 5)
        align_rows = train_rows[torch.randint(len(runs.train_rows), (args.batch_snapshots,),
                                              generator=align_generator, device=device)]
        (kind, theta, power, elapsed, owner, index, count), target = runs.batch(align_rows.tolist())
        origin = patch.segcell.box_origin(kind, theta)
        align_patch = ((kind, theta, power, index, *origin), patch.crop_box(target, *origin),
                       patch.crop_box((region(kind, theta) > 0).to(dtype), *origin))
        if args.zero_samples:
            zk, zt, zp, zi = zero_segments(args.zero_samples, generator=align_generator, **zero_args)
            kind = torch.cat([kind, zk]); theta = torch.cat([theta, zt])
            power = torch.cat([power, zp[:, None].expand(-1, power_samples)])
            elapsed = torch.cat([elapsed, torch.zeros_like(zi)])
            owner = torch.cat([owner, count + torch.arange(args.zero_samples, device=device)])
            index = torch.cat([index, zi])
            target = torch.cat([target, torch.full((args.zero_samples, nodes),
                                                   AMBIENT_TEMPERATURE, device=device)])
            count += args.zero_samples
        align_base = ((kind, theta, power, elapsed, owner, index, count), target,
                      (region(kind, theta) < 1).to(dtype))
        align_residual = SolverResidual(trained, *residual_args, args.seed + 6, device, dtype)
        aligned = (align_rows, align_base, align_patch, align_residual.draw())
        align_terms = ("data", "pde", "weier") if fit_weier else ("data", "pde")
        align_weights = SimpleNamespace(data=1.0, pde=physics_weight, weier=args.weier_weight)
        # Each half's last measurement, for the second-order family; None keeps it first-order.
        align_state = {half: {} for half in HALVES} if args.align_curvature else None
        print(f"[setup] align: every {align_every} iterations, each half's {', '.join(align_terms)} "
              f"gradients apart on a fixed probe ({args.batch_snapshots} snapshots + "
              f"{args.zero_samples} no-heat segments, {args.physics_batch} residual pairs)"
              + ("; with the curvature family" if args.align_curvature else ""))

    def align(iteration: int) -> None:
        """Each half's terms on the probe, differentiated apart (:func:`utils.gradient_alignment`)."""
        rows, (inputs, target, keep), (patch_rows, patch_target, patch_keep), pairs = aligned
        data = {"base": masked_loss(base(*inputs), target, keep, runs.max_rise),
                "patch": masked_loss(patch.box_fields(*patch_rows), patch_target, patch_keep,
                                     runs.max_rise)}
        pde = align_residual.loss(blend, pairs)
        fitted = weier_losses(rows, patch_rows[:4]) if fit_weier else {}
        for half, model in models.items():
            components = {"data": data[half], "pde": pde, **({"weier": fitted[half]} if fit_weier else {})}
            metrics = gradient_alignment(components, model.parameters(), align_weights, align_terms,
                                         None if align_state is None else align_state[half])
            for name, value in metrics.items():
                writer.add_scalar(f"{alignment_group(name)}_{half}/{name}", value, iteration)
            cosines = " ".join(f"{key.removeprefix('cos_')}={metrics[key]:+.3f}"
                               for key in ("cos_data_pde", "cos_data_weier", "cos_pde_weier",
                                           "cos_data_physics") if key in metrics)
            norms = " ".join(f"{term}={metrics[f'gnorm_{term}']:.2e}"
                             for term in align_terms if f"gnorm_{term}" in metrics)
            ratio = metrics.get("norm_ratio_physics_data")
            progress.write(f"[align {half:5s} {iteration:6d}] cos {cosines} | |g| {norms}"
                           + ("" if ratio is None else f" | w|g| phys/data={ratio:.3e}"))
            # Absent on the first measurement, which has nothing to difference against.
            curvature = " ".join(f"{term}={metrics[f'curv_{term}']:+.2e}"
                                 for term in align_terms if f"curv_{term}" in metrics)
            if curvature:
                progress.write(f"[curv  {half:5s} {iteration:6d}] sTy {curvature} "
                               f"| total={metrics.get('curv_total', 0.0):+.2e} "
                               f"| |s|={metrics.get('snorm', 0.0):.2e}")

    scorer = None
    if args.cuda_graph:
        # The step as two CUDA graphs: one makes the batch (and draws the no-heat segments),
        # the other fits it. The next step's rows are drawn between them, and the residual's
        # pairs after those, where the plain loop below draws them, so both generators hand
        # out the same batches.
        step_index = torch.zeros(args.batch_snapshots, dtype=torch.long, device=device)
        step_target = torch.full((args.batch_snapshots, nodes), AMBIENT_TEMPERATURE,
                                 device=device, dtype=dtype)
        step_loss = {half: torch.zeros((), device=device, dtype=dtype) for half in HALVES}
        step_norm = {half: torch.zeros((), device=device, dtype=dtype) for half in HALVES}
        step_physics = torch.zeros((), device=device, dtype=dtype)
        step_stats = torch.zeros(args.physics_batch, 9, device=device, dtype=dtype)
        step_weier ={half: torch.zeros((), device=device, dtype=dtype) for half in HALVES}
        step_pairs = torch.zeros(physics.pack_size, device=device, dtype=dtype) if physics else None

        def make_batch() -> tuple:
            kind, theta, power, _, owner, index, count = runs.inputs(step_index)
            target = step_target
            origin = patch.segcell.box_origin(kind, theta)
            patch_batch = ((kind, theta, power, index, *origin), patch.crop_box(target, *origin),
                           patch.crop_box((region(kind, theta) > 0).to(dtype), *origin))
            if args.zero_samples:
                zk, zt, zp, zi = zero_segments(args.zero_samples, generator=generator, **zero_args)
                kind = torch.cat([kind, zk]); theta = torch.cat([theta, zt])
                power = torch.cat([power, zp[:, None].expand(-1, power_samples)])
                owner = torch.cat([owner, count + torch.arange(args.zero_samples, device=device)])
                index = torch.cat([index, zi])
                target = torch.cat([target, torch.full((args.zero_samples, nodes),
                                                       AMBIENT_TEMPERATURE, device=device)])
                count += args.zero_samples
            keep = (region(kind, theta) < 1).to(dtype)
            return (kind, theta, power, owner, index, count, target, keep), patch_batch

        def fit(batch: tuple) -> None:
            (kind, theta, power, owner, index, count, target, keep), patch_batch = batch
            patch_rows, patch_target, patch_keep = patch_batch
            loss = {"base": masked_loss(base.heated_alone(kind, theta, power, owner, index, count),
                                        target, keep, runs.max_rise),
                    "patch": masked_loss(patch.box_fields(*patch_rows), patch_target, patch_keep,
                                         runs.max_rise)}
            total = loss["base"] + loss["patch"]
            if fit_weier:
                # Each branch on the snapshots alone: the no-heat segments have no fitted weights.
                weier_loss = weier_losses(step_index, patch_rows[:4])
                total = total + args.weier_weight * (weier_loss["base"] + weier_loss["patch"])
            if physics:
                residual = physics.packed_residual(blend, step_pairs)
                physics_loss = residual.pow(2).mean()  # physics.packed_loss, its residual kept
                total = total + physics_weight * physics_loss
                step_physics.copy_(physics_loss.detach())
                step_stats.copy_(physics.stats(residual.detach(), physics.packed_initial(step_pairs)))
                window_tally.add(step_stats)
            total.backward()
            for half, model in models.items():
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                own = (loss[half] + args.weier_weight * weier_loss[half]) if fit_weier else loss[half]
                finite = torch.isfinite(gradient_norm) & torch.isfinite(own)
                optimizers[half].found_inf = (~finite).float()
                optimizers[half].step()
                skipped[half].add_(~finite)
                step_loss[half].copy_(loss[half].detach())
                step_norm[half].copy_(gradient_norm)
                if fit_weier:
                    step_weier[half].copy_(weier_loss[half].detach())
            window.add(window_values(step_loss, step_weier, step_norm))

        # Warm up off the graph (cuBLAS, Adam's state) on a drawn set of pairs, then put
        # back all that moved.
        weights = {half: [p.detach().clone() for p in model.parameters()]
                   for half, model in models.items()}
        drawn = generator.get_state()
        if physics:
            pairs = physics.rng.bit_generator.state
            step_pairs.copy_(torch.as_tensor(physics.pack(), device=device))
            physics.rng.bit_generator.state = pairs
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                fit(make_batch())
        torch.cuda.current_stream().wait_stream(side)
        with torch.no_grad():
            for half, model in models.items():
                for p, w in zip(model.parameters(), weights[half]):
                    p.copy_(w)
                for state in optimizers[half].state.values():
                    for value in state.values():
                        value.zero_()
        for tally in skipped.values():
            tally.zero_()
        window.reset()
        if window_tally:
            window_tally.reset()
        del weights
        make_graph, fit_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        if args.zero_samples:
            make_graph.register_generator_state(generator)
        with torch.cuda.graph(make_graph):
            batch = make_batch()
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(fit_graph):
            fit(batch)
        generator.set_state(drawn)
        scorer = GraphScore(blend, runs, runs.val_rows, region)

        if held_physics:
            # The val residual: one draw captured, replayed over residual_draws.
            residual_pairs = residual_draws[0].clone()
            residual_total = torch.zeros((), device=device, dtype=dtype)
            residual_stats = torch.zeros(args.physics_batch, 9, device=device, dtype=dtype)

            def add_residual() -> None:
                residual = held_physics.packed_residual(blend, residual_pairs)
                residual_total.add_(residual.pow(2).sum())
                residual_stats.copy_(held_physics.stats(residual,
                                                        held_physics.packed_initial(residual_pairs)))

            side.wait_stream(torch.cuda.current_stream())
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(2):
                    add_residual()
            torch.cuda.current_stream().wait_stream(side)
            residual_graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(residual_graph):
                add_residual()

            @torch.no_grad()
            def val_residual() -> tuple[float, float, dict, dict]:
                """``(scaled mean square, root mean square in K)`` of the residual over ``residual_draws``,
                and the :meth:`~models._segresidual.ResidualTally.summary` of those pairs and of
                ``initial_draws``' counted ones."""
                residual_total.zero_()
                val_tally.reset()
                first_tally.reset()
                for packed in residual_draws:
                    residual_pairs.copy_(packed)
                    residual_graph.replay()
                    val_tally.add(residual_stats)
                mean = float(residual_total) / (len(residual_draws) * args.physics_batch * nodes)
                # The first steps on the same graph; what they add to residual_total is not read.
                for packed, weight in initial_draws:
                    residual_pairs.copy_(packed)
                    residual_graph.replay()
                    first_tally.add(residual_stats, weight)
                return mean, math.sqrt(mean) / held_physics.scale, val_tally.summary(), first_tally.summary()
        print(f"[setup] cuda graph: training step, val chunks"
              f"{' and val residual' if held_physics else ''} captured "
              f"({torch.cuda.memory_reserved(device) / 2**30:.1f} GB reserved)")

    prefetch = Prefetch(runs, args.batch_snapshots)
    upcoming = draw()
    prefetch.put(upcoming)
    for iteration in progress:
        base.train()
        patch.train()
        # Measured before the step, at the parameters it is about to move away from.
        if aligned and (iteration % align_every == 0 or iteration == 1):
            align(iteration)
        if args.cuda_graph:
            prefetch.get_into(step_index, step_target)
            make_graph.replay()
            if iteration < args.iterations:
                prefetch.put(draw())
            if physics:
                physics.draw_into(step_pairs)
            fit_graph.replay()
            loss, grad_norm, physics_loss, weier_loss = step_loss, step_norm, step_physics, step_weier
            physics_stats = step_stats
            for half in HALVES:
                scheduled[half].step()
                schedulers[half].step()
                lr_values[half].fill_(schedulers[half].get_last_lr()[0])
        else:
            (kind, theta, power, elapsed, owner, index, count), target = prefetch.get()
            batch_rows = upcoming
            # The patch's rows: the snapshots alone, as pksegnet (no no-heat segments) reads them.
            origin = patch.segcell.box_origin(kind, theta)
            patch_rows = (kind, theta, power, index, *origin)
            patch_target = patch.crop_box(target, *origin)
            patch_keep = patch.crop_box((region(kind, theta) > 0).to(dtype), *origin)
            if args.zero_samples:
                zk, zt, zp, zi = zero_segments(args.zero_samples, generator=generator, **zero_args)
                kind = torch.cat([kind, zk]); theta = torch.cat([theta, zt])
                power = torch.cat([power, zp[:, None].expand(-1, power_samples)])
                elapsed = torch.cat([elapsed, torch.zeros_like(zi)])
                owner = torch.cat([owner, count + torch.arange(args.zero_samples, device=device)])
                index = torch.cat([index, zi])
                target = torch.cat([target, torch.full((args.zero_samples, nodes),
                                                       AMBIENT_TEMPERATURE, device=device)])
                count += args.zero_samples
            # The next step's rows, drawn after this step's no-heat segments, as segnet draws them.
            if iteration < args.iterations:
                upcoming = draw()
                prefetch.put(upcoming)
            drawn = physics.draw() if physics else None
            keep = (region(kind, theta) < 1).to(dtype)

            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            loss = {"base": masked_loss(base(kind, theta, power, elapsed, owner, index, count),
                                        target, keep, runs.max_rise),
                    "patch": masked_loss(patch.box_fields(*patch_rows), patch_target, patch_keep,
                                         runs.max_rise)}
            total = loss["base"] + loss["patch"]
            if fit_weier:
                # Each branch on the snapshots alone: the no-heat segments have no fitted weights.
                weier_loss = weier_losses(batch_rows, patch_rows[:4])
                total = total + args.weier_weight * (weier_loss["base"] + weier_loss["patch"])
                weier_loss = {half: value.detach() for half, value in weier_loss.items()}
            if physics:
                residual = physics.residual(blend, drawn)
                physics_loss = residual.pow(2).mean()  # physics.loss, its residual kept
                total = total + physics_weight * physics_loss
                physics_loss = physics_loss.detach()
                physics_stats = physics.stats(residual.detach(), physics.initial(drawn))
                window_tally.add(physics_stats)
            total.backward()
            for half, model in models.items():
                grad_norm[half] = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                own = (loss[half] + args.weier_weight * weier_loss[half]) if fit_weier else loss[half]
                finite = torch.isfinite(grad_norm[half]) & torch.isfinite(own)
                if fused:
                    optimizers[half].found_inf = (~finite).float()  # 1: Adam leaves the step undone
                    optimizers[half].step()
                elif finite:
                    optimizers[half].step()
                skipped[half] += ~finite
                schedulers[half].step()
            window.add(window_values(loss, weier_loss if fit_weier else {}, grad_norm))
        window.steps += 1

        if iteration % args.scalar_every == 0 or iteration == 1:
            values = {half: loss[half].detach().item() for half in HALVES}
            for half in HALVES:
                writer.add_scalar(f"loss/{half}", values[half], iteration)
                writer.add_scalar(f"grad_norm/{half}", float(grad_norm[half]), iteration)
            if physics:
                writer.add_scalar("loss/physics", float(physics_loss), iteration)
                step_tally.reset()
                step_tally.add(physics_stats)
                for name, value in step_tally.summary()["mean"].items():
                    writer.add_scalar(f"physics_step/{name}", value, iteration)
                summary = window_tally.summary()
                for kind, group in (("mean", "physics_window"), ("cond", "physics_cond"),
                                    ("pairs", "physics_cond"), ("rms_K", "physics_rms_K"),
                                    ("max_K", "physics_max_K")):
                    for name, value in summary[kind].items():
                        writer.add_scalar(f"{group}/{name}", value, iteration)
                window_tally.reset()
            if fit_weier:
                for half in HALVES:
                    writer.add_scalar(f"loss/weier_{half}", float(weier_loss[half]), iteration)
            for name, mean, peak in window.read():
                group, key = name.split("/")
                writer.add_scalar(f"{group}_window/{key}", mean, iteration)
                writer.add_scalar(f"{group}_max/{key}", peak, iteration)
            window.reset()
            writer.add_scalar("lr",schedulers["base"].get_last_lr()[0], iteration)
            progress.set_postfix(base=f"{values['base']:.3e}", patch=f"{values['patch']:.3e}",
                                 best=f"{best['base'].best:.2f}K")

        if iteration % args.log_every == 0 or iteration == 1:
            base.eval()
            patch.eval()
            val = scorer() if scorer else score(blend, runs, runs.val_rows, region)
            zero = zero_error()
            for group, name in (("val", "blend"), ("val_base", "base"), ("val_patch", "patch")):
                writer.add_scalar(f"{group}/rmse", val[name]["rmse"], iteration)
                writer.add_scalar(f"{group}/mae", val[name]["mae"], iteration)
                writer.add_scalar(f"{group}/max_error", val[name]["max"], iteration)
            writer.add_scalar("zero/mae", zero, iteration)
            note = "".join(f"  skipped {half}={int(skipped[half])}" for half in HALVES if skipped[half])
            progress.write(
                f"[{iteration:6d}] data base={loss['base'].detach().item():.4e} "
                f"patch={loss['patch'].detach().item():.4e} "
                f"{f'physics={float(physics_loss):.4e} ' if physics else ''}"
                f"|grad| base={float(grad_norm['base']):8.2e} patch={float(grad_norm['patch']):8.2e}"
                f"{note}")
            progress.write(
                f"[{iteration:6d}] val blend RMSE={val['blend']['rmse']:7.3f}K "
                f"MAE={val['blend']['mae']:6.3f}K (max {val['blend']['max']:7.1f}K) "
                f"| base RMSE={val['base']['rmse']:7.3f}K | patch RMSE={val['patch']['rmse']:7.3f}K "
                f"| no-heat MAE={zero:6.3f}K")
            if held_physics:
                mean, kelvin, held_split, first_split = val_residual()
                writer.add_scalar("val/residual", mean, iteration)
                writer.add_scalar("val/residual_K", kelvin, iteration)
                for name, value in held_split["mean"].items():
                    writer.add_scalar(f"val_physics/{name}", value, iteration)
                for kind in ("rms_K", "max_K"):
                    for name, value in held_split[kind].items():
                        writer.add_scalar(f"val_physics/{name}_{kind}", value, iteration)
                if "IC" in first_split["cond"]:
                    writer.add_scalar("val_physics_n0/IC", first_split["cond"]["IC"], iteration)
                    for kind in ("rms_K", "max_K"):
                        writer.add_scalar(f"val_physics_n0/IC_{kind}", first_split[kind]["IC"], iteration)
                held_mean = held_split["mean"]
                progress.write(f"[resid {iteration:6d}] val residual={mean:.4e} "
                               f"({kelvin:.4f} K a step) | PDE={held_mean['PDE']:.4e} "
                               f"IC={held_mean['IC']:.4e} BC={held_mean['BC']:.4e} | first steps "
                               f"IC={first_split['cond'].get('IC', math.nan):.4e} "
                               f"({first_split['rms_K'].get('IC', math.nan):.4f} K a step)")
            if fit_weier:
                fitted = weier_error()
                for half in HALVES:
                    writer.add_scalar(f"val/weier_{half}", fitted[half], iteration)
                progress.write(f"[weier {iteration:6d}] base={float(weier_loss['base']):.3e} "
                               f"(val {fitted['base']:.3e}) patch={float(weier_loss['patch']):.3e} "
                               f"(val {fitted['patch']:.3e})")
            common = {
                "bounds": torch.tensor([[0.0, domain[0] * MM], [0.0, domain[1] * MM],
                                        [0.0, domain[2] * MM],
                                        [0.0, (runs.steps - 1) * runs.snap_dt]]),
                "field_shape": (runs.shape[2], runs.shape[1], runs.shape[0]),
                "holdout_power": runs.power,
                "varying_power": runs.varying,
                "early_snapshots": args.early_snapshots,
                "offgrid_snapshots": args.offgrid_snapshots,
                "band": list(band),
                "max_power": args.max_power,
            }
            for half, (other, region_name, model_class) in (
                    ("base", ("patch", "ceded", SegNet)), ("patch", ("base", "patch", PkSegNet))):
                rest, embedding = counts[half]
                best[half].update(
                    val["blend"]["rmse"],
                    {
                        "model": models[half].state_dict(),
                        "architecture": architectures[half],
                        **common,
                        "val_rmse": val[half]["rmse"],
                        "region": region_name,
                        "model_class": model_class.__name__,
                        "params_non_embedding": rest,
                        "params_embedding": embedding,
                        **({"weier_loss": {"weight": args.weier_weight, **weier_fit}} if fit_weier else {}),
                        "joint": {
                            "partner": paths[other].name,
                            "blend_val_rmse": val["blend"]["rmse"],
                            "physics_weight": physics_weight,
                            "physics_batch": args.physics_batch if physics else None,
                        },
                    },
                    step=iteration,
                )

    progress.close()
    prefetch.close()
    base.eval()
    patch.eval()
    val = scorer() if scorer else score(blend, runs, runs.val_rows, region)
    writer.add_hparams(
        {"lr": learning_rate, "iterations": args.iterations,
         "hidden": str(tuple(args.hidden)), "latent_dim": args.latent_dim, "z_dim": args.z_dim,
         "embed_dim": args.embed_dim, "power_samples": power_samples,
         "smooth_init": not args.no_smooth_init, "batch": args.batch_snapshots,
         "bottom": args.bottom,
         "hidden_straight": str(args.hidden_straight), "hidden_rotation": str(args.hidden_rotation),
         "hidden_branch": str(args.hidden_branch),
         "zero_samples": args.zero_samples, "early_snapshots": args.early_snapshots,
         "offgrid_snapshots": args.offgrid_snapshots, "band": str(band),
         "gate": str(args.gate), "physics_weight": physics_weight,
         "physics_batch": args.physics_batch,
         **({"cuda_graph": True} if args.cuda_graph else {}),
         **({"weier": args.weier, "weier_weight": args.weier_weight} if weier else {}),
         **({"weier_free": True} if args.weier_free else {}),
         **({"weier_basis": True} if args.weier_basis else {}),
         **({"weier_rank": args.weier_rank} if args.weier_rank else {}),
         **({"align_every": align_every} if align_every else {}),
         **({"align_curvature": True} if args.align_curvature else {})},
        {"hparam/val_rmse": best["base"].best},
    )
    writer.close()
    print(f"[done] final val blend RMSE {val['blend']['rmse']:.3f} K  MAE {val['blend']['mae']:.3f} K  "
          f"| base {val['base']['rmse']:.3f} K | patch {val['patch']['rmse']:.3f} K  "
          f"no-heat MAE {zero_error():.3f} K")
    print(f"[done] best val blend RMSE {best['base'].best:.3f} K at step {best['base'].step}")
    for half in HALVES:
        print(f"[done]   {half} -> {paths[half]}")
