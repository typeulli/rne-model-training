"""Loss, validation RMSE and worst-case error for the four `P`-blind controls.

Every number is recomputed from the checkpoints rather than read back out of
``runs/``. A TensorBoard ``loss/train`` is whatever one random batch happened to
score at the step it was written; the objective here is evaluated over *every*
row of the split, so two models differ by their weights and by nothing else.
The three columns are the three series the training loops log -- the objective,
``val/rmse`` and ``val/max_error`` -- with the objective and the worst case also
reported on the training half, which those loops never measure in full.

The models are the `P`-blind family, an ablation in which each one differs from
its neighbour by exactly one thing:

``cmlp``    dense stack, data MSE, no prior at all -- the floor
``cpimlp``  the same stack fitted against the heat equation as well
``cgmlp``   the same stack, output gated by a Gaussian on the moving beam
``cjmlp``   the same gate, but the analytic travelling-source *field* instead

**The three columns.** ``loss`` is the scaled mean squared error
``mean(((T_hat - T) / dT)^2)`` that :class:`~models.cmlp.loss.ScaledMSELoss`
computes, with ``dT`` the characteristic temperature rise the checkpoint carries
as its ``temperature_scale`` buffer. For ``cmlp``, ``cgmlp`` and ``cjmlp`` that
term *is* the whole training objective; for ``cpimlp`` it is its ``data``
component, divided by the same constant, so the column means one thing across
all four. ``rmse`` and ``max`` are that same residual in Kelvin, unscaled.

**The two gate scalars.** ``cgmlp`` and ``cjmlp`` add exactly two learnable
scalars to the dense stack, and they are what the gate is steered by::

    T_hat = T_amb + dT * (net(t, z, y, x) * G + b),   G = gate + p

``p`` is the floor the gate relaxes to away from the beam -- at ``p = 0`` the
network is switched off everywhere the beam is not, and a large ``p`` washes the
prior out -- and ``b`` is the gate-independent offset, the only route the model
has to a temperature away from the beam. Both start at fixed values (``p = 0.5``,
``b = 0``) and training moves them, so the trained pair says how much of the
prior survived the fit. ``cmlp`` and ``cpimlp`` have no gate and so neither.

**All of `cpimlp`'s losses.** The PINN objective is a weighted sum of six
residuals, and the table prints each one unweighted, its weight, its weighted
contribution and its share of the total, using the weights and the
non-dimensionalising scales stored in the checkpoint itself. Only ``data`` and
``ic`` are read off simulation rows; ``pde``, ``bottom``, ``top`` and
``surrounding`` are enforced on points sampled from the domain, which no row
supplies, so they are averaged over ``--repeats`` fresh draws of the training
batch sizes rather than measured once.

**Reproducing the split.** The splits are by row and drawn from a seeded
generator, so they are recomputed here rather than stored, and a number scored
against the wrong rows is wrong quietly. Three things decide which rows a run
saw, and two of them are written into its name -- the same decoding
``HYPERPARAMS.md`` tabulates, applied here so ``--pick`` is the only flag that
normally has to be set:

``175W``, ``snap0.1``  which corpus, ``data/train_175W[_snap0.1]``, else ``data/train``
``ex1``, ``ex2``       ``--exclude``, the leading time steps dropped before the split
``--seed``, ``--val-fraction``  not in the name; the training defaults are assumed

``--pick`` defaults to ``snap0.1``, the 0.1 s snapshot corpus: the solver writes
eight snapshots 0.4 s apart over the shipped run, which is a coarse clock to fit
a moving source on, and the 0.1 s export is the same scan sampled four times as
often. It is the harder and the more informative corpus -- ``data/train_175W``
holds 1.3 M rows against its 5.1 M, and a model that only has to be right every
0.4 s can carry the beam between snapshots. ``--pick base`` gives the 0.4 s runs.

**One width for all four rows.** ``--pick`` is a substring and the newest match
wins, which is not enough on its own: ``cpimlp`` is the one control fitted at two
hidden-layer widths, and its ``256x4`` snapshot run is the more recent of them,
so a bare ``snap0.1`` puts a 199 k-parameter network in a table whose other three
rows hold 8.7 k. The rows would then differ by two things, and this table exists
to attribute a difference to one. ``--width``, defaulting to ``64x3``, is applied
on top of ``--pick`` for that reason; pass ``--width 256x4`` to read the other
one, or an empty ``--width`` to take whatever ``--pick`` alone lands on.

``--data-dir`` and ``--exclude`` override what the name says, for a checkpoint
named by hand. The device matters too and cannot be inferred: ``torch.randperm``
on CUDA does not agree with ``torch.randperm`` on the CPU, so a run trained on
the GPU has to be scored on one. A checkpoint that ceded a window to a
``cpkmlp`` patch records that window, and it is taken back out of the corpus here
before the split for the same reason it was taken out then.

Whether all of that landed on the run's own rows is then *checked* rather than
assumed: every run stored the validation RMSE it measured, the table recomputes
it, and a row whose two disagree is marked ``*``. It is not a claim that the
weights are wrong -- it means the split could not be reproduced, and the row is
that checkpoint evaluated on *a* split rather than on *its* split. The usual
cause is age. ``torch.randperm`` on CUDA is not stable across PyTorch versions,
so a run old enough to predate the installed one gets a different permutation
from the same seed, and the 10 % of rows that lands in the validation half moves.
On this corpus that is worth about ±0.03 K of RMSE, which is the size of some of
the differences this table is read for -- hence the mark.

Prints to stdout; ``--json`` also writes the whole table to a file.

Examples::

    python scripts/control_losses.py
    python scripts/control_losses.py --pick base
    python scripts/control_losses.py --models cpimlp --width 256x4
    python scripts/control_losses.py --models cgmlp cjmlp --repeats 32
    python scripts/control_losses.py --pick ceded
    python scripts/control_losses.py --json figures/control-losses.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Sequence

# The project's modules live one directory up; `scripts/` is not a package, so
# this puts the root on the path rather than asking every caller to set
# PYTHONPATH. Matches `scripts/show_controls.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch import nn

from dataset import DATA_ROOT, Domain, SimulationDataset
from models import build_agent
from models.cpimlp.dataset import CPiMLPDataset
from models.cpimlp.loss import PINNLoss
from models.cpkmlp.dataset import NODE_TOLERANCE
from models.cpkmlp.laser import BeamPath
from utils import (
    DEFAULT_CHECKPOINT_DIR,
    count_parameters,
    load_checkpoint,
    resolve_device,
)

# `flowview.resolve_checkpoint` is the same picker `scripts/show_controls.py`
# uses, so a table and a figure produced with the same `--pick` are about the
# same weights.
from flowview import resolve_checkpoint

DEFAULT_MODELS = ("cmlp", "cpimlp", "cgmlp", "cjmlp")

# Models whose objective is a sum of residuals rather than one MSE, and which
# therefore get the per-term table. Keyed by name rather than by what the
# checkpoint happens to carry: the sampler below draws the batches `cpimlp`'s
# terms are written against, and no other model's.
PINN_MODELS = ("cpimlp",)

# `models/cpimlp/loss.py` sums the three boundary residuals into `bc` before
# weighting, so those three are printed under it and carry no weight of their own.
BC_TERMS = ("bottom", "top", "surrounding")
WEIGHTED_TERMS = ("data", "pde", "bc", "ic")

# What the gate of each gated control is made of, for the scalar table -- the two
# numbers mean the same thing in both, but they are the floor and offset of
# different shapes.
GATE_KINDS = {
    "cgmlp": "Gaussian on the beam",
    "cjmlp": "moving-source field",
}

# How far the recomputed validation RMSE may sit from the one the run recorded
# before the split is called un-reproduced. A reproduced split agrees to the last
# digit either value is printed to, so this only has to be tight enough to catch
# a different permutation -- which moves the RMSE by a percent or two.
SPLIT_TOLERANCE = 1e-3


# A run name carries the two data-side flags it was trained with, and
# `HYPERPARAMS.md` tabulates the decoding; these are the two entries of that
# table which change what a checkpoint was scored against. Everything else in a
# name -- the widths, the activation, the optimizer -- either rides in the
# checkpoint already or does not touch the rows.
CORPUS_TAGS = ("175W", "snap0.1")
EXCLUDE_TAG = re.compile(r"-ex(\d+)-")


# ---------------------------------------------------------------------------
# Which checkpoint each model is read from
# ---------------------------------------------------------------------------


def pick_checkpoint(model: str, pick: str, width: str) -> Path:
    """:func:`flowview.resolve_checkpoint`, narrowed to one hidden-layer width.

    The picker takes ``pick`` as a substring of the stem and breaks a tie by
    which file was written last, which is the right rule for choosing between
    two runs of the same network and the wrong one for choosing between two
    networks. ``cpimlp`` is the only control in ``checkpoints/`` fitted at two
    widths, so it is the only place the difference shows -- and it shows exactly
    where it hurts, in the row this table is read against the other three.

    ``width`` of an empty string leaves the picker alone. A ``pick`` with no
    checkpoint at that width keeps the picker's own answer rather than failing:
    the width is a preference between the files that exist, not a requirement on
    which ones do.
    """
    chosen = resolve_checkpoint(model, pick)
    if not width or width in chosen.stem:
        return chosen

    narrowed = [
        path
        for path in sorted((DEFAULT_CHECKPOINT_DIR / model).glob("*.pt"))
        if pick in path.stem and width in path.stem
    ]
    if not narrowed:
        print(
            f"[pick] {model}: no {width} checkpoint matching {pick!r}; "
            f"keeping {chosen.name}"
        )
        return chosen
    return max(narrowed, key=lambda path: path.stat().st_mtime)


# ---------------------------------------------------------------------------
# The corpus, and the split each checkpoint was scored against
# ---------------------------------------------------------------------------


def corpus_dir_of(checkpoint: Path, override: Path | None) -> Path:
    """Which corpus under ``data/`` a checkpoint's name says it was fitted to.

    ``175W`` is the single-power corpus -- the one every `P`-blind control in
    ``checkpoints/`` was trained on, since a control that cannot see the power
    has nothing to say about seven of them at once -- and ``snap0.1`` is the
    0.1 s snapshot interval rather than the shipped 0.4 s. Absent both, the
    default seven-power ``data/train``.
    """
    if override is not None:
        return override
    stem = checkpoint.stem
    name = "train_175W" if CORPUS_TAGS[0] in stem else "train"
    if CORPUS_TAGS[1] in stem:
        name = f"{name}_{CORPUS_TAGS[1]}"
    return DATA_ROOT / name


def exclude_of(checkpoint: Path, override: int | None) -> int:
    """The ``--exclude`` a checkpoint's ``ex1`` / ``ex2`` tag stands for, or zero.

    The excluded steps are dropped before the split, so they are absent from both
    halves; scoring an ``ex1`` checkpoint over the whole corpus would judge it on
    a time step it was deliberately never shown.
    """
    if override is not None:
        return override
    match = EXCLUDE_TAG.search(checkpoint.stem)
    return int(match.group(1)) if match else 0


def cede_window(corpus: SimulationDataset, window, anchor) -> SimulationDataset:
    """The corpus with the window a ``cpkmlp`` patch owns taken back out of it.

    :func:`models._ceded.cede_patch_window` does this before the split at
    training time, reading the box out of the patch's own checkpoint. The base
    then records the box it gave up, so the same rows can be dropped here from
    the two values it stored -- the patch itself does not have to be on hand, and
    there is no radius to keep in step.
    """
    bounds = torch.as_tensor(window, dtype=torch.float64)
    beam = BeamPath(**anchor)

    x, y, z, t = (corpus.coords[:, i] for i in range(4))
    offset_x = x - (beam.start_x + beam.speed * t)
    offset_y = y - beam.y

    lower = bounds[:, 0] - NODE_TOLERANCE
    upper = bounds[:, 1] + NODE_TOLERANCE
    inside = (
        (offset_x >= lower[0]) & (offset_x <= upper[0])
        & (offset_y >= lower[1]) & (offset_y <= upper[1])
        & (z >= lower[2]) & (z <= upper[2])
        & (t >= lower[3]) & (t <= upper[3])
    )
    return corpus.subset(~inside)


def split_of(
    corpus: SimulationDataset, payload: dict, val_fraction: float, seed: int
) -> tuple[SimulationDataset, SimulationDataset, int]:
    """``(train, validation, rows ceded)`` for one checkpoint.

    The generator is built and seeded here rather than shared across models,
    because the corpus a ceded checkpoint was split from is shorter than the
    plain one and a shared stream would then hand the two different permutations
    for a reason that has nothing to do with the split.
    """
    ceded = 0
    if payload.get("cede_window") is not None:
        before = len(corpus)
        corpus = cede_window(corpus, payload["cede_window"], payload["cede_anchor"])
        ceded = before - len(corpus)

    generator = torch.Generator(device=corpus.coords.device).manual_seed(seed)
    train_split, val_split = corpus.split(val_fraction, generator)
    return train_split, val_split, ceded


# ---------------------------------------------------------------------------
# The supervised residual, over every row
# ---------------------------------------------------------------------------


@torch.no_grad()
def scored(agent, split: SimulationDataset, scale: float, chunk: int) -> dict:
    """``loss``, ``rmse`` and ``max`` of ``T_hat - T`` over every row of ``split``.

    The rows go in through the agent's ``predict_at``, the ``(x, y, z, t, P)``
    contract every model in the project answers, so the four are evaluated by one
    code path and none of them can be handed its columns in the wrong order here.
    The ``P`` column is carried along and thrown away inside each agent, which is
    what makes these controls controls.

    ``loss`` is the sum of squared scaled residuals over the row count, which is
    exactly what :class:`~models.cmlp.loss.ScaledMSELoss` returns for the split
    taken whole -- accumulated chunk by chunk so a nine-million-row split never
    has to be held as predictions all at once.
    """
    squared_error = 0.0
    worst = 0.0
    for start in range(0, len(split), chunk):
        stop = start + chunk
        block = torch.cat((split.coords[start:stop], split.power[start:stop]), dim=-1)
        error = agent.predict_at(block) - split.temperature[start:stop]
        squared_error += float(error.pow(2).sum())
        worst = max(worst, float(error.abs().max()))

    count = len(split)
    return {
        "rows": count,
        "loss": squared_error / (count * scale**2),
        "rmse": math.sqrt(squared_error / count),
        "max": worst,
    }


def gate_scalars(model: nn.Module) -> dict | None:
    """The two learnable scalars of a gated control, or ``None`` for an ungated one.

    ``p`` is ``gate_offset``, the floor of ``G = gate + p``; ``b`` is the offset
    added after the gate, and it is absent from a model built with
    ``use_bias=False``.
    """
    if not hasattr(model, "gate_offset"):
        return None
    bias = getattr(model, "bias", None)
    return {
        "p": float(model.gate_offset.detach()),
        "b": None if bias is None else float(bias.detach()),
    }


# ---------------------------------------------------------------------------
# Every term of the PINN objective
# ---------------------------------------------------------------------------


def pinn_terms(
    model: nn.Module,
    payload: dict,
    split: SimulationDataset,
    domain: Domain,
    *,
    repeats: int,
    batch_data: int,
    batch_physics: int,
    batch_boundary: int,
    seed: int,
) -> tuple[dict[str, float], float]:
    """``(mean of each unweighted term, mean total)`` over ``repeats`` fresh draws.

    The weights, the non-dimensionalising scales and the material properties are
    the ones the checkpoint stored, not this module's defaults, so the total
    printed is the number that run was actually descending.

    Four of the six terms live on points that no simulation row supplies -- the
    interior, the two faces normal to ``z``, the four lateral faces -- and are
    resampled every training iteration. Measuring them once would report one
    draw's sampling noise as the residual, so the batches are drawn ``repeats``
    times at the training batch sizes and averaged. ``data`` and ``ic`` are drawn
    from rows, and ``data`` also appears exactly, over the whole split, as the
    ``loss`` column of the table above.

    Gradients are required, not merely allowed: the PDE and Neumann residuals are
    autograd derivatives of the network with respect to its own inputs, so this
    cannot run under ``no_grad``.
    """
    criterion = PINNLoss(
        payload["properties"], weights=payload["weights"], scales=payload["scales"]
    )
    sampler = CPiMLPDataset(
        split,
        torch.Generator(device=split.coords.device).manual_seed(seed),
        physics_power=float(model.physics_power),
        domain=domain,
        gaussian_exponent_scale=float(model.gaussian_exponent_scale),
    )

    sums: dict[str, float] = {}
    total_sum = 0.0
    for _ in range(repeats):
        batches = sampler.batches(batch_data, batch_physics, batch_boundary)
        total, components = criterion(model, **batches)
        total_sum += float(total.detach())
        for name, value in components.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach())

    return {name: value / repeats for name, value in sums.items()}, total_sum / repeats


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def reproduced(record: dict) -> bool:
    """Whether the recomputed validation RMSE is the one the run recorded.

    The only thing that can differ once the corpus, the exclusion and the weights
    are right is which rows fell in the validation half, so this is the check that
    the split was reproduced -- see the module docstring on why it can fail.
    """
    recorded = record["checkpoint_val_rmse"]
    return abs(record["validation"]["rmse"] - recorded) <= SPLIT_TOLERANCE * recorded


def report_splits(results: dict) -> None:
    """The objective, the RMSE and the worst case, on both halves of the corpus."""
    print()
    print(f"{'':<10}{'':>9}{'train split':^36}  {'validation split':^36}")
    print(
        f"{'model':<10}{'params':>9}"
        f"{'loss':>14}{'rmse [K]':>11}{'max [K]':>11}  "
        f"{'loss':>14}{'rmse [K]':>11}{'max [K]':>11}"
        f"{'ckpt val':>11}"
    )
    print("-" * 115)
    unreproduced = []
    for name, record in results.items():
        train, validation = record["train"], record["validation"]
        if not record["split_reproduced"]:
            unreproduced.append(name)
        print(
            f"{name:<10}{record['params']:>9}"
            f"{train['loss']:>14.4e}{train['rmse']:>11.3f}{train['max']:>11.3f}  "
            f"{validation['loss']:>14.4e}{validation['rmse']:>11.3f}"
            f"{validation['max']:>11.3f}{record['checkpoint_val_rmse']:>11.3f}"
            f"{'  *' if not record['split_reproduced'] else ''}"
        )
    print(
        "\nloss = mean(((T_hat - T) / dT)^2), the scaled MSE, with dT the "
        "checkpoint's temperature_scale"
    )
    print(
        "ckpt val = the validation RMSE the run recorded when it wrote this "
        "checkpoint, which the\n           `rmse` beside it reproduces exactly "
        "when the split is the run's own split"
    )
    if unreproduced:
        print(
            f"\n* {', '.join(unreproduced)}: the two disagree, so the seed-42 split "
            "is not the one this run\n  was scored on -- old enough to predate the "
            "installed PyTorch, most likely, whose CUDA\n  `randperm` permutes "
            "differently. The row is these weights on a split, not on their split;"
            "\n  on this corpus that is worth about 0.03 K of RMSE either way."
        )


def report_gates(results: dict) -> None:
    """The two learnable scalars, for the models that have them."""
    gated = {name: record for name, record in results.items() if record["gate"]}
    if not gated:
        return

    print("\n\nLearned gate scalars   T_hat = T_amb + dT * (net * G + b),   G = gate + p")
    print(f"\n{'model':<10}{'p  (gate floor)':>20}{'b  (offset)':>16}    {'gate'}")
    print("-" * 70)
    for name, record in gated.items():
        gate = record["gate"]
        bias = "--" if gate["b"] is None else f"{gate['b']:+.6f}"
        print(f"{name:<10}{gate['p']:>+20.6f}{bias:>16}    {record['gate_kind']}")
    print("\np starts at 0.500 and b at 0.000; both are moved by training alone")


def report_pinn(name: str, pinn: dict) -> None:
    """Every term of one PINN objective, unweighted, weighted and as a share."""
    terms, total, weights = pinn["terms"], pinn["total"], pinn["weights"]
    print(
        f"\n\n{name} PINN objective -- every term, averaged over "
        f"{pinn['repeats']} resampled draws"
    )
    print(
        f"\nbatches: data={pinn['batch_data']} physics={pinn['batch_physics']} "
        f"boundary={pinn['batch_boundary']}   "
        f"physics_power={pinn['physics_power']:g} W"
    )
    print(
        f"scales:  temperature={pinn['scales']['temperature']:.4g} K  "
        f"pde={pinn['scales']['pde']:.4g} W/m^3  "
        f"flux={pinn['scales']['flux']:.4g} W/m^2"
    )
    print(f"\n{'term':<16}{'unweighted':>14}{'weight':>12}{'weighted':>14}{'share':>9}")
    print("-" * 65)
    for term in WEIGHTED_TERMS:
        weight = weights[term]
        weighted = weight * terms[term]
        share = 100.0 * weighted / total if total > 0.0 else 0.0
        print(
            f"{term:<16}{terms[term]:>14.4e}{weight:>12.1e}"
            f"{weighted:>14.4e}{share:>8.1f}%"
        )
        if term == "bc":
            for part in BC_TERMS:
                print(f"{'  ' + part:<16}{terms[part]:>14.4e}")
    print("-" * 65)
    print(f"{'total':<16}{'':>14}{'':>12}{total:>14.4e}{100.0:>8.1f}%")
    print(
        "\nbc is the sum of its three indented parts, each already divided by its own"
        "\nscale; only bc carries a weight. data and ic are drawn from rows; pde,"
        "\nbottom, top and surrounding are sampled from the domain, which is why they"
        "\nare averaged rather than measured once."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--pick",
        default="snap0.1",
        help="checkpoint tag: any substring of the stem (snap0.1, ceded, ex1, "
        "64x3-175W-snap0.1, ...), or `base` for the untagged 0.4 s run. The most "
        "recently written match wins, so narrow it when a model has more than one",
    )
    parser.add_argument(
        "--width",
        default="64x3",
        help="hidden-layer width tag the pick is narrowed to, so every row of the "
        "table is the same size of network; empty takes whatever --pick lands on",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="the corpus to score against; by default the one the checkpoint's "
        "own name says it was fitted to (`175W` and `snap0.1`)",
    )
    parser.add_argument(
        "--exclude",
        type=int,
        default=None,
        metavar="N",
        help="drop the first N time steps before the split, as `--exclude` did "
        "during training; by default the run name's `ex1` / `ex2`, else 0",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="the training default; must match the run",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seeds the split, and the draws the sampled PINN terms are averaged "
        "over; must match the run for the split to be reproduced",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--double", action="store_true", help="load and evaluate in float64"
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=65536,
        help="rows scored per forward pass; only affects memory",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=8,
        help="draws the sampled PINN terms are averaged over",
    )
    parser.add_argument("--batch-data", type=int, default=4096)
    parser.add_argument("--batch-physics", type=int, default=2048)
    parser.add_argument("--batch-boundary", type=int, default=1024)
    parser.add_argument(
        "--json", type=Path, default=None, help="also write every number to this file"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float64 if args.double else torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    print(f"[setup] device={device} dtype={dtype}")

    # The checkpoints first: they need no corpus, and rebuilding them up front
    # fails on a bad `--pick` immediately rather than after a nine-million-row load.
    agents, payloads, checkpoints = {}, {}, {}
    for name in args.models:
        checkpoint = pick_checkpoint(name, args.pick, args.width)
        checkpoints[name] = checkpoint
        agents[name] = build_agent(name, checkpoint, device=device)
        # `build_agent` reads the file too, but keeps only what it needs to rebuild
        # the network; the weights, the scales and the ceded window are read here.
        payloads[name] = load_checkpoint(checkpoint, map_location=device)
        print(f"[load] {name:<8} {checkpoint.name}")

    # Keyed by the two things that decide the rows, so the four models share one
    # load whenever their names agree on both -- which, for a single `--pick`,
    # they do.
    corpora: dict[tuple[Path, int], SimulationDataset] = {}
    print(f"[split] seed={args.seed} val-fraction={args.val_fraction:g}")

    results: dict[str, dict] = {}
    for name in args.models:
        agent, payload = agents[name], payloads[name]
        model = agent.model

        key = (
            corpus_dir_of(checkpoints[name], args.data_dir),
            exclude_of(checkpoints[name], args.exclude),
        )
        if key not in corpora:
            directory, exclude = key
            corpora[key] = SimulationDataset.from_dir(
                directory, dtype=dtype, device=device, exclude_steps=exclude
            )
        corpus = corpora[key]
        domain = corpus.domain

        train_split, val_split, ceded = split_of(
            corpus, payload, args.val_fraction, args.seed
        )
        print(
            f"[eval] {name:<8} {key[0].name}  exclude={key[1]}  "
            f"train={len(train_split)} val={len(val_split)}"
            + (f"  ceded={ceded}" if ceded else "")
        )

        # The one constant that makes the four `loss` columns the same quantity:
        # the characteristic dT every objective divides its residual by.
        scale = float(model.temperature_scale)
        record = {
            "checkpoint": str(checkpoints[name]),
            "data_dir": str(key[0]),
            "exclude": key[1],
            "params": count_parameters(model),
            "temperature_scale": scale,
            "checkpoint_val_rmse": float(payload["val_rmse"]),
            "ceded_rows": ceded,
            "train": scored(agent, train_split, scale, args.chunk),
            "validation": scored(agent, val_split, scale, args.chunk),
            "gate": gate_scalars(model),
        }
        record["split_reproduced"] = reproduced(record)
        if record["gate"]:
            record["gate_kind"] = GATE_KINDS.get(name, type(model).__name__)
        if name in PINN_MODELS:
            terms, total = pinn_terms(
                model,
                payload,
                train_split,
                domain,
                repeats=args.repeats,
                batch_data=args.batch_data,
                batch_physics=args.batch_physics,
                batch_boundary=args.batch_boundary,
                seed=args.seed,
            )
            weights, scales = payload["weights"], payload["scales"]
            record["pinn"] = {
                "terms": terms,
                "total": total,
                "weights": {
                    "data": weights.data,
                    "pde": weights.pde,
                    "bc": weights.bc,
                    "ic": weights.ic,
                },
                "scales": {
                    "temperature": scales.temperature,
                    "pde": scales.pde,
                    "flux": scales.flux,
                },
                "physics_power": float(model.physics_power),
                "repeats": args.repeats,
                "batch_data": args.batch_data,
                "batch_physics": args.batch_physics,
                "batch_boundary": args.batch_boundary,
            }
        results[name] = record

    report_splits(results)
    report_gates(results)
    for name, record in results.items():
        if "pinn" in record:
            report_pinn(name, record["pinn"])

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[save] {args.json}")


if __name__ == "__main__":
    main()
