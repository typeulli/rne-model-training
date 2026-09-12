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

``max`` is reported three times over: once over the whole split, and once over
each cut in :data:`TIME_CUTS`, the rows with ``t >= 0.2 s`` and ``t >= 0.5 s``.
The worst error a control makes is almost always in the first tenths of a
second, where the beam has just switched on and the field is steepest, and a
single peak there hides whatever the model does over the remaining seconds --
which is the part a surrogate is usually asked about. The cuts are windows on
the same residual, not a different metric.

The whole table is printed once per entry of :data:`ITER_PICKS`, so a model's
row appears at every iteration budget its checkpoints cover. ``--pick`` still
selects a single one and prints exactly the one table it always did.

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
``--seed``           the ``-s<N>`` tag; ``--seed`` must be set to match it
``--val-fraction``   not in the name; the training default is assumed

``--pick`` defaults to ``snap0.1-s0``, the seed-0 run on the 0.1 s snapshot
corpus: the solver writes
eight snapshots 0.4 s apart over the shipped run, which is a coarse clock to fit
a moving source on, and the 0.1 s export is the same scan sampled four times as
often. It is the harder and the more informative corpus -- ``data/train_175W``
holds 1.3 M rows against its 5.1 M, and a model that only has to be right every
0.4 s can carry the beam between snapshots. ``--pick base`` gives the 0.4 s runs.

The ``-s0`` half of the default names the seed. All five rows are fitted at
``--seed 0`` on that corpus, so the table differs by the model and by nothing
else; ``--pick snap0.1`` alone would take the newest match per model, which is
whichever seed happened to be trained last. ``--pick snap0.1-s1`` and its
siblings read the other seed repeats.

**One width for all five rows.** ``--pick`` is a substring and the newest match
wins, which is not enough on its own: ``cpimlp`` is the one control fitted at two
hidden-layer widths, and its ``256x4`` snapshot run is the more recent of them,
so a bare ``snap0.1`` puts a 199 k-parameter network in a table whose other four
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

**The figures.** ``--graph`` draws the table rather than only printing it, into
``figures/result/`` beside the plates ``tfgraph.py`` writes there. Eight of them,
every one over every row of the validation split -- none is sampled. Six are of a
single budget -- ``--scatter-iter``, 120k by default, the longest the sweep runs
-- and answer "which model, and wrong in what way".

Four are bars, one plate per metric because a third of a kelvin and ninety-five
of them share no axis, and within a plate one panel per time window -- the whole
split and the two the last of :data:`TIME_CUTS` cuts it into:

``bar_rmse.png``          the RMSE in kelvin, over the whole split, the opening
                          transient, and what is left once it has passed
``bar_max.png``           the worst case in kelvin, over the whole split and past
                          the transient. It has no transient panel of its own:
                          the windows partition the split, so whenever the worst
                          error is in the transient -- which here it always is --
                          that panel would be a copy of the whole-split one
``bar_rmse_relative.png`` the first plate as a ratio of ``cmlp``'s numbers, in
``bar_max_relative.png``  percent, so the baseline is 100 % and a model with half
                          its error is 200 %. Divided that way round so that a
                          smaller error is a longer bar. They answer how much the
                          prior bought where the two above answer how large the
                          error is, and neither substitutes for the other -- a
                          ratio is blind to the size of what it divides

Every panel of one plate shares its x scale, the windows of a metric being one
measurement over different rows; a bar in one has to mean the same length as an
equal bar in another, or the plate would read as though a window cost nothing.
The other two single-budget plates:

``scatter_metrics.png``   one point per model, its worst case against its RMSE,
                          in the same three windows. The same numbers as the bar
                          plates, read against *each other* -- a model can be
                          typically right and occasionally very wrong, and that
                          is a position here rather than a height there. All
                          three panels share both scales, so a model holds its
                          place across them and the distance it moves is what the
                          window cost it
``time_error.png``        the RMSE and the worst case per time step, which says
                          *when*. The beam switches on at ``t = 0`` into a field
                          briefly steeper than anything after it, and this is the
                          plate the windows of the others are read off; the cuts
                          are drawn as rules

The last two are curves over the budgets walked, one line per model:
``iter_rmse.png`` and ``iter_max.png``, which answer "and for how long is it
still worth training". They need at least two budgets, so ``--pick``, which
names a single table, draws only the six above.

**What is deliberately not drawn.** Four plates this used to write are gone, each
because another one already carries what it said. A parity plate, ``T_hat``
against ``T``, is a straight diagonal for all five models at any budget past 40k
-- a kelvin of error against a field spanning more than a thousand is not a
visible distance. The residual plate that replaced it, ``T_hat - T`` against
``T``, was drawn from a few thousand sampled rows, which is enough for the bulk
of a distribution and never enough for its tail; ``time_error.png`` says where
the error is over every row, and against the axis the tail actually lives on. A
``loss`` curve is the RMSE curve twice over and nothing else: ``loss`` is
``rmse**2 / dT**2`` by construction, on a ``dT`` every row of the table shares,
so the two orderings are the same ordering. And the worst case over the two time
cuts, drawn against the budget, is three near-parallel copies of
``iter_max.png``; the cut that matters is in the third bar panel and the right
panel of the metrics plate, at the budget it is quoted at. All of it remains in
the printed table and in ``--json``, which is where a number belongs when it does
not earn a figure.

Prints to stdout; ``--json`` also writes the whole table to a file.

Examples::

    python scripts/control_losses.py
    python scripts/control_losses.py --graph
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

import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import FuncFormatter
from torch import nn

from dataset import DATA_ROOT, Domain, SimulationDataset
from models import build_agent
from models.cpimlp.dataset import CPiMLPDataset
from models.cpimlp.loss import PINNLoss
from models.cpkmlp.dataset import NODE_TOLERANCE
from models.cpkmlp.laser import BeamPath
from utils import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_FIGURES_DIR,
    count_parameters,
    load_checkpoint,
    resolve_device,
)

# `flowview.resolve_checkpoint` is the same picker `scripts/show_controls.py`
# uses, so a table and a figure produced with the same `--pick` are about the
# same weights.
from flowview import resolve_checkpoint

DEFAULT_MODELS = ("cmlp", "cpimlp", "cgmlp", "cjmlp", "cimlp")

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
    "cimlp": "soft-cored 1/r on the beam",
}

# How far the recomputed validation RMSE may sit from the one the run recorded
# before the split is called un-reproduced. A reproduced split agrees to the last
# digit either value is printed to, so this only has to be tight enough to catch
# a different permutation -- which moves the RMSE by a percent or two.
SPLIT_TOLERANCE = 1e-3

# The iteration budgets the sweep walks, and the checkpoint tag each is stored
# under. 40k is the odd one out: those runs predate the `iterNNk` tag and carry
# none, so the bare `-s0` is what names them -- and it is a tag no other budget
# matches, because every other one spells its count out in front of the `-s0`.
ITER_PICKS = {
    "40k": "snap0.1-s0",
    "80k": "snap0.1-iter80k-s0",
    "120k": "snap0.1-iter120k-s0",
}

# Besides the whole split, the times the worst case is measured over again [s].
# Each cut names two windows, ``t < cut`` and ``t >= cut``, which between them
# hold every row exactly once.
TIME_CUTS = (0.2, 0.5)

# Where `--graph` writes, and which budget its scatter plates are drawn from.
# `figures/result/` is the directory `tfgraph.py` puts its own plates in, so the
# curves this draws from the checkpoints and the ones that draws from the event
# files land side by side.
DEFAULT_GRAPH_DIR = DEFAULT_FIGURES_DIR / "result"
SCATTER_ITER = "120k"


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
def scored(
    agent,
    split: SimulationDataset,
    scale: float,
    chunk: int,
    cuts: Sequence[float] = TIME_CUTS,
    by_step: bool = False,
) -> dict:
    """``loss``, ``rmse`` and ``max`` of ``T_hat - T`` over every row of ``split``.

    ``max_after`` and ``rmse_after`` carry that worst case and that RMSE again over
    the rows with ``t >= cut`` for each of ``cuts``, and ``max_before`` and
    ``rmse_before`` over the rows with ``t < cut`` -- the opening transient
    itself, which is what the late window is the complement of. All four are taken
    on the same chunks: a cut is a mask on the time column already loaded, not a
    second pass over the split. Each window carries both its numbers because a
    window is a population, and its typical error and its worst error are only
    comparable when measured over the same one.

    The early bound is strict and the late one is not, so the two windows of one
    cut hold every row of the split exactly once: ``rows_before + rows_after ==
    rows``, and ``max`` is the larger of ``max_before`` and ``max_after``. Which
    of the two it equals is the whole finding the cuts exist to report.

    The rows go in through the agent's ``predict_at``, the ``(x, y, z, t, P)``
    contract every model in the project answers, so the four are evaluated by one
    code path and none of them can be handed its columns in the wrong order here.
    The ``P`` column is carried along and thrown away inside each agent, which is
    what makes these controls controls.

    ``loss`` is the sum of squared scaled residuals over the row count, which is
    exactly what :class:`~models.cmlp.loss.ScaledMSELoss` returns for the split
    taken whole -- accumulated chunk by chunk so a nine-million-row split never
    has to be held as predictions all at once.

    ``by_step`` additionally accumulates the RMSE and the worst case per time
    step, returned under ``by_step``. It changes none of the numbers above and is
    skipped for every call that does not draw the figure that reads it.
    """
    squared_error = 0.0
    worst = 0.0
    worst_after = {cut: 0.0 for cut in cuts}
    squared_after = {cut: 0.0 for cut in cuts}
    rows_after = {cut: 0 for cut in cuts}
    worst_before = {cut: 0.0 for cut in cuts}
    squared_before = {cut: 0.0 for cut in cuts}
    rows_before = {cut: 0 for cut in cuts}
    if by_step:
        # The corpus is snapshots at a fixed interval, so the time column takes a
        # few dozen distinct values and each is a bin; there is nothing to choose
        # a bin width for.
        steps = torch.unique(split.coords[:, 3])
        empty = torch.zeros(steps.numel(), dtype=split.temperature.dtype,
                            device=split.coords.device)
        step_squared, step_worst = empty.clone(), empty.clone()
        step_rows = torch.zeros(steps.numel(), dtype=torch.long,
                                device=split.coords.device)
    for start in range(0, len(split), chunk):
        stop = start + chunk
        block = torch.cat((split.coords[start:stop], split.power[start:stop]), dim=-1)
        truth = split.temperature[start:stop]
        prediction = agent.predict_at(block)
        error = prediction - truth
        squared_error += float(error.pow(2).sum())
        magnitude = error.abs()
        worst = max(worst, float(magnitude.max()))
        time = split.coords[start:stop, 3]
        for cut in cuts:
            late = magnitude[time >= cut]
            if late.numel():
                worst_after[cut] = max(worst_after[cut], float(late.max()))
                squared_after[cut] += float(late.pow(2).sum())
                rows_after[cut] += late.numel()
            early = magnitude[time < cut]
            if early.numel():
                worst_before[cut] = max(worst_before[cut], float(early.max()))
                squared_before[cut] += float(early.pow(2).sum())
                rows_before[cut] += early.numel()
        if by_step:
            # Every row of the chunk, into the bin its own time step owns.
            # `steps` holds the values themselves, so a row lands on an exact
            # match rather than somewhere inside an interval.
            bins = torch.bucketize(time, steps)
            flat = error.flatten()
            step_squared.scatter_add_(0, bins, flat.pow(2))
            step_rows.scatter_add_(0, bins, torch.ones_like(bins))
            # The bins start at zero and |error| is never below it, so the
            # running maximum needs no sentinel to start from.
            step_worst.scatter_reduce_(0, bins, flat.abs(), reduce="amax")

    count = len(split)
    result = {
        "rows": count,
        "loss": squared_error / (count * scale**2),
        "rmse": math.sqrt(squared_error / count),
        "max": worst,
        "max_after": {f"{cut:g}": worst_after[cut] for cut in cuts},
        "rmse_after": {
            f"{cut:g}": math.sqrt(squared_after[cut] / rows_after[cut])
            if rows_after[cut]
            else 0.0
            for cut in cuts
        },
        "rows_after": {f"{cut:g}": rows_after[cut] for cut in cuts},
        "max_before": {f"{cut:g}": worst_before[cut] for cut in cuts},
        "rmse_before": {
            f"{cut:g}": math.sqrt(squared_before[cut] / rows_before[cut])
            if rows_before[cut]
            else 0.0
            for cut in cuts
        },
        "rows_before": {f"{cut:g}": rows_before[cut] for cut in cuts},
    }
    if by_step:
        result["by_step"] = {
            "time": steps.cpu().numpy(),
            # `clamp` guards a step that no row landed in, which `torch.unique`
            # cannot produce but a hand-built grid could.
            "rmse": (step_squared / step_rows.clamp(min=1)).sqrt().cpu().numpy(),
            "max": step_worst.cpu().numpy(),
        }
    return result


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
    cut_keys = [f"{cut:g}" for cut in TIME_CUTS]
    columns = f"{'loss':>13}{'rmse [K]':>10}{'max [K]':>10}" + "".join(
        f"{'max>=' + key:>10}" for key in cut_keys
    )
    span = len(columns)
    print()
    print(f"{'':<10}{'':>8}{'train split':^{span}}  {'validation split':^{span}}")
    print(f"{'model':<10}{'params':>8}{columns}  {columns}{'ckpt val':>10}")
    print("-" * (10 + 8 + 2 * span + 2 + 10))
    unreproduced = []
    for name, record in results.items():
        train, validation = record["train"], record["validation"]
        if not record["split_reproduced"]:
            unreproduced.append(name)
        cells = "".join(
            f"{half['loss']:>13.4e}{half['rmse']:>10.3f}{half['max']:>10.3f}"
            + "".join(f"{half['max_after'][key]:>10.3f}" for key in cut_keys)
            + gap
            for half, gap in ((train, "  "), (validation, ""))
        )
        print(
            f"{name:<10}{record['params']:>8}{cells}"
            f"{record['checkpoint_val_rmse']:>10.3f}"
            f"{'  *' if not record['split_reproduced'] else ''}"
        )
    print(
        "\nloss = mean(((T_hat - T) / dT)^2), the scaled MSE, with dT the "
        "checkpoint's temperature_scale"
    )
    labels = " / ".join("max>=" + key for key in cut_keys)
    print(
        f"{labels} = the same worst case over the rows with "
        + " s, ".join("t >= " + key for key in cut_keys)
        + " s only, which is what is"
    )
    print(
        " " * (len(labels) + 3)
        + "left once the opening transient the whole-split max is almost always "
        "taken from has passed"
    )
    print(
        "ckpt val = the validation RMSE the run recorded when it wrote this "
        "checkpoint, which the\n           `rmse` beside it reproduces exactly "
        "when the split is the run's own split"
    )
    if unreproduced:
        print(
            f"\n* {', '.join(unreproduced)}: the two disagree, so the split this "
            "table used is not\n  the one that run was scored on. Either --seed "
            "does not match the run -- the `-s0` checkpoints want 0, the untagged"
            " ones 42 -- or the\n  run predates the installed PyTorch, whose CUDA "
            "`randperm` permutes differently. The row is these weights on a\n  split, "
            "not on their split; on this corpus that is worth about 0.03 K of RMSE."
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
# Figures
# ---------------------------------------------------------------------------

# The design `tfgraph.py` draws its loss plates with, restated rather than
# imported: importing that module pulls the whole `tensorboard` package in with
# it to read event files, which a table computed from checkpoints has no use for.
# Every number below is one of its flags, so a figure from here and a figure from
# there sit on the same page without looking like the work of two tools.
FIGURE_DPI = 140
FIGURE_SIZE = (800.0, 600.0)
FONT_SIZE = 9.5
LEGEND_FONT_SIZE = 8.5
LINEWIDTH = 0.8
MARKER_SIZE = 3.5
TITLE_PAD = 4.0
LEGEND_BORDERPAD = 0.8
# Frame thickness per side. The two sides a value is read against are drawn and
# the other two are taken away, rather than boxing the data in on four.
SPINES = {"left": 0.8, "right": 0.0, "top": 0.0, "bottom": 0.8}
GRID_COLOUR = "#9a9993"
GRID_ALPHA = 0.22
GRID_LINEWIDTH = 0.4
RULE_LINEWIDTH = 0.9
INK_SECONDARY = "#52514e"

# One canvas for the plates with a single set of axes, and a wider, shorter one
# for the bar plate, which is three sets side by side.
# A bar plate is as wide as its panel count asks for, plus one column at the
# left for the model names. Three panels come to the 1120 the plates were drawn
# at when there was only one of them.
BAR_NAMES_WIDTH = 160.0
BAR_PANEL_WIDTH = 320.0
BAR_FIGURE_HEIGHT = 420.0
TIME_FIGURE_SIZE = (980.0, 420.0)
METRICS_FIGURE_SIZE = (1360.0, 460.0)

# The last of the time cuts, as the key the record files it under. The plates
# quote one cut rather than both: the two are the same statement about the same
# transient, and the later one is the one past it.
LATE_CUT = f"{TIME_CUTS[-1]:g}"

# One bar plate per metric -- `(slug, name, number format, windows)` -- and one
# panel per window within it, read off the `validation` half of a record. Each
# plate is drawn twice, in kelvin as `bar_<slug>.png` and as a ratio of the
# baseline's in `bar_<slug>_relative.png`, off this one definition so that the
# two cannot come to be about different numbers.
#
# A metric and a unit per plate rather than per panel is what lets every panel of
# one plate share an x scale: the windows of a metric are the same measurement
# over different rows, and a bar in one has to mean the same length as an equal
# bar in another or the plate would read as though a window cost nothing. The
# RMSE and the worst case cannot share that way -- a third of a kelvin against
# ninety-five of them would flatten to nothing -- which is why they are two
# plates and not two panels.
#
# The worst case has no early-window panel. Its bar would be a copy of the
# whole-split bar beside it: the windows partition the split, so whenever the
# worst error is in the transient -- which, on this corpus, it is for every model
# at every budget -- `max_before` *is* `max`. It earns a panel on the metrics
# plate, where the RMSE it is drawn against does differ, and none here. The RMSE
# has one, because an RMSE is an average over its window and the transient is a
# twentieth of the run.
BAR_PLATES = (
    ("rmse", "RMSE", "%.3f", (
        ("whole split", lambda half: half["rmse"]),
        (f"t < {LATE_CUT} s", lambda half: half["rmse_before"][LATE_CUT]),
        (f"t >= {LATE_CUT} s", lambda half: half["rmse_after"][LATE_CUT]),
    )),
    ("max", "Max Error", "%.1f", (
        ("whole split", lambda half: half["max"]),
        (f"t >= {LATE_CUT} s", lambda half: half["max_after"][LATE_CUT]),
    )),
)

# The model the relative plate divides by -- the dense stack with no prior on it
# at all, which is the floor the rest of the ablation is an argument about. A
# `--models` without it falls back to whichever model is drawn first.
BASELINE_MODEL = "cmlp"

# One hue and one plain-English name per control, in the ablation's own order.
# The names say what each model *is* -- `cjmlp` gates on the analytic
# travelling-source field, `cimlp` on a soft-cored `1/r` -- because a reader of
# the figure has no reason to know the stems this repo files them under.
GRAPH_COLOURS = {
    "cmlp": "#895BAF",
    "cpimlp": "#F1B45D",
    "cgmlp": "#BA1550",
    "cjmlp": "#6B8D44",
    "cimlp": "#2E7C9E",
}
GRAPH_LABELS = {
    "cmlp": "mlp",
    "cpimlp": "pinn",
    "cgmlp": "gaussian-gated",
    "cjmlp": "rosenthal-gated",
    "cimlp": "radial-gated",
}
# For a `--models` naming something outside the family above; a figure with an
# uncoloured curve on it is worse than one with an unplanned colour.
FALLBACK_COLOURS = ("#c98500", "#e87ba4", "#4a3aa7", "#1baf7a")

# `40k` -> 40000, and the `120k` of the default `--scatter-iter`. A budget label
# need not be a count at all -- `--iters` takes a tag it does not know as a budget
# of its own -- so this is a match rather than an assumption.
ITER_LABEL = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*")
ITER_SUFFIXES = {"": 1, "k": 1_000, "m": 1_000_000}


def iterations_of(label: str) -> int | None:
    """The iteration count a budget label stands for, or ``None`` if it is not one."""
    match = ITER_LABEL.fullmatch(label)
    if not match:
        return None
    return int(float(match.group(1)) * ITER_SUFFIXES[match.group(2).lower()])


def _si_tick(value, _position=None) -> str:
    """40000 -> "40k", so an iteration axis reads at a glance.

    ``tfgraph.py --xtick-si``, to the digit: only whole thousands and millions
    are folded, and a remainder keeps one decimal rather than rounding two ticks
    onto the same label.
    """
    for scale, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            scaled = value / scale
            whole = abs(scaled - round(scaled)) < 1e-9
            return ("%.0f" if whole else "%.1f") % scaled + suffix
    return "%g" % value


def styles_of(models: Sequence[str]) -> dict[str, tuple[str, str]]:
    """``model -> (colour, legend label)``, in the order the models were given."""
    spare = list(FALLBACK_COLOURS)
    styles = {}
    for name in models:
        colour = GRAPH_COLOURS.get(name)
        if colour is None:
            colour = spare.pop(0) if spare else INK_SECONDARY
        styles[name] = (colour, GRAPH_LABELS.get(name, name))
    return styles


def _dress(axis, grid: str = "both") -> None:
    """The frame and grid every plate here shares.

    ``grid`` is the axis the lines run off, matplotlib's own spelling: ``"x"``
    draws the vertical ones alone, which is what a horizontal bar wants -- a line
    through each bar along its own length measures nothing.
    """
    for side, thickness in SPINES.items():
        spine = axis.spines[side]
        # 0 takes the side away rather than drawing a zero-width line, which some
        # backends still put on the page as a hairline.
        spine.set_visible(thickness > 0.0)
        spine.set_linewidth(thickness)
    axis.grid(True, axis=grid, which="both", linewidth=GRID_LINEWIDTH,
              alpha=GRID_ALPHA, color=GRID_COLOUR)
    axis.set_axisbelow(True)


def _frame():
    """An empty canvas of :data:`FIGURE_SIZE` pixels, framed and gridded."""
    plt.rcParams.update({"font.size": FONT_SIZE})
    width, height = (value / FIGURE_DPI for value in FIGURE_SIZE)
    figure, axis = plt.subplots(figsize=(width, height))
    _dress(axis)
    return figure, axis


def _panels(count: int, size, grid: str = "both"):
    """``count`` sets of axes side by side on one canvas of ``size`` pixels."""
    plt.rcParams.update({"font.size": FONT_SIZE})
    width, height = (value / FIGURE_DPI for value in size)
    figure, axes = plt.subplots(1, count, figsize=(width, height))
    for axis in axes:
        _dress(axis, grid=grid)
    return figure, axes


def _finish(figure, axis, title: str, path: Path, handles: list | None = None) -> Path:
    """Legend, title, layout and write -- in the order ``tfgraph.draw`` does them."""
    if handles is None:
        handles, labels = axis.get_legend_handles_labels()
    else:
        labels = [handle.get_label() for handle in handles]
    if handles:
        axis.legend(handles, labels, loc="best", fontsize=LEGEND_FONT_SIZE,
                    framealpha=0.9, borderpad=LEGEND_BORDERPAD)

    # Set before the layout pass, which is what makes it reserve the room, and
    # moved into place after it.
    suptitle = figure.suptitle(title, fontsize=FONT_SIZE + 1.5) if title else None
    figure.tight_layout()
    if suptitle is not None:
        # `suptitle` pins itself near the top of the canvas whatever the layout
        # does, so the gap it leaves is whatever is left over. Re-anchoring it to
        # the top of the axes afterwards is what makes TITLE_PAD mean something.
        top = max(axes.get_position().y1 for axes in figure.axes)
        suptitle.set_verticalalignment("bottom")
        suptitle.set_y(top + TITLE_PAD / 72.0 / figure.get_figheight())

    path.parent.mkdir(parents=True, exist_ok=True)
    # No `bbox_inches="tight"`: it crops to the ink and would hand back a png of
    # some other size than FIGURE_SIZE.
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"[graph] {path}")
    return path


def _bars_on(axis, drawn: Sequence[str], styles: dict, values: Sequence[float],
             digits: str) -> None:
    """One panel of horizontal bars, each labelled with its own number."""
    slots = range(len(drawn))
    axis.barh(list(slots), list(values), height=0.62, zorder=2,
              color=[styles[name][0] for name in drawn])
    for slot, value in zip(slots, values):
        axis.annotate(digits % value, (value, slot), xytext=(4, 0),
                      textcoords="offset points", va="center",
                      fontsize=LEGEND_FONT_SIZE, color=INK_SECONDARY)
    axis.set_yticks(list(slots))
    # Down the page in the order the models were given, rather than up from the
    # origin, which would put the first of them at the bottom.
    axis.invert_yaxis()


def _name_rows(axes, drawn: Sequence[str], styles: dict) -> None:
    """The model names once, against the leftmost panel; the rest share the rows."""
    axes[0].set_yticklabels([styles[name][1] for name in drawn])
    for axis in axes[1:]:
        axis.set_yticklabels([])
        # A tick mark with no number beside it points at nothing; the rows are
        # already named once, at the left of the plate.
        axis.tick_params(axis="y", length=0.0)


def _bar_plate(drawn: Sequence[str], styles: dict, windows, columns,
               digits: str, title: str, xlabel, path: Path, *,
               rule: float | None = None) -> Path:
    """One bar plate: a panel per window, all of them on one x scale.

    ``columns`` is the bar lengths per panel, already computed -- the absolute
    plate and the relative one differ in exactly that and in nothing about the
    drawing, so the scale, the names and the layout are decided once here.
    """
    highest = max((max(values, default=0.0) for values in columns), default=0.0)
    size = (BAR_NAMES_WIDTH + BAR_PANEL_WIDTH * len(windows), BAR_FIGURE_HEIGHT)

    figure, axes = _panels(len(windows), size, grid="x")
    for axis, (window, _), values in zip(axes, windows, columns):
        _bars_on(axis, drawn, styles, values, digits)
        if rule is not None:
            axis.axvline(rule, linestyle=":", linewidth=RULE_LINEWIDTH,
                         color=INK_SECONDARY, alpha=0.7, zorder=3)
        axis.set_xlabel(xlabel(window))
        # The margin is room past the longest bar for the number written at its end.
        axis.set_xlim(0.0, highest * 1.22)

    _name_rows(axes, drawn, styles)
    return _finish(figure, axes[0], title, path, handles=[])


def draw_bars(results: dict, styles: dict, budget: str, directory: Path) -> list[Path]:
    """One plate per metric of :data:`BAR_PLATES`, in kelvin.

    The headline comparison: a panel per time window, a bar per model, ordered
    down the page as the ablation is. The bars run horizontally so the names can
    be read as names -- five of them, up to fourteen characters, tilted under a
    vertical bar or stacked into two lines are both worse than a plain left-hand
    column.
    """
    drawn = [name for name in styles if name in results]
    written = []
    for slug, metric, digits, windows in BAR_PLATES:
        columns = [
            [read(results[name]["validation"]) for name in drawn]
            for _, read in windows
        ]
        written.append(_bar_plate(
            drawn, styles, windows, columns, digits,
            f"Valid {metric} ({budget})", lambda window: f"{window}   [K]",
            directory / f"bar_{slug}.png",
        ))
    return written


def draw_relative(results: dict, styles: dict, budget: str,
                  directory: Path) -> list[Path]:
    """The same plates as a ratio of the baseline's numbers.

    Each bar is ``baseline / model`` in percent, so :data:`BASELINE_MODEL` is
    100 % by construction and a model with half its error is 200 %: past the rule
    is better, and how far past is how many times better. Dividing that way round
    rather than ``model / baseline`` is what makes a *smaller* error the *longer*
    bar, which is the direction a plate of improvements has to run in.

    These are the plates to read when the question is how much the prior bought,
    where :func:`draw_bars` answers how large the error is. They are the same
    numbers, and neither substitutes for the other: a ratio is blind to the size
    of what it divides, and a halving of an error already far inside the solver's
    own tolerance is not the same result as a halving of one that is not.
    """
    drawn = [name for name in styles if name in results]
    if not drawn:
        raise ValueError("draw_relative: no model to draw")
    baseline = BASELINE_MODEL if BASELINE_MODEL in drawn else drawn[0]

    written = []
    for slug, metric, _, windows in BAR_PLATES:
        columns = []
        for _, read in windows:
            reference = read(results[baseline]["validation"])
            columns.append([
                100.0 * reference / read(results[name]["validation"])
                for name in drawn
            ])
        written.append(_bar_plate(
            drawn, styles, windows, columns, "%.0f%%",
            f"{metric}: improvement over {styles[baseline][1]} ({budget})",
            lambda window: f"{window}   [%]",
            directory / f"bar_{slug}_relative.png",
            # The baseline's own bar ends exactly here, so the rule is also the
            # line that separates better than it from worse.
            rule=100.0,
        ))
    return written


def draw_time(curves: dict, styles: dict, budget: str, path: Path) -> Path:
    """RMSE and worst case per time step, one line per model.

    Which is *when* each model is wrong, where :func:`draw_metrics` has it in two
    windows and :func:`draw_bars` at one number each. Every row of the step goes
    into both panels; :data:`TIME_CUTS` are drawn as rules, so the two ``>=``
    windows of the other two plates can be read straight off this one.

    Both are log scaled. The beam switches on at ``t = 0`` into a field that is
    briefly steeper than anything that follows, and the first step's error is
    orders above the rest -- on a linear axis it would flatten every later step
    onto the floor.
    """
    drawn = [name for name in styles if name in curves]
    panels = (("RMSE [K]", "rmse"), ("max |error| [K]", "max"))

    figure, axes = _panels(len(panels), TIME_FIGURE_SIZE)
    for axis, (label, key) in zip(axes, panels):
        for cut in TIME_CUTS:
            axis.axvline(cut, linestyle=":", linewidth=RULE_LINEWIDTH,
                         color=INK_SECONDARY, alpha=0.5, zorder=1)
        for name in drawn:
            curve = curves[name]
            axis.plot(curve["time"], curve[key], linestyle="-",
                      linewidth=LINEWIDTH, color=styles[name][0],
                      label=styles[name][1], zorder=2)
        axis.set_yscale("log")
        axis.set_xlabel("Time [s]")
        axis.set_ylabel(label)

    return _finish(figure, axes[-1], f"Error against Time ({budget})", path)


def draw_metrics(results: dict, styles: dict, budget: str, path: Path) -> Path:
    """One point per model, its worst case against its RMSE, over two windows.

    The two axes say different things about the same residual -- the RMSE is what
    a model does on a typical row, the worst case the one row it does most badly
    on -- and a model can be low on either while high on the other, which is a
    position on this plate rather than a height on the bar one.

    The panels are the whole validation split, the rows before ``TIME_CUTS[-1]``
    -- the opening transient -- and the rows from it, once that transient has
    passed; the last two partition the first. *Both* coordinates are taken over
    the window the panel names, never one over each: a typical error and a worst
    error describe a population, and reading them against each other only means
    something when it is the same population.

    The middle panel's x is a copy of the left one's whenever the worst error is
    in the transient, and its y is not -- an RMSE is an average over the window,
    and the transient is a twentieth of the run. That is what the panel is for.

    All three share both scales, so a model keeps its place between them and the
    distance it moves is what the window cost it.
    """
    windows = (
        ("whole split", lambda half: (half["max"], half["rmse"])),
        (f"t < {LATE_CUT} s",
         lambda half: (half["max_before"][LATE_CUT], half["rmse_before"][LATE_CUT])),
        (f"t >= {LATE_CUT} s",
         lambda half: (half["max_after"][LATE_CUT], half["rmse_after"][LATE_CUT])),
    )
    drawn = [name for name in styles if name in results]
    placed = [
        [read(results[name]["validation"]) for name in drawn] for _, read in windows
    ]

    figure, axes = _panels(len(windows), METRICS_FIGURE_SIZE)
    for index, (axis, (window, _), points) in enumerate(zip(axes, windows, placed)):
        for name, (worst, rmse) in zip(drawn, points):
            colour = styles[name][0]
            axis.scatter(worst, rmse, s=42.0, color=colour, linewidths=0.0,
                         zorder=3)
            # Named on the first panel only, which doubles as the key for the
            # rest: the cut windows draw the same five models in the same five
            # colours, and two models that a window has drawn together carry
            # names that overlap where the points do.
            if index == 0:
                axis.annotate(styles[name][1], (worst, rmse), xytext=(7, 4),
                              textcoords="offset points",
                              fontsize=LEGEND_FONT_SIZE, color=colour)
        axis.set_xlabel(f"Max Error [K]   ({window})")
        axis.set_ylabel(f"RMSE [K]   ({window})")

    # One pair of limits for both panels, from the corners of both clouds at
    # once. Set after the loop because the second panel's points are not known
    # while the first is being drawn.
    flat = [point for points in placed for point in points]
    for index, limit in enumerate((axes[0].set_xlim, axes[0].set_ylim)):
        low = min(value[index] for value in flat)
        high = max(value[index] for value in flat)
        # Room for the names, which sit outside the points they belong to and
        # would otherwise be cut off by the frame.
        margin = 0.18 * (high - low or abs(high) or 1.0)
        for axis in axes:
            (axis.set_xlim if index == 0 else axis.set_ylim)(low - margin,
                                                             high + margin)

    return _finish(figure, axes[0], f"Worst Case against RMSE ({budget})", path)


def draw_iterations(collected: dict, styles: dict, metric, title: str, ylabel: str,
                    path: Path, *, ylog: bool = False) -> Path:
    """``metric`` against the iteration budget, one line per model.

    The budgets are ordered by the count their labels stand for rather than by
    the order they were walked in, so a ``--iters`` given out of order still
    draws left to right. A label that is not a count at all -- a bare checkpoint
    tag -- puts every budget at an evenly spaced position instead, labelled with
    the tag itself, there being no axis to place it on.
    """
    budgets = [(iterations_of(label), label) for label in collected]
    counted = all(count is not None for count, _ in budgets)
    if counted:
        budgets.sort()
        positions = {label: count for count, label in budgets}
    else:
        positions = {label: index for index, (_, label) in enumerate(budgets)}
    order = [label for _, label in budgets]

    figure, axis = _frame()
    for name, (colour, label) in styles.items():
        drawn = [budget for budget in order if name in collected[budget]]
        axis.plot([positions[budget] for budget in drawn],
                  [metric(collected[budget][name]) for budget in drawn],
                  linestyle="-", marker="o", markersize=MARKER_SIZE,
                  linewidth=LINEWIDTH, color=colour, label=label)

    # A tick per budget and no others: the four are not evenly spaced, and a
    # locator's own round numbers would land between them.
    axis.set_xticks([positions[budget] for budget in order])
    if counted:
        axis.xaxis.set_major_formatter(FuncFormatter(_si_tick))
    else:
        axis.set_xticklabels(order)
    if ylog:
        axis.set_yscale("log")

    axis.set_xlabel("Number of Iterations")
    axis.set_ylabel(ylabel)
    return _finish(figure, axis, title, path)


def draw_all(collected: dict, curves: dict, scatter: str, directory: Path) -> None:
    """Every figure ``--graph`` writes, into ``directory``.

    Eight of them, and deliberately not more: each one has to say something the
    others do not. What is *not* drawn, and why, is in the module docstring.
    """
    styles = styles_of(list(collected[scatter]))
    print()
    draw_bars(collected[scatter], styles, scatter, directory)
    draw_relative(collected[scatter], styles, scatter, directory)
    draw_metrics(collected[scatter], styles, scatter,
                 directory / "scatter_metrics.png")
    draw_time(curves, styles, scatter, directory / "time_error.png")

    if len(collected) < 2:
        print("[graph] one budget only, so there is no curve over the budgets to "
              "draw; drop --pick, or give --iters two of them or more")
        return

    draw_iterations(collected, styles, lambda record: record["validation"]["rmse"],
                    "Valid RMSE", "RMSE [K]", directory / "iter_rmse.png")
    draw_iterations(collected, styles, lambda record: record["validation"]["max"],
                    "Valid Max Error", "max |error| [K]",
                    directory / "iter_max.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--iters",
        nargs="+",
        default=list(ITER_PICKS),
        metavar="BUDGET",
        help="the iteration budgets to walk, one table each: "
        f"{', '.join(ITER_PICKS)}. A value that is none of those is taken as a "
        "checkpoint tag of its own, so a budget this list does not know yet can "
        "still be named. Ignored when --pick is given",
    )
    parser.add_argument(
        "--pick",
        default=None,
        help="checkpoint tag: any substring of the stem (snap0.1-s0, snap0.1, "
        "ceded, ex1, ...), or `base` for the untagged 0.4 s run. The most "
        "recently written match wins, so narrow it when a model has more than "
        "one. Giving it prints the single table it names instead of the --iters "
        "sweep",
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
        default=0,
        help="seeds the split, and the draws the sampled PINN terms are averaged "
        "over; must match the run for the split to be reproduced. The default "
        "matches the `-s0` of the default --pick; pass 42 for the untagged runs",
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

    figures = parser.add_argument_group("figures")
    figures.add_argument(
        "--graph",
        action="store_true",
        help="also draw the table: six plates of the --scatter-iter budget -- "
        "one bar plate per metric in kelvin and again as a ratio of the "
        "baseline's, the worst case against the RMSE over three time windows, "
        "and the error per time step -- and the RMSE and worst case over every "
        "budget walked",
    )
    figures.add_argument(
        "--graph-dir",
        type=Path,
        default=DEFAULT_GRAPH_DIR,
        help="where --graph writes its pngs (default: figures/result)",
    )
    figures.add_argument(
        "--scatter-iter",
        default=SCATTER_ITER,
        metavar="BUDGET",
        help="the budget the six single-budget plates are drawn from; the last "
        "one walked, if this run has no such table",
    )
    return parser.parse_args(argv)


def evaluate(
    args: argparse.Namespace,
    pick: str,
    device,
    dtype,
    corpora: dict,
    curves: dict | None = None,
) -> dict:
    """Every number for one checkpoint tag, one record per model.

    ``corpora`` is passed in rather than built here so that a sweep over several
    tags loads each corpus once. The tag chooses the weights; which rows those
    weights are scored on depends on the corpus and the exclusion alone, and
    those are what the cache is keyed by.

    ``curves``, when given, is filled with one per-time-step RMSE and worst case
    per model, over the validation split. Only the budget the per-step plate is
    drawn from passes it, so a sweep does not accumulate curves it will not draw.
    """
    # The checkpoints first: they need no corpus, and rebuilding them up front
    # fails on a bad `--pick` immediately rather than after a nine-million-row load.
    agents, payloads, checkpoints = {}, {}, {}
    for name in args.models:
        checkpoint = pick_checkpoint(name, pick, args.width)
        checkpoints[name] = checkpoint
        agents[name] = build_agent(name, checkpoint, device=device)
        # `build_agent` reads the file too, but keeps only what it needs to rebuild
        # the network; the weights, the scales and the ceded window are read here.
        payloads[name] = load_checkpoint(checkpoint, map_location=device)
        print(f"[load] {name:<8} {checkpoint.name}")

    # Keyed by the two things that decide the rows, so the four models share one
    # load whenever their names agree on both -- which, for a single `--pick`,
    # they do.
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
        validation = scored(agent, val_split, scale, args.chunk,
                            by_step=curves is not None)
        if curves is not None:
            # Straight back out of the record: it is the one entry `--json` could
            # not serialise, and the one nothing in the tables reads.
            curves[name] = validation.pop("by_step")
        record = {
            "checkpoint": str(checkpoints[name]),
            "data_dir": str(key[0]),
            "exclude": key[1],
            "params": count_parameters(model),
            "temperature_scale": scale,
            "checkpoint_val_rmse": float(payload["val_rmse"]),
            "ceded_rows": ceded,
            "train": scored(agent, train_split, scale, args.chunk),
            "validation": validation,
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

    return results


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dtype = torch.float64 if args.double else torch.float32
    torch.set_default_dtype(dtype)
    device = resolve_device(args.device)
    print(f"[setup] device={device} dtype={dtype}")

    # `--pick` names one tag and means the single table it always meant; without
    # it the budgets are walked, each one a tag of its own.
    if args.pick is not None:
        budgets = [(args.pick, args.pick)]
    else:
        budgets = [(label, ITER_PICKS.get(label, label)) for label in args.iters]

    # Outside the loop: the budgets differ by which weights they read, not by
    # which rows those weights are scored against, so one load serves them all.
    corpora: dict[tuple[Path, int], SimulationDataset] = {}

    # Which budget the scatter plates come from has to be settled before the
    # sweep, because that is the one evaluation which has to keep its rows.
    scatter, curves = None, {}
    if args.graph:
        walked = [label for label, _ in budgets]
        scatter = args.scatter_iter if args.scatter_iter in walked else walked[-1]
        if scatter != args.scatter_iter:
            print(f"[graph] no {args.scatter_iter} table in this run; the scatter "
                  f"plates are drawn from {scatter} instead")

    collected: dict[str, dict] = {}
    for label, pick in budgets:
        if len(budgets) > 1:
            print()
            print(f"===== iter {label} " + "=" * 40)
        results = evaluate(
            args, pick, device, dtype, corpora,
            curves=curves if label == scatter else None,
        )
        report_splits(results)
        report_gates(results)
        for name, record in results.items():
            if "pinn" in record:
                report_pinn(name, record["pinn"])
        collected[label] = results

    if args.json is not None:
        # One tag keeps the shape it has always written; a sweep has to say which
        # budget each table belongs to, so it nests them under the label.
        payload = collected[budgets[0][0]] if len(budgets) == 1 else collected
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[save] {args.json}")

    if args.graph:
        draw_all(collected, curves, scatter, args.graph_dir)


if __name__ == "__main__":
    main()
