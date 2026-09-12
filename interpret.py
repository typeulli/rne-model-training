"""Which parameter is in charge, position by position.

:mod:`flowview` asks how much signal flows; this asks which of the trained numbers
the answer actually rests on. Every scalar parameter of the network -- each weight
``w_ji``, each bias ``b_j``, the gate's learnable offset ``p``, the post-gate bias
-- gets a **contribution** to the prediction at a given point, measured two ways:

``ablation``
    ``T_hat - T_hat|_{theta=0}``: set that one parameter to zero, leave everything
    else alone, and see how far the answer moves. Causal and exact, but not
    additive -- two parameters that hold each other up both look indispensable.

``taylor``
    ``theta * dT_hat/dtheta``: the first-order term of the same quantity, from a
    single backward pass. Additive, and cheap enough to have for all 8 700 at
    once, but only a linearisation -- it is blind to anything that only shows up
    when the parameter is fully removed.

Both are in Kelvin and both are signed the same way -- *how much having this
parameter raises the prediction* -- so they belong on one axis and should agree
where the network is locally linear. Where they disagree, the ablation is the
truth and the gap is the nonlinearity. ``method_check`` exists to show which
findings survive both, because a parameter that only one of them likes is a
parameter to be careful about.

**No peak/background split.** The positions are just positions: a handful of them
along the scan axis, each labelled with the temperature the model reports there,
and the question asked of each is the same -- what is running this point. Whether
they fall into two regimes or a continuum is a result, not an input.

The ablation is exact rather than sampled. Zeroing a parameter of layer ``L``
perturbs exactly one entry of that layer's pre-activation vector and nothing
before it, so all 4 160 ablations of a 64x64 layer are one batched pass through
the layers above it -- see :func:`ablate_layer`. Nothing is estimated and nothing
is subsampled.

Four figures, into ``figures/analysis/interpret/``:

``<model>_top_<stamp>.png``
    the ranking that answers the question: per position, the parameters with the
    largest ``|ablation|``, named, in Kelvin, with the Taylor value marked on the
    same bar.

``group_share_<models>.png``
    the same attribution coarsened to parameter groups (``W_L1``, ``b_L1``, ...,
    ``p``, ``b_out``), one column per position, two ways: as a share of the total,
    and as a mean *per parameter*. The two disagree on purpose -- a share of a sum
    over 8 700 terms cannot see a group that holds one number, and the gate offset
    ``p`` is one number.

``concentration_<models>.png``
    how few parameters each position rests on: what the single largest owns, and
    how many it takes to reach half and nine tenths of the total.

``method_check_<models>.png``
    ablation against Taylor for every parameter, so the two measures can be seen
    agreeing (or not) before anything above is believed.

Examples::

    python interpret.py
    python interpret.py --models cjmlp --positions -8 -3.19 0 2
    python interpret.py --top 20 --pick base
    python interpret.py --scale shared
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from torch import Tensor, nn

from flowview import (
    AXIS,
    GRID,
    INK,
    MIDPOINT,
    MM,
    MODEL_COLOURS,
    MUTED,
    NEGATIVE,
    POSITIVE,
    SECONDARY_INK,
    SURFACE,
    SWEEP_TIME,
    gate_of,
    probe_points,
    resolve_checkpoint,
)
from models import build_agent
from utils import DEFAULT_FIGURES_DIR, checkpoint_stamp

# Positions along the scan axis, in millimetres from the beam centre. Not a
# peak/background pair -- a spread of points through the regimes the field has,
# including -3.19 mm, where `cjmlp`'s analytic gate happens to peak.
DEFAULT_POSITIONS_MM = (-8.0, -3.19, -1.7, 0.0, 1.7, 5.0)

INPUT_NAMES = ("t", "z", "y", "x")

# Sequential blue, for the ordinal position ramp and the share heat-map. Starts at
# step 250 rather than 100 so the lightest curve still clears 2:1 on the surface.
BLUE_STEPS = ("#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b")
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_sequential", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"]
)


# ---------------------------------------------------------------------------
# The parameter index
# ---------------------------------------------------------------------------


def linear_layers(model: nn.Module) -> list[tuple[int, nn.Linear]]:
    """``(position in the Sequential, module)`` for every ``nn.Linear`` in the stack."""
    return [
        (index, module)
        for index, module in enumerate(model.network)
        if isinstance(module, nn.Linear)
    ]


def layer_tags(count: int) -> list[str]:
    """``['L1', 'L2', ..., 'H']`` -- the hidden layers by depth, then the head."""
    return [f"L{index + 1}" for index in range(count - 1)] + ["H"]


def source_names(model: nn.Module, layer: int, width: int) -> list[str]:
    """Names for the units feeding a layer: the four inputs, else plain indices."""
    if layer == 0:
        return list(INPUT_NAMES[:width])
    return [str(index) for index in range(width)]


# ---------------------------------------------------------------------------
# The forward pass, in pieces
# ---------------------------------------------------------------------------


def head_to_kelvin(model: nn.Module, head: Tensor, gate: Tensor | None) -> Tensor:
    """The head's output through the gate and the post-gate bias, into Kelvin."""
    latent = head if gate is None else head * gate
    post_bias = getattr(model, "bias", None)
    if post_bias is not None:
        latent = latent + post_bias
    return model.temperature_offset + model.temperature_scale * latent


@torch.no_grad()
def forward_pieces(model: nn.Module, inputs: Tensor) -> dict:
    """Everything the ablation needs: each layer's incoming ``v``, its pre-activation, the gate.

    ``inputs`` is ``[1, 4]`` of ``(t, z, y, x)`` in SI units.
    """
    normalised = (inputs - model.input_mean) / model.input_scale
    modules = list(model.network)

    sources, pres, positions = [], [], []
    signal = normalised
    for index, module in enumerate(modules):
        if isinstance(module, nn.Linear):
            sources.append(signal[0].clone())
            signal = module(signal)
            pres.append(signal[0].clone())
            positions.append(index)
        else:
            signal = module(signal)

    gate = gate_of(model, inputs)
    kelvin = head_to_kelvin(model, signal.reshape(-1), None if gate is None else gate.reshape(-1))
    return dict(
        modules=modules,
        positions=positions,
        sources=sources,
        pres=pres,
        gate=None if gate is None else gate.reshape(-1),
        head=signal.reshape(-1),
        kelvin=float(kelvin.reshape(-1)[0]),
    )


@torch.no_grad()
def tail(modules: list[nn.Module], position: int, pre: Tensor) -> Tensor:
    """``[B, out]`` pre-activations of the layer at ``position`` to ``[B, 1]`` head output.

    Everything downstream of that layer, applied to a *batch* of perturbed
    pre-activations. For the head there is nothing downstream and the
    pre-activation is already the output.
    """
    signal = pre
    for module in modules[position + 1 :]:
        signal = module(signal)
    return signal


@torch.no_grad()
def ablate_layer(model: nn.Module, pieces: dict, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """``(weight_effects, bias_effects)`` in Kelvin for one layer, all at once.

    Zeroing ``w_ji`` removes exactly ``w_ji v_i`` from unit ``j``'s pre-activation
    and touches nothing else in that layer or below it; zeroing ``b_j`` removes
    ``b_j`` from the same place. So every ablation of the layer is one row of a
    perturbed pre-activation matrix, and the whole set costs one batched pass
    through the layers above -- exact, not sampled.

    Returned in the contribution convention: ``T_hat - T_hat|_{theta=0}``, i.e. how
    much having the parameter raises the prediction.
    """
    position = pieces["positions"][layer]
    linear = pieces["modules"][position]
    source = pieces["sources"][layer]
    pre = pieces["pres"][layer]
    gate = pieces["gate"]
    baseline = pieces["kelvin"]

    weight = linear.weight.detach()
    out_count, in_count = weight.shape
    edge = weight * source.unsqueeze(0)  # [out, in], the term each weight carries

    def kelvin_of(perturbed: Tensor) -> np.ndarray:
        head = tail(pieces["modules"], position, perturbed).reshape(-1)
        broadcast = None if gate is None else gate.expand_as(head)
        return head_to_kelvin(model, head, broadcast).cpu().numpy()

    rows = out_count * in_count
    perturbed = pre.unsqueeze(0).repeat(rows, 1)
    perturbed[torch.arange(rows), torch.arange(out_count).repeat_interleave(in_count)] -= (
        edge.reshape(-1)
    )
    weight_effects = baseline - kelvin_of(perturbed)

    if linear.bias is None:
        bias_effects = np.empty(0)
    else:
        perturbed = pre.unsqueeze(0).repeat(out_count, 1)
        perturbed[torch.arange(out_count), torch.arange(out_count)] -= linear.bias.detach()
        bias_effects = baseline - kelvin_of(perturbed)

    return weight_effects.reshape(out_count, in_count), bias_effects


@torch.no_grad()
def ablate_scalars(model: nn.Module, pieces: dict) -> dict[str, float]:
    """Contributions of the two parameters that are not in the stack.

    ``p``, the gate offset, and ``b_out``, the bias added after the gate. Both are
    single scalars sitting outside the dense layers, and both are removed by hand
    here rather than by the layer machinery above.
    """
    effects: dict[str, float] = {}
    head = pieces["head"]
    gate = pieces["gate"]
    baseline = pieces["kelvin"]

    if gate is not None and hasattr(model, "gate_offset"):
        without = gate - model.gate_offset.detach().reshape(-1)
        effects["p"] = baseline - float(
            head_to_kelvin(model, head, without).reshape(-1)[0]
        )
    post_bias = getattr(model, "bias", None)
    if post_bias is not None:
        latent = head if gate is None else head * gate
        kelvin = model.temperature_offset + model.temperature_scale * latent
        effects["b_out"] = baseline - float(kelvin.reshape(-1)[0])
    return effects


def taylor_terms(model: nn.Module, inputs: Tensor) -> dict[str, np.ndarray]:
    """``theta * dT_hat/dtheta`` for every parameter, from one backward pass.

    Keyed by the parameter's name in ``named_parameters``, which is what the index
    built in :func:`attribute` joins against.
    """
    model.zero_grad(set_to_none=True)
    normalised = (inputs - model.input_mean) / model.input_scale
    head = model.network(normalised).reshape(-1)
    gate = gate_of(model, inputs)
    kelvin = head_to_kelvin(model, head, None if gate is None else gate.reshape(-1))
    kelvin.reshape(-1)[0].backward()

    terms = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            terms[name] = np.zeros(parameter.numel())
        else:
            terms[name] = (
                (parameter.detach() * parameter.grad).reshape(-1).cpu().numpy()
            )
    model.zero_grad(set_to_none=True)
    return terms


def attribute(model: nn.Module, inputs: Tensor) -> dict:
    """One position's full attribution: a record per scalar parameter.

    Returns ``kelvin`` and four aligned arrays -- ``names``, ``groups``,
    ``ablation``, ``taylor`` -- covering every trainable scalar in the model,
    the gate offset and the post-gate bias included.
    """
    pieces = forward_pieces(model, inputs)
    terms = taylor_terms(model, inputs)
    layers = linear_layers(model)
    tags = layer_tags(len(layers))

    names: list[str] = []
    groups: list[str] = []
    ablation: list[np.ndarray] = []
    taylor: list[np.ndarray] = []

    for layer, ((position, linear), tag) in enumerate(zip(layers, tags)):
        weight_effects, bias_effects = ablate_layer(model, pieces, layer)
        out_count, in_count = weight_effects.shape
        sources = source_names(model, layer, in_count)

        names += [
            f"W_{tag}[{target},{source}]"
            for target in range(out_count)
            for source in sources
        ]
        groups += [f"W_{tag}"] * weight_effects.size
        ablation.append(weight_effects.reshape(-1))
        taylor.append(terms[f"network.{position}.weight"])

        if bias_effects.size:
            names += [f"b_{tag}[{target}]" for target in range(out_count)]
            groups += [f"b_{tag}"] * bias_effects.size
            ablation.append(bias_effects)
            taylor.append(terms[f"network.{position}.bias"])

    for name, effect in ablate_scalars(model, pieces).items():
        names.append(name)
        groups.append(name)
        ablation.append(np.array([effect]))
        taylor.append(terms["gate_offset" if name == "p" else "bias"])

    return dict(
        kelvin=pieces["kelvin"],
        gate=None if pieces["gate"] is None else float(pieces["gate"].reshape(-1)[0]),
        names=np.array(names),
        groups=np.array(groups),
        ablation=np.concatenate(ablation),
        taylor=np.concatenate(taylor),
    )


# ---------------------------------------------------------------------------
# Shared chrome
# ---------------------------------------------------------------------------


def style(axis, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    if title:
        axis.set_title(title, fontsize=10, color=INK)
    if xlabel:
        axis.set_xlabel(xlabel, fontsize=9, color=SECONDARY_INK, labelpad=2)
    if ylabel:
        axis.set_ylabel(ylabel, fontsize=9, color=SECONDARY_INK, labelpad=2)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_facecolor(SURFACE)
    axis.tick_params(labelsize=8, colors=MUTED)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)


def position_label(offset_mm: float, record: dict) -> str:
    """``d = +0.00 mm   T_hat = 1613 K`` -- the position and what the model says there."""
    gate = "" if record["gate"] is None else f",  G = {record['gate']:.3f}"
    return f"d = {offset_mm:+.2f} mm    $\\hat{{T}}$ = {record['kelvin']:.0f} K{gate}"


# ---------------------------------------------------------------------------
# Figure: the ranking
# ---------------------------------------------------------------------------


def draw_top(
    model_name: str,
    checkpoint: Path,
    offsets_mm: np.ndarray,
    records: list[dict],
    top: int,
    scale: str,
) -> Figure:
    """Per position, the parameters with the largest ``|ablation|``, named.

    ``scale='row'`` gives each position its own x-axis, which is what the question
    "what runs *this* position" wants: at +5 mm the largest contribution is 600 K
    and at the beam it is 1 100 K, and on one shared axis the far rows collapse to
    slivers. Nothing is lost by splitting them, because the row's own maximum is
    printed in its title and every bar carries its number. ``scale='shared'``
    puts them all on one axis instead, for reading the magnitudes against each
    other directly.
    """
    figure, axes = plt.subplots(
        len(records), 1, figsize=(11.5, 0.30 * top * len(records) + 2.4), squeeze=False
    )

    def span_of(record: dict) -> float:
        order = np.argsort(-np.abs(record["ablation"]))[:top]
        return max(
            float(np.abs(record["ablation"][order]).max()),
            float(np.abs(record["taylor"][order]).max()),
        )

    shared = max(span_of(record) for record in records)

    for axis, offset, record in zip(axes[:, 0], offsets_mm, records):
        order = np.argsort(-np.abs(record["ablation"]))[:top]
        values = record["ablation"][order]
        linear = record["taylor"][order]
        names = record["names"][order]
        heights = np.arange(len(order))[::-1]
        limit = 1.30 * (shared if scale == "shared" else span_of(record))

        axis.barh(
            heights,
            values,
            height=0.68,
            color=[POSITIVE if value >= 0 else NEGATIVE for value in values],
            edgecolor="none",
        )
        axis.scatter(
            linear, heights, s=26, facecolors="none", edgecolors=INK, linewidths=1.0,
            zorder=3,
        )
        for height, value, ring in zip(heights, values, linear):
            # Past whichever of the two marks reaches further out, so the number
            # never lands on the Taylor ring.
            edge = max(abs(value), abs(ring)) * np.sign(value if value else 1.0)
            axis.annotate(
                f"{value:+.1f}",
                xy=(edge, height),
                xytext=(5 if value >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=7.5,
                color=SECONDARY_INK,
            )

        axis.set_yticks(heights)
        axis.set_yticklabels(names, fontsize=7.5)
        axis.set_xlim(-limit, limit)
        axis.axvline(0.0, color=AXIS, linewidth=0.9)
        style(
            axis,
            ylabel="",
            title=position_label(float(offset), record)
            + f"      largest $|$ablation$|$ = {span_of(record):.0f} K",
        )
        axis.grid(False, axis="y")

    axes[-1, 0].set_xlabel(
        "contribution to $\\hat{T}$  [K]      "
        "(bar: ablation $\\hat{T}-\\hat{T}|_{\\theta=0}$;   ring: Taylor "
        "$\\theta\\,\\partial\\hat{T}/\\partial\\theta$)",
        fontsize=9,
        color=SECONDARY_INK,
    )
    axis_note = (
        "each row on its own x-axis" if scale == "row" else "one shared x-axis"
    )
    figure.suptitle(
        f"{model_name} -- the {top} parameters that run each position\n"
        f"{checkpoint.stem}   |   {axis_note}",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    return figure


# ---------------------------------------------------------------------------
# Figure: group shares
# ---------------------------------------------------------------------------


def group_share(record: dict, order: list[str]) -> np.ndarray:
    """Each group's share of the total ``|ablation|`` at one position, in per cent."""
    magnitude = np.abs(record["ablation"])
    total = magnitude.sum()
    shares = np.array(
        [magnitude[record["groups"] == group].sum() for group in order], dtype=float
    )
    return 100.0 * shares / total if total > 0 else shares


def group_mean(record: dict, order: list[str]) -> np.ndarray:
    """Each group's mean ``|ablation|`` *per parameter*, in Kelvin.

    The companion to :func:`group_share`, and the reason both are drawn. A share
    of the total is a share of a sum over thousands of terms, so it is structurally
    unfair to a group that holds one number: the gate offset ``p`` can be the
    single largest contributor in the network and still show 1 % of the total,
    because the 4 096 weights of ``W_L2`` outnumber it four thousand to one. The
    per-parameter mean asks the other question -- how much is one parameter of
    this kind worth -- and that is the one "which parameter dominates" means.
    """
    magnitude = np.abs(record["ablation"])
    return np.array(
        [
            magnitude[record["groups"] == group].mean() if (record["groups"] == group).any()
            else np.nan
            for group in order
        ],
        dtype=float,
    )


def draw_group_share(
    offsets_mm: np.ndarray,
    per_model: dict[str, list[dict]],
    checkpoints: dict[str, Path],
) -> Figure:
    """Which *part* of the network runs which position, two ways.

    Top row: each group's share of the total ``sum |ablation|``, which says where
    the bulk of the attribution sits. Bottom row: each group's mean ``|ablation|``
    *per parameter*, which says what one parameter of that kind is worth. They
    disagree sharply for the single scalars, and both are needed -- see
    :func:`group_mean`.

    Heat-maps rather than stacked bars: there are ten groups, and ten categorical
    hues is past the point where hue can carry identity. One sequential ramp with
    the number printed in the cell says it without a ten-colour legend. A white
    cell means the model has no parameter of that kind.
    """
    order: list[str] = []
    for records in per_model.values():
        for group in dict.fromkeys(records[0]["groups"].tolist()):
            if group not in order:
                order.append(group)

    figure, axes = plt.subplots(
        2, len(per_model),
        figsize=(4.6 * len(per_model) + 1.8, 0.82 * len(order) + 3.0),
        squeeze=False, sharey=True,
    )

    rows = (
        (group_share, "share of total $\\sum|$ablation$|$  [%]", "{:.0f}", 60.0),
        (group_mean, "mean $|$ablation$|$ per parameter  [K]", "{:.3g}", None),
    )

    for row, (metric, label, fmt, fixed) in enumerate(rows):
        tables = {}
        for name, records in per_model.items():
            present = [g for g in order if g in set(records[0]["groups"].tolist())]
            table = np.full((len(order), len(records)), np.nan)
            for column, record in enumerate(records):
                for group, value in zip(present, metric(record, present)):
                    table[order.index(group), column] = value
            tables[name] = table
        ceiling = fixed or float(
            np.nanpercentile(np.concatenate([t.ravel() for t in tables.values()]), 97)
        )

        image = None
        for axis, (name, table) in zip(axes[row], tables.items()):
            image = axis.imshow(
                table, cmap=SEQUENTIAL, vmin=0.0, vmax=ceiling, aspect="auto",
                interpolation="nearest",
            )
            for index in range(len(order)):
                for column in range(table.shape[1]):
                    value = table[index, column]
                    if np.isnan(value):
                        continue
                    axis.text(
                        column, index, fmt.format(value), ha="center", va="center",
                        fontsize=7.5,
                        color="#ffffff" if value > 0.55 * ceiling else INK,
                    )
            axis.set_xticks(range(table.shape[1]))
            axis.set_xticklabels([f"{offset:+.2f}" for offset in offsets_mm], fontsize=8)
            axis.set_yticks(range(len(order)))
            axis.set_yticklabels(order, fontsize=8.5)
            axis.tick_params(length=0, colors=SECONDARY_INK)
            if row == 1:
                axis.set_xlabel("d  [mm]", fontsize=9, color=SECONDARY_INK)
            if row == 0:
                axis.set_title(name, fontsize=11, color=MODEL_COLOURS.get(name, INK))

        bar = figure.colorbar(
            image, ax=axes[row].tolist(), shrink=0.86, pad=0.02, fraction=0.024
        )
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=8)

    stems = "   |   ".join(f"{n}: {p.stem}" for n, p in checkpoints.items())
    figure.suptitle(
        "which group of parameters runs which position\n" + stems, fontsize=12
    )
    return figure


# ---------------------------------------------------------------------------
# Figure: concentration
# ---------------------------------------------------------------------------


def concentration_metrics(record: dict) -> tuple[float, float, float]:
    """``(share of the top parameter, rank for 50 %, rank for 90 %)``.

    Three numbers instead of a curve. The cumulative-share curves for six
    positions land on top of each other and their labels collide at the crossing,
    so what the curve was for -- is this point held up by a handful of parameters
    or by all of them -- is read off directly instead.
    """
    magnitude = np.sort(np.abs(record["ablation"]))[::-1]
    total = magnitude.sum()
    if total <= 0.0:
        return 0.0, float(magnitude.size), float(magnitude.size)
    cumulative = 100.0 * np.cumsum(magnitude) / total
    return (
        100.0 * magnitude[0] / total,
        float(np.searchsorted(cumulative, 50.0) + 1),
        float(np.searchsorted(cumulative, 90.0) + 1),
    )


def draw_concentration(
    offsets_mm: np.ndarray,
    per_model: dict[str, list[dict]],
    checkpoints: dict[str, Path],
) -> Figure:
    """How few parameters each position rests on.

    Three panels: what fraction of the whole attribution the single largest
    parameter owns, and how many parameters it takes to reach half of it and nine
    tenths of it. A small number means a point a handful of parameters run; a
    large one means a point the network votes on collectively.
    """
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), squeeze=False)
    panels = (
        (0, "top parameter's share  [%]", "how much the single largest owns", False),
        (1, "parameters", "to reach 50 % of $\\sum|$ablation$|$", True),
        (2, "parameters", "to reach 90 % of $\\sum|$ablation$|$", True),
    )

    curves = {
        name: np.array([concentration_metrics(record) for record in records])
        for name, records in per_model.items()
    }

    for column, ylabel, title, logscale in panels:
        axis = axes[0][column]
        ends = []
        for name, table in curves.items():
            colour = MODEL_COLOURS.get(name, INK)
            axis.plot(offsets_mm, table[:, column], color=colour, linewidth=2.0,
                      marker="o", markersize=5)
            ends.append((float(offsets_mm[-1]), float(table[-1, column]), name, colour))
        # Direct-labelled as well as coloured: five series, and the aqua of
        # `cjmlp` sits under 3:1 against the surface, so the label is the relief.
        low, high = axis.get_ylim()
        for _, value, name, colour in sorted(ends, key=lambda item: item[1]):
            axis.annotate(
                name, xy=(offsets_mm[-1], value), xytext=(5, 0),
                textcoords="offset points", fontsize=8, color=colour, va="center",
                annotation_clip=False,
            )
        if logscale:
            axis.set_yscale("log")
        axis.axvline(0.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
        style(axis, xlabel="distance from beam centre  [mm]", ylabel=ylabel, title=title)

    stems = "   |   ".join(f"{n}: {p.stem}" for n, p in checkpoints.items())
    figure.suptitle("how concentrated each position is\n" + stems, fontsize=12)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    return figure


# ---------------------------------------------------------------------------
# Figure: do the two measures agree
# ---------------------------------------------------------------------------


def draw_method_check(
    offsets_mm: np.ndarray,
    per_model: dict[str, list[dict]],
    checkpoints: dict[str, Path],
    columns: Sequence[int],
    top: int,
) -> Figure:
    """Ablation against Taylor for every parameter, at a few positions.

    The diagonal is where a locally linear network would put every point. What
    falls off it is where removing the parameter outright does something its
    gradient did not predict -- and any claim from the ranking figure about such a
    parameter is a claim resting on the ablation alone.
    """
    picks = [index for index in columns if 0 <= index < len(offsets_mm)]
    figure, axes = plt.subplots(
        len(per_model), len(picks),
        figsize=(3.7 * len(picks) + 1.0, 3.5 * len(per_model) + 1.2),
        squeeze=False,
    )

    for row, (name, records) in enumerate(per_model.items()):
        for column, index in enumerate(picks):
            axis = axes[row][column]
            record = records[index]
            ablation, linear = record["ablation"], record["taylor"]
            span = 1.1 * max(
                float(np.abs(ablation).max()), float(np.abs(linear).max()), 1e-9
            )
            axis.plot([-span, span], [-span, span], color=MUTED, linewidth=1.0,
                      linestyle=(0, (4, 3)), zorder=1)
            axis.scatter(linear, ablation, s=4, color=MODEL_COLOURS.get(name, INK),
                         alpha=0.25, linewidths=0, zorder=2)

            ranked = np.argsort(-np.abs(ablation))[:top]
            axis.scatter(linear[ranked], ablation[ranked], s=18, facecolors="none",
                         edgecolors=INK, linewidths=0.8, zorder=3)
            for pick in ranked[:3]:
                axis.annotate(
                    record["names"][pick],
                    xy=(linear[pick], ablation[pick]),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color=INK,
                )

            correlation = (
                float(np.corrcoef(linear, ablation)[0, 1]) if ablation.size > 1 else np.nan
            )
            axis.set_xlim(-span, span)
            axis.set_ylim(-span, span)
            style(
                axis,
                xlabel="Taylor  [K]" if row == len(per_model) - 1 else "",
                ylabel=f"{name}\nablation  [K]" if column == 0 else "",
                title=position_label(float(offsets_mm[index]), record) if row == 0 else "",
            )
            axis.text(
                0.03, 0.95, f"r = {correlation:.3f}", transform=axis.transAxes,
                fontsize=8, color=SECONDARY_INK, va="top",
            )

    handles = [
        Line2D([], [], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
               label="ablation = Taylor (locally linear)"),
        Line2D([], [], color=INK, marker="o", markerfacecolor="none", linewidth=0,
               markersize=6, label=f"top {top} by $|$ablation$|$"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9,
                  bbox_to_anchor=(0.5, 0.005))
    stems = "   |   ".join(f"{n}: {p.stem}" for n, p in checkpoints.items())
    figure.suptitle(
        "do the two measures agree? ablation vs Taylor, every parameter\n" + stems,
        fontsize=12,
    )
    figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.94))
    return figure


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=["cmlp", "cgmlp", "cjmlp", "cimlp", "cemlp"])
    parser.add_argument(
        "--pick",
        default="snap0.1-s0",
        help="checkpoint tag: a substring of the stem (snap0.1-s0, snap0.1, "
        "ceded, ex1, ...), or `base` for the untagged 64x3-175W run. The default "
        "is the seed-0 run on the 0.1 s corpus, which every model drawn here is "
        "fitted at",
    )
    parser.add_argument(
        "--positions",
        nargs="+",
        type=float,
        default=list(DEFAULT_POSITIONS_MM),
        help="offsets from the beam centre along the scan axis, in mm",
    )
    parser.add_argument("--time", type=float, default=SWEEP_TIME, help="time to probe at [s]")
    parser.add_argument(
        "--top", type=int, default=14, help="parameters to rank per position"
    )
    parser.add_argument(
        "--scale",
        choices=("row", "shared"),
        default="row",
        help="x-axis of the ranking figure: `row` gives each position its own "
        "(readable at every position), `shared` puts them all on one (magnitudes "
        "comparable between positions)",
    )
    parser.add_argument(
        "--check-positions",
        nargs="+",
        type=int,
        default=[0, 3, 5],
        help="indices into --positions to draw in the method-check figure",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_FIGURES_DIR / "analysis" / "interpret"
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets_mm = np.asarray(args.positions, dtype=float)

    per_model: dict[str, list[dict]] = {}
    checkpoints: dict[str, Path] = {}

    for name in args.models:
        checkpoint = resolve_checkpoint(name, args.pick)
        print(f"\n{name}: {checkpoint}")
        model = build_agent(name, checkpoint, device=args.device).model
        checkpoints[name] = checkpoint
        stamp = checkpoint_stamp(checkpoint)

        points = probe_points(model, offsets_mm * MM, args.time)
        records = [attribute(model, points[i : i + 1]) for i in range(points.size(0))]
        per_model[name] = records

        for offset, record in zip(offsets_mm, records):
            ranked = np.argsort(-np.abs(record["ablation"]))[:5]
            leaders = ", ".join(
                f"{record['names'][index]} {record['ablation'][index]:+.1f}K"
                for index in ranked
            )
            print(
                f"  d = {offset:+6.2f} mm  T_hat = {record['kelvin']:7.1f} K  "
                f"({record['ablation'].size} params)  top: {leaders}"
            )

        figure = draw_top(name, checkpoint, offsets_mm, records, args.top, args.scale)
        path = out_dir / f"{name}_top_{stamp}.png"
        figure.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor=SURFACE)
        plt.close(figure)
        print(f"  wrote {path}")

    suffix = "-".join(args.models)
    for figure, filename in (
        (draw_group_share(offsets_mm, per_model, checkpoints), f"group_share_{suffix}.png"),
        (draw_concentration(offsets_mm, per_model, checkpoints), f"concentration_{suffix}.png"),
        (
            draw_method_check(
                offsets_mm, per_model, checkpoints, args.check_positions, args.top
            ),
            f"method_check_{suffix}.png",
        ),
    ):
        path = out_dir / filename
        figure.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor=SURFACE)
        plt.close(figure)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
