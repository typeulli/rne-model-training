"""Visualise how much every neuron and every edge of a trained MLP lights up.

:mod:`modelview` draws the *weights*, which are a property of the checkpoint and
the same wherever it is asked. This draws the **signal**, which is a property of
the checkpoint *and the point it is asked about*:

``neuron``
    ``a_j = act(sum_i w_ji v_i + b_j)`` -- the activation, one number per unit.

``edge``
    ``e_ji = w_ji v_i`` -- one number per *connection*: no activation and no sum,
    the single term that edge contributes to its target's pre-activation. The
    biases are not per-edge quantities, so each layer gets one **bias node**,
    pinned at ``v = 1``, whose outgoing edges carry ``b_j``. With it in the
    picture the arithmetic closes exactly: the edges arriving at a unit sum to
    its pre-activation, and the activation of that sum is the node.

The point is swept along the scan axis, out from the beam centre -- which is
where the field peaks, to within a fifth of a node (see
:mod:`models.cpkmlp.dataset`) -- so what the figures show is how the flow through
the network changes with distance from the peak. ``d = 0`` is the peak; ``d < 0``
is the wake behind the beam, ``d > 0`` the cold metal in front of it.

``cmlp``, ``cgmlp``, ``cjmlp`` and ``cimlp`` are the same ``4 -> 64 -> 64 -> 64 -> 1``
stack on ``(t, z, y, x)``, and differ only in what happens to the head's output:

``cmlp``    ``T_hat = T_amb + dT * net(...)`` -- nothing.
``cgmlp``   ``T_hat = T_amb + dT * (net(...) * G + b)``, ``G = g + p``, ``g`` a Gaussian on the beam.
``cjmlp``   the same with ``G = j + p``, ``j`` Rosenthal's moving-source field.
``cimlp``   the same with ``G = i + p``, ``i`` a soft-cored ``sigma / r`` on the beam.

So the gate is drawn as a stage of the graph rather than left implicit: it is the
one place the four models are not the same network, and it is also the stage that
moves the most between the peak and 8 mm off it.

**Two scales, and why the default is per-layer.** The first layer's edges are the
largest in the network by an order of magnitude -- its inputs are the normalised
coordinates, which are O(1), while a hidden activation is O(0.1) -- so one shared
scale renders every layer past the first a uniform grey. ``--normalize layer``
(the default) gives each depth its own ``max |w_ji v_i|``, taken over all the
distances drawn, so brightness is comparable **across distance**, which is the
comparison these figures exist for, and each panel prints the scale it used.
``--normalize global`` shares one scale over the whole network instead: comparable
across depth, at the cost of the deep layers.

**Why not exactly mid-scan.** ``t = 1.4 s`` is the midpoint of the corpus's time
axis and therefore *exactly* the model's ``input_mean`` for ``t``, which sends the
normalised ``t`` to zero and every edge leaving it with it -- a quarter of the
first layer, dead for an arithmetic coincidence rather than for a reason. The
default is ``t = 1.0 s``, still well inside the scan and away from that
degeneracy. Note that probing on the beam's own centreline puts ``y`` within
0.15 % of its mean as well, so the ``y`` column is genuinely near-silent here;
that one is a property of the line being swept, not of the clock.

Three figures per model, under ``figures/flow/``:

``<model>_graph_<stamp>.png``
    the network as a graph, one row per distance. Every one of the 8 512 edges is
    drawn, hue for sign and opacity and width for magnitude, with the largest
    ``--top`` per layer repainted opaque on top so the carrying paths are legible
    through the haze. Neurons are discs on a diverging scale.

``<model>_matrix_<stamp>.png``
    the same numbers without the geometry: ``w_ji v_i`` as a heat-map per layer,
    one row per distance, the bias column appended at the right. A row of one of
    these panels is one unit's arriving edges, so nothing is lost to overplotting
    here the way it is in the graph.

``figures/flow/profile_<models>.png``
    one figure for all three models: the distance sweep as continuous curves --
    the prediction, the gate, the mean ``|a|`` per layer and the mean ``|e|`` per
    layer -- so the trend the sampled rows only sample is visible whole.

Examples::

    python flowview.py
    python flowview.py --models cmlp cgmlp cjmlp --distances 0 -1.7 1.7 -8
    python flowview.py --models cjmlp --pick base --normalize global --top 200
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
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from torch import Tensor, nn

from models import build_agent
from utils import DEFAULT_CHECKPOINT_DIR, DEFAULT_FIGURES_DIR, checkpoint_stamp

MM = 1.0e-3

# The models are `P`-blind by construction, so the power is only here to name the
# run the checkpoints were trained on; no code path below passes it to a network.
POWER = 175.0

# Well inside the scan, and deliberately not the 1.4 s midpoint -- see the module
# docstring on why exactly mid-scan kills the `t` column.
SWEEP_TIME = 1.0

# The beam scans the top face. Both this and the peak that sits on it are read
# from the model's own laser module where it has one; `cmlp` has none, so these
# are the fallback -- the same calibrated numbers every `laser.py` in `models/`
# carries, but the fallback is not silent.
LASER_START_X = 4.8683 * MM
LASER_Y = 4.9929 * MM
LASER_Z = 6.0000 * MM
SCAN_SPEED = 10.0000 * MM

# Signed offsets along the scan axis for the sampled rows of the graph and matrix
# figures, in millimetres: the peak, one beam radius either side of it, and far
# enough back to be unambiguously off the pool.
DEFAULT_DISTANCES_MM = (0.0, -1.7, 1.7, -8.0)

# The continuous sweep behind the profile figure.
PROFILE_SPAN_MM = 12.0
PROFILE_SAMPLES = 481

# --- colour -----------------------------------------------------------------
# Diverging pair with a neutral midpoint, for the signed quantities (neuron
# activations, edge values). Red is positive, blue negative, matching the
# `RdBu_r` the error panels of `visualize.py` are drawn with.
POSITIVE = "#e34948"
NEGATIVE = "#2a78d6"
MIDPOINT = "#f0efec"
SIGNED_CMAP = LinearSegmentedColormap.from_list(
    "blue_neutral_red", [NEGATIVE, MIDPOINT, POSITIVE]
)

# One categorical hue per model, assigned in fixed slot order and never cycled.
MODEL_COLOURS = {
    "cmlp": "#2a78d6",
    "cgmlp": "#eb6834",
    "cjmlp": "#1baf7a",
    "cimlp": "#c0398a",
    # The light member of `cimlp`'s magenta: `cemlp` is that gate times one
    # factor, so the pair shares a hue and separates by lightness.
    "cemlp": "#e87ba4",
}
FALLBACK_COLOURS = ("#eda100", "#e87ba4", "#4a3aa7", "#e34948")

SURFACE = "#fcfcfb"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"

# The pre-activation of a unit is the sum of its arriving edges, so the bias edge
# belongs on the same scale as the weight edges -- but it is not a weight, and the
# node it leaves is not a neuron. It is drawn in the muted ink to say so.
BIAS_COLOUR = MUTED


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def resolve_checkpoint(model: str, pick: str) -> Path:
    """Choose one checkpoint for ``model`` under ``checkpoints/<model>/``.

    ``pick`` is a tag: ``base`` is the untagged ``<model>-64x3-175W-<stamp>.pt``
    run, and anything else matches the checkpoints whose stem contains it
    (``snap0.1``, ``ceded``, ``ex1``, ...). The most recently written match wins,
    so a retrained run is picked up without editing anything here, and the choice
    is printed so a figure is never a mystery.
    """
    directory = DEFAULT_CHECKPOINT_DIR / model
    candidates = sorted(directory.glob("*.pt"))
    if not candidates:
        raise FileNotFoundError(f"no checkpoints under {directory}")

    prefix = f"{model}-64x3-175W-"
    if pick == "base":
        # Untagged: the stem is the prefix followed by the timestamp and nothing
        # else, which is what separates the plain run from `-snap0.1-`, `-ex1-`
        # and the rest.
        matches = [
            path
            for path in candidates
            if path.stem.startswith(prefix) and path.stem[len(prefix) :].count("-") == 1
        ]
    else:
        matches = [path for path in candidates if pick in path.stem]
    if not matches:
        raise FileNotFoundError(
            f"no checkpoint matching {pick!r} under {directory}; "
            f"have {', '.join(path.stem for path in candidates)}"
        )
    return max(matches, key=lambda path: path.stat().st_mtime)


# ---------------------------------------------------------------------------
# The forward pass, opened up
# ---------------------------------------------------------------------------


def beam_centre(model: nn.Module, time: float) -> tuple[float, float, float]:
    """``(x, y, z)`` of the beam at ``time``, from the model's own laser module."""
    package = type(model).__module__.rsplit(".", 1)[0]
    try:
        laser = __import__(f"{package}.laser", fromlist=["laser"])
    except ImportError:
        return LASER_START_X + SCAN_SPEED * time, LASER_Y, LASER_Z
    return (
        float(laser.LASER_START_X + laser.SCAN_SPEED * time),
        float(laser.LASER_Y),
        float(laser.LASER_Z),
    )


def gate_of(model: nn.Module, inputs: Tensor) -> Tensor | None:
    """``G`` at ``inputs``, or ``None`` for a model with no gate.

    Rebuilt from the model's own buffers rather than from its laser module's
    current defaults, so a checkpoint trained with a different sharpness or
    diffusivity is gated with the value that rides in the file.
    """
    if not hasattr(model, "gate_offset"):
        return None
    # `COORD_COLUMNS` -- which columns of a `(t, z, y, x)` row hold `(x, y, z, t)`
    # -- is a constant of the model's module, not an attribute of the instance.
    module = __import__(type(model).__module__, fromlist=["model"])
    columns = getattr(module, "COORD_COLUMNS", None)
    if columns is None:
        return None
    coords = inputs[:, list(columns)]

    if hasattr(model, "gaussian_exponent_scale"):
        from models.cgmlp.laser import beam_gaussian

        base = beam_gaussian(coords, model.gaussian_exponent_scale)
    elif hasattr(model, "thickness"):
        from models.cjmlp.laser import moving_source

        base = moving_source(
            coords,
            diffusivity=model.diffusivity,
            soft_core=model.soft_core,
            thickness=model.thickness,
            images=model.images,
        )
    elif hasattr(model, "diffusivity"):
        # `cemlp`: a diffusivity but no plate, because its envelope is the bare
        # `n = 0` term and carries no image sources. Keyed on `thickness` above
        # rather than on `diffusivity`, which both families have.
        from models.cemlp.laser import exponential_gate

        base = exponential_gate(coords, model.soft_core, model.diffusivity)
    elif hasattr(model, "soft_core"):
        # After the two branches above, not before them: `cjmlp` and `cemlp`
        # carry a `soft_core` too, and there it is the regulariser of a
        # moving-source field rather than the whole shape of the envelope.
        from models.cimlp.laser import radial_gate

        base = radial_gate(coords, model.soft_core)
    else:
        return None
    return base + model.gate_offset


@torch.no_grad()
def trace(model: nn.Module, inputs: Tensor) -> dict:
    """Every neuron and every edge of one forward pass at a single point.

    ``inputs`` is ``[1, 4]`` of ``(t, z, y, x)`` in SI units -- the model's own
    input order. Returns

    ``inputs``    ``[4]``, the normalised inputs the first layer actually sees
    ``layers``    one dict per ``nn.Linear``, with ``weight [out, in]``,
                  ``bias [out] | None``, ``source [in]`` (the ``v`` arriving),
                  ``edge [out, in]`` (``w_ji v_i``), ``pre [out]`` (the sum, plus
                  bias) and ``node [out]`` (the activation; the head has none, so
                  there ``node == pre``)
    ``gate``      ``G`` if the model has one, else ``None``
    ``head``      the head's output before the gate
    ``latent``    after the gate and the post-gate bias
    ``kelvin``    the temperature the model reports

    Nothing is assumed about the architecture beyond "the stack is an
    ``nn.Sequential`` of ``nn.Linear`` and elementwise layers", so the same
    function serves all three models -- and the gate, which is not in the stack,
    is applied afterwards exactly as :meth:`forward` applies it.
    """
    normalised = (inputs - model.input_mean) / model.input_scale

    layers: list[dict] = []
    signal = normalised
    for module in model.network:
        if isinstance(module, nn.Linear):
            weight = module.weight.detach()
            bias = None if module.bias is None else module.bias.detach()
            source = signal[0].detach()
            edge = weight * source.unsqueeze(0)
            pre = edge.sum(dim=1) + (0.0 if bias is None else bias)
            layers.append(
                dict(
                    weight=weight.cpu().numpy(),
                    bias=None if bias is None else bias.cpu().numpy(),
                    source=source.cpu().numpy(),
                    edge=edge.cpu().numpy(),
                    pre=pre.cpu().numpy(),
                    node=pre.cpu().numpy(),  # overwritten if an activation follows
                )
            )
            signal = pre.unsqueeze(0)
        else:
            signal = module(signal)
            layers[-1]["node"] = signal[0].detach().cpu().numpy()

    head = float(signal.reshape(-1)[0])
    gate = gate_of(model, inputs)
    gate_value = None if gate is None else float(gate.reshape(-1)[0])

    latent = head if gate_value is None else head * gate_value
    post_bias = getattr(model, "bias", None)
    if post_bias is not None:
        latent = latent + float(post_bias.detach().reshape(-1)[0])

    kelvin = float(model.temperature_offset) + float(model.temperature_scale) * latent
    return dict(
        inputs=normalised[0].detach().cpu().numpy(),
        layers=layers,
        gate=gate_value,
        head=head,
        latent=latent,
        kelvin=kelvin,
    )


def probe_points(model: nn.Module, offsets_m: np.ndarray, time: float) -> Tensor:
    """``[n, 4]`` of ``(t, z, y, x)`` at the beam, displaced along the scan axis."""
    x_l, y_l, z_l = beam_centre(model, time)
    count = offsets_m.size
    return torch.tensor(
        np.stack(
            (
                np.full(count, time),
                np.full(count, z_l),
                np.full(count, y_l),
                x_l + offsets_m,
            ),
            axis=-1,
        ),
        dtype=torch.float32,
    )


# ---------------------------------------------------------------------------
# Scales
# ---------------------------------------------------------------------------


def edge_scales(
    records: list[dict], mode: str, clip: float
) -> tuple[list[float], list[float]]:
    """``(scales, maxima)``: one colour limit and one true max per layer.

    Taken over every distance in ``records``, so brightness means the same thing
    from row to row. ``mode='layer'`` gives each depth its own; ``mode='global'``
    gives them all the largest.

    **Why a percentile and not the maximum.** These distributions are extremely
    heavy-tailed -- for a 64x64 layer the largest ``|w_ji v_i|`` runs 20 to 30
    times the 99th percentile, on a handful of edges out of 4 096 -- so scaling to
    the maximum paints 99 % of the network the colour of nothing in order to keep
    one edge from clipping. The limit is the ``clip``-th percentile instead and the
    few above it saturate; both numbers are reported on the figure, so what was
    clipped is never hidden.

    The bias edges are included, since they land on the same pre-activation sum as
    the weight edges and are drawn on the same scale.
    """
    scales, maxima = [], []
    for index in range(len(records[0]["layers"])):
        values = []
        for record in records:
            layer = record["layers"][index]
            values.append(np.abs(layer["edge"]).reshape(-1))
            if layer["bias"] is not None:
                values.append(np.abs(layer["bias"]).reshape(-1))
        pooled = np.concatenate(values)
        scales.append(float(np.percentile(pooled, clip)) or 1.0)
        maxima.append(float(pooled.max()))
    if mode == "global":
        return [max(scales)] * len(scales), [max(maxima)] * len(maxima)
    return scales, maxima


def node_scales(records: list[dict], clip: float) -> tuple[float, float, float]:
    """``(input, activation, activation_max)`` symmetric colour limits.

    Two scales, not one: the input column holds normalised coordinates and the
    others hold activations, and the coordinates are several times larger. Sharing
    a scale would leave every neuron in the network the colour of zero. The
    activation limit is the ``clip``-th percentile, for the reason
    :func:`edge_scales` gives; the inputs are four numbers, so theirs is the max.
    """
    inputs = max(float(np.abs(record["inputs"]).max()) for record in records)
    pooled = np.concatenate(
        [np.abs(layer["node"]).reshape(-1) for record in records for layer in record["layers"]]
    )
    return inputs or 1.0, float(np.percentile(pooled, clip)) or 1.0, float(pooled.max())


# ---------------------------------------------------------------------------
# The graph figure
# ---------------------------------------------------------------------------


def node_positions(count: int, span: float = 0.96) -> np.ndarray:
    """``count`` evenly spaced heights in ``[0, 1]``, centred, unit 0 at the top.

    Descending, so unit 0 is the topmost disc -- which is where row 0 of the
    matrix figure's heat-maps is, and the two figures are meant to be read
    against each other.

    A 4-unit input layer is not stretched over the same height as a 64-unit
    hidden one: ``span`` is scaled down for small layers so the input column
    stays a compact bundle the fan-out visibly spreads out from.
    """
    if count == 1:
        return np.array([0.5])
    width = span if count > 8 else span * 0.45
    return 0.5 - width * (np.linspace(0.0, 1.0, count) - 0.5)


def marker_sizes(values: np.ndarray, scale: float, largest: float) -> np.ndarray:
    """Disc areas for ``values``, so magnitude is size as well as colour.

    The diverging map alone leaves a small activation the colour of the surface
    and therefore invisible, which is the opposite of the point -- so ``|a_j|``
    is also the area of the disc. A square root, so the *radius* is not what
    tracks the value; and a floor, so a unit that is doing nothing is a visible
    dot rather than a gap in the column.
    """
    fraction = np.clip(np.abs(values) / scale, 0.0, 1.0)
    return 5.0 + (largest - 5.0) * np.sqrt(fraction)


def draw_graph_panel(
    axis,
    record: dict,
    scales: list[float],
    input_scale: float,
    activation_scale: float,
    top: int,
    label: str,
) -> None:
    """One distance's forward pass as a left-to-right graph on ``axis``."""
    layers = record["layers"]
    columns = [node_positions(len(layers[0]["source"]))]
    for layer in layers:
        columns.append(node_positions(len(layer["node"])))

    x_of = np.arange(len(columns), dtype=float)
    bias_y = -0.075  # the bias node sits under the column it feeds from, at v = 1

    segments: list[np.ndarray] = []
    strengths: list[np.ndarray] = []
    signs: list[np.ndarray] = []
    identity: list[np.ndarray] = []  # which layer each edge belongs to

    for index, layer in enumerate(layers):
        source_y = columns[index]
        target_y = columns[index + 1]
        scale = scales[index]

        edge = layer["edge"]  # [out, in]
        out_count, in_count = edge.shape
        start = np.empty((out_count * in_count, 2))
        end = np.empty_like(start)
        start[:, 0] = x_of[index]
        end[:, 0] = x_of[index + 1]
        start[:, 1] = np.tile(source_y, out_count)
        end[:, 1] = np.repeat(target_y, in_count)
        flat = edge.reshape(-1)
        segments.append(np.stack((start, end), axis=1))
        strengths.append(np.clip(np.abs(flat) / scale, 0.0, 1.0))
        signs.append(np.sign(flat))
        identity.append(np.full(flat.size, index))

        if layer["bias"] is not None:
            bias = layer["bias"]
            start = np.empty((bias.size, 2))
            end = np.empty_like(start)
            start[:, 0] = x_of[index]
            start[:, 1] = bias_y
            end[:, 0] = x_of[index + 1]
            end[:, 1] = target_y
            segments.append(np.stack((start, end), axis=1))
            strengths.append(np.clip(np.abs(bias) / scale, 0.0, 1.0))
            signs.append(np.sign(bias))
            identity.append(np.full(bias.size, index))

    all_segments = np.concatenate(segments)
    strength = np.concatenate(strengths)
    sign = np.concatenate(signs)
    layer_of = np.concatenate(identity)

    # Weakest first, so the edges that carry the signal end up on top of the haze
    # rather than buried under it.
    order = np.argsort(strength)
    all_segments, strength, sign, layer_of = (
        all_segments[order],
        strength[order],
        sign[order],
        layer_of[order],
    )

    colours = np.empty((strength.size, 4))
    positive = sign >= 0.0
    colours[positive] = matplotlib.colors.to_rgba(POSITIVE)
    colours[~positive] = matplotlib.colors.to_rgba(NEGATIVE)
    # Two corrections on the way from magnitude to opacity.
    #
    # The exponent, because the magnitudes span three orders and linear opacity
    # would leave everything but the top percent invisible.
    #
    # The per-layer ink budget, because the layers differ sixteenfold in how many
    # edges they hold -- 256 into `hidden 1`, 4 096 between the hidden layers, 64
    # into the head -- and alpha accumulates. The same opacity that reads as a
    # haze at 256 edges reads as a solid block at 4 096, so each layer's is
    # divided down by the square root of its edge count. Without it the two big
    # layers are a single colour and the comparison this figure is for cannot be
    # made in them at all.
    ink = np.empty(strength.size)
    for index in range(len(layers)):
        members = layer_of == index
        ink[members] = min(1.0, np.sqrt(600.0 / max(int(members.sum()), 1)))
    colours[:, 3] = np.clip(0.9 * ink * strength**0.6, 0.0, 1.0)

    axis.add_collection(
        LineCollection(
            all_segments,
            colors=colours,
            linewidths=0.1 + 0.7 * strength,
            capstyle="round",
        )
    )

    if top > 0:
        # Per layer, not globally: with per-layer scales a global top-k would
        # still be almost entirely the first layer's edges.
        picks: list[np.ndarray] = []
        for index in range(len(layers)):
            members = np.flatnonzero(layer_of == index)
            picks.append(members[-min(top, members.size) :])
        highlight = np.concatenate(picks)
        opaque = colours[highlight].copy()
        opaque[:, 3] = 1.0
        axis.add_collection(
            LineCollection(
                all_segments[highlight],
                colors=opaque,
                linewidths=0.4 + 1.5 * strength[highlight],
                capstyle="round",
                zorder=3,
            )
        )

    # -- the neurons ---------------------------------------------------------
    axis.scatter(
        np.full(columns[0].size, x_of[0]),
        columns[0],
        c=record["inputs"],
        cmap=SIGNED_CMAP,
        norm=Normalize(-input_scale, input_scale),
        s=marker_sizes(record["inputs"], input_scale, 78.0),
        linewidths=0.4,
        edgecolors=SURFACE,
        zorder=4,
    )
    for name, height, value in zip(("t", "z", "y", "x"), columns[0], record["inputs"]):
        axis.text(
            x_of[0] - 0.06,
            height,
            f"{name} = {value:+.3f}",
            ha="right",
            va="center",
            fontsize=7.5,
            color=SECONDARY_INK,
        )

    activation_norm = Normalize(-activation_scale, activation_scale)
    for index, layer in enumerate(layers):
        heights = columns[index + 1]
        axis.scatter(
            np.full(heights.size, x_of[index + 1]),
            heights,
            c=layer["node"],
            cmap=SIGNED_CMAP,
            norm=activation_norm,
            s=marker_sizes(
                layer["node"], activation_scale, 78.0 if heights.size <= 8 else 40.0
            ),
            linewidths=0.4,
            edgecolors=SURFACE,
            zorder=4,
        )
        if layer["bias"] is not None:
            axis.scatter(
                [x_of[index]],
                [bias_y],
                marker="s",
                s=34.0,
                facecolors=SURFACE,
                edgecolors=BIAS_COLOUR,
                linewidths=1.0,
                zorder=4,
            )

    # -- the gate stage ------------------------------------------------------
    tail_x = x_of[-1]
    if record["gate"] is not None:
        tail_x = x_of[-1] + 0.6
        axis.annotate(
            "",
            xy=(tail_x, 0.5),
            xytext=(x_of[-1], 0.5),
            arrowprops=dict(arrowstyle="-|>", color=SECONDARY_INK, linewidth=1.2),
        )
        axis.text(
            x_of[-1] + 0.3,
            0.535,
            f"$\\times\\,G$ = {record['gate']:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=SECONDARY_INK,
        )
        axis.scatter(
            [tail_x],
            [0.5],
            c=[record["latent"]],
            cmap=SIGNED_CMAP,
            norm=activation_norm,
            s=marker_sizes(np.array([record["latent"]]), activation_scale, 78.0),
            linewidths=0.4,
            edgecolors=SURFACE,
            zorder=4,
        )

    axis.text(
        tail_x + 0.13,
        0.5,
        f"$\\hat{{T}}$ = {record['kelvin']:.1f} K",
        ha="left",
        va="center",
        fontsize=9.5,
        color=INK,
    )

    axis.set_xlim(-0.72, x_of[-1] + 1.6)
    axis.set_ylim(bias_y - 0.06, 1.05)
    axis.set_ylabel(label, fontsize=9.5, color=INK, labelpad=6)
    axis.set_yticks([])
    axis.set_xticks([])
    axis.set_facecolor(SURFACE)
    for spine in axis.spines.values():
        spine.set_visible(False)


def draw_graph(
    model_name: str,
    checkpoint: Path,
    records: list[dict],
    labels: list[str],
    scales: list[float],
    maxima: list[float],
    normalize: str,
    top: int,
    clip: float,
) -> Figure:
    """The graph figure: one row per distance, on scales shared across the rows."""
    input_scale, activation_scale, activation_max = node_scales(records, clip)

    figure, axes = plt.subplots(
        len(records), 1, figsize=(13.5, 3.5 * len(records) + 1.6), squeeze=False
    )
    for axis, record, label in zip(axes[:, 0], records, labels):
        draw_graph_panel(
            axis, record, scales, input_scale, activation_scale, top, label
        )

    header = axes[0, 0]
    for index, name in enumerate(["(t, z, y, x)", "hidden 1", "hidden 2", "hidden 3", "head"]):
        header.text(
            float(index), 1.005, name, ha="center", va="bottom", fontsize=9.5,
            color=SECONDARY_INK,
        )
    for index, (scale, largest) in enumerate(zip(scales, maxima)):
        header.text(
            index + 0.5,
            1.005,
            f"|wv| full at {scale:.3g}\nmax {largest:.3g}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=MUTED,
            linespacing=1.15,
        )

    handles = [
        Line2D([], [], color=POSITIVE, linewidth=2.0, label="edge $w_{ji}v_i > 0$"),
        Line2D([], [], color=NEGATIVE, linewidth=2.0, label="edge $w_{ji}v_i < 0$"),
        Line2D(
            [],
            [],
            color=BIAS_COLOUR,
            marker="s",
            markerfacecolor=SURFACE,
            markersize=6,
            linewidth=0,
            label="bias node ($v = 1$, its edges carry $b_j$)",
        ),
        Line2D(
            [],
            [],
            color=MUTED,
            marker="o",
            markerfacecolor=MIDPOINT,
            markersize=7,
            linewidth=0,
            label="neuron: hue and area both $\propto a_j$",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.006),
    )

    panel = axes.ravel().tolist()
    activation_bar = figure.colorbar(
        plt.cm.ScalarMappable(Normalize(-activation_scale, activation_scale), SIGNED_CMAP),
        ax=panel,
        shrink=0.3,
        pad=0.015,
        fraction=0.02,
        anchor=(0.0, 0.72),
    )
    activation_bar.set_label(
        f"neuron activation $a_j$  (max $|a|$ = {activation_max:.3g})", fontsize=9
    )
    activation_bar.ax.tick_params(labelsize=8)
    input_bar = figure.colorbar(
        plt.cm.ScalarMappable(Normalize(-input_scale, input_scale), SIGNED_CMAP),
        ax=panel,
        shrink=0.3,
        pad=0.015,
        fraction=0.02,
        anchor=(0.0, 0.22),
    )
    input_bar.set_label("normalised input $v_i$", fontsize=9)
    input_bar.ax.tick_params(labelsize=8)

    scaling = (
        f"per-layer {clip:g}th-percentile scale"
        if normalize == "layer"
        else f"one global scale, $\\pm${scales[0]:.3g}"
    )
    figure.suptitle(
        f"{model_name} -- signal flow by distance from the peak\n"
        f"{checkpoint.stem}   |   edges: hue = sign, opacity and width "
        f"$\\propto |w_{{ji}}v_i|$, {scaling}; top {top} per layer repainted opaque",
        fontsize=12,
    )
    return figure


# ---------------------------------------------------------------------------
# The matrix figure
# ---------------------------------------------------------------------------


def draw_matrix(
    model_name: str,
    checkpoint: Path,
    records: list[dict],
    labels: list[str],
    scales: list[float],
    maxima: list[float],
    normalize: str,
    clip: float,
) -> Figure:
    """``w_ji v_i`` per layer as a heat-map: one row per distance, one column per layer.

    The graph overplots -- 4 096 edges between two 64-unit layers cannot all be
    seen -- so the same numbers are also drawn as the matrices they are. A row of
    one of these panels is one unit's arriving edges, and it sums (with the bias
    column, drawn last and separated by a gap) to that unit's pre-activation.
    """
    layer_count = len(records[0]["layers"])
    figure, axes = plt.subplots(
        len(records),
        layer_count,
        figsize=(3.1 * layer_count + 1.6, 2.9 * len(records) + 1.4),
        squeeze=False,
    )

    images = []
    for row, (record, label) in enumerate(zip(records, labels)):
        for column, layer in enumerate(record["layers"]):
            axis = axes[row][column]
            scale = scales[column]
            block = layer["edge"]
            if layer["bias"] is not None:
                # A blank column of NaN separates the bias from the weights, so
                # the appended column cannot be mistaken for an input.
                gap = np.full((block.shape[0], 1), np.nan)
                block = np.concatenate((block, gap, layer["bias"].reshape(-1, 1)), axis=1)
            image = axis.imshow(
                block,
                cmap=SIGNED_CMAP,
                vmin=-scale,
                vmax=scale,
                aspect="auto",
                interpolation="nearest",
            )
            if row == 0:
                images.append(image)
                name = "head" if column == layer_count - 1 else f"hidden {column + 1}"
                shape = "x".join(str(size) for size in layer["edge"].shape)
                tail = " +b" if layer["bias"] is not None else " (no b)"
                axis.set_title(
                    f"{name}  {shape}{tail}\n$\\pm${scale:.3g}   "
                    f"(max {maxima[column]:.3g})",
                    fontsize=9,
                    color=INK,
                    linespacing=1.3,
                )
            if column == 0:
                # Four named inputs and the bias, rather than four anonymous
                # columns -- and it is worth naming them, because two of the four
                # are near-silent here and the figure should say which.
                axis.set_xticks(
                    list(range(layer["edge"].shape[1])) + [layer["edge"].shape[1] + 1]
                )
                axis.set_xticklabels(["t", "z", "y", "x", "$b$"], fontsize=8)
                axis.tick_params(length=0, colors=SECONDARY_INK)
            else:
                axis.set_xticks([])
            axis.set_yticks([])
            axis.set_facecolor(SURFACE)
        axes[row][0].set_ylabel(label, fontsize=9.5, color=INK)

    bar = figure.colorbar(
        images[0], ax=axes.ravel().tolist(), shrink=0.6, pad=0.02, fraction=0.022
    )
    bar.set_label("$w_{ji}v_i$ / column scale", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    scaling = (
        f"per-layer {clip:g}th-percentile scale, printed per column"
        if normalize == "layer"
        else f"one global scale, $\\pm${scales[0]:.3g}"
    )
    figure.suptitle(
        f"{model_name} -- edge values $w_{{ji}}v_i$ per layer, {scaling}\n"
        f"{checkpoint.stem}   |   row = target unit $j$, column = source unit $i$; "
        f"rightmost column after the gap is $b_j$",
        fontsize=12,
    )
    return figure


# ---------------------------------------------------------------------------
# The profile figure
# ---------------------------------------------------------------------------


def sweep(model: nn.Module, offsets_m: np.ndarray, time: float) -> dict:
    """Trace every point of the continuous distance sweep.

    The per-layer arrays are ``[n, layers]``: the mean over the layer of
    ``|a_j|`` and of ``|w_ji v_i|``. A mean rather than a max, since the question
    is how much of the layer is doing anything, not whether one unit saturates.
    """
    points = probe_points(model, offsets_m, time)
    kelvin, gate, head = [], [], []
    node_means: list[list[float]] = []
    edge_means: list[list[float]] = []

    for index in range(points.size(0)):
        record = trace(model, points[index : index + 1])
        kelvin.append(record["kelvin"])
        gate.append(np.nan if record["gate"] is None else record["gate"])
        head.append(record["head"])
        node_means.append([float(np.abs(l["node"]).mean()) for l in record["layers"]])
        edge_means.append([float(np.abs(l["edge"]).mean()) for l in record["layers"]])

    return dict(
        kelvin=np.array(kelvin),
        gate=np.array(gate),
        head=np.array(head),
        node=np.array(node_means),
        edge=np.array(edge_means),
    )


def _style(axis, xlabel: str, ylabel: str, title: str) -> None:
    axis.set_title(title, fontsize=10, color=INK)
    axis.set_xlabel(xlabel, fontsize=9, color=SECONDARY_INK)
    axis.set_ylabel(ylabel, fontsize=9, color=SECONDARY_INK, labelpad=2)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_facecolor(SURFACE)
    axis.tick_params(labelsize=8, colors=MUTED)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)


def _place_end_labels(axis, entries: list[tuple[float, float, str, str]]) -> None:
    """Direct-label every curve at its right-hand end, pushed apart if they collide.

    Every series is labelled as well as coloured, so identity never rests on hue
    alone -- which the aqua of ``cjmlp`` needs, since it sits under 3:1 against
    the surface. Where the curves converge the labels would land on top of each
    other, so they are spread by the smallest shift that separates them.
    """
    if not entries:
        return
    low, high = axis.get_ylim()
    gap = 0.055 * (high - low)

    entries = sorted(entries, key=lambda item: item[1])
    heights = [item[1] for item in entries]
    for index in range(1, len(heights)):
        heights[index] = max(heights[index], heights[index - 1] + gap)
    # Centre the pushed stack back on where it started, so a collision does not
    # drag every label upwards.
    shift = (sum(item[1] for item in entries) - sum(heights)) / len(heights)
    for (x, _, name, colour), height in zip(entries, heights):
        axis.annotate(
            name,
            xy=(x, height + shift),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=colour,
            va="center",
            ha="left",
            annotation_clip=False,
        )


def _end_of(x: np.ndarray, y: np.ndarray, name: str, colour: str):
    """``(x, y, name, colour)`` at the curve's last finite point, or ``None``."""
    finite = np.isfinite(y)
    if not finite.any():
        return None
    index = int(np.flatnonzero(finite)[-1])
    return float(x[index]), float(y[index]), name, colour


def draw_profile(
    offsets_mm: np.ndarray,
    sweeps: dict[str, dict],
    colours: dict[str, str],
    checkpoints: dict[str, Path],
    time: float,
) -> Figure:
    """The continuous distance sweep, all models on shared axes."""
    figure = plt.figure(figsize=(16.5, 11.5))
    grid = figure.add_gridspec(3, 4, hspace=0.45, wspace=0.34)

    prediction = figure.add_subplot(grid[0, 0:2])
    gate_axis = figure.add_subplot(grid[0, 2:4])
    node_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]
    head_axis = figure.add_subplot(grid[1, 3])
    edge_axes = [figure.add_subplot(grid[2, column]) for column in range(4)]

    pending: dict[int, list] = {}

    def collect(axis, y, name, colour):
        axis.plot(offsets_mm, y, color=colour, linewidth=2.0)
        end = _end_of(offsets_mm, y, name, colour)
        if end is not None:
            pending.setdefault(id(axis), []).append(end)

    for name, data in sweeps.items():
        colour = colours[name]
        collect(prediction, data["kelvin"], name, colour)
        collect(head_axis, data["head"], name, colour)
        if np.isfinite(data["gate"]).any():
            collect(gate_axis, data["gate"], name, colour)
        else:
            # No gate at all, which is not the same as a gate that happens to be
            # 1 -- said once, in the model's own colour, rather than left to the
            # reader to notice the curve is missing.
            gate_axis.axhline(
                1.0, color=colour, linewidth=1.6, linestyle=(0, (5, 3)), zorder=1
            )
            pending.setdefault(id(gate_axis), []).append(
                (float(offsets_mm[-1]), 1.0, f"{name} (no gate)", colour)
            )
        for index, axis in enumerate(node_axes):
            collect(axis, data["node"][:, index], name, colour)
        for index, axis in enumerate(edge_axes):
            collect(axis, data["edge"][:, index], name, colour)

    _style(prediction, "distance from peak along scan axis  [mm]", "$\\hat{T}$  [K]",
           "prediction")
    _style(gate_axis, "distance from peak along scan axis  [mm]", "$G$", "gate $G$")
    for index, axis in enumerate(node_axes):
        _style(axis, "distance  [mm]", "mean $|a_j|$", f"hidden {index + 1}: neurons")
    _style(head_axis, "distance  [mm]", "head output", "head, before the gate")
    for index, axis in enumerate(edge_axes):
        name = "head" if index == len(edge_axes) - 1 else f"hidden {index + 1}"
        _style(axis, "distance  [mm]", "mean $|w_{ji}v_i|$", f"{name}: edges")

    for axis in [prediction, gate_axis, head_axis, *node_axes, *edge_axes]:
        axis.axvline(0.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
        _place_end_labels(axis, pending.get(id(axis), []))

    stems = "   |   ".join(f"{name}: {path.stem}" for name, path in checkpoints.items())
    figure.suptitle(
        "neuron and edge activation vs distance from the peak\n" + stems, fontsize=12
    )
    figure.text(
        0.5,
        0.012,
        f"swept along the scan axis on the beam centreline at t = {time:g} s;  "
        "d = 0 is the beam centre, which is where the field peaks;  "
        "d < 0 is the wake behind the beam, d > 0 the cold metal ahead of it",
        ha="center",
        fontsize=9,
        color=SECONDARY_INK,
    )
    return figure


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cmlp", "cgmlp", "cjmlp", "cimlp"],
        help="models to draw; each needs a checkpoint under checkpoints/<model>/",
    )
    parser.add_argument(
        "--pick",
        default="snap0.1-s0",
        help="checkpoint tag: a substring of the stem (snap0.1-s0, snap0.1, "
        "ceded, ex1, ...), or `base` for the untagged 64x3-175W run. The default "
        "is the seed-0 run on the 0.1 s corpus, which every model drawn here is "
        "fitted at",
    )
    parser.add_argument(
        "--distances",
        nargs="+",
        type=float,
        default=list(DEFAULT_DISTANCES_MM),
        help="signed offsets from the peak along the scan axis, in mm, for the "
        "rows of the graph and matrix figures",
    )
    parser.add_argument(
        "--time", type=float, default=SWEEP_TIME, help="time to probe at [s]"
    )
    parser.add_argument(
        "--normalize",
        choices=("layer", "global"),
        default="layer",
        help="`layer` gives each depth its own max |w_ji v_i| (comparable across "
        "distance); `global` shares one over the network (comparable across depth)",
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=99.0,
        help="percentile of |w_ji v_i| (and of |a_j|) that saturates the colour "
        "scale; the tail above it clips. 100 uses the maximum, which these "
        "heavy-tailed distributions make close to useless",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=80,
        help="how many of the largest |w_ji v_i| per layer to repaint opaque",
    )
    parser.add_argument(
        "--span",
        type=float,
        default=PROFILE_SPAN_MM,
        help="half-width of the continuous sweep behind the profile figure [mm]",
    )
    parser.add_argument(
        "--samples", type=int, default=PROFILE_SAMPLES, help="points in the sweep"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_FIGURES_DIR / "flow",
        help="directory the figures are written to",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    offsets_mm = np.asarray(args.distances, dtype=float)
    labels = [
        f"d = {offset:+.2f} mm" + ("   (peak)" if offset == 0.0 else "")
        for offset in offsets_mm
    ]
    profile_mm = np.linspace(-args.span, args.span, args.samples)

    sweeps: dict[str, dict] = {}
    colours: dict[str, str] = {}
    checkpoints: dict[str, Path] = {}
    spare = list(FALLBACK_COLOURS)

    for name in args.models:
        checkpoint = resolve_checkpoint(name, args.pick)
        print(f"{name}: {checkpoint}")
        agent = build_agent(name, checkpoint, device=args.device)
        model = agent.model
        checkpoints[name] = checkpoint
        colours[name] = MODEL_COLOURS.get(name) or spare.pop(0)
        stamp = checkpoint_stamp(checkpoint)

        points = probe_points(model, offsets_mm * MM, args.time)
        records = [trace(model, points[i : i + 1]) for i in range(points.size(0))]
        scales, maxima = edge_scales(records, args.normalize, args.clip)
        print(
            f"  edge scale per layer (p{args.clip:g} / max): "
            + ", ".join(f"{s:.4g}/{m:.4g}" for s, m in zip(scales, maxima))
        )
        for label, record in zip(labels, records):
            gate = "-" if record["gate"] is None else f"{record['gate']:.4f}"
            print(
                f"  {label:>24}  T_hat={record['kelvin']:9.2f} K   G={gate:>8}   "
                "mean|a| per layer="
                + ", ".join(f"{np.abs(l['node']).mean():.3f}" for l in record["layers"])
            )

        graph = draw_graph(
            name,
            checkpoint,
            records,
            labels,
            scales,
            maxima,
            args.normalize,
            args.top,
            args.clip,
        )
        graph_path = out_dir / f"{name}_graph_{stamp}.png"
        graph.savefig(graph_path, dpi=args.dpi, bbox_inches="tight", facecolor=SURFACE)
        plt.close(graph)
        print(f"  wrote {graph_path}")

        matrix = draw_matrix(
            name, checkpoint, records, labels, scales, maxima, args.normalize, args.clip
        )
        matrix_path = out_dir / f"{name}_matrix_{stamp}.png"
        matrix.savefig(matrix_path, dpi=args.dpi, bbox_inches="tight", facecolor=SURFACE)
        plt.close(matrix)
        print(f"  wrote {matrix_path}")

        sweeps[name] = sweep(model, profile_mm * MM, args.time)

    profile = draw_profile(profile_mm, sweeps, colours, checkpoints, args.time)
    profile_path = out_dir / ("profile_" + "-".join(args.models) + ".png")
    profile.savefig(profile_path, dpi=args.dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(profile)
    print(f"wrote {profile_path}")


if __name__ == "__main__":
    main()
