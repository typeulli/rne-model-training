"""Is the quotient an easier thing to fit, and for which activation?

``cjmlp`` beats ``cgmlp`` beats ``cmlp`` on every split in ``RESULTS.md``, and
the four summary statistics in ``spectrum.py`` say it should be the other way
round. This script tests the explanation the ranking suggests instead: that the
moving-source quotient is simply an *easier regression target* for the activation
the stack is built from, and that "easier" is a property of the pair (target,
activation) rather than of the target alone.

The three models differ only in what their dense stack is asked to output::

    T_hat = T_amb + dT * (net * G + b),   G = F + p

so, rearranged, the network's own target is the quotient

    ``M = ((T - T_amb) / dT - b) / (F + p)``

with ``F = 1`` for ``cmlp`` (no gate), the unit-peak Gaussian on the beam for
``cgmlp``, and Rosenthal's travelling-source field for ``cjmlp``. Six probes are
fitted here -- those three targets crossed with ``SiLU`` and ``ReLU`` -- from
bit-identical initial weights, on identical batches, with the gate held **fixed**
rather than learned. The gate is in the target and nowhere else, so what the
table below separates is the difficulty of the function from the benefit of
multiplying a network's output by an envelope.

**The gates are the trained ones, not the defaults.** ``F`` and ``p`` are read
out of each model's own checkpoint -- ``p`` as it ended training, and with it the
Gaussian's exponent scale, the source's diffusivity, soft core, thickness and
image count. A quotient taken at a floor no run ever used is a quotient no run
ever had to fit. ``b`` is subtracted for the same reason: it is the offset that
model's network did not have to produce. ``--no-bias`` drops it, and
``--floor`` overrides ``p`` when the question is what a different floor would do.

**Two scores, because they answer different questions.**

``rel``, on the network's own target
    ``RMSE(M_hat - M) / std(M)``, and the ``R^2`` beside it. The three targets
    have wildly different scales -- dividing by a gate that runs to 0.68 inflates
    the wake by half again -- so an absolute MSE cannot be compared across rows,
    and this normalisation is what makes "fits better" mean the same thing in
    every row. **This is the number the hypothesis is about**: it says whether
    the quotient is an easier shape for this activation to reach.
``rmse [K]``, after mapping back
    ``T_amb + dT * (M_hat * (F + p) + b)`` against the simulation, in Kelvin.
    An easier target is not automatically a better model: the same relative error
    buys less where the divisor is large. This is the number ``RESULTS.md``
    ranks, and the one to read if the two disagree.

Both are reported on the training and the validation half of the seed-42 split,
so a target that is easier only because it is easier to *memorise* shows up as a
gap between them.

The stack is ``cmlp``'s at ``--hidden 64 64 64``, ungated, and the recipe is the
R02 one every supervised MLP in ``HYPERPARAMS.md`` was trained with: Adam at
1e-3, cosine annealing over the run, gradients clipped at 1.0, batches of 8192
drawn with replacement. Every probe re-seeds immediately before its weights are
built, so the six differ by their target and their activation and by nothing
else.

Writes a table to stdout, one PNG of the convergence curves into
``figures/analysis/``, and the whole thing to ``--json`` if asked.

Examples::

    python scripts/quotient_fit.py
    python scripts/quotient_fit.py --pick base --epochs 10
    python scripts/quotient_fit.py --pick snap0.1-s1
    python scripts/quotient_fit.py --floor 0.1 --tag p0.1
    python scripts/quotient_fit.py --activations silu relu tanh
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

# `scripts/` is not a package, so the project root goes on the path the way
# `show_controls.py` and `control_losses.py` put it there. `control_losses` then
# imports from beside this file, which works because the interpreter puts this
# directory on the path when it runs the script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn

from dataset import SimulationDataset
from models.cgmlp.laser import beam_gaussian
from models.cimlp.laser import radial_gate
from models.cjmlp.laser import moving_source
from utils import load_checkpoint, resolve_device

# The palette, the line styles and the symbols the rest of the analysis figures
# already use for these three, so a curve here is the same colour as the same
# quantity in `spectrum.py`.
from spectrum import (
    AMBIENT_TEMPERATURE,
    ANALYTIC_COLOUR,
    ANALYTIC_STYLE,
    ANALYTIC_SYMBOL,
    FIGURE_DPI,
    GRID_COLOUR,
    INK_SECONDARY,
)
from flowview import AXIS, INK, MUTED, SURFACE

from control_losses import corpus_dir_of, pick_checkpoint

# The four targets, in the order the ablation reads: no prior, a Gaussian on the
# beam, the field that beam actually makes, and a soft-cored 1/r on the beam.
# `model` is the checkpoint the gate and its floor are read from; `cmlp` has no
# gate to read.
TARGETS = ("cmlp", "cgmlp", "cjmlp", "cimlp")

ENVELOPE: dict[str, Callable[..., Tensor] | None] = {
    "cmlp": None,
    "cgmlp": beam_gaussian,
    "cjmlp": moving_source,
    "cimlp": radial_gate,
}

# Keyword arguments each envelope takes beyond `coords`, and the buffer of the
# trained model each one is read from. The envelope a checkpoint was fitted
# under is the checkpoint's, not this module's -- `models/cjmlp/laser.py` carries
# defaults, and a run trained before they were last touched would be scored
# against a shape it never saw.
ENVELOPE_BUFFERS: dict[str, dict[str, str]] = {
    "cgmlp": {"exponent_scale": "gaussian_exponent_scale"},
    "cjmlp": {
        "diffusivity": "diffusivity",
        "soft_core": "soft_core",
        "thickness": "thickness",
    },
    "cimlp": {"soft_core": "soft_core"},
}

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}

# Line style per activation. Colour already carries the target, so the second
# encoding has to be the second variable -- six curves on two axes otherwise
# come down to telling two shades of one hue apart.
ACTIVATION_STYLE = {"silu": "-", "relu": "--", "tanh": ":", "sigmoid": "-."}

# The loss the probe descends. See `train_probe` for what separates them; the
# order is the ladder, from the question this script started as to the training
# `train.py` actually runs.
MODES = ("quotient", "weighted", "joint")

# Colour is the target and line style is the activation, both taken; the third
# variable gets the only channel left. Kept well apart so the ladder is legible.
MODE_ALPHA = {"quotient": 1.0, "weighted": 0.62, "joint": 0.32}


# ---------------------------------------------------------------------------
# The gate each target divides by
# ---------------------------------------------------------------------------


class Gate:
    """One target's divisor ``G = F + p`` and the offset ``b`` that rides with it.

    Built from a trained checkpoint so that every constant in it -- the floor,
    the exponent scale, the diffusivity, the soft core -- is the one that run
    fitted under. ``cmlp`` has no envelope and no offset, so its ``G`` is 1 and
    its quotient is the raw normalised rise; it is the control the other two are
    read against.
    """

    # Where `models/*/model.py` starts `p` and `b` before training moves them.
    # `--mode joint` begins there, so that it runs the search `train.py` ran
    # rather than resuming from its answer.
    joint_init = (0.5, 0.0)

    def __init__(
        self,
        name: str,
        checkpoint: Path | None,
        floor: float | None,
        use_bias: bool,
    ) -> None:
        self.name = name
        self.checkpoint = checkpoint
        self.envelope = ENVELOPE[name]
        # `F = 0` for the control, so its divisor is this floor and nothing else.
        self.floor = 1.0 if ENVELOPE[name] is None else 0.0
        self.bias = 0.0
        self.parameters: dict[str, float] = {}

        if self.envelope is None or checkpoint is None:
            return

        payload = load_checkpoint(checkpoint, map_location="cpu")
        state = payload["model"]
        self.floor = float(state["gate_offset"]) if floor is None else float(floor)
        if floor is not None:
            self.joint_init = (float(floor), 0.0)
        if use_bias and "bias" in state:
            self.bias = float(state["bias"])
        self.parameters = {
            argument: float(state[buffer])
            for argument, buffer in ENVELOPE_BUFFERS[name].items()
        }
        # Not a length but a term count, and it lives in the architecture rather
        # than in the state dict.
        if name == "cjmlp":
            self.parameters["images"] = int(payload["architecture"].get("images", 3))

    def field(self, coords: Tensor, chunk: int = 262144) -> Tensor:
        """``[N, 1]`` of the bare envelope ``F(x, y, z, t)``, without the floor.

        The floor is kept out of it so that ``p`` can be a parameter rather than
        a constant in ``--mode joint``; every other mode just adds it back.

        The laser modules are written against ``[batch, 4]`` of ``(x, y, z, t)``,
        which is exactly the corpus's column order, so the rows go in as they lie.
        """
        if self.envelope is None:
            # `F = 0` with a floor of 1: the control's divisor is the constant 1,
            # and it has no envelope for `--mode joint` to learn a floor under.
            return torch.zeros(
                (coords.size(0), 1), dtype=coords.dtype, device=coords.device
            )
        pieces = [
            self.envelope(coords[start : start + chunk], **self.parameters)
            for start in range(0, coords.size(0), chunk)
        ]
        return torch.cat(pieces, dim=0)

    @property
    def label(self) -> str:
        if self.envelope is None:
            return "dT"
        return f"dT / ({ANALYTIC_SYMBOL[self.name]} + {self.floor:.3f})"


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def build_stack(
    hidden: Sequence[int], activation: type[nn.Module], head_bias: bool
) -> nn.Sequential:
    """The plain ``(t, z, y, x) -> 1`` stack, ungated.

    Deliberately ``cmlp``'s network at ``--hidden 64 64 64`` and deliberately
    without a gate of its own: the gate is what the target already carries, and
    putting one here too would measure the two at once.

    ``head_bias`` follows the model the target belongs to, and it is not a
    detail. ``ControlMLP``'s head carries one; ``ControlGatedMLP``'s and
    ``ControlSourceMLP``'s do not, because whatever the head emits is multiplied
    by the gate and a *gated constant* is not what an offset is for -- theirs is
    the separate, ungated ``b``. Leaving a head bias on a gated target hands the
    fit a constant it can trade against ``p``, which is harmless while ``p`` is
    frozen and is a degenerate direction the moment ``--mode joint`` starts
    learning it.
    """
    layers: list[nn.Module] = []
    current = 4
    for width in hidden:
        layers.append(nn.Linear(current, width))
        layers.append(activation())
        current = width
    layers.append(nn.Linear(current, 1, bias=head_bias))
    return nn.Sequential(*layers)


@torch.no_grad()
def score(
    network: nn.Module,
    inputs: Tensor,
    field: Tensor,
    rise: Tensor,
    floor: float,
    bias: float,
    temperature_rise: float,
    spread: float,
    chunk: int,
) -> dict[str, float]:
    """Both scores over every row given.

    ``rel`` and ``r2`` are on the network's own target ``M = (rise - b)/(F + p)``,
    normalised by that target's own standard deviation so the three targets can
    be compared. ``rmse`` and ``max`` are in Kelvin after the quotient is
    multiplied back, which is the same arithmetic the trained model's forward
    pass does. ``floor`` and ``bias`` are read at the value they have *now*, so
    a mode that learns them is scored against the target it ended up with.
    """
    own_squared = 0.0
    kelvin_squared = 0.0
    worst = 0.0
    for start in range(0, inputs.size(0), chunk):
        stop = start + chunk
        prediction = network(inputs[start:stop])
        divisor = field[start:stop] + floor
        target = (rise[start:stop] - bias) / divisor
        own_squared += float((prediction - target).pow(2).sum())

        kelvin_error = temperature_rise * (
            (prediction * divisor + bias) - rise[start:stop]
        )
        kelvin_squared += float(kelvin_error.pow(2).sum())
        worst = max(worst, float(kelvin_error.abs().max()))

    count = inputs.size(0)
    own_mse = own_squared / count
    return {
        "rel": math.sqrt(own_mse) / spread,
        "r2": 1.0 - own_mse / spread**2,
        "rmse": math.sqrt(kelvin_squared / count),
        "max": worst,
    }


@torch.no_grad()
def target_spread(
    field: Tensor, rise: Tensor, index: Tensor, floor: float, bias: float
) -> float:
    """``std(M)`` over the rows given, at the floor and offset currently in force."""
    return float(((rise[index] - bias) / (field[index] + floor)).std())


def train_probe(
    label: str,
    inputs: Tensor,
    field: Tensor,
    rise: Tensor,
    train_index: Tensor,
    val_index: Tensor,
    gate: Gate,
    mode: str,
    temperature_rise: float,
    activation: type[nn.Module],
    hidden: Sequence[int],
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    chunk: int,
    device: torch.device,
) -> dict:
    """Fit one probe and score it after every epoch.

    ``seed`` is re-applied here rather than once at the top of the run, so every
    probe starts from bit-identical weights and draws the same batch indices.
    The target, the activation and the mode are the only things that differ,
    which is the whole point.

    The three modes are a ladder from the question to the experiment::

        quotient  mean((net - M)^2)                  unweighted, p and b frozen
        weighted  mean((net*(F + p) + b - rise)^2)   p and b still frozen
        joint     the same, with p and b learned     = what train.py does

    ``weighted`` is not a reweighting of ``quotient`` for convenience; it *is*
    the trained model's own loss, since ``net*G + b - rise = G*(net - M)``. So
    the step from the first row to the second is the ``G^2`` factor -- errors
    near the beam, where the gate is large, counting for up to six times more --
    and the step from the second to the third is the two scalars. Reading the
    three rows against each other is what says which of the two the gate's
    advantage is actually made of.
    """
    torch.manual_seed(seed)
    network = build_stack(hidden, activation, head_bias=gate.envelope is None).to(device)

    start_floor, start_bias = gate.floor, gate.bias
    parameters = list(network.parameters())
    # Nothing to learn on the control: it has no envelope, so its `p` is only an
    # output scale the head can already produce and its `b` is the head's bias.
    learning_gate = mode == "joint" and gate.envelope is not None
    if learning_gate:
        # From where `train.py` starts them, not from where the finished run left
        # them: `joint` is meant to *be* that run, and handing it the answer it is
        # supposed to find would make it a different experiment.
        start_floor, start_bias = gate.joint_init
    floor = torch.tensor(float(start_floor), device=device)
    bias = torch.tensor(float(start_bias), device=device)
    if learning_gate:
        floor = nn.Parameter(floor)
        bias = nn.Parameter(bias)
        parameters += [floor, bias]

    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * steps_per_epoch
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        network.train()
        for _ in range(steps_per_epoch):
            draw = torch.randint(
                0,
                train_index.numel(),
                (batch_size,),
                generator=generator,
                device=device,
            )
            index = train_index[draw]
            divisor = field[index] + floor
            prediction = network(inputs[index])
            if mode == "quotient":
                loss = (prediction - (rise[index] - bias) / divisor).pow(2).mean()
            else:
                loss = (prediction * divisor + bias - rise[index]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # `train.py` clips `model.parameters()`, which for a gated model
            # includes its two scalars, so the clip covers them here too.
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            optimizer.step()
            scheduler.step()

        network.eval()
        # Read at the value they hold now, which only `joint` moves.
        current_floor, current_bias = float(floor), float(bias)
        spread = target_spread(field, rise, train_index, current_floor, current_bias)
        measured = score(
            network,
            inputs[val_index],
            field[val_index],
            rise[val_index],
            current_floor,
            current_bias,
            temperature_rise,
            spread,
            chunk,
        )
        history.append(measured)
        print(
            f"[{label:>26s}] epoch {epoch:3d}/{epochs}  train={loss.item():.4e}  "
            f"val rel={measured['rel']:.4f}  val rmse={measured['rmse']:8.3f} K"
            + (f"  p={current_floor:.4f} b={current_bias:+.4f}" if mode == "joint" else "")
        )

    network.eval()
    current_floor, current_bias = float(floor), float(bias)
    spread = target_spread(field, rise, train_index, current_floor, current_bias)
    return {
        "label": label,
        "mode": mode,
        "spread": spread,
        "floor": current_floor,
        "bias": current_bias,
        "train": score(
            network,
            inputs[train_index],
            field[train_index],
            rise[train_index],
            current_floor,
            current_bias,
            temperature_rise,
            spread,
            chunk,
        ),
        "validation": history[-1],
        "history": history,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def report(results: dict[tuple[str, str, str], dict], modes: Sequence[str]) -> None:
    """The table the experiment exists to produce, plus the ladder read across it."""
    print()
    print(f"{'':<9}{'':<7}{'':<10}{'':>10}{'train':^20}  {'validation':^33}")
    print(
        f"{'target':<9}{'act':<7}{'mode':<10}{'p':>10}"
        f"{'rel':>9}{'rmse [K]':>10}  "
        f"{'rel':>9}{'R^2':>10}{'rmse [K]':>11}{'max [K]':>10}"
    )
    print("-" * 98)
    for name in TARGETS:
        for key, record in results.items():
            if key[0] != name:
                continue
            train, validation = record["train"], record["validation"]
            print(
                f"{name:<9}{key[1]:<7}{key[2]:<10}{record['floor']:>10.4f}"
                f"{train['rel']:>9.4f}{train['rmse']:>10.3f}  "
                f"{validation['rel']:>9.4f}{validation['r2']:>10.5f}"
                f"{validation['rmse']:>11.3f}{validation['max']:>10.2f}"
            )
    print(
        "\nrel = RMSE on the network's own target over that target's std -- how hard "
        "the shape is\n      to fit. rmse [K] = the same fit mapped back through its "
        "divisor, which is what the\n      trained model scores. p = the floor the "
        "mode ended with; only `joint` moves it."
    )

    # The ladder, which is the point: what each ingredient is worth, per target.
    if len(modes) > 1:
        print("\nwhat each ingredient buys, in val RMSE [K]:\n")
        activations = sorted({key[1] for key in results})
        print(f"{'target':<9}{'act':<7}" + "".join(f"{mode:>12}" for mode in modes)
              + f"{'joint/quot':>12}")
        print("-" * (16 + 12 * len(modes) + 12))
        for name in TARGETS:
            for activation in activations:
                cells = []
                for mode in modes:
                    record = results.get((name, activation, mode))
                    cells.append(None if record is None else record["validation"]["rmse"])
                ratio = (
                    cells[-1] / cells[0]
                    if cells[0] and cells[-1]
                    else None
                )
                print(
                    f"{name:<9}{activation:<7}"
                    + "".join("        --  " if value is None else f"{value:>12.3f}"
                             for value in cells)
                    + ("          --" if ratio is None else f"{ratio:>12.3f}")
                )

    for mode in modes:
        subset = {key: value for key, value in results.items() if key[2] == mode}
        order = sorted(subset.items(), key=lambda item: item[1]["validation"]["rmse"])
        print(f"\nranking under `{mode}` (val RMSE in K, ascending):")
        for rank, ((name, activation, _), record) in enumerate(order, start=1):
            print(
                f"  {rank}. {name:<8} {activation:<6} "
                f"rmse={record['validation']['rmse']:8.3f} K   "
                f"rel={record['validation']['rel']:.4f}"
            )


def draw(results: dict[tuple[str, str], dict], subtitle: str) -> Figure:
    """Both scores against epoch, six curves each.

    Colour is the target and line style is the activation, which is the only
    assignment that lets the two questions be read off one plate: whether the
    quotient is easier at all (do the colours separate?) and whether that depends
    on the activation (do the styles separate within a colour?).

    Both axes are logarithmic. The whole claim is about how fast the error comes
    down, and on a linear axis a curve that has reached 0.02 and one that has
    reached 0.002 are the same flat line along the bottom.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), facecolor=SURFACE)
    titles = (
        "on the network's own target\n"
        r"RMSE$(\hat{M} - M)\ /\ \mathrm{std}(M)$",
        "mapped back to the plate\nRMSE [K]",
    )
    keys = ("rel", "rmse")

    for axis, title, key in zip(axes, titles, keys):
        axis.set_facecolor(SURFACE)
        for (name, activation, mode), record in results.items():
            values = [epoch[key] for epoch in record["history"]]
            axis.plot(
                range(1, len(values) + 1),
                values,
                color=ANALYTIC_COLOUR[name],
                linestyle=ACTIVATION_STYLE[activation],
                linewidth=1.9,
                alpha=MODE_ALPHA.get(mode, 1.0),
                label=f"{name} · {activation} · {mode}",
            )
        axis.set_yscale("log")
        axis.set_xlabel("epoch", color=INK_SECONDARY, fontsize=9)
        axis.set_title(title, color=INK, fontsize=10, pad=8)
        axis.grid(True, which="both", color=GRID_COLOUR, alpha=0.25, linewidth=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            axis.spines[side].set_color(AXIS)
        axis.tick_params(colors=MUTED, labelsize=8)

    # Below the axes rather than inside them: at three modes the legend is
    # eighteen entries, and there is no corner of a converging log plot that
    # holds eighteen lines without covering the curves they name.
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        frameon=False,
        fontsize=8,
        labelcolor=INK_SECONDARY,
        ncol=min(len(labels), 6),
        bbox_to_anchor=(0.5, -0.01),
    )
    figure.suptitle(
        "Which target is easier to fit, and for which activation",
        color=INK,
        fontsize=12,
    )
    figure.text(0.5, 0.90, subtitle, ha="center", color=MUTED, fontsize=8.5)
    rows = math.ceil(len(labels) / min(len(labels), 6))
    figure.tight_layout(rect=(0.0, 0.045 + 0.03 * rows, 1.0, 0.90))
    return figure


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pick",
        default="snap0.1-s0",
        help="which checkpoints the gates and their floors are read from; the same "
        "tag `control_losses.py` takes. The default is the seed-0 run on the 0.1 s "
        "corpus, so every target is read from a run fitted the same way",
    )
    parser.add_argument(
        "--width",
        default="64x3",
        help="hidden-layer width tag the pick is narrowed to",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="the corpus to fit; by default the one the picked checkpoints' names "
        "say they were fitted to",
    )
    parser.add_argument(
        "--activations",
        nargs="+",
        choices=tuple(ACTIVATIONS),
        default=["silu", "relu"],
        help="crossed with every target",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="which loss each target is fitted under: `quotient` the unweighted "
        "quotient MSE, `weighted` the trained model's own G^2-weighted loss with "
        "p and b frozen, `joint` the same with p and b learned -- which is what "
        "train.py runs. Reading the three against each other is what says whether "
        "the gate's advantage is the shape of its target or the way it weights "
        "the loss",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=None,
        help="override p for every gate; by default each model's own trained value. "
        "In `joint` it is only where p starts -- pass 0.5 for the value train.py "
        "initialises from",
    )
    parser.add_argument(
        "--no-bias",
        action="store_true",
        help="do not subtract each model's learned b from its target",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--chunk", type=int, default=262144)
    parser.add_argument("--tag", default=None, help="folded into the output filename")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "figures" / "analysis",
        help="directory the figure is written to",
    )
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    torch.set_default_dtype(torch.float32)
    print(f"[setup] device={device}")

    # The gates come from the trained models, so the checkpoints are resolved
    # first and the corpus follows from what their names say they were fitted to.
    checkpoints = {
        name: (None if ENVELOPE[name] is None else pick_checkpoint(name, args.pick, args.width))
        for name in TARGETS
    }
    gates = {
        name: Gate(name, checkpoints[name], args.floor, not args.no_bias)
        for name in TARGETS
    }
    reference = next(path for path in checkpoints.values() if path is not None)
    data_dir = corpus_dir_of(reference, args.data_dir)
    for name in TARGETS:
        path = checkpoints[name]
        detail = ", ".join(f"{key}={value:g}" for key, value in gates[name].parameters.items())
        print(
            f"[gate] {name:<7} {'--' if path is None else path.name}"
            + ("" if path is None else f"  p={gates[name].floor:.6f} b={gates[name].bias:+.6f}")
            + (f"  {detail}" if detail else "")
        )

    corpus = SimulationDataset.from_dir(data_dir, dtype=torch.float32, device=device)
    temperature_rise = corpus.temperature_rise(AMBIENT_TEMPERATURE)
    # The same normalisation `models/cmlp/dataset.py` derives: the box centre and
    # half-width per column of (t, z, y, x), not the sample mean and deviation.
    domain = corpus.domain
    centre, half_width = domain.center.tolist(), domain.half_width.tolist()
    mean = torch.tensor([[centre[3], centre[2], centre[1], centre[0]]], device=device)
    scale = torch.tensor(
        [[value if value > 0.0 else 1.0 for value in
          (half_width[3], half_width[2], half_width[1], half_width[0])]],
        device=device,
    )
    inputs = (corpus.coords[:, (3, 2, 1, 0)] - mean) / scale
    rise = (corpus.temperature - AMBIENT_TEMPERATURE) / temperature_rise

    generator = torch.Generator(device=device).manual_seed(args.seed)
    permutation = torch.randperm(len(corpus), generator=generator, device=device)
    cut = int(args.val_fraction * len(corpus))
    val_index, train_index = permutation[:cut], permutation[cut:]
    print(
        f"[data] {data_dir.name}: {len(corpus)} rows  dT={temperature_rise:.1f} K  "
        f"train={train_index.numel()} val={val_index.numel()}"
    )
    print(
        f"[probe] hidden={tuple(args.hidden)} {args.epochs} epochs x "
        f"{args.steps_per_epoch} steps x {args.batch_size} rows, seed {args.seed}\n"
    )

    results: dict[tuple[str, str, str], dict] = {}
    for name in TARGETS:
        gate = gates[name]
        field = gate.field(corpus.coords, chunk=args.chunk)
        divisor = field + gate.floor
        target = (rise - gate.bias) / divisor
        print(
            f"[target] {name:<7} {gate.label:<22} "
            f"divisor {float(divisor.min()):.4f}..{float(divisor.max()):.4f}   "
            f"target std {float(target[train_index].std()):.5f} "
            f"peak {float(target.abs().max()):.4f}"
        )
        del divisor, target
        for activation in args.activations:
            for mode in args.modes:
                results[(name, activation, mode)] = train_probe(
                    f"{name}/{activation}/{mode}",
                    inputs,
                    field,
                    rise,
                    train_index,
                    val_index,
                    gate,
                    mode,
                    temperature_rise,
                    ACTIVATIONS[activation],
                    args.hidden,
                    args.epochs,
                    args.steps_per_epoch,
                    args.batch_size,
                    args.lr,
                    args.seed,
                    args.chunk,
                    device,
                )
        del field

    report(results, args.modes)

    subtitle = (
        f"{data_dir.name} · {len(corpus)} rows · {tuple(args.hidden)} stack · "
        f"{args.epochs}x{args.steps_per_epoch} steps · modes: {', '.join(args.modes)}"
    )
    figure = draw(results, subtitle)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"-{args.tag}" if args.tag else ""
    path = args.out / (
        f"quotient-fit-{data_dir.name}{tag}-{time.strftime('%Y%m%d-%H%M%S')}.png"
    )
    figure.savefig(path, dpi=FIGURE_DPI, facecolor=SURFACE)
    plt.close(figure)
    print(f"\n[save] {path}")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data_dir": str(data_dir),
            "temperature_rise": temperature_rise,
            "gates": {
                name: {
                    "checkpoint": None if checkpoints[name] is None else str(checkpoints[name]),
                    "floor": gates[name].floor,
                    "bias": gates[name].bias,
                    "parameters": gates[name].parameters,
                }
                for name in TARGETS
            },
            "probes": {
                f"{name}/{activation}/{mode}": record
                for (name, activation, mode), record in results.items()
            },
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[save] {args.json}")


if __name__ == "__main__":
    main()
