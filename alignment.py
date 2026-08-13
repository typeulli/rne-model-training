"""Draw what ``--align-every`` recorded: how a PINN's loss terms pull on each other.

A PINN minimises a sum of residuals that were written against different physics --
labelled data, the heat equation on the interior, three boundary faces, the initial
condition -- and nothing guarantees they want the parameters moved the same way.
``utils.gradient_alignment`` measures that directly: when ``--align-every N`` fires
it differentiates each term *separately* and logs the pairwise cosines of those
gradients, their norms, and the same norms after the loss weights are applied.
This reads those scalars back out of the run's TensorBoard events and draws them.

The measurement is an observer, not a participant. ``models/cpimlp/train.py`` draws
one probe batch, once, from a generator of its own and reuses it for every
measurement, so the only thing moving in these series is the parameters -- and
turning the measurement on does not change which batches training sees.

Three panels, left to right:

**cosines** -- the headline. ``cos_a_b`` is +1 when the two terms want the same
step, 0 when they are orthogonal, -1 when one undoes the other. This is the panel
that says whether the physics and the data are cooperating.

**gradient norms** -- how big each term's gradient is, before the weights
(``gnorm_``) and after (``gnorm_weighted_``). Log scale: on this problem they span
six decades, which is the whole reason ``w_pde = w_bc = w_ic = 1e-4`` exists.

**physics against data** -- the two summaries: ``cos_data_physics``, the cosine of
the data gradient against all the physics terms summed, and
``norm_ratio_physics_data``, how large the weighted physics gradient is relative
to the weighted data one. Read together they say whether the physics is
contributing, opposing, or simply absent.

Example::

    python alignment.py --run runs/cpimlp-256x4-175W-20260812-163914
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from utils import DEFAULT_FIGURES_DIR, DEFAULT_LOG_DIR

# Categorical slots 1-5 of the reference palette, assigned in a fixed order and
# never cycled. Line style repeats the distinction so colour is never the only
# cue, and every panel carries a legend.
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#e87ba4",
                  "#008300", "#4a3aa7")
SERIES_STYLES = ("-", "--", ":", "-.", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 1)))
INK_SECONDARY = "#52514e"
GRID_COLOUR = "#9a9993"
ZERO_COLOUR = "#52514e"
FIGURE_DPI = 140


def read_scalars(run: Path, prefix: str = "align/") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{tag without prefix: (step, value)}`` for every scalar under ``prefix``.

    ``size_guidance={"scalars": 0}`` is what stops TensorBoard from subsampling
    the series to its default cap; the whole point here is to see every
    measurement, and a run with ``--align-every 250`` over 80 000 iterations has
    only 321 of them.
    """
    accumulator = EventAccumulator(str(run), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = [tag for tag in accumulator.Tags()["scalars"] if tag.startswith(prefix)]
    if not tags:
        raise SystemExit(
            f"{run} logs no {prefix!r} scalars -- the run needs --align-every N, "
            "which is 0 (off) by default"
        )
    series = {}
    for tag in sorted(tags):
        events = accumulator.Scalars(tag)
        series[tag[len(prefix):]] = (
            np.array([e.step for e in events]),
            np.array([e.value for e in events]),
        )
    return series


def _style(axis, xlabel: str = "iteration") -> None:
    axis.set_xlabel(xlabel)
    axis.grid(True, which="both", linewidth=0.4, alpha=0.22, color=GRID_COLOUR)
    axis.set_axisbelow(True)
    axis.legend(fontsize=8.5, framealpha=0.9)


def _rolling_median(value: np.ndarray, window: int = 15) -> np.ndarray:
    """Median over a centred window, edges included by shrinking the window.

    The cosines are genuinely this noisy -- each is one probe batch's worth of
    six separate backward passes -- so the raw series is drawn faintly underneath
    and this goes on top. A median rather than a mean because the spikes are the
    noise, not the signal, and a mean would chase them.
    """
    half = window // 2
    return np.array([
        np.median(value[max(0, i - half): i + half + 1]) for i in range(len(value))
    ])


def _trend(axis, step, value, colour, style, label, window: int = 15) -> None:
    """Raw at low opacity, rolling median on top. Nothing is rescaled."""
    axis.plot(step, value, "-", color=colour, linewidth=0.7, alpha=0.16)
    axis.plot(step, _rolling_median(value, window), linestyle=style, color=colour,
              linewidth=1.9, label=label)


def draw(series: dict[str, tuple[np.ndarray, np.ndarray]], run: str) -> Figure:
    """Four panels. Every series is at its logged value; only the overlay is smoothed.

    Four rather than three because the last two quantities -- a cosine and a norm
    ratio -- have different units and the ratio spans decades. Putting them on one
    frame would need a second y-axis, which invites reading a crossing that means
    nothing.
    """
    figure, axes = plt.subplots(1, 4, figsize=(21.0, 4.9), layout="constrained")
    cosines, norms, physics, ratio = axes

    # -- pairwise cosines ---------------------------------------------------
    pairs = sorted(k for k in series if k.startswith("cos_") and k != "cos_data_physics")
    for index, key in enumerate(pairs):
        step, value = series[key]
        _trend(cosines, step, value,
               SERIES_COLOURS[index % len(SERIES_COLOURS)],
               SERIES_STYLES[index % len(SERIES_STYLES)],
               key[len("cos_"):].replace("_", " vs "))
    cosines.axhline(0.0, color=ZERO_COLOUR, linewidth=1.0, alpha=0.6)
    cosines.set_ylim(-1.05, 1.05)
    cosines.set_ylabel("cosine of the two gradients")
    cosines.set_title(
        "pairwise alignment   (+1 same step, -1 opposed)", fontsize=11, color=INK_SECONDARY
    )
    _style(cosines)

    # -- gradient norms -----------------------------------------------------
    bare = sorted(k for k in series if k.startswith("gnorm_") and "weighted" not in k)
    for index, key in enumerate(bare):
        term = key[len("gnorm_"):]
        colour = SERIES_COLOURS[index % len(SERIES_COLOURS)]
        step, value = series[key]
        norms.semilogy(step, np.maximum(value, 1e-30), "-", color=colour, linewidth=1.8,
                       label=term)
        weighted = series.get(f"gnorm_weighted_{term}")
        if weighted is not None:
            norms.semilogy(weighted[0], np.maximum(weighted[1], 1e-30), ":",
                           color=colour, linewidth=1.4, label=f"{term}, weighted")
    norms.set_ylabel(r"$\|\nabla_\theta\,\mathcal{L}_{\rm term}\|$")
    norms.set_title(
        "gradient norm per term, before and after its weight", fontsize=11, color=INK_SECONDARY
    )
    _style(norms)

    # -- the data against all the physics -----------------------------------
    if "cos_data_physics" in series:
        step, value = series["cos_data_physics"]
        _trend(physics, step, value, SERIES_COLOURS[0], "-", "cos(data, all physics)")
    physics.axhline(0.0, color=ZERO_COLOUR, linewidth=1.0, alpha=0.6)
    physics.set_ylim(-1.05, 1.05)
    physics.set_ylabel("cosine")
    physics.set_title("the data against all the physics", fontsize=11, color=INK_SECONDARY)
    _style(physics)

    # -- how much weighted gradient the physics actually supplies -----------
    if "norm_ratio_physics_data" in series:
        step, value = series["norm_ratio_physics_data"]
        ratio.semilogy(step, np.maximum(value, 1e-30), "-", color=SERIES_COLOURS[1],
                       linewidth=0.7, alpha=0.25)
        ratio.semilogy(step, np.maximum(_rolling_median(value), 1e-30), "-",
                       color=SERIES_COLOURS[1], linewidth=1.9,
                       label="weighted |g| physics / data")
        ratio.axhline(1.0, color=ZERO_COLOUR, linewidth=1.0, alpha=0.6)
    ratio.set_ylabel("ratio of weighted gradient norms")
    ratio.set_title(
        "physics gradient relative to data   (1 = equal)", fontsize=11, color=INK_SECONDARY
    )
    _style(ratio)

    figure.suptitle(
        f"gradient alignment through training -- {run}"
        "\n"
        "faint line is every measurement; solid is a 15-sample rolling median",
        fontsize=12,
    )
    return figure


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="alignment.py", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run", type=Path, required=True,
        help="a run directory under runs/ holding the TensorBoard events",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="output png; defaults to figures/eval/<model>/<run>_align.png",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run = args.run if args.run.exists() else DEFAULT_LOG_DIR / args.run
    if not run.exists():
        raise SystemExit(f"no such run: {args.run}")

    series = read_scalars(run)
    steps = next(iter(series.values()))[0]
    print(f"[load] {run.name}: {len(series)} align scalars, {len(steps)} samples, "
          f"steps {steps[0]} to {steps[-1]}")

    figure = draw(series, run.name)
    out = args.out
    if out is None:
        model = run.name.split("-")[0]
        out = DEFAULT_FIGURES_DIR / "eval" / model / f"{run.name}_align.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"[save] {out}")


if __name__ == "__main__":
    main()
