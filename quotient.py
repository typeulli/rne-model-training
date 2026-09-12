"""Look at the field the gate actually leaves for the network to produce.

``cgmlp``, ``cjmlp`` and ``cjjmlp`` all fit ``F * M ~ T``, so what the dense
stack is asked to output is not the temperature but the quotient

    ``M = (T - T_amb) / (F + p)``

and every argument in this repository about whether a gate is worth having is an
argument about the shape of that quotient. ``spectrum.py`` scores it four
different ways -- radial power spectrum, band-limited reconstruction weighted and
unweighted, and the stack's own NTK -- and all four rank the Gaussian above the
moving-source field, while the trained checkpoints rank them the other way round
(``cjmlp`` 1.181 K against ``cgmlp`` 1.526 K on the same 175 W split).

When four summary statistics agree with each other and disagree with the
experiment, the thing to do is stop summarising and look. This draws the quotient
itself.

Four columns, one per gate, each read top to bottom:

``F + p``
    the divisor, on the heated surface. ``p`` defaults to the value each model
    actually learned on the seed-0 0.1 s run -- 1.126 for ``cgmlp``, 0.0004 for
    ``cimlp`` -- not the 0.5 they start from, because the gate a trained model
    divides by is the trained one. ``cjmlp``, ``cjjmlp`` and ``csmlp`` are pinned
    at 0.1 instead; the table below says why.
quotient, top surface
    ``(T - T_amb) / (F + p)`` on ``z = z_max``, the face the beam scans.
quotient, track plane
    the same on ``y = y_c``, the vertical cut down the scan line, which is where
    the melt pool's depth lives.
scan line, in Kelvin
    a single row of that surface through the beam centre: the raw field and the
    quotient, both in Kelvin, on one scale shared by every column. Nothing is
    normalised -- scaling each curve to its own peak makes four very differently
    sized targets draw on top of each other.
scan line, the divisor
    the divisor on its own row, because it is dimensionless and the two above are
    in Kelvin. It is here because it is the answer to the obvious
    objection. Dividing a field by something that resembles it ought to leave
    something flat, and it does not: with ``p`` at the value ``cgmlp`` learns,
    ``F + p`` runs only from 0.79 to 1.79 across the whole plate while the field
    varies twentyfold over the region that is hot at all. A divisor that spans
    2.3x cannot flatten a numerator that spans 20x, so most of the field's shape
    survives into the quotient by arithmetic. Its legend entry gives the range it
    really spans.

    Lowering ``p`` does not fix this -- it makes the quotient far worse, because
    both envelopes die faster in the wake than the field does and ``1/F`` then
    blows up there. That is what ``p`` is for.

The ``cmlp`` column is the control: ``F = p`` is constant, so its quotient is
the raw field rescaled, which is exactly what ``cmlp`` sees.

The ``cjjmlp`` column is :mod:`models.cjjmlp`, which is ``cjmlp`` with the soft
core confined to the ``1/r`` divisor so that the envelope peaks on the beam
instead of 3.20 mm behind it. Its divisor row is the one to read: removing the
soft core from the exponent leaves the leading edge decaying over the bare
diffusion length ``alpha/v`` = 0.239 mm, which is one grid cell, so the gate falls
from 1.00 to 0.35 across a single cell ahead of the beam where ``cjmlp``'s
envelope is broad and slowly varying. Trained at 64x3 on the 175 W split it
scores 1.734 K against ``cjmlp``'s 1.046 K, and its worst error is 303 K against
30 K -- a one-cell spike sitting on top of an otherwise excellent fit. See
``figures/eval/cjjmlp/``.

Examples::

    python quotient.py                          # t = 1.6 s, the learned p
    python quotient.py --time 2.8 --tag late
    python quotient.py --gate-offset 0.2        # the floor the frozen-p sweep prefers
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from dataset import MM, DATA_ROOT, Grid, find_grid
from models.cgmlp.laser import LASER_Y, beam_centre_x, beam_gaussian
from models.cemlp.laser import exponential_gate
from models.cimlp.laser import radial_gate
from models.cjmlp.laser import moving_source
from models.cjjmlp.laser import moving_source as point_source
from models.csmlp.laser import moving_source as spread_source
from utils import DEFAULT_FIGURES_DIR

AMBIENT_TEMPERATURE = 298.0

# The floor each column's divisor is built with.
#
# `cmlp`, `cgmlp` and `cimlp` use what their seed-0 0.1 s checkpoints learned, so
# the gate a trained model divides by is the one drawn. `cmlp` has no envelope, so
# its floor is only an output scale -- the quotient is dT/p whatever it is -- and
# any positive value draws the same shape.
#
# `cimlp`'s learned floor is 4e-4, near enough to zero to look alarming, and it is
# safe only because its envelope never gets near it: `sigma / r` bottoms out at
# 0.042 in the far corner of a 40 mm plate, so `F + p` stays above 0.042 everywhere
# and the quotient has no pole. A Gaussian at the same floor would divide by zero
# in the wake, which is why `cgmlp` learns 1.13 instead.
#
# `cjmlp` is pinned at 0.1 rather than its learned 0.681, so that it sits on the
# same floor as the two below it. That makes three of the five columns comparable
# at one floor and two not; the panel titles carry each column's number.
#
# `cemlp`'s envelope underflows to exactly zero ahead of the beam, the way
# `cjjmlp`'s and `csmlp`'s do -- but unlike those two it has a checkpoint, and the
# floor it learned is 1.231, the largest of the five. That is the same answer
# `cgmlp` gives for the same reason: an envelope with nothing under it away from
# the beam has to be lifted before the quotient is finite there, and the fit
# lifts it. Read its divisor row against `cimlp`'s, whose gate is this one
# without the exponential and whose floor came out at 4e-4.
#
# `cjjmlp` and `csmlp` are pinned at 0.1 instead: their checkpoints have been
# removed pending a retrain at that floor, so there is no learned value to read.
# The floor has to do real work for these two, because both envelopes underflow to
# exactly zero away from the beam and there is nothing else to divide by there.
# Sweeping it: cjjmlp's quotient peaks at 217 000 K at 1e-4, 24 700 K at 1e-2 and
# 2 640 K at 0.1; csmlp's at 4 331, 1 710 and 1 174. The printed peaks say where
# any given choice lands.
LEARNED_OFFSET = {
    "cmlp": 1.0,          # arbitrary, see above
    "cgmlp": 1.125951,    # cgmlp-64x3-175W-snap0.1-s0-20260814-111112.pt
    "cimlp": 0.000441,    # cimlp-64x3-175W-snap0.1-s0-20260814-111509.pt
    "cemlp": 1.231414,    # cemlp-64x3-175W-snap0.1-s0-20260814-145124.pt
    "cjmlp": 0.1,         # pinned, to match the p0.1 runs
    "cjjmlp": 0.1,        # pinned, awaiting a retrain at this floor
    "csmlp": 0.1,         # pinned, awaiting a retrain at this floor
}

# Kept as a hook for a floor the figure has to substitute for one a model cannot
# be drawn at. Empty now that cjjmlp and csmlp are pinned rather than read.
PLOT_OFFSET: dict[str, float] = {}

ENVELOPE = {
    "cmlp": None,
    "cgmlp": beam_gaussian,
    "cimlp": radial_gate,
    "cemlp": exponential_gate,
    "cjmlp": moving_source,
    "cjjmlp": point_source,
    "csmlp": spread_source,
}

COLUMN_TITLE = {
    "cmlp": r"cmlp   no gate,  $F = p$",
    "cgmlp": r"cgmlp    $F = g + p$",
    "cimlp": r"cimlp    $F = i + p$",
    "cemlp": r"cemlp    $F = e + p$",
    "cjmlp": r"cjmlp    $F = j + p$",
    "cjjmlp": r"cjjmlp    $F = j' + p$",
    "csmlp": r"csmlp    $F = j_s + p$",
}

RAW_COLOUR = "#2a78d6"
QUOTIENT_COLOUR = {
    "cmlp": "#2a78d6",
    "cgmlp": "#eb6834",
    "cimlp": "#c0398a",
    "cemlp": "#e87ba4",
    "cjmlp": "#1baf7a",
    "cjjmlp": "#4a3aa7",
    "csmlp": "#c98500",
}
# The divisor is a reference line, not a series, so it wears an ink rather than a
# categorical slot -- and the slot it used to hold now belongs to the fourth gate.
# Line style and weight, not colour, are what separate it from the raw curve.
DIVISOR_COLOUR = "#52514e"
INK_SECONDARY = "#52514e"
GRID_COLOUR = "#9a9993"
FIGURE_DPI = 140


def envelope_on(name: str, grid: Grid, time_index: int, offset: float) -> np.ndarray:
    """``[nz, ny, nx]`` of ``F + p`` over the whole grid at one time step.

    ``cmlp`` returns the constant ``p``: not a special case in the mathematics,
    just an envelope that is flat, which is what makes it the control.
    """
    if ENVELOPE[name] is None:
        return np.full(grid.field_shape, offset)
    z, y, x = np.meshgrid(grid.z, grid.y, grid.x, indexing="ij")
    coords = np.stack(
        [x.ravel(), y.ravel(), z.ravel(), np.full(x.size, float(grid.t[time_index]))],
        axis=1,
    )
    # Chunked: csmlp's gate carries 625 sources x 7 images per point, and the
    # whole grid at once would ask for tens of gigabytes of intermediate.
    tensor = torch.as_tensor(coords, dtype=torch.float64)
    pieces = [ENVELOPE[name](tensor[s : s + 16384]) for s in range(0, tensor.size(0), 16384)]
    return torch.cat(pieces).reshape(x.shape).numpy() + offset


def _image(axis, values: np.ndarray, extent, title: str, vmax: float, cmap: str = "inferno"):
    """One panel on a scale supplied by the caller, never by the panel's own data.

    ``vmax`` is shared across every panel showing the same quantity, so a colour
    means one number wherever it appears and the columns can be read against each
    other. Autoscaling each panel to its own maximum would make the four gates
    look alike no matter how far apart their values were.
    """
    return axis.imshow(
        values, origin="lower", extent=extent, aspect="auto", cmap=cmap,
        vmin=0.0, vmax=vmax,
    )


def draw(
    grid: Grid,
    time_index: int,
    names: list[str],
    offsets: dict[str, float],
) -> tuple[Figure, dict[str, dict[str, float]]]:
    """The five-row figure, and the numbers worth printing beside it.

    Nothing here is normalised. Every panel of a given quantity shares one scale,
    fixed by the largest value any column reaches, and the line rows are in the
    quantity's own units -- Kelvin for the field and the quotient, dimensionless
    for the divisor. Scaling each curve to its own peak, which an earlier version
    did, makes four very differently sized targets draw on top of each other and
    hides the one thing the reader came for.

    That is also why the divisor gets a row of its own rather than sharing the
    line panel: it is dimensionless and the other two are in Kelvin, and a second
    y-axis to hold them together would invite reading a crossing that means
    nothing.
    """
    rise = grid.temperature[time_index] - AMBIENT_TEMPERATURE  # [nz, ny, nx]
    top = grid.z.size - 1
    track = int(np.abs(grid.y - LASER_Y).argmin())
    beam = float(beam_centre_x(grid.t[time_index]))

    plane_extent = (grid.x[0] / MM, grid.x[-1] / MM, grid.y[0] / MM, grid.y[-1] / MM)
    depth_extent = (grid.x[0] / MM, grid.x[-1] / MM, grid.z[0] / MM, grid.z[-1] / MM)

    divisors = {name: envelope_on(name, grid, time_index, offsets[name]) for name in names}
    quotients = {name: rise / divisors[name] for name in names}

    # One scale per quantity, taken over every column at once.
    divisor_max = max(float(divisors[name].max()) for name in names)
    quotient_max = max(float(quotients[name].max()) for name in names)
    line_max = max(
        float(rise[top, track].max()),
        max(float(quotients[name][top, track].max()) for name in names),
    )

    figure, axes = plt.subplots(
        5, len(names), figsize=(6.6 * len(names), 15.4), squeeze=False, layout="constrained"
    )
    summary: dict[str, dict[str, float]] = {}

    for column, name in enumerate(names):
        divisor, quotient = divisors[name], quotients[name]

        handle_divisor = _image(
            axes[0][column], divisor[top], plane_extent,
            f"{COLUMN_TITLE[name]}    p = {offsets[name]:g}", divisor_max, cmap="Blues",
        )
        handle_quotient = _image(
            axes[1][column], quotient[top], plane_extent,
            r"quotient on $z = z_{max}$", quotient_max,
        )
        _image(
            axes[2][column], quotient[:, track], depth_extent,
            f"quotient on y = {grid.y[track] / MM:g} mm", quotient_max,
        )

        line_raw = rise[top, track]
        line_quotient = quotient[top, track]
        line_divisor = divisor[top, track]

        # Kelvin, both of them, on one axis and one scale.
        axis = axes[3][column]
        axis.plot(
            grid.x / MM, line_raw, "-",
            color=GRID_COLOUR, linewidth=2.6, label=r"raw $\Delta T$", zorder=1,
        )
        axis.plot(
            grid.x / MM, line_quotient, "--",
            color=QUOTIENT_COLOUR[name], linewidth=2.0,
            label=f"quotient  (peak {line_quotient.max():.0f} K)", zorder=2,
        )
        axis.set_ylim(0.0, line_max * 1.05)
        axis.set_ylabel(r"$\Delta T$ and quotient  [K]" if column == 0 else "")
        axis.set_title("scan line, in Kelvin", fontsize=10, color=INK_SECONDARY)

        # Dimensionless, so its own row and its own scale -- but that scale is
        # still shared across the columns and still starts at zero, which is what
        # makes the flatness of the Gaussian's divisor visible at all.
        axis = axes[4][column]
        axis.plot(
            grid.x / MM, line_divisor, "-.",
            color=DIVISOR_COLOUR, linewidth=1.8,
            label=f"divisor $F + p$  ({line_divisor.min():.2f} to {line_divisor.max():.2f})",
        )
        axis.set_ylim(0.0, divisor_max * 1.05)
        axis.set_ylabel("divisor  [-]" if column == 0 else "")
        axis.set_title("scan line, the divisor", fontsize=10, color=INK_SECONDARY)

        for row in (3, 4):
            axes[row][column].axvline(
                beam / MM, color=INK_SECONDARY, linewidth=1.0, linestyle=(0, (5, 4))
            )
            axes[row][column].set_xlabel("x  [mm]")
            axes[row][column].set_xlim(grid.x[0] / MM, grid.x[-1] / MM)
            axes[row][column].grid(True, linewidth=0.4, alpha=0.25, color=GRID_COLOUR)
            axes[row][column].set_axisbelow(True)
            axes[row][column].legend(fontsize=9, framealpha=0.9)

        for row in range(3):
            axes[row][column].set_xlabel("x  [mm]")
            axes[row][column].set_ylabel(
                ("y  [mm]" if row < 2 else "z  [mm]") if column == 0 else ""
            )
            axes[row][column].axvline(
                beam / MM, color="#ffffff", linewidth=0.9, alpha=0.65, linestyle=(0, (5, 4))
            )

        summary[name] = {
            "peak": float(quotient.max()),
            "range": float(quotient.max() / np.median(quotient[quotient > 0])),
            "line_width": float(
                (line_quotient > 0.5 * line_quotient.max()).sum() * (grid.x[1] - grid.x[0]) / MM
            ),
            "raw_width": float(
                (line_raw > 0.5 * line_raw.max()).sum() * (grid.x[1] - grid.x[0]) / MM
            ),
        }

    # One colour bar per quantity, spanning its whole row, because there is now
    # only one scale to label.
    bar = figure.colorbar(handle_divisor, ax=list(axes[0]), pad=0.01, fraction=0.02)
    bar.set_label("divisor $F + p$  [-]", fontsize=9)
    for row in (1, 2):
        bar = figure.colorbar(handle_quotient, ax=list(axes[row]), pad=0.01, fraction=0.02)
        bar.set_label("quotient  [K]", fontsize=9)

    figure.suptitle(
        f"What each gate leaves the network to produce -- "
        f"$(T - T_{{amb}}) / (F + p)$ at t = {float(grid.t[time_index]):g} s, "
        f"P = {grid.power:g} W   (absolute values; one shared scale per quantity)",
        fontsize=13,
    )
    return figure, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="quotient.py", description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "train_175W_snap0.1")
    parser.add_argument("--power", type=float, default=175.0)
    parser.add_argument(
        "--time", type=float, default=1.6, help="which stored time step, in seconds"
    )
    parser.add_argument(
        "--gate",
        nargs="+",
        choices=tuple(ENVELOPE),
        # raw plus the three gates that are still fitted; `cjjmlp` and `csmlp`
        # stay selectable by name but are off the default, as in `spectrum.py`.
        default=["cmlp", "cgmlp", "cjmlp", "cimlp", "cemlp"],
    )
    parser.add_argument(
        "--gate-offset",
        type=float,
        default=None,
        help="override p for every gate; the default uses the value each model learned",
    )
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURES_DIR / "analysis")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    grid = find_grid(args.data_dir, args.power)
    time_index = int(np.abs(grid.t - args.time).argmin())
    offsets = {
        name: (args.gate_offset if args.gate_offset is not None
               else PLOT_OFFSET.get(name, LEARNED_OFFSET[name]))
        for name in args.gate
    }

    figure, summary = draw(grid, time_index, args.gate, offsets)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"-{args.tag}" if args.tag else ""
    path = args.out / (
        f"quotient_P{grid.power:g}_t{float(grid.t[time_index]):g}{tag}_"
        f"{time.strftime('%Y%m%d-%H%M%S')}.png"
    )
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)

    print(f"[setup] {grid.name}  t = {float(grid.t[time_index]):g} s  P = {grid.power:g} W")
    print(f"{'gate':<10s} {'p':>6s} {'peak [K]':>10s} {'peak/median':>12s} "
          f"{'FWHM [mm]':>10s}  (raw FWHM {summary[args.gate[0]]['raw_width']:.2f} mm)")
    print("-" * 68)
    for name in args.gate:
        values = summary[name]
        print(f"{name:<10s} {offsets[name]:6.3f} {values['peak']:10.1f} "
              f"{values['range']:12.1f} {values['line_width']:10.2f}")
    print(f"\n[done] {path}")


if __name__ == "__main__":
    main()
