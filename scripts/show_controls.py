"""The four `P`-blind controls, against the simulation they were fitted to.

Time runs across the columns and the models run down the rows. Each model owns
four rows -- its prediction on both slice planes, then its signed error on both
-- so the two views of a quantity stay together and the fit sits directly above
the residual it produced:

                            t = 0.4 s   t = 1.6 s   t = 2.8 s
    Simulation   Top View        .           .           .
                 Scanline        .           .           .
    cmlp         Prediction / Top View
                 Prediction / Scanline
                 Error / Top View
                 Error / Scanline
    cpimlp       ... the same four
    ...

``Top View`` is the ``z = z_max`` surface the laser scans, over ``(x, y)``.
``Scanline`` cuts along the scan line at ``y = y_c`` and shows ``(x, z)``, which
is where the melt-pool depth lives and where the models are hardest to fit.

The four are the `P`-blind family, and taken together the rows are an ablation
rather than a leaderboard -- each one differs from its neighbour by exactly one
thing:

``cmlp``    dense stack, data MSE, no prior at all -- the floor
``cpimlp``  the same stack fitted against the heat equation as well
``cgmlp``   the same stack, output gated by a Gaussian on the moving beam
``cjmlp``   the same gate, but the analytic travelling-source *field* instead

All four take the ``(x, y, z, t, P)`` row every agent takes and discard the
``P``, so the power below is only which simulation they are being compared
against -- the checkpoints under ``checkpoints/`` were all trained at 175 W.

**One field scale and one error bound serve the entire plate.** With time across
the columns and both planes interleaved down the rows, every comparison this
figure is for -- one model against another, one time against another, the top
face against the depth -- is a comparison between two panels that are not in the
same row or column. A scale fitted per row or per column would rescale all three
away, and a pale panel would only mean "pale relative to its own neighbours". So
there is exactly one pair of bars, on the right, and a panel that looks calmer
than any other panel is calmer.

Two more things about those scales, because a linear one would make this plate
say nothing at all.

*The field* is ``inferno`` through a :class:`~matplotlib.colors.PowerNorm`. The
plate sits at 298 K and the melt pool reaches ~1650 K, so a linear scale spends
its whole range on a spot a few millimetres across and renders the diffused
field, the wake and every difference between the four models as the same black.
``--gamma 1`` restores the linear map.

*The error* is a symmetric ``RdBu_r`` -- blue is under-prediction, red is
over-prediction -- running to ``max |error|`` over the whole plate, and **nothing
is clipped**. The bar's ends are therefore the same number as the largest
``Max |Error|`` printed on a panel, so the scale and the labels are one basis
rather than two.

That range is only readable because the norm is an
:class:`~matplotlib.colors.AsinhNorm`: linear within ``--error-linear-width`` of
zero, compressed above it. The peak error lives on the melt pool and is an order
of magnitude above the error everywhere else, so a linear map over the same range
would paint the other 99 % of every panel white -- which is what a quantile
bound was previously hiding by cutting the peak off instead.

Panels are drawn with bilinear interpolation. The grid is 0.25 mm and the plate
is rendered at 300 dpi, so nearest-neighbour would show the mesh as visible
blocks; the field it samples is smooth, and so is every model fitted to it.

Writes one PNG into ``figures/show/``.

Examples::

    python scripts/show_controls.py
    python scripts/show_controls.py --times 0.4 1.2 2.0 2.8 --panel-width 2.2
    python scripts/show_controls.py --gamma 1 --error-linear-width 25
    python scripts/show_controls.py --pick snap0.1
    python scripts/show_controls.py --models cgmlp cjmlp --dpi 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

# The project's modules live one directory up; this script is the only thing
# under `scripts/`, so it puts the root on the path rather than asking every
# caller to set PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from dataset import DEFAULT_DATA_DIR, MM, Grid, find_grid
from flowview import AXIS, INK, MUTED, SECONDARY_INK, SURFACE, resolve_checkpoint
from models import build_agent
from utils import checkpoint_stamp, resolve_device, resolve_figure_path

# `visualize` already knows how to cut a slice out of a `Grid` and how to hand an
# agent the five columns it expects; both are reused verbatim so this figure and
# the per-model ones can never drift apart.
from visualize import predict, slice_coords

DEFAULT_MODELS = ("cmlp", "cpimlp", "cgmlp", "cjmlp")

# The solver writes eight snapshots, 0.0 to 2.8 s in steps of 0.4. `t = 0` is the
# initial condition -- 298 K everywhere, an empty panel in every row -- so these
# are the first, the middle and the last of the ones that are not: the beam just
# started, the beam mid-plate, the beam at the far end with a long wake behind.
DEFAULT_TIMES = (0.4, 1.6, 2.8)

# (slice name understood by `slice_coords`, row label)
PLANES = (("top", "Top View"), ("track", "Scanline"))

FIELD_CMAP = "inferno"
ERROR_CMAP = "RdBu_r"
INTERPOLATION = "bilinear"

# Every length below is in inches, and every axis is placed from them directly.
# Constrained layout cannot be used here: hairline colour bars beside panels of a
# fixed aspect leave it trading panel width against tick labels, and it settles
# differently against a tall row than against a short one -- and this plate
# interleaves the two.
# Trimmed to what the text in them actually measures: the plate is three
# panels of a 40 mm plate wide and eighteen rows tall, so every tenth of an inch
# taken out of the margins is a tenth the figure gets taller by proportion.
GROUP_WIDTH = 0.42  # the rotated model label at the far left
LABEL_WIDTH = 0.82  # the row labels
PANEL_GAP = 0.05  # between time columns
BAR_PAD = 0.08  # last column to the field bar
BAR_WIDTH = 0.085
BAR_LABELS = 0.30  # room a bar's tick labels need to its right
BAR_GAP = 0.08  # the field bar to the error bar
RIGHT_MARGIN = 0.18

# Ticks the error bar may carry, mirrored about zero and filtered to the ones the
# scale reaches. A locator cannot do this: the norm is linear near zero and
# compressed far from it, so an evenly spaced set crowds one end and an
# evenly spaced set in the *transformed* variable lands on unreadable numbers.
ERROR_TICKS = (5, 20, 50, 100, 200, 500, 1000, 2000)
PLANE_GAP = 0.05  # the two planes of one quantity
KIND_GAP = 0.15  # a model's prediction pair to its error pair
GROUP_GAP = 0.26  # between models
HEADER_HEIGHT = 0.38  # the time headers, at the top of the plate
TOP_MARGIN = 0.14
FOOTER_HEIGHT = 0.36


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def collect(
    grid: Grid, agents: dict, times: Sequence[float], track_y: float
) -> dict[float, dict[str, dict]]:
    """Truth, every prediction and every error, for each ``(time, plane)``.

    Everything is evaluated before anything is drawn because the scales need it:
    the field range and the error bound are pooled over the whole plate. It costs
    nothing to hold -- a slice is a few thousand floats.
    """
    records: dict[float, dict[str, dict]] = {}
    for time in times:
        per_plane: dict[str, dict] = {}
        for plane, _ in PLANES:
            coords, truth, extent, _ = slice_coords(grid, plane, time, track_y)
            predictions = {
                name: predict(agent, coords, grid.power).reshape(truth.shape)
                for name, agent in agents.items()
            }
            per_plane[plane] = {
                "truth": truth,
                "predictions": predictions,
                "errors": {name: field - truth for name, field in predictions.items()},
                "extent": extent,
            }
        records[time] = per_plane
    return records


def max_error_of(error: np.ndarray) -> float:
    return float(np.abs(error).max())


def plate_scales(
    records: dict, names: Sequence[str], linear_width: float
) -> tuple[float, float, float, float]:
    """``(low, high, bound, linear_width)`` for the whole plate.

    The field range is the simulation's, not the models' -- a model that
    overshoots should be seen overshooting rather than quietly widening the scale
    it is judged on. The error bound is the plain ``max |error|``, so the bar
    ends where the largest number printed on a panel ends.

    ``linear_width`` of zero is resolved here to the 90th percentile of
    ``|error|`` -- about 3 K, against a peak of over 200. Below it the error map
    is linear, so the ordinary residual keeps its full contrast, and everything
    above is compressed into the remaining half of the ramp.
    """
    truths = [
        record["truth"] for per_plane in records.values() for record in per_plane.values()
    ]
    magnitudes = np.concatenate(
        [
            np.abs(record["errors"][name]).ravel()
            for per_plane in records.values()
            for record in per_plane.values()
            for name in names
        ]
    )
    return (
        min(float(field.min()) for field in truths),
        max(float(field.max()) for field in truths),
        max(float(magnitudes.max()), 1e-9),
        linear_width if linear_width > 0 else max(float(np.quantile(magnitudes, 0.90)), 1e-9),
    )


def overall_max(records: dict, names: Sequence[str]) -> dict[str, float]:
    """The largest error each model makes anywhere on the plate."""
    return {
        name: max(
            max_error_of(record["errors"][name])
            for per_plane in records.values()
            for record in per_plane.values()
        )
        for name in names
    }


def report(records: dict, names: Sequence[str], times: Sequence[float]) -> None:
    """Print the numbers the panels are drawn from, so the plate can be checked."""
    print(f"\n{'time':>6} {'plane':>6}   " + "  ".join(f"{name:>9}" for name in names))
    for plane, _ in PLANES:
        for time in times:
            errors = records[time][plane]["errors"]
            row = "  ".join(f"{max_error_of(errors[name]):9.2f}" for name in names)
            print(f"{time:6.1f} {plane:>6}   {row}")
    pooled = overall_max(records, names)
    print(
        f"{'all':>6} {'both':>6}   "
        + "  ".join(f"{pooled[name]:9.2f}" for name in names)
        + "     max |error| [K]"
    )


# ---------------------------------------------------------------------------
# The row plan
# ---------------------------------------------------------------------------


def row_plan(names: Sequence[str]) -> list[dict]:
    """Every row of the plate, with the space it opens above itself.

    A group is a model (or the simulation); inside a group a *kind* is a quantity
    -- the prediction, then the error -- and inside a kind the two planes sit as
    tight as they go. The three gaps are what carry the nesting, so nothing needs
    a bracket or a rule drawn between rows:

        GROUP_GAP   a new model starts
        KIND_GAP    the same model, from its predictions to its errors
        PLANE_GAP   the same quantity, top face then depth
    """
    rows: list[dict] = []
    groups: list[tuple[str, str | None, tuple[str, ...]]] = [
        ("Simulation\n(FEM)", None, ("truth",))
    ]
    groups += [(name, name, ("prediction", "error")) for name in names]

    for group_index, (group_label, model, kinds) in enumerate(groups):
        first_of_group = len(rows)
        for kind_index, kind in enumerate(kinds):
            for plane_index, (plane, plane_label) in enumerate(PLANES):
                if not rows:
                    gap = 0.0
                elif plane_index:
                    gap = PLANE_GAP
                elif kind_index:
                    gap = KIND_GAP
                else:
                    gap = GROUP_GAP
                rows.append(
                    {
                        "group": group_label,
                        "group_index": group_index,
                        "first_of_group": first_of_group,
                        "model": model,
                        "kind": kind,
                        "plane": plane,
                        "label": plane_label
                        if kind == "truth"
                        else f"{kind.capitalize()}\n{plane_label}",
                        "gap": gap,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


class Sheet:
    """A figure whose axes are placed in inches from the bottom-left.

    Everything on this plate is a fixed rectangle -- a column per time, a row per
    (model, quantity, plane), two hairline bars -- so the geometry is computed
    once here and handed to :meth:`~matplotlib.figure.Figure.add_axes` directly.
    Nothing reflows, which is the whole point: a scanline row is drawn at exactly
    the width of the top-view row above it.
    """

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.figure = plt.figure(figsize=(width, height), facecolor=SURFACE)

    def axes(self, left: float, bottom: float, width: float, height: float):
        return self.figure.add_axes(
            [
                left / self.width,
                bottom / self.height,
                width / self.width,
                height / self.height,
            ]
        )

    def text(self, x: float, y: float, string: str, **kwargs):
        return self.figure.text(x / self.width, y / self.height, string, **kwargs)


def bare(axis) -> None:
    """Strip a panel to its image: no ticks, a thin frame in the muted ink.

    Ticks in millimetres would be unreadable at this size and would say the same
    thing fifty times. The geometry is carried by the row label, which names the
    plane, and the box is the same in every panel of that plane.
    """
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.5)


def colour_bar(sheet: Sheet, image, axis, nbins: int | None, ticks=None) -> None:
    """One bar for the whole plate, ticked densely enough to read but not crowded.

    The caption goes above the bar, set by the caller, rather than rotated beside
    it: the two bars stand a fifth of an inch apart, and a rotated caption is one
    more column of width between them for no more information.
    """
    bar = sheet.figure.colorbar(image, cax=axis)
    if ticks is not None:
        # The labels are spelled out because the formatter that comes with the
        # asinh norm is the log one: it prints `10^2` and leaves every tick that
        # is not a power of ten blank, which is most of them here.
        bar.set_ticks(list(ticks), labels=[f"{value:g}" for value in ticks])
        bar.minorticks_off()
    elif nbins is not None:
        bar.locator = MaxNLocator(nbins=nbins)
        bar.update_ticks()
    bar.ax.tick_params(labelsize=7.5, length=2.5, width=0.5, colors=SECONDARY_INK, pad=2)
    bar.outline.set_edgecolor(AXIS)
    bar.outline.set_linewidth(0.5)


def draw(
    grid: Grid,
    records: dict,
    times: Sequence[float],
    names: Sequence[str],
    checkpoints: dict[str, Path],
    panel_width: float,
    gamma: float,
    linear_width: float,
    show_max: bool,
) -> Figure:
    """The whole plate: time across, models down, both planes inside each model."""
    names = list(names)
    rows = row_plan(names)

    # A row is as tall as its slice is deep, in the slice's own millimetres --
    # the top face is 40 x 10 mm, the cut along the track 40 x 6 mm.
    spans = {}
    for plane, _ in PLANES:
        extent = records[times[0]][plane]["extent"]
        spans[plane] = (extent[3] - extent[2]) / (extent[1] - extent[0])

    # --- horizontal: a column per time, then the plate's two bars ---
    column_x = [
        GROUP_WIDTH + LABEL_WIDTH + index * (panel_width + PANEL_GAP)
        for index in range(len(times))
    ]
    field_bar_x = column_x[-1] + panel_width + BAR_PAD
    error_bar_x = field_bar_x + BAR_WIDTH + BAR_LABELS + BAR_GAP
    width = error_bar_x + BAR_WIDTH + BAR_LABELS + RIGHT_MARGIN

    # --- vertical: the header, then every row and the space above it ---
    stack = sum(row["gap"] + panel_width * spans[row["plane"]] for row in rows)
    height = TOP_MARGIN + HEADER_HEIGHT + stack + FOOTER_HEIGHT

    sheet = Sheet(width, height)

    low, high, bound, linear_width = plate_scales(records, names, linear_width)
    field_norm = (
        Normalize(vmin=low, vmax=high)
        if gamma == 1.0
        else PowerNorm(gamma=gamma, vmin=low, vmax=high)
    )
    error_norm = AsinhNorm(linear_width=linear_width, vmin=-bound, vmax=bound)
    print(
        f"[scale] field {low:.0f} to {high:.0f} K (gamma {gamma:g})   "
        f"error +/-{bound:.1f} K, linear within {linear_width:.1f} K"
    )

    header_y = height - TOP_MARGIN - HEADER_HEIGHT
    cursor = header_y
    field_image = error_image = None
    group_bounds: dict[int, list[float]] = {}

    for row in rows:
        panel_height = panel_width * spans[row["plane"]]
        cursor -= row["gap"] + panel_height
        bottom = cursor
        is_error = row["kind"] == "error"

        sheet.text(
            column_x[0] - 0.10,
            bottom + panel_height / 2,
            row["label"],
            fontsize=8.5,
            color=SECONDARY_INK if is_error else INK,
            ha="right",
            va="center",
            linespacing=1.5,
        )
        group_bounds.setdefault(row["group_index"], [bottom, bottom])[0] = bottom
        group_bounds[row["group_index"]][1] = max(
            group_bounds[row["group_index"]][1], bottom + panel_height
        )

        for column, time in enumerate(times):
            record = records[time][row["plane"]]
            field = (
                record["truth"]
                if row["kind"] == "truth"
                else record[f"{row['kind']}s"][row["model"]]
            )
            axis = sheet.axes(column_x[column], bottom, panel_width, panel_height)
            image = axis.imshow(
                field.T,
                origin="lower",
                extent=record["extent"],
                aspect="auto",
                interpolation=INTERPOLATION,
                norm=error_norm if is_error else field_norm,
                cmap=ERROR_CMAP if is_error else FIELD_CMAP,
            )
            bare(axis)

            if is_error:
                error_image = error_image or image
            else:
                field_image = field_image or image

            if row is rows[0]:
                sheet.text(
                    column_x[column] + panel_width / 2,
                    header_y + 0.11,
                    f"t = {time:.1f} s",
                    fontsize=12,
                    color=INK,
                    ha="center",
                    va="bottom",
                )
            if is_error and show_max:
                # Inside the panel, not under it: a caption line would push the
                # error rows out of step with the prediction rows they are meant
                # to be read against.
                axis.text(
                    0.010,
                    0.94,
                    f"Max |Error| {max_error_of(field):.1f} K",
                    transform=axis.transAxes,
                    fontsize=7,
                    color=INK,
                    ha="left",
                    va="top",
                    bbox=dict(
                        boxstyle="square,pad=0.18",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.74,
                    ),
                )

    # The model reads up the left edge, spanning the rows that belong to it.
    for group_index, (group_bottom, group_top) in group_bounds.items():
        label = next(row["group"] for row in rows if row["group_index"] == group_index)
        sheet.text(
            GROUP_WIDTH * 0.42,
            (group_bottom + group_top) / 2,
            label,
            fontsize=10.5,
            color=INK,
            ha="center",
            va="center",
            rotation=90,
            linespacing=1.3,
        )

    # The simulation is the thing every other row is measured against, not one
    # more entry in the list, so it is ruled off rather than merely spaced off.
    if len(group_bounds) > 1:
        divider_y = (group_bounds[0][0] + group_bounds[1][1]) / 2
        sheet.figure.add_artist(
            Line2D(
                [0.10 / width, (column_x[-1] + panel_width) / width],
                [divider_y / height, divider_y / height],
                color=AXIS,
                linewidth=0.9,
            )
        )

    bar_bottom = cursor
    bar_span = header_y - bar_bottom
    error_ticks = [0] + [
        sign * value
        for value in ERROR_TICKS
        if value <= bound
        for sign in (1, -1)
    ]
    colour_bar(
        sheet,
        field_image,
        sheet.axes(field_bar_x, bar_bottom, BAR_WIDTH, bar_span),
        8,
    )
    colour_bar(
        sheet,
        error_image,
        sheet.axes(error_bar_x, bar_bottom, BAR_WIDTH, bar_span),
        None,
        sorted(error_ticks),
    )
    for bar_x, caption in ((field_bar_x, "Temp\n[K]"), (error_bar_x, "Error\n[K]")):
        sheet.text(
            bar_x + BAR_WIDTH / 2,
            header_y + 0.11,
            caption,
            fontsize=8.5,
            color=SECONDARY_INK,
            ha="center",
            va="bottom",
            linespacing=1.3,
        )

    sheet.text(
        width / 2,
        FOOTER_HEIGHT * 0.45,
        f"P = {grid.power:.0f} W  ·  40 × 10 × 6 mm plate  ·  "
        + "  ·  ".join(checkpoints[name].stem for name in names),
        fontsize=7,
        color=MUTED,
        ha="center",
        va="center",
    )
    return sheet.figure


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--pick",
        default="base",
        help="checkpoint tag: `base` for the untagged 64x3-175W run, else a "
        "substring of the stem (snap0.1, ceded, ex1, ...)",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--power",
        type=float,
        default=175.0,
        help="which simulation to compare against; the models are P-blind, so this "
        "only chooses the truth",
    )
    parser.add_argument(
        "--times", type=float, nargs="+", default=list(DEFAULT_TIMES), help="the columns"
    )
    parser.add_argument(
        "--track-y",
        type=float,
        default=4.9922,
        help="scan-line y in mm, for the scanline rows",
    )
    parser.add_argument(
        "--panel-width",
        type=float,
        default=2.6,
        help="width of one panel in inches; the whole plate scales with it",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.45,
        help="exponent of the field colour scale; 1 is the linear map, and lower "
        "lifts the diffused field out from under the melt pool",
    )
    parser.add_argument(
        "--error-linear-width",
        type=float,
        default=0.0,
        help="half-width in K of the error scale's linear core, above which it is "
        "compressed; 0 takes the 99th percentile of |error|. The scale always runs "
        "to the full max |error| and never clips",
    )
    parser.add_argument(
        "--no-max-error",
        action="store_true",
        help="leave the maximum error off the error panels",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="save path; a bare filename or omitting this lands under figures/show/",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)

    grid = find_grid(args.data_dir, args.power)
    print(f"[load] {grid.name}: {grid.temperature.shape} at P = {grid.power:.0f} W")

    agents: dict = {}
    checkpoints: dict[str, Path] = {}
    for name in args.models:
        checkpoint = resolve_checkpoint(name, args.pick)
        checkpoints[name] = checkpoint
        agents[name] = build_agent(name, checkpoint, device=device)
        print(f"[load] {name}: {checkpoint.name}")

    records = collect(grid, agents, args.times, args.track_y * MM)
    report(records, args.models, args.times)

    figure = draw(
        grid,
        records,
        args.times,
        args.models,
        checkpoints,
        args.panel_width,
        args.gamma,
        args.error_linear_width,
        not args.no_max_error,
    )

    out = resolve_figure_path(
        args.out,
        "-".join(args.models),
        f"P{args.power:g}",
        stamp=checkpoint_stamp(checkpoints[args.models[0]]),
        group="show",
    )
    figure.savefig(out, dpi=args.dpi, facecolor=SURFACE)
    print(
        f"\n[save] {out}  "
        f"({figure.get_figwidth():.1f} x {figure.get_figheight():.1f} in at {args.dpi} dpi)"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
