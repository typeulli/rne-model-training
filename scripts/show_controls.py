"""The five `P`-blind controls, against the simulation they were fitted to.

Time runs across the columns and the models run down the rows. Each model owns
two rows -- its prediction on the top face, then its signed error on the same
face -- so the fit sits directly above the residual it produced. Every panel on
the plate is that one face, the ground truth's row included:

                      t = 0.4 s   t = 1.6 s   t = 2.8 s
                      **Ground Truth**
        Top View          .           .           .     | Temp

                      **MLP**
        Prediction / Top View                           | Temp
        Error / Top View                                | Error

                      **PINN**
        ... the same two
    ...

``Top View`` is the ``z = z_max`` surface the laser scans, over ``(x, y)``. The
other slice ``slice_coords`` can cut -- ``Scanline``, along the scan line at
``y = y_c``, over ``(x, z)`` -- is where the melt-pool depth lives and where the
models are hardest to fit, and it is not drawn here at all. See ``TRUTH_PLANES``
for what that costs and how to put it back.

The five are the `P`-blind family, and taken together the rows are an ablation
rather than a leaderboard -- each one differs from its neighbour by exactly one
thing. The plate labels them by the name each carries in the paper, and the
directory name is only what ``--models`` and the saved filename still take:

``cmlp``    MLP -- dense stack, data MSE, no prior at all -- the floor
``cpimlp``  PINN -- the same stack fitted against the heat equation as well
``cgmlp``   Gaussian Gated -- the same stack, output gated by a Gaussian on the
            moving beam
``cjmlp``   Rosenthal Gated -- the same gate, but the analytic travelling-source
            *field* instead
``cimlp``   Radial Gated -- the gate again, built from the algebraic
            ``sigma / r`` envelope around the beam alone

All five take the ``(x, y, z, t, P)`` row every agent takes and discard the
``P``, so the power below is only which simulation they are being compared
against -- the checkpoints under ``checkpoints/`` were all trained at 175 W.

**One field scale and one error bound serve the entire plate.** With time across
the columns and both planes interleaved down the rows, every comparison this
figure is for -- one model against another, one time against another, the top
face against the depth -- is a comparison between two panels that are not in the
same row or column. A scale fitted per row or per column would rescale all three
away, and a pale panel would only mean "pale relative to its own neighbours". So
a panel that looks calmer than any other panel is calmer.

The bars are nonetheless *drawn* once per block -- one beside the simulation,
then a temperature bar beside each model's prediction row and an error bar
beside its error row. That is a change of typography and not of basis:
every temperature bar carries the same limits and every error bar the same
bound, because all of them are drawn from one
:class:`~matplotlib.cm.ScalarMappable` per scale. The repetition only means no
panel is ever an eleven-row reach away from the scale it is read against.

Each bar is labelled at its two ends and nowhere else, and the ``K`` rides on
those labels. Eleven bars cost eleven times whatever one of them costs in width
and in attention, so the ladder of intermediate ticks and the caption beside the
bar are both gone -- the ends are all a reader takes off a bar they have already
seen ten of.

Two more things about those scales, because a linear one would make this plate
say nothing at all.

*The field* is ``inferno`` through a :class:`~matplotlib.colors.PowerNorm`. The
plate sits at 298 K and the melt pool reaches ~1650 K, so a linear scale spends
its whole range on a spot a few millimetres across and renders the diffused
field, the wake and every difference between the four models as the same black.
``--gamma 1`` restores the linear map.

*The error* is a symmetric ``RdBu_r`` -- blue is under-prediction, red is
over-prediction -- running to ``max |error|`` over the whole slab at every drawn
time, and **nothing is clipped**. A colour scale has to reach the worst cell
there is or it is hiding one, so the bar is the one thing on the plate the
maximum still sets.

*The number beside each model name is its RMSE* over that same slab at **every
stored time in the corpus**, not at the three drawn beside it. A maximum is one
cell and says how bad the worst place is; the RMSE is every cell and says how bad
the field is, which is what a column of five models is actually ranked on.

Every stored time rather than the drawn ones because that is the population
``val_rmse`` is drawn from -- the split is by row over the whole corpus -- so the
two are the same quantity and can be quoted against each other. Over the drawn
times alone they are not, and the difference is not cosmetic: on this corpus
``cmlp`` scores 1.03 K over the three drawn times and 1.48 K over all thirty-one,
because 42 % of its squared error is at ``t = 0`` alone. It ranks above ``cgmlp``
on the first number and below it on the second. A figure whose ranking flips with
its own choice of columns is not one to put in a paper, so the number here does
not depend on that choice.

The cost is that the number is not a description of the panels beside it. It is a
description of the model.

It sits in the heading rather than in the panels because it is one number per
model, not one per panel. Written into each error panel it was the same fact
three times over, in the one corner of the field that is always pale enough to
read it -- and it left nothing on the plate that was purely a picture. **The
error panels now carry no text at all.** What varies across a model's row is the
shape of the residual, which is what the panels are for; what ranks the models is
the number above them.

That number and the colour bar therefore do not agree, by construction: the bar
ends far above every heading, because an RMSE of about a kelvin and a peak of
seventy live on the same field. Both are the slab's rather than the panels', so a
row of calm-looking panels can sit under a large number -- the panels are the top
face and the number is every depth. Nothing on the panels marks that; it is
written down here and in ``MODEL_PLANES``.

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
    python scripts/show_controls.py --times 0.4 1.2 2.0 2.8
    python scripts/show_controls.py --gamma 1 --error-linear-width 25
    python scripts/show_controls.py --pick base --data-dir ../data/train_175W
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import AsinhNorm, Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from dataset import DATA_ROOT, MM, Grid, find_grid
from flowview import AXIS, INK, SECONDARY_INK, SURFACE, resolve_checkpoint
from models import build_agent
from utils import checkpoint_stamp, resolve_device, resolve_figure_path

# `visualize` already knows how to cut a slice out of a `Grid` and how to hand an
# agent the five columns it expects; both are reused verbatim so this figure and
# the per-model ones can never drift apart.
from visualize import predict, slice_coords

DEFAULT_MODELS = ("cmlp", "cpimlp", "cgmlp", "cjmlp", "cimlp")

# What each row is called on the plate. The keys are the directory names under
# `models/` and `checkpoints/` -- what `--models` takes, what the printed table
# is indexed by and what the saved filename is built from, none of which the
# reader of the figure ever sees. The values are the names the paper uses, and
# they are the only ones drawn.
DISPLAY_NAMES = {
    "cmlp": "MLP",
    "cpimlp": "PINN",
    "cgmlp": "Gaussian Gated",
    "cjmlp": "Rosenthal Gated",
    "cimlp": "Radial Gated",
}

# The corpus the models are fitted to, and the one the truth panels are read
# from. The 0.1 s export rather than the 0.4 s one, to match `--pick`: a figure
# and the table `control_losses.py` prints are only about the same weights if
# they are picked the same way.
DEFAULT_CORPUS = DATA_ROOT / "train_175W_snap0.1"

# The 0.1 s export writes 31 snapshots, 0.0 to 3.0 s. `t = 0` is the initial
# condition -- 298 K everywhere, an empty panel in every row -- so these are near
# the first, the middle and the last of the ones that are not: the beam just
# started, the beam mid-plate, the beam at the far end with a long wake behind.
#
# Three rather than four: the fourth column was there to widen a plate that was
# half again as tall as it was wide, and dropping the models' scanline rows took
# that height out instead. Three is also what leaves room for type this size.
#
# They are stored times in the 0.4 s corpus too, so `--data-dir` can be pointed
# back at it without also passing `--times`.
DEFAULT_TIMES = (0.4, 1.6, 2.8)

# (slice name understood by `slice_coords`, row label)
PLANES = (("top", "Top View"), ("track", "Scanline"))

# Which of them each kind of block is drawn on. Both are the top face, so the
# plate is one plane throughout and every panel on it is comparable to every
# other by position alone. Setting either back to `PLANES` restores that block's
# scanline row, and `collect` will start cutting the slice again.
#
# What the undrawn plane would have shown is not lost, because none of the
# numbers on the plate come from the slices: the heading's RMSE and the error
# bar's bound are both taken over the whole slab, every depth included. `cgmlp`
# is the case that needs it -- 73.7 K down the scanline against 23.7 K anywhere
# on its top face -- and it reads as a calm row under a bar that reaches 73.7,
# which is the honest way round.
TRUTH_PLANES = PLANES[:1]
MODEL_PLANES = PLANES[:1]

# The union, in the order they are first drawn. `collect` cuts these and no
# others: a slice nothing is drawn on is an agent call and a `Grid` read for a
# panel that never appears.
DRAWN_PLANES = tuple(dict.fromkeys(TRUTH_PLANES + MODEL_PLANES))
MODEL_PLANE_NAMES = frozenset(plane for plane, _ in MODEL_PLANES)

FIELD_CMAP = "inferno"
ERROR_CMAP = "RdBu_r"
INTERPOLATION = "bilinear"

# Every length below is in inches, and every axis is placed from them directly.
# Constrained layout cannot be used here: hairline colour bars beside panels of a
# fixed aspect leave it trading panel width against tick labels, and it settles
# differently against a tall row than against a short one -- and this plate
# interleaves the two.
# Sized to what the text in them actually measures: the plate is three panels of
# a 40 mm plate wide and eleven rows tall, so every tenth of an inch put into
# the margins is a tenth the figure gets taller by proportion.
#
# The model name is set horizontally in a band above the block it names rather
# than rotated in a column beside it, so it costs height and not width. It starts
# where the panels start rather than at the sheet's edge: at the edge it sat over
# the row-label column and read as a heading for that. From there it may run as
# wide as it likes -- `Rosenthal Gated` is 3.64 in, wider than a panel -- because
# the band it sits in is empty all the way across.
#
# Every width here that holds type is the measured width of the widest string
# that goes in it: `Prediction` at 0.90 in for `LABEL_WIDTH`, plus the 0.10 in
# the labels are set back from the panels; `+73.7 K` at 0.65 in for
# `BAR_LABELS`. `BAR_WIDTH` is not type but is set against it.
LEFT_MARGIN = 0.10  # sheet edge to the row labels
LABEL_WIDTH = 1.00  # the row labels
GROUP_HEADER = 0.36  # the band the bold name is set in, above each block
PANEL_GAP = 0.10  # between panels -- the same gap across and down
GROUP_GAP = 4 * PANEL_GAP  # between blocks, under the name's band

# And wider again below the ground truth. Every other gap on the plate separates
# two things of the same kind -- one model from the next -- but this one
# separates what is being measured from what is measuring it, which is the only
# division on the plate that changes what a row means. The rule drawn across it
# says so too; this is the same statement made in space.
TRUTH_GAP = 2 * GROUP_GAP
BAR_PAD = 0.10  # last column to the bars
BAR_WIDTH = 0.12
BAR_LABELS = 0.68  # room a bar's two end labels need to its right
RIGHT_MARGIN = 0.18

HEADER_HEIGHT = 0.38  # the time headers, at the top of the plate
TOP_MARGIN = 0.14
BOTTOM_MARGIN = 0.14

# Point sizes, gathered here so the plate can be re-set in one place. The figure
# goes into a paper at close to its drawn size, so these are set to survive a
# printed column rather than tuned to how the PNG looks zoomed in.
# `t = 0.4 s` sits under the model name rather than over it: the name is what
# tells a reader which block they are in, and the time only which column.
HEADER_SIZE = 16
GROUP_SIZE = 17  # the model name, bold above its block
ROW_LABEL_SIZE = 13  # `Prediction / Top View`
BAR_TICK_SIZE = 11.5  # a bar's two end labels, unit included
GROUP_METRIC_SIZE = 12  # the RMSE that follows the model name
GROUP_METRIC_PAD = 0.16  # from the end of the name to the start of the number

# Two lines of `ROW_LABEL_SIZE` have to fit inside one top-view row, which is
# `panel_width / 4` tall -- 0.75 in at the default. They measure 0.42 in, so the
# ordinary leading has room to spare and there is nothing here to trade away.
ROW_LABEL_LEADING = 1.5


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
        for plane, _ in DRAWN_PLANES:
            coords, truth, extent, _ = slice_coords(grid, plane, time, track_y)
            # A plane no block is drawn on still needs its truth -- the field
            # scale is pooled over every truth panel -- but nothing is asked of
            # the agents there, and no error from it reaches the error bound.
            predictions = (
                {
                    name: predict(agent, coords, grid.power).reshape(truth.shape)
                    for name, agent in agents.items()
                }
                if plane in MODEL_PLANE_NAMES
                else {}
            )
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


def volume_errors(
    grid: Grid, agents: dict
) -> dict[float, dict[str, dict[str, float]]]:
    """``{"max": ..., "rmse": ...}`` over the entire slab, at every stored time.

    The panels are one slice each, so any statistic taken over a panel is a
    statistic over one plane at one depth. These are over every cell the
    simulation has, which is what keeps dropping the models' scanline rows from
    also dropping the errors that only appear down there.

    Every stored time and not just the drawn ones, because the two things taken
    from this are pooled differently. The colour bar's end is a maximum over the
    *drawn* times -- it is a scale for the panels, and a bound taken from a time
    no panel shows would leave the ends of the bar unreachable. The heading's
    RMSE is over *all* of them, so that it means what ``val_rmse`` means. Both
    come out of the one pass, and the pass is what costs.

    The slab is 161 x 41 x 25 cells and the corpus is 31 times, so this is ~5.1 M
    points per model -- a few seconds each for networks this size, against the
    ~0.5 M the drawn times alone would need. That is the price of a number that
    does not move when the columns do.
    """
    results: dict[float, dict[str, dict[str, float]]] = {}
    x, y, z = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    for index, stored in enumerate(grid.t):
        coords = np.stack(
            [x, y, z, np.full(x.shape, float(stored))], axis=-1
        ).reshape(-1, 4)
        # Stored as [z, y, x]; the meshgrid above is [x, y, z].
        truth = grid.temperature[index].transpose(2, 1, 0)
        results[float(stored)] = {}
        for name, agent in agents.items():
            error = predict(agent, coords, grid.power).reshape(truth.shape) - truth
            results[float(stored)][name] = {
                "max": max_error_of(error),
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
            }
    return results


def nearest_stored(volume: dict[float, dict], time: float) -> float:
    """The key in ``volume`` closest to ``time``.

    ``--times`` takes what the caller asks for and ``slice_coords`` silently
    snaps it to the nearest stored time; this snaps the same way, so a request
    for 0.4 finds the row that was actually computed for 0.4 even when the two
    differ in the last bit of a float.
    """
    return min(volume, key=lambda stored: abs(stored - time))


def plate_scales(
    records: dict, names: Sequence[str], linear_width: float
) -> tuple[float, float, float]:
    """``(low, high, linear_width)`` for the whole plate.

    The field range is the simulation's, not the models' -- a model that
    overshoots should be seen overshooting rather than quietly widening the scale
    it is judged on. The error *bound* is not here: it comes from
    :func:`volume_errors`, over the slab rather than over these slices.

    ``linear_width`` of zero is resolved here to the 90th percentile of
    ``|error|`` -- about 3 K, against a peak of over 200 -- and that one *is*
    taken over the drawn slices, because it sets the contrast of what is drawn.
    Below it the error map is linear, so the ordinary residual keeps its full
    contrast, and everything above is compressed into the remaining half of the
    ramp.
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
            if name in record["errors"]
        ]
    )
    return (
        min(float(field.min()) for field in truths),
        max(float(field.max()) for field in truths),
        linear_width if linear_width > 0 else max(float(np.quantile(magnitudes, 0.90)), 1e-9),
    )


def pooled_rmse(
    volume: dict[float, dict[str, dict[str, float]]],
    names: Sequence[str],
    times: Sequence[float],
) -> dict[str, float]:
    """One RMSE per model, over whichever ``times`` it is handed at once.

    The root of the mean of the per-time *squares*, not the mean of the per-time
    roots -- a root mean square does not average that way. Every time contributes
    the same cell count, so the squares can be averaged unweighted and the root
    taken once at the end.

    Both the plate and :func:`report` come through here, so the number printed
    beside a model on the figure and the number in its ``corpus`` row cannot
    drift apart.
    """
    return {
        name: float(np.sqrt(np.mean([volume[time][name]["rmse"] ** 2 for time in times])))
        for name in names
    }


def report(
    records: dict,
    volume: dict[float, dict[str, dict[str, float]]],
    names: Sequence[str],
    times: Sequence[float],
) -> None:
    """Print the numbers the plate is drawn from, so it can be checked.

    Every basis the plate uses, because it now uses three: the per-plane rows are
    what each panel shows, ``vol max`` is where the colour bar ends, and
    ``corpus`` is what the model headings print. Where a plane row and its
    ``vol max`` disagree, the model is failing off the plane that is drawn; where
    ``vol rmse`` and ``corpus`` disagree, the drawn times are not representative
    of the run, which on this corpus they are not.
    """
    print(f"\n{'time':>6} {'basis':>8}   " + "  ".join(f"{name:>9}" for name in names))
    for plane, _ in MODEL_PLANES:
        for time in times:
            errors = records[time][plane]["errors"]
            row = "  ".join(f"{max_error_of(errors[name]):9.2f}" for name in names)
            print(f"{time:6.1f} {plane:>8}   {row}")
    drawn = [nearest_stored(volume, time) for time in times]
    for key, label in (("max", "vol max"), ("rmse", "vol rmse")):
        for time, stored in zip(times, drawn):
            row = "  ".join(f"{volume[stored][name][key]:9.2f}" for name in names)
            print(f"{time:6.1f} {label:>8}   {row}")

    # Each pooled the right way for what it is: the bar's end is a maximum of
    # maxima over the drawn times, and both RMSEs go through `pooled_rmse`.
    print(
        f"{'all':>6} {'vol max':>8}   "
        + "  ".join(
            f"{max(volume[s][name]['max'] for s in drawn):9.2f}" for name in names
        )
        + "     the colour bar ends here [K]"
    )
    over_drawn = pooled_rmse(volume, names, drawn)
    print(
        f"{'drawn':>6} {'vol rmse':>8}   "
        + "  ".join(f"{over_drawn[name]:9.2f}" for name in names)
        + "     the three columns only [K]"
    )
    corpus = pooled_rmse(volume, names, sorted(volume))
    print(
        f"{'all':>6} {'corpus':>8}   "
        + "  ".join(f"{corpus[name]:9.2f}" for name in names)
        + f"     printed beside the model names, {len(volume)} times [K]"
    )


# ---------------------------------------------------------------------------
# The row plan
# ---------------------------------------------------------------------------


def row_plan(names: Sequence[str]) -> list[dict]:
    """Every row of the plate, with the space it opens above itself.

    A group is a model (or the ground truth); inside a group a *kind* is a
    quantity -- the prediction, then the error -- and inside a kind the two
    planes sit as tight as they go. Rows stand one ``PANEL_GAP`` apart, which is
    the gap the time columns stand apart by too, so the plate is one even grid.

    The exception is the row that opens a group. It stands a ``GROUP_GAP`` --
    or a ``TRUTH_GAP``, for the one block that opens below the ground truth --
    below the row above it -- twice the ordinary one, which is what separates one
    model from the next now that nothing else does -- and takes a
    ``GROUP_HEADER`` band on top of that, with the paper's name for the model set
    into the band, bold and horizontal, starting where the panels start. Set that
    way it is read at the speed of everything else on the plate; rotated down the
    left edge it was a second reading direction for the eye to turn into, for the
    one piece of text that says which model a block is.
    """
    rows: list[dict] = []
    groups: list[tuple[str, str | None, tuple[str, ...], tuple]] = [
        ("Ground Truth", None, ("truth",), TRUTH_PLANES)
    ]
    groups += [
        (DISPLAY_NAMES.get(name, name), name, ("prediction", "error"), MODEL_PLANES)
        for name in names
    ]

    for group_index, (group_label, model, kinds, planes) in enumerate(groups):
        first_of_group = len(rows)
        for kind in kinds:
            for plane, plane_label in planes:
                if not rows:
                    gap = GROUP_HEADER
                elif len(rows) == first_of_group:
                    # `groups[0]` is always the ground truth, so index 1 is the
                    # one block whose gap above it is the truth/model division.
                    opening = TRUTH_GAP if group_index == 1 else GROUP_GAP
                    gap = opening + GROUP_HEADER
                else:
                    gap = PANEL_GAP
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


def colour_bar(sheet: Sheet, mappable, axis, ticks, labels) -> None:
    """One block's bar, carrying its two ends and nothing between them.

    ``mappable`` is the plate's rather than the block's -- one
    :class:`~matplotlib.cm.ScalarMappable` per scale, handed to every bar that
    draws that scale -- so however many blocks the plate ends up with, no two
    bars of the same quantity can come out carrying different limits.

    Both the intermediate ticks and the caption beside the bar are gone, and the
    unit rides on the end labels instead. A ladder of ticks and a rotated
    ``Temp [K]`` are what a single plate-tall bar could afford; eleven bars of
    them are two columns of the plate's width and eleven more places for the eye
    to stop, all repeating what the first bar already said.

    The two labels are then tucked *inside* the bar rather than centred on the
    ends they mark. Centred, half of each hangs past the bar into a gap that is
    one ``PANEL_GAP`` -- narrower than a line of type -- with the next block's
    bar directly under it, so the bottom label of one bar and the top label of
    the next land on each other.
    """
    bar = sheet.figure.colorbar(mappable, cax=axis)
    # Spelled out rather than left to a formatter: the one that comes with the
    # asinh norm is the log formatter, which prints `10^2` and blanks every tick
    # that is not a power of ten -- which is both of these.
    bar.set_ticks(list(ticks), labels=list(labels))
    bar.minorticks_off()
    bar.ax.tick_params(
        labelsize=BAR_TICK_SIZE, length=2.5, width=0.5, colors=SECONDARY_INK, pad=2
    )
    ends = bar.ax.get_yticklabels()
    ends[0].set_verticalalignment("bottom")
    ends[-1].set_verticalalignment("top")
    bar.outline.set_edgecolor(AXIS)
    bar.outline.set_linewidth(0.5)


def draw(
    records: dict,
    volume: dict[float, dict[str, dict[str, float]]],
    rmse: dict[str, float],
    times: Sequence[float],
    names: Sequence[str],
    panel_width: float,
    gamma: float,
    linear_width: float,
    show_rmse: bool,
) -> Figure:
    """The whole plate: time across, models down, both planes inside each model."""
    names = list(names)
    rows = row_plan(names)

    # A row is as tall as its slice is deep, in the slice's own millimetres --
    # the top face is 40 x 10 mm, the cut along the track 40 x 6 mm.
    spans = {}
    for plane, _ in DRAWN_PLANES:
        extent = records[times[0]][plane]["extent"]
        spans[plane] = (extent[3] - extent[2]) / (extent[1] - extent[0])

    # --- horizontal: a column per time, then the plate's two bars ---
    column_x = [
        LEFT_MARGIN + LABEL_WIDTH + index * (panel_width + PANEL_GAP)
        for index in range(len(times))
    ]
    bar_x = column_x[-1] + panel_width + BAR_PAD
    width = bar_x + BAR_WIDTH + BAR_LABELS + RIGHT_MARGIN

    # --- vertical: the header, then every row and the space above it ---
    stack = sum(row["gap"] + panel_width * spans[row["plane"]] for row in rows)
    height = TOP_MARGIN + HEADER_HEIGHT + stack + BOTTOM_MARGIN

    sheet = Sheet(width, height)

    low, high, linear_width = plate_scales(records, names, linear_width)
    # The worst cell in the slab, which is no longer what any caption says --
    # the captions are RMSEs and this is a maximum. A scale that stopped at an
    # RMSE would clip every melt pool on the plate, so the two part company here.
    # Over the drawn times only. `volume` now spans the whole corpus, and a
    # bound taken from a time no panel shows would put the ends of the bar out
    # of reach of everything on the plate.
    bound = max(
        max(volume[nearest_stored(volume, time)][name]["max"] for name in names)
        for time in times
    )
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
    group_bounds: dict[int, list[float]] = {}
    # `(group, kind) -> [bottom, top]`: the two rows one colour bar stands
    # beside. Insertion order is top-to-bottom down the plate, which is the order
    # the bars are drawn in below.
    block_bounds: dict[tuple[int, str], list[float]] = {}

    for row in rows:
        panel_height = panel_width * spans[row["plane"]]
        cursor -= row["gap"] + panel_height
        bottom = cursor
        is_error = row["kind"] == "error"

        sheet.text(
            column_x[0] - 0.10,
            bottom + panel_height / 2,
            row["label"],
            fontsize=ROW_LABEL_SIZE,
            color=SECONDARY_INK if is_error else INK,
            ha="right",
            va="center",
            linespacing=ROW_LABEL_LEADING,
        )
        group_bounds.setdefault(row["group_index"], [bottom, bottom])[0] = bottom
        group_bounds[row["group_index"]][1] = max(
            group_bounds[row["group_index"]][1], bottom + panel_height
        )
        block = block_bounds.setdefault(
            (row["group_index"], row["kind"]), [bottom, bottom + panel_height]
        )
        block[0] = bottom
        block[1] = max(block[1], bottom + panel_height)

        for column, time in enumerate(times):
            record = records[time][row["plane"]]
            field = (
                record["truth"]
                if row["kind"] == "truth"
                else record[f"{row['kind']}s"][row["model"]]
            )
            axis = sheet.axes(column_x[column], bottom, panel_width, panel_height)
            axis.imshow(
                field.T,
                origin="lower",
                extent=record["extent"],
                aspect="auto",
                interpolation=INTERPOLATION,
                norm=error_norm if is_error else field_norm,
                cmap=ERROR_CMAP if is_error else FIELD_CMAP,
            )
            bare(axis)

            if row is rows[0]:
                sheet.text(
                    column_x[column] + panel_width / 2,
                    header_y + 0.11,
                    f"t = {time:.1f} s",
                    fontsize=HEADER_SIZE,
                    color=INK,
                    ha="center",
                    va="bottom",
                )

    # The model heads the block it names, in the band `row_plan` opened above
    # that block's first row, flush with the first panel column rather than with
    # the sheet's edge. Its RMSE follows on the same line, set lighter and
    # smaller: the name says which block this is and the number says how the
    # block did, and only the first of those is a heading.
    #
    # Two decimals because the five run from 0.58 K to 1.31 K -- at one decimal
    # `cmlp` and `cgmlp` would both print 1.0 K while differing by six
    # hundredths, and the whole spread would be seven rounding steps wide.
    renderer = sheet.figure.canvas.get_renderer()
    numbers = rmse if show_rmse else {}
    for group_index, (_, group_top) in group_bounds.items():
        label = next(row["group"] for row in rows if row["group_index"] == group_index)
        heading = sheet.text(
            column_x[0],
            group_top + 0.07,
            label,
            fontsize=GROUP_SIZE,
            color=INK,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        model = next(row["model"] for row in rows if row["group_index"] == group_index)
        if model is None or model not in numbers:
            continue
        # Measured rather than guessed: the names run from `MLP` to
        # `Rosenthal Gated`, so a fixed offset would either overlap the long ones
        # or strand the short ones half a plate away from their own number.
        width = heading.get_window_extent(renderer=renderer).width / sheet.figure.dpi
        sheet.text(
            column_x[0] + width + GROUP_METRIC_PAD,
            group_top + 0.07,
            f"RMSE {numbers[model]:.2f} K",
            fontsize=GROUP_METRIC_SIZE,
            color=SECONDARY_INK,
            ha="left",
            va="bottom",
        )

    # The simulation is the thing every other row is measured against, not one
    # more entry in the list, so it is ruled off rather than merely spaced off.
    if len(group_bounds) > 1:
        # Just under the truth block rather than midway to the next one: the
        # middle of that gap is inside the following block's name band now.
        divider_y = group_bounds[0][0] - TRUTH_GAP / 2
        sheet.figure.add_artist(
            Line2D(
                [LEFT_MARGIN / width, (column_x[-1] + panel_width) / width],
                [divider_y / height, divider_y / height],
                color=AXIS,
                linewidth=0.9,
            )
        )

    # One mappable per scale, shared by every bar drawn from it. This is what
    # makes the repetition down the right edge free of meaning: the bars are
    # eleven views of two scales, not eleven scales.
    field_scale = ScalarMappable(norm=field_norm, cmap=FIELD_CMAP)
    error_scale = ScalarMappable(norm=error_norm, cmap=ERROR_CMAP)

    # The two ends of each scale, with the unit on them. The error labels are
    # signed because the map is: blue below zero is under-prediction, red above
    # it is over. The upper one is the largest `Max |Error|` on the plate to the
    # tenth, which is the same number, printed the same way, as the caption in
    # the panel that made it.
    field_ends = ((low, high), (f"{low:.0f} K", f"{high:.0f} K"))
    error_ends = ((-bound, bound), (f"-{bound:.1f} K", f"+{bound:.1f} K"))

    for (_, kind), (block_bottom, block_top) in block_bounds.items():
        is_error = kind == "error"
        ticks, labels = error_ends if is_error else field_ends
        colour_bar(
            sheet,
            error_scale if is_error else field_scale,
            sheet.axes(bar_x, block_bottom, BAR_WIDTH, block_top - block_bottom),
            ticks,
            labels,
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
        default="snap0.1-s0",
        help="checkpoint tag: a substring of the stem (snap0.1-s0, snap0.1, "
        "ceded, ex1, ...), or `base` for the untagged 64x3-175W run. The default "
        "is the seed-0 run on the 0.1 s corpus, which every model here is fitted "
        "at, so the rows differ by the model and by nothing else",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CORPUS)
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
        default=3.0,
        help="width of one panel in inches. Every panel, gap and margin scales "
        "with it and the type does not, so this is the knob for how large the "
        "labels sit against the plate rather than for the plate alone",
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
        "--no-rmse",
        action="store_true",
        help="leave the RMSE off the model headings, so the plate carries no "
        "numbers at all apart from the colour bars",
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
    volume = volume_errors(grid, agents)
    report(records, volume, args.models, args.times)

    figure = draw(
        records,
        volume,
        pooled_rmse(volume, args.models, sorted(volume)),
        args.times,
        args.models,
        args.panel_width,
        args.gamma,
        args.error_linear_width,
        not args.no_rmse,
    )

    # `--pick` rather than any one checkpoint's tag: it is the one string that
    # selected all five, so it is the one that says what the plate is a plate of.
    # Without it the name carries only the first model's timestamp, and two runs
    # of the same five models on different corpora collide on everything else.
    out = resolve_figure_path(
        args.out,
        "-".join(args.models),
        f"P{args.power:g}",
        args.pick,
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
