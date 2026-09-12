"""Overlay any TensorBoard scalar from any run on one set of axes.

``alignment.py`` draws one fixed figure from one run. This draws whatever is
asked for, from as many runs as are asked for, on one frame::

    python tfgraph.py loss#pimlp-20260731-125632
    python tfgraph.py val/rmse#cpimlp-64x3-175W-20260730-142236 val/rmse#cpimlp-64x3-175W-tanh-20260812-193107 --ylog

Each argument is one ``TAG#RUN`` spec and every spec becomes one or more curves
on the same axes, which is the whole point -- the comparison this repo keeps
needing is "the same scalar across runs" or "several scalars within a run", and
TensorBoard's own UI will not put an arbitrary pair side by side and save it.

**The tag half** resolves in three steps against the tags the run actually logs:
an exact match wins first, then a bare group name is expanded to everything under
it (``loss`` -> ``loss/bc``, ``loss/data``, ... -- which is why the example above
draws eight curves), then anything containing ``*`` or ``?`` is matched as a
glob (``align/cos_*``). A tag that resolves to nothing lists what the run does
have rather than drawing an empty frame.

**The run half** is a directory under ``runs/``: its exact name, a unique prefix
of it, or a glob. The hparams subdirectory each run carries is not read -- only
the event file in the run directory itself -- so ``hparam/val_rmse`` never turns
up among the tags and never collides with ``val/rmse``.

Numbers that were never logged at all go in as ``@LABEL#VALUES``, which draws
what is typed after the ``#`` and reads no run::

    python tfgraph.py "@baseline#1.2,0.9,0.7" "@ours#1.1,0.6,0.4"
    python tfgraph.py "@ours#0:1.2 10:0.9 20:0.7"

Bare values land on x = 0, 1, 2, ...; ``X:Y`` pairs place themselves, and one
spec has to pick one form or the other. The label is what the legend shows and
may be left out (``@#1.2,0.9,0.7``). An inline series carries no clock, so it
keeps the x it was given whatever ``--xaxis`` says, and it shares the axes with
any ``TAG#RUN`` spec beside it -- which is the point: a logged curve and a
number read off a paper end up on one frame.

``--run`` supplies a default for specs written without a ``#``, so a handful of
tags from one run needs the run named once::

    python tfgraph.py loss/data loss/pde align/cos_data_pde --run pimlp-20260731-125632

Everything the axes can be told is a flag: ranges and scales on both axes, a
second y axis for series whose units do not match the rest, smoothing, labels,
the legend's position and shape, colours, line styles and widths, the output
size in pixels, fonts, grid, reference lines. ``--list RUN`` prints a run's tags
and exits.

Series are drawn in the order given, and colour and line style advance together
so colour is never the only thing separating two curves.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from utils import DEFAULT_LOG_DIR, resolve_figure_path

# The palette of `alignment.py`, in the same order, so a curve drawn by both
# tools comes out the same colour. Style advances with colour rather than
# cycling on its own, which keeps the pairing stable however many series there
# are.
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#e87ba4",
                  "#008300", "#4a3aa7")
SERIES_STYLES = ("-", "--", ":", "-.", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 1)))
GRID_COLOUR = "#9a9993"
INK_SECONDARY = "#52514e"

# --size is in pixels, but matplotlib measures a canvas in inches and text in
# points, so one of the two has to be pinned to convert between them. This is
# that constant: it never reaches the command line, and all it decides is how
# large the default 9.5 pt label is against a pixel -- 9.5 pt at 140 dpi is
# 18 px tall. Change the ratio with --font-size and --linewidth, not here.
FIGURE_DPI = 140

# The order --spines takes its four widths in, which is the order the sides get
# named when you point at them: left, right, top, bottom.
SPINE_ORDER = ("left", "right", "top", "bottom")

LEGEND_LOCATIONS = (
    "best", "upper right", "upper left", "lower left", "lower right", "right",
    "center left", "center right", "lower center", "upper center", "center",
)


@dataclass
class Series:
    """One curve: where it came from, and the arrays to draw."""

    tag: str
    run: str
    step: np.ndarray
    value: np.ndarray
    wall_time: np.ndarray
    inline: bool = False

    def x(self, axis: str) -> np.ndarray:
        """The x array for ``--xaxis``: the logged step, or wall-clock time.

        An inline series has no clock behind it, only the x it was typed with,
        so it keeps that x rather than reporting a wall time of zero.
        """
        if self.inline or axis == "step":
            return self.step
        if axis == "relative":
            return (self.wall_time - self.wall_time[0]) / 60.0
        return self.wall_time


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

_ACCUMULATORS: dict[Path, EventAccumulator] = {}


def accumulator(run: Path) -> EventAccumulator:
    """The loaded events of ``run``, read once however many specs name it.

    ``size_guidance={"scalars": 0}`` is what stops TensorBoard subsampling the
    series to its default cap -- a silently thinned curve is worse than a slow
    one, and this is the same guard ``alignment.py`` uses.
    """
    key = run.resolve()
    if key not in _ACCUMULATORS:
        loaded = EventAccumulator(str(run), size_guidance={"scalars": 0})
        loaded.Reload()
        _ACCUMULATORS[key] = loaded
    return _ACCUMULATORS[key]


def resolve_run(name: str, runs_dir: Path) -> Path:
    """``runs_dir/name``, or the one run whose name it is a prefix or glob of."""
    if Path(name).is_dir():
        return Path(name)
    candidate = runs_dir / name
    if candidate.is_dir():
        return candidate

    pattern = name if any(c in name for c in "*?") else name + "*"
    matches = sorted(p for p in runs_dir.glob(pattern) if p.is_dir())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit("no run matching %r under %s" % (name, runs_dir))
    listed = "\n  ".join(p.name for p in matches[:12])
    raise SystemExit(
        "%r matches %d runs; name one of them:\n  %s%s"
        % (name, len(matches), listed, "\n  ..." if len(matches) > 12 else "")
    )


def expand_tag(pattern: str, tags: list[str], run: str) -> list[str]:
    """Every tag ``pattern`` names: itself, the group under it, or its glob."""
    if pattern in tags:
        return [pattern]

    if any(c in pattern for c in "*?"):
        matched = sorted(t for t in tags if fnmatch.fnmatchcase(t, pattern))
    else:
        # A bare group name: `loss` is not a tag, `loss/total` is.
        prefix = pattern.rstrip("/") + "/"
        matched = sorted(t for t in tags if t.startswith(prefix))

    if not matched:
        listed = "\n  ".join(tags)
        raise SystemExit(
            "%s logs no scalar matching %r. It has:\n  %s" % (run, pattern, listed)
        )
    return matched


def parse_inline(spec: str, ordinal: int) -> Series:
    """One ``@LABEL#VALUES`` spec: numbers typed at the prompt, as a curve.

    The values are one shell word split on commas or spaces, so ``1.2,0.9,0.7``
    and ``"1.2 0.9 0.7"`` are the same three points. A token is either a bare
    ``Y``, which lands at x = 0, 1, 2, ..., or an ``X:Y`` pair that places
    itself; a spec has to pick one form, since half-placed points would leave
    the rest to be guessed at. Order is kept as typed -- nothing is sorted
    behind your back.
    """
    label, separator, values = spec[1:].partition("#")
    tokens = _split_tokens(values) if separator else []
    if not tokens:
        raise SystemExit(
            "%r gives no values: write @LABEL#Y,Y,Y or @LABEL#\"X:Y X:Y\"" % spec
        )

    placed = [":" in token for token in tokens]
    if any(placed) and not all(placed):
        raise SystemExit(
            "%r mixes bare values with X:Y pairs; give every point an x, or none"
            % spec
        )

    try:
        if all(placed):
            pairs = [token.split(":", 1) for token in tokens]
            x = np.array([float(left) for left, _ in pairs])
            y = np.array([float(right) for _, right in pairs])
        else:
            y = np.array([float(token) for token in tokens])
            x = np.arange(len(y), dtype=float)
    except ValueError as error:
        raise SystemExit("%r: %s" % (spec, error))

    return Series(tag=label or "data-%d" % ordinal, run="inline",
                  step=x, value=y, wall_time=x, inline=True)


def load(specs: list[str], runs_dir: Path, default_run: str | None) -> list[Series]:
    """Turn ``TAG#RUN`` and ``@LABEL#VALUES`` specs into curves, in the order given."""
    series: list[Series] = []
    inline_count = 0
    for spec in specs:
        if spec.startswith("@"):
            inline_count += 1
            series.append(parse_inline(spec, inline_count))
            continue

        tag_part, separator, run_part = spec.partition("#")
        if not separator:
            if default_run is None:
                raise SystemExit(
                    "%r names no run: write TAG#RUN, or pass --run to set a "
                    "default for every spec that omits it" % spec
                )
            run_part = default_run
        if not tag_part:
            raise SystemExit("%r names no tag" % spec)

        run = resolve_run(run_part, runs_dir)
        loaded = accumulator(run)
        tags = sorted(loaded.Tags()["scalars"])
        for tag in expand_tag(tag_part, tags, run.name):
            events = loaded.Scalars(tag)
            series.append(Series(
                tag=tag,
                run=run.name,
                step=np.array([e.step for e in events]),
                value=np.array([e.value for e in events]),
                wall_time=np.array([e.wall_time for e in events]),
            ))
    return series


# ---------------------------------------------------------------------------
# Shaping
# ---------------------------------------------------------------------------

def clip_to(series: Series, xaxis: str, bounds: tuple) -> Series:
    """``series`` with the points outside ``bounds`` dropped.

    Dropped rather than merely hidden behind ``set_xlim`` so that the y axis
    autoscales to what is on screen, and so a rolling window is taken over the
    visible span instead of being dragged by data outside it. ``--no-clip``
    keeps every point and only moves the limits.
    """
    lower, upper = bounds
    x = series.x(xaxis)
    keep = np.ones(len(x), dtype=bool)
    if lower is not None:
        keep &= x >= lower
    if upper is not None:
        keep &= x <= upper
    if not keep.any():
        raise SystemExit(
            "%s#%s has no points in the requested x range" % (series.tag, series.run)
        )
    return Series(series.tag, series.run, series.step[keep], series.value[keep],
                  series.wall_time[keep], series.inline)


def _rolling(value: np.ndarray, window: int, kind: str) -> np.ndarray:
    """Centred rolling median or mean, edges kept by shrinking the window.

    Centred, so unlike either exponential filter below it introduces no lag: a
    step in the data stays where it happened. A median rather than a mean for
    the reason ``alignment.py`` uses one -- on the noisy series here the spikes
    are the noise, and a mean chases them.
    """
    half = window // 2
    reduce = np.median if kind == "median" else np.mean
    return np.array([
        reduce(value[max(0, i - half): i + half + 1]) for i in range(len(value))
    ])


def _exponential(value: np.ndarray, weight: float, debias: bool) -> np.ndarray:
    """``s = w*s + (1-w)*x`` down the series, optionally de-biased at the start.

    Both variants are one-sided: each point is a verdict on the past alone, so
    the curve lags the data by roughly ``1/(1-w)`` samples. That lag is the
    price of the shape TensorBoard users recognise.

    ``debias`` is the difference between the two. TensorBoard seeds the
    recursion at 0 and then divides by ``1 - w^n``, which cancels the pull of
    that zero exactly; the result is the weighted mean of everything seen so
    far, and it starts at ``x[0]`` rather than climbing out of nothing. Without
    it the recursion has to be seeded with ``x[0]`` instead, which is the
    textbook form. The two agree at the first sample, differ over the next
    ``1/(1-w)`` or so, and converge after that.
    """
    smoothed = np.empty(len(value), dtype=float)
    running = 0.0 if debias else float(value[0])
    for index, point in enumerate(value):
        running = running * weight + (1.0 - weight) * point
        if debias:
            smoothed[index] = running / (1.0 - weight ** (index + 1))
        else:
            smoothed[index] = running
    return smoothed


def fill_window(args, length: int) -> int:
    """The width, in samples, the ``--fill-area`` bands take their quantiles over.

    ``--fill-window 0`` asks for a width to be chosen. A rolling ``--smooth``
    already names one, and matching it is what makes the band mean "the spread
    the smoother averaged away". The exponential filters name no window at all,
    so there the width comes from the series: a hundredth of it, which puts
    ~100 bins across the axis, floored at 9 so a short run still has something
    to take a quantile of.
    """
    if args.fill_window > 0:
        window = args.fill_window
    elif args.smooth_kind not in ("ema", "tensorboard") and args.smooth > 1:
        window = args.smooth
    else:
        window = max(9, length // 100)
    # Centred, so an odd width keeps the band aligned with the curve it wraps.
    return window + 1 - window % 2


def rolling_quantiles(
    value: np.ndarray, window: int, quantiles: Sequence[float]
) -> np.ndarray:
    """``[len(quantiles), len(value)]`` of centred rolling quantiles.

    The window shrinks at the two edges rather than being padded, exactly as
    :func:`_rolling` handles them, so the band ends where the data ends instead
    of running flat off the side.

    ``quantiles`` are fractions in [0, 1]. They are computed together because
    ``np.quantile`` sorts the window once for all of them, and a band needs at
    least four of them.
    """
    half = window // 2
    return np.array([
        np.quantile(value[max(0, i - half): i + half + 1], quantiles)
        for i in range(len(value))
    ]).T


def band_edges(coverages: Sequence[float]) -> list[tuple[float, float]]:
    """``--fill-quantiles`` as ``(lower, upper)`` fractions, widest band first.

    A coverage of 80 is the central 80% of the window, so the band runs from the
    10th to the 90th percentile and the tails outside it are simply not drawn.
    That is the whole point of the option: the raw underlay it replaces draws
    every last outlier, and on a plate of five series those tails overlap into
    an even grey that hides the curves it was meant to qualify.

    Sorted widest first so the pale outer band is painted before the darker
    inner one lands on top of it.
    """
    edges = []
    for coverage in sorted(coverages, reverse=True):
        margin = (1.0 - coverage / 100.0) / 2.0
        edges.append((margin, 1.0 - margin))
    return edges


def smooth(value: np.ndarray, kind: str, window: int, weight: float) -> np.ndarray:
    """Dispatch to the filter ``--smooth-kind`` names, or return the raw series."""
    if kind in ("ema", "tensorboard"):
        if weight <= 0.0:
            return value
        return _exponential(value, weight, debias=kind == "tensorboard")
    if window <= 1:
        return value
    return _rolling(value, window, kind)


def smoothing_active(args) -> bool:
    """Whether anything is being smoothed, which decides the faint raw underlay.

    The two families are switched on by different knobs -- a window in samples
    for the rolling filters, a weight for the exponential ones -- so asking
    ``args.smooth > 1`` is no longer the question.
    """
    if args.smooth_kind in ("ema", "tensorboard"):
        return args.smooth_weight > 0.0
    return args.smooth > 1


def label_for(series: Series, template: str | None, many_runs: bool, many_tags: bool) -> str:
    """The legend entry: by default only what actually varies across the series."""
    if template is not None:
        return template.format(
            tag=series.tag,
            run=series.run,
            stem=series.tag.split("/")[-1],
            group=series.tag.split("/")[0],
            model=series.run.split("-")[0],
        )
    if series.inline:
        # There is no run to name and no tag to disambiguate: the label it was
        # typed with is the whole of what identifies it.
        return series.tag
    if many_runs and many_tags:
        return "%s - %s" % (series.tag, series.run)
    if many_runs:
        return series.run
    return series.tag


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw(series: list[Series], args: argparse.Namespace) -> Figure:
    """One frame, every series on it, nothing rescaled that was not asked for."""
    plt.rcParams.update({"font.size": args.font_size})
    if args.font_family:
        # A minus sign is drawn from the maths font, and most CJK families have
        # no glyph for U+2212; ASCII hyphen keeps negative ticks readable.
        plt.rcParams.update({"font.family": args.font_family, "axes.unicode_minus": False})

    width, height = (value / FIGURE_DPI for value in args.size)
    figure, axis = plt.subplots(figsize=(width, height))
    right = axis.twinx() if args.right else None
    if right is not None:
        # The grid belongs to one axes or it is drawn twice, offset.
        right.grid(False)

    many_runs = len(set(s.run for s in series)) > 1
    many_tags = len(set(s.tag for s in series)) > 1
    colours = args.colors or SERIES_COLOURS
    styles = args.styles or SERIES_STYLES
    right_slots = set(index - 1 for index in args.right)

    for index, item in enumerate(series):
        target = right if index in right_slots else axis
        colour = colours[index % len(colours)]
        style = styles[index % len(styles)]
        if args.labels and index < len(args.labels):
            label = args.labels[index]
        else:
            label = label_for(item, args.label_format, many_runs, many_tags)
        if index in right_slots:
            label = label + " (right)"

        x, y = item.x(args.xaxis), item.value
        smoothed = smooth(y, args.smooth_kind, args.smooth, args.smooth_weight)
        if args.fill_area:
            # The spread the smoother averaged away, as nested bands rather than
            # as the raw line: same information, minus the tails that turn a
            # multi-series plate grey. Widest band first, so the darker inner
            # one lands on top of the paler outer one.
            edges = band_edges(args.fill_quantiles)
            flat = [q for pair in edges for q in pair]
            levels = rolling_quantiles(y, fill_window(args, len(y)), flat)
            for band, _ in enumerate(edges):
                lower, upper = levels[2 * band], levels[2 * band + 1]
                target.fill_between(
                    x, lower, upper, color=colour, linewidth=0.0,
                    # The inner bands are drawn over the outer ones, so their
                    # alphas compound; each one is asked for the same increment.
                    alpha=args.fill_alpha,
                )
        elif smoothing_active(args) and not args.no_raw:
            # Raw underneath at low opacity, so smoothing never hides a spike.
            target.plot(x, y, "-", color=colour, linewidth=args.raw_linewidth,
                        alpha=args.raw_alpha)
        target.plot(
            x, smoothed,
            linestyle=style, color=colour, linewidth=args.linewidth,
            alpha=args.alpha, marker=args.marker, markersize=args.markersize,
            label=label,
        )

    _apply_axis(axis, args.xscale, args.yscale, args.xrange, args.yrange)
    _apply_ticks(axis, args)
    _apply_spines(axis, args.spines)
    if right is not None:
        _apply_axis(right, None, args.right_yscale, None, args.right_yrange)
        _apply_ticks(right, args, x=False)
        # A twin carries its own four spines drawn over the originals, so both
        # have to be told or the frame comes out at two thicknesses.
        _apply_spines(right, args.spines)
        right.set_ylabel(args.right_ylabel or "", color=INK_SECONDARY)

    axis.set_xlabel(args.xlabel if args.xlabel is not None else _default_xlabel(args.xaxis))
    axis.set_ylabel(args.ylabel if args.ylabel is not None else _default_ylabel(series))
    if args.grid:
        axis.grid(True, which="both", linewidth=args.grid_linewidth,
                  alpha=args.grid_alpha, color=GRID_COLOUR)
        axis.set_axisbelow(True)

    for y in args.hline:
        axis.axhline(y, color=INK_SECONDARY, linewidth=args.rule_linewidth,
                     linestyle=":", alpha=0.7)
    for x in args.vline:
        axis.axvline(x, color=INK_SECONDARY, linewidth=args.rule_linewidth,
                     linestyle=":", alpha=0.7)

    _apply_legend(axis, right, args)

    title = args.title if args.title is not None else _default_title(series)
    # Set before the layout pass, which is what makes it reserve the room, and
    # moved into place after it -- see below.
    suptitle = figure.suptitle(title, fontsize=args.font_size + 1.5) if title else None
    if args.tight:
        # `tight_layout` fits the labels inside a canvas of fixed size, which is
        # what keeps --size exact. It knows nothing about a legend anchored
        # outside the axes, though, so that room is reserved by hand -- the
        # alternative, cropping at save time, would silently resize the output.
        reserved = {"right": (0.0, 0.0, 0.78, 1.0),
                    "bottom": (0.0, 0.12, 1.0, 1.0)}.get(args.legend_outside)
        figure.tight_layout(rect=reserved) if reserved else figure.tight_layout()

    if suptitle is not None:
        # `suptitle` pins itself near the top of the canvas whatever the layout
        # does, so the gap it leaves is whatever is left over -- 12.3 pt at the
        # default size. Re-anchoring it to the top of the axes after the layout
        # pass turns that leftover into a number worth having a flag for.
        top = max(axes.get_position().y1 for axes in figure.axes)
        suptitle.set_verticalalignment("bottom")
        suptitle.set_y(top + args.title_pad / 72.0 / figure.get_figheight())
    return figure


def _apply_axis(axis, xscale, yscale, xrange_, yrange_) -> None:
    if xscale:
        axis.set_xscale(xscale)
    if yscale:
        axis.set_yscale(yscale)
    if xrange_:
        axis.set_xlim(left=xrange_[0], right=xrange_[1])
    if yrange_:
        axis.set_ylim(bottom=yrange_[0], top=yrange_[1])


def _si_tick(value, _position=None) -> str:
    """40000 -> "40k", so an iteration axis reads at a glance.

    Only whole thousands and millions are folded; anything smaller is left as
    it was written, and a remainder keeps one decimal (1500 -> "1.5k") rather
    than rounding two ticks onto the same label.
    """
    for scale, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            scaled = value / scale
            text = "%.0f" % scaled if abs(scaled - round(scaled)) < 1e-9 else "%.1f" % scaled
            return text + suffix
    return "%g" % value


def _apply_ticks(axes, args, x: bool = True) -> None:
    """How many tick numbers there are, how far apart, and how they are drawn.

    ``--?tick-step`` puts one every S data units; ``--?ticks`` asks for at most
    N of them and lets matplotlib choose the spacing. A fixed step is
    meaningless on a log axis -- the decades are not evenly spaced -- so it is
    refused there rather than quietly drawing something wrong.
    """
    wanted = []
    if x:
        wanted.append((axes.xaxis, args.xtick_step, args.xticks, axes.get_xscale(), "x"))
    wanted.append((axes.yaxis, args.ytick_step, args.yticks, axes.get_yscale(), "y"))

    for target, step, count, scale, name in wanted:
        if step is not None:
            if scale != "linear":
                print("[warn] --%stick-step ignored: the %s axis is %s" % (name, name, scale))
            else:
                target.set_major_locator(MultipleLocator(step))
        elif count is not None:
            target.set_major_locator(MaxNLocator(count))

    if x and args.xtick_si:
        axes.xaxis.set_major_formatter(FuncFormatter(_si_tick))

    keywords = {name: value for name, value in (
        ("labelsize", args.tick_labelsize), ("pad", args.tick_pad),
        ("length", args.tick_length), ("width", args.tick_width),
    ) if value is not None}
    if keywords:
        axes.tick_params(axis="both", **keywords)


def _apply_spines(axes, widths) -> None:
    """Frame thickness per side in points, ordered left right top bottom.

    A width of 0 takes that side away rather than drawing a zero-width line,
    which some backends still put on the page as a hairline. One value sets all
    four sides.
    """
    if not widths:
        return
    if len(widths) == 1:
        widths = list(widths) * 4
    for side, width in zip(SPINE_ORDER, widths):
        spine = axes.spines[side]
        spine.set_visible(width > 0)
        spine.set_linewidth(width)


def _apply_legend(axis, right, args) -> None:
    if args.no_legend:
        return
    handles, labels = axis.get_legend_handles_labels()
    if right is not None:
        extra_handles, extra_labels = right.get_legend_handles_labels()
        handles, labels = handles + extra_handles, labels + extra_labels
    if not handles:
        return

    keywords = dict(fontsize=args.legend_fontsize, ncol=args.legend_ncol,
                    framealpha=args.legend_framealpha, title=args.legend_title)
    keywords.update({name: value for name, value in (
        ("labelspacing", args.legend_labelspacing),
        ("handlelength", args.legend_handlelength),
        ("handletextpad", args.legend_handletextpad),
        ("columnspacing", args.legend_columnspacing),
        ("borderpad", args.legend_borderpad),
        ("borderaxespad", args.legend_borderaxespad),
    ) if value is not None})

    if args.legend_outside == "right":
        # Parked outside, the frame sits against the axes unless told otherwise.
        keywords.setdefault("borderaxespad", 0.0)
        axis.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                    **keywords)
    elif args.legend_outside == "bottom":
        keywords.setdefault("borderaxespad", 0.0)
        axis.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                    **keywords)
    else:
        axis.legend(handles, labels, loc=args.legend_loc, **keywords)


def _default_xlabel(xaxis: str) -> str:
    return {"step": "iteration",
            "relative": "minutes since the run started",
            "walltime": "wall clock (unix seconds)"}[xaxis]


def _default_ylabel(series: list[Series]) -> str:
    tags = set(s.tag for s in series)
    return tags.pop() if len(tags) == 1 else "value"


def _default_title(series: list[Series]) -> str:
    runs = sorted(set(s.run for s in series))
    tags = sorted(set(s.tag for s in series))
    left = ", ".join(tags[:3]) + (", ..." if len(tags) > 3 else "")
    return "%s -- %s" % (left, runs[0] if len(runs) == 1 else "%d runs" % len(runs))


def _slug(series: list[Series]) -> str:
    tags = sorted(set(s.tag.replace("/", "-") for s in series))
    runs = sorted(set(s.run for s in series))
    head = "+".join(tags[:3]) + ("+more" if len(tags) > 3 else "")
    return "%s_%s" % (head, runs[0] if len(runs) == 1 else "%druns" % len(runs))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _bound(text: str):
    """A range endpoint: a number, or ``none`` for "leave this end alone"."""
    if text.lower() in ("none", "_", "-"):
        return None
    return float(text)


def _split_tokens(text: str) -> list[str]:
    """Split one CLI token that is carrying several values, on commas or spaces.

    ``--colors "#895BAF #F1B45D"`` and ``--colors "#895BAF,#F1B45D"`` are both
    one shell word holding two values, and quoting a list like that is the
    natural mistake to make -- more so here, where the symbol line styles have
    to be quoted and attached with ``=`` to get past argparse at all.
    """
    return [part for part in re.split(r"[,\s]+", text.strip()) if part]


def _dash(text: str) -> list:
    """One ``--styles`` entry, which may expand to several.

    matplotlib names its four line styles with characters argparse reads as
    option prefixes, so ``--styles - -- : -.`` cannot be written directly --
    ``--`` ends the options and ``-.`` looks like one. Two ways round it: the
    word forms (``solid dashed dotted dashdot``), or the symbols as one string
    attached with ``=`` (``--styles="-,--,:,-."``), which argparse hands over
    without looking inside.

    A token holding only numbers is a custom dash pattern instead -- on and off
    lengths in points, so ``3,1,1,1`` is the dash-dot of slot 5 of the default
    palette. A style name is never a number, so the two never collide.
    """
    parts = _split_tokens(text)
    if len(parts) == 1:
        return [text]
    try:
        return [(0, tuple(float(part) for part in parts))]
    except ValueError:
        return parts


def _colour(text: str) -> list[str]:
    """One ``--colors`` entry, which may expand to several.

    ``is_color_like`` is asked first and settles the only genuine ambiguity:
    a few named colours carry a space (``xkcd:sky blue``), so a token that is
    already a colour is never split.
    """
    if is_color_like(text):
        return [text]
    parts = _split_tokens(text)
    unknown = [part for part in parts if not is_color_like(part)]
    if unknown or len(parts) < 2:
        raise argparse.ArgumentTypeError(
            "%r is not a colour matplotlib knows" % (unknown[0] if unknown else text)
        )
    return parts


LEGEND_FLAGS = (
    "legend_loc", "legend_outside", "legend_ncol", "legend_fontsize",
    "legend_framealpha", "legend_title", "legend_labelspacing",
    "legend_handlelength", "legend_handletextpad", "legend_columnspacing",
    "legend_borderpad", "legend_borderaxespad",
)

def _flag(dest: str) -> str:
    """``legend_ncol`` back to the ``--legend-ncol`` the user typed."""
    return "--" + dest.replace("_", "-")


def _warn_ignored(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Say so when a flag was given that the other flags leave nothing to do.

    Silently ignoring half a command is the failure mode worth catching here:
    the figure comes out looking plausible and nothing says which knob did not
    reach it. These are all no-ops rather than errors -- the request is
    contradictory, not invalid -- so they print and carry on.

    "Given" means differing from the parser default, so passing a flag its own
    default value is not reported. Nothing is being ignored in that case that
    was not already going to be.
    """
    def given(dest: str) -> bool:
        return getattr(args, dest) != parser.get_default(dest)

    def listed(dests) -> str:
        return ", ".join(_flag(dest) for dest in dests if given(dest))

    notes = []

    exponential = args.smooth_kind in ("ema", "tensorboard")
    if exponential and given("smooth"):
        notes.append(
            "--smooth sizes a rolling window, and --smooth-kind %s is an "
            "exponential filter -- its strength is --smooth-weight" % args.smooth_kind
        )
    if not exponential and given("smooth_weight"):
        notes.append(
            "--smooth-weight sets an exponential carry-over, and --smooth-kind %s "
            "is a rolling window -- its width is --smooth" % args.smooth_kind
        )
    if not smoothing_active(args) and not args.fill_area:
        stale = listed(("raw_alpha", "raw_linewidth", "no_raw"))
        if stale:
            notes.append(
                "%s only affects the faint raw line drawn beneath a smoothed "
                "curve, and nothing is being smoothed" % stale
            )
    if args.fill_area:
        stale = listed(("raw_alpha", "raw_linewidth", "no_raw"))
        if stale:
            notes.append(
                "%s sizes the raw line, and --fill-area draws the bands in its "
                "place" % stale
            )
    else:
        stale = listed(("fill_quantiles", "fill_window", "fill_alpha"))
        if stale:
            notes.append("%s needs --fill-area" % stale)

    if not args.right:
        stale = listed(("right_ylabel", "right_yrange", "right_yscale"))
        if stale:
            notes.append("%s needs --right to put a series on that axis" % stale)

    if args.no_legend:
        stale = listed(LEGEND_FLAGS)
        if stale:
            notes.append("%s cannot show with --no-legend" % stale)
    elif args.legend_ncol == 1 and given("legend_columnspacing"):
        notes.append("--legend-columnspacing is the gap between legend columns, "
                     "and there is one column; --legend-ncol sets how many")

    if given("xaxis") and any(spec.startswith("@") for spec in args.spec):
        notes.append(
            "--xaxis %s reads a clock the events carry, and an inline @ series "
            "carries none -- it keeps the x it was given" % args.xaxis
        )

    if args.title == "" and given("title_pad"):
        notes.append("--title-pad positions a title, and --title is empty")

    for note in notes:
        print("[warn] %s" % note)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tfgraph.py",
        description=__doc__.split("\n")[0],
        epilog="TAG#RUN, e.g. loss#pimlp-20260731-125632 or val/rmse#cpimlp-64x3-175W-tanh; "
               "or @LABEL#VALUES, e.g. \"@ours#1.2,0.9,0.7\" or \"@ours#0:1.2 10:0.9\"",
    )

    data = parser.add_argument_group("data")
    data.add_argument("spec", nargs="*", metavar="TAG#RUN",
                      help="scalar to draw; TAG is an exact tag, a group name "
                           "(loss -> every loss/*), or a glob (align/cos_*). "
                           "@LABEL#1.2,0.9,0.7 draws numbers typed here instead, "
                           "and @LABEL#\"0:1.2 10:0.9\" places them on an x of "
                           "their own")
    data.add_argument("--run", default=None,
                      help="run used by any spec written without #RUN")
    data.add_argument("--runs-dir", type=Path, default=DEFAULT_LOG_DIR,
                      help="where run directories live (default: runs/)")
    data.add_argument("--list", metavar="RUN", default=None,
                      help="print the scalars RUN logs, and exit")
    data.add_argument("-xaxis", "--xaxis", choices=("step", "relative", "walltime"),
                      default="step", help="x quantity (default: the logged step)")

    limits = parser.add_argument_group("ranges and scales")
    limits.add_argument("-xrange", "--xrange", nargs=2, type=_bound,
                        metavar=("MIN", "MAX"), default=None,
                        help="x limits; either end may be `none` to leave it free")
    limits.add_argument("-yrange", "--yrange", nargs=2, type=_bound,
                        metavar=("MIN", "MAX"), default=None, help="y limits")
    limits.add_argument("-xscale", "--xscale", choices=("linear", "log", "symlog"),
                        default=None)
    limits.add_argument("-yscale", "--yscale", choices=("linear", "log", "symlog"),
                        default=None)
    limits.add_argument("--xlog", action="store_const", const="log", dest="xscale",
                        help="shorthand for --xscale log")
    limits.add_argument("--ylog", action="store_const", const="log", dest="yscale",
                        help="shorthand for --yscale log")
    limits.add_argument("--no-clip", action="store_false", dest="clip",
                        help="only move the x limits instead of dropping the points "
                             "outside them; y then autoscales to data off screen")

    twin = parser.add_argument_group("second y axis")
    twin.add_argument("--right", type=int, nargs="+", default=[], metavar="N",
                      help="1-based indices of the series to draw against a "
                           "right-hand axis, for units that share no scale")
    twin.add_argument("--right-ylabel", default=None)
    twin.add_argument("--right-yrange", nargs=2, type=_bound, metavar=("MIN", "MAX"),
                      default=None)
    twin.add_argument("--right-yscale", choices=("linear", "log", "symlog"), default=None)

    smoothing = parser.add_argument_group("smoothing")
    smoothing.add_argument("--smooth", type=int, default=1, metavar="N",
                           help="centred rolling window in samples; 1 disables it. "
                                "Used by --smooth-kind median and mean")
    smoothing.add_argument("--smooth-weight", type=float, default=0.6, metavar="W",
                           help="carry-over weight in [0, 1) for --smooth-kind ema "
                                "and tensorboard; 0 disables them. 0.6 is the "
                                "TensorBoard slider default")
    smoothing.add_argument("--smooth-kind",
                           choices=("median", "mean", "ema", "tensorboard"),
                           default="median",
                           help="median/mean are centred rolling windows sized by "
                                "--smooth and add no lag; ema and tensorboard are "
                                "one-sided exponential filters weighted by "
                                "--smooth-weight, and lag. tensorboard is the "
                                "de-biased form its own UI draws")
    smoothing.add_argument("--no-raw", action="store_true",
                           help="drop the faint unsmoothed line drawn underneath")
    smoothing.add_argument("--fill-area", action="store_true",
                           help="show the spread the smoother removed as shaded bands "
                                "around the curve instead of as the raw line. The raw "
                                "line draws every outlier, and on a plate of several "
                                "series those tails overlap into an even grey; a band "
                                "cut at a quantile does not")
    smoothing.add_argument("--fill-quantiles", type=float, nargs="+", default=[50.0, 80.0],
                           metavar="PCT",
                           help="central coverage of each --fill-area band, in percent. "
                                "80 runs from the 10th to the 90th percentile of the "
                                "window and drops the two 10%% tails. Give as many as "
                                "there are bands (default: the central 50%% and 80%%)")
    smoothing.add_argument("--fill-window", type=int, default=0, metavar="N",
                           help="samples each --fill-area quantile is taken over; "
                                "0 matches a rolling --smooth, else a hundredth of "
                                "the series")
    smoothing.add_argument("--fill-alpha", type=float, default=0.15, metavar="A",
                           help="opacity of one --fill-area band; nested bands "
                                "compound, so the innermost is the most opaque")
    smoothing.add_argument("--raw-alpha", type=float, default=0.16)
    smoothing.add_argument("--raw-linewidth", type=float, default=0.7, metavar="POINTS",
                           help="thickness of that faint raw line")

    text = parser.add_argument_group("labels")
    text.add_argument("--title", default=None,
                      help="figure title; pass an empty string to drop it")
    text.add_argument("--xlabel", default=None)
    text.add_argument("--ylabel", default=None)
    text.add_argument("--labels", nargs="+", default=None,
                      help="explicit legend entries, one per series in order")
    text.add_argument("--label-format", default=None, metavar="TEMPLATE",
                      help="legend template over {tag} {run} {stem} {group} {model}")
    text.add_argument("--title-pad", type=float, default=12.0, metavar="POINTS",
                      help="gap between the title and the top of the axes, in "
                           "points. The room above the axes is fixed by the "
                           "layout pass, so a pad far above the default needs a "
                           "taller --size or the title runs off the canvas")
    text.add_argument("--font-size", type=float, default=9.5)
    text.add_argument("--font-family", default=None, metavar="NAME",
                      help="font family; matplotlib's default carries no Hangul, "
                           "so a Korean title needs e.g. --font-family 'Malgun Gothic'")

    legend = parser.add_argument_group("legend")
    legend.add_argument("--legend-loc", choices=LEGEND_LOCATIONS, default="best")
    legend.add_argument("--legend-outside", choices=("none", "right", "bottom"),
                        default="none", help="park the legend outside the axes")
    legend.add_argument("--legend-ncol", type=int, default=1)
    legend.add_argument("--legend-fontsize", type=float, default=8.5)
    legend.add_argument("--legend-framealpha", type=float, default=0.9)
    legend.add_argument("--legend-title", default=None)
    legend.add_argument("--legend-labelspacing", type=float, default=None,
                        metavar="EM", help="vertical gap between entries, in font "
                                           "sizes (matplotlib default 0.5)")
    legend.add_argument("--legend-handlelength", type=float, default=None,
                        metavar="EM", help="length of the line sample (default 2.0)")
    legend.add_argument("--legend-handletextpad", type=float, default=None,
                        metavar="EM", help="gap between the sample and its text "
                                           "(default 0.8)")
    legend.add_argument("--legend-columnspacing", type=float, default=None,
                        metavar="EM", help="gap between columns when --legend-ncol "
                                           "is above 1 (default 2.0)")
    legend.add_argument("--legend-borderpad", type=float, default=None,
                        metavar="EM", help="padding inside the legend frame, "
                                           "between it and its entries (default 0.4)")
    legend.add_argument("--legend-borderaxespad", type=float, default=None,
                        metavar="EM", help="padding outside the legend frame, "
                                           "between it and the axes (default 0.5, "
                                           "or 0 when --legend-outside is set)")
    legend.add_argument("--no-legend", action="store_true")

    look = parser.add_argument_group("lines and figure")
    look.add_argument("--colors", nargs="+", default=None, type=_colour,
                      help="colour cycle, any matplotlib colour. Several may share "
                           "one quoted token, separated by commas or spaces")
    look.add_argument("--styles", nargs="+", default=None, type=_dash,
                      help="line style cycle: the word forms (solid dashed dotted "
                           "dashdot), or the symbols as one comma-separated string "
                           "attached with = , as in --styles=\"-,--,:,-.\" . "
                           "Comma-separated numbers are a custom dash pattern "
                           "instead: 3,1,1,1 is 3 on, 1 off, 1 on, 1 off")
    look.add_argument("--linewidth", type=float, default=1.9, metavar="POINTS",
                      help="thickness of the data curves")
    look.add_argument("--grid-linewidth", type=float, default=0.4, metavar="POINTS",
                      help="thickness of the grid")
    look.add_argument("--rule-linewidth", type=float, default=0.9, metavar="POINTS",
                      help="thickness of the --hline and --vline rules")
    look.add_argument("--alpha", type=float, default=1.0)
    look.add_argument("--marker", default=None)
    look.add_argument("--markersize", type=float, default=3.5)
    look.add_argument("--size", nargs=2, type=float, default=[1260, 700],
                      metavar=("W", "H"),
                      help="output size in pixels; the saved png is exactly this")
    look.add_argument("--no-grid", action="store_false", dest="grid")
    look.add_argument("--grid-alpha", type=float, default=0.22)
    look.add_argument("--no-tight", action="store_false", dest="tight",
                      help="skip the layout pass that fits labels inside the "
                           "canvas; the size is unaffected either way")
    look.add_argument("--hline", nargs="+", type=float, default=[], metavar="Y",
                      help="horizontal reference lines")
    look.add_argument("--vline", nargs="+", type=float, default=[], metavar="X",
                      help="vertical reference lines")
    look.add_argument("--mplstyle", default=None, help="a matplotlib style sheet")

    ticks = parser.add_argument_group("ticks and frame")
    ticks.add_argument("-xtick-step", "--xtick-step", type=float, default=None,
                       metavar="S",
                       help="one x tick every S data units (linear axes only)")
    ticks.add_argument("-ytick-step", "--ytick-step", type=float, default=None,
                       metavar="S",
                       help="one y tick every S data units (linear axes only)")
    ticks.add_argument("--xtick-si", action="store_true",
                       help="abbreviate the x tick numbers with SI suffixes "
                            "(10000 -> 10k)")
    ticks.add_argument("--xticks", type=int, default=None, metavar="N",
                       help="at most N x ticks, spacing chosen for you")
    ticks.add_argument("--yticks", type=int, default=None, metavar="N",
                       help="at most N y ticks")
    ticks.add_argument("--tick-labelsize", type=float, default=None,
                       help="size of the tick numbers")
    ticks.add_argument("--tick-pad", type=float, default=None, metavar="POINTS",
                       help="gap between a tick and its number")
    ticks.add_argument("--tick-length", type=float, default=None, metavar="POINTS")
    ticks.add_argument("--tick-width", type=float, default=None, metavar="POINTS")
    ticks.add_argument("--spines", nargs="+", type=float, default=None,
                       metavar=("LEFT", "RIGHT"),
                       help="frame thickness in points: one value for all four "
                            "sides, or four in the order left right top bottom. "
                            "0 removes that side")

    output = parser.add_argument_group("output")
    output.add_argument("--out", type=Path, default=None,
                        help="save path; a bare filename or omitting this lands "
                             "under figures/result/")
    output.add_argument("--show", action="store_true", help="open the figure too")
    output.add_argument("--no-save", action="store_true",
                        help="draw without writing a file")

    args = parser.parse_args(argv)
    # Both types return a list per token, so one quoted `"a,b"` and two separate
    # `a b` have to end up as the same flat cycle.
    if args.styles:
        args.styles = [style for group in args.styles for style in group]
    if args.colors:
        args.colors = [colour for group in args.colors for colour in group]
    if not 0.0 <= args.smooth_weight < 1.0:
        parser.error("--smooth-weight must be in [0, 1); got %g" % args.smooth_weight)
    for coverage in args.fill_quantiles:
        if not 0.0 < coverage <= 100.0:
            parser.error("--fill-quantiles are central coverages in percent, so each "
                         "must be in (0, 100]; got %g" % coverage)
    if args.spines is not None and len(args.spines) not in (1, 4):
        parser.error("--spines takes one width for all four sides, or four in the "
                     "order left right top bottom; got %d" % len(args.spines))
    if args.list is None and not args.spec:
        parser.error("give at least one TAG#RUN spec, or --list RUN")
    _warn_ignored(parser, args)
    if args.legend_outside != "none" and args.legend_loc != "best":
        parser.error("--legend-loc and --legend-outside set the same thing")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.list is not None:
        run = resolve_run(args.list, args.runs_dir)
        tags = sorted(accumulator(run).Tags()["scalars"])
        print("[tags] %s: %d" % (run.name, len(tags)))
        for tag in tags:
            print("    %s" % tag)
        return

    if args.mplstyle:
        plt.style.use(args.mplstyle)

    series = load(args.spec, args.runs_dir, args.run)
    if args.xrange and args.clip:
        series = [clip_to(s, args.xaxis, tuple(args.xrange)) for s in series]

    if args.labels and len(args.labels) > len(series):
        print("[warn] %d labels given for %d curves; the last %d are unused"
              % (len(args.labels), len(series), len(args.labels) - len(series)))

    for index, item in enumerate(series, start=1):
        x = item.x(args.xaxis)
        print("[load] %2d. %s#%s: %d points, x %g to %g, y %.4g to %.4g"
              % (index, item.tag, item.run, len(x), x[0], x[-1],
                 item.value.min(), item.value.max()))

    figure = draw(series, args)

    if not args.no_save:
        out = resolve_figure_path(args.out, "tfgraph", _slug(series), group="result")
        # No `bbox_inches="tight"`: it crops to the ink and would hand back a
        # png of some other size than the one asked for.
        figure.savefig(out, dpi=FIGURE_DPI)
        print("[save] %s" % out)
    if args.show:
        plt.show()
    plt.close(figure)


if __name__ == "__main__":
    main()
