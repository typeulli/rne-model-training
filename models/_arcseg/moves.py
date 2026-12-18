"""A toolpath of straight and constant-radius arc moves, and the segments SegNet reads it as.

A :class:`MovePath` is a chain of moves, each a straight line or an arc of constant
curvature, joined end to start. :func:`segments_at` cuts it into the segments a SegCell
reads, as :func:`models.sdon.segments.segments_at` cuts a polyline:

``STRAIGHT``  ``(x0, y0, cos, sin, travelled, speed, lit, 0)``
``ROTATION``  ``(x, y, cos_in, sin_in, cos_out, sin_out, 0, 0)``, zero time, no heat
``ARC``       ``(x0, y0, cos0, sin0, travelled, speed, lit, kappa * KAPPA_SCALE)``

``x0, y0, cos0, sin0`` the start and the heading there, ``kappa`` the signed curvature
(1/mm, positive turning left), the rest as a straight move's. Rows are 8 wide, the
straight and rotation rows zero-padded, so one table holds all three; a trained
SegCell reads only its own columns of the first 7.

A turn is put at a node as the polyline's decomposition puts it, except where the
join is tangent and an arc is on either side of it: there the heading does not
change, so nothing turns. Between two straight moves a turn is always put, as the
polyline's decomposition does, so a path of straight moves alone
(:meth:`MovePath.from_toolpath`) gives exactly its segments, padded.

The solver takes the path as a dense polyline (:meth:`MovePath.to_toolpath`): every
arc cut into chords of at most ``step_deg`` of turn, each chord's speed set so that
it takes the time its arc takes, so the node times are the arc's own.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .._pathdon import Toolpath
from ..sdon.segments import ROTATION, STRAIGHT, TIME_TOLERANCE, Normalisation

ARC = 2
MOTION_NAMES = {STRAIGHT: "straight", ROTATION: "rotation", ARC: "arc"}
# The straight move's 7 columns and the signed curvature.
THETA_WIDTH = 8
ARC_DIMS = 8
# mm: theta[7] = kappa * this, so |theta[7]| <= 1 down to a 1.5 mm radius.
KAPPA_SCALE = 1.5
# A join is tangent when the headings agree this closely.
TANGENT_TOLERANCE = 1e-9
# mm: how far a move may start from where the one before it ended.
JOIN_TOLERANCE = 1e-9


def arc_point(x0, y0, c, s, kappa: float, d):
    """``(x, y)`` after arc length ``d`` (mm) from ``(x0, y0)`` heading ``(c, s)`` at curvature ``kappa``."""
    d = np.asarray(d, dtype=float)
    if kappa == 0.0:
        return x0 + c * d, y0 + s * d
    phi = kappa * d
    forward = np.sin(phi) / kappa
    left = 2.0 * np.sin(0.5 * phi) ** 2 / kappa
    return x0 + c * forward - s * left, y0 + s * forward + c * left


def arc_heading(c, s, kappa: float, d):
    """``(cos, sin)`` of the heading after arc length ``d`` from heading ``(c, s)``."""
    if kappa == 0.0:
        return c, s
    phi = kappa * np.asarray(d, dtype=float)
    return c * np.cos(phi) - s * np.sin(phi), s * np.cos(phi) + c * np.sin(phi)


def snap(value: float) -> float:
    """``value`` with a rounding error off 0 or +-1 removed (headings along the axes stay exact)."""
    for exact in (0.0, 1.0, -1.0):
        if abs(value - exact) < 1e-12:
            return exact
    return float(value)


@dataclass
class Move:
    """One move: start ``(x0, y0)`` mm, unit heading ``(c, s)``, length mm, curvature 1/mm, speed mm/s."""

    x0: float
    y0: float
    c: float
    s: float
    length: float
    kappa: float
    speed: float
    on: bool

    @property
    def is_arc(self) -> bool:
        return self.kappa != 0.0

    def point(self, d):
        return arc_point(self.x0, self.y0, self.c, self.s, self.kappa, d)

    def heading(self, d):
        return arc_heading(self.c, self.s, self.kappa, d)

    @property
    def end(self) -> tuple[float, float]:
        x, y = self.point(self.length)
        return float(x), float(y)

    @property
    def end_heading(self) -> tuple[float, float]:
        c, s = self.heading(self.length)
        return float(c), float(s)


class MovePath:
    """A chain of :class:`Move`; ``t_nodes`` the time each starts, and the last ends."""

    def __init__(self, name: str, moves: list[Move], meta: dict | None = None,
                 t_nodes: np.ndarray | None = None) -> None:
        if not moves:
            raise ValueError(f"{name}: a path needs at least one move")
        for k in range(1, len(moves)):
            x, y = moves[k - 1].end
            if math.hypot(moves[k].x0 - x, moves[k].y0 - y) > JOIN_TOLERANCE:
                raise ValueError(f"{name}: move {k} starts at ({moves[k].x0}, {moves[k].y0}), "
                                 f"not where move {k - 1} ended ({x}, {y})")
        self.name, self.moves, self.meta = name, list(moves), dict(meta or {})
        self.on = np.array([m.on for m in moves], dtype=bool)
        self.speed = np.array([m.speed for m in moves], dtype=float)
        lengths = np.array([m.length for m in moves], dtype=float)
        self.t_nodes = (np.asarray(t_nodes, dtype=float) if t_nodes is not None
                        else np.concatenate([[0.0], np.cumsum(lengths / self.speed)]))

    @property
    def duration(self) -> float:
        return float(self.t_nodes[-1])

    def position(self, t: float) -> tuple[float, float, bool]:
        """``(x, y, firing)`` at time ``t``, held at the ends outside ``[0, duration]``, as a Toolpath's."""
        held = min(max(float(t), 0.0), self.duration)
        i = int(np.clip(np.searchsorted(self.t_nodes, held, side="right") - 1, 0, len(self.moves) - 1))
        move = self.moves[i]
        x, y = move.point(min(move.speed * (held - self.t_nodes[i]), move.length))
        tol = 1e-9 * max(self.duration, 1.0)
        return float(x), float(y), bool(move.on and -tol <= t <= self.duration + tol)

    def live(self, t: float) -> int | None:
        """The move in progress at ``t`` (strictly inside it, with the agent's tolerance), or None."""
        k = int(np.searchsorted(self.t_nodes, t - TIME_TOLERANCE, side="right")) - 1
        if k < 0 or k >= len(self.moves):
            return None
        if self.t_nodes[k + 1] <= t + TIME_TOLERANCE or self.t_nodes[k] >= t - TIME_TOLERANCE:
            return None
        return k

    # -- the solver's polyline ----------------------------------------------------

    def to_toolpath(self, step_deg: float = 5.0) -> Toolpath:
        """The path as a polyline: arcs cut into chords of at most ``step_deg`` of turn, timed as the arc."""
        nodes = [(self.moves[0].x0, self.moves[0].y0)]
        on, speed = [], []
        for move in self.moves:
            if not move.is_arc:
                nodes.append(move.end)
                on.append(move.on)
                speed.append(move.speed)
                continue
            turn = math.degrees(abs(move.kappa) * move.length)
            count = max(1, math.ceil(turn / step_deg - 1e-9))
            arc_step = move.length / count
            xs, ys = move.point(move.length * np.arange(1, count + 1) / count)
            for x, y in zip(xs, ys):
                chord = math.hypot(x - nodes[-1][0], y - nodes[-1][1])
                nodes.append((float(x), float(y)))
                on.append(move.on)
                # The chord takes the time its arc takes.
                speed.append(move.speed * chord / arc_step)
        return Toolpath(self.name, np.array(nodes), np.array(on), np.array(speed),
                        {**self.meta, "arc_polyline_step_deg": step_deg,
                         "note": "dense polyline of arcpath.json, each chord timed as its arc"})

    @classmethod
    def from_toolpath(cls, path: Toolpath) -> "MovePath":
        """A polyline as straight moves, its node times kept to the bit."""
        step = np.diff(path.nodes, axis=0)
        length = np.hypot(step[:, 0], step[:, 1])
        heading = step / length[:, None]
        moves = [Move(float(path.nodes[k, 0]), float(path.nodes[k, 1]), float(heading[k, 0]),
                      float(heading[k, 1]), float(length[k]), 0.0, float(path.speed[k]),
                      bool(path.on[k])) for k in range(len(path.on))]
        # Each straight move's end is its next node, which the join check reads back.
        mp = cls.__new__(cls)
        mp.name, mp.moves, mp.meta = path.name, moves, dict(path.meta)
        mp.on, mp.speed = path.on.copy(), path.speed.copy()
        mp.t_nodes = path.t_nodes.copy()
        return mp

    # -- storage -------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"name": self.name, "moves": [asdict(m) for m in self.moves], "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "MovePath":
        return cls(d["name"], [Move(**m) for m in d["moves"]], d.get("meta"))

    def save(self, file: Path) -> None:
        Path(file).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, file: Path) -> "MovePath":
        return cls.from_dict(json.loads(Path(file).read_text()))


class PathBuilder:
    """Chains moves from a start point and heading; each arc split into pieces a SegCell can read.

    An arc is split into the fewest equal pieces of at most 180 degrees and at most
    ``max_length`` mm each, and, when its turn is a whole number of quarter turns, into
    whole quarter turns, so that a piece that starts along an axis ends along one.
    """

    def __init__(self, x: float, y: float, heading_deg: float, max_length: float = 14.0) -> None:
        self.x, self.y = float(x), float(y)
        self.c, self.s = snap(math.cos(math.radians(heading_deg))), snap(math.sin(math.radians(heading_deg)))
        self.max_length = float(max_length)
        self.moves: list[Move] = []

    def _add(self, move: Move) -> None:
        self.moves.append(move)
        self.x, self.y = move.end
        c, s = move.end_heading
        self.c, self.s = snap(c), snap(s)

    def line(self, length: float, speed: float, on: bool = True) -> "PathBuilder":
        self._add(Move(self.x, self.y, self.c, self.s, float(length), 0.0, float(speed), on))
        return self

    def to(self, x: float, y: float, speed: float, on: bool = False) -> "PathBuilder":
        """A straight move to ``(x, y)``, heading wherever that is."""
        dx, dy = x - self.x, y - self.y
        length = math.hypot(dx, dy)
        self.c, self.s = snap(dx / length), snap(dy / length)
        return self.line(length, speed, on)

    def face(self, heading_deg: float) -> "PathBuilder":
        """Head ``heading_deg`` from here on; the next move's start turns to it."""
        self.c, self.s = snap(math.cos(math.radians(heading_deg))), snap(math.sin(math.radians(heading_deg)))
        return self

    def arc(self, radius: float, sweep_deg: float, left: bool, speed: float, on: bool = True) -> "PathBuilder":
        quarters = abs(sweep_deg / 90.0 - round(sweep_deg / 90.0)) < 1e-9
        for pieces in range(1, 64):
            piece = sweep_deg / pieces
            if piece > 180.0 + 1e-9 or radius * math.radians(piece) > self.max_length + 1e-9:
                continue
            if quarters and abs(piece / 90.0 - round(piece / 90.0)) > 1e-9:
                continue
            break
        else:
            raise ValueError(f"cannot split a {sweep_deg} degree arc of radius {radius} mm")
        kappa = (1.0 if left else -1.0) / float(radius)
        for _ in range(pieces):
            self._add(Move(self.x, self.y, self.c, self.s, float(radius) * math.radians(piece),
                           kappa, float(speed), on))
        return self

    def build(self, name: str, meta: dict | None = None) -> MovePath:
        return MovePath(name, self.moves, meta)


def _tangent(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return abs(a[0] - b[0]) < TANGENT_TOLERANCE and abs(a[1] - b[1]) < TANGENT_TOLERANCE


def _segments(path: MovePath, time: float, samples: int, norm: Normalisation, power=None):
    """Yield ``(kind, theta [8], lit [samples], elapsed, end time)`` of every segment started by ``time``."""
    cx, cy = norm.centre_mm
    hx, hy = norm.half_mm
    t_nodes, moves = path.t_nodes, path.moves
    for k, move in enumerate(moves):
        if k > 0 and t_nodes[k] <= time + TIME_TOLERANCE:
            before = moves[k - 1]
            turn = not (_tangent(before.end_heading, (move.c, move.s)) and (before.is_arc or move.is_arc))
            if turn:
                c_in, s_in = before.end_heading
                level = float(power(t_nodes[k])) if power is not None else 1.0
                yield (ROTATION,
                       [(move.x0 - cx) / hx, (move.y0 - cy) / hy, c_in, s_in, move.c, move.s, 0.0, 0.0],
                       np.full(samples, float(move.on) * level),
                       max(time - t_nodes[k], 0.0), float(t_nodes[k]))

        if t_nodes[k] >= time - TIME_TOLERANCE:
            break  # move k has not started yet

        done = t_nodes[k + 1] <= time + TIME_TOLERANCE
        t_end = t_nodes[k + 1] if done else time
        travelled = move.speed * (t_end - t_nodes[k])
        if power is not None:
            instants = t_nodes[k] + (t_end - t_nodes[k]) * np.linspace(0.0, 1.0, samples)
            lit = float(move.on) * np.asarray(power(instants), dtype=float)
        else:
            lit = np.full(samples, float(move.on))
        yield (ARC if move.is_arc else STRAIGHT,
               [(move.x0 - cx) / hx, (move.y0 - cy) / hy, move.c, move.s,
                travelled / norm.length_mm, move.speed / norm.max_speed, float(move.on),
                move.kappa * KAPPA_SCALE],
               lit, max(time - t_end, 0.0) if done else 0.0, float(t_end))


def segments_at(path: MovePath, time: float, samples: int, norm: Normalisation, power=None,
                with_ends: bool = False):
    """``(type[S], theta[S, 8], lit[S, samples], elapsed[S])`` for ``path`` at ``time``, and with
    ``with_ends`` each segment's end time ``[S]`` after them; as
    :func:`models.sdon.segments.segments_at` gives them, with the arc moves added."""
    rows = list(_segments(path, time, samples, norm, power))
    if not rows:
        empty = (np.zeros(0, dtype=np.int64), np.zeros((0, THETA_WIDTH)), np.zeros((0, samples)),
                 np.zeros(0))
        return (*empty, np.zeros(0)) if with_ends else empty
    kind, theta, lit, elapsed, ends = zip(*rows)
    out = (np.asarray(kind, dtype=np.int64), np.asarray(theta, dtype=float), np.stack(lit),
           np.asarray(elapsed, dtype=float))
    return (*out, np.asarray(ends, dtype=float)) if with_ends else out


def heating_times(kind: np.ndarray, theta: np.ndarray, norm: Normalisation) -> np.ndarray:
    """``[S]`` s: travelled over speed for a straight or arc move, 0 for a turn."""
    kind = np.asarray(kind)
    theta = np.asarray(theta, dtype=float)
    out = np.zeros(len(kind))
    moving = (kind == STRAIGHT) | (kind == ARC)
    out[moving] = (theta[moving, 4] * norm.length_mm) / (theta[moving, 5] * norm.max_speed)
    return out
