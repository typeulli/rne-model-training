"""A toolpath, cut into the segments SDoN's SegCell reads one at a time.

Every path in ``data/toolpath`` is a polyline: straight moves joined at nodes
where the heading changes. So the two motion types are

    straight   the head travels in a line from one node towards the next
    rotation   the head turns in place at a node, in zero time

and a path up to time ``t`` is the chronological sequence
``straight, rotation, straight, rotation, ...`` of everything that has *started*
by ``t``. The move in progress is cut off at ``t``: it is described as the part
already travelled, so every segment in the list is a finished piece of heating
as far as the query is concerned.

Each segment is handed to the SegCell as

``type``        0 for straight, 1 for rotation -- the index into ``E_L``
``theta``       its geometry, O(1)-normalised (see :func:`segments_at`)
``power``       the laser power at ``NP + 1`` evenly spaced instants of the
                segment's own interval ``[t_n, t_{n+1}]``, as a fraction of the
                corpus's largest power -- a fixed length whatever the duration
``elapsed``     ``t - t_end``, the time its heat has had to diffuse since it
                ended. 0 for the move in progress and for a turn made at ``t``.

Power is stored as the *lit profile* (0 or 1 per instant) and scaled by
``P / P_max`` when a batch is drawn, because the seven powers of one pattern
share every other number here. When the power changes with time
(:class:`models._varpower.PowerSchedule`) there is no such sharing, and
:func:`segments_at` reads the delivered power itself, in W, at the NP + 1 instants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRAIGHT, ROTATION = 0, 1
MOTION_TYPES = ("straight", "rotation")

# `(x0, y0, cos, sin, travelled, speed, lit)` and `(x, y, cos_in, sin_in,
# cos_out, sin_out)`. Rotation rows are zero-padded to the straight width so
# the two can live in one table; the model reads only its own columns.
THETA_DIMS = {STRAIGHT: 7, ROTATION: 6}
THETA_WIDTH = max(THETA_DIMS.values())

# Snapshot times come back from float32 as e.g. 8.399999618 for a node at 8.4 s.
# A microsecond is far below the shortest segment (0.1 s) and far above that
# error, so "has this node been reached" is asked with this much slack.
TIME_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Normalisation:
    """How ``theta`` is scaled to O(1). Stored in the checkpoint with the weights."""

    centre_mm: tuple[float, float]  # plate centre in x, y
    half_mm: tuple[float, float]  # plate half-extent in x, y
    length_mm: float  # travelled length is divided by this (the plate size)
    max_speed: float  # mm/s

    def as_dict(self) -> dict:
        return {
            "centre_mm": list(self.centre_mm),
            "half_mm": list(self.half_mm),
            "length_mm": self.length_mm,
            "max_speed": self.max_speed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Normalisation":
        return cls(
            tuple(d["centre_mm"]), tuple(d["half_mm"]),
            float(d["length_mm"]), float(d["max_speed"]),
        )


def heating_times(kind: np.ndarray, theta: np.ndarray, norm: Normalisation) -> np.ndarray:
    """``[S]`` seconds each segment had been running when its field is taken.

    For a straight move it is the travelled length over the speed -- the whole
    duration once it has ended, the part so far for the move in progress. A turn
    takes no time, so it is 0.
    """
    kind = np.asarray(kind)
    theta = np.asarray(theta, dtype=float)
    out = np.zeros(len(kind))
    straight = kind == STRAIGHT
    out[straight] = (theta[straight, 4] * norm.length_mm) / (theta[straight, 5] * norm.max_speed)
    return out


def segments_at(path, time: float, samples: int, norm: Normalisation, power=None):
    """``(type[S], theta[S, 7], lit[S, samples], elapsed[S])`` for ``path`` at ``time``.

    ``path`` is a :class:`toolpath.Toolpath` (mm, s). ``samples`` is ``NP + 1``.
    ``S`` is 0 at ``t = 0``: nothing has happened yet, and the model's answer
    there is ambient by construction.

    ``power``, if given, is a callable ``P(t)`` in W (a ``PowerSchedule``); the
    third array is then the power delivered at each instant -- ``P`` times the
    segment's on-flag -- in W, instead of the on-flag alone.
    """
    nodes = np.asarray(path.nodes, dtype=float)
    t_nodes = np.asarray(path.t_nodes, dtype=float)
    on = np.asarray(path.on, dtype=bool)
    speed = np.asarray(path.speed, dtype=float)

    step = nodes[1:] - nodes[:-1]
    length = np.hypot(step[:, 0], step[:, 1])
    heading = step / length[:, None]

    cx, cy = norm.centre_mm
    hx, hy = norm.half_mm

    types, thetas, lits, elapsed = [], [], [], []
    for k in range(len(on)):
        # The turn into segment k happens at node k, before the segment starts.
        if k > 0 and t_nodes[k] <= time + TIME_TOLERANCE:
            x, y = nodes[k]
            types.append(ROTATION)
            thetas.append([
                (x - cx) / hx, (y - cy) / hy,
                heading[k - 1, 0], heading[k - 1, 1],
                heading[k, 0], heading[k, 1],
                0.0,
            ])
            # A zero-length interval: all NP + 1 instants are the node time, and
            # the laser there is what `Toolpath.position` says at that instant --
            # the segment that starts at the node.
            level = float(power(t_nodes[k])) if power is not None else 1.0
            lits.append(np.full(samples, float(on[k]) * level))
            elapsed.append(max(time - t_nodes[k], 0.0))

        if t_nodes[k] >= time - TIME_TOLERANCE:
            break  # segment k has not started yet

        done = t_nodes[k + 1] <= time + TIME_TOLERANCE
        t_end = t_nodes[k + 1] if done else time
        travelled = speed[k] * (t_end - t_nodes[k])
        x0, y0 = nodes[k]
        types.append(STRAIGHT)
        thetas.append([
            (x0 - cx) / hx, (y0 - cy) / hy,
            heading[k, 0], heading[k, 1],
            travelled / norm.length_mm,
            speed[k] / norm.max_speed,
            float(on[k]),
        ])
        # With a constant power the NP + 1 instants of `[t_k, t_end]` all read the
        # segment's own on-flag; with a schedule, the power at each of them.
        if power is not None:
            instants = t_nodes[k] + (t_end - t_nodes[k]) * np.linspace(0.0, 1.0, samples)
            lits.append(float(on[k]) * np.asarray(power(instants), dtype=float))
        else:
            lits.append(np.full(samples, float(on[k])))
        elapsed.append(max(time - t_end, 0.0) if done else 0.0)

    if not types:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, THETA_WIDTH)),
            np.zeros((0, samples)),
            np.zeros(0),
        )
    return (
        np.asarray(types, dtype=np.int64),
        np.asarray(thetas, dtype=float),
        np.stack(lits),
        np.asarray(elapsed, dtype=float),
    )
