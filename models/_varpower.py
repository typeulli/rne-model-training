"""A laser power that changes while the beam is on: the schedule behind the ``*_varP`` data.

Every other run in ``data/`` holds the power constant for the whole scan. The
``train_varP_snap0.1`` and ``train_seg_varP_snap0.1`` runs let it drift, smoothly,
between ``p_min`` and ``p_max``::

    s(t) = sum_m a_m sin(2 pi f_m (t + offset) + phi_m)
    P(t) = (p_min + p_max) / 2 + (p_max - p_min) / 2 * tanh(s(t))

A few random sinusoids give a curve with no preferred shape; ``tanh`` keeps it
inside the range without the kinks clipping would put in it. The amplitudes are
scaled so ``s`` has unit variance, which spends most of the time between about
120 and 230 W and reaches the ends of the range now and then.

``offset`` is where in its own curve a run starts. The whole-path runs start at
0; a single-segment run starts at a random point, so the stretch of curve one
segment sees is distributed like the stretch any segment of a whole path sees.

The schedule is the *requested* power. What reaches the plate is ``P(t)`` while
the toolpath's laser is on and 0 while it is off -- the solver multiplies by
``Toolpath.position``'s firing flag, and so must anything that reads a schedule.

The leading underscore keeps this file out of ``models.available_models()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PowerSchedule:
    freqs: list[float]  # Hz
    amps: list[float]
    phases: list[float]  # rad
    offset: float = 0.0  # s
    p_min: float = 100.0  # W
    p_max: float = 250.0  # W
    meta: dict = field(default_factory=dict)

    def __call__(self, t) -> np.ndarray:
        """Requested power in W at time(s) ``t`` in s."""
        t = np.asarray(t, dtype=float) + self.offset
        s = np.zeros_like(t)
        for f, a, phi in zip(self.freqs, self.amps, self.phases):
            s = s + a * np.sin(2.0 * math.pi * f * t + phi)
        mid, half = 0.5 * (self.p_min + self.p_max), 0.5 * (self.p_max - self.p_min)
        return mid + half * np.tanh(s)

    def delivered(self, path, t) -> np.ndarray:
        """Power in W actually on the plate: ``P(t)`` where ``path`` is firing, else 0."""
        _, _, firing = path.position(np.asarray(t, dtype=float))
        return self(t) * np.asarray(firing, dtype=float)

    @classmethod
    def sample(cls, rng: np.random.Generator, components: int = 3,
               freq_range: tuple[float, float] = (0.1, 1.0), offset: float = 0.0,
               p_min: float = 100.0, p_max: float = 250.0) -> "PowerSchedule":
        """A random schedule; ``s`` has unit variance whatever ``components`` is."""
        return cls(
            freqs=rng.uniform(*freq_range, size=components).round(6).tolist(),
            amps=(rng.normal(0.0, 1.0, size=components) * math.sqrt(2.0 / components)).round(6).tolist(),
            phases=rng.uniform(0.0, 2.0 * math.pi, size=components).round(6).tolist(),
            offset=round(float(offset), 6),
            p_min=p_min,
            p_max=p_max,
        )

    def to_dict(self) -> dict:
        return {"form": "mid + half * tanh(sum_m a_m sin(2 pi f_m (t + offset) + phi_m))",
                "freqs_hz": self.freqs, "amps": self.amps, "phases_rad": self.phases,
                "offset_s": self.offset, "p_min_W": self.p_min, "p_max_W": self.p_max,
                "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "PowerSchedule":
        return cls(list(d["freqs_hz"]), list(d["amps"]), list(d["phases_rad"]),
                   float(d["offset_s"]), float(d["p_min_W"]), float(d["p_max_W"]),
                   dict(d.get("meta", {})))
