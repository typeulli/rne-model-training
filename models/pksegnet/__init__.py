"""PkSegNet -- the melt-pool half of a SegNet split at the SegCell.

A ceded SegNet (``train.py segnet --cede-band``) answers each segment's field
away from its beam, :class:`PkSegCell` answers near it, and the agent blends the
two per segment across the band (:mod:`models._segwindow`) before the heat
semigroup carries the whole field forward.
"""

from .model import PkSegCell, PkSegNet

__all__ = ["PkSegCell", "PkSegNet"]
