"""SDoN with its SegCell fitted to segments heated alone (``data/train_seg_175W_snap0.1``).

The architecture and the whole-path sum are :mod:`models.sdon`'s; only what the
SegCell is trained on differs. See :mod:`.train`.
"""

from .agent import build_agent

__all__ = ["build_agent"]
