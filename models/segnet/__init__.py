"""SegNet -- FiLM, SegCell and SegNet of ``미팅자료/SegNet.pdf``.

The SegCell reads each node ``along``/``across`` the segment instead of the plate's
``x``/``y``; the transition and segment bookkeeping are :mod:`models.sdon`'s, and
training is :mod:`models.sdon_seg`'s loop.
"""

from .model import FiLM, SegCell, SegNet

__all__ = ["FiLM", "SegCell", "SegNet"]
