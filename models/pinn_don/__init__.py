"""PinnDoN -- plain physics-informed DeepONet over (scan path, power), SegNet's baseline.

Same parameter count as SegNet (120,704), trained on SegNet's own segment corpus
with a continuous PDE residual. See :mod:`.train`.
"""

from .model import PinnDoN

__all__ = ["PinnDoN"]
