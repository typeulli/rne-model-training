"""SDoN -- segment DeepONet: one shared SegCell per path segment, joined by heat diffusion.

The model of ``미팅자료/New_Model_Suggestion.pdf``, restricted to the two motion
types the current corpus contains (straight moves and in-place turns), with one
``MLP_z`` per type. Corpus, split and holdout are ``don``'s
(:class:`models._pathdon.PathCorpus`), so the two are scored on the same points.
"""

from .agent import build_agent
from .model import SDoN

__all__ = ["SDoN", "build_agent"]
