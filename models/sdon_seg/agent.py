"""SDoN-seg behind the shared agent contract: :mod:`models.sdon`'s agent, unchanged.

The checkpoint's architecture carries ``time_mode="segment"``, which is all the
agent needs to hand each segment its own heating time.
"""

from ..sdon.agent import SegmentAgent, build_agent

__all__ = ["SegmentAgent", "build_agent"]
