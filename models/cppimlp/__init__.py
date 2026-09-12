"""CPPiMLP -- CPiMLP's physics with the data term taken away.

:mod:`models.cpimlp` fits the labels *and* the residuals. This fits the residuals
alone: the heat equation, the three boundary conditions and the initial condition,
and nothing else. The network is byte-for-byte the same architecture on the same
``(x, y, z, t) -> T``, the residuals are the same residuals, and the constants are
the same constants -- so the two runs differ by exactly one term, which is the
point.

Against ``cpimlp`` it isolates supervision: whatever the gap between them is, that
is what the labels bought on top of the physics. Against ``cmlp`` -- labels and no
physics -- it is the other end of the same axis.

The corpus is still opened, and two things still read it. ``val/rmse`` scores the
held-out split, which is measurement rather than training. And the initial
condition is written against the field at the earliest time the domain spans,
which with no ``--exclude`` is ``t = 0`` and uniformly ambient. Pass ``--exclude``
and that second one stops being a boundary condition and starts being one slice of
supervision; see :mod:`models.cppimlp.train`.
"""

from .agent import CPPiMLPAgent, build_agent
from .model import ControlPurePhysicsMLP

__all__ = ["ControlPurePhysicsMLP", "CPPiMLPAgent", "build_agent"]
