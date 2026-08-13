"""CIMLP -- CGMLP with the Gaussian gate replaced by a soft-cored ``sigma / r``.

:mod:`models.cgmlp` multiplies the network by a unit-peak Gaussian on the beam;
this multiplies it by a unit-peak inverse distance instead:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = i(x, y, z, t) + p``,  ``i = sigma / sqrt(xi^2 + (y-y_l)^2 + (z-z_l)^2 + sigma^2)``

with ``xi = x - x_l(t)`` and ``sigma`` the beam radius, which both removes the
singularity at the source and fixes the peak at 1. Everything else -- the ``P``-blind
inputs, the dense stack, the learnable floor ``p``, the objective, the batches and
the training loop -- is ``cgmlp``'s, unchanged, so the pair isolates the envelope
alone: near and exponential against far and algebraic. At one beam radius from the
centre the gate is 0.71 against the Gaussian's 0.14, and at four radii 0.24 against
1.3e-14.

Nothing is claimed for this model until it has been run.
"""

from .agent import CIMLPAgent, build_agent
from .model import ControlInverseMLP

__all__ = ["ControlInverseMLP", "CIMLPAgent", "build_agent"]
