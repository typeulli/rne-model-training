"""CJJMLP -- CJMLP with the soft core taken back out of the exponent.

:mod:`models.cjmlp` gates with Rosenthal's travelling-source field, softened at
the origin so the ``1/r`` is finite. It softens it in both places the radius
appears -- the divisor *and* the exponent -- and softening the exponent moves the
gate's maximum ``v sigma^2 / (4 alpha)`` behind the beam: 3.20 mm at the shipped
``sigma``, against a solver field that peaks 0.12 mm behind. This softens the
divisor only:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = j(x, y, z, t) + p``
    ``j ~ sum_n (-1)^n exp[-v (R_n + xi) / (2 alpha)] / sqrt(R_n^2 + sigma^2)``

with ``R_n`` the true point-source radius. The divergence is still removed -- it
was only ever in the divisor -- and the maximum now sits on the beam for every
``sigma``, so the soft core sets the peak's sharpness and nothing else. Both
boundary conditions survive unchanged; :mod:`models.cjjmlp.laser` sets out why.

Everything else is ``cjmlp``'s, unchanged, so the pair isolates the softening
alone. Against the reference numbers on the 175 W split at 64x3:

    cmlp (no gate) 1.689 K    cgmlp (gaussian) 1.532 K    cjmlp 1.204 K

Nothing is claimed for this model until it has been run. ``cjmlp``'s own
``sigma`` sweep is a standing warning that the envelope which resembles the field
more closely is repeatedly the one that trains worse, and moving the peak onto
the beam makes this gate resemble the field more closely.
"""

from .agent import CJJMLPAgent, build_agent
from .laser import moving_source
from .model import ControlPointSourceMLP

__all__ = ["ControlPointSourceMLP", "CJJMLPAgent", "build_agent", "moving_source"]
