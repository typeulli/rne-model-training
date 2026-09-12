"""CEMLP -- CIMLP with Rosenthal's exponential multiplied onto the gate.

:mod:`models.cimlp` multiplies the network by a soft-cored inverse distance on
the beam; this multiplies it by the same thing carrying the travelling source's
exponential:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = e(x, y, z, t) + p``
    ``e = sigma * exp[-v (R + xi) / (2 alpha)] / sqrt(R^2 + sigma^2)``

with ``xi = x - x_l(t)``, ``R`` the true point-source radius and ``sigma`` the
beam radius. The soft core sits under the divisor only, so the exponent's
``R + xi`` still vanishes behind the beam and the peak is exactly 1, exactly on
it -- no numerical normalisation, the same ``sigma`` in the numerator that
normalises ``cimlp``.

Everything else -- the ``P``-blind inputs, the dense stack, the learnable floor
``p``, the objective, the batches and the training loop -- is ``cimlp``'s,
unchanged, so the pair isolates the exponential alone. Behind the beam on the
centre line the two gates are *identical*; ahead of it this one is gone within
``alpha / v`` = 0.239 mm where ``cimlp`` still carries 0.86 of its peak a
millimetre out.

It is Rosenthal's solution as :mod:`models.cjjmlp` writes it with the image sum
dropped: a single source, so the plate's insulated top and ambient-held bottom
are not enforced. That is the price of keeping this a one-factor change from
``cimlp`` rather than a second model of the plate.

Nothing is claimed for this model until it has been run.
"""

from .agent import CEMLPAgent, build_agent
from .laser import exponential_gate
from .model import ControlExponentialMLP

__all__ = ["ControlExponentialMLP", "CEMLPAgent", "build_agent", "exponential_gate"]
