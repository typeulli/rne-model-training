"""The solver's ``rhs_temperature`` with the beam handed over on the device, so a step can be a CUDA graph.

``rne-kaist/simulation/heat_torch.py`` reads the beam's centre off
``path.position(t)`` as Python floats and leaves the laser term out where the beam
does not fire: both are settled on the host, so a step built on it cannot be
captured once and replayed at other times. The solver is not edited. It is handed
what gives the same laser term with everything on the device -- the grids already
less the beam's centre, a path whose beam is always at the origin and firing, and
the amplitude 0 where the beam does not fire. Taking 0 off the shifted grid leaves
it as it is, and ``Q + 0`` is ``Q``, so the step is the solver's own to the bit.

The leading underscore keeps this file out of ``models.available_models()``.
"""

from __future__ import annotations

from torch import Tensor

from ._pathdon import SIMULATION  # noqa: F401 -- puts the solver's directory on sys.path

import heat_torch  # noqa: E402


class AtOrigin:
    """A path whose beam is at the origin and firing whenever it is asked."""

    def position(self, t):
        return 0.0, 0.0, True


AT_ORIGIN = AtOrigin()


def rhs_temperature(T: Tensor, xg: Tensor, yg: Tensor, beam_x: Tensor, beam_y: Tensor,
                    amp: Tensor, alpha, k, h, eta, emiss, dx, dy, dz) -> Tensor:
    """``heat_torch.rhs_temperature`` with the beam's centre and amplitude as tensors.

    ``beam_x`` and ``beam_y`` are taken off ``xg`` and ``yg`` and ``amp`` multiplies
    the Gaussian as the solver's amplitude does, each broadcasting as it would; ``amp``
    must be 0 where the beam does not fire.
    """
    return heat_torch.rhs_temperature(T, 0.0, xg - beam_x, yg - beam_y, amp, alpha, k, h, eta,
                                      emiss, dx, dy, dz, AT_ORIGIN)
