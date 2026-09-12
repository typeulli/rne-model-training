"""The CIMLP gate with Rosenthal's exponential multiplied back in.

:class:`~models.cimlp.model.ControlInverseMLP` with one thing changed:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = e(x, y, z, t) + p``

``e`` is :func:`~models.cemlp.laser.exponential_gate`, ``cimlp``'s soft-cored
``sigma / r`` carrying the travelling source's factor ``exp[-v (R + xi) / (2 alpha)]``
on top of it, where ``cimlp`` has the algebraic envelope alone. ``p`` is the same
single learnable scalar -- the floor the gate relaxes to away from the beam -- and
the network, the objective, the batches and the training loop are all unchanged.
So the pair ``cemlp`` / ``cimlp`` isolates exactly one thing: whether the prior
should be symmetric about the beam or should stop in front of it.

The two envelopes are *identical* behind the beam on the centre line, where the
exponent vanishes, and differ only ahead of it and off to the sides. Ahead, this
one is gone within ``alpha / v`` = 0.239 mm -- one grid cell -- where ``cimlp``
still carries 0.86 of its peak a millimetre out. Whether the plate wants the
symmetric envelope or the one with a front is what a run against ``cimlp``
answers.

Like ``cimlp``, the gate is built from the beam's *position*, which is a function
of time alone, so nothing in it needs the laser power and the whole prior survives
into a ``P``-blind control intact.

The head ``Linear`` carries no bias of its own -- it would be gated along with
everything else -- and ``b`` is a separate parameter added *after* the gate,
exactly as in ``cimlp``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

from .laser import DIFFUSIVITY, SOFT_CORE, exponential_gate

INPUT_DIM = 4  # (t, z, y, x)
INPUT_NAMES = ("t", "z", "y", "x")

# Columns of a `(t, z, y, x)` row holding `(x, y, z, t)`, which is the order the
# beam geometry in `laser.py` is written against.
COORD_COLUMNS = (3, 2, 1, 0)


def _normalisation_buffer(
    values: Iterable[float] | None, dim: int, default: float
) -> Tensor:
    """Build a ``[1, dim]`` buffer, broadcasting a scalar and validating the length."""
    if values is None:
        return torch.full((1, dim), float(default))
    tensor = torch.as_tensor(list(values), dtype=torch.get_default_dtype()).reshape(1, -1)
    if tensor.numel() == 1:
        tensor = tensor.expand(1, dim).contiguous()
    if tensor.numel() != dim:
        raise ValueError(f"expected {dim} normalisation values, got {tensor.numel()}")
    return tensor


class ControlExponentialMLP(nn.Module):
    """``T_hat(t, z, y, x)`` as a dense stack gated by Rosenthal's envelope, blind to ``P``.

    ``input_mean`` and ``input_scale`` are ``[4]`` in the input column order;
    ``temperature_offset`` and ``temperature_scale`` map the network's O(1) output
    back to Kelvin. All of them are buffers, as are ``soft_core`` and
    ``diffusivity``, so they ride along in the state dict and a checkpoint
    reproduces the model exactly.
    """

    input_mean: Tensor
    input_scale: Tensor
    temperature_offset: Tensor
    temperature_scale: Tensor
    soft_core: Tensor
    diffusivity: Tensor

    def __init__(
        self,
        hidden_layers: Sequence[int] = (256, 256, 256, 256),
        activation: type[nn.Module] = nn.SiLU,
        dropout: float = 0.0,
        use_bias: bool = True,
        input_mean: Sequence[float] | None = None,
        input_scale: Sequence[float] | None = None,
        temperature_offset: float = 0.0,
        temperature_scale: float = 1.0,
        soft_core: float = SOFT_CORE,
        diffusivity: float = DIFFUSIVITY,
        gate_offset: float = 0.5,
    ) -> None:
        """``soft_core`` is the ``sigma`` of :func:`~models.cemlp.laser.exponential_gate`.
        It shapes the divisor and nothing else: it is the length that keeps ``1/R``
        finite at the beam, and the radius at which the algebraic part of the
        envelope has fallen to ``1/sqrt(2)``. It defaults to the beam radius.

        ``diffusivity`` is the ``alpha`` of the same function, and it is what sets
        the envelope's *front*: ahead of the beam it decays over ``alpha / v``,
        0.239 mm at the calibrated values, however wide the soft core is. The two
        knobs are therefore independent, which they are not in ``cjmlp``.

        Both are registered as buffers so the shape this checkpoint was trained
        with travels with it.

        ``gate_offset`` is only the *initial* value of the learnable ``p`` in
        ``G = e + p``; training moves it, and the trained value is what rides in the
        state dict. It is a constructor argument rather than a buffer for that
        reason -- the number worth carrying is the one learned, not the one guessed.
        """
        super().__init__()
        if temperature_scale == 0.0:
            raise ValueError("temperature_scale must be non-zero")
        if soft_core <= 0.0:
            raise ValueError(f"soft_core must be positive, got {soft_core}")
        if diffusivity <= 0.0:
            raise ValueError(f"diffusivity must be positive, got {diffusivity}")

        layers: list[nn.Module] = []
        current = INPUT_DIM
        for width in hidden_layers:
            layers.append(nn.Linear(current, width))
            layers.append(activation())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            current = width
        # No bias on the head: it would be multiplied by the gate along with the
        # rest of the output, and the gate-independent offset is `self.bias`.
        layers.append(nn.Linear(current, 1, bias=False))
        self.network = nn.Sequential(*layers)
        self.bias = nn.Parameter(torch.zeros(1)) if use_bias else None
        # The `p` of `G = e + p`: the floor the gate relaxes to away from the beam.
        # It carries more here than in `cimlp`, whose envelope never reaches zero;
        # this one underflows to exactly zero ahead of the beam, so `p` is the only
        # thing left under the network there.
        self.gate_offset = nn.Parameter(torch.tensor(float(gate_offset)))

        self.register_buffer("input_mean", _normalisation_buffer(input_mean, INPUT_DIM, 0.0))
        self.register_buffer("input_scale", _normalisation_buffer(input_scale, INPUT_DIM, 1.0))
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))
        self.register_buffer("soft_core", torch.tensor(float(soft_core)))
        self.register_buffer("diffusivity", torch.tensor(float(diffusivity)))

    def forward(self, inputs: Tensor) -> Tensor:
        """``[batch, 4]`` of ``(t, z, y, x)`` in SI units to ``[batch, 1]`` in Kelvin."""
        if inputs.dim() != 2 or inputs.size(-1) != INPUT_DIM:
            raise ValueError(
                f"inputs must have shape [batch, {INPUT_DIM}] for {INPUT_NAMES}, "
                f"got {tuple(inputs.shape)}"
            )

        normalised = (inputs - self.input_mean) / self.input_scale
        # The gate is built from the physical columns, so it stays in metres and
        # seconds while the dense stack sees O(1) values.
        gate = exponential_gate(
            inputs[:, COORD_COLUMNS], self.soft_core, self.diffusivity
        ) + self.gate_offset

        latent = self.network(normalised) * gate
        if self.bias is not None:
            latent = latent + self.bias
        return self.temperature_offset + self.temperature_scale * latent
