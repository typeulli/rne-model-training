"""The CGMLP gate with the Gaussian replaced by a soft-cored inverse distance.

:class:`~models.cgmlp.model.ControlGatedMLP` with one thing changed:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = i(x, y, z, t) + p``

``i`` is :func:`~models.cimlp.laser.radial_gate`, ``sigma / r`` with the radius
softened by the same ``sigma`` under the root, where ``cgmlp`` puts a Gaussian.
``p`` is the same single learnable scalar -- the floor the gate relaxes to away
from the beam -- and the network, the objective, the batches and the training loop
are all unchanged. So the pair ``cimlp`` / ``cgmlp`` isolates exactly one thing:
how fast the prior should fall away from the beam.

Both envelopes peak at 1 on the beam centre and are symmetric about it, so they
differ only in their tails: the Gaussian is gone by three beam radii, while
``sigma / r`` decays algebraically and still carries a quarter of its peak at
four. Whether the plate wants the near envelope or the far one is what a run
against ``cgmlp`` answers.

Like ``cgmlp``, the gate is built from the beam's *position*, which is a function
of time alone, so nothing in it needs the laser power and the whole prior survives
into a ``P``-blind control intact.

The head ``Linear`` carries no bias of its own -- it would be gated along with
everything else -- and ``b`` is a separate parameter added *after* the gate,
exactly as in ``cgmlp``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

from .laser import SOFT_CORE, radial_gate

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


class ControlInverseMLP(nn.Module):
    """``T_hat(t, z, y, x)`` as a dense stack gated by ``sigma / r`` on the beam, blind to ``P``.

    ``input_mean`` and ``input_scale`` are ``[4]`` in the input column order;
    ``temperature_offset`` and ``temperature_scale`` map the network's O(1) output
    back to Kelvin. All of them are buffers, as is ``soft_core``, so they ride
    along in the state dict and a checkpoint reproduces the model exactly.
    """

    input_mean: Tensor
    input_scale: Tensor
    temperature_offset: Tensor
    temperature_scale: Tensor
    soft_core: Tensor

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
        gate_offset: float = 0.5,
    ) -> None:
        """``soft_core`` is the ``sigma`` of :func:`~models.cimlp.laser.radial_gate`
        and is the entire shape of the gate: it is the length that keeps ``1/r``
        finite at the beam, and the radius at which the envelope has fallen to
        ``1/sqrt(2)``. It defaults to the beam radius. It is registered as a buffer
        so the width this checkpoint was trained with travels with it.

        ``gate_offset`` is only the *initial* value of the learnable ``p`` in
        ``G = i + p``; training moves it, and the trained value is what rides in the
        state dict. It is a constructor argument rather than a buffer for that
        reason -- the number worth carrying is the one learned, not the one guessed.
        """
        super().__init__()
        if temperature_scale == 0.0:
            raise ValueError("temperature_scale must be non-zero")
        if soft_core <= 0.0:
            raise ValueError(f"soft_core must be positive, got {soft_core}")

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
        # The `p` of `G = i + p`: the floor the gate relaxes to away from the beam.
        self.gate_offset = nn.Parameter(torch.tensor(float(gate_offset)))

        self.register_buffer("input_mean", _normalisation_buffer(input_mean, INPUT_DIM, 0.0))
        self.register_buffer("input_scale", _normalisation_buffer(input_scale, INPUT_DIM, 1.0))
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))
        self.register_buffer("soft_core", torch.tensor(float(soft_core)))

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
        gate = radial_gate(inputs[:, COORD_COLUMNS], self.soft_core) + self.gate_offset

        latent = self.network(normalised) * gate
        if self.bias is not None:
            latent = latent + self.bias
        return self.temperature_offset + self.temperature_scale * latent
