"""The CJMLP gate with the point source replaced by the spot it really is.

:class:`~models.cjmlp.model.ControlSourceMLP` with one thing changed, and it is
in the envelope rather than the network:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = j_s(x, y, z, t) + p``

``j_s`` is :func:`~models.csmlp.laser.moving_source`, the travelling-source
solution summed over point sources spread across the beam's spot and weighted by
the laser's own intensity there. ``p`` is the same single learnable scalar, and
the network, the objective, the batches and the training loop are all untouched.
So the pair ``csmlp`` / ``cjmlp`` isolates exactly one thing: whether the prior
should be the field of a point or the field of the spot.

``beam_radius`` here is not ``cjmlp``'s ``soft_core`` under a new name. There the
number was a regulariser standing in for the source's size and it set the gate's
peak position as a side effect; here it *is* the source's size, and the ``1/r``
core is derived from the quadrature spacing instead -- so the two things ``cjmlp``
had to trade against each other are separate.

``quadrature`` is a count rather than a length, so it is a plain attribute like
``images``; ``beam_radius`` is a buffer, so the spot a checkpoint was fitted under
travels with its weights.

Like ``cgmlp``, the gate is built from the beam's *position*, which is a function
of time alone, so nothing in it needs the laser power and the whole prior survives
into a ``P``-blind control intact.

The head ``Linear`` carries no bias of its own -- it would be gated along with
everything else -- and ``b`` is a separate parameter added *after* the gate.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor, nn

from .laser import (BEAM_RADIUS, DIFFUSIVITY, IMAGES, QUADRATURE, THICKNESS,
                    moving_source)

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


class ControlSpreadMLP(nn.Module):
    """``T_hat(t, z, y, x)`` as a dense stack gated by a moving-source field, blind to ``P``.

    ``input_mean`` and ``input_scale`` are ``[4]`` in the input column order;
    ``temperature_offset`` and ``temperature_scale`` map the network's O(1) output
    back to Kelvin. Those, and the three constants the gate's shape depends on, are
    buffers -- so the envelope a checkpoint was trained under travels with it and
    is not silently re-read from this module's defaults.
    """

    input_mean: Tensor
    input_scale: Tensor
    temperature_offset: Tensor
    temperature_scale: Tensor
    diffusivity: Tensor
    beam_radius: Tensor
    thickness: Tensor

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
        diffusivity: float = DIFFUSIVITY,
        beam_radius: float = BEAM_RADIUS,
        quadrature: int = QUADRATURE,
        thickness: float = THICKNESS,
        images: int = IMAGES,
        gate_offset: float = 0.5,
    ) -> None:
        """``diffusivity``, ``beam_radius`` and ``thickness`` are the ``alpha``,
        ``sigma`` and ``d`` of :func:`~models.csmlp.laser.moving_source`. Together
        with the scan speed they are the entire shape of the gate: ``v / (2 alpha)``
        sets how far the wake reaches, ``sigma`` how sharp the peak is, ``d`` where
        the field is pinned to ambient underneath. ``images`` is how many terms of
        the image series are summed either side of the real source.

        ``gate_offset`` is only the *initial* value of the learnable ``p`` in
        ``G = j + p``; training moves it, and the trained value is what rides in
        the state dict. It is a constructor argument rather than a buffer for that
        reason -- the number worth carrying is the one learned, not the one guessed.
        """
        super().__init__()
        if temperature_scale == 0.0:
            raise ValueError("temperature_scale must be non-zero")
        if beam_radius <= 0.0:
            raise ValueError(f"beam_radius must be positive, got {beam_radius}")
        if quadrature < 2:
            raise ValueError(f"quadrature must be at least 2, got {quadrature}")
        if diffusivity <= 0.0:
            raise ValueError(f"diffusivity must be positive, got {diffusivity}")
        if thickness <= 0.0:
            raise ValueError(f"thickness must be positive, got {thickness}")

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
        # The `p` of `G = j + p`: the floor the gate relaxes to away from the beam.
        self.gate_offset = nn.Parameter(torch.tensor(float(gate_offset)))
        # Structural rather than physical: the number of terms, not a length.
        self.images = int(images)

        self.register_buffer("input_mean", _normalisation_buffer(input_mean, INPUT_DIM, 0.0))
        self.register_buffer("input_scale", _normalisation_buffer(input_scale, INPUT_DIM, 1.0))
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))
        self.register_buffer("diffusivity", torch.tensor(float(diffusivity)))
        self.register_buffer("beam_radius", torch.tensor(float(beam_radius)))
        # Structural rather than physical, like `images`: a count, not a length.
        self.quadrature = int(quadrature)
        self.register_buffer("thickness", torch.tensor(float(thickness)))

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
        gate = (
            moving_source(
                inputs[:, COORD_COLUMNS],
                diffusivity=self.diffusivity,
                beam_radius=self.beam_radius,
                quadrature=self.quadrature,
                thickness=self.thickness,
                images=self.images,
            )
            + self.gate_offset
        )

        latent = self.network(normalised) * gate
        if self.bias is not None:
            latent = latent + self.bias
        return self.temperature_offset + self.temperature_scale * latent
