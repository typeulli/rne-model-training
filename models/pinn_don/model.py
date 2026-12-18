"""PinnDoN -- a plain DeepONet over the scan path and power, the baseline SegNet is measured against.

Nothing of SegNet's structure: no segments, no heat semigroup, no kernels, no
embedding tables. The branch reads the input function at fixed sensors, the
trunk reads a point, and their inner product is the temperature rise::

    u     = [(x_l, y_l, P_delivered)(tau_s) for s in sensors]    branch input, 3 * S
    b     = MLP_branch(u)                                          [latent]
    tau   = MLP_trunk(x, y, z, t)                                  [latent]
    T     = T_amb + T_scale * (<b, tau> + b_0)

The coordinates and the sensor values come in already scaled to about [-1, 1]
(:mod:`.train` does it). Both MLPs are tanh, so the trunk has the second
derivatives the PDE residual needs.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn


def mlp(sizes: Sequence[int]) -> nn.Sequential:
    """Linear layers of ``sizes`` with tanh between them, none after the last."""
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.Tanh()]
    return nn.Sequential(*layers[:-1])


class PinnDoN(nn.Module):
    def __init__(self, sensors: int, branch_hidden: Sequence[int], trunk_hidden: Sequence[int],
                 latent_dim: int, temperature_offset: float, temperature_scale: float) -> None:
        super().__init__()
        self.sensors = int(sensors)
        self.branch = mlp([3 * self.sensors, *branch_hidden, latent_dim])
        self.trunk = mlp([4, *trunk_hidden, latent_dim])
        self.b0 = nn.Parameter(torch.zeros(1))
        self.register_buffer("temperature_offset", torch.tensor(float(temperature_offset)))
        self.register_buffer("temperature_scale", torch.tensor(float(temperature_scale)))

    def rise(self, b: Tensor, coords: Tensor, owner: Tensor) -> Tensor:
        """``[N]`` rise in units of ``temperature_scale`` at ``coords [N, 4]`` of the inputs ``b[owner]``."""
        return (self.trunk(coords) * b[owner]).sum(-1) + self.b0

    def forward(self, u: Tensor, coords: Tensor, owner: Tensor) -> Tensor:
        """``[N]`` temperature in K."""
        return self.temperature_offset + self.temperature_scale * self.rise(self.branch(u), coords, owner)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
