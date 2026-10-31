"""The peak window of one segment, in its own frame, as a blend weight per grid node.

``pksegnet`` answers near the beam and a ceded SegNet away from it, and the two
are mixed across a band rather than switched: nearer the beam than ``inner``
(metres, in-plane) the weight is 1 and the field is the patch's, beyond ``outer``
it is 0 and the field is the base's, and in between it falls along a smoothstep.
A hard switch puts a step in the field wherever the two disagree at the seam;
mixed this way the field and its gradient are continuous wherever both halves are
right in the band -- which is why each half is trained on the band as well as on
its own side of it.

A segment's beam is where that segment's beam is at its heating time: its start
plus the length travelled so far along its heading (``theta[:, 4]``), the same for
a move in progress and one that has ended. Only a lit straight move has a melt
pool; a dark move or a turn gets weight 0 everywhere, so the base answers for all
of it. The window runs the full depth, as the pk family's does.

Shared by training (which nodes each half is fitted on), the agent (how they are
mixed) and the figures, for the reason ``inside_window`` is shared there: a patch
fitted on one window and mixed in through another answers for ground it was
never shown.
"""

from __future__ import annotations

from torch import Tensor

from .sdon.segments import STRAIGHT


def window_weight(kind: Tensor, theta: Tensor, norm: dict, grid_x: Tensor, grid_y: Tensor,
                  depth: int, band: tuple[float, float]) -> Tensor:
    """``[S, nx*ny*nz]`` patch weight: 1 nearer the beam than ``band[0]``, 0 beyond ``band[1]`` (m).

    ``norm`` is the normalisation dict ``theta`` was scaled by; ``grid_x``, ``grid_y``
    are the node coordinates in mm and ``depth`` the number of layers.
    """
    inner, outer = float(band[0]) * 1e3, float(band[1]) * 1e3
    (cx, cy), (hx, hy) = norm["centre_mm"], norm["half_mm"]
    travelled = theta[:, 4] * norm["length_mm"]
    beam_x = theta[:, 0] * hx + cx + theta[:, 2] * travelled
    beam_y = theta[:, 1] * hy + cy + theta[:, 3] * travelled
    distance = ((grid_x[None, :, None] - beam_x[:, None, None]) ** 2
                + (grid_y[None, None, :] - beam_y[:, None, None]) ** 2).sqrt()  # [S, nx, ny]
    s = ((outer - distance) / (outer - inner)).clamp(0.0, 1.0)
    weight = s * s * (3.0 - 2.0 * s)
    lit = (kind == STRAIGHT) & (theta[:, 6] > 0.5)
    weight = weight * lit[:, None, None].to(weight.dtype)
    return weight[..., None].expand(-1, -1, -1, int(depth)).reshape(kind.numel(), -1)
