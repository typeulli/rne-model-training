"""PDoN -- ``don`` whose branch reads ``(x_l, y_l, P_delivered)`` at each sensor.

For scans whose laser power changes while the beam is on
(``data/train_varP_snap0.1``). The network is :class:`models._pathdon.PathDeepONet`,
ungated; only what the branch is fed differs from ``don``. See :mod:`.train`.
"""

from .train import VarPowerCorpus, power_branch

__all__ = ["VarPowerCorpus", "power_branch"]
