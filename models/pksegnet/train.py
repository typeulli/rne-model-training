"""Train PkSegNet: a SegCell fitted only near each segment's beam, to be blended over a ceded SegNet.

Invoked through the top-level dispatcher, with its base trained to match::

    python train.py pksegnet --data-dir ../data/train_seg_varP_snap0.1 --early-snapshots \\
        --band 2.75e-3 3.75e-3 --iterations 279000 \\
        --hidden-straight 93 93 93 --hidden-rotation 16 --hidden-branch 64 64 64 --z-dim 37
    python train.py segnet ... --cede-band 2.75e-3 3.75e-3 --tag varP-early-ceded

The corpus, the objective and every flag are ``sdon_seg``'s (:mod:`models.sdon_seg.train`),
run with ``patch=True``: the loss and the val score see only a lit segment's
nodes nearer its beam than ``OUTER``, and no no-heat segments are drawn -- a dark
move or a turn has no pool, and the base answers for all of it. Only the box of
nodes about each beam that holds those is computed. The network is
:class:`~models.pksegnet.model.PkSegNet`. The two halves are put together by
:func:`models.pksegnet.agent.build_agent`, which refuses a base and a patch
whose bands differ.
"""

from __future__ import annotations

from ..sdon_seg import train as _segment_training
from .model import PkSegNet

MODEL_NAME = "pksegnet"


def main(argv: list[str] | None = None) -> None:
    _segment_training.main(argv, model_name=MODEL_NAME, model_class=PkSegNet, patch=True)
