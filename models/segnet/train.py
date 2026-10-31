"""Train SegNet: SegCells in the segment's own frame, fitted to segments heated alone.

Invoked through the top-level dispatcher::

    python train.py segnet --data-dir ../data/train_seg_varP_snap0.1 --iterations 140000 \\
        --hidden-straight 93 93 93 --hidden-rotation 16 --hidden-branch 64 64 64 --z-dim 37

The corpus, the synthetic no-heat segments, the objective and every flag are
``sdon_seg``'s (:mod:`models.sdon_seg.train`); only the network is
:class:`~models.segnet.model.SegNet`. Its checkpoint records ``model_class`` so
``scripts/compare_pdon_sdon.py`` rebuilds the right one.
"""

from __future__ import annotations

from ..sdon_seg import train as _segment_training
from .model import SegNet

MODEL_NAME = "segnet"


def main(argv: list[str] | None = None) -> None:
    _segment_training.main(argv, model_name=MODEL_NAME, model_class=SegNet)
