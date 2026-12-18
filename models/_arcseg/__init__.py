"""Constant-radius arc moves for the final SegNet pair, as a fine-tuning test of ``E_L`` and ``MLP_z``.

A new motion type ``ARC`` beside ``STRAIGHT`` and ``ROTATION``. Its geometry -- where the
beam was on the arc -- is computed, not learned; the only new weights are one ``E_L``
row and one ``MLP_z^(arc)`` per half (ceded base and peak patch), and everything else
is the trained pair's, frozen.

``moves``    a path as straight and arc moves, its decomposition into segments, and the
             dense polyline the solver is given
``model``    the arc-aware cells, built on a loaded pair without touching its weights
``agent``    the blended field of a whole path of moves
``data``     the arc corpus's snapshots and the solver-step residual on it

The leading underscore keeps this package out of ``models.available_models()``.
"""
