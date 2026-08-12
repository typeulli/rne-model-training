"""CSMLP -- CJMLP with a source that has a size instead of a point.

:mod:`models.cjmlp` gates with Rosenthal's solution for a *point* source, softened
at the origin so the ``1/r`` stays finite. That is the Green's function of the
problem; the beam is a Gaussian spot 1.70 mm across, and the field it makes is
that Green's function convolved with the spot. This does the convolution -- point
sources placed ahead of the beam, behind it and to either side, each carrying the
share of the power that lands there, their fields summed:

    ``T_hat = T_amb + dT * (net(t, z, y, x) * G(x, y, z, t) + b)``
    ``G = j_s(x, y, z, t) + p``
    ``j_s = sum_q w_q * j_point(xi - a_q, y - b_q, z)``,  ``w_q ~ exp[-2 r_q^2 / r_b^2]``

Two defects of the softened point source come from the same approximation, and
the convolution removes both because it is what the softening stood in for:

* ``cjmlp``'s envelope peaks **3.20 mm behind the beam**, because softening the
  radius inside the exponent displaces the maximum by ``v sigma^2 / (4 alpha)``.
  The solver's field peaks 0.12 mm behind. This one peaks 0.57 mm behind, and the
  lag is the sources' own rather than an artefact of a regulariser.
* :mod:`models.cjjmlp` fixes that displacement by taking the soft core out of the
  exponent, and pays for it with a leading edge that falls from 1.00 to 0.35
  across a single 0.25 mm cell -- the bare diffusion length ``alpha/v`` = 0.239 mm
  -- which spikes the melt pool by 270 K. Spread sources have no such edge: each
  has its own steep front but they sit at different offsets across the spot, so
  the sum climbs over ``r_b`` instead. Measured one cell ahead: 0.85 here against
  0.35 for ``cjjmlp`` and 0.57 for ``cjmlp``.

Both boundary conditions survive, exactly: 3.8e-19 on the ambient-held bottom
face, and the insulated top face is a mirror plane to 2.2e-16. Everything else is
``cjmlp``'s, unchanged, so the pair isolates the source model alone.

The gate costs 14 ms per 8192-row batch at the default 25x25 sources, against
well under a millisecond for a Gaussian -- about five minutes over a 20,000-step
run. :mod:`models.csmlp.laser` has the convergence table that settles the count.

Nothing is claimed for this model until it has been run. ``cjmlp``'s own ``sigma``
sweep is a standing warning that the envelope resembling the field more closely
is repeatedly the one that trains worse, and this one resembles it more closely.
"""
