"""Is ``T / T_analytic`` a better regression target than ``T``?

``cgmlp`` and ``cjmlp`` both fit

    ``F(x, y, z, t) * M(x, y, z, t) ~ T``

with ``F`` an analytic envelope the network never learns -- a unit-peak Gaussian
on the beam in ``cgmlp`` (:func:`models.cgmlp.laser.beam_gaussian`), Rosenthal's
travelling-source field in ``cjmlp`` (:func:`models.cjmlp.laser.moving_source`) --
lifted by a learnable floor ``p`` so the gate does not pin the prediction to
ambient where the envelope has died off. Rearranged, the network's own target is
the *quotient*

    ``M ~ (T - T_amb) / (F + delta)``

so the gate earns its keep only insofar as that quotient is easier to fit than
the field it came from. This script measures "easier to fit" the one way that is
cheap, model-free and falsifiable: in the spatial Fourier spectrum of the target.

Why the spectrum answers the question
-------------------------------------
A dense stack with a smooth activation is a low-pass approximator. It fits the
coarse structure of a target within a few hundred steps and spends the rest of
training buying wavenumbers it has not reached yet -- the *spectral bias* every
figure in ``RESULTS.md`` shows as a blunted melt pool sitting on an otherwise
correct field. So a target whose power is concentrated at low ``|kappa|`` is a
target the network reaches sooner, and one whose power is spread out to the grid
Nyquist is one it never finishes.

Two numbers summarise that:

``beta``
    the decay exponent of ``P(|kappa|) ~ |kappa|^-beta``, fitted by ordinary
    least squares in log-log. **Larger is easier** -- more of the target's
    variance sits in the modes the network gets for free.
``kappa_bar``
    the spectral centroid ``sum |kappa| P / sum P`` over the radial bins.
    **Smaller is easier**, for the same reason, and it is the number to trust
    when the spectrum is not a clean power law and ``beta`` is a summary of a
    shape that is not straight.

Both are read off the *radially averaged* spectrum -- the shell **mean** of
``|FFT|^2``, not the shell sum -- so ``beta`` here is the exponent of the 3D
spectral density. The shell-integrated convention (which multiplies by the
shell's ``4 pi k^2``) gives an exponent smaller by 2; nothing below mixes the
two.

``kappa``, not ``k``: ``k`` is the thermal conductivity everywhere else in this
repository, and ``TODO.md`` already fixed ``kappa`` for the wavevector.

Conventions worth stating, because they change the answer
---------------------------------------------------------
* **The numerator is the temperature *rise*.** ``T_hat = T_amb + dT * (net * G + b)``,
  so what the gate multiplies is ``(T - T_amb) / dT``, not ``T``. Normalising the
  absolute temperature would leave a 298 K DC term that dominates every spectrum
  and answers a different question.
* **The DC coefficient is dropped**, not binned. It carries the mean rise, which
  is real but says nothing about how the target's structure is distributed, and
  it would otherwise pull ``kappa_bar`` toward zero by an amount that depends only
  on the box size.
* **A Hann window is applied before the transform** by default. Neither the full
  plate nor a crop of it is periodic, and the wrap-around discontinuity of a
  rectangular window fakes a ``|kappa|^-2`` tail that would be read as spectral
  content the field does not have. It is not a small correction here:
  ``--window none`` halves every ``beta`` on this corpus (7.8 -> 3.6 on the full
  plate), which is leakage masking a genuinely steep spectrum, not a difference
  of convention. The *ordering* of the normalisations survives either way, which
  is the one thing this script is actually asked to rank.
* **Bins are one coarsest fundamental wavenumber wide.** On this plate that is
  ``2 pi / 6 mm``, set by the thickness, which caps even the full 40 mm domain at
  ~13 usable bins -- the price of never reporting a shell that happens to hold no
  modes. ``--bins N`` splits the range to Nyquist evenly instead when a finer
  ``kappa`` axis is worth the sparser shells.
* **The crop follows the beam.** ``--crop 3.0`` (the default) takes the 25 x 25 x 25
  cube of nodes centred on the beam at each time step -- 6 x 6 x 6 mm, the full
  plate thickness -- so the transform sees the melt pool rather than the 40 mm of
  near-ambient plate that surrounds it. Every figure reports the full domain
  beside the crop; where the two disagree, the disagreement is the point.

What it draws, into ``figures/analysis/``
------------------------------------------
``spectrum_*.png``
    ``P(|kappa|)`` for the raw field and for each normalisation, full domain and
    crop, with the fitted ``beta`` and the centroid marked.
``delta-scan_*.png``
    ``beta(delta)`` and ``kappa_bar(delta)`` as the gate floor is swept. ``delta``
    is the ``p`` of ``G = g + p``: at ``delta -> inf`` the quotient is the raw
    field again (the horizontal reference line), at ``delta -> 0`` it is the pure
    analytic division. Somewhere between them is the floor worth training with,
    and this is the curve that says where.
``cropscan_*.png``
    ``beta`` and ``kappa_bar`` as the box shrinks onto the beam, and the middle
    panel -- ``beta`` minus the raw field's -- is what reconciles this script
    with ``RESULTS.md``. See below.
``deltaF_*.png``
    ``Delta_F(|kappa|)`` against epoch, as a heatmap, for two networks trained
    here on identical inits -- one on the raw target, one on the normalised one.
    ``Delta_F = P[prediction - target] / P[target]``, so 1 is "this wavenumber is
    entirely unlearned" and the descent of the 1-contour across the map is
    spectral bias made visible. Two rows: each network scored in **its own**
    target space (does normalising make the target easier?) and both scored back
    in ``Delta T`` (does that advantage survive multiplying ``F`` back in?). The
    raw column is identical between the rows by construction -- its two targets
    differ by the constant ``dT`` and ``Delta_F`` is a ratio -- which makes it a
    free check that the two scorings agree where they must.

Nothing here loads a checkpoint. The first three figures are properties of the
simulation alone, and the fourth trains its own throwaway networks so that the
comparison is controlled: same init, same batches, same schedule, one target
apart.

What it says on the shipped 175 W corpus
-----------------------------------------
At the defaults (``delta = 0.5``, Hann, ``t >= 0.4 s``)::

    box     target                 beta     kappa_bar [rad/m]
    full    raw dT                 7.762           798.5
    full    dT / (g + delta)       8.294           795.5
    full    dT / (j + delta)       7.596           793.6
    crop    raw dT                 8.010          1504.7
    crop    dT / (g + delta)       8.509          1481.8
    crop    dT / (j + delta)       7.927          1493.6

Three things fall out of that, and the second is the surprise:

1. **The Gaussian quotient is the flatter-tailed target**, and the ``delta`` scan
   says the effect is monotone: ``beta`` climbs the whole way down to
   ``delta = 0.01`` (9.0 on the plate, 9.9 on the crop). Dividing by the beam
   envelope moves power out of the wavenumbers a dense stack reaches last.
2. **Rosenthal's field makes it worse.** ``dT / (j + delta)`` sits *below* the
   raw field at every ``delta``, and falls further the smaller ``delta`` gets.
   The moving-source solution is the better *picture* of the field -- that is the
   whole argument of ``models/cjmlp/laser.py`` -- and it is precisely because it
   is sharp and nearly right that the quotient it leaves behind is harder: the
   ratio panel shows it *adding* high-``|kappa|`` power. This is the same
   inversion that module records for its ``sigma`` sweep, arrived at from the
   spectrum rather than from validation RMSE, and it is worth reading as
   independent support for the claim that a gate wants to be smooth rather than
   accurate.
3. **kappa_bar barely moves** -- under a percent across the whole sweep. The
   spectrum falls eight decades over thirteen bins, so the centroid is pinned to
   the lowest one and cannot say much; ``beta`` and the ratio panel are where the
   signal is. The scan figure prints the span so the autoscaled axis is not
   misread.

The probes agree with 1. At the defaults -- 64x3 for 30 epochs x 200 steps --
whole-grid RMSE ends at **11.32 K** on the raw target and **5.23 K** on
``dT / (g + 0.5)``: a factor of 2.2 from changing nothing but the target. The
``Delta_F`` map is blue at every wavenumber and every epoch -- the normalised
target is ahead from the first epoch, not just at convergence. Those two numbers
are a controlled comparison with each other and nothing else: the probes are
deliberately small and short, so they do not belong beside ``RESULTS.md``.

Where this disagrees with the trained checkpoints, and why
----------------------------------------------------------
Read as above, this script prefers the Gaussian and the checkpoints do not:
``cjmlp-64x3-175W-ex1`` scores 1.181 K against ``cgmlp``'s 1.526 K on the same
split. The two are not measuring the same thing, and ``RESULTS.md``'s beam-window
rows say so plainly -- ``cgmlp`` is **worse than the ungated** ``cmlp`` in the melt
pool (4.862 vs 4.385 K) while beating it on the plate. ``beta`` is a volume
average and the plate is almost entirely cold metal, so it cannot see the ~1% of
the volume where the ranking is settled. Shrink the box and it can::

    crop half-width      raw      /(g+d)    /(j+d)     ranking
    6.00 mm            6.858       7.278     6.830     g > raw > j
    3.00 mm            8.010       8.386     7.947     g > raw > j
    2.00 mm            6.961       7.375     7.003     g >  j  > raw
    1.00 mm            7.046       7.093     7.131     j >  g  > raw
    0.75 mm            6.980       6.735     7.068     j > raw >  g

The crossing sits just inside the 1.697 mm beam radius and holds at
``delta`` = 0.5, 0.721 and 0.787 (the last two are what ``cjmlp`` and ``cgmlp``
actually learn -- neither is the 0.5 they start from). The bottom row is the
beam-window table.

Three mechanisms, none of which ``beta`` on the full plate can express:

* **The Gaussian's advantage is an amplitude rescale, not a shape correction.**
  Away from the beam ``g -> 0``, so the quotient is ``dT/p`` -- the raw field
  scaled by 1/0.787 -- and at the beam it is ``dT/1.787``. Dividing by ``g``
  does one thing over the plate: it compresses the peak-to-background contrast
  by ``(1+p)/p = 2.27``, which mechanically moves power to low ``|kappa|``. It
  has not touched the asymmetry. Inside the pool ``g ~ 1`` everywhere, there is
  no contrast left to compress, and the gain goes negative.
* **The moving-source penalty is a denominator effect.** ``j`` carries the wake,
  the steep front and the decay into the depth, so dividing by it removes a
  genuinely *structured* low-``|kappa|`` component and the remaining spectrum
  tilts up. But that component is the part a dense stack fits in its first few
  epochs anyway; what is left in the pool is smaller and smoother.
* **The error is amplified back through ``F``, and this script only ever looks
  at the target.** The real-space error is ``dT * F * (M - M*)``, so a sharp
  ``F`` magnifies whatever the network gets wrong underneath it. The Gaussian
  peaks *on* the beam while the field peaks 0.24 mm behind it, and the product of
  two steep functions overshoots: ``cgmlp`` predicts 1696.8 K against the solver's
  1651.30 with a 92.6 K worst error, ``cjmlp`` 1654.0 K and 31.1 K. This is the
  failure ``models/cjmlp/laser.py`` records for ``sigma`` = 0.45 mm, and no
  target-side statistic can see it.

What is NOT the cause, measured
-------------------------------
``argmin ||F M + b - Y||^2`` is not ``argmin ||M - (Y-b)/F||^2``. Expanding the
first,

    ``||F M + b - Y||^2 = sum_i F_i^2 (M_i - M*_i)^2``

so the objective the models descend is weighted least squares on the quotient,
with weight ``F^2``, while this script's probe fits the quotient unweighted. That
looked like the answer, and it is not. Isolating the weight needs ``p`` and ``b``
frozen in *both* arms, the repository's own model classes rather than a
look-alike stack, and more than one seed, because the seed spread here is
0.13-0.84 K. With all three::

    gate     objective   seed 42   seed 1   seed 2     mean   spread
    cmlp     gated         1.981    1.253    1.635    1.623    0.728   <- control:
    cmlp     quotient      2.033    1.191    1.672    1.632    0.843      F is
                                                     1.01x               constant
    cgmlp    gated         1.748    1.861    1.730    1.780    0.131
    cgmlp    quotient      2.008    1.771    1.961    1.913    0.237
                                                     1.08x
    cjmlp    gated         1.811    1.436    1.728    1.658    0.376
    cjmlp    quotient      1.800    1.338    1.992    1.710    0.654
                                                     1.03x

The weight is worth 1.03-1.08x, against seed spreads three to six times larger.
It is worth nothing. An earlier version of this docstring reported 1.32x and
1.88x and concluded the weight was the whole story; that came from a single seed
on a hand-built stack which reproduced ``cmlp`` at 2.35 K where the real class
gives 1.69 K, and it is withdrawn.

So the honest state of the question this script was written to answer:

* ``cjmlp`` beats ``cgmlp``, robustly -- 1.072-1.263 against 1.573-2.090 over
  three seeds, non-overlapping.
* **No target-side statistic predicts that.** Radial ``beta``, the centroid,
  band-limited reconstruction weighted and unweighted, the stack's own NTK, the
  crop-size scan and the envelope's reach over the field's energy all rank the
  Gaussian at or above the moving source. These are deterministic computations,
  so no amount of seeding rescues them.
* The ``F^2`` weight does not explain it either (above).
* Neither does the reparametrisation at fixed ``p``: freeze ``p`` and ``b`` and
  the two gates come within each other's spread (1.780 against 1.658).

What is left, untested: freezing ``p`` and ``b`` at the values the free run
converged to makes the model *worse* than letting it find them (``cjmlp`` 1.658
frozen against 1.204 free), so the gap may live in the trajectory ``p`` takes
rather than in its value. ``cgmlp``'s ``p`` climbs from 0.5 to 0.86 and is still
climbing at the end of training; ``cjmlp``'s settles near 0.69. That is a lead,
not a finding.

So ``beta`` is aimed at the wrong object. It says correctly that the quotient is
a more even *target*, and the target is not what separates these models.

Examples::

    python spectrum.py                                   # everything, 175 W
    python spectrum.py --skip-training                   # the three cheap figures
    python spectrum.py --train-analytic source --delta 0.3
    python spectrum.py --crop 0 --window none            # full domain, no window

    # the melt-pool scale, written beside the defaults rather than over them
    python spectrum.py --tag peak --crop 1.0 --delta 0.75 \
                       --heatmap-box crop --train-analytic source
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
from torch import Tensor, nn

from dataset import MM, DATA_ROOT, Grid, find_grid
from models.cgmlp.laser import BEAM_RADIUS, LASER_Y, beam_centre_x, beam_gaussian
from models.cjmlp.laser import moving_source
from models.cjjmlp.laser import moving_source as point_source
from models.csmlp.laser import moving_source as spread_source
from utils import DEFAULT_FIGURES_DIR, resolve_device, seed_everything

# Matches models/cgmlp/train.py; only used to centre the field, so it is the same
# 298 K every model subtracts and not an independent choice.
AMBIENT_TEMPERATURE = 298.0

# Categorical slots 1-3 of the reference palette. Those three are the set that
# clears the all-pairs CVD floor, and line style carries the same distinction, so
# colour is never the only cue.
RAW_COLOUR = "#2a78d6"
GAUSSIAN_COLOUR = "#eb6834"
SOURCE_COLOUR = "#1baf7a"
# Slot 7. Dark enough to separate from slot 1 by lightness as well as hue,
# which matters because this series and the raw one are the two that a reader
# most often wants to tell apart at a glance.
POINT_SOURCE_COLOUR = "#4a3aa7"
# Slot 4. The four-gate set is a line chart with line style as a second
# encoding, so the adjacent pairlist applies and yellow is legal there; its
# legend entry carries numbers, which is the relief the contrast rule asks for.
SPREAD_SOURCE_COLOUR = "#c98500"
INK_SECONDARY = "#52514e"
GRID_COLOUR = "#9a9993"

FIGURE_DPI = 140


# ---------------------------------------------------------------------------
# The analytic factors
# ---------------------------------------------------------------------------


def _ones(coords: Tensor) -> Tensor:
    """``F = 1``: the control, whose quotient is the raw field up to a constant."""
    return torch.ones((coords.size(0), 1), dtype=coords.dtype, device=coords.device)


ANALYTIC = {
    "cmlp": _ones,
    "cgmlp": beam_gaussian,
    "cjmlp": moving_source,
    "cjjmlp": point_source,
    "csmlp": spread_source,
}

ANALYTIC_LABEL = {
    "cmlp": r"cmlp   raw  $\Delta T$",
    "cgmlp": r"cgmlp  $\Delta T / (g + \delta)$",
    "cjmlp": r"cjmlp  $\Delta T / (j + \delta)$",
    "cjjmlp": r"cjjmlp $\Delta T / (j' + \delta)$",
    "csmlp": r"csmlp  $\Delta T / (j_s + \delta)$",
}

ANALYTIC_COLOUR = {
    "cmlp": RAW_COLOUR,
    "cgmlp": GAUSSIAN_COLOUR,
    "cjmlp": SOURCE_COLOUR,
    "cjjmlp": POINT_SOURCE_COLOUR,
    "csmlp": SPREAD_SOURCE_COLOUR,
}

ANALYTIC_STYLE = {"cmlp": "-", "cgmlp": "--", "cjmlp": ":", "cjjmlp": "-.",
                  "csmlp": (0, (3, 1, 1, 1, 1, 1))}

# The letter each factor goes by in the models' own docstrings: `g` for cgmlp's
# Gaussian, `j` for cjmlp's moving-source field.
ANALYTIC_SYMBOL = {"cmlp": "1", "cgmlp": "g", "cjmlp": "j", "cjjmlp": "j'",
                   "csmlp": "js"}


def analytic_volume(name: str, grid: Grid, time_index: int) -> np.ndarray:
    """``[nz, ny, nx]`` of the analytic factor over the whole grid at one time step.

    The laser modules are written against ``[batch, 4]`` of ``(x, y, z, t)`` in
    SI units, so the structured axes are meshed into that layout, evaluated in
    float64 and folded back. 165 025 rows is one comfortable call.
    """
    if name not in ANALYTIC:
        raise ValueError(f"unknown analytic factor {name!r}; have {sorted(ANALYTIC)}")

    z, y, x = np.meshgrid(grid.z, grid.y, grid.x, indexing="ij")
    coords = np.stack(
        [
            x.ravel(),
            y.ravel(),
            z.ravel(),
            np.full(x.size, float(grid.t[time_index])),
        ],
        axis=1,
    )
    # Chunked: csmlp's gate carries 625 sources x 7 images per point, and asking
    # for all 165 025 nodes at once would want tens of gigabytes of intermediate.
    tensor = torch.as_tensor(coords, dtype=torch.float64)
    pieces = [ANALYTIC[name](tensor[s : s + 16384]) for s in range(0, tensor.size(0), 16384)]
    return torch.cat(pieces).reshape(x.shape).numpy()


def analytic_field(name: str, grid: Grid, time_indices: Sequence[int]) -> np.ndarray:
    """``[nt, nz, ny, nx]`` of the analytic factor over the requested time steps."""
    return np.stack([analytic_volume(name, grid, n) for n in time_indices], axis=0)


# ---------------------------------------------------------------------------
# The radial power spectrum
# ---------------------------------------------------------------------------


@dataclass
class RadialSpectrum:
    """A shell-averaged ``|FFT|^2``, its bin centres and how many modes each holds."""

    kappa: np.ndarray  # [bins] shell-mean |kappa| in rad/m
    power: np.ndarray  # [bins] shell-mean power
    counts: np.ndarray  # [bins] modes per shell
    nyquist: float  # pi / dx, the largest fully sampled |kappa|

    @property
    def fit_domain(self) -> np.ndarray:
        """Bins that are populated, at non-zero ``|kappa|``, and inside Nyquist.

        Shells beyond ``pi/dx`` exist -- the corners of the cube reach
        ``sqrt(3)`` times further -- but they are sampled only in those corners,
        so their mean is over a biased subset of directions and does not belong
        in an isotropic fit.
        """
        return (self.counts > 0) & (self.kappa > 0.0) & (self.kappa <= self.nyquist)


def _hann_window(shape: tuple[int, ...]) -> np.ndarray:
    """A separable 3D Hann window, normalised to unit RMS.

    ``np.hanning(n)`` is zero at both ends, which would throw away two whole
    planes of a 25-node axis; ``np.hanning(n + 2)[1:-1]`` tapers to the same
    shape without ever reaching zero. The RMS normalisation keeps the windowed
    field's total power comparable to the unwindowed one, which matters only
    because the figures put the two on the same axis.
    """
    window = np.ones(shape)
    for axis, count in enumerate(shape):
        taper = np.hanning(count + 2)[1:-1]
        window = window * taper.reshape([-1 if i == axis else 1 for i in range(len(shape))])
    return window / math.sqrt(float((window**2).mean()))


@dataclass(frozen=True)
class Transform:
    """How a volume is turned into a radial spectrum: the window and the binning.

    Carried as one object rather than two loose arguments because every function
    below that touches a spectrum has to pass both on unchanged, and a figure
    drawn with one binning beside a figure drawn with another would compare two
    different ``kappa`` axes without saying so.
    """

    window: str = "hann"
    bins: int | None = None  # None -> one coarsest fundamental wavenumber per bin


def radial_power(
    volume: np.ndarray,
    spacing: tuple[float, float, float],
    transform: Transform = Transform(),
) -> RadialSpectrum:
    """Shell-average ``|fftn(volume)|^2`` onto bins of ``|kappa|``.

    ``volume`` is ``[nz, ny, nx]`` and ``spacing`` is ``(dz, dy, dx)`` in metres.
    By default bins are one ``2 pi / L_min`` wide -- the *coarsest* of the three
    fundamental wavenumbers -- so no bin can fall between the modes of the
    shortest axis and come out empty. On the shipped plate that is ``2 pi / 6 mm``,
    set by the thickness, and it is the reason the full 40 mm domain resolves no
    more finely in ``|kappa|`` than the 6 mm crop does: ``Transform.bins`` splits
    the range to Nyquist evenly instead, at the price of shells that may sample
    only the ``x`` axis at low ``|kappa|``.

    Each bin's reported ``kappa`` is the mean ``|kappa|`` of the modes actually
    in it, not the nominal bin centre, which matters for the first few bins where
    the shell is sparse. The DC coefficient is excluded outright rather than
    binned; see the module docstring.
    """
    if volume.ndim != 3:
        raise ValueError(f"volume must be [nz, ny, nx], got {volume.shape}")

    if transform.window == "hann":
        volume = volume * _hann_window(volume.shape)
    elif transform.window != "none":
        raise ValueError(f"unknown window {transform.window!r}; expected 'hann' or 'none'")

    power = np.abs(np.fft.fftn(volume, norm="ortho")) ** 2

    axes = [
        2.0 * np.pi * np.fft.fftfreq(count, step)
        for count, step in zip(volume.shape, spacing)
    ]
    kappa = np.sqrt(
        axes[0][:, None, None] ** 2 + axes[1][None, :, None] ** 2 + axes[2][None, None, :] ** 2
    )

    if transform.bins is None:
        width = max(2.0 * np.pi / (count * step) for count, step in zip(volume.shape, spacing))
    else:
        width = (np.pi / max(spacing)) / transform.bins
    index = np.floor(kappa / width).astype(np.int64)

    keep = np.ones(volume.shape, dtype=bool)
    keep[0, 0, 0] = False  # the DC coefficient
    flat_index = index[keep]
    bins = int(flat_index.max()) + 1

    counts = np.bincount(flat_index, minlength=bins).astype(np.float64)
    total_power = np.bincount(flat_index, weights=power[keep], minlength=bins)
    total_kappa = np.bincount(flat_index, weights=kappa[keep], minlength=bins)

    populated = counts > 0
    mean_power = np.zeros(bins)
    mean_kappa = np.zeros(bins)
    mean_power[populated] = total_power[populated] / counts[populated]
    mean_kappa[populated] = total_kappa[populated] / counts[populated]

    return RadialSpectrum(
        kappa=mean_kappa,
        power=mean_power,
        counts=counts,
        nyquist=float(np.pi / max(spacing)),
    )


def average_spectra(spectra: Sequence[RadialSpectrum]) -> RadialSpectrum:
    """Mean power per bin across time steps, on a shared ``kappa`` axis.

    Every spectrum must come from the same box shape and spacing -- the crop
    follows the beam but never changes size, so it does -- and that is asserted
    rather than assumed, because a silent mismatch would average two different
    ``kappa`` axes into a plausible-looking third one.
    """
    if not spectra:
        raise ValueError("no spectra to average")
    first = spectra[0]
    for other in spectra[1:]:
        if other.power.shape != first.power.shape:
            raise ValueError("spectra disagree in bin count; boxes are not the same shape")
    return RadialSpectrum(
        kappa=first.kappa,
        power=np.mean([spectrum.power for spectrum in spectra], axis=0),
        counts=first.counts,
        nyquist=first.nyquist,
    )


@dataclass
class SpectralSummary:
    """``beta``, its fit quality, and the centroid of one radial spectrum."""

    beta: float
    r_squared: float
    centroid: float  # kappa_bar [rad/m]
    fitted_bins: int

    def __str__(self) -> str:
        return (
            f"beta={self.beta:6.3f} (R^2={self.r_squared:.3f}, {self.fitted_bins} bins)  "
            f"kappa_bar={self.centroid:9.1f} rad/m"
        )


def summarise(
    spectrum: RadialSpectrum, fit_lo: float = 0.0, fit_hi: float = 1.0
) -> SpectralSummary:
    """Fit ``P ~ kappa^-beta`` in log-log and take the centroid over the same bins.

    ``fit_lo`` and ``fit_hi`` bracket the fit as fractions of Nyquist. Bins whose
    power is zero -- possible when a windowed crop underflows at the highest
    wavenumbers -- are dropped, since their logarithm does not exist and keeping
    them would be a choice about how to represent ``-inf``.
    """
    selected = spectrum.fit_domain & (spectrum.power > 0.0)
    selected &= spectrum.kappa >= fit_lo * spectrum.nyquist
    selected &= spectrum.kappa <= fit_hi * spectrum.nyquist
    if selected.sum() < 3:
        raise ValueError("fewer than three usable bins in the fit range")

    log_kappa = np.log10(spectrum.kappa[selected])
    log_power = np.log10(spectrum.power[selected])
    slope, intercept = np.polyfit(log_kappa, log_power, deg=1)

    residual = log_power - (slope * log_kappa + intercept)
    spread = log_power - log_power.mean()
    r_squared = 1.0 - float((residual**2).sum() / (spread**2).sum())

    weight = spectrum.power[selected]
    centroid = float((spectrum.kappa[selected] * weight).sum() / weight.sum())

    return SpectralSummary(
        beta=float(-slope),
        r_squared=r_squared,
        centroid=centroid,
        fitted_bins=int(selected.sum()),
    )


# ---------------------------------------------------------------------------
# Boxes: the whole plate, or a cube that follows the beam
# ---------------------------------------------------------------------------


def _centred_slice(axis: np.ndarray, centre: float, half_nodes: int) -> slice:
    """``2 * half_nodes + 1`` nodes of ``axis`` around ``centre``, shifted to fit.

    Shifted rather than shrunk: every time step has to produce the same box
    shape or the spectra cannot be averaged, so a window that would hang off the
    end slides back inside instead of being clipped.
    """
    count = axis.size
    span = 2 * half_nodes + 1
    if span >= count:
        return slice(0, count)
    nearest = int(np.abs(axis - centre).argmin())
    start = min(max(nearest - half_nodes, 0), count - span)
    return slice(start, start + span)


def beam_box(grid: Grid, time_index: int, half_width: float) -> tuple[slice, slice, slice]:
    """``(z, y, x)`` slices of a cube of half-width ``half_width`` m on the beam.

    ``z`` is never cropped. The plate is 6 mm thick against a 40 mm scan, so the
    depth is already the short axis, and cutting it would only coarsen the
    ``kappa`` grid without removing any of the cold plate the crop is there to
    remove. With the default 3 mm half-width and the shipped 0.25 mm grid this
    returns exactly the 25 x 25 x 25 cube.
    """
    dx, dy, _, _ = grid.spacing
    if abs(dx - dy) > 1e-12:
        raise ValueError("the crop assumes dx == dy; this grid is anisotropic in plane")
    half_nodes = int(round(half_width / dx))
    return (
        slice(0, grid.z.size),
        _centred_slice(grid.y, LASER_Y, half_nodes),
        _centred_slice(grid.x, float(beam_centre_x(grid.t[time_index])), half_nodes),
    )


@dataclass
class Box:
    """A named way of cutting a volume out of the grid at a given time step."""

    name: str
    label: str
    half_width: float | None  # None -> the whole plate

    def slices(self, grid: Grid, time_index: int) -> tuple[slice, slice, slice]:
        if self.half_width is None:
            return (slice(None), slice(None), slice(None))
        return beam_box(grid, time_index, self.half_width)

    def shape(self, grid: Grid, time_index: int) -> tuple[int, int, int]:
        z, y, x = self.slices(grid, time_index)
        return (
            len(range(*z.indices(grid.z.size))),
            len(range(*y.indices(grid.y.size))),
            len(range(*x.indices(grid.x.size))),
        )


def field_spectrum(
    field: np.ndarray,
    grid: Grid,
    time_indices: Sequence[int],
    box: Box,
    transform: Transform,
) -> RadialSpectrum:
    """Time-averaged radial spectrum of a ``[nt, nz, ny, nx]`` field over ``box``."""
    dx, dy, dz, _ = grid.spacing
    spectra = []
    for position, time_index in enumerate(time_indices):
        z, y, x = box.slices(grid, time_index)
        spectra.append(radial_power(field[position, z, y, x], (dz, dy, dx), transform))
    return average_spectra(spectra)


# ---------------------------------------------------------------------------
# The targets
# ---------------------------------------------------------------------------


def normalised_target(rise: np.ndarray, factor: np.ndarray, delta: float) -> np.ndarray:
    """``Delta T / (F + delta)``.

    ``delta`` must be positive. Both analytic factors are non-negative and
    underflow to exactly zero far from the beam, so ``delta`` is the only thing
    keeping the quotient finite -- which is precisely the role ``p`` plays in
    ``G = g + p``, and why ``delta = 0`` is not a point on the scan but its
    unreachable limit.
    """
    if delta <= 0.0:
        raise ValueError(f"delta must be positive, got {delta}")
    return rise / (factor + delta)


# ---------------------------------------------------------------------------
# Figure 1 -- the spectra themselves
# ---------------------------------------------------------------------------


def draw_spectra(
    grid: Grid,
    rise: np.ndarray,
    factors: dict[str, np.ndarray],
    time_indices: Sequence[int],
    boxes: Sequence[Box],
    names: Sequence[str],
    delta: float,
    transform: Transform,
    fit_lo: float,
    fit_hi: float,
) -> tuple[Figure, dict[tuple[str, str], SpectralSummary]]:
    """``P(|kappa|)`` per normalisation, one column per box, with the fits drawn on.

    The lower row is the same three curves divided by the raw one. It is there
    because the upper row is, honestly, three lines on top of each other: the
    normalisations move a few tens of percent of the power around, which is
    invisible against six decades of decay and is exactly the quantity in
    question.
    """
    figure, axes = plt.subplots(
        2,
        len(boxes),
        figsize=(6.4 * len(boxes), 7.6),
        squeeze=False,
        sharex="col",
        height_ratios=(2.0, 1.0),
        layout="constrained",
    )
    summaries: dict[tuple[str, str], SpectralSummary] = {}

    for column, box in enumerate(boxes):
        upper, lower = axes[0][column], axes[1][column]
        curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for name in names:
            target = (
                rise if name == "cmlp" else normalised_target(rise, factors[name], delta)
            )
            spectrum = field_spectrum(target, grid, time_indices, box, transform)
            summary = summarise(spectrum, fit_lo, fit_hi)
            summaries[(box.name, name)] = summary

            selected = spectrum.fit_domain & (spectrum.power > 0.0)
            curves[name] = (spectrum.kappa[selected], spectrum.power[selected])
            colour = ANALYTIC_COLOUR[name]
            upper.loglog(
                *curves[name],
                linestyle=ANALYTIC_STYLE[name],
                color=colour,
                linewidth=2.0,
                label=(
                    f"{ANALYTIC_LABEL[name]}   "
                    rf"$\beta$={summary.beta:.2f},  "
                    rf"$\bar\kappa$={summary.centroid:.0f}"
                ),
            )
            # The centroid is the number that survives a spectrum which is not a
            # clean power law, so it is drawn rather than only tabulated.
            upper.axvline(summary.centroid, color=colour, linewidth=1.0, alpha=0.45)

        if "cmlp" in curves:
            reference_kappa, reference_power = curves["cmlp"]
            lower.axhline(1.0, color=RAW_COLOUR, linewidth=2.0)
            for name in names:
                if name == "cmlp":
                    continue
                kappa, power = curves[name]
                shared = min(kappa.size, reference_kappa.size)
                lower.semilogx(
                    kappa[:shared],
                    power[:shared] / reference_power[:shared],
                    linestyle=ANALYTIC_STYLE[name],
                    color=ANALYTIC_COLOUR[name],
                    linewidth=2.0,
                    marker="o",
                    markersize=4.0,
                )
            lower.set_yscale("log")
            lower.set_ylabel("ratio to raw" if column == 0 else "")
        else:
            lower.set_visible(False)

        if fit_lo > 0.0 or fit_hi < 1.0:
            # Only worth drawing when the fit sees less than the plotted range;
            # at the defaults the two coincide and the shading would say nothing.
            nyquist = field_spectrum(rise, grid, time_indices, box, transform).nyquist
            for axis in (upper, lower):
                axis.axvspan(
                    fit_lo * nyquist, fit_hi * nyquist, color=GRID_COLOUR, alpha=0.12, zorder=0
                )

        shape = box.shape(grid, time_indices[0])
        upper.set_title(
            f"{box.label}  ({shape[2]} x {shape[1]} x {shape[0]} nodes)",
            fontsize=11,
            color=INK_SECONDARY,
        )
        lower.set_xlabel(r"$|\kappa|$  [rad m$^{-1}$]")
        if column == 0:
            upper.set_ylabel(r"shell-mean $|\hat{T}|^2$")
        for axis in (upper, lower):
            axis.grid(True, which="both", linewidth=0.4, alpha=0.22, color=GRID_COLOUR)
            axis.set_axisbelow(True)
        upper.legend(fontsize=9, framealpha=0.9, loc="lower left")

    figure.suptitle(
        rf"Radial power spectrum of the learning target,  $\delta$ = {delta:g},  "
        f"window = {transform.window}   "
        r"(larger $\beta$ / smaller $\bar\kappa$ = easier)",
        fontsize=12,
    )
    return figure, summaries


# ---------------------------------------------------------------------------
# Figure 2 -- sweeping the gate floor
# ---------------------------------------------------------------------------


def draw_delta_scan(
    grid: Grid,
    rise: np.ndarray,
    factors: dict[str, np.ndarray],
    time_indices: Sequence[int],
    boxes: Sequence[Box],
    names: Sequence[str],
    deltas: Sequence[float],
    transform: Transform,
    fit_lo: float,
    fit_hi: float,
) -> Figure:
    """``beta(delta)`` and ``kappa_bar(delta)``, against the raw field as a floor line.

    Two panels tall rather than one panel with two y-axes: ``beta`` is
    dimensionless and ``kappa_bar`` is in rad/m, and putting them on a shared
    frame would invite reading a crossing that means nothing.
    """
    figure, axes = plt.subplots(
        2, len(boxes), figsize=(6.0 * len(boxes), 7.4), squeeze=False, sharex=True,
        layout="constrained",
    )

    for column, box in enumerate(boxes):
        raw = summarise(
            field_spectrum(rise, grid, time_indices, box, transform), fit_lo, fit_hi
        )
        for row, (value, label) in enumerate(
            ((raw.beta, r"$\beta$"), (raw.centroid, r"$\bar\kappa$  [rad m$^{-1}$]"))
        ):
            axes[row][column].axhline(
                value,
                color=RAW_COLOUR,
                linestyle="-",
                linewidth=2.0,
                label=r"raw $\Delta T$  ($\delta \to \infty$)",
            )
            axes[row][column].set_ylabel(label if column == 0 else "")

        span: list[float] = []
        for name in names:
            if name == "cmlp":
                continue
            betas, centroids = [], []
            for delta in deltas:
                target = normalised_target(rise, factors[name], delta)
                summary = summarise(
                    field_spectrum(target, grid, time_indices, box, transform), fit_lo, fit_hi
                )
                betas.append(summary.beta)
                centroids.append(summary.centroid)
            span.extend(centroids)
            for row, values in enumerate((betas, centroids)):
                axes[row][column].plot(
                    deltas,
                    values,
                    linestyle=ANALYTIC_STYLE[name],
                    color=ANALYTIC_COLOUR[name],
                    linewidth=2.0,
                    marker="o",
                    markersize=4.0,
                    label=ANALYTIC_LABEL[name],
                )

        # The spectrum falls eight decades over thirteen bins, so the centroid is
        # pinned to the lowest one and everything below moves by well under a
        # percent. Saying by how much keeps the panel's autoscaled y-axis from
        # reading as a large effect.
        if span:
            axes[1][column].annotate(
                f"raw {raw.centroid:.1f} rad/m;  sweep spans "
                f"{100 * (max(span) - min(span)) / raw.centroid:.2f}% of it",
                xy=(0.03, 0.06),
                xycoords="axes fraction",
                fontsize=8.5,
                color=INK_SECONDARY,
            )

        axes[0][column].set_title(box.label, fontsize=11, color=INK_SECONDARY)
        axes[1][column].set_xlabel(r"gate floor  $\delta$")
        for row in range(2):
            axes[row][column].set_xscale("log")
            axes[row][column].grid(True, which="both", linewidth=0.4, alpha=0.22, color=GRID_COLOUR)
            axes[row][column].set_axisbelow(True)
        # The centroid moves by well under a percent over the whole sweep, so a
        # log axis would spend its ticks on the mantissa; linear reads directly.
        axes[0][column].legend(fontsize=9, framealpha=0.9)

    figure.suptitle(
        r"Sweeping the gate floor $\delta$ of  $\Delta T / (F + \delta)$"
        "\n"
        r"above the line = easier than the raw field ($\beta$);  below it = easier ($\bar\kappa$)",
        fontsize=12,
    )
    return figure


# ---------------------------------------------------------------------------
# Figure 3 -- shrinking the box until it is the melt pool
# ---------------------------------------------------------------------------


def draw_crop_scan(
    grid: Grid,
    rise: np.ndarray,
    factors: dict[str, np.ndarray],
    time_indices: Sequence[int],
    names: Sequence[str],
    half_widths: Sequence[float],
    delta: float,
    transform: Transform,
    fit_lo: float,
    fit_hi: float,
    marker: float | None = None,
    thin_bins: int = 6,
) -> Figure:
    """``beta`` and ``kappa_bar`` as the box shrinks onto the beam.

    This is the figure that reconciles the other two with ``RESULTS.md``. Read
    over the whole plate the Gaussian quotient is the easier target and the
    moving-source quotient the harder one; the trained checkpoints rank the two
    the other way round, and the beam-window rows of ``RESULTS.md`` say why they
    can both be true -- ``cgmlp`` is *worse than ungated* ``cmlp`` in the melt
    pool (4.862 vs 4.385 K) while beating it on the plate (1.518 vs 1.503 K).
    ``beta`` is a volume average, and the plate is almost entirely cold metal, so
    a statistic taken over it cannot see the 1% of the volume where the ranking
    is decided. Shrink the box and it can.

    The middle panel is the one to read: ``beta`` minus the raw field's ``beta``
    is what changes sign, and three near-parallel curves in the left panel hide
    a crossing that this one states.

    Two honest caveats are drawn on rather than left to the reader. The shaded
    band at small half-widths is where the fit has fewer than ``thin_bins``
    points and its slope should not be trusted on its own. And the box is only
    cropped **in plane** -- :func:`beam_box` never cuts ``z`` -- so at 0.75 mm it
    is a 7 x 7 x 25 column running down to the cold bottom face, not a cube on
    the pool; the in-plane extent is what sets the bin width, which is why the
    bins run out.
    """
    figure, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), squeeze=False, layout="constrained")
    axis_beta, axis_delta, axis_centroid = axes[0]

    betas: dict[str, list[float]] = {name: [] for name in names}
    centroids: dict[str, list[float]] = {name: [] for name in names}
    bins: list[int] = []

    for half_width in half_widths:
        box = Box("scan", f"+/- {half_width:g} mm", half_width * MM)
        thinnest = 10**9
        for name in names:
            target = (
                rise if name == "cmlp" else normalised_target(rise, factors[name], delta)
            )
            summary = summarise(
                field_spectrum(target, grid, time_indices, box, transform), fit_lo, fit_hi
            )
            betas[name].append(summary.beta)
            centroids[name].append(summary.centroid)
            thinnest = min(thinnest, summary.fitted_bins)
        bins.append(thinnest)

    thin = [width for width, count in zip(half_widths, bins) if count < thin_bins]
    if thin:
        for axis in (axis_beta, axis_delta, axis_centroid):
            axis.axvspan(
                min(half_widths) * 0.9,
                max(thin) * 1.05,
                color=GRID_COLOUR,
                alpha=0.14,
                zorder=0,
            )

    for name in names:
        style = dict(
            color=ANALYTIC_COLOUR[name], linewidth=2.0, marker="o", markersize=4.5
        )
        axis_beta.plot(half_widths, betas[name], linestyle=ANALYTIC_STYLE[name],
                       label=ANALYTIC_LABEL[name], **style)
        axis_centroid.plot(half_widths, centroids[name],
                           linestyle=ANALYTIC_STYLE[name], **style)
        if name != "cmlp" and "cmlp" in betas:
            axis_delta.plot(
                half_widths,
                np.array(betas[name]) - np.array(betas["cmlp"]),
                linestyle=ANALYTIC_STYLE[name],
                label=ANALYTIC_LABEL[name],
                **style,
            )
    if "cmlp" in betas:
        axis_delta.axhline(0.0, color=RAW_COLOUR, linewidth=2.0, label=r"raw $\Delta T$")

    for axis in (axis_beta, axis_delta, axis_centroid):
        axis.axvline(BEAM_RADIUS / MM, color=INK_SECONDARY, linewidth=1.2, linestyle=(0, (6, 3)))
        if marker:
            axis.axvline(marker, color=INK_SECONDARY, linewidth=1.0, alpha=0.5)
        axis.set_xscale("log")
        axis.set_xlim(min(half_widths) * 0.9, max(half_widths) * 1.1)
        # Ticks on the sampled widths themselves, in millimetres. The default log
        # locator would label these 10^0 and 2 x 10^0, which is the wrong unit to
        # think in for a box measured against a 1.7 mm beam.
        axis.xaxis.set_major_locator(FixedLocator(list(half_widths)))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.tick_params(axis="x", labelsize=8)
        axis.set_xlabel("crop half-width  [mm]")
        axis.grid(True, which="both", linewidth=0.4, alpha=0.22, color=GRID_COLOUR)
        axis.set_axisbelow(True)

    axis_beta.set_ylabel(r"$\beta$")
    axis_delta.set_ylabel(r"$\beta - \beta_{\rm raw}$")
    axis_centroid.set_ylabel(r"$\bar\kappa$  [rad m$^{-1}$]")
    axis_beta.set_title("decay exponent", fontsize=11, color=INK_SECONDARY)
    axis_delta.set_title(
        "the same, against the raw field  (above 0 = easier)", fontsize=11, color=INK_SECONDARY
    )
    axis_centroid.set_title("spectral centroid", fontsize=11, color=INK_SECONDARY)
    axis_beta.legend(fontsize=9, framealpha=0.9, loc="upper right")
    axis_beta.annotate(
        f"dashed rule: beam radius {BEAM_RADIUS / MM:.2f} mm\n"
        f"shaded: fewer than {thin_bins} bins in the fit",
        xy=(0.03, 0.97),
        xycoords="axes fraction",
        verticalalignment="top",
        fontsize=8.5,
        color=INK_SECONDARY,
    )

    figure.suptitle(
        rf"Shrinking the box onto the beam,  $\delta$ = {delta:g}   "
        "(in plane only -- z is never cropped)"
        "\n"
        r"$\beta$ sawtooths because the bin count steps with the box; all three targets "
        "share a box, so it cancels in the middle panel -- read that one",
        fontsize=12,
    )
    return figure


# ---------------------------------------------------------------------------
# Figure 4 -- what a network actually learns, wavenumber by wavenumber
# ---------------------------------------------------------------------------


def build_stack(hidden: Sequence[int], activation: type[nn.Module] = nn.SiLU) -> nn.Sequential:
    """The plain ``(t, z, y, x) -> 1`` stack both probes share.

    Deliberately the same shape as ``cmlp``/``cgmlp`` at ``--hidden 64 64 64``, and
    deliberately ungated: the gate is what the *target* already carries here, so
    putting one in the network too would measure the two things at once.
    """
    layers: list[nn.Module] = []
    current = 4
    for width in hidden:
        layers.append(nn.Linear(current, width))
        layers.append(activation())
        current = width
    layers.append(nn.Linear(current, 1))
    return nn.Sequential(*layers)


@torch.no_grad()
def predict_all(network: nn.Module, inputs: Tensor, chunk: int = 262144) -> Tensor:
    """``[N]`` predictions over every grid point, in chunks that fit on the device."""
    pieces = [network(inputs[start : start + chunk]) for start in range(0, inputs.size(0), chunk)]
    return torch.cat(pieces, dim=0).squeeze(-1)


@dataclass
class ProbeRun:
    """One trained probe: what it was fitted to, and how its error spectrum moved."""

    label: str
    colour: str
    own: np.ndarray  # [epochs, bins] Delta_F in the network's own target
    physical: np.ndarray  # [epochs, bins] Delta_F after mapping back to Delta T
    kappa: np.ndarray  # [bins]
    rmse: np.ndarray  # [epochs] in Kelvin


def spectral_error(
    prediction: np.ndarray,
    target: np.ndarray,
    grid: Grid,
    time_indices: Sequence[int],
    box: Box,
    transform: Transform,
) -> np.ndarray:
    """``Delta_F(|kappa|) = P[prediction - target] / P[target]``, time-averaged.

    The ratio is taken between the two *time-averaged* spectra rather than
    averaged over per-step ratios: an early time step whose target power is
    nearly zero at high ``|kappa|`` would otherwise contribute a ratio of two
    small numbers with the weight of a real measurement.
    """
    error = field_spectrum(prediction - target, grid, time_indices, box, transform)
    truth = field_spectrum(target, grid, time_indices, box, transform)
    ratio = np.full(truth.power.shape, np.nan)
    usable = truth.fit_domain & (truth.power > 0.0)
    ratio[usable] = error.power[usable] / truth.power[usable]
    return ratio


def train_probe(
    label: str,
    colour: str,
    inputs: Tensor,
    target: Tensor,
    scale_to_kelvin: Tensor,
    rise: np.ndarray,
    grid: Grid,
    time_indices: Sequence[int],
    box: Box,
    transform: Transform,
    hidden: Sequence[int],
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> ProbeRun:
    """Fit one probe and record its error spectrum after every epoch.

    ``seed`` is re-applied here rather than once at the top of the run, so both
    probes start from bit-identical weights and see the same batch indices. The
    only difference between them is ``target``, which is the whole point.

    ``scale_to_kelvin`` is what turns the network's dimensionless output back
    into a temperature rise: ``dT`` for the raw probe, ``dT * (F + delta)`` for
    the normalised one. Multiplying it back is how the second row of the figure
    asks whether an easier target is still an easier *problem*.
    """
    torch.manual_seed(seed)
    network = build_stack(hidden).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * steps_per_epoch
    )
    generator = torch.Generator(device=device).manual_seed(seed)

    target_grid = target.squeeze(-1).reshape(len(time_indices), *rise.shape[1:]).cpu().numpy()
    own_history, physical_history, rmse_history = [], [], []

    for epoch in range(1, epochs + 1):
        network.train()
        for _ in range(steps_per_epoch):
            index = torch.randint(
                0, inputs.size(0), (batch_size,), generator=generator, device=device
            )
            loss = (network(inputs[index]) - target[index]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        network.eval()
        prediction = predict_all(network, inputs)
        volume = prediction.reshape(len(time_indices), *rise.shape[1:]).cpu().numpy()
        kelvin = (
            (prediction * scale_to_kelvin.squeeze(-1))
            .reshape(len(time_indices), *rise.shape[1:])
            .cpu()
            .numpy()
        )

        own_history.append(
            spectral_error(volume, target_grid, grid, time_indices, box, transform)
        )
        physical_history.append(
            spectral_error(kelvin, rise, grid, time_indices, box, transform)
        )
        rmse_history.append(float(np.sqrt(((kelvin - rise) ** 2).mean())))
        print(
            f"[{label:>18s}] epoch {epoch:3d}/{epochs}  "
            f"train={loss.item():.4e}  grid RMSE={rmse_history[-1]:8.3f} K"
        )

    reference = field_spectrum(rise, grid, time_indices, box, transform)
    return ProbeRun(
        label=label,
        colour=colour,
        own=np.stack(own_history, axis=0),
        physical=np.stack(physical_history, axis=0),
        kappa=reference.kappa,
        rmse=np.array(rmse_history),
    )


def _diverging(values: np.ndarray) -> TwoSlopeNorm:
    """A colour scale centred on zero that spends its range where the data is.

    ``Delta_F`` is bounded above by roughly 1 -- an error can be as large as the
    signal but rarely much larger -- and reaches far below it, so a symmetric
    scale would leave most of the warm half unused and compress the part of the
    map that carries the answer. The small floors keep the norm valid when a run
    happens to sit entirely on one side.
    """
    finite = values[np.isfinite(values)]
    return TwoSlopeNorm(
        vmin=min(float(finite.min()), -0.05), vcenter=0.0, vmax=max(float(finite.max()), 0.05)
    )


def draw_spectral_error(probes: tuple[ProbeRun, ProbeRun], box: Box) -> Figure:
    """The ``(epoch, |kappa|)`` heatmaps, two scorings tall, with their ratio.

    Colour is diverging about ``Delta_F = 1`` because 1 is a real boundary and
    not a midpoint of convenience: below it the network has captured more of that
    wavenumber than it has missed, above it the error at that wavenumber is
    larger than the signal. The map is drawn in ``log10``, so the neutral is 0
    and the two hues are "learned" and "not learned".
    """
    raw, norm = probes
    rows = (("own target", "own"), (r"$\Delta T$", "physical"))

    figure, axes = plt.subplots(
        2, 3, figsize=(16.0, 8.4), squeeze=False, sharex=True, sharey=True,
        layout="constrained",
    )
    usable = np.isfinite(raw.own).any(axis=0) & np.isfinite(norm.own).any(axis=0)
    # Cell edges are the geometric midpoints, because the axis is logarithmic and
    # arithmetic midpoints would put the first bins visibly off their own centres.
    log_kappa = np.log10(raw.kappa[usable])
    midpoints = 0.5 * (log_kappa[1:] + log_kappa[:-1])
    edges_x = 10.0 ** np.concatenate(
        [
            [2.0 * log_kappa[0] - midpoints[0]],
            midpoints,
            [2.0 * log_kappa[-1] - midpoints[-1]],
        ]
    )
    edges_y = np.arange(raw.own.shape[0] + 1) + 0.5

    # One scale for the two Delta_F columns and one for the difference column,
    # each taken over both rows at once. Fitting a scale to each row separately
    # would make "scored in its own target" and "scored in Delta T" look alike
    # however far apart their numbers were, and the point of drawing them
    # together is that they are not.
    panels = {
        attribute: (
            np.log10(np.clip(getattr(raw, attribute)[:, usable], 1e-8, None)),
            np.log10(np.clip(getattr(norm, attribute)[:, usable], 1e-8, None)),
        )
        for _, attribute in rows
    }
    absolute_scale = _diverging(
        np.concatenate([side.ravel() for pair in panels.values() for side in pair])
    )
    difference_scale = _diverging(
        np.concatenate([(pair[1] - pair[0]).ravel() for pair in panels.values()])
    )

    for row, (row_label, attribute) in enumerate(rows):
        left, right = panels[attribute]
        norm_scale = absolute_scale

        for column, (values, title) in enumerate(
            ((left, raw.label), (right, norm.label))
        ):
            mesh = axes[row][column].pcolormesh(
                edges_x,
                edges_y,
                values,
                cmap="RdBu_r",
                norm=norm_scale,
                shading="flat",
            )
            axes[row][column].set_title(
                f"{title}   scored in {row_label}", fontsize=11, color=INK_SECONDARY
            )
        figure.colorbar(
            mesh,
            ax=[axes[row][0], axes[row][1]],
            label=r"$\log_{10}\ \Delta_F(|\kappa|)$",
            pad=0.02,
        )

        # Where the normalised target is ahead. Same colour convention as the two
        # panels beside it -- less error is blue -- so a blue cell here is the
        # gate winning that wavenumber at that epoch.
        ratio = right - left
        mesh = axes[row][2].pcolormesh(
            edges_x, edges_y, ratio, cmap="RdBu_r", norm=difference_scale, shading="flat"
        )
        axes[row][2].set_title(
            "normalised - raw  (blue = gate wins)", fontsize=11, color=INK_SECONDARY
        )
        figure.colorbar(mesh, ax=axes[row][2], label=r"$\Delta \log_{10} \Delta_F$", pad=0.02)

    for column in range(3):
        axes[1][column].set_xlabel(r"$|\kappa|$  [rad m$^{-1}$]")
        axes[0][column].set_xscale("log")
    for row in range(2):
        axes[row][0].set_ylabel("epoch")

    figure.suptitle(
        r"$\Delta_F(|\kappa|) = P[\hat{T} - T] / P[T]$ through training, on "
        f"{box.label.lower()}"
        "\n"
        "the raw column repeats between rows by construction -- its two targets differ "
        "by a constant",
        fontsize=12,
    )
    return figure


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="spectrum.py", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_ROOT / "train_175W",
        help="directory holding the .npy to analyse (default: the 175 W split the "
        "cgmlp/cjmlp checkpoints were trained on)",
    )
    parser.add_argument("--power", type=float, default=175.0, help="which file, by laser power")
    parser.add_argument(
        "--exclude",
        type=int,
        default=1,
        metavar="N",
        help="drop the first N time steps. The default drops t = 0, where the plate "
        "is uniformly ambient and the spectrum of Delta T is identically zero",
    )
    parser.add_argument(
        "--analytic",
        nargs="+",
        choices=tuple(ANALYTIC),
        default=["cmlp", "cgmlp", "cjmlp", "cjjmlp", "csmlp"],
        help="which factors to put on the spectrum figure; 'one' is the raw field",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.5,
        help="the gate floor p of G = F + p, at which the spectra and the probes "
        "are taken. The default is the value every model *starts* from, not the "
        "one any of them learns -- the learned floors differ per gate (cgmlp "
        "0.787, cjmlp 0.681, cjjmlp 0.662, csmlp 0.000001), so holding one value "
        "across all of them is what makes the comparison a comparison. --delta-scan "
        "sweeps it; see quotient.py for the per-model figure at the learned values",
    )
    parser.add_argument(
        "--delta-scan",
        type=float,
        nargs="+",
        default=None,
        help="values of delta for the scan figure (default: 12 points, 0.01 to 10)",
    )
    parser.add_argument(
        "--crop",
        type=float,
        default=3.0,
        metavar="MM",
        help="half-width in mm of the cube that follows the beam; 0 analyses only "
        "the full plate",
    )
    parser.add_argument(
        "--crop-scan",
        type=float,
        nargs="+",
        default=[0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        metavar="MM",
        help="crop half-widths, in mm, for the box-shrinking figure. The default "
        "brackets the 1.697 mm beam radius on both sides, which is where the "
        "ranking of the two gates changes hands",
    )
    parser.add_argument("--window", choices=("hann", "none"), default="hann")
    parser.add_argument(
        "--bins",
        type=int,
        default=None,
        help="split |kappa| up to Nyquist into this many equal bins. The default "
        "instead makes each bin one coarsest fundamental wavenumber wide "
        "(2 pi / 6 mm here, set by the plate thickness), which guarantees every "
        "bin is populated but caps the full domain at ~12 bins",
    )
    parser.add_argument(
        "--fit-lo",
        type=float,
        default=0.0,
        help="lower end of the beta fit, as a fraction of Nyquist",
    )
    parser.add_argument(
        "--fit-hi",
        type=float,
        default=1.0,
        help="upper end of the beta fit, as a fraction of Nyquist",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="draw only the three figures that need no network",
    )
    parser.add_argument(
        "--train-analytic",
        choices=("cgmlp", "cjmlp", "cjjmlp", "csmlp"),
        default="cgmlp",
        help="which normalisation the second probe is trained on",
    )
    parser.add_argument(
        "--heatmap-box",
        choices=("full", "crop"),
        default="full",
        help="which box the Delta_F heatmap is measured over. The full plate has "
        "the finer kappa axis and is the field the model actually has to fit",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 64])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="label folded into every output filename as '-<tag>', so a second run "
        "at different settings lands beside the first instead of on top of it",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_FIGURES_DIR / "analysis",
        help="directory the figures are written to",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # Appended to every stem, so a second run at a different crop lands beside
    # the first rather than on top of it.
    tag = f"-{args.tag}" if args.tag else ""
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = Transform(window=args.window, bins=args.bins)
    grid = find_grid(args.data_dir, args.power)
    time_indices = list(range(args.exclude, grid.t.size))
    if not time_indices:
        raise ValueError(f"--exclude {args.exclude} leaves no time steps of {grid.t.size}")

    rise = grid.temperature[time_indices] - AMBIENT_TEMPERATURE
    # A step where the plate is still uniformly ambient has an identically zero
    # spectrum, and every ratio taken against it would be 0/0. Dropping it is not
    # a modelling choice, it is the only thing that is defined.
    live = [n for n in range(len(time_indices)) if np.abs(rise[n]).max() > 1e-9]
    if len(live) != len(time_indices):
        dropped = [n for n in time_indices if time_indices.index(n) not in live]
        print(f"[setup] dropping time steps {dropped}: Delta T is identically zero there")
        time_indices = [time_indices[n] for n in live]
        rise = rise[live]

    factors = {
        name: analytic_field(name, grid, time_indices)
        for name in args.analytic
        if name != "cmlp"
    }
    if not args.skip_training and args.train_analytic not in factors:
        factors[args.train_analytic] = analytic_field(args.train_analytic, grid, time_indices)

    boxes = [Box("full", "full plate", None)]
    if args.crop > 0.0:
        boxes.append(Box("crop", f"+/- {args.crop:g} mm on the beam", args.crop * MM))

    print(f"[setup] {grid.name}  P = {grid.power:g} W  {grid.field_shape} nodes")
    print(f"[setup] times {[f'{grid.t[n]:g}' for n in time_indices]} s")
    print(f"[setup] spacing {tuple(f'{s * 1e3:g} mm' for s in grid.spacing[:3])}")
    print(f"[setup] delta = {args.delta:g}   window = {args.window}")
    for box in boxes:
        shape = box.shape(grid, time_indices[0])
        print(f"[setup] box '{box.name}': {shape[2]} x {shape[1]} x {shape[0]} nodes")

    # -- figure 1 ------------------------------------------------------------
    figure, summaries = draw_spectra(
        grid, rise, factors, time_indices, boxes, args.analytic,
        args.delta, transform, args.fit_lo, args.fit_hi,
    )
    path = out_dir / f"spectrum_P{grid.power:g}_d{args.delta:g}{tag}_{stamp}.png"
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"[done] {path}")

    print("\n  box        target                   summary")
    print("  " + "-" * 78)
    for (box_name, name), summary in summaries.items():
        print(f"  {box_name:<10s} {name:<24s} {summary}")

    # -- figure 2 ------------------------------------------------------------
    deltas = args.delta_scan or list(np.logspace(-2.0, 1.0, 12))
    figure = draw_delta_scan(
        grid, rise, factors, time_indices, boxes,
        [name for name in args.analytic if name != "cmlp"],
        deltas, transform, args.fit_lo, args.fit_hi,
    )
    path = out_dir / f"delta-scan_P{grid.power:g}{tag}_{stamp}.png"
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"\n[done] {path}")

    # -- figure 3 ------------------------------------------------------------
    figure = draw_crop_scan(
        grid, rise, factors, time_indices, args.analytic, args.crop_scan,
        args.delta, transform, args.fit_lo, args.fit_hi,
        marker=args.crop if args.crop > 0.0 else None,
    )
    path = out_dir / f"cropscan_P{grid.power:g}_d{args.delta:g}{tag}_{stamp}.png"
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"[done] {path}")

    if args.skip_training:
        return

    # -- figure 4 ------------------------------------------------------------
    device = resolve_device(args.device)
    try:
        box = next(candidate for candidate in boxes if candidate.name == args.heatmap_box)
    except StopIteration:
        raise ValueError(
            f"--heatmap-box {args.heatmap_box} needs a box of that name, and "
            f"--crop {args.crop:g} built only {[candidate.name for candidate in boxes]}"
        ) from None

    # (t, z, y, x), which is the input order cmlp/cgmlp take, so the probes are
    # the same regression those models run and not a rearranged one.
    z, y, x = np.meshgrid(grid.z, grid.y, grid.x, indexing="ij")
    coords = np.stack(
        [
            np.repeat(grid.t[time_indices], x.size),
            np.tile(z.ravel(), len(time_indices)),
            np.tile(y.ravel(), len(time_indices)),
            np.tile(x.ravel(), len(time_indices)),
        ],
        axis=1,
    )
    inputs = torch.as_tensor(coords, dtype=torch.float32, device=device)
    inputs = (inputs - inputs.mean(dim=0)) / inputs.std(dim=0).clamp_min(1e-12)

    temperature_rise = float(rise.max())
    factor = factors[args.train_analytic]
    raw_target = torch.as_tensor(
        (rise / temperature_rise).reshape(-1, 1), dtype=torch.float32, device=device
    )
    norm_target = torch.as_tensor(
        (normalised_target(rise, factor, args.delta) / temperature_rise).reshape(-1, 1),
        dtype=torch.float32,
        device=device,
    )
    raw_scale = torch.full_like(raw_target, temperature_rise)
    norm_scale = torch.as_tensor(
        ((factor + args.delta) * temperature_rise).reshape(-1, 1),
        dtype=torch.float32,
        device=device,
    )

    print(
        f"\n[probe] device={device} hidden={tuple(args.hidden)} "
        f"{args.epochs} epochs x {args.steps_per_epoch} steps x {args.batch_size} rows"
    )
    print(f"[probe] dT = {temperature_rise:.1f} K   box = {box.label}")

    common = dict(
        rise=rise, grid=grid, time_indices=time_indices, box=box, transform=transform,
        hidden=args.hidden, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed, device=device,
    )
    raw_probe = train_probe(
        "raw dT", RAW_COLOUR, inputs, raw_target, raw_scale, **common
    )
    norm_probe = train_probe(
        f"dT / ({ANALYTIC_SYMBOL[args.train_analytic]} + {args.delta:g})",
        ANALYTIC_COLOUR[args.train_analytic],
        inputs, norm_target, norm_scale, **common,
    )

    figure = draw_spectral_error((raw_probe, norm_probe), box)
    path = out_dir / f"deltaF_P{grid.power:g}_{args.train_analytic}_d{args.delta:g}{tag}_{stamp}.png"
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    print(f"\n[done] {path}")
    print(
        f"[done] final grid RMSE: raw {raw_probe.rmse[-1]:.3f} K, "
        f"normalised {norm_probe.rmse[-1]:.3f} K"
    )


if __name__ == "__main__":
    main()
