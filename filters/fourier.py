"""Fourier-domain post-filters on a temperature series: linear maps fit with the solver's truth.

A filter acts on the rise ``u = T - offset`` of fields ``[Nt, nx, ny, nz]`` (z fastest, as an
agent's ``fields_at`` returns them) on the layers above the bottom; ``k = 0`` is the Dirichlet
bottom and is left as is. The plane is split into orthonormal DCT-II modes ``(p, q)``. Kinds:

- ``timefir``:   per layer, a ``±M`` frame FIR on every node,
- ``modegain``:  per mode and layer, one gain,
- ``depth``:     per mode, a map across the layers above the bottom (24 x 24 here),
- ``spacetime``: per mode and layer, a ``±M`` frame FIR.

The two time filters leave the first and last ``M`` frames as they are and need evenly spaced
times at the spacing they were fit on.

Every kind is a ridge regression per group ``g`` of coefficients ``Theta_g [d, d']``: with
``A = sum phi phi^T``, ``B = sum phi y^T`` over the group's samples, the fit is
``(A + lam s I) Theta = B + lam s Theta_0``, ``s = tr A / d``, and ``Theta_0`` is no filter.
The statistics add over runs, so ``filters/fit.py`` cross-validates ``lam`` from them alone.
The formulas are in 미팅자료/PostFilter.tex, section 푸리에 기반 보정.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

KINDS = ("timefir", "modegain", "depth", "spacetime")
TEMPORAL = ("timefir", "spacetime")


def dct_matrix(n: int, device: torch.device) -> Tensor:
    """Orthonormal DCT-II, ``[frequency, sample]``."""
    i = torch.arange(n, device=device, dtype=torch.float64)
    c = torch.cos(torch.pi * (i[None, :] + 0.5) * i[:, None] / n) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    return c


class FourierFilter:
    """One fitted (or about to be fitted) filter; call it on ``(times, fields)``."""

    def __init__(self, kind: str, shape: tuple[int, int, int], offset: float, dt: float, M: int = 3,
                 theta: Tensor | None = None, device: torch.device | str = "cpu") -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}; have {KINDS}")
        self.kind, self.shape, self.offset, self.dt, self.M = kind, tuple(shape), float(offset), float(dt), int(M)
        self.device = torch.device(device)
        nx, ny, nz = self.shape
        self.cx, self.cy = dct_matrix(nx, self.device), dct_matrix(ny, self.device)
        self.theta = None if theta is None else theta.to(self.device, torch.float64)

    @property
    def dims(self) -> tuple[int, int, int]:
        """``(groups, d, d')``."""
        nx, ny, nz = self.shape
        P, K, L = nx * ny, nz - 1, 2 * self.M + 1
        return {"timefir": (K, L, 1), "modegain": (P * K, 1, 1), "depth": (P, K, K),
                "spacetime": (P * K, L, 1)}[self.kind]

    def identity(self) -> Tensor:
        """``Theta_0``, no filter: the middle tap, a gain of 1, or the identity map."""
        G, d, e = self.dims
        eye = torch.zeros(d, e, device=self.device, dtype=torch.float64)
        if self.kind in TEMPORAL:
            eye[self.M, 0] = 1.0
        else:
            eye += torch.eye(d, e, device=self.device, dtype=torch.float64)
        return eye.expand(G, d, e)

    def _cast(self, name: str, dtype: torch.dtype) -> Tensor:
        """``self.<name>`` (float64) in ``dtype``; the cast is kept while the attribute is the same tensor."""
        source = getattr(self, name)
        if source.dtype == dtype:
            return source
        hit = self._casts.get((name, dtype)) if hasattr(self, "_casts") else None
        if hit is None or hit[0] is not source:
            hit = (source, source.to(dtype))
            self.__dict__.setdefault("_casts", {})[(name, dtype)] = hit
        return hit[1]

    def _rise(self, times, fields: Tensor, dtype: torch.dtype = torch.float64) -> Tensor:
        """``[Nt, nx, ny, nz - 1]`` rise of the layers above the bottom, in ``dtype`` (float64 for the fit)."""
        times = np.asarray(times, dtype=float)
        if self.kind in TEMPORAL and len(times) > 1:
            steps = np.diff(times)
            if not np.allclose(steps, self.dt, rtol=0.0, atol=1e-6):
                raise ValueError(f"{self.kind} needs evenly spaced times {self.dt:g} s apart, "
                                 f"got steps {steps.min():g}-{steps.max():g} s")
        return fields.to(self.device, dtype).view(len(times), *self.shape)[..., 1:] - self.offset

    def _to_modes(self, u: Tensor) -> Tensor:
        return torch.einsum("px,nxyk,qy->npqk", self._cast("cx", u.dtype), u, self._cast("cy", u.dtype))

    def _from_modes(self, a: Tensor) -> Tensor:
        return torch.einsum("px,npqk,qy->nxyk", self._cast("cx", a.dtype), a, self._cast("cy", a.dtype))

    def statistics(self, times, fields: Tensor, truth: Tensor) -> tuple[Tensor, Tensor, Tensor, int]:
        """``(A [G, d, d], B [G, d, d'], c [G], samples)`` of one run; ``samples`` counts target values."""
        u, y = self._rise(times, fields), self._rise(times, truth)
        Nt, M = u.shape[0], self.M
        G, d, e = self.dims
        if self.kind == "depth":
            a, b = self._to_modes(u).reshape(Nt, G, d), self._to_modes(y).reshape(Nt, G, d)
            return (torch.einsum("ngk,ngl->gkl", a, a), torch.einsum("ngk,ngl->gkl", a, b),
                    b.pow(2).sum((0, 2)), b.numel())
        if self.kind == "modegain":
            a, b = self._to_modes(u).reshape(Nt, G), self._to_modes(y).reshape(Nt, G)
            return (a.pow(2).sum(0).view(G, 1, 1), (a * b).sum(0).view(G, 1, 1), b.pow(2).sum(0), b.numel())
        # timefir: a group is a layer, its samples (n, i, j); spacetime: a group is (p, q, k), its samples n
        if self.kind == "timefir":
            x, t = u.permute(0, 3, 1, 2).reshape(Nt, G, -1), y.permute(0, 3, 1, 2).reshape(Nt, G, -1)
        else:
            x, t = self._to_modes(u).reshape(Nt, G, 1), self._to_modes(y).reshape(Nt, G, 1)
        A = torch.zeros(G, d, d, device=self.device, dtype=torch.float64)
        B = torch.zeros(G, d, 1, device=self.device, dtype=torch.float64)
        if Nt <= 2 * M:
            return A, B, torch.zeros(G, device=self.device, dtype=torch.float64), 0
        shifted = [x[M + l:Nt - M + l] for l in range(-M, M + 1)]
        target = t[M:Nt - M]
        for i in range(d):
            B[:, i, 0] = (shifted[i] * target).sum((0, 2))
            for j in range(i, d):
                A[:, i, j] = A[:, j, i] = (shifted[i] * shifted[j]).sum((0, 2))
        return A, B, target.pow(2).sum((0, 2)), target.numel()

    def solve(self, A: Tensor, B: Tensor, lam: float) -> Tensor:
        """``Theta`` from summed statistics, pulled toward no filter by ``lam``."""
        d = A.shape[-1]
        s = (A.diagonal(dim1=-2, dim2=-1).mean(-1) * lam).clamp_min(1e-300)[:, None, None]
        eye = torch.eye(d, device=A.device, dtype=A.dtype)
        return torch.linalg.solve(A + s * eye, B + s * self.identity().to(A.device))

    @staticmethod
    def sse(theta: Tensor, A: Tensor, B: Tensor, c: Tensor) -> float:
        """Squared error of ``theta`` on the samples behind ``(A, B, c)``, without the samples."""
        return float(c.sum() - 2.0 * (theta * B).sum() + (theta * (A @ theta)).sum())

    @torch.no_grad()
    def __call__(self, times, fields: Tensor) -> Tensor:
        """The filtered ``fields`` (same shape, dtype and device).

        Fit in float64, applied in float32: on the 16 evaluation paths a filtered field moves by
        under 0.01 K and the RMSE does not change, while it runs about 8x faster on a GPU with
        slow float64 (RTX 3060)."""
        if self.theta is None:
            raise RuntimeError("the filter has no coefficients; fit it first")
        u = self._rise(times, fields, torch.float32)
        theta = self._cast("theta", torch.float32)
        Nt, M = u.shape[0], self.M
        nx, ny, nz = self.shape
        if self.kind == "timefir":
            out = u.clone()
            if Nt > 2 * M:
                out[M:Nt - M] = sum(theta[:, l + M, 0] * u[M + l:Nt - M + l] for l in range(-M, M + 1))
        else:
            a = self._to_modes(u)
            if self.kind == "modegain":
                a = a * theta.view(nx, ny, nz - 1)
            elif self.kind == "depth":
                a = torch.einsum("ngk,gkl->ngl", a.reshape(Nt, nx * ny, nz - 1), theta).view(a.shape)
            elif Nt > 2 * M:
                h = theta.view(nx, ny, nz - 1, 2 * M + 1)
                a = a.clone()
                a[M:Nt - M] = sum(h[..., l + M] * a[M + l:Nt - M + l] for l in range(-M, M + 1))
            out = self._from_modes(a)
        result = fields.to(self.device, torch.float32).view(Nt, *self.shape).clone()
        result[..., 1:] = out + self.offset
        return result.view(fields.shape).to(fields.device, fields.dtype)

    def state(self) -> dict:
        return {"kind": self.kind, "shape": list(self.shape), "offset": self.offset, "dt": self.dt,
                "M": self.M, "theta": self.theta.cpu()}

    @classmethod
    def from_state(cls, state: dict, device: torch.device | str = "cpu") -> "FourierFilter":
        return cls(state["kind"], tuple(state["shape"]), state["offset"], state["dt"], state["M"],
                   theta=state["theta"], device=device)
