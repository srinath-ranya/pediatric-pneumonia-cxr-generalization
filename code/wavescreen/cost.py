"""Compute cost of wavelet models, counted consistently.

total MACs = front-end MACs (analytic, separable decimated filter bank) + backbone MACs (fvcore, on the front-end's
output shape, including the per-band BatchNorm).

Why not fvcore on the whole model: the front-ends are implemented as dense matrix products (Y = M X M^T, exact and
simple to verify against PyWavelets), which costs ~2 n^3 MACs per level, far more than the filter bank one would deploy;
fvcore cannot trace the DTCWT library (it uses numpy on traced shapes) and does not count antialiased resizing. The
analytic filter-bank counts below are the standard cost of each transform; the dense-matrix count is also reported
("frontend_matrix_MMACs") so nothing is hidden. CPU latency (lcrp.measure) is measured on the real implementation.

Filter-bank counts for an n x n single-channel input and filter length L (decimated, separable):
  one 2D level = rows (n * n outputs * L) + columns (n * n outputs * L) = 2 n^2 L MACs.
  Mallat (LL only split): sum over levels of 2 (n/2^l)^2 L.   Packet: every level costs 2 n^2 L (all bands split).
  GHM: 2x2 matrix taps, 4 taps per output vector -> 8 MACs per output sample per dimension: 16 n^2 per level.
  DTCWT (J=2): four real trees (two per dimension), level 1 with filters of length 13/19 (near_sym_b), level 2 with
  length 14 (qshift_b): 4 * [2 n^2 * 16 + 2 (n/2)^2 * 14] (estimate) + magnitudes (3 ops per complex coefficient).
  Resize (antialiased bilinear, factor s): separable, ~2s taps per output: rows n * (n/s) * 2s + cols (n/s)^2 * 2s.
"""

from __future__ import annotations

import pywt
import torch
from fvcore.nn import FlopCountAnalysis

from wavescreen.wavelets import DTCWT, GHM, Resize, ScalarDWT


def frontend_macs(fe, n: int = 224) -> float:
    if isinstance(fe, ScalarDWT):
        L = len(pywt.Wavelet(fe.wavelet).dec_lo)
        if fe.rep.startswith("p"):
            return fe.levels * 2 * n * n * L
        return sum(2 * (n >> lv) ** 2 * L for lv in range(fe.levels))
    if isinstance(fe, GHM):
        if fe.levels == 1:
            return 16 * n * n
        # level 2 as a packet (all n^2 level-1 coefficients filtered again) or, for the low-only reps, only the
        # level-1 low block ((n/2)^2 coefficients)
        return 16 * n * n + (16 * n * n if fe.rep == "ghm2_full" else 16 * (n // 2) ** 2)
    if isinstance(fe, DTCWT):
        return 4 * (2 * n * n * 16 + 2 * (n // 2) ** 2 * 14) + 3 * 6 * ((n // 2) ** 2 + (n // 4) ** 2)
    if isinstance(fe, Resize):
        s = n // fe.out_size
        return n * fe.out_size * 2 * s + fe.out_size ** 2 * 2 * s
    raise TypeError(type(fe))


def frontend_matrix_macs(fe, n: int = 224) -> float:
    """MACs of the dense-matrix implementation actually used in training (Y = M X M^T per band per level)."""
    if isinstance(fe, ScalarDWT):
        tot, ch = 0, 1
        for lv in range(fe.levels):
            m = n >> lv
            tot += ch * 2 * m ** 3
            if fe.rep.startswith("p"):
                ch *= 4
        return tot
    if isinstance(fe, GHM):
        return 2 * n ** 3
    return float("nan")


class _Back(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.norm, self.backbone = m.norm, m.backbone

    def forward(self, z):
        return self.backbone(self.norm(z))


def model_macs(model, n: int = 224) -> dict:
    fe = model.frontend
    with torch.no_grad():
        z = fe(torch.zeros(1, 3, n, n))
    f = FlopCountAnalysis(_Back(model).eval(), z)
    f.unsupported_ops_warnings(False)
    f.uncalled_modules_warnings(False)
    back = f.total()
    front = frontend_macs(fe, n)
    return {"frontend_MMACs": front / 1e6, "frontend_matrix_MMACs": frontend_matrix_macs(fe, n) / 1e6,
            "backbone_GMACs": back / 1e9, "GMACs": (front + back) / 1e9, "frontend_shape": tuple(z.shape[1:])}
