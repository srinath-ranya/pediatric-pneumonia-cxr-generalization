"""Fixed wavelet front-ends (no trainable parameters).

All scalar wavelets use the periodised discrete wavelet transform written as a matrix: for a length-N signal,
M_N x = concat(pywt.dwt(x, wavelet, mode="periodization")), built column by column from unit vectors, so it matches
PyWavelets exactly. A 2D level is Y = M X M^T, giving four N/2 x N/2 sub-bands (LL, and three detail bands). For
orthogonal wavelets (haar, dbN, symN, coifN) M is orthogonal, so the transform keeps all information and energy;
biorthogonal wavelets (biorX.Y) are invertible but not orthogonal.

Representations ("rep") for a 224x224 grayscale image:
  ll1  LL at level 1                    1 x 112 x 112
  d1   all four level-1 bands           4 x 112 x 112    (lossless)
  ll2  LL at level 2 (paper-style)      1 x 56 x 56
  d2   LL2 + level-2 details            4 x 56 x 56      (drops the level-1 details)
  p2   level-2 wavelet packet           16 x 56 x 56     (lossless: every band split again)
  ll3  LL at level 3                    1 x 28 x 28
  d3   LL3 + level-3 details            4 x 28 x 28
  p3   level-3 wavelet packet           64 x 28 x 28     (lossless)
For Haar, LL at level J equals 2^J times the 2^J x 2^J average-pooled image: "Haar LL" is plain downsampling.

GHM multiwavelet (Geronimo-Hardin-Massopust; the filters of Abdullah & Hashem 2026), critically sampled with the
simplest prefilter (consecutive samples paired into 2-vectors). One level maps N samples to four N/4 sub-signals
(L1, L2, H1, H2), so one 2D level gives 16 sub-bands of N/4 x N/4 (56 x 56 for 224): reps
  ghm_l1l1   the single L1L1 band           1 x 56 x 56   (closest to the paper's "LL" band)
  ghm_ll     the four low-low bands         4 x 56 x 56
  ghm_full   all 16 bands                   16 x 56 x 56  (lossless; the transform is orthogonal, checked)
Two GHM levels (packet: the same filters applied again to both the low and the high 2-vector signals of level 1;
orthogonal, so lossless) give 64 sub-bands of N/8 x N/8 (28 x 28 for 224): reps
  ghm2_ll    the four level-2 low-low bands   4 x 28 x 28
  ghm2_low   level-2 split of the level-1 low-low block (Mallat path)   16 x 28 x 28   (drops level-1 details)
  ghm2_full  all 64 packet bands              64 x 28 x 28  (lossless)
The paper used a repeated-row (oversampled) prefilter and 256x256 input; the filters are the same, the prefilter and
sizes differ (documented in the report).

Dual-tree complex wavelet (DTCWT, pytorch_wavelets, near_sym_b / qshift_b), nearly shift-invariant with six
orientations: rep "dtcwt2" = lowpass band + magnitudes of the six level-2 and the six (2x2 average-pooled) level-1
complex sub-bands, resized to 56 x 56: 13 x 56 x 56. Magnitudes discard phase (not invertible).

Control without wavelets: "resize56"/"resize28" = antialiased bilinear resize of the grayscale image (1 channel).
"""

from __future__ import annotations

import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN0, IMAGENET_STD0 = 0.485, 0.229  # channel 0 of the lcrp normalisation (images are grayscale replicated)

SCALAR_REPS = {"ll1": (1, 1), "d1": (1, 4), "ll2": (2, 1), "d2": (2, 4), "p2": (2, 16), "ll3": (3, 1), "d3": (3, 4),
               "p3": (3, 64)}  # rep -> (levels, channels)
GHM_REPS = {"ghm_l1l1": 1, "ghm_ll": 4, "ghm_full": 16, "ghm2_ll": 4, "ghm2_low": 16, "ghm2_full": 64}


def dwt_matrix(wavelet: str, n: int) -> np.ndarray:
    """n x n matrix of the periodised single-level DWT; rows = [approximation (n/2), detail (n/2)]."""
    cols = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        a, d = pywt.dwt(e, wavelet, mode="periodization")
        cols.append(np.concatenate([a, d]))
    return np.stack(cols, 1)


def ghm_matrix(n: int) -> np.ndarray:
    """n x n orthogonal matrix of one GHM multiwavelet level (pairing prefilter, periodic).
    Rows: L1 (n/4), L2 (n/4), H1 (n/4), H2 (n/4)."""
    s = np.sqrt(2.0)
    H = [np.array([[3 / (5 * s), 4 / 5], [-1 / 20, -3 / (10 * s)]]), np.array([[3 / (5 * s), 0], [9 / 20, 1 / s]]),
         np.array([[0, 0], [9 / 20, -3 / (10 * s)]]), np.array([[0, 0], [-1 / 20, 0]])]
    G = [np.array([[-1 / 20, -3 / (10 * s)], [1 / (10 * s), 3 / 10]]), np.array([[9 / 20, -1 / s], [-9 / (10 * s), 0]]),
         np.array([[9 / 20, -3 / (10 * s)], [9 / (10 * s), -3 / 10]]), np.array([[-1 / 20, 0], [-1 / (10 * s), 0]])]
    v, k4 = n // 2, n // 4
    A = np.zeros((n, n))  # interleaved: rows 2k, 2k+1 = low vector k; n/2 + 2k, +1 = high vector k
    for k in range(k4):
        for j in range(4):
            m = (2 * k + j) % v
            A[2 * k:2 * k + 2, 2 * m:2 * m + 2] += H[j]
            A[n // 2 + 2 * k:n // 2 + 2 * k + 2, 2 * m:2 * m + 2] += G[j]
    order = ([2 * k for k in range(k4)] + [2 * k + 1 for k in range(k4)] +
             [n // 2 + 2 * k for k in range(k4)] + [n // 2 + 2 * k + 1 for k in range(k4)])
    return A[order]


def ghm2_matrix(n: int) -> np.ndarray:
    """n x n orthogonal matrix of two GHM levels, packet form. Rows: eight groups of n/8 = [L1', L2', H1', H2'] of the
    level-1 low 2-vector signal (L1, L2 interleaved), then the same four of the level-1 high signal (H1, H2)."""
    A, q = ghm_matrix(n), n // 4
    inter = lambda a, b: [i for k in range(q) for i in (a + k, b + k)]  # interleave two n/4 blocks into 2-vectors
    B = ghm_matrix(n // 2)
    return np.vstack([B @ A[inter(0, q)], B @ A[inter(2 * q, 3 * q)]])


def to_gray(x: torch.Tensor) -> torch.Tensor:
    """lcrp input (B,3,H,W), ImageNet-normalised grayscale replicated -> (B,1,H,W) in [0,1]."""
    return x[:, :1] * IMAGENET_STD0 + IMAGENET_MEAN0


def split4(y: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) after Y = M X M^T -> (B,4C,H/2,W/2): bands ordered [LL, LH(rows low, cols high), HL, HH] per channel."""
    B, C, H, W = y.shape
    h, w = H // 2, W // 2
    bands = [y[:, :, :h, :w], y[:, :, :h, w:], y[:, :, h:, :w], y[:, :, h:, w:]]
    return torch.stack(bands, 2).reshape(B, 4 * C, h, w)


class ScalarDWT(nn.Module):
    """Periodised 2D DWT front-end for any PyWavelets wavelet; see module docstring for reps."""

    def __init__(self, wavelet: str, rep: str, size: int = 224):
        super().__init__()
        if rep not in SCALAR_REPS:
            raise ValueError(f"rep {rep} not in {sorted(SCALAR_REPS)}")
        self.wavelet, self.rep = wavelet, rep
        self.levels, self.out_ch = SCALAR_REPS[rep]
        for lv in range(self.levels):
            n = size >> lv
            self.register_buffer(f"M{lv}", torch.tensor(dwt_matrix(wavelet, n), dtype=torch.float32), persistent=False)
        self.out_size = size >> self.levels

    def level(self, x: torch.Tensor, lv: int) -> torch.Tensor:
        M = getattr(self, f"M{lv}")
        return split4(M @ x @ M.T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = to_gray(x)
        if self.rep.startswith("p"):  # packet: split every band at every level
            for lv in range(self.levels):
                g = self.level(g, lv)
            return g
        details = None
        for lv in range(self.levels):  # Mallat: split only LL
            b = self.level(g, lv)
            g, details = b[:, :1], b[:, 1:]
        if self.rep.startswith("ll"):
            return g
        return torch.cat([g, details], 1)  # LL_J + the three level-J detail bands


class GHM(nn.Module):
    """2D GHM multiwavelet front-end: one level (ghm_*, 16 sub-bands of size/4) or two packet levels (ghm2_*, 64
    sub-bands of size/8)."""

    def __init__(self, rep: str, size: int = 224):
        super().__init__()
        if rep not in GHM_REPS:
            raise ValueError(f"rep {rep} not in {sorted(GHM_REPS)}")
        self.levels = 2 if rep.startswith("ghm2") else 1
        self.g = 4 * self.levels  # row/column groups per dimension
        self.rep, self.out_ch, self.out_size = rep, GHM_REPS[rep], size // self.g
        mat = ghm2_matrix(size) if self.levels == 2 else ghm_matrix(size)
        self.register_buffer("M", torch.tensor(mat, dtype=torch.float32), persistent=False)

    def forward(self, x):
        y = self.M @ to_gray(x) @ self.M.T  # (B,1,N,N); row/col groups of N/g (level 1: L1, L2, H1, H2)
        B, _, N, _ = y.shape
        g = self.g
        q = N // g
        bands = y.reshape(B, g, q, g, q).permute(0, 1, 3, 2, 4).reshape(B, g * g, q, q)  # band (r, c) at index g*r + c
        if self.rep == "ghm2_ll":
            return bands[:, [0, 1, 8, 9]]
        if self.rep == "ghm2_low":
            return bands[:, [8 * r + c for r in range(4) for c in range(4)]]
        if self.rep == "ghm_l1l1":
            return bands[:, :1]
        if self.rep == "ghm_ll":
            return bands[:, [0, 1, 4, 5]]
        return bands


class DTCWT(nn.Module):
    """Two-level dual-tree complex wavelet front-end: lowpass + 12 orientation magnitudes -> 13 x size/4 x size/4."""

    def __init__(self, rep: str = "dtcwt2", size: int = 224):
        super().__init__()
        from pytorch_wavelets import DTCWTForward
        self.t = DTCWTForward(J=2, biort="near_sym_b", qshift="qshift_b")
        self.out_ch, self.out_size, self.rep = 13, size // 4, rep

    def forward(self, x):
        yl, yh = self.t(to_gray(x))
        s = self.out_size
        mag1 = torch.sqrt(yh[0].pow(2).sum(-1) + 1e-12).flatten(1, 2)  # (B,6,size/2,size/2)
        mag2 = torch.sqrt(yh[1].pow(2).sum(-1) + 1e-12).flatten(1, 2)  # (B,6,size/4,size/4)
        mag1 = F.avg_pool2d(mag1, 2)
        if yl.shape[-1] != s:
            yl = F.interpolate(yl, size=(s, s), mode="bilinear", align_corners=False, antialias=True)
        return torch.cat([yl, mag2, mag1], 1)


class Resize(nn.Module):
    """Non-wavelet control: antialiased bilinear downsampling of the grayscale image."""

    def __init__(self, out_size: int):
        super().__init__()
        self.out_ch, self.out_size, self.rep = 1, out_size, f"resize{out_size}"

    def forward(self, x):
        return F.interpolate(to_gray(x), size=(self.out_size, self.out_size), mode="bilinear", align_corners=False,
                             antialias=True)


def build_frontend(spec: str, size: int = 224) -> nn.Module:
    """spec examples: 'haar-p2', 'db4-ll2', 'bior2.2-d2', 'ghm-ghm_full', 'dtcwt-dtcwt2', 'resize-56'."""
    wav, rep = spec.split("-", 1)
    if wav == "ghm":
        return GHM(rep, size)
    if wav == "dtcwt":
        return DTCWT(rep, size)
    if wav == "resize":
        return Resize(int(rep))
    return ScalarDWT(wav, rep, size)
