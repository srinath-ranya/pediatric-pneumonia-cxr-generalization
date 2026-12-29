"""Benchmark models: fixed front-end (per colour channel) -> per-band standardisation -> backbone.

Model name: <frontend>:<backbone>, e.g. pix:cnn, haar-p2:lin, ghm:resnet18, scat:cnn; and lenet5 (reference).

Front-ends for a C x 32 x 32 input (n = 32), applied to each channel separately (no trainable parameters):
  pix        identity                                   C x 32 x 32   (control)
  pixn       identity, with the per-band standardisation layer that every non-pixel front-end gets (noise control)
  resize16   antialiased bilinear downsampling          C x 16 x 16   (lossy control, same size as one DWT level)
  resize8    the same to 8 x 8                          C x 8 x 8     (lossy control, same size as two levels / GHM)
  <w>-p1     one-level 2D DWT, all four bands           4C x 16 x 16  (lossless; w = haar, sym4, ...)
  <w>-p2     two-level wavelet packet                   16C x 8 x 8   (lossless)
  ghm        one GHM multiwavelet level, 16 bands       16C x 8 x 8   (lossless, orthogonal; wavescreen.wavelets)
  ghm2       two GHM packet levels, 64 bands            64C x 4 x 4   (lossless)
  scat       wavelet scattering transform, kymatio Scattering2D(J=2, L=8), orders 0-2: 81 paths
                                                        81C x 8 x 8   (not invertible; Lipschitz-stable to deformations)
The DWT/GHM matrices are those of wavescreen.wavelets (checked against PyWavelets and for orthogonality in
wavescreen.selftest). Periodised boundaries.

Backbones:
  lin       logistic regression on all coefficients
  mlp       flatten -> 512 -> ReLU -> dropout 0.5 -> 10
  cnn       3 stages of [conv3x3-BN-ReLU] x 2, widths 64-128-256, 2x2 max-pool after stages 1 and 2 while the map is
            at least 8 x 8, global average pool, dropout 0.2, linear
  resnet18  CIFAR ResNet-18 (He et al. 2016; 3x3 stem, stages 64-128-256-512 at 32-16-8-4). A wavelet input of size
            16 enters at stage 2 and of size 8 at stage 3, with a new 3x3 conv-BN-ReLU adapter to that stage's width
            and stride 1, so every stage after the entry runs at the same resolution as in the pixel model (the
            wavelet replaces the skipped stages' downsampling; the same design as wavescreen r18s1/r18s2 and the
            hybrid scattering networks of Oyallon et al. 2017). Size-4 inputs (ghm2) enter at stage 4.
  lenet5    LeNet-5 (LeCun et al. 1998) on the pixels: conv5 6 - avgpool - conv5 16 - avgpool - 120 - 84 - 10, tanh.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wavescreen.wavelets import dwt_matrix, ghm2_matrix, ghm_matrix, split4


class FrontEnd(nn.Module):
    def __init__(self, spec: str, cin: int, n: int = 32):
        super().__init__()
        self.spec, self.cin, self.n = spec, cin, n
        if spec in ("pix", "pixn"):
            self.out_ch, self.out_size = cin, n
        elif spec.startswith("resize"):
            self.out_ch, self.out_size = cin, int(spec[6:])
        elif spec in ("ghm", "ghm2"):
            self.g = 4 if spec == "ghm" else 8
            M = ghm_matrix(n) if spec == "ghm" else ghm2_matrix(n)
            self.register_buffer("M", torch.tensor(M, dtype=torch.float32), persistent=False)
            self.out_ch, self.out_size = cin * self.g ** 2, n // self.g
        elif spec == "scat":
            # direct import: kymatio.torch also loads the 3D module, which needs scipy.special.sph_harm (removed in the
            # scipy 1.18 that shadows the env's copy from the user site-packages); the 2D transform does not use it
            from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D
            self.scat = ScatteringTorch2D(J=2, shape=(n, n), L=8)
            self.out_ch, self.out_size = cin * 81, n // 4
        else:
            self.wavelet, rep = spec.rsplit("-", 1)
            assert rep in ("p1", "p2"), spec
            self.levels = int(rep[1])
            for lv in range(self.levels):
                self.register_buffer(f"M{lv}", torch.tensor(dwt_matrix(self.wavelet, n >> lv), dtype=torch.float32),
                                     persistent=False)
            self.out_ch, self.out_size = cin * 4 ** self.levels, n >> self.levels

    def forward(self, x):  # x: (B, C, n, n) float32, normalised pixels
        s = self.spec
        if s in ("pix", "pixn"):
            return x
        if s.startswith("resize"):
            return F.interpolate(x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False,
                                 antialias=True)
        if s == "scat":
            B = x.shape[0]
            return self.scat(x.contiguous()).reshape(B, -1, self.out_size, self.out_size)
        if s in ("ghm", "ghm2"):
            y = self.M @ x @ self.M.T
            B, C, N, _ = y.shape
            g, q = self.g, N // self.g
            return y.reshape(B, C, g, q, g, q).permute(0, 1, 2, 4, 3, 5).reshape(B, C * g * g, q, q)
        for lv in range(self.levels):  # packet: split every band at every level
            M = getattr(self, f"M{lv}")
            x = split4(M @ x @ M.T)
        return x


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CNN(nn.Module):
    def __init__(self, cin, size, num_classes=10, widths=(64, 128, 256)):
        super().__init__()
        layers, c, s = [], cin, size
        for i, w in enumerate(widths):
            layers += [conv_bn(c, w), conv_bn(w, w)]
            if i < len(widths) - 1 and s >= 8:
                layers.append(nn.MaxPool2d(2))
                s //= 2
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(c, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(o)) + self.sc(x))


class ResNet18(nn.Module):
    WIDTHS, RES = (64, 128, 256, 512), (32, 16, 8, 4)

    def __init__(self, cin, size, num_classes=10):
        super().__init__()
        entry = self.RES.index(size)  # stage whose resolution equals the input's
        w0 = self.WIDTHS[entry]
        self.stem = conv_bn(cin, w0)
        stages, c = [], w0
        for i in range(entry, 4):
            w = self.WIDTHS[i]
            stride = 1 if i == entry else 2
            stages += [BasicBlock(c, w, stride), BasicBlock(w, w, 1)]
            c = w
        self.body = nn.Sequential(*stages)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(self.body(self.stem(x)), 1), 1))


class LeNet5(nn.Module):
    def __init__(self, cin, num_classes=10):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, 6, 5), nn.Tanh(), nn.AvgPool2d(2), nn.Conv2d(6, 16, 5), nn.Tanh(),
                               nn.AvgPool2d(2), nn.Flatten(), nn.Linear(16 * 25, 120), nn.Tanh(), nn.Linear(120, 84),
                               nn.Tanh(), nn.Linear(84, num_classes))

    def forward(self, x):
        return self.f(x)


class Net(nn.Module):
    def __init__(self, frontend, backbone, standardise=True):
        super().__init__()
        self.frontend, self.backbone = frontend, backbone
        self.norm = nn.BatchNorm2d(frontend.out_ch, affine=False) if standardise else nn.Identity()

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            z = self.frontend(x.float())
        return self.backbone(self.norm(z))


def build(name: str, cin: int, num_classes: int = 10) -> Net:
    if name == "lenet5":
        return Net(FrontEnd("pix", cin), LeNet5(cin, num_classes), standardise=False)
    spec, bb = name.split(":")
    fe = FrontEnd(spec, cin)
    C, S = fe.out_ch, fe.out_size
    if bb == "lin":
        body = nn.Sequential(nn.Flatten(), nn.Linear(C * S * S, num_classes))
    elif bb == "mlp":
        body = nn.Sequential(nn.Flatten(), nn.Linear(C * S * S, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
                             nn.Linear(512, num_classes))
    elif bb == "cnn":
        body = CNN(C, S, num_classes)
    elif bb == "resnet18":
        body = ResNet18(C, S, num_classes)
    else:
        raise ValueError(name)
    return Net(fe, body, standardise=(spec != "pix"))


def frontend_macs(fe: FrontEnd) -> float:
    """Analytic MACs of the deployable filter-bank implementation (same conventions as wavescreen.cost).
    Scattering: FFT-based kymatio cost, estimated as 2D FFTs (5 n^2 log2 n each, complex) of the input, of each of the
    16 first-order modulus maps and inverse FFTs per filter at the subsampled resolution, plus pointwise products;
    labelled an estimate."""
    n, C = fe.n, fe.cin
    s = fe.spec
    if s in ("pix", "pixn"):
        return 0.0
    if s.startswith("resize"):
        f = n // fe.out_size
        return C * (n * fe.out_size * 2 * f + fe.out_size ** 2 * 2 * f)
    if s == "ghm":
        return C * 16 * n * n
    if s == "ghm2":
        return C * 32 * n * n
    if s == "scat":
        fft = lambda m: 5 * m * m * np.log2(m)
        J, L = 2, 8
        first = J * L * (n * n + fft(n))                    # filter products + inverse FFTs (full res, upper bound)
        second = J * L * (fft(n) + L * (n * n + fft(n // 2)))  # FFT of each modulus map, products, inverse at n/2
        return C * (fft(n) + first + second + 81 * n * n / 16)
    import pywt
    L = len(pywt.Wavelet(fe.wavelet).dec_lo)
    return C * fe.levels * 2 * n * n * L
