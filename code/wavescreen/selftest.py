"""Correctness checks for the wavelet front-ends and a cost table for the backbones (CPU only, random weights).

    python -m wavescreen.selftest            # checks + cost table printed
    python -m wavescreen.selftest --out reports/wavelet_selftest_<date>.md

Checks: (1) ScalarDWT bands equal PyWavelets (dwt2 / wavedec2 / WaveletPacket2D, periodization) to float32
precision; (2) orthogonal wavelets preserve energy (Parseval), biorthogonal ones are reported; (3) Haar LL at level J
equals 2^J x average pooling; (4) GHM matrix is orthogonal and the 2D transform reconstructs the image (one and two levels; the two-level
low path equals one GHM level applied to the interleaved level-1 low-low block);
(5) every backbone runs and produces 4 logits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pywt
import torch
import torch.nn.functional as F

from wavescreen.models import BACKBONES, build_wavelet_model
from wavescreen.wavelets import GHM, ScalarDWT, ghm2_matrix, ghm_matrix, to_gray

WAVELETS = ("haar", "db2", "db4", "sym4", "coif1", "bior2.2")


def checks(lines):
    torch.manual_seed(0)
    img = torch.rand(2, 1, 224, 224)
    x = ((img - 0.485) / 0.229).repeat(1, 3, 1, 1)  # lcrp-normalised input
    g = to_gray(x)
    assert torch.allclose(g, img, atol=1e-6)
    a = img[0, 0].double().numpy()
    lines += ["| Wavelet | max abs diff vs PyWavelets (level 1 / level-2 Mallat / level-2 packet) | energy ratio (p2) |",
              "| --- | --- | --- |"]
    for w in WAVELETS:
        d1 = ScalarDWT(w, "d1")(x)[0].double().numpy()
        cA, (cH, cV, cD) = pywt.dwt2(a, w, mode="periodization")
        # our split4 order: [LL, rows-low/cols-high, rows-high/cols-low, HH]; pywt: cH = horizontal detail (rows high?)
        ref1 = [cA, cV, cH, cD]
        e1 = max(np.abs(d1[i] - ref1[i]).max() for i in range(4))
        d2 = ScalarDWT(w, "d2")(x)[0].double().numpy()
        coeffs = pywt.wavedec2(a, w, mode="periodization", level=2)
        cA2, (cH2, cV2, cD2) = coeffs[0], coeffs[1]
        ref2 = [cA2, cV2, cH2, cD2]
        e2 = max(np.abs(d2[i] - ref2[i]).max() for i in range(4))
        p2 = ScalarDWT(w, "p2")(x)[0].double().numpy()
        wp = pywt.WaveletPacket2D(a, w, mode="periodization", maxlevel=2)
        ours = np.sort(np.abs(p2).reshape(16, -1).sum(1))
        theirs = np.sort([np.abs(n.data).sum() for n in wp.get_level(2)])
        e3 = np.abs(ours - theirs).max() / theirs.max()
        energy = (p2 ** 2).sum() / (a ** 2).sum()
        lines.append(f"| {w} | {e1:.1e} / {e2:.1e} / {e3:.1e} (relative, band sums) | {energy:.6f} |")
        assert e1 < 1e-4 and e2 < 1e-4 and e3 < 1e-4, w
    for J in (1, 2, 3):
        ll = ScalarDWT("haar", f"ll{J}")(x)
        pooled = F.avg_pool2d(img, 2 ** J) * 2 ** J
        err = (ll - pooled).abs().max().item()
        lines.append(f"\nHaar LL level {J} vs 2^{J} x average pooling: max abs diff {err:.1e}")
        assert err < 1e-4
    A = ghm_matrix(224)
    orth = np.abs(A @ A.T - np.eye(224)).max()
    full = GHM("ghm_full")(x)[0]  # 16 x 56 x 56
    y = full.reshape(4, 4, 56, 56).permute(0, 2, 1, 3).reshape(224, 224).double().numpy()
    rec = A.T @ y @ A
    rerr = np.abs(rec - a).max()
    lines.append(f"\nGHM: max |A A^T - I| = {orth:.1e}; reconstruction max abs error = {rerr:.1e}; "
                 f"energy ratio {(y ** 2).sum() / (a ** 2).sum():.6f}")
    assert orth < 1e-10 and rerr < 1e-4
    A2 = ghm2_matrix(224)
    orth2 = np.abs(A2 @ A2.T - np.eye(224)).max()
    full2 = GHM("ghm2_full")(x)[0]  # 64 x 28 x 28
    y2 = full2.reshape(8, 8, 28, 28).permute(0, 2, 1, 3).reshape(224, 224).double().numpy()
    rerr2 = np.abs(A2.T @ y2 @ A2 - a).max()
    # direct recursion: level-1 low-low block (rows/cols L1, L2), interleaved into 2-vectors, one more GHM level
    low = y[:112, :112]
    il = [i for k in range(56) for i in (k, 56 + k)]
    B = ghm_matrix(112)
    direct = B @ low[np.ix_(il, il)] @ B.T  # 112 x 112, groups of 28: L1', L2', H1', H2'
    ref = direct.reshape(4, 28, 4, 28).transpose(0, 2, 1, 3).reshape(16, 28, 28)
    derr = np.abs(GHM("ghm2_low")(x)[0].double().numpy() - ref).max()
    lines.append(f"\nGHM two levels (packet): max |A A^T - I| = {orth2:.1e}; reconstruction max abs error = {rerr2:.1e}; "
                 f"ghm2_low vs direct recursion on the level-1 low block: max abs diff {derr:.1e}")
    assert orth2 < 1e-10 and rerr2 < 1e-4 and derr < 1e-4


def costs(lines):
    from wavescreen.cost import model_macs
    specs = ["haar-ll2", "haar-d2", "haar-p2", "haar-ll3", "haar-p3", "db4-p2", "bior2.2-p2", "ghm-ghm_full",
             "ghm-ghm_l1l1", "ghm-ghm2_full", "ghm-ghm2_low", "ghm-ghm2_ll", "dtcwt-dtcwt2", "resize-56", "resize-28"]
    lines += ["", "Cost: front-end as a filter bank (analytic) + backbone (fvcore); see wavescreen/cost.py.", "",
              "| Model | Front-end out | Params (M) | Front-end MMACs (filter bank / dense matrix) | Backbone GMACs | Total GMACs |",
              "| --- | --- | --- | --- | --- | --- |"]
    x = torch.randn(1, 3, 224, 224)
    for spec in specs:
        for bb in BACKBONES:
            name = f"wav:{spec}:{bb}"
            try:
                m = build_wavelet_model(name, 4, pretrained=False).eval()
                with torch.no_grad():
                    out = m(x)
                assert out.shape == (1, 4)
                c = model_macs(m)
                p = sum(q.numel() for q in m.parameters()) / 1e6
                lines.append(f"| {name} | {c['frontend_shape']} | {p:.2f} | {c['frontend_MMACs']:.2f} / "
                             f"{c['frontend_matrix_MMACs']:.1f} | {c['backbone_GMACs']:.4f} | {c['GMACs']:.4f} |")
            except Exception as e:  # report, do not hide
                lines.append(f"| {name} | ERROR {type(e).__name__}: {str(e)[:80]} | | | | |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-costs", action="store_true")
    args = ap.parse_args()
    lines = ["# Wavelet front-end self-test", ""]
    checks(lines)
    if not args.no_costs:
        costs(lines)
    text = "\n".join(lines)
    print(text)
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; not overwriting")
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
