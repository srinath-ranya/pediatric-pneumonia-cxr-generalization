"""Smoke tests that need no patient data: synthetic chest-like image, input formats, output shapes, QC fields."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pedlung  # noqa: E402


def phantom(h=600, w=500):
    """Bright body with two dark ellipses where the lungs would be."""
    yy, xx = np.mgrid[:h, :w]
    img = np.full((h, w), 0.15, np.float32)
    img[(((xx - w / 2) / (0.45 * w)) ** 2 + ((yy - h / 2) / (0.48 * h)) ** 2) < 1] = 0.75
    for cx in (0.3 * w, 0.7 * w):
        img[(((xx - cx) / (0.14 * w)) ** 2 + ((yy - 0.45 * h) / (0.3 * h)) ** 2) < 1] = 0.25
    return img


@pytest.fixture(scope="module")
def seg():
    return pedlung.load(device="cpu")


def test_shapes_and_fields(seg):
    img = phantom()
    r = seg.predict(img)
    assert r.right_lung.shape == img.shape and r.left_lung.shape == img.shape
    assert r.prob.shape == (2, 256, 256)
    for k in ("C1_both_lungs", "C2_one_piece", "C3_sides", "C4_area", "consistency", "ok"):
        assert k in r.qc
    if r.lung_box:
        x0, y0, x1, y1 = r.chest_box
        assert 0 <= x0 <= r.lung_box[0] and 0 <= y0 <= r.lung_box[1]
        assert r.lung_box[2] <= x1 <= img.shape[1] and r.lung_box[3] <= y1 <= img.shape[0]


def test_input_formats_agree(seg, tmp_path):
    from PIL import Image
    a8 = (phantom() * 255).astype(np.uint8)
    p = tmp_path / "x.png"
    Image.fromarray(a8).save(p)
    r1 = seg.predict(p, qc=False)
    r2 = seg.predict(a8, qc=False)
    r3 = seg.predict(Image.fromarray(a8), qc=False)
    assert (r1.lungs == r2.lungs).all() and (r2.lungs == r3.lungs).all()


def test_checksum_file_matches():
    w = Path(__file__).resolve().parents[1] / "weights"
    line = (w / "SHA256SUMS").read_text().split()
    assert pedlung.predict.sha256(w / line[1].lstrip("*")) == line[0]
