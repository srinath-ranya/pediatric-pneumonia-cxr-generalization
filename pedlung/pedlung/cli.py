"""Command line: segment one image or a folder.

    python -m pedlung IMAGE_OR_FOLDER --out OUTDIR [--weights PATH] [--device cpu|cuda] [--no-qc] [--overlay]

For each image writes OUTDIR/<name>_mask.png (0 background, 1 patient's right lung, 2 patient's left lung) and one
row in OUTDIR/results.csv (lung box, chest box, QC checks). --overlay also writes <name>_overlay.png for viewing.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm", ".dicom"}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pedlung", description="Pediatric chest X-ray lung-field segmentation (research use only).")
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--device")
    ap.add_argument("--no-qc", action="store_true")
    ap.add_argument("--overlay", action="store_true")
    a = ap.parse_args(argv)
    from PIL import Image
    from . import load, read_image
    src = Path(a.src)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXT) if src.is_dir() else [src]
    if not files:
        sys.exit(f"no images found in {src}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seg = load(a.weights, a.device)
    rows = []
    for i, f in enumerate(files):
        r = seg.predict(f, qc=not a.no_qc)
        lab = np.zeros(r.right_lung.shape, np.uint8); lab[r.right_lung] = 1; lab[r.left_lung & ~r.right_lung] = 2
        stem = f.relative_to(src).with_suffix("").as_posix().replace("/", "__") if src.is_dir() else f.stem
        Image.fromarray(lab).save(out / f"{stem}_mask.png")
        if a.overlay:
            g = (read_image(f) * 255).astype(np.uint8)
            rgb = np.stack([g, g, g], -1).astype(np.float32)
            rgb[r.right_lung] = 0.6 * rgb[r.right_lung] + 0.4 * np.array([0, 160, 255])
            rgb[r.left_lung] = 0.6 * rgb[r.left_lung] + 0.4 * np.array([255, 160, 0])
            Image.fromarray(rgb.astype(np.uint8)).save(out / f"{stem}_overlay.png")
        row = {"file": str(f), "h": lab.shape[0], "w": lab.shape[1]}
        for k, b in (("lung_box", r.lung_box), ("chest_box", r.chest_box)):
            for n, v in zip(("x0", "y0", "x1", "y1"), b or ("",) * 4):
                row[f"{k}_{n}"] = v
        for k, v in r.qc.items():
            row[k] = round(v, 4) if isinstance(v, float) else (";".join(f"{u:.4f}" for u in v) if isinstance(v, list) else v)
        rows.append(row)
        print(f"[{i + 1}/{len(files)}] {f.name} qc_ok={r.qc.get('ok', '')}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} masks and {out / 'results.csv'}")


if __name__ == "__main__":
    main()
