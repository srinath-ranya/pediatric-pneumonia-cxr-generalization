"""Make the two sample films for the local demo (demo/samples/), from the Kermany test set (CC BY 4.0).

The films are the median-difference examples chosen by scripts/showcase_example_films.py (one normal, one bacterial
pneumonia). They are downscaled (longest side 768 px) and re-saved as JPEG so each stays under about 60 KB: some
antivirus web shields stall larger local HTTP answers (see demo/app.py). Writes new files only; refuses to overwrite.

    python scripts/make_demo_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets" / "Pediatric-CXR-v2" / "test"
OUT = ROOT / "demo" / "samples"
FILMS = {"normal": ("normal", "IM-0031-0001.jpeg"), "pneumonia": ("bacterial", "person121_bacteria_580.jpeg")}
SIDE, QUALITY, LIMIT = 768, 80, 60 * 1024

README = """# Sample films for the demo

Two frontal chest X-rays of children, from the test set of Kermany et al. (2018), *Labeled Optical Coherence
Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data v2, doi:10.17632/rscbjbr9sj.2,
licensed **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).

| File | Label in the dataset | Original file | Change |
| --- | --- | --- | --- |
{rows}

Changes: downscaled so the longest side is {side} px and re-saved as JPEG (quality {q}), to keep the demo light.
The file properties the demo reports for these copies (size, bytes per pixel) therefore differ from the originals.
Research use only; not for clinical use.
"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, (cls, name) in FILMS.items():
        dst = OUT / f"sample_{tag}.jpg"
        if dst.exists():
            print(f"exists, not overwritten: {dst}")
        else:
            im = Image.open(SRC / cls / name).convert("L")
            s = min(1.0, SIDE / max(im.size))
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(dst, "JPEG", quality=QUALITY, optimize=True)
        size = dst.stat().st_size
        print(f"{dst.name}: {Image.open(dst).size}, {size // 1024} KB")
        if size > LIMIT:
            print(f"  over {LIMIT // 1024} KB: lower QUALITY or SIDE", file=sys.stderr)
            return 1
        rows.append(f"| `{dst.name}` | {cls if cls == 'normal' else 'bacterial pneumonia'} | `{cls}/{name}` | "
                    f"downscaled, JPEG |")
    readme = OUT / "README.md"
    if not readme.exists():
        readme.write_text(README.format(rows="\n".join(rows), side=SIDE, q=QUALITY), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
