"""Convert the annotated CT slices of Lung-PET-CT-Dx to windowed 8-bit PNGs for external evaluation (D-029).

Follows docs/external_eval_protocol.md (fixed before any Lung-PET-CT-Dx image was scored):
  * slices used: axial CT slices that carry a tumour bounding box in the rev12222020 XML annotations;
  * classes: A -> adenocarcinoma, E -> large_cell, G -> squamous_cell; B (small-cell) excluded; no normal class;
  * windows: lung W1500/L-600 (primary) and mediastinal W350/L40 (sensitivity), linear map to 0-255;
  * the whole slice is saved at native size (the evaluation transform resizes it exactly as in CV).

Exclusions are counted and written to the audit report: non-CT, non-axial, annotation file without a matching DICOM,
object names that disagree with the patient's class letter.

    python scripts/convert_lung_pet_ct_dx.py --root <data>/Lung-PET-CT-Dx

Writes <root>/png/{lung,mediastinal}/<patient>/<SOPInstanceUID>.png, splits/lpcd_manifest.csv and
reports/lpcd_conversion.md. Refuses to overwrite any of them.
"""

from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

LABELS = {"A": "adenocarcinoma", "E": "large_cell", "G": "squamous_cell"}  # B (small-cell) excluded
WINDOWS = {"lung": (1500, -600), "mediastinal": (350, 40)}


def window(hu, w, l):
    lo = l - w / 2
    return (np.clip((hu - lo) / w, 0, 1) * 255 + 0.5).astype(np.uint8)


def read_xml(p):
    root = ET.parse(p).getroot()
    objs = []
    for o in root.iter("object"):
        b = o.find("bndbox")
        objs.append((o.findtext("name", "").strip().upper(),  # some files use lower case ('a')
                     *(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return objs


def sop_of(f):
    try:
        d = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["SOPInstanceUID"])
        return str(d.SOPInstanceUID), f
    except Exception:
        return None, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("splits/lpcd_manifest.csv"))
    ap.add_argument("--report", type=Path, default=Path("reports/lpcd_conversion.md"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = a.root / "png"
    for p in (a.manifest, a.report, out):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")

    ann_dir = a.root / "annotations" / "rev12222020" / "Annotation"
    ct_series = defaultdict(list)  # patient -> CT series dirs
    with open(a.root / "download_log.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["modality"] == "CT":
                ct_series[r["patient"]].append(r["series_uid"])

    cnt = Counter()
    rows = []
    patients = sorted(p.name for p in ann_dir.iterdir() if p.is_dir())
    cnt["annotated_patients"] = len(patients)
    for pid in patients:
        letter = pid[0]
        xmls = sorted(ann_dir.joinpath(pid).glob("*.xml"))
        if letter not in LABELS:
            cnt[f"excluded_class_{letter}_slices"] += len(xmls)
            continue
        cnt[f"annotation_files_{letter}"] += len(xmls)
        patient = f"Lung_Dx-{pid}"
        pdir = a.root / "dicom" / patient
        files = [f for s in ct_series.get(patient, []) for f in pdir.glob(f"*/{s}/*.dcm")]
        with ThreadPoolExecutor(a.workers) as ex:
            index = {u: f for u, f in ex.map(sop_of, files) if u}
        for x in xmls:
            sop = x.stem
            try:
                objs = read_xml(x)
            except ET.ParseError:  # one file in rev12222020 (A0024) is a macOS AppleDouble stub, not XML
                cnt["unreadable_annotation_file"] += 1
                continue
            names = {o[0] for o in objs}
            if sop not in index:
                cnt["no_matching_CT_dicom"] += 1
                continue
            if names != {letter}:
                cnt["object_name_disagrees_with_patient_class"] += 1
                continue
            d = pydicom.dcmread(index[sop])
            iop = np.asarray(getattr(d, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0]), float)
            if abs(abs(np.cross(iop[:3], iop[3:])[2]) - 1) > 0.05:
                cnt["non_axial"] += 1
                continue
            hu = d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + \
                float(getattr(d, "RescaleIntercept", 0))
            rel = f"{patient}/{sop}.png"
            for wname, (w, l) in WINDOWS.items():
                dst = out / wname / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(window(hu, w, l)).save(dst)
            o = objs[0]
            rows.append({"path": rel, "label": letter, "group": patient, "patient": patient,
                         "series": index[sop].parent.name, "sop": sop, "rows": d.Rows, "cols": d.Columns,
                         "n_boxes": len(objs), "xmin": o[1], "ymin": o[2], "xmax": o[3], "ymax": o[4]})
            cnt[f"kept_{letter}"] += 1
        print(f"{pid}: {sum(r['patient'] == patient for r in rows)} slices", flush=True)

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(a.manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pats = defaultdict(set)
    for r in rows:
        pats[r["label"]].add(r["patient"])
    sizes = Counter((r["rows"], r["cols"]) for r in rows)
    per_pat = Counter(r["patient"] for r in rows)
    lines = ["# Lung-PET-CT-Dx conversion for external evaluation", "",
             f"Source: `{a.root}` (TCIA Lung-PET-CT-Dx, CC BY 4.0, D-029); annotations rev12222020.",
             "Protocol: `docs/external_eval_protocol.md`. Generated by `scripts/convert_lung_pet_ct_dx.py`.", "",
             "## Kept slices", "", "| Class | Label | Patients | Slices | Slices per patient (median, range) |",
             "| --- | --- | --- | --- | --- |"]
    for k, lab in LABELS.items():
        c = [per_pat[p] for p in pats[k]]
        rng = f"{int(np.median(c))} ({min(c)}-{max(c)})" if c else "-"
        lines.append(f"| {k} | {lab} | {len(pats[k])} | {cnt[f'kept_{k}']} | {rng} |")
    lines += ["", f"Total: {len(rows)} slices from {len(per_pat)} patients.", "",
              "## Counts and exclusions", "", "| Item | Count |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in sorted(cnt.items())]
    lines += ["", "## Slice sizes", "", "| Rows x cols | Slices |", "| --- | --- |"]
    lines += [f"| {r} x {c} | {n} |" for (r, c), n in sizes.most_common()]
    a.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
