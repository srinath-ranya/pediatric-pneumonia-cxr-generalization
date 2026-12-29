"""Pre-publish check for the showcase repository (D-133). Exit code 1 if anything must be fixed.

    python tools/check_release.py <repo folder> [--vindr-csv <folder with VinDr-PCXR image_labels_*.csv, annotations_*.csv>]

FAIL: model weights or array files; DICOM/NIfTI; PDFs or Office files; images outside figures/ (except the two named
Kermany sample films in demo/samples/, CC BY 4.0); any VinDr-PCXR image ID
(exact match against the CSVs given); local absolute paths; secrets (tokens, private keys).
WARN: other 32-character hex strings; e-mail addresses; placeholders like [Author name]; files over 5 MB.
Figures are not inspected for content: look at each one before publishing.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

FAIL_EXT = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5", ".npy", ".npz", ".pkl", ".joblib", ".dcm",
            ".dicom", ".nii", ".gz", ".zip", ".pdf", ".docx", ".doc", ".pptx", ".xlsx"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
ALLOWED_IMAGES = {"demo/samples/sample_normal.jpg", "demo/samples/sample_pneumonia.jpg"}  # public Kermany films, CC BY 4.0
TEXT_EXT = {".py", ".sh", ".md", ".txt", ".csv", ".json", ".cff", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".html",
            ".js", ".css", ""}
ABS_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/](?:Users|LUNG|Lung|ProgramData|Program Files)|/mnt/[a-z]/|/home/[a-z]|"
                      r"C:\\\\Users|Users[\\/]ranya", re.I)
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_\w{30,}|AKIA[0-9A-Z]{16}|"
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[bp]-[A-Za-z0-9-]{20,}")
HEX32 = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PLACEHOLDER = re.compile(r"\[(Author name|Family name|Given name|YYYY-MM-DD)\]")


def vindr_ids(folder):
    ids = set()
    for p in Path(folder).glob("*.csv"):
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                v = (row.get("image_id") or "").strip().lower()
                if v:
                    ids.add(v)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--vindr-csv", default="")
    a = ap.parse_args()
    root = Path(a.repo)
    ids = vindr_ids(a.vindr_csv) if a.vindr_csv else set()
    if a.vindr_csv and not ids:
        sys.exit(f"no VinDr-PCXR image IDs found in {a.vindr_csv}")
    fails, warns, n = [], [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        n += 1
        rel, ext = p.relative_to(root).as_posix(), p.suffix.lower()
        if p.stat().st_size > 5e6:
            warns.append(f"{rel}: larger than 5 MB")
        if ext in FAIL_EXT:
            fails.append(f"{rel}: file type {ext} is not allowed")
            continue
        if ext in IMG_EXT:
            if not rel.startswith("figures/") and rel not in ALLOWED_IMAGES:
                fails.append(f"{rel}: image outside figures/")
            continue
        if ext not in TEXT_EXT:
            warns.append(f"{rel}: unchecked file type {ext}")
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(t.splitlines(), 1):
            if ABS_PATH.search(line):
                fails.append(f"{rel}:{i}: local path: {line.strip()[:100]}")
            if SECRET.search(line):
                fails.append(f"{rel}:{i}: possible secret")
            for h in HEX32.findall(line.lower()):
                (fails if h in ids else warns).append(
                    f"{rel}:{i}: {'VinDr-PCXR image ID' if h in ids else '32-hex string (check it)'}: {h}")
            if EMAIL.search(line):
                warns.append(f"{rel}:{i}: e-mail address: {EMAIL.search(line).group(0)}")
            if PLACEHOLDER.search(line):
                warns.append(f"{rel}:{i}: placeholder {PLACEHOLDER.search(line).group(0)}")
    print(f"checked {n} files; VinDr-PCXR IDs loaded: {len(ids)}")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    if not ids:
        print("FAIL no --vindr-csv given: VinDr-PCXR IDs were not checked")
        fails.append("ids")
    print("RESULT:", "FAIL" if fails else "PASS (now look at every figure)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
