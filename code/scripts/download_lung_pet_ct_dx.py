"""Download the Lung-PET-CT-Dx collection (TCIA, CC BY 4.0, doi 10.7937/TCIA.2020.NNC2-0461) to the D: drive (D-029).

    python scripts/download_lung_pet_ct_dx.py --root "<data>/Lung-PET-CT-Dx" [--workers 4]

Layout under --root:
  manifests/   series list from the TCIA API (series_list.json), the NBIA manifest (.tcia) and its digest (.xlsx)
  annotations/ tumour bounding-box XML annotations (all published revisions, zips + the latest extracted)
  clinical/    statistics-clinical-20201221.xlsx
  dicom/<PatientID>/<StudyInstanceUID>/<SeriesInstanceUID>/*.dcm  (+ LICENSE, .complete marker)
  download_log.csv  one line per series attempt: uid, patient, modality, expected images, files, bytes, status, time

Every series is fetched with curl from the public NBIA API (getImage), checked (zip CRC, number of DICOM files equal to
the API's ImageCount), extracted, and marked complete; the zip is then deleted. Re-running skips completed series, so
the download can be interrupted and resumed. Nothing outside --root is written. curl is used instead of Python HTTPS
because the local antivirus proxy breaks Python's certificate checks (see lcrp.models).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
FILES = {
    "manifests": ["https://www.cancerimagingarchive.net/wp-content/uploads/Lung-PET-CT-Dx-NBIA-Manifest-122220.tcia",
                  "https://www.cancerimagingarchive.net/wp-content/uploads/Lung-PET-CT-Dx-NBIA-Manifest-122220-nbia-digest.xlsx"],
    "annotations": ["https://www.cancerimagingarchive.net/wp-content/uploads/Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020.zip",
                    "https://www.cancerimagingarchive.net/wp-content/uploads/Lung-PET-CT-Dx-Annotations-XML-Files-rev10152020.zip",
                    "https://www.cancerimagingarchive.net/wp-content/uploads/Lung-PET-CT-Dx-Annotations-XML-Files-rev07142020.zip"],
    "clinical": ["https://www.cancerimagingarchive.net/wp-content/uploads/statistics-clinical-20201221.xlsx"],
}
LOCK = threading.Lock()


def curl(url: str, out: Path, timeout: int = 3600) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--retry-delay", "10", "-m", str(timeout),
                        "-o", str(out), "-w", "%{http_code}", url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl {r.returncode} {r.stderr.strip()[:200]}")
    return int(r.stdout or 0)


def series_dir(root: Path, s: dict) -> Path:
    return root / "dicom" / s["PatientID"] / s["StudyInstanceUID"] / s["SeriesInstanceUID"]


def fetch_series(root: Path, s: dict, log: Path) -> str:
    d = series_dir(root, s)
    if (d / ".complete").exists():
        return "skipped"
    t0 = time.time()
    tmp = root / "tmp" / f"{s['SeriesInstanceUID']}.zip"
    status, nfiles, nbytes = "ok", 0, 0
    try:
        curl(f"{API}/getImage?SeriesInstanceUID={s['SeriesInstanceUID']}", tmp)
        nbytes = tmp.stat().st_size
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise RuntimeError("zip CRC error")
            dcm = [n for n in z.namelist() if n.lower().endswith(".dcm")]
            nfiles = len(dcm)
            if nfiles != int(s["ImageCount"]):
                raise RuntimeError(f"{nfiles} DICOM files, API says {s['ImageCount']}")
            d.mkdir(parents=True, exist_ok=True)
            z.extractall(d)
        (d / ".complete").write_text(json.dumps({"files": nfiles, "zip_bytes": nbytes}), encoding="utf-8")
    except Exception as e:  # noqa: BLE001  (logged, retried on the next run)
        status = f"FAILED: {e}"
    finally:
        tmp.unlink(missing_ok=True)
    with LOCK, open(log, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([s["SeriesInstanceUID"], s["PatientID"], s["Modality"], s["ImageCount"], nfiles,
                                 nbytes, status, round(time.time() - t0, 1)])
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    for sub, urls in FILES.items():
        for u in urls:
            out = root / sub / u.rsplit("/", 1)[1]
            if not out.exists():
                curl(u, out, timeout=600)
                print("got", out, out.stat().st_size)
    ann = root / "annotations" / "Lung-PET-CT-Dx-Annotations-XML-Files-rev12222020.zip"
    if not (root / "annotations" / "rev12222020").exists():
        with zipfile.ZipFile(ann) as z:
            assert z.testzip() is None
            z.extractall(root / "annotations" / "rev12222020")
    lst = root / "manifests" / "series_list.json"
    if not lst.exists():
        curl(f"{API}/getSeries?Collection=Lung-PET-CT-Dx&format=json", lst, timeout=300)
    series = json.loads(lst.read_text(encoding="utf-8"))
    log = root / "download_log.csv"
    if not log.exists():
        log.write_text("series_uid,patient,modality,expected_images,files,zip_bytes,status,seconds\n", encoding="utf-8")
    todo = [s for s in series if not (series_dir(root, s) / ".complete").exists()]
    total = sum(float(s["FileSize"]) for s in todo) / 1e9
    print(f"{len(series)} series, {len(todo)} to fetch ({total:.1f} GB)", flush=True)
    done, failed, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_series, root, s, log): s for s in sorted(todo, key=lambda s: s["PatientID"])}
        for f in as_completed(futs):
            st = f.result()
            done += 1
            failed += st.startswith("FAILED")
            if done % 25 == 0 or done == len(todo):
                print(f"{time.strftime('%H:%M')} {done}/{len(todo)} series, {failed} failed, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    print("FINISHED", time.strftime("%Y-%m-%d %H:%M"), f"failed {failed}")


if __name__ == "__main__":
    main()
