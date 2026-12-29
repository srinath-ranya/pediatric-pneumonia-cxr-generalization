"""Verify the NIH ChestX-ray14 download on E: (D-069). Read-only: nothing is moved, deleted or rewritten.

NIH publishes no checksums for the 12 Box archives, so the checks are internal:
  1. each images_0XX.tar.gz decompresses to the end (the gzip CRC-32 and length trailer catch corrupted downloads);
  2. every PNG in each archive is byte-identical (MD5) to its extracted copy under images_0XX/images/;
  3. every PNG passes Pillow's verify() (PNG chunk CRCs) and is 1024 x 1024 (NIH released all images resized to
     1024 x 1024; Data_Entry's OriginalImage size is the size before that resize. The first run, 2026-12-22 01:52,
     wrongly compared with Data_Entry's size and so reported FAIL on this check alone; `recheck` redoes check 3 from
     the PNG headers and rewrites the verdict in a new report);
  4. the 112,120 images listed in Data_Entry_2017_v2020.csv are each present exactly once, with no extra files; the
     official train_val_list.txt and test_list.txt cover the same 112,120 images without overlap.

    python scripts/nih_verify.py      # writes reports/nih_verify_<stamp>.md/.json (aggregates only)
"""
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NIH = Path(__import__("os").environ.get("NIH_CXR14", "data/ChestX-ray14-NIH"))
IMG = NIH / "images"


def check_archive(k):
    name = f"images_{k:03d}"
    t0 = time.time()
    res = {"archive": name, "members": 0, "identical": 0, "missing_extracted": [], "differ": [], "bad_png": [],
           "sizes": {}, "names": []}
    try:
        with tarfile.open(IMG / f"{name}.tar.gz", "r:gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                data = tf.extractfile(m).read()
                fn = os.path.basename(m.name)
                res["members"] += 1
                res["names"].append(fn)
                ext = IMG / name / "images" / fn
                if not ext.exists():
                    res["missing_extracted"].append(fn)
                elif hashlib.md5(ext.read_bytes()).digest() == hashlib.md5(data).digest():
                    res["identical"] += 1
                else:
                    res["differ"].append(fn)
                try:
                    im = Image.open(io.BytesIO(data))
                    res["sizes"][fn] = list(im.size)
                    im.verify()
                except Exception as e:  # noqa: BLE001
                    res["bad_png"].append([fn, type(e).__name__])
        res["gzip_ok"] = True
    except Exception as e:  # noqa: BLE001
        res["gzip_ok"] = False
        res["error"] = f"{type(e).__name__}: {e}"
    res["extracted_files"] = len(os.listdir(IMG / name / "images")) if (IMG / name / "images").exists() else 0
    res["seconds"] = time.time() - t0
    print(f"{name}: {res['members']} in archive, {res['identical']} identical, {res['extracted_files']} extracted, "
          f"gzip {'ok' if res['gzip_ok'] else 'FAILED'}, bad PNG {len(res['bad_png'])} ({res['seconds']:.0f} s)", flush=True)
    return res


def recheck():
    """Redo check 3 (image size) from the PNG headers and rewrite the verdict, reusing the latest full run."""
    src = sorted((ROOT / "reports").glob("nih_verify_2*.json"))[-1]
    S = json.loads(src.read_text())
    bad = 0
    for k in range(1, 13):
        d = IMG / f"images_{k:03d}" / "images"
        for fn in os.listdir(d):
            with Image.open(d / fn) as im:
                bad += im.size != (1024, 1024)
    S["size_mismatch"], S["size_check"] = bad, "PNG header == 1024 x 1024 (recheck of " + src.name + ")"
    ok = (S["gzip_ok"] == 12 and S["pngs_in_archives"] == S["unique_names"] == S["identical_to_extracted"] == S["extracted_files"]
          == S["data_entry_rows"] == 112120 and not (S["bad_png"] or S["listed_not_found"] or S["found_not_listed"] or bad
                                                       or S["train_test_overlap"] or S["split_vs_entry_mismatch"]))
    S["verdict"] = "PASS" if ok else "FAIL"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"nih_verify_{stamp}.json").write_text(json.dumps(S, indent=1))
    old = (ROOT / "reports" / src.name.replace(".json", ".md")).read_text(encoding="utf-8").splitlines()
    old[0] = f"# NIH ChestX-ray14 download check (D-069): {S['verdict']}"
    old = [f"| Image size not 1024 x 1024 (PNG header; recheck) | {bad} |" if l.startswith("| Image size differs") else l for l in old]
    old.insert(2, f"Recheck {time.strftime('%Y-%m-%d %H:%M')} (`python scripts/nih_verify.py recheck`): the size check of {src.name} "
               "compared against Data_Entry's original (pre-resize) size, which is wrong; redone against 1024 x 1024 from "
               "the PNG headers. All other rows are from that full run.\n")
    (ROOT / "reports" / f"nih_verify_{stamp}.md").write_text("\n".join(old) + "\n", encoding="utf-8")
    print(S["verdict"], f"size mismatches {bad}", ROOT / "reports" / f"nih_verify_{stamp}.md")


def main():
    if sys.argv[1:] == ["recheck"]:
        return recheck()
    with open(NIH / "Data_Entry_2017_v2020.csv", newline="") as fh:
        entry = {r["Image Index"]: (int(r["OriginalImage[Width"]), int(r["Height]"])) for r in csv.DictReader(fh)}
    with ProcessPoolExecutor(2) as ex:
        R = list(ex.map(check_archive, range(1, 13)))
    names = [n for r in R for n in r["names"]]
    sizes = {k: v for r in R for k, v in r["sizes"].items()}
    tv = set((NIH / "train_val_list.txt").read_text().split())
    te = set((NIH / "test_list.txt").read_text().split())
    S = {"archives": len(R), "gzip_ok": sum(r["gzip_ok"] for r in R), "pngs_in_archives": len(names),
         "unique_names": len(set(names)), "identical_to_extracted": sum(r["identical"] for r in R),
         "extracted_files": sum(r["extracted_files"] for r in R),
         "missing_extracted": sum(len(r["missing_extracted"]) for r in R), "differ": sum(len(r["differ"]) for r in R),
         "bad_png": sum(len(r["bad_png"]) for r in R), "data_entry_rows": len(entry),
         "listed_not_found": len(set(entry) - set(names)), "found_not_listed": len(set(names) - set(entry)),
         "size_mismatch": sum(1 for s in sizes.values() if tuple(s) != (1024, 1024)),
         "train_val": len(tv), "test": len(te), "train_test_overlap": len(tv & te),
         "split_vs_entry_mismatch": len((tv | te) ^ set(entry)),
         "per_archive": [{k: r[k] for k in ("archive", "members", "identical", "extracted_files", "gzip_ok", "seconds")}
                         | {"error": r.get("error"), "differ": r["differ"][:20], "missing_extracted": r["missing_extracted"][:20],
                            "bad_png": r["bad_png"][:20]} for r in R]}
    ok = (S["gzip_ok"] == 12 and S["pngs_in_archives"] == S["unique_names"] == S["identical_to_extracted"] == S["extracted_files"]
          == len(entry) == 112120 and not (S["bad_png"] or S["listed_not_found"] or S["found_not_listed"] or S["size_mismatch"]
                                            or S["train_test_overlap"] or S["split_vs_entry_mismatch"]))
    S["verdict"] = "PASS" if ok else "FAIL"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"nih_verify_{stamp}.json").write_text(json.dumps(S, indent=1))
    L = [f"# NIH ChestX-ray14 download check (D-069): {S['verdict']}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/nih_verify.py`; read-only. Location: `{NIH}`. NIH "
         "publishes no checksums, so the checks are internal (see the script's docstring).", "",
         "| Check | Result |", "| --- | --- |",
         f"| Archives that decompress to the end (gzip CRC) | {S['gzip_ok']} / 12 |",
         f"| PNGs in the archives (unique names) | {S['pngs_in_archives']:,} ({S['unique_names']:,}) |",
         f"| Extracted PNGs | {S['extracted_files']:,} |",
         f"| Extracted copies byte-identical to the archive (MD5) | {S['identical_to_extracted']:,} (differ {S['differ']}, missing {S['missing_extracted']}) |",
         f"| PNGs failing Pillow verify | {S['bad_png']} |",
         f"| Data_Entry rows / listed but not found / found but not listed | {S['data_entry_rows']:,} / {S['listed_not_found']} / {S['found_not_listed']} |",
         f"| Image size differs from Data_Entry | {S['size_mismatch']} |",
         f"| Official split: train_val / test / overlap / mismatch with Data_Entry | {S['train_val']:,} / {S['test']:,} / {S['train_test_overlap']} / {S['split_vs_entry_mismatch']} |",
         "", "| Archive | PNGs | Identical | Extracted | gzip | Seconds |", "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {r['archive']} | {r['members']:,} | {r['identical']:,} | {r['extracted_files']:,} | {'ok' if r['gzip_ok'] else 'FAILED'} | {r['seconds']:.0f} |"
          for r in S["per_archive"]]
    (ROOT / "reports" / f"nih_verify_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(S["verdict"], ROOT / "reports" / f"nih_verify_{stamp}.md")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
