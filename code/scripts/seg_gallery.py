"""B3: failure gallery contact sheets for the owner to inspect by eye (D-124). CPU only.

Sheets (24 tiles each, 6 x 4; contours: green = V7 reference where available, cyan = pedlung, red = PSPNet lungs):
  1 kermany_worst_pedlung   Kermany test, the 24 lowest pedlung Dice (runs/pedlung_release/parity_per_image.csv)
  2 kermany_worst_pspnet    Kermany test, the 24 lowest PSPNet-lungs Dice (runs/error_map/per_image.npz)
  3 nih_0-5_qcfail          NIH children 0-5 failing pedlung C1-C4 (runs/lungseg/apply_checks.npz), 24 at random (seed 0)
  4 vindr_lt1_qcfail        VinDr-PCXR < 1 year failing pedlung C1-C4, 24 at random (seed 0). RESTRICTED: stays local.
  5 vindr_lt1_pass          VinDr-PCXR < 1 year passing C1-C4, 24 at random (seed 0), to judge whether passing means right.
Tile caption: short code + Dice or failed checks. No diagnosis shown on NIH/VinDr sheets except in the key CSV.
Writes runs/gallery/<sheet>.png and runs/gallery/<sheet>_key.csv (git-ignored folder).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release" / "pedlung-v0.1"
OUT = ROOT / "runs" / "gallery"
sys.path.insert(0, str(REL)); sys.path.insert(0, str(REL / "eval")); sys.path.insert(0, str(ROOT / "scripts"))
import pedlung  # noqa: E402
import evaluate_v7 as E  # noqa: E402

T = 300  # tile size


def edge(m):
    return m & ~ndi.binary_erosion(m, iterations=2)


def tile(img, masks, caption):
    """img float (H,W) [0,1]; masks list of (bool mask any size, rgb)."""
    g = (np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((T, T), Image.BILINEAR)))
    rgb = np.stack([g] * 3, -1)
    for m, c in masks:
        if m is None:
            continue
        mm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((T, T), Image.NEAREST)) > 0
        rgb[edge(mm)] = c
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, T, 16], fill=(0, 0, 0)); d.text((3, 2), caption, fill=(255, 255, 0))
    return im


def sheet(tiles, path, title):
    W = 6; H = (len(tiles) + W - 1) // W
    S = Image.new("RGB", (W * T, H * T + 22), (30, 30, 30))
    ImageDraw.Draw(S).text((6, 4), title, fill=(255, 255, 255))
    for i, t in enumerate(tiles):
        S.paste(t, ((i % W) * T, 22 + (i // W) * T))
    S.save(path)
    print(path, len(tiles))


def main():
    import torchxrayvision as xrv
    import cxr_shortcut as cs
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    seg = pedlung.load(device="cpu")
    psp = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cs.XRV)).eval()

    def psp_mask(img):
        x = F.interpolate(torch.from_numpy(img)[None, None], size=(448, 448), mode="area")
        with torch.no_grad():
            p = torch.sigmoid(psp(x * 2048 - 1024))[0].numpy() > 0.5
        return p[4] | p[5]

    GREEN, CYAN, RED = (0, 230, 0), (0, 220, 255), (255, 60, 60)
    # --- Kermany sheets
    split = {r["fname"]: r for r in csv.DictReader(open(REL / "eval" / "kermany_v7_split.csv", newline="")) if r["split"] == "test"}
    v7 = {}
    for fj in (ROOT / "datasets" / "V7-lung-outlines" / "darwin_json").glob("*.json"):
        J = json.load(open(fj, encoding="utf-8")); im = J["image"]
        v7[im["original_filename"]] = J
    par = list(csv.DictReader(open(ROOT / "runs" / "pedlung_release" / "parity_per_image.csv", newline="")))
    em = np.load(ROOT / "runs" / "error_map" / "per_image.npz")
    tst = [r for r in csv.DictReader(open(REL / "eval" / "kermany_v7_split.csv", newline="")) if r["split"] == "test"]
    assert len(tst) == len(em["dice_psp"])
    worst_ped = [r["fname"] for r in sorted(par, key=lambda r: float(r["dice"]))[:24]]
    worst_psp = [tst[i]["fname"] for i in np.argsort(em["dice_psp"])[:24]]
    dped = {r["fname"]: float(r["dice"]) for r in par}
    dpsp = {r["fname"]: float(d) for r, d in zip(tst, em["dice_psp"])}
    for name, lst in (("kermany_worst_pedlung", worst_ped), ("kermany_worst_pspnet", worst_psp)):
        tiles, key = [], []
        for j, fn in enumerate(lst):
            r = split[fn]; w, h = int(r["w"]), int(r["h"])
            img = np.asarray(Image.open(ROOT / "datasets" / "Pediatric-CXR-raw" / r["kermany_folder"] / fn).convert("L"), np.float32) / 255
            V = E.raster(E.polys(v7[fn], "Lung"), w, h)
            res = seg.predict(img, qc=False)
            tiles.append(tile(img, [(V, GREEN), (res.prob.max(0) > 0.5, CYAN), (psp_mask(img), RED)],
                              f"K{j + 1:02d} ped {dped[fn]:.2f} psp {dpsp[fn]:.2f}"))
            key.append(dict(code=f"K{j + 1:02d}", fname=fn, label=r["label"], dice_pedlung=dped[fn], dice_pspnet=dpsp[fn]))
        sheet(tiles, OUT / f"{name}.png", f"{name}: green V7, cyan pedlung, red PSPNet lungs (Dice on 224 grid)")
        with open(OUT / f"{name}_key.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(key[0])); wr.writeheader(); wr.writerows(key)
    # --- NIH / VinDr sheets from the caches (memory-mapped; same arrays the models saw)
    import cxr_threesite as c3
    import pcxr_external_vindr as v
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    z = np.load(ROOT / "runs" / "lungseg" / "apply_checks.npz", allow_pickle=True)
    grp = z["grp"]
    fail = ~(z["ours_C1"].astype(bool) & z["ours_C2"].astype(bool) & z["ours_C3"].astype(bool) & z["ours_C4"].astype(bool))
    XV = np.load(c3.VCACHE, mmap_mode="r"); XT = np.load(v.OUT / "cache_stretch448.npy", mmap_mode="r")
    XN = np.load(c3.NIH_CACHE, mmap_mode="r")
    tmeta, _ = v.load_meta(); tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    vt_pos = {}
    k = 0
    for i, r in enumerate(rows):
        if r["site"] == "vindr_train":
            vt_pos[i] = k; k += 1

    def get(i):
        r = rows[i]
        if r["site"] == "nih":
            return np.asarray(XN[int(r["nih_row"])], np.float32) / 255
        if r["site"] == "vindr_test":
            return np.asarray(XT[tix[r["key"]]], np.float32) / 255
        return np.asarray(XV[vt_pos[i]], np.float32) / 255

    rng = np.random.default_rng(0)
    for name, sel in (("nih_0-5_qcfail", (grp == "NIH 0-5") & fail), ("vindr_lt1_qcfail", (grp == "VinDr <1") & fail),
                      ("vindr_lt1_pass", (grp == "VinDr <1") & ~fail)):
        ii = np.nonzero(sel)[0]
        ii = rng.choice(ii, min(24, len(ii)), replace=False)
        tiles, key = [], []
        for j, i in enumerate(ii):
            img = get(i)
            res = seg.predict(img, qc=False)
            fl = [c for c in ("C1", "C2", "C3", "C4") if not bool(z[f"ours_{c}"][i])]
            tiles.append(tile(img, [(res.prob.max(0) > 0.5, CYAN), (psp_mask(img), RED)],
                              f"{name[:1].upper()}{j + 1:02d} fail {','.join(fl) or '-'} area {z['ours_area'][i]:.2f}"))
            key.append(dict(code=f"{name[:1].upper()}{j + 1:02d}", row=int(i), site=rows[i]["site"], label=rows[i]["label"],
                            failed=";".join(fl), area=float(z["ours_area"][i])))
        sheet(tiles, OUT / f"{name}.png", f"{name}: cyan pedlung, red PSPNet lungs" + (" - RESTRICTED, do not share" if "vindr" in name else ""))
        with open(OUT / f"{name}_key.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(key[0])); wr.writeheader(); wr.writerows(key)


if __name__ == "__main__":
    main()
