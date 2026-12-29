"""Extra lung-segmentation baselines for the segmenter paper (D-123): CheXmask HybridGNet and MedSAM.

Baselines (third-party code in third_party/, weights in models/; both loaded with torch.load(weights_only=True)):
  HybridGNet  Gaggion et al. (CheXmask, Sci Data 2024), the model that produced the CheXmask masks.
              weights models/hybridgnet/SegmentationModel/bestMSE.pt (sha256 of the Drive archive e665e1c1...).
              Preprocessing as CheXmask DataPreparation (PIL bilinear resize in place of cv2.resize, whose default is also
              bilinear; OpenCV is not installed): remove zero padding, pad to a centred square, resize
              to 1024, grey / 255. Output 44 + 50 + 26 landmarks (right lung, left lung, heart) mapped back to original
              pixels and filled as polygons.
  MedSAM      Ma et al. (Nat Commun 2024), ViT-B, models/medsam/medsam_vit_b.pth (sha256 34b34b78...). Box-prompted:
              one prompt per lung. Two prompt sources: (a) "oracle" = the V7 reference lung's box + 5% margin (an upper
              bound, it sees the answer's extent); (b) "auto" = each PSPNet lung's box + 5% margin (a fully automatic
              pipeline). Preprocessing as MedSAM_Inference.py: resize to 1024 (bicubic), min-max to [0,1], 3 channels.
Reference and scoring exactly as D-116 / cxr_lungseg test: V7 polygons rasterised at 224 after squashing; Ignore
polygons excluded; Dice, recall, precision; heart-inclusive variants because V7's lung includes most of the heart.
Sets: Kermany test split (patient-grouped, 618 images), and the 88-image outlining sample (masks saved for later
scoring against the owner's outlines).
Usage: python scripts/seg_baselines.py kermany | sample
Writes runs/baselines/kermany_test_per_image.csv, runs/baselines/kermany_test.json, runs/baselines/sample_masks.npz.
"""
import csv
import json
import sys
import time
from pathlib import Path

import types

import numpy as np
from PIL import Image, ImageDraw
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs" / "baselines"
HG_SRC = ROOT / "third_party" / "chexmask_src" / "CheXmask-Database-main" / "HybridGNet"
MS_SRC = ROOT / "third_party" / "medsam_src" / "MedSAM-main"
RT = 224


# ------------------------------------------------------------------------------------------------ HybridGNet
def load_hybridgnet():
    # torch_geometric 2.3.1 lives only in third_party/pyg231 (pip --target, no deps): HybridGNet's ChebConv subclass
    # needs the pre-2.5 propagate API, and installing into AI-ML landed in the shared user site (removed, D-123).
    sys.path.insert(0, str(ROOT / "third_party" / "pyg231"))
    sys.path.insert(0, str(HG_SRC))
    from models.HybridGNet2IGSC import Hybrid  # imports torch_geometric (and transformers) first, without any stub
    import importlib.machinery
    stub = "cv2" not in sys.modules
    if stub:  # HybridGNet utils imports cv2 but the functions used here do not call it; OpenCV is not installed
        sys.modules["cv2"] = types.ModuleType("cv2")
        sys.modules["cv2"].__spec__ = importlib.machinery.ModuleSpec("cv2", None)
    from utils.utils import scipy_to_torch_sparse, genMatrixesLungsHeart
    if stub:
        del sys.modules["cv2"]
    A, AD, D, U = genMatrixesLungsHeart()
    N1, N2 = A.shape[0], AD.shape[0]
    A, AD, D, U = (sp.csc_matrix(m).tocoo() for m in (A, AD, D, U))
    A_ = [A.copy()] * 3 + [AD.copy()] * 3
    A_t, D_t, U_t = ([scipy_to_torch_sparse(x).cuda() for x in X] for X in (A_, [D.copy()], [U.copy()]))
    cfg = {"n_nodes": [N1, N1, N1, N2, N2, N2], "latents": 64, "inputsize": 1024, "filters": [2, 32, 32, 32, 16, 16, 16],
           "skip_features": 32}
    net = Hybrid(cfg.copy(), D_t, U_t, A_t).cuda()
    sd = torch.load(ROOT / "models" / "hybridgnet" / "SegmentationModel" / "bestMSE.pt", map_location="cuda", weights_only=True)
    net.load_state_dict(sd); net.eval()
    sys.path.remove(str(HG_SRC))
    return net


def hg_prep(img):
    """CheXmask DataPreparation: remove padding (pixels <= 1), pad to centred square, resize 1024."""
    ys, xs = np.nonzero(img > 1)
    x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    crop = img[y:y + h, x:x + w]
    L = max(h, w); ph, pw = (L - h) // 2, (L - w) // 2
    sq = np.zeros((L, L), img.dtype); sq[ph:ph + h, pw:pw + w] = crop
    return np.asarray(Image.fromarray(sq).resize((1024, 1024), Image.BILINEAR)), (x, y, pw, ph, L)


@torch.no_grad()
def hg_predict(net, img):
    """img: uint8 grey original. Returns (right, left, heart) polygons in original pixel coordinates."""
    im, (x, y, pw, ph, L) = hg_prep(img)
    t = torch.from_numpy(im / 255.0).float()[None, None].cuda()
    out = net(t)
    if isinstance(out, (tuple, list)):
        out = out[0]
    pts = out.cpu().numpy().reshape(-1, 2) * 1024
    pts = pts * (L / 1024.0) - np.array([pw, ph]) + np.array([x, y])
    return pts[:44], pts[44:94], pts[94:]


def fill(polys, w, h, size=RT):
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im)
    for p in polys:
        q = np.asarray(p, float) * [size / w, size / h]
        if len(q) >= 3:
            d.polygon([tuple(v) for v in q], fill=1)
    return np.asarray(im, bool)


# ------------------------------------------------------------------------------------------------ MedSAM
def load_medsam():
    sys.path.insert(0, str(MS_SRC))
    import functools
    from segment_anything import sam_model_registry
    build_sam = sys.modules["segment_anything.build_sam"]  # the module (the package re-exports a function of that name)
    real_load = build_sam.torch.load
    build_sam.torch.load = functools.partial(real_load, weights_only=True)  # the checkpoint is an untrusted pickle
    try:
        net = sam_model_registry["vit_b"](checkpoint=str(ROOT / "models" / "medsam" / "medsam_vit_b.pth"))
    finally:
        build_sam.torch.load = real_load
    net = net.cuda().eval()
    sys.path.remove(str(MS_SRC))
    return net


@torch.no_grad()
def medsam_embed(net, img):
    r = np.asarray(Image.fromarray(img).resize((1024, 1024), Image.BICUBIC), np.float32)
    r = np.repeat(r[:, :, None], 3, -1)
    r = (r - r.min()) / max(r.max() - r.min(), 1e-8)
    t = torch.from_numpy(r).permute(2, 0, 1)[None].cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        return net.image_encoder(t).float()


@torch.no_grad()
def medsam_box(net, emb, box, w, h, size=RT):
    """box [x0,y0,x1,y1] in original pixels -> bool mask on the size x size squashed grid."""
    b = torch.tensor([[box[0] * 1024 / w, box[1] * 1024 / h, box[2] * 1024 / w, box[3] * 1024 / h]], dtype=torch.float, device="cuda")
    se, de = net.prompt_encoder(points=None, boxes=b[:, None, :], masks=None)
    lo, _ = net.mask_decoder(image_embeddings=emb, image_pe=net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=se,
                             dense_prompt_embeddings=de, multimask_output=False)
    return (F.interpolate(torch.sigmoid(lo), size=(size, size), mode="bilinear", align_corners=False)[0, 0] > 0.5).cpu().numpy()


def box_of(m, w, h, size, margin=0.05):
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return None
    x0, x1, y0, y1 = xs.min() / size * w, (xs.max() + 1) / size * w, ys.min() / size * h, (ys.max() + 1) / size * h
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return [max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)]


# ------------------------------------------------------------------------------------------------ scoring
def scores(P, V, ign):
    P, V = P & ~ign, V & ~ign
    i, sp_, sv = (P & V).sum(), P.sum(), V.sum()
    return dict(dice=2 * i / max(sp_ + sv, 1), recall=i / max(sv, 1), precision=i / max(sp_, 1) if sp_ else np.nan)


def cmd_kermany():
    import cxr_lungseg as LS
    import cxr_seg_audit as S
    from sklearn.metrics import roc_auc_score
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    _, _, meta, M = LS.build_kermany()
    man = {r["clean_path"]: r for r in csv.DictReader(open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline=""))}
    te = [k for k, m in enumerate(meta) if m["split"] == "test"]
    hg, ms, psp = load_hybridgnet(), load_medsam(), S.load_net()
    import cxr_threesite as c3
    rows, t0 = [], time.time()
    for n, k in enumerate(te):
        m = M[k]; w, h = m["w"], m["h"]
        img = np.asarray(Image.open(ROOT / man[m["key"]]["clean_path"]).convert("L"))
        assert img.shape == (h, w), (img.shape, w, h)
        Rr, Ll, ig = LS.raster_sides(m, RT); V = Rr | Ll
        rl, ll, hh = hg_predict(hg, img)
        HGl = fill([rl], w, h) | fill([ll], w, h); HGh = HGl | fill([hh], w, h)
        # PSPNet on the same image (its own preprocessing via the audit helper, on the squashed 448 view)
        x448 = torch.from_numpy(np.asarray(Image.fromarray(img).resize((448, 448), Image.BOX)) / 255.0).float()[None, None].cuda()
        pp = S.predict(psp, x448).cpu().numpy()[0] > 0.5
        emb = medsam_embed(ms, img)
        MSo, MSa = np.zeros((RT, RT), bool), np.zeros((RT, RT), bool)
        for ref, pr in ((Rr, pp[5]), (Ll, pp[4])):
            bo, ba = box_of(ref, w, h, RT), box_of(pr, w, h, RT)
            if bo:
                MSo |= medsam_box(ms, emb, bo, w, h)
            if ba:
                MSa |= medsam_box(ms, emb, ba, w, h)
        row = dict(key=m["key"], label=m["label"])
        for name, P in (("hg", HGl), ("hgh", HGh), ("ms_oracle", MSo), ("ms_auto", MSa)):
            for a, b in scores(P, V, ig).items():
                row[f"{name}_{a}"] = float(b)
        rows.append(row)
        if n % 100 == 0:
            print(f"{n}/{len(te)} ({time.time() - t0:.0f} s)", flush=True)
    with open(OUT / "kermany_test_per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    # join with our model / PSPNet per-image results from the lungseg test (same 618 keys)
    prev = {r["key"]: r for r in csv.DictReader(open(LS.OUT / "test_per_image.csv", newline=""))}
    for r in rows:
        p = prev[r["key"]]
        for c in ("psp_dice", "psph_dice", "psp_recall", "s0_dice", "s0_recall", "s0_precision"):
            r[c] = float(p[c])
    col = lambda c, sel=None: np.array([r[c] for r in rows if sel is None or sel(r)], float)
    groups = {"all": None, "normal": lambda r: r["label"] == "normal", "bacterial": lambda r: r["label"] == "bacterial",
              "viral": lambda r: r["label"] == "viral", "pneumonia": lambda r: r["label"] != "normal"}
    models = {"ours (seed 0)": "s0", "PSPNet lungs": "psp", "PSPNet lungs+heart": "psph", "HybridGNet lungs": "hg",
              "HybridGNet lungs+heart": "hgh", "MedSAM auto boxes": "ms_auto", "MedSAM oracle boxes": "ms_oracle"}

    def med_ci(x):
        x = x[~np.isnan(x)]
        b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
        return [float(np.median(x)), *map(float, np.percentile(b, (2.5, 97.5)))]

    J = {"n": len(rows), "groups": {}, "auc_low_recall_pneumonia": {}, "paired_ours_minus": {}}
    y = np.array([r["label"] != "normal" for r in rows])
    for name, p in models.items():
        if f"{p}_recall" in rows[0]:
            J["auc_low_recall_pneumonia"][name] = float(roc_auc_score(y, -col(f"{p}_recall")))
    for g, sel in groups.items():
        J["groups"][g] = {name: {"dice": med_ci(col(f"{p}_dice", sel)),
                                 "share_dice_lt_0.85": float((col(f"{p}_dice", sel) < 0.85).mean()),
                                 **({"recall": med_ci(col(f"{p}_recall", sel))} if f"{p}_recall" in rows[0] else {})}
                          for name, p in models.items()}
        J["groups"][g]["n"] = int(len(col("s0_dice", sel)))
        d = {}
        for name, p in models.items():
            if p == "s0":
                continue
            diff = col("s0_dice", sel) - col(f"{p}_dice", sel)
            bs = [np.mean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]
            d[name] = [float(diff.mean()), *map(float, np.percentile(bs, (2.5, 97.5)))]
        J["paired_ours_minus"][g] = d
    (OUT / "kermany_test.json").write_text(json.dumps(J, indent=1))
    for g in groups:
        print(g, {k: round(v["dice"][0], 3) for k, v in J["groups"][g].items() if k != "n"})
    print("AUC low recall -> pneumonia", {k: round(v, 3) for k, v in J["auc_low_recall_pneumonia"].items()})
    print("BASELINES DONE", flush=True)


def cmd_sample():
    """Masks on the 88-image outlining sample (native PNGs), saved for scoring against the owner's outlines later."""
    import cxr_lungseg as LS
    import cxr_seg_audit as S
    OUT.mkdir(parents=True, exist_ok=True)
    hg, ms, psp = load_hybridgnet(), load_medsam(), S.load_net()
    net, _ = LS.load_model(0)
    samp = ROOT / "datasets" / "Outline-sample-v1"
    res = {}
    for r in csv.DictReader(open(samp / "key.csv", newline="")):
        img = np.asarray(Image.open(samp / "images" / f"{r['code']}.png").convert("L"))
        h, w = img.shape
        rl, ll, hh = hg_predict(hg, img)
        x448 = torch.from_numpy(np.asarray(Image.fromarray(img).resize((448, 448), Image.BOX)) / 255.0).float()[None, None].cuda()
        pp = S.predict(psp, x448).cpu().numpy()[0] > 0.5
        ours = (LS.predict(net, x448, RT) > 0.5).cpu().numpy()[0]
        emb = medsam_embed(ms, img)
        msa = np.zeros((2, RT, RT), bool)
        for s_, pr in enumerate((pp[5], pp[4])):
            b = box_of(pr, w, h, RT)
            if b:
                msa[s_] = medsam_box(ms, emb, b, w, h)
        res[r["code"]] = np.stack([fill([rl], w, h), fill([ll], w, h), fill([hh], w, h), pp[5], pp[4], pp[8], ours[0], ours[1], msa[0], msa[1]])
    np.savez_compressed(OUT / "sample_masks.npz", channels=np.array(
        ["hg_right", "hg_left", "hg_heart", "psp_right", "psp_left", "psp_heart", "ours_right", "ours_left", "msauto_right", "msauto_left"]),
        **res)
    print(f"SAMPLE DONE {len(res)}", flush=True)


if __name__ == "__main__":
    {"kermany": cmd_kermany, "sample": cmd_sample}[sys.argv[1]]()
