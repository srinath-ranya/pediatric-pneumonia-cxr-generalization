"""CXR Foundation (Google HAI-DEF) image and text embeddings for the D-129 foundation-model test. RUNS IN WSL ONLY.

Environment: WSL Ubuntu, venv ~/wavescreen-tf (TensorFlow 2.22.1 with CUDA, tensorflow-text 2.22.0, tensorflow-hub,
tf-keras, pypng), set up by the owner with scripts/wsl_setup_cxr_foundation.sh. Not run from Windows (TensorFlow has no
Windows GPU build and tensorflow-text has no Windows wheel).

Model     google/cxr-foundation @ e5af8ea4 (downloaded on Windows by scripts/fm_google_download.py into models/hf).
          ELIXR-C  (elixr-c-v2-pooled): PNG in a serialized tf.train.Example -> feature map 'feature_maps_0' (8x8x1376).
          ELIXR-B  (pax-elixr-b-text, Q-former): image feature map -> 'all_contrastive_img_emb' (32x128, text-aligned)
                   and, if present, 'img_emb' (32x768); text ids/paddings -> 'contrastive_txt_emb' (128).
          Signature names and keys follow Google's quick-start notebook; `inspect` prints them, and the script stops
          with an error if a key is missing rather than guessing.
Inputs    The same uint8 grey caches as every other probe (D-084, D-085): Kermany 5,371 (448 px), VinDr-PCXR train
          6,058 and test 1,077 (448 px), NIH train 51,376 and test 10,416 (224 px). Each image is written as an 8-bit
          greyscale PNG after subtracting its minimum (Google's png_to_tfexample helper); the SavedModel does its own
          resizing. Google recommends 1,024 px inputs; our caches are 448 / 224 px, the same inputs RAD-DINO and
          EmbeddingGemma saw, so the comparison is like for like (a stated limitation, not tuned).
Outputs   runs/fmprobe/feats/ (on E:):
            cxrfc_<name>.npy   ELIXR-C feature map mean-pooled over 8x8 -> 1,376-d float32
            cxrfb_<name>.npy   ELIXR-B contrastive image embedding 32x128, float16 (for zero-shot)
            cxrfbe_<name>.npy  ELIXR-B img_emb mean over 32 tokens -> 768-d float32 (only if the output exists)
            cxrf_text_prompts.npy / .json  contrastive text embeddings of the fixed D-094 prompts (same 6 prompts
                                           as EmbeddingGemma), 6 x 128 float32
          Work is written in shards of 2,048 images (runs/fmprobe/feats/cxrf_parts/) so an interrupted run resumes.
Zero-shot (scored on Windows later, rule fixed here): Google's rule. For each prompt, cosine similarity of the text
          embedding with each of the 32 image vectors, max over the 32; image score = mean over the 3 pneumonia prompts
          minus mean over the 3 normal prompts.

    source ~/wavescreen-tf/bin/activate
    cd /path/to/this/repository
    python scripts/fm_cxrf_feats.py inspect
    python scripts/fm_cxrf_feats.py text
    python scripts/fm_cxrf_feats.py images --limit 200      # timing trial on Kermany only
    python scripts/fm_cxrf_feats.py images                  # all sets
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from pathlib import Path

E_PROJ = Path(__import__("os").environ.get("WAVESCREEN_DATA", "/path/to/wavescreen-data"))
RUNS = E_PROJ / "runs"
MODELS = E_PROJ / "models"
SNAP = MODELS / "hf" / "hub" / "models--google--cxr-foundation" / "snapshots" / "e5af8ea44a17bad5504f7e485388d6b05786860f"
FE = RUNS / "fmprobe" / "feats"
PARTS = FE / "cxrf_parts"
INPUTS = {  # same files as scripts/fm_probe.py, scripts/cxr_threesite.py (paths under runs/ on E:)
    "kermany": RUNS / "pcxr" / "cache_squash448.npy",
    "vindr_train": RUNS / "pcxr" / "vindr_probe" / "cache_train_stretch448.npy",
    "vindr_test": RUNS / "fmprobe" / "in_vindr_test448.npy",
    "nih_test": RUNS / "fmprobe" / "in_nih_test224.npy",
    "nih_train": RUNS / "fmprobe" / "in_nih_train224.npy",
}
EXPECT = {"kermany": 5371, "vindr_train": 6058, "vindr_test": 1077, "nih_test": 10416, "nih_train": 51376}
POS = ["pneumonia", "chest X-ray showing pneumonia", "airspace consolidation consistent with pneumonia"]
NEG = ["no acute cardiopulmonary abnormality", "normal chest X-ray", "clear lungs without consolidation"]
BERT_PRE = "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3"
SHARD = 2048
BATCH = 16

os.environ.setdefault("TFHUB_CACHE_DIR", str(MODELS / "tfhub"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import png  # noqa: E402
import tensorflow as tf  # noqa: E402
import tensorflow_text  # noqa: E402,F401  (registers SentencepieceOp etc., needed to load the SavedModels; 2026-12-27)


def gpu_memory_growth():
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    return tf.config.list_physical_devices("GPU")


def to_example(a: np.ndarray) -> bytes:
    """Google's png_to_tfexample for uint8 input: subtract the minimum, 8-bit greyscale PNG."""
    assert a.dtype == np.uint8 and a.ndim == 2
    p = (a.astype(np.int16) - int(a.min())).astype(np.uint8)
    # tf.io.encode_png (C++) instead of pure-Python pypng (2026-12-27, speed): same lossless 8-bit greyscale PNG
    enc = tf.io.encode_png(p[:, :, None]).numpy()
    ex = tf.train.Example()
    ex.features.feature["image/encoded"].bytes_list.value.append(enc)
    ex.features.feature["image/format"].bytes_list.value.append(b"png")
    return ex.SerializeToString()


def load_models():
    c = tf.saved_model.load(str(SNAP / "elixr-c-v2-pooled")).signatures["serving_default"]
    b = tf.saved_model.load(str(SNAP / "pax-elixr-b-text")).signatures["serving_default"]
    return c, b


def need(d, k):
    if k not in d:
        raise KeyError(f"output '{k}' not in {sorted(d)}; run `inspect` and update the script")
    return d[k].numpy()


TIMES: list = []  # per image: (PNG encode, ELIXR-C, ELIXR-B) seconds


def elixr(c, b, X):
    # Both SavedModels have a fixed batch size of 1 (`inspect`, 2026-12-27), so images go one at a time.
    F, CON, EMB = [], [], []
    for x in X:
        t = time.time()
        ex = to_example(np.asarray(x))
        t1 = time.time()
        out_c = c(input_example=tf.constant([ex]))
        fmap = need(out_c, "feature_maps_0").astype(np.float32)      # (1, 8, 8, 1376)
        t2 = time.time()
        out_b = b(image_feature=tf.constant(fmap), ids=tf.zeros((1, 1, 128), tf.int32),
                  paddings=tf.zeros((1, 1, 128), tf.float32))
        CON.append(need(out_b, "all_contrastive_img_emb").reshape(32, 128))
        if "img_emb" in out_b:
            EMB.append(out_b["img_emb"].numpy().reshape(32, -1).mean(0))
        F.append(fmap.reshape(-1, fmap.shape[-1]).mean(0))
        TIMES.append((t1 - t, t2 - t1, time.time() - t2))
    return np.stack(F), np.stack(CON), (np.stack(EMB) if EMB else None)


def cmd_inspect(a):
    print("TF", tf.__version__, "| GPUs", gpu_memory_growth())
    print("snapshot", SNAP, SNAP.exists())
    print("snapshot contents:", sorted(p.name for p in SNAP.iterdir()))
    for name in ("elixr-c-v2-pooled", "pax-elixr-b-text"):
        print(f"\n#### {name}: files", sorted(p.name for p in (SNAP / name).iterdir()))
        try:
            m = tf.saved_model.load(str(SNAP / name))
        except Exception as e:  # keep going so both models are reported
            print(f"LOAD FAILED for {name}: {type(e).__name__}: {str(e)[:400]}")
            continue
        for k, s in m.signatures.items():
            print(f"\n== {name} :: {k}\n inputs : {s.structured_input_signature}\n outputs: {s.structured_outputs}")
    for k, p in INPUTS.items():
        x = np.load(p, mmap_mode="r")
        print(k, x.shape, x.dtype, "(expected", EXPECT[k], ")")


def cmd_text(a):
    import tensorflow_hub as hub
    import tensorflow_text  # noqa: F401  (registers the ops the BERT preprocessor needs)
    gpu_memory_growth()
    pre = hub.load(BERT_PRE)
    _, b = load_models()
    T = []
    for t in POS + NEG:
        o = pre(tf.constant([t.lower()]))
        ids = o["input_word_ids"].numpy().astype(np.int32)
        pad = 1.0 - o["input_mask"].numpy().astype(np.float32)
        end = ids == 102                      # Google's helper: drop the [SEP] token and mark it as padding
        ids[end], pad[end] = 0, 1.0
        out = b(image_feature=tf.zeros((1, 8, 8, 1376), tf.float32), ids=tf.constant(ids[:, None, :]),
                paddings=tf.constant(pad[:, None, :]))
        T.append(need(out, "contrastive_txt_emb").reshape(-1))
    T = np.stack(T).astype(np.float32)
    assert T.shape == (6, 128) and np.isfinite(T).all(), T.shape
    FE.mkdir(parents=True, exist_ok=True)
    np.save(FE / "cxrf_text_prompts.npy", T)
    (FE / "cxrf_text_prompts.json").write_text(json.dumps({"pos": POS, "neg": NEG, "tokenizer": BERT_PRE}, indent=1))
    print("saved", T.shape)


def cmd_images(a):
    gpus = gpu_memory_growth()
    print("TF", tf.__version__, "| GPUs", gpus, flush=True)
    if not gpus and not a.allow_cpu:
        raise SystemExit("no GPU visible to TensorFlow; fix the CUDA setup or pass --allow-cpu")
    c, b = load_models()
    PARTS.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(INPUTS)
    if a.limit:
        names = names[:1]
    for name in names:
        dst_c = FE / f"cxrfc_{name}.npy"
        if dst_c.exists() and not a.limit:
            print("exists", dst_c, flush=True)
            continue
        X = np.load(INPUTS[name], mmap_mode="r")
        assert len(X) == EXPECT[name], (name, len(X))
        n = a.limit or len(X)
        t0 = time.time()
        for s0 in range(0, n, SHARD):
            s1 = min(n, s0 + SHARD)
            trial = f"_trial{time.strftime('%H%M%S')}" if a.limit else ""   # trial files never reused or overwritten
            part = PARTS / f"{name}_{s0:06d}_{s1:06d}{trial}.npz"
            if part.exists():
                continue
            C, B, M = [], [], []
            for i in range(s0, s1, BATCH):
                fc, fb, fm = elixr(c, b, X[i:min(s1, i + BATCH)])
                C.append(fc), B.append(fb.astype(np.float16))
                if fm is not None:
                    M.append(fm)
            np.savez(part, c=np.concatenate(C), b=np.concatenate(B), m=np.concatenate(M) if M else np.zeros(0))
            print(f"{name} {s1}/{n} ({time.time() - t0:.0f} s, {(time.time() - t0) / (s1):.3f} s/img)", flush=True)
        if a.limit:
            print(f"TRIAL {name}: {n} images in {time.time() - t0:.0f} s -> {(time.time() - t0) / n:.3f} s/img; "
                  f"estimated full run {sum(EXPECT.values()) * (time.time() - t0) / n / 3600:.1f} h", flush=True)
            tm = np.array(TIMES[5:] or TIMES)  # skip the first few calls (graph warm-up)
            print("per image (median s): PNG encode %.3f | ELIXR-C %.3f | ELIXR-B %.3f" % tuple(np.median(tm, 0)), flush=True)
            continue
        ps = sorted(q for q in PARTS.glob(f"{name}_*[0-9].npz") if "trial" not in q.name)
        Z = [np.load(p) for p in ps]
        Cc = np.concatenate([z["c"] for z in Z])
        Bb = np.concatenate([z["b"] for z in Z])
        assert len(Cc) == len(X) == len(Bb) and np.isfinite(Cc).all(), (name, len(Cc))
        np.save(FE / f"cxrfb_{name}.npy", Bb)
        if Z[0]["m"].size:
            np.save(FE / f"cxrfbe_{name}.npy", np.concatenate([z["m"] for z in Z]))
        np.save(dst_c, Cc)
        print(f"saved {name}: c {Cc.shape}, b {Bb.shape} in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "text", "images"])
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0, help="timing trial: first N images of the first set only")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "text": cmd_text, "images": cmd_images}[a.cmd](a)


if __name__ == "__main__":
    main()
