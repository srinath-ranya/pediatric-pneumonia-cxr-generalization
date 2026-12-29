"""MedSigLIP-448 (Google HAI-DEF) image and text embeddings for the D-129 foundation-model test. Runs in AI-ML-gemma.

Model     google/medsiglip-448 @ 9cea28a1 (models/hf, downloaded by scripts/fm_google_download.py; offline here).
          transformers AutoModel / AutoProcessor; get_image_features / get_text_features, L2-normalised; float16 on
          the GPU. Text padded to 64 tokens ("max_length"), as the model card.
Inputs    The same uint8 grey caches as every other probe (D-084, D-085), as PIL RGB through the model's own processor
          (resize to 448): Kermany 5,371 (448 px), VinDr-PCXR train 6,058 and test 1,077 (448 px), NIH train 51,376 and
          test 10,416 (224 px).
Outputs   runs/fmprobe/feats/medsiglip_<name>.npy (1,152-d float32), medsiglip_text_prompts.npy / .json (the six fixed
          D-094 prompts used for EmbeddingGemma).
Zero-shot (scored by scripts/fm_google_report.py, rule fixed here as D-094): image score = mean cosine similarity to
          the three pneumonia prompts minus mean cosine similarity to the three normal prompts.

    conda activate AI-ML-gemma   (PYTHONNOUSERSITE=1)
    python scripts/fm_medsiglip_feats.py --limit 200      # timing trial (Kermany only, nothing saved)
    python scripts/fm_medsiglip_feats.py                  # text prompts (needs sentencepiece) + all five sets
"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer  # noqa: E402

REPO, REV = "google/medsiglip-448", "9cea28a1a1195f665105faa6e8544c112fd960a4"
RUNS = ROOT / "runs"
FE = RUNS / "fmprobe" / "feats"
INPUTS = {
    "kermany": RUNS / "pcxr" / "cache_squash448.npy",
    "vindr_train": RUNS / "pcxr" / "vindr_probe" / "cache_train_stretch448.npy",
    "vindr_test": RUNS / "fmprobe" / "in_vindr_test448.npy",
    "nih_test": RUNS / "fmprobe" / "in_nih_test224.npy",
    "nih_train": RUNS / "fmprobe" / "in_nih_train224.npy",
}
EXPECT = {"kermany": 5371, "vindr_train": 6058, "vindr_test": 1077, "nih_test": 10416, "nih_train": 51376}
POS = ["pneumonia", "chest X-ray showing pneumonia", "airspace consolidation consistent with pneumonia"]
NEG = ["no acute cardiopulmonary abnormality", "normal chest X-ray", "clear lungs without consolidation"]
BATCH = 32


def norm(t):
    t = t.float()
    return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--text-only", action="store_true")
    a = ap.parse_args()
    assert torch.cuda.is_available()
    print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(), flush=True)
    model = AutoModel.from_pretrained(REPO, revision=REV, dtype=torch.float16).cuda().eval()
    proc = AutoImageProcessor.from_pretrained(REPO, revision=REV)  # the text tokenizer needs sentencepiece
    FE.mkdir(parents=True, exist_ok=True)

    def img_feats(xs):
        ims = [Image.fromarray(np.asarray(x)).convert("RGB") for x in xs]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
        out = model.get_image_features(pixel_values=px)
        return norm(out if torch.is_tensor(out) else out.pooler_output)

    if a.limit:
        X = np.load(INPUTS["kermany"], mmap_mode="r")[:a.limit]
        img_feats(X[:BATCH])  # warm-up
        torch.cuda.synchronize()
        t0 = time.time()
        Z = np.concatenate([img_feats(X[i:i + BATCH]) for i in range(0, len(X), BATCH)])
        dt = (time.time() - t0) / len(X)
        print(f"TRIAL {len(X)} images {Z.shape}: {dt:.4f} s/img; full run {sum(EXPECT.values()) * dt / 60:.0f} min",
              flush=True)
        return

    tp = FE / "medsiglip_text_prompts.npy"
    try:
        tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REV)
    except ImportError as e:
        tokenizer = None
        print("text prompts skipped (tokenizer unavailable: sentencepiece not installed)", flush=True)
    if tokenizer is not None and not tp.exists():
        tok = tokenizer(POS + NEG, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        out = model.get_text_features(input_ids=tok["input_ids"].cuda())
        T = norm(out if torch.is_tensor(out) else out.pooler_output)
        assert T.shape[0] == 6 and np.isfinite(T).all()
        np.save(tp, T)
        (FE / "medsiglip_text_prompts.json").write_text(json.dumps({"pos": POS, "neg": NEG, "max_length": 64}, indent=1))
        print("saved", tp, T.shape, flush=True)
    if a.text_only:
        return

    for name in (a.only.split(",") if a.only else INPUTS):
        dst = FE / f"medsiglip_{name}.npy"
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        X = np.load(INPUTS[name], mmap_mode="r")
        assert len(X) == EXPECT[name], (name, len(X))
        out, t0 = [], time.time()
        for i in range(0, len(X), BATCH):
            out.append(img_feats(X[i:i + BATCH]))
            if (i // BATCH) % 100 == 0:
                print(f"{name} {i + BATCH} / {len(X)} ({time.time() - t0:.0f} s)", flush=True)
        Z = np.concatenate(out).astype(np.float32)
        assert len(Z) == len(X) and np.isfinite(Z).all(), Z.shape
        np.save(dst, Z)
        print(f"saved {dst} {Z.shape} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
