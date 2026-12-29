"""EmbeddingGemma for Biomedicine image embeddings for the D-084 probes: Kermany, VinDr-PCXR test, Lung-PET-CT-Dx, Kaggle.

Runs in the AI-ML-gemma environment (as scripts/pcxr_vindr_gemma.py, D-068): same model, settings and input handling
(cached uint8 grey image -> PIL RGB, the model's own processor, bfloat16, default 280 image tokens, no prefix). Reads the
input list written by `python scripts/fm_probe.py prep` (runs/fmprobe/inputs.json); writes
runs/fmprobe/feats/gemma_<name>.npy (768-d, L2-normalised), skipping any that exist. Offline (HF_HUB_OFFLINE=1).

    conda activate AI-ML-gemma
    python scripts/fm_gemma_feats.py [--only kermany,vindr_test,lpcd,kaggle]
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
from sentence_transformers import SentenceTransformer  # noqa: E402

OUT = ROOT / "runs" / "fmprobe"
BATCH = 16
ORDER = ("kaggle", "vindr_test", "kermany", "lpcd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    inputs = json.loads((OUT / "inputs.json").read_text())
    names = a.only.split(",") if a.only else ORDER
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(), flush=True)
    model = SentenceTransformer("google/embeddinggemma-biomed", device="cuda",
                                model_kwargs={"dtype": torch.bfloat16}, config_kwargs={"audio_config": None})
    model.eval()
    (OUT / "feats").mkdir(parents=True, exist_ok=True)
    for name in names:
        dst = OUT / "feats" / f"gemma_{name}.npy"
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        X = np.load(inputs[name], mmap_mode="r")
        n, out, t0 = len(X), [], time.time()
        for i in range(0, n, BATCH):
            ims = [{"image": Image.fromarray(np.asarray(x)).convert("RGB")} for x in X[i:i + BATCH]]
            out.append(np.asarray(model.encode(ims, batch_size=BATCH, convert_to_numpy=True), dtype=np.float32))
            if (i // BATCH) % 100 == 0:
                print(f"{name} {i + len(ims)} / {n} ({time.time() - t0:.0f} s)", flush=True)
        Z = np.concatenate(out)
        assert Z.shape == (n, 768) and np.isfinite(Z).all(), Z.shape
        np.save(dst, Z)
        print(f"saved {dst} {Z.shape} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
