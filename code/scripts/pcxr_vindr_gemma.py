"""EmbeddingGemma for Biomedicine image embeddings of the VinDr-PCXR training primary set (D-065, D-068).

Runs in the separate `AI-ML-gemma` environment (PyTorch >= 2.6, transformers 5, sentence-transformers >= 6.1), because
the model cannot load in AI-ML (PyTorch 2.5.1). Needs only numpy, torch, Pillow and sentence-transformers; it does not
import the project's other scripts.

Input   the D-062 decoded cache runs/pcxr/vindr_probe/cache_train_stretch448.npy (448 x 448 grey, polarity fixed), in
        meta.json order; each image goes in as a PIL image and the model's own processor resizes it (default 280 image
        tokens). bfloat16 on the GPU (the model card warns float16 gives NaNs). No task prefix (images take none).
Output  runs/pcxr/vindr_probe/feats/embeddinggemma-biomed.npy, 768-d L2-normalised embeddings, one row per image.
        The linear probe and report then run in AI-ML with scripts/pcxr_vindr_probe.py report (same folds and rules as
        D-062/D-063). Offline: the weights are read from models/hf (HF_HUB_OFFLINE=1); no data leaves the machine.

    conda activate AI-ML-gemma
    python scripts/pcxr_vindr_gemma.py
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

OUT = ROOT / "runs" / "pcxr" / "vindr_probe"
DST = OUT / "feats" / "embeddinggemma-biomed.npy"
BATCH = 16


def main():
    if DST.exists():
        sys.exit(f"{DST} exists")
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "needs a CUDA GPU with bfloat16"
    print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name())
    X = np.load(OUT / "cache_train_stretch448.npy", mmap_mode="r")
    n = len(json.loads((OUT / "meta.json").read_text()))
    assert len(X) == n == 6058, (len(X), n)
    model = SentenceTransformer("google/embeddinggemma-biomed", device="cuda",
                                model_kwargs={"dtype": torch.bfloat16}, config_kwargs={"audio_config": None})
    model.eval()
    out, t0 = [], time.time()
    for i in range(0, n, BATCH):
        ims = [{"image": Image.fromarray(np.asarray(x)).convert("RGB")} for x in X[i:i + BATCH]]
        out.append(np.asarray(model.encode(ims, batch_size=BATCH, convert_to_numpy=True), dtype=np.float32))
        if i == 0:
            print("first batch:", out[0].shape, "finite:", bool(np.isfinite(out[0]).all()), flush=True)
        if (i // BATCH) % 50 == 0:
            print(f"{i + len(ims)} / {n} ({time.time() - t0:.0f} s)", flush=True)
    Z = np.concatenate(out)
    assert Z.shape == (n, 768) and np.isfinite(Z).all(), Z.shape
    DST.parent.mkdir(parents=True, exist_ok=True)
    np.save(DST, Z)
    print(f"saved {DST} {Z.shape} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
