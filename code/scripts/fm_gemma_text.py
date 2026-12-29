"""EmbeddingGemma for Biomedicine text embeddings of the zero-shot prompts (D-094). Runs in AI-ML-gemma.

Prompts fixed before any zero-shot score was computed. Encoded with prompt_name="SearchQuery" (the model card's
text-to-image setting); images were encoded without a prefix (scripts/fm_gemma_feats.py). Zero-shot score of an image =
mean cosine similarity to the pneumonia prompts minus mean cosine similarity to the normal prompts.

    conda activate AI-ML-gemma
    python scripts/fm_gemma_text.py      # runs/fmprobe/feats/gemma_text_prompts.npy (+ .json)
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

POS = ["pneumonia", "chest X-ray showing pneumonia", "airspace consolidation consistent with pneumonia"]
NEG = ["no acute cardiopulmonary abnormality", "normal chest X-ray", "clear lungs without consolidation"]
OUT = ROOT / "runs" / "fmprobe" / "feats"


def main():
    model = SentenceTransformer("google/embeddinggemma-biomed", device="cuda",
                                model_kwargs={"dtype": torch.bfloat16}, config_kwargs={"audio_config": None})
    model.eval()
    T = np.asarray(model.encode(POS + NEG, prompt_name="SearchQuery", convert_to_numpy=True), dtype=np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    assert T.shape == (len(POS) + len(NEG), 768) and np.isfinite(T).all()
    np.save(OUT / "gemma_text_prompts.npy", T)
    (OUT / "gemma_text_prompts.json").write_text(json.dumps({"pos": POS, "neg": NEG, "prompt_name": "SearchQuery"}, indent=1))
    print("saved", T.shape)


if __name__ == "__main__":
    main()
