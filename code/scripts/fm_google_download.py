"""Download Google HAI-DEF models for the D-129 foundation-model test (owner 2026-12-27).

Weights go to models/hf (a junction to <data>/models),
pinned to the commit hashes recorded in decisions.md D-129. The cached Hugging Face login is used through
HF_TOKEN_PATH; the token is never read or printed by this script.

Licence: Health AI Developer Foundations terms of use (not Apache 2.0). Any model distilled from these
models is a "Model Derivative" under those terms and must not be mixed into the freely releasable models.

Run with the AI-ML-gemma env:  python scripts/fm_google_download.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import snapshot_download  # noqa: E402

MODELS = [  # (repo, pinned commit), smallest first
    ("google/cxr-foundation", "e5af8ea44a17bad5504f7e485388d6b05786860f"),
    ("google/medsiglip-448", "9cea28a1a1195f665105faa6e8544c112fd960a4"),
    ("google/medgemma-1.5-4b-it", "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"),
    ("google/medgemma-2-E4B-it", "394ee9f08c07a240872abc64a7b63e0bb8cbc13b"),
]

only = set(sys.argv[1:])
for repo, rev in MODELS:
    if only and repo not in only:
        continue
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] downloading {repo} @ {rev[:8]}", flush=True)
    path = snapshot_download(repo_id=repo, revision=rev, max_workers=1)
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"[{time.strftime('%H:%M:%S')}] done {repo}: {size/1e9:.2f} GB in {(time.time()-t)/60:.1f} min -> {path}",
          flush=True)
print("ALL DONE", flush=True)
