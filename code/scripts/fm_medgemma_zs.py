"""MedGemma 1.5 4B and MedGemma 2 4B (Google HAI-DEF) zero-shot pneumonia scores for the D-129 test. Runs in AI-ML-gemma.

Models    google/medgemma-1.5-4b-it @ 91850547 and google/medgemma-2-E4B-it @ 394ee9f0 (models/hf, offline), loaded with
          AutoModelForImageTextToText in 4-bit NF4 (bitsandbytes 0.51.0, bfloat16 compute, double quantisation) because
          the bfloat16 weights do not fit the 8 GB GPU. Quantisation is a stated deviation from the model cards.
Prompt    Fixed here before any image was scored (no tuning on any test set):
            system: "You are an expert radiologist."
            user:   <image> "Does this chest X-ray show pneumonia? Answer with one word: yes or no."
          Chat template with add_generation_prompt; MedGemma 2 thinking mode off (enable_thinking=False).
Score     One forward pass, no sampling: logsumexp of the next-token logits over the single-token spellings of
          {yes, Yes} minus logsumexp over {no, No}. Higher = more pneumonia. AUC needs only the ranking.
Images    The uint8 grey caches (PIL RGB, the model's own processor): Kermany test 618 (clean split v2 test rows of
          the 448 px cache), VinDr-PCXR test 1,077 (448 px), NIH test 10,416 (224 px). MedGemma 1.5: its fixed 896 px /
          256 image tokens. MedGemma 2: image token budget 280 (default) and 1,120 (used for Google's 2D results), set
          with --tokens; the setting applied is printed and saved.
Outputs   runs/fmprobe/medgemma/<model>_<tokens>_<set>.npy (float32 scores in set order); shards of 500 in
          runs/fmprobe/medgemma/parts/ so an interrupted run resumes; <model>_<tokens>_meta.json.
Caveat    MedGemma's training included NIH ChestX-ray14 (model cards): its NIH scores are not independent (D-083).

    conda activate AI-ML-gemma   (PYTHONNOUSERSITE=1)
    python scripts/fm_medgemma_zs.py --model mg15 --limit 50              # timing trial, nothing saved
    python scripts/fm_medgemma_zs.py --model mg2 --tokens 280 --limit 50
    python scripts/fm_medgemma_zs.py --model mg15                         # all three test sets
    python scripts/fm_medgemma_zs.py --model mg2 --tokens 280
    python scripts/fm_medgemma_zs.py --model mg2 --tokens 1120
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"  # no downloaded kernel code; standard PyTorch layers

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig  # noqa: E402

MODELS = {"mg15": ("google/medgemma-1.5-4b-it", "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"),
          "mg2": ("google/medgemma-2-E4B-it", "394ee9f08c07a240872abc64a7b63e0bb8cbc13b")}
RUNS = ROOT / "runs"
OUT = RUNS / "fmprobe" / "medgemma"
SYSTEM = "You are an expert radiologist."
QUESTION = "Does this chest X-ray show pneumonia? Answer with one word: yes or no."
YES, NO = ("yes", "Yes"), ("no", "No")
SHARD = 500


def test_sets():
    rows = list(csv.DictReader(open(ROOT / "splits" / "pcxr_clean_split_v2.csv", newline="")))
    kt = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    assert len(kt) == 618, len(kt)
    K = np.load(RUNS / "pcxr" / "cache_squash448.npy", mmap_mode="r")
    assert len(K) == len(rows) == 5371
    return {"kermany_test": (K, kt),
            "vindr_test": (np.load(RUNS / "fmprobe" / "in_vindr_test448.npy", mmap_mode="r"), np.arange(1077)),
            "nih_test": (np.load(RUNS / "fmprobe" / "in_nih_test224.npy", mmap_mode="r"), np.arange(10416))}


def token_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if len(t) == 1:
            ids.add(t[0])
    assert ids, words
    return sorted(ids)


def set_tokens(proc, n):
    """Set MedGemma 2's image token budget; returns what was set (None if the processor has no such setting)."""
    done = {}
    for obj in (proc, getattr(proc, "image_processor", None)):
        if obj is None:
            continue
        for k in ("max_soft_tokens", "image_seq_length", "num_soft_tokens"):
            if hasattr(obj, k):
                setattr(obj, k, n)
                done[f"{type(obj).__name__}.{k}"] = n
    return done or None


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--tokens", type=int, default=0, help="MedGemma 2 image token budget (280 or 1120)")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    repo, rev = MODELS[a.model]
    tag = f"{a.model}_{a.tokens or 'default'}"
    assert torch.cuda.is_available()
    # MedGemma 2: its per-layer embedding tables (2.8 B parameters, not quantised by bitsandbytes) and the unused audio
    # tower push the 4-bit model to 9.3 GB, past the 8 GB GPU (Windows then spills to shared memory: 50 s per image).
    # They are kept in CPU RAM (table lookups only); everything else stays on the GPU. Same weights, same arithmetic.
    cpu = ["model.language_model.embed_tokens_per_layer", "model.audio_tower", "model.embed_audio"] if a.model == "mg2" else []
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=bool(cpu),
                           llm_int8_skip_modules=(cpu + ["lm_head"]) if cpu else None)
    dmap = {"": 0} if not cpu else {**{m: "cpu" for m in cpu}, "model.language_model.embed_tokens": 0,
                                    "model.language_model.layers": 0, "model.language_model.norm": 0, "model.language_model.rotary_emb": 0,
                                    "model.language_model.per_layer_model_projection": 0,
                                    "model.language_model.per_layer_projection_norm": 0,
                                    "model.vision_tower": 0, "model.embed_vision": 0, "lm_head": 0}
    model = AutoModelForImageTextToText.from_pretrained(repo, revision=rev, quantization_config=q,
                                                        dtype=torch.bfloat16, device_map=dmap).eval()
    if cpu:  # accelerate "offload" would copy the 5.6 GB table to the GPU on every call; look it up in CPU RAM instead
        from accelerate.hooks import remove_hook_from_module
        emb = model.model.language_model.embed_tokens_per_layer
        W = torch.as_tensor(emb._hf_hook.weights_map["weight"]).to("cpu", torch.bfloat16)
        assert W.shape == emb.weight.shape and not W.is_meta
        remove_hook_from_module(emb)
        emb.weight = torch.nn.Parameter(W, requires_grad=False)
        emb.embed_scale = torch.tensor(emb.scalar_embed_scale)
        f0 = emb.forward
        emb.forward = lambda ids: f0(ids.to("cpu")).to("cuda:0")
    proc = AutoProcessor.from_pretrained(repo, revision=rev)
    applied = set_tokens(proc, a.tokens) if a.tokens else None
    if a.tokens and not applied:
        raise SystemExit(f"could not find an image token setting on {type(proc).__name__}; check the processor")
    yi, ni = token_ids(proc.tokenizer, YES), token_ids(proc.tokenizer, NO)
    print(f"{repo} 4-bit | GPU mem {torch.cuda.memory_allocated() / 1e9:.2f} GB | tokens {applied} | yes {yi} no {ni}",
          flush=True)

    def score(x):
        im = Image.fromarray(np.asarray(x)).convert("RGB")
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": QUESTION}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt", enable_thinking=False).to(model.device)
        for k, v in inp.items():
            if torch.is_floating_point(v):
                inp[k] = v.to(torch.bfloat16)
        lg = model(**inp).logits[0, -1].float()
        return float(torch.logsumexp(lg[yi], 0) - torch.logsumexp(lg[ni], 0)), int(inp["input_ids"].shape[1])

    S = test_sets()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    if a.limit:
        X, ix = S["kermany_test"]
        score(X[ix[0]])  # warm-up
        t0 = time.time()
        r = [score(X[i]) for i in ix[:a.limit]]
        dt = (time.time() - t0) / a.limit
        n = sum(len(v[1]) for v in S.values())
        print(f"TRIAL {tag}: {a.limit} images, {dt:.3f} s/img, prompt length {r[0][1]} tokens, "
              f"scores {np.round([s for s, _ in r[:8]], 2)}; full run {n * dt / 3600:.2f} h", flush=True)
        return
    meta = {"repo": repo, "revision": rev, "quant": "bnb nf4 4-bit, bf16 compute, double quant", "tokens": applied,
            "system": SYSTEM, "question": QUESTION, "yes_ids": yi, "no_ids": ni, "sets": {}}
    for name in (a.only.split(",") if a.only else S):
        dst = OUT / f"{tag}_{name}.npy"
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        X, ix = S[name]
        t0, plen = time.time(), None
        for s0 in range(0, len(ix), SHARD):
            s1 = min(len(ix), s0 + SHARD)
            part = OUT / "parts" / f"{tag}_{name}_{s0:06d}_{s1:06d}.npy"
            if part.exists():
                continue
            r = [score(X[i]) for i in ix[s0:s1]]
            plen = r[0][1]
            np.save(part, np.array([s for s, _ in r], np.float32))
            print(f"{tag} {name} {s1}/{len(ix)} ({time.time() - t0:.0f} s)", flush=True)
        z = np.concatenate([np.load(p) for p in sorted((OUT / "parts").glob(f"{tag}_{name}_*.npy"))])
        assert len(z) == len(ix) and np.isfinite(z).all(), (name, len(z))
        np.save(dst, z)
        meta["sets"][name] = {"n": int(len(z)), "seconds": round(time.time() - t0), "prompt_tokens": plen}
        print(f"saved {dst} {z.shape}", flush=True)
    mp = OUT / f"{tag}_meta.json"
    old = json.loads(mp.read_text()) if mp.exists() else {}
    old.update({k: v for k, v in meta.items() if k != "sets"})
    old.setdefault("sets", {}).update(meta["sets"])
    mp.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
