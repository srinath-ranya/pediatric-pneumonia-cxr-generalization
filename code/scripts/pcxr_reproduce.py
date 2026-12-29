"""Reproduce the pediatric chest X-ray result of Kermany et al. (Cell 2018) (D-038).

Paper method (STAR Methods, "Transfer Learning Methods"): Inception-v3 pretrained on ImageNet, convolutional layers
frozen and used as a fixed feature extractor ("bottlenecks", the 2048-d pooled features); a new softmax layer trained
from scratch with Adam, learning rate 0.001, batches of 1,000 images, 10,000 steps; the test partition is evaluated after
every step and "the best performing model was kept". Fine-tuning was reported to overfit and is not used.

Here: torchvision Inception-v3 IMAGENET1K_V1 (ported from the TensorFlow release; `transform_input` maps the ImageNet
normalisation to TensorFlow's [-1, 1] scaling), each image read as greyscale, replicated to 3 channels and resized to
299 x 299 without keeping the aspect ratio (as TensorFlow's retrain script did). Features are extracted once for every
source image. Head: one linear layer + softmax, Adam 1e-3, 1,000 images sampled with replacement per step (as the
retrain script samples random cached bottlenecks), 10,000 steps, seeds 0/100/200.

Tasks: A pneumonia vs normal; B bacterial vs viral (pneumonia images only); C three classes (not in the paper).
Protocols:
  paper  original split (train + val = 5,232 images, test = 624), all files as distributed. Reported three ways:
         `test-selected` (best test accuracy over the 10,000 steps: the paper's rule, optimistic), `final` (step
         10,000), and nothing else (no validation set exists in the paper's protocol).
  clean  clean split v2 from scripts/build_pediatric_cxr.py (splits/pcxr_manifest_v2.csv: duplicates and patient
         leakage removed, patient-grouped validation). Step chosen by validation accuracy (`val-selected`), plus
         `final`; test scored once.
  clean-letterbox  as `clean`, but each image is resized with its aspect ratio kept (longer side 299) and padded with
         black to 299 x 299, so the class-dependent image shapes (cleaning step 8) no longer show up as different
         stretching of the anatomy. Mitigation of the acquisition shortcut; not in the paper.
Features are computed from the source files (the cleaned copies are byte-identical, checked by MD5 in the cleaning).
Metrics on the test set, positive class = pneumonia (A) and bacterial (B, the "urgent referral" class): accuracy,
sensitivity, specificity, ROC AUC; C: accuracy, balanced accuracy, macro one-vs-rest AUC, per-class recall. Headline =
ensemble of the 3 seeds (mean softmax, each seed at its own selected step); 95% CI by bootstrapping patient groups
(2,000 resamples). Seed mean +/- SD also reported.

    python scripts/pcxr_reproduce.py            # writes reports/pcxr_reproduction_<stamp>.md (+ .json)
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
OUT = ROOT / "runs" / "pcxr"
FEAT = {"squash": OUT / "features_inceptionv3_imagenet_squash.npy",
        "letterbox": OUT / "features_inceptionv3_imagenet_letterbox.npy"}
SEEDS, STEPS, BATCH, LR = (0, 100, 200), 10_000, 1000, 1e-3
PAPER = {"A": {"accuracy": 0.928, "sensitivity": 0.932, "specificity": 0.901, "auc": 0.968},
         "B": {"accuracy": 0.907, "sensitivity": 0.886, "specificity": 0.909, "auc": 0.940}}


def load_manifest():
    with open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline="") as f:
        return list(csv.DictReader(f))


class DS(torch.utils.data.Dataset):
    def __init__(s, paths, mode):
        import torchvision.transforms as T
        s.paths, s.mode = paths, mode
        s.tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(s):
        return len(s.paths)

    def __getitem__(s, i):
        im = Image.open(ROOT / s.paths[i]).convert("L")
        if s.mode == "squash":  # TF retrain script: bilinear resize to 299 x 299, aspect ratio not kept
            im = im.resize((299, 299), Image.BILINEAR)
        else:  # letterbox: longer side 299, aspect kept, black padding, centred
            k = 299 / max(im.size)
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
            canvas = Image.new("L", (299, 299), 0)
            canvas.paste(im, ((299 - im.width) // 2, (299 - im.height) // 2))
            im = canvas
        return s.tf(im.convert("RGB"))


@torch.no_grad()
def extract(man, mode):
    if FEAT[mode].exists():
        return np.load(FEAT[mode])
    import torchvision
    m = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    m.eval().cuda()
    dl = torch.utils.data.DataLoader(DS([r["path"] for r in man], mode), batch_size=64, num_workers=4)
    F = np.concatenate([m(x.cuda()).float().cpu().numpy() for x in dl])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(FEAT[mode], F)
    return F


def train_head(Xtr, ytr, Xev: dict, k, seed):
    """Returns softmax probabilities on each eval set at every step (as float16), shape (STEPS, n, k)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    torch.manual_seed(seed)
    head = nn.Linear(Xtr.shape[1], k).cuda()
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    Xt, yt = torch.tensor(Xtr, device="cuda"), torch.tensor(ytr, device="cuda")
    ev = {n: torch.tensor(x, device="cuda") for n, x in Xev.items()}
    hist = {n: torch.empty((STEPS, len(x), k), dtype=torch.float16, device="cuda") for n, x in ev.items()}
    for s in range(STEPS):
        idx = torch.randint(0, len(yt), (BATCH,), device="cuda", generator=g)
        loss = nn.functional.cross_entropy(head(Xt[idx]), yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for n, x in ev.items():
                hist[n][s] = head(x).softmax(1).half()
    return {n: h.float().cpu().numpy() for n, h in hist.items()}


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def metrics(P, y, task):
    pred = P.argmax(1)
    if task in ("A", "B"):
        pos = y == 1
        return {"accuracy": float((pred == y).mean()), "sensitivity": float((pred[pos] == 1).mean()),
                "specificity": float((pred[~pos] == 0).mean()), "auc": auc(y, P[:, 1])}
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    aucs = [auc(y == c, P[:, c]) for c in range(3)]
    return {"accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_auc": float(np.nanmean(aucs)), "auc_per_class": aucs,
            "recall_per_class": [float((pred[y == c] == c).mean()) for c in range(3)],
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def group_ci(P, y, groups, task, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    keys = ("accuracy", "sensitivity", "specificity", "auc") if task != "C" else ("accuracy", "balanced_accuracy", "macro_auc")
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        m = metrics(P[idx], y[idx], task)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def task_data(man, F, task, protocol):
    lab = {"A": {"normal": 0, "bacterial": 1, "viral": 1}, "B": {"bacterial": 1, "viral": 0},
           "C": {"normal": 0, "bacterial": 1, "viral": 2}}[task]
    sets = {}
    for i, r in enumerate(man):
        if r["label"] not in lab:
            continue
        if protocol == "paper":
            s = "test" if r["split"] == "test" else "train"  # every distributed file, val folded into train
        else:
            if r["status"] != "keep":
                continue
            s = r["clean_split"]
        sets.setdefault(s, []).append(i)
    return {s: (F[ix], np.array([lab[man[i]["label"]] for i in ix]), np.array([man[i]["group"] for i in ix]))
            for s, ix in sets.items()}


def run(man, F, task, protocol):
    d = task_data(man, F, task, protocol)
    k = 3 if task == "C" else 2
    Z = {s: x.astype(np.float32) for s, (x, _, _) in d.items()}  # raw bottlenecks, as fed by the TF retrain script
    ytr = d["train"][1]
    ev = {s: Z[s] for s in d if s != "train"}
    rules = ["test-selected", "final"] if protocol == "paper" else ["val-selected", "final"]
    per_seed = {r: [] for r in rules}
    ens = {r: [] for r in rules}
    sel_steps = {r: [] for r in rules}
    for seed in SEEDS:
        H = train_head(Z["train"], ytr, ev, k, seed)
        acc_curve = {s: (H[s].argmax(2) == d[s][1][None]).mean(1) for s in H}
        for r in rules:
            if r == "final":
                st = STEPS - 1
            elif r == "test-selected":
                st = int(np.argmax(acc_curve["test"]))
            else:
                st = int(np.argmax(acc_curve["val"]))
            sel_steps[r].append(st + 1)
            P = H["test"][st]
            per_seed[r].append(metrics(P, d["test"][1], task))
            ens[r].append(P)
        if seed == SEEDS[0]:
            curves = {s: acc_curve[s][::50].tolist() for s in acc_curve}
    res = {"n": {s: int(len(v[1])) for s, v in d.items()}, "curves_seed0_every50": curves, "rules": {}}
    for r in rules:
        P = np.mean(ens[r], 0)
        y, g = d["test"][1], d["test"][2]
        res["rules"][r] = {"selected_steps": sel_steps[r], "ensemble": metrics(P, y, task),
                           "ensemble_ci": group_ci(P, y, g, task),
                           "seed_mean": {kk: float(np.mean([m[kk] for m in per_seed[r]])) for kk in per_seed[r][0]
                                         if not isinstance(per_seed[r][0][kk], list)},
                           "seed_sd": {kk: float(np.std([m[kk] for m in per_seed[r]])) for kk in per_seed[r][0]
                                       if not isinstance(per_seed[r][0][kk], list)}}
    return res


def fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def main():
    t0 = time.time()
    man = load_manifest()
    Fs = {m: extract(man, m) for m in ("squash", "letterbox")}
    print(f"features {Fs['squash'].shape} in {time.time() - t0:.0f} s", flush=True)
    R = {}
    for protocol in ("paper", "clean", "clean-letterbox"):
        F = Fs["letterbox" if protocol == "clean-letterbox" else "squash"]
        for task in ("A", "B", "C"):
            R[f"{protocol}:{task}"] = run(man, F, task, protocol)
            print(protocol, task, json.dumps(R[f"{protocol}:{task}"]["rules"], default=float)[:300], flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"pcxr_reproduction_{stamp}.json").write_text(json.dumps(R, indent=1, default=float))

    names = {"A": "Pneumonia vs normal", "B": "Bacterial vs viral", "C": "Three classes"}
    L = ["# Reproduction of Kermany et al. (Cell 2018), pediatric chest X-ray (D-038)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_reproduce.py` ({time.time() - t0:.0f} s). "
         "Method and protocols: the script's docstring. Inception-v3 (ImageNet), frozen; linear softmax head, Adam 1e-3, "
         "batch 1,000, 10,000 steps, 3 seeds. Values in %; headline = 3-seed ensemble with 95% patient-group bootstrap "
         "CI; seed mean +/- SD in the last column.", ""]
    for task in ("A", "B"):
        L += [f"## {names[task]}" + (" (positive class: pneumonia)" if task == "A" else " (positive class: bacterial)"), "",
              "| Protocol | Selection | Test n | Accuracy | Sensitivity | Specificity | AUC | Seed mean accuracy |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |",
              f"| Paper (reported) | best on test | 624 / 390 | {fmt(PAPER[task]['accuracy'])} | {fmt(PAPER[task]['sensitivity'])} | "
              f"{fmt(PAPER[task]['specificity'])} | {fmt(PAPER[task]['auc'])} | |"]
        for protocol in ("paper", "clean", "clean-letterbox"):
            res = R[f"{protocol}:{task}"]
            for rule, v in res["rules"].items():
                e, ci = v["ensemble"], v["ensemble_ci"]
                cell = lambda kk: f"{fmt(e[kk])} ({fmt(ci[kk][0])}-{fmt(ci[kk][1])})"
                L.append(f"| {protocol} | {rule} (steps {', '.join(map(str, v['selected_steps']))}) | {res['n']['test']} | "
                         f"{cell('accuracy')} | {cell('sensitivity')} | {cell('specificity')} | {cell('auc')} | "
                         f"{fmt(v['seed_mean']['accuracy'])} +/- {fmt(v['seed_sd']['accuracy'])} |")
        L.append("")
    L += ["## Three classes (normal / bacterial / viral; not reported in the paper)", "",
          "| Protocol | Selection | Accuracy | Balanced accuracy | Macro AUC | Recall normal / bacterial / viral | Confusion (rows true N/B/V) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for protocol in ("paper", "clean", "clean-letterbox"):
        for rule, v in R[f"{protocol}:C"]["rules"].items():
            e, ci = v["ensemble"], v["ensemble_ci"]
            L.append(f"| {protocol} | {rule} | {fmt(e['accuracy'])} ({fmt(ci['accuracy'][0])}-{fmt(ci['accuracy'][1])}) | "
                     f"{fmt(e['balanced_accuracy'])} ({fmt(ci['balanced_accuracy'][0])}-{fmt(ci['balanced_accuracy'][1])}) | "
                     f"{fmt(e['macro_auc'])} ({fmt(ci['macro_auc'][0])}-{fmt(ci['macro_auc'][1])}) | "
                     f"{' / '.join(fmt(x) for x in e['recall_per_class'])} | {e['confusion']} |")
    L.append("")
    (ROOT / "reports" / f"pcxr_reproduction_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(ROOT / "reports" / f"pcxr_reproduction_{stamp}.md")


if __name__ == "__main__":
    main()
