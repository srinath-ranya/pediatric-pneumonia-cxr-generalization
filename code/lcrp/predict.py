"""Class probabilities from one or more frozen models (lcrp.final runs) for a list of images (D-028).

    python -m lcrp.predict --runs runs/final/<run1> runs/final/<run2> runs/final/<run3> \
        --manifest <csv with column path (and optionally label, group, any others)> --out <dir>

Images are preprocessed exactly as the models' held-out folds were in cross-validation: grayscale replicated to RGB,
the run's mean filter, resize 256 x 256, centre crop to the model's input size, ImageNet normalisation. Writes
<out>/pred_<run>.csv for every run and <out>/pred_ensemble.csv (mean of the runs' softmax probabilities), each with the
manifest columns plus p_<class>. Refuses to write into an existing output folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from lcrp.data import split_transforms
from lcrp.models import build_model


class Images(Dataset):
    def __init__(self, paths, pre, tf):
        self.paths, self.pre, self.tf = paths, pre, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(self.pre(im.convert("RGB")))


@torch.no_grad()
def run_probs(run: Path, paths, device) -> tuple[list[str], torch.Tensor]:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    model = build_model(cfg["model"], len(classes), pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(run / "last.pt", map_location=device, weights_only=True))
    pre, tf = split_transforms(cfg["input_size"], False, cfg["mean_filter"])
    out = []
    for x in DataLoader(Images(paths, pre, tf), batch_size=64, shuffle=False):
        out.append(model(x.to(device)).float().softmax(1).cpu())
    return classes, torch.cat(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."), help="prefix for relative paths in the manifest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    man = pd.read_csv(args.manifest)
    paths = [str(args.root / p) for p in man["path"]]
    device = torch.device(args.device)
    probs, classes0 = [], None
    for run in args.runs:
        classes, P = run_probs(run, paths, device)
        assert classes0 is None or classes == classes0, "runs disagree on class order"
        classes0 = classes
        probs.append(P)
        df = man.copy()
        for k, c in enumerate(classes):
            df[f"p_{c}"] = P[:, k].numpy().round(6)
        df.to_csv(args.out / f"pred_{run.name}.csv", index=False)
        print(f"{run.name}: {len(df)} images")
    M = torch.stack(probs).mean(0)
    df = man.copy()
    for k, c in enumerate(classes0):
        df[f"p_{c}"] = M[:, k].numpy().round(6)
    df.to_csv(args.out / "pred_ensemble.csv", index=False)
    (args.out / "runs.json").write_text(json.dumps([str(r) for r in args.runs], indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
