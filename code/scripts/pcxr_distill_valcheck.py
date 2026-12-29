"""Validation-split check of the distillation replication (D-050). Rules fixed before this script was run:

  Why       D-048 replicated the transformer-teacher gain on new seeds, but on the same 618 test images whose D-046
            results chose the students to follow up. The validation split (n = 572, separate patients) was not used to
            choose the students, teachers or loss, so it gives a second look that the test set cannot.
  Caveat    Validation macro AUC picked each model's epoch (every arm, same rule) and the teachers. Validation numbers
            are therefore optimistic for every arm; the arm differences are less affected but not bias-free. This is a
            supporting check, not a substitute for an independent test set.
  Data      the saved val_probs of the D-048 runs (no retraining, no new predictions).
  Primary   as D-048 but on validation: R1 = seeds 3-5 and R2 = seeds 6-8, 3-seed ensembles, paired patient-group
            bootstrap (2,000 resamples) of balanced accuracy, vit minus plain. Same verdict rule ("replicated" if the
            95% CI lower bound > 0 in both; "partly" if both point estimates > 0; "not replicated" otherwise).
  Secondary (descriptive) cnn minus plain and vit minus cnn for R1/R2 on validation; the discovery seeds 0-2 on
            validation; single-model validation balanced accuracy over seeds 0-8 per arm.

    python scripts/pcxr_distill_valcheck.py     # reports/pcxr_distill_valcheck_<stamp>.md (+ .json)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_distill_replicate as r  # noqa: E402
import pcxr_finetune as f  # noqa: E402

ARMS = ("plain", "vit", "cnn")


def main():
    _, y, split, g = f.load_split()
    va = np.nonzero(split == "val")[0]
    P = {(a, e, s): np.array(json.loads(r.path(a, e, s).read_text())["val_probs"])
         for a in ARMS for e in r.STUD for s in r.ALL}
    ens = lambda a, e, seeds: np.mean([P[(a, e, s)] for s in seeds], 0)
    R = {"n_val": int(len(va)), "students": {}}
    for e in r.STUD:
        out = {}
        for name, seeds in (("R0_discovery", r.OLD), ("R1", r.R1), ("R2", r.R2)):
            out[name] = {f"{a}_minus_{b}": d.paired(ens(a, e, seeds), ens(b, e, seeds), y[va], g[va])["bacc"]
                         for a, b in (("vit", "plain"), ("cnn", "plain"), ("vit", "cnn"))}
        p = [out[k]["vit_minus_plain"] for k in ("R1", "R2")]
        out["verdict"] = ("replicated" if all(v[1] > 0 for v in p) else
                          "partly" if all(v[0] > 0 for v in p) else "not replicated")
        out["single"] = {}
        for a in ARMS:
            v = [f.metrics3(P[(a, e, s)], y[va])["balanced_accuracy"] for s in r.ALL]
            out["single"][a] = {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
        R["students"][e] = out
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (f.ROOT / "reports" / f"pcxr_distill_valcheck_{stamp}.json").write_text(json.dumps(R, indent=1))
    pc = lambda x: f"{100 * x:.1f}"
    ci = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    L = ["# Pediatric CXR: validation-split check of the distillation replication (D-050)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_distill_valcheck.py`. Rules and caveat: the "
         f"script's docstring. Validation n = {R['n_val']}; values in %. Validation also picked each model's epoch, so "
         "absolute numbers are optimistic for every arm.", "",
         "## Primary: transformer-distilled minus plain, balanced accuracy on validation", "",
         "| Student | R1 (seeds 3-5) | R2 (seeds 6-8) | Verdict |", "| --- | --- | --- | --- |"]
    for e in r.STUD:
        o = R["students"][e]
        L.append(f"| {e} | {ci(o['R1']['vit_minus_plain'])} | {ci(o['R2']['vit_minus_plain'])} | **{o['verdict']}** |")
    L += ["", "## Secondary (descriptive)", "", "3-seed ensembles on validation, paired bootstrap.", "",
          "| Student | Seeds | vit - plain | cnn - plain | vit - cnn |", "| --- | --- | --- | --- | --- |"]
    for e in r.STUD:
        for k, lab in (("R0_discovery", "0-2 (discovery)"), ("R1", "3-5"), ("R2", "6-8")):
            o = R["students"][e][k]
            L.append(f"| {e} | {lab} | {ci(o['vit_minus_plain'])} | {ci(o['cnn_minus_plain'])} | {ci(o['vit_minus_cnn'])} |")
    L += ["", "Single models, seeds 0-8: validation balanced accuracy mean +/- SD.", "",
          "| Student | Plain | Transformer teacher | CNN teacher |", "| --- | --- | --- | --- |"]
    for e in r.STUD:
        s = R["students"][e]["single"]
        L.append(f"| {e} | " + " | ".join(f"{pc(s[a]['mean'])} +/- {pc(s[a]['sd'])}" for a in ARMS) + " |")
    out = f.ROOT / "reports" / f"pcxr_distill_valcheck_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
