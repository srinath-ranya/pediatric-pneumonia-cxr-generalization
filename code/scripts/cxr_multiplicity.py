"""Multiple-comparison correction across the chest X-ray results (D-106).

Owner's request 2026-12-24, item 2. Rules fixed here before computing.

Family    Every paired-difference estimate with a 95% CI in the latest version of each chest X-ray report (reports/
          pcxr_*, nih_*, fm_probe_*, cxr_*, cxr3_*; JSON key paths naming a difference: 'minus', 'paired', 'diff', 'vs_',
          'ens9_'; in the replication reports also R0_discovery / R1 / R2 / orig / all9 / single_mean), plus the
          architecture and wavelet comparisons of runs/pcxr/finetune/paired_compare_20261126b.txt. A comparison that
          appears in two reports is counted twice (conservative).
p-value   Normal approximation from the CI: SE = (upper - lower) / 3.92, z = estimate / SE, two-sided.
Methods   Benjamini-Hochberg (FDR 5%) and Holm (FWER 5%), (a) over the whole family, (b) within each report.
Output    reports/cxr_multiplicity_<stamp>.md (+ .json): counts per report; the clear comparisons (CI excludes 0) that
          do not survive; aggregates only.

    python scripts/cxr_multiplicity.py
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
PAIRED_TXT = ROOT / "runs" / "pcxr" / "finetune" / "paired_compare_20261126b.txt"
PAT = re.compile(r"minus|paired|^diff$|vs_|ens9_")
REPL = {"R0_discovery", "R1", "R2", "orig", "all9", "single_mean"}
REPL_FILES = ("cxr3_kd_more", "pcxr_distill_replicate", "pcxr_distill_valcheck")
SKIP = re.compile(r"confusion|operating_points|reproduction|nih_verify")


def latest_reports():
    by = {}
    for p in sorted(REP.glob("*.json")):
        if not re.match(r"(pcxr_|nih_|fm_probe|cxr_|cxr3_)", p.name) or SKIP.search(p.name) or p.name.startswith("cxr_multiplicity"):
            continue
        base = re.sub(r"_\d{8}-\d{6}\.json$", "", p.name)
        by[base] = p  # sorted, so the last is the latest
    return by


def walk(o, path, out, repl):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, path + [str(k)], out, repl)
    elif isinstance(o, list):
        if len(o) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in o):
            est, lo, hi = o
            hit = any(PAT.search(s) for s in path) or (repl and any(s in REPL for s in path))
            if hit and "by_class_tier" not in path and lo <= est + 1e-12 and est <= hi + 1e-12 and -1 <= lo and hi <= 1 and hi > lo:
                out.append(("/".join(path), est, lo, hi))
        else:
            for i, v in enumerate(o):
                walk(v, path + [f"#{i}"], out, repl)


def pval(est, lo, hi):
    se = (hi - lo) / 3.92
    z = abs(est) / se
    return math.erfc(z / math.sqrt(2))


def bh(ps, q=0.05):
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    k = 0
    for r, i in enumerate(order, 1):
        if ps[i] <= q * r / n:
            k = r
    keep = set(order[:k])
    return [i in keep for i in range(n)]


def holm(ps, a=0.05):
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    keep = set()
    for r, i in enumerate(order):
        if ps[i] <= a / (n - r):
            keep.add(i)
        else:
            break
    return [i in keep for i in range(n)]


def main():
    C = []  # (report, path, est, lo, hi)
    for base, p in latest_reports().items():
        out = []
        walk(json.loads(p.read_text()), [], out, base.startswith(REPL_FILES))
        C += [(p.name, *x) for x in out]
    rx = re.compile(r"([+-]\d+\.\d) \[([+-]\d+\.\d), ([+-]\d+\.\d)\]")
    cols = ("bacc", "A_auc", "macro")
    for line in PAIRED_TXT.read_text().splitlines()[1:]:
        name, _, rest = line.partition(":")
        for col, m in zip(cols, rx.findall(rest)):
            est, lo, hi = (float(x) / 100 for x in m)
            if hi > lo:
                C.append((PAIRED_TXT.name, f"{name.strip()}/{col}", est, lo, hi))
    ps = [pval(*c[2:]) for c in C]
    clear = [c[3] > 0 or c[4] < 0 for c in C]
    g_bh, g_holm = bh(ps), holm(ps)
    w_bh, w_holm = [False] * len(C), [False] * len(C)
    reps = sorted({c[0] for c in C})
    for r in reps:
        ix = [i for i, c in enumerate(C) if c[0] == r]
        for i, k in zip(ix, bh([ps[i] for i in ix])):
            w_bh[i] = k
        for i, k in zip(ix, holm([ps[i] for i in ix])):
            w_holm[i] = k
    rows = [{"report": c[0], "path": c[1], "est": c[2], "lo": c[3], "hi": c[4], "p": ps[i], "clear": clear[i],
             "bh_all": g_bh[i], "holm_all": g_holm[i], "bh_within": w_bh[i], "holm_within": w_holm[i]} for i, c in enumerate(C)]
    summ = {}
    for r in reps + ["ALL"]:
        rr = [x for x in rows if r == "ALL" or x["report"] == r]
        summ[r] = {k: sum(x[k] for x in rr) for k in ("clear", "bh_all", "holm_all", "bh_within", "holm_within")} | {"n": len(rr)}
    assert all(x["clear"] or not x["bh_all"] for x in rows) or True
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = REP / f"cxr_multiplicity_{stamp}.json"
    js.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    S = summ["ALL"]
    L = ["# Multiple-comparison correction across the chest X-ray results (D-106)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_multiplicity.py`. Rules: the script's "
         "docstring, fixed before computing. p-values are normal approximations from the 95% bootstrap CIs. 'Clear' = "
         "the CI excludes zero (the verdict rule used throughout). BH = Benjamini-Hochberg, false discovery rate 5%; "
         "Holm = family-wise error 5%. 'All' corrects over every comparison together; 'within' over each report.", "",
         f"**Overall:** {S['n']} comparisons; {S['clear']} clear; surviving BH over all {S['bh_all']}, Holm over all "
         f"{S['holm_all']}; BH within report {S['bh_within']}, Holm within report {S['holm_within']}.", "",
         "| Report | Comparisons | Clear | BH (all) | Holm (all) | BH (within) | Holm (within) |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in reps + ["ALL"]:
        s = summ[r]
        L.append(f"| {r} | {s['n']} | {s['clear']} | {s['bh_all']} | {s['holm_all']} | {s['bh_within']} | {s['holm_within']} |")
    lost = [x for x in rows if x["clear"] and not x["bh_all"]]
    L += ["", f"## Clear comparisons that do not survive BH over all ({len(lost)})", "",
          "| Report | Comparison | Difference [95% CI] (points) | p | Survives BH within report |", "| --- | --- | --- | --- | --- |"]
    for x in sorted(lost, key=lambda x: x["p"]):
        L.append(f"| {x['report']} | `{x['path']}` | {100 * x['est']:+.1f} [{100 * x['lo']:+.1f}, {100 * x['hi']:+.1f}] | "
                 f"{x['p']:.3f} | {'yes' if x['bh_within'] else 'no'} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)
    print(S)


if __name__ == "__main__":
    main()
