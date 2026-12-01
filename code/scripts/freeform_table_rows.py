#!/usr/bin/env python3
"""LaTeX rows of tab:freeform (and the gold-list numbers of the text) from a results root.

--root experiments/paper_results/revision reproduces the submitted-revision rows (original
references); --root experiments/paper_results/adjudicated/revision gives the rows against the
adjudicated references. Gold numbers use *_gold_* dirs (original) or the same dirs under the
adjudicated root (re-inferred *_goldadj_* outputs).

Usage: python code/scripts/freeform_table_rows.py --root <root> [--check main.tex]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = {"pku": [1, 2, 3], "cgl": [1, 3, 4]}
MET = (("n_pred", 2), ("pla_count", 3), ("exact_count_match", 3), ("spla", 3), ("occ", 3))


def f(v, dg=3):
    s = f"{v:.{dg}f}"
    return s[1:] if s.startswith("0.") else s


def per_seed(d, ds, m):
    out = []
    for s in SEEDS[ds]:
        x = pd.read_csv(d / f"manual_freeform_{ds}_intentdit_seed{s}_all_per_image.csv")
        out.append(x.spla_matched.sum() / x.spla_requested.sum() if m == "spla" else x[m].mean())
    return np.array(out)


def base(d, ds, m):
    x = pd.read_csv(d / f"manual_freeform_{ds}_external_text_baseline_all_per_image.csv")
    return x.spla_matched.sum() / x.spla_requested.sum() if m == "spla" else x[m].mean()


def num(v):
    return f"$-${-v:.3f}" if v < 0 else f"{v:.3f}"


def delta(js, m):
    d = js["metrics"][m]
    v, (lo, hi) = d["oriented_delta_a_b"], d["ci95"]
    sign = "$+$" if v >= 0 else "$-$"
    return f"{sign}{abs(v):.3f} [{num(lo)}, {num(hi)}]"


def rows(R, ds):
    D = ds.upper()
    fr = R / f"manual_both_text_gated_scaled_freeform_vs_postero_{ds}"
    st = R / f"manual_both_text_gated_scaled_structured_vs_postero_prompted_{ds}"
    jf = json.loads((R / f"paired_manual_both_text_gated_scaled_freeform_vs_postero_{ds}.json").read_text())
    jst = json.loads((R / f"paired_manual_both_text_gated_scaled_structured_vs_postero_prompted_{ds}.json").read_text())
    out = []
    b = [base(fr, ds, m) for m, _ in MET]
    out.append(f"{D} & no prompt & PosterO & " + " & ".join(f"{v:.{dg}f}" for v, (_, dg) in zip(b, MET)) + r" \\")
    a = [per_seed(fr, ds, m) for m, _ in MET]
    out.append(f"{D} & instruction & IntentDiT & " + " & ".join(
        rf"\ms{{{v.mean():.{dg}f}}}{{{f(v.std(ddof=1), dg)}}}" for v, (_, dg) in zip(a, MET)) + r" \\")
    out.append(r" & & $\Delta$ [95\% CI] & & " + " & ".join(delta(jf, m) for m in ("pla_count", "exact_count_match", "spla")) + r" & \\")
    b = [base(st, ds, m) for m, _ in MET]
    a = [per_seed(st, ds, m) for m, _ in MET]
    bc, ac = [], []
    for k, ((m, dg), bv, av) in enumerate(zip(MET, b, a)):
        bs, as_ = f"{bv:.{dg}f}", rf"\ms{{{av.mean():.{dg}f}}}{{{f(av.std(ddof=1), dg)}}}"
        if k:
            better_b = bv < av.mean() if m == "occ" else bv > av.mean()
            bs, as_ = (rf"\textbf{{{bs}}}", as_) if better_b else (bs, rf"\textbf{{{as_}}}")
        bc.append(bs); ac.append(as_)
    out.append(f"{D} & instruction + list & PosterO & " + " & ".join(bc) + r" \\")
    out.append(f"{D} & instruction + list & IntentDiT & " + " & ".join(ac) + r" \\")
    out.append(r" & & $\Delta$ [95\% CI] & & " + " & ".join(delta(jst, m) for m in ("pla_count", "exact_count_match", "spla")) + r" & \\")
    return out


def gold(R, ds):
    g = R / f"manual_both_text_gated_scaled_gold_vs_postero_prompted_gold_{ds}"
    j = json.loads((R / f"paired_manual_both_text_gated_scaled_gold_vs_postero_prompted_gold_{ds}.json").read_text())
    ec = per_seed(g, ds, "exact_count_match").mean()
    return (f"{ds}: gold ExactCount IntentDiT {100*ec:.1f}% PosterO {100*base(g, ds, 'exact_count_match'):.1f}% "
            f"Delta {delta(j, 'exact_count_match')}; SPLA {per_seed(g, ds, 'spla').mean():.3f} vs "
            f"{base(g, ds, 'spla'):.3f} Delta {delta(j, 'spla')}; occ {per_seed(g, ds, 'occ').mean():.3f} vs {base(g, ds, 'occ'):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--check")
    ap.add_argument("--gold", action="store_true")
    a = ap.parse_args()
    R = Path(a.root)
    allrows = rows(R, "pku") + rows(R, "cgl")
    if a.check:
        tex = [l.strip() for l in Path(a.check).read_text().split(r"\label{tab:freeform}")[1].splitlines()]
        tex = [l for l in tex if " & " in l][1:13]
        bad = [(x, y) for x, y in zip(allrows, tex) if x.strip() != y.strip()]
        print(f"tab:freeform rows: {len(allrows)}; differing from tex: {len(bad)}")
        for x, y in bad:
            print("  NEW", x, "\n  TEX", y)
    else:
        print("\n".join(allrows))
    if a.gold:
        for ds in ("pku", "cgl"):
            print(gold(R, ds))


if __name__ == "__main__":
    main()
