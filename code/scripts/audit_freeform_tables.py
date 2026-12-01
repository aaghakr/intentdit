"""Audit the free-form columns of the manuscript tables against the per-prompt files (MDPI review).

Recomputes, from the per-prompt CSVs written by evaluate_manual_freeform_reference.py (manual
references, all 120 prompts), the mean and sample standard deviation (ddof=1) over training seeds of
ExactCount, SPLA (request-weighted) and Occ (and the number of elements for Table tab:freeform), and
compares them with tab:freeform, tab:text_backbone, tab:projection and tab:elementwise.

Usage: python code/scripts/audit_freeform_tables.py --tex main.tex [--root <results root>]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "experiments/paper_results/revision"
MF = R / "mdpi_review/manual_freeform"


def f(v, dg=3):
    s = f"{v:.{dg}f}"
    return s[1:] if s.startswith("0.") else s


def vals(dirn, ds, seeds, metrics, digits=None):
    D = [pd.read_csv(dirn / f"manual_freeform_{ds}_intentdit_seed{s}_all_per_image.csv") for s in seeds]
    out = []
    for m in metrics:
        v = np.array([(d.spla_matched.sum() / d.spla_requested.sum()) if m == "spla" else d[m].mean() for d in D])
        dg = (digits or {}).get(m, 3)
        out += [f"{v.mean():.{dg}f}", f(v.std(ddof=1), dg)]
    return out


def main():
    global R, MF
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--apply", action="store_true",
                    help="write the recomputed values into the mismatching cells of --tex")
    ap.add_argument("--root", default=str(R),
                    help="results root (default: original references; adjudicated: "
                         "experiments/paper_results/adjudicated/revision)")
    args = ap.parse_args()
    R = Path(args.root)
    MF = R / "mdpi_review/manual_freeform"
    tex = Path(args.tex).read_text().splitlines()
    problems = n = 0
    edits = []
    NUM = r"\d*\.\d+"

    def pick(pred, skip_amp=0, sl=slice(None)):
        idx = [i for i, l in enumerate(tex) if pred(l)]
        if not idx:
            return None, []
        i = idx[0]
        start = 0
        for _ in range(skip_amp):
            start = tex[i].index("&", start) + 1
        ms = list(re.finditer(NUM, tex[i][start:]))
        ms = [(m.start() + start, m.end() + start, m.group()) for m in ms]
        if isinstance(sl, list):
            ms = [ms[k] for k in sl]
        else:
            ms = ms[sl]
        return i, ms

    def check(name, sel, exp):
        nonlocal problems, n
        i, ms = sel
        got = [m[2] for m in ms] if i is not None else None
        n += 1
        if got != exp:
            problems += 1
            print("MISMATCH", name, got, exp)
            if i is not None and len(ms) == len(exp):
                edits.append((i, ms, exp))

    for ds, S in (("pku", [1, 2, 3]), ("cgl", [1, 3, 4])):
        # tab:freeform (IntentDiT rows): n, PLA, ExactCount, SPLA, Occ
        for d0, inp in (("manual_both_text_gated_scaled_freeform_vs_postero", "instruction"),
                        ("manual_both_text_gated_scaled_structured_vs_postero_prompted", "instruction + list")):
            d = R / f"{d0}_{ds}"
            D = [pd.read_csv(d / f"manual_freeform_{ds}_intentdit_seed{s}_all_per_image.csv") for s in S]
            exp = []
            for m, dg in (("n_pred", 2), ("pla_count", 3), ("exact_count_match", 3), ("spla", 3), ("occ", 3)):
                v = np.array([(x.spla_matched.sum() / x.spla_requested.sum()) if m == "spla" else x[m].mean() for x in D])
                exp += [f"{v.mean():.{dg}f}", f(v.std(ddof=1), dg)]
            check(f"freeform/{ds}/{inp}", pick(lambda l: l.startswith(f"{ds.upper()} & {inp} & IntentDiT"), 3), exp)
        # tab:text_backbone free-form columns
        tb = {"pku": {r"LayoutDiT config.\ + text interface": ("manual_saliency_text_vs_postero_prompted_pku", [1, 2, 3]),
                      "IntentDiT, ungated": ("manual_both_text_vs_postero_prompted_pku", [1, 2, 3]),
                      r"IntentDiT, $\lambda_2=0$": ("manual_both_text_noaux_vs_postero_prompted_pku", [1, 2, 3]),
                      r"\textbf{IntentDiT}": ("manual_both_text_gated_scaled_freeform_vs_postero_pku", [1, 2, 3])},
              "cgl": {r"LayoutDiT config.\ + text interface": ("manual_saliency_text_vs_postero_prompted_cgl", [1, 2, 3]),
                      "IntentDiT, ungated": ("manual_both_text_freeform_vs_postero_prompted_cgl_s134", [1, 3, 4]),
                      r"IntentDiT, $\lambda_2=0$": ("mdpi_review/manual_freeform/cgl_noaux", [1, 3, 4]),
                      r"\textbf{IntentDiT}": ("manual_both_text_gated_scaled_freeform_vs_postero_cgl", [1, 3, 4])}}
        for lab, (d, ss) in tb[ds].items():
            exp = vals(R / d, ds, ss, ["exact_count_match", "spla", "occ"])
            check(f"text_backbone/{ds}/{lab}", pick(lambda l: l.startswith(f"{ds.upper()} & {lab}") and l.count(r"\ms{") == 7,
                                                     2, slice(-6, None)), exp)
        # tab:projection free-form columns
        for lab, d, ss in (("IntentDiT (substitution)", "global", S), ("IntentDiT, parser off &", "global_noparser", S),
                           ("IntentDiT, parser off + projection", "global_noparser_proj", S),
                           ("IntentDiT, substitution + projection", "global_proj", S),
                           (r"LayoutDiT config.\ + text interface", "text_baseline", [1, 2, 3]),
                           (r"LayoutDiT config.\ + text, parser off + proj.", "text_baseline_noparser_proj", [1, 2, 3])):
            exp = vals(MF / f"{ds}_{d}", ds, ss, ["spla", "exact_count_match", "occ"])
            check(f"projection/{ds}/{lab}", pick(lambda l: l.startswith(f"{ds.upper()} & {lab}") and l.count(r"\ms{") == 8,
                                                  0, slice(-6, None)), exp)
        # tab:elementwise free-form SPLA and Occ
        for lab, d in (("Global (per sample)", "global"), ("Element-wise", "elementwise")):
            exp = vals(MF / f"{ds}_{d}", ds, S, ["spla", "occ"])
            check(f"elementwise/{ds}/{lab}", pick(lambda l: l.startswith(f"{ds.upper()} & {lab} &"), 0, [10, 11, 14, 15]), exp)
    print(f"audited rows: {n}; problems: {problems}")
    if args.apply and edits:
        for i, ms, exp in edits:
            line = tex[i]
            for (a, b, _), new in sorted(zip(ms, exp), reverse=True):
                line = line[:a] + new + line[b:]
            tex[i] = line
        Path(args.tex).write_text("\n".join(tex) + "\n")
        print(f"applied {len(edits)} row edits to {args.tex}")


if __name__ == "__main__":
    main()
