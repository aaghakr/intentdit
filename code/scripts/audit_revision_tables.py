"""Audit the tables added in the MDPI revision against the saved per-seed files.

Recomputes mean and sample standard deviation (ddof=1) over training seeds from the unrounded
``*_metrics.json`` files (and LayoutFID JSONs), rounds them as printed, and compares with the
numbers in main.tex. Covered: Table tab:sweep (all columns), tab:placement (metric and FID
columns; the region-sharing columns come from analyze_region_collapse.py), tab:projection
(Spatial SPLA/Occ/Ove/UndS), tab:elementwise (Spatial SPLA, Enhanced SPLA, Rich SPLA/Ove) and
tab:partial (all cells, from partial_subset.json). Not covered: conflict columns (conflict/*.json)
and free-form columns (manual_freeform/*), which come from separate analysis files.

Usage: python code/scripts/audit_revision_tables.py --tex main.tex --out audit.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "experiments/paper_figures"
LFID = ROOT / "experiments/paper_results/revision/layoutfid"
NUM = re.compile(r"(?<![\w.])-?\d*\.\d+|(?<![\w.])\d+(?![\w.])")


def per_seed(prefix, seeds, metric):
    out = []
    for s in seeds:
        d = json.loads((FIG / f"{prefix}_trainseed{s}_inferseed1_metrics.json").read_text())
        out.append(float(d[metric]))
    return out


def fid(files_keys):
    vals = []
    for fname, key in files_keys:
        vals.append(float(json.loads((LFID / fname).read_text())["fid"][key]))
    return vals


def fmt_mean(v, d):
    return f"{v:.{d}f}"


def fmt_sd(v, d):
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("0.") else s


def expected_cell(vals, d_mean, d_sd=None):
    v = np.array(vals, dtype=float)
    out = [fmt_mean(v.mean(), d_mean)]
    if len(v) > 1:
        out.append(fmt_sd(v.std(ddof=1), d_mean if d_sd is None else d_sd))
    return out


def image_prefix(ds, sch, model):
    if model == "config":
        return f"rev_{ds}_vit_saliency_linear" if sch == "linear" else f"ivc_{ds}_vit_saliency"
    if model == "0.05":
        if sch == "cosine" and ds == "cgl":
            return "ivc_cgl_vit_both"
        return f"rev_{ds}_vit_both_{sch}"
    if model == "0":
        return f"rev_{ds}_vit_both_noaux_{sch}"
    if model == "hung":
        return f"rev_{ds}_vit_both_hung_{sch}"
    return f"rev_{ds}_vit_both_l2_{model.replace('0.', '0p')}_{sch}"


def fid_keys(ds, sch, model):
    S = "SL" if sch == "linear" else "SC"
    if model == "config":
        return [(f"layoutfid_{ds}.json", f"config_{S}_s{s}") for s in (1, 2, 3)]
    if model == "0.05":
        return [(f"layoutfid_{ds}.json", f"intentdit_{S}_s{s}") for s in (1, 2, 3)]
    if model == "0":
        k = "both_noaux" if ds == "pku" else "noaux"
        return [(f"{ds}_image_only_noaux.json", f"{k}_{sch}_s{s}") for s in (1, 2, 3)]
    if model == "hung":
        return [(f"{ds}_image_only_hung.json", f"hung_{sch}_s{s}") for s in (1, 2, 3)]
    return [(f"{ds}_image_only_l2sweep.json", f"l2_{model.replace('0.', '0p')}_{sch}_s{s}") for s in (1, 2, 3)]


def build_rows():
    rows = []
    S3 = (1, 2, 3)
    lab = {"config": "LayoutDiT config.", "0": "IntentDiT & 0", "0.005": "IntentDiT & 0.005", "0.01": "IntentDiT & 0.01",
           "0.02": "IntentDiT & 0.02", "0.05": "IntentDiT & 0.05"}
    for ds in ("pku", "cgl"):
        for sch, sym in (("linear", "SL"), ("cosine", "SC")):
            for model in ("config", "0", "0.005", "0.01", "0.02", "0.05"):
                pre = image_prefix(ds, sch, model)
                regex = rf"^{ds.upper()} & \$\{{\\{sym}\}}\$ & {re.escape(lab[model])} &"
                cells = []
                for m in ("occ", "ove", "unds", "uti"):
                    cells += expected_cell(per_seed(pre, S3, m), 3)
                cells += expected_cell(per_seed(pre, S3, "n_pred"), 2)
                cells += expected_cell(fid(fid_keys(ds, sch, model)), 1)
                rows.append(("tab:sweep", regex, cells, [] if model != "config" else []))
            # placement table rows
            names = {"config": "LayoutDiT config.", "0": r"IntentDiT, $\lambda_2=0$", "0.05": "IntentDiT, best region", "hung": "IntentDiT, one-to-one"}
            for model, name in names.items():
                pre = image_prefix(ds, sch, model)
                regex = rf"^{ds.upper()} & \$\{{\\{sym}\}}\$ {re.escape(name)} &"
                cells = []
                for m in ("occ", "ove", "unds", "uti"):
                    cells += expected_cell(per_seed(pre, S3, m), 3)
                cells += expected_cell(per_seed(pre, S3, "n_pred"), 2)
                cells += expected_cell(fid(fid_keys(ds, sch, model)), 1)
                rows.append(("tab:placement", regex, cells, "prefix"))
    # projection (Spatial columns only)
    for ds in ("pku", "cgl"):
        st = (1, 2, 3) if ds == "pku" else (1, 3, 4)
        G = f"rev_prompt_{ds}_vit_both_text_gated_scaled_spatial"
        T = f"rev_prompt_{ds}_vit_saliency_text_spatial"
        for name, pre, seeds in (("IntentDiT (substitution)", G, st), ("IntentDiT, parser off &", G + "_noparser", st),
                                 ("IntentDiT, parser off + projection", G + "_noparser_proj", st),
                                 ("IntentDiT, substitution + projection", G + "_proj", st),
                                 (r"LayoutDiT config.\ + text interface", T, S3),
                                 (r"LayoutDiT config.\ + text, parser off + proj.", T + "_noparser_proj", S3)):
            cells = expected_cell(per_seed(pre, seeds, "spla"), 3)
            cells_tail = []
            for m in ("occ", "ove", "unds"):
                cells_tail += expected_cell(per_seed(pre, seeds, m), 3)
            rows.append(("tab:projection", rf"^{ds.upper()} & {re.escape(name.rstrip(' &'))}" + (" &" if name.endswith("&") else ""),
                         cells, ("skip2", cells_tail)))
    # selective-variant table: Spatial SPLA, Enhanced SPLA, Rich SPLA and Ove (evaluator metric files)
    for ds in ("pku", "cgl"):
        st = (1, 2, 3) if ds == "pku" else (1, 3, 4)
        for name, mod, enh in (("Global (per sample)", "both_text_gated_scaled", "enhanced_spm"), ("Element-wise", "both_text_ew", "enhanced")):
            pre = f"rev_prompt_{ds}_vit_{mod}_"
            spatial = expected_cell(per_seed(pre + "spatial", st, "spla"), 3)
            enhanced = expected_cell(per_seed(pre + enh, st, "spla"), 3)
            rich = expected_cell(per_seed(pre + "rich_spm", st, "spla"), 3) + expected_cell(per_seed(pre + "rich_spm", st, "ove"), 3)
            rows.append(("tab:elementwise", rf"^{ds.upper()} & {re.escape(name)} &", spatial, ("ew", enhanced, rich)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = Path(a.tex).read_text().splitlines()
    report, problems = [], 0
    for table, regex, cells, mode in build_rows():
        hit = [l for l in lines if re.search(regex, l)]
        if table == "tab:sweep" and len(hit) > 1:  # tab:valsweep (validation split) shares the row format
            hit = [l for l in hit if lines.index(l) < next(i for i, x in enumerate(lines) if r"\label{tab:valsweep}" in x)]
        if table == "tab:projection" and len(hit) > 1:
            hit = [l for l in hit if l.count(r"\ms{") == 8]
        if len(hit) != 1:
            report.append({"table": table, "row": regex, "problem": f"{len(hit)} matching lines"}); problems += 1
            continue
        line = hit[0]
        body = line.split("&", 4)[-1] if table == "tab:sweep" else line.split("&", 2)[-1]
        nums = NUM.findall(body.replace("$-$", "-"))
        if table == "tab:projection":
            got = nums[:2] + nums[4:10]
            exp = cells + mode[1]
        elif table == "tab:elementwise":
            got = nums[:2] + nums[4:6] + nums[6:10]
            exp = cells + mode[1] + mode[2]
        elif table == "tab:placement":
            got = nums[:len(cells)]
            exp = cells
        else:
            got = nums[:len(cells)]
            exp = cells
        ok = got == exp
        problems += not ok
        report.append({"table": table, "row": regex, "printed": got, "expected": exp, "match": ok})
    # partial table from partial_subset.json
    d = json.loads((ROOT / "experiments/paper_results/revision/mdpi_review/partial_subset.json").read_text())
    for ds in ("pku", "cgl"):
        for fam in ("enhanced", "advanced", "rich", "spatial"):
            v = d[f"{ds}/{fam}/parser"]
            exp = [str(v["n_partial"])] + [f"{v['models'][m][met]['mean']:.3f}" for met in ("spla", "open_occ", "ove")
                                            for m in ("text_baseline", "global", "elementwise")]
            regex = rf"^{ds.upper()} & {fam.capitalize()} & {v['n_partial']} &"
            hit = [l for l in lines if re.search(regex, l)]
            got = NUM.findall(hit[0].split("&", 2)[-1]) if len(hit) == 1 else []
            ok = got == exp
            problems += not ok
            report.append({"table": "tab:partial", "row": regex, "printed": got, "expected": exp, "match": ok})
    Path(a.out).write_text(json.dumps({"rows": report, "problems": problems}, indent=1))
    print(f"audited rows: {len(report)}; problems: {problems}")
    for r in report:
        if not r.get("match", False):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
