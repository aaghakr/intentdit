"""Audit manuscript table cells against the saved per-seed metric files.

For every audited row, the script recomputes mean and standard deviation over
training seeds from ``*_trainseed<N>_inferseed1_metrics.json`` (aggregated by
``aggregate_training_seeds.py``) and the LayoutFID JSON files, formats them with
the precision used in the table, and compares them with the numbers printed in
``main.tex``. It also writes a provenance table: the sampler, training seeds and
source run of each audited row.

Usage:
    python code/scripts/audit_manuscript_tables.py --tex <main.tex> \
        --summary <all_summary.json> --layoutfid-dir experiments/paper_results/revision/layoutfid \
        --out experiments/paper_results/revision/table_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

IMG_COLS_T2 = ["n_pred", "severe_undercount", "oob", "ove", "uti", "occ", "rea", "undl", "unds", "max_iou", "type_f1", "FID"]
IMG_COLS_T4 = ["n_pred", "severe_undercount", "oob", "ove", "uti", "occ", "rea", "unds", "max_iou", "type_f1", "FID"]
PRIOR_COLS = ["n_pred", "oob", "uti", "occ", "rea", "unds", "max_iou", "type_f1", "FID"]
DIGITS = {"n_pred": 2, "FID": 2}


FID_FILES = {"pku": ["layoutfid_pku.json", "pku_image_only_noaux.json"],
             "cgl": ["layoutfid_cgl.json", "cgl_image_only_noaux.json"]}


def fid_values(fid_files, dataset, keys):
    vals = []
    for key in keys:
        for name in FID_FILES[dataset]:
            if key in fid_files[name]:
                vals.append(float(fid_files[name][key]))
                break
        else:
            raise KeyError(key)
    return vals


# (table label, row regex in main.tex, summary key, sampler, layoutfid keys)
ROWS = [
    ("tab:matched", r"^PKU & LayoutDiT config\., retrained", "rev_pku_vit_saliency_linear", "S_L", [f"config_SL_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:matched", r"^PKU & \\textbf\{IntentDiT\}", "rev_pku_vit_both_linear", "S_L", [f"both_linear_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:matched", r"^PKU & IntentDiT, \$\\lambda_2=0\$", "rev_pku_vit_both_noaux_linear", "S_L", [f"both_noaux_linear_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:matched", r"^CGL & LayoutDiT config\., retrained", "rev_cgl_vit_saliency_linear", "S_L", [f"config_SL_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:matched", r"^CGL & \\textbf\{IntentDiT\}", "rev_cgl_vit_both_linear", "S_L", [f"both_linear_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:matched", r"^CGL & IntentDiT, \$\\lambda_2=0\$", "rev_cgl_vit_both_noaux_linear", "S_L", [f"noaux_linear_s{s}" for s in (1, 2, 3)], IMG_COLS_T2),
    ("tab:cosine", r"^PKU & Saliency \(LayoutDiT config\.\)", "ivc_pku_vit_saliency", "S_C", [f"config_SC_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^PKU & Placement map", "rev_pku_vit_intent_cosine", "S_C", [f"mapOnly_SC_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^PKU & \\textbf\{Saliency \+ map", "rev_pku_vit_both_cosine", "S_C", [f"both_cosine_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^PKU & Saliency \+ map, \$\\lambda_2=0\$", "rev_pku_vit_both_noaux_cosine", "S_C", [f"both_noaux_cosine_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^CGL & Saliency \(LayoutDiT config\.\)", "ivc_cgl_vit_saliency", "S_C", [f"config_SC_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^CGL & Placement map", "ivc_cgl_vit_intent", "S_C", [f"mapOnly_SC_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^CGL & \\textbf\{Saliency \+ map", "ivc_cgl_vit_both", "S_C", [f"both_cosine_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:cosine", r"^CGL & Saliency \+ map, \$\\lambda_2=0\$", "rev_cgl_vit_both_noaux_cosine", "S_C", [f"noaux_cosine_s{s}" for s in (1, 2, 3)], IMG_COLS_T4),
    ("tab:priors", r"^\$\\SL\$ & Mean training density", "rev_pku_vit_prior_density_linear", "S_L", [f"prior_density_SL_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
    ("tab:priors", r"^\$\\SL\$ & Inverse saliency", "rev_pku_vit_prior_invsal_linear", "S_L", [f"prior_invsal_SL_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
    ("tab:priors", r"^\$\\SL\$ & \\textbf\{Learned map\}", "rev_pku_vit_both_linear", "S_L", [f"both_linear_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
    ("tab:priors", r"^\$\\SC\$ & Mean training density", "rev_pku_vit_prior_density_cosine", "S_C", [f"prior_density_SC_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
    ("tab:priors", r"^\$\\SC\$ & Inverse saliency", "rev_pku_vit_prior_invsal_cosine", "S_C", [f"prior_invsal_SC_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
    ("tab:priors", r"^\$\\SC\$ & \\textbf\{Learned map\}", "rev_pku_vit_both_cosine", "S_C", [f"both_cosine_s{s}" for s in (1, 2, 3)], PRIOR_COLS),
]

# Prompt tables: (table, row regex, [(summary key, metric, digits)], sampler)
GS = "rev_prompt_{ds}_vit_both_text_gated_scaled_{style}"
PROMPT_ROWS = []
for fam in ("basic", "enhanced", "advanced", "spatial", "rich"):
    cells = []
    for ds in ("pku", "cgl"):
        key = GS.format(ds=ds, style=fam)
        cells += [(key, "pla_count", 3), (key, "exact_count_match", 3)]
    PROMPT_ROWS.append(("tab:families", rf"^{fam.capitalize()} &", cells, "S_C"))
PROMPT_ROWS.append(("tab:families", r"^Spatial, SPLA", [(GS.format(ds="pku", style="spatial"), "spla", 3), (GS.format(ds="cgl", style="spatial"), "spla", 3)], "S_C"))
for ds, label in (("pku", "PKU"), ("cgl", "CGL")):
    base = f"rev_prompt_{ds}_vit_saliency_text_{{}}"
    main = f"rev_prompt_{ds}_vit_both_text_gated_scaled_{{}}"
    ung = f"rev_prompt_{ds}_vit_both_text_{{}}"
    noaux = f"rev_prompt_{ds}_vit_both_text_noaux_{{}}"
    # Table 11: Basic ExactCount, Occ; Spatial SPLA, Occ; Free-form (manual references, checked separately)
    for regex, pat in ((rf"^{label} & LayoutDiT config\.\\ \+ text interface", base),
                       (rf"^{label} & IntentDiT, ungated", ung),
                       (rf"^{label} & IntentDiT, \$\\lambda_2=0\$", noaux),
                       (rf"^{label} & \\textbf\{{IntentDiT\}}", main)):
        PROMPT_ROWS.append(("tab:text_backbone", regex,
                            [(pat.format("basic"), "exact_count_match", 3), (pat.format("basic"), "occ", 3),
                             (pat.format("spatial"), "spla", 3), (pat.format("spatial"), "occ", 3)], "S_C"))
# Table 13: decomposition (automatically read targets)
for regex, suffix in ((r"^Both \(full\)", "freeform"), (r"^Prompt tokens only", "freeform_noparser"), (r"^Spatial tokens only", "freeform_keysonly")):
    cells = []
    for ds in ("pku", "cgl"):
        key = GS.format(ds=ds, style=suffix)
        cells += [(key, "pla_count", 3), (key, "exact_count_match", 3), (key, "spla", 3), (key, "n_pred", 2)]
    PROMPT_ROWS.append(("tab:decomposition", regex, cells, "S_C"))
# Table 12: mechanism ablations on PKU Basic
MECH = [
    (r"^Reference & \\textbf\{Ungated", "rev_prompt_pku_vit_both_text_basic"),
    (r"& Pooled sentence vector", "rev_prompt_pku_vit_pooled_text_basic"),
    (r"& Saliency only &", "rev_prompt_pku_vit_saliency_text_basic"),
    (r"& Placement map only", "rev_prompt_pku_vit_intent_text_basic"),
    (r"& Map as pixel channel only", "rev_prompt_pku_vit_pixel_map_only_text_basic"),
    (r"& Map as box tokens only", "rev_prompt_pku_vit_intent_boxes_only_text_basic"),
    (r"& \$\(0,0\)\$", "rev_prompt_pku_vit_both_text_noaux_basic"),
    (r"& \$\(0\.1,0\.05\)\$", "rev_prompt_pku_vit_both_text_cnt_basic"),
    (r"& \\textbf\{Gated", "rev_prompt_pku_vit_both_text_gated_scaled_basic"),
]
for regex, key in MECH:
    PROMPT_ROWS.append(("tab:mechanism", regex,
                        [(key, "pla_count", 3), (key, "exact_count_match", 3), (key, "occ", 3), (key, "ove", 3), (key, "unds", 3)], "S_C"))
# Table 14: stress test
for regex, metric in ((r"^Synonyms", None), (r"^Out-of-range counts", None)):
    pass  # group-level stress metrics live in per-group files; checked by analyze scripts


NUM = re.compile(r"-?\d*\.\d+|-?\d+")


LABEL_CELLS = {"tab:matched": 2, "tab:cosine": 2, "tab:priors": 2, "tab:families": 1,
               "tab:text_backbone": 2, "tab:decomposition": 1, "tab:mechanism": 2}


def row_numbers(line: str, n_label: int = 1) -> list[float]:
    """Numbers of a LaTeX table row in reading order (mean, then std for \\ms cells)."""
    out = []
    line = re.sub(r"\\multicolumn\{\d+\}\{[lcr]\}", "", line)
    for cell in line.split("&")[n_label:] if "&" in line else []:
        cell = re.sub(r"\\textbf|\\emph|\$|\\,|\\\\.*", " ", cell)
        cell = cell.replace("{", " ").replace("}", " ")
        for tok in NUM.findall(cell):
            out.append(float(tok))
    return out


def find_line(tex_lines, regex, label_hint):
    pat = re.compile(regex)
    # Restrict the search to the table environment containing label_hint.
    start = next(i for i, l in enumerate(tex_lines) if f"\\label{{{label_hint}}}" in l)
    end = next(i for i in range(start, len(tex_lines)) if "\\end{table}" in tex_lines[i])
    for i in range(start, end):
        if pat.search(tex_lines[i].strip()):
            return i, tex_lines[i].strip()
    return None, None


def fmt(v, d):
    return round(float(v), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--layoutfid-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rewrite-to", default="",
                    help="write a copy of the tex whose audited cells carry the recomputed values "
                         "(mean of unrounded per-seed values, sample std with ddof=1)")
    a = ap.parse_args()

    tex = Path(a.tex).read_text().splitlines()
    summ = json.loads(Path(a.summary).read_text())
    fid_files = {p.name: json.loads(p.read_text())["fid"] for p in sorted(Path(a.layoutfid_dir).glob("*.json"))
                 if "fid" in json.loads(p.read_text())}

    report = {"rows": [], "mismatches": [], "rewritten_cells": []}
    new_tex = list(tex)

    def rewrite(idx, line_full, values, n_label):
        """Replace the first len(values) numbers after the label cells, keeping each token's format."""
        cells = line_full.split("&")
        head, body = "&".join(cells[:n_label]), "&".join(cells[n_label:])
        body_clean = re.sub(r"\\multicolumn\{\d+\}\{[lcr]\}", lambda m: "\0" * len(m.group(0)), body)
        it = iter(values)
        out, pos, count = [], 0, 0
        for m in NUM.finditer(body_clean):
            if count >= len(values):
                break
            tok = body[m.start():m.end()]
            # skip numbers that are part of LaTeX commands (e.g. \mss has none; guard against \hspace{2pt})
            if body[max(0, m.start() - 1)] == "{" and body[max(0, m.start() - 5):m.start()].endswith("pt{"):
                continue
            new = next(it)
            dec = len(tok.split(".")[1]) if "." in tok else 0
            txt = f"{new:.{dec}f}"
            if tok.startswith(".") and txt.startswith("0."):
                txt = txt[1:]
            if txt != tok:
                report["rewritten_cells"].append({"line": idx + 1, "old": tok, "new": txt})
            out.append(body[pos:m.start()]); out.append(txt); pos = m.end(); count += 1
        out.append(body[pos:])
        indent = new_tex[idx][: len(new_tex[idx]) - len(new_tex[idx].lstrip())]
        new_tex[idx] = indent + head + "&" + "".join(out)

    def check(table, regex, expected, provenance, expected_alt=None):
        idx, line = find_line(tex, regex, table)
        if line is None:
            report["mismatches"].append({"table": table, "row": regex, "problem": "row not found"})
            return
        printed = row_numbers(line, LABEL_CELLS.get(table, 1))
        exp_flat = [x for pair in expected for x in pair if x is not None]
        printed = printed[:len(exp_flat)]  # extra columns (free-form, FID, n) are audited elsewhere
        bad = []
        alt = [x for pair in expected_alt for x in pair if x is not None] if expected_alt else exp_flat
        conv = set()
        for i, (p, e) in enumerate(zip(printed, exp_flat)):
            if abs(p - e) <= 1e-9:
                if abs(p - alt[i]) > 1e-9:
                    conv.add("ddof0")
                continue
            if abs(p - alt[i]) <= 1e-9:
                conv.add("ddof1")
                continue
            bad.append({"printed": p, "recomputed_ddof0": e, "recomputed_ddof1": alt[i], "position": i})
        provenance = dict(provenance, std_convention=sorted(conv) or ["indistinguishable"])
        entry = {"table": table, "line": idx + 1, "row": line[:90], "expected": exp_flat,
                 "printed": printed, "match": not bad and len(printed) == len(exp_flat), **provenance}
        report["rows"].append(entry)
        if a.rewrite_to:
            rewrite(idx, line, alt, LABEL_CELLS.get(table, 1))
        if not entry["match"]:
            report["mismatches"].append({"table": table, "line": idx + 1, "row": line[:90],
                                         "printed_vs_recomputed": bad or "column count differs",
                                         "printed": printed, "expected": exp_flat})

    for table, regex, key, sampler, fid_keys, cols in ROWS:
        m = summ[key]["metrics"]
        expected, alt = [], []
        for c in cols:
            if c == "FID":
                vals = np.array(fid_values(fid_files, key.split("_")[1], fid_keys))
                d = 2
            else:
                vals = np.array(m[c]["values"], dtype=float)
                d = DIGITS.get(c, 3)
            expected.append((fmt(vals.mean(), d), fmt(vals.std(ddof=0), d)))
            alt.append((fmt(vals.mean(), d), fmt(vals.std(ddof=1), d)))
        check(table, regex, expected, {"source": key, "sampler": sampler,
                                       "training_seeds": summ[key]["training_seeds"]}, alt)

    for table, regex, cells, sampler in PROMPT_ROWS:
        expected, alt, seeds = [], [], set()
        try:
            for key, metric, d in cells:
                vals = np.array(summ[key]["metrics"][metric]["values"], dtype=float)
                no_std = metric == "n_pred" and table == "tab:decomposition"
                expected.append((fmt(vals.mean(), d), None if no_std else fmt(vals.std(ddof=0), d)))
                alt.append((fmt(vals.mean(), d), None if no_std else fmt(vals.std(ddof=1), d)))
                seeds.add(tuple(summ[key]["training_seeds"]))
        except KeyError as exc:
            report["mismatches"].append({"table": table, "row": regex, "problem": f"missing {exc}"})
            continue
        check(table, regex, expected, {"source": sorted({c[0] for c in cells}), "sampler": sampler,
                                       "training_seeds": sorted(seeds)}, alt)

    Path(a.out).write_text(json.dumps(report, indent=1))
    if a.rewrite_to:
        Path(a.rewrite_to).write_text("\n".join(new_tex) + "\n")
        print(f"rewrote {len(report['rewritten_cells'])} cells -> {a.rewrite_to}")
    n = len(report["rows"])
    print(f"audited rows: {n}; matching: {sum(r['match'] for r in report['rows'])}; problems: {len(report['mismatches'])}")
    for mm in report["mismatches"]:
        print(json.dumps(mm))


if __name__ == "__main__":
    main()
