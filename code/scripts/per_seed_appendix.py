"""LaTeX rows of the per-seed appendix (MDPI review round, R1 Q1).

Image-only main configuration and retrained LayoutDiT configuration, both samplers and
datasets, one row per training seed, from the saved *_metrics.json files and the LayoutFID
JSON files. Prints the table body; values are unrounded per-seed results rounded for print.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "experiments/paper_figures"
FID = ROOT / "experiments/paper_results/revision/layoutfid"
COLS = [("n_pred", 2), ("occ", 3), ("rea", 3), ("uti", 3), ("ove", 3), ("unds", 3), ("max_iou", 3), ("type_f1", 3)]

# (label, sampler, metric prefix template, layoutfid key template)
MODELS = [
    ("LayoutDiT config.", r"$\SL$", "rev_{ds}_vit_saliency_linear", "config_SL_s{s}"),
    ("IntentDiT", r"$\SL$", "rev_{ds}_vit_both_linear", "intentdit_SL_s{s}"),
    ("LayoutDiT config.", r"$\SC$", "ivc_{ds}_vit_saliency", "config_SC_s{s}"),
    ("IntentDiT", r"$\SC$", {"pku": "rev_pku_vit_both_cosine", "cgl": "ivc_cgl_vit_both"}, "intentdit_SC_s{s}"),
]


def main() -> None:
    for ds in ("pku", "cgl"):
        fid = json.loads((FID / f"layoutfid_{ds}.json").read_text())["fid"]
        for label, sampler, prefix, fid_key in MODELS:
            prefix = prefix[ds] if isinstance(prefix, dict) else prefix.format(ds=ds)
            for seed in (1, 2, 3):
                m = json.loads((METRICS / f"{prefix}_trainseed{seed}_inferseed1_metrics.json").read_text())
                cells = [f"{m[c]:.{d}f}" for c, d in COLS] + [f"{fid[fid_key.format(s=seed)]:.2f}"]
                print(f"{ds.upper()} & {sampler} & {label} & {seed} & " + " & ".join(cells) + r" \\")
        if ds == "pku":
            print(r"\midrule")


if __name__ == "__main__":
    main()
