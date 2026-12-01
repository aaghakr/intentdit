"""Seed-level summaries for the MDPI review-round comparisons (mathematics-4683542).

Reads the per-run *_metrics.json files written by test.py and reports, for each model and
prompt family, the mean over training seeds, the sample standard deviation (ddof=1) and the
per-seed values. Means are taken over unrounded per-seed values.

Comparisons:
  projection  inference-time projection baseline (R1 Q4) on Spatial / free-form / Enhanced prompts
  elementwise element-wise vs global substitution vs text-interface baseline (R1 Q5, R2 Q6)
  hungarian   one-to-one placement matching vs best-region matching (R1 Q7, R2 Q9), image-only
  noaux_text  text-conditioned models without the placement loss (Tables 10/11 gap)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRIC_DIR = ROOT / "experiments/paper_figures"
SEEDS_TEXT = {"pku": [1, 2, 3], "cgl": [1, 3, 4]}
SEEDS_IMAGE = {"pku": [1, 2, 3], "cgl": [1, 2, 3]}
PROMPT_METRICS = ["spla", "exact_count_match", "pla_count", "occ", "ove", "unds", "undl", "uti", "rea", "oob", "n_pred"]
IMAGE_METRICS = ["occ", "rea", "uti", "ove", "unds", "undl", "oob", "max_iou", "n_pred", "type_f1"]


def summarize(prefix: str, seeds: list[int], metrics: list[str], suffix: str = "") -> dict | None:
    rows, used = [], []
    for seed in seeds:
        path = METRIC_DIR / f"{prefix}_trainseed{seed}_inferseed1{suffix}_metrics.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
            used.append(seed)
    if not rows:
        return None
    out = {"seeds": used, "complete": used == seeds}
    for metric in metrics:
        values = np.array([r.get(metric, np.nan) for r in rows], dtype=float)
        out[metric] = {
            "mean": float(np.nanmean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "per_seed": [float(v) for v in values],
        }
    return out


def prompt_block(models: dict[str, str], styles: list[str], dataset: str, seed_map: dict[str, list[int]]) -> dict:
    block = {}
    for label, template in models.items():
        for style in styles:
            prefix = template.format(ds=dataset, style=style)
            res = summarize(prefix, seed_map[label], PROMPT_METRICS)
            if res is not None:
                block.setdefault(label, {})[style] = res
    return block


def comparison_projection(dataset: str) -> dict:
    main = "rev_prompt_{ds}_vit_both_text_gated_scaled_{style}"
    base = "rev_prompt_{ds}_vit_saliency_text_{style}"
    models = {
        "intentdit_parser": main,
        "intentdit_noparser": main + "_noparser",
        "intentdit_noparser_proj": main + "_noparser_proj",
        "intentdit_parser_proj": main + "_proj",
        "text_baseline": base,
        "text_baseline_noparser_proj": base + "_noparser_proj",
    }
    seeds = {k: (SEEDS_IMAGE[dataset] if k.startswith("text_baseline") else SEEDS_TEXT[dataset]) for k in models}
    return prompt_block(models, ["spatial", "freeform", "enhanced"], dataset, seeds)


def comparison_elementwise(dataset: str) -> dict:
    models = {
        "global": "rev_prompt_{ds}_vit_both_text_gated_scaled_{style}",
        "elementwise": "rev_prompt_{ds}_vit_both_text_ew_{style}",
        "text_baseline": "rev_prompt_{ds}_vit_saliency_text_{style}",
    }
    seeds = {"global": SEEDS_TEXT[dataset], "elementwise": SEEDS_TEXT[dataset], "text_baseline": SEEDS_IMAGE[dataset]}
    styles = ["basic", "enhanced", "advanced", "rich", "spatial", "freeform", "structured", "gold"]
    return prompt_block(models, styles, dataset, seeds)


def comparison_noaux_text(dataset: str) -> dict:
    models = {
        "gated_scaled": "rev_prompt_{ds}_vit_both_text_gated_scaled_{style}",
        "ungated": "rev_prompt_{ds}_vit_both_text_{style}",
        "noaux": "rev_prompt_{ds}_vit_both_text_noaux_{style}",
        "text_baseline": "rev_prompt_{ds}_vit_saliency_text_{style}",
    }
    seeds = {k: SEEDS_TEXT[dataset] for k in models}
    seeds["text_baseline"] = SEEDS_IMAGE[dataset]
    return prompt_block(models, ["basic", "spatial", "freeform", "structured", "gold"], dataset, seeds)


def comparison_hungarian(dataset: str) -> dict:
    out = {}
    for label, slug in (("best_region", "both"), ("hungarian", "both_hung"), ("lambda2_0", "both_noaux"),
                        ("layoutdit_config", "saliency")):
        for schedule in ("linear", "cosine"):
            res = summarize(f"rev_{dataset}_vit_{slug}_{schedule}", SEEDS_IMAGE[dataset], IMAGE_METRICS)
            if res is None and schedule == "cosine":
                # S_C rows of Table 4 that were not retrained in the revision keep their ivc_ names
                # (CGL maps unchanged; the LayoutDiT configuration on both datasets).
                res = summarize(f"ivc_{dataset}_vit_{slug}", SEEDS_IMAGE[dataset], IMAGE_METRICS)
            if res is not None:
                out.setdefault(label, {})[schedule] = res
    return out


COMPARISONS = {
    "projection": comparison_projection,
    "elementwise": comparison_elementwise,
    "hungarian": comparison_hungarian,
    "noaux_text": comparison_noaux_text,
}


def print_block(name: str, dataset: str, block: dict) -> None:
    print(f"\n=== {name} / {dataset}")
    for label, by_style in block.items():
        for style, res in by_style.items():
            metrics = [m for m in res if isinstance(res[m], dict)]
            cells = " ".join(f"{m}={res[m]['mean']:.3f}" for m in metrics)
            flag = "" if res["complete"] else f" [seeds {res['seeds']} only]"
            print(f"{label:28s} {style:10s} {cells}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparisons", nargs="+", default=list(COMPARISONS))
    ap.add_argument("--output", default=str(ROOT / "experiments/paper_results/revision/mdpi_review/review_tables.json"))
    args = ap.parse_args()
    result = {}
    for name in args.comparisons:
        for dataset in ("pku", "cgl"):
            block = COMPARISONS[name](dataset)
            result.setdefault(name, {})[dataset] = block
            print_block(name, dataset, block)
    Path(args.output).write_text(json.dumps(result, indent=1))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
