"""Do several boxes claim (and stack in) the same placement region?

The placement loss matches each predicted box to its best placement region by
IoU, without a one-to-one assignment. This script measures, on saved outputs and
on the designer layouts, how often non-underlay elements share their best region
and whether those elements overlap each other.

Per layout (non-underlay elements only; underlays are meant to sit under text):
  * claimed regions: placement regions that are the best match (IoU > 0) of at
    least one element;
  * elements per claimed region;
  * shared: at least two elements claim the same region;
  * same-region pairs and the fraction of them whose boxes overlap (IoU > 0),
    and their mean IoU.

Usage:
    python code/scripts/analyze_region_collapse.py --dataset pku \
        --run designer --run rev_pku_vit_both_cosine_trainseed{1,2,3}_inferseed1 ... \
        --out experiments/paper_results/revision/mdpi_review/region_collapse_pku.json
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
UNDERLAY = 3
W, H = 513.0, 750.0
INTENT_CSV = {"pku": "data/dataset/pku/split/csv/test_anno_intent_mbbox_v2.csv",
              "cgl": "data/dataset/cgl/split/csv/test_anno_intent_mbbox.csv"}
GT_CSV = {"pku": "data/dataset/pku/split/csv/test.csv", "cgl": "data/dataset/cgl/split/csv/test.csv"}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def load_regions(dataset):
    frame = pd.read_csv(ROOT / INTENT_CSV[dataset])
    out = defaultdict(list)
    for name, box in zip(frame.poster_path, frame.box_elem):
        x0, y0, x1, y1 = ast.literal_eval(str(box))
        out[name].append([min(x0, x1) / W, min(y0, y1) / H, max(x0, x1) / W, max(y0, y1) / H])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def load_designer(dataset):
    frame = pd.read_csv(ROOT / GT_CSV[dataset])
    out = {}
    for name, rows in frame.groupby("poster_path"):
        boxes = np.asarray([ast.literal_eval(str(v)) for v in rows.box_elem], dtype=float).reshape(-1, 4)
        boxes[:, [0, 2]] = np.sort(boxes[:, [0, 2]], axis=1) / W
        boxes[:, [1, 3]] = np.sort(boxes[:, [1, 3]], axis=1) / H
        out[name] = (rows.cls_elem.astype(int).to_numpy(), np.clip(boxes, 0, 1))
    return out


def load_run(path):
    data = torch.load(path, map_location="cpu")
    out = {}
    for name, row in zip(data["img_names"], data["test_output"].numpy()):
        cls = row[:, 0].astype(int)
        keep = cls != 0
        cx, cy, w, h = row[keep, 1], row[keep, 2], row[keep, 3], row[keep, 4]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).clip(0, 1)
        out[Path(str(name)).name] = (cls[keep], boxes)
    return out


def score(layouts, regions):
    per_region, shared, pairs, pairs_overlap, pair_iou, n_layouts = [], 0, 0, 0, [], 0
    for name, (cls, boxes) in layouts.items():
        reg = regions.get(name)
        fg = boxes[cls != UNDERLAY]
        if reg is None or len(fg) == 0:
            continue
        n_layouts += 1
        iou = iou_matrix(fg, reg)
        best = np.where(iou.max(axis=1) > 0, iou.argmax(axis=1), -1)
        claimed = defaultdict(list)
        for i, r in enumerate(best):
            if r >= 0:
                claimed[r].append(i)
        per_region += [len(v) for v in claimed.values()]
        if any(len(v) >= 2 for v in claimed.values()):
            shared += 1
        for members in claimed.values():
            if len(members) < 2:
                continue
            m = iou_matrix(fg[members], fg[members])
            iu = m[np.triu_indices(len(members), 1)]
            pairs += len(iu); pairs_overlap += int((iu > 0).sum()); pair_iou += iu.tolist()
    return {
        "layouts": n_layouts,
        "elements_per_claimed_region": float(np.mean(per_region)) if per_region else 0.0,
        "share_layouts_with_shared_region": shared / max(n_layouts, 1),
        "same_region_pairs_per_layout": pairs / max(n_layouts, 1),
        "same_region_pairs_overlapping": pairs_overlap / max(pairs, 1),
        "same_region_pair_mean_iou": float(np.mean(pair_iou)) if pair_iou else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("pku", "cgl"), required=True)
    ap.add_argument("--group", action="append", nargs="+", metavar=("NAME", "RUN"),
                    help="label followed by run names (outputs in experiments/paper_figures) or 'designer'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    regions = load_regions(a.dataset)
    result = {}
    for label, *runs in a.group:
        scores = []
        for run in runs:
            layouts = load_designer(a.dataset) if run == "designer" else load_run(
                ROOT / "experiments/paper_figures" / f"{run}_test_output.pt")
            scores.append(score(layouts, regions))
        keys = scores[0].keys()
        result[label] = {k: {"mean": float(np.mean([s[k] for s in scores])),
                             "std": float(np.std([s[k] for s in scores], ddof=1)) if len(scores) > 1 else 0.0,
                             "values": [s[k] for s in scores]} for k in keys}
        result[label]["runs"] = runs
    Path(a.out).write_text(json.dumps(result, indent=1))
    for label, r in result.items():
        print(label, {k: round(v["mean"], 3) for k, v in r.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
