"""Strictly partial prompts: adherence for positioned elements and placement of open elements.

MDPI review round (mathematics-4683542). Earlier comparisons of per-sample (global) and
element-wise substitution used whole template families, which mix partial and fully positioned
prompts. This script recomputes, from the saved prediction tensors (no inference), metrics on the
prompts that are strictly partial, i.e. that position at least one element but request more
elements than they position (prompts without any position do not activate the substitution).

Partialness is defined in two ways and both subsets are reported:
  * parser:    the rule-based count reader requests more elements than the position parser finds
               (the definition the element-wise variant uses at inference);
  * reference: template families -- the annotated layout (which template prompts restate) has more
               elements than the parser finds positions; free-form prompts -- the manual reference
               has more elements than manually audited positions.

For every partial prompt and every model/seed the script reports
  * SPLA of the positioned requests (class/cell multiset matching, as in the evaluator);
  * the "open" elements: generated elements that are not matched to a positioned request; their
    number and their occlusion (mean saliency over the union of their boxes, as Occ); the
    open-element occlusion is reported on prompts with at least one open element;
  * whole-layout Occ and Ove from the evaluator's per-image file.
The open set also contains elements that were meant for a positioned request but missed its cell;
the script therefore also reports the open-element occlusion restricted to layouts in which every
positioned request is met (where the open set is exactly the elements left unpositioned), as a
descriptive figure (this restriction differs between models, so it is not bootstrapped).

Paired seed x image bootstrap (10,000 replicates, seed 2026; i-th training seed of model A paired
with i-th of model B; images resampled with replacement, the same for both models; 95% percentile
intervals), as in seed_image_bootstrap_two.py.

Usage: python code/scripts/partial_prompt_subset.py --out experiments/paper_results/revision/mdpi_review/partial_subset.json

--audit-template selects the free-form manual-reference CSV ({ds} is replaced by pku/cgl; relative paths are
resolved against the repository root). The default reproduces the original run; the adjudicated references are
  --audit-template data/prompts/manual_references/fixed_parser_audit_{ds}_adjudicated.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgbdm.text_spatial import get_class_map, parse_positions_from_prompt  # noqa: E402
from utils.metric import _parse_prompt_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "experiments/paper_figures"
NUM_CLASS = {"pku": 4, "cgl": 5}
SEEDS = {"global": {"pku": [1, 2, 3], "cgl": [1, 3, 4]},
         "elementwise": {"pku": [1, 2, 3], "cgl": [1, 3, 4]},
         "text_baseline": {"pku": [1, 2, 3], "cgl": [1, 2, 3]}}
SLUG = {"global": "both_text_gated_scaled", "elementwise": "both_text_ew", "text_baseline": "saliency_text"}
DEFAULT_AUDIT_TEMPLATE = "data/prompts/manual_references/fixed_parser_audit_{ds}.csv"
FAMILIES = ["enhanced", "advanced", "rich", "spatial", "freeform"]
ROWS, COLS = {"top": 0, "middle": 1, "bottom": 2}, {"left": 0, "center": 1, "right": 2}


def cell_of(x: float, y: float) -> tuple[int, int]:
    return min(2, max(0, int(y * 3))), min(2, max(0, int(x * 3)))


def cell_id(name: str) -> tuple[int, int]:
    r, c = name.split("-")
    return ROWS[r], COLS[c]


def prompt_csv(ds: str, family: str) -> Path:
    if family == "rich":
        return ROOT / f"data/dataset/{ds}/split/csv/test_with_rich_prompts.csv"
    if family == "freeform":
        return ROOT / f"data/prompts/free_form_{ds}.csv"
    return ROOT / f"data/dataset/{ds}/split/csv/test_with_prompts_{family}.csv"


def requests(ds: str, family: str, audit_template: str = DEFAULT_AUDIT_TEMPLATE) -> dict[str, dict]:
    """Per image: positioned requests (class name -> cells) and the two partial flags."""
    frame = pd.read_csv(prompt_csv(ds, family))
    col = "text_prompt" if "text_prompt" in frame.columns else "prompt"
    prompts = frame.groupby("poster_path")[col].first().to_dict()
    out = {}
    if family == "freeform":
        audit = pd.read_csv(ROOT / audit_template.format(ds=ds))
        for _, row in audit.iterrows():
            prompt = str(row.text_prompt)
            parsed = parse_positions_from_prompt(prompt)
            manual_counts = json.loads(row.manual_counts_json)
            manual_pos = json.loads(row.manual_positions_json)
            n_req_parser = sum(_parse_prompt_counts(prompt).values())
            n_pos_parser = sum(len(v) for v in parsed.values())
            n_pos_ref = sum(len(v) for v in manual_pos.values())
            out[row.poster_path] = {
                "positions_ref": {k: list(v) for k, v in manual_pos.items()},
                "positions_parser": parsed,
                "partial_parser": n_pos_parser > 0 and n_req_parser > n_pos_parser,
                "partial_reference": n_pos_ref > 0 and sum(manual_counts.values()) > n_pos_ref,
                "open_ref": sum(manual_counts.values()) - sum(len(v) for v in manual_pos.values()),
            }
        return out
    gt = pd.read_csv(ROOT / f"data/dataset/{ds}/split/csv/test.csv").groupby("poster_path").size().clip(upper=16)
    for name, prompt in prompts.items():
        prompt = str(prompt)
        parsed = parse_positions_from_prompt(prompt)
        n_pos = sum(len(v) for v in parsed.values())
        out[name] = {
            "positions_ref": parsed,  # templates: positions written by the generator, read by the parser
            "positions_parser": parsed,
            "partial_parser": n_pos > 0 and sum(_parse_prompt_counts(prompt).values()) > n_pos,
            "partial_reference": n_pos > 0 and int(gt.get(name, 0)) > n_pos,
            "open_ref": int(gt.get(name, 0)) - n_pos,
        }
    return out


_SAL: dict[str, np.ndarray] = {}


def saliency(ds: str, name: str) -> np.ndarray:
    key = f"{ds}/{name}"
    if key not in _SAL:
        base = ROOT / f"data/dataset/{ds}/split/test_anno"
        a = np.asarray(Image.open(base / "saliency" / name).convert("L").resize((513, 750)), dtype=np.float64) / 255.0
        b = np.asarray(Image.open(base / "saliency_sub" / name).convert("L").resize((513, 750)), dtype=np.float64) / 255.0
        _SAL[key] = np.maximum(a, b)
    return _SAL[key]


def occlusion(sal: np.ndarray, boxes: list[np.ndarray]) -> float:
    mask = np.zeros(sal.shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        px1, px2 = int(round(x1 * 513)), int(round(x2 * 513))
        py1, py2 = int(round(y1 * 750)), int(round(y2 * 750))
        if px2 > px1 and py2 > py1:
            mask[py1:py2, px1:px2] = True
    return float(sal[mask].mean()) if mask.any() else float("nan")


def records(ds: str, family: str, model: str, seed: int, req: dict, key: str) -> pd.DataFrame:
    tag = family
    path = FIG / f"rev_prompt_{ds}_vit_{SLUG[model]}_{tag}_trainseed{seed}_inferseed1_test_output.pt"
    per_image = pd.read_csv(str(path).replace("_test_output.pt", "_per_image.csv")).set_index("image")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cmap = get_class_map(NUM_CLASS[ds])
    rows = []
    for name, layout in zip(payload["img_names"], payload["test_output"].numpy()):
        name = os.path.basename(str(name))
        info = req.get(name)
        if info is None or not info[f"partial_{key}"]:
            continue
        positions = info["positions_ref"] if key == "reference" else info["positions_parser"]
        cls = layout[:, 0].astype(int)
        cx, cy, w, h = layout[:, 1], layout[:, 2], layout[:, 3], layout[:, 4]
        x1, x2 = np.clip(cx - w / 2, 0, 1), np.clip(cx + w / 2, 0, 1)
        y1, y2 = np.clip(cy - h / 2, 0, 1), np.clip(cy + h / 2, 0, 1)
        valid = (cls > 0) & ((x2 - x1) * (y2 - y1) >= 1e-3)
        used = np.zeros(len(cls), dtype=bool)
        matched = requested = 0
        for class_name, cells in positions.items():
            k = cmap.get(class_name)
            for c, n in Counter(cell_id(x) for x in cells).items():
                requested += n
                for i in range(len(cls)):
                    if n == 0:
                        break
                    if valid[i] and not used[i] and cls[i] == k and cell_of((x1[i] + x2[i]) / 2, (y1[i] + y2[i]) / 2) == c:
                        used[i] = True
                        matched += 1
                        n -= 1
        open_idx = [i for i in range(len(cls)) if valid[i] and not used[i]]
        open_boxes = [np.array([x1[i], y1[i], x2[i], y2[i]]) for i in open_idx]
        rows.append({
            "image": name, "spla_matched": matched, "spla_requested": requested,
            "all_hit": matched == requested, "n_open": len(open_idx), "open_requested": info["open_ref"],
            "open_occ": occlusion(saliency(ds, name), open_boxes) if open_boxes else float("nan"),
            "occ": float(per_image.loc[name, "occ"]) if name in per_image.index else float("nan"),
            "ove": float(per_image.loc[name, "ove"]) if name in per_image.index and "ove" in per_image.columns else float("nan"),
        })
    return pd.DataFrame(rows).set_index("image") if rows else pd.DataFrame()


def stat(frames, seeds, idx, metric):
    vals = []
    for s in seeds:
        f = frames[s]
        if metric == "spla":
            vals.append(f["spla_matched"].to_numpy()[idx].sum() / max(f["spla_requested"].to_numpy()[idx].sum(), 1e-12))
        else:
            vals.append(np.nanmean(f[metric].to_numpy(dtype=float)[idx]))
    return float(np.mean(vals))


def bootstrap(fa, fb, metric, iterations=10000, seed=2026):
    images = sorted(set.intersection(*(set(f.index) for f in fa + fb)))
    fa = [f.loc[images] for f in fa]
    fb = [f.loc[images] for f in fb]
    rng = np.random.default_rng(seed)
    n_s, n_i = len(fa), len(images)
    point = stat(fa, range(n_s), np.arange(n_i), metric) - stat(fb, range(n_s), np.arange(n_i), metric)
    diffs = np.empty(iterations)
    for it in range(iterations):
        s = rng.integers(0, n_s, n_s)
        idx = rng.integers(0, n_i, n_i)
        diffs[it] = stat(fa, s, idx, metric) - stat(fb, s, idx, metric)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": point, "ci95": [float(lo), float(hi)], "n_images": n_i}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--audit-template", default=DEFAULT_AUDIT_TEMPLATE,
                    help="free-form manual-reference CSV, {ds} = pku/cgl (default: the original pre-adjudication file)")
    args = ap.parse_args()
    result = {}
    for ds in ("pku", "cgl"):
        for family in FAMILIES:
            req = requests(ds, family, args.audit_template)
            n_total = len(req)
            for key in ("parser", "reference"):
                block = {"n_prompts_family": n_total,
                         "n_partial": int(sum(v[f"partial_{key}"] for v in req.values())),
                         "n_partial_both_definitions": int(sum(v["partial_parser"] and v["partial_reference"] for v in req.values())),
                         "models": {}, "bootstrap": {}}
                frames = {}
                for model in SLUG:
                    fs = [records(ds, family, model, s, req, key) for s in SEEDS[model][ds]]
                    if any(f.empty for f in fs):
                        continue
                    frames[model] = fs
                    summary = {}
                    for metric in ("spla", "n_open", "open_occ", "occ", "ove"):
                        per_seed = [stat([f], [0], np.arange(len(f)), metric) for f in fs]
                        summary[metric] = {"mean": float(np.mean(per_seed)),
                                           "sd": float(np.std(per_seed, ddof=1)), "per_seed": per_seed}
                    cond = [np.nanmean(f.loc[f.all_hit, "open_occ"]) if f.all_hit.any() else float("nan") for f in fs]
                    summary["open_occ_all_hit"] = {"mean": float(np.nanmean(cond)),
                                                   "n_layouts": [int(f.all_hit.sum()) for f in fs]}
                    summary["open_requested_mean"] = float(np.mean(fs[0]["open_requested"]))
                    block["models"][model] = summary
                small = block["n_partial"] < 20
                for a, b in (("global", "text_baseline"), ("elementwise", "global"), ("elementwise", "text_baseline")):
                    if a in frames and b in frames and not small:
                        block["bootstrap"][f"{a}_minus_{b}"] = {
                            m: bootstrap(frames[a], frames[b], m, args.iterations) for m in ("spla", "open_occ", "occ", "ove")}
                result[f"{ds}/{family}/{key}"] = block
                g = block["models"].get("global", {}); e = block["models"].get("elementwise", {}); t = block["models"].get("text_baseline", {})
                print(f"{ds} {family:9s} {key:9s} n={block['n_partial']:5d}/{n_total} "
                      f"SPLA g/e/t {g.get('spla',{}).get('mean',float('nan')):.3f}/{e.get('spla',{}).get('mean',float('nan')):.3f}/{t.get('spla',{}).get('mean',float('nan')):.3f} "
                      f"openOcc {g.get('open_occ',{}).get('mean',float('nan')):.3f}/{e.get('open_occ',{}).get('mean',float('nan')):.3f}/{t.get('open_occ',{}).get('mean',float('nan')):.3f}", flush=True)
                for k, v in block["bootstrap"].items():
                    print("    ", k, {m: (round(x["diff"], 3), [round(c, 3) for c in x["ci95"]]) for m, x in v.items()}, flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
