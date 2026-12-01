"""
Build the user-study stimuli from the outputs scored in the manuscript (MDPI revision).

Part A
    quality      image-only IntentDiT (reference configuration, PKU, training seed 1,
                 inference seed 1, sampler S_L) vs the released LayoutDiT outputs (S_L),
                 i.e. the pair of the matched comparison (Table tab:matched).
    instruction  text-conditioned IntentDiT (gated, scaled placement loss; PKU free-form
                 prompts, training seed 1, inference seed 1, sampler S_C) vs PosterO given
                 the same prompt (the pair of Table tab:freeform, "instruction" rows).
    attention    instructed-response checks ("click Option B"); excluded from analysis.
Part B
    failure exemplars of the same reported models: subject occlusion, illegible text,
    element overlap and underlay misalignment from the image-only model; count mismatch
    from the text-conditioned model against the adjudicated manual counts.

Layouts are drawn with code/utils/visualize.draw_box (the drawing used for the July 2026
pilot) at native PKU resolution. Every predicted element is drawn, including boxes under
0.1% of the image that the image-only metrics drop; this matches the free-form evaluator,
which counts them.
The left/right side and the trial order are randomized per participant by app.py; the
manifest stores IntentDiT on the left only as a convention.

Writes <out>/renders/<method>/<image>.png, <out>/failures/<category>/*.png,
<out>/manifest.json and <out>/stimuli_provenance.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "user_study"))

from utils.util import box_cxcywh_to_xyxy  # noqa: E402
from utils.metric import CLASS_INDEX_TO_NAME  # noqa: E402
from utils.visualize import draw_box  # noqa: E402
import export_real_failures as erf  # noqa: E402

PF = ROOT / "experiments/paper_figures"
DEFAULTS = {
    "intentdit_image": PF / "rev_pku_vit_both_linear_trainseed1_inferseed1_test_output.pt",
    "layoutdit": ROOT / "other_baselines/layoutidit/pku_anno_uncond_test_output.pt",
    "intentdit_text": PF / "rev_prompt_pku_vit_both_text_gated_scaled_freeform_trainseed1_inferseed1_test_output.pt",
    "postero_prompted": ROOT / "other_baselines/standardized/postero_prompted_pku_freeform_subset.pt",
}
INP_DIR = ROOT / "data/dataset/pku/split/test_anno/inpaint"
W, H = 513, 750
ATTENTION = [  # (expected button, text shown)
    ("right", "Attention check: for this trial, please click “Option B is better”."),
    ("left", "Attention check: for this trial, please click “Option A is better”."),
    ("tie", "Attention check: for this trial, please click “Tie”."),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    d = torch.load(path, map_location="cpu")
    names = [str(n) for n in d["img_names"]]
    out = d["test_output"].float()
    assert out.shape[0] == len(names) and out.shape[2] == 5, path
    meta = {k: d[k] for k in ("protocol", "training_checkpoint", "inference_seed", "ddim_steps",
                              "ddim_schedule", "source", "selection", "class_mapping") if k in d}
    return {n: i for i, n in enumerate(names)}, out, meta


def render(out: torch.Tensor, idx: int, name: str, dest: Path) -> int:
    cls, box = out[idx:idx + 1, :, :1].clone(), out[idx:idx + 1, :, 1:].clone()
    box = torch.clamp(box_cxcywh_to_xyxy(box), 0, 1)
    cls = cls[0, :, 0]
    box = box[0]
    box[:, ::2] *= W
    box[:, 1::2] *= H
    box = box.round().int().numpy()
    img = Image.open(INP_DIR / name).convert("RGB").resize((W, H))
    drawn = draw_box(img, zip(cls.numpy(), box), 4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    drawn.save(dest, format="PNG", optimize=True)
    return int((cls > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "user_study/data"))
    ap.add_argument("--quality-n", type=int, default=30)
    ap.add_argument("--instruction-n", type=int, default=30)
    ap.add_argument("--per-category", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--prompts-csv", default=str(ROOT / "data/prompts/free_form_pku.csv"))
    ap.add_argument("--reference-csv",
                    default=str(ROOT / "data/prompts/manual_references/fixed_parser_audit_pku_adjudicated.csv"))
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", default=str(v))
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("renders", "failures"):
        if (out / sub).exists() and any((out / sub).rglob("*.png")):
            raise SystemExit(f"{out / sub} is not empty; archive the previous stimuli first.")
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out / 'manifest.json'} exists; archive the previous stimuli first.")

    src = {k: Path(getattr(args, k)) for k in DEFAULTS}
    data = {k: load(p) for k, p in src.items()}
    prompts = {str(r.poster_path): str(r.text_prompt) for r in pd.read_csv(args.prompts_csv).itertuples()}
    rng = random.Random(args.seed)

    # Part A: quality pairs from the 1000 PKU test images, instruction pairs from the 120 prompts.
    q_pool = sorted(set(data["intentdit_image"][0]) & set(data["layoutdit"][0]))
    i_pool = sorted(set(data["intentdit_text"][0]) & set(data["postero_prompted"][0]) & set(prompts))
    assert len(q_pool) == 1000 and len(i_pool) == 120, (len(q_pool), len(i_pool))
    q_sel = rng.sample(q_pool, args.quality_n)
    i_sel = rng.sample(i_pool, args.instruction_n)
    att_pool = [n for n in q_pool if n not in set(q_sel) | set(i_sel)]
    att_sel = rng.sample(att_pool, len(ATTENTION))

    part_a, n_elems = [], {}
    for crit, a, b, names in (("quality", "intentdit_image", "layoutdit", q_sel),
                              ("instruction", "intentdit_text", "postero_prompted", i_sel)):
        for n in names:
            for m in (a, b):
                n_elems[f"{m}/{n}"] = render(data[m][1], data[m][0][n], n, out / "renders" / m / n)
            part_a.append({"image_id": n, "criterion": crit, "prompt": prompts.get(n, "") if crit == "instruction" else "",
                           "left_method": a, "right_method": b,
                           "left_render": f"{a}/{n}", "right_render": f"{b}/{n}"})
    for (expected, text), n in zip(ATTENTION, att_sel):
        for m in ("intentdit_image", "layoutdit"):
            render(data[m][1], data[m][0][n], n, out / "renders" / m / n)
        part_a.append({"image_id": n, "criterion": "attention", "prompt": text, "expected": expected,
                       "left_method": "intentdit_image", "right_method": "layoutdit",
                       "left_render": f"intentdit_image/{n}", "right_render": f"layoutdit/{n}"})

    # Part B: worst-first per category, excluding the Part A images, no image used twice.
    used = set(q_sel) | set(i_sel) | set(att_sel)
    cfg = erf._load_cfg(ROOT / "code/configs/pku_v2_anno_test.yaml", str(ROOT / "data/dataset/pku/split"))
    names_img = [n for n in sorted(data["intentdit_image"][0]) if n not in used]
    idx_img = [data["intentdit_image"][0][n] for n in names_img]
    clses, boxes_px = erf._prepare_outputs(data["intentdit_image"][1][idx_img], cfg)
    scores = erf._score_table(names_img, clses, boxes_px, cfg, None)
    ref = pd.read_csv(args.reference_csv)
    ref_counts = {str(r.poster_path): json.loads(r.manual_counts_json) for r in ref.itertuples()}
    t_map, t_out, _ = data["intentdit_text"]
    cnt = []
    for n in sorted(t_map):
        if n in used or n not in ref_counts:
            continue
        row = t_out[t_map[n], :, 0].numpy().astype(int)  # counted as the free-form evaluator does
        pred = {CLASS_INDEX_TO_NAME[k]: int((row == k).sum()) for k in CLASS_INDEX_TO_NAME}
        want = ref_counts[n]
        cnt.append((n, float(sum(abs(int(want.get(k, 0)) - pred.get(k, 0))
                                 for k in set(want) | set(pred)))))
    scores["count_mismatch"] = cnt

    part_b, picked_b, taken = [], {}, set(used)
    for cat in erf.FAILURE_CATEGORIES:
        sel = erf._pick_top(scores[cat], args.per_category, taken, high_is_worse=True)
        sc = dict(scores[cat])
        m = "intentdit_text" if cat == "count_mismatch" else "intentdit_image"
        picked_b[cat] = []
        for j, n in enumerate(sel, 1):
            fname = f"{cat}_{j:02d}.png"
            render(data[m][1], data[m][0][n], n, out / "failures" / cat / fname)
            part_b.append({"category": cat, "example_id": fname, "render": f"failures/{cat}/{fname}"})
            picked_b[cat].append({"file": fname, "poster": n, "model": m, "score": sc[n],
                                  "prompt": prompts.get(n, "") if m == "intentdit_text" else ""})

    manifest = {"version": "2026-12-01 reported-model stimuli", "part_a": part_a, "part_b": part_b}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    prov = {
        "built_by": "user_study/build_stimuli.py", "seed": args.seed,
        "sources": {k: {"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                        "sha256": sha256(p), **{kk: vv for kk, vv in data[k][2].items()}}
                    for k, p in src.items()},
        "prompts_csv": args.prompts_csv, "reference_csv": args.reference_csv,
        "quality_images": q_sel, "instruction_images": i_sel, "attention_images": att_sel,
        "part_b": picked_b, "elements_drawn": n_elems,
        "count_mismatch_definition": "sum over classes of |adjudicated manual count - predicted count|",
        "other_categories": "export_real_failures.py signals on the image-only model, worst first",
    }
    (out / "stimuli_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False))
    print(f"Part A: {len(part_a)} ({args.quality_n} quality, {args.instruction_n} instruction, "
          f"{len(ATTENTION)} attention); Part B: {len(part_b)}")


if __name__ == "__main__":
    main()
