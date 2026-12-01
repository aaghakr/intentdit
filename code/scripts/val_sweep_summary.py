"""Summarize the validation-split evaluation of the image-only lambda2 sweep (MDPI review).

Reads experiments/paper_figures/val_<ds>_vit_<label>_<schedule>_trainseed<S>_inferseed1_* written by
scripts/paper/26_mdpi_val_sweep.sh (existing checkpoints, no retraining) and reports, per dataset,
sampler and model: mean and sample std (ddof=1) over training seeds 1-3 of Occ, Ove, UndS, Uti and
the number of elements; LayoutFID against the annotated VALIDATION layouts (RALF's FIDNetV3 encoders,
ten elements, as compute_ralf_layoutfid.py, with the reference features recomputed from val.csv);
and paired seed x image bootstraps (10,000 replicates, seed 2026) of lambda2 = 0.005 against the
LayoutDiT configuration, lambda2 = 0.05 and lambda2 = 0.

Note: the frozen PosterO placement predictor was trained on our training and validation images, so
the validation placement maps are in-sample predictions of that predictor.

Usage: python code/scripts/val_sweep_summary.py --out experiments/paper_results/revision/mdpi_review/val_sweep_summary.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "experiments/paper_figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_ralf_layoutfid as lf  # noqa: E402

LABELS = ["saliency", "l2_0", "l2_0p005", "l2_0p01", "l2_0p02", "l2_0p05"]
METRICS = ["occ", "ove", "unds", "uti", "n_pred"]


def val_ground_truth(ds: str) -> dict[str, dict]:
    frame = pd.read_csv(ROOT / f"data/dataset/{ds}/split/csv/val.csv")
    mapping = lf.OURS_TO_RALF[ds]
    layouts: dict[str, dict] = {}
    for _, row in frame.iterrows():
        x1, y1, x2, y2 = json.loads(str(row.box_elem).replace("(", "[").replace(")", "]"))
        x1, x2 = sorted((x1 / 513.0, x2 / 513.0))
        y1, y2 = sorted((y1 / 750.0, y2 / 750.0))
        x1, x2, y1, y2 = (min(max(v, 0.0), 1.0) for v in (x1, x2, y1, y2))
        lay = layouts.setdefault(row.poster_path, {"label": [], "center_x": [], "center_y": [], "width": [], "height": []})
        lay["label"].append(mapping[int(row.cls_elem)])
        lay["center_x"].append((x1 + x2) / 2); lay["center_y"].append((y1 + y2) / 2)
        lay["width"].append(x2 - x1); lay["height"].append(y2 - y1)
    return layouts


def run_name(ds, label, sch, seed):
    return f"val_{ds}_vit_{label}_{sch}_trainseed{seed}_inferseed1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ralf-root", default="/home/viplab/Aagha/Archive/layout/RALF")
    ap.add_argument("--iterations", type=int, default=10000)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"note": "validation split; PosterO placement maps are in-sample for val images", "results": {}, "bootstrap": {}}
    for ds in ("pku", "cgl"):
        model = lf.load_encoder(Path(a.ralf_root), ds, device)
        gt = val_ground_truth(ds)
        names = sorted(gt)
        ref = lf.features(model, [gt[n] for n in names], device)
        for sch in ("linear", "cosine"):
            for label in LABELS:
                files = [FIG / f"{run_name(ds, label, sch, s)}_metrics.json" for s in (1, 2, 3)]
                if not all(f.exists() for f in files):
                    continue
                rows = [json.loads(f.read_text()) for f in files]
                res = {}
                for m in METRICS:
                    v = np.array([r[m] for r in rows], dtype=float)
                    res[m] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "per_seed": v.tolist()}
                fids = []
                for s in (1, 2, 3):
                    pred = lf.from_prediction_file(FIG / f"{run_name(ds, label, sch, s)}_test_output.pt", ds)
                    missing = [n for n in names if n not in pred]
                    assert not missing, f"{ds} {label} {sch} s{s}: {len(missing)} images missing"
                    fids.append(lf.frechet(lf.features(model, [pred[n] for n in names], device), ref))
                res["fid"] = {"mean": float(np.mean(fids)), "sd": float(np.std(fids, ddof=1)), "per_seed": fids}
                out["results"][f"{ds}/{sch}/{label}"] = res
                print(ds, sch, label, {k: round(v["mean"], 4) for k, v in res.items()}, flush=True)
            for other in ("saliency", "l2_0p05", "l2_0"):
                A = [str(FIG / f"{run_name(ds, 'l2_0p005', sch, s)}_per_image.csv") for s in (1, 2, 3)]
                B = [str(FIG / f"{run_name(ds, other, sch, s)}_per_image.csv") for s in (1, 2, 3)]
                if not all(Path(p).exists() for p in A + B):
                    continue
                tmp = ROOT / f"experiments/paper_results/revision/mdpi_review/bootstrap/val_{ds}_{sch}_l2_0p005_vs_{other}.json"
                subprocess.run([sys.executable, str(ROOT / "code/scripts/seed_image_bootstrap_two.py"), "--a", *A, "--b", *B,
                                "--metrics", "occ", "ove", "unds", "--iterations", str(a.iterations), "--out", str(tmp)],
                               check=True, stdout=subprocess.DEVNULL)
                out["bootstrap"][f"{ds}/{sch}/l2_0p005_vs_{other}"] = json.loads(tmp.read_text())
                print(ds, sch, "0.005 vs", other, {m: (round(v["diff"], 3), [round(c, 3) for c in v["ci95"]])
                                                   for m, v in out["bootstrap"][f"{ds}/{sch}/l2_0p005_vs_{other}"].items()
                                                   if isinstance(v, dict)}, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
