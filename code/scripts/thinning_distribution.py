"""Exact distributions of Occ and Uti under independent thinning, and their approximations.

Each element of a designer layout is kept independently with probability q = 1 - p.
Pixels are grouped by their cover set S (the set of boxes containing the pixel); with
C_S = 1 - prod_{i in S} (1 - xi_i) the indicator that some box of S survives,

    Y_v = sum_S v_S C_S,   E[Y_v] = sum_S v_S (1 - p^|S|),
    Cov(Y_u, Y_v) = sum_{S,T} u_S v_T (p^|S u T| - p^(|S|+|T|)),

for any pixel weights v (v_S = sum of v over the pixels of cover set S). Utilization is
Y_{1-s} / Z, so its variance is exact. Occlusion is the ratio Y_s / Y_1 (0 for an empty
union). This script computes, per designer test layout and thinning rate,
  * the exact mean and variance of Occ and Uti by enumerating all 2^n survivor sets;
  * the closed-form variance of Uti (check against enumeration);
  * three approximations of E[Occ]: (a) (1 - p^n) Occ(L), the empty-layout effect alone;
    (b) (1 - P0) mu_s / mu_1, the first-order ratio of conditional means;
    (c) the second-order (delta-method) expansion of the conditional mean;
  * the dataset means, compared with the Monte Carlo thinning results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.benchmark_metrics import decode_layout_tensor  # noqa: E402
from utils.util import load_config  # noqa: E402

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = CODE_ROOT.parent


def cover_cells(boxes_px, shape):
    """Return (masks, counts) of the cover-set cells of the given pixel boxes."""
    cover = np.zeros(shape, dtype=np.int64)
    for i, (x1, y1, x2, y2) in enumerate(boxes_px):
        if x2 > x1 and y2 > y1:
            cover[y1:y2, x1:x2] |= (1 << i)
    return cover


def layout_stats(cover, sal, n, rates):
    flat = cover.ravel()
    s = sal.ravel()
    keys, inverse = np.unique(flat, return_inverse=True)
    area = np.bincount(inverse).astype(float)
    sal_sum = np.bincount(inverse, weights=s)
    w_sum = np.bincount(inverse, weights=1.0 - s)
    keep = keys != 0
    keys, area, sal_sum, w_sum = keys[keep], area[keep], sal_sum[keep], w_sum[keep]
    z = float((1.0 - s).sum())
    sizes = np.array([bin(int(k)).count("1") for k in keys])
    # union of two cover sets, for second moments
    union_sizes = np.array([[bin(int(a) | int(b)).count("1") for b in keys] for a in keys]) if len(keys) else np.zeros((0, 0))

    # enumerate survivor sets
    subset_occ, subset_uti, subset_k = [], [], []
    for k in range(n + 1):
        for comb in combinations(range(n), k):
            mask = 0
            for i in comb:
                mask |= (1 << i)
            hit = (keys & mask) != 0
            a = area[hit].sum()
            subset_occ.append(sal_sum[hit].sum() / a if a > 0 else 0.0)
            subset_uti.append(w_sum[hit].sum() / z if z > 0 else 0.0)
            subset_k.append(k)
    subset_occ, subset_uti, subset_k = map(np.asarray, (subset_occ, subset_uti, subset_k))
    occ_full = subset_occ[-1]

    out = {}
    for p in rates:
        q = 1.0 - p
        prob = q ** subset_k * p ** (n - subset_k)
        e_occ = float((prob * subset_occ).sum())
        v_occ = float((prob * subset_occ ** 2).sum() - e_occ ** 2)
        e_uti = float((prob * subset_uti).sum())
        v_uti = float((prob * subset_uti ** 2).sum() - e_uti ** 2)
        # closed-form moments
        surv = 1.0 - p ** sizes
        mu1, mus = float((area * surv).sum()), float((sal_sum * surv).sum())
        cov_kernel = p ** union_sizes - np.outer(p ** sizes, p ** sizes)
        var1 = float(area @ cov_kernel @ area)
        cov_s1 = float(sal_sum @ cov_kernel @ area)
        var_uti_closed = float(w_sum @ cov_kernel @ w_sum) / z ** 2 if z > 0 else 0.0
        p0 = p ** n  # probability that no element survives (all boxes have positive area here)
        nonempty = 1.0 - p0
        if mu1 > 0 and nonempty > 0:
            # conditional moments given a non-empty survivor set (Y = 0 on the empty set)
            m1, ms = mu1 / nonempty, mus / nonempty
            ey11 = (var1 + mu1 ** 2) / nonempty
            eys1 = (cov_s1 + mus * mu1) / nonempty
            cvar1, ccov = ey11 - m1 ** 2, eys1 - ms * m1
            first = ms / m1
            second = first - ccov / m1 ** 2 + ms * cvar1 / m1 ** 3
            approx_a = nonempty * occ_full
            approx_b = nonempty * first
            approx_c = nonempty * second
        else:
            approx_a = approx_b = approx_c = 0.0
        out[str(p)] = {"e_occ": e_occ, "var_occ": v_occ, "e_uti": e_uti, "var_uti": v_uti,
                       "var_uti_closed": var_uti_closed, "occ_empty_only": approx_a,
                       "occ_first_order": approx_b, "occ_second_order": approx_c, "p_empty": p0}
    return occ_full, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("pku", "cgl"), required=True)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--limit", type=int, default=0, help="first N layouts only (0 = all)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    cfg = load_config(str(CODE_ROOT / "configs" / f"{a.dataset}_anno_test.yaml"), path_profile="local")
    payload = torch.load(ROOT / "experiments/paper_results/gt_drop" / a.dataset / "gt_drop00_seed0.pt",
                         map_location="cpu", weights_only=False)
    classes, _, boxes = decode_layout_tensor(payload["test_output"])
    size = (int(cfg.width), int(cfg.height))
    names = payload["img_names"][: a.limit or None]
    acc = {str(p): {} for p in a.rates}
    occ0, max_dev_var = [], 0.0
    for i, name in enumerate(names):
        name = os.path.basename(str(name))
        sal = np.maximum(
            np.asarray(Image.open(os.path.join(cfg.paths.test.sal_dir, name)).convert("L").resize(size), dtype=np.float64),
            np.asarray(Image.open(os.path.join(cfg.paths.test.sal_sub_dir, name)).convert("L").resize(size), dtype=np.float64),
        ) / 255.0
        valid = [j for j, c in enumerate(classes[i]) if c > 0]
        pix = boxes[i][valid].copy()
        pix[:, [0, 2]] *= size[0]
        pix[:, [1, 3]] *= size[1]
        pix = np.rint(pix).astype(int)
        # boxes without area cannot change Occ/Uti but still count as elements for p0
        n = len(valid)
        cover = cover_cells(pix, sal.shape)
        o, stats = layout_stats(cover, sal, n, a.rates)
        occ0.append(o)
        for p, st in stats.items():
            for k, v in st.items():
                acc[p].setdefault(k, []).append(v)
            max_dev_var = max(max_dev_var, abs(st["var_uti"] - st["var_uti_closed"]))
    count = len(names)
    mc = json.loads((ROOT / "experiments/paper_results/gt_drop/gt_drop_summary.json").read_text())
    out = {"dataset": a.dataset, "n_layouts": count, "occ_p0": float(np.mean(occ0)),
           "max_abs_diff_var_uti_closed_vs_enumeration": max_dev_var, "rates": {}}
    for p, st in acc.items():
        means = {k: float(np.mean(v)) for k, v in st.items()}
        # standard deviation of the dataset-mean metric over thinning draws (layouts independent)
        means["sd_mean_occ"] = float(np.sqrt(np.sum(st["var_occ"])) / count)
        means["sd_mean_uti"] = float(np.sqrt(np.sum(st["var_uti"])) / count)
        means["mean_sd_occ_per_layout"] = float(np.mean(np.sqrt(np.maximum(st["var_occ"], 0))))
        out["rates"][p] = means
        print(f"{a.dataset} p={p}: E[Occ] exact {means['e_occ']:.4f} | empty-only {means['occ_empty_only']:.4f} "
              f"| 1st {means['occ_first_order']:.4f} | 2nd {means['occ_second_order']:.4f} | "
              f"E[Uti] {means['e_uti']:.4f} | sd(mean Occ) {means['sd_mean_occ']:.5f} | sd per layout {means['mean_sd_occ_per_layout']:.4f}")
    out["monte_carlo_summary"] = mc.get(a.dataset, mc) if isinstance(mc, dict) else None
    Path(a.output).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
