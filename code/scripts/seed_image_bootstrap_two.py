"""Paired seed x image bootstrap for two multi-seed methods (MDPI review round).

Method A and method B each give one per-image CSV per training seed; the i-th files of A and
B are paired (same seed index). Each replicate resamples seed pairs with replacement and test
images with replacement (the same images for both methods), and records the difference
A - B of the metric averaged over the resampled seeds and images. SPLA is the request-weighted
ratio sum(spla_matched) / sum(spla_requested), as in the evaluator; other metrics are image
means (NaN images are skipped). Reports the point estimate and the 95% percentile interval.

Usage:
    python code/scripts/seed_image_bootstrap_two.py --a A_s1.csv A_s2.csv A_s3.csv \
        --b B_s1.csv B_s2.csv B_s3.csv --metrics spla occ exact_count_match --out result.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RATIO = {"spla": ("spla_matched", "spla_requested")}


def load(paths, images=None):
    frames = [pd.read_csv(p).set_index("image") for p in paths]
    common = set.intersection(*(set(f.index) for f in frames))
    if images is not None:
        common &= images
    return frames, common


def stat(frames, seeds, idx, metric):
    vals = []
    for s in seeds:
        f = frames[s]
        if metric in RATIO:
            num, den = RATIO[metric]
            d = f[den].to_numpy()[idx]
            vals.append(np.nansum(f[num].to_numpy()[idx]) / max(np.nansum(d), 1e-12))
        else:
            vals.append(np.nanmean(f[metric].to_numpy()[idx]))
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="+", default=["spla", "occ", "exact_count_match"])
    ap.add_argument("--iterations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert len(args.a) == len(args.b), "methods need the same number of seeds"
    fa, ca = load(args.a)
    fb, cb = load(args.b)
    images = sorted(ca & cb)
    fa = [f.loc[images] for f in fa]
    fb = [f.loc[images] for f in fb]
    rng = np.random.default_rng(args.seed)
    n_seeds, n_img = len(fa), len(images)
    all_seeds, all_idx = list(range(n_seeds)), np.arange(n_img)
    out = {"n_images": n_img, "n_seed_pairs": n_seeds}
    for metric in args.metrics:
        needed = RATIO.get(metric, (metric,))
        if not all(c in f.columns for f in fa + fb for c in needed):
            print(f"{metric}: not available in every file, skipped")
            continue
        point = stat(fa, all_seeds, all_idx, metric) - stat(fb, all_seeds, all_idx, metric)
        diffs = np.empty(args.iterations)
        for it in range(args.iterations):
            seeds = rng.integers(0, n_seeds, n_seeds)
            idx = rng.integers(0, n_img, n_img)
            diffs[it] = stat(fa, seeds, idx, metric) - stat(fb, seeds, idx, metric)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out[metric] = {"diff": point, "ci95": [float(lo), float(hi)]}
        print(f"{metric}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
