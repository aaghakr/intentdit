#!/usr/bin/env python3
"""Re-score every manual-reference free-form result against the adjudicated references.

Replays the 49 evaluate_manual_freeform_reference.py invocations listed in
rescore_adjudicated_specs.json (recovered from the queue scripts and session logs; a replay
against the original references reproduced all 49 directories exactly) with
--audit-csv data/prompts/manual_references/fixed_parser_audit_<ds>_adjudicated.csv, writing to
experiments/paper_results/adjudicated/<same relative path>. The original directories are untouched.

Gold-element-list runs use the re-inferred *_goldadj_* outputs (prompts rebuilt from the
adjudicated references): prediction prefix *_gold -> *_goldadj, baseline postero_prompted_gold ->
postero_prompted_goldadj.

Usage: python code/scripts/rescore_adjudicated.py [--only-gold | --skip-gold] [--dataset pku|cgl] [--jobs N]
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/paper_results/adjudicated"


def command(s):
    ds, base, pre = s["ds"], s["base"], s["pre"]
    gold = base.endswith("_gold") or pre.endswith("_gold")
    if gold:
        pre = pre[: -len("_gold")] + "_goldadj" if pre.endswith("_gold") else pre
        base = base[: -len("_gold")] + "_goldadj" if base.endswith("_gold") else base
    if base == "IVC":
        bl = ["--baseline-predictions", f"other_baselines/standardized/postero_{ds}_freeform_subset.pt"]
    else:
        bl = ["--baseline-predictions", f"other_baselines/standardized/{base}_{ds}_freeform_subset.pt",
              "--baseline-per-image", f"experiments/paper_figures/rev_{base}_{ds}_freeform_per_image.csv"]
    out = OUT / s["out"]
    return gold, out, [sys.executable, "code/scripts/evaluate_manual_freeform_reference.py", "--dataset", ds,
                       "--audit-csv", f"data/prompts/manual_references/fixed_parser_audit_{ds}_adjudicated.csv",
                       "--metric-dir", "experiments/paper_figures", *bl, "--prediction-prefix", pre,
                       "--seeds", *map(str, s["seeds"]), "--inference-seed", "1", "--output-dir", str(out)]


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--only-gold", action="store_true")
    g.add_argument("--skip-gold", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dataset", choices=("pku", "cgl"))
    a = ap.parse_args()
    specs = json.loads((Path(__file__).with_name("rescore_adjudicated_specs.json")).read_text())
    todo = []
    for s in specs:
        gold, out, cmd = command(s)
        if (a.only_gold and not gold) or (a.skip_gold and gold) or (a.dataset and s["ds"] != a.dataset):
            continue
        todo.append((s["out"], out, cmd))

    def run(t):
        name, out, cmd = t
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (out / "rescore_command.txt").write_text(" ".join(cmd) + "\n")
        return name, r.returncode, r.stderr[-400:]

    fails = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, rc, err in ex.map(run, todo):
            print(("OK  " if rc == 0 else "FAIL"), name, "" if rc == 0 else err)
            fails += rc != 0
    print(f"{len(todo) - fails}/{len(todo)} directories rescored into {OUT}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
