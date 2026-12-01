"""LaTeX rows of the validation-split placement-weight table (MDPI review) from val_sweep_summary.json.

Usage: python code/scripts/val_sweep_table.py [--check main.tex]
With --check, compares the generated rows with the rows of tab:valsweep in main.tex.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
J = ROOT / "experiments/paper_results/revision/mdpi_review/val_sweep_summary.json"
NAMES = {"saliency": "LayoutDiT config. & --", "l2_0": "IntentDiT & 0", "l2_0p005": "IntentDiT & 0.005",
         "l2_0p01": "IntentDiT & 0.01", "l2_0p02": "IntentDiT & 0.02", "l2_0p05": "IntentDiT & 0.05"}
COLS = (("occ", 3), ("ove", 3), ("unds", 3), ("uti", 3), ("n_pred", 2), ("fid", 1))


def sd(v, dg):
    s = f"{v:.{dg}f}"
    return s[1:] if s.startswith("0.") else s


def rows():
    R = json.loads(J.read_text())["results"]
    out = []
    for ds in ("pku", "cgl"):
        for sch, mac in (("linear", r"\SL"), ("cosine", r"\SC")):
            for lab, name in NAMES.items():
                r = R[f"{ds}/{sch}/{lab}"]
                cells = " & ".join(rf"\ms{{{r[m]['mean']:.{dg}f}}}{{{sd(r[m]['sd'], dg)}}}" for m, dg in COLS)
                out.append(rf"{ds.upper()} & ${{{mac}}}$ & {name} & {cells} \\")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check")
    a = ap.parse_args()
    gen = rows()
    if not a.check:
        print("\n".join(gen))
        return
    tex = Path(a.check).read_text()
    body = tex.split(r"\label{tab:valsweep}")[1].split(r"\bottomrule")[0]
    have = [l.strip() for l in body.splitlines() if l.strip().startswith(("PKU &", "CGL &"))]
    bad = [(g, h) for g, h in zip(gen, have) if g != h]
    print(f"audited rows: {len(gen)} (in tex: {len(have)}); problems: {len(bad) + abs(len(gen) - len(have))}")
    for g, h in bad:
        print("MISMATCH\n ", g, "\n ", h)


if __name__ == "__main__":
    main()
