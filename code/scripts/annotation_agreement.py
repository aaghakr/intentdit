#!/usr/bin/env python3
"""Inter-annotator agreement for the free-form prompt references.

Compares a second annotator's filled blinded sheet(s) with the first annotator's
audit CSVs, before any adjudication.

Inputs
  --sheets        filled annotation_sheet_{pku,cgl}.csv (or .xlsx if openpyxl is
                  installed); columns item_id, prompt, <Class>_count, <Class>_cells,
                  ambiguous, notes.
  --key           private item key (item_id -> dataset, poster_path, text_prompt).
  --reference-dir directory with fixed_parser_audit_{pku,cgl}.csv (first annotator).

The sheet is validated first (class columns, cell names, count == number of cell
tokens including ``unspecified``, ambiguous in {0,1}, prompt text unchanged).
Any validation error aborts the run with a list of problems.

Statistics (per dataset and pooled; on all items and on the first annotator's
retained items, i.e. audit_status != exclude):
  (a) class-count vectors: exact agreement of the whole vector; per class percent
      agreement, Cohen's kappa (unweighted) and linear-weighted kappa;
  (b) class-position pairs: multisets of (class, cell) pairs with specified cells;
      per-prompt F1 = 2|A&B| / (|A|+|B|) (1 when both are empty), its mean
      (macro), pooled micro F1, and the rate of identical multisets.  A
      supplementary variant also treats ``unspecified`` as a cell.
  (c) diagnostic: second annotator's ambiguous flag vs first annotator's exclude.

For the first annotator, elements without a listed position (count larger than
the position list) are treated as ``unspecified``.  Note that the first audit's
``exclude`` rows were not manually corrected, so the retained subset is the
cleaner comparison; both are reported.

Optional outputs
  --write-audit-csv DIR   second annotation in the audit-CSV format read by
                          evaluate_manual_freeform_reference.py
                          (second_annotator_audit_{dataset}.csv).
  --adjudication-log PATH disagreement log template (item, field, A, B, final,
                          decided_by, reason, rule_id).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CELLS = tuple(
    f"{row}-{col}" for row in ("top", "middle", "bottom") for col in ("left", "center", "right")
)
UNSPEC = "unspecified"
CLASSES = {
    "pku": ["Text", "Logo", "Underlay"],
    "cgl": ["Text", "Logo", "Underlay", "Embellishment"],
}
PREFIX = {"P": "pku", "C": "cgl"}


class ValidationError(Exception):
    pass


# --------------------------------------------------------------------------- io
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() == ".xlsx":
        try:
            import openpyxl  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(f"{path}: reading .xlsx needs openpyxl; export the sheet to CSV") from exc
        import pandas as pd

        rows: list[dict[str, str]] = []
        for _, frame in pd.read_excel(path, sheet_name=None, dtype=str).items():
            frame = frame.fillna("")
            rows.extend({str(k): str(v) for k, v in rec.items()} for rec in frame.to_dict("records"))
        return rows
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(handle)]


def load_key(path: Path) -> dict[str, dict[str, str]]:
    key = {}
    for row in read_table(path):
        key[row["item_id"].strip()] = row
    return key


def load_reference(path: Path, dataset: str) -> dict[str, dict[str, Any]]:
    """First annotator's audit CSV -> {poster_path: record}."""
    classes = CLASSES[dataset]
    out = {}
    for row in read_table(path):
        counts = json.loads(row["manual_counts_json"] or "{}")
        positions = json.loads(row["manual_positions_json"] or "{}")
        cells: dict[str, list[str]] = {}
        cnt: dict[str, int] = {}
        for name in classes:
            n = int(counts.get(name, 0) or 0)
            listed = [str(c) for c in positions.get(name, [])]
            if len(listed) > n:
                raise ValidationError(f"{path}: {row['poster_path']} {name} lists more cells than its count")
            cnt[name] = n
            cells[name] = listed + [UNSPEC] * (n - len(listed))
        unknown = (set(counts) | set(positions)) - set(classes)
        if unknown:
            raise ValidationError(f"{path}: {row['poster_path']} has unknown classes {sorted(unknown)}")
        out[row["poster_path"]] = {
            "counts": cnt,
            "cells": cells,
            "status": row["audit_status"].strip().lower(),
            "row": row,
        }
    return out


# ------------------------------------------------------------------- validation
def parse_sheet(rows: list[dict[str, str]], key: dict[str, dict[str, str]], source: str,
                allow_partial: bool) -> dict[str, dict[str, dict[str, Any]]]:
    """Validate sheet rows; return {dataset: {item_id: record}}."""
    errors: list[str] = []
    out: dict[str, dict[str, dict[str, Any]]] = {}
    seen: set[str] = set()
    for line, row in enumerate(rows, start=2):
        item = (row.get("item_id") or "").strip()
        if not item:
            if any((v or "").strip() for v in row.values()):
                errors.append(f"{source}:{line}: missing item_id")
            continue
        where = f"{source}:{line} ({item})"
        if item in seen:
            errors.append(f"{where}: duplicate item_id")
            continue
        seen.add(item)
        if item not in key:
            errors.append(f"{where}: item_id not in key")
            continue
        dataset = key[item]["dataset"]
        if PREFIX.get(item[:1]) != dataset:
            errors.append(f"{where}: item prefix does not match key dataset {dataset}")
        classes = CLASSES[dataset]
        prompt = (row.get("prompt") or "").strip()
        if prompt and prompt != key[item]["text_prompt"].strip():
            errors.append(f"{where}: prompt text differs from the key (row edited or moved?)")
        for other in set(CLASSES["cgl"]) - set(classes):
            for col in (f"{other}_count", f"{other}_cells"):
                if (row.get(col) or "").strip() not in ("", "0"):
                    errors.append(f"{where}: class {other} is not used for {dataset}")
        counts: dict[str, int] = {}
        cells: dict[str, list[str]] = {}
        for name in classes:
            ccol, pcol = f"{name}_count", f"{name}_cells"
            if ccol not in row or pcol not in row:
                errors.append(f"{where}: missing column {ccol} or {pcol}")
                continue
            raw_count = (row[ccol] or "").strip()
            try:
                value = float(raw_count)
                if not value.is_integer() or value < 0:
                    raise ValueError
                n = int(value)
            except ValueError:
                errors.append(f"{where}: {ccol}={raw_count!r} is not a non-negative integer (blank not allowed)")
                continue
            tokens = [t.strip().lower() for t in (row[pcol] or "").replace(",", ";").split(";")]
            tokens = [t for t in tokens if t]
            bad = [t for t in tokens if t not in CELLS and t != UNSPEC]
            if bad:
                errors.append(f"{where}: {pcol} has invalid tokens {bad}")
                continue
            if len(tokens) != n:
                errors.append(f"{where}: {ccol}={n} but {pcol} has {len(tokens)} tokens")
                continue
            counts[name], cells[name] = n, tokens
        amb = (row.get("ambiguous") or "").strip()
        if amb not in {"0", "1", "0.0", "1.0"}:
            errors.append(f"{where}: ambiguous={amb!r} must be 0 or 1")
        if len(counts) == len(classes):
            out.setdefault(dataset, {})[item] = {
                "counts": counts,
                "cells": cells,
                "ambiguous": int(float(amb)) if amb in {"0", "1", "0.0", "1.0"} else None,
                "notes": (row.get("notes") or "").strip(),
            }
    for dataset in sorted({key[i]["dataset"] for i in seen if i in key}):
        expected = {i for i, r in key.items() if r["dataset"] == dataset}
        missing = sorted(expected - seen)
        if missing and not allow_partial:
            errors.append(f"{source}: {len(missing)} {dataset} items missing, e.g. {missing[:5]}")
    if errors:
        raise ValidationError("\n".join(errors))
    return out


# ------------------------------------------------------------------- statistics
def cohen_kappa(a: list[int], b: list[int], weighted: bool = False) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b))
    if len(cats) == 1:
        return None  # undefined: both raters used a single identical category
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1.0 / n
    pa = [sum(obs[i][j] for j in range(k)) for i in range(k)]
    pb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    span = (cats[-1] - cats[0]) or 1

    def w(i: int, j: int) -> float:
        if weighted:
            return 1.0 - abs(cats[i] - cats[j]) / span
        return 1.0 if i == j else 0.0

    po = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    pe = sum(w(i, j) * pa[i] * pb[j] for i in range(k) for j in range(k))
    if math.isclose(pe, 1.0):
        return None
    return round((po - pe) / (1.0 - pe), 10)


def pairs(record: dict[str, Any], include_unspecified: bool) -> Counter:
    out: Counter = Counter()
    for name, cells in record["cells"].items():
        for cell in cells:
            if cell != UNSPEC or include_unspecified:
                out[(name, cell)] += 1
    return out


def stats(items: list[tuple[str, dict, dict]]) -> dict[str, Any]:
    """items: [(item_id, A_record, B_record)]; records carry counts/cells per class.

    Each item uses its own dataset's classes, so pooled PKU+CGL input is allowed:
    per-class statistics use the items that have the class (Embellishment = CGL).
    """
    n = len(items)
    result: dict[str, Any] = {"n_items": n}
    if n == 0:
        return result
    classes: list[str] = []
    for _, a, _ in items:
        classes += [c for c in a["counts"] if c not in classes]
    exact_vec = [a["counts"] == b["counts"] for _, a, b in items]
    per_class = {}
    for c in classes:
        sub = [(a, b) for _, a, b in items if c in a["counts"]]
        av = [a["counts"][c] for a, _ in sub]
        bv = [b["counts"][c] for _, b in sub]
        per_class[c] = {
            "n_items": len(sub),
            "percent_agreement": sum(x == y for x, y in zip(av, bv)) / len(sub),
            "cohen_kappa": cohen_kappa(av, bv),
            "linear_weighted_kappa": cohen_kappa(av, bv, weighted=True),
            "total_A": sum(av),
            "total_B": sum(bv),
            "mean_abs_diff": sum(abs(x - y) for x, y in zip(av, bv)) / len(sub),
        }
    result["counts"] = {
        "exact_vector_agreement": sum(exact_vec) / n,
        "n_exact_vector": int(sum(exact_vec)),
        "per_class": per_class,
        "kappa_note": "unweighted Cohen kappa over observed count values; null = undefined "
                      "(both annotators used one identical category)",
    }
    for label, inc in (("positions", False), ("positions_with_unspecified", True)):
        f1s, inter_sum, size_sum, exact, both_empty, n_a, n_b = [], 0, 0, 0, 0, 0, 0
        for _, a, b in items:
            pa, pb = pairs(a, inc), pairs(b, inc)
            inter = sum((pa & pb).values())
            size = sum(pa.values()) + sum(pb.values())
            if size == 0:
                f1s.append(1.0)
                both_empty += 1
            else:
                f1s.append(2 * inter / size)
            inter_sum += inter
            size_sum += size
            exact += int(pa == pb)
            n_a += sum(pa.values())
            n_b += sum(pb.values())
        result[label] = {
            "macro_f1_per_prompt_mean": sum(f1s) / n,
            "pooled_micro_f1": (2 * inter_sum / size_sum) if size_sum else None,
            "exact_multiset_agreement": exact / n,
            "n_exact": exact,
            "n_both_empty": both_empty,
            "pairs_A": n_a,
            "pairs_B": n_b,
        }
    result["positions"]["definition"] = (
        "multiset of (class, cell) pairs, unspecified excluded; per-prompt F1 = 2|A&B|/(|A|+|B|), "
        "1 if both empty; micro F1 pools the counts over prompts")
    result["positions_with_unspecified"]["definition"] = "as positions, with unspecified counted as a cell"
    return result


def ambiguity_vs_exclusion(items: list[tuple[str, dict, dict]]) -> dict[str, Any]:
    a = [int(r["status"] == "exclude") for _, r, _ in items]
    b = [int(r["ambiguous"] or 0) for _, _, r in items]
    table = Counter(zip(a, b))
    return {
        "table_firstExclude_by_secondAmbiguous": {f"{x}{y}": table.get((x, y), 0) for x in (0, 1) for y in (0, 1)},
        "percent_agreement": (sum(x == y for x, y in zip(a, b)) / len(a)) if a else None,
        "cohen_kappa": cohen_kappa(a, b),
        "note": "diagnostic only: exclusion (first) and ambiguity (second) are related but not identical judgements",
    }


# ------------------------------------------------------------------ outputs
def cells_str(cells: list[str]) -> str:
    return "; ".join(sorted(cells))


def disagreement_rows(dataset: str, items: list[tuple[str, dict, dict]], classes: list[str]) -> list[dict[str, str]]:
    rows = []
    for item, a, b in items:
        for c in classes:
            if a["counts"][c] != b["counts"][c]:
                rows.append({"item_id": item, "dataset": dataset, "field": f"{c}_count",
                             "A_first": str(a["counts"][c]), "B_second": str(b["counts"][c])})
            if Counter(a["cells"][c]) != Counter(b["cells"][c]):
                rows.append({"item_id": item, "dataset": dataset, "field": f"{c}_cells",
                             "A_first": cells_str(a["cells"][c]), "B_second": cells_str(b["cells"][c])})
    for row in rows:
        row.update({"final": "", "decided_by": "", "reason": "", "rule_id": ""})
    return rows


def write_audit_csv(path: Path, dataset: str, second: dict[str, dict], key: dict, reference: dict,
                    exclude_policy: str) -> None:
    classes = CLASSES[dataset]
    by_poster = {key[i]["poster_path"]: (i, r) for i, r in second.items()}
    fields = ["dataset", "poster_path", "text_prompt", "parser_counts_json", "parser_positions_json",
              "audit_status", "manual_counts_json", "manual_positions_json", "notes"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        # Same row order as the first annotator's audit CSV (= prompt CSV order).
        for poster, ref in reference.items():
            if poster not in by_poster:
                raise ValidationError(f"{dataset}: no second annotation for {poster}")
            item, rec = by_poster[poster]
            counts = {c: rec["counts"][c] for c in classes}
            positions = {c: [x for x in rec["cells"][c] if x != UNSPEC] for c in classes}
            positions = {c: v for c, v in positions.items() if v}
            pc = json.loads(ref["row"]["parser_counts_json"] or "{}")
            pp = json.loads(ref["row"]["parser_positions_json"] or "{}")
            same_as_auto = all(int(pc.get(c, 0) or 0) == counts[c] for c in classes) and all(
                Counter(pp.get(c, [])) == Counter(positions.get(c, [])) for c in classes
            )
            if exclude_policy == "ambiguous" and rec["ambiguous"] == 1:
                status = "exclude"
            elif exclude_policy == "first" and ref["status"] == "exclude":
                status = "exclude"
            else:
                status = "accepted" if same_as_auto else "corrected"
            writer.writerow({
                "dataset": dataset,
                "poster_path": poster,
                "text_prompt": ref["row"]["text_prompt"],
                "parser_counts_json": ref["row"]["parser_counts_json"],
                "parser_positions_json": ref["row"]["parser_positions_json"],
                "audit_status": status,
                "manual_counts_json": json.dumps(counts),
                "manual_positions_json": json.dumps(positions),
                "notes": f"second_annotator item_id={item}; ambiguous={rec['ambiguous']}; {rec['notes']}".strip(),
            })


# ------------------------------------------------------------------------ main
def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets", nargs="+", type=Path, required=True)
    ap.add_argument("--key", type=Path, default=root / "mdpi_reviews/annotation_key/item_key.csv")
    ap.add_argument("--reference-dir", type=Path, default=root / "data/prompts/manual_references")
    ap.add_argument("--reference-pattern", default="fixed_parser_audit_{dataset}.csv")
    ap.add_argument("--output", type=Path, required=True, help="agreement JSON (keep outside the package)")
    ap.add_argument("--adjudication-log", type=Path, default=None)
    ap.add_argument("--write-audit-csv", type=Path, default=None, metavar="DIR")
    ap.add_argument("--exclude-policy", choices=("ambiguous", "first", "none"), default="ambiguous",
                    help="audit_status=exclude in --write-audit-csv output: rows the second annotator "
                         "flagged ambiguous (default), rows the first annotator excluded, or none")
    ap.add_argument("--allow-partial", action="store_true", help="do not require all 120 items per dataset")
    ap.add_argument("--label", default="", help="free-text label stored in the JSON (e.g. SOFTWARE TEST)")
    args = ap.parse_args()

    key = load_key(args.key)
    second: dict[str, dict[str, dict]] = {}
    try:
        for sheet in args.sheets:
            for dataset, items in parse_sheet(read_table(sheet), key, str(sheet), args.allow_partial).items():
                overlap = set(second.get(dataset, {})) & set(items)
                if overlap:
                    raise ValidationError(f"{sheet}: items given twice across sheets, e.g. {sorted(overlap)[:5]}")
                second.setdefault(dataset, {}).update(items)
        references = {
            d: load_reference(args.reference_dir / args.reference_pattern.format(dataset=d), d) for d in second
        }
    except ValidationError as exc:
        print("VALIDATION FAILED:\n" + str(exc), file=sys.stderr)
        raise SystemExit(2)

    out: dict[str, Any] = {
        "label": args.label,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "pre-adjudication",
        "inputs": {
            "sheets": {str(p): sha256(p) for p in args.sheets},
            "key": {str(args.key): sha256(args.key)},
            "references": {
                str(args.reference_dir / args.reference_pattern.format(dataset=d)):
                    sha256(args.reference_dir / args.reference_pattern.format(dataset=d)) for d in second
            },
        },
        "datasets": {},
    }
    pooled: dict[str, list] = {"all": [], "retained": []}
    log_rows: list[dict[str, str]] = []
    for dataset, items in sorted(second.items()):
        classes = CLASSES[dataset]
        ref = references[dataset]
        triples = []
        for item, rec in sorted(items.items()):
            poster = key[item]["poster_path"]
            if poster not in ref:
                print(f"VALIDATION FAILED: {item} -> {poster} not in reference", file=sys.stderr)
                raise SystemExit(2)
            triples.append((item, ref[poster], rec))
        retained = [t for t in triples if t[1]["status"] != "exclude"]
        unamb = [t for t in triples if t[2]["ambiguous"] == 0]
        out["datasets"][dataset] = {
            "classes": classes,
            "all": stats(triples),
            "retained_by_first_annotator": stats(retained),
            "second_not_ambiguous": stats(unamb),
            "second_ambiguous_vs_first_exclude": ambiguity_vs_exclusion(triples),
            "n_second_ambiguous": sum(int(t[2]["ambiguous"] or 0) for t in triples),
        }
        pooled["all"] += [(f"{dataset}:{i}", a, b) for i, a, b in triples]
        pooled["retained"] += [(f"{dataset}:{i}", a, b) for i, a, b in retained]
        log_rows += disagreement_rows(dataset, triples, classes)
        if args.write_audit_csv:
            args.write_audit_csv.mkdir(parents=True, exist_ok=True)
            write_audit_csv(args.write_audit_csv / f"second_annotator_audit_{dataset}.csv", dataset, items, key,
                            ref, args.exclude_policy)

    if len(second) > 1:
        out["pooled"] = {
            "all": stats(pooled["all"]),
            "retained_by_first_annotator": stats(pooled["retained"]),
            "second_ambiguous_vs_first_exclude": ambiguity_vs_exclusion(pooled["all"]),
        }

    out["caveats"] = [
        "A = first annotator (audit CSV), B = second annotator (blinded sheet).",
        "Rows the first audit marked 'exclude' were not manually corrected; see 'retained_by_first_annotator'.",
        "Computed before adjudication; do not overwrite this file after adjudication starts.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.output}")
    if args.adjudication_log:
        fields = ["item_id", "dataset", "field", "A_first", "B_second", "final", "decided_by", "reason", "rule_id"]
        with args.adjudication_log.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(log_rows)
        print(f"Wrote {args.adjudication_log} ({len(log_rows)} disagreeing fields)")

    def brief(s: dict[str, Any]) -> str:
        return (f"n={s['n_items']} exact_vec={s['counts']['exact_vector_agreement']:.3f} "
                f"pos_microF1={s['positions']['pooled_micro_f1']} pos_exact={s['positions']['exact_multiset_agreement']:.3f}")
    for d, block in out["datasets"].items():
        print(f"{d} all: {brief(block['all'])}")
        print(f"{d} retained: {brief(block['retained_by_first_annotator'])}")
    if "pooled" in out:
        print(f"pooled all: {brief(out['pooled']['all'])}")


if __name__ == "__main__":
    main()
