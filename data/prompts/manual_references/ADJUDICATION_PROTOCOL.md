# Adjudication Protocol for the Second Annotation (for the authors)

This protocol fixes, before any second-annotation data exist, how the two reference
annotations of the 240 free-form prompts (120 per collection) are frozen, compared
and reconciled, and what must happen to the reported results if a reference changes.
It is included in the package for transparency; the annotator does not need to act
on it.

## 1. Roles

* **Annotator A**: the first annotator, who produced the existing reference counts
  and positions.
* **Annotator B**: the second annotator, who works only from this package and has
  no access to A's labels, automatically extracted counts/positions, generated
  layouts or scores.
* **Arbiter C**: an author who is neither A nor B. C breaks ties and keeps the
  adjudication log. C must not change any label alone without logging it.
* **Coordinator**: the author who sends the package and receives the sheets (may
  be C). The coordinator answers questions about the guide only by issuing a
  clarification to the guide, logged with its date, never by discussing specific
  items.

## 2. Before annotation starts

1. Resolve every `AUTHOR DECISION` item in `ANNOTATION_GUIDE.md`, remove the draft
   box and markers, and record the SHA-256 of the final guide and of the package
   zip in the private key folder.
2. Record the git commit and SHA-256 of A's reference files (they are kept
   unchanged; see Section 3).
3. Send B the package zip (it contains no key, no labels of A, no automatic
   parses, no generated layouts and no scores). Record the date.

## 3. Freezing both annotation sets

* **A's set** is the existing pair of reference files at the recorded commit. It
  is not edited at any point of this procedure. Adjudicated references are written
  to new files.
* **B's set**: on receipt, the coordinator stores B's returned sheets unchanged in a
  dated folder inside the private key folder, computes their SHA-256 and makes the
  copies read-only. B does not edit the sheets after handing them in.
* **Syntax-only corrections.** The authors' validation script checks class names,
  cell names and that each count equals its number of cell tokens. If it reports an
  error, the error messages (not A's labels) go back to B, who fixes the syntax in
  their own sheet. Both the original and the corrected sheet are kept, and every
  changed cell is logged. Content changes are not allowed at this step.
* No discussion between A and B about any item happens until both sets are frozen.

## 4. Agreement, computed before any adjudication

Run, once both sets are frozen:

```
python code/scripts/annotation_agreement.py \
  --sheets <frozen B sheets> \
  --key mdpi_reviews/annotation_key/item_key.csv \
  --output mdpi_reviews/annotation_key/agreement_pre_adjudication.json \
  --adjudication-log mdpi_reviews/annotation_key/adjudication_log.csv \
  --write-audit-csv mdpi_reviews/annotation_key/second_annotator_references
```

The JSON stores the SHA-256 of every input and is never overwritten after
adjudication starts. It reports, per collection and pooled:

**(a) Class-count vectors**
* Exact agreement of the whole count vector (share of prompts for which A and B
  give identical counts for every class).
* Per class: percent agreement and Cohen's kappa (unweighted, categories = the
  observed count values); linear-weighted kappa is given as a supplement. Kappa is
  reported as undefined when both annotators used one identical value only.

**(b) Class-position pairs**
* Each annotation of a prompt is a multiset of (class, cell) pairs; elements
  marked `unspecified` are left out (as in the position metric used for the
  results).
* Per prompt: F1 = 2|A ∩ B| / (|A| + |B|) with multiset intersection; F1 = 1 when
  both multisets are empty. Reported as the mean over prompts and as a pooled
  (micro) F1 that sums intersections and sizes over prompts.
* Exact agreement rate: share of prompts with identical multisets.
* Supplement: the same with `unspecified` treated as a cell.

**Subsets.** All prompts, and the prompts A retained (A's references for the rows A
marked as excluded were not manually corrected, so the retained subset is the
cleaner comparison). Both are reported; neither is chosen after seeing results. A
diagnostic cross-tabulation of B's `ambiguous` flag against A's exclusion is also
reported.

These pre-adjudication numbers are the ones quoted as inter-annotator agreement.

## 5. Adjudication

1. The script writes one row per disagreeing field (`<Class>_count` or
   `<Class>_cells`) to the adjudication log with columns `item_id, dataset, field,
   A_first, B_second, final, decided_by, reason, rule_id`.
2. A and B discuss each disagreement, item by item, with the prompt text in front
   of them and the guide as the authority. If they agree, they enter the final
   value and the reason. If they do not agree, C decides and enters the decision
   with the reason. `decided_by` is `A+B` or `C`.
3. **Every** decision is logged, including decisions to keep A's or B's value.
   Nothing is changed outside the log.
4. **Gaps in the guide.** If a disagreement comes from a case the guide does not
   settle, C writes an explicit rule (rule id `R-ADJ-nn`, wording, date) in a rules
   addendum. The rule is then applied to **all** 240 prompts, not only to the
   disputed one: every prompt it affects is listed in the log with that `rule_id`,
   even where A and B originally agreed.
5. The log, the rules addendum and the pre-adjudication JSON are archived together
   with both frozen sets.

## 6. Adjudicated references and rescoring

* The adjudicated references are written as new reference files in the same
  format as A's files (new file names, e.g. with an `_adjudicated` suffix); A's
  and B's frozen sets remain unchanged.
* If adjudication changes **any** reference value, **all** compared methods (every
  method, every training seed and every ablation row whose free-form results use
  these references) are rescored against the same adjudicated references with
  `code/scripts/evaluate_manual_freeform_reference.py --audit-csv <adjudicated
  file>` (and the paper scripts that call it), including the paired bootstrap
  intervals.
* All free-form tables, the numbers quoted in the text and the response to the
  reviewers are updated consistently from the rescored outputs. No table may mix
  results scored against different references.
* State in the paper: that a second, independent annotator was blinded to the
  first references; the pre-adjudication agreement statistics with N; how many
  fields were changed by adjudication; and whether the conclusions changed.
  Optionally, also report results scored against B's references alone
  (`--write-audit-csv` output) as a sensitivity analysis.
