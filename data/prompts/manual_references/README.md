# Manual references of the free-form prompts

Requested element counts and grid cells for the 120 free-form prompts per dataset
(`data/prompts/free_form_{pku,cgl}.csv`), read from the prompt text by people.

| File | Contents |
|---|---|
| `fixed_parser_audit_{pku,cgl}.csv` | First annotation (annotator A): the rule-based parser's reading, checked and corrected by hand. Unchanged since its first release. |
| `second_annotation_{pku,cgl}.csv` | Second annotation (annotator B), made independently from the prompt text with `ANNOTATION_GUIDE.md`, without access to A's labels, parser output, generated layouts or scores. Same columns as A's files. |
| `adjudication_log.csv` | Every field on which A and B disagreed (15 prompts, 32 fields), with both values, the final value, who decided it and why. |
| `fixed_parser_audit_{pku,cgl}_adjudicated.csv` | Adjudicated references used for all free-form results of the revised manuscript. A's files with the adjudicated values; `audit_status` keeps A's original flag, and a note marks each changed row (7 PKU, 8 CGL). |
| `ANNOTATION_GUIDE.md` | The guide given to annotator B. |
| `ADJUDICATION_PROTOCOL.md` | The protocol, fixed before the second annotation, for freezing, comparing and reconciling the two annotations. |

Before adjudication the two annotations gave identical count vectors on 225 of the 240
prompts. An author who was neither annotator decided each disagreement following the
guide; the adjudicated references equal the second annotation on all 240 prompts.
`code/scripts/annotation_agreement.py` computes the agreement, and
`code/scripts/rescore_adjudicated.py` rescores the saved predictions against the
adjudicated references. The gold element-list prompts built from them are
`data/prompts/free_form_{pku,cgl}_gold_adjudicated.csv`.
