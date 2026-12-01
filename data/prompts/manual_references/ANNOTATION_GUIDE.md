# Annotation Guide: Element Counts and Grid Positions Requested by Poster Prompts

---

## 1. Purpose

Each item in this package is a short English instruction ("prompt") that a person
wrote to describe a poster layout for a given background image. A layout consists
of graphic **elements** (text blocks, logos, panels, decorations) placed on the
image.

Your task is to record, **from the prompt text alone**, what the prompt asks for:

1. how many elements of each class the prompt requests, and
2. for each requested element, the cell of a 3x3 grid where the prompt places it,
   or `unspecified` if the prompt gives no absolute position for it.

Your annotation will be used as an independent reference that is compared with
another annotator's work. There are no "correct" answers known to you, and you
are not grading anything. What matters is that you apply the rules below
consistently and that you flag every case where you had to make a judgement
call.

## 2. Package contents

| File | Content |
| --- | --- |
| `ANNOTATION_GUIDE.md` | This guide. |
| `annotation_sheet_pku.csv` | 120 items, IDs `P001`-`P120`. Classes: Text, Logo, Underlay. |
| `annotation_sheet_cgl.csv` | 120 items, IDs `C001`-`C120`. Classes: Text, Logo, Underlay, Embellishment. |
| `annotation_sheets.xlsx` (if present) | The same two sheets as an Excel workbook, one tab per sheet. |
| `images/` | One background image per item, named by item ID (e.g. `images/P001.png`). |
| `ADJUDICATION_PROTOCOL.md` | How the authors will compare and reconcile the annotations (for information only). |

The two sheets use different class lists because the two poster collections were
labelled with different element vocabularies. Annotate each sheet with its own
class list.

## 3. Independence rules (read before starting)

* Do **not** look at, ask for, or try to reconstruct any other annotation of these
  prompts, any automatically extracted counts or positions, any generated layouts,
  any evaluation scores, or the original posters.
* Do **not** open the project's code repository, released data files, preprint or
  manuscript while the annotation is in progress.
* Do **not** discuss the items, the rules or your answers with the other annotator
  or with anyone involved in the project's results until **both** annotation sets
  have been handed in and frozen. If a rule is unclear, write your question in the
  `notes` column of the item (and, if needed, send a question about the *guide* to
  the coordinating author, who may answer only by clarifying the guide for
  everyone, never by telling you how a specific item was annotated before).
* Work alone. Do not use automatic tools (scripts, language models, translation
  services) to fill in the sheet.
* Once you hand in the sheets, do not change them. Any later correction is made in
  a separate, logged adjudication step (see `ADJUDICATION_PROTOCOL.md`).

## 4. What you annotate for each item

For every row in each sheet:

| Column | What to enter |
| --- | --- |
| `<Class>_count` | Number of elements of that class the prompt requests (integer, `0` if none). Never leave blank. |
| `<Class>_cells` | One grid cell name or `unspecified` **per requested element**, separated by `;`. Leave empty when the count is 0. |
| `ambiguous` | `1` if you had to make a judgement call on this item (see Section 8), else `0`. |
| `notes` | Free text. Start with one or more tags from Section 8 when they apply, then explain briefly. |

Do not edit, reorder, add or delete rows, and do not edit the `item_id`,
`image_file` or `prompt` columns.

### Image use

**Annotate from the prompt text only.** The image is provided only so that you can
understand what the prompt refers to (for example, which object should "stay
unobstructed"). You must **not** use the image to add elements, to choose a
position for an element whose position the text does not give, or to change a count
the text states. If the text says "a logo" without a position, the logo's cell is
`unspecified` even if the image has an obvious empty corner.

## 5. Element classes and synonyms

A prompt's nouns are mapped to classes by the **head noun** of the phrase (the noun
that names the thing), not by adjectives (size, colour, style, mood).

### Text (both sheets)

Any block of words placed on the poster: title, headline, heading, subtitle,
subheading, slogan, tagline, caption, body text, description, supporting text,
promotional/offer/price/discount text, benefit/feature/spec text, fine print,
greeting, quote, call to action, "text box", "text field", "text line", "text
block", "copy".

* One named text item = 1 Text element ("title text at top-left" = 1 Text).
* A mass noun without a number ("supporting text", "short descriptive text",
  "promotional text") = 1 Text element.
* Countable units ("two text lines", "three text boxes", "two benefit lines") = one
  Text element per unit.

### Logo (both sheets)

Logo, brand logo, brand mark, brand, emblem, logotype, **and icons** (feature icon,
small icon, warning icon, any named pictogram such as "a leaf icon").

Icons are counted as **Logo** in both sheets, including the CGL sheet, even though
it also has an Embellishment class.

### Underlay (both sheets)

A shape placed behind or around other elements: panel, underlay, banner, ribbon
band, strip, bar, block, box behind text, backing shape, plate, tag shape, frame.

### Embellishment (CGL sheet only)

A purely decorative graphic that does not carry text and is not a backing shape:
decoration, ornament, flourish, confetti, sparkles, scribbles, doodles, decorative
line, "graphic element".

* When a phrase uses a head noun from the Underlay list ("frame panel"), use
  Underlay; when it uses a decoration noun ("frame decoration"), use Embellishment.
* The PKU sheet has no Embellishment class. A decoration requested in a PKU prompt is
  **not counted**; tag the item `[OOV]` and set `ambiguous = 1`.

### Not elements (never counted)

* Image content: products, people, objects, scenery ("keep the bottle
  unobstructed", "two jars at the bottom", "showing two chairs").
* Style and mood words ("bold", "elegant", "pastel", "festive").
* The poster itself ("create a poster").

### Things outside the vocabulary

Anything that is a layout element but fits none of the classes (for example a QR
code, a button, a sticker, a stamp, a photo frame) is handled as follows.

A badge, sticker, tag or button that **contains text** =
1 Text + 1 Underlay at its cell; a QR code or barcode = 1 Logo; anything else that is
outside the vocabulary is not counted. In all of these cases tag `[OOV]`, set
`ambiguous = 1` and describe the phrase in `notes`.

## 6. The 3x3 grid

The canvas (the whole background image) is divided into thirds horizontally and
vertically. Rows are `top`, `middle`, `bottom`; columns are `left`, `center`,
`right`. Cell names are written `row-column`, in lower case, with a hyphen and the
American spelling `center`:

|            | left          | center          | right          |
| ---------- | ------------- | --------------- | -------------- |
| **top**    | `top-left`    | `top-center`    | `top-right`    |
| **middle** | `middle-left` | `middle-center` | `middle-right` |
| **bottom** | `bottom-left` | `bottom-center` | `bottom-right` |

The only other allowed token is `unspecified`.

### Mapping position phrases to cells

* An exact cell name ("at top-left", "in the bottom-center") maps to that cell.
* A phrase that names **one** cell unambiguously maps to it: "upper-left corner" ->
  `top-left`; "lower right" -> `bottom-right`; "in the center" / "centred" /
  "in the middle of the poster" -> `middle-center`; "top center" / "centred at the
  top" -> `top-center`.
* A phrase that gives only a row or only a column ("at
  the top", "along the left side", "in the lower third") -> `unspecified`, tag
  `[PARTIAL]`, `ambiguous = 1`, and copy the phrase into `notes`.
* **Relative positions** ("below the title", "next to the logo", "above the
  product", "beside the panel") are **not** converted to a cell, even if the anchor
  element has a cell. Record `unspecified`, tag `[REL]`, set `ambiguous = 1`, and
  write the relation in `notes` (e.g. `[REL] Logo below title`).
* A position stated relative to the image content ("on the sky", "over the
  table") -> `unspecified`, tag `[REL]`, `ambiguous = 1`.
* An element without any position phrase -> `unspecified`. This alone does **not**
  make the item ambiguous.

## 7. Counting and position rules

**R1. Explicit numbers.** "two text boxes at bottom-right" -> Text 2, cells
`bottom-right; bottom-right`. "a"/"an"/"one"/"single" = 1.

**R2. Implicit counts.** Count every separately named element. "a title and a
subtitle" -> Text 2. "a headline at top-left, a subheading at middle-right and
price text at bottom-right" -> Text 3. Adjectives do not multiply ("large bold
title text" = 1).

**R3. A group with a list of cells.** When a group is followed by a list of cells,
assign one element per listed cell, in order. "three tagline boxes at
top-left, middle-left and bottom-left" -> Text 3, one in each cell. This also
applies to plurals **without** a number: "icons at top-left and middle-left" -> Logo
2; "sparkle decorations at middle-right and bottom-left" -> Embellishment 2. Such
plurals are not ambiguous when the list makes the number clear.

**R4. A group with one cell.** All members of the group share that cell. "two
tagline lines at top-right" -> `top-right; top-right`.

**R5. Plural without number and without a cell list.** ("service icons", "small
caption boxes at bottom-left", "decorations")
Record the minimum plural, **2**, give each element the
single stated cell if there is one (otherwise `unspecified`), tag `[PLURAL]`, set
`ambiguous = 1`.

**R6. Ranges and vague quantities.** ("two or three text lines", "a few icons",
"several decorations", "some text")
A range -> its lower bound, tag `[RANGE]`; a vague
plural ("a few", "several", "some", "multiple" followed by a plural noun) -> 2, tag
`[PLURAL]`. In both cases set `ambiguous = 1`. "some text" with a singular mass noun
-> 1 Text, not ambiguous.

**R7. Elements on, in or inside a panel.** A panel and every element described as
being on, in or inside it are counted separately; the contained elements take the
panel's cell unless they have their own cell.
* "a headline on a navy panel at middle-right" -> Text 1 `middle-right` + Underlay 1
  `middle-right`.
* "a panel at bottom-right holding a headline and two tagline lines" -> Underlay 1
  `bottom-right` + Text 3 `bottom-right; bottom-right; bottom-right`.
* "a brand mark on a round underlay at top-center" -> Logo 1 + Underlay 1, both
  `top-center`.
* "discount text on a tiny panel at middle-left" -> Text 1 + Underlay 1, both
  `middle-left`.

**R8. "Text panel" phrasing.** A panel whose description includes the word *text*
("a narrow text panel at bottom-right", "an upright text panel", "a frosted text
underlay at top-center"), with no separately named text for it, implies the
text it carries.
Count 1 Text + 1 Underlay at the panel's cell for both "text panel" and "text
underlay" phrasings. For "text underlay" phrasing also tag `[PANELTEXT]` and set
`ambiguous = 1`; "text panel" phrasing is not ambiguous.

**R9. A text panel plus text at the same place.** ("a frosted text panel and a
short tagline at top-right")
The named text is the panel's text, so it is counted
once: Text 1 + Underlay 1 at that cell; tag `[PANELTEXT]`, `ambiguous = 1`. If the
named text has a **different** cell from the panel ("a text panel at middle-center,
headline text at top-center"), they are different elements: Text 2 (one per cell) +
Underlay 1.

**R10. Combined icon-and-text items.** An "icon-and-text feature", "icon with
label", or "icon plus caption" is one Logo + one Text at the same cell (subject to
the icon decision in Section 5). "two icon-with-label items at bottom-left
and bottom-right" -> Logo 2 (`bottom-left; bottom-right`) + Text 2 (`bottom-left;
bottom-right`).

**R11. Repeated mentions.** If the same element is mentioned twice ("title text at
top-center ... make the title gold"), count it once.

**R12. Multi-line single elements.** A single element described with a line count
("a two-line headline") is 1 Text.
Tag `[OTHER]` and set `ambiguous = 1`. (Contrast: "two
text lines" names two countable units and is Text 2 by R1.)

**R13. Background panels.** A panel described as the poster background or covering
the whole canvas ("a soft green backdrop panel behind everything", "a full-bleed
colour backdrop"), without a cell.
It is not counted (it is part of the background, not a layout element); tag
`[BACKGROUND]`, `ambiguous = 1`.

**R14. Contradictions.** If the stated number and the number of listed cells differ
("one logo at top-left and top-right"), or two phrases give the same element
different cells:
The count is the larger of the stated number and the
number of listed cells; assign listed cells first and fill any remainder with
`unspecified`; if one element is given two different cells, record the first cell.
Tag `[CONFLICT]`, `ambiguous = 1`, and describe the conflict.

**R15. Negations and exclusions.** "no logo", "without text", "keep the top free"
request nothing; do not count them. "Avoid the top-left" is not a position for any
element.

## 8. Ambiguity flag, tags and notes

Set `ambiguous = 1` whenever a reasonable second reader could record a different
count, class or cell for the item, including every case in Sections 5-7 that says
so. Otherwise `0`. An element that simply has no position (`unspecified`) is not by
itself ambiguous.

Start `notes` with the applicable tags, then a short explanation:

| Tag | Use when |
| --- | --- |
| `[PLURAL]` | Plural or vague quantity without a number (R5, R6). |
| `[RANGE]` | A numeric range (R6). |
| `[REL]` | Relative position, or position relative to image content (Section 6). |
| `[PARTIAL]` | Only a row or only a column is given (Section 6). |
| `[PANELTEXT]` | Unsure whether text and panel are one or two items (R8, R9). |
| `[OOV]` | Element outside the class vocabulary, or a decoration in the PKU sheet (Section 5). |
| `[BACKGROUND]` | Background or full-canvas panel (R13). |
| `[CONFLICT]` | Contradictory counts or cells (R14). |
| `[OTHER]` | Any other judgement call; explain. |

Example: `[REL][PLURAL] logos "near the title"; plural without number, recorded 2.`

## 9. Sheet syntax checklist

* Counts: whole numbers `0, 1, 2, ...`; type `0` rather than leaving a blank.
* Cells: tokens separated by `;` (spaces around `;` are fine). Order does not
  matter. Repeat a cell for several elements in the same cell.
* The number of tokens in `<Class>_cells` must equal `<Class>_count`
  (`unspecified` counts as one token).
* Allowed tokens: the nine cell names in Section 6 and `unspecified`. No other
  spellings ("centre", "mid-left", "top left" are not allowed).
* `ambiguous`: `0` or `1`.
* Save the CSV as UTF-8 CSV with the same column names. If you work in the Excel
  workbook instead, return the workbook; do not fill both.

The authors' validation script rejects a sheet with invalid tokens or with count /
cell-list mismatches; such sheets are returned to you for a syntax-only fix.

## 10. Worked practice examples (invented prompts, not in the package)

These prompts were written for this guide only; none of them is one of the items.
Tables marked "either sheet" omit the Embellishment columns; in the CGL sheet those
items would also get `Embellishment_count = 0` and an empty `Embellishment_cells`.

**Example 1 (either sheet).** "A honey poster with a headline at top-right, two short
tagline lines at middle-right, plus a brand mark at bottom-left."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | top-right; middle-right; middle-right | 1 | bottom-left | 0 | | 0 | |

**Example 2 (either sheet).** "A candle poster with the title on a cream banner at
bottom-center plus a tiny logo, keeping the flame visible."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | bottom-center | 1 | unspecified | 1 | bottom-center | 0 | |

**Example 3 (either sheet).** "A camping poster that has a boxy text panel at top-left
and icons at middle-left and bottom-left."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | top-left | 2 | middle-left; bottom-left | 1 | top-left | 0 | |

**Example 4 (either sheet).** "A juice poster with a headline at top-center, three
icon-with-caption perks at middle-left, middle-center and middle-right, and a logo
just above the title."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | top-center; middle-left; middle-center; middle-right | 4 | middle-left; middle-center; middle-right; unspecified | 0 | | 1 | [REL] logo "just above the title" |

**Example 5, CGL sheet.** "A perfume poster with a headline, a brief scent description at
middle-left, plus a gold decoration at top-right."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | Embellishment_count | Embellishment_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | unspecified; middle-left | 0 | | 0 | | 1 | top-right | 0 | |

**Example 5, if it were in the PKU sheet.** Same Text, Logo and Underlay values; the
decoration is not counted; `ambiguous = 1`; notes `[OOV] gold decoration at
top-right (no Embellishment class)`.

**Example 6 (either sheet).** "An umbrella poster with two or three short text boxes
at top-right."

| Text_count | Text_cells | Logo_count | Logo_cells | Underlay_count | Underlay_cells | ambiguous | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | top-right; top-right | 0 | | 0 | | 1 | [RANGE] "two or three", lower bound |

## 11. Workflow and time estimate

* Read this guide and work through the practice examples: about 30-45 minutes.
* The prompts are single sentences (about 160-175 characters on average) naming
  typically three to five elements. Expect about 45-90 seconds per item, i.e.
  roughly 3-6 hours for all 240 items.
* Work in sessions of at most 90 minutes with breaks. Annotate the sheets in the
  row order given (the order is already randomised). Do not go back to "harmonise"
  earlier answers after seeing later items unless you find a plain slip (typo,
  wrong row); if you do correct an earlier row, add `[OTHER] revised in session N`
  to its notes.
* When finished, run through the checklist in Section 9, then send both sheets to
  the coordinating author together with your name or initials and the dates you
  worked. From that moment the sheets are frozen.
