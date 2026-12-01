# IntentDiT user study

The Flask application runs a blinded pairwise study over rendered posters.
Stimuli and responses are local-only and ignored by Git.

## Stimuli (since 2026-12-01)

`python user_study/build_stimuli.py` (intentdit env) renders the stimuli from the outputs
scored in the manuscript and writes `data/renders/`, `data/failures/`, `data/manifest.json`
and `data/stimuli_provenance.json` (source files with SHA-256, checkpoints, samplers,
selected images, Part B scores):

- quality (30): image-only IntentDiT, reference configuration, PKU, training seed 1,
  inference seed 1, S_L, vs the released LayoutDiT outputs (S_L);
- instruction (30 of the 120 free-form prompts): text-conditioned IntentDiT (gated, scaled),
  training seed 1, inference seed 1, S_C, vs PosterO given the same prompt;
- 3 instructed-response attention checks;
- Part B (25): worst-first failure examples of the same models, not reusing Part A images;
  count mismatch is measured against the adjudicated manual counts.

Every predicted element is drawn, as the free-form evaluator counts them. The app
randomizes trial order per participant and puts IntentDiT on the left in exactly half
of each criterion's trials; attention checks keep their sides. `aggregate_results.py`
skips attention trials and reports how many each participant passed;
`hierarchical_bootstrap.py --min-attention-passes N` applies an exclusion rule, which
should be fixed before data collection.

The July 2026 pilot stimuli are in `data/archive/pilot_2026-07-18_stimuli/` (read-only,
with `SHA256SUMS.txt`); the pilot responses stay in `data/study.sqlite`.

## Prepare stimuli (July 2026 pilot procedure)

Place matching filenames in four protocol-specific folders:

```text
user_study/data/renders/intentdit_image/
user_study/data/renders/layoutdit/
user_study/data/renders/intentdit_text/
user_study/data/renders/textbaseline/
```

`layoutdit/` and `textbaseline/` must contain actual baseline outputs, not renamed
IntentDiT ablations.

```bash
python user_study/build_manifest.py \
  --quality-n 30 --instruction-n 30 \
  --prompts-csv data/prompts/free_form_pku.csv --per-category 5 --seed 42
```

## Consent

Participants first see a participant information sheet and consent form
(`templates/_consent_body.html`). Its study-specific fields come from
`user_study/consent_config.json` (copy `consent_config.example.json` and replace
every `TODO`: contact, ethics approval or exemption, compensation, data sharing,
withdrawal deadline). Until every field is filled the page shows a draft notice and
the study cannot be started. Do not open the study before the ethics review
outcome is known and written into `ethics_statement`.

- Nothing is stored until all four consent statements are checked and the
  participant presses "I agree". Declining stores nothing.
- Each participant row records `consent_version`, `consent_sha256` (hash of the
  exact text shown), `consent_iso` and `consent_items`; the text itself is archived
  once in `data/consent_versions/<sha256>.html`.
- A "Withdraw" link on every trial page deletes the participant's rows. After the
  session, participants can withdraw by sending their participant ID to the contact.
- `/consent/copy` is a printable copy for participants.

## Run

Use a new database file. The app refuses to open `data/study.sqlite`, which holds
the July 2026 pilot responses collected without a consent record.

```bash
export INTENTDIT_USER_STUDY_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export INTENTDIT_USER_STUDY_DB=user_study/data/study_consented.sqlite
python user_study/app.py --host 0.0.0.0 --port 5000
```

Aggregation reads the same `INTENTDIT_USER_STUDY_DB`; for the bootstrap pass
`--database "$INTENTDIT_USER_STUDY_DB"`.

## Aggregate

```bash
python user_study/aggregate_results.py
```

Quality and instruction adherence are separate randomized questions. Descriptive
outputs are written under `experiments/user_study/`. Final inference uses crossed
participant/item bootstraps:

```bash
python user_study/hierarchical_bootstrap.py \
  --criterion quality --method-a intentdit_image --baseline layoutdit \
  --min-participants 20
python user_study/hierarchical_bootstrap.py \
  --criterion instruction --method-a intentdit_text --baseline postero_prompted \
  --min-participants 20
```

Pooled McNemar/binomial tests are invalid for repeated ratings.
