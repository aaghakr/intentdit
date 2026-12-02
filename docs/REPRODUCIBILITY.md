# Reproducibility protocol

## Run matrix

The reported results come from two sets of training runs. Each run trains one
model for 500 epochs with one training seed. Reported comparisons use
inference seed 1 and 100 DDIM steps (the variance analysis adds further
inference seeds of one model), and tables report the mean and the sample
standard deviation over training seeds.

### Revision runs (`rev_*`, used in the revised manuscript)

Trained by `scripts/paper/20_revision_runs.sh` and
`scripts/paper/23_mdpi_review_runs.sh` (review-round variants). There are 95
training runs: 93 completed and 2 failed attempts.

- **PKU:** 20 variants, training seeds 1, 2 and 3 (60 runs).
- **CGL, image-only models and the LayoutDiT configuration with the text
  interface:** 6 variants, training seeds 1, 2 and 3 (18 runs).
- **CGL, text-conditioned IntentDiT models:** 5 variants (ungated, gated,
  gated and scaled, without placement loss, element-wise), training seeds
  **1, 3 and 4** (15 runs), plus the 2 failed attempts below.

**Why CGL seed 2 was replaced.** The CGL text-conditioned model with the
ungated placement loss and training seed 2 never left the initial plateau: its
loss stayed at 1.05 for all 500 epochs. A second attempt with the same seed
reproduced the per-epoch losses of the first exactly (training is deterministic
for a fixed seed) and was stopped during its third epoch. Seed 2 was replaced by
seed 4, and all CGL text-conditioned IntentDiT models use seeds 1, 3 and 4 so
that their comparisons stay paired. Comparisons of these models with CGL models
trained with seeds 1–3 share images and inference seed but not training seed.
These two attempts are the only failed or abandoned training runs of the
revision; three further runs were killed by the host's out-of-memory killer and
rerun unchanged from the start. The manuscript's appendix on the stalled run
gives the diagnosis.

Inference-only experiments on these checkpoints (no training) are in
`24_mdpi_inference_baselines.sh` (inference-time projection, partial prompts),
`25_mdpi_spla_rescore.sh` (spatial metrics for partial-prompt families),
`26_mdpi_val_sweep.sh` (placement-weight sweep on the validation split),
`21_postero_gold.sh`, `27_postero_gold_adjudicated.sh` and
`28_gold_adjudicated_intentdit.sh` (gold element lists, original and adjudicated
references). Results on the free-form prompts are scored against the adjudicated
manual references (`code/scripts/rescore_adjudicated.py`).

### Original matrix (`ivc_*`, stages 02–06)

The original matrix of 78 training runs, used before the revision, trains
independent seeds 1, 2, and 3 for:

- PKU, ViT and Swin: Saliency; Intent; Saliency+Intent; Saliency+Text;
  Intent+Text; Saliency+Intent+Text.
- CGL, ViT: the same six conditioning variants.
- PKU loss isolation/sensitivity: `(0,0)`, `(0.1,0)`, `(0,0.05)`,
  `(0.1,0.05)`, `(0.2,0.05)`, and `(0.1,0.10)`.
- PKU architecture: token-level versus pooled text, and intent pixel maps with
  versus without intent-box tokens.

Models whose training did not change in the revision reuse these checkpoints
and are re-evaluated under the revision protocol (for example the CGL image-only
models: saliency, placement map, and both). The configuration manifest in the
Zenodo deposit links every reported result to its checkpoint. The Swin-backbone
runs are not used in the revised manuscript; one of them (PKU, Swin,
Saliency+Intent, seed 2) also stayed on a loss plateau of about 1.05, and a
seed-4 run of that variant was trained in addition. Use the same
checkpoint rule and 100 DDIM sampling steps throughout. Evaluate
one fixed inference seed for the primary training-seed comparison; report
additional sampling seeds separately.

Also run controlled and independently authored prompts, relation/OOD/conflict
stress tests, quality-aware diversity, DDIM speed-quality profiling, cross-dataset
transfer, official metric parity, official layout FID, and protocol-matched baselines.

The executable source of truth is `scripts/paper/README.md` and its numbered
scripts.

## Required provenance

Archive, outside Git:

- exact command and resolved YAML configuration;
- Git commit hash;
- training and inference seeds;
- checkpoint and epoch-selection rule;
- raw per-image predictions and metric JSON;
- per-image metric CSV and evidence/profiling JSON;
- dataset/prompt split checksums;
- hardware and software environment.

## Reporting guardrails

- Do not combine inference seeds and call them independent training runs.
- Do not rank prompted and image-only methods as protocol-equivalent.
- Do not reuse the historical auxiliary-loss sweep after the loss correction.
- Human-study inference must account for repeated participant and item ratings.
- Generate manuscript tables from archived JSON/CSV outputs, not manual entry.
- `hfd` is diagnostic only; never report it as standard layout FID.
- State the exact matching definitions for paired IoU and category-multiset MaxIoU.
- Quality and instruction-following studies must use separate matched methods.
