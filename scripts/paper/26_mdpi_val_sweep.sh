#!/usr/bin/env bash
# MDPI review (mathematics-4683542): evaluate the existing image-only lambda2-sweep checkpoints
# on the VALIDATION split. Evaluation only; no training. The lambda2 = 0.005 operating point was
# chosen after the test-split results of the sweep had been seen; this run checks whether the
# validation split shows the same pattern. Note: the frozen PosterO placement predictor was trained
# on our train + validation images (our test split is its held-out split), so validation maps are
# in-sample predictions of that predictor.
#
# Usage: GPU_IDS=0,1 JOBS_PER_GPU=3 bash scripts/paper/26_mdpi_val_sweep.sh eval
set -Eeuo pipefail
export PATH_PROFILE=${PATH_PROFILE:-local}
source "$(dirname "$0")/00_common.sh"
mkdir_outputs
PHASE=${1:-eval}

# dataset|guidance|slug(checkpoint experiment)|label|val_config
VAL_MODELS=(
    "pku|0|ivc_pku_vit_saliency|saliency|pku_v2_anno_val"
    "pku|2|rev_pku_vit_both_noaux|l2_0|pku_v2_anno_val"
    "pku|2|rev_pku_vit_both_l2_0p005|l2_0p005|pku_v2_anno_val"
    "pku|2|rev_pku_vit_both_l2_0p01|l2_0p01|pku_v2_anno_val"
    "pku|2|rev_pku_vit_both_l2_0p02|l2_0p02|pku_v2_anno_val"
    "pku|2|rev_pku_vit_both|l2_0p05|pku_v2_anno_val"
    "cgl|0|ivc_cgl_vit_saliency|saliency|cgl_anno_val"
    "cgl|2|rev_cgl_vit_both_noaux|l2_0|cgl_anno_val"
    "cgl|2|rev_cgl_vit_both_l2_0p005|l2_0p005|cgl_anno_val"
    "cgl|2|rev_cgl_vit_both_l2_0p01|l2_0p01|cgl_anno_val"
    "cgl|2|rev_cgl_vit_both_l2_0p02|l2_0p02|cgl_anno_val"
    "cgl|2|ivc_cgl_vit_both|l2_0p05|cgl_anno_val"
)
SCHEDULES=(linear cosine)

val_task() {
    local task_index=$1 gpu=$2 seed_array
    read -r -a seed_array <<< "$SEEDS"
    local n_models=${#VAL_MODELS[@]} n_sched=${#SCHEDULES[@]}
    local entry=${VAL_MODELS[$((task_index % n_models))]}
    local schedule=${SCHEDULES[$(((task_index / n_models) % n_sched))]}
    local seed=${seed_array[$((task_index / (n_models * n_sched)))]}
    IFS='|' read -r dataset guidance base label cfg <<< "$entry"
    local experiment="${base}_trainseed${seed}" checkpoint name
    checkpoint=$(checkpoint_for "$dataset" "$experiment")
    [[ -n "$checkpoint" ]] || { log "MISSING $experiment"; return; }
    name="val_${dataset}_vit_${label}_${schedule}_trainseed${seed}_inferseed${INFERENCE_SEED}"
    if [[ "${FORCE:-0}" != "1" && -f "$METRIC_DIR/${name}_metrics.json" ]]; then log "SKIP $name"; return; fi
    log "VAL $name on GPU $gpu ($checkpoint)"
    if [[ "$DRY_RUN" == "1" ]]; then return; fi
    (cd "$CODE_DIR" && env CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" scripts/test.py --dataset "$dataset" --anno anno \
        --config "configs/${cfg}.yaml" --task uncond --check_path "$checkpoint" --v_encoder vit \
        --spatial_guidance "$guidance" --seed "$INFERENCE_SEED" --ddim_num_steps "$DDIM_STEPS" \
        --ddim_schedule "$schedule" --experiment_name "$name" --gpuid 0 --path-profile "$PATH_PROFILE" \
        --save-test-output auto --protocol image_only --no-render) 2>&1 | tee "$LOG_DIR/${name}.log"
}

read -r -a seed_array <<< "$SEEDS"
case "$PHASE" in
    eval) run_task_workers val_task "$(( ${#VAL_MODELS[@]} * ${#SCHEDULES[@]} * ${#seed_array[@]} ))" ;;
    *) die "unknown phase: $PHASE" ;;
esac
log "Phase $PHASE complete"
