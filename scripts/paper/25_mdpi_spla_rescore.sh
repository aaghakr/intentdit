#!/usr/bin/env bash
# MDPI review round (2026-11): SPLA for partial-prompt families of the main model.
#   The original evaluations of the Enhanced/Advanced/Rich families (main model) and of Rich
#   (element-wise model) did not compute the spatial metrics, so SPLA was missing in the
#   element-wise vs global comparison (R1-5, R2-6). This re-runs them with --spatial-metrics on
#   the same checkpoints, sampler and inference seed under the tag _spm. No training.
#
# Usage (repository root):
#   PYTHON_BIN=/path/to/intentdit/bin/python GPU_IDS=1 JOBS_PER_GPU=2 bash scripts/paper/25_mdpi_spla_rescore.sh
set -Eeuo pipefail
export PATH_PROFILE=${PATH_PROFILE:-local}
source "$(dirname "$0")/00_common.sh"
mkdir_outputs

rev_experiment() { printf 'rev_%s_vit_%s_trainseed%s' "$1" "$2" "$3"; }

prompt_csv_for() {
    case "$2" in
        enhanced|advanced|spatial) printf '%s/data/dataset/%s/split/csv/test_with_prompts_%s.csv' "$ACTIVE_ROOT" "$1" "$2" ;;
        rich) printf '%s/data/dataset/%s/split/csv/test_with_rich_prompts.csv' "$ACTIVE_ROOT" "$1" ;;
        freeform) printf '%s/data/prompts/free_form_%s.csv' "$ACTIVE_ROOT" "$1" ;;
        gold) printf '%s/data/prompts/free_form_%s_gold.csv' "$ACTIVE_ROOT" "$1" ;;
    esac
}

run_eval() {  # dataset guidance slug seed test_cfg style tag gpu [extra args...]
    local dataset=$1 guidance=$2 slug=$3 seed=$4 test_cfg=$5 style=$6 tag=$7 gpu=$8
    shift 8
    local experiment checkpoint name protocol=oracle_prompt
    experiment=$(rev_experiment "$dataset" "$slug" "$seed")
    checkpoint=$(checkpoint_for "$dataset" "$experiment")
    [[ -n "$checkpoint" ]] || { log "MISSING $experiment"; return; }
    name="rev_prompt_${dataset}_vit_${slug}_${style}${tag}_trainseed${seed}_inferseed${INFERENCE_SEED}"
    if [[ "${FORCE:-0}" != "1" ]] && DDIM_SCHEDULE=$DDIM_SCHEDULE result_complete_for "$name"; then
        log "SKIP $name"; return
    fi
    [[ "$style" == freeform || "$style" == gold ]] && protocol=freeform_prompt
    local args=(
        "$PYTHON_BIN" scripts/test.py --dataset "$dataset" --anno anno --config "configs/${test_cfg}.yaml"
        --task uncond --check_path "$checkpoint" --v_encoder vit --spatial_guidance "$guidance"
        --text_control --text-conditioning-mode token --prompts-csv "$(prompt_csv_for "$dataset" "$style")"
        --seed "$INFERENCE_SEED" --ddim_num_steps "$DDIM_STEPS" --ddim_schedule "$DDIM_SCHEDULE"
        --experiment_name "$name" --save-test-output auto --gpuid 0 --path-profile "$PATH_PROFILE"
        --protocol "$protocol" --no-render --spatial-metrics "$@"
    )
    [[ "$style" == freeform || "$style" == gold ]] && args+=(--prompt-subset-only)
    if [[ "$DRY_RUN" == "1" ]]; then
        print_command env CUDA_VISIBLE_DEVICES="$gpu" "${args[@]}"
    else
        log "EVAL $name on GPU $gpu"
        (cd "$CODE_DIR" && env CUDA_VISIBLE_DEVICES="$gpu" "${args[@]}") > "$LOG_DIR/${name}.log" 2>&1
    fi
}

# One task = one (dataset, model, seed, style, setting).
TASKS=()
for dataset in pku cgl; do
    if [[ "$dataset" == pku ]]; then seeds="1 2 3"; main_cfg=pku_v2_anno_test
    else seeds="1 3 4"; main_cfg=cgl_anno_test; fi
    for seed in $seeds; do
        # The original runs of these partial-prompt families were evaluated without --spatial-metrics.
        # Same checkpoint, sampler and inference seed; the tag _spm keeps the original outputs intact.
        for style in enhanced advanced rich; do
            TASKS+=("$dataset|2|both_text_gated_scaled|$seed|$main_cfg|$style|_spm|")
        done
        TASKS+=("$dataset|2|both_text_ew|$seed|$main_cfg|rich|_spm|--elementwise-substitution")
    done
done

task() {
    local entry=${TASKS[$1]} gpu=$2
    IFS='|' read -r dataset guidance slug seed cfg style tag extra <<< "$entry"
    # shellcheck disable=SC2086
    run_eval "$dataset" "$guidance" "$slug" "$seed" "$cfg" "$style" "$tag" "$gpu" $extra
}

run_task_workers task "${#TASKS[@]}"
log "SPLA re-scoring complete"
