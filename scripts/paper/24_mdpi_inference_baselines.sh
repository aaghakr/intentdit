#!/usr/bin/env bash
# MDPI review round (2026-11): inference-only experiments on existing checkpoints.
#   * R1-4: inference-time position constraint (--project-positions) as an alternative to
#     spatial-token substitution, on the main model and on the LayoutDiT configuration with
#     the text interface, with the substitution switched off (parser off) or on.
#   * R1-5 / R2-3: partial prompts (Enhanced, Advanced, Rich families) for the text-interface
#     baseline, so that it can be compared with the main and element-wise models.
# No training; outputs use the prefix rev_prompt_ like the other prompt evaluations.
#
# Usage (repository root):
#   PYTHON_BIN=/path/to/intentdit/bin/python GPU_IDS=0,1 JOBS_PER_GPU=2 bash scripts/paper/24_mdpi_inference_baselines.sh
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
    if [[ "$dataset" == pku ]]; then seeds="1 2 3"; main_cfg=pku_v2_anno_test; base_cfg=pku_anno_test
    else seeds="1 3 4"; main_cfg=cgl_anno_test; base_cfg=cgl_anno_test; fi
    base_seeds=$([[ "$dataset" == pku ]] && echo "1 2 3" || echo "1 2 3")
    for seed in $seeds; do
        for style in spatial freeform enhanced; do
            # main model: constraint without substitution, and constraint on top of substitution
            TASKS+=("$dataset|2|both_text_gated_scaled|$seed|$main_cfg|$style|_noparser_proj|--disable-text-spatial-parser --project-positions")
            TASKS+=("$dataset|2|both_text_gated_scaled|$seed|$main_cfg|$style|_proj|--project-positions")
        done
        TASKS+=("$dataset|2|both_text_gated_scaled|$seed|$main_cfg|spatial|_noparser|--disable-text-spatial-parser")
    done
    for seed in $base_seeds; do
        for style in spatial freeform enhanced; do
            TASKS+=("$dataset|0|saliency_text|$seed|$base_cfg|$style|_noparser_proj|--disable-text-spatial-parser --project-positions")
        done
        for style in enhanced advanced rich; do
            TASKS+=("$dataset|0|saliency_text|$seed|$base_cfg|$style||")
        done
    done
done

task() {
    local entry=${TASKS[$1]} gpu=$2
    IFS='|' read -r dataset guidance slug seed cfg style tag extra <<< "$entry"
    # shellcheck disable=SC2086
    run_eval "$dataset" "$guidance" "$slug" "$seed" "$cfg" "$style" "$tag" "$gpu" $extra
}

run_task_workers task "${#TASKS[@]}"
log "Inference baselines complete"
