#!/usr/bin/env bash
# Submit the isolated Phi-3.5 baseline/train/final dependency graph.

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
PYTHON_BIN="$PROJECT_ROOT/.runtime/skillopt-py312/bin/python"
MATRIX_ROOT="$PROJECT_ROOT/outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35"
GPU_SCRIPT="$PROJECT_ROOT/slurm_phi35_accelerated_gpu.sh"
CPU_SCRIPT="$PROJECT_ROOT/slurm_phi35_accelerated_cpu.sh"
cd "$PROJECT_ROOT"

if [[ ! -f "$MATRIX_ROOT/.phi35_accelerated_v1.json" ]]; then
    echo "Run Tools/phi35_accelerated.py prepare before submission." >&2
    exit 2
fi
if [[ -e "$MATRIX_ROOT/submission_claim.json" || -e "$MATRIX_ROOT/submission_manifest.json" ]]; then
    echo "Submission claim/manifest already exists; refusing duplicate DAG submission." >&2
    exit 2
fi
mkdir -p "$MATRIX_ROOT/logs/slurm"
"$PYTHON_BIN" -u Tools/phi35_accelerated.py --matrix-root "$MATRIX_ROOT" claim-submission

submit() {
    local raw
    if ! raw="$(sbatch --parsable "$@")"; then
        echo "sbatch failed; submission claim remains for manual recovery." >&2
        return 1
    fi
    printf '%s\n' "${raw%%;*}"
}

SKILL_BASE_0="$(submit --job-name=p35-sb0 "$GPU_SCRIPT" eval --component skill --stage baseline --shard-index 0 --shard-count 2)"
SKILL_BASE_1="$(submit --job-name=p35-sb1 "$GPU_SCRIPT" eval --component skill --stage baseline --shard-index 1 --shard-count 2)"
PROMPT_BASE_0="$(submit --job-name=p35-pb0 "$GPU_SCRIPT" eval --component prompt --stage baseline --shard-index 0 --shard-count 2)"
PROMPT_BASE_1="$(submit --job-name=p35-pb1 "$GPU_SCRIPT" eval --component prompt --stage baseline --shard-index 1 --shard-count 2)"

SKILL_BASE_MERGE="$(submit --job-name=p35-sbm --dependency=afterok:$SKILL_BASE_0:$SKILL_BASE_1 "$CPU_SCRIPT" merge --component skill --stage baseline --shard-count 2)"
PROMPT_BASE_MERGE="$(submit --job-name=p35-pbm --dependency=afterok:$PROMPT_BASE_0:$PROMPT_BASE_1 "$CPU_SCRIPT" merge --component prompt --stage baseline --shard-count 2)"

SKILL_TRAIN="$(submit --job-name=p35-st --dependency=afterok:$SKILL_BASE_MERGE "$GPU_SCRIPT" train --component skill)"
PROMPT_TRAIN="$(submit --job-name=p35-pt --dependency=afterok:$PROMPT_BASE_MERGE "$GPU_SCRIPT" train --component prompt)"

SKILL_FINAL_0="$(submit --job-name=p35-sf0 --dependency=afterok:$SKILL_TRAIN "$GPU_SCRIPT" eval --component skill --stage final --shard-index 0 --shard-count 2)"
SKILL_FINAL_1="$(submit --job-name=p35-sf1 --dependency=afterok:$SKILL_TRAIN "$GPU_SCRIPT" eval --component skill --stage final --shard-index 1 --shard-count 2)"
PROMPT_FINAL_0="$(submit --job-name=p35-pf0 --dependency=afterok:$PROMPT_TRAIN "$GPU_SCRIPT" eval --component prompt --stage final --shard-index 0 --shard-count 2)"
PROMPT_FINAL_1="$(submit --job-name=p35-pf1 --dependency=afterok:$PROMPT_TRAIN "$GPU_SCRIPT" eval --component prompt --stage final --shard-index 1 --shard-count 2)"

SKILL_FINAL_MERGE="$(submit --job-name=p35-sfm --dependency=afterok:$SKILL_FINAL_0:$SKILL_FINAL_1 "$CPU_SCRIPT" merge --component skill --stage final --shard-count 2)"
PROMPT_FINAL_MERGE="$(submit --job-name=p35-pfm --dependency=afterok:$PROMPT_FINAL_0:$PROMPT_FINAL_1 "$CPU_SCRIPT" merge --component prompt --stage final --shard-count 2)"
SKILL_DONE="$(submit --job-name=p35-sdone --dependency=afterok:$SKILL_FINAL_MERGE "$CPU_SCRIPT" finalize-component --component skill)"
PROMPT_DONE="$(submit --job-name=p35-pdone --dependency=afterok:$PROMPT_FINAL_MERGE "$CPU_SCRIPT" finalize-component --component prompt)"
MATRIX_DONE="$(submit --job-name=p35-matrix --dependency=afterok:$SKILL_DONE:$PROMPT_DONE "$CPU_SCRIPT" finalize-matrix)"

"$PYTHON_BIN" -u Tools/phi35_accelerated.py --matrix-root "$MATRIX_ROOT" record-submission "skill_baseline_0=$SKILL_BASE_0" "skill_baseline_1=$SKILL_BASE_1" "prompt_baseline_0=$PROMPT_BASE_0" "prompt_baseline_1=$PROMPT_BASE_1" "skill_baseline_merge=$SKILL_BASE_MERGE" "prompt_baseline_merge=$PROMPT_BASE_MERGE" "skill_train=$SKILL_TRAIN" "prompt_train=$PROMPT_TRAIN" "skill_final_0=$SKILL_FINAL_0" "skill_final_1=$SKILL_FINAL_1" "prompt_final_0=$PROMPT_FINAL_0" "prompt_final_1=$PROMPT_FINAL_1" "skill_final_merge=$SKILL_FINAL_MERGE" "prompt_final_merge=$PROMPT_FINAL_MERGE" "skill_done=$SKILL_DONE" "prompt_done=$PROMPT_DONE" "matrix_done=$MATRIX_DONE"

echo "Submitted Phi-3.5 accelerated DAG; terminal job: $MATRIX_DONE"
