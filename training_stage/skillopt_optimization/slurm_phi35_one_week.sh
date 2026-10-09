#!/usr/bin/env bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --partition=8gpus
#SBATCH --job-name=phi35-vlm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=512G
#SBATCH --gres=gpu:3
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=output-%x-%j.txt
#SBATCH --error=error-%x-%j.txt

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
OUTPUT_ROOT="$PROJECT_ROOT/outputs/vlm_ablation/one_week/seed_2026"
REGISTRY="$PROJECT_ROOT/configs/pathology_morphology/student_vlms.yaml"

COMPONENT="${1:-}"
if [[ "$COMPONENT" != "skill" && "$COMPONENT" != "prompt" ]]; then
    echo "Usage: sbatch --job-name=phi35-{skill|prompt} $0 {skill|prompt}" >&2
    exit 2
fi

# Keep requeue/completion state independent from the existing three-model jobs.
export SKILLOPT_COMPONENT_SHARD="$COMPONENT"
export SKILLOPT_RUN_LABEL="phi35_${COMPONENT}"

exec bash "$PROJECT_ROOT/main.sh" all \
    --profile one_week \
    --confirm-full \
    --registry "$REGISTRY" \
    --models phi_3_5_vision \
    --components "$COMPONENT" \
    --seed 2026 \
    --split-seed 2026 \
    --output-root "$OUTPUT_ROOT" \
    --optimizer-backend medgemma_teacher \
    --gate-metric soft \
    --workers 32 \
    --teacher-workers 16 \
    --parallel-student-cells 1 \
    --student-replicas-per-cell 2 \
    --max-num-seqs 16 \
    --continue-on-error
