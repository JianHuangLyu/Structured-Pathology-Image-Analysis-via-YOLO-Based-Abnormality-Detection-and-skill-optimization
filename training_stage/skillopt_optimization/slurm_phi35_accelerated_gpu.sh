#!/usr/bin/env bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=768G
#SBATCH --gres=gpu:8
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --exclude=25a-hgpn026
#SBATCH --output=outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35/logs/slurm/%x-%j.out
#SBATCH --error=outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35/logs/slurm/%x-%j.err

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
PYTHON_BIN="$PROJECT_ROOT/.runtime/skillopt-py312/bin/python"
MATRIX_ROOT="$PROJECT_ROOT/outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35"
RUNNER_PID=""
cd "$PROJECT_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing runtime Python: $PYTHON_BIN" >&2
    exit 2
fi
if [[ ! -f "$MATRIX_ROOT/.phi35_accelerated_v1.json" ]]; then
    echo "Accelerated output root is not prepared: $MATRIX_ROOT" >&2
    exit 2
fi
if [[ "${SLURM_GPUS_ON_NODE:-0}" != "8" ]]; then
    echo "Expected 8 allocated GPUs, got SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-unset}" >&2
    exit 2
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-96}"
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"

# Multiple nodes must never compile into the same shared ~/.cache/vllm tree.
# Use a fresh node-local cache for every Slurm start/requeue attempt.
CACHE_PARENT="${SLURM_TMPDIR:-/tmp}"
if [[ ! -d "$CACHE_PARENT" || -L "$CACHE_PARENT" ]]; then
    echo "Unsafe or missing node-local cache parent: $CACHE_PARENT" >&2
    exit 2
fi
JOB_CACHE_ROOT="$(mktemp -d -p "$CACHE_PARENT" "phi35_${SLURM_JOB_ID:-local}_r${SLURM_RESTART_COUNT:-0}_XXXXXXXX")"
if [[ ! -d "$JOB_CACHE_ROOT" || -L "$JOB_CACHE_ROOT" ]]; then
    echo "Failed to create a safe node-local cache: $JOB_CACHE_ROOT" >&2
    exit 2
fi
export XDG_CACHE_HOME="$JOB_CACHE_ROOT/xdg"
export VLLM_CACHE_ROOT="$JOB_CACHE_ROOT/vllm"
export TORCHINDUCTOR_CACHE_DIR="$JOB_CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$JOB_CACHE_ROOT/triton"
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="$JOB_CACHE_ROOT/flashinfer"
mkdir -p "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"

stop_runner() {
    if [[ -n "$RUNNER_PID" ]] && kill -0 "$RUNNER_PID" 2>/dev/null; then
        kill -TERM "$RUNNER_PID" 2>/dev/null || true
        wait "$RUNNER_PID" 2>/dev/null || true
    fi
}

requeue_job() {
    echo "Checkpoint-safe requeue requested for Slurm job $SLURM_JOB_ID"
    stop_runner
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}

trap requeue_job USR1
trap stop_runner EXIT

echo "Started $(date --iso-8601=seconds) job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0}"
echo "Host=${SLURMD_NODENAME:-unknown} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Node-local compile cache=$JOB_CACHE_ROOT"

set +e
"$PYTHON_BIN" -u Tools/run_phi35_accelerated_stage.py --matrix-root "$MATRIX_ROOT" --python "$PYTHON_BIN" "$@" &
RUNNER_PID=$!
wait "$RUNNER_PID"
STATUS=$?
RUNNER_PID=""
set -e

if (( STATUS == 0 )); then
    echo "Completed $(date --iso-8601=seconds)"
    exit 0
fi

RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
if (( RESTART_COUNT < 8 )); then
    echo "Stage exited $STATUS; requeueing resumable checkpoints (attempt $((RESTART_COUNT + 1))/8)"
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
echo "Stage failed after 8 requeues; exit=$STATUS" >&2
exit "$STATUS"
