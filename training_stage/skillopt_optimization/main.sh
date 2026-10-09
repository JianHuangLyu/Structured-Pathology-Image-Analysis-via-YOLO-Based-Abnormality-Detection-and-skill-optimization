#!/usr/bin/env bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --partition=8gpus
#SBATCH --job-name=skillopt-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=84
#SBATCH --mem=512G
#SBATCH --gres=gpu:7
#SBATCH --time=2-00:00:00
#SBATCH -o output-%j.txt
#SBATCH -e error-%j.txt
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append


# " sbatch main.sh --profile one_week --confirm-full (平行處理模式一週版本) "
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
RUNTIME_ENV="$PROJECT_ROOT/.runtime/skillopt-py312"
if [[ ! -f "$PROJECT_ROOT/main.py" ]]; then
    echo "ERROR: $PROJECT_ROOT is not the skillopt_optimization directory." >&2
    echo "Run sbatch from inside skillopt_optimization/ or export PROJECT_ROOT." >&2
    exit 1
fi
cd "$PROJECT_ROOT"

python_is_supported() {
    local candidate="$1"
    [[ -x "$candidate" ]] || return 1
    "$candidate" -c \
        'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' \
        >/dev/null 2>&1
}

PYTHON_BIN=""
PYTHON_CANDIDATES=(
    "$RUNTIME_ENV/bin/python"
    "$PROJECT_ROOT/.venv/bin/python"
)
if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_CANDIDATES+=("$(command -v python3.10)")
fi

for candidate in "${PYTHON_CANDIDATES[@]}"; do
    if python_is_supported "$candidate"; then
        PYTHON_BIN="$candidate"
        break
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    echo "Python 3.10+ environment not found; bootstrapping Python 3.12."
    if ! type module >/dev/null 2>&1; then
        for module_init in \
            /etc/profile.d/lmod.sh \
            /usr/share/lmod/lmod/init/bash
        do
            if [[ -r "$module_init" ]]; then
                # shellcheck disable=SC1090
                source "$module_init"
                break
            fi
        done
    fi
    if ! type module >/dev/null 2>&1; then
        echo "ERROR: the NCHC module command is unavailable." >&2
        exit 1
    fi
    module load miniconda3/26.1.1
    CONDA_COMMAND="${CONDA_EXE:-$(command -v conda || true)}"
    if [[ -z "$CONDA_COMMAND" ]]; then
        echo "ERROR: conda was not provided by miniconda3/26.1.1." >&2
        exit 1
    fi
    mkdir -p "$(dirname -- "$RUNTIME_ENV")"
    # Do not use Miniconda's `defaults` channels: recent non-interactive Conda
    # runs require explicit acceptance of Anaconda's channel Terms of Service.
    # conda-forge supplies Python/pip without modifying or accepting user TOS.
    # Disable third-party Conda plugins for this one create command so the
    # Anaconda ToS plugin does not probe or write ToS state for conda-forge.
    CONDA_NO_PLUGINS=true "$CONDA_COMMAND" create \
        -y \
        --solver classic \
        --override-channels \
        --channel conda-forge \
        -p "$RUNTIME_ENV" \
        python=3.12 \
        pip
    PYTHON_BIN="$RUNTIME_ENV/bin/python"
fi

PYTHON_ENV_BIN="$(dirname -- "$PYTHON_BIN")"
# A Conda prefix created with `conda create -p` does not necessarily provide
# bin/activate.  Always expose the selected interpreter's sibling executables
# (notably vllm and ninja) to child processes such as FlashInfer JIT builds.
export PATH="$PYTHON_ENV_BIN:$PATH"

VENV_ACTIVATE="$PYTHON_ENV_BIN/activate"
if [[ -f "$VENV_ACTIVATE" ]]; then
    # shellcheck disable=SC1090
    source "$VENV_ACTIVATE"
fi

if ! "$PYTHON_BIN" -c \
    'import importlib.util as u, shutil; required=("openai","yaml","numpy","PIL","huggingface_hub","vllm"); executables=("vllm","ninja"); raise SystemExit(0 if all(u.find_spec(x) for x in required) and all(shutil.which(x) for x in executables) else 1)' \
    >/dev/null 2>&1
then
    echo "Installing the project, Hugging Face client, vLLM, and Ninja into $PYTHON_BIN."
    "$PYTHON_BIN" -m pip install --upgrade pip
    "$PYTHON_BIN" -m pip install -e "$PROJECT_ROOT[huggingface,serve]"
fi

# Default to the file written by `hf auth login`; override with HF_TOKEN_FILE.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
if [[ -n "${HF_TOKEN:-}" ]]; then
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
elif [[ -r "$HF_TOKEN_FILE" ]]; then
    # `read` returns 1 at EOF when the token file has no trailing newline even
    # though it successfully assigned the token. Do not let `set -e` turn that
    # valid and common file format into a silent job exit.
    HF_TOKEN=""
    IFS= read -r HF_TOKEN < "$HF_TOKEN_FILE" || true
    if [[ -z "$HF_TOKEN" ]]; then
        echo "ERROR: Hugging Face token file is empty: $HF_TOKEN_FILE" >&2
        exit 1
    fi
    export HF_TOKEN
    export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
else
    echo "WARNING: Hugging Face token file was not found: $HF_TOKEN_FILE" >&2
fi

if [[ ! -f "$PROJECT_ROOT/.env" ]]; then
    cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
    echo "Created $PROJECT_ROOT/.env from .env.example."
fi

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"

echo "============================================================"
echo "NCHC Pathology SkillOpt job"
echo "Started: $(date --iso-8601=seconds)"
echo "Host: ${SLURMD_NODENAME:-$(hostname)}"
echo "Slurm job ID: ${SLURM_JOB_ID:-not-submitted-via-sbatch}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "Python: $("$PYTHON_BIN" --version 2>&1)"
echo "Project: $PROJECT_ROOT"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi \
        --query-gpu=index,name,memory.total,driver_version \
        --format=csv,noheader || true
fi

# Default:
#   ./main.sh
#     -> automatic smoke matrix:
#        GPU 0: frozen MedGemma Teacher + fixed SkillOpt optimizer
#        GPU 1: 5 sequential Student VLMs x Skill/Prompt
#   ./main.sh --profile one_week --confirm-full
#     -> 16 parallel Teacher shards on GPU 0, followed by six
#        concurrent Student x component cells on GPUs 1-6
#
# Other examples:
#   ./main.sh --profile pilot
#   ./main.sh --profile one_week --confirm-full
#   ./main.sh --profile full --confirm-full
#   ./main.sh all --profile smoke --models gemma4_31b
# Legacy external-endpoint modes:
#   ./main.sh pipeline --profile smoke
#   ./main.sh ablation --profile smoke
MODE="all"
if [[ "${1:-}" == "all" || "${1:-}" == "auto" || "${1:-}" == "pipeline" || "${1:-}" == "ablation" ]]; then
    MODE="$1"
    shift
fi

RUN_ARGS=("$@")
HAS_PROFILE=false
HAS_CONTINUE=false
HAS_DRY_RUN=false
for argument in "${RUN_ARGS[@]}"; do
    if [[ "$argument" == "--profile" || "$argument" == --profile=* ]]; then
        HAS_PROFILE=true
    fi
    if [[ "$argument" == "--continue-on-error" ]]; then
        HAS_CONTINUE=true
    fi
    if [[ "$argument" == "--dry-run" || "$argument" == "--print-plan" ]]; then
        HAS_DRY_RUN=true
    fi
done
if [[ "$HAS_PROFILE" == false ]]; then
    RUN_ARGS=(--profile smoke "${RUN_ARGS[@]}")
fi
if [[ "$MODE" == "all" || "$MODE" == "auto" ]]; then
    if [[ "$HAS_CONTINUE" == false ]]; then
        RUN_ARGS+=(--continue-on-error)
    fi
fi

RUNNER_PID=""
RESTART_COUNT="${SLURM_RESTART_COUNT:-0}"
MAX_TIME_REQUEUES="${SKILLOPT_MAX_TIME_REQUEUES:-50}"
MAX_FAILURE_REQUEUES="${SKILLOPT_MAX_FAILURE_REQUEUES:-3}"
REQUEUE_TRACK_DIR="$PROJECT_ROOT/.runtime/requeue"
FAILURE_COUNT_FILE="$REQUEUE_TRACK_DIR/${SLURM_JOB_ID:-local}.failure_count"
FAILURE_REQUEUE_COUNT=0
if [[ -r "$FAILURE_COUNT_FILE" ]]; then
    IFS= read -r FAILURE_REQUEUE_COUNT < "$FAILURE_COUNT_FILE"
fi

for numeric_value in \
    "$RESTART_COUNT" \
    "$FAILURE_REQUEUE_COUNT" \
    "$MAX_TIME_REQUEUES" \
    "$MAX_FAILURE_REQUEUES"
do
    if [[ ! "$numeric_value" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Slurm requeue counters must be non-negative integers." >&2
        exit 1
    fi
done

stop_runner() {
    if [[ -n "$RUNNER_PID" ]] && kill -0 "$RUNNER_PID" 2>/dev/null; then
        kill -TERM "$RUNNER_PID" 2>/dev/null || true
        wait "$RUNNER_PID" 2>/dev/null || true
    fi
}

submit_requeue() {
    local reason="$1"
    local limit="$2"
    local current_count="$3"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        echo "Cannot requeue outside a Slurm allocation: $reason" >&2
        return 1
    fi
    if (( current_count >= limit )); then
        echo "Requeue limit reached ($current_count/$limit): $reason" >&2
        return 1
    fi
    echo "Requeueing Slurm job $SLURM_JOB_ID: $reason"
    if scontrol requeue "$SLURM_JOB_ID"; then
        return 0
    fi
    echo "ERROR: scontrol requeue failed for job $SLURM_JOB_ID." >&2
    return 1
}

requeue_job() {
    echo "Received Slurm advance signal; saving state and requeueing job ${SLURM_JOB_ID:-unknown}."
    stop_runner
    if submit_requeue \
        "Slurm time limit approaching" \
        "$MAX_TIME_REQUEUES" \
        "$RESTART_COUNT"
    then
        exit 0
    fi
    exit 124
}

terminate_job() {
    echo "Termination requested; stopping managed model service."
    stop_runner
    exit 143
}

trap requeue_job USR1
trap terminate_job TERM INT

"$PYTHON_BIN" -u main.py "$MODE" "${RUN_ARGS[@]}" &
RUNNER_PID=$!
set +e
wait "$RUNNER_PID"
RUN_STATUS=$?
set -e
RUNNER_PID=""

if [[ "$MODE" == "all" || "$MODE" == "auto" ]] && [[ "$HAS_DRY_RUN" == false ]]; then
    echo "Auditing all requested Teacher/Student pipeline artifacts."
    set +e
    "$PYTHON_BIN" -u main.py completion "${RUN_ARGS[@]}"
    COMPLETION_STATUS=$?
    set -e
    if (( COMPLETION_STATUS == 0 )); then
        echo "Completion audit passed; no further Slurm job is required."
        if [[ -f "$FAILURE_COUNT_FILE" ]]; then
            rm -f -- "$FAILURE_COUNT_FILE"
        fi
        RUN_STATUS=0
    elif (( COMPLETION_STATUS == 3 )); then
        if [[ -n "${SLURM_JOB_ID:-}" ]] && (( FAILURE_REQUEUE_COUNT < MAX_FAILURE_REQUEUES )); then
            mkdir -p "$REQUEUE_TRACK_DIR"
            NEXT_FAILURE_COUNT=$((FAILURE_REQUEUE_COUNT + 1))
            printf '%s\n' "$NEXT_FAILURE_COUNT" > "$FAILURE_COUNT_FILE.tmp"
            mv -f -- "$FAILURE_COUNT_FILE.tmp" "$FAILURE_COUNT_FILE"
        fi
        if submit_requeue \
            "completion audit found unfinished model/component pipelines" \
            "$MAX_FAILURE_REQUEUES" \
            "$FAILURE_REQUEUE_COUNT"
        then
            exit 0
        fi
        echo "Pipeline remains incomplete and could not be requeued." >&2
        if (( RUN_STATUS == 0 )); then
            RUN_STATUS=3
        fi
    else
        echo "Completion audit itself failed with status $COMPLETION_STATUS." >&2
        if (( RUN_STATUS == 0 )); then
            RUN_STATUS="$COMPLETION_STATUS"
        fi
    fi
fi

echo "Finished: $(date --iso-8601=seconds), exit status: $RUN_STATUS"
exit "$RUN_STATUS"
