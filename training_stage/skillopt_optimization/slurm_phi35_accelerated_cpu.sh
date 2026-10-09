#!/usr/bin/env bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --output=outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35/logs/slurm/%x-%j.out
#SBATCH --error=outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35/logs/slurm/%x-%j.err

set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
PYTHON_BIN="$PROJECT_ROOT/.runtime/skillopt-py312/bin/python"
MATRIX_ROOT="$PROJECT_ROOT/outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35"
cd "$PROJECT_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Missing runtime Python: $PYTHON_BIN" >&2
    exit 2
fi

exec "$PYTHON_BIN" -u Tools/phi35_accelerated.py --matrix-root "$MATRIX_ROOT" "$@"
