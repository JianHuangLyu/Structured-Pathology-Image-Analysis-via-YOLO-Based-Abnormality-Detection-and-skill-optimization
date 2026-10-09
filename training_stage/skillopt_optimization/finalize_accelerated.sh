#!/usr/bin/env bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --partition=8gpus
#SBATCH --job-name=skillopt-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH -o output-finalize-%j.txt
#SBATCH -e error-finalize-%j.txt

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
PYTHON_BIN="$PROJECT_ROOT/.runtime/skillopt-py312/bin/python"
cd "$PROJECT_ROOT"

"$PYTHON_BIN" -u Tools/finalize_accelerated_experiments.py \
    --profile one_week \
    --seed 2026
"$PYTHON_BIN" -u main.py completion \
    --profile one_week \
    --seed 2026 \
    --split-seed 2026
