#!/bin/bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --job-name=yolo_ablation
#SBATCH --partition=8gpus
#SBATCH --nodes=1                 ## 登入的節點數,預設是1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12         ## 每個任務配多少CPU
#SBATCH --mem=128G                 ## memory大小配置
#SBATCH --gres=gpu:1              ## 幾個GPU
#SBATCH --time=2-00:00:00           ## 不同parition執行時間上限不同(可自行修改)
#SBATCH -o output-%j.txt           ## 輸出執行結果, %j為job_id
#SBATCH -e error-%j.txt            ## 輸出關於錯誤訊息
#SBATCH --requeue
set -euo pipefail

# 請在 yolo_localization/ 目錄下執行：sbatch train_ablation.sh [config.yaml] [--models yolo11s ...]
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
cd "$PROJECT_DIR"
if [[ ! -f train_ablation.py ]]; then
    echo "ERROR: $PROJECT_DIR is not the yolo_localization directory." >&2
    exit 1
fi

VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"
if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

CONFIG="${1:-config.yaml}"
shift || true
python -u train_ablation.py --config "$CONFIG" "$@"
