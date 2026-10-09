#!/bin/bash
#SBATCH -A YOUR_PROJECT_ID              ## 請改成自己的計畫錢包 ID，或提交時用 sbatch -A <ID> 覆寫
#SBATCH --job-name=refpath_preprocess
#SBATCH --partition=8gpus
#SBATCH --nodes=1                 ## 登入的節點數,預設是1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12         ## 每個任務配多少CPU
#SBATCH --mem=128G                 ## memory大小配置
#SBATCH --gres=gpu:1              ## 幾個GPU（前處理只用 CPU，partition 若允許可移除此行）
#SBATCH --time=15:00:00           ## 不同parition執行時間上限不同(可自行修改)
#SBATCH -o output-%j.txt           ## 輸出執行結果, %j為job_id
#SBATCH -e error-%j.txt            ## 輸出關於錯誤訊息
#SBATCH --requeue

set -euo pipefail

# 請在 data_preprocessing/ 目錄下執行：sbatch preprocessing.sh
SCRIPT_DIR="${SCRIPT_DIR:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
SCRIPT_DIR="$(cd -- "$SCRIPT_DIR" && pwd)"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/../intern_dataset/refpath}"
DATA_DIR="$(cd -- "$DATA_DIR" && pwd)"

VENV_DIR="${VENV_DIR:-$SCRIPT_DIR/../yolo_localization/.venv}"
if [[ -f "$VENV_DIR/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

cd "$DATA_DIR"

# 1. 合併 train/testA/testB.jsonl、去重、複製 ROI 並依 bbox 裁切
python -u "$SCRIPT_DIR/preprocessing.py" --output refpath_merged.jsonl

# 2. 原圖＋左右／上下／上下左右翻轉四倍擴增，輸出最終訓練用 refpath.jsonl
python -u "$SCRIPT_DIR/refpath_augmentation.py" \
    --jsonl refpath_merged.jsonl \
    --dataset-root . \
    --roi-output-dir image/roi \
    --crop-output-dir image/crop \
    --output-jsonl refpath.jsonl
