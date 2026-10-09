# 病理異常區域 YOLO Backbone Ablation Framework

此專案把 RefPath 的 JSONL bbox 標註轉成單類別 Ultralytics YOLO detection dataset，並執行多模型／多 backbone ablation study。程式亦支援 PathGen-1.6M（`config.yaml` 中預設註解停用）。

## 預設比較模型

| Model key | Backbone family | Scale |
|---|---|---|
| `yolov8n` | YOLOv8 C2f | nano |
| `yolov8s` | YOLOv8 C2f | small |
| `yolov8m` | YOLOv8 C2f | medium |
| `yolo11n` | YOLO11 C3k2 + C2PSA | nano |
| `yolo11s` | YOLO11 C3k2 + C2PSA | small |
| `yolo11m` | YOLO11 C3k2 + C2PSA | medium |
| `yolo26n` | YOLO26 End-to-End | nano |
| `yolo26s` | YOLO26 End-to-End | small |
| `yolo26m` | YOLO26 End-to-End | medium |

可在 `config.yaml` 的 `models` 增加任何 Ultralytics 相容的 `.pt` 或模型 `.yaml`。

## JSONL 必要欄位

```json
{"bbox":[x_min,y_min,x_max,y_max],"image_id":"...","image":"image/roi/example.jpg"}
```

- `bbox` 是 ROI 像素座標。
- PathGen 預設 ROI 為 2048 × 2048。
- RefPath 優先使用每筆的 `width`、`height`，不存在時用 Pillow 讀取實際尺寸。
- 同一張 ROI 的所有 bbox 一定被分到同一個 split，避免 data leakage。
- YOLO 類別只有 `abnormal_region`。
- `expression` 不參與定位模型訓練。

## 安裝

```bash
cd training_stage/yolo_localization
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

HPC 上請先安裝符合叢集 CUDA/module 的 PyTorch，再裝其餘 requirements。

要完全重現實驗結果，改用實際使用的鎖定版本（Python 3.9、CUDA 12.1）：`python -m pip install -r requirements-lock.txt`。

## 資料路徑

`config.yaml` 預設讀取：

```text
../intern_dataset/refpath/refpath.jsonl      # 即 training_stage/intern_dataset/refpath/
```

相對路徑會依序以目前工作目錄、`config.yaml` 所在資料夾及其父資料夾解析。資料放在其他位置時，將 `datasets[].root` 改為絕對路徑即可。RefPath 的前處理與擴增步驟見 [`../data_preprocessing/`](../README.md#步驟-1資料前處理兩部分共用)。

## 自動建立 Train / Validation / Test

```bash
python prepare_dataset.py --config config.yaml
```

預設比例：

- Train 80%
- Validation 10%
- Test 10%

使用 image-level deterministic hash split。同一 ROI 的多個 bbox 不會跨 split。SQLite 用於串流處理 160 萬級標註，不會把整份 JSONL 載入 RAM。

輸出結構：

```text
yolo_prepared/
└── abnormal_region_<dataset fingerprint>/
    ├── images/{train,val,test}/
    ├── labels/{train,val,test}/
    ├── dataset.yaml
    ├── manifest.sqlite3
    ├── failed_records.jsonl
    └── PREPARED_COMPLETE.json
```

預設使用 symlink，不複製、不修改原始圖片。輸出圖片名稱包含 dataset name 與穩定 hash，可避免 PathGen／RefPath 同名覆蓋。

## 執行 Ablation

全部模型依序執行：

```bash
python train_ablation.py --config config.yaml
```

指定部分模型：

```bash
python train_ablation.py \
  --config config.yaml \
  --models yolov8n yolo11n yolo11s
```

## Checkpoint 與自動續訓

每個 run 會產生：

```text
weights/
├── best.pt
├── last.pt
└── epoch*.pt
```

`save_period: 5` 每 5 epochs 保存週期 checkpoint。若訓練中斷，重新執行相同命令：

```bash
python train_ablation.py --config config.yaml --models yolo11n
```

程式會依 dataset fingerprint、model、training/evaluation config 與 Ultralytics 版本計算 run hash，找到匹配的 `weights/last.pt` 後自動 `resume=True`。

相同設定若已完成，預設直接略過。刻意建立獨立新實驗：

```bash
python train_ablation.py \
  --config config.yaml \
  --models yolo11n \
  --force-new-run
```

## 不覆蓋設計

```text
yolo_ablation_results/
├── yolov8n/
│   ├── run_<UTC timestamp>_<config hash>/
│   └── immutable_artifacts/
├── yolo11n/
│   ├── run_<UTC timestamp>_<config hash>/
│   └── immutable_artifacts/
└── summaries/
    └── summary_<UTC timestamp>/
```

- 每個 backbone 有獨立大資料夾。
- 每個 run 使用 timestamp + config hash。
- `exist_ok=False`，舊 run 不會被新 run 取代。
- 完成後另存 immutable `best.pt` 與結果圖。
- 每次總表都放入新的 versioned summary folder。
- 注意：`last.pt` 與 `best.pt` 在「同一次訓練 run」內由訓練器持續更新，這是 checkpoint 正常行為；不同 run 不會互相覆蓋。

## 保存結果

每個 run 包含：

- `weights/best.pt`
- `weights/last.pt`
- `weights/epoch*.pt`
- `results.csv`
- Ultralytics `results.png`
- `loss_curves.png`
- `metric_curves.png`
- `confusion_matrix.png`
- Precision–Recall / F1 / Precision / Recall curves
- `test_metrics.json`
- `test_metrics.csv`
- `run_metadata.json`
- 獨立 test evaluation folder

總表包含：

- Precision
- Recall
- F1
- object detection accuracy = TP/(TP+FP+FN)（one-class confusion matrix 的 Jaccard/CSI，非 classification accuracy）
- mAP50
- mAP50–95
- parameter count
- inference milliseconds/image
- backbone comparison chart
- parameters versus mAP chart

一般 classification accuracy 不適用於 bbox detection；定位表現主要以 IoU-based mAP、Precision、Recall 與 F1 評估。

## Slurm

請在本目錄下提交（腳本會自動啟用 `./.venv`，其他位置可用 `VENV_DIR` 指定）：

```bash
cd training_stage/yolo_localization
sbatch -A <計畫ID> train_ablation.sh                                  # 依序訓練 config.yaml 中全部 9 個模型
sbatch -A <計畫ID> train_ablation.sh config.yaml --models yolo11s yolo11m   # 只訓練指定模型
```

若資料集尚未建立，`train_ablation.py` 會先自動執行資料準備；也可先單獨跑 `python prepare_dataset.py --config config.yaml`。請依叢集環境修改 `train_ablation.sh` 的 partition、GPU 數量與時間上限。

## 預測

```bash
python predict.py \
  --model yolo_ablation_results/yolo11n/<run>/weights/best.pt \
  --source path/to/roi_or_folder \
  --imgsz 1024 \
  --conf 0.25 \
  --device 0
```
