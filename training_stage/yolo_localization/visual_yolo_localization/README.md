# YOLO 病理異常區域視覺化

這個工具會讀取 `input/experiments.jsonl` 的 GT bbox，對 `input/`
內每張圖片產生：

- 1 張 GT 圖：只顯示紅色 GT bbox。
- 9 張模型結果圖：只顯示預測 bbox，文字只保留與最佳匹配 GT 的 IoU。
- 模型結果圖不疊加 GT bbox，也不顯示 class 或 confidence。
- 與 GT 不重疊、顯示為 `IoU=0.000` 的預測框不會畫在結果圖上。

因此在 `models/` 放置 9 個 `.pt` 權重時，每張輸入圖片會得到 10 張
標註結果圖。模型會逐一載入並在下一個模型載入前釋放，以降低 GPU
記憶體尖峰。

## 資料配置

```text
visual_yolo_localization/
├── input/
│   ├── experiments.jsonl
│   ├── 13994.jpg
│   ├── 21856.jpg
│   └── 8006.jpg
├── models/
│   ├── yolov8n.pt
│   ├── ...
│   └── yolo26m.pt
├── results/
└── run_localization.py
```

> repo 只附 `input/experiments.jsonl`（3 張範例影像的 GT bbox），影像與權重不隨 repo 提供：
> - 影像：從 `training_stage/intern_dataset/refpath/image/roi/` 複製 `8006.jpg`、`21856.jpg`、`13994.jpg` 到 `input/`
> - 權重：將 9 個模型訓練完成的 `yolo_ablation_results/<模型>/run_*/weights/best.pt` 複製到 `models/`，並改名為 `<模型>.pt`（例如 `yolo11m.pt`）；檔名即為結果圖上的模型名稱

`experiments.jsonl` 每行是一個 JSON object，bbox 格式是像素座標
`[x_min, y_min, x_max, y_max]`：

```json
{"bbox": [1680, 603, 1818, 756], "image": "8006.jpg"}
{"bbox": [1526, 1301, 1746, 1553], "image": "21856.jpg"}
```

同一張圖片可以出現多行，程式會把它們彙整成多個 GT bbox。可選的 class
欄位名稱為 `class_name`、`class`、`label` 或 `category`；若沒有，
GT class 預設為 `abnormal_region`。

## 執行

這批權重由 Ultralytics 8.4.104 產生，`requirements.txt` 因此要求
`ultralytics>=8.4.104`。HPC 上應先安裝符合 CUDA 版本的 PyTorch，再安裝
其餘套件。

```bash
cd training_stage/yolo_localization
python -m pip install -r requirements.txt
```

使用 GPU 0 執行：

```bash
python visual_yolo_localization/run_localization.py --device 0
```

讓 Ultralytics 自動選擇裝置：

```bash
python visual_yolo_localization/run_localization.py
```

只驗證 JSONL、圖片、bbox、9 個模型檔案與輸出命名，不載入模型、不寫檔：

```bash
python visual_yolo_localization/run_localization.py --validate-only
```

常用參數：

```bash
python visual_yolo_localization/run_localization.py \
  --imgsz 1024 \
  --conf 0.25 \
  --nms-iou 0.45 \
  --match-iou 0.50 \
  --device 0
```

- `--nms-iou`：YOLO NMS 使用的 IoU threshold。
- `--match-iou`：預測框對 GT 的 IoU 達到此值時畫綠色，否則畫橘色。
- `--overwrite`：成功完成全部推論後才覆寫同名結果；預設會拒絕覆寫。
- `--input-dir`、`--models-dir`、`--output-dir`：自訂資料路徑。

程式會先把完整的一批結果寫入暫存目錄，確認每張輸入都有 1 張 GT 與
9 張模型圖後才發布到 `results/`。若任一模型失敗，暫存結果會移除，既有
結果不會被新舊混用。

## 結果

例如輸入 `21856.jpg`，輸出檔名為：

```text
21856_GT.jpg
21856_yolov8n.jpg
21856_yolov8s.jpg
21856_yolov8m.jpg
21856_yolo11n.jpg
21856_yolo11s.jpg
21856_yolo11m.jpg
21856_yolo26n.jpg
21856_yolo26s.jpg
21856_yolo26m.jpg
```

每個預測 bbox 的標籤格式為：

```text
IoU=0.734
```

若圖片沒有 GT，IoU 顯示 `N/A`。若模型沒有檢出任何框，仍會輸出沒有
預測框與文字的原圖，所以每張圖片仍固定得到 10 張圖。

`results/predictions.jsonl` 保存每個預測框的座標、class、confidence、
最佳 GT index 與 IoU；`results/summary.json` 保存執行設定與各模型的
預測數量。

IoU 採標準 xyxy 連續座標算法。每個預測框會和同張圖片的所有 GT 計算，
顯示其中最大值；這是視覺化配對，不是 mAP 評估所用的一對一 TP/FP 配對。

超大型 whole-slide pathology image 可能超過 Pillow 與單次 YOLO 推論可安全
處理的像素數；遇到此情況應先將 WSI 切成 tiles，再把 tile 圖片與對應 bbox
放入 `input/`。
