# 資料集放置處

本資料夾不隨 repo 提供資料。請將 RefPath 原始資料放在 `refpath/` 下，再依 [訓練階段 README](../README.md#步驟-1資料前處理兩部分共用) 執行前處理。YOLO 與 SkillOpt 皆預設從這裡讀取資料。

前處理完成後的結構：

```text
intern_dataset/
└── refpath/
    ├── train.jsonl / testA.jsonl / testB.jsonl   # RefPath 原始標註
    ├── refpath_merged.jsonl                      # 合併去重後
    ├── refpath.jsonl                             # 四倍翻轉擴增後，訓練使用（133,096 筆）
    └── image/
        ├── roi/                                  # 完整 ROI 影像（含擴增）
        └── crop/                                 # 依 bbox 裁切的區域
```

`refpath.jsonl` 每筆至少需包含：

```json
{"bbox": [x_min, y_min, x_max, y_max], "image_id": "8006.jpg", "image": "image/roi/8006.jpg", "width": 2048, "height": 2048, "expression": ["..."]}
```
