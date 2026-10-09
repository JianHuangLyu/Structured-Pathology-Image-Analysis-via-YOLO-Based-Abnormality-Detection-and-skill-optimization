# 訓練階段 Training Stage

本資料夾收錄系統上線前的**資料前處理、模型訓練與評估程式**。資料前處理（步驟 1）完成後，分為兩個獨立的訓練部分：

| 步驟 | 資料夾 | 訓練對象 | 是否更新模型權重 | 產出 |
|---|---|---|---|---|
| 2 | [`yolo_localization/`](yolo_localization/) | YOLO 異常區域偵測模型 | 是 | `best.pt` 權重與 Precision／Recall／mAP 指標 |
| 3 | [`skillopt_optimization/`](skillopt_optimization/) | 學生 VLM 的 Prompt 與 Skills（自然語言文字參數） | 否，VLM 權重凍結 | 最佳化後的 Prompt／Skills |

兩部分共用同一份 RefPath 資料，流程彼此獨立。訓練產出的 YOLO11s／YOLO11m 權重與最佳 Prompt／Skills，即為 [`server_endpoint/`](../server_endpoint/) 部署時使用的模型資產。

> [!NOTE]
> 本資料夾只包含程式碼、設定檔與結果摘要。資料集、模型權重、訓練輸出、Slurm log 與 `.env` 都不上傳，請依下方步驟自行準備。

<br>

## 目錄結構

```text
training_stage/
├── data_preprocessing/                 # 步驟 1：RefPath 合併、去重、裁切與翻轉擴增
│   ├── preprocessing.py
│   ├── refpath_augmentation.py
│   └── preprocessing.sh                # Slurm 提交腳本
├── intern_dataset/                     # 資料集放置處（不上傳，見其 README）
│   └── refpath/
├── yolo_localization/                  # 步驟 2：YOLO 異常區域定位
│   ├── config.yaml                     # 資料、切分、訓練超參數與模型清單
│   ├── prepare_dataset.py              # RefPath JSONL → YOLO 格式
│   ├── train_ablation.py               # 9 個 YOLO 變體 ablation 訓練（支援自動續訓）
│   ├── train_ablation.sh               # Slurm 提交腳本
│   ├── summarize_ablation.py           # 彙整各模型指標與比較圖
│   ├── predict.py                      # 推論
│   ├── visual_yolo_localization/       # 9 個模型框選結果並排視覺化（與 GT 比對 IoU）
│   ├── src/                            # 共用函式與報表
│   ├── results/                        # 最終 ablation 結果（CSV／JSON／圖）
│   ├── requirements.txt                # 最低版本需求
│   ├── requirements-lock.txt           # 實驗實際使用的完整鎖定版本
│   └── README.md                       # YOLO 模組細節
├── 2026NCHC_Summer_Intern/             # 步驟 3 使用：教師／學生初始 Prompt、Skills 與 Output Schema
└── skillopt_optimization/              # 步驟 3：Prompt／Skill 最佳化
    ├── main.sh                         # Slurm 一鍵執行入口（自動建環境、自動 requeue）
    ├── main.py / run.py                # 統一 CLI
    ├── scripts/train.py                # SkillOpt 訓練主程式
    ├── scripts/eval_only.py            # 僅評估、不訓練
    ├── skillopt/                       # SkillOpt 核心（trainer、optimizer、gradient、evaluation）
    │   └── envs/pathology_morphology/  # 病理任務：資料載入、rollout、評分
    ├── Tools/                          # 資料切分、教師參考、實驗排程、評估、彙整、統計檢定
    ├── configs/pathology_morphology/   # 實驗設定與學生模型清單（student_vlms.yaml）
    ├── vlm_inputs/                     # 教師（凍結）／學生（可訓練）Prompt 與 Skills 快照
    ├── results/bootstrap_ci.json       # 最佳化前後差異的配對 bootstrap 信賴區間
    ├── tests/                          # 單元測試
    ├── requirements-lock.txt           # 實驗實際使用的完整鎖定版本
    ├── PROJECT_EXPLANATION.md          # 完整方法、評分公式與限制
    └── .env.example                    # 模型服務端點設定範本
```

> [!IMPORTANT]
> `skillopt_optimization/` 的程式會直接讀取同層的 `2026NCHC_Summer_Intern/` 與 `intern_dataset/`；`yolo_localization/config.yaml` 也以 `../intern_dataset/` 讀取資料。請保持 `training_stage/` 內的資料夾名稱與相對位置不變。

<br>

## 需求總覽

| 項目 | 資料前處理 | YOLO 訓練 | SkillOpt 最佳化 |
|---|---|---|---|
| 作業系統／排程 | Linux | Linux + Slurm | Linux + Slurm |
| Python | 3.9 以上 | 3.9 以上 | 3.10 以上（實測 3.12） |
| GPU | 不需要 | 1 張 NVIDIA GPU | smoke 2 張；正式實驗 1 + 2 ×（學生模型數）張，建議每張 80 GB 顯存 |
| 磁碟 | RefPath 影像 × 4（擴增） | 同左 + 訓練輸出 | 模型約 230 GB + 輸出 |
| 其他 | Pillow | Ultralytics | vLLM、Hugging Face 帳號（需取得 gated 模型授權） |

原實驗於 NCHC 國網 NANO4（`8gpus` partition）執行。實測套件版本：

| 環境 | 套件 |
|---|---|
| YOLO | Python 3.9.21、torch 2.5.1+cu121、torchvision 0.20.1、ultralytics 8.4.104 |
| SkillOpt | Python 3.12.13、vllm 0.26.0、torch 2.11.0、transformers 5.14.1、openai 2.50.0、huggingface-hub 1.25.1 |

完整的鎖定版本清單在 `yolo_localization/requirements-lock.txt`（53 個套件）與 `skillopt_optimization/requirements-lock.txt`（199 個套件）。`requirements.txt`／`pyproject.toml` 只寫最低版本；要重現論文數字，或日後新版套件不相容時，請改裝鎖定版本。

<br>

## 步驟 0：取得程式碼

```bash
git clone https://github.com/JianHuangLyu/Structured-Pathology-Image-Analysis-via-YOLO-Based-Abnormality-Detection-and-skill-optimization.git
cd Structured-Pathology-Image-Analysis-via-YOLO-Based-Abnormality-Detection-and-skill-optimization/training_stage
```

以下指令皆以 `training_stage/` 為起點。所有 Slurm 腳本的 `#SBATCH -A YOUR_PROJECT_ID` 為佔位字串，請改成自己的計畫錢包 ID，或在提交時以 `sbatch -A <計畫ID>` 覆寫（命令列參數優先於腳本內設定）。

<br>

## 步驟 1：資料前處理（兩部分共用）

### 1-1 放置原始資料

將 RefPath 的 `train.jsonl`、`testA.jsonl`、`testB.jsonl` 與原始影像放到 `intern_dataset/refpath/`（JSONL 中的 `image` 欄位需能以此資料夾為基準找到影像）。

### 1-2 建立環境

前處理只需要 Pillow。可直接共用步驟 2 的 YOLO 環境：

```bash
python3 -m venv yolo_localization/.venv
yolo_localization/.venv/bin/python -m pip install --upgrade pip
yolo_localization/.venv/bin/python -m pip install -r yolo_localization/requirements.txt
```

### 1-3 執行

```bash
cd data_preprocessing
sbatch -A <計畫ID> preprocessing.sh       # 或在計算節點直接執行：bash preprocessing.sh
```

腳本會自動啟用 `../yolo_localization/.venv`（可用 `VENV_DIR` 指定其他環境；資料位置可用 `DATA_DIR` 覆寫），並依序執行：

1. `preprocessing.py`：合併三份 JSONL → 依 `image_id + bbox + expression` 去重 → 複製影像到 `image/roi/` → 依 bbox 裁切到 `image/crop/` → 輸出 `refpath_merged.jsonl`
2. `refpath_augmentation.py`：每張影像產生原圖、左右翻轉、上下翻轉、上下＋左右翻轉四個版本並重新計算 bbox → 輸出最終訓練用 `refpath.jsonl`

完成後 `intern_dataset/refpath/refpath.jsonl` 應為 133,096 筆。

<br>

## 步驟 2：YOLO 異常區域定位訓練

### 2-1 建立環境

若步驟 1 已建立 `yolo_localization/.venv` 可略過。在 HPC 上請先安裝符合叢集 CUDA 版本的 PyTorch，再安裝其他套件：

```bash
cd yolo_localization
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 依叢集 CUDA 版本選擇，例如 CUDA 12.1：
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
# 或安裝實驗實際使用的鎖定版本（Python 3.9、CUDA 12.1，已含 torch 2.5.1+cu121，可略過上面的 torch 安裝）：
# python -m pip install -r requirements-lock.txt
python -c "import torch, ultralytics; print(torch.cuda.is_available(), ultralytics.__version__)"   # 應顯示 True
```

預訓練權重（`yolov8n.pt`、`yolo11s.pt`、`yolo26m.pt` 等）會在第一次訓練時由 Ultralytics 自動下載；計算節點不能連網時，請先在登入節點下載並放在 `yolo_localization/`。

### 2-2 訓練

```bash
cd yolo_localization

# 以 Slurm 提交（腳本會自動啟用 ./.venv）
sbatch -A <計畫ID> train_ablation.sh                                        # 依序訓練 config.yaml 中全部 9 個模型
sbatch -A <計畫ID> train_ablation.sh config.yaml --models yolo11s yolo11m   # 只訓練指定模型

# 或在 GPU 節點直接執行
python train_ablation.py --config config.yaml
```

- 第一次執行會先自動建立 YOLO 資料集（`yolo_prepared/`），只想建資料集可用 `--prepare-only`。以來源影像為單位做 80／10／10 deterministic hash 切分（種子 42），同一張原圖的擴增版本不會跨切分；原實驗結果為 train／val／test = 85,924／10,976／10,480 張影像（106,400／13,652／13,040 個 bbox）
- 超參數集中在 `config.yaml` 的 `parameters` 區塊（預設 50 epochs、imgsz 1024、batch 8、AdamW、cosine LR、early stopping patience 12）
- 訓練中斷後重跑相同指令會從 `last.pt` 自動續訓；相同設定已完成則略過，需要重新訓練請加 `--force-new-run`
- 每個 run 存在 `yolo_ablation_results/<模型>/run_<時間>_<設定 hash>/`，不會覆蓋舊結果

### 2-3 評估與彙整

每個模型訓練完成後會自動以 test split 評估（`test_metrics.json`）。全部完成後彙整：

```bash
python summarize_ablation.py --config config.yaml
```

會在 `yolo_ablation_results/summaries/summary_<時間>/` 產生 `ablation_summary.csv`、`backbone_metric_comparison.png`、`parameters_vs_map.png`。

### 2-4 推論

```bash
python predict.py \
  --model yolo_ablation_results/yolo11m/<run>/weights/best.pt \
  --source path/to/roi_or_folder \
  --imgsz 1024 --conf 0.25 --device 0
```

### 2-5 框選結果視覺化（選用）

[`visual_yolo_localization/`](yolo_localization/visual_yolo_localization/) 會把 9 個模型對同一張影像的預測框各畫成一張圖，並標示與 GT 的 IoU，可用於簡報或質性比較。影像與權重需自行放入，步驟見其 [README](yolo_localization/visual_yolo_localization/README.md)：

```bash
cd yolo_localization
python visual_yolo_localization/run_localization.py --validate-only   # 只檢查輸入，不載入模型
python visual_yolo_localization/run_localization.py --device 0
```

### 2-6 實驗結果

| 模型 | 參數量（M） | Precision | Recall | mAP50 | mAP50–95 | F1 score |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.0 | 68.7% | 77.6% | 77.8% | 63.8% | 0.729 |
| YOLOv8s | 11.1 | 66.7% | 80.0% | 73.7% | 61.2% | 0.727 |
| YOLOv8m | 25.8 | 74.0% | 79.6% | 81.8% | 68.8% | 0.767 |
| YOLO11n | 2.6 | 74.9% | 79.5% | 84.4% | 68.8% | 0.771 |
| **YOLO11s** | **9.4** | **77.2%** | <ins>80.3%</ins> | <ins>86.5%</ins> | <ins>71.8%</ins> | <ins>0.787</ins> |
| **YOLO11m** | **20.0** | <ins>76.8%</ins> | **81.7%** | **86.6%** | **72.6%** | **0.792** |
| YOLO26n | 2.4 | 74.9% | 78.4% | 83.9% | 68.2% | 0.766 |
| YOLO26s | 9.5 | 76.0% | 79.8% | 85.2% | 70.1% | 0.779 |
| YOLO26m | 20.4 | 72.1% | 77.4% | 80.5% | 64.8% | 0.746 |

粗體為最佳、底線為次佳；參數量為訓練後單類別模型的實際參數數。原始數據與比較圖見 [`yolo_localization/results/`](yolo_localization/results/)。

<br>

## 步驟 3：教師引導的學生 Prompt／Skill 最佳化（SkillOpt）

### 方法概要

- **教師模型**：MedGemma 1.5 4B，權重凍結，產生固定的結構化輸出參考，同時作為 SkillOpt 的最佳化器
- **學生模型**：Gemma4 31B、Mistral Small 3.1 24B 等通用 VLM，權重凍結
- **可訓練參數**：Prompt 與 Skills 兩個互斥分支，分別最佳化以進行元件消融
- **評分**：Soft Score，綜合 JSON Schema 合法性、欄位 Token F1、狀態欄位正確性、可見證據一致性、摘要一致性與禁止性輸出避免

每個「學生模型 × 元件」的流程：

```mermaid
flowchart LR
    A[資料切分<br>prepare_dataset] --> B[教師參考<br>generate_teacher_references]
    B --> C[凍結驗證<br>validate_teacher_freeze]
    C --> D[最佳化前測試<br>baseline_test]
    D --> E[SkillOpt 訓練<br>skillopt_train]
    E --> F[最佳化後測試<br>final_test]
    F --> G[輸出最佳版本<br>best_skill.md]
```

### 3-1 建立環境

**方式一：交給 `main.sh` 自動建立（建議）**

`main.sh` 依序尋找 `skillopt_optimization/.runtime/skillopt-py312/bin/python`、`skillopt_optimization/.venv/bin/python`、系統 `python3.10`。都找不到時會執行 `module load miniconda3/26.1.1`（NCHC 模組名稱），以 conda-forge 建立 Python 3.12 環境，並自動安裝本專案、vLLM、Hugging Face 用戶端與 Ninja。

**方式二：手動建立（非 NCHC 叢集或沒有 `module` 指令時）**

```bash
cd skillopt_optimization
conda create -y -p .runtime/skillopt-py312 --override-channels -c conda-forge python=3.12 pip
.runtime/skillopt-py312/bin/python -m pip install --upgrade pip
.runtime/skillopt-py312/bin/python -m pip install -e ".[huggingface,serve,dev]"
# 或安裝實驗實際使用的鎖定版本：
# .runtime/skillopt-py312/bin/python -m pip install -r requirements-lock.txt
# .runtime/skillopt-py312/bin/python -m pip install -e . --no-deps
.runtime/skillopt-py312/bin/vllm --version        # 確認 vLLM 可執行
```

建在 `.runtime/skillopt-py312/` 的環境會被 `main.sh` 及 Phi-3.5 相關腳本自動使用。

### 3-2 Hugging Face 授權

模型會在第一次執行時自動下載到 `skillopt_optimization/models/`。下列為 gated 模型，請先登入 Hugging Face 網站，在各模型頁面同意授權條款：

- `google/medgemma-1.5-4b-it`（教師）
- `google/gemma-4-31B-it`
- `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
- `Qwen/Qwen3-VL-32B-Instruct`、`microsoft/Phi-3.5-vision-instruct`（選用學生模型）

接著登入，token 會存在 `~/.cache/huggingface/token`，`main.sh` 會自動讀取：

```bash
.runtime/skillopt-py312/bin/hf auth login
```

也可改用環境變數 `HF_TOKEN`，或以 `HF_TOKEN_FILE=/path/to/token` 指定 token 檔案。

### 3-3 設定 `.env`

```bash
cp .env.example .env
```

預設值即可直接使用：教師在 port 8100、學生在 port 8200，由自動 runner 啟動本機 vLLM 服務，不需要任何雲端 API key。若 `.env` 不存在，`main.sh` 會自動從範本複製。`.env` 已列入 `.gitignore`，請勿提交。

### 3-4 預演（不需 GPU、不下載模型）

先確認資料、Prompt／Skills 快照與執行計畫都正確：

```bash
cd skillopt_optimization
.runtime/skillopt-py312/bin/python run.py vlm-inputs validate          # 應顯示 VLM INPUT SNAPSHOT VALIDATION: PASSED
.runtime/skillopt-py312/bin/python main.py all --profile smoke --models gemma4_31b --dry-run
```

`--dry-run` 只會列出每個階段將執行的指令，不會啟動模型。

### 3-5 正式執行

請在 `skillopt_optimization/` 目錄下提交（`main.sh` 以提交目錄定位專案，也可以 `PROJECT_ROOT` 指定）：

```bash
cd skillopt_optimization

# 1) smoke：1,000 筆小規模驗證，2 張 GPU（GPU 0 教師、GPU 1 學生）
sbatch -A <計畫ID> --gres=gpu:2 main.sh --profile smoke --models gemma4_31b

# 2) 正式實驗：完整資料，教師 GPU 0 + 每個「學生 × 元件」各 1 張 GPU
sbatch -A <計畫ID> --gres=gpu:5 main.sh --profile one_week --confirm-full \
    --models gemma4_31b mistral_small_3_1_24b
```

| Profile | 資料量 | 資料夾 | 用途 |
|---|---|---|---|
| `smoke` | 1,000 筆 | `data/pathology_smoke` | 檢查流程能否跑通 |
| `pilot` | 5,000 筆 | `data/pathology_pilot` | 小規模試驗 |
| `one_week` | 全部 | `data/pathology_morphology` | 正式實驗，學生模型平行執行（需 `--confirm-full`） |
| `full` | 全部 | `data/pathology_morphology` | 正式實驗，學生模型依序執行（需 `--confirm-full`） |

- 正式實驗的切分以來源影像為單位（種子 2026），train／val／test = 106,076／13,556／13,464 筆；與 YOLO 的切分種子不同，兩者測試集並非同一批資料
- 未指定 `--models` 時會跑 [`configs/pathology_morphology/student_vlms.yaml`](skillopt_optimization/configs/pathology_morphology/student_vlms.yaml) 內所有學生模型；可用 `--components skill` 或 `--components prompt` 只跑單一分支
- `one_week` 會同時執行 min(6, 學生模型數 × 元件數) 個組合，需要 1 + 該數量張 GPU；GPU 不足時加上 `--parallel-student-cells <N>` 減少平行數
- `main.sh` 預設申請 7 張 GPU，命令列的 `--gres` 會覆寫此設定；請依叢集修改 partition 與時間上限
- 接近 Slurm 時間上限時，`main.sh` 會自動 requeue 並從中斷處續跑；結束時會檢查所有組合是否完成，未完成會再 requeue（最多 3 次）
- 也可在已分配 GPU 的互動節點直接執行 `bash main.sh --profile smoke`

### 3-6 分步執行（除錯用）

`run.py` 提供各階段的子命令，參數可用 `--help` 查看：

| 子命令 | 對應程式 | 功能 |
|---|---|---|
| `prepare` | `Tools/prepare_pathology_dataset.py` | 建立固定的 train／val／test 切分 |
| `vlm-inputs` | `Tools/manage_vlm_inputs.py` | 建立／驗證教師與學生 Prompt、Skills 快照 |
| `teacher` | `Tools/generate_teacher_references.py` | 產生並凍結教師參考輸出 |
| `validate` | `Tools/validate_pathology_dataset.py` | 驗證切分、影像與參考檔 |
| `validate-freeze` | `Tools/validate_teacher_freeze.py` | 確認教師設定與參考未被改動 |
| `train` | `Tools/run_pathology_skillopt.py` | 執行 SkillOpt 訓練 |
| `evaluate` | `Tools/evaluate_pathology_skill.py` | 在固定切分上評估最佳化結果 |
| `predict` | `Tools/predict_student.py` | 學生模型推論 |
| `ablation` | `Tools/run_vlm_ablation.py` | 多學生模型 Prompt／Skill 消融（使用外部端點） |
| `completion` | `Tools/check_automatic_completion.py` | 檢查實驗是否全部完成 |

底層訓練與評估入口為 `scripts/train.py`、`scripts/eval_only.py`，YAML 中任一鍵值都能由命令列覆寫。

### 3-7 結果位置

```text
skillopt_optimization/outputs/vlm_ablation/<profile>/seed_2026/
├── <學生模型>/<skill|prompt>/seed_2026/
│   ├── baseline_test/            # 最佳化前測試
│   ├── final_test/               # 最佳化後測試
│   ├── skillopt/best_skill.md    # 最佳化後的 Prompt 或 Skill
│   └── pipeline_summary.json     # 前後指標比較
└── automatic_summary_*.json      # 整體執行摘要
```

### 3-8 實驗結果

完整測試集 13,464 筆：

| 學生模型 | 最佳化對象 | Soft Score | Schema 合法率 | Schema 違規案例數 | 禁止性輸出案例數 |
|---|---|---:|---:|---:|---:|
| Mistral Small 3.1 | Skills | 0.0543 → 0.2685 | 10.22% → 83.33% | 12,088 → 2,245 | 37 → 11 |
| Mistral Small 3.1 | Prompt | 0.0190 → 0.1942 | 10.83% → 99.29% | 12,006 → 95 | 35 → 84 |
| Gemma4 | Skills | 0.4272 → 0.4300 | 95.68% → 95.94% | 581 → 546 | 209 → 161 |
| Gemma4 | Prompt | 0.1670 → 0.1691 | 95.35% → 97.34% | 626 → 358 | 200 → 255 |

禁止性輸出是指輸出了診斷、病灶名稱或良惡性判定的案例。Skills 分支在兩個模型上都降低了禁止性輸出，Prompt 分支則都上升，因此最佳化後的輸出仍須由專業人員審查。完整方法、評分公式與限制見 [`PROJECT_EXPLANATION.md`](skillopt_optimization/PROJECT_EXPLANATION.md)。

`slurm_phi35_*.sh` 為 Phi-3.5 Vision 學生模型的加速版實驗腳本；該實驗只完成最佳化前的 baseline 測試，未完成訓練與最佳化後測試，因此不列入結果。

### 3-9 統計檢定

以逐筆分數對「最佳化後 − 最佳化前」做 10,000 次配對 bootstrap，得到 95% 信賴區間（比率指標以百分點表示，區間不含 0 代表在此測試集上差異顯著）：

| 學生模型 | 最佳化對象 | Soft Score 變化 | Schema 合法率 | 欄位內容相似度 | 禁止性輸出率 |
|---|---|---:|---:|---:|---:|
| Mistral Small 3.1 | Skills | +0.2143 [+0.2102, +0.2184] | +73.11 [+72.29, +73.93] | -1.94 [-2.16, -1.73] | -0.19 [-0.29, -0.10] |
| Mistral Small 3.1 | Prompt | +0.1751 [+0.1710, +0.1794] | +88.47 [+87.92, +89.01] | +7.59 [+7.38, +7.79] | +0.36 [+0.21, +0.52] |
| Gemma4 | Skills | +0.0029 [+0.0010, +0.0047] | +0.26 [+0.01, +0.51] | +0.22 [+0.14, +0.29] | -0.36 [-0.62, -0.10] |
| Gemma4 | Prompt | +0.0021 [+0.0009, +0.0033] | +1.99 [+1.70, +2.27] | -0.05 [-0.11, +0.01] | +0.41 [+0.12, +0.70] |

此檢定只反映測試樣本的抽樣變異，不包含最佳化過程本身的隨機性；目前每組只以種子 2026 執行一次，Gemma4 這類小幅增益仍需多種子重複實驗確認。完整數值在 [`results/bootstrap_ci.json`](skillopt_optimization/results/bootstrap_ci.json)，重新計算方式：

```bash
cd skillopt_optimization
R=outputs/vlm_ablation/one_week/seed_2026
.runtime/skillopt-py312/bin/python Tools/bootstrap_significance.py \
    $R/mistral_small_3_1_24b/skill/seed_2026 $R/mistral_small_3_1_24b/prompt/seed_2026 \
    $R/gemma4_31b/skill/seed_2026 $R/gemma4_31b/prompt/seed_2026 \
    --output results/bootstrap_ci.json
```

<br>

## 測試

```bash
cd skillopt_optimization
PYTHONPATH=.:tests .runtime/skillopt-py312/bin/python -m unittest discover -s tests
```

不放資料時應顯示 `OK (skipped=1)`；略過的測試需要已建立的 `data/pathology_morphology` 測試切分。YOLO 視覺化工具的測試（需 Ultralytics 環境）：

```bash
cd yolo_localization/visual_yolo_localization
../.venv/bin/python -m unittest discover -s tests
```

GitHub Actions 的 `training-stage` job 會在每次 push 時安裝 SkillOpt 套件、檢查所有 shell 腳本語法、驗證 Prompt／Skills 快照，並執行上述 SkillOpt 測試。

<br>

## 常見問題

| 狀況 | 處理方式 |
|---|---|
| `ERROR: ... is not the skillopt_optimization directory` | 請先 `cd skillopt_optimization` 再 `sbatch`，或設定 `export PROJECT_ROOT=/絕對路徑/skillopt_optimization` |
| `ERROR: the NCHC module command is unavailable` | 叢集沒有 `module` 指令，請改用 3-1 方式二手動建立環境 |
| 模型下載出現 401／403 | 尚未在 Hugging Face 同意該模型授權，或 token 未設定（見 3-2） |
| vLLM 啟動失敗或 CUDA OOM | 確認每張 GPU 至少有 80 GB 可用顯存；服務 log 在 `outputs/.../service/vllm.log` |
| YOLO 找不到資料 | 確認 `intern_dataset/refpath/refpath.jsonl` 存在，或把 `config.yaml` 的 `datasets[].root` 改為絕對路徑 |
| `sbatch: error: invalid account` | 未將 `YOUR_PROJECT_ID` 換成自己的計畫錢包 ID，或未以 `sbatch -A` 指定 |

<br>

## 注意事項

- 所有 Slurm 腳本的 partition（`8gpus`）、GPU 數量與時間上限都是 NCHC NANO4 的設定，請依自己的叢集調整
- 學生模型清單與 vLLM 參數在 `configs/pathology_morphology/student_vlms.yaml`；SkillOpt 超參數在 `configs/pathology_morphology/default.yaml`
- 授權：本 repo 為 MIT；`skillopt_optimization/` 改自 Microsoft SkillOpt（MIT，原授權保留於其 `LICENSE`）；YOLO 使用的 Ultralytics 為 AGPL-3.0；各模型與 RefPath 資料集條款見 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)
- 本系統為研究用途的非診斷性工具，所有模型輸出須由合格專業人員複核
