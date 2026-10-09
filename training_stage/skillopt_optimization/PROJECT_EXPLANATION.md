# 以自然語言元件最佳化提升病理影像 VLM 的結構化形態分析

## NCHC Pathology SkillOpt：IEEE 論文式專案說明

> **文件版本：** 2.0  
> **更新日期：** 2026-08-13  
> **結果快照：** 2026-08-13 00:14 (Asia/Taipei)  
> **軟體版本：** `intern-proj-skillopt 0.2.0`  
> **專案根目錄：** `<REPO>/training_stage/skillopt_optimization`

---

### Abstract—

本專案研究在不更新視覺語言模型（Vision-Language Model, VLM）權重的條件下，能否只透過自然語言控制元件的最佳化，提高病理影像區域（region of interest, ROI）的結構化形態分析品質。系統以凍結的 MedGemma 1.5 4B 產生固定教師參考，並同時作為 SkillOpt 最佳化器；學生模型包含 Gemma 4 31B、Qwen3-VL 32B 與 Mistral Small 3.1 24B。實驗將可訓練控制層分為 `Skill` 與 `Prompt` 兩個互斥分支，在固定資料切分、輸出 schema、教師參考與隨機種子下進行元件消融。主要指標為帶阻斷條件的 soft score，另報告 schema validity、field similarity 與 schema violations。於 2026-08-13 的正式測試快照中，六個模型—元件組合已有四組完成；Mistral 的 Skill 與 Prompt 分支 soft score 分別提升 0.2143 與 0.1751，Gemma 分別提升 0.0029 與 0.0021，Qwen 兩分支正在執行最終測試。本文件以可重現實驗報告形式整理研究問題、系統方法、評估公式、目前結果、執行流程與限制。

### Index Terms—

Pathology image analysis, vision-language model, prompt optimization, skill optimization, structured output, ablation study, weak supervision.

---

## I. INTRODUCTION

### A. Motivation

病理 ROI 的分析輸出不僅要描述影像內容，也必須符合固定 JSON schema、避免超出可見證據的推論，並在多個欄位中維持一致性。直接微調大型 VLM 成本高，且容易同時改變模型能力與輸出行為，使改善來源難以歸因。本專案因此固定模型權重，只更新外部自然語言元件：

- `Prompt`：定義任務、輸出流程、證據限制與整體報告規則。
- `Skill`：提供特定形態學分析模組的細部推理與欄位填寫規則。

### B. Research Question

在相同學生模型、資料、教師參考與評估器下，分別最佳化 Prompt 或 Skill，是否能改善結構化輸出品質？改善主要來自內容相似度，還是格式與 schema 遵循能力？

### C. Contributions

本專案的主要貢獻如下：

1. 建立凍結教師、固定資料切分與鎖定 schema 的可重現病理 VLM 最佳化流程。
2. 將 Prompt 與 Skill 分開最佳化，形成元件層級的消融實驗。
3. 建立同時涵蓋內容、狀態、證據一致性與禁止輸出的複合評估函數。
4. 在三個不同學生 VLM 上建立 (3\times2) 正式實驗矩陣。
5. 提供 Slurm 續跑、完整性稽核與輸出快照機制，支援長時間 HPC 作業。

### D. Intended Use and Safety Boundary

本系統用於研究結構化形態描述與自然語言控制元件最佳化，不是臨床診斷系統。輸出不得補造影像外資訊、病人資料、切片層級結論、分子資訊、預後或治療建議；任何臨床應用仍需病理專家驗證。

---

## II. PROBLEM FORMULATION

### A. Dataset and Model Output

資料集表示為

$$
\mathcal{D}=\{(x_i,r_i,e_i,y_i)\}_{i=1}^{N},
\tag{1}
$$

其中 (x_i) 為 ROI 影像，(r_i) 為 ROI／來源路徑資訊，(e_i) 為只提供教師端使用的 expression 輔助資訊，(y_i) 為凍結教師產生的結構化參考。學生模型只看到 (x_i) 與不含 expression 的 (r_i)。

令學生 VLM 為 (f_{\theta})，模型權重 (\theta) 全程固定；Prompt 為 (p)，Skill 集合為 (\mathcal{S})，鎖定輸出 schema 為 (\Omega)。預測為

$$
\hat{y}_i=f_{\theta}(x_i,r_i;p,\mathcal{S},\Omega).
\tag{2}
$$

### B. Component-wise Optimization

每次實驗只允許一個元件 (c\in\{p,s_t\}) 更新，其中 (s_t) 是目標 Skill；其餘控制元件、學生模型與教師參考皆固定。最佳化目標為

$$
c^{*}=\arg\max_{c\in\mathcal{C}}\frac{1}{|\mathcal{D}_{\mathrm{val}}|}
\sum_{i\in\mathcal{D}_{\mathrm{val}}}
S\!\left(f_{\theta}(x_i,r_i;c),y_i\right).
\tag{3}
$$

若候選元件 (c') 在 selection set 上的 gate soft score 嚴格高於現行元件 (c)，候選才會被接受：

$$
c\leftarrow
\begin{cases}
c', & \bar{S}_{\mathrm{gate}}(c')>\bar{S}_{\mathrm{gate}}(c),\\
c, & \text{otherwise}.
\end{cases}
\tag{4}
$$

此設計使實驗比較的是自然語言元件，而不是模型微調。

---

## III. SYSTEM ARCHITECTURE

### A. End-to-End Flow

```text
RefPath JSONL + ROI image
          │
          ├── Teacher input: ROI + expression context
          │        └── Frozen MedGemma → fixed JSON reference
          │
          └── Student input: same ROI, expression removed
                   └── Frozen Student VLM
                        + fixed output schema
                        + Prompt or target Skill candidate
                              │
                              ├── structured prediction
                              ├── composite evaluator
                              └── SkillOpt reflection / patch / gate
```

### B. Model Roles

| Role | Registry key | Hugging Face model | Parameters | Trainability |
|---|---|---|---:|---|
| Teacher and optimizer | `medgemma_teacher` | `google/medgemma-1.5-4b-it` | 4B | Frozen |
| Student | `gemma4_31b` | `google/gemma-4-31B-it` | 31B | Frozen |
| Student | `qwen3_vl_32b` | `Qwen/Qwen3-VL-32B-Instruct` | 32B | Frozen |
| Student | `mistral_small_3_1_24b` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | 24B | Frozen |

MedGemma 產生固定 reference，也分析學生失敗案例並提出文字補丁；它不作為本實驗的學生模型。學生 VLM 的權重不更新，SkillOpt 只更新 Prompt 或指定 Skill 的 Markdown 文字。

### C. Control Layer

每一個 Teacher／Student 輸入快照包含：

- 9 個 Prompt 控制檔；
- 20 個 Skills，其中 9 個為 required、11 個為 conditional；
- 1 份共享且鎖定的 output schema。

因此快照驗證所稱的 29 個控制檔，指 9 個 Prompt 檔加 20 個 Skill 檔；schema 另外以雜湊鎖定。控制層的設計與欄位關係另見 [`../2026NCHC_Summer_Intern/project_explain.md`](../2026NCHC_Summer_Intern/project_explain.md)。

關鍵完整性雜湊如下：

| Artifact | SHA-256 |
|---|---|
| Locked output schema | `2f5cdea3ab8846bef8e17dc9cf1715511e330d4129feb4410d974fda1006134c` |
| Frozen teacher runtime context | `97b680fa8659f4b2af8d9f96cd00c8a31a7bc1c49f560c294f808bf0dbd9980e` |

### D. Runtime Context Composition

模型執行時的自然語言上下文可寫成

$$
C_i=P_{\mathrm{task}}\oplus P_{\mathrm{safety}}\oplus
P_{\mathrm{schema}}\oplus P_{\mathrm{workflow}}\oplus
\bigoplus_{s\in A_i}\!s,
\tag{5}
$$

其中 (\oplus) 表示依固定順序串接，(A_i) 為該樣本啟用的 required 與 conditional Skills。條件式 Skill 是否啟用由資料／路由規則決定，不代表所有樣本都同時使用 20 個 Skills。

### E. Branch Isolation

- **Skill branch：** 只替換 `Skills/Cellular_Cytoplasmic_and_Nuclear_Morphology.md`，Prompt 與其他 Skills 固定。
- **Prompt branch：** 只替換 `Prompt/Prompt.md`，全部 Skills 固定。
- **Teacher branch：** 所有控制檔與 references 唯讀。
- **Schema：** Teacher 與 Student 共用同一鎖定版本。

這是 component-wise ablation，而非「同時把 Skill 和 Prompt 都餵入 baseline 後一起更新」。兩個分支本來都需要完整控制層才能執行，但每次只有指定元件可變。

---

## IV. DATA AND EXPERIMENTAL SETUP

### A. RefPath Dataset

| Item | Value |
|---|---|
| Source | `../intern_dataset/refpath/refpath.jsonl` |
| Source SHA-256 | `4bad75cb6454dc8ad9a7fedb302d42e54fbfadab0db6569fed3a121e65766aa9` |
| Rows | 133,096 |
| Source groups | 26,845 |
| Train | 106,076 |
| Validation | 13,556 |
| Test | 13,464 |
| Split seed | 2026 |

資料以來源群組為單位切分，避免相同來源的 ROI 跨越 train、validation 與 test。對群組鍵 (g) 定義

$$
u(g)=\frac{\operatorname{int}_{64}
\left(\operatorname{SHA256}(\texttt{seed}:g)_{0:8}\right)}{2^{64}},
\tag{6}
$$

並依下式決定 split：

$$
\operatorname{split}(g)=
\begin{cases}
\mathrm{train}, & u(g)<0.8,\\
\mathrm{validation}, & 0.8\leq u(g)<0.9,\\
\mathrm{test}, & u(g)\geq0.9.
\end{cases}
\tag{7}
$$

此 SHA-256 群組切分是確定性的；相同資料、群組鍵與 seed 會產生相同 manifest。

### B. Teacher Freeze and Leakage Control

教師先看到 ROI 與 expression context，產生 133,096 筆固定 JSON references。學生只看到同一 ROI 及移除 expression 的輸入。references 生成後不再因學生模型、Prompt 或 Skill 分支而改變；啟動正式實驗前會驗證 reference manifest、教師 context 與 schema 雜湊。

### C. One-Week Profile

| Hyperparameter | Value |
|---|---:|
| Epochs | 1 |
| Training batch size | 2,048 |
| Steps | 52 |
| Selection items per gate | 64 |
| Full test items | 13,464 |
| Minibatch size | 64 |
| Merge batch size | 64 |
| Analyst workers | 16 |
| Slow-update samples | 64 |
| Experiment seed | 2026 |
| Gate metric | Soft score |

### D. Formal Ablation Matrix

三個學生模型分別執行 Skill 與 Prompt 分支，共六個獨立 cell：

| Student | Skill | Prompt |
|---|:---:|:---:|
| Gemma 4 31B | ✓ | ✓ |
| Qwen3-VL 32B | ✓ | ✓ |
| Mistral Small 3.1 24B | ✓ | ✓ |

兩個分支的計分範圍不同：Skill 分支只評估 `Findings.Cellular_Cytoplasmic_and_Nuclear_Morphology`；Prompt 分支評估 Prompt 所映射欄位的聯集。因此可在同一分支內比較 baseline 與 final，也可比較改善量 (\Delta)，但不宜把 Skill 與 Prompt 的絕對 soft score 解讀為同一難度下的直接排名。

### E. Compute Environment

每個生產 Slurm 作業使用 1 node、84 CPUs、512 GB RAM、7 張 NVIDIA H200，wall time 為 48 小時。GPU 0 執行凍結 MedGemma／optimizer，三個學生 cell 各使用 2 張 GPU。生產作業啟用 `--requeue`，並在時間到期前 300 秒接收 `USR1` 以保存狀態後續跑。

---

## V. EVALUATION METHODOLOGY

### A. Field-Level Similarity

字串欄位經正規化與 tokenization 後，以 token multiset overlap 計算 precision 與 recall。若匹配 token 數為 (m)，預測與參考 token 數分別為 (n_p,n_r)，則

$$
P=\frac{m}{n_p},\qquad R=\frac{m}{n_r},\qquad
F_1=\frac{2PR}{P+R}.
\tag{8}
$$

數值欄位採相對誤差相似度：

$$
s_{\mathrm{num}}(\hat{v},v)=
\max\!\left(0,1-\frac{|\hat{v}-v|}{\max(|v|,1)}\right).
\tag{9}
$$

布林值採 exact match；dictionary 對 key 聯集遞迴取平均；list 以 greedy best matching 對齊，並對遺漏或額外項目施加懲罰。

### B. Raw Soft Score

每筆樣本的未阻斷 soft score 為六項指標的加權和：

$$
S_{\mathrm{raw}}=
0.10S_{\mathrm{schema}}+
0.40S_{\mathrm{field}}+
0.20S_{\mathrm{status}}+
0.15S_{\mathrm{visible}}+
0.10S_{\mathrm{summary}}+
0.05S_{\mathrm{prohibited}}.
\tag{10}
$$

各項意義如下：

| Term | Weight | Meaning |
|---|---:|---|
| Schema validity | 0.10 | JSON 可解析且符合鎖定 schema |
| Field-value similarity | 0.40 | 計分欄位與教師 reference 的值相似度 |
| Status accuracy | 0.20 | integrated analysis status 是否正確 |
| Visible-evidence consistency | 0.15 | 描述是否受 ROI 可見證據支持 |
| Summary consistency | 0.10 | summary 與 findings 是否一致 |
| Prohibited-output avoidance | 0.05 | 是否避免診斷、預後等禁止內容 |

### C. Blockers and Effective Soft Score

令 (b_i=1) 表示樣本出現任一 blocker：invalid JSON、schema violation、缺少計分路徑、prohibited output，或 Skill contract violation。有效 soft score 為

$$
S_i=(1-b_i)S_{\mathrm{raw},i}.
\tag{11}
$$

也就是說，即使部分文字相似，只要觸發 blocker，該筆 soft score 直接歸零。

### D. Hard Score

hard score 使用門檻 (\tau=0.85)：

$$
H_i=\mathbb{1}\!\left[b_i=0\ \land\ S_{\mathrm{raw},i}\geq0.85\right].
\tag{12}
$$

因此 hard score 遠比 field similarity 嚴格，要求格式、內容與安全限制同時通過。

### E. Dataset Aggregation and Improvement

在含 (N) 筆樣本的 split 上，平均 soft 與 hard score 為

$$
\bar{S}=\frac{1}{N}\sum_{i=1}^{N}S_i,
\qquad
\bar{H}=\frac{1}{N}\sum_{i=1}^{N}H_i.
\tag{13}
$$

最佳化前後改善量為

$$
\Delta\bar{S}=\bar{S}_{\mathrm{final}}-\bar{S}_{\mathrm{baseline}}.
\tag{14}
$$

表格中的 (\Delta) 由未四捨五入的正式值計算，因此可能與畫面上四位小數直接相減有 0.0001 的差異。

### F. Schema Metrics

schema validity 百分比是通過 schema 驗證的樣本比例：

$$
\mathrm{SchemaValidity}(\%)=
100\times\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}[\hat{y}_i\models\Omega].
\tag{15}
$$

schema violations 是未通過的樣本數：

$$
V_{\mathrm{schema}}=
\sum_{i=1}^{N}\mathbb{1}[\hat{y}_i\not\models\Omega].
\tag{16}
$$

對固定 (N) 而言，validity 越高通常代表 violations 越少；百分比描述比例，violations 描述實際失敗筆數。

---

## VI. RESULTS AND CURRENT STATUS

### A. Completion Snapshot

截至 2026-08-13 00:14，六組正式實驗的訓練均已完成 52/52 steps。Mistral 與 Gemma 的四組 pipeline 已完成 baseline test、最佳化與 final test；Qwen 的 Skill 與 Prompt 已完成訓練及 baseline test，兩組 final test 仍在 Slurm 作業 `241124` 與 `241171` 中執行。故可投稿式彙整的正式完成度為 **4/6（66.7%）**，訓練完成度為 **6/6（100%）**。

### B. Main Test Results

**TABLE I  FULL-TEST SOFT SCORE BEFORE AND AFTER COMPONENT OPTIMIZATION**

| Student | Component | Baseline Soft | Final Soft | \(\Delta\) Soft | Status |
|---|---|---:|---:|---:|---|
| Mistral Small 3.1 24B | Skill | 0.0543 | 0.2685 | **+0.2143** | Complete |
| Mistral Small 3.1 24B | Prompt | 0.0190 | 0.1942 | **+0.1751** | Complete |
| Gemma 4 31B | Skill | **0.4272** | **0.4300** | +0.0029 | Complete |
| Gemma 4 31B | Prompt | **0.1670** | 0.1691 | +0.0021 | Complete |
| Qwen3-VL 32B | Skill | 0.3369 | — | — | Final test running |
| Qwen3-VL 32B | Prompt | 0.1551 | — | — | Final test running |

### C. Schema Validity

**TABLE II  SCHEMA VALIDITY BEFORE AND AFTER COMPONENT OPTIMIZATION**

| Student | Component | Baseline | Final | Change |
|---|---|---:|---:|---:|
| Mistral Small 3.1 24B | Skill | 10.22% | 83.33% | **+73.11 pp** |
| Mistral Small 3.1 24B | Prompt | 10.83% | **99.29%** | **+88.46 pp** |
| Gemma 4 31B | Skill | 95.68% | 95.94% | +0.26 pp |
| Gemma 4 31B | Prompt | 95.35% | 97.34% | +1.99 pp |
| Qwen3-VL 32B | Skill | 96.83% | — | — |
| Qwen3-VL 32B | Prompt | 97.91% | — | — |

### D. Field Similarity

**TABLE III  FIELD-VALUE SIMILARITY BEFORE AND AFTER COMPONENT OPTIMIZATION**

| Student | Component | Baseline | Final | Change |
|---|---|---:|---:|---:|
| Mistral Small 3.1 24B | Skill | 20.38% | 18.43% | −1.95 pp |
| Mistral Small 3.1 24B | Prompt | 19.50% | **27.09%** | **+7.59 pp** |
| Gemma 4 31B | Skill | **33.76%** | **33.98%** | +0.22 pp |
| Gemma 4 31B | Prompt | **25.14%** | 25.09% | −0.05 pp |
| Qwen3-VL 32B | Skill | 25.97% | — | — |
| Qwen3-VL 32B | Prompt | 23.37% | — | — |

### E. Schema Violations

**TABLE IV  NUMBER OF SCHEMA-VIOLATING TEST SAMPLES**

| Student | Component | Baseline | Final | Reduction |
|---|---|---:|---:|---:|
| Mistral Small 3.1 24B | Skill | 12,088 | 2,245 | 9,843 |
| Mistral Small 3.1 24B | Prompt | 12,006 | 95 | 11,911 |
| Gemma 4 31B | Skill | 581 | 546 | 35 |
| Gemma 4 31B | Prompt | 626 | 358 | 268 |
| Qwen3-VL 32B | Skill | 427 | — | — |
| Qwen3-VL 32B | Prompt | 282 | — | — |

### F. Interpretation

1. **Mistral 的主要改善來自結構遵循。** 兩分支的 schema validity 大幅上升，並帶動有效 soft score；特別是 Prompt 分支，violations 由 12,006 降至 95。
2. **Skill 與 Prompt 改善的機制不同。** Mistral Skill 的 field similarity 下降 1.95 pp，但 soft score 仍大幅上升，說明 blocker 消除與結構正確性足以提高整體分數；Prompt 則同時改善格式與欄位相似度。
3. **Gemma 的 baseline 已高。** 其 schema validity 原本約 95%，最佳化後 soft score 只小幅增加，顯示可改善空間較小。
4. **不同分支不宜只比絕對 soft。** Skill 與 Prompt 的 scoring paths 不同；研究結論應優先使用同一 cell 的 before／after 與 (\Delta)。
5. **Qwen 尚不能報 final 結論。** 目前只能使用 baseline 作為預備結果，需等待兩組 final test 與 `pipeline_summary.json` 落盤後再更新正式表格。

以上為單一 seed 的觀察，尚未進行統計顯著性檢定；「改善」只描述本次測試集的數值變化。

---

## VII. IMPLEMENTATION AND REPRODUCIBILITY

### A. Repository Layout

```text
intern_proj_skillopt/
├── main.py, run.py, main.sh             # CLI 與 Slurm 入口
├── pyproject.toml                       # Python 套件與相依性
├── configs/pathology_morphology/        # 模型、資料與評估設定
├── data/pathology_morphology/           # 固定 split 與 teacher references
├── vlm_inputs/
│   ├── teacher/                         # 凍結控制層
│   ├── student/                         # 學生初始控制層
│   └── branch_integrity.json            # 分支完整性資料
├── skillopt/                            # SkillOpt 核心實作
├── scripts/                             # train / eval entry points
├── Tools/                               # 準備、驗證、執行、稽核工具
├── tests/                               # 自動化測試
└── outputs/vlm_ablation/one_week/seed_2026/
    └── <student>/<component>/seed_2026/ # 每個正式 cell 的產物
```

### B. Installation

需求為 Python 3.10 以上。基本安裝：

```bash
cd <REPO>/training_stage/skillopt_optimization
python -m pip install -e '.[huggingface,serve]'
```

模型權限與 endpoint 等機密放在 `.env` 或既有 token 檔，不應提交至文件或版本控制。

### C. Preflight Validation

```bash
python Tools/manage_vlm_inputs.py validate
python Tools/validate_teacher_freeze.py \
  --dataset-root data/pathology_morphology \
  --manifest data/pathology_morphology/teacher_reference_manifest.json
python Tools/validate_pathology_dataset.py \
  --dataset-root data/pathology_morphology
```

先以 dry run 檢查正式矩陣與資源規劃：

```bash
python Tools/run_automatic_experiments.py \
  --profile one_week \
  --confirm-full \
  --dry-run
```

### D. Slurm Execution

單一作業可自動跑完整矩陣：

```bash
sbatch main.sh --profile one_week --confirm-full
```

目前生產快照將 component 拆成兩個 7-GPU 作業；等價的分支提交方式為：

```bash
sbatch main.sh all --profile one_week --confirm-full --components skill
sbatch main.sh all --profile one_week --confirm-full --components prompt
```

執行前可用相同命令加上 `--dry-run` 或 `--print-plan`。`main.sh` 會建立／選擇 Python 3.10+ runtime、驗證控制檔與資料、啟動 vLLM、執行各 cell，並在超時或中斷時依 checkpoint requeue。

### E. Output Contract

每個完成 cell 應至少包含：

- `baseline_test/eval_summary.json`：初始元件的 test 指標；
- `skillopt/history.json`：52 steps 的候選與 gate 歷史；
- `skillopt/best_skill.md`：最佳 Prompt 或 Skill 候選；
- `final_test/eval_summary.json`：最佳候選的完整 test 指標；
- `pipeline_summary.json`：baseline、final、delta 與產物路徑；
- `pipeline_state.json`：階段狀態與續跑依據。

正式結果應以 `pipeline_summary.json` 與相應 `eval_summary.json` 為準，不應以 service log 中間值取代。

---

## VIII. VALIDATION AND INTEGRITY CONTROLS

### A. Invariants

正式執行前後維持下列不變條件：

1. Teacher 的 29 個 Prompt／Skill 控制檔不可變。
2. Teacher references 的筆數、manifest 與 runtime context hash 不可變。
3. Teacher 與 Student 必須使用同一 output schema hash。
4. Student 只可修改指定分支中的單一元件。
5. train、validation 與 test 以來源群組隔離。
6. test set 不參與候選 gate；只用於 baseline 與 final 的一次性完整評估。

### B. Automated Checks

主要檢查工具包括：

| Tool | Responsibility |
|---|---|
| `Tools/manage_vlm_inputs.py` | 控制檔快照與 trainable scope 驗證 |
| `Tools/validate_teacher_freeze.py` | 教師 references、context 與 schema hash 驗證 |
| `Tools/validate_pathology_dataset.py` | JSONL、影像路徑、split 與欄位驗證 |
| `Tools/snapshot_output_integrity.py` | 輸出完整性快照 |
| `Tools/check_automatic_completion.py` | 六組 cell 完成狀態稽核 |
| `Tools/finalize_accelerated_experiments.py` | 完成後結果彙整與最終化 |

### C. Relevant Tests

```bash
python -m pytest -q \
  tests/test_pathology_conditional_scoring.py \
  tests/test_pathology_optimizer_context.py \
  tests/test_trainer_step_buffer.py \
  tests/test_accelerated_orchestration.py
```

---

## IX. LIMITATIONS AND THREATS TO VALIDITY

1. **單一隨機種子：** 正式結果目前只有 seed 2026，無法估計跨 seed 變異或信賴區間。
2. **弱監督 reference：** 教師 reference 由 MedGemma 產生，不是病理專家逐筆標註的 ground truth。
3. **字詞相似度限制：** token (F_1) 無法完整反映語義等價、臨床重要性或否定語意。
4. **分支計分範圍不同：** Skill 與 Prompt 的絕對 soft score 不可視為完全公平的橫向排名。
5. **Hard score 嚴格：** 任一 blocker 會使樣本失敗，可能放大格式錯誤對總體結果的影響。
6. **Qwen 尚未完成：** 目前矩陣只有四個 cell 具備正式 final test 指標。
7. **無臨床驗證：** 本實驗評估結構化輸出與教師一致性，不等同診斷正確性或臨床效益。

後續工作應至少加入多 seed 重複實驗、bootstrap confidence intervals、病理專家盲評、語義型 similarity 指標，以及 Prompt／Skill 聯合最佳化但保持可歸因性的額外實驗。

---

## X. CONCLUSION

本專案證明在凍結學生 VLM 權重的設定下，自然語言控制元件仍可改變結構化病理形態輸出的品質。現有結果顯示，對 schema baseline 較弱的 Mistral，Prompt 與 Skill 最佳化都能大幅降低 schema violations 並提高 soft score；對原本 schema 遵循度較高的 Gemma，改善幅度較小。此差異說明自然語言元件最佳化的效益與模型原始錯誤型態高度相關。待 Qwen 兩組 final test 完成後，即可形成完整 (3\times2) 消融矩陣；在此之前，任何跨三模型的總結均應標示為暫定。

---

## APPENDIX A. SKILL INVENTORY

目前控制層包含下列 20 個 Skills：

1. `Pathology_Image_Quality_and_Structured_Morphology_Reporting.md`
2. `Specimen_Image_and_Stain_Context.md`
3. `Tissue_Component_Recognition.md`
4. `General_Tissue_Architecture_Analysis.md`
5. `Cellular_Cytoplasmic_and_Nuclear_Morphology.md`
6. `Extracellular_Matrix_and_Stromal_Morphology.md`
7. `Vascular_Hemorrhagic_and_Circulatory_Features.md`
8. `Inflammation_and_Immune_Microenvironment.md`
9. `Cell_Death_Mitotic_Activity_and_Deposition_Analysis.md`
10. `Tissue_Border_Interface_and_Growth_Pattern.md`
11. `Lumina_Cysts_Channels_and_Tissue_Spaces_Analysis.md`
12. `Spatial_Heterogeneity_and_Multiregion_Analysis.md`
13. `Morphological_Deviation_and_Disorganization_Assessment.md`
14. `Epithelial_and_Glandular_Architecture.md`
15. `Soft_Tissue_and_Mesenchymal_Patterns.md`
16. `Lymphoid_and_Hematopoietic_Architecture.md`
17. `Neural_and_Glial_Tissue_Morphology.md`
18. `Bone_Cartilage_and_Osteoid_Morphology.md`
19. `Muscle_Tissue_Morphology.md`
20. `Organ_Specific_Parenchymal_Morphology_Router.md`

正式 Skill branch 的可訓練目標為第 5 項；其他 Skills 仍屬執行上下文，但在該 branch 中保持固定。

---

## APPENDIX B. KEY PROGRAMS

| Program | Purpose |
|---|---|
| `Tools/prepare_pathology_dataset.py` | 建立 deterministic group split 與 manifests |
| `Tools/generate_teacher_references_parallel.py` | 以多 shards 產生固定教師 references |
| `Tools/run_automatic_experiments.py` | 排程三模型乘兩元件的自動矩陣 |
| `Tools/run_vlm_ablation.py` | 建立單一 student／component cell |
| `Tools/run_full_pipeline.py` | 串接 baseline、SkillOpt、final test 與 summary |
| `Tools/run_pathology_skillopt.py` | 組裝 SkillOpt 設定並啟動訓練 |
| `Tools/evaluate_pathology_skill.py` | 執行指定元件的完整評估 |
| `scripts/train.py` | SkillOpt 訓練入口 |
| `scripts/eval_only.py` | 獨立評估入口 |
| `main.sh` | NCHC Slurm、vLLM、checkpoint 與 requeue orchestration |

---

## REFERENCES

[1] Microsoft Research, “SkillOpt: Optimizing Agentic Skills,” software repository. [Online]. Available: <https://github.com/microsoft/skillopt>

[2] NCHC Pathology SkillOpt, `configs/pathology_morphology/default.yaml`, evaluation and training configuration, software artifact, 2026.

[3] NCHC Pathology SkillOpt, `configs/pathology_morphology/student_vlms.yaml`, frozen model registry, software artifact, 2026.

[4] NCHC Pathology SkillOpt, `Tools/evaluate_pathology_skill.py`, structured pathology evaluation implementation, software artifact, 2026.

[5] NCHC Pathology SkillOpt, `data/pathology_morphology/teacher_reference_manifest.json`, frozen teacher-reference manifest, dataset artifact, 2026.
