# 2026NCHC Summer Intern 專案說明

## 1. 專案目標

本專案用於病理影像、ROI、patch 或 WSI 區域的非診斷性形態學輔助分析。最終輸出只包含影像中可直接觀察的組織、細胞、細胞核、結構、基質、發炎、血管、壞死、分裂象、沉積物與影像限制等資訊。

本專案不得輸出或推論疾病診斷、病灶名稱、良惡性、腫瘤亞型、原位或侵襲、組織學分級、病理分期、預後、治療、分子狀態或免疫組織化學狀態。

## 2. 專案結構

```text
2026NCHC_Summer_Intern/
├── Prompt/
│   ├── Prompt.md
│   ├── Global_Rules.md
│   ├── Output_Schema.json
│   ├── Output_Field_Skill_Mapping.yaml
│   ├── Skill_Registry.yaml
│   ├── SkillOpt_Config.yaml
│   ├── SkillOpt_Evaluation_Schema.json
│   ├── Skills_Integrity.json
│   └── Revision_Map.md
├── Skills/
│   └── 20 個病理形態學 Skill 檔案
├── Tools/
│   └── validate_project.py
└── project_explain.md
```

## 3. Prompt 資料夾

### `Prompt.md`

系統的主要執行入口，定義角色、路徑、載入順序、條件式 Skill 啟用方式、失敗處理、分析順序、禁止輸出、最終 JSON 要求，以及 Teacher／Student／SkillOpt 的共同使用規則。

它不會自行讀取檔案；實際系統仍需由應用程式或代理程式依照其中的路徑和順序執行載入。

### `Global_Rules.md`

所有已載入 Skills 共同遵守的全域限制，主要用途是：

- 僅描述可見形態；
- 禁止診斷性與臨床性推論；
- 統一 `Present`、`Absent`、`N/A`、`Not_Evaluable`、`Indeterminate`、`Unknown` 的使用條件；
- 防止 Skill 載入失敗或影像品質不足被誤寫為 `Absent`；
- 要求每個形態欄位附上 `Supporting_Visible_Evidence`。

### `Output_Schema.json`

正式的 JSON Schema，用於限制 Teacher 與 Student 的最終病理影像輔助分析輸出。其主要區塊包括：

- 分析與 Skill 載入狀態；
- 影像與染色脈絡；
- 影像品質；
- 核心形態學結果；
- 條件式組織模組結果；
- 直接形態學摘要；
- 影像、ROI 與取樣限制。

所有核心形態欄位使用一致的 `Value`、`Status`、`Supporting_Visible_Evidence` 結構，方便程式驗證及 Teacher／Student 比對。

### `Output_Field_Skill_Mapping.yaml`

本檔是輸出欄位與 Skills 之間的權威對照，解決「某個輸出項目由哪一個 Skill 產生」的問題。它定義：

- 每個核心輸出欄位的主要負責 Skill；
- 對應到該 Skill 的原始 `Output` 項目；
- 11 個條件式 Skills 的原生輸出儲存位置；
- SkillOpt 最佳化每個 Skill 時應評分的輸出路徑。

因此，SkillOpt 不需要依檔名或語意猜測評分範圍，也不會用某個 Skill 的修改結果去評分不相關欄位。

### `Skill_Registry.yaml`

定義 20 個 Skills 的載入策略：

- 9 個 required Skills 每次都載入；
- 11 個 conditional Skills 僅在影像可見證據或明確輸入脈絡支持時載入；
- 整合 Skill 必須最後執行；
- SkillOpt 每次只允許最佳化一個 Skill。

條件式載入不是作業系統層級的自動載入。應用程式必須讀取本檔、檢查 `activate_when`，再決定是否開啟對應 Skill。

### `SkillOpt_Config.yaml`

官方 SkillOpt 可直接讀取的結構化 YAML 設定，包含：

- `model`：optimizer model 與 frozen target model；
- `train`、`gradient`、`optimizer`：epoch、batch、反思與文字編輯預算；
- `evaluation`：使用 soft validation gate，只接受驗證分數提升的候選；
- `env`：病理環境、單一初始 Skill、資料分割、影像參數與六項評分權重；
- Teacher 產生並確認的輸出固定存入資料集，作為 `reference_output`；
- SkillOpt 分數與回饋不得混入病理影像分析輸出。

官方主要執行設定亦位於專案根目錄的 `configs/pathology_morphology/default.yaml`。

### `SkillOpt_Evaluation_Schema.json`

定義外部評估紀錄的資料結構，包括樣本識別、被最佳化的 Skill、Teacher 輸出、Student 輸出、格式驗證、分項分數、錯誤與失敗標籤。

此檔只供最佳化流程使用，不屬於病理影像最終輸出。

### `Skills_Integrity.json`

保存使用者本次提供之 20 個 Skills 的 SHA-256 基準值，用於確認封裝時 Skills 未被修改。SkillOpt 刻意修改單一目標 Skill 時，可由驗證工具明確放行該檔，其他 Skills 仍須維持原始雜湊值。

### `Revision_Map.md`

簡要列出控制層各檔案的調整目的，並說明 Skills 本身未被更動。原始 Skill 名稱中若含有 `Reporting`，只是保留使用者檔案名稱與內部欄位，控制層與最終任務仍定位為病理影像輔助分析。

## 4. Skills 資料夾

本資料夾保存使用者提供的 20 個原始 Skills，內容未修改。

### 每次必須載入的 9 個 Skills

| Skill | 用途 |
|---|---|
| `Specimen_Image_and_Stain_Context.md` | 記錄影像層級、染色、ROI、尺度、器官或部位等已提供脈絡。 |
| `Pathology_Image_Quality_and_Structured_Morphology_Reporting.md` | 先評估影像品質，最後整合已成功載入 Skills 的結果並整理限制。 |
| `Tissue_Component_Recognition.md` | 辨識主要與附加組織成分、比例、分布、鄰接與覆蓋。 |
| `Cellular_Cytoplasmic_and_Nuclear_Morphology.md` | 描述細胞、細胞質、細胞核、染色質、核仁、黏附與族群均一性。 |
| `General_Tissue_Architecture_Analysis.md` | 描述主要與次要結構型態、細胞排列、細胞密度與組織化程度。 |
| `Extracellular_Matrix_and_Stromal_Morphology.md` | 描述基質與間質的量、類型、密度、組織方式及區域差異。 |
| `Vascular_Hemorrhagic_and_Circulatory_Features.md` | 描述血管樣通道、血管壁、充血、出血、紅血球外滲及血栓樣物。 |
| `Inflammation_and_Immune_Microenvironment.md` | 描述發炎程度、型態、細胞組成、聚集方式與空間分布。 |
| `Cell_Death_Mitotic_Activity_and_Deposition_Analysis.md` | 描述分裂象、細胞死亡、壞死、碎屑、鈣化、色素或其他沉積。 |

### 依可見證據條件式載入的 11 個 Skills

| Skill | 啟用用途 |
|---|---|
| `Tissue_Border_Interface_and_Growth_Pattern.md` | 影像中存在可評估的組織邊界或介面。 |
| `Lumina_Cysts_Channels_and_Tissue_Spaces_Analysis.md` | 可見腔隙、囊性空間、通道或其他組織空間。 |
| `Spatial_Heterogeneity_and_Multiregion_Analysis.md` | 有 WSI、多 ROI 或多個可分離區域可比較。 |
| `Morphological_Deviation_and_Disorganization_Assessment.md` | 有足夠影像品質及適當的可見參照組織。 |
| `Epithelial_and_Glandular_Architecture.md` | 可見上皮、腺體、導管或黏膜結構。 |
| `Soft_Tissue_and_Mesenchymal_Patterns.md` | 可見間葉性、梭形、脂肪樣、黏液樣或相關軟組織成分。 |
| `Lymphoid_and_Hematopoietic_Architecture.md` | 可見淋巴或造血組織。 |
| `Neural_and_Glial_Tissue_Morphology.md` | 可見神經、膠質、神經纖維或神經束樣結構。 |
| `Bone_Cartilage_and_Osteoid_Morphology.md` | 可見骨、軟骨、骨樣或礦化基質。 |
| `Muscle_Tissue_Morphology.md` | 可見平滑肌樣或骨骼肌樣組織。 |
| `Organ_Specific_Parenchymal_Morphology_Router.md` | 已明確提供器官身分，且影像中有相關實質組織。 |

## 5. Tools 資料夾

### `validate_project.py`

在使用或封裝專案前執行確定性檢查：

```bash
python3 Tools/validate_project.py
```

它會檢查 JSON／YAML 格式、20 個 Skills 是否完整包含六個必要欄位、Registry 是否完整涵蓋 Skills、映射的原始 Output 是否真的存在、Schema 路徑與 SkillOpt scoring paths 是否有效、評分權重是否合計為 1，以及 Skills 是否仍與原始雜湊值相同。

SkillOpt 刻意修改單一 Skill 後，可只放行該檔：

```bash
python3 Tools/validate_project.py --allow-skill-change <目標Skill檔名.md>
```

## 6. 建議執行流程

1. 應用程式載入 `Prompt.md`、`Global_Rules.md`、`Skill_Registry.yaml`、`Output_Schema.json` 與 `Output_Field_Skill_Mapping.yaml`。
2. 依 Registry 順序載入 9 個 required Skills，完整讀取每個 Skill 的六個必要欄位。
3. 先評估影像品質與組織成分，再依可見證據啟用 conditional Skills。
4. 若 Skill 無法載入，記錄於 `Unavailable_Skills`，其完全依賴欄位設為 `N/A`，不得標示為 `Absent`。
5. 將已成功載入且適用的 Skill 結果，依欄位映射整合成符合 `Output_Schema.json` 的 JSON。
6. Teacher 與 Student 使用相同流程與 Schema；SkillOpt 的評分紀錄保存在分析輸出之外。
7. 每次只最佳化一個 Skill，依該 Skill 的 scoring paths 比較 Teacher 與 Student；同時保留全域禁止診斷與格式驗證。
8. 候選 Skill 分數必須嚴格高於目前版本且通過專案驗證，才可取代目前版本。

## 7. 核心設計結論

本專案已將「Skill 載入」、「條件式路由」、「最終 JSON 結構」、「欄位來源」、「SkillOpt 評分範圍」與「完整性驗證」分離。如此可以維持病理形態內容與最佳化控制之間的界線，也能在不改動本次 20 個 Skills 的前提下，讓 Teacher、Student 與 SkillOpt 使用同一套可驗證輸出契約。
