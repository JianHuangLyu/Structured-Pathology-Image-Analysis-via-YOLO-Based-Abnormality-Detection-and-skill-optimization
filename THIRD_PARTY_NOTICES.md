# 第三方授權說明

本專案自有程式碼以 [MIT License](LICENSE) 釋出。專案所使用的第三方程式、模型與資料集各自適用其原始授權條款，**不因本專案的 MIT 授權而改變**。本文件列出主要項目；完整條款以各項目官方釋出內容為準。

<br>

## 程式碼與函式庫

| 項目 | 授權 | 使用位置 | 說明 |
|---|---|---|---|
| [Microsoft SkillOpt](https://github.com/microsoft/SkillOpt) | MIT | `training_stage/skillopt_optimization/` | 本專案以其為基礎修改，原始授權保留於 [`training_stage/skillopt_optimization/LICENSE`](training_stage/skillopt_optimization/LICENSE) |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | `training_stage/yolo_localization/`、`server_endpoint/` | 見下方「Ultralytics AGPL-3.0 注意事項」 |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | 教師／學生模型服務 | |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | YOLO 訓練、vLLM | |
| [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | 模型載入 | |
| [FastAPI](https://github.com/fastapi/fastapi)、[Pydantic](https://github.com/pydantic/pydantic) | MIT | `server_endpoint/` | |
| [Gradio](https://github.com/gradio-app/gradio) | Apache-2.0 | `client_endpoint/` | |
| [OpenAI Python](https://github.com/openai/openai-python) | Apache-2.0 | 以 OpenAI 相容 API 呼叫本機 vLLM | 不需 OpenAI 帳號 |

### Ultralytics AGPL-3.0 注意事項

- 本 repo 的程式碼以 MIT 釋出，但執行 YOLO 訓練與推論時會載入 Ultralytics（AGPL-3.0）
- 若將含 YOLO 的系統以網路服務形式提供他人使用，或散布結合 Ultralytics 的修改版本，需遵守 AGPL-3.0（例如提供對應原始碼），或另行取得 [Ultralytics 商業授權](https://www.ultralytics.com/license)
- Ultralytics 提供的預訓練權重（`yolov8*.pt`、`yolo11*.pt`、`yolo26*.pt`）及以其微調的權重，亦適用 Ultralytics 的授權條款

<br>

## 模型

模型權重皆未包含在本 repo，執行時由使用者自行自 Hugging Face 下載，並須同意各模型條款。

| 模型 | 角色 | 授權 |
|---|---|---|
| [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) | 教師模型、SkillOpt 最佳化器 | [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms) |
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 學生模型 | Apache-2.0（[Gemma 4 License](https://ai.google.dev/gemma/docs/gemma_4_license)） |
| [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503) | 學生模型 | Apache-2.0 |
| [Qwen/Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | 學生模型（選用） | Apache-2.0 |
| [microsoft/Phi-3.5-vision-instruct](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) | 學生模型（選用） | MIT |
| Ultralytics YOLOv8／YOLO11／YOLO26 | 異常區域定位 | AGPL-3.0（見上方說明） |

MedGemma 依其條款不得用於直接臨床診斷或治療決策；本專案輸出僅供研究用途的非診斷性形態描述，須由合格專業人員複核。

<br>

## 資料集

| 資料集 | 來源 | 說明 |
|---|---|---|
| RefPath | [PathVG: A New Benchmark and Dataset for Pathology Visual Grounding](https://arxiv.org/abs/2502.20869) | 本 repo **不散布**資料集的影像檔或標註檔（`System_Visualization/` 的系統操作截圖中含部分影像畫面，僅作功能展示），使用者需依 PathVG／RefPath 官方釋出條款自行取得；以此資料訓練或衍生的權重、報告，使用時亦應遵守其資料使用限制 |
