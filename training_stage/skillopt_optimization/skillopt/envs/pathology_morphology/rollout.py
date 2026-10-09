from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from skillopt.envs.pathology_morphology.evaluator import evaluate_output
from skillopt.envs.pathology_morphology.project_context import ProjectContext
from skillopt.model import chat_target_messages, is_target_exec_backend


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _image_to_data_uri(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _build_user_text(item: dict) -> str:
    context = json.dumps(item.get("context") or {}, ensure_ascii=False, indent=2)
    return (
        "Analyze only the directly visible morphology in the attached pathology image or ROI.\n"
        "Use the supplied image context only as image/specimen metadata; do not infer unseen clinical facts.\n\n"
        f"Supplied image context:\n{context}\n\n"
        "Return exactly one JSON object conforming to Output_Schema.json. "
        "Do not include Markdown fences, diagnosis, lesion name, grade, stage, prognosis, treatment, molecular status, or immunohistochemical status."
    )


def _build_messages(item: dict, system_prompt: str, image_detail: str) -> tuple[list[dict], str]:
    user_text = _build_user_text(item)
    content: list[dict] = [{"type": "text", "text": user_text}]
    for image_path in item["image_paths"]:
        image_url: dict = {"url": _image_to_data_uri(image_path)}
        if image_detail and image_detail != "auto":
            image_url["detail"] = image_detail
        content.append({"type": "image_url", "image_url": image_url})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ], user_text


def process_one(
    item: dict,
    out_root: str,
    skill_content: str,
    project: ProjectContext,
    *,
    image_detail: str,
    max_completion_tokens: int,
    exec_timeout: int,
    score_weights: dict | None,
    hard_pass_threshold: float,
    resume: bool,
) -> dict:
    item_id = str(item["id"])
    pred_dir = Path(out_root) / "predictions" / item_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    contract_errors = project.validate_candidate_contract(skill_content)
    system_prompt = project.compose_system_prompt(skill_content)
    request_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "item_id": item_id,
                "image_paths": item.get("image_paths") or [],
                "reference_output": item.get("reference_output"),
                "system_prompt_sha256": hashlib.sha256(
                    system_prompt.encode("utf-8")
                ).hexdigest(),
                "target_model": os.getenv(
                    "TARGET_OPENAI_COMPATIBLE_MODEL",
                    "",
                ),
                "image_detail": image_detail,
                "max_completion_tokens": max_completion_tokens,
                "hard_pass_threshold": hard_pass_threshold,
                "score_weights": score_weights,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    result_path = pred_dir / "result.json"
    if resume and result_path.is_file():
        try:
            cached = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("rollout_complete") is True
            and cached.get("request_fingerprint") == request_fingerprint
        ):
            cached["resumed_from_item_checkpoint"] = True
            return cached

    result = {
        "id": item_id,
        "hard": 0,
        "soft": 0.0,
        "task_type": item.get("task_type", "pathology_morphology"),
        "task_description": item.get("task_description", ""),
        "predicted_answer": "",
        "question": "Structured non-diagnostic pathology morphology analysis",
        "reference_text": json.dumps(item["reference_output"], ensure_ascii=False, indent=2),
        "n_turns": 0,
        "fail_reason": "",
        "image_paths": item["image_paths"],
        "scored_output_paths": project.scoring_paths,
        "request_fingerprint": request_fingerprint,
        "rollout_complete": False,
        "resumed_from_item_checkpoint": False,
    }

    try:
        for image_path in item["image_paths"]:
            if not Path(image_path).is_file():
                raise FileNotFoundError(f"Image does not exist: {image_path}")
        if is_target_exec_backend():
            raise NotImplementedError(
                "pathology_morphology currently supports multimodal chat target backends, "
                "including openai_chat, openai_compatible, qwen_chat, and claude_chat; exec backends are not enabled."
            )

        messages, user_text = _build_messages(item, system_prompt, image_detail)
        response, usage = chat_target_messages(
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            retries=3,
            stage="rollout",
            timeout=exec_timeout,
        )
        evaluation = evaluate_output(
            response,
            item["reference_output"],
            project.schema,
            project.scoring_paths,
            weights=score_weights,
            candidate_contract_errors=contract_errors,
            hard_pass_threshold=hard_pass_threshold,
        )
        result.update(
            {
                "hard": evaluation["hard"],
                "soft": evaluation["soft"],
                "predicted_answer": response,
                "student_output": evaluation["prediction"],
                "reference_output": item["reference_output"],
                "component_scores": evaluation["component_scores"],
                "schema_errors": evaluation["schema_errors"],
                "missing_scoring_paths": evaluation["missing_scoring_paths"],
                "prohibited_output_tags": evaluation["prohibited_output_tags"],
                "skill_contract_errors": evaluation["skill_contract_errors"],
                "failure_tags": evaluation["failure_tags"],
                "n_turns": 1,
                "usage": usage,
                "target_user_prompt": user_text,
                "rollout_complete": True,
            }
        )
        if not result["hard"]:
            result["fail_reason"] = ", ".join(evaluation["failure_tags"]) or "scoring mismatch"

        evaluation_text = json.dumps(
            {
                "hard": result["hard"],
                "soft": result["soft"],
                "component_scores": result["component_scores"],
                "failure_tags": result["failure_tags"],
                "schema_errors": result["schema_errors"],
                "hard_pass_threshold": hard_pass_threshold,
                "scored_output_paths": project.scoring_paths,
                "reference_output": item["reference_output"],
            },
            ensure_ascii=False,
            indent=2,
        )
        conversation = [
            {"role": "user", "content": user_text + "\n\n[Attached pathology image(s)]"},
            {"role": "assistant", "content": response},
            {"role": "system", "content": "[EVALUATION RESULT]\n" + evaluation_text},
        ]
        (pred_dir / "conversation.json").write_text(
            json.dumps(conversation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (pred_dir / "runtime_context.sha256").write_text(
            hashlib.sha256(system_prompt.encode("utf-8")).hexdigest() + "\n",
            encoding="utf-8",
        )
        (pred_dir / "target_user_prompt.txt").write_text(user_text, encoding="utf-8")
        (pred_dir / "student_output.json").write_text(
            json.dumps(evaluation["prediction"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (pred_dir / "evaluation.json").write_text(evaluation_text, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        result["fail_reason"] = f"error: {type(exc).__name__}: {exc}"
        result["failure_tags"] = ["runtime_error"]
        conversation = [
            {"role": "user", "content": _build_user_text(item) + "\n\n[Attached pathology image(s)]"},
            {"role": "system", "content": "[RUNTIME ERROR]\n" + result["fail_reason"]},
        ]
        (pred_dir / "conversation.json").write_text(
            json.dumps(conversation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    _atomic_json(result_path, result)
    return result


def run_batch(
    *,
    items: list[dict],
    out_root: str,
    skill_content: str,
    project: ProjectContext,
    workers: int = 4,
    image_detail: str = "high",
    max_completion_tokens: int = 12000,
    exec_timeout: int = 300,
    score_weights: dict | None = None,
    hard_pass_threshold: float = 0.85,
    resume: bool = True,
) -> list[dict]:
    os.makedirs(out_root, exist_ok=True)
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {
            executor.submit(
                process_one,
                item,
                out_root,
                skill_content,
                project,
                image_detail=image_detail,
                max_completion_tokens=max_completion_tokens,
                exec_timeout=exec_timeout,
                score_weights=score_weights,
                hard_pass_threshold=hard_pass_threshold,
                resume=resume,
            ): item
            for item in items
        }
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: row["id"])
    _atomic_json(Path(out_root, "rollouts.json"), results)
    runtime_errors = [
        str(row.get("id") or "")
        for row in results
        if row.get("rollout_complete") is False
        or "runtime_error" in (row.get("failure_tags") or [])
    ]
    if runtime_errors:
        preview = ", ".join(runtime_errors[:10])
        raise RuntimeError(
            f"{len(runtime_errors)} rollout item(s) ended with runtime_error "
            f"and remain resumable: {preview}"
        )
    return results
