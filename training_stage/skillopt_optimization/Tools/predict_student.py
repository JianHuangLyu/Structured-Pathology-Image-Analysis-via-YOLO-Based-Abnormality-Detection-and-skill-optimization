#!/usr/bin/env python3
"""Run Gemma 4 31B inference from RefPath or one generic image+bbox item."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skillopt.envs.pathology_morphology.evaluator import (  # noqa: E402
    extract_json_object,
    validate_instance,
)
from skillopt.envs.pathology_morphology.project_context import ProjectContext  # noqa: E402
from Tools.prepare_pathology_dataset import (  # noqa: E402
    ALLOWED_CONTEXT_KEYS,
    DEFAULT_REFPATH_INPUT,
    bbox_to_xyxy,
)
from Tools.manage_vlm_inputs import validate_paths as validate_vlm_paths  # noqa: E402


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def image_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_input_record(
    path: Path,
    *,
    line_number: int | None,
    record_id: str,
) -> tuple[dict[str, Any], int | None]:
    if path.suffix.lower() != ".jsonl":
        if line_number is not None or record_id:
            raise ValueError("--line-number/--record-id can be used only with JSONL.")
        item = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(item, dict):
            raise ValueError("--input JSON must contain one object.")
        return item, None

    if line_number is None and not record_id:
        raise ValueError(
            "RefPath JSONL contains many rows; select one with --line-number "
            "or --record-id (matches aug_bbox_id)."
        )
    with path.open(encoding="utf-8") as handle:
        for current_line, line in enumerate(handle, 1):
            if line_number is not None and current_line != line_number:
                continue
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{current_line}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{current_line} must contain one JSON object.")
            if record_id and str(row.get("aug_bbox_id") or "") != record_id:
                if line_number is not None:
                    raise ValueError(
                        f"{path}:{current_line} aug_bbox_id does not match --record-id."
                    )
                continue
            return row, current_line
    selector = (
        f"line {line_number}" if line_number is not None else f"aug_bbox_id {record_id!r}"
    )
    raise ValueError(f"No RefPath record found for {selector}.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Hugging Face Gemma 4 31B Student on one RefPath crop_image "
            "(or crop a generic image+bbox). expression/description is always ignored."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_REFPATH_INPUT),
        help="RefPath JSONL or one generic JSON object.",
    )
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument(
        "--line-number",
        type=int,
        help="Physical one-based line number in RefPath JSONL.",
    )
    selector.add_argument(
        "--record-id",
        default="",
        help="RefPath aug_bbox_id, for example 8006.jpg:1:0.",
    )
    parser.add_argument(
        "--candidate",
        "--skill",
        dest="candidate",
        required=True,
        help="Optimized Student Prompt.md or Skill .md.",
    )
    parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
        help="Student Skill slot used when --target-component=skill.",
    )
    parser.add_argument(
        "--target-component",
        choices=["skill", "prompt"],
        default="skill",
    )
    parser.add_argument("--output-dir", default="outputs/predict")
    parser.add_argument("--base-url", default=os.getenv("TARGET_OPENAI_COMPATIBLE_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("TARGET_OPENAI_COMPATIBLE_API_KEY", "dummy"))
    parser.add_argument(
        "--model",
        default=os.getenv(
            "TARGET_OPENAI_COMPATIBLE_MODEL",
            "google/gemma-4-31B-it",
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.getenv("TARGET_OPENAI_COMPATIBLE_MAX_TOKENS", "12000")),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("TARGET_OPENAI_COMPATIBLE_TIMEOUT_SECONDS", "300")),
    )
    parser.add_argument("--image-detail", choices=["auto", "low", "high"], default="high")
    args = parser.parse_args()

    if not args.base_url:
        print("TARGET_OPENAI_COMPATIBLE_BASE_URL or --base-url is required.", file=sys.stderr)
        return 1

    branch_root = ROOT / "vlm_inputs"
    branch_manifest_path = branch_root / "branch_integrity.json"
    if not branch_manifest_path.is_file():
        print("Missing VLM branch manifest; run `python run.py vlm-inputs initialize`.", file=sys.stderr)
        return 1
    if validate_vlm_paths(
        branch_root,
        json.loads(branch_manifest_path.read_text(encoding="utf-8")),
    ) != 0:
        return 1

    from openai import OpenAI
    from PIL import Image

    input_path = Path(args.input).expanduser().resolve()
    item, selected_line = load_input_record(
        input_path,
        line_number=args.line_number,
        record_id=args.record_id,
    )
    is_refpath = bool(item.get("crop_image") and "expression" in item)

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if is_refpath:
        roi_source_path = resolve_path(
            str(item.get("crop_image") or ""),
            input_path.parent,
        )
        image_path = resolve_path(
            str(item.get("image") or ""),
            input_path.parent,
        )
        if not roi_source_path.is_file():
            raise FileNotFoundError(f"RefPath crop_image does not exist: {roi_source_path}")
        if not image_path.is_file():
            raise FileNotFoundError(f"RefPath image does not exist: {image_path}")
        try:
            width = int(item["width"])
            height = int(item["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("RefPath width/height must be integers.") from exc
        xyxy = bbox_to_xyxy(
            item.get("bbox"),
            bbox_format="xyxy",
            normalized=False,
            image_width=width,
            image_height=height,
        )
        with Image.open(roi_source_path) as roi_image:
            roi_image.load()
            roi = roi_image.convert("RGB")
            roi_size = roi.size
    else:
        image_path = resolve_path(str(item.get("image_path") or ""), input_path.parent)
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image does not exist: {image_path}")
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            xyxy = bbox_to_xyxy(
                item.get("bbox"),
                bbox_format=str(item.get("bbox_format") or "xyxy"),
                normalized=bool(item.get("bbox_normalized", False)),
                image_width=width,
                image_height=height,
            )
            roi = image.crop(xyxy).convert("RGB")
            roi_size = roi.size
        roi_source_path = image_path

    try:
        roi_path = output_dir / "student_roi.png"
        roi.save(roi_path, format="PNG")
    finally:
        roi.close()

    skill_path = Path(args.candidate).expanduser().resolve()
    skill_content = skill_path.read_text(encoding="utf-8")
    project = ProjectContext(
        str(ROOT / "vlm_inputs" / "student"),
        args.target_skill,
        target_component=args.target_component,
    )
    contract_errors = project.validate_candidate_contract(skill_content)
    if contract_errors:
        print("Optimized Student component violates its locked contract:", file=sys.stderr)
        for error in contract_errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    system_prompt = project.compose_system_prompt(skill_content)
    supplied_context = item.get("context") or {}
    if not isinstance(supplied_context, dict):
        raise ValueError("context must be an object.")
    context = {
        key: supplied_context[key]
        for key in ALLOWED_CONTEXT_KEYS
        if key in supplied_context
    }
    context["image_type"] = "ROI"
    context["roi_coordinates"] = {
        "format": "xyxy",
        "x1": xyxy[0],
        "y1": xyxy[1],
        "x2": xyxy[2],
        "y2": xyxy[3],
    }
    context["image_dimensions"] = {
        "width": roi_size[0],
        "height": roi_size[1],
    }
    user_text = (
        "Analyze only the directly visible morphology in this cropped pathology ROI.\n"
        "Do not infer unseen clinical facts. Return exactly one JSON object conforming "
        "to Output_Schema.json, without Markdown.\n\n"
        f"Image/ROI context:\n{json.dumps(context, ensure_ascii=False, indent=2)}"
    )
    image_url: dict[str, Any] = {"url": image_data_uri(roi_path)}
    if args.image_detail != "auto":
        image_url["detail"] = args.image_detail
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": image_url},
            ],
        },
    ]

    client = OpenAI(
        base_url=args.base_url.rstrip("/"),
        api_key=args.api_key or "dummy",
        timeout=args.timeout,
    )
    response = client.chat.completions.create(
        model=args.model,
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=0,
    )
    text = response.choices[0].message.content or ""
    prediction, parse_error = extract_json_object(text)
    if parse_error:
        raise ValueError(parse_error)
    schema_errors = validate_instance(prediction, project.schema)
    if schema_errors:
        raise ValueError(f"Student output violates Output_Schema.json: {schema_errors[:10]}")

    atomic_json(output_dir / "prediction.json", prediction)
    atomic_json(
        output_dir / "request_manifest.json",
        {
            "branch": "student_inference",
            "model": args.model,
            "target_component": args.target_component,
            "input_format": "refpath" if is_refpath else "generic",
            "input_manifest": str(input_path),
            "refpath_line_number": selected_line,
            "refpath_aug_bbox_id": item.get("aug_bbox_id") if is_refpath else None,
            "source_image": str(image_path),
            "source_crop_image": str(roi_source_path),
            "bbox_xyxy": list(xyxy),
            "roi_image": str(roi_path),
            "candidate": str(skill_path),
            "candidate_sha256": hashlib.sha256(skill_content.encode("utf-8")).hexdigest(),
            "runtime_context_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
            "teacher_description_used": False,
            "refpath_expression_used": False,
        },
    )
    print("STUDENT PREDICTION: PASSED")
    print(f"- Model: {args.model}")
    print(f"- Prediction: {output_dir / 'prediction.json'}")
    print(f"- Cropped ROI: {roi_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
