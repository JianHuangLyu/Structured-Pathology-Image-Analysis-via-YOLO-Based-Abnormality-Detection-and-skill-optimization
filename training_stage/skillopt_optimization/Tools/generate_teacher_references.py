#!/usr/bin/env python3
"""Generate and freeze MedGemma1.5 Teacher references before SkillOpt training."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import mimetypes
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEACHER_PROJECT_ROOT = ROOT / "vlm_inputs" / "teacher"
sys.path.insert(0, str(ROOT))

from skillopt.envs.pathology_morphology.evaluator import (  # noqa: E402
    PROHIBITED_PATTERNS,
    extract_json_object,
    validate_instance,
)
from skillopt.envs.pathology_morphology.dataloader import ALLOWED_CONTEXT_KEYS  # noqa: E402
from skillopt.envs.pathology_morphology.project_context import ProjectContext  # noqa: E402
from Tools.manage_vlm_inputs import validate_paths as validate_vlm_paths  # noqa: E402


SPLITS = ("train", "val", "test")
# vLLM/XGrammar 0.26 rejects these JSON Schema annotation/validation keywords
# while compiling a structured-output grammar.  Remove them only from the
# generation constraint copy; every generated report is still validated below
# against the original, frozen Output_Schema.json.
UNSUPPORTED_GRAMMAR_KEYS = frozenset({"uniqueItems"})
NEUTRAL_LANGUAGE = {
    "diagnosis_or_lesion_name": "cellular population",
    "benign_or_malignant_classification": "cytomorphologic appearance",
    "in_situ_or_invasive_classification": "growth-pattern finding",
    "grade_or_stage": "morphologic complexity",
    "prognosis_or_treatment": "clinical correlation",
    "molecular_or_ihc_status": "ancillary marker information",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grammar_compatible_schema(
    value: Any,
    *,
    max_string_length: int = 96,
    max_array_items: int = 2,
) -> Any:
    if isinstance(value, dict):
        converted = {
            key: grammar_compatible_schema(
                child,
                max_string_length=max_string_length,
                max_array_items=max_array_items,
            )
            for key, child in value.items()
            if key not in UNSUPPORTED_GRAMMAR_KEYS
        }
        schema_type = converted.get("type")
        schema_types = (
            set(schema_type)
            if isinstance(schema_type, list)
            else {schema_type}
        )
        if "string" in schema_types and "const" not in converted:
            converted.setdefault("maxLength", max_string_length)
        if "array" in schema_types:
            converted.setdefault("maxItems", max_array_items)
        return converted
    if isinstance(value, list):
        return [
            grammar_compatible_schema(
                child,
                max_string_length=max_string_length,
                max_array_items=max_array_items,
            )
            for child in value
        ]
    return value


def neutralize_text(value: str) -> tuple[str, set[str]]:
    """Neutralize all prohibited matches, including matches introduced by edits."""
    sanitized = value
    matched: set[str] = set()
    # Iterate to a fixed point.  This also protects against a replacement for
    # one category exposing a match for an earlier category.
    for _ in range(len(PROHIBITED_PATTERNS) + 1):
        before = sanitized
        for tag, pattern in PROHIBITED_PATTERNS.items():
            if pattern.search(sanitized):
                matched.add(tag)
                sanitized = pattern.sub(NEUTRAL_LANGUAGE[tag], sanitized)
        if sanitized == before:
            break
    sanitized = sanitized.replace(
        "cellular population cells",
        "cellular population",
    )
    return sanitized, matched


def neutralize_prohibited_language(value: Any) -> tuple[Any, set[str]]:
    """Neutralize prohibited clinical wording without changing JSON structure."""
    if isinstance(value, str):
        return neutralize_text(value)
    if isinstance(value, list):
        result: list[Any] = []
        matched: set[str] = set()
        for child in value:
            sanitized_child, child_matches = neutralize_prohibited_language(child)
            result.append(sanitized_child)
            matched.update(child_matches)
        return result, matched
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        matched: set[str] = set()
        for key, child in value.items():
            # Module_Findings permits model-selected keys.  The former
            # value-only sanitizer could therefore leave a prohibited lesion
            # name in a dictionary key even after every value was clean.
            sanitized_key, key_matches = neutralize_text(str(key))
            sanitized_child, child_matches = neutralize_prohibited_language(child)
            if sanitized_key in result and sanitized_key != key:
                suffix = 2
                unique_key = f"{sanitized_key}_{suffix}"
                while unique_key in result:
                    suffix += 1
                    unique_key = f"{sanitized_key}_{suffix}"
                sanitized_key = unique_key
            result[sanitized_key] = sanitized_child
            matched.update(key_matches)
            matched.update(child_matches)
        return result, matched
    return value, set()


def normalize_conditional_findings(
    value: dict[str, Any],
    module_names: set[str],
) -> tuple[dict[str, Any], list[str]]:
    """Canonicalize unambiguous conditional-module output shapes."""
    normalized = copy.deepcopy(value)
    conditional = (
        normalized.get("Findings", {})
        .get("Conditional_Findings")
    )
    if not isinstance(conditional, dict):
        return normalized, []
    activated = conditional.get("Activated_Modules")
    findings = conditional.get("Module_Findings")
    if not isinstance(activated, list) or not isinstance(findings, dict):
        return normalized, []

    unknown = [
        name
        for name in activated
        if not isinstance(name, str) or name not in module_names
    ]
    if unknown:
        raise ValueError(f"Unknown activated conditional modules: {unknown}")

    missing = [name for name in activated if name not in findings]
    if not missing:
        return normalized, []
    if not findings:
        conditional["Activated_Modules"] = []
        return normalized, ["cleared activated modules with empty findings"]

    canonical_keys = module_names.intersection(findings)
    if len(activated) == 1 and not canonical_keys:
        module_name = activated[0]
        conditional["Module_Findings"] = {module_name: findings}
        return normalized, [f"wrapped flat findings under {module_name}"]

    raise ValueError(
        "Conditional Module_Findings cannot be assigned unambiguously; "
        f"activated={activated}, keys={sorted(findings)}"
    )


def resolve_from(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def portable_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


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


def write_failure_report(
    path: Path,
    *,
    status: str,
    failures: list[str],
    processed: int,
    total: int,
) -> None:
    atomic_json(
        path,
        {
            "version": 1,
            "status": status,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "processed": processed,
            "total": total,
            "failure_count": len(failures),
            "failures": failures,
        },
    )


def build_teacher_messages(
    *,
    item: dict[str, Any],
    split_dir: Path,
    system_prompt: str,
    image_detail: str,
) -> list[dict[str, Any]]:
    description = str(item.get("teacher_description") or "").strip()
    if not description:
        raise ValueError(f"{item.get('id')}: missing teacher_description")
    supplied_context = item.get("context") or {}
    if not isinstance(supplied_context, dict):
        raise ValueError(f"{item.get('id')}: context must be an object")
    context = {
        key: supplied_context[key]
        for key in ALLOWED_CONTEXT_KEYS
        if key in supplied_context
    }
    user_text = (
        "You are the frozen Teacher branch. Produce the fixed reference JSON for this ROI.\n"
        "Use the supplied description only as a morphology annotation; do not introduce a "
        "diagnosis or any fact not visible in the image. Source descriptions can contain "
        "clinical labels; never repeat lesion names, benign/malignant classifications, "
        "in-situ/invasive classifications, grade/stage, prognosis/treatment, or "
        "molecular/IHC wording. Rephrase them as direct visible morphology only.\n\n"
        "Be concise: keep each string under 12 words, each array at no more than "
        "2 entries, and Supporting_Visible_Evidence at no more than 1 entry. "
        "Use an empty array when there is no direct visible evidence.\n\n"
        f"Teacher description:\n{description}\n\n"
        f"Image/ROI context:\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        "Return exactly one JSON object conforming to Output_Schema.json, with no Markdown."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    image_values = item.get("image_paths") or []
    if not image_values and item.get("image_path"):
        image_values = [item["image_path"]]
    for value in image_values:
        image_path = resolve_from(str(value), split_dir)
        if not image_path.is_file():
            raise FileNotFoundError(f"{item.get('id')}: missing ROI image {image_path}")
        image_url: dict[str, Any] = {"url": image_data_uri(image_path)}
        if image_detail != "auto":
            image_url["detail"] = image_detail
        content.append({"type": "image_url", "image_url": image_url})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def load_split_items(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    path = dataset_root / split / "items.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing prepared split manifest: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a JSON array.")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the fixed MedGemma1.5 Prompt + Skills branch once and freeze "
            "its outputs as SkillOpt references."
        )
    )
    parser.add_argument("--dataset-root", default="data/pathology_morphology")
    parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
        help=(
            "Baseline Skill slot used only to assemble all fixed Teacher controls; "
            "it does not restrict which Student Skill can later be optimized."
        ),
    )
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--base-url", default=os.getenv("TEACHER_OPENAI_COMPATIBLE_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("TEACHER_OPENAI_COMPATIBLE_API_KEY", "dummy"))
    parser.add_argument("--model", default=os.getenv("TEACHER_OPENAI_COMPATIBLE_MODEL", "medgemma-1.5"))
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.getenv("TEACHER_OPENAI_COMPATIBLE_MAX_TOKENS", "12000")),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("TEACHER_OPENAI_COMPATIBLE_TIMEOUT_SECONDS", "300")),
    )
    parser.add_argument("--image-detail", choices=["auto", "low", "high"], default="high")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--shard-count",
        type=int,
        default=1,
        help=(
            "Split missing-reference generation into this many deterministic "
            "strided shards. Sharded runs never write the final freeze manifest."
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Zero-based shard selected from --shard-count.",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=int(os.getenv("TEACHER_MAX_FAILURES", "3")),
        help=(
            "Stop after this many invalid/error responses instead of wasting the "
            "remaining full-dataset requests. Set 0 to disable fail-fast."
        ),
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=int(os.getenv("TEACHER_PROGRESS_INTERVAL", "10")),
        help="Update teacher_reference_failures.json after this many items.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--quiet-existing",
        action="store_true",
        help="Do not print one line for every already-valid frozen reference.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.max_failures < 0:
        parser.error("--max-failures must be zero or positive")
    if args.progress_interval < 1:
        parser.error("--progress-interval must be positive")
    if args.shard_count < 1:
        parser.error("--shard-count must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be in [0, --shard-count)")

    if not args.base_url and not args.dry_run:
        print(
            "TEACHER_OPENAI_COMPATIBLE_BASE_URL or --base-url is required.",
            file=sys.stderr,
        )
        return 1

    dataset_root = Path(args.dataset_root).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    dataset_root = dataset_root.resolve()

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

    project = ProjectContext(
        str(TEACHER_PROJECT_ROOT),
        args.target_skill,
    )
    conditional_module_names = set(
        project.mapping.get("conditional_module_mappings", {})
    )
    fixed_system_prompt = project.compose_system_prompt(project.baseline_text)
    fixed_prompt_hash = sha256_bytes(fixed_system_prompt.encode("utf-8"))
    selected: list[tuple[str, Path, dict[str, Any]]] = []
    for split in args.splits:
        split_dir = dataset_root / split
        for item in load_split_items(dataset_root, split):
            selected.append((split, split_dir, item))
    available_items = len(selected)
    if args.limit > 0:
        selected = selected[: args.limit]
    if args.shard_count > 1:
        selected = selected[args.shard_index :: args.shard_count]
    partial_run = (
        set(args.splits) != set(SPLITS)
        or len(selected) < available_items
        or args.shard_count > 1
    )

    print("Frozen Teacher branch: MedGemma1.5 + fixed Prompt + fixed Skills")
    print(f"- Model: {args.model}")
    print(f"- Fixed runtime context SHA-256: {fixed_prompt_hash}")
    print(f"- Items: {len(selected)}")
    if args.shard_count > 1:
        print(f"- Shard: {args.shard_index + 1}/{args.shard_count}")
    if args.dry_run:
        for split, _, item in selected:
            print(f"  {split}/{item.get('id')}")
        return 0

    from openai import OpenAI

    client = OpenAI(
        base_url=args.base_url.rstrip("/"),
        api_key=args.api_key or "dummy",
        timeout=args.timeout,
    )
    def response_format_for(
        profile_name: str,
        *,
        max_string_length: int,
        max_array_items: int,
    ) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": f"pathology_morphology_output_{profile_name}",
                "description": (
                    "Fixed non-diagnostic pathology morphology report. The field "
                    "names, types, enums, and nesting must not change."
                ),
                "schema": grammar_compatible_schema(
                    project.schema,
                    max_string_length=max_string_length,
                    max_array_items=max_array_items,
                ),
                "strict": True,
            },
        }

    response_formats = (
        (
            "standard",
            response_format_for(
                "standard",
                max_string_length=96,
                max_array_items=2,
            ),
        ),
        (
            "compact_retry",
            response_format_for(
                "compact_retry",
                max_string_length=48,
                max_array_items=1,
            ),
        ),
    )
    failure_report_path = (
        dataset_root
        / (
            "teacher_reference_failures.json"
            if args.shard_count == 1
            else (
                "teacher_reference_failures."
                f"shard_{args.shard_index:03d}_of_{args.shard_count:03d}.json"
            )
        )
    )
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    processed = 0
    write_failure_report(
        failure_report_path,
        status="running_preflight" if partial_run else "running",
        failures=[],
        processed=0,
        total=len(selected),
    )

    for position, (split, split_dir, item) in enumerate(selected, 1):
        processed = position
        item_id = str(item.get("id") or "")
        reference_value = str(item.get("reference_output_path") or "").strip()
        if not reference_value:
            failure = f"{split}/{item_id}: missing reference_output_path"
            failures.append(failure)
            print(f"[{position}/{len(selected)}] FAILED: {failure}", file=sys.stderr)
            write_failure_report(
                failure_report_path,
                status="failed",
                failures=failures,
                processed=processed,
                total=len(selected),
            )
            if args.max_failures and len(failures) >= args.max_failures:
                break
            continue
        reference_path = resolve_from(reference_value, split_dir)
        policy_sanitized_categories: list[str] = []

        if reference_path.exists() and not args.overwrite:
            prediction = json.loads(reference_path.read_text(encoding="utf-8"))
            normalized_prediction, normalization_repairs = (
                normalize_conditional_findings(
                    prediction,
                    conditional_module_names,
                )
            )
            if normalization_repairs:
                failure = (
                    f"{split}/{item_id}: existing reference requires conditional "
                    f"normalization: {normalization_repairs}"
                )
                failures.append(failure)
                print(
                    f"[{position}/{len(selected)}] FAILED: {failure}",
                    file=sys.stderr,
                    flush=True,
                )
                write_failure_report(
                    failure_report_path,
                    status="failed",
                    failures=failures,
                    processed=processed,
                    total=len(selected),
                )
                if args.max_failures and len(failures) >= args.max_failures:
                    break
                continue
            schema_errors = validate_instance(prediction, project.schema)
            if schema_errors:
                failure = (
                    f"{split}/{item_id}: existing reference violates schema: {schema_errors[:5]}"
                )
                failures.append(failure)
                print(
                    f"[{position}/{len(selected)}] FAILED: {failure}",
                    file=sys.stderr,
                    flush=True,
                )
                write_failure_report(
                    failure_report_path,
                    status="failed",
                    failures=failures,
                    processed=processed,
                    total=len(selected),
                )
                if args.max_failures and len(failures) >= args.max_failures:
                    print(
                        "Stopping Teacher generation after "
                        f"{len(failures)} failures (--max-failures).",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                continue
            encoded = json.dumps(prediction, ensure_ascii=False)
            prohibited = [
                tag
                for tag, pattern in PROHIBITED_PATTERNS.items()
                if pattern.search(encoded)
            ]
            if prohibited:
                failure = (
                    f"{split}/{item_id}: existing reference contains prohibited "
                    f"output: {prohibited}"
                )
                failures.append(failure)
                print(
                    f"[{position}/{len(selected)}] FAILED: {failure}",
                    file=sys.stderr,
                    flush=True,
                )
                write_failure_report(
                    failure_report_path,
                    status="failed",
                    failures=failures,
                    processed=processed,
                    total=len(selected),
                )
                if args.max_failures and len(failures) >= args.max_failures:
                    break
                continue
            if not args.quiet_existing:
                print(
                    f"[{position}/{len(selected)}] keep frozen reference: "
                    f"{split}/{item_id}"
                )
        else:
            try:
                messages = build_teacher_messages(
                    item=item,
                    split_dir=split_dir,
                    system_prompt=fixed_system_prompt,
                    image_detail=args.image_detail,
                )
                prediction_from_length: dict[str, Any] | None = None
                for generation_attempt, (
                    generation_profile,
                    response_format,
                ) in enumerate(response_formats, 1):
                    response = client.chat.completions.create(
                        model=args.model,
                        messages=messages,
                        max_tokens=args.max_tokens,
                        temperature=0,
                        response_format=response_format,
                    )
                    choice = response.choices[0]
                    if choice.finish_reason == "stop":
                        break
                    usage = response.usage
                    completion_tokens = (
                        usage.completion_tokens if usage is not None else None
                    )
                    if choice.finish_reason == "length":
                        # Some guided-decoding runs finish the complete object
                        # and then emit whitespace until max_tokens. Accept that
                        # case only when the entire stripped response is one
                        # JSON object valid under the original frozen schema.
                        try:
                            length_candidate = json.loads(
                                (choice.message.content or "").strip()
                            )
                        except (json.JSONDecodeError, TypeError):
                            length_candidate = None
                        if (
                            isinstance(length_candidate, dict)
                            and not validate_instance(
                                length_candidate,
                                project.schema,
                            )
                        ):
                            prediction_from_length = length_candidate
                            print(
                                f"[{position}/{len(selected)}] recovered complete "
                                "structured output at token limit",
                                flush=True,
                            )
                            break
                    if (
                        choice.finish_reason == "length"
                        and generation_attempt < len(response_formats)
                    ):
                        print(
                            f"[{position}/{len(selected)}] retrying compact "
                            f"structured output after {completion_tokens!r} tokens",
                            flush=True,
                        )
                        continue
                    raise ValueError(
                        "Incomplete Teacher output: "
                        f"finish_reason={choice.finish_reason!r}, "
                        f"completion_tokens={completion_tokens!r}"
                    )
                if prediction_from_length is not None:
                    prediction = prediction_from_length
                else:
                    text = choice.message.content or ""
                    prediction, parse_error = extract_json_object(text)
                    if parse_error:
                        raise ValueError(parse_error)
                prediction, sanitized_categories = neutralize_prohibited_language(
                    prediction
                )
                prediction, normalization_repairs = normalize_conditional_findings(
                    prediction,
                    conditional_module_names,
                )
                policy_sanitized_categories = sorted(sanitized_categories)
                schema_errors = validate_instance(prediction, project.schema)
                if schema_errors:
                    raise ValueError(f"Output Schema errors: {schema_errors[:10]}")
                encoded = json.dumps(prediction, ensure_ascii=False)
                prohibited = [
                    tag for tag, pattern in PROHIBITED_PATTERNS.items() if pattern.search(encoded)
                ]
                if prohibited:
                    raise ValueError(f"Prohibited Teacher output: {prohibited}")
                atomic_json(reference_path, prediction)
                policy_note = (
                    " policy-neutralized="
                    + ",".join(policy_sanitized_categories)
                    if policy_sanitized_categories
                    else ""
                )
                normalization_note = (
                    " conditional-normalized="
                    + ",".join(normalization_repairs)
                    if normalization_repairs
                    else ""
                )
                print(
                    f"[{position}/{len(selected)}] generated: "
                    f"{split}/{item_id}{policy_note}{normalization_note}"
                )
            except Exception as exc:  # noqa: BLE001
                failure = (
                    f"{split}/{item_id}: {type(exc).__name__}: {exc}"
                )
                failures.append(failure)
                print(
                    f"[{position}/{len(selected)}] FAILED: {failure}",
                    file=sys.stderr,
                    flush=True,
                )
                write_failure_report(
                    failure_report_path,
                    status="failed",
                    failures=failures,
                    processed=processed,
                    total=len(selected),
                )
                if args.max_failures and len(failures) >= args.max_failures:
                    print(
                        "Stopping Teacher generation after "
                        f"{len(failures)} failures (--max-failures).",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                continue

        records.append(
            {
                "id": item_id,
                "split": split,
                "reference_path": portable_path(reference_path),
                "reference_sha256": sha256_file(reference_path),
                "teacher_description_sha256": sha256_bytes(
                    str(item.get("teacher_description") or "").encode("utf-8")
                ),
            }
        )
        if position % args.progress_interval == 0:
            write_failure_report(
                failure_report_path,
                status="running_preflight" if partial_run else "running",
                failures=failures,
                processed=processed,
                total=len(selected),
            )

    if failures:
        print("TEACHER REFERENCE GENERATION: FAILED", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        print(f"- Failure report: {failure_report_path}", file=sys.stderr)
        return 1

    if partial_run:
        write_failure_report(
            failure_report_path,
            status="passed_preflight",
            failures=[],
            processed=processed,
            total=len(selected),
        )
        print("TEACHER REFERENCE PREFLIGHT: PASSED")
        print(f"- Valid references checked/generated: {len(records)}")
        print("- Full teacher_reference_manifest.json was intentionally not written.")
        return 0

    manifest = {
        "version": 1,
        "branch": "frozen_teacher",
        "frozen": True,
        "teacher_model": args.model,
        "teacher_project_root": portable_path(TEACHER_PROJECT_ROOT),
        "assembly_skill_filename": args.target_skill,
        "output_schema_sha256": sha256_file(
            TEACHER_PROJECT_ROOT / "Prompt" / "Output_Schema.json"
        ),
        "fixed_system_prompt_sha256": fixed_prompt_hash,
        "policy_sanitizer": {
            "enabled": True,
            "categories": sorted(NEUTRAL_LANGUAGE),
            "report_shape_changed": False,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "references": sorted(records, key=lambda row: (row["split"], row["id"])),
    }
    atomic_json(dataset_root / "teacher_reference_manifest.json", manifest)
    write_failure_report(
        failure_report_path,
        status="passed",
        failures=[],
        processed=processed,
        total=len(selected),
    )
    print("TEACHER REFERENCE GENERATION: PASSED")
    print(f"- Frozen references: {len(records)}")
    print(f"- Manifest: {dataset_root / 'teacher_reference_manifest.json'}")
    print("- Do not use --overwrite after SkillOpt optimization begins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
