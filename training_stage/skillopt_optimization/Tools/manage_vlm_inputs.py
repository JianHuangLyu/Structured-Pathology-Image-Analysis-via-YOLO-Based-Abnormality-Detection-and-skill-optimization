#!/usr/bin/env python3
"""Create and validate independent Teacher/Student Prompt + Skills snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT.parent / "2026NCHC_Summer_Intern"
DEFAULT_OUTPUT = ROOT / "vlm_inputs"
MANIFEST_NAME = "branch_integrity.json"
SNAPSHOT_DIRS = ("Prompt", "Skills")
REQUIRED_SKILL_FIELDS = ("Skill_Name", "Description", "Task", "Assess", "Rules", "Output")
STUDENT_PROMPT_CONTRACT_PATTERNS = {
    "schema_path": re.compile(r"\bOUTPUT_SCHEMA_PATH\b"),
    "single_json_object": re.compile(
        r"Return\s+one\s+JSON\s+object",
        re.IGNORECASE,
    ),
    "prohibited_outputs": re.compile(
        r"Do\s+not\s+output\s+or\s+infer",
        re.IGNORECASE,
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def snapshot_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for directory in SNAPSHOT_DIRS:
        base = root / directory
        if not base.is_dir():
            raise FileNotFoundError(f"Missing source directory: {base}")
        for path in sorted(base.rglob("*")):
            if path.is_file():
                files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def parse_skill_contract(text: str) -> dict[str, Any]:
    name_match = re.search(r"(?m)^Skill_Name:\s*(\S+)\s*$", text)
    output_match = re.search(r"(?ms)^Output:\s*\n(?P<body>.*)$", text)
    outputs = (
        re.findall(r"(?m)^-\s+([A-Za-z0-9_]+)\s*$", output_match.group("body"))
        if output_match
        else []
    )
    missing = [
        field
        for field in REQUIRED_SKILL_FIELDS
        if not re.search(rf"(?m)^{re.escape(field)}:\s*", text)
    ]
    return {
        "skill_name": name_match.group(1) if name_match else "",
        "outputs": outputs,
        "missing_fields": missing,
    }


def make_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def copy_snapshot(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for directory in SNAPSHOT_DIRS:
            shutil.copytree(source / directory, destination / directory)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def initialize(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    teacher = output / "teacher"
    student = output / "student"
    manifest_path = output / MANIFEST_NAME

    if teacher.exists() or student.exists() or manifest_path.exists():
        print(
            f"Refusing to replace existing VLM snapshots under {output}. "
            "Validate them with `python run.py vlm-inputs validate`.",
            file=sys.stderr,
        )
        return 1
    source_files = snapshot_files(source)
    output.mkdir(parents=True, exist_ok=True)
    copy_snapshot(source, teacher)
    copy_snapshot(source, student)

    skill_contracts = {
        path.name: parse_skill_contract(path.read_text(encoding="utf-8"))
        for path in sorted((source / "Skills").glob("*.md"))
    }
    invalid_contracts = {
        name: contract
        for name, contract in skill_contracts.items()
        if contract["missing_fields"]
        or not contract["skill_name"]
        or not contract["outputs"]
    }
    if invalid_contracts:
        shutil.rmtree(teacher, ignore_errors=True)
        shutil.rmtree(student, ignore_errors=True)
        print(f"Invalid source Skill contracts: {invalid_contracts}", file=sys.stderr)
        return 1

    schema_relative = "Prompt/Output_Schema.json"
    schema_hash = source_files.get(schema_relative)
    if not schema_hash:
        shutil.rmtree(teacher, ignore_errors=True)
        shutil.rmtree(student, ignore_errors=True)
        print("Source is missing Prompt/Output_Schema.json.", file=sys.stderr)
        return 1

    manifest = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source),
        "source_files": source_files,
        "branches": {
            "teacher": {
                "root": "teacher",
                "model_role": "frozen_medgemma_1_5",
                "frozen": True,
                "mutable_files": [],
            },
            "student": {
                "root": "student",
                "model_role": "gemma_4_31b_huggingface_target",
                "model_id": "google/gemma-4-31B-it",
                "model_weights_frozen": True,
                "trainable_files": [
                    "Prompt/Prompt.md",
                    "Skills/*.md",
                ],
                "locked_files": sorted(
                    path
                    for path in source_files
                    if not (
                        path == "Prompt/Prompt.md"
                        or path.startswith("Skills/")
                    )
                ),
            },
        },
        "output_contract": {
            "relative_path": schema_relative,
            "sha256": schema_hash,
            "applies_to": ["teacher", "student"],
            "mutable": False,
            "validation": "both model outputs must validate against this exact schema",
        },
        "student_skill_contracts": skill_contracts,
        "student_prompt_required_contracts": sorted(
            STUDENT_PROMPT_CONTRACT_PATTERNS
        ),
    }
    atomic_json(manifest_path, manifest)
    make_read_only(teacher)
    print("VLM INPUT SNAPSHOT INITIALIZATION: PASSED")
    print(f"- Source: {source}")
    print(f"- Teacher (read-only): {teacher}")
    print(f"- Student (Prompt.md + Skills trainable): {student}")
    print(f"- Locked Output Schema SHA-256: {schema_hash}")
    return validate_paths(output, manifest)


def validate_paths(output: Path, manifest: dict[str, Any]) -> int:
    errors: list[str] = []
    source_files = manifest.get("source_files") or {}
    teacher = output / str(manifest["branches"]["teacher"]["root"])
    student = output / str(manifest["branches"]["student"]["root"])

    try:
        teacher_files = snapshot_files(teacher)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Teacher snapshot cannot be read: {exc}")
        teacher_files = {}
    if teacher_files != source_files:
        missing = sorted(set(source_files) - set(teacher_files))
        unexpected = sorted(set(teacher_files) - set(source_files))
        changed = sorted(
            path
            for path in set(source_files) & set(teacher_files)
            if source_files[path] != teacher_files[path]
        )
        errors.append(
            "Teacher snapshot changed "
            f"(missing={missing[:5]}, unexpected={unexpected[:5]}, changed={changed[:5]})."
        )
    writable_teacher_files = [
        path.relative_to(teacher).as_posix()
        for path in teacher.rglob("*")
        if path.is_file() and path.stat().st_mode & 0o222
    ]
    if writable_teacher_files:
        errors.append(
            f"Teacher files must be read-only: {writable_teacher_files[:5]}"
        )

    try:
        student_files = snapshot_files(student)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Student snapshot cannot be read: {exc}")
        student_files = {}
    if set(student_files) != set(source_files):
        errors.append("Student Prompt/Skills file set differs from its baseline snapshot.")

    locked_files = manifest["branches"]["student"].get("locked_files") or []
    for relative in locked_files:
        if student_files.get(relative) != source_files.get(relative):
            errors.append(f"Student locked control changed: {relative}")

    expected_contracts = manifest.get("student_skill_contracts") or {}
    for filename, expected in expected_contracts.items():
        path = student / "Skills" / filename
        if not path.is_file():
            errors.append(f"Student Skill is missing: {filename}")
            continue
        actual = parse_skill_contract(path.read_text(encoding="utf-8"))
        if actual["missing_fields"]:
            errors.append(
                f"Student Skill {filename} is missing fields: {actual['missing_fields']}"
            )
        if actual["skill_name"] != expected.get("skill_name"):
            errors.append(f"Student Skill_Name changed: {filename}")
        if actual["outputs"] != expected.get("outputs"):
            errors.append(f"Student Skill Output contract changed: {filename}")

    student_prompt = student / "Prompt" / "Prompt.md"
    if not student_prompt.is_file():
        errors.append("Student Prompt/Prompt.md is missing.")
    else:
        prompt_text = student_prompt.read_text(encoding="utf-8")
        for name, pattern in STUDENT_PROMPT_CONTRACT_PATTERNS.items():
            if not pattern.search(prompt_text):
                errors.append(f"Student Prompt lost required contract: {name}")

    output_contract = manifest.get("output_contract") or {}
    schema_relative = str(output_contract.get("relative_path") or "")
    expected_schema_hash = str(output_contract.get("sha256") or "")
    teacher_schema = teacher / schema_relative
    student_schema = student / schema_relative
    for branch_name, schema_path in (
        ("Teacher", teacher_schema),
        ("Student", student_schema),
    ):
        if not schema_path.is_file():
            errors.append(f"{branch_name} Output Schema is missing: {schema_path}")
        elif sha256_file(schema_path) != expected_schema_hash:
            errors.append(f"{branch_name} Output Schema hash changed.")

    if manifest["branches"]["teacher"].get("frozen") is not True:
        errors.append("Teacher branch must be marked frozen.")
    if manifest["branches"]["student"].get("model_id") != "google/gemma-4-31B-it":
        errors.append("Student model must be google/gemma-4-31B-it.")
    if manifest["branches"]["student"].get("model_weights_frozen") is not True:
        errors.append("Student model weights must remain frozen.")

    if errors:
        print("VLM INPUT SNAPSHOT VALIDATION: FAILED")
        for error in errors:
            print(f"- {error}")
        return 1
    print("VLM INPUT SNAPSHOT VALIDATION: PASSED")
    print(f"- Teacher files frozen and unchanged: {len(teacher_files)}")
    print("- Student trainable scope: Prompt/Prompt.md + Skills/*.md")
    print(f"- Shared locked Output Schema SHA-256: {expected_schema_hash}")
    return 0


def validate(args: argparse.Namespace) -> int:
    output = Path(args.output).expanduser().resolve()
    manifest_path = output / MANIFEST_NAME
    if not manifest_path.is_file():
        print(
            f"Missing {manifest_path}; run `python run.py vlm-inputs initialize`.",
            file=sys.stderr,
        )
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return validate_paths(output, manifest)


def apply_student_candidate(args: argparse.Namespace) -> int:
    output = Path(args.output).expanduser().resolve()
    manifest_path = output / MANIFEST_NAME
    if not manifest_path.is_file():
        print(f"Missing VLM input manifest: {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if validate_paths(output, manifest) != 0:
        print("Refusing to apply a candidate to an invalid branch state.", file=sys.stderr)
        return 1

    candidate_path = Path(args.candidate).expanduser().resolve()
    if not candidate_path.is_file():
        print(f"Candidate does not exist: {candidate_path}", file=sys.stderr)
        return 1
    candidate = candidate_path.read_text(encoding="utf-8")
    student = output / str(manifest["branches"]["student"]["root"])

    if args.component == "prompt":
        target = student / "Prompt" / "Prompt.md"
        contract_errors = [
            f"Prompt lost required contract: {name}"
            for name, pattern in STUDENT_PROMPT_CONTRACT_PATTERNS.items()
            if not pattern.search(candidate)
        ]
    else:
        target = student / "Skills" / args.target_skill
        expected = (manifest.get("student_skill_contracts") or {}).get(args.target_skill)
        if expected is None:
            print(f"Unknown Student Skill: {args.target_skill}", file=sys.stderr)
            return 1
        actual = parse_skill_contract(candidate)
        contract_errors = []
        if actual["missing_fields"]:
            contract_errors.append(f"missing fields: {actual['missing_fields']}")
        if actual["skill_name"] != expected.get("skill_name"):
            contract_errors.append("Skill_Name changed")
        if actual["outputs"] != expected.get("outputs"):
            contract_errors.append("Skill Output contract changed")

    if contract_errors:
        print("STUDENT CANDIDATE APPLY: REFUSED", file=sys.stderr)
        for error in contract_errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    previous = target.read_bytes()
    new_bytes = candidate.encode("utf-8")
    previous_hash = hashlib.sha256(previous).hexdigest()
    new_hash = hashlib.sha256(new_bytes).hexdigest()
    if previous_hash == new_hash:
        print("STUDENT CANDIDATE APPLY: NO CHANGE")
        print(f"- Target already matches candidate: {target}")
        return 0

    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(new_bytes)
    temporary.replace(target)
    if validate_paths(output, manifest) != 0:
        restore = target.with_suffix(target.suffix + ".restore")
        restore.write_bytes(previous)
        restore.replace(target)
        print("Candidate failed post-apply validation; Student file was restored.", file=sys.stderr)
        return 1

    history_path = output / "student_update_history.json"
    if history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    else:
        history = []
    history.append(
        {
            "applied_at_utc": datetime.now(timezone.utc).isoformat(),
            "component": args.component,
            "target": target.relative_to(student).as_posix(),
            "candidate_source": str(candidate_path),
            "previous_sha256": previous_hash,
            "new_sha256": new_hash,
            "output_schema_sha256": manifest["output_contract"]["sha256"],
        }
    )
    atomic_json(history_path, history)
    print("STUDENT CANDIDATE APPLY: PASSED")
    print(f"- Updated: {target}")
    print(f"- New SHA-256: {new_hash}")
    print("- Teacher snapshot and Output Schema were not changed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action")

    initialize_parser = subparsers.add_parser("initialize")
    initialize_parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    initialize_parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    initialize_parser.set_defaults(handler=initialize)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    validate_parser.set_defaults(handler=validate)

    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument(
        "--component",
        choices=["prompt", "skill"],
        required=True,
    )
    apply_parser.add_argument("--candidate", required=True)
    apply_parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
    )
    apply_parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    apply_parser.set_defaults(handler=apply_student_candidate)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "handler", None):
        parser.print_help()
        return 2
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
