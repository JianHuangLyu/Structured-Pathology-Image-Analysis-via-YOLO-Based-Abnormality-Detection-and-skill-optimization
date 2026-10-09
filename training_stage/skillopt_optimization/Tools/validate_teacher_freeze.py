#!/usr/bin/env python3
"""Verify that fixed Teacher controls and reference JSON files are unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEACHER_PROJECT_ROOT = ROOT / "vlm_inputs" / "teacher"
sys.path.insert(0, str(ROOT))

from skillopt.envs.pathology_morphology.project_context import ProjectContext  # noqa: E402
from Tools.manage_vlm_inputs import validate_paths as validate_vlm_paths  # noqa: E402


SPLITS = ("train", "val", "test")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(value: str, base: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="data/pathology_morphology/teacher_reference_manifest.json",
    )
    parser.add_argument(
        "--dataset-root",
        default="data/pathology_morphology",
    )
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    dataset_root = resolve_path(args.dataset_root)
    branch_root = ROOT / "vlm_inputs"
    branch_manifest_path = branch_root / "branch_integrity.json"
    if not branch_manifest_path.is_file() or validate_vlm_paths(
        branch_root,
        json.loads(branch_manifest_path.read_text(encoding="utf-8"))
        if branch_manifest_path.is_file()
        else {},
    ) != 0:
        print("TEACHER FREEZE VALIDATION: FAILED")
        print("- VLM branch snapshot integrity validation failed.")
        return 1
    if not manifest_path.is_file():
        print("TEACHER FREEZE VALIDATION: FAILED")
        print(f"- Missing freeze manifest: {manifest_path}")
        print("- Run `python run.py teacher` before training.")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("branch") != "frozen_teacher" or manifest.get("frozen") is not True:
        errors.append("Manifest must identify a frozen_teacher branch.")
    assembly_skill = str(manifest.get("assembly_skill_filename") or "")
    if not assembly_skill:
        errors.append("Manifest is missing assembly_skill_filename.")
        assembly_skill = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md"

    project = ProjectContext(
        str(TEACHER_PROJECT_ROOT),
        assembly_skill,
    )
    schema_path = TEACHER_PROJECT_ROOT / "Prompt" / "Output_Schema.json"
    if manifest.get("output_schema_sha256") != sha256_file(schema_path):
        errors.append("Teacher Output Schema differs from the frozen manifest.")
    fixed_system_prompt = project.compose_system_prompt(project.baseline_text)
    actual_prompt_hash = sha256_bytes(fixed_system_prompt.encode("utf-8"))
    if manifest.get("fixed_system_prompt_sha256") != actual_prompt_hash:
        errors.append("Fixed Prompt or baseline Skills changed after Teacher generation.")

    expected_references: dict[tuple[str, str], Path] = {}
    for split in SPLITS:
        item_path = dataset_root / split / "items.json"
        if not item_path.is_file():
            errors.append(f"Missing split manifest: {item_path}")
            continue
        items = json.loads(item_path.read_text(encoding="utf-8"))
        for item in items:
            item_id = str(item.get("id") or "")
            reference_value = str(item.get("reference_output_path") or "")
            expected_references[(split, item_id)] = resolve_path(
                reference_value,
                dataset_root / split,
            )

    frozen_items: set[tuple[str, str]] = set()
    for entry in manifest.get("references", []):
        split = str(entry.get("split") or "")
        item_id = str(entry.get("id") or "")
        frozen_items.add((split, item_id))
        reference_path = resolve_path(str(entry.get("reference_path") or ""))
        expected_path = expected_references.get((split, item_id))
        if expected_path is not None and reference_path != expected_path:
            errors.append(
                f"{split}/{item_id}: dataset reference path differs from frozen manifest."
            )
        if not reference_path.is_file():
            errors.append(f"{split}/{item_id}: frozen reference is missing: {reference_path}")
            continue
        if sha256_file(reference_path) != entry.get("reference_sha256"):
            errors.append(f"{split}/{item_id}: frozen reference hash changed.")

    expected_items = set(expected_references)
    missing = sorted(expected_items - frozen_items)
    unexpected = sorted(frozen_items - expected_items)
    if missing:
        errors.append(f"Dataset items without frozen references: {missing[:10]}")
    if unexpected:
        errors.append(f"Frozen references without dataset items: {unexpected[:10]}")

    if errors:
        print("TEACHER FREEZE VALIDATION: FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("TEACHER FREEZE VALIDATION: PASSED")
    print(f"- Teacher model: {manifest.get('teacher_model')}")
    print(f"- Fixed references: {len(frozen_items)}")
    print(f"- Fixed runtime context SHA-256: {actual_prompt_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
