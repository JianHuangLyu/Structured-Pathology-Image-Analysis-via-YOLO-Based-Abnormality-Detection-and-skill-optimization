#!/usr/bin/env python3
"""Validate pathology split files, images, references, and scoring paths."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_REPORTED_ERRORS = 100
PROGRESS_INTERVAL = 10_000


def get_path(value: dict, dotted_path: str):
    current = value
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", default="data/pathology_morphology")
    parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
    )
    parser.add_argument(
        "--target-component",
        choices=["skill", "prompt"],
        default="skill",
    )
    parser.add_argument(
        "--project-root",
        default="vlm_inputs/student",
        help="Student Prompt/Skills working copy whose schema and mapping are validated.",
    )
    args = parser.parse_args()

    from skillopt.envs.pathology_morphology.dataloader import PathologyMorphologyDataLoader
    from skillopt.envs.pathology_morphology.evaluator import (
        scoring_path_is_applicable,
        validate_instance,
    )
    from skillopt.envs.pathology_morphology.project_context import ProjectContext

    project_root = Path(args.project_root).expanduser()
    if not project_root.is_absolute():
        project_root = ROOT / project_root
    project = ProjectContext(
        str(project_root.resolve()),
        args.target_skill,
        target_component=args.target_component,
    )
    loader = PathologyMorphologyDataLoader(
        split_dir=str((ROOT / args.split_dir).resolve()),
        split_mode="split_dir",
        seed=2026,
    )
    loader.setup({"split_dir": str((ROOT / args.split_dir).resolve()), "split_mode": "split_dir"})

    errors = []
    error_count = 0
    counts = {}
    total_items = sum(
        len(items)
        for items in (
            loader.train_items,
            loader.val_items,
            loader.test_items,
        )
    )
    processed_items = 0

    def add_error(message: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < MAX_REPORTED_ERRORS:
            errors.append(message)

    for split_name, items in (
        ("train", loader.train_items),
        ("val", loader.val_items),
        ("test", loader.test_items),
    ):
        counts[split_name] = len(items)
        if not items:
            add_error(f"{split_name}: split is empty")
        for item in items:
            for image_path in item["image_paths"]:
                if not Path(image_path).is_file():
                    add_error(
                        f"{split_name}/{item['id']}: missing image {image_path}"
                    )
            schema_errors = validate_instance(item["reference_output"], project.schema)
            if schema_errors:
                add_error(
                    f"{split_name}/{item['id']}: reference schema errors: {schema_errors[:5]}"
                )
            for score_path in project.scoring_paths:
                if not scoring_path_is_applicable(
                    item["reference_output"],
                    score_path,
                ):
                    continue
                if get_path(item["reference_output"], score_path) is None:
                    add_error(
                        f"{split_name}/{item['id']}: missing target scoring path {score_path}"
                    )
            processed_items += 1
            if (
                processed_items % PROGRESS_INTERVAL == 0
                or processed_items == total_items
            ):
                percentage = (
                    100.0 * processed_items / total_items
                    if total_items
                    else 100.0
                )
                print(
                    "Validation progress: "
                    f"{processed_items}/{total_items} ({percentage:.1f}%)"
                )

    if error_count:
        print("PATHOLOGY DATASET VALIDATION: FAILED")
        for error in errors:
            print(f"- {error}")
        omitted = error_count - len(errors)
        if omitted:
            print(f"- ... {omitted} additional errors omitted")
        print(f"- Total validation errors: {error_count}")
        return 1

    print("PATHOLOGY DATASET VALIDATION: PASSED")
    print(f"- Target Skill: {project.target_skill_name}")
    print(f"- Scoring paths: {project.scoring_paths}")
    print(f"- Split counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
