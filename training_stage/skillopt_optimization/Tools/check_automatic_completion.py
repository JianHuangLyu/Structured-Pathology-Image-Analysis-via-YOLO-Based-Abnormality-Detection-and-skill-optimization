#!/usr/bin/env python3
"""Audit whether every requested automatic SkillOpt experiment is complete."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "pathology_morphology" / "student_vlms.yaml"
PROFILE_DATASETS = {
    "smoke": "data/pathology_smoke",
    "pilot": "data/pathology_pilot",
    "full": "data/pathology_morphology",
    "one_week": "data/pathology_morphology",
}
ONE_WEEK_DEFAULT_MODELS = [
    "gemma4_31b",
    "qwen3_vl_32b",
    "mistral_small_3_1_24b",
]


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def load_json_value(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def registry_models(path: Path) -> dict[str, str]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise ValueError(f"Registry has no Student models: {path}")
    result: dict[str, str] = {}
    for entry in models:
        if not isinstance(entry, dict) or not entry.get("key") or not entry.get("model_id"):
            raise ValueError(f"Invalid Student model entry: {entry}")
        result[str(entry["key"])] = str(entry["model_id"])
    return result


def check_file(
    path: Path,
    label: str,
    missing: list[dict[str, str]],
) -> None:
    if not path.is_file():
        missing.append({"artifact": label, "path": str(path)})


def audit_cell(
    *,
    root: Path,
    profile: str,
    seed: int,
    key: str,
    model_id: str,
    component: str,
) -> tuple[bool, list[dict[str, str]]]:
    run_root = root / key / component / f"seed_{seed}"
    missing: list[dict[str, str]] = []
    required_files = {
        "pipeline summary": run_root / "pipeline_summary.json",
        "pipeline state": run_root / "pipeline_state.json",
        "Student input manifest": run_root / "student_input_manifest.json",
        "baseline summary": run_root / "baseline_test" / "eval_summary.json",
        "baseline rollouts": run_root / "baseline_test" / "rollouts.json",
        "SkillOpt summary": run_root / "skillopt" / "summary.json",
        "SkillOpt runtime state": run_root / "skillopt" / "runtime_state.json",
        "best candidate": run_root / "skillopt" / "best_skill.md",
        "final summary": run_root / "final_test" / "eval_summary.json",
        "final rollouts": run_root / "final_test" / "rollouts.json",
    }
    for label, path in required_files.items():
        check_file(path, label, missing)

    summary_path = required_files["pipeline summary"]
    summary = load_json(summary_path)
    if summary_path.is_file() and summary is None:
        missing.append(
            {
                "artifact": "valid pipeline summary JSON",
                "path": str(summary_path),
            }
        )
    if summary is not None:
        expected = {
            "status": "completed",
            "profile": profile,
            "student_key": key,
            "student_model": model_id,
            "target_component": component,
            "seed": seed,
        }
        for field, value in expected.items():
            if summary.get(field) != value:
                missing.append(
                    {
                        "artifact": f"pipeline summary field {field}",
                        "path": str(summary_path),
                        "detail": (
                            f"expected={value!r}, actual={summary.get(field)!r}"
                        ),
                    }
                )

    state_path = required_files["pipeline state"]
    state = load_json(state_path)
    if state_path.is_file() and state is None:
        missing.append(
            {
                "artifact": "valid pipeline state JSON",
                "path": str(state_path),
            }
        )
    if state is not None and state.get("status") != "completed":
        missing.append(
            {
                "artifact": "pipeline completed state",
                "path": str(state_path),
                "detail": f"actual={state.get('status')!r}",
            }
        )

    for evaluation_name in ("baseline_test", "final_test"):
        summary_path = run_root / evaluation_name / "eval_summary.json"
        rollouts_path = run_root / evaluation_name / "rollouts.json"
        evaluation_summary = load_json(summary_path)
        rollouts = load_json_value(rollouts_path)
        if summary_path.is_file() and evaluation_summary is None:
            missing.append(
                {
                    "artifact": f"valid {evaluation_name} summary JSON",
                    "path": str(summary_path),
                }
            )
        if rollouts_path.is_file() and not isinstance(rollouts, list):
            missing.append(
                {
                    "artifact": f"valid {evaluation_name} rollouts JSON array",
                    "path": str(rollouts_path),
                }
            )
        if evaluation_summary is not None and isinstance(rollouts, list):
            n_items = evaluation_summary.get("n_items")
            runtime_error_count = sum(
                1
                for row in rollouts
                if not isinstance(row, dict)
                or row.get("rollout_complete", True) is False
                or "runtime_error" in (row.get("failure_tags") or [])
            )
            if (
                not isinstance(n_items, int)
                or n_items <= 0
                or len(rollouts) != n_items
                or runtime_error_count > 0
            ):
                missing.append(
                    {
                        "artifact": f"complete {evaluation_name} rollout count",
                        "path": str(rollouts_path),
                        "detail": (
                            f"summary_n_items={n_items!r}, "
                            f"rollouts={len(rollouts)}, "
                            f"runtime_errors={runtime_error_count}"
                        ),
                    }
                )

    train_summary = load_json(required_files["SkillOpt summary"])
    runtime_state = load_json(required_files["SkillOpt runtime state"])
    if (
        required_files["SkillOpt summary"].is_file()
        and train_summary is None
    ):
        missing.append(
            {
                "artifact": "valid SkillOpt summary JSON",
                "path": str(required_files["SkillOpt summary"]),
            }
        )
    if (
        required_files["SkillOpt runtime state"].is_file()
        and runtime_state is None
    ):
        missing.append(
            {
                "artifact": "valid SkillOpt runtime state JSON",
                "path": str(required_files["SkillOpt runtime state"]),
            }
        )
    best_candidate = required_files["best candidate"]
    if best_candidate.is_file() and best_candidate.stat().st_size == 0:
        missing.append(
            {
                "artifact": "non-empty best candidate",
                "path": str(best_candidate),
            }
        )
    if train_summary is not None and runtime_state is not None:
        config = train_summary.get("config") or {}
        expected_steps = int(config.get("steps_per_epoch") or 0) * int(
            config.get("num_epochs") or 0
        )
        last_step = int(runtime_state.get("last_completed_step") or 0)
        if expected_steps > 0 and last_step < expected_steps:
            missing.append(
                {
                    "artifact": "all SkillOpt training steps",
                    "path": str(required_files["SkillOpt runtime state"]),
                    "detail": (
                        f"last_completed_step={last_step}, "
                        f"expected_steps={expected_steps}"
                    ),
                }
            )

    return not missing, missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check Teacher artifacts and every requested Student/component "
            "pipeline. Exit 0=complete, 3=incomplete."
        )
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_DATASETS),
        default="smoke",
    )
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["skill", "prompt"],
        default=["skill", "prompt"],
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--dry-run", "--print-plan", action="store_true")
    return parser


def main() -> int:
    args, _unknown = build_parser().parse_known_args()
    if args.dry_run:
        print("COMPLETION CHECK: SKIPPED FOR DRY-RUN")
        return 0
    try:
        models = registry_models(resolve_path(args.registry))
        selected = args.models or (
            list(ONE_WEEK_DEFAULT_MODELS)
            if args.profile == "one_week"
            else list(models)
        )
        unknown = [key for key in selected if key not in models]
        if unknown:
            raise ValueError(
                f"Unknown Student keys {unknown}; available={list(models)}"
            )
        dataset_root = resolve_path(
            args.dataset_root or PROFILE_DATASETS[args.profile]
        )
        output_root = (
            resolve_path(args.output_root)
            if args.output_root
            else ROOT
            / "outputs"
            / "vlm_ablation"
            / args.profile
            / f"seed_{args.seed}"
        )
        shard_label = os.getenv("SKILLOPT_COMPONENT_SHARD", "").strip()
        if shard_label:
            if shard_label not in {"skill", "prompt"}:
                raise ValueError(
                    "SKILLOPT_COMPONENT_SHARD must be skill or prompt"
                )
            if args.components != [shard_label]:
                raise ValueError(
                    "Component shard does not match --components: "
                    f"shard={shard_label!r}, components={args.components!r}"
                )
        missing: list[dict[str, str]] = []
        check_file(
            dataset_root / "dataset_preparation_manifest.json",
            "dataset preparation manifest",
            missing,
        )
        check_file(
            dataset_root / "teacher_reference_manifest.json",
            "frozen Teacher reference manifest",
            missing,
        )
        dataset_manifest = load_json(
            dataset_root / "dataset_preparation_manifest.json"
        )
        teacher_manifest = load_json(
            dataset_root / "teacher_reference_manifest.json"
        )
        if dataset_manifest is not None and teacher_manifest is not None:
            split_counts = dataset_manifest.get("split_counts") or {}
            expected_references = sum(
                int(split_counts.get(split) or 0)
                for split in ("train", "val", "test")
            )
            references = teacher_manifest.get("references")
            actual_references = (
                len(references) if isinstance(references, list) else -1
            )
            if (
                expected_references <= 0
                or actual_references != expected_references
            ):
                missing.append(
                    {
                        "artifact": "complete frozen Teacher reference count",
                        "path": str(
                            dataset_root
                            / "teacher_reference_manifest.json"
                        ),
                        "detail": (
                            f"expected={expected_references}, "
                            f"actual={actual_references}"
                        ),
                    }
                )

        cells: list[dict[str, Any]] = []
        for key in selected:
            for component in args.components:
                complete, cell_missing = audit_cell(
                    root=output_root,
                    profile=args.profile,
                    seed=args.seed,
                    key=key,
                    model_id=models[key],
                    component=component,
                )
                cells.append(
                    {
                        "student_key": key,
                        "student_model": models[key],
                        "component": component,
                        "complete": complete,
                        "missing": cell_missing,
                    }
                )
                missing.extend(
                    {
                        **entry,
                        "student_key": key,
                        "component": component,
                    }
                    for entry in cell_missing
                )

        if not shard_label:
            final_files = {
                "automatic summary": output_root / "automatic_summary.json",
                "matrix JSON": output_root / "ablation_summary.json",
                "matrix CSV": output_root / "ablation_summary.csv",
            }
            for label, path in final_files.items():
                check_file(path, label, missing)
            automatic_summary = load_json(final_files["automatic summary"])
            if (
                automatic_summary is not None
                and automatic_summary.get("status") != "completed"
            ):
                missing.append(
                    {
                        "artifact": "successful automatic summary status",
                        "path": str(final_files["automatic summary"]),
                        "detail": (
                            f"actual={automatic_summary.get('status')!r}"
                        ),
                    }
                )
            for key in selected:
                check_file(
                    output_root / key / "model_summary.json",
                    f"{key} model summary JSON",
                    missing,
                )
                check_file(
                    output_root / key / "model_summary.csv",
                    f"{key} model summary CSV",
                    missing,
                )

        payload = {
            "version": 1,
            "status": "complete" if not missing else "incomplete",
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "profile": args.profile,
            "seed": args.seed,
            "split_seed": args.split_seed,
            "dataset_root": str(dataset_root),
            "output_root": str(output_root),
            "requested_models": selected,
            "requested_components": args.components,
            "expected_cells": len(selected) * len(args.components),
            "completed_cells": sum(
                1 for cell in cells if cell["complete"]
            ),
            "cells": cells,
            "missing": missing,
        }
        audit_suffix = f"_{shard_label}" if shard_label else ""
        audit_path = output_root / f"completion_check{audit_suffix}.json"
        atomic_json(audit_path, payload)
        print("\nAUTOMATIC PIPELINE COMPLETION CHECK")
        print(
            f"- Cells: {payload['completed_cells']}/"
            f"{payload['expected_cells']} complete"
        )
        print(f"- Status: {payload['status'].upper()}")
        print(f"- Audit: {audit_path}")
        if missing:
            print("- First missing/inconsistent artifacts:")
            for entry in missing[:20]:
                scope = ""
                if entry.get("student_key"):
                    scope = (
                        f"{entry['student_key']}/"
                        f"{entry.get('component', '')}: "
                    )
                detail = (
                    f" ({entry['detail']})" if entry.get("detail") else ""
                )
                print(
                    f"  - {scope}{entry['artifact']}: "
                    f"{entry['path']}{detail}"
                )
            return 3
        return 0
    except (OSError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"COMPLETION CHECK FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
