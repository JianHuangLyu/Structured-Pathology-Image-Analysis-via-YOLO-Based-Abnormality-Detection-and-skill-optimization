#!/usr/bin/env python3
"""Safe preparation, checkpoint seeding, and merge tools for Phi-3.5.

The accelerated experiment writes to a new matrix root. The legacy
seed_2026/phi_3_5_vision tree is a read-only provenance source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_MATRIX = ROOT / "outputs/vlm_ablation/one_week/seed_2026_accelerated_phi35"
DEFAULT_OLD_ROOT = ROOT / "outputs/vlm_ablation/one_week/seed_2026/phi_3_5_vision"
SOURCE_ROOT = ROOT.parent / "2026NCHC_Summer_Intern"
DATASET_ROOT = ROOT / "data/pathology_morphology"
TARGET_SKILL = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md"
MODEL_KEY = "phi_3_5_vision"
MODEL_ID = "microsoft/Phi-3.5-vision-instruct"
OPTIMIZER_ID = "google/medgemma-1.5-4b-it"
COMPONENTS = ("skill", "prompt")
MANAGED_MARKER = ".phi35_accelerated_v1.json"


class SafetyError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> bytes:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return text.encode("utf-8")


def write_new_or_identical(path: Path, payload: Any) -> None:
    """Create a JSON artifact; refuse to replace different existing content."""
    content = canonical_json(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise SafetyError(f"Refusing to overwrite conflicting artifact: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists():
        raise SafetyError(f"Stale temporary path requires inspection: {temporary}")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyError(f"Cannot read valid JSON from {path}: {exc}") from exc


def component_root(matrix_root: Path, component: str) -> Path:
    if component not in COMPONENTS:
        raise SafetyError(f"Unsupported component: {component}")
    return matrix_root / MODEL_KEY / component / "seed_2026"


def candidate_path(project_root: Path, component: str) -> Path:
    if component == "prompt":
        return project_root / "Prompt/Prompt.md"
    return project_root / "Skills" / TARGET_SKILL


def test_items() -> list[dict[str, Any]]:
    payload = read_json(DATASET_ROOT / "test/items.json")
    if not isinstance(payload, list) or not payload:
        raise SafetyError("Fixed test manifest must be a non-empty JSON list")
    ids = [str(item.get("id") or "") for item in payload if isinstance(item, dict)]
    if len(ids) != len(payload) or not all(ids) or len(ids) != len(set(ids)):
        raise SafetyError("Fixed test manifest has missing or duplicate IDs")
    return payload


def expected_shard_ids(shard_count: int, shard_index: int) -> list[str]:
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise SafetyError("Invalid shard count/index")
    return [
        str(item["id"])
        for position, item in enumerate(test_items())
        if position % shard_count == shard_index
    ]


def tree_manifest(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        rows.append({
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return rows


def ensure_managed_root(matrix_root: Path, old_root: Path) -> None:
    marker = matrix_root / MANAGED_MARKER
    marker_payload = {
        "version": 1,
        "purpose": "isolated Phi-3.5 two-shard accelerated experiment",
        "legacy_root_read_only": str(old_root.resolve()),
        "dataset_root": str(DATASET_ROOT.resolve()),
        "source_root": str(SOURCE_ROOT.resolve()),
    }
    if matrix_root.exists() and not marker.is_file():
        raise SafetyError(
            f"Output root exists without ownership marker; refusing: {matrix_root}"
        )
    matrix_root.mkdir(parents=True, exist_ok=True)
    write_new_or_identical(marker, marker_payload)


def copy_pristine_project(matrix_root: Path, component: str) -> Path:
    run_root = component_root(matrix_root, component)
    target = run_root / "student_input"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.copying")
        if temporary.exists():
            raise SafetyError(f"Stale partial project copy requires inspection: {temporary}")
        temporary.mkdir()
        shutil.copytree(SOURCE_ROOT / "Prompt", temporary / "Prompt")
        shutil.copytree(SOURCE_ROOT / "Skills", temporary / "Skills")
        os.replace(temporary, target)
    if not target.is_dir():
        raise SafetyError(f"Student input is not a directory: {target}")
    prompt_rows = tree_manifest(SOURCE_ROOT / "Prompt")
    skills_rows = tree_manifest(SOURCE_ROOT / "Skills")
    if prompt_rows != tree_manifest(target / "Prompt"):
        raise SafetyError(f"Student Prompt differs from source: {target}")
    if skills_rows != tree_manifest(target / "Skills"):
        raise SafetyError(f"Student Skills differ from source: {target}")
    write_new_or_identical(
        run_root / "student_input_manifest.json",
        {
            "version": 1,
            "component": component,
            "source_root": str(SOURCE_ROOT.resolve()),
            "prompt_tree": prompt_rows,
            "skills_tree": skills_rows,
        },
    )
    return target


def valid_checkpoint(result_path: Path, expected_id: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or str(payload.get("id") or "") != expected_id:
        return None
    if payload.get("rollout_complete") is not True:
        return None
    if "runtime_error" in (payload.get("failure_tags") or []):
        return None
    if not str(payload.get("request_fingerprint") or ""):
        return None
    return payload


def seed_checkpoints(
    matrix_root: Path,
    old_root: Path,
    component: str,
    shard_count: int,
) -> dict[str, Any]:
    run_root = component_root(matrix_root, component)
    old_run = old_root / component / "seed_2026"
    old_candidate = candidate_path(old_run / "student_input", component)
    new_candidate = candidate_path(run_root / "student_input", component)
    report: dict[str, Any] = {
        "component": component,
        "legacy_baseline": str((old_run / "baseline_test").resolve()),
        "candidate_match": False,
        "valid_reused": 0,
        "skipped_invalid": 0,
        "by_shard": {str(index): 0 for index in range(shard_count)},
    }
    predictions = old_run / "baseline_test/predictions"
    if not old_candidate.is_file() or not predictions.is_dir():
        return report
    if sha256_file(old_candidate) != sha256_file(new_candidate):
        raise SafetyError(f"Legacy candidate differs from source: {old_candidate}")
    report["candidate_match"] = True
    index_by_id = {
        str(item["id"]): position for position, item in enumerate(test_items())
    }
    for source_result in sorted(predictions.glob("*/result.json")):
        item_id = source_result.parent.name
        position = index_by_id.get(item_id)
        if position is None or valid_checkpoint(source_result, item_id) is None:
            report["skipped_invalid"] += 1
            continue
        shard_index = position % shard_count
        shard_name = f"shard_{shard_index:02d}_of_{shard_count:02d}"
        target_parent = run_root / "baseline_test_shards" / shard_name / "predictions"
        target = target_parent / item_id
        if target.exists():
            source_payload = valid_checkpoint(source_result, item_id)
            target_payload = valid_checkpoint(target / "result.json", item_id)
            if (
                source_payload is None
                or target_payload is None
                or source_payload["request_fingerprint"]
                != target_payload["request_fingerprint"]
            ):
                raise SafetyError(f"Conflicting seeded checkpoint: {target}")
            report["valid_reused"] += 1
            report["by_shard"][str(shard_index)] += 1
            continue
        target_parent.mkdir(parents=True, exist_ok=True)
        temporary = target_parent / f".{item_id}.copying"
        if temporary.exists():
            raise SafetyError(f"Stale checkpoint copy requires inspection: {temporary}")
        shutil.copytree(source_result.parent, temporary)
        if valid_checkpoint(temporary / "result.json", item_id) is None:
            raise SafetyError(f"Checkpoint changed during copy: {source_result}")
        os.replace(temporary, target)
        report["valid_reused"] += 1
        report["by_shard"][str(shard_index)] += 1
    return report


def legacy_inventory(old_root: Path) -> dict[str, Any]:
    files = [path for path in old_root.rglob("*") if path.is_file()]
    key_files: list[dict[str, Any]] = []
    for component in COMPONENTS:
        run_root = old_root / component / "seed_2026"
        for relative in ("pipeline_state.json", "student_input_manifest.json"):
            path = run_root / relative
            if path.is_file():
                key_files.append({"path": str(path.resolve()), "sha256": sha256_file(path)})
    return {
        "legacy_root": str(old_root.resolve()),
        "policy": "read_only_provenance; never delete, move, or overwrite",
        "file_count": len(files),
        "bytes_total": sum(path.stat().st_size for path in files),
        "key_files": key_files,
    }


def prepare(matrix_root: Path, old_root: Path, shard_count: int) -> None:
    if matrix_root.resolve() == old_root.resolve():
        raise SafetyError("Accelerated and legacy roots must be different")
    ensure_managed_root(matrix_root, old_root)
    reports = []
    for component in COMPONENTS:
        copy_pristine_project(matrix_root, component)
        reports.append(seed_checkpoints(matrix_root, old_root, component, shard_count))
    write_new_or_identical(
        matrix_root / "legacy_preservation_manifest.json",
        legacy_inventory(old_root),
    )
    write_new_or_identical(
        matrix_root / "checkpoint_seed_manifest.json",
        {"version": 1, "shard_count": shard_count, "reports": reports},
    )
    print(json.dumps({"matrix_root": str(matrix_root), "reports": reports}, indent=2))


def eval_stage_root(run_root: Path, stage: str) -> Path:
    if stage not in {"baseline", "final"}:
        raise SafetyError(f"Unsupported evaluation stage: {stage}")
    return run_root / f"{stage}_test"


def shard_root(run_root: Path, stage: str, index: int, count: int) -> Path:
    return run_root / f"{stage}_test_shards" / f"shard_{index:02d}_of_{count:02d}"


def merge_shards(
    matrix_root: Path,
    component: str,
    stage: str,
    shard_count: int,
) -> None:
    run_root = component_root(matrix_root, component)
    all_rows: list[dict[str, Any]] = []
    shard_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(shard_count):
        root = shard_root(run_root, stage, index, shard_count)
        summary = read_json(root / "eval_summary.json")
        rows = read_json(root / "rollouts.json")
        expected = expected_shard_ids(shard_count, index)
        if not isinstance(summary, dict) or not isinstance(rows, list):
            raise SafetyError(f"Malformed shard artifacts: {root}")
        if int(summary.get("eval_shard_count", -1)) != shard_count:
            raise SafetyError(f"Wrong shard count metadata: {root}")
        if int(summary.get("eval_shard_index", -1)) != index:
            raise SafetyError(f"Wrong shard index metadata: {root}")
        ids = [str(row.get("id") or "") for row in rows if isinstance(row, dict)]
        if len(ids) != len(rows) or set(ids) != set(expected):
            raise SafetyError(
                f"Shard coverage mismatch at {root}: got={len(ids)} expected={len(expected)}"
            )
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise SafetyError(f"Duplicate IDs within/across shards: {root}")
        bad = [
            str(row.get("id") or "")
            for row in rows
            if row.get("rollout_complete") is not True
            or "runtime_error" in (row.get("failure_tags") or [])
        ]
        if bad:
            raise SafetyError(f"Shard has runtime errors: {root}: {bad[:5]}")
        actual_hash = str(summary.get("item_ids_sha256") or "")
        expected_hash = sha256_bytes("\n".join(sorted(ids)).encode("utf-8"))
        if actual_hash != expected_hash:
            raise SafetyError(f"Shard item hash mismatch: {root}")
        seen.update(ids)
        all_rows.extend(rows)
        shard_records.append({
            "index": index,
            "root": str(root.resolve()),
            "n_items": len(rows),
            "item_ids_sha256": actual_hash,
        })
    expected_all = {str(item["id"]) for item in test_items()}
    if seen != expected_all:
        raise SafetyError(
            f"Merged coverage mismatch: got={len(seen)} expected={len(expected_all)}"
        )
    all_rows.sort(key=lambda row: str(row["id"]))
    hard = sum(float(row.get("hard") or 0) for row in all_rows) / len(all_rows)
    soft = sum(float(row.get("soft") or 0) for row in all_rows) / len(all_rows)
    output = eval_stage_root(run_root, stage)
    write_new_or_identical(output / "rollouts.json", all_rows)
    skill = (
        candidate_path(run_root / "student_input", component)
        if stage == "baseline"
        else run_root / "skillopt/best_skill.md"
    )
    write_new_or_identical(
        output / "eval_summary.json",
        {
            "skill": str(skill.resolve()),
            "split": "valid_unseen",
            "n_items": len(all_rows),
            "hard": hard,
            "soft": soft,
            "merged_from_shards": shard_count,
            "item_ids_sha256": sha256_bytes(
                "\n".join(str(row["id"]) for row in all_rows).encode("utf-8")
            ),
        },
    )
    write_new_or_identical(
        output / "shard_manifest.json",
        {
            "version": 1,
            "component": component,
            "stage": stage,
            "shard_count": shard_count,
            "shards": shard_records,
        },
    )
    print(f"Merged {stage}/{component}: n={len(all_rows)} hard={hard:.6f} soft={soft:.6f}")


def evaluation_details(root: Path) -> dict[str, Any]:
    summary = read_json(root / "eval_summary.json")
    rows = read_json(root / "rollouts.json")
    names = (
        "schema_validity",
        "field_value_similarity",
        "status_accuracy",
        "visible_evidence_consistency",
        "summary_consistency",
        "prohibited_output_avoidance",
    )
    means: dict[str, float | None] = {}
    for name in names:
        values = [
            float(row["component_scores"][name])
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("component_scores"), dict)
            and isinstance(row["component_scores"].get(name), (int, float))
        ]
        means[name] = sum(values) / len(values) if values else None
    failures = Counter(
        str(tag)
        for row in rows
        if isinstance(row, dict)
        for tag in (row.get("failure_tags") or [])
    )
    usage = {
        key: sum(
            int((row.get("usage") or {}).get(key) or 0)
            for row in rows
            if isinstance(row, dict)
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return {
        "n_items": summary["n_items"],
        "hard": summary["hard"],
        "soft": summary["soft"],
        "component_means": means,
        "failure_counts": dict(sorted(failures.items())),
        "usage_totals": usage,
        "summary_path": str((root / "eval_summary.json").resolve()),
        "rollouts_path": str((root / "rollouts.json").resolve()),
    }


def finalize_component(matrix_root: Path, component: str) -> None:
    run_root = component_root(matrix_root, component)
    output = run_root / "pipeline_summary.json"
    if output.is_file():
        if read_json(output).get("status") == "completed":
            print(f"Already finalized: {output}")
            return
        raise SafetyError(f"Conflicting incomplete pipeline summary: {output}")
    train_root = run_root / "skillopt"
    train_summary = read_json(train_root / "summary.json")
    runtime_state = read_json(train_root / "runtime_state.json")
    config = train_summary.get("config") or {}
    expected_steps = int(config.get("steps_per_epoch") or 0) * int(
        config.get("num_epochs") or 0
    )
    if expected_steps < 1 or int(runtime_state.get("last_completed_step") or 0) < expected_steps:
        raise SafetyError(f"Training is incomplete: {train_root}")
    best = train_root / "best_skill.md"
    if not best.is_file() or best.stat().st_size == 0:
        raise SafetyError(f"Missing best candidate: {best}")
    baseline = evaluation_details(run_root / "baseline_test")
    final = evaluation_details(run_root / "final_test")
    finished = utc_now()
    payload = {
        "version": 1,
        "status": "completed",
        "profile": "one_week",
        "profile_settings": {
            "runtime_limit": 0,
            "epochs": 1,
            "batch_size": 2048,
            "selection_size": 64,
            "test_size": 0,
            "eval_shards": 2,
        },
        "target_component": component,
        "target_skill": TARGET_SKILL,
        "student_key": MODEL_KEY,
        "student_model": MODEL_ID,
        "optimizer_backend": "openai_compatible",
        "optimizer_model": OPTIMIZER_ID,
        "student_input_root": str((run_root / "student_input").resolve()),
        "student_input_manifest": str((run_root / "student_input_manifest.json").resolve()),
        "student_input_manifest_sha256": sha256_file(run_root / "student_input_manifest.json"),
        "seed": 2026,
        "split_seed": 2026,
        "dataset_root": str(DATASET_ROOT.resolve()),
        "teacher_reference_manifest": str(
            (DATASET_ROOT / "teacher_reference_manifest.json").resolve()
        ),
        "teacher_reference_manifest_sha256": sha256_file(
            DATASET_ROOT / "teacher_reference_manifest.json"
        ),
        "baseline": baseline,
        "final": final,
        "delta_hard": float(final["hard"]) - float(baseline["hard"]),
        "delta_soft": float(final["soft"]) - float(baseline["soft"]),
        "best_candidate": str(best.resolve()),
        "best_candidate_sha256": sha256_file(best),
        "applied_to_student": False,
        "finished_at_utc": finished,
        "total_wall_time_s": train_summary.get("total_wall_time_s"),
        "stages": [],
        "acceleration": {
            "eval_shards": 2,
            "student_data_parallel_size": 8,
            "training_student_data_parallel_size": 7,
            "legacy_root_untouched": True,
        },
    }
    write_new_or_identical(output, payload)
    write_new_or_identical(
        run_root / "pipeline_state.json",
        {
            "version": 1,
            "status": "completed",
            "target_component": component,
            "output_root": str(run_root.resolve()),
            "updated_at_utc": finished,
            "error": "",
        },
    )
    print(f"Finalized {component}: {output}")


def finalize_matrix(matrix_root: Path) -> None:
    from Tools.run_vlm_ablation import summary_row, write_matrix_summary
    model = {"key": MODEL_KEY, "model_id": MODEL_ID, "parameter_scale": "4.2B"}
    rows = [
        summary_row(model, component, component_root(matrix_root, component))
        for component in COMPONENTS
    ]
    write_matrix_summary(matrix_root, rows)


def record_submission(matrix_root: Path, pairs: list[str]) -> None:
    jobs: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SafetyError(f"Expected NAME=JOB_ID, got {pair!r}")
        name, job_id = pair.split("=", 1)
        if not name or not job_id.isdigit() or name in jobs:
            raise SafetyError(f"Invalid or duplicate job pair: {pair!r}")
        jobs[name] = job_id
    write_new_or_identical(
        matrix_root / "submission_manifest.json",
        {
            "version": 1,
            "submitted_at_utc": utc_now(),
            "matrix_root": str(matrix_root.resolve()),
            "jobs": jobs,
        },
    )
    print(json.dumps(jobs, indent=2))


def claim_submission(matrix_root: Path) -> None:
    write_new_or_identical(
        matrix_root / "submission_claim.json",
        {
            "version": 1,
            "purpose": "prevents duplicate accelerated DAG submission",
            "matrix_root": str(matrix_root.resolve()),
        },
    )
    print(f"Submission claimed: {matrix_root}")


def record_recovery(matrix_root: Path, label: str, pairs: list[str]) -> None:
    if not label or not label.replace("_", "").isalnum():
        raise SafetyError("Recovery label must contain only letters, digits, underscores")
    jobs: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SafetyError(f"Expected NAME=JOB_ID, got {pair!r}")
        name, job_id = pair.split("=", 1)
        if not name or not job_id.isdigit() or name in jobs:
            raise SafetyError(f"Invalid or duplicate job pair: {pair!r}")
        jobs[name] = job_id
    write_new_or_identical(
        matrix_root / f"submission_recovery_{label}.json",
        {
            "version": 1,
            "reason": "replace Slurm-spooled scripts with isolated node-local caches",
            "supersedes": str((matrix_root / "submission_manifest.json").resolve()),
            "jobs": jobs,
        },
    )
    print(json.dumps(jobs, indent=2))


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--matrix-root", default=str(DEFAULT_MATRIX))
    sub = value.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--old-root", default=str(DEFAULT_OLD_ROOT))
    prepare_parser.add_argument("--shard-count", type=int, default=2)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--component", choices=COMPONENTS, required=True)
    merge_parser.add_argument("--stage", choices=("baseline", "final"), required=True)
    merge_parser.add_argument("--shard-count", type=int, default=2)
    component_parser = sub.add_parser("finalize-component")
    component_parser.add_argument("--component", choices=COMPONENTS, required=True)
    sub.add_parser("finalize-matrix")
    sub.add_parser("claim-submission")
    submission_parser = sub.add_parser("record-submission")
    submission_parser.add_argument("pairs", nargs="+")
    recovery_parser = sub.add_parser("record-recovery")
    recovery_parser.add_argument("--label", required=True)
    recovery_parser.add_argument("pairs", nargs="+")
    return value


def main() -> int:
    args = parser().parse_args()
    matrix_root = Path(args.matrix_root).expanduser().resolve()
    try:
        if args.command == "prepare":
            prepare(matrix_root, Path(args.old_root).expanduser().resolve(), args.shard_count)
        elif args.command == "merge":
            merge_shards(matrix_root, args.component, args.stage, args.shard_count)
        elif args.command == "finalize-component":
            finalize_component(matrix_root, args.component)
        elif args.command == "finalize-matrix":
            finalize_matrix(matrix_root)
        elif args.command == "claim-submission":
            claim_submission(matrix_root)
        elif args.command == "record-submission":
            record_submission(matrix_root, args.pairs)
        elif args.command == "record-recovery":
            record_recovery(matrix_root, args.label, args.pairs)
    except SafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
