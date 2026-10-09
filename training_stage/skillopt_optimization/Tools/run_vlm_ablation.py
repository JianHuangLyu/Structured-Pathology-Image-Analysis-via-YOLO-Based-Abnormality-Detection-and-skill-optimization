#!/usr/bin/env python3
"""Run the same Prompt/Skill SkillOpt experiment across multiple Student VLMs."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "pathology_morphology" / "student_vlms.yaml"
DEFAULT_SKILL = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md"


class AblationError(RuntimeError):
    """Raised when the VLM ablation matrix cannot continue safely."""


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise AblationError(f"Invalid environment entry at {path}:{line_number}")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_registry(path: Path) -> list[dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list) or not models:
        raise AblationError(f"Registry has no models: {path}")
    required = {"key", "model_id", "endpoint_env", "api_key_env"}
    seen: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict) or not required.issubset(entry):
            raise AblationError(f"Invalid model entry in {path}: {entry}")
        key = str(entry["key"])
        if key in seen:
            raise AblationError(f"Duplicate model key in registry: {key}")
        seen.add(key)
    return models


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def append_option(command: list[str], name: str, value: Any | None) -> None:
    if value is not None and value != "":
        command.extend([name, str(value)])


def run_one(
    *,
    args: argparse.Namespace,
    model: dict[str, Any],
    component: str,
    matrix_root: Path,
) -> tuple[int, Path]:
    key = str(model["key"])
    model_id = str(model["model_id"])
    base_url = os.getenv(str(model["endpoint_env"]), "").strip()
    api_key = os.getenv(str(model["api_key_env"]), "dummy").strip() or "dummy"
    if not base_url and not args.dry_run:
        raise AblationError(
            f"{model['endpoint_env']} is missing for {key}. "
            "Start that model's OpenAI-compatible endpoint and set the URL in .env."
        )
    child_env = os.environ.copy()
    child_env["TARGET_OPENAI_COMPATIBLE_BASE_URL"] = base_url or "http://dry-run.invalid/v1"
    child_env["TARGET_OPENAI_COMPATIBLE_API_KEY"] = api_key
    child_env["TARGET_OPENAI_COMPATIBLE_MODEL"] = model_id
    child_env["TARGET_OPENAI_COMPATIBLE_TEMPERATURE"] = "0"

    run_root = matrix_root / key / component / f"seed_{args.seed}"
    command = [
        args.python,
        "-u",
        "Tools/run_full_pipeline.py",
        "--profile",
        args.profile,
        "--student-key",
        key,
        "--student-model",
        model_id,
        "--target-component",
        component,
        "--target-skill",
        args.target_skill,
        "--seed",
        str(args.seed),
        "--split-seed",
        str(args.split_seed),
        "--workers",
        str(args.workers),
        "--gate-metric",
        args.gate_metric,
        "--output-root",
        str(run_root),
        "--env-file",
        args.env_file,
    ]
    if args.profile in {"full", "one_week"} and args.confirm_full:
        command.append("--confirm-full")
    if args.dataset_root:
        command.extend(["--dataset-root", args.dataset_root])
    if args.optimizer_model:
        command.extend(["--optimizer-model", args.optimizer_model])
    command.extend(["--optimizer-backend", args.optimizer_backend])
    if args.codex_cli_path:
        command.extend(["--codex-cli-path", args.codex_cli_path])
    append_option(command, "--prepare-limit", args.prepare_limit)
    append_option(command, "--runtime-limit", args.runtime_limit)
    append_option(command, "--epochs", args.epochs)
    append_option(command, "--batch-size", args.batch_size)
    append_option(command, "--selection-size", args.selection_size)
    append_option(command, "--test-size", args.test_size)
    for override in args.set:
        command.extend(["--set", override])
    if args.skip_endpoint_check:
        command.append("--skip-endpoint-check")
    if args.dry_run:
        command.append("--dry-run")

    print("\n" + "#" * 96)
    print(f"VLM ABLATION: model={key} component={component}")
    print(command_text(command))
    print("#" * 96)
    completed = subprocess.run(command, cwd=ROOT, env=child_env)
    return completed.returncode, run_root


def summary_row(
    model: dict[str, Any],
    component: str,
    run_root: Path,
) -> dict[str, Any]:
    path = run_root / "pipeline_summary.json"
    if not path.is_file():
        raise AblationError(f"Missing pipeline summary: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    baseline = payload.get("baseline") or {}
    final = payload.get("final") or {}
    baseline_components = baseline.get("component_means") or {}
    final_components = final.get("component_means") or {}
    baseline_failures = baseline.get("failure_counts") or {}
    final_failures = final.get("failure_counts") or {}
    final_usage = final.get("usage_totals") or {}
    stages = payload.get("stages") or []

    def metric_delta(final_value: Any, baseline_value: Any) -> float | None:
        if isinstance(final_value, (int, float)) and isinstance(
            baseline_value, (int, float)
        ):
            return float(final_value) - float(baseline_value)
        return None

    baseline_schema_violations = baseline_failures.get(
        "output_schema_violation"
    )
    final_schema_violations = final_failures.get("output_schema_violation")

    def stage_seconds(name: str) -> float | None:
        values = [
            float(stage.get("duration_s", 0.0))
            for stage in stages
            if isinstance(stage, dict)
            and stage.get("name") == name
            and stage.get("status") == "completed"
        ]
        return sum(values) if values else None

    baseline_time = stage_seconds("baseline_test")
    train_time = stage_seconds("skillopt_train")
    final_time = stage_seconds("final_test")
    n_items = final.get("n_items")
    return {
        "student_key": model["key"],
        "student_model": model["model_id"],
        "parameter_scale": model.get("parameter_scale", ""),
        "component": component,
        "optimizer_backend": payload.get("optimizer_backend"),
        "optimizer_model": payload.get("optimizer_model"),
        "seed": payload.get("seed"),
        "split_seed": payload.get("split_seed"),
        "n_items": n_items,
        "baseline_hard": baseline.get("hard"),
        "baseline_soft": baseline.get("soft"),
        "baseline_field_value_similarity": baseline_components.get(
            "field_value_similarity"
        ),
        "baseline_schema_validity": baseline_components.get("schema_validity"),
        "baseline_schema_violations": baseline_schema_violations,
        "final_hard": final.get("hard"),
        "final_soft": final.get("soft"),
        "final_field_value_similarity": final_components.get(
            "field_value_similarity"
        ),
        "final_schema_validity": final_components.get("schema_validity"),
        "final_schema_violations": final_schema_violations,
        "delta_hard": payload.get("delta_hard"),
        "delta_soft": payload.get("delta_soft"),
        "delta_field_value_similarity": metric_delta(
            final_components.get("field_value_similarity"),
            baseline_components.get("field_value_similarity"),
        ),
        "delta_schema_validity": metric_delta(
            final_components.get("schema_validity"),
            baseline_components.get("schema_validity"),
        ),
        "delta_schema_violations": metric_delta(
            final_schema_violations, baseline_schema_violations
        ),
        "final_status_accuracy": final_components.get("status_accuracy"),
        "final_visible_evidence_consistency": final_components.get(
            "visible_evidence_consistency"
        ),
        "final_summary_consistency": final_components.get(
            "summary_consistency"
        ),
        "final_prohibited_output_avoidance": final_components.get(
            "prohibited_output_avoidance"
        ),
        "final_prompt_tokens": final_usage.get("prompt_tokens"),
        "final_completion_tokens": final_usage.get("completion_tokens"),
        "final_total_tokens": final_usage.get("total_tokens"),
        "baseline_eval_time_s": baseline_time,
        "skillopt_train_time_s": train_time,
        "final_eval_time_s": final_time,
        "final_items_per_s": (
            float(n_items) / final_time
            if isinstance(n_items, (int, float)) and final_time
            else None
        ),
        "pipeline_wall_time_s": payload.get("total_wall_time_s"),
        "best_candidate": payload.get("best_candidate"),
        "pipeline_summary": str(path),
    }


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_matrix_summary(root: Path, rows: list[dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".ablation_summary.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        _write_matrix_summary_locked(root, rows)


def _write_matrix_summary_locked(
    root: Path,
    rows: list[dict[str, Any]],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "ablation_summary.json"
    csv_path = root / "ablation_summary.csv"
    existing_rows: list[dict[str, Any]] = []
    if json_path.is_file():
        existing_payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(existing_payload, dict) and isinstance(
            existing_payload.get("runs"),
            list,
        ):
            existing_rows = [
                row for row in existing_payload["runs"] if isinstance(row, dict)
            ]
    merged = {
        (
            str(row.get("student_key")),
            str(row.get("component")),
            str(row.get("seed")),
        ): row
        for row in existing_rows
    }
    for row in rows:
        merged[
            (
                str(row.get("student_key")),
                str(row.get("component")),
                str(row.get("seed")),
            )
        ] = row
    rows = [
        merged[key]
        for key in sorted(merged)
    ]
    _atomic_text(
        json_path,
        json.dumps({"version": 1, "runs": rows}, ensure_ascii=False, indent=2) + "\n",
    )
    # Existing matrices may predate newly added metrics. Use the ordered
    # union so old rows remain readable and new columns are never dropped.
    fieldnames = list(
        dict.fromkeys(key for row in rows for key in row)
    )
    _atomic_csv(csv_path, rows, fieldnames)

    # Each Student owns a complete self-contained summary in its own directory.
    # The matrix-level files above remain the convenient cross-model comparison.
    student_keys = sorted(
        {
            str(row.get("student_key"))
            for row in rows
            if str(row.get("student_key") or "").strip()
        }
    )
    for student_key in student_keys:
        model_rows = [
            row
            for row in rows
            if str(row.get("student_key")) == student_key
        ]
        model_root = root / student_key
        model_root.mkdir(parents=True, exist_ok=True)
        model_json = model_root / "model_summary.json"
        model_csv = model_root / "model_summary.csv"
        _atomic_text(
            model_json,
            json.dumps(
                {
                    "version": 1,
                    "student_key": student_key,
                    "student_model": model_rows[0].get("student_model"),
                    "runs": model_rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        _atomic_csv(model_csv, model_rows, fieldnames)
    print(f"\nAblation JSON: {json_path}")
    print(f"Ablation CSV:  {csv_path}")
    print("Per-model summaries: <matrix-root>/<student-key>/model_summary.{json,csv}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run independent SkillOpt Prompt and/or Skill experiments for five "
            "frozen Student VLMs. Every run starts from a pristine source copy."
        )
    )
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument(
        "--models",
        nargs="+",
        default=[],
        help="Registry keys; default is all configured models.",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["skill", "prompt"],
        default=["skill", "prompt"],
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "pilot", "full", "one_week"],
        default="smoke",
    )
    parser.add_argument(
        "--confirm-full",
        action="store_true",
        help="Required for the full 133,096-record matrix.",
    )
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--target-skill", default=DEFAULT_SKILL)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gate-metric", choices=["hard", "soft", "mixed"], default="soft")
    parser.add_argument("--optimizer-model", default="")
    parser.add_argument(
        "--optimizer-backend",
        choices=["openai_compatible", "codex_exec"],
        default="openai_compatible",
    )
    parser.add_argument("--codex-cli-path", default="")
    parser.add_argument("--prepare-limit", type=int)
    parser.add_argument("--runtime-limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--selection-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    parser.add_argument("--skip-endpoint-check", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", "--print-plan", dest="dry_run", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if (
            args.profile in {"full", "one_week"}
            and not args.confirm_full
        ):
            raise AblationError(
                f"The {args.profile} five-model matrix uses the complete "
                "dataset. Re-run with --confirm-full after confirming GPU "
                "time and storage."
            )
        env_file = resolve_path(args.env_file)
        load_env_file(env_file)
        args.env_file = str(env_file)
        registry = load_registry(resolve_path(args.registry))
        by_key = {str(entry["key"]): entry for entry in registry}
        selected_keys = args.models or list(by_key)
        unknown = [key for key in selected_keys if key not in by_key]
        if unknown:
            raise AblationError(
                f"Unknown model keys {unknown}; available={list(by_key)}"
            )
        matrix_root = (
            resolve_path(args.output_root)
            if args.output_root
            else ROOT
            / "outputs"
            / "vlm_ablation"
            / args.profile
            / f"seed_{args.seed}"
        )
        rows: list[dict[str, Any]] = []
        failures: list[str] = []
        for key in selected_keys:
            model = by_key[key]
            for component in args.components:
                try:
                    returncode, run_root = run_one(
                        args=args,
                        model=model,
                        component=component,
                        matrix_root=matrix_root,
                    )
                    if returncode != 0:
                        raise AblationError(
                            f"{key}/{component} failed with return code {returncode}"
                        )
                    if not args.dry_run:
                        rows.append(summary_row(model, component, run_root))
                except AblationError as exc:
                    failures.append(str(exc))
                    print(f"\nABLATION RUN FAILED: {exc}", file=sys.stderr)
                    if not args.continue_on_error:
                        return 1
        if (
            not args.dry_run
            and os.getenv("SKILLOPT_COMPONENT_SHARD", "").strip() == ""
        ):
            write_matrix_summary(matrix_root, rows)
        if failures:
            print("\nCompleted with failed cells:", file=sys.stderr)
            for failure in failures:
                print(f"- {failure}", file=sys.stderr)
            return 1
        print("\nVLM ABLATION MATRIX COMPLETED")
        return 0
    except (AblationError, OSError, ValueError, yaml.YAMLError) as exc:
        print(f"\nVLM ABLATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
