#!/usr/bin/env python3
"""One-command end-to-end runner for the pathology SkillOpt workflow.

The runner deliberately treats model services as infrastructure prerequisites:
the frozen Teacher and Student expose OpenAI-compatible endpoints; the fixed
optimizer can use either another endpoint or a ChatGPT-authenticated Codex CLI.
Everything after that is orchestrated here:

1. validate Teacher/Student controls and the local Gemma 4 model snapshot;
2. prepare a leakage-safe dataset when the selected profile has no manifests;
3. generate or validate frozen Teacher references;
4. validate the prepared dataset and scoring scope;
5. evaluate the unmodified Student component as the baseline;
6. run SkillOpt and resume its persisted state when applicable;
7. evaluate ``best_skill.md`` on the same held-out test items;
8. optionally apply the accepted component to the Student working copy; and
9. write a machine-readable pipeline summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT.parent / "intern_dataset" / "refpath" / "refpath.jsonl"
DEFAULT_SKILL = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md"
DEFAULT_STUDENT_MODEL = "google/gemma-4-31B-it"
AUTHORITATIVE_VLM_SOURCE = ROOT.parent / "2026NCHC_Summer_Intern"

PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "smoke": {
        "dataset_root": "data/pathology_smoke",
        "prepare_limit": 1000,
        "runtime_limit": 64,
        "epochs": 1,
        "batch_size": 8,
        "selection_size": 16,
        "test_size": 64,
    },
    "pilot": {
        "dataset_root": "data/pathology_pilot",
        "prepare_limit": 5000,
        "runtime_limit": 256,
        "epochs": 2,
        "batch_size": 8,
        "selection_size": 64,
        "test_size": 256,
    },
    "full": {
        "dataset_root": "data/pathology_morphology",
        "prepare_limit": 0,
        "runtime_limit": 0,
        "epochs": 4,
        "batch_size": 8,
        # A bounded selection set prevents a validation rollout over all 13,556
        # records after every candidate edit.  The final test remains complete.
        "selection_size": 256,
        "test_size": 0,
    },
    "one_week": {
        "dataset_root": "data/pathology_morphology",
        "prepare_limit": 0,
        # Full coverage once, with large logical batches to reduce sequential
        # SkillOpt updates from 53,040 to 52 per model/component cell.
        "runtime_limit": 0,
        "epochs": 1,
        "batch_size": 2048,
        "selection_size": 64,
        "test_size": 0,
    },
}


class PipelineError(RuntimeError):
    """Raised when a required pipeline stage fails."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_env_file(path: Path) -> None:
    """Load a simple KEY=VALUE / export KEY=VALUE file without executing it."""
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise PipelineError(f"Invalid environment entry at {path}:{line_number}")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not key.replace("_", "").isalnum():
            raise PipelineError(f"Invalid environment key at {path}:{line_number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


class Pipeline:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.python = args.python
        self.profile = dict(PROFILE_DEFAULTS[args.profile])
        for key in (
            "prepare_limit",
            "runtime_limit",
            "epochs",
            "batch_size",
            "selection_size",
            "test_size",
        ):
            override = getattr(args, key)
            if override is not None:
                self.profile[key] = override

        dataset_value = args.dataset_root or self.profile["dataset_root"]
        self.dataset_root = resolve_path(dataset_value)
        self.input_manifest = resolve_path(args.input)
        target_tag = (
            "prompt"
            if args.target_component == "prompt"
            else Path(args.target_skill).stem
        )
        default_output = (
            ROOT
            / "outputs"
            / "pipeline"
            / args.profile
            / args.student_key
            / f"{args.target_component}_{target_tag}_seed{args.seed}"
        )
        self.output_root = resolve_path(args.output_root) if args.output_root else default_output
        self.logs_dir = self.output_root / "logs"
        self.state_path = self.output_root / "pipeline_state.json"
        self.summary_path = self.output_root / "pipeline_summary.json"
        self.train_root = self.output_root / "skillopt"
        self.baseline_root = self.output_root / "baseline_test"
        self.final_root = self.output_root / "final_test"
        self.best_candidate = self.train_root / "best_skill.md"
        self.student_project_root = self.output_root / "student_input"
        self.student_copy_manifest = self.output_root / "student_input_manifest.json"
        self.started_at = utc_now()
        self.started_monotonic = time.monotonic()
        self.stages: list[dict[str, Any]] = []
        self.applied = False

    def state_payload(self, status: str, error: str = "") -> dict[str, Any]:
        return {
            "version": 1,
            "status": status,
            "profile": self.args.profile,
            "target_component": self.args.target_component,
            "target_skill": self.args.target_skill,
            "student_key": self.args.student_key,
            "student_model": self.args.student_model,
            "optimizer_backend": self.args.optimizer_backend,
            "optimizer_model": self.args.optimizer_model,
            "split_seed": self.args.split_seed,
            "dataset_root": portable_path(self.dataset_root),
            "output_root": portable_path(self.output_root),
            "started_at_utc": self.started_at,
            "updated_at_utc": utc_now(),
            "error": error,
            "stages": self.stages,
        }

    def save_state(self, status: str, error: str = "") -> None:
        if self.args.dry_run:
            return
        atomic_json(self.state_path, self.state_payload(status, error))

    def record_stage(
        self,
        name: str,
        status: str,
        *,
        started: float,
        command: list[str] | None = None,
        note: str = "",
    ) -> None:
        self.stages.append(
            {
                "name": name,
                "status": status,
                "duration_s": round(time.monotonic() - started, 3),
                "command": command_text(command) if command else "",
                "note": note,
            }
        )
        self.save_state("running")

    def skip_stage(self, name: str, note: str) -> None:
        print(f"\n[{name}] SKIP: {note}")
        self.record_stage(name, "skipped", started=time.monotonic(), note=note)

    def run_stage(self, name: str, command: list[str]) -> None:
        started = time.monotonic()
        printable = command_text(command)
        print("\n" + "=" * 88)
        print(f"[{name}]")
        print(printable)
        print("=" * 88)
        if self.args.dry_run:
            self.record_stage(name, "planned", started=started, command=command)
            return

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"{len(self.stages) + 1:02d}_{name}.log"
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"$ {printable}\n")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            returncode = process.wait()
        if returncode != 0:
            self.record_stage(
                name,
                "failed",
                started=started,
                command=command,
                note=f"return code {returncode}; log={portable_path(log_path)}",
            )
            raise PipelineError(
                f"Stage {name!r} failed with return code {returncode}. "
                f"See {log_path}"
            )
        self.record_stage(
            name,
            "completed",
            started=started,
            command=command,
            note=f"log={portable_path(log_path)}",
        )

    def check_endpoint(
        self,
        *,
        role: str,
        prefix: str,
        expected_model: str = "",
        required: bool = True,
    ) -> None:
        started = time.monotonic()
        base_url = os.getenv(f"{prefix}_OPENAI_COMPATIBLE_BASE_URL", "").strip()
        model = expected_model or os.getenv(
            f"{prefix}_OPENAI_COMPATIBLE_MODEL",
            "",
        ).strip()
        api_key = os.getenv(f"{prefix}_OPENAI_COMPATIBLE_API_KEY", "").strip()
        if not base_url:
            if self.args.dry_run:
                self.record_stage(
                    f"endpoint_{role}",
                    "planned",
                    started=started,
                    note=f"{prefix}_OPENAI_COMPATIBLE_BASE_URL must be set at runtime",
                )
                return
            if required:
                raise PipelineError(
                    f"{prefix}_OPENAI_COMPATIBLE_BASE_URL is missing. "
                    f"Set it in {self.args.env_file}."
                )
            return
        models_url = base_url.rstrip("/") + "/models"
        print(f"\n[endpoint_{role}] GET {models_url} (model={model or 'not set'})")
        if self.args.dry_run or self.args.skip_endpoint_check:
            note = "endpoint check disabled" if self.args.skip_endpoint_check else "dry-run"
            self.record_stage(
                f"endpoint_{role}",
                "planned" if self.args.dry_run else "skipped",
                started=started,
                note=note,
            )
            return

        headers = {"Accept": "application/json"}
        if api_key and api_key.lower() != "dummy":
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(models_url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.args.endpoint_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.URLError) as exc:
            self.record_stage(
                f"endpoint_{role}",
                "failed",
                started=started,
                note=f"{type(exc).__name__}: {exc}",
            )
            raise PipelineError(
                f"{role} endpoint is not ready at {models_url}: {exc}"
            ) from exc

        available = [
            str(entry.get("id"))
            for entry in payload.get("data", [])
            if isinstance(entry, dict) and entry.get("id")
        ]
        if model and available and model not in available:
            raise PipelineError(
                f"{role} endpoint is reachable, but model {model!r} is not in "
                f"/models: {available}"
            )
        self.record_stage(
            f"endpoint_{role}",
            "completed",
            started=started,
            note=f"available_models={available}",
        )

    def check_codex_optimizer(self) -> None:
        started = time.monotonic()
        configured = (
            self.args.codex_cli_path
            or os.getenv("CODEX_CLI_BIN", "").strip()
        )
        executable = configured or shutil.which("codex") or ""
        if self.args.dry_run:
            self.record_stage(
                "optimizer_codex_login",
                "planned",
                started=started,
                note=(
                    f"model={self.args.optimizer_model}; "
                    f"path={executable or 'codex'}"
                ),
            )
            return
        if not executable:
            raise PipelineError(
                "optimizer_backend=codex_exec but Codex CLI was not found."
            )
        try:
            status = subprocess.run(
                [executable, "login", "status"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PipelineError(
                f"Unable to check Codex CLI login: {exc}"
            ) from exc
        combined = (
            (status.stdout or "") + "\n" + (status.stderr or "")
        ).lower()
        if status.returncode != 0 or "logged in" not in combined:
            raise PipelineError(
                "Codex CLI Optimizer is not logged in. Run `codex login` "
                "before submitting the Slurm job."
            )
        self.args.codex_cli_path = executable
        self.record_stage(
            "optimizer_codex_login",
            "completed",
            started=started,
            note=f"model={self.args.optimizer_model}; path={executable}",
        )

    def dataset_ready(self) -> bool:
        return all(
            (self.dataset_root / split / "items.json").is_file()
            for split in ("train", "val", "test")
        )

    def prepare_dataset(self) -> None:
        if self.dataset_ready():
            manifest_path = self.dataset_root / "dataset_preparation_manifest.json"
            if not manifest_path.is_file():
                raise PipelineError(
                    f"Existing split is missing its preparation manifest: {manifest_path}"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_seed = (manifest.get("split_policy") or {}).get("seed")
            if actual_seed != self.args.split_seed:
                raise PipelineError(
                    f"Existing dataset split seed is {actual_seed}, expected "
                    f"{self.args.split_seed}. Use the same --split-seed for every "
                    "ablation cell or choose a new --dataset-root."
                )
            expected_rows = int(self.profile["prepare_limit"])
            actual_rows = int(manifest.get("input_rows") or 0)
            if expected_rows > 0 and actual_rows != expected_rows:
                raise PipelineError(
                    f"Existing dataset has {actual_rows} source rows, but this "
                    f"profile expects {expected_rows}. Set --prepare-limit "
                    "explicitly or choose a matching --dataset-root."
                )
            self.skip_stage(
                "prepare_dataset",
                f"existing split manifests under {portable_path(self.dataset_root)}",
            )
            return
        partial = [
            self.dataset_root / split / "items.json"
            for split in ("train", "val", "test")
            if (self.dataset_root / split / "items.json").exists()
        ]
        repair_partial = bool(partial)
        if partial:
            reference_files = self.dataset_root / "references"
            has_references = (
                self.teacher_manifest().is_file()
                or (
                    reference_files.is_dir()
                    and any(reference_files.glob("*.json"))
                )
            )
            if has_references:
                raise PipelineError(
                    "Dataset split is partial but Teacher references already "
                    "exist; refusing an automatic overwrite: "
                    f"{partial}"
                )
            print(
                "\n[prepare_dataset] repairing interrupted generated "
                f"split manifests: {partial}"
            )
        command = [
            self.python,
            "-u",
            "Tools/prepare_pathology_dataset.py",
            "--input",
            str(self.input_manifest),
            "--input-format",
            "refpath",
            "--output-root",
            str(self.dataset_root),
            "--split-seed",
            str(self.args.split_seed),
        ]
        if int(self.profile["prepare_limit"]) > 0:
            command.extend(["--limit", str(self.profile["prepare_limit"])])
        if repair_partial:
            command.append("--overwrite")
        self.run_stage("prepare_dataset", command)

    @staticmethod
    def snapshot_files(root: Path) -> dict[str, str]:
        files: dict[str, str] = {}
        for directory in ("Prompt", "Skills"):
            base = root / directory
            if not base.is_dir():
                raise PipelineError(f"Missing Prompt/Skills source directory: {base}")
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    files[path.relative_to(root).as_posix()] = sha256_file(path)
        return files

    def prepare_student_copy(self) -> None:
        """Create one pristine Prompt/Skills copy for this model/experiment."""
        started = time.monotonic()
        source_files = self.snapshot_files(AUTHORITATIVE_VLM_SOURCE)
        if self.student_project_root.exists():
            if not self.student_copy_manifest.is_file():
                if self.args.dry_run:
                    print(
                        "\n[prepare_student_copy] PLAN: replace an interrupted "
                        f"partial generated copy at {self.student_project_root}"
                    )
                    self.record_stage(
                        "prepare_student_copy",
                        "planned",
                        started=started,
                        note="repair partial generated Student copy",
                    )
                    return
                shutil.rmtree(self.student_project_root)
            else:
                actual_files = self.snapshot_files(self.student_project_root)
                if actual_files != source_files:
                    raise PipelineError(
                        "The experiment Student working copy differs from the "
                        "authoritative original. Use a new --output-root instead of "
                        f"reusing or manually editing {self.student_project_root}."
                    )
                self.skip_stage(
                    "prepare_student_copy",
                    "existing working copy exactly matches the authoritative original",
                )
                return
        if self.student_project_root.exists():
            raise PipelineError(
                f"Could not repair partial Student copy: {self.student_project_root}"
            )
        if self.args.dry_run:
            print(
                "\n[prepare_student_copy] PLAN: copy Prompt/ and Skills/ from "
                f"{AUTHORITATIVE_VLM_SOURCE} to {self.student_project_root}"
            )
            self.record_stage(
                "prepare_student_copy",
                "planned",
                started=started,
                note="pristine per-run Student Prompt/Skills copy",
            )
            return

        self.student_project_root.mkdir(parents=True, exist_ok=False)
        try:
            for directory in ("Prompt", "Skills"):
                shutil.copytree(
                    AUTHORITATIVE_VLM_SOURCE / directory,
                    self.student_project_root / directory,
                )
        except Exception:
            shutil.rmtree(self.student_project_root, ignore_errors=True)
            raise
        manifest = {
            "version": 1,
            "source_root": str(AUTHORITATIVE_VLM_SOURCE),
            "source_files": source_files,
            "student_key": self.args.student_key,
            "student_model": self.args.student_model,
            "target_component": self.args.target_component,
            "target_skill": self.args.target_skill,
            "created_at_utc": utc_now(),
            "policy": (
                "Every model/experiment starts from an independent exact copy; "
                "SkillOpt writes candidates under the run output, never into the source."
            ),
        }
        atomic_json(self.student_copy_manifest, manifest)
        self.record_stage(
            "prepare_student_copy",
            "completed",
            started=started,
            note=(
                f"{len(source_files)} files copied from authoritative source; "
                f"manifest={portable_path(self.student_copy_manifest)}"
            ),
        )

    def teacher_manifest(self) -> Path:
        return self.dataset_root / "teacher_reference_manifest.json"

    def generate_or_validate_teacher(self) -> None:
        manifest = self.teacher_manifest()
        if not manifest.is_file():
            self.run_stage(
                "teacher_dry_run",
                [
                    self.python,
                    "-u",
                    "Tools/generate_teacher_references.py",
                    "--dataset-root",
                    str(self.dataset_root),
                    "--target-skill",
                    self.args.target_skill,
                    "--dry-run",
                    "--limit",
                    "3",
                ],
            )
            self.run_stage(
                "generate_teacher_references",
                [
                    self.python,
                    "-u",
                    "Tools/generate_teacher_references.py",
                    "--dataset-root",
                    str(self.dataset_root),
                    "--target-skill",
                    self.args.target_skill,
                ],
            )
        else:
            self.skip_stage(
                "generate_teacher_references",
                f"frozen manifest already exists: {portable_path(manifest)}",
            )

        self.run_stage(
            "validate_teacher_freeze",
            [
                self.python,
                "-u",
                "Tools/validate_teacher_freeze.py",
                "--dataset-root",
                str(self.dataset_root),
                "--manifest",
                str(manifest),
            ],
        )

    def common_cfg_overrides(self) -> list[str]:
        overrides = [
            f"env.split_dir={self.dataset_root}",
            f"env.limit={self.profile['runtime_limit']}",
            f"evaluation.test_env_num={self.profile['test_size']}",
            f"train.seed={self.args.seed}",
            f"env.workers={self.args.workers}",
            f"model.target={self.args.student_model}",
            f"model.optimizer_backend={self.args.optimizer_backend}",
        ]
        if self.args.optimizer_model:
            overrides.append(f"model.optimizer={self.args.optimizer_model}")
        if self.args.optimizer_backend == "codex_exec":
            overrides.extend(
                [
                    f"model.codex_exec_path={self.args.codex_cli_path}",
                    "model.codex_exec_sandbox=read-only",
                    "model.codex_exec_full_auto=false",
                    "model.codex_exec_network_access=false",
                    "model.codex_exec_web_search=false",
                    "model.codex_exec_approval_policy=never",
                ]
            )
        return overrides

    @staticmethod
    def append_set_args(command: list[str], overrides: list[str]) -> None:
        for override in overrides:
            command.extend(["--set", override])

    def baseline_candidate(self) -> Path:
        if self.args.target_component == "prompt":
            return self.student_project_root / "Prompt" / "Prompt.md"
        return self.student_project_root / "Skills" / self.args.target_skill

    def evaluate(
        self,
        *,
        name: str,
        candidate: Path,
        output_dir: Path,
    ) -> None:
        summary = output_dir / "eval_summary.json"
        rollouts = output_dir / "rollouts.json"
        evaluation_complete = False
        if summary.is_file() and rollouts.is_file():
            try:
                summary_payload = json.loads(
                    summary.read_text(encoding="utf-8")
                )
                rollout_payload = json.loads(
                    rollouts.read_text(encoding="utf-8")
                )
                n_items = (
                    summary_payload.get("n_items")
                    if isinstance(summary_payload, dict)
                    else None
                )
                evaluation_complete = (
                    isinstance(summary_payload, dict)
                    and isinstance(rollout_payload, list)
                    and isinstance(n_items, int)
                    and n_items > 0
                    and len(rollout_payload) == n_items
                    and all(
                        isinstance(row, dict)
                        and row.get("rollout_complete", True) is not False
                        and "runtime_error"
                        not in (row.get("failure_tags") or [])
                        for row in rollout_payload
                    )
                )
            except (OSError, json.JSONDecodeError):
                evaluation_complete = False
        if evaluation_complete:
            self.skip_stage(
                name,
                f"completed evaluation already exists: {portable_path(summary)}",
            )
            return
        command = [
            self.python,
            "-u",
            "Tools/evaluate_pathology_skill.py",
            "--candidate",
            str(candidate),
            "--target-component",
            self.args.target_component,
            "--target-skill",
            self.args.target_skill,
            "--project-root",
            str(self.student_project_root),
            "--split",
            "test",
            "--output-dir",
            str(output_dir),
            "--skip-validation",
        ]
        self.append_set_args(command, self.common_cfg_overrides())
        self.run_stage(name, command)

    def train(self) -> None:
        summary = self.train_root / "summary.json"
        runtime_state = self.train_root / "runtime_state.json"
        training_complete = False
        if (
            summary.is_file()
            and runtime_state.is_file()
            and self.best_candidate.is_file()
            and self.best_candidate.stat().st_size > 0
        ):
            try:
                summary_payload = json.loads(
                    summary.read_text(encoding="utf-8")
                )
                state_payload = json.loads(
                    runtime_state.read_text(encoding="utf-8")
                )
                config = (
                    summary_payload.get("config") or {}
                    if isinstance(summary_payload, dict)
                    else {}
                )
                expected_steps = int(
                    config.get("steps_per_epoch") or 0
                ) * int(config.get("num_epochs") or 0)
                training_complete = (
                    isinstance(summary_payload, dict)
                    and isinstance(state_payload, dict)
                    and expected_steps > 0
                    and int(
                        state_payload.get("last_completed_step") or 0
                    )
                    >= expected_steps
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                training_complete = False
        if training_complete:
            self.skip_stage(
                "skillopt_train",
                f"completed training output already exists: {portable_path(summary)}",
            )
            return
        command = [
            self.python,
            "-u",
            "Tools/run_pathology_skillopt.py",
            "--target-component",
            self.args.target_component,
            "--target-skill",
            self.args.target_skill,
            "--project-root",
            str(self.student_project_root),
            "--skip-dataset-validation",
            "--skip-freeze-validation",
            "--skip-project-validation",
        ]
        overrides = self.common_cfg_overrides() + [
            f"env.out_root={self.train_root}",
            f"train.num_epochs={self.profile['epochs']}",
            f"train.batch_size={self.profile['batch_size']}",
            f"evaluation.sel_env_num={self.profile['selection_size']}",
            "evaluation.eval_test=true",
            "evaluation.use_gate=true",
            f"evaluation.gate_metric={self.args.gate_metric}",
            "optimizer.slow_update_gate_with_selection=true",
        ]
        if self.args.profile == "one_week":
            overrides.extend(
                [
                    "gradient.minibatch_size=64",
                    "gradient.merge_batch_size=64",
                    "gradient.analyst_workers=16",
                    "optimizer.slow_update_samples=64",
                ]
            )
        self.append_set_args(command, overrides)
        for override in self.args.set:
            command.extend(["--set", override])
        self.run_stage("skillopt_train", command)
        if not self.args.dry_run and not self.best_candidate.is_file():
            raise PipelineError(
                f"Training finished without best candidate: {self.best_candidate}"
            )

    def validate_dataset(self) -> None:
        self.run_stage(
            "validate_dataset",
            [
                self.python,
                "-u",
                "Tools/validate_pathology_dataset.py",
                "--split-dir",
                str(self.dataset_root),
                "--target-component",
                self.args.target_component,
                "--target-skill",
                self.args.target_skill,
                "--project-root",
                str(self.student_project_root),
            ],
        )

    def apply_best(self) -> None:
        if not self.args.apply_best:
            self.skip_stage(
                "apply_best",
                "not requested; best candidate remains an independent artifact",
            )
            return
        command = [
            self.python,
            "-u",
            "Tools/manage_vlm_inputs.py",
            "apply",
            "--component",
            self.args.target_component,
            "--candidate",
            str(self.best_candidate),
        ]
        if self.args.target_component == "skill":
            command.extend(["--target-skill", self.args.target_skill])
        self.run_stage("apply_best", command)
        self.applied = True

    def read_eval_summary(self, root: Path) -> dict[str, Any]:
        path = root / "eval_summary.json"
        if not path.is_file():
            if self.args.dry_run:
                return {}
            raise PipelineError(f"Missing evaluation summary: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rollouts_path = root / "rollouts.json"
        rollouts = (
            json.loads(rollouts_path.read_text(encoding="utf-8"))
            if rollouts_path.is_file()
            else []
        )
        component_names = (
            "schema_validity",
            "field_value_similarity",
            "status_accuracy",
            "visible_evidence_consistency",
            "summary_consistency",
            "prohibited_output_avoidance",
        )
        component_means: dict[str, float | None] = {}
        for component in component_names:
            values = [
                float(row["component_scores"][component])
                for row in rollouts
                if isinstance(row, dict)
                and isinstance(row.get("component_scores"), dict)
                and isinstance(
                    row["component_scores"].get(component),
                    (int, float),
                )
            ]
            component_means[component] = (
                sum(values) / len(values) if values else None
            )
        failure_counts = Counter(
            str(tag)
            for row in rollouts
            if isinstance(row, dict)
            for tag in (row.get("failure_tags") or [])
        )
        usage_totals = {
            key: sum(
                int((row.get("usage") or {}).get(key) or 0)
                for row in rollouts
                if isinstance(row, dict)
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        return {
            "n_items": payload.get("n_items"),
            "hard": payload.get("hard"),
            "soft": payload.get("soft"),
            "component_means": component_means,
            "failure_counts": dict(sorted(failure_counts.items())),
            "usage_totals": usage_totals,
            "summary_path": portable_path(path),
            "rollouts_path": portable_path(rollouts_path),
        }

    def write_summary(self) -> None:
        if self.args.dry_run:
            return
        baseline = self.read_eval_summary(self.baseline_root)
        final = self.read_eval_summary(self.final_root)
        baseline_hard = baseline.get("hard")
        baseline_soft = baseline.get("soft")
        final_hard = final.get("hard")
        final_soft = final.get("soft")
        manifest = self.teacher_manifest()
        summary = {
            "version": 1,
            "status": "completed",
            "profile": self.args.profile,
            "profile_settings": self.profile,
            "target_component": self.args.target_component,
            "target_skill": self.args.target_skill,
            "student_key": self.args.student_key,
            "student_model": self.args.student_model,
            "optimizer_backend": self.args.optimizer_backend,
            "optimizer_model": self.args.optimizer_model,
            "codex_cli_path": (
                self.args.codex_cli_path
                if self.args.optimizer_backend == "codex_exec"
                else ""
            ),
            "student_input_root": portable_path(self.student_project_root),
            "student_input_manifest": portable_path(self.student_copy_manifest),
            "student_input_manifest_sha256": sha256_file(
                self.student_copy_manifest
            ),
            "seed": self.args.seed,
            "split_seed": self.args.split_seed,
            "dataset_root": portable_path(self.dataset_root),
            "input_manifest": portable_path(self.input_manifest),
            "teacher_reference_manifest": portable_path(manifest),
            "teacher_reference_manifest_sha256": sha256_file(manifest),
            "baseline": baseline,
            "final": final,
            "delta_hard": (
                final_hard - baseline_hard
                if isinstance(final_hard, (int, float))
                and isinstance(baseline_hard, (int, float))
                else None
            ),
            "delta_soft": (
                final_soft - baseline_soft
                if isinstance(final_soft, (int, float))
                and isinstance(baseline_soft, (int, float))
                else None
            ),
            "best_candidate": portable_path(self.best_candidate),
            "best_candidate_sha256": sha256_file(self.best_candidate),
            "applied_to_student": self.applied,
            "started_at_utc": self.started_at,
            "finished_at_utc": utc_now(),
            "total_wall_time_s": round(
                time.monotonic() - self.started_monotonic,
                3,
            ),
            "stages": self.stages,
        }
        atomic_json(self.summary_path, summary)
        self.save_state("completed")

        print("\n" + "=" * 88)
        print("PIPELINE COMPLETED")
        print(f"Profile: {self.args.profile}")
        print(
            "Baseline: "
            f"hard={baseline_hard:.4f} soft={baseline_soft:.4f} "
            f"(n={baseline.get('n_items')})"
        )
        print(
            "Final:    "
            f"hard={final_hard:.4f} soft={final_soft:.4f} "
            f"(n={final.get('n_items')})"
        )
        print(
            "Delta:    "
            f"hard={summary['delta_hard']:+.4f} "
            f"soft={summary['delta_soft']:+.4f}"
        )
        print(f"Best candidate: {self.best_candidate}")
        print(f"Summary: {self.summary_path}")
        print("=" * 88)

    def run(self) -> None:
        if (
            self.args.profile in {"full", "one_week"}
            and not self.args.confirm_full
        ):
            raise PipelineError(
                f"The {self.args.profile} profile processes all 133,096 "
                "Teacher records and the complete train/test splits. Re-run "
                "with --confirm-full after confirming GPU time."
            )
        if not self.input_manifest.is_file():
            raise PipelineError(f"Input manifest does not exist: {self.input_manifest}")
        if self.profile["runtime_limit"] < 0:
            raise PipelineError("--runtime-limit must be zero or positive")
        if self.profile["selection_size"] < 0 or self.profile["test_size"] < 0:
            raise PipelineError("selection/test sizes must be zero or positive")

        print("Pathology SkillOpt one-command pipeline")
        print(f"- Profile: {self.args.profile}")
        print(f"- Dataset: {self.dataset_root}")
        print(f"- Output: {self.output_root}")
        print(f"- Target: {self.args.target_component}/{self.args.target_skill}")
        print(f"- Student: {self.args.student_key} ({self.args.student_model})")
        print(
            f"- Optimizer: {self.args.optimizer_model} "
            f"({self.args.optimizer_backend})"
        )
        print(
            "- Runtime sizes: "
            f"limit={self.profile['runtime_limit']} "
            f"selection={self.profile['selection_size']} "
            f"test={self.profile['test_size']}"
        )
        print(f"- Dry run: {self.args.dry_run}")

        self.save_state("running")
        self.run_stage(
            "validate_vlm_inputs",
            [
                self.python,
                "-u",
                "Tools/manage_vlm_inputs.py",
                "validate",
            ],
        )
        self.prepare_student_copy()
        if self.args.student_model == DEFAULT_STUDENT_MODEL:
            self.run_stage(
                "check_gemma4_snapshot",
                [
                    self.python,
                    "-u",
                    "Tools/gemma4_31b_hf.py",
                    "check",
                ],
            )
        else:
            self.skip_stage(
                "check_gemma4_snapshot",
                "non-Gemma Student is supplied through its configured endpoint",
            )

        # Check infrastructure early.  Teacher is only required when references
        # have not yet been frozen for this dataset.
        self.check_endpoint(
            role="student",
            prefix="TARGET",
            expected_model=self.args.student_model,
        )
        if not self.teacher_manifest().is_file():
            self.check_endpoint(role="teacher", prefix="TEACHER")
        else:
            self.skip_stage(
                "endpoint_teacher",
                "frozen Teacher references already exist",
            )
        if self.args.optimizer_backend == "codex_exec":
            self.check_codex_optimizer()
        else:
            self.check_endpoint(
                role="optimizer",
                prefix="OPTIMIZER",
                expected_model=self.args.optimizer_model,
            )

        self.prepare_dataset()
        self.generate_or_validate_teacher()
        self.validate_dataset()
        self.evaluate(
            name="baseline_test",
            candidate=self.baseline_candidate(),
            output_dir=self.baseline_root,
        )
        self.train()
        self.evaluate(
            name="final_test",
            candidate=self.best_candidate,
            output_dir=self.final_root,
        )
        self.apply_best()
        self.write_summary()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run dataset preparation, frozen Teacher references, baseline "
            "evaluation, SkillOpt training, and final test evaluation in one command."
        )
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_DEFAULTS),
        default="smoke",
        help=(
            "smoke is the safe default; full and one_week require "
            "--confirm-full."
        ),
    )
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument(
        "--dataset-root",
        default="",
        help="Override the profile dataset directory.",
    )
    parser.add_argument(
        "--output-root",
        default="",
        help="Pipeline artifact root; an existing completed run is skipped/resumed.",
    )
    parser.add_argument(
        "--target-component",
        choices=["skill", "prompt"],
        default="skill",
    )
    parser.add_argument("--target-skill", default=DEFAULT_SKILL)
    parser.add_argument(
        "--student-key",
        default="gemma4_31b",
        help="Filesystem-safe model label used to isolate experiment outputs.",
    )
    parser.add_argument(
        "--student-model",
        default=DEFAULT_STUDENT_MODEL,
        help="Exact served model name for the frozen Student VLM.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=2026,
        help="Fixed data split seed; keep constant when varying training seeds.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--gate-metric",
        choices=["hard", "soft", "mixed"],
        default="soft",
    )
    parser.add_argument(
        "--optimizer-model",
        default="",
        help="Exact fixed optimizer model; automatic mode uses MedGemma 1.5.",
    )
    parser.add_argument(
        "--optimizer-backend",
        choices=["openai_compatible", "codex_exec"],
        default="openai_compatible",
    )
    parser.add_argument(
        "--codex-cli-path",
        default="",
        help="Codex executable used only in optional codex_exec mode.",
    )
    parser.add_argument("--prepare-limit", type=int)
    parser.add_argument("--runtime-limit", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--selection-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Additional SkillOpt training override; may be repeated.",
    )
    parser.add_argument(
        "--env-file",
        default=str(ROOT / ".env"),
        help="Loaded automatically; existing process environment takes precedence.",
    )
    parser.add_argument("--endpoint-timeout", type=float, default=20.0)
    parser.add_argument(
        "--skip-endpoint-check",
        action="store_true",
        help="Skip GET /v1/models checks; model calls can still fail later.",
    )
    parser.add_argument(
        "--apply-best",
        action="store_true",
        help="After final evaluation, apply best_skill.md to the Student working copy.",
    )
    parser.add_argument(
        "--dry-run",
        "--print-plan",
        dest="dry_run",
        action="store_true",
        help="Print every stage and command without executing or writing outputs.",
    )
    parser.add_argument("--python", default=sys.executable)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if not args.student_key or not all(
            char.isalnum() or char in {"-", "_", "."}
            for char in args.student_key
        ):
            raise PipelineError(
                "--student-key may contain only letters, numbers, '-', '_', or '.'."
            )
        load_env_file(resolve_path(args.env_file))
        pipeline = Pipeline(args)
        pipeline.run()
        return 0
    except (PipelineError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"\nPIPELINE FAILED: {exc}", file=sys.stderr)
        pipeline_value = locals().get("pipeline")
        if isinstance(pipeline_value, Pipeline):
            pipeline_value.save_state("failed", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
