#!/usr/bin/env python3
"""Fully automatic, resumable Teacher + multi-Student SkillOpt experiment runner.

The default Slurm job owns two GPUs. The frozen MedGemma Teacher stays on the
first GPU and also serves as the fixed SkillOpt optimizer; Student VLMs use the
second GPU sequentially:

1. prepare the fixed dataset;
2. download/start the frozen MedGemma 1.5 Teacher when references are missing;
3. freeze and validate all Teacher references while keeping MedGemma loaded;
4. download/start one Student VLM on the second GPU;
5. run that Student's independent Skill and Prompt experiments;
6. stop the Student and repeat for the remaining models; and
7. write both per-model and matrix-level summaries.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_INPUT = ROOT.parent / "intern_dataset" / "refpath" / "refpath.jsonl"
DEFAULT_REGISTRY = ROOT / "configs" / "pathology_morphology" / "student_vlms.yaml"
DEFAULT_SKILL = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md"
ONE_WEEK_DEFAULT_MODELS = [
    "gemma4_31b",
    "qwen3_vl_32b",
    "mistral_small_3_1_24b",
]

PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "smoke": {
        "dataset_root": "data/pathology_smoke",
        "prepare_limit": 1000,
    },
    "pilot": {
        "dataset_root": "data/pathology_pilot",
        "prepare_limit": 5000,
    },
    "full": {
        "dataset_root": "data/pathology_morphology",
        "prepare_limit": 0,
    },
    "one_week": {
        "dataset_root": "data/pathology_morphology",
        "prepare_limit": 0,
    },
}


class AutomaticRunError(RuntimeError):
    """Raised when automatic orchestration cannot continue safely."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def load_env_file(path: Path) -> None:
    """Load simple shell-style KEY=VALUE entries without executing the file."""
    if not path.is_file():
        return
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise AutomaticRunError(
                f"Invalid environment entry at {path}:{line_number}"
            )
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not key.replace("_", "").isalnum():
            raise AutomaticRunError(
                f"Invalid environment key at {path}:{line_number}"
            )
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_registry(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AutomaticRunError(f"Registry must be an object: {path}")
    teacher = payload.get("teacher")
    models = payload.get("models")
    required_model_keys = {"key", "model_id", "local_snapshot"}
    if not isinstance(teacher, dict) or not required_model_keys.issubset(teacher):
        raise AutomaticRunError(f"Registry has no complete Teacher entry: {path}")
    if not isinstance(models, list) or len(models) < 3:
        raise AutomaticRunError(
            f"Registry must define at least three Student VLMs: {path}"
        )
    seen: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict) or not required_model_keys.issubset(entry):
            raise AutomaticRunError(f"Invalid Student model entry: {entry}")
        key = str(entry["key"])
        if key in seen:
            raise AutomaticRunError(f"Duplicate Student key: {key}")
        seen.add(key)
    return teacher, models


def model_files_ready(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    return any(path.glob("*.safetensors")) or any(path.glob("*.bin"))


def visible_gpu_count() -> int:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible not in {"NoDevFiles", "-1"}:
        values = [part.strip() for part in visible.split(",") if part.strip()]
        if values:
            return len(values)
    slurm_value = os.getenv("SLURM_GPUS_ON_NODE", "").strip()
    if slurm_value.isdigit() and int(slurm_value) > 0:
        return int(slurm_value)
    try:
        completed = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return 0
    return sum(1 for line in completed.stdout.splitlines() if line.startswith("GPU "))

def visible_gpu_devices() -> list[str]:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible not in {"NoDevFiles", "-1"}:
        values = [part.strip() for part in visible.split(",") if part.strip()]
        if values:
            return values
    return [str(index) for index in range(visible_gpu_count())]


def endpoint_models(base_url: str, api_key: str, timeout: float) -> list[str]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={
            "Accept": "application/json",
            **(
                {"Authorization": f"Bearer {api_key}"}
                if api_key and api_key.lower() != "dummy"
                else {}
            ),
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [
        str(entry.get("id"))
        for entry in payload.get("data", [])
        if isinstance(entry, dict) and entry.get("id")
    ]


class CommandRunner:
    def __init__(
        self,
        output_root: Path,
        *,
        dry_run: bool,
        run_label: str = "",
    ):
        self.output_root = output_root
        suffix = f"_{run_label}" if run_label else ""
        orchestrator_root = output_root / "_orchestrator"
        if run_label:
            orchestrator_root /= run_label
        self.logs_dir = orchestrator_root / "logs"
        self.state_path = output_root / f"automatic_state{suffix}.json"
        self.summary_path = output_root / f"automatic_summary{suffix}.json"
        self.dry_run = dry_run
        self.started_at = utc_now()
        self.started_monotonic = time.monotonic()
        self.stages: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._log_sequence = 0

    def save_state(self, status: str, error: str = "") -> None:
        if self.dry_run:
            return
        with self._lock:
            atomic_json(
                self.state_path,
                {
                    "version": 1,
                    "status": status,
                    "started_at_utc": self.started_at,
                    "updated_at_utc": utc_now(),
                    "error": error,
                    "stages": list(self.stages),
                },
            )

    def record(
        self,
        name: str,
        status: str,
        started: float,
        *,
        command: list[str] | None = None,
        note: str = "",
    ) -> None:
        with self._lock:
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

    def skip(self, name: str, note: str) -> None:
        print(f"\n[{name}] SKIP: {note}")
        self.record(name, "skipped", time.monotonic(), note=note)

    def run(
        self,
        name: str,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
    ) -> None:
        started = time.monotonic()
        print("\n" + "=" * 96)
        print(f"[{name}]")
        print(command_text(command))
        print("=" * 96)
        if self.dry_run:
            self.record(name, "planned", started, command=command)
            return

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._log_sequence += 1
            log_sequence = self._log_sequence
        log_path = self.logs_dir / f"{log_sequence:03d}_{name}.log"
        child_env = os.environ.copy()
        if env:
            child_env.update(env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"$ {command_text(command)}\n")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="")
                    log.write(line)
                returncode = process.wait()
            except BaseException:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=10)
                raise
        if returncode:
            self.record(
                name,
                "failed",
                started,
                command=command,
                note=f"return_code={returncode}; log={log_path}",
            )
            raise AutomaticRunError(
                f"{name} failed with return code {returncode}; see {log_path}"
            )
        self.record(
            name,
            "completed",
            started,
            command=command,
            note=f"log={log_path}",
        )


class VLLMServer:
    """Own one local vLLM process and stop it before the next model loads."""

    def __init__(
        self,
        *,
        spec: dict[str, Any],
        port: int,
        tensor_parallel_size: int,
        data_parallel_size: int,
        gpu_memory_utilization: float,
        max_num_seqs: int,
        startup_timeout: float,
        log_path: Path,
        dry_run: bool,
        cuda_visible_devices: str = "",
    ):
        self.spec = spec
        self.port = port
        self.tensor_parallel_size = tensor_parallel_size
        self.data_parallel_size = data_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_num_seqs = max_num_seqs
        self.startup_timeout = startup_timeout
        self.log_path = log_path
        self.dry_run = dry_run
        self.cuda_visible_devices = cuda_visible_devices
        self.process: subprocess.Popen[str] | None = None
        self.log_handle: Any = None
        self.reused_external = False
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def command(self) -> list[str]:
        executable = shutil.which("vllm")
        if not executable:
            executable = str(Path(sys.executable).with_name("vllm"))
        snapshot = resolve_path(str(self.spec["local_snapshot"]))
        command = [
            executable,
            "serve",
            str(snapshot),
            "--served-model-name",
            str(self.spec["model_id"]),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--dtype",
            str(self.spec.get("dtype") or "auto"),
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--max-model-len",
            str(int(self.spec.get("max_model_len") or 32768)),
            "--max-num-seqs",
            str(self.max_num_seqs),
        ]
        if self.data_parallel_size > 1:
            command.extend(
                ["--data-parallel-size", str(self.data_parallel_size)]
            )
        if bool(self.spec.get("trust_remote_code")):
            command.append("--trust-remote-code")
        extra = self.spec.get("vllm_args") or []
        if not isinstance(extra, list) or not all(
            isinstance(value, (str, int, float)) for value in extra
        ):
            raise AutomaticRunError(
                f"{self.spec['key']}: vllm_args must be a scalar list"
            )
        command.extend(str(value) for value in extra)
        return command

    def start(self) -> None:
        model_id = str(self.spec["model_id"])
        try:
            available = endpoint_models(self.base_url, "dummy", 2.0)
        except (OSError, ValueError, urllib.error.URLError):
            available = []
        if model_id in available:
            print(
                f"Reusing reachable endpoint {self.base_url} for {model_id}"
            )
            self.reused_external = True
            return
        if available:
            raise AutomaticRunError(
                f"Port {self.port} already serves {available}, expected {model_id}"
            )

        command = self.command()
        print("\n" + "-" * 96)
        print(f"Starting VLM service: {self.spec['key']} ({model_id})")
        if self.cuda_visible_devices:
            print(f"CUDA_VISIBLE_DEVICES={self.cuda_visible_devices}")
        print(command_text(command))
        print(f"Service log: {self.log_path}")
        print("-" * 96)
        if self.dry_run:
            return
        if not shutil.which("vllm") and not Path(command[0]).is_file():
            raise AutomaticRunError(
                "vLLM is not installed in the selected Python environment. "
                "Run through main.sh or install `.[huggingface,serve]`."
            )

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("a", encoding="utf-8")
        self.log_handle.write(f"$ {command_text(command)}\n")
        self.log_handle.flush()
        child_env = os.environ.copy()
        if self.cuda_visible_devices:
            child_env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        self.process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=child_env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + self.startup_timeout
            last_error = ""
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise AutomaticRunError(
                        f"vLLM for {model_id} exited with code "
                        f"{self.process.returncode}; see {self.log_path}"
                    )
                try:
                    available = endpoint_models(self.base_url, "dummy", 5.0)
                    if model_id in available:
                        print(f"VLM READY: {model_id} at {self.base_url}")
                        return
                    last_error = f"served models={available}"
                except (OSError, ValueError, urllib.error.URLError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(2)
            raise AutomaticRunError(
                f"Timed out after {self.startup_timeout:.0f}s waiting for "
                f"{model_id}; last check={last_error}; see {self.log_path}"
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.reused_external or self.process is None:
            return
        process = self.process
        self.process = None
        if process.poll() is None:
            print(f"Stopping VLM service PID {process.pid}: {self.spec['model_id']}")
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=15)
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def __enter__(self) -> "VLLMServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class AutomaticExperiments:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.optimizer_backend = self._resolve_optimizer_backend()
        self.codex_cli_path = ""
        if self.optimizer_backend == "codex_exec":
            configured_path = (
                args.codex_cli_path
                or os.getenv("CODEX_CLI_BIN", "").strip()
            )
            resolved_path = (
                str(Path(configured_path).expanduser().resolve())
                if configured_path
                else (shutil.which("codex") or "")
            )
            if not resolved_path and not args.dry_run:
                raise AutomaticRunError(
                    "No OpenAI-compatible Optimizer API key is configured and "
                    "Codex CLI was not found. Log in with `codex login`, add "
                    "`codex` to PATH, or pass --codex-cli-path."
                )
            self.codex_cli_path = resolved_path or "codex"
            if not args.optimizer_model:
                args.optimizer_model = (
                    os.getenv("CODEX_OPTIMIZER_MODEL", "").strip()
                    or "gpt-5.6-sol"
                )
        elif (
            self.optimizer_backend == "openai_compatible"
            and not args.optimizer_model
        ):
            args.optimizer_model = os.getenv(
                "OPTIMIZER_OPENAI_COMPATIBLE_MODEL",
                "",
            ).strip()
        self.registry_path = resolve_path(args.registry)
        self.teacher, self.models = load_registry(self.registry_path)
        if self.optimizer_backend == "medgemma_teacher":
            args.optimizer_model = str(self.teacher["model_id"])
        self.by_key = {str(model["key"]): model for model in self.models}
        self.selected_keys = args.models or (
            list(ONE_WEEK_DEFAULT_MODELS)
            if args.profile == "one_week"
            else list(self.by_key)
        )
        unknown = [key for key in self.selected_keys if key not in self.by_key]
        if unknown:
            raise AutomaticRunError(
                f"Unknown Student keys {unknown}; available={list(self.by_key)}"
            )

        profile = PROFILE_DEFAULTS[args.profile]
        self.prepare_limit = (
            args.prepare_limit
            if args.prepare_limit is not None
            else int(profile["prepare_limit"])
        )
        self.dataset_root = resolve_path(
            args.dataset_root or str(profile["dataset_root"])
        )
        self.input_path = resolve_path(args.input)
        self.output_root = (
            resolve_path(args.output_root)
            if args.output_root
            else ROOT
            / "outputs"
            / "vlm_ablation"
            / args.profile
            / f"seed_{args.seed}"
        )
        run_label = os.getenv("SKILLOPT_RUN_LABEL", "").strip()
        if run_label and not run_label.replace("_", "").isalnum():
            raise AutomaticRunError(
                "SKILLOPT_RUN_LABEL must contain only letters, digits, and underscores"
            )
        self.run_label = run_label
        job_id = os.getenv("SLURM_JOB_ID", "").strip()
        log_suffix = "_".join(part for part in (run_label, job_id) if part)
        self.service_log_name = (
            f"vllm_{log_suffix}.log" if log_suffix else "vllm.log"
        )
        self.runner = CommandRunner(
            self.output_root,
            dry_run=args.dry_run,
            run_label=run_label,
        )
        self.failures: list[str] = []
        self.gpu_devices = visible_gpu_devices()
        dry_run_gpu_count = max(
            2,
            1
            + args.parallel_student_cells
            * args.student_replicas_per_cell,
        )
        if args.dry_run and len(self.gpu_devices) < dry_run_gpu_count:
            self.gpu_devices = [
                str(index) for index in range(dry_run_gpu_count)
            ]
        self.optimizer_base_url = ""

    def _resolve_optimizer_backend(self) -> str:
        requested = (
            self.args.optimizer_backend
            or os.getenv("SKILLOPT_OPTIMIZER_BACKEND", "auto")
        ).strip().lower()
        aliases = {
            "auto": "auto",
            "medgemma": "medgemma_teacher",
            "medgemma_teacher": "medgemma_teacher",
            "openai": "openai_compatible",
            "openai_compatible": "openai_compatible",
            "codex": "codex_exec",
            "codex_exec": "codex_exec",
        }
        if requested not in aliases:
            raise AutomaticRunError(
                "Unsupported optimizer backend "
                f"{requested!r}; choose medgemma_teacher, "
                "openai_compatible, or codex_exec."
            )
        normalized = aliases[requested]
        if normalized != "auto":
            return normalized
        api_key = os.getenv(
            "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY",
            "",
        ).strip()
        if api_key and api_key.upper() not in {
            "REPLACE_ME",
            "CHANGEME",
            "YOUR_API_KEY",
        }:
            return "openai_compatible"
        return "medgemma_teacher"

    def dataset_is_ready(self) -> bool:
        return all(
            (self.dataset_root / split / "items.json").is_file()
            for split in ("train", "val", "test")
        )

    def prepare_dataset(self) -> None:
        if self.dataset_is_ready():
            manifest_path = (
                self.dataset_root / "dataset_preparation_manifest.json"
            )
            if not manifest_path.is_file():
                raise AutomaticRunError(
                    f"Existing dataset has no preparation manifest: {manifest_path}"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_seed = (manifest.get("split_policy") or {}).get("seed")
            if actual_seed != self.args.split_seed:
                raise AutomaticRunError(
                    f"Dataset split seed={actual_seed}, expected "
                    f"{self.args.split_seed}"
                )
            actual_rows = int(manifest.get("input_rows") or 0)
            if self.prepare_limit and actual_rows != self.prepare_limit:
                raise AutomaticRunError(
                    f"Dataset rows={actual_rows}, profile expects "
                    f"{self.prepare_limit}; select another --dataset-root"
                )
            self.runner.skip(
                "prepare_dataset",
                f"fixed manifests already exist under {self.dataset_root}",
            )
            return
        partial = [
            self.dataset_root / split / "items.json"
            for split in ("train", "val", "test")
            if (self.dataset_root / split / "items.json").exists()
        ]
        repair_partial = bool(partial)
        if partial:
            reference_dir = self.dataset_root / "references"
            has_references = (
                (self.dataset_root / "teacher_reference_manifest.json").is_file()
                or (
                    reference_dir.is_dir()
                    and any(reference_dir.glob("*.json"))
                )
            )
            if has_references:
                raise AutomaticRunError(
                    "Dataset split is partial but frozen Teacher references "
                    f"already exist; refusing automatic overwrite: {partial}"
                )
            print(
                "\n[prepare_dataset] repairing interrupted generated split "
                f"manifests: {partial}"
            )
        command = [
            self.args.python,
            "-u",
            "Tools/prepare_pathology_dataset.py",
            "--input",
            str(self.input_path),
            "--input-format",
            "refpath",
            "--output-root",
            str(self.dataset_root),
            "--split-seed",
            str(self.args.split_seed),
        ]
        if self.prepare_limit:
            command.extend(["--limit", str(self.prepare_limit)])
        if repair_partial:
            command.append("--overwrite")
        self.runner.run("prepare_dataset", command)

    def ensure_model(
        self,
        spec: dict[str, Any],
        artifact_root: Path,
    ) -> None:
        started = time.monotonic()
        snapshot = resolve_path(str(spec["local_snapshot"]))
        model_id = str(spec["model_id"])
        if model_files_ready(snapshot):
            self.runner.skip(
                f"download_{spec['key']}",
                f"local snapshot already ready: {snapshot}",
            )
            downloaded = False
        elif self.args.dry_run:
            print(f"\n[download_{spec['key']}] PLAN: {model_id} -> {snapshot}")
            self.runner.record(
                f"download_{spec['key']}",
                "planned",
                started,
                note=f"{model_id} -> {snapshot}",
            )
            downloaded = False
        else:
            try:
                from huggingface_hub import snapshot_download
            except ModuleNotFoundError as exc:
                raise AutomaticRunError(
                    "huggingface_hub is missing; run through main.sh or install "
                    "`.[huggingface,serve]`"
                ) from exc
            free_gib = shutil.disk_usage(snapshot.parent).free / (1024**3)
            minimum = float(spec.get("minimum_free_gib") or 20)
            if free_gib < minimum:
                raise AutomaticRunError(
                    f"Only {free_gib:.1f} GiB free before downloading {model_id}; "
                    f"minimum configured free space is {minimum:.1f} GiB"
                )
            print(f"\nDownloading/resuming {model_id} -> {snapshot}")
            snapshot.mkdir(parents=True, exist_ok=True)
            token = os.getenv("HF_TOKEN", "").strip() or None
            try:
                snapshot_download(
                    repo_id=model_id,
                    revision=str(spec.get("revision") or "main"),
                    local_dir=str(snapshot),
                    token=token,
                )
            except Exception as exc:  # noqa: BLE001
                raise AutomaticRunError(
                    f"Hugging Face download failed for {model_id}: "
                    f"{type(exc).__name__}: {exc}. If gated, accept the model "
                    "license on Hugging Face using the HF_TOKEN account."
                ) from exc
            if not model_files_ready(snapshot):
                raise AutomaticRunError(
                    f"Download finished but model snapshot is incomplete: {snapshot}"
                )
            self.runner.record(
                f"download_{spec['key']}",
                "completed",
                started,
                note=f"{model_id} -> {snapshot}",
            )
            downloaded = True

        if self.args.dry_run:
            return
        config_path = snapshot / "config.json"
        artifact_root.mkdir(parents=True, exist_ok=True)
        atomic_json(
            artifact_root / "model_manifest.json",
            {
                "version": 1,
                "key": spec["key"],
                "model_id": model_id,
                "local_snapshot": str(snapshot),
                "revision": str(spec.get("revision") or "main"),
                "config_sha256": sha256_file(config_path),
                "downloaded_in_this_run": downloaded,
                "recorded_at_utc": utc_now(),
            },
        )

    def teacher_manifest(self) -> Path:
        return self.dataset_root / "teacher_reference_manifest.json"

    def prepare_teacher_references(
        self,
        server: VLLMServer | None = None,
    ) -> None:
        manifest = self.teacher_manifest()
        if manifest.is_file():
            self.runner.skip(
                "generate_teacher_references",
                f"frozen references already exist: {manifest}",
            )
            self.runner.run(
                "validate_teacher_freeze",
                [
                    self.args.python,
                    "-u",
                    "Tools/validate_teacher_freeze.py",
                    "--dataset-root",
                    str(self.dataset_root),
                    "--manifest",
                    str(manifest),
                ],
            )
            return

        teacher_root = self.output_root / "_teacher"
        owned_server = server is None
        if server is None:
            self.ensure_model(self.teacher, teacher_root)
            server = VLLMServer(
                spec=self.teacher,
                port=self.args.teacher_port,
                tensor_parallel_size=self.args.tensor_parallel_size,
                data_parallel_size=1,
                gpu_memory_utilization=self.args.gpu_memory_utilization,
                max_num_seqs=self.args.max_num_seqs,
                startup_timeout=self.args.server_startup_timeout,
                log_path=teacher_root / "service" / self.service_log_name,
                dry_run=self.args.dry_run,
            )
            server.start()
        try:
            teacher_env = {
                "TEACHER_OPENAI_COMPATIBLE_BASE_URL": server.base_url,
                "TEACHER_OPENAI_COMPATIBLE_API_KEY": "dummy",
                "TEACHER_OPENAI_COMPATIBLE_MODEL": str(
                    self.teacher["model_id"]
                ),
            }
            if self.args.teacher_workers > 1:
                teacher_command = [
                    self.args.python,
                    "-u",
                    "Tools/generate_teacher_references_parallel.py",
                    "--dataset-root",
                    str(self.dataset_root),
                    "--target-skill",
                    self.args.target_skill,
                    "--workers",
                    str(self.args.teacher_workers),
                    "--log-dir",
                    str(teacher_root / "reference_shards"),
                    "--python",
                    self.args.python,
                ]
                if self.args.dry_run:
                    teacher_command.append("--dry-run")
            else:
                teacher_command = [
                    self.args.python,
                    "-u",
                    "Tools/generate_teacher_references.py",
                    "--dataset-root",
                    str(self.dataset_root),
                    "--target-skill",
                    self.args.target_skill,
                ]
            self.runner.run(
                "generate_teacher_references",
                teacher_command,
                env=teacher_env,
            )
        finally:
            if owned_server:
                server.stop()
        self.runner.run(
            "validate_teacher_freeze",
            [
                self.args.python,
                "-u",
                "Tools/validate_teacher_freeze.py",
                "--dataset-root",
                str(self.dataset_root),
                "--manifest",
                str(manifest),
            ],
        )

    def validate_optimizer(self) -> None:
        started = time.monotonic()
        if self.optimizer_backend == "medgemma_teacher":
            if len(self.gpu_devices) < 2 and not self.args.dry_run:
                raise AutomaticRunError(
                    "The frozen MedGemma Teacher is also the fixed SkillOpt "
                    "Optimizer, so it must remain loaded while a Student VLM is "
                    "served. Request two GPUs (main.sh already does this)."
                )
            self.runner.record(
                "validate_optimizer",
                "planned" if self.args.dry_run else "completed",
                started,
                note=(
                    "frozen local MedGemma Teacher is the fixed optimizer; "
                    f"model={self.args.optimizer_model}; no API key"
                ),
            )
            return
        if self.optimizer_backend == "codex_exec":
            if self.args.dry_run:
                self.runner.record(
                    "validate_optimizer",
                    "planned",
                    started,
                    note=(
                        "Codex CLI optimizer login will be checked at runtime; "
                        f"model={self.args.optimizer_model}; "
                        f"path={self.codex_cli_path}"
                    ),
                )
                return
            try:
                status = subprocess.run(
                    [self.codex_cli_path, "login", "status"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise AutomaticRunError(
                    f"Unable to check Codex CLI login: {exc}"
                ) from exc
            status_text = (
                (status.stdout or "") + "\n" + (status.stderr or "")
            ).strip()
            if status.returncode != 0 or "logged in" not in status_text.lower():
                raise AutomaticRunError(
                    "No OpenAI API key was configured, so the automatic runner "
                    "selected Codex CLI as the fixed Optimizer, but Codex is not "
                    "logged in on this account. Run `codex login` before sbatch."
                )
            os.environ["CODEX_CLI_BIN"] = self.codex_cli_path
            self.runner.record(
                "validate_optimizer",
                "completed",
                started,
                note=(
                    "fixed Codex CLI optimizer authenticated with ChatGPT; "
                    f"model={self.args.optimizer_model}; "
                    f"path={self.codex_cli_path}"
                ),
            )
            return

        base_url = os.getenv(
            "OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL",
            "",
        ).strip()
        api_key = os.getenv(
            "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY",
            "",
        ).strip()
        model = (
            self.args.optimizer_model
            or os.getenv("OPTIMIZER_OPENAI_COMPATIBLE_MODEL", "").strip()
        )
        if self.args.dry_run:
            self.runner.record(
                "validate_optimizer",
                "planned",
                started,
                note=(
                    "fixed remote OpenAI-compatible optimizer must be reachable "
                    f"at runtime; configured model={model or '(missing)'}"
                ),
            )
            return
        if not base_url:
            raise AutomaticRunError(
                "OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL is missing from .env"
            )
        if not api_key or api_key.upper() in {
            "REPLACE_ME",
            "CHANGEME",
            "YOUR_API_KEY",
        }:
            raise AutomaticRunError(
                "Set OPTIMIZER_OPENAI_COMPATIBLE_API_KEY in .env. Model "
                "downloads and GPU experiments were not started."
            )
        try:
            available = endpoint_models(base_url, api_key, 20.0)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            raise AutomaticRunError(
                f"Fixed optimizer endpoint is not reachable at {base_url}: {exc}"
            ) from exc
        if model and available and model not in available:
            raise AutomaticRunError(
                f"Optimizer endpoint does not list configured model {model!r}; "
                f"available={available}"
            )
        self.runner.record(
            "validate_optimizer",
            "completed",
            started,
            note=f"model={model}; available_models={available}",
        )

    def completed_components(self, key: str) -> list[str]:
        from Tools.check_automatic_completion import audit_cell

        complete: list[str] = []
        for component in self.args.components:
            cell_complete, _missing = audit_cell(
                root=self.output_root,
                profile=self.args.profile,
                seed=self.args.seed,
                key=key,
                model_id=str(self.by_key[key]["model_id"]),
                component=component,
            )
            if cell_complete:
                complete.append(component)
        return complete

    def run_student(
        self,
        spec: dict[str, Any],
        *,
        requested_components: list[str] | None = None,
        student_slot: int = 0,
        model_prepared: bool = False,
    ) -> None:
        key = str(spec["key"])
        complete = self.completed_components(key)
        components = requested_components or self.args.components
        missing = [
            component
            for component in components
            if component not in complete
        ]
        if not missing:
            self.runner.skip(
                f"student_{key}_{'_'.join(components)}",
                f"all requested components already completed: {complete}",
            )
            return

        replicas = self.args.student_replicas_per_cell
        gpu_start = 1 + student_slot * replicas
        gpu_end = gpu_start + replicas
        if gpu_end > len(self.gpu_devices) and not self.args.dry_run:
            raise AutomaticRunError(
                f"No {replicas}-GPU replica slot {student_slot} for "
                f"{key}/{missing}; visible "
                f"devices={self.gpu_devices}"
            )

        model_root = self.output_root / key
        if not model_prepared:
            self.ensure_model(spec, model_root)
        service_root = (
            model_root / missing[0]
            if len(missing) == 1
            else model_root
        )
        server = VLLMServer(
            spec=spec,
            port=self.args.student_port + student_slot,
            tensor_parallel_size=(
                1
                if self.optimizer_backend == "medgemma_teacher"
                else self.args.tensor_parallel_size
            ),
            data_parallel_size=(
                self.args.student_replicas_per_cell
                if self.optimizer_backend == "medgemma_teacher"
                else 1
            ),
            gpu_memory_utilization=self.args.gpu_memory_utilization,
            max_num_seqs=self.args.max_num_seqs,
            startup_timeout=self.args.server_startup_timeout,
            log_path=service_root / "service" / self.service_log_name,
            dry_run=self.args.dry_run,
            cuda_visible_devices=(
                ",".join(self.gpu_devices[gpu_start:gpu_end])
                if self.optimizer_backend == "medgemma_teacher"
                else ""
            ),
        )
        with server:
            endpoint_env = str(spec.get("endpoint_env") or "").strip()
            api_key_env = str(spec.get("api_key_env") or "").strip()
            child_env = {
                "TARGET_OPENAI_COMPATIBLE_BASE_URL": server.base_url,
                "TARGET_OPENAI_COMPATIBLE_API_KEY": "dummy",
                "TARGET_OPENAI_COMPATIBLE_MODEL": str(spec["model_id"]),
            }
            downstream_optimizer_backend = self.optimizer_backend
            if self.optimizer_backend == "medgemma_teacher":
                child_env.update(
                    {
                        "OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL": (
                            self.optimizer_base_url
                        ),
                        "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY": "dummy",
                        "OPTIMIZER_OPENAI_COMPATIBLE_MODEL": str(
                            self.teacher["model_id"]
                        ),
                    }
                )
                downstream_optimizer_backend = "openai_compatible"
            if endpoint_env:
                child_env[endpoint_env] = server.base_url
            if api_key_env:
                child_env[api_key_env] = "dummy"
            command = [
                self.args.python,
                "-u",
                "Tools/run_vlm_ablation.py",
                "--profile",
                self.args.profile,
                "--registry",
                str(self.registry_path),
                "--models",
                key,
                "--components",
                *missing,
                "--target-skill",
                self.args.target_skill,
                "--seed",
                str(self.args.seed),
                "--split-seed",
                str(self.args.split_seed),
                "--workers",
                str(self.args.workers),
                "--gate-metric",
                self.args.gate_metric,
                "--dataset-root",
                str(self.dataset_root),
                "--output-root",
                str(self.output_root),
                "--env-file",
                self.args.env_file,
            ]
            if self.args.profile in {"full", "one_week"}:
                command.append("--confirm-full")
            if self.args.optimizer_model:
                command.extend(
                    ["--optimizer-model", self.args.optimizer_model]
                )
            command.extend(
                ["--optimizer-backend", downstream_optimizer_backend]
            )
            if self.optimizer_backend == "codex_exec":
                command.extend(
                    ["--codex-cli-path", self.codex_cli_path]
                )
            if self.args.prepare_limit is not None:
                command.extend(
                    ["--prepare-limit", str(self.args.prepare_limit)]
                )
            if self.args.continue_on_error:
                command.append("--continue-on-error")
            if self.args.dry_run:
                command.append("--dry-run")
            for override in self.args.set:
                command.extend(["--set", override])
            self.runner.run(
                f"student_{key}_{'_'.join(missing)}",
                command,
                env=child_env,
            )

    def run_selected_students(self) -> None:
        pending = [
            (key, component)
            for key in self.selected_keys
            for component in self.args.components
            if component not in self.completed_components(key)
        ]
        if not pending:
            for key in self.selected_keys:
                self.runner.skip(
                    f"student_{key}",
                    "all requested components already completed",
                )
            return

        parallel_cells = min(self.args.parallel_student_cells, len(pending))
        if parallel_cells <= 1:
            for key in self.selected_keys:
                try:
                    self.run_student(self.by_key[key])
                except (AutomaticRunError, OSError, ValueError) as exc:
                    message = f"{key}: {exc}"
                    self.failures.append(message)
                    print(f"\nSTUDENT FAILED: {message}", file=sys.stderr)
                    if not self.args.continue_on_error:
                        raise
            return

        required_gpus = (
            1
            + parallel_cells * self.args.student_replicas_per_cell
        )
        if len(self.gpu_devices) < required_gpus and not self.args.dry_run:
            raise AutomaticRunError(
                f"Parallel one-week matrix needs {required_gpus} visible GPUs "
                f"(1 Teacher + {parallel_cells} Student cells x "
                f"{self.args.student_replicas_per_cell} replicas); found "
                f"{len(self.gpu_devices)}"
            )

        # Resolve/download models before threads start so shared disk-space
        # checks and model manifests are deterministic.
        for key in dict.fromkeys(key for key, _ in pending):
            self.ensure_model(self.by_key[key], self.output_root / key)

        available_slots: queue.Queue[int] = queue.Queue()
        for slot in range(parallel_cells):
            available_slots.put(slot)

        def run_cell(key: str, component: str) -> None:
            slot = available_slots.get()
            try:
                self.run_student(
                    self.by_key[key],
                    requested_components=[component],
                    student_slot=slot,
                    model_prepared=True,
                )
            finally:
                available_slots.put(slot)

        with ThreadPoolExecutor(max_workers=parallel_cells) as executor:
            futures = {
                executor.submit(run_cell, key, component): (key, component)
                for key, component in pending
            }
            for future in as_completed(futures):
                key, component = futures[future]
                try:
                    future.result()
                except (AutomaticRunError, OSError, ValueError) as exc:
                    message = f"{key}/{component}: {exc}"
                    self.failures.append(message)
                    print(f"\nSTUDENT FAILED: {message}", file=sys.stderr)
                    if not self.args.continue_on_error:
                        for other in futures:
                            other.cancel()
                        raise

    def write_final_summary(self) -> None:
        if self.args.dry_run:
            return
        from Tools.run_vlm_ablation import (  # noqa: PLC0415
            summary_row,
            write_matrix_summary,
        )

        rows: list[dict[str, Any]] = []
        for key in self.selected_keys:
            model = self.by_key[key]
            for component in self.args.components:
                run_root = (
                    self.output_root
                    / key
                    / component
                    / f"seed_{self.args.seed}"
                )
                if (run_root / "pipeline_summary.json").is_file():
                    rows.append(summary_row(model, component, run_root))
        if rows and not self.run_label:
            write_matrix_summary(self.output_root, rows)

        payload = {
            "version": 1,
            "status": "completed" if not self.failures else "completed_with_failures",
            "profile": self.args.profile,
            "input": str(self.input_path),
            "dataset_root": str(self.dataset_root),
            "teacher_model": self.teacher["model_id"],
            "optimizer_backend": self.optimizer_backend,
            "optimizer_model": self.args.optimizer_model,
            "codex_cli_path": (
                self.codex_cli_path
                if self.optimizer_backend == "codex_exec"
                else ""
            ),
            "teacher_reference_manifest": str(self.teacher_manifest()),
            "student_models": self.selected_keys,
            "components": self.args.components,
            "seed": self.args.seed,
            "split_seed": self.args.split_seed,
            "failures": self.failures,
            "started_at_utc": self.runner.started_at,
            "finished_at_utc": utc_now(),
            "total_wall_time_s": round(
                time.monotonic() - self.runner.started_monotonic,
                3,
            ),
            "matrix_summary_json": str(
                self.output_root / "ablation_summary.json"
            ),
            "matrix_summary_csv": str(
                self.output_root / "ablation_summary.csv"
            ),
            "stages": self.runner.stages,
        }
        atomic_json(self.runner.summary_path, payload)
        self.runner.save_state(
            "completed" if not self.failures else "completed_with_failures"
        )

    def run(self) -> None:
        if (
            self.args.profile in {"full", "one_week"}
            and not self.args.confirm_full
        ):
            raise AutomaticRunError(
                f"{self.args.profile} processes 133,096 Teacher records and "
                "every requested Student experiment; add --confirm-full to "
                "authorize it."
            )
        if not self.input_path.is_file():
            raise AutomaticRunError(
                f"RefPath input does not exist: {self.input_path}"
            )
        if self.args.tensor_parallel_size < 1:
            raise AutomaticRunError(
                "No visible GPU was detected; run main.sh through sbatch or set "
                "--tensor-parallel-size explicitly."
            )
        if self.args.max_num_seqs < 1:
            raise AutomaticRunError("--max-num-seqs must be positive")
        if self.args.workers < 1:
            raise AutomaticRunError("--workers must be positive")
        if self.args.teacher_workers < 1:
            raise AutomaticRunError("--teacher-workers must be positive")
        if self.args.parallel_student_cells < 1:
            raise AutomaticRunError(
                "--parallel-student-cells must be positive"
            )
        if not 0 < self.args.gpu_memory_utilization <= 1:
            raise AutomaticRunError(
                "--gpu-memory-utilization must be in the interval (0, 1]"
            )

        print("NCHC pathology SkillOpt — fully automatic experiment matrix")
        print(f"- Profile: {self.args.profile}")
        print(f"- Dataset: {self.dataset_root}")
        print(f"- Results: {self.output_root}")
        print(f"- Teacher: {self.teacher['model_id']} (frozen)")
        print(
            f"- Optimizer: {self.args.optimizer_model} "
            f"({self.optimizer_backend})"
        )
        print(f"- Students: {self.selected_keys}")
        print(f"- Components: {self.args.components}")
        print(
            "- Acceleration: "
            f"teacher_shards={self.args.teacher_workers}, "
            f"student_cells={self.args.parallel_student_cells}, "
            f"student_replicas_per_cell={self.args.student_replicas_per_cell}, "
            f"workers_per_cell={self.args.workers}, "
            f"vllm_max_num_seqs={self.args.max_num_seqs}"
        )
        print(
            "- GPU scheduling: frozen MedGemma on GPU 0 and up to "
            f"{self.args.parallel_student_cells} parallel Student cells"
            if self.optimizer_backend == "medgemma_teacher"
            else (
                "- GPU scheduling: sequential Teacher -> one Student at a time; "
                f"tensor_parallel_size={self.args.tensor_parallel_size}"
            )
        )
        print(f"- Dry run: {self.args.dry_run}")

        self.runner.save_state("running")
        self.runner.run(
            "validate_vlm_inputs",
            [
                self.args.python,
                "-u",
                "Tools/manage_vlm_inputs.py",
                "validate",
            ],
        )
        self.validate_optimizer()
        self.prepare_dataset()
        if self.optimizer_backend == "medgemma_teacher":
            teacher_root = self.output_root / "_teacher"
            self.ensure_model(self.teacher, teacher_root)
            teacher_server = VLLMServer(
                spec=self.teacher,
                port=self.args.teacher_port,
                tensor_parallel_size=1,
                data_parallel_size=1,
                gpu_memory_utilization=self.args.gpu_memory_utilization,
                max_num_seqs=self.args.max_num_seqs,
                startup_timeout=self.args.server_startup_timeout,
                log_path=teacher_root / "service" / self.service_log_name,
                dry_run=self.args.dry_run,
                cuda_visible_devices=self.gpu_devices[0],
            )
            with teacher_server:
                self.optimizer_base_url = teacher_server.base_url
                self.prepare_teacher_references(teacher_server)
                self.run_selected_students()
        else:
            self.prepare_teacher_references()
            self.run_selected_students()
        self.write_final_summary()
        if self.failures:
            raise AutomaticRunError(
                "Experiment matrix completed with failed Students: "
                + "; ".join(self.failures)
            )

        print("\n" + "=" * 96)
        print("ALL AUTOMATIC EXPERIMENTS COMPLETED")
        print(f"Per-model results: {self.output_root}/<student_key>/")
        print(f"Matrix CSV: {self.output_root / 'ablation_summary.csv'}")
        print(f"Automatic summary: {self.runner.summary_path}")
        print("=" * 96)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically download/serve the Teacher and each Student VLM, "
            "then run isolated Prompt/Skill SkillOpt experiments to completion."
        )
    )
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_DEFAULTS),
        default="smoke",
    )
    parser.add_argument("--confirm-full", action="store_true")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--env-file", default=str(ROOT / ".env"))
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["skill", "prompt"],
        default=["skill", "prompt"],
    )
    parser.add_argument("--target-skill", default=DEFAULT_SKILL)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Rollout workers; profile default is 16 for one_week, otherwise 4.",
    )
    parser.add_argument(
        "--gate-metric",
        choices=["hard", "soft", "mixed"],
        default="soft",
    )
    parser.add_argument("--optimizer-model", default="")
    parser.add_argument(
        "--optimizer-backend",
        choices=[
            "auto",
            "medgemma_teacher",
            "openai_compatible",
            "codex_exec",
        ],
        default="medgemma_teacher",
        help=(
            "Default keeps frozen MedGemma 1.5 loaded as both Teacher and the "
            "fixed Student Prompt/Skill optimizer; no API key is required."
        ),
    )
    parser.add_argument(
        "--codex-cli-path",
        default="",
        help="Codex executable used when --optimizer-backend=codex_exec.",
    )
    parser.add_argument("--prepare-limit", type=int)
    parser.add_argument("--teacher-port", type=int, default=8100)
    parser.add_argument("--student-port", type=int, default=8200)
    parser.add_argument("--tensor-parallel-size", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="vLLM concurrent sequences; profile default is 16 for one_week.",
    )
    parser.add_argument(
        "--teacher-workers",
        type=int,
        default=0,
        help="Concurrent deterministic Teacher shards; one_week defaults to 16.",
    )
    parser.add_argument(
        "--parallel-student-cells",
        type=int,
        default=0,
        help=(
            "Concurrent Student model/component cells. one_week defaults to 6 "
            "and therefore requires 7 GPUs including the Teacher."
        ),
    )
    parser.add_argument(
        "--student-replicas-per-cell",
        type=int,
        default=1,
        help=(
            "Data-parallel vLLM replicas assigned to each Student cell. "
            "This changes serving capacity only, not training hyperparameters."
        ),
    )
    parser.add_argument("--server-startup-timeout", type=float, default=1800)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later Student models while recording failed models.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
    )
    parser.add_argument(
        "--dry-run",
        "--print-plan",
        dest="dry_run",
        action="store_true",
    )
    parser.add_argument("--python", default=sys.executable)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runner: AutomaticExperiments | None = None
    try:
        one_week = args.profile == "one_week"
        if args.workers <= 0:
            args.workers = 16 if one_week else 4
        if args.max_num_seqs <= 0:
            args.max_num_seqs = 16 if one_week else 4
        if args.teacher_workers <= 0:
            args.teacher_workers = 16 if one_week else 1
        if args.parallel_student_cells <= 0:
            args.parallel_student_cells = 6 if one_week else 1
        if args.student_replicas_per_cell <= 0:
            raise AutomaticRunError(
                "--student-replicas-per-cell must be positive"
            )
        env_path = resolve_path(args.env_file)
        load_env_file(env_path)
        optimizer_key = os.getenv(
            "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY",
            "",
        ).strip()
        inherited_openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if (
            inherited_openai_key
            and (
                not optimizer_key
                or optimizer_key.upper()
                in {"REPLACE_ME", "CHANGEME", "YOUR_API_KEY"}
            )
        ):
            os.environ[
                "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY"
            ] = inherited_openai_key
        args.env_file = str(env_path)
        if args.tensor_parallel_size <= 0:
            args.tensor_parallel_size = visible_gpu_count()
            if args.dry_run and args.tensor_parallel_size <= 0:
                args.tensor_parallel_size = 1
        runner = AutomaticExperiments(args)
        runner.run()
        return 0
    except KeyboardInterrupt:
        message = "Interrupted; all completed artifacts were kept for resume."
        print(f"\nAUTOMATIC RUN INTERRUPTED: {message}", file=sys.stderr)
        if runner is not None:
            runner.runner.save_state("interrupted", message)
        return 130
    except (
        AutomaticRunError,
        OSError,
        ValueError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        print(f"\nAUTOMATIC RUN FAILED: {exc}", file=sys.stderr)
        if runner is not None:
            runner.runner.save_state("failed", str(exc))
        return 1


def _terminate_as_interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate_as_interrupt)
    raise SystemExit(main())
