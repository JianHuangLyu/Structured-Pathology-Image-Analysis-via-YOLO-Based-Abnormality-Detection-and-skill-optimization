#!/usr/bin/env python3
"""Run one isolated Phi-3.5 accelerated evaluation or training stage."""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from Tools.phi35_accelerated import (  # noqa: E402
    COMPONENTS,
    DATASET_ROOT,
    DEFAULT_MATRIX,
    MODEL_ID,
    MODEL_KEY,
    OPTIMIZER_ID,
    TARGET_SKILL,
    candidate_path,
    component_root,
    shard_root,
)
from Tools.run_automatic_experiments import (  # noqa: E402
    AutomaticRunError,
    VLLMServer,
    load_registry,
    visible_gpu_devices,
)

REGISTRY = ROOT / "configs/pathology_morphology/student_vlms.yaml"


def shell_text(command: list[str]) -> str:
    return " ".join(shlex.quote(value) for value in command)


def model_specs() -> tuple[dict[str, Any], dict[str, Any]]:
    teacher, models = load_registry(REGISTRY)
    students = {str(model["key"]): model for model in models}
    if MODEL_KEY not in students:
        raise AutomaticRunError(f"Missing registry entry: {MODEL_KEY}")
    if str(teacher["model_id"]) != OPTIMIZER_ID:
        raise AutomaticRunError(
            f"Unexpected optimizer model: {teacher['model_id']} != {OPTIMIZER_ID}"
        )
    return teacher, students[MODEL_KEY]


def append_overrides(command: list[str], overrides: list[str]) -> None:
    for override in overrides:
        command.extend(["--set", override])


def common_overrides(
    *,
    project_root: Path,
    target_url: str,
    optimizer_url: str = "",
) -> list[str]:
    values = [
        f"env.split_dir={DATASET_ROOT}",
        "env.limit=0",
        "evaluation.test_env_num=0",
        "train.seed=2026",
        "env.workers=32",
        "env.exec_timeout=900",
        f"model.target={MODEL_ID}",
        "model.target_backend=openai_compatible",
        f"env.project_root={project_root}",
    ]
    if optimizer_url:
        values.extend([
            f"model.optimizer={OPTIMIZER_ID}",
            "model.optimizer_backend=openai_compatible",
        ])
    return values


def child_env(target_url: str, optimizer_url: str = "") -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "TARGET_OPENAI_COMPATIBLE_BASE_URL": target_url,
        "TARGET_OPENAI_COMPATIBLE_API_KEY": "dummy",
        "TARGET_OPENAI_COMPATIBLE_MODEL": MODEL_ID,
        "TARGET_OPENAI_COMPATIBLE_TEMPERATURE": "0",
        "TARGET_OPENAI_COMPATIBLE_TIMEOUT_SECONDS": "900",
        "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS": "12000",
    })
    if optimizer_url:
        env.update({
            "OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL": optimizer_url,
            "OPTIMIZER_OPENAI_COMPATIBLE_API_KEY": "dummy",
            "OPTIMIZER_OPENAI_COMPATIBLE_MODEL": OPTIMIZER_ID,
            "OPTIMIZER_OPENAI_COMPATIBLE_TEMPERATURE": "0",
            "OPTIMIZER_OPENAI_COMPATIBLE_TIMEOUT_SECONDS": "900",
            # The optimizer model serves a 32,768-token context. Reflection
            # prompts can exceed 20k tokens, so 12k output leaves no safety
            # margin and causes repeatable HTTP 400/requeues.
            "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS": "8192",
        })
    return env


def eval_command(
    *,
    python: str,
    matrix_root: Path,
    component: str,
    stage: str,
    shard_index: int,
    shard_count: int,
    target_url: str,
) -> list[str]:
    run_root = component_root(matrix_root, component)
    project_root = run_root / "student_input"
    candidate = (
        candidate_path(project_root, component)
        if stage == "baseline"
        else run_root / "skillopt/best_skill.md"
    )
    if not candidate.is_file():
        raise AutomaticRunError(f"Candidate does not exist: {candidate}")
    output = shard_root(run_root, stage, shard_index, shard_count)
    command = [
        python,
        "-u",
        "Tools/evaluate_pathology_skill.py",
        "--candidate",
        str(candidate),
        "--target-component",
        component,
        "--target-skill",
        TARGET_SKILL,
        "--project-root",
        str(project_root),
        "--split",
        "test",
        "--output-dir",
        str(output),
        "--skip-validation",
    ]
    append_overrides(
        command,
        common_overrides(
            project_root=project_root,
            target_url=target_url,
        )
        + [
            f"env.eval_shard_count={shard_count}",
            f"env.eval_shard_index={shard_index}",
        ],
    )
    return command


def train_command(
    *,
    python: str,
    matrix_root: Path,
    component: str,
    target_url: str,
    optimizer_url: str,
) -> list[str]:
    run_root = component_root(matrix_root, component)
    project_root = run_root / "student_input"
    command = [
        python,
        "-u",
        "Tools/run_pathology_skillopt.py",
        "--target-component",
        component,
        "--target-skill",
        TARGET_SKILL,
        "--project-root",
        str(project_root),
        "--skip-dataset-validation",
        "--skip-freeze-validation",
        "--skip-project-validation",
    ]
    append_overrides(
        command,
        common_overrides(
            project_root=project_root,
            target_url=target_url,
            optimizer_url=optimizer_url,
        )
        + [
            f"env.out_root={run_root / 'skillopt'}",
            "train.num_epochs=1",
            "train.batch_size=2048",
            "evaluation.sel_env_num=64",
            "evaluation.eval_test=true",
            "evaluation.use_gate=true",
            "evaluation.gate_metric=soft",
            "optimizer.slow_update_gate_with_selection=true",
            "gradient.minibatch_size=64",
            "gradient.merge_batch_size=64",
            "gradient.analyst_workers=16",
            "optimizer.slow_update_samples=64",
        ],
    )
    return command


def server(
    *,
    spec: dict[str, Any],
    port: int,
    devices: list[str],
    data_parallel_size: int,
    log_path: Path,
    dry_run: bool,
) -> VLLMServer:
    return VLLMServer(
        spec=spec,
        port=port,
        tensor_parallel_size=1,
        data_parallel_size=data_parallel_size,
        gpu_memory_utilization=0.90,
        max_num_seqs=8,
        startup_timeout=3600,
        log_path=log_path,
        dry_run=dry_run,
        cuda_visible_devices=",".join(devices),
    )


def run_eval(args: argparse.Namespace, phi: dict[str, Any], devices: list[str]) -> int:
    if len(devices) != 8 and not args.dry_run:
        raise AutomaticRunError(f"Evaluation requires exactly 8 GPUs; got {devices}")
    job = os.getenv("SLURM_JOB_ID", "local")
    restart = os.getenv("SLURM_RESTART_COUNT", "0")
    run_root = component_root(args.matrix_root, args.component)
    log_path = (
        run_root / "service"
        / f"{args.stage}_shard{args.shard_index}_vllm_{job}_r{restart}.log"
    )
    phi_server = server(
        spec=phi,
        port=8200,
        devices=devices or [str(index) for index in range(8)],
        data_parallel_size=8,
        log_path=log_path,
        dry_run=args.dry_run,
    )
    command = eval_command(
        python=args.python,
        matrix_root=args.matrix_root,
        component=args.component,
        stage=args.stage,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        target_url=phi_server.base_url,
    )
    print(shell_text(command))
    if args.dry_run:
        print(shell_text(phi_server.command()))
        return 0
    with phi_server:
        return subprocess.run(command, cwd=ROOT, env=child_env(phi_server.base_url)).returncode


def run_train(
    args: argparse.Namespace,
    teacher: dict[str, Any],
    phi: dict[str, Any],
    devices: list[str],
) -> int:
    if len(devices) != 8 and not args.dry_run:
        raise AutomaticRunError(f"Training requires exactly 8 GPUs; got {devices}")
    selected = devices or [str(index) for index in range(8)]
    job = os.getenv("SLURM_JOB_ID", "local")
    restart = os.getenv("SLURM_RESTART_COUNT", "0")
    run_root = component_root(args.matrix_root, args.component)
    optimizer_server = server(
        spec=teacher,
        port=8100,
        devices=selected[:1],
        data_parallel_size=1,
        log_path=run_root / "service" / f"train_optimizer_{job}_r{restart}.log",
        dry_run=args.dry_run,
    )
    phi_server = server(
        spec=phi,
        port=8200,
        devices=selected[1:],
        data_parallel_size=7,
        log_path=run_root / "service" / f"train_student_{job}_r{restart}.log",
        dry_run=args.dry_run,
    )
    command = train_command(
        python=args.python,
        matrix_root=args.matrix_root,
        component=args.component,
        target_url=phi_server.base_url,
        optimizer_url=optimizer_server.base_url,
    )
    print(shell_text(command))
    if args.dry_run:
        print(shell_text(optimizer_server.command()))
        print(shell_text(phi_server.command()))
        return 0
    with optimizer_server, phi_server:
        return subprocess.run(
            command,
            cwd=ROOT,
            env=child_env(phi_server.base_url, optimizer_server.base_url),
        ).returncode


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX)
    value.add_argument(
        "--python",
        default=str(ROOT / ".runtime/skillopt-py312/bin/python"),
    )
    value.add_argument("--dry-run", action="store_true")
    sub = value.add_subparsers(dest="command", required=True)
    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--component", choices=COMPONENTS, required=True)
    evaluate.add_argument("--stage", choices=("baseline", "final"), required=True)
    evaluate.add_argument("--shard-index", type=int, required=True)
    evaluate.add_argument("--shard-count", type=int, default=2)
    train = sub.add_parser("train")
    train.add_argument("--component", choices=COMPONENTS, required=True)
    return value


def main() -> int:
    args = parser().parse_args()
    args.matrix_root = args.matrix_root.expanduser().resolve()
    if args.command == "eval":
        if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
            raise AutomaticRunError("Invalid shard count/index")
    teacher, phi = model_specs()
    devices = visible_gpu_devices()
    if args.dry_run and not devices:
        devices = [str(index) for index in range(8)]

    def interrupted(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}; stopping model services")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        if args.command == "eval":
            return run_eval(args, phi, devices)
        return run_train(args, teacher, phi, devices)
    except KeyboardInterrupt as exc:
        print(str(exc), file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
