#!/usr/bin/env python3
"""Download, inspect, or serve the official Hugging Face Gemma 4 31B model."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/gemma-4-31B-it"
DEFAULT_MODEL_DIR = ROOT / "models" / "gemma-4-31B-it"
MIN_FREE_GIB = 80


def model_dir_from(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def directory_size(path: Path) -> int:
    return sum(
        child.stat().st_size
        for child in path.rglob("*")
        if child.is_file()
    )


def model_status(path: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    config_path = path / "config.json"
    if not config_path.is_file():
        errors.append(f"missing {config_path.name}")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid config.json: {exc}")
        else:
            model_type = str(config.get("model_type") or "")
            architectures = config.get("architectures") or []
            if "gemma4" not in model_type.lower() and not any(
                "gemma4" in str(value).lower() for value in architectures
            ):
                errors.append(
                    "config.json does not identify a Gemma 4 architecture"
                )
    if not any(path.glob("*.safetensors")):
        errors.append("no .safetensors weight files")
    return not errors, errors


def download(args: argparse.Namespace) -> int:
    destination = model_dir_from(args.model_dir)
    usage = shutil.disk_usage(destination.parent if destination.parent.exists() else ROOT)
    free_gib = usage.free / (1024**3)
    if free_gib < MIN_FREE_GIB and not args.skip_space_check:
        print(
            f"Refusing download: only {free_gib:.1f} GiB free; "
            f"at least {MIN_FREE_GIB} GiB is required for the BF16 31B weights. "
            "Use --skip-space-check only after confirming another storage plan.",
            file=sys.stderr,
        )
        return 1

    token = os.getenv(args.token_env, "").strip()
    print("Hugging Face Gemma 4 download")
    print(f"- Repository: {MODEL_ID}")
    print(f"- Revision: {args.revision}")
    print(f"- Destination: {destination}")
    print(f"- Free space: {free_gib:.1f} GiB")
    print(f"- Token source: {args.token_env if token else 'anonymous access'}")
    if args.dry_run:
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError:
        print(
            "Missing huggingface_hub. Install with: "
            "python -m pip install -e '.[huggingface]'",
            file=sys.stderr,
        )
        return 1

    destination.mkdir(parents=True, exist_ok=True)
    try:
        resolved = snapshot_download(
            repo_id=MODEL_ID,
            revision=args.revision,
            local_dir=str(destination),
            token=token or None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Hugging Face download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "If access is gated, accept the model terms on Hugging Face and export HF_TOKEN.",
            file=sys.stderr,
        )
        return 1

    complete, errors = model_status(destination)
    if not complete:
        print("Download returned but local validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("GEMMA 4 31B DOWNLOAD: PASSED")
    print(f"- Snapshot: {resolved}")
    print(f"- Local size: {directory_size(destination) / (1024**3):.1f} GiB")
    return 0


def check(args: argparse.Namespace) -> int:
    destination = model_dir_from(args.model_dir)
    complete, errors = model_status(destination)
    print("Gemma 4 31B local model check")
    print(f"- Expected Hugging Face ID: {MODEL_ID}")
    print(f"- Local directory: {destination}")
    if destination.is_dir():
        print(f"- Local size: {directory_size(destination) / (1024**3):.1f} GiB")
    if not complete:
        print("- Status: INCOMPLETE")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("- Status: READY")
    return 0


def serve(args: argparse.Namespace) -> int:
    destination = model_dir_from(args.model_dir)
    complete, errors = model_status(destination)
    if not complete:
        print(f"Local model is incomplete: {destination}", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        print("Run `python run.py gemma4 download` first.", file=sys.stderr)
        return 1

    installed_vllm = shutil.which("vllm")
    if not installed_vllm and not args.print_command:
        print(
            "The `vllm` executable is missing. Install a CUDA-compatible vLLM "
            "environment before serving this 31B multimodal model.",
            file=sys.stderr,
        )
        return 1
    vllm = installed_vllm or "vllm"

    command = [
        vllm,
        "serve",
        str(destination),
        "--served-model-name",
        MODEL_ID,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-model-len",
        str(args.max_model_len),
    ]
    if args.enforce_eager:
        command.append("--enforce-eager")
    print("Starting local Gemma 4 31B OpenAI-compatible endpoint")
    print(f"- Model: {MODEL_ID}")
    print(f"- Endpoint: http://{args.host}:{args.port}/v1")
    print(f"- Tensor parallel GPUs: {args.tensor_parallel_size}")
    print("Command:", " ".join(command))
    if args.print_command:
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Manage the official instruction-tuned Hugging Face model "
            f"{MODEL_ID} for the Student branch."
        )
    )
    parser.set_defaults(handler=None)
    subparsers = parser.add_subparsers(dest="action")

    download_parser = subparsers.add_parser("download")
    download_parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
    )
    download_parser.add_argument("--revision", default="main")
    download_parser.add_argument(
        "--token-env",
        default="HF_TOKEN",
        help="Environment variable containing a Hugging Face token.",
    )
    download_parser.add_argument("--skip-space-check", action="store_true")
    download_parser.add_argument("--dry-run", action="store_true")
    download_parser.set_defaults(handler=download)

    check_parser = subparsers.add_parser("check")
    check_parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
    )
    check_parser.set_defaults(handler=check)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8200)
    serve_parser.add_argument("--tensor-parallel-size", type=int, default=1)
    serve_parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto")
    serve_parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    serve_parser.add_argument(
        "--max-model-len",
        type=int,
        default=32768,
        help="Start conservatively; increase only when GPU KV-cache capacity permits.",
    )
    serve_parser.add_argument("--enforce-eager", action="store_true")
    serve_parser.add_argument("--print-command", action="store_true")
    serve_parser.set_defaults(handler=serve)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.handler is None:
        parser.print_help()
        return 2
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
