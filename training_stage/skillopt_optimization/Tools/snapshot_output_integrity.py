#!/usr/bin/env python3
"""Create or verify hashes for immutable artifacts before a resumed run."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/vlm_ablation/one_week/seed_2026"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def completed_artifacts(
    output_root: Path,
    *,
    include_item_checkpoints: bool = False,
) -> list[Path]:
    paths: set[Path] = set()
    teacher_manifest = ROOT / "data/pathology_morphology/teacher_reference_manifest.json"
    if teacher_manifest.is_file():
        paths.add(teacher_manifest)

    for run_root in output_root.glob("*/*/seed_*"):
        student_manifest = run_root / "student_input_manifest.json"
        if student_manifest.is_file():
            paths.add(student_manifest)

        baseline = run_root / "baseline_test"
        summary = baseline / "eval_summary.json"
        rollouts = baseline / "rollouts.json"
        if summary.is_file() and rollouts.is_file():
            paths.update((summary, rollouts))

        train_root = run_root / "skillopt"
        config = train_root / "config.json"
        state = train_root / "runtime_state.json"
        if config.is_file():
            paths.add(config)
        if not state.is_file():
            continue
        try:
            last_step = int(json.loads(state.read_text()).get("last_completed_step") or 0)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        for step in range(1, last_step + 1):
            for relative in (
                f"skills/skill_v{step:04d}.md",
                f"steps/step_{step:04d}/step_record.json",
                f"steps/step_{step:04d}/rollout/rollouts.json",
            ):
                path = train_root / relative
                if path.is_file():
                    paths.add(path)
    if include_item_checkpoints:
        for path in output_root.rglob("result.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                isinstance(payload, dict)
                and payload.get("rollout_complete") is True
                and payload.get("request_fingerprint")
            ):
                paths.add(path)
    return sorted(paths)


def create_manifest(
    output_root: Path,
    destination: Path,
    *,
    include_item_checkpoints: bool = False,
) -> None:
    files = []
    for path in completed_artifacts(
        output_root,
        include_item_checkpoints=include_item_checkpoints,
    ):
        files.append(
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(output_root.resolve()),
        "files": files,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    print(f"INTEGRITY SNAPSHOT: CREATED ({len(files)} files)")
    print(destination)


def verify_manifest(manifest: Path) -> int:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    errors = []
    for record in payload.get("files") or []:
        path = Path(record["path"])
        if not path.is_file():
            errors.append(f"missing: {path}")
            continue
        if path.stat().st_size != record["size"]:
            errors.append(f"size changed: {path}")
            continue
        if sha256(path) != record["sha256"]:
            errors.append(f"hash changed: {path}")
    if errors:
        print("INTEGRITY SNAPSHOT: FAILED")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"INTEGRITY SNAPSHOT: PASSED ({len(payload.get('files') or [])} files)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    create.add_argument("--manifest", required=True)
    create.add_argument("--include-item-checkpoints", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    args = parser.parse_args()

    if args.command == "create":
        create_manifest(
            Path(args.output_root).expanduser().resolve(),
            Path(args.manifest).expanduser().resolve(),
            include_item_checkpoints=args.include_item_checkpoints,
        )
        return 0
    return verify_manifest(Path(args.manifest).expanduser().resolve())


if __name__ == "__main__":
    raise SystemExit(main())
