#!/usr/bin/env python3
"""Repair unambiguous conditional-module shapes in frozen references."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TEACHER_PROJECT_ROOT = ROOT / "vlm_inputs" / "teacher"
sys.path.insert(0, str(ROOT))

from skillopt.envs.pathology_morphology.evaluator import validate_instance  # noqa: E402
from skillopt.envs.pathology_morphology.project_context import ProjectContext  # noqa: E402
from Tools.generate_teacher_references import (  # noqa: E402
    normalize_conditional_findings,
)


def atomic_json(path: Path, payload: Any) -> None:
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
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
    )
    parser.add_argument(
        "--id",
        action="append",
        dest="item_ids",
        required=True,
        help="Reference item ID to repair; repeat for multiple IDs.",
    )
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project = ProjectContext(
        str(TEACHER_PROJECT_ROOT),
        args.target_skill,
    )
    module_names = set(
        project.mapping.get("conditional_module_mappings", {})
    )
    entries = {
        str(entry.get("id") or ""): entry
        for entry in manifest.get("references", [])
    }

    repaired: list[dict[str, Any]] = []
    for item_id in dict.fromkeys(args.item_ids):
        entry = entries.get(item_id)
        if entry is None:
            raise ValueError(f"Reference ID is absent from manifest: {item_id}")
        reference_path = resolve_path(str(entry.get("reference_path") or ""))
        original = json.loads(reference_path.read_text(encoding="utf-8"))
        normalized, repairs = normalize_conditional_findings(
            original,
            module_names,
        )
        if not repairs:
            print(f"UNCHANGED: {item_id}")
            continue
        schema_errors = validate_instance(normalized, project.schema)
        if schema_errors:
            raise ValueError(
                f"{item_id}: normalized reference violates schema: "
                f"{schema_errors[:10]}"
            )
        atomic_json(reference_path, normalized)
        entry["reference_sha256"] = sha256_file(reference_path)
        repaired.append({"id": item_id, "repairs": repairs})
        print(f"REPAIRED: {item_id}: {', '.join(repairs)}")

    if repaired:
        manifest["conditional_findings_normalization"] = {
            "version": 1,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repaired": repaired,
        }
        atomic_json(manifest_path, manifest)

    print(f"Conditional references repaired: {len(repaired)}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
