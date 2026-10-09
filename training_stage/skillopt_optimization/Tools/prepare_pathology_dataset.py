#!/usr/bin/env python3
"""Prepare fixed SkillOpt splits from RefPath or a generic ROI manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFPATH_INPUT = (
    ROOT.parent / "intern_dataset" / "refpath" / "refpath.jsonl"
)
SAFE_ID = re.compile(r"[A-Za-z0-9._-]+")
SPLITS = ("train", "val", "test")
ALLOWED_CONTEXT_KEYS = {
    "image_type",
    "stain",
    "magnification_or_mpp",
    "organ_or_site",
    "roi_label",
    "roi_coordinates",
    "scanner",
    "image_dimensions",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"{path}:{line_number} must contain one JSON object."
                    )
                rows.append(row)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("items")
        rows = payload
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(
            "Input must be a JSON array, an object with `items`, or JSONL objects."
        )
    if not rows:
        raise ValueError(f"Input manifest is empty: {path}")
    return rows


def resolve_source_image(value: str, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Source image does not exist: {path}")
    return path


def resolve_first_existing(
    row: dict[str, Any],
    keys: tuple[str, ...],
    manifest_dir: Path,
    *,
    label: str,
) -> Path:
    attempted: list[Path] = []
    for key in keys:
        value = str(row.get(key) or "").strip()
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = manifest_dir / path
        path = path.resolve()
        attempted.append(path)
        if path.is_file():
            return path
    attempted_text = ", ".join(str(path) for path in attempted) or "(no path supplied)"
    raise FileNotFoundError(f"{label} does not exist; attempted: {attempted_text}")


def bbox_to_xyxy(
    bbox: Any,
    *,
    bbox_format: str,
    normalized: bool,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    if isinstance(bbox, dict):
        if {"x1", "y1", "x2", "y2"}.issubset(bbox):
            values = [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]]
            bbox_format = "xyxy"
        elif {"x", "y", "width", "height"}.issubset(bbox):
            values = [bbox["x"], bbox["y"], bbox["width"], bbox["height"]]
            bbox_format = "xywh"
        else:
            raise ValueError("bbox object must use x1/y1/x2/y2 or x/y/width/height.")
    elif isinstance(bbox, list) and len(bbox) == 4:
        values = bbox
    else:
        raise ValueError("bbox must be a four-number array or coordinate object.")

    try:
        x1, y1, third, fourth = (float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox contains a non-numeric coordinate: {values}") from exc

    bbox_format = str(bbox_format or "xyxy").lower()
    if bbox_format == "xywh":
        x2, y2 = x1 + third, y1 + fourth
    elif bbox_format == "xyxy":
        x2, y2 = third, fourth
    else:
        raise ValueError("bbox_format must be `xyxy` or `xywh`.")

    if normalized:
        x1, x2 = x1 * image_width, x2 * image_width
        y1, y2 = y1 * image_height, y2 * image_height

    x1 = max(0, min(image_width, round(x1)))
    y1 = max(0, min(image_height, round(y1)))
    x2 = max(0, min(image_width, round(x2)))
    y2 = max(0, min(image_height, round(y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"bbox becomes empty after clamping: {(x1, y1, x2, y2)} "
            f"for image size {(image_width, image_height)}"
        )
    return x1, y1, x2, y2


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def normalize_description(value: Any) -> str:
    if isinstance(value, str):
        parts = [value.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(part).strip() for part in value]
    else:
        parts = []
    return "\n".join(part for part in parts if part)


def stable_refpath_id(row: dict[str, Any]) -> str:
    identity = {
        "aug_bbox_id": row.get("aug_bbox_id"),
        "source_image_id": row.get("source_image_id"),
        "image_id": row.get("image_id"),
        "bbox_id": row.get("bbox_id"),
        "bbox": row.get("bbox"),
        "augmentation_index": row.get("augmentation_index"),
        "crop_image": row.get("crop_image"),
    }
    encoded = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"refpath_{hashlib.sha256(encoded).hexdigest()[:24]}"


def split_for_group(
    group_key: str,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> str:
    digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).digest()
    position = int.from_bytes(digest[:8], "big") / float(2**64)
    if position < train_ratio:
        return "train"
    if position < train_ratio + val_ratio:
        return "val"
    return "test"


def detect_input_format(rows: list[dict[str, Any]], requested: str) -> str:
    if requested != "auto":
        return requested
    first = rows[0]
    if "crop_image" in first and "expression" in first:
        return "refpath"
    return "generic"


def prepare_refpath_rows(
    rows: list[dict[str, Any]],
    *,
    input_path: Path,
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
    split_seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    prepared: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    seen_ids: set[str] = set()
    group_splits: dict[str, str] = {}

    for line_number, row in enumerate(rows, 1):
        item_id = stable_refpath_id(row)
        if item_id in seen_ids:
            raise ValueError(
                f"RefPath line {line_number}: duplicate stable record identity {item_id}"
            )
        seen_ids.add(item_id)

        description = normalize_description(row.get("expression"))
        if not description:
            raise ValueError(
                f"RefPath line {line_number}: `expression` is required for Teacher."
            )
        try:
            width = int(row["width"])
            height = int(row["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"RefPath line {line_number}: integer width/height are required."
            ) from exc
        xyxy = bbox_to_xyxy(
            row.get("bbox"),
            bbox_format="xyxy",
            normalized=False,
            image_width=width,
            image_height=height,
        )
        crop_path = resolve_first_existing(
            row,
            ("crop_image",),
            input_path.parent,
            label=f"RefPath line {line_number} crop image",
        )
        source_path = resolve_first_existing(
            row,
            ("image", "source_image"),
            input_path.parent,
            label=f"RefPath line {line_number} source image",
        )

        explicit_split = str(row.get("split") or "").strip().lower()
        group_key = str(
            row.get("source_image_id")
            or row.get("image_id")
            or source_path.name
        )
        if explicit_split:
            if explicit_split not in SPLITS:
                raise ValueError(
                    f"RefPath line {line_number}: invalid split {explicit_split!r}"
                )
            split = explicit_split
        else:
            split = split_for_group(
                group_key,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=split_seed,
            )
        previous_split = group_splits.setdefault(group_key, split)
        if previous_split != split:
            raise ValueError(
                f"RefPath source group {group_key!r} crosses {previous_split}/{split}."
            )

        split_dir = output_root / split
        crop_relative = relative_path(crop_path, split_dir)
        source_relative = relative_path(source_path, split_dir)
        context = {
            "image_type": "cropped ROI",
            "roi_label": str(row.get("aug_bbox_id") or item_id),
            "roi_coordinates": {
                "format": "xyxy",
                "x1": xyxy[0],
                "y1": xyxy[1],
                "x2": xyxy[2],
                "y2": xyxy[3],
            },
            "image_dimensions": {
                "width": xyxy[2] - xyxy[0],
                "height": xyxy[3] - xyxy[1],
            },
        }
        item = {
            "id": item_id,
            # Both Teacher and Student consume this exact RefPath crop.
            "image_paths": [crop_relative],
            "reference_output_path": f"../references/{item_id}.json",
            # Used only by the frozen Teacher; dataloader deliberately drops it.
            "teacher_description": description,
            "context": context,
            "task_type": "pathology_morphology",
            "refpath_source": {
                "manifest": str(input_path),
                "line_number": line_number,
                "source_image_id": row.get("source_image_id"),
                "image_id": row.get("image_id"),
                "aug_bbox_id": row.get("aug_bbox_id"),
                "bbox_id": row.get("bbox_id"),
                "augmentation": row.get("augmentation"),
                "augmentation_index": row.get("augmentation_index"),
                "source_image": source_relative,
                "crop_image": crop_relative,
            },
        }
        prepared[split].append(item)

    metadata = {
        "version": 2,
        "input_format": "refpath",
        "input_manifest": str(input_path),
        "input_sha256": sha256(input_path),
        "input_rows": len(rows),
        "bbox_source": "refpath_jsonl_no_yolo",
        "image_materialization": "external_paths_only_no_duplicate_copy",
        "teacher_input": "crop_image + expression",
        "student_input": "same crop_image without expression",
        "split_policy": {
            "type": "sha256_group",
            "group_key": "source_image_id",
            "seed": split_seed,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(1.0 - train_ratio - val_ratio, 10),
            "leakage_control": "all bbox/augmentations from one source stay in one split",
        },
        "source_group_count": len(group_splits),
    }
    return prepared, metadata


def prepare_generic_rows(
    rows: list[dict[str, Any]],
    *,
    input_path: Path,
    output_root: Path,
    overwrite: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from PIL import Image

    prepared: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    images_dir = output_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for index, row in enumerate(rows, 1):
        item_id = str(row.get("id") or "").strip()
        if not SAFE_ID.fullmatch(item_id):
            raise ValueError(
                f"Row {index}: id must contain only letters, numbers, `.`, `_`, or `-`: {item_id!r}"
            )
        if item_id in seen_ids:
            raise ValueError(f"Row {index}: duplicate id {item_id!r}")
        seen_ids.add(item_id)

        split = str(row.get("split") or "").strip().lower()
        if split not in SPLITS:
            raise ValueError(f"Row {index}: split must be one of {SPLITS}, got {split!r}")
        description = str(row.get("description") or "").strip()
        if not description:
            raise ValueError(f"Row {index}: `description` is required for Teacher.")

        source_image = resolve_source_image(
            str(row.get("image_path") or ""),
            input_path.parent,
        )
        with Image.open(source_image) as image:
            image.load()
            width, height = image.size
            xyxy = bbox_to_xyxy(
                row.get("bbox"),
                bbox_format=str(row.get("bbox_format") or "xyxy"),
                normalized=bool(row.get("bbox_normalized", False)),
                image_width=width,
                image_height=height,
            )
            roi = image.crop(xyxy).convert("RGB")
            roi_path = images_dir / f"{item_id}.png"
            if roi_path.exists() and not overwrite:
                raise FileExistsError(f"ROI already exists; use --overwrite: {roi_path}")
            roi.save(roi_path, format="PNG")

        supplied_context = row.get("context") or {}
        if not isinstance(supplied_context, dict):
            raise ValueError(f"Row {index}: context must be an object.")
        context = {
            key: supplied_context[key]
            for key in ALLOWED_CONTEXT_KEYS
            if key in supplied_context
        }
        context.setdefault("image_type", "ROI")
        context.setdefault("roi_label", item_id)
        context["roi_coordinates"] = {
            "format": "xyxy",
            "x1": xyxy[0],
            "y1": xyxy[1],
            "x2": xyxy[2],
            "y2": xyxy[3],
        }
        context["image_dimensions"] = {
            "width": xyxy[2] - xyxy[0],
            "height": xyxy[3] - xyxy[1],
        }
        prepared[split].append(
            {
                "id": item_id,
                "image_paths": [f"../images/{item_id}.png"],
                "reference_output_path": f"../references/{item_id}.json",
                "teacher_description": description,
                "context": context,
                "task_type": str(row.get("task_type") or "pathology_morphology"),
            }
        )
        records.append(
            {
                "id": item_id,
                "split": split,
                "source_image": str(source_image),
                "source_sha256": sha256(source_image),
                "roi_image": str(roi_path.relative_to(output_root)),
                "roi_sha256": sha256(roi_path),
                "bbox_xyxy": list(xyxy),
                "source_image_dimensions": {"width": width, "height": height},
            }
        )

    return prepared, {
        "version": 2,
        "input_format": "generic",
        "input_manifest": str(input_path),
        "input_sha256": sha256(input_path),
        "bbox_source": "external_input_no_yolo",
        "image_materialization": "cropped_png_copy",
        "items": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare SkillOpt splits. By default it reads RefPath refpath.jsonl: "
            "Teacher receives crop_image + expression; Student receives the same crop only."
        )
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_REFPATH_INPUT),
        help="RefPath or generic JSON/JSONL manifest.",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "refpath", "generic"],
        default="auto",
    )
    parser.add_argument(
        "--output-root",
        default="data/pathology_morphology",
        help="Destination containing train/val/test and references.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="RefPath source-group train ratio (default: 0.8).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="RefPath source-group validation ratio (default: 0.1).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=2026,
        help="Stable RefPath source-group split seed.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N rows for a development check (0 = all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of generated manifests (and generic-mode crops).",
    )
    args = parser.parse_args()

    if not (0 < args.train_ratio < 1):
        raise ValueError("--train-ratio must be between 0 and 1.")
    if not (0 < args.val_ratio < 1):
        raise ValueError("--val-ratio must be between 0 and 1.")
    if args.train_ratio + args.val_ratio >= 1:
        raise ValueError("--train-ratio + --val-ratio must be less than 1.")

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input manifest does not exist: {input_path}")
    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()

    output_manifests = [output_root / split / "items.json" for split in SPLITS]
    if not args.overwrite:
        existing = [path for path in output_manifests if path.exists()]
        if existing:
            print(
                "Refusing to replace existing split manifests without --overwrite:",
                file=sys.stderr,
            )
            for path in existing:
                print(f"- {path}", file=sys.stderr)
            return 1

    rows = load_rows(input_path)
    if args.limit > 0:
        rows = rows[: args.limit]
    input_format = detect_input_format(rows, args.input_format)
    if input_format == "refpath":
        prepared, metadata = prepare_refpath_rows(
            rows,
            input_path=input_path,
            output_root=output_root,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            split_seed=args.split_seed,
        )
    else:
        prepared, metadata = prepare_generic_rows(
            rows,
            input_path=input_path,
            output_root=output_root,
            overwrite=args.overwrite,
        )

    empty_splits = [split for split, items in prepared.items() if not items]
    if empty_splits:
        raise ValueError(
            f"Every fixed split must contain at least one item; empty: {empty_splits}. "
            "Increase --limit or adjust RefPath split ratios."
        )
    (output_root / "references").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        prepared[split].sort(key=lambda item: item["id"])
        atomic_json(output_root / split / "items.json", prepared[split])
    metadata["split_counts"] = {
        split: len(prepared[split]) for split in SPLITS
    }
    atomic_json(output_root / "dataset_preparation_manifest.json", metadata)

    print("PATHOLOGY DATASET PREPARATION: PASSED")
    print(f"- Input format: {input_format}")
    print(f"- Input: {input_path}")
    print(f"- Output root: {output_root}")
    print(f"- Split counts: {metadata['split_counts']}")
    if input_format == "refpath":
        print("- Teacher input: RefPath crop_image + expression")
        print("- Student input: same RefPath crop_image; expression is removed")
        print("- Crop files are referenced in place; no duplicate image copies were made")
    else:
        print("- Student input: cropped ROI + fixed controls + candidate Skill")
        print("- Teacher-only input retained: description")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
