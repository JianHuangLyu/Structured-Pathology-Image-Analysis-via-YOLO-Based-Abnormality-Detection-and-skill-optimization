#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare RefPath JSONL as a series-grouped, leakage-safe Ultralytics YOLO dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

from PIL import Image
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    exclusive_lock,
    file_signature,
    load_yaml,
    safe_link_or_copy,
    sanitize_name,
    stable_hash,
    utc_timestamp,
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS images (
    uid TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    source_image_id TEXT NOT NULL,
    source_path TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    split TEXT NOT NULL,
    output_name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS boxes (
    image_uid TEXT NOT NULL,
    bbox_hash TEXT NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    PRIMARY KEY (image_uid, bbox_hash),
    FOREIGN KEY (image_uid) REFERENCES images(uid)
);
CREATE INDEX IF NOT EXISTS idx_images_split ON images(split);
CREATE INDEX IF NOT EXISTS idx_boxes_image_uid ON boxes(image_uid);
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RefPath only for YOLO detection.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--force-new", action="store_true")
    parser.add_argument("--print-path-only", action="store_true")
    return parser.parse_args()


def resolve_config(config_path: Path) -> Dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    cfg = load_yaml(config_path)
    cfg["_config_path"] = str(config_path)
    # Resolve relative paths robustly from: launch directory, config folder,
    # then the config folder's parent. This supports extracting this framework
    # beside NCHC_Summer_Intern_Proj or launching it from their common parent.
    bases = [Path.cwd().resolve(), config_path.parent, config_path.parent.parent]

    def resolve_relative(value: Any, require_exists: bool) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path.resolve()
        candidates = [(base / path).resolve() for base in bases]
        if require_exists:
            for candidate in candidates:
                if candidate.exists():
                    return candidate
        else:
            for candidate in candidates:
                if candidate.parent.exists():
                    return candidate
        return candidates[0]

    project = cfg.setdefault("project", {})
    for key in ("prepared_root", "output_root"):
        project[key] = str(resolve_relative(project[key], require_exists=False))

    datasets = cfg.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("config.yaml must contain a non-empty datasets list.")

    # RefPath-only mode: ignore every other dataset even when old config files
    # still contain PathGen or additional sources.
    refpath_items = []
    for item in datasets:
        if not isinstance(item, dict):
            raise ValueError("Each datasets entry must be a mapping.")
        name = sanitize_name(str(item.get("name", "")))
        if name.casefold() == "refpath":
            copied = dict(item)
            copied["name"] = "refpath"
            refpath_items.append(copied)

    if not refpath_items:
        raise ValueError("No RefPath dataset entry was found in config.yaml.")
    if len(refpath_items) > 1:
        raise ValueError("config.yaml contains more than one RefPath dataset entry.")

    cfg["datasets"] = refpath_items
    item = refpath_items[0]

    root = resolve_relative(item["root"], require_exists=True)
    if not root.is_dir():
        raise FileNotFoundError(f"RefPath root directory not found: {root}")
    item["root"] = str(root)

    annotations = Path(item["annotations"]).expanduser()
    if not annotations.is_absolute():
        annotations = root / annotations
    annotations = annotations.resolve()
    if not annotations.is_file():
        raise FileNotFoundError(f"RefPath annotation JSONL not found: {annotations}")
    item["annotations"] = str(annotations)

    logging.info("RefPath root: %s", root)
    logging.info("RefPath annotations: %s", annotations)

    split = cfg.setdefault("split", {})
    ratios = [float(split[k]) for k in ("train", "val", "test")]
    if any(r < 0 for r in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
        raise ValueError("split.train + split.val + split.test must equal 1.0.")

    mode = cfg.setdefault("dataset_build", {}).get("link_mode", "symlink")
    if mode not in {"symlink", "hardlink", "copy"}:
        raise ValueError("dataset_build.link_mode must be symlink, hardlink, or copy.")
    return cfg


def dataset_fingerprint(cfg: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    signatures = []
    for dataset in cfg["datasets"]:
        path = Path(dataset["annotations"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing annotation JSONL: {path}")
        signatures.append(
            {
                "name": dataset["name"],
                "root": dataset["root"],
                "annotations": file_signature(path),
                "default_width": dataset.get("default_width"),
                "default_height": dataset.get("default_height"),
            }
        )
    payload = {
        "datasets": signatures,
        "split": cfg["split"],
        "seed": cfg["project"].get("seed", 42),
        "class_name": cfg["dataset_build"].get("class_name", "abnormal_region"),
        "format_version": 4,
        "split_grouping": "refpath_series_id_v1",
    }
    return stable_hash(payload, 16), payload


def choose_dataset_dir(cfg: Mapping[str, Any], fingerprint: str, force_new: bool) -> Path:
    parent = Path(cfg["project"]["prepared_root"])
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / f"abnormal_region_{fingerprint}"
    if not force_new:
        return candidate
    forced = parent / f"abnormal_region_{fingerprint}_{utc_timestamp()}"
    counter = 1
    while forced.exists():
        forced = parent / f"abnormal_region_{fingerprint}_{utc_timestamp()}_{counter:02d}"
        counter += 1
    return forced


def deterministic_split(
    image_uid: str,
    source_name: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> str:
    token = f"{seed}|{source_name}|{image_uid}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big") / 2**64
    if value < train_ratio:
        return "train"
    if value < train_ratio + val_ratio:
        return "val"
    return "test"


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8-sig") as fp:
        for line_number, raw in enumerate(fp, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each line must be a JSON object.")
            yield line_number, record


def resolve_image_path(
    dataset_root: Path,
    annotation_dir: Path,
    image_value: Any,
    image_id: Any = None,
) -> Path:
    """Resolve a RefPath image using safe, deterministic candidate paths.

    RefPath records commonly store paths such as ``image/roi/8006.jpg``.
    This function first uses that path exactly relative to the configured root,
    then tries the JSONL directory and a few common RefPath layouts. It does
    not recursively glob the dataset, avoiding accidental matches when duplicate
    filenames exist.
    """
    value = str(image_value or "").strip().replace("\\", "/")
    if not value:
        raise ValueError("Missing image field.")

    raw_path = Path(value).expanduser()
    filename = Path(str(image_id or raw_path.name)).name
    candidates = []

    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        candidates.extend(
            [
                dataset_root / raw_path,
                annotation_dir / raw_path,
            ]
        )

        # Handle records that redundantly start with the dataset directory name,
        # e.g. root=/data/refpath and image=refpath/image/roi/8006.jpg.
        parts = raw_path.parts
        if parts and parts[0].casefold() == dataset_root.name.casefold():
            stripped = Path(*parts[1:])
            candidates.extend([dataset_root / stripped, annotation_dir / stripped])

        # Common RefPath image layouts.
        for base in (dataset_root, annotation_dir):
            candidates.extend(
                [
                    base / filename,
                    base / "roi" / filename,
                    base / "images" / filename,
                    base / "image" / "roi" / filename,
                    base / "image" / "roi_augmented" / filename,
                ]
            )

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        token = str(resolved)
        if token not in seen:
            seen.add(token)
            unique_candidates.append(resolved)

    for candidate in unique_candidates:
        if candidate.is_file():
            return candidate

    attempted = "\n  - ".join(str(path) for path in unique_candidates)
    raise FileNotFoundError(
        f"Image not found for image={value!r}, image_id={image_id!r}. "
        f"Tried:\n  - {attempted}"
    )


def read_dimensions(
    record: Mapping[str, Any],
    image_path: Path,
    default_width: Optional[int],
    default_height: Optional[int],
) -> Tuple[int, int]:
    width = record.get("width", default_width)
    height = record.get("height", default_height)
    try:
        width_i = int(width) if width is not None else 0
        height_i = int(height) if height is not None else 0
    except (TypeError, ValueError):
        width_i = height_i = 0
    if width_i > 0 and height_i > 0:
        return width_i, height_i
    with Image.open(image_path) as image:
        return int(image.width), int(image.height)


def normalize_bbox(value: Any, width: int, height: int) -> Tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"bbox must be [x_min,y_min,x_max,y_max], got {value!r}")
    try:
        x1, y1, x2, y2 = map(float, value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox contains non-numeric values: {value!r}") from exc
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox becomes empty after clipping: {value!r}, image={width}x{height}")
    return x1, y1, x2, y2


def make_image_uid(source_name: str, image_path: Path) -> str:
    """Return a unique ID for one physical image file."""
    return hashlib.sha256(f"{source_name}|{image_path}".encode("utf-8")).hexdigest()


def normalize_series_id(image_id: str) -> str:
    """Return the original-image series ID used for leakage-safe splitting.

    RefPath augmentation naming used by this project is:

        8006.jpg   = original
        8006-1.jpg = horizontal flip
        8006-2.jpg = vertical flip
        8006-3.jpg = horizontal + vertical flip

    All four names therefore normalize to ``8006``. Only a final ``-1``,
    ``-2`` or ``-3`` is removed; hyphens elsewhere in the filename remain.
    """
    stem = Path(str(image_id).strip()).stem
    if not stem:
        raise ValueError(f"Cannot derive series ID from image_id={image_id!r}")
    return re.sub(r"-(?:1|2|3)$", "", stem)


def series_id_from_record(record: Mapping[str, Any], source_image_id: str) -> str:
    """Resolve a series ID, preferring an explicit field when available."""
    explicit = (
        record.get("series_id")
        or record.get("original_image_id")
        or record.get("parent_image_id")
    )
    return normalize_series_id(str(explicit or source_image_id))


def make_split_group_uid(source_name: str, series_id: str) -> str:
    """Return the group hash used exclusively for train/val/test assignment."""
    token = f"{source_name}|series|{series_id}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def make_output_name(source_name: str, source_image_id: str, image_path: Path, image_uid: str) -> str:
    suffix = image_path.suffix.lower() or Path(source_image_id).suffix.lower() or ".jpg"
    stem = sanitize_name(Path(source_image_id).stem or image_path.stem, max_length=100)
    return f"{source_name}__{image_uid[:12]}__{stem}{suffix}"


def ingest_annotations(conn: sqlite3.Connection, cfg: Mapping[str, Any], failed_fp) -> Dict[str, Any]:
    build_cfg = cfg["dataset_build"]
    validate_files = bool(build_cfg.get("validate_image_files", True))
    commit_every = int(build_cfg.get("commit_every", 5000))
    fail_fast_after = int(build_cfg.get("fail_fast_after", 50))
    seed = int(cfg["project"].get("seed", 42))
    train_ratio = float(cfg["split"]["train"])
    val_ratio = float(cfg["split"]["val"])
    stats = {
        "records_read": 0,
        "images_inserted": 0,
        "boxes_inserted": 0,
        "duplicates_ignored": 0,
        "records_failed": 0,
    }

    for dataset in cfg["datasets"]:
        source_name = dataset["name"]
        root = Path(dataset["root"])
        annotation_path = Path(dataset["annotations"])
        default_width = dataset.get("default_width")
        default_height = dataset.get("default_height")
        logging.info("Ingesting RefPath from root=%s annotations=%s", root, annotation_path)
        progress = tqdm(iter_jsonl(annotation_path), desc=f"Ingest {source_name}", unit="records", dynamic_ncols=True)

        for line_number, record in progress:
            stats["records_read"] += 1
            try:
                image_path = resolve_image_path(
                    root,
                    annotation_path.parent,
                    record.get("image"),
                    record.get("image_id"),
                )
                if validate_files and not image_path.is_file():
                    raise FileNotFoundError(f"Image not found: {image_path}")
                width, height = read_dimensions(record, image_path, default_width, default_height)
                x1, y1, x2, y2 = normalize_bbox(record.get("bbox"), width, height)
                source_image_id = str(record.get("image_id") or image_path.name).strip()

                # Keep physical-image identity separate from split-group identity.
                # image_uid distinguishes 8006.jpg from 8006-1.jpg, while group_uid
                # intentionally maps both to the same series so augmented variants
                # can never cross train/val/test boundaries.
                image_uid = make_image_uid(source_name, image_path)
                series_id = series_id_from_record(record, source_image_id)
                group_uid = make_split_group_uid(source_name, series_id)
                output_name = make_output_name(source_name, source_image_id, image_path, image_uid)
                split = deterministic_split(group_uid, source_name, seed, train_ratio, val_ratio)

                before = conn.total_changes
                conn.execute(
                    """
                    INSERT OR IGNORE INTO images
                    (uid, source_name, source_image_id, source_path, width, height, split, output_name)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (image_uid, source_name, source_image_id, str(image_path), width, height, split, output_name),
                )
                if conn.total_changes > before:
                    stats["images_inserted"] += 1

                bbox_token = f"{x1:.6f},{y1:.6f},{x2:.6f},{y2:.6f}"
                bbox_hash = hashlib.sha256(bbox_token.encode("utf-8")).hexdigest()
                before = conn.total_changes
                conn.execute(
                    "INSERT OR IGNORE INTO boxes (image_uid,bbox_hash,x1,y1,x2,y2) VALUES (?,?,?,?,?,?)",
                    (image_uid, bbox_hash, x1, y1, x2, y2),
                )
                if conn.total_changes > before:
                    stats["boxes_inserted"] += 1
                else:
                    stats["duplicates_ignored"] += 1
            except Exception as exc:
                stats["records_failed"] += 1
                failure = {
                    "source": source_name,
                    "annotation_file": str(annotation_path),
                    "line_number": line_number,
                    "image_id": record.get("image_id"),
                    "image": record.get("image"),
                    "bbox": record.get("bbox"),
                    "reason": str(exc),
                }
                failed_fp.write(json.dumps(failure, ensure_ascii=False) + "\n")

                # Surface the first failures immediately instead of hiding all
                # details until 20k records have been scanned.
                if stats["records_failed"] <= 3:
                    logging.error(
                        "RefPath record failed at line %s: %s",
                        line_number,
                        exc,
                    )

                # A completely wrong root/path should stop quickly.
                if (
                    fail_fast_after > 0
                    and stats["records_read"] >= fail_fast_after
                    and stats["images_inserted"] == 0
                ):
                    failed_fp.flush()
                    raise RuntimeError(
                        f"The first {stats['records_read']} RefPath records all failed. "
                        f"Check RefPath root/image paths. Latest error: {exc}"
                    ) from exc

            if stats["records_read"] % commit_every == 0:
                conn.commit()
                failed_fp.flush()
            progress.set_postfix(
                images=stats["images_inserted"],
                boxes=stats["boxes_inserted"],
                failed=stats["records_failed"],
                refresh=False,
            )
        conn.commit()
    return stats


def audit_series_splits(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Verify that no original/augmented image series crosses dataset splits."""
    series_splits: Dict[str, set[str]] = {}
    series_members: Dict[str, list[str]] = {}

    rows = conn.execute(
        "SELECT source_name,source_image_id,split FROM images ORDER BY source_name,source_image_id"
    )
    for source_name, source_image_id, split in rows:
        series_id = normalize_series_id(str(source_image_id))
        key = f"{source_name}|{series_id}"
        series_splits.setdefault(key, set()).add(str(split))
        series_members.setdefault(key, []).append(str(source_image_id))

    leaking = {
        key: {
            "splits": sorted(series_splits[key]),
            "members": sorted(series_members[key]),
        }
        for key in series_splits
        if len(series_splits[key]) > 1
    }
    if leaking:
        examples = list(leaking.items())[:5]
        raise RuntimeError(
            "Series-level data leakage detected after splitting. "
            f"Leaking series={len(leaking)}; examples={examples}"
        )

    split_series_counts = {"train": 0, "val": 0, "test": 0}
    for splits in series_splits.values():
        if not splits:
            continue
        split = next(iter(splits))
        split_series_counts[split] = split_series_counts.get(split, 0) + 1

    return {
        "status": "passed",
        "grouping_rule": "strip final -1/-2/-3 from image_id stem",
        "series_count": len(series_splits),
        "leaking_series_count": 0,
        "split_series_counts": split_series_counts,
    }


def yolo_label(bbox: Tuple[float, float, float, float], width: int, height: int) -> str:
    x1, y1, x2, y2 = bbox
    values = [
        ((x1 + x2) / 2.0) / width,
        ((y1 + y2) / 2.0) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    ]
    values = [min(max(v, 0.0), 1.0) for v in values]
    return "0 " + " ".join(f"{v:.8f}" for v in values)


def materialize_dataset(conn: sqlite3.Connection, dataset_dir: Path, link_mode: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "images_created": 0,
        "images_reused": 0,
        "labels_created": 0,
        "labels_reused": 0,
        "split_counts": {"train": 0, "val": 0, "test": 0},
        "box_counts": {"train": 0, "val": 0, "test": 0},
        "source_counts": {},
    }
    total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    rows = conn.execute(
        "SELECT uid,source_name,source_path,width,height,split,output_name FROM images ORDER BY uid"
    )
    progress = tqdm(rows, total=total, desc="Materialize YOLO dataset", unit="images", dynamic_ncols=True)

    for uid, source_name, source_path, width, height, split, output_name in progress:
        image_dest = dataset_dir / "images" / split / output_name
        label_dest = dataset_dir / "labels" / split / f"{Path(output_name).stem}.txt"
        action = safe_link_or_copy(Path(source_path), image_dest, link_mode)
        stats[f"images_{action}"] += 1

        box_rows = conn.execute(
            "SELECT x1,y1,x2,y2 FROM boxes WHERE image_uid=? ORDER BY bbox_hash", (uid,)
        ).fetchall()
        label_text = "\n".join(
            yolo_label(tuple(map(float, bbox)), int(width), int(height)) for bbox in box_rows
        )
        if label_text:
            label_text += "\n"

        if label_dest.exists():
            if label_dest.read_text(encoding="utf-8") != label_text:
                raise FileExistsError(f"Existing label differs; refusing overwrite: {label_dest}")
            stats["labels_reused"] += 1
        else:
            atomic_write_text(label_dest, label_text)
            stats["labels_created"] += 1

        stats["split_counts"][split] += 1
        stats["box_counts"][split] += len(box_rows)
        source_counts = stats["source_counts"].setdefault(source_name, {"train": 0, "val": 0, "test": 0})
        source_counts[split] += 1
        progress.set_postfix(**stats["split_counts"], refresh=False)
    return stats


def write_dataset_yaml(dataset_dir: Path, class_name: str) -> Path:
    yaml_path = dataset_dir / "dataset.yaml"
    content = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    if yaml_path.exists():
        if yaml_path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to replace differing YAML: {yaml_path}")
    else:
        atomic_write_text(yaml_path, content)
    return yaml_path


def prepare_from_config(config_path: Path, force_new: bool = False) -> Tuple[Path, Dict[str, Any]]:
    cfg = resolve_config(config_path)
    fingerprint, fingerprint_payload = dataset_fingerprint(cfg)
    dataset_dir = choose_dataset_dir(cfg, fingerprint, force_new)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    complete_path = dataset_dir / "PREPARED_COMPLETE.json"

    with exclusive_lock(dataset_dir / ".prepare.lock"):
        if complete_path.is_file():
            return dataset_dir, json.loads(complete_path.read_text(encoding="utf-8"))

        for split in ("train", "val", "test"):
            (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(dataset_dir / "manifest.sqlite3")
        try:
            conn.executescript(SCHEMA)
            failed_path = dataset_dir / "failed_records.jsonl"
            with failed_path.open("w", encoding="utf-8") as failed_fp:
                ingest_stats = ingest_annotations(conn, cfg, failed_fp)

            total_images = int(conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])
            total_boxes = int(conn.execute("SELECT COUNT(*) FROM boxes").fetchone()[0])
            ingest_stats["images_in_manifest"] = total_images
            ingest_stats["boxes_in_manifest"] = total_boxes
            if total_images == 0 or total_boxes == 0:
                first_reason = "unknown"
                if failed_path.is_file():
                    first_line = failed_path.open("r", encoding="utf-8").readline().strip()
                    if first_line:
                        try:
                            first_reason = str(json.loads(first_line).get("reason", first_line))
                        except json.JSONDecodeError:
                            first_reason = first_line
                raise RuntimeError(
                    "RefPath preparation produced zero usable images/boxes. "
                    f"First failure: {first_reason}. See {failed_path}"
                )

            leakage_audit = audit_series_splits(conn)
            logging.info(
                "Series split audit passed: series=%s train=%s val=%s test=%s",
                leakage_audit["series_count"],
                leakage_audit["split_series_counts"].get("train", 0),
                leakage_audit["split_series_counts"].get("val", 0),
                leakage_audit["split_series_counts"].get("test", 0),
            )

            materialize_stats = materialize_dataset(
                conn, dataset_dir, cfg["dataset_build"].get("link_mode", "symlink")
            )
        finally:
            conn.close()

        yaml_path = write_dataset_yaml(
            dataset_dir, cfg["dataset_build"].get("class_name", "abnormal_region")
        )
        metadata = {
            "status": "complete",
            "created_at_utc": utc_timestamp(),
            "dataset_fingerprint": fingerprint,
            "fingerprint_payload": fingerprint_payload,
            "dataset_dir": str(dataset_dir.resolve()),
            "dataset_yaml": str(yaml_path.resolve()),
            "ingest_stats_this_invocation": ingest_stats,
            "series_split_audit": leakage_audit,
            "materialize_stats": materialize_stats,
            "config_path": cfg["_config_path"],
        }
        atomic_write_json(complete_path, metadata)
        return dataset_dir, metadata


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    try:
        dataset_dir, metadata = prepare_from_config(args.config, args.force_new)
        print(dataset_dir if args.print_path_only else json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        logging.error("Dataset preparation interrupted.")
        return 130
    except Exception as exc:
        logging.exception("Dataset preparation failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())