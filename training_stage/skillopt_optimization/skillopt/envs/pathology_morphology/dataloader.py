from __future__ import annotations

import json
import re
from pathlib import Path

from skillopt.datasets.base import SplitDataLoader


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


def _load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_path(value: str, base: Path) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def _normalize_item(raw: dict, base: Path) -> dict:
    item_id = str(raw.get("id") or "").strip()
    if not item_id:
        raise ValueError("Every pathology item requires a non-empty string id.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", item_id):
        raise ValueError(f"Item id {item_id!r} is not filesystem-safe.")

    image_values = raw.get("image_paths")
    if image_values is None:
        image_values = [raw.get("image_path")] if raw.get("image_path") else []
    if not isinstance(image_values, list) or not image_values:
        raise ValueError(f"Item {item_id!r} requires image_path or image_paths.")
    image_paths = [_resolve_path(str(value), base) for value in image_values if str(value).strip()]
    if not image_paths:
        raise ValueError(f"Item {item_id!r} has no usable image path.")

    reference = raw.get("reference_output")
    reference_path = str(raw.get("reference_output_path") or "").strip()
    if reference is None and reference_path:
        reference = _load_json(Path(_resolve_path(reference_path, base)))
    if not isinstance(reference, dict):
        raise ValueError(
            f"Item {item_id!r} requires reference_output as an object or reference_output_path."
        )

    supplied_context = raw.get("context") or {}
    if not isinstance(supplied_context, dict):
        raise ValueError(f"Item {item_id!r} context must be an object.")
    context = {
        key: supplied_context[key]
        for key in ALLOWED_CONTEXT_KEYS
        if key in supplied_context
    }

    return {
        "id": item_id,
        "image_paths": image_paths,
        "image_path": image_paths[0],
        "reference_output": reference,
        "context": context,
        "task_type": str(raw.get("task_type") or "pathology_morphology"),
        "task_description": str(
            raw.get("task_description")
            or "Produce structured, non-diagnostic morphology observations from the provided pathology image or ROI."
        ),
    }


class PathologyMorphologyDataLoader(SplitDataLoader):
    """Load train/val/test pathology items from items.json or items.jsonl."""

    def load_split_items(self, split_path: str) -> list[dict]:
        split_dir = Path(split_path)
        json_path = split_dir / "items.json"
        jsonl_path = split_dir / "items.jsonl"

        if json_path.exists():
            payload = _load_json(json_path)
            if isinstance(payload, dict):
                payload = payload.get("items")
            if not isinstance(payload, list):
                raise ValueError(f"{json_path} must contain an array or an object with an items array.")
            return [_normalize_item(row, split_dir) for row in payload]

        if jsonl_path.exists():
            rows = []
            with jsonl_path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL at {jsonl_path}:{line_number}: {exc}") from exc
            return [_normalize_item(row, split_dir) for row in rows]

        raise FileNotFoundError(
            f"No items.json or items.jsonl found in {split_dir}. "
            "Run `python run.py prepare` to materialize RefPath split manifests."
        )
