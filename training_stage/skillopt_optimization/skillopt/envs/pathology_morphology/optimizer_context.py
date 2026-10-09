"""Compact pathology rollout diagnostics for the optimizer context."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any


MAX_ITEM_CHARS = 850
MAX_LIST_ITEMS = 2
MAX_VALUE_CHARS = 120


def _compact(value: Any, limit: int = MAX_VALUE_CHARS) -> str:
    text = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _value_at_path(value: Any, path: str) -> Any:
    current = value
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _leaf_diffs(
    prediction: Any,
    reference: Any,
    path: str,
) -> Iterator[tuple[str, Any, Any]]:
    if isinstance(prediction, dict) and isinstance(reference, dict):
        for key in sorted(set(prediction) | set(reference)):
            child_path = f"{path}.{key}" if path else key
            yield from _leaf_diffs(
                prediction.get(key),
                reference.get(key),
                child_path,
            )
        return
    if prediction != reference:
        yield path, prediction, reference


def format_pathology_item(item: dict[str, Any]) -> str:
    """Keep optimizer-relevant errors without repeating full report JSON."""
    lines = [
        f"id={item.get('id', '')} hard={item.get('hard', 0)} "
        f"soft={float(item.get('soft') or 0.0):.4f}",
    ]

    failure_tags = item.get("failure_tags") or []
    if failure_tags:
        lines.append(f"failure_tags={_compact(failure_tags, 180)}")
    component_scores = item.get("component_scores") or {}
    if component_scores:
        lines.append(f"component_scores={_compact(component_scores, 240)}")

    for label in (
        "schema_errors",
        "missing_scoring_paths",
        "prohibited_output_tags",
        "skill_contract_errors",
    ):
        values = item.get(label) or []
        if values:
            lines.append(
                f"{label}={_compact(list(values)[:MAX_LIST_ITEMS], 240)}"
            )

    prediction = item.get("student_output")
    reference = item.get("reference_output")
    remaining_diffs = MAX_LIST_ITEMS
    for scoring_path in item.get("scored_output_paths") or []:
        predicted_value = _value_at_path(prediction, str(scoring_path))
        reference_value = _value_at_path(reference, str(scoring_path))
        for leaf_path, predicted_leaf, reference_leaf in _leaf_diffs(
            predicted_value,
            reference_value,
            str(scoring_path),
        ):
            lines.append(
                f"mismatch {leaf_path}: predicted={_compact(predicted_leaf)} "
                f"reference={_compact(reference_leaf)}"
            )
            remaining_diffs -= 1
            if remaining_diffs == 0:
                break
        if remaining_diffs == 0:
            break

    text = "\n".join(lines)
    if len(text) <= MAX_ITEM_CHARS:
        return text
    return text[: MAX_ITEM_CHARS - 24] + "\n[diagnostic truncated]"


def format_pathology_minibatch(items: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(format_pathology_item(item) for item in items)
