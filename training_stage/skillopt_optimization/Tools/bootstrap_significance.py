#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for baseline vs final test rollouts.

Both rollout files must score the same fixed test split. Items are aligned by
``id`` and resampled jointly, so each interval reflects the paired difference
(final - baseline) for one Student x component cell.

Example::

    python Tools/bootstrap_significance.py \
        outputs/vlm_ablation/one_week/seed_2026/gemma4_31b/prompt/seed_2026
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


METRICS = {
    "soft": lambda row: float(row.get("soft") or 0.0),
    "schema_validity": lambda row: component(row, "schema_validity"),
    "field_value_similarity": lambda row: component(row, "field_value_similarity"),
    "prohibited_output": lambda row: 1.0 - component(row, "prohibited_output_avoidance"),
}


def component(row: dict[str, Any], name: str) -> float:
    return float((row.get("component_scores") or {}).get(name) or 0.0)


def load_scores(path: Path) -> dict[str, list[float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of rollouts: {path}")
    scores = {str(row["id"]): [metric(row) for metric in METRICS.values()] for row in rows}
    del rows
    gc.collect()
    return scores


def paired_bootstrap(
    baseline: np.ndarray,
    final: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    diff = final - baseline
    rng = np.random.default_rng(seed)
    n = diff.shape[0]
    means = np.empty(n_boot)
    for start in range(0, n_boot, 500):
        stop = min(start + 500, n_boot)
        indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = diff[indices].mean(axis=1)
    observed = float(diff.mean())
    # Two-sided bootstrap p-value: how often the resampled mean falls on the
    # other side of zero from the observed difference.
    tail = np.mean(means <= 0.0) if observed > 0 else np.mean(means >= 0.0)
    return {
        "baseline_mean": float(baseline.mean()),
        "final_mean": float(final.mean()),
        "delta": observed,
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "p_value": float(min(1.0, 2.0 * tail)),
    }


def analyse(cell_dir: Path, n_boot: int, seed: int) -> dict[str, Any]:
    baseline = load_scores(cell_dir / "baseline_test" / "rollouts.json")
    final = load_scores(cell_dir / "final_test" / "rollouts.json")
    shared = sorted(set(baseline) & set(final))
    if not shared:
        raise ValueError(f"No shared item ids between baseline and final: {cell_dir}")
    base_matrix = np.array([baseline[item] for item in shared])
    final_matrix = np.array([final[item] for item in shared])
    return {
        "cell": str(cell_dir),
        "n_items": len(shared),
        "n_boot": n_boot,
        "seed": seed,
        "metrics": {
            name: paired_bootstrap(base_matrix[:, index], final_matrix[:, index], n_boot, seed)
            for index, name in enumerate(METRICS)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "cells",
        nargs="+",
        type=Path,
        help="Cell directories containing baseline_test/ and final_test/.",
    )
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    results = []
    try:
        for cell in args.cells:
            result = analyse(cell, args.n_boot, args.seed)
            results.append(result)
            print(f"\n{cell} (n={result['n_items']}, bootstrap={args.n_boot})")
            for name, stats in result["metrics"].items():
                print(
                    f"  {name:<24} {stats['baseline_mean']:.4f} -> {stats['final_mean']:.4f}  "
                    f"delta={stats['delta']:+.4f}  "
                    f"95% CI [{stats['ci95_low']:+.4f}, {stats['ci95_high']:+.4f}]  "
                    f"p={stats['p_value']:.4f}"
                )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"BOOTSTRAP FAILED: {exc}", file=sys.stderr)
        return 2

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
