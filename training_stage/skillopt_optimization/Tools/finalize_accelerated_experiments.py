#!/usr/bin/env python3
"""Build aggregate summaries after independent skill/prompt shards finish."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from Tools.run_automatic_experiments import (
    DEFAULT_REGISTRY,
    ONE_WEEK_DEFAULT_MODELS,
    atomic_json,
    load_registry,
    resolve_path,
)
from Tools.run_vlm_ablation import summary_row, write_matrix_summary


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="one_week")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--output-root", default="")
    args = parser.parse_args()

    output_root = (
        resolve_path(args.output_root)
        if args.output_root
        else ROOT
        / "outputs"
        / "vlm_ablation"
        / args.profile
        / f"seed_{args.seed}"
    )
    teacher, models = load_registry(resolve_path(args.registry))
    by_key = {str(model["key"]): model for model in models}
    rows = []
    missing = []
    for key in ONE_WEEK_DEFAULT_MODELS:
        model = by_key[key]
        for component in ("skill", "prompt"):
            run_root = output_root / key / component / f"seed_{args.seed}"
            summary_path = run_root / "pipeline_summary.json"
            if not summary_path.is_file():
                missing.append(str(summary_path))
                continue
            rows.append(summary_row(model, component, run_root))

    if missing:
        print("Cannot finalize; pipeline summaries are missing:")
        for path in missing:
            print(f"- {path}")
        return 3

    write_matrix_summary(output_root, rows)
    finished_at = datetime.now(timezone.utc).isoformat()
    atomic_json(
        output_root / "automatic_summary.json",
        {
            "version": 1,
            "status": "completed",
            "profile": args.profile,
            "seed": args.seed,
            "teacher_model": teacher["model_id"],
            "student_models": list(ONE_WEEK_DEFAULT_MODELS),
            "components": ["skill", "prompt"],
            "execution_topology": "two component shards; two replicas per student cell",
            "finished_at_utc": finished_at,
            "matrix_summary_json": str(output_root / "ablation_summary.json"),
            "matrix_summary_csv": str(output_root / "ablation_summary.csv"),
        },
    )
    print(f"ACCELERATED EXPERIMENT FINALIZATION: PASSED ({len(rows)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
