#!/usr/bin/env python3
"""Send one real compact pathology minibatch to a running optimizer service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openai import OpenAI

from skillopt.envs.pathology_morphology.optimizer_context import (
    format_pathology_minibatch,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", required=True)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--model", default="google/medgemma-1.5-4b-it")
    parser.add_argument("--items", type=int, default=64)
    args = parser.parse_args()

    rollout_root = Path(args.rollout_root)
    rows = json.loads((rollout_root / "rollouts.json").read_text(encoding="utf-8"))
    rows = rows[: args.items]
    diagnostics = format_pathology_minibatch(rows)
    skill = Path(args.skill).read_text(encoding="utf-8")
    user = (
        f"## Current Skill\n{skill}\n\n"
        f"## Failed Trajectories ({len(rows)} total)\n{diagnostics}\n\n"
        'Return exactly {"ok":true}.'
    )
    response = OpenAI(base_url=args.base_url, api_key="dummy").chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": "Validate that this context is readable."},
            {"role": "user", "content": user},
        ],
        max_tokens=8192,
        temperature=0,
    )
    print(
        "OPTIMIZER CONTEXT PROBE: PASSED "
        f"(items={len(rows)}, chars={len(user)}, "
        f"finish_reason={response.choices[0].finish_reason})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
