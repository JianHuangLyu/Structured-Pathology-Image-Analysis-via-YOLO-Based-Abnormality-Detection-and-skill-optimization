#!/usr/bin/env python3
"""Evaluate one optimized Student Prompt or Skill on a fixed split."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLIT_MAP = {
    "train": "train",
    "val": "valid_seen",
    "test": "valid_unseen",
    "all": "all",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate",
        "--skill",
        dest="candidate",
        required=True,
        help="Optimized Prompt.md or Skill .md produced by SkillOpt.",
    )
    parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
    )
    parser.add_argument(
        "--target-component",
        choices=["skill", "prompt"],
        default="skill",
    )
    parser.add_argument("--split", choices=tuple(SPLIT_MAP), default="test")
    parser.add_argument("--config", default="configs/pathology_morphology/default.yaml")
    parser.add_argument(
        "--project-root",
        default="vlm_inputs/student",
        help="Student Prompt/Skills working copy used to compose runtime context.",
    )
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
    )
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).expanduser()
    if not project_root.is_absolute():
        project_root = ROOT / project_root
    project_root = project_root.resolve()

    if not args.skip_validation:
        checks = (
            [
                sys.executable,
                "Tools/manage_vlm_inputs.py",
                "validate",
            ],
            [
                sys.executable,
                "Tools/validate_teacher_freeze.py",
            ],
            [
                sys.executable,
                "Tools/validate_pathology_dataset.py",
                "--target-skill",
                args.target_skill,
                "--target-component",
                args.target_component,
                "--project-root",
                str(project_root),
            ],
        )
        for command in checks:
            if subprocess.run(command, cwd=ROOT).returncode != 0:
                return 1

    initial_component = (
        str(project_root / "Prompt" / "Prompt.md")
        if args.target_component == "prompt"
        else str(project_root / "Skills" / args.target_skill)
    )
    overrides = [
        f"env.target_skill_filename={args.target_skill}",
        f"env.target_component={args.target_component}",
        f"env.project_root={project_root}",
        f"env.skill_init={initial_component}",
        f"env.out_root={args.output_dir}",
        *args.set,
    ]
    command = [
        sys.executable,
        "scripts/eval_only.py",
        "--config",
        args.config,
        "--skill",
        args.candidate,
        "--split",
        SPLIT_MAP[args.split],
        "--cfg-options",
        *overrides,
    ]
    print("Command:", " ".join(command))
    if args.print_command:
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
