#!/usr/bin/env python3
"""Safe wrapper for the Gemma4 student branch SkillOpt training."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target-skill",
        default="Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
        help="Filename from vlm_inputs/student/Skills/ when tuning a Skill.",
    )
    parser.add_argument(
        "--target-component",
        choices=["skill", "prompt"],
        default="skill",
        help="Tune one Student Skill or Student Prompt/Prompt.md.",
    )
    parser.add_argument(
        "--config",
        default="configs/pathology_morphology/default.yaml",
    )
    parser.add_argument(
        "--project-root",
        default="vlm_inputs/student",
        help="Student Prompt/Skills working copy used for this run.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Additional official SkillOpt config override; may be repeated.",
    )
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--skip-project-validation", action="store_true")
    parser.add_argument("--skip-freeze-validation", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()

    from skillopt.envs.pathology_morphology.project_context import ProjectContext

    student_root = Path(args.project_root).expanduser()
    if not student_root.is_absolute():
        student_root = ROOT / student_root
    student_root = student_root.resolve()
    project = ProjectContext(
        str(student_root),
        args.target_skill,
        target_component=args.target_component,
    )
    skill_init = (
        str(student_root / "Prompt" / "Prompt.md")
        if args.target_component == "prompt"
        else str(student_root / "Skills" / args.target_skill)
    )

    if not args.skip_project_validation:
        validations = (
            [sys.executable, "Tools/manage_vlm_inputs.py", "validate"],
            [
                sys.executable,
                str(ROOT.parent / "2026NCHC_Summer_Intern" / "Tools" / "validate_project.py"),
            ],
        )
        for validation in validations:
            if subprocess.run(validation, cwd=ROOT).returncode != 0:
                return 1

    if not args.skip_freeze_validation:
        freeze_validation = [
            sys.executable,
            "Tools/validate_teacher_freeze.py",
        ]
        if subprocess.run(freeze_validation, cwd=ROOT).returncode != 0:
            return 1

    if not args.skip_dataset_validation:
        validation = [
            sys.executable,
            "Tools/validate_pathology_dataset.py",
            "--target-skill",
            args.target_skill,
            "--target-component",
            args.target_component,
            "--project-root",
            str(student_root),
        ]
        if subprocess.run(validation, cwd=ROOT).returncode != 0:
            return 1

    overrides = [
        f"env.skill_init={skill_init}",
        f"env.target_skill_filename={args.target_skill}",
        f"env.target_component={args.target_component}",
        f"env.project_root={student_root}",
        *args.set,
    ]
    command = [
        sys.executable,
        "scripts/train.py",
        "--config",
        args.config,
        "--cfg-options",
        *overrides,
    ]
    print("Frozen Teacher branch: MedGemma1.5 references (read-only)")
    print("Student rollout branch: Hugging Face Gemma 4 31B + candidate component")
    print(f"Optimized Student component: {args.target_component}/{project.target_skill_name}")
    print(f"Scored output paths: {project.scoring_paths}")
    print("Command:", " ".join(command))
    if args.print_command:
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
