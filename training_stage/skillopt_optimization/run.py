#!/usr/bin/env python3
"""Unified CLI for the NCHC pathology SkillOpt workflow."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "all": "Tools/run_automatic_experiments.py",
    "auto": "Tools/run_automatic_experiments.py",
    "ablation": "Tools/run_vlm_ablation.py",
    "completion": "Tools/check_automatic_completion.py",
    "pipeline": "Tools/run_full_pipeline.py",
    "prepare": "Tools/prepare_pathology_dataset.py",
    "gemma4": "Tools/gemma4_31b_hf.py",
    "vlm-inputs": "Tools/manage_vlm_inputs.py",
    "teacher": "Tools/generate_teacher_references.py",
    "validate": "Tools/validate_pathology_dataset.py",
    "validate-freeze": "Tools/validate_teacher_freeze.py",
    "train": "Tools/run_pathology_skillopt.py",
    "evaluate": "Tools/evaluate_pathology_skill.py",
    "predict": "Tools/predict_student.py",
    "smoke-test": "Tools/smoke_test_pathology_integration.py",
}


def print_help() -> None:
    print(
        """intern_proj_skillopt

Usage:
  python run.py <command> [arguments]

Commands:
  all               fully automatic Teacher + five sequential Student experiments
  auto              alias of `all`
  ablation         one command: run Prompt/Skill SkillOpt across five Student VLMs
  completion       audit every requested pipeline/result artifact
  pipeline         one command: prepare -> Teacher -> baseline -> train -> test
  prepare          refpath.jsonl -> leakage-safe train/val/test manifests
  gemma4           download/check/serve Hugging Face Gemma 4 31B
  vlm-inputs       initialize/validate independent Teacher and Student inputs
  teacher          fixed MedGemma1.5 branch -> frozen reference JSON
  validate         validate dataset images, references, schema, and score paths
  validate-freeze  verify fixed controls/reference hashes
  train            Gemma 4 31B Student SkillOpt optimization
  evaluate         evaluate baseline or best_skill.md
  predict          Gemma 4 31B inference from RefPath or one image+bbox
  smoke-test       offline integration checks

Run `python run.py <command> --help` for command-specific inputs.
"""
    )


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "help"}:
        print_help()
        return 0
    command_name = sys.argv[1]
    script = COMMANDS.get(command_name)
    if script is None:
        print(f"Unknown command: {command_name}", file=sys.stderr)
        print_help()
        return 2
    if sys.version_info < (3, 10):
        print(
            "intern_proj_skillopt requires Python 3.10 or newer "
            f"(current: {sys.version.split()[0]}).",
            file=sys.stderr,
        )
        return 1
    return subprocess.run(
        [sys.executable, script, *sys.argv[2:]],
        cwd=ROOT,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
