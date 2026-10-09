#!/usr/bin/env python3
"""Shortest one-command entry point for the pathology SkillOpt project.

Examples:
    python main.py --profile smoke
    python main.py all --profile pilot
    python main.py pipeline --profile pilot --target-component prompt
    python main.py ablation --profile smoke
    python main.py completion --profile smoke
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> int:
    arguments = list(sys.argv[1:])
    command = "all"
    if arguments and arguments[0] in {
        "all",
        "auto",
        "pipeline",
        "ablation",
        "completion",
    }:
        command = arguments.pop(0)
    return subprocess.run(
        [sys.executable, "run.py", command, *arguments],
        cwd=ROOT,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
