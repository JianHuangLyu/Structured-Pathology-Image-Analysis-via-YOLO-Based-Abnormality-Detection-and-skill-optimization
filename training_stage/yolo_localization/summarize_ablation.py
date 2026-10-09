#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from reporting import create_ablation_summary  # noqa: E402
from prepare_dataset import resolve_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    cfg = resolve_config(config_path)
    output_root = Path(cfg["project"]["output_root"])
    summary_dir = create_ablation_summary(output_root)
    if summary_dir is None:
        print("No completed test_metrics.json files were found.")
        return 1
    print(summary_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
