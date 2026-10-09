#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict pathology abnormal regions.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("predictions"))
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    model = YOLO(str(args.model))
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(args.output_root),
        name=f"{args.model.parent.parent.name}_prediction",
        exist_ok=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
