#!/usr/bin/env python3
"""Create pixel-aligned, fixed-size crops shared by GT and model result images."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
BBox = Tuple[float, float, float, float]
CropBox = Tuple[int, int, int, int]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class CropError(ValueError):
    pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop GT and all backbone result images with identical pixel coordinates."
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=BASE_DIR / "input" / "experiments.jsonl",
    )
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "results")
    parser.add_argument(
        "--output-dir", type=Path, default=BASE_DIR / "results_cropped"
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=512,
        help="Square crop width and height in pixels (default: 512).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.crop_size <= 0:
        parser.error("--crop-size must be greater than 0")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    return args


def read_gt_boxes(path: Path) -> Dict[str, List[BBox]]:
    if not path.is_file():
        raise CropError(f"annotation file does not exist: {path}")
    grouped: DefaultDict[str, List[BBox]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                image_name = Path(str(record["image"]).replace("\\", "/")).name
                values = record["bbox"]
                if not isinstance(values, list) or len(values) != 4:
                    raise ValueError("bbox must contain four coordinates")
                bbox = tuple(float(value) for value in values)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise CropError(f"invalid annotation at line {line_number}: {exc}") from exc
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                raise CropError(f"invalid bbox area at annotation line {line_number}")
            grouped[image_name].append(bbox)
    if not grouped:
        raise CropError(f"no GT annotations found in: {path}")
    return dict(grouped)


def enclosing_bbox(boxes: Sequence[BBox]) -> BBox:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def fixed_crop_box(gt_box: BBox, width: int, height: int, crop_size: int) -> CropBox:
    if crop_size > width or crop_size > height:
        raise CropError(
            f"crop size {crop_size} exceeds image dimensions {width}x{height}"
        )
    x1, y1, x2, y2 = gt_box
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    left = round(center_x - crop_size / 2.0)
    top = round(center_y - crop_size / 2.0)
    left = min(max(left, 0), width - crop_size)
    top = min(max(top, 0), height - crop_size)
    crop_box = (left, top, left + crop_size, top + crop_size)
    if x1 < crop_box[0] or y1 < crop_box[1] or x2 > crop_box[2] or y2 > crop_box[3]:
        raise CropError(
            f"GT bbox {gt_box} does not fit inside {crop_size}x{crop_size} crop"
        )
    return crop_box


def result_images_for_case(results_dir: Path, image_name: str) -> List[Path]:
    stem = Path(image_name).stem
    paths = sorted(
        path
        for path in results_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.stem.startswith(f"{stem}_")
    )
    if len(paths) != 10:
        raise CropError(
            f"expected 10 result images for {image_name}, found {len(paths)}"
        )
    return paths


def save_crop(image: Image.Image, path: Path, jpeg_quality: int) -> None:
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, format="JPEG", quality=jpeg_quality, subsampling=0)
    else:
        image.save(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if not args.results_dir.is_dir():
            raise CropError(f"results directory does not exist: {args.results_dir}")
        gt_by_image = read_gt_boxes(args.annotations)
        intended_names: List[str] = []
        case_data = []
        for image_name, boxes in sorted(gt_by_image.items()):
            result_paths = result_images_for_case(args.results_dir, image_name)
            with Image.open(result_paths[0]) as image:
                width, height = image.size
            for path in result_paths[1:]:
                with Image.open(path) as image:
                    if image.size != (width, height):
                        raise CropError(
                            f"result dimensions do not match for {image_name}: {path.name}"
                        )
            gt_box = enclosing_bbox(boxes)
            crop_box = fixed_crop_box(gt_box, width, height, args.crop_size)
            case_data.append((image_name, boxes, result_paths, (width, height), crop_box))
            intended_names.extend(path.name for path in result_paths)

        intended_names.append("crop_manifest.json")
        existing = [args.output_dir / name for name in intended_names if (args.output_dir / name).exists()]
        if existing and not args.overwrite:
            raise CropError(
                f"output already exists ({existing[0].name}); pass --overwrite"
            )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".crop-staging-", dir=str(args.output_dir)
        ) as temporary_dir:
            staging = Path(temporary_dir)
            manifest = {
                "crop_size": [args.crop_size, args.crop_size],
                "coordinate_format": "[left, top, right, bottom], right/bottom exclusive",
                "cases": {},
            }
            for image_name, boxes, result_paths, image_size, crop_box in case_data:
                for source_path in result_paths:
                    try:
                        with Image.open(source_path) as image:
                            crop = image.crop(crop_box)
                            save_crop(crop, staging / source_path.name, args.jpeg_quality)
                            crop.close()
                    except (OSError, UnidentifiedImageError) as exc:
                        raise CropError(f"cannot crop {source_path}: {exc}") from exc
                manifest["cases"][image_name] = {
                    "original_size": list(image_size),
                    "gt_bboxes_xyxy": [list(box) for box in boxes],
                    "crop_box_xyxy": list(crop_box),
                    "output_size": [args.crop_size, args.crop_size],
                    "result_files": [path.name for path in result_paths],
                }
                print(f"{image_name}: crop={crop_box}, files={len(result_paths)}")

            manifest_path = staging / "crop_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            for name in intended_names:
                os.replace(staging / name, args.output_dir / name)

        print(
            f"done: wrote {len(intended_names) - 1} aligned crops "
            f"({args.crop_size}x{args.crop_size}) to {args.output_dir}"
        )
        return 0
    except (CropError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
