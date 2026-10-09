#!/usr/bin/env python3
"""Draw ground truth boxes and compare nine YOLO backbones with GT IoU."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RED = (255, 40, 40)
GREEN = (0, 220, 90)
ORANGE = (255, 180, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

BBox = Tuple[float, float, float, float]
Color = Tuple[int, int, int]


class InputError(ValueError):
    """Raised when an input file or annotation is invalid."""


@dataclass(frozen=True)
class GroundTruth:
    bbox: BBox
    class_name: str
    source_line: int


@dataclass(frozen=True)
class ImageItem:
    path: Path
    width: int
    height: int
    ground_truths: Tuple[GroundTruth, ...]


@dataclass(frozen=True)
class Prediction:
    bbox: BBox
    class_id: int
    class_name: str
    confidence: float
    best_gt_index: Optional[int]
    best_iou: Optional[float]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate one red-box GT image and one IoU-labelled prediction image "
            "per YOLO backbone for every image."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=BASE_DIR / "input",
        help="Directory containing images and experiments.jsonl.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="JSONL annotation path (default: INPUT_DIR/experiments.jsonl).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=BASE_DIR / "models",
        help="Directory containing the nine .pt files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "results",
        help="Directory for annotated images and prediction metadata.",
    )
    parser.add_argument("--imgsz", type=int, default=1024, help="YOLO inference image size.")
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO confidence threshold.",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.45,
        help="YOLO non-maximum-suppression IoU threshold.",
    )
    parser.add_argument(
        "--match-iou",
        type=float,
        default=0.50,
        help="Prediction color threshold: green at or above this GT IoU, orange below.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device such as 0, 0,1, cpu, or mps (default: auto).",
    )
    parser.add_argument(
        "--expected-model-count",
        type=int,
        default=9,
        help="Require this many .pt files; use 0 to disable the count check.",
    )
    parser.add_argument(
        "--default-gt-class",
        default="abnormal_region",
        help="GT class used when a JSONL record has no class field.",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=0,
        help="Box line width in pixels; 0 chooses it from image size.",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=0,
        help="Label font size in pixels; 0 chooses it from image size.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG output quality (1-100).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only result files that this invocation is going to create.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate images, annotations, model count, and output names without inference.",
    )
    args = parser.parse_args(argv)

    if args.annotations is None:
        args.annotations = args.input_dir / "experiments.jsonl"
    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than 0")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if not 0.0 <= args.nms_iou <= 1.0:
        parser.error("--nms-iou must be between 0 and 1")
    if not 0.0 <= args.match_iou <= 1.0:
        parser.error("--match-iou must be between 0 and 1")
    if args.expected_model_count < 0:
        parser.error("--expected-model-count cannot be negative")
    if args.line_width < 0:
        parser.error("--line-width cannot be negative")
    if args.font_size < 0:
        parser.error("--font-size cannot be negative")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if not str(args.default_gt_class).strip():
        parser.error("--default-gt-class cannot be empty")
    if args.device is not None and str(args.device).strip().lower() == "auto":
        args.device = None
    return args


def normalized_image_name(value: Any, line_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"annotations line {line_number}: 'image' must be a non-empty string")
    # JSONL files sometimes retain an old directory prefix. Input is intentionally
    # flat, so match the final filename and reject ambiguous duplicate basenames later.
    name = Path(value.strip().replace("\\", "/")).name
    if not name:
        raise InputError(f"annotations line {line_number}: invalid image path {value!r}")
    return name


def parse_bbox(value: Any, line_number: int) -> BBox:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise InputError(
            f"annotations line {line_number}: 'bbox' must be [x_min, y_min, x_max, y_max]"
        )

    coordinates: List[float] = []
    for coordinate in value:
        if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
            raise InputError(
                f"annotations line {line_number}: bbox coordinates must be numbers"
            )
        number = float(coordinate)
        if not math.isfinite(number):
            raise InputError(
                f"annotations line {line_number}: bbox coordinates must be finite"
            )
        coordinates.append(number)

    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise InputError(
            f"annotations line {line_number}: bbox must have x_max>x_min and y_max>y_min"
        )
    return x1, y1, x2, y2


def record_class_name(record: Mapping[str, Any], default_class: str) -> str:
    for key in ("class_name", "class", "label", "category"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return default_class


def read_annotations(
    annotation_path: Path, default_class: str
) -> Dict[str, List[GroundTruth]]:
    if not annotation_path.is_file():
        raise InputError(f"annotation file does not exist: {annotation_path}")

    grouped: DefaultDict[str, List[GroundTruth]] = defaultdict(list)
    with annotation_path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputError(
                    f"annotations line {line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(record, dict):
                raise InputError(f"annotations line {line_number}: record must be an object")
            if "image" not in record:
                raise InputError(f"annotations line {line_number}: missing 'image'")
            if "bbox" not in record:
                raise InputError(f"annotations line {line_number}: missing 'bbox'")

            image_name = normalized_image_name(record["image"], line_number)
            grouped[image_name].append(
                GroundTruth(
                    bbox=parse_bbox(record["bbox"], line_number),
                    class_name=record_class_name(record, default_class),
                    source_line=line_number,
                )
            )
    return dict(grouped)


def discover_images(input_dir: Path) -> List[Path]:
    if not input_dir.is_dir():
        raise InputError(f"input directory does not exist: {input_dir}")
    images = sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )
    if not images:
        raise InputError(f"no supported images found directly inside: {input_dir}")

    casefold_names: Dict[str, Path] = {}
    for path in images:
        folded = path.name.casefold()
        previous = casefold_names.get(folded)
        if previous is not None:
            raise InputError(
                "input contains filenames that differ only by letter case, which is "
                f"ambiguous for annotations: {previous.name!r}, {path.name!r}"
            )
        casefold_names[folded] = path
    return images


def discover_models(models_dir: Path, expected_count: int) -> List[Path]:
    if not models_dir.is_dir():
        raise InputError(f"models directory does not exist: {models_dir}")
    models = sorted(
        (path for path in models_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pt"),
        key=lambda path: (path.stem.casefold(), path.stem),
    )
    if not models:
        raise InputError(f"no .pt model files found directly inside: {models_dir}")
    if expected_count and len(models) != expected_count:
        raise InputError(
            f"expected exactly {expected_count} .pt models in {models_dir}, found {len(models)}"
        )
    stems = [path.stem.casefold() for path in models]
    if len(stems) != len(set(stems)):
        raise InputError("model filenames must have unique stems (case-insensitive)")
    return models


def clip_bbox(bbox: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = bbox
    return (
        min(max(x1, 0.0), float(width)),
        min(max(y1, 0.0), float(height)),
        min(max(x2, 0.0), float(width)),
        min(max(y2, 0.0), float(height)),
    )


def prepare_image_items(
    image_paths: Sequence[Path],
    annotations: Mapping[str, Sequence[GroundTruth]],
) -> List[ImageItem]:
    image_by_name = {path.name: path for path in image_paths}
    missing_images = sorted(set(annotations) - set(image_by_name))
    if missing_images:
        preview = ", ".join(repr(name) for name in missing_images[:5])
        remainder = "" if len(missing_images) <= 5 else f" (+{len(missing_images) - 5} more)"
        raise InputError(
            f"annotations reference image files not present in input directory: {preview}{remainder}"
        )

    items: List[ImageItem] = []
    for path in image_paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.load()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise InputError(f"cannot read image {path}: {exc}") from exc
        if width <= 0 or height <= 0:
            raise InputError(f"image has invalid dimensions: {path} ({width}x{height})")

        clipped_ground_truths: List[GroundTruth] = []
        for gt in annotations.get(path.name, ()):
            clipped = clip_bbox(gt.bbox, width, height)
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                raise InputError(
                    f"annotations line {gt.source_line}: bbox is outside image "
                    f"{path.name!r} ({width}x{height})"
                )
            clipped_ground_truths.append(
                GroundTruth(
                    bbox=clipped,
                    class_name=gt.class_name,
                    source_line=gt.source_line,
                )
            )
        items.append(
            ImageItem(
                path=path,
                width=width,
                height=height,
                ground_truths=tuple(clipped_ground_truths),
            )
        )
    return items


def bbox_iou(first: BBox, second: BBox) -> float:
    """Return standard continuous-coordinate IoU for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def best_gt_match(
    prediction_bbox: BBox, ground_truths: Sequence[GroundTruth]
) -> Tuple[Optional[int], Optional[float]]:
    if not ground_truths:
        return None, None
    scores = [bbox_iou(prediction_bbox, gt.bbox) for gt in ground_truths]
    best_zero_based = max(range(len(scores)), key=scores.__getitem__)
    return best_zero_based + 1, scores[best_zero_based]


def auto_line_width(width: int, height: int, requested: int) -> int:
    if requested:
        return requested
    return max(2, min(10, round(min(width, height) / 350)))


def load_font(width: int, height: int, requested: int) -> ImageFont.ImageFont:
    size = requested or max(14, min(42, round(min(width, height) * 0.018)))
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def integer_box(bbox: BBox) -> Tuple[int, int, int, int]:
    return tuple(round(value) for value in bbox)  # type: ignore[return-value]


def drawable_box(
    bbox: BBox, image_width: int, image_height: int
) -> Tuple[int, int, int, int]:
    """Convert continuous xyxy coordinates to valid Pillow pixel coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    x1, y1, x2, y2 = integer_box(bbox)
    max_x = image_width - 1
    max_y = image_height - 1
    return (
        min(max(x1, 0), max_x),
        min(max(y1, 0), max_y),
        min(max(x2, 0), max_x),
        min(max(y2, 0), max_y),
    )


def draw_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    color: Color,
    font: ImageFont.ImageFont,
    image_width: int,
    image_height: int,
) -> None:
    padding = 3
    text_bbox = draw.textbbox((0, 0), text, font=font)
    label_width = text_bbox[2] - text_bbox[0] + 2 * padding
    label_height = text_bbox[3] - text_bbox[1] + 2 * padding
    left = min(max(0, x), max(0, image_width - label_width))
    top = y - label_height
    if top < 0:
        top = min(max(0, y), max(0, image_height - label_height))
    right = min(image_width, left + label_width)
    bottom = min(image_height, top + label_height)
    draw.rectangle((left, top, right, bottom), fill=color)
    luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
    text_color = BLACK if luminance > 150 else WHITE
    draw.text(
        (left + padding, top + padding - text_bbox[1]),
        text,
        fill=text_color,
        font=font,
    )


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: Tuple[int, int],
    end: Tuple[int, int],
    color: Color,
    width: int,
) -> None:
    x1, y1 = start
    x2, y2 = end
    length = abs(x2 - x1) + abs(y2 - y1)
    if length == 0:
        return
    dash = max(6, width * 3)
    gap = max(4, width * 2)
    horizontal = y1 == y2
    direction = 1 if (x2 >= x1 if horizontal else y2 >= y1) else -1
    position = 0
    while position < length:
        segment_end = min(length, position + dash)
        if horizontal:
            draw.line(
                (x1 + direction * position, y1, x1 + direction * segment_end, y2),
                fill=color,
                width=width,
            )
        else:
            draw.line(
                (x1, y1 + direction * position, x2, y1 + direction * segment_end),
                fill=color,
                width=width,
            )
        position += dash + gap


def draw_dashed_rectangle(
    draw: ImageDraw.ImageDraw,
    bbox: BBox,
    color: Color,
    width: int,
    image_width: int,
    image_height: int,
) -> None:
    x1, y1, x2, y2 = drawable_box(bbox, image_width, image_height)
    draw_dashed_line(draw, (x1, y1), (x2, y1), color, width)
    draw_dashed_line(draw, (x2, y1), (x2, y2), color, width)
    draw_dashed_line(draw, (x2, y2), (x1, y2), color, width)
    draw_dashed_line(draw, (x1, y2), (x1, y1), color, width)


def draw_ground_truths(
    draw: ImageDraw.ImageDraw,
    item: ImageItem,
    font: ImageFont.ImageFont,
    line_width: int,
    dashed: bool,
) -> None:
    for gt in item.ground_truths:
        if dashed:
            draw_dashed_rectangle(
                draw,
                gt.bbox,
                RED,
                line_width,
                item.width,
                item.height,
            )
        else:
            draw.rectangle(
                drawable_box(gt.bbox, item.width, item.height),
                outline=RED,
                width=line_width,
            )


def draw_predictions(
    draw: ImageDraw.ImageDraw,
    item: ImageItem,
    predictions: Sequence[Prediction],
    font: ImageFont.ImageFont,
    line_width: int,
    match_iou: float,
) -> None:
    if not predictions:
        return
    for prediction in predictions:
        # Hide predictions that would be displayed as IoU=0.000.
        if prediction.best_iou is not None and prediction.best_iou < 0.0005:
            continue
        matched = prediction.best_iou is not None and prediction.best_iou >= match_iou
        color = GREEN if matched else ORANGE
        draw.rectangle(
            drawable_box(prediction.bbox, item.width, item.height),
            outline=color,
            width=line_width,
        )
        x1, y1, _, _ = drawable_box(
            prediction.bbox, item.width, item.height
        )
        if prediction.best_iou is None:
            iou_text = "IoU=N/A"
        else:
            iou_text = f"IoU={prediction.best_iou:.3f}"
        draw_label(
            draw,
            iou_text,
            x1,
            y1,
            color,
            font,
            item.width,
            item.height,
        )


def open_rgb_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise InputError(f"cannot read image {path}: {exc}") from exc


def save_image(image: Image.Image, output_path: Path, jpeg_quality: int) -> None:
    suffix = output_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(output_path, format="JPEG", quality=jpeg_quality, subsampling=0)
    elif suffix == ".png":
        image.save(output_path, format="PNG")
    elif suffix == ".bmp":
        image.save(output_path, format="BMP")
    elif suffix in {".tif", ".tiff"}:
        image.save(output_path, format="TIFF")
    elif suffix == ".webp":
        image.save(output_path, format="WEBP", quality=jpeg_quality)
    else:
        raise InputError(f"unsupported output image extension: {output_path}")


def gt_output_path(output_dir: Path, image_path: Path) -> Path:
    return output_dir / f"{image_path.stem}_GT{image_path.suffix}"


def model_output_path(output_dir: Path, image_path: Path, model_path: Path) -> Path:
    return output_dir / f"{image_path.stem}_{model_path.stem}{image_path.suffix}"


def intended_output_paths(
    output_dir: Path, images: Sequence[Path], models: Sequence[Path]
) -> List[Path]:
    paths = [gt_output_path(output_dir, image) for image in images]
    paths.extend(
        model_output_path(output_dir, image, model)
        for image in images
        for model in models
    )
    paths.extend((output_dir / "predictions.jsonl", output_dir / "summary.json"))
    folded_names = [path.name.casefold() for path in paths]
    if len(folded_names) != len(set(folded_names)):
        raise InputError(
            "input image/model stems would create colliding output filenames; "
            "rename the colliding files"
        )
    return paths


def preflight_outputs(paths: Sequence[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        preview = ", ".join(path.name for path in existing[:5])
        remainder = "" if len(existing) <= 5 else f" (+{len(existing) - 5} more)"
        raise InputError(
            f"result files already exist: {preview}{remainder}; "
            "choose another --output-dir or pass --overwrite"
        )
    non_files = [path for path in existing if not path.is_file()]
    if non_files:
        raise InputError(f"an intended output path is not a file: {non_files[0]}")


def verify_staged_outputs(staging_dir: Path, final_paths: Sequence[Path]) -> int:
    staged_paths = [staging_dir / path.name for path in final_paths]
    missing = [path for path in staged_paths if not path.is_file()]
    if missing:
        preview = ", ".join(path.name for path in missing[:5])
        raise RuntimeError(f"staging is missing expected output file(s): {preview}")

    expected_image_names = {
        path.name.casefold()
        for path in final_paths
        if path.suffix.lower() in IMAGE_EXTENSIONS
    }
    actual_image_names = {
        path.name.casefold()
        for path in staging_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if actual_image_names != expected_image_names:
        missing_images = sorted(expected_image_names - actual_image_names)
        extra_images = sorted(actual_image_names - expected_image_names)
        raise RuntimeError(
            "staged annotated image set is incorrect; "
            f"missing={missing_images[:5]}, extra={extra_images[:5]}"
        )
    return len(actual_image_names)


def commit_staged_outputs(
    staging_dir: Path,
    final_paths: Sequence[Path],
    overwrite: bool,
) -> None:
    """Publish staged files with per-file atomic replaces and rollback on error."""
    preflight_outputs(final_paths, overwrite)
    backup_dir = staging_dir / ".rollback"
    backup_dir.mkdir()
    backups: List[Tuple[Path, Path]] = []
    published: List[Tuple[Path, Path]] = []

    try:
        for final_path in final_paths:
            staged_path = staging_dir / final_path.name
            if final_path.exists():
                backup_path = backup_dir / final_path.name
                os.replace(final_path, backup_path)
                backups.append((final_path, backup_path))
            os.replace(staged_path, final_path)
            published.append((final_path, staged_path))
    except OSError as exc:
        rollback_errors: List[str] = []
        for final_path, staged_path in reversed(published):
            try:
                if final_path.exists():
                    os.replace(final_path, staged_path)
            except OSError as rollback_exc:
                rollback_errors.append(f"{final_path.name}: {rollback_exc}")
        for final_path, backup_path in reversed(backups):
            try:
                if backup_path.exists():
                    os.replace(backup_path, final_path)
            except OSError as rollback_exc:
                rollback_errors.append(f"{final_path.name}: {rollback_exc}")
        detail = ""
        if rollback_errors:
            detail = f"; rollback errors: {'; '.join(rollback_errors)}"
        raise RuntimeError(f"failed to publish staged outputs: {exc}{detail}") from exc


def class_name_for_id(names: Any, class_id: int) -> str:
    if isinstance(names, Mapping):
        value = names.get(class_id, names.get(str(class_id)))
        return str(value) if value is not None else f"class_{class_id}"
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"


def extract_predictions(result: Any, item: ImageItem) -> List[Prediction]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    raw_xyxy = boxes.xyxy.detach().cpu().tolist()
    raw_confidences = boxes.conf.detach().cpu().tolist()
    raw_classes = boxes.cls.detach().cpu().tolist()
    names = getattr(result, "names", {})
    predictions: List[Prediction] = []
    for raw_bbox, raw_confidence, raw_class in zip(
        raw_xyxy, raw_confidences, raw_classes
    ):
        bbox = clip_bbox(tuple(float(value) for value in raw_bbox), item.width, item.height)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            print(
                f"warning: ignored a degenerate prediction for {item.path.name}",
                file=sys.stderr,
            )
            continue
        class_id = int(raw_class)
        gt_index, iou = best_gt_match(bbox, item.ground_truths)
        predictions.append(
            Prediction(
                bbox=bbox,
                class_id=class_id,
                class_name=class_name_for_id(names, class_id),
                confidence=float(raw_confidence),
                best_gt_index=gt_index,
                best_iou=iou,
            )
        )
    return predictions


def prediction_record(
    model_path: Path, item: ImageItem, prediction: Prediction
) -> Dict[str, Any]:
    return {
        "image": item.path.name,
        "model": model_path.stem,
        "bbox": [round(value, 4) for value in prediction.bbox],
        "class_id": prediction.class_id,
        "class_name": prediction.class_name,
        "confidence": round(prediction.confidence, 6),
        "best_gt_index": prediction.best_gt_index,
        "iou": None if prediction.best_iou is None else round(prediction.best_iou, 6),
    }


def release_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def load_yolo_class() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Install the project requirements first, "
            "for example: python -m pip install -r requirements.txt"
        ) from exc
    return YOLO


def write_gt_images(
    items: Sequence[ImageItem],
    output_dir: Path,
    line_width: int,
    font_size: int,
    jpeg_quality: int,
) -> None:
    for item in items:
        output_path = gt_output_path(output_dir, item.path)
        with open_rgb_image(item.path) as image:
            draw = ImageDraw.Draw(image)
            width = auto_line_width(item.width, item.height, line_width)
            font = load_font(item.width, item.height, font_size)
            draw_ground_truths(draw, item, font, width, dashed=False)
            save_image(image, output_path, jpeg_quality)
        print(f"[GT] {item.path.name} -> {output_path.name}")


def run_model(
    yolo_class: Any,
    model_path: Path,
    items: Sequence[ImageItem],
    args: argparse.Namespace,
    metadata_handle: Any,
) -> int:
    print(f"[MODEL] loading {model_path.name}")
    model: Any = None
    try:
        model = yolo_class(str(model_path))
    except Exception as exc:
        model = None
        release_accelerator_memory()
        raise RuntimeError(f"failed to load model {model_path}: {exc}") from exc

    predict_kwargs: Dict[str, Any] = {
        "source": [str(item.path) for item in items],
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.nms_iou,
        "save": False,
        "stream": True,
        "verbose": False,
    }
    if args.device is not None:
        predict_kwargs["device"] = args.device

    prediction_count = 0
    processed_count = 0
    results: Any = None
    result: Any = None
    try:
        results = model.predict(**predict_kwargs)
        for result_index, result in enumerate(results):
            if result_index >= len(items):
                raise RuntimeError(
                    f"model {model_path.stem} returned more than {len(items)} "
                    "result(s)"
                )
            item = items[result_index]
            result_path = getattr(result, "path", None)
            result_name = (
                Path(str(result_path)).name if result_path is not None else None
            )
            input_names = {candidate.path.name for candidate in items}
            if (
                result_name is not None
                and result_name in input_names
                and result_name != item.path.name
            ):
                raise RuntimeError(
                    f"model {model_path.stem} returned results out of order: "
                    f"expected {item.path.name}, got {result_name}"
                )
            predictions = extract_predictions(result, item)
            prediction_count += len(predictions)
            processed_count += 1

            output_path = model_output_path(args.output_dir, item.path, model_path)
            with open_rgb_image(item.path) as image:
                draw = ImageDraw.Draw(image)
                width = auto_line_width(item.width, item.height, args.line_width)
                font = load_font(item.width, item.height, args.font_size)
                draw_predictions(draw, item, predictions, font, width, args.match_iou)
                save_image(image, output_path, args.jpeg_quality)

            for prediction in predictions:
                metadata_handle.write(
                    json.dumps(
                        prediction_record(model_path, item, prediction),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(
                f"  {item.path.name}: {len(predictions)} prediction(s) "
                f"-> {output_path.name}"
            )
    except Exception as exc:
        raise RuntimeError(f"inference failed for model {model_path.stem}: {exc}") from exc
    finally:
        result = None
        close_results = getattr(results, "close", None)
        if callable(close_results):
            try:
                close_results()
            except Exception as cleanup_exc:
                print(
                    f"warning: failed to close result stream for {model_path.stem}: "
                    f"{cleanup_exc}",
                    file=sys.stderr,
                )
        results = None
        model = None
        release_accelerator_memory()

    if processed_count != len(items):
        raise RuntimeError(
            f"model {model_path.stem} returned {processed_count} result(s) "
            f"for {len(items)} image(s)"
        )
    return prediction_count


def validation_summary(
    items: Sequence[ImageItem], models: Sequence[Path], output_count: int
) -> str:
    annotation_count = sum(len(item.ground_truths) for item in items)
    unannotated_count = sum(not item.ground_truths for item in items)
    message = (
        f"validated {len(items)} image(s), {annotation_count} GT bbox(es), "
        f"{len(models)} model(s); expected annotated images: {output_count}"
    )
    if unannotated_count:
        message += f"; {unannotated_count} image(s) have no GT (IoU will be N/A)"
    return message


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        annotations = read_annotations(args.annotations, args.default_gt_class)
        image_paths = discover_images(args.input_dir)
        models = discover_models(args.models_dir, args.expected_model_count)
        items = prepare_image_items(image_paths, annotations)
        planned_paths = intended_output_paths(args.output_dir, image_paths, models)
        image_output_count = len(items) * (len(models) + 1)
        print(validation_summary(items, models, image_output_count))

        if args.validate_only:
            for item in items:
                print(
                    f"  {item.path.name}: {item.width}x{item.height}, "
                    f"{len(item.ground_truths)} GT bbox(es)"
                )
            print("validation only: no files were written and no model was loaded")
            return 0

        preflight_outputs(planned_paths, args.overwrite)
        yolo_class = load_yolo_class()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = args.output_dir / "predictions.jsonl"
        summary_path = args.output_dir / "summary.json"
        with tempfile.TemporaryDirectory(
            prefix=".localization-staging-", dir=str(args.output_dir)
        ) as temporary_dir:
            staging_dir = Path(temporary_dir)
            staging_args = argparse.Namespace(**vars(args))
            staging_args.output_dir = staging_dir

            write_gt_images(
                items,
                staging_dir,
                args.line_width,
                args.font_size,
                args.jpeg_quality,
            )

            per_model_predictions: Dict[str, int] = {}
            staged_metadata_path = staging_dir / metadata_path.name
            with staged_metadata_path.open(
                "w", encoding="utf-8", newline="\n"
            ) as metadata_handle:
                for model_path in models:
                    per_model_predictions[model_path.stem] = run_model(
                        yolo_class,
                        model_path,
                        items,
                        staging_args,
                        metadata_handle,
                    )

            summary = {
                "images": len(items),
                "ground_truth_boxes": sum(len(item.ground_truths) for item in items),
                "models": [model.stem for model in models],
                "annotated_result_images": image_output_count,
                "prediction_count_by_model": per_model_predictions,
                "settings": {
                    "imgsz": args.imgsz,
                    "confidence_threshold": args.conf,
                    "nms_iou_threshold": args.nms_iou,
                    "gt_match_iou_threshold": args.match_iou,
                    "device": args.device if args.device is not None else "auto",
                    "gt_overlay_on_model_images": False,
                },
            }
            staged_summary_path = staging_dir / summary_path.name
            with staged_summary_path.open(
                "w", encoding="utf-8", newline="\n"
            ) as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
                handle.write("\n")

            staged_image_count = verify_staged_outputs(staging_dir, planned_paths)
            if staged_image_count != image_output_count:
                raise RuntimeError(
                    f"staged {staged_image_count} annotated image(s), "
                    f"expected {image_output_count}"
                )
            commit_staged_outputs(staging_dir, planned_paths, args.overwrite)

        print(
            f"done: wrote {image_output_count} annotated image(s) to "
            f"{args.output_dir}"
        )
        print(f"prediction metadata: {metadata_path.name}; summary: {summary_path.name}")
        return 0
    except (InputError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
