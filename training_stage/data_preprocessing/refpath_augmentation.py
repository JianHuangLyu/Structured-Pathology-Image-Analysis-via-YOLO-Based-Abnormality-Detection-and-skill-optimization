#!/usr/bin/env python3
"""
RefPath JSONL data augmentation

功能：
1. 原始圖片
2. 左右翻轉
3. 上下翻轉
4. 上下＋左右翻轉
5. 重新計算 bbox
6. 儲存完整增強影像
7. 根據 bbox 裁切 ROI
8. 輸出新的 JSONL

輸出結構：

image/
├── roi_augmented/
│   ├── 8006.jpg
│   ├── 8006-1.jpg
│   ├── 8006-2.jpg
│   └── 8006-3.jpg
└── crop/
    ├── 8006.jpg
    ├── 8006-1.jpg
    ├── 8006-2.jpg
    └── 8006-3.jpg

refpath_augmented.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


# augmentation_index：
# 0 = 原始
# 1 = 左右翻轉
# 2 = 上下翻轉
# 3 = 上下＋左右翻轉
AUGMENTATIONS = (
    {
        "index": 0,
        "name": "original",
        "suffix": "",
        "transpose": None,
    },
    {
        "index": 1,
        "name": "horizontal_flip",
        "suffix": "-1",
        "transpose": Image.Transpose.FLIP_LEFT_RIGHT,
    },
    {
        "index": 2,
        "name": "vertical_flip",
        "suffix": "-2",
        "transpose": Image.Transpose.FLIP_TOP_BOTTOM,
    },
    {
        "index": 3,
        "name": "horizontal_vertical_flip",
        "suffix": "-3",
        # 同時上下與左右翻轉，等價於旋轉 180 度
        "transpose": Image.Transpose.ROTATE_180,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Augment RefPath images and transform bounding boxes."
    )

    parser.add_argument(
        "--jsonl",
        type=Path,
        required=True,
        help="輸入 refpath.jsonl 路徑",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("."),
        help=(
            "資料集根目錄。JSONL 內相對路徑會基於此目錄解析。"
            "例如 image/roi/8006.jpg"
        ),
    )
    parser.add_argument(
        "--roi-output-dir",
        type=Path,
        default=Path("./image/roi_augmented"),
        help="完整增強影像輸出目錄，預設 ./image/roi_augmented",
    )
    parser.add_argument(
        "--crop-output-dir",
        type=Path,
        default=Path("./image/crop"),
        help="bbox 裁切影像輸出目錄，預設 ./image/crop",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("./refpath_augmented.jsonl"),
        help="輸出 JSONL 路徑，預設 ./refpath_augmented.jsonl",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG 儲存品質，預設 95",
    )

    return parser.parse_args()


def read_jsonl(jsonl_path: Path) -> list[tuple[int, dict[str, Any]]]:
    """讀取 JSONL，回傳 (行號, record)。"""
    records: list[tuple[int, dict[str, Any]]] = []

    with jsonl_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSONL 第 {line_number} 行格式錯誤：{exc}"
                ) from exc

            required_fields = {"bbox", "image_id", "image"}

            missing_fields = required_fields - record.keys()
            if missing_fields:
                raise KeyError(
                    f"JSONL 第 {line_number} 行缺少欄位："
                    f"{sorted(missing_fields)}"
                )

            records.append((line_number, record))

    return records


def resolve_image_path(
    record: dict[str, Any],
    dataset_root: Path,
) -> Path:
    """
    解析 record["image"]。

    若 JSONL 中是絕對路徑，直接使用。
    若是相對路徑，則接到 dataset_root。
    """
    image_path = Path(str(record["image"]))

    if not image_path.is_absolute():
        image_path = dataset_root / image_path

    return image_path.resolve()


def make_augmented_filename(
    image_id: str,
    suffix: str,
) -> str:
    """
    例如：
    8006.jpg + ""   -> 8006.jpg
    8006.jpg + "-1" -> 8006-1.jpg
    """
    path = Path(image_id)

    stem = path.stem
    extension = path.suffix or ".jpg"

    return f"{stem}{suffix}{extension}"


def path_for_json(output_path: Path, dataset_root: Path) -> str:
    """
    JSONL 優先寫入相對於 dataset_root 的 POSIX 路徑。
    若輸出不在 dataset_root 之下，則寫入絕對路徑。
    """
    try:
        return output_path.resolve().relative_to(dataset_root.resolve()).as_posix()
    except ValueError:
        return output_path.resolve().as_posix()


def make_crop_filename(
    augmented_image_id: str,
    bbox_id: Any | None,
    duplicate_count: int,
) -> str:
    """
    建立直接存放於 crop 目錄的裁切圖檔名。

    同一張原圖只有一個 bbox 時，沿用：
        8006.jpg、8006-1.jpg、8006-2.jpg、8006-3.jpg

    同一張原圖有多個 bbox 時，為避免互相覆寫，改為：
        8006-bbox1.jpg、8006-1-bbox1.jpg ...
    """
    if duplicate_count <= 1:
        return augmented_image_id

    path = Path(augmented_image_id)
    bbox_token = str(bbox_id) if bbox_id is not None else "unknown"
    return f"{path.stem}-bbox{bbox_token}{path.suffix or '.jpg'}"


def normalize_number(value: float) -> int | float:
    """若數值接近整數，輸出 int，否則保留小數。"""
    rounded = round(value)

    if abs(value - rounded) < 1e-6:
        return int(rounded)

    return round(value, 6)


def validate_bbox(
    bbox: Iterable[float],
    image_width: int,
    image_height: int,
    line_number: int,
) -> tuple[float, float, float, float]:
    """
    驗證 bbox 格式為：
    [x_min, y_min, x_max, y_max]
    """
    values = list(bbox)

    if len(values) != 4:
        raise ValueError(
            f"JSONL 第 {line_number} 行 bbox 必須有四個值，"
            f"目前為：{values}"
        )

    try:
        x_min, y_min, x_max, y_max = map(float, values)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"JSONL 第 {line_number} 行 bbox 不是有效數字：{values}"
        ) from exc

    if x_min >= x_max or y_min >= y_max:
        raise ValueError(
            f"JSONL 第 {line_number} 行 bbox 範圍錯誤：{values}"
        )

    if (
        x_min < 0
        or y_min < 0
        or x_max > image_width
        or y_max > image_height
    ):
        raise ValueError(
            f"JSONL 第 {line_number} 行 bbox 超出圖片範圍。\n"
            f"bbox={values}, image_size=({image_width}, {image_height})"
        )

    return x_min, y_min, x_max, y_max


def transform_bbox(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    augmentation_index: int,
) -> list[int | float]:
    """
    將 bbox 依翻轉方式重新計算。

    原始 bbox：
        [x_min, y_min, x_max, y_max]

    左右翻轉：
        [W-x_max, y_min, W-x_min, y_max]

    上下翻轉：
        [x_min, H-y_max, x_max, H-y_min]

    上下＋左右翻轉：
        [W-x_max, H-y_max, W-x_min, H-y_min]
    """
    x_min, y_min, x_max, y_max = bbox

    if augmentation_index == 0:
        transformed = (
            x_min,
            y_min,
            x_max,
            y_max,
        )

    elif augmentation_index == 1:
        transformed = (
            image_width - x_max,
            y_min,
            image_width - x_min,
            y_max,
        )

    elif augmentation_index == 2:
        transformed = (
            x_min,
            image_height - y_max,
            x_max,
            image_height - y_min,
        )

    elif augmentation_index == 3:
        transformed = (
            image_width - x_max,
            image_height - y_max,
            image_width - x_min,
            image_height - y_min,
        )

    else:
        raise ValueError(
            f"不支援的 augmentation_index：{augmentation_index}"
        )

    return [normalize_number(value) for value in transformed]


def bbox_to_crop_box(
    bbox: Iterable[int | float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """
    將 bbox 轉成 PIL crop 所需整數座標。

    左上角使用 floor，右下角使用 ceil，
    避免因浮點數截斷造成 ROI 缺少像素。
    """
    x_min, y_min, x_max, y_max = map(float, bbox)

    left = max(0, math.floor(x_min))
    top = max(0, math.floor(y_min))
    right = min(image_width, math.ceil(x_max))
    bottom = min(image_height, math.ceil(y_max))

    if left >= right or top >= bottom:
        raise ValueError(
            f"轉換後 crop bbox 無效："
            f"{[left, top, right, bottom]}"
        )

    return left, top, right, bottom


def save_image(
    image: Image.Image,
    output_path: Path,
    jpeg_quality: int,
) -> None:
    """依副檔名儲存圖片。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    extension = output_path.suffix.lower()

    if extension in {".jpg", ".jpeg"}:
        # JPEG 不支援透明通道
        if image.mode != "RGB":
            image = image.convert("RGB")

        image.save(
            output_path,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=0,
        )

    elif extension == ".png":
        image.save(output_path, format="PNG")

    else:
        image.save(output_path)


def build_augmented_images(
    original_image: Image.Image,
) -> dict[int, Image.Image]:
    """建立原始影像與三種翻轉影像。"""
    augmented_images: dict[int, Image.Image] = {}

    for augmentation in AUGMENTATIONS:
        index = int(augmentation["index"])
        transpose_method = augmentation["transpose"]

        if transpose_method is None:
            augmented_images[index] = original_image.copy()
        else:
            augmented_images[index] = original_image.transpose(
                transpose_method
            )

    return augmented_images


def group_records_by_image(
    records: list[tuple[int, dict[str, Any]]],
    dataset_root: Path,
) -> dict[
    tuple[str, str],
    list[tuple[int, dict[str, Any]]],
]:
    """
    將相同圖片的 annotations 分組。

    這樣同一張圖片即使有多個 bbox，
    完整增強圖也只需產生一次。
    """
    groups: dict[
        tuple[str, str],
        list[tuple[int, dict[str, Any]]],
    ] = defaultdict(list)

    for line_number, record in records:
        source_path = resolve_image_path(record, dataset_root)
        image_id = str(record["image_id"])

        key = (str(source_path), image_id)
        groups[key].append((line_number, record))

    return groups


def main() -> None:
    args = parse_args()

    input_jsonl = args.jsonl.resolve()
    dataset_root = args.dataset_root.resolve()
    output_images_dir = args.roi_output_dir.resolve()
    output_crops_dir = args.crop_output_dir.resolve()
    output_jsonl = args.output_jsonl.resolve()

    if not input_jsonl.exists():
        raise FileNotFoundError(
            f"找不到輸入 JSONL：{input_jsonl}"
        )

    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_crops_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(input_jsonl)
    grouped_records = group_records_by_image(
        records,
        dataset_root,
    )

    total_input_records = len(records)
    total_output_records = 0
    processed_images = 0

    with output_jsonl.open("w", encoding="utf-8") as output_file:
        for (source_path_string, source_image_id), annotations in grouped_records.items():
            source_path = Path(source_path_string)

            if not source_path.exists():
                line_numbers = [
                    line_number
                    for line_number, _ in annotations
                ]

                raise FileNotFoundError(
                    f"找不到圖片：{source_path}\n"
                    f"相關 JSONL 行號：{line_numbers}"
                )

            try:
                with Image.open(source_path) as image_file:
                    original_image = image_file.copy()
            except Exception as exc:
                raise RuntimeError(
                    f"無法開啟圖片：{source_path}"
                ) from exc

            image_width, image_height = original_image.size

            # 建立完整的四張圖片
            augmented_images = build_augmented_images(
                original_image
            )

            augmented_image_names: dict[int, str] = {}
            augmented_image_paths: dict[int, Path] = {}

            for augmentation in AUGMENTATIONS:
                augmentation_index = int(
                    augmentation["index"]
                )
                suffix = str(augmentation["suffix"])

                augmented_name = make_augmented_filename(
                    source_image_id,
                    suffix,
                )

                absolute_image_path = (
                    output_images_dir / augmented_name
                )

                save_image(
                    augmented_images[augmentation_index],
                    absolute_image_path,
                    args.jpeg_quality,
                )

                augmented_image_names[
                    augmentation_index
                ] = augmented_name

                augmented_image_paths[
                    augmentation_index
                ] = absolute_image_path

            # 一張影像可能對應多個 bbox
            for line_number, record in annotations:
                declared_width = record.get("width")
                declared_height = record.get("height")

                if (
                    declared_width is not None
                    and int(declared_width) != image_width
                ):
                    print(
                        (
                            f"[警告] 第 {line_number} 行 width="
                            f"{declared_width}，"
                            f"實際圖片 width={image_width}。"
                            "將使用實際圖片尺寸。"
                        ),
                        file=sys.stderr,
                    )

                if (
                    declared_height is not None
                    and int(declared_height) != image_height
                ):
                    print(
                        (
                            f"[警告] 第 {line_number} 行 height="
                            f"{declared_height}，"
                            f"實際圖片 height={image_height}。"
                            "將使用實際圖片尺寸。"
                        ),
                        file=sys.stderr,
                    )

                original_bbox = validate_bbox(
                    record["bbox"],
                    image_width,
                    image_height,
                    line_number,
                )

                for augmentation in AUGMENTATIONS:
                    augmentation_index = int(
                        augmentation["index"]
                    )
                    augmentation_name = str(
                        augmentation["name"]
                    )

                    transformed_bbox = transform_bbox(
                        bbox=original_bbox,
                        image_width=image_width,
                        image_height=image_height,
                        augmentation_index=augmentation_index,
                    )

                    augmented_image = augmented_images[
                        augmentation_index
                    ]

                    crop_box = bbox_to_crop_box(
                        transformed_bbox,
                        image_width,
                        image_height,
                    )

                    cropped_image = augmented_image.crop(
                        crop_box
                    )

                    augmented_image_id = (
                        augmented_image_names[
                            augmentation_index
                        ]
                    )

                    crop_filename = make_crop_filename(
                        augmented_image_id=augmented_image_id,
                        bbox_id=record.get("bbox_id"),
                        duplicate_count=len(annotations),
                    )
                    crop_absolute_path = (
                        output_crops_dir / crop_filename
                    )

                    save_image(
                        cropped_image,
                        crop_absolute_path,
                        args.jpeg_quality,
                    )

                    # 複製原始 record，保留 expression 等欄位
                    output_record = dict(record)

                    # 更新必要欄位
                    output_record.update(
                        {
                            "bbox": transformed_bbox,
                            "image_id": augmented_image_id,
                            "height": image_height,
                            "width": image_width,
                            "image": path_for_json(
                                augmented_image_paths[augmentation_index],
                                dataset_root,
                            ),
                            "crop_image": path_for_json(
                                crop_absolute_path,
                                dataset_root,
                            ),
                            "augmentation": augmentation_name,
                            "augmentation_index": augmentation_index,
                            "source_image_id": source_image_id,
                            "source_image": str(record["image"]),
                            "source_bbox": [
                                normalize_number(value)
                                for value in original_bbox
                            ],
                        }
                    )

                    # 保留原 bbox_id，另外建立增強後唯一識別字串
                    if "bbox_id" in record:
                        output_record["aug_bbox_id"] = (
                            f"{source_image_id}:"
                            f"{record['bbox_id']}:"
                            f"{augmentation_index}"
                        )

                    output_file.write(
                        json.dumps(
                            output_record,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    total_output_records += 1

            processed_images += 1

            if processed_images % 100 == 0:
                print(
                    f"已處理 {processed_images}/"
                    f"{len(grouped_records)} 張圖片"
                )

            # 釋放目前影像
            for augmented_image in augmented_images.values():
                augmented_image.close()

            original_image.close()

    print("\n處理完成")
    print(f"輸入 annotations：{total_input_records}")
    print(f"輸出 annotations：{total_output_records}")
    print(f"處理圖片數量：{processed_images}")
    print(f"增強圖片目錄：{output_images_dir}")
    print(f"裁切圖片目錄：{output_crops_dir}")
    print(f"輸出 JSONL：{output_jsonl}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\n錯誤：{error}", file=sys.stderr)
        sys.exit(1)