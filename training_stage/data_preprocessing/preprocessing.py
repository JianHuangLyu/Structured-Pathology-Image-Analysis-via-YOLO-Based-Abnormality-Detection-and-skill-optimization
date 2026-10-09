#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
合併 train.jsonl、testA.jsonl、testB.jsonl 為 refpath.jsonl。

功能：
1. 合併三份 JSONL。
2. 依 image_id + bbox + expression 去除重複資料，保留最先出現的一筆。
3. 自動建立：
       ./image/roi
       ./image/crop
4. 將原始圖片複製到 ./image/roi/<image_id>。
5. 依 bbox 裁切圖片並存到 ./image/crop。
6. 將輸出紀錄的 image 欄位改為：
       image/roi/<image_id>

裁切檔名規則：
- 同一張圖片只有一個 bbox：
      image/crop/24478.jpg
- 同一張圖片有多個 bbox：
      image/crop/24478-b88.jpg
  若 bbox_id 不存在，則使用：
      image/crop/24478-b1.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-redef]
        """未安裝 tqdm 時的相容 fallback。"""

        def __init__(self, iterable=None, total=None, **kwargs):
            self.iterable = iterable
            self.total = total

        def __iter__(self):
            if self.iterable is None:
                return iter(())
            return iter(self.iterable)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()

        def update(self, n=1):
            pass

        def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
            pass

        def close(self):
            pass


DEFAULT_INPUTS = ("train.jsonl", "testA.jsonl", "testB.jsonl")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "合併 train.jsonl、testA.jsonl、testB.jsonl，去除重複資料，"
            "複製 ROI 圖片並依 bbox 產生 crop。"
        )
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[Path(name) for name in DEFAULT_INPUTS],
        help="輸入 JSONL；預設：train.jsonl testA.jsonl testB.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("refpath.jsonl"),
        help="輸出 JSONL；預設：refpath.jsonl",
    )
    parser.add_argument(
        "--roi-dir",
        type=Path,
        default=Path("./image/roi"),
        help="完整圖片輸出目錄；預設：./image/roi",
    )
    parser.add_argument(
        "--crop-dir",
        type=Path,
        default=Path("./image/crop"),
        help="bbox crop 輸出目錄；預設：./image/crop",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help=(
            "原始圖片根目錄。未指定時，會依序嘗試："
            "JSONL 所在目錄 / record['image']，以及目前工作目錄 / record['image']。"
        ),
    )
    parser.add_argument(
        "--missing-output",
        type=Path,
        default=Path("missing_images.jsonl"),
        help="缺失或無法處理的圖片紀錄；預設：missing_images.jsonl",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆寫已存在的 ROI 與 crop 圖片。",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="遇到無效 JSON、缺圖或 bbox 錯誤時立即停止。",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """逐行讀取 JSONL，回傳 (行號, record)。"""
    with path.open("r", encoding="utf-8-sig") as fp:
        for line_number, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是有效 JSON：{exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"{path} 第 {line_number} 行必須是 JSON object，"
                    f"目前為 {type(record).__name__}。"
                )

            yield line_number, record


def normalize_bbox(value: Any) -> List[int]:
    """驗證並正規化 bbox=[x1,y1,x2,y2]。"""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"bbox 必須包含四個數值，目前為：{value!r}")

    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bbox 含有無效數值：{value!r}") from exc

    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox 範圍無效：{[x1, y1, x2, y2]}")

    return [x1, y1, x2, y2]


def normalize_expression(value: Any) -> List[str]:
    """
    將 expression 正規化成 list[str]。
    原始資料若已為 list，會保留順序。
    """
    if value is None:
        return []

    if isinstance(value, str):
        return [value.strip()]

    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value]

    return [str(value).strip()]


def duplicate_key(record: Mapping[str, Any]) -> str:
    """
    以 image_id + bbox + expression 判定重複。

    不使用 bbox_id 作為去重依據，避免同一標註只因 bbox_id 不同而重複保留。
    """
    payload = {
        "image_id": str(record.get("image_id", "")).strip(),
        "bbox": normalize_bbox(record.get("bbox")),
        "expression": normalize_expression(record.get("expression")),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def collect_image_roots(
    input_paths: Sequence[Path],
    image_root: Optional[Path],
) -> List[Path]:
    """整理可能的原始圖片目錄，並排除重複路徑。"""
    candidates: List[Path] = []

    if image_root is not None:
        candidates.extend([image_root, image_root / "refpath_image"])

    for jsonl_path in input_paths:
        candidates.extend(
            [
                jsonl_path.parent / "refpath_image",
                jsonl_path.parent,
            ]
        )

    candidates.extend(
        [
            Path.cwd() / "refpath_image",
            Path.cwd(),
        ]
    )

    roots: List[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        roots.append(resolved)

    return roots


def build_image_index(
    roots: Sequence[Path],
    excluded_roots: Sequence[Path] = (),
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """
    對原始圖片建立一次性索引，避免每筆缺圖時重複遞迴搜尋。

    name_index：完整檔名（不分大小寫） -> 路徑
    stem_index：不含副檔名檔名（不分大小寫） -> 路徑
    """
    excluded = [path.resolve() for path in excluded_roots]
    name_index: Dict[str, List[Path]] = defaultdict(list)
    stem_index: Dict[str, List[Path]] = defaultdict(list)
    indexed: set[Path] = set()

    for root in roots:
        logging.info("建立圖片索引：%s", root)
        paths = root.rglob("*")
        with tqdm(
            paths,
            desc=f"建立圖片索引 [{root.name or root}]",
            unit="paths",
            dynamic_ncols=True,
            leave=True,
        ) as progress:
            for path in progress:
                if (
                    not path.is_file()
                    or path.suffix.casefold() not in IMAGE_EXTENSIONS
                ):
                    continue

                resolved = path.resolve()
                if resolved in indexed:
                    continue

                # 不要把本次產生的 image/roi、image/crop 再當成原始圖片。
                if any(
                    resolved == ex or ex in resolved.parents
                    for ex in excluded
                ):
                    continue

                indexed.add(resolved)
                name_index[resolved.name.casefold()].append(resolved)
                stem_index[resolved.stem.casefold()].append(resolved)

                progress.set_postfix(
                    indexed=len(indexed),
                    refresh=False,
                )

    logging.info("圖片索引完成：%d 張圖片。", len(indexed))
    return dict(name_index), dict(stem_index)


def choose_indexed_image(
    candidates: Sequence[Path],
    image_id: str,
    match_type: str,
) -> Optional[Path]:
    unique = list(dict.fromkeys(path.resolve() for path in candidates))
    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        paths = "\n".join(f"  - {path}" for path in unique[:20])
        raise RuntimeError(
            f"image_id={image_id!r} 以 {match_type} 找到多張圖片，無法確定：\n{paths}"
        )
    return None


def resolve_source_image(
    record: Mapping[str, Any],
    jsonl_path: Path,
    image_root: Optional[Path],
    name_index: Mapping[str, List[Path]],
    stem_index: Mapping[str, List[Path]],
) -> Path:
    """
    圖片解析順序：
    1. JSONL image 欄位的直接路徑。
    2. image_id 的常見直接路徑。
    3. 遞迴索引中的完整檔名，不分大小寫。
    4. 遞迴索引中的相同 stem，容許 .jpg/.jpeg/.png 等副檔名差異。
    """
    image_value = str(record.get("image", "")).strip()
    image_id = str(record.get("image_id", "")).strip()

    direct_candidates: List[Path] = []

    if image_value:
        image_path = Path(image_value)
        if image_path.is_absolute():
            direct_candidates.append(image_path)
        else:
            if image_root is not None:
                direct_candidates.append(image_root / image_path)
            direct_candidates.append(jsonl_path.parent / image_path)
            direct_candidates.append(Path.cwd() / image_path)

    if image_id:
        if image_root is not None:
            direct_candidates.append(image_root / image_id)
            direct_candidates.append(image_root / "refpath_image" / image_id)
        direct_candidates.append(jsonl_path.parent / "refpath_image" / image_id)
        direct_candidates.append(Path.cwd() / "refpath_image" / image_id)

    attempted: List[Path] = []
    seen: set[Path] = set()
    for candidate in direct_candidates:
        resolved = candidate.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        attempted.append(resolved)
        if resolved.is_file():
            return resolved

    lookup_names: List[str] = []
    if image_id:
        lookup_names.append(Path(image_id).name.casefold())
    if image_value:
        lookup_names.append(Path(image_value).name.casefold())

    for lookup_name in dict.fromkeys(lookup_names):
        found = choose_indexed_image(
            name_index.get(lookup_name, []),
            image_id,
            "完整檔名",
        )
        if found is not None:
            return found

    lookup_stems: List[str] = []
    if image_id:
        lookup_stems.append(Path(image_id).stem.casefold())
    if image_value:
        lookup_stems.append(Path(image_value).stem.casefold())

    for lookup_stem in dict.fromkeys(lookup_stems):
        found = choose_indexed_image(
            stem_index.get(lookup_stem, []),
            image_id,
            "相同檔名但不同副檔名",
        )
        if found is not None:
            return found

    attempted_text = "\n".join(f"  - {path}" for path in attempted)
    raise FileNotFoundError(
        f"找不到 image_id={image_id!r} 的原始圖片。\n"
        f"已嘗試直接路徑：\n{attempted_text or '  - 無可用路徑'}\n"
        "也已搜尋圖片索引中的子資料夾、大小寫及常見副檔名差異。"
    )


def safe_image_filename(image_id: str, source_path: Path) -> str:
    """
    優先使用 image_id；若 image_id 沒有副檔名，沿用來源圖片副檔名。
    """
    name = Path(image_id).name.strip()
    if not name:
        name = source_path.name

    path = Path(name)
    if not path.suffix:
        suffix = source_path.suffix or ".jpg"
        name = f"{name}{suffix}"

    return name


def make_crop_filename(
    image_filename: str,
    record: Mapping[str, Any],
    image_record_count: int,
    sequence_number: int,
) -> str:
    """
    單一 bbox 使用原圖檔名；同圖多 bbox 時加入 bbox_id 或流水號。
    """
    path = Path(image_filename)

    if image_record_count == 1:
        return path.name

    bbox_id = record.get("bbox_id")
    suffix = str(bbox_id).strip() if bbox_id is not None else str(sequence_number)

    return f"{path.stem}-b{suffix}{path.suffix}"


def clamp_bbox(
    bbox: Sequence[int],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """
    將 bbox 限制在圖片範圍內。
    """
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"bbox 經圖片邊界修正後無有效區域："
            f"bbox={list(bbox)}, image_size=({width}, {height})"
        )

    return x1, y1, x2, y2


def save_crop(
    source_path: Path,
    bbox: Sequence[int],
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source_path) as image:
        image.load()
        x1, y1, x2, y2 = clamp_bbox(bbox, image.width, image.height)
        crop = image.crop((x1, y1, x2, y2))

        # JPEG 不支援 alpha；RGBA/P 模式先轉成 RGB。
        if destination.suffix.lower() in {".jpg", ".jpeg"} and crop.mode != "RGB":
            crop = crop.convert("RGB")

        save_kwargs: Dict[str, Any] = {}
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            save_kwargs = {
                "quality": 95,
                "subsampling": 0,
                "optimize": False,
            }

        crop.save(destination, **save_kwargs)
        crop.close()


def copy_roi_image(
    source_path: Path,
    destination: Path,
    overwrite: bool,
) -> bool:
    """
    複製完整原圖到 image/roi。
    回傳 True 表示實際寫入，False 表示因檔案已存在而略過。
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        return False

    shutil.copy2(source_path, destination)
    return True



def count_nonempty_jsonl_lines(paths: Iterable[Path]) -> int:
    """計算所有輸入 JSONL 的非空白資料行，供 tqdm 顯示總進度。"""
    total = 0
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"找不到輸入 JSONL：{path}")

        with path.open("r", encoding="utf-8-sig") as fp:
            total += sum(1 for line in fp if line.strip())

    return total


def collect_unique_records(
    input_paths: Iterable[Path],
    strict: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    input_paths = list(input_paths)
    unique_records: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    stats = {
        "lines_read": 0,
        "unique_records": 0,
        "duplicates_removed": 0,
        "invalid_records": 0,
    }

    total_records = count_nonempty_jsonl_lines(input_paths)

    with tqdm(
        total=total_records,
        desc="讀取／合併／去重 JSONL",
        unit="records",
        dynamic_ncols=True,
        leave=True,
    ) as progress:
        for input_path in input_paths:
            progress.set_postfix(
                file=input_path.name,
                unique=stats["unique_records"],
                duplicate=stats["duplicates_removed"],
                refresh=True,
            )

            for line_number, record in iter_jsonl(input_path):
                stats["lines_read"] += 1
                progress.update(1)

                try:
                    image_id = str(record.get("image_id", "")).strip()
                    if not image_id:
                        raise ValueError("缺少 image_id。")

                    record["bbox"] = normalize_bbox(record.get("bbox"))
                    record["expression"] = normalize_expression(
                        record.get("expression")
                    )

                    key = duplicate_key(record)
                    if key in seen_keys:
                        stats["duplicates_removed"] += 1
                        continue

                    seen_keys.add(key)

                    # 保留來源 JSONL，供後續解析相對圖片路徑。
                    record["_source_jsonl"] = str(input_path.resolve())
                    unique_records.append(record)
                    stats["unique_records"] += 1

                except Exception as exc:
                    stats["invalid_records"] += 1
                    message = (
                        f"略過無效資料：{input_path} "
                        f"第 {line_number} 行；原因：{exc}"
                    )
                    if strict:
                        raise RuntimeError(message) from exc
                    logging.warning(message)

                finally:
                    # 降低刷新頻率，避免大量資料時拖慢執行。
                    if stats["lines_read"] % 100 == 0:
                        progress.set_postfix(
                            file=input_path.name,
                            unique=stats["unique_records"],
                            duplicate=stats["duplicates_removed"],
                            invalid=stats["invalid_records"],
                            refresh=False,
                        )

    return unique_records, stats

def process_records(
    records: Sequence[Dict[str, Any]],
    output_path: Path,
    missing_output_path: Path,
    roi_dir: Path,
    crop_dir: Path,
    image_root: Optional[Path],
    name_index: Mapping[str, List[Path]],
    stem_index: Mapping[str, List[Path]],
    overwrite: bool,
    strict: bool,
) -> Dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    missing_output_path.parent.mkdir(parents=True, exist_ok=True)
    roi_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    image_counts = Counter(
        str(record.get("image_id", "")).strip()
        for record in records
    )
    image_sequence: Dict[str, int] = defaultdict(int)

    stats = {
        "records_written": 0,
        "records_failed": 0,
        "roi_written": 0,
        "roi_skipped_existing": 0,
        "crops_written": 0,
        "crops_skipped_existing": 0,
        "missing_images": 0,
        "other_failures": 0,
    }

    with (
        output_path.open("w", encoding="utf-8") as output_fp,
        missing_output_path.open("w", encoding="utf-8") as missing_fp,
        tqdm(
            records,
            total=len(records),
            desc="複製 ROI／裁切 Crop／寫入 JSONL",
            unit="records",
            dynamic_ncols=True,
            leave=True,
        ) as progress,
    ):
        for record in progress:
            try:
                source_jsonl = Path(record["_source_jsonl"])
                source_path = resolve_source_image(
                    record,
                    source_jsonl,
                    image_root,
                    name_index,
                    stem_index,
                )

                image_id = str(record["image_id"]).strip()
                image_filename = safe_image_filename(image_id, source_path)

                # 完整圖片放在 ./image/roi。
                roi_path = roi_dir / image_filename
                if copy_roi_image(source_path, roi_path, overwrite):
                    stats["roi_written"] += 1
                else:
                    stats["roi_skipped_existing"] += 1

                # bbox crop 放在 ./image/crop。
                image_sequence[image_id] += 1
                crop_filename = make_crop_filename(
                    image_filename=image_filename,
                    record=record,
                    image_record_count=image_counts[image_id],
                    sequence_number=image_sequence[image_id],
                )
                crop_path = crop_dir / crop_filename

                if overwrite or not crop_path.exists():
                    save_crop(
                        source_path=source_path,
                        bbox=record["bbox"],
                        destination=crop_path,
                    )
                    stats["crops_written"] += 1
                else:
                    stats["crops_skipped_existing"] += 1

                output_record = {
                    key: value
                    for key, value in record.items()
                    if key != "_source_jsonl"
                }

                # 統一輸出成 POSIX 相對路徑。
                output_record["image"] = (
                    Path("image") / "roi" / image_filename
                ).as_posix()

                output_fp.write(
                    json.dumps(output_record, ensure_ascii=False)
                )
                output_fp.write("\n")
                stats["records_written"] += 1

            except Exception as exc:
                stats["records_failed"] += 1
                if isinstance(exc, FileNotFoundError):
                    stats["missing_images"] += 1
                else:
                    stats["other_failures"] += 1

                failure_record = {
                    "image_id": record.get("image_id"),
                    "image": record.get("image"),
                    "bbox": record.get("bbox"),
                    "bbox_id": record.get("bbox_id"),
                    "source_jsonl": record.get("_source_jsonl"),
                    "reason": str(exc),
                }
                missing_fp.write(json.dumps(failure_record, ensure_ascii=False))
                missing_fp.write("\n")

                message = (
                    f"略過資料：image_id={record.get('image_id')!r}；原因：{exc}"
                )
                if strict:
                    raise RuntimeError(message) from exc
                logging.warning(message)

            finally:
                processed = (
                    stats["records_written"]
                    + stats["records_failed"]
                )
                if processed % 25 == 0 or processed == len(records):
                    progress.set_postfix(
                        written=stats["records_written"],
                        failed=stats["records_failed"],
                        roi=stats["roi_written"],
                        crop=stats["crops_written"],
                        refresh=False,
                    )

    return stats


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = parse_args()

    try:
        input_paths = [path.expanduser().resolve() for path in args.inputs]
        output_path = args.output.expanduser().resolve()
        missing_output_path = args.missing_output.expanduser().resolve()
        roi_dir = args.roi_dir.expanduser().resolve()
        crop_dir = args.crop_dir.expanduser().resolve()
        image_root = (
            args.image_root.expanduser().resolve()
            if args.image_root is not None
            else None
        )

        records, merge_stats = collect_unique_records(
            input_paths=input_paths,
            strict=args.strict,
        )

        image_roots = collect_image_roots(input_paths, image_root)
        if not image_roots:
            logging.warning(
                "找不到可建立索引的圖片目錄；請使用 --image-root 指定原始圖片目錄。"
            )
        name_index, stem_index = build_image_index(
            image_roots,
            excluded_roots=[roi_dir, crop_dir],
        )

        logging.info(
            "合併完成：讀取 %d 筆、保留 %d 筆、移除重複 %d 筆、"
            "無效資料 %d 筆。",
            merge_stats["lines_read"],
            merge_stats["unique_records"],
            merge_stats["duplicates_removed"],
            merge_stats["invalid_records"],
        )

        process_stats = process_records(
            records=records,
            output_path=output_path,
            missing_output_path=missing_output_path,
            roi_dir=roi_dir,
            crop_dir=crop_dir,
            image_root=image_root,
            name_index=name_index,
            stem_index=stem_index,
            overwrite=args.overwrite,
            strict=args.strict,
        )

        logging.info("處理完成。")
        for key, value in process_stats.items():
            logging.info("%s = %d", key, value)

        logging.info("refpath.jsonl：%s", output_path)
        logging.info("ROI 目錄：%s", roi_dir)
        logging.info("Crop 目錄：%s", crop_dir)
        logging.info("缺圖／失敗清單：%s", missing_output_path)

        return 0

    except KeyboardInterrupt:
        logging.error("使用者中止執行。")
        return 130
    except Exception as exc:
        logging.exception("程式執行失敗：%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())