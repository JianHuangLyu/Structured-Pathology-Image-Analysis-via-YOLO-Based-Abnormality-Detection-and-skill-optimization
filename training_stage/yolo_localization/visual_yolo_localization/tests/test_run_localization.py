from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from PIL import Image


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

import run_localization as app  # noqa: E402


class FakeResult:
    def __init__(self, path: str) -> None:
        self.path = path
        self.boxes = None
        self.names = {}


class EmptyFakeYOLO:
    alive = 0
    max_alive = 0
    predict_kwargs = []

    @classmethod
    def reset(cls) -> None:
        cls.alive = 0
        cls.max_alive = 0
        cls.predict_kwargs = []

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        type(self).alive += 1
        type(self).max_alive = max(type(self).max_alive, type(self).alive)

    def predict(self, **kwargs):
        type(self).predict_kwargs.append(kwargs)
        for source in kwargs["source"]:
            yield FakeResult(source)

    def __del__(self) -> None:
        type(self).alive -= 1


class ExtraResultFakeYOLO(EmptyFakeYOLO):
    def predict(self, **kwargs):
        type(self).predict_kwargs.append(kwargs)
        for source in kwargs["source"]:
            yield FakeResult(source)
        yield FakeResult(kwargs["source"][-1])


class IoUTests(unittest.TestCase):
    def test_identical_boxes_have_one_iou(self) -> None:
        self.assertEqual(app.bbox_iou((1, 2, 5, 8), (1, 2, 5, 8)), 1.0)

    def test_disjoint_boxes_have_zero_iou(self) -> None:
        self.assertEqual(app.bbox_iou((0, 0, 2, 2), (3, 3, 5, 5)), 0.0)

    def test_partial_overlap(self) -> None:
        self.assertAlmostEqual(
            app.bbox_iou((0, 0, 2, 2), (1, 1, 3, 3)),
            1.0 / 7.0,
        )

    def test_best_match_is_one_based(self) -> None:
        ground_truths = [
            app.GroundTruth((0, 0, 2, 2), "a", 1),
            app.GroundTruth((10, 10, 20, 20), "b", 2),
        ]
        index, score = app.best_gt_match((11, 11, 19, 19), ground_truths)
        self.assertEqual(index, 2)
        self.assertAlmostEqual(score or 0.0, 0.64)


class DrawingTests(unittest.TestCase):
    def test_boxes_touching_image_boundary_keep_right_and_bottom_edges(self) -> None:
        bbox = (1.0, 1.0, 10.0, 10.0)

        solid_image = Image.new("RGB", (10, 10), "white")
        solid_draw = app.ImageDraw.Draw(solid_image)
        solid_draw.rectangle(
            app.drawable_box(bbox, 10, 10), outline=app.RED, width=1
        )
        self.assertEqual(solid_image.getpixel((9, 5)), app.RED)
        self.assertEqual(solid_image.getpixel((5, 9)), app.RED)

        dashed_image = Image.new("RGB", (10, 10), "white")
        dashed_draw = app.ImageDraw.Draw(dashed_image)
        app.draw_dashed_rectangle(
            dashed_draw,
            bbox,
            app.RED,
            width=1,
            image_width=10,
            image_height=10,
        )
        self.assertEqual(dashed_image.getpixel((9, 5)), app.RED)
        self.assertEqual(dashed_image.getpixel((5, 9)), app.RED)


class InputTests(unittest.TestCase):
    def test_jsonl_accumulates_multiple_boxes_for_one_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            annotation_path = Path(temporary_dir) / "experiments.jsonl"
            records = [
                {"image": "sample.jpg", "bbox": [1, 2, 10, 20]},
                {
                    "image": "old/prefix/sample.jpg",
                    "bbox": [30, 40, 50, 60],
                    "class_name": "tumor",
                },
            ]
            annotation_path.write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )
            grouped = app.read_annotations(annotation_path, "abnormal_region")

        self.assertEqual(len(grouped["sample.jpg"]), 2)
        self.assertEqual(grouped["sample.jpg"][0].class_name, "abnormal_region")
        self.assertEqual(grouped["sample.jpg"][1].class_name, "tumor")

    def test_bbox_is_clipped_to_real_image_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            image_path = Path(temporary_dir) / "sample.png"
            Image.new("RGB", (100, 80), "white").save(image_path)
            annotations = {
                "sample.png": [
                    app.GroundTruth((-10, 5, 120, 90), "abnormal_region", 1)
                ]
            }
            items = app.prepare_image_items([image_path], annotations)

        self.assertEqual(items[0].ground_truths[0].bbox, (0.0, 5, 100.0, 80.0))

    def test_output_naming_yields_ten_images_for_nine_models(self) -> None:
        image = Path("case.jpg")
        models = [Path(f"backbone_{index}.pt") for index in range(9)]
        paths = app.intended_output_paths(Path("results"), [image], models)
        image_names = [
            path.name for path in paths if path.suffix.lower() in app.IMAGE_EXTENSIONS
        ]
        self.assertEqual(len(image_names), 10)
        self.assertIn("case_GT.jpg", image_names)
        self.assertIn("case_backbone_8.jpg", image_names)

    def test_validate_only_does_not_need_ultralytics_or_write_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            input_dir = root / "input"
            models_dir = root / "models"
            results_dir = root / "results"
            input_dir.mkdir()
            models_dir.mkdir()
            Image.new("RGB", (64, 64), "white").save(input_dir / "sample.jpg")
            (input_dir / "experiments.jsonl").write_text(
                '{"image":"sample.jpg","bbox":[4,5,30,40]}',
                encoding="utf-8",
            )
            for index in range(9):
                (models_dir / f"model_{index}.pt").touch()

            status = app.main(
                [
                    "--input-dir",
                    str(input_dir),
                    "--models-dir",
                    str(models_dir),
                    "--output-dir",
                    str(results_dir),
                    "--validate-only",
                ]
            )

            self.assertEqual(status, 0)
            self.assertFalse(results_dir.exists())


class EndToEndTests(unittest.TestCase):
    def create_fixture(self, root: Path):
        input_dir = root / "input"
        models_dir = root / "models"
        results_dir = root / "results"
        input_dir.mkdir()
        models_dir.mkdir()
        Image.new("RGB", (64, 64), "white").save(input_dir / "sample.jpg")
        (input_dir / "experiments.jsonl").write_text(
            '{"image":"sample.jpg","bbox":[4,5,30,40]}',
            encoding="utf-8",
        )
        for index in range(9):
            (models_dir / f"model_{index}.pt").touch()
        return input_dir, models_dir, results_dir

    @staticmethod
    def arguments(input_dir: Path, models_dir: Path, results_dir: Path):
        return [
            "--input-dir",
            str(input_dir),
            "--models-dir",
            str(models_dir),
            "--output-dir",
            str(results_dir),
        ]

    def test_fake_yolo_writes_exactly_ten_images_and_releases_each_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            input_dir, models_dir, results_dir = self.create_fixture(root)
            EmptyFakeYOLO.reset()

            with mock.patch.object(
                app, "load_yolo_class", return_value=EmptyFakeYOLO
            ), redirect_stdout(StringIO()):
                status = app.main(self.arguments(input_dir, models_dir, results_dir))
            gc.collect()

            image_paths = sorted(
                path
                for path in results_dir.iterdir()
                if path.suffix.lower() in app.IMAGE_EXTENSIONS
            )
            expected_names = {"sample_GT.jpg"} | {
                f"sample_model_{index}.jpg" for index in range(9)
            }
            self.assertEqual(status, 0)
            self.assertEqual({path.name for path in image_paths}, expected_names)
            self.assertEqual(len(image_paths), 10)
            for image_path in image_paths:
                with Image.open(image_path) as image:
                    image.verify()

            summary = json.loads(
                (results_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["annotated_result_images"], 10)
            self.assertEqual(set(summary["prediction_count_by_model"].values()), {0})
            self.assertEqual(
                (results_dir / "predictions.jsonl").read_text(encoding="utf-8"),
                "",
            )
            self.assertEqual(len(EmptyFakeYOLO.predict_kwargs), 9)
            self.assertTrue(
                all(call["stream"] is True for call in EmptyFakeYOLO.predict_kwargs)
            )
            self.assertEqual(EmptyFakeYOLO.max_alive, 1)
            self.assertEqual(EmptyFakeYOLO.alive, 0)
            self.assertFalse(
                any(
                    path.name.startswith(".localization-staging-")
                    for path in results_dir.iterdir()
                )
            )

    def test_extra_result_fails_without_replacing_existing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            input_dir, models_dir, results_dir = self.create_fixture(root)
            results_dir.mkdir()
            old_gt_path = results_dir / "sample_GT.jpg"
            old_gt_path.write_bytes(b"old-result")
            ExtraResultFakeYOLO.reset()
            stderr = StringIO()

            with mock.patch.object(
                app, "load_yolo_class", return_value=ExtraResultFakeYOLO
            ), redirect_stdout(StringIO()), redirect_stderr(stderr):
                status = app.main(
                    self.arguments(input_dir, models_dir, results_dir) + ["--overwrite"]
                )

            self.assertEqual(status, 1)
            self.assertIn("returned more than 1 result", stderr.getvalue())
            self.assertEqual(old_gt_path.read_bytes(), b"old-result")
            self.assertEqual(
                [path.name for path in results_dir.iterdir()], ["sample_GT.jpg"]
            )
            self.assertEqual(ExtraResultFakeYOLO.alive, 0)

    def test_commit_error_rolls_back_every_existing_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            results_dir = root / "results"
            staging_dir = results_dir / ".staging"
            results_dir.mkdir()
            staging_dir.mkdir()
            final_paths = [results_dir / "first.jpg", results_dir / "second.jpg"]
            for final_path in final_paths:
                final_path.write_bytes(f"old-{final_path.stem}".encode())
                (staging_dir / final_path.name).write_bytes(
                    f"new-{final_path.stem}".encode()
                )

            real_replace = os.replace
            failed_once = False

            def fail_second_publish(source, destination):
                nonlocal failed_once
                source_path = Path(source)
                destination_path = Path(destination)
                if (
                    not failed_once
                    and source_path == staging_dir / "second.jpg"
                    and destination_path == final_paths[1]
                ):
                    failed_once = True
                    raise OSError("simulated publish failure")
                real_replace(source, destination)

            with mock.patch.object(app.os, "replace", side_effect=fail_second_publish):
                with self.assertRaisesRegex(
                    RuntimeError, "failed to publish staged outputs"
                ):
                    app.commit_staged_outputs(
                        staging_dir, final_paths, overwrite=True
                    )

            self.assertTrue(failed_once)
            self.assertEqual(final_paths[0].read_bytes(), b"old-first")
            self.assertEqual(final_paths[1].read_bytes(), b"old-second")


if __name__ == "__main__":
    unittest.main()
