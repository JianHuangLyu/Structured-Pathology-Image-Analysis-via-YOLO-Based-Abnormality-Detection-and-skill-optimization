import json
import os
import tempfile
import unittest
from pathlib import Path

from Tools.generate_teacher_references_parallel import (
    ShardProgress,
    format_duration,
    load_shard_progress,
    progress_lines,
)


class TeacherReferenceProgressTests(unittest.TestCase):
    def test_format_duration(self) -> None:
        self.assertEqual(format_duration(None), "n/a")
        self.assertEqual(format_duration(9), "9s")
        self.assertEqual(format_duration(69), "1m 09s")
        self.assertEqual(format_duration(3720), "1h 02m")
        self.assertEqual(format_duration(90000), "1d 01h")

    def test_load_and_render_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_root = root / "dataset"
            log_dir = root / "logs"
            dataset_root.mkdir()
            log_dir.mkdir()
            now = 1_000.0
            for index, processed in enumerate((10, 5)):
                report = (
                    dataset_root
                    / (
                        "teacher_reference_failures."
                        f"shard_{index:03d}_of_002.json"
                    )
                )
                report.write_text(
                    json.dumps(
                        {
                            "status": "running_preflight",
                            "processed": processed,
                            "total": 20,
                            "failure_count": 0,
                        }
                    ),
                    encoding="utf-8",
                )
                os.utime(report, (now - index * 40, now - index * 40))
                log = log_dir / f"shard_{index:03d}.log"
                log.write_text("generated\n", encoding="utf-8")
                os.utime(log, (now - index * 40, now - index * 40))

            rows = load_shard_progress(
                dataset_root=dataset_root,
                log_dir=log_dir,
                workers=2,
                now=now,
            )
            self.assertEqual(rows[0].processed, 10)
            self.assertEqual(rows[1].activity_age_seconds, 40)

            lines = progress_lines(
                rows,
                elapsed_seconds=100,
                stale_after_seconds=30,
                process_returncodes=[None, None],
            )
            rendered = "\n".join(lines)
            self.assertIn("15/40 (37.5%)", rendered)
            self.assertIn("0.15 items/s", rendered)
            self.assertIn("ETA 2m 47s", rendered)
            self.assertIn("001 (40s ago)", rendered)

    def test_missing_reports_are_safe(self) -> None:
        rows = [
            ShardProgress(
                index=0,
                processed=None,
                total=None,
                status="starting",
                failure_count=0,
                activity_age_seconds=None,
            )
        ]
        rendered = "\n".join(
            progress_lines(
                rows,
                elapsed_seconds=0,
                stale_after_seconds=600,
                process_returncodes=[None],
            )
        )
        self.assertIn("waiting for shard heartbeats", rendered)
        self.assertIn("all running shards active", rendered)

    def test_resume_baseline_is_not_counted_as_new_throughput(self) -> None:
        rows = [
            ShardProgress(
                index=0,
                processed=620,
                total=1_000,
                status="running_preflight",
                failure_count=0,
                activity_age_seconds=1,
            )
        ]
        rendered = "\n".join(
            progress_lines(
                rows,
                elapsed_seconds=20,
                stale_after_seconds=600,
                process_returncodes=[None],
                rate_baseline_processed=600,
            )
        )
        self.assertIn("620/1,000 (62.0%)", rendered)
        self.assertIn("1.00 items/s", rendered)
        self.assertIn("ETA 6m 20s", rendered)
        self.assertIn("resumed from 600", rendered)


if __name__ == "__main__":
    unittest.main()
