from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Tools import phi35_accelerated as accelerated
from Tools.run_phi35_accelerated_stage import eval_command, train_command


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class Phi35AcceleratedTests(unittest.TestCase):
    @unittest.skipUnless(
        (accelerated.DATASET_ROOT / "test/items.json").is_file(),
        "requires the prepared data/pathology_morphology test split",
    )
    def test_real_manifest_shards_are_disjoint_and_complete(self) -> None:
        shard_zero = accelerated.expected_shard_ids(2, 0)
        shard_one = accelerated.expected_shard_ids(2, 1)
        all_ids = {str(item["id"]) for item in accelerated.test_items()}
        self.assertEqual(len(shard_zero), 6732)
        self.assertEqual(len(shard_one), 6732)
        self.assertFalse(set(shard_zero).intersection(shard_one))
        self.assertEqual(set(shard_zero).union(shard_one), all_ids)

    def test_create_or_identical_refuses_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifact.json"
            accelerated.write_new_or_identical(path, {"value": 1})
            accelerated.write_new_or_identical(path, {"value": 1})
            with self.assertRaises(accelerated.SafetyError):
                accelerated.write_new_or_identical(path, {"value": 2})

    def test_merge_checks_coverage_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            dataset = temp / "dataset"
            items = [{"id": f"item-{index}"} for index in range(6)]
            write_json(dataset / "test/items.json", items)
            matrix = temp / "matrix"
            run_root = accelerated.component_root(matrix, "skill")
            for shard_index in range(2):
                ids = [
                    item["id"]
                    for position, item in enumerate(items)
                    if position % 2 == shard_index
                ]
                rows = [
                    {
                        "id": item_id,
                        "hard": 1,
                        "soft": 0.5,
                        "rollout_complete": True,
                        "failure_tags": [],
                    }
                    for item_id in reversed(ids)
                ]
                rows.sort(key=lambda row: row["id"])
                root = accelerated.shard_root(
                    run_root, "baseline", shard_index, 2
                )
                digest = hashlib.sha256(
                    "\n".join(row["id"] for row in rows).encode("utf-8")
                ).hexdigest()
                write_json(root / "rollouts.json", rows)
                write_json(
                    root / "eval_summary.json",
                    {
                        "eval_shard_count": 2,
                        "eval_shard_index": shard_index,
                        "item_ids_sha256": digest,
                    },
                )
            with patch.object(accelerated, "DATASET_ROOT", dataset):
                accelerated.merge_shards(matrix, "skill", "baseline", 2)
                accelerated.merge_shards(matrix, "skill", "baseline", 2)
            merged = json.loads(
                (run_root / "baseline_test/rollouts.json").read_text()
            )
            self.assertEqual(len(merged), 6)
            self.assertEqual([row["id"] for row in merged], sorted(row["id"] for row in merged))

    def test_stage_commands_keep_outputs_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            matrix = Path(temporary)
            run_root = accelerated.component_root(matrix, "prompt")
            candidate = accelerated.candidate_path(
                run_root / "student_input", "prompt"
            )
            candidate.parent.mkdir(parents=True)
            candidate.write_text("prompt", encoding="utf-8")
            eval_cmd = eval_command(
                python="python",
                matrix_root=matrix,
                component="prompt",
                stage="baseline",
                shard_index=1,
                shard_count=2,
                target_url="http://127.0.0.1:8200/v1",
            )
            self.assertIn("env.eval_shard_count=2", eval_cmd)
            self.assertIn("env.eval_shard_index=1", eval_cmd)
            self.assertIn(str(matrix), " ".join(eval_cmd))
            train_cmd = train_command(
                python="python",
                matrix_root=matrix,
                component="prompt",
                target_url="http://127.0.0.1:8200/v1",
                optimizer_url="http://127.0.0.1:8100/v1",
            )
            self.assertIn("train.batch_size=2048", train_cmd)
            self.assertIn("gradient.minibatch_size=64", train_cmd)


if __name__ == "__main__":
    unittest.main()
