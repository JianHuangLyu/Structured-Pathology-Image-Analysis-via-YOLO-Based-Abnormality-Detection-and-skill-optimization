from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from skillopt.engine.trainer import (
    STEP_BUFFER_MAX_CHARS,
    STEP_BUFFER_MAX_PATTERNS_PER_STEP,
    STEP_BUFFER_MAX_TASK_IDS_PER_PATTERN,
    _extract_failure_patterns,
    _format_step_buffer,
)
from skillopt.gradient.reflect import run_error_analyst_minibatch


class TrainerStepBufferTests(unittest.TestCase):
    @patch(
        "skillopt.gradient.reflect.chat_optimizer",
        side_effect=RuntimeError("optimizer unavailable"),
    )
    def test_optimizer_transport_failure_is_not_silently_skipped(self, _) -> None:
        item = {
            "id": "case-1",
            "hard": 0,
            "soft": 0.0,
            "task_type": "pathology_morphology",
        }

        with redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "optimizer unavailable"):
                run_error_analyst_minibatch(
                    "current skill",
                    [item],
                    "/missing/predictions",
                )

    def test_large_failure_group_keeps_counts_and_sample_ids(self) -> None:
        results = [
            {
                "id": f"refpath_{index:024x}",
                "hard": 0,
                "fail_reason": "output_schema_violation: invalid report",
            }
            for index in range(2048)
        ]

        patterns = _extract_failure_patterns(results, "/missing/step")

        self.assertEqual(len(patterns), 1)
        self.assertEqual(patterns[0]["count"], 2048)
        self.assertEqual(
            len(patterns[0]["task_ids"]),
            STEP_BUFFER_MAX_TASK_IDS_PER_PATTERN,
        )
        self.assertEqual(patterns[0]["task_ids_omitted"], 2044)
        self.assertLess(len(json.dumps(patterns)), 2_000)

    def test_legacy_unbounded_digest_is_safe_to_resume(self) -> None:
        entry = {
            "step": 2,
            "action": "reject",
            "n_total": 2048,
            "n_fail": 2048,
            "failure_patterns": [{
                "pattern": "output_schema_violation",
                "count": 2048,
                "task_ids": [f"refpath_{index:024x}" for index in range(2048)],
            }],
            "rejected_edits": [{
                "op": "append",
                "target": "",
                "content": "long rejected instruction " * 1000,
            }],
            "score_before": 0.5,
            "score_after": 0.4,
        }

        text = _format_step_buffer([entry])

        self.assertLessEqual(len(text), STEP_BUFFER_MAX_CHARS)
        self.assertIn("×2048", text)
        self.assertIn("(+2044 more)", text)
        self.assertIn("long rejected instruction", text)
        self.assertNotIn(f"refpath_{2047:024x}", text)

    def test_global_budget_prefers_recent_steps(self) -> None:
        entries = []
        for step in range(1, 53):
            entries.append({
                "step": step,
                "action": "reject",
                "n_total": 2048,
                "n_fail": 2048,
                "failure_patterns": [
                    {
                        "pattern": f"pattern {index} " + "x" * 400,
                        "count": 256,
                        "task_ids": [f"case-{step}-{index}-{item}" for item in range(20)],
                    }
                    for index in range(STEP_BUFFER_MAX_PATTERNS_PER_STEP + 5)
                ],
            })

        text = _format_step_buffer(entries)

        self.assertLessEqual(len(text), STEP_BUFFER_MAX_CHARS)
        self.assertIn("Older step summaries omitted:", text)
        self.assertIn("### Step 52", text)
        self.assertNotIn("### Step 1 ", text)


if __name__ == "__main__":
    unittest.main()
