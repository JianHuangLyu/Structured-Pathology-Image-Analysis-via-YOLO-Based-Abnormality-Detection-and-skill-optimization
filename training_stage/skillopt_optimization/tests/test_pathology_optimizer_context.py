from __future__ import annotations

import unittest

from skillopt.envs.pathology_morphology.optimizer_context import (
    MAX_ITEM_CHARS,
    format_pathology_item,
    format_pathology_minibatch,
)


class PathologyOptimizerContextTests(unittest.TestCase):
    def sample(self, item_id: str = "case-1") -> dict:
        return {
            "id": item_id,
            "hard": 0,
            "soft": 0.25,
            "task_type": "pathology_morphology",
            "failure_tags": ["output_schema_violation"],
            "component_scores": {"schema_validity": 0.0},
            "schema_errors": ["$.Image_Quality.Focus: expected string"],
            "scored_output_paths": ["Findings.Target"],
            "student_output": {
                "Findings": {"Target": {"Cell_Size": "Large"}}
            },
            "reference_output": {
                "Findings": {"Target": {"Cell_Size": "Small"}}
            },
            "predicted_answer": "must-not-repeat-" + "x" * 100_000,
            "reference_text": "must-not-repeat-" + "y" * 100_000,
        }

    def test_compact_item_keeps_actionable_diagnostics(self) -> None:
        text = format_pathology_item(self.sample())

        self.assertLessEqual(len(text), MAX_ITEM_CHARS)
        self.assertIn("output_schema_violation", text)
        self.assertIn("Image_Quality.Focus", text)
        self.assertIn("Findings.Target.Cell_Size", text)
        self.assertIn('predicted="Large"', text)
        self.assertIn('reference="Small"', text)
        self.assertNotIn("must-not-repeat", text)

    def test_64_item_minibatch_stays_below_context_character_budget(self) -> None:
        items = [self.sample(f"case-{index}") for index in range(64)]
        text = format_pathology_minibatch(items)

        self.assertLess(len(text), 64_000)
        self.assertEqual(text.count("id=case-"), 64)
