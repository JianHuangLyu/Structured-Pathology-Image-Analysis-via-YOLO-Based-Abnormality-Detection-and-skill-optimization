import json
import unittest

from skillopt.envs.pathology_morphology.evaluator import (
    evaluate_output,
    scoring_path_is_applicable,
)
from Tools.generate_teacher_references import normalize_conditional_findings


MODULE_NAME = "Epithelial_and_Glandular_Architecture"
MODULE_PATH = (
    "Findings.Conditional_Findings.Module_Findings."
    f"{MODULE_NAME}"
)


def reference_with_modules(*module_names: str) -> dict:
    return {
        "Findings": {
            "Conditional_Findings": {
                "Activated_Modules": list(module_names),
                "Module_Findings": {
                    name: {
                        "Value": "present",
                        "Status": "Present",
                        "Supporting_Visible_Evidence": ["visible"],
                    }
                    for name in module_names
                },
            }
        },
        "Morphological_Summary": {},
    }


class ConditionalScoringTests(unittest.TestCase):
    def test_unactivated_module_path_is_not_applicable(self) -> None:
        reference = reference_with_modules()

        self.assertFalse(scoring_path_is_applicable(reference, MODULE_PATH))

    def test_activated_module_path_is_applicable(self) -> None:
        reference = reference_with_modules(MODULE_NAME)

        self.assertTrue(scoring_path_is_applicable(reference, MODULE_PATH))

    def test_evaluator_skips_unactivated_module_path(self) -> None:
        reference = reference_with_modules()

        result = evaluate_output(
            json.dumps(reference),
            reference,
            {"type": "object"},
            [MODULE_PATH],
        )

        self.assertEqual(result["hard"], 1)
        self.assertEqual(result["scored_output_paths"], [])

    def test_evaluator_rejects_missing_activated_module(self) -> None:
        reference = reference_with_modules(MODULE_NAME)
        del reference["Findings"]["Conditional_Findings"]["Module_Findings"][
            MODULE_NAME
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Reference output is missing configured scoring path",
        ):
            evaluate_output(
                json.dumps(reference),
                reference,
                {"type": "object"},
                [MODULE_PATH],
            )

    def test_normalizer_wraps_flat_single_module_findings(self) -> None:
        reference = reference_with_modules(MODULE_NAME)
        flat_findings = reference["Findings"]["Conditional_Findings"][
            "Module_Findings"
        ][MODULE_NAME]
        reference["Findings"]["Conditional_Findings"]["Module_Findings"] = (
            flat_findings
        )

        normalized, repairs = normalize_conditional_findings(
            reference,
            {MODULE_NAME},
        )

        self.assertTrue(repairs)
        self.assertEqual(
            normalized["Findings"]["Conditional_Findings"][
                "Module_Findings"
            ][MODULE_NAME],
            flat_findings,
        )

    def test_normalizer_clears_activated_modules_when_findings_are_empty(
        self,
    ) -> None:
        reference = reference_with_modules(MODULE_NAME)
        reference["Findings"]["Conditional_Findings"]["Module_Findings"] = {}

        normalized, repairs = normalize_conditional_findings(
            reference,
            {MODULE_NAME},
        )

        self.assertTrue(repairs)
        self.assertEqual(
            normalized["Findings"]["Conditional_Findings"][
                "Activated_Modules"
            ],
            [],
        )


if __name__ == "__main__":
    unittest.main()
