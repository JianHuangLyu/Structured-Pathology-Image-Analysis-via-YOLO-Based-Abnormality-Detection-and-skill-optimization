import csv
import json
import tempfile
import unittest
from pathlib import Path

from Tools.run_automatic_experiments import CommandRunner, VLLMServer
from Tools.run_vlm_ablation import summary_row, write_matrix_summary


class AcceleratedOrchestrationTests(unittest.TestCase):
    def test_vllm_command_enables_two_local_replicas(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = VLLMServer(
                spec={
                    "key": "student",
                    "model_id": "student/model",
                    "local_snapshot": tmp,
                },
                port=8200,
                tensor_parallel_size=1,
                data_parallel_size=2,
                gpu_memory_utilization=0.9,
                max_num_seqs=16,
                startup_timeout=30,
                log_path=Path(tmp) / "vllm.log",
                dry_run=True,
                cuda_visible_devices="1,2",
            )
            command = server.command()
            index = command.index("--data-parallel-size")
            self.assertEqual(command[index + 1], "2")
            self.assertEqual(server.cuda_visible_devices, "1,2")

    def test_vllm_command_supports_phi_remote_code_and_processor_kwargs(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = VLLMServer(
                spec={
                    "key": "phi_3_5_vision",
                    "model_id": "microsoft/Phi-3.5-vision-instruct",
                    "local_snapshot": tmp,
                    "trust_remote_code": True,
                    "vllm_args": [
                        "--mm-processor-kwargs",
                        '{"num_crops":4}',
                    ],
                },
                port=8200,
                tensor_parallel_size=1,
                data_parallel_size=2,
                gpu_memory_utilization=0.9,
                max_num_seqs=16,
                startup_timeout=30,
                log_path=Path(tmp) / "vllm.log",
                dry_run=True,
                cuda_visible_devices="1,2",
            )
            command = server.command()
            self.assertIn("--trust-remote-code", command)
            index = command.index("--mm-processor-kwargs")
            self.assertEqual(command[index + 1], '{"num_crops":4}')

    def test_shards_have_independent_state_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = CommandRunner(root, dry_run=True, run_label="skill")
            prompt = CommandRunner(root, dry_run=True, run_label="prompt")
            self.assertNotEqual(skill.state_path, prompt.state_path)
            self.assertNotEqual(skill.summary_path, prompt.summary_path)
            self.assertNotEqual(skill.logs_dir, prompt.logs_dir)

    def test_summary_row_includes_baseline_and_final_schema_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pipeline_summary.json").write_text(
                json.dumps(
                    {
                        "baseline": {
                            "hard": 0.0,
                            "soft": 0.0,
                            "component_means": {
                                "field_value_similarity": 0.1,
                                "schema_validity": 0.2,
                            },
                            "failure_counts": {"output_schema_violation": 80},
                        },
                        "final": {
                            "n_items": 100,
                            "hard": 0.3,
                            "soft": 0.4,
                            "component_means": {
                                "field_value_similarity": 0.6,
                                "schema_validity": 0.7,
                            },
                            "failure_counts": {"output_schema_violation": 20},
                        },
                    }
                ),
                encoding="utf-8",
            )
            row = summary_row(
                {"key": "model_a", "model_id": "model/a"}, "skill", root
            )
            self.assertEqual(row["baseline_field_value_similarity"], 0.1)
            self.assertEqual(row["baseline_schema_validity"], 0.2)
            self.assertEqual(row["baseline_schema_violations"], 80)
            self.assertEqual(row["final_field_value_similarity"], 0.6)
            self.assertEqual(row["final_schema_validity"], 0.7)
            self.assertEqual(row["final_schema_violations"], 20)
            self.assertAlmostEqual(row["delta_field_value_similarity"], 0.5)
            self.assertAlmostEqual(row["delta_schema_validity"], 0.5)
            self.assertEqual(row["delta_schema_violations"], -60.0)

    def test_matrix_summary_merges_rows_without_losing_existing_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = {
                "student_key": "model_a",
                "component": "skill",
                "seed": 2026,
                "student_model": "model/a",
                "baseline_schema_validity": 0.25,
            }
            prompt = {
                "student_key": "model_a",
                "component": "prompt",
                "seed": 2026,
                "student_model": "model/a",
            }
            write_matrix_summary(root, [skill])
            write_matrix_summary(root, [prompt])
            payload = json.loads(
                (root / "ablation_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(payload["runs"]), 2)
            with (root / "ablation_summary.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertIn("baseline_schema_validity", csv_rows[0])
            by_component = {row["component"]: row for row in csv_rows}
            self.assertEqual(
                by_component["skill"]["baseline_schema_validity"], "0.25"
            )
            self.assertEqual(
                by_component["prompt"]["baseline_schema_validity"], ""
            )


if __name__ == "__main__":
    unittest.main()
