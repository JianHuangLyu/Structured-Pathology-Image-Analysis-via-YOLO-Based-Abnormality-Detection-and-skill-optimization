import json
import tempfile
import unittest
from pathlib import Path

from Tools.switch_slurm_wallet import (
    WalletSwitchError,
    checkpoint_status,
    checkpoint_step,
    parse_job_argument,
    replacement_command,
)


class SwitchSlurmWalletTests(unittest.TestCase):
    def _checkpoint(self, root: Path, name: str, step: int) -> Path:
        skill = root / f"skill_v{step:04d}.md"
        skill.write_text("checkpoint\n", encoding="utf-8")
        state = root / f"{name}.json"
        state.write_text(
            json.dumps(
                {
                    "last_completed_step": step,
                    "current_skill_path": str(skill),
                }
            ),
            encoding="utf-8",
        )
        return state

    def test_checkpoint_status_requires_every_cell_to_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._checkpoint(root, "first", 11)
            second = self._checkpoint(root, "second", 20)
            ready, rows = checkpoint_status(
                {str(first): 10, str(second): 20}, advances=1
            )
            self.assertFalse(ready)
            self.assertEqual([row["ready"] for row in rows], [True, False])

            self._checkpoint(root, "second", 21)
            ready, _ = checkpoint_status(
                {str(first): 10, str(second): 20}, advances=1
            )
            self.assertTrue(ready)

    def test_checkpoint_rejects_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "runtime_state.json"
            state.write_text(
                json.dumps(
                    {
                        "last_completed_step": 3,
                        "current_skill_path": str(Path(tmp) / "missing.md"),
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(WalletSwitchError):
                checkpoint_step(state)

    def test_replacement_command_overrides_account_and_dependency(self):
        original = (
            "sbatch -A OLD --dependency=afterok:7 --parsable "
            "--job-name=skillopt-skill-2x main.sh --profile one_week"
        )
        command = replacement_command(
            original,
            new_account="NEW123",
            old_job_id="42",
        )
        self.assertEqual(command[0:4], [
            "sbatch",
            "--account=NEW123",
            "--parsable",
            "--dependency=afterany:42",
        ])
        self.assertNotIn("OLD", command)
        self.assertNotIn("--dependency=afterok:7", command)
        self.assertEqual(command.count("--parsable"), 1)
        self.assertIn("main.sh", command)

    def test_parse_job_argument_is_strict(self):
        self.assertEqual(parse_job_argument("skill=237143"), ("skill", "237143"))
        with self.assertRaises(Exception):
            parse_job_argument("other=237143")


if __name__ == "__main__":
    unittest.main()
