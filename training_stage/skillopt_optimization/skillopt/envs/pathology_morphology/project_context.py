from __future__ import annotations

import json
import re
from pathlib import Path

import yaml


REQUIRED_SKILL_FIELDS = ("Skill_Name", "Description", "Task", "Assess", "Rules", "Output")
REQUIRED_PROMPT_PATTERNS = {
    "schema_path": re.compile(r"\bOUTPUT_SCHEMA_PATH\b"),
    "single_json_object": re.compile(r"Return\s+one\s+JSON\s+object", re.IGNORECASE),
    "prohibited_outputs": re.compile(r"Do\s+not\s+output\s+or\s+infer", re.IGNORECASE),
}


def parse_skill_contract(text: str) -> dict:
    name_match = re.search(r"(?m)^Skill_Name:\s*(\S+)\s*$", text)
    outputs = []
    output_match = re.search(r"(?m)^Output:\s*$", text)
    if output_match:
        started = False
        for line in text[output_match.end():].splitlines():
            match = re.fullmatch(r"\s*-\s+([A-Za-z0-9_]+)\s*", line)
            if match:
                started = True
                outputs.append(match.group(1))
            elif started and line.strip():
                break
    missing = [
        field
        for field in REQUIRED_SKILL_FIELDS
        if not re.search(rf"(?m)^{re.escape(field)}:\s*", text)
    ]
    return {
        "skill_name": name_match.group(1) if name_match else "",
        "outputs": outputs,
        "missing_fields": missing,
    }


class ProjectContext:
    """Compose a Student candidate Prompt or Skill into locked project controls."""

    def __init__(
        self,
        project_root: str,
        target_skill_filename: str,
        target_component: str = "skill",
    ):
        self.root = Path(project_root).resolve()
        self.prompt_dir = self.root / "Prompt"
        self.skill_dir = self.root / "Skills"
        self.target_component = str(target_component or "skill").strip().lower()
        if self.target_component not in {"skill", "prompt"}:
            raise ValueError("target_component must be `skill` or `prompt`.")
        self.target_skill_filename = target_skill_filename
        self.target_path = (
            self.prompt_dir / "Prompt.md"
            if self.target_component == "prompt"
            else self.skill_dir / target_skill_filename
        )
        if not self.target_path.is_file():
            raise FileNotFoundError(
                f"Target {self.target_component} does not exist: {self.target_path}"
            )

        self.registry = self._load_yaml("Skill_Registry.yaml")
        self.mapping = self._load_yaml("Output_Field_Skill_Mapping.yaml")
        self.schema = self._load_json("Output_Schema.json")
        self.baseline_text = self.target_path.read_text(encoding="utf-8")
        self.baseline_contract = (
            parse_skill_contract(self.baseline_text)
            if self.target_component == "skill"
            else {}
        )

        ordered = list(self.registry.get("required", []))
        ordered.extend(
            entry["file"]
            for entry in self.registry.get("conditional", [])
            if isinstance(entry, dict) and entry.get("file")
        )
        self.skill_files = list(dict.fromkeys(ordered))
        missing = [name for name in self.skill_files if not (self.skill_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Registry references missing Skills: {missing}")

    def _load_yaml(self, filename: str):
        with (self.prompt_dir / filename).open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def _load_json(self, filename: str):
        with (self.prompt_dir / filename).open(encoding="utf-8") as handle:
            return json.load(handle)

    @property
    def target_skill_name(self) -> str:
        if self.target_component == "prompt":
            return "Prompt.md"
        return self.baseline_contract["skill_name"]

    @property
    def scoring_paths(self) -> list[str]:
        scopes = self.mapping.get("skillopt_scoring_scopes", {})
        if self.target_component == "prompt":
            paths: list[str] = []
            for entry in scopes.values():
                for path in entry.get("score_paths", []):
                    if path not in paths:
                        paths.append(path)
            if not paths:
                raise ValueError("No SkillOpt scoring paths are mapped for Prompt tuning.")
            return paths
        entry = scopes.get(self.target_skill_name, {})
        paths = entry.get("score_paths", [])
        if not paths:
            raise ValueError(f"No SkillOpt score paths mapped for {self.target_skill_name}.")
        return list(paths)

    def validate_candidate_contract(self, candidate_text: str) -> list[str]:
        if self.target_component == "prompt":
            errors = []
            if not candidate_text.strip():
                errors.append("Prompt candidate is empty")
            for name, pattern in REQUIRED_PROMPT_PATTERNS.items():
                if not pattern.search(candidate_text):
                    errors.append(f"Prompt lost required contract: {name}")
            return errors
        contract = parse_skill_contract(candidate_text)
        errors = []
        if contract["missing_fields"]:
            errors.append(f"missing Skill fields: {contract['missing_fields']}")
        if contract["skill_name"] != self.baseline_contract["skill_name"]:
            errors.append("Skill_Name changed")
        if not contract["outputs"] or contract["outputs"] != self.baseline_contract["outputs"]:
            errors.append("Output contract changed")
        return errors

    def compose_system_prompt(self, candidate_text: str) -> str:
        main_prompt = (
            candidate_text
            if self.target_component == "prompt"
            else (self.prompt_dir / "Prompt.md").read_text(encoding="utf-8")
        )
        sections = [
            "# Pathology Image Auxiliary Analysis Controls",
            "## Main Prompt\n" + main_prompt,
            "## Global Rules\n" + (self.prompt_dir / "Global_Rules.md").read_text(encoding="utf-8"),
            "## Skill Registry\n```yaml\n"
            + (self.prompt_dir / "Skill_Registry.yaml").read_text(encoding="utf-8")
            + "\n```",
            "## Output JSON Schema\n```json\n"
            + json.dumps(self.schema, ensure_ascii=False, indent=2)
            + "\n```",
            "## Output Field-to-Skill Mapping\n```yaml\n"
            + (self.prompt_dir / "Output_Field_Skill_Mapping.yaml").read_text(encoding="utf-8")
            + "\n```",
            "# Available Pathology Skills",
        ]
        for filename in self.skill_files:
            content = (
                candidate_text
                if (
                    self.target_component == "skill"
                    and filename == self.target_skill_filename
                )
                else (self.skill_dir / filename).read_text(encoding="utf-8")
            )
            sections.append(f"## Skill File: {filename}\n{content}")

        sections.append(
            "# Final Runtime Requirement\n"
            "Use only the controls and Skills above. Return exactly one JSON object conforming to the supplied Output JSON Schema. "
            "Do not wrap it in Markdown and do not add commentary before or after it."
        )
        return "\n\n".join(sections)
