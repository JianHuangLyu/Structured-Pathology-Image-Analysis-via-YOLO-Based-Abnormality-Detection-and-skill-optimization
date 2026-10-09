#!/usr/bin/env python3
"""Deterministic validator for the SkillOpt pathology image analysis project."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml


REQUIRED_SKILL_FIELDS = ("Skill_Name", "Description", "Task", "Assess", "Rules", "Output")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def parse_skill(path: Path):
    text = path.read_text(encoding="utf-8")
    missing = [field for field in REQUIRED_SKILL_FIELDS if not re.search(rf"(?m)^{re.escape(field)}:\s*", text)]
    name_match = re.search(r"(?m)^Skill_Name:\s*(\S+)\s*$", text)
    output_match = re.search(r"(?ms)^Output:\s*\n(?P<body>.*)$", text)
    outputs = []
    if output_match:
        outputs = re.findall(r"(?m)^-\s+([A-Za-z0-9_]+)\s*$", output_match.group("body"))
    return {
        "text": text,
        "name": name_match.group(1) if name_match else None,
        "outputs": outputs,
        "missing": missing,
    }


def resolve_ref(schema, node):
    seen = set()
    while isinstance(node, dict) and "$ref" in node:
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            break
        seen.add(ref)
        target = schema
        for part in ref[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        node = target
    return node


def schema_allows_path(schema, dotted_path):
    node = schema
    for segment in dotted_path.split("."):
        node = resolve_ref(schema, node)
        properties = node.get("properties", {}) if isinstance(node, dict) else {}
        if segment in properties:
            node = properties[segment]
            continue
        additional = node.get("additionalProperties") if isinstance(node, dict) else None
        if isinstance(additional, dict):
            node = additional
            continue
        return False
    return True


def collect_scored_schema_paths(schema):
    paths = set()

    def walk(node, prefix=""):
        if isinstance(node, dict) and node.get("$ref", "").endswith("/$defs/finding"):
            paths.add(prefix)
            return
        node = resolve_ref(schema, node)
        if not isinstance(node, dict):
            return
        properties = node.get("properties")
        if isinstance(properties, dict):
            for key, child in properties.items():
                child_path = f"{prefix}.{key}" if prefix else key
                walk(child, child_path)
            return
        if prefix:
            paths.add(prefix)

    walk(schema)
    return paths


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-skill-change",
        action="append",
        default=[],
        metavar="FILENAME",
        help="Allow an intentionally optimized Skill to differ from its baseline hash.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    prompt_dir = root / "Prompt"
    skill_dir = root / "Skills"
    errors = []

    try:
        schema = load_json(prompt_dir / "Output_Schema.json")
        if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            errors.append("Output_Schema.json must declare JSON Schema draft 2020-12.")
        if schema.get("type") != "object" or not isinstance(schema.get("properties"), dict):
            errors.append("Output_Schema.json must define an object with properties.")
        if not isinstance(schema.get("$defs"), dict) or "finding" not in schema.get("$defs", {}):
            errors.append("Output_Schema.json must define $defs.finding.")
    except Exception as exc:
        errors.append(f"Output_Schema.json is invalid: {exc}")
        schema = {}

    try:
        evaluation_schema = load_json(prompt_dir / "SkillOpt_Evaluation_Schema.json")
        if evaluation_schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            errors.append("SkillOpt_Evaluation_Schema.json must declare JSON Schema draft 2020-12.")
        if evaluation_schema.get("type") != "object" or not isinstance(evaluation_schema.get("properties"), dict):
            errors.append("SkillOpt_Evaluation_Schema.json must define an object with properties.")
    except Exception as exc:
        errors.append(f"SkillOpt_Evaluation_Schema.json is invalid JSON: {exc}")

    try:
        registry = load_yaml(prompt_dir / "Skill_Registry.yaml")
        mapping = load_yaml(prompt_dir / "Output_Field_Skill_Mapping.yaml")
        skillopt = load_yaml(prompt_dir / "SkillOpt_Config.yaml")
    except Exception as exc:
        errors.append(f"YAML loading failed: {exc}")
        registry = mapping = skillopt = {}

    registry_files = list(registry.get("required", []))
    registry_files += [entry.get("file") for entry in registry.get("conditional", [])]
    registry_files = [name for name in registry_files if name]
    actual_files = sorted(path.name for path in skill_dir.glob("*.md"))
    if sorted(registry_files) != actual_files:
        errors.append("Skill registry coverage does not exactly match Skills/*.md.")
    if len(actual_files) != 20:
        errors.append(f"Expected 20 Skill files; found {len(actual_files)}.")

    parsed_by_name = {}
    filename_by_skill = {}
    for filename in actual_files:
        parsed = parse_skill(skill_dir / filename)
        if parsed["missing"]:
            errors.append(f"{filename} is missing fields: {', '.join(parsed['missing'])}")
        if not parsed["name"]:
            errors.append(f"{filename} has no readable Skill_Name.")
            continue
        if parsed["name"] in parsed_by_name:
            errors.append(f"Duplicate Skill_Name: {parsed['name']}")
        if not parsed["outputs"]:
            errors.append(f"{filename} has no readable Output entries.")
        parsed_by_name[parsed["name"]] = parsed
        filename_by_skill[parsed["name"]] = filename

    mapped_paths = set(mapping.get("system_managed_fields", {}))
    field_mappings = mapping.get("field_mappings", {})
    mapped_paths.update(field_mappings)
    for path, entry in field_mappings.items():
        skill_name = entry.get("primary_skill")
        if skill_name not in parsed_by_name:
            errors.append(f"Mapping {path} references unknown Skill {skill_name}.")
            continue
        missing_outputs = sorted(set(entry.get("source_outputs", [])) - set(parsed_by_name[skill_name]["outputs"]))
        if missing_outputs:
            errors.append(f"Mapping {path} references missing outputs in {skill_name}: {missing_outputs}")
        if schema and not schema_allows_path(schema, path):
            errors.append(f"Mapped output path is not allowed by Output_Schema.json: {path}")

    conditional_mappings = mapping.get("conditional_module_mappings", {})
    registry_conditional_names = {
        parse_skill(skill_dir / entry["file"])["name"]
        for entry in registry.get("conditional", [])
        if entry.get("file") and (skill_dir / entry["file"]).exists()
    }
    if set(conditional_mappings) != registry_conditional_names:
        errors.append("Conditional module mappings do not exactly match conditional registry Skills.")
    for skill_name, entry in conditional_mappings.items():
        if skill_name not in parsed_by_name:
            errors.append(f"Conditional mapping references unknown Skill {skill_name}.")
            continue
        missing_outputs = sorted(set(entry.get("source_outputs", [])) - set(parsed_by_name[skill_name]["outputs"]))
        if missing_outputs:
            errors.append(f"Conditional mapping references missing outputs in {skill_name}: {missing_outputs}")
        if schema and not schema_allows_path(schema, entry.get("output_path", "")):
            errors.append(f"Conditional output path is not allowed by Output_Schema.json: {entry.get('output_path')}")

    scoring_scopes = mapping.get("skillopt_scoring_scopes", {})
    if set(scoring_scopes) != set(parsed_by_name):
        errors.append("SkillOpt scoring scopes do not exactly cover all Skill_Name values.")
    for skill_name, entry in scoring_scopes.items():
        for path in entry.get("score_paths", []):
            if schema and not schema_allows_path(schema, path):
                errors.append(f"SkillOpt score path is not allowed by Output_Schema.json: {skill_name}: {path}")

    if schema:
        schema_paths = collect_scored_schema_paths(schema)
        missing_mappings = sorted(schema_paths - mapped_paths)
        if missing_mappings:
            errors.append(f"Output schema paths without a field or system mapping: {missing_mappings}")

    weights = skillopt.get("env", {}).get("score_weights", {})
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
        errors.append("SkillOpt evaluation weights must sum to 1.0.")

    try:
        integrity = load_json(prompt_dir / "Skills_Integrity.json")
        expected_hashes = integrity.get("files", {})
        if set(expected_hashes) != set(actual_files):
            errors.append("Skills_Integrity.json does not exactly cover Skills/*.md.")
        allowed = set(args.allow_skill_change)
        unknown_allowed = allowed - set(actual_files)
        if unknown_allowed:
            errors.append(f"Unknown --allow-skill-change filename(s): {sorted(unknown_allowed)}")
        for filename, expected in expected_hashes.items():
            if filename not in allowed and (skill_dir / filename).exists():
                actual = sha256(skill_dir / filename)
                if actual != expected:
                    errors.append(f"Skill content changed unexpectedly: {filename}")
    except Exception as exc:
        errors.append(f"Skills_Integrity.json validation failed: {exc}")

    if errors:
        print("PROJECT VALIDATION: FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PROJECT VALIDATION: PASSED")
    print(f"- Skills validated: {len(actual_files)}")
    print(f"- Core/system output mappings: {len(mapped_paths)}")
    print(f"- Conditional module mappings: {len(conditional_mappings)}")
    print(f"- SkillOpt scoring scopes: {len(scoring_scopes)}")
    print("- User-supplied Skill bytes: unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
