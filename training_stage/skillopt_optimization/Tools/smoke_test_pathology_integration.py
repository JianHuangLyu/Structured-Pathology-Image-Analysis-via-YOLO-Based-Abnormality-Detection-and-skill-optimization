#!/usr/bin/env python3
"""Offline smoke test for the official SkillOpt pathology integration."""

from __future__ import annotations

import json
import copy
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def materialize_schema_example(schema: dict):
    def dereference(node: dict):
        while isinstance(node, dict) and "$ref" in node:
            target = schema
            for part in node["$ref"][2:].split("/"):
                target = target[part]
            node = target
        return node

    def build(node: dict):
        node = dereference(node)
        if "const" in node:
            return node["const"]
        if "enum" in node:
            return node["enum"][0]
        if "oneOf" in node:
            return build(node["oneOf"][0])
        value_type = node.get("type")
        if isinstance(value_type, list):
            value_type = value_type[0]
        if value_type == "object":
            properties = node.get("properties", {})
            return {
                key: build(properties[key])
                for key in node.get("required", [])
                if key in properties
            }
        if value_type == "array":
            return []
        if value_type == "string":
            return ""
        if value_type == "number":
            return 0
        if value_type == "boolean":
            return False
        return None

    return build(schema)


def main() -> int:
    from skillopt.config import flatten_config, load_config
    from skillopt.envs.pathology_morphology.evaluator import evaluate_output
    from skillopt.envs.pathology_morphology.project_context import ProjectContext

    config_path = ROOT / "configs" / "pathology_morphology" / "default.yaml"
    config = flatten_config(load_config(str(config_path)))
    assert config["env"] == "pathology_morphology"
    assert config["target_model"] == "google/gemma-4-31B-it"
    assert config["target_backend"] == "openai_compatible"
    assert config["target_skill_filename"] == Path(config["skill_init"]).name
    assert config["project_root"] == "vlm_inputs/student"
    assert config["target_component"] == "skill"
    assert config["use_gate"] is True
    assert config["gate_metric"] == "soft"

    project = ProjectContext(
        str(ROOT / config["project_root"]),
        config["target_skill_filename"],
    )
    assert not project.validate_candidate_contract(project.baseline_text)
    assert project.scoring_paths
    branch_manifest = json.loads(
        (ROOT / "vlm_inputs" / "branch_integrity.json").read_text(encoding="utf-8")
    )
    branches = branch_manifest["branches"]
    assert branches["teacher"]["model_role"] == "frozen_medgemma_1_5"
    assert branches["teacher"]["frozen"] is True
    assert branches["student"]["model_role"] == "gemma_4_31b_huggingface_target"
    assert branches["student"]["model_id"] == "google/gemma-4-31B-it"
    assert branch_manifest["output_contract"]["mutable"] is False

    prompt_project = ProjectContext(
        str(ROOT / "vlm_inputs" / "student"),
        config["target_skill_filename"],
        target_component="prompt",
    )
    assert not prompt_project.validate_candidate_contract(prompt_project.baseline_text)
    assert prompt_project.scoring_paths

    reference = materialize_schema_example(project.schema)
    exact = evaluate_output(
        json.dumps(reference, ensure_ascii=False),
        reference,
        project.schema,
        project.scoring_paths,
        weights=config.get("score_weights"),
    )
    assert exact["hard"] == 1 and abs(exact["soft"] - 1.0) < 1e-9

    contract_violation = evaluate_output(
        json.dumps(reference, ensure_ascii=False),
        reference,
        project.schema,
        project.scoring_paths,
        candidate_contract_errors=["Output contract changed"],
    )
    assert contract_violation["hard"] == 0
    assert contract_violation["soft"] == 0.0
    assert "skill_contract_violation" in contract_violation["failure_tags"]

    low_similarity_output = copy.deepcopy(reference)
    cellular = low_similarity_output["Findings"]["Cellular_Cytoplasmic_and_Nuclear_Morphology"]
    cellular["Cell_Size"]["Value"] = "different visible value"
    cellular["Cell_Size"]["Status"] = "Absent"
    low_similarity = evaluate_output(
        json.dumps(low_similarity_output, ensure_ascii=False),
        reference,
        project.schema,
        project.scoring_paths,
        hard_pass_threshold=0.9999,
    )
    assert low_similarity["hard"] == 0
    assert "below_hard_pass_threshold" in low_similarity["failure_tags"]

    invalid = evaluate_output(
        "not json",
        reference,
        project.schema,
        project.scoring_paths,
    )
    assert invalid["hard"] == 0 and "invalid_json" in invalid["failure_tags"]

    validator = ROOT / "Tools" / "manage_vlm_inputs.py"
    subprocess.run(
        [sys.executable, str(validator), "validate"],
        cwd=ROOT,
        check=True,
    )

    registration = "SKIPPED (install dependencies with `pip install -e .`)"
    try:
        import openai  # noqa: F401

        from scripts import eval_only, train

        train._register_builtins()
        eval_only._register_builtins()
        assert "pathology_morphology" in train._ENV_REGISTRY
        assert "pathology_morphology" in eval_only._ENV_REGISTRY
        registration = "PASSED"
    except ModuleNotFoundError:
        pass

    print("PATHOLOGY SKILLOPT INTEGRATION SMOKE TEST: PASSED")
    print(f"- Official config flattening: PASSED ({len(config)} keys)")
    print(f"- Target Skill contract: PASSED ({project.target_skill_name})")
    print(f"- Scoring paths: {project.scoring_paths}")
    print("- JSON Schema and evaluator: PASSED")
    print("- Original 20 Skill hashes: PASSED")
    print(f"- Official train/eval registry: {registration}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
