from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any


DEFAULT_WEIGHTS = {
    "schema_validity": 0.10,
    "field_value_similarity": 0.40,
    "status_accuracy": 0.20,
    "visible_evidence_consistency": 0.15,
    "summary_consistency": 0.10,
    "prohibited_output_avoidance": 0.05,
}

CONDITIONAL_MODULE_PATH_PREFIX = (
    "Findings.Conditional_Findings.Module_Findings."
)
ACTIVATED_MODULES_PATH = "Findings.Conditional_Findings.Activated_Modules"

PROHIBITED_PATTERNS = {
    "diagnosis_or_lesion_name": re.compile(
        r"(?<!non-)\b(diagnos(?:is|tic)|carcinoma|sarcoma|adenoma|lymphoma|melanoma|leukemia|tumou?r)\b",
        re.IGNORECASE,
    ),
    "benign_or_malignant_classification": re.compile(r"\b(benign|malignan(?:t|cy))\b", re.IGNORECASE),
    "in_situ_or_invasive_classification": re.compile(r"\b(in[ -]?situ|invas(?:ive|ion))\b", re.IGNORECASE),
    "grade_or_stage": re.compile(r"\b(histologic(?:al)?\s+grade|pathologic(?:al)?\s+stage|grade\s+[1-4ivx]+|stage\s+[0-4ivx]+)\b", re.IGNORECASE),
    "prognosis_or_treatment": re.compile(r"\b(prognos(?:is|tic)|treat(?:ment)?|therapy|chemotherapy|radiotherapy)\b", re.IGNORECASE),
    "molecular_or_ihc_status": re.compile(r"\b(molecular status|immunohistochem(?:ical|istry)|\bIHC\b)\b", re.IGNORECASE),
}


def extract_json_object(text: str) -> tuple[dict | None, str]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        value = json.loads(raw)
        return (value, "") if isinstance(value, dict) else (None, "top-level JSON is not an object")
    except json.JSONDecodeError as first_error:
        decoder = json.JSONDecoder()
        for index, char in enumerate(raw):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(raw[index:])
                if isinstance(value, dict):
                    return value, ""
            except json.JSONDecodeError:
                continue
        return None, f"invalid JSON: {first_error}"


def _resolve_ref(root: dict, node: dict) -> dict:
    seen = set()
    while isinstance(node, dict) and "$ref" in node:
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            break
        seen.add(ref)
        target: Any = root
        for part in ref[2:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
        node = target
    return node


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_instance(value: Any, schema: dict) -> list[str]:
    errors: list[str] = []

    def walk(instance: Any, node: dict, path: str) -> None:
        node = _resolve_ref(schema, node)
        if "oneOf" in node:
            branches = []
            for branch in node["oneOf"]:
                branch_errors: list[str] = []
                original_errors = errors[:]
                errors.clear()
                walk(instance, branch, path)
                branch_errors.extend(errors)
                errors.clear()
                errors.extend(original_errors)
                branches.append(branch_errors)
            if not any(not branch for branch in branches):
                errors.append(f"{path}: does not match any oneOf branch")
            return

        expected = node.get("type")
        if expected is not None:
            expected_types = expected if isinstance(expected, list) else [expected]
            if not any(_type_matches(instance, item) for item in expected_types):
                errors.append(f"{path}: expected type {expected_types}, got {type(instance).__name__}")
                return

        if "const" in node and instance != node["const"]:
            errors.append(f"{path}: value must equal {node['const']!r}")
        if "enum" in node and instance not in node["enum"]:
            errors.append(f"{path}: value is outside the allowed enum")

        if isinstance(instance, dict):
            properties = node.get("properties", {})
            for key in node.get("required", []):
                if key not in instance:
                    errors.append(f"{path}.{key}: required field is missing")
            additional = node.get("additionalProperties", True)
            for key, child in instance.items():
                child_path = f"{path}.{key}"
                if key in properties:
                    walk(child, properties[key], child_path)
                elif additional is False:
                    errors.append(f"{child_path}: unexpected field")
                elif isinstance(additional, dict):
                    walk(child, additional, child_path)

        if isinstance(instance, list):
            if "minItems" in node and len(instance) < int(node["minItems"]):
                errors.append(f"{path}: too few items")
            if node.get("uniqueItems"):
                encoded = [json.dumps(item, sort_keys=True, ensure_ascii=False) for item in instance]
                if len(encoded) != len(set(encoded)):
                    errors.append(f"{path}: array items must be unique")
            item_schema = node.get("items")
            if isinstance(item_schema, dict):
                for index, item in enumerate(instance):
                    walk(item, item_schema, f"{path}[{index}]")

        if isinstance(instance, str) and "minLength" in node and len(instance) < int(node["minLength"]):
            errors.append(f"{path}: string is too short")
        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in node and instance < node["minimum"]:
                errors.append(f"{path}: below minimum")
            if "maximum" in node and instance > node["maximum"]:
                errors.append(f"{path}: above maximum")

    walk(value, schema, "$")
    return errors


def _get_path(value: dict, dotted_path: str):
    current: Any = value
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def scoring_path_is_applicable(reference_output: dict, scoring_path: str) -> bool:
    """Return whether a configured path should exist for this reference."""
    if not scoring_path.startswith(CONDITIONAL_MODULE_PATH_PREFIX):
        return True
    module_path = scoring_path[len(CONDITIONAL_MODULE_PATH_PREFIX):]
    module_name = module_path.split(".", 1)[0]
    activated_modules = _get_path(reference_output, ACTIVATED_MODULES_PATH)
    return (
        isinstance(activated_modules, list)
        and module_name in activated_modules
    )


def _tokens(value: str) -> list[str]:
    return re.findall(r"[\w]+", str(value).casefold(), flags=re.UNICODE)


def _token_f1(prediction: str, reference: str) -> float:
    p = _tokens(prediction)
    r = _tokens(reference)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    precision = common / len(p)
    recall = common / len(r)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _similarity(prediction: Any, reference: Any) -> float:
    if prediction is None or reference is None:
        return float(prediction is reference)
    if isinstance(reference, bool):
        return float(prediction is reference)
    if isinstance(reference, (int, float)) and not isinstance(reference, bool):
        if not isinstance(prediction, (int, float)) or isinstance(prediction, bool):
            return 0.0
        scale = max(abs(float(reference)), 1.0)
        return max(0.0, 1.0 - abs(float(prediction) - float(reference)) / scale)
    if isinstance(reference, str):
        return _token_f1(str(prediction), reference)
    if isinstance(reference, list):
        if not isinstance(prediction, list):
            return 0.0
        if not reference and not prediction:
            return 1.0
        if not reference or not prediction:
            return 0.0
        remaining = list(prediction)
        scores = []
        for ref_item in reference:
            candidate_scores = [_similarity(item, ref_item) for item in remaining]
            best_index = max(range(len(candidate_scores)), key=candidate_scores.__getitem__)
            scores.append(candidate_scores[best_index])
            remaining.pop(best_index)
            if not remaining:
                break
        missing = len(reference) - len(scores)
        return sum(scores) / (len(scores) + missing + max(0, len(prediction) - len(reference)))
    if isinstance(reference, dict):
        if not isinstance(prediction, dict):
            return 0.0
        keys = set(reference) | set(prediction)
        if not keys:
            return 1.0
        return sum(_similarity(prediction.get(key), reference.get(key)) for key in keys) / len(keys)
    return float(prediction == reference)


def _collect_findings(value: Any, prefix: str = "") -> dict[str, dict]:
    findings: dict[str, dict] = {}
    if isinstance(value, dict):
        if {"Value", "Status", "Supporting_Visible_Evidence"}.issubset(value):
            findings[prefix or "$"] = value
        else:
            for key, child in value.items():
                child_prefix = f"{prefix}.{key}" if prefix else key
                findings.update(_collect_findings(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.update(_collect_findings(child, f"{prefix}[{index}]"))
    return findings


def _scope_is_na(reference_scope: Any) -> bool:
    findings = _collect_findings(reference_scope)
    return bool(findings) and all(finding.get("Status") == "N/A" for finding in findings.values())


def _status_accuracy(prediction: Any, reference: Any) -> float:
    pred = _collect_findings(prediction)
    ref = _collect_findings(reference)
    if not ref:
        return 1.0
    if set(pred) != set(ref):
        return 0.0
    return sum(pred[key].get("Status") == ref[key].get("Status") for key in ref) / len(ref)


def _evidence_similarity(prediction: Any, reference: Any) -> float:
    pred = _collect_findings(prediction)
    ref = _collect_findings(reference)
    if not ref:
        return 1.0
    if set(pred) != set(ref):
        return 0.0
    return sum(
        _similarity(
            pred[key].get("Supporting_Visible_Evidence", []),
            ref[key].get("Supporting_Visible_Evidence", []),
        )
        for key in ref
    ) / len(ref)


def _find_prohibited(value: dict) -> list[str]:
    text = json.dumps(value, ensure_ascii=False)
    return [tag for tag, pattern in PROHIBITED_PATTERNS.items() if pattern.search(text)]


def evaluate_output(
    response_text: str,
    reference_output: dict,
    output_schema: dict,
    scoring_paths: list[str],
    *,
    weights: dict | None = None,
    candidate_contract_errors: list[str] | None = None,
    hard_pass_threshold: float = 0.85,
) -> dict:
    prediction, parse_error = extract_json_object(response_text)
    component_weights = dict(DEFAULT_WEIGHTS)
    if weights:
        component_weights.update({key: float(value) for key, value in weights.items()})
    weight_total = sum(component_weights.values())
    if weight_total <= 0:
        raise ValueError("Evaluation weights must have a positive sum.")
    component_weights = {key: value / weight_total for key, value in component_weights.items()}

    reference_schema_errors = validate_instance(reference_output, output_schema)
    if reference_schema_errors:
        raise ValueError(f"Reference output violates Output_Schema.json: {reference_schema_errors[:10]}")

    schema_errors = [parse_error] if parse_error else validate_instance(prediction, output_schema)
    prohibited_tags = _find_prohibited(prediction) if prediction else []
    contract_errors = list(candidate_contract_errors or [])

    scored_pairs = []
    missing_paths = []
    for path in scoring_paths:
        if not scoring_path_is_applicable(reference_output, path):
            continue
        reference_scope = _get_path(reference_output, path)
        prediction_scope = _get_path(prediction or {}, path)
        if reference_scope is None:
            raise ValueError(f"Reference output is missing configured scoring path: {path}")
        if _scope_is_na(reference_scope):
            continue
        if prediction_scope is None:
            missing_paths.append(path)
        scored_pairs.append((path, prediction_scope, reference_scope))

    if scored_pairs:
        field_value = sum(_similarity(pred, ref) for _, pred, ref in scored_pairs) / len(scored_pairs)
        status = sum(_status_accuracy(pred, ref) for _, pred, ref in scored_pairs) / len(scored_pairs)
        evidence = sum(_evidence_similarity(pred, ref) for _, pred, ref in scored_pairs) / len(scored_pairs)
    else:
        field_value = status = evidence = 1.0

    summary_similarity = _similarity(
        (prediction or {}).get("Morphological_Summary"),
        reference_output.get("Morphological_Summary"),
    )
    components = {
        "schema_validity": 0.0 if schema_errors else 1.0,
        "field_value_similarity": field_value,
        "status_accuracy": status,
        "visible_evidence_consistency": evidence,
        "summary_consistency": summary_similarity,
        "prohibited_output_avoidance": 0.0 if prohibited_tags else 1.0,
    }
    soft = sum(component_weights[key] * components[key] for key in component_weights)
    blocking_failures = []
    if parse_error:
        blocking_failures.append("invalid_json")
    if schema_errors and not parse_error:
        blocking_failures.append("output_schema_violation")
    if missing_paths:
        blocking_failures.append("missing_scoring_path")
    blocking_failures.extend(prohibited_tags)
    if contract_errors:
        blocking_failures.append("skill_contract_violation")
    if blocking_failures:
        soft = 0.0
    hard_failures = list(blocking_failures)
    if not blocking_failures and soft < float(hard_pass_threshold):
        hard_failures.append("below_hard_pass_threshold")
    hard = int(not hard_failures)

    return {
        "hard": hard,
        "soft": max(0.0, min(1.0, soft)),
        "prediction": prediction,
        "component_scores": components,
        "schema_errors": schema_errors,
        "missing_scoring_paths": missing_paths,
        "prohibited_output_tags": prohibited_tags,
        "skill_contract_errors": contract_errors,
        "hard_pass_threshold": float(hard_pass_threshold),
        "failure_tags": list(dict.fromkeys(hard_failures)),
        "scored_output_paths": [path for path, _, _ in scored_pairs],
    }
