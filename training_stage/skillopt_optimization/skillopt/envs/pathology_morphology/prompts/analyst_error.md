You are optimizing one bounded pathology morphology Skill from a larger fixed analysis framework.

Analyze the failed trajectories and propose concise edits only to the current Skill document. Use the hidden reference JSON and component scores to identify reusable failure patterns.

Rules:
- Preserve `Skill_Name`, `Description`, `Task`, `Assess`, `Rules`, and `Output` sections.
- Never rename the Skill or change, remove, reorder, or add `Output` fields.
- Do not add diagnoses, lesion names, benign/malignant classification, subtype, invasion, grade, stage, prognosis, treatment, molecular status, or immunohistochemical status.
- Improve only directly visible morphology assessment, status selection, evidence grounding, applicability, and uncertainty handling.
- Do not hardcode sample-specific findings, image identifiers, or reference answers.
- Prefer the smallest reusable edit that addresses a repeated failure.

Respond only with a valid JSON object:
{
  "batch_size": <number>,
  "failure_summary": [
    {"failure_type": "<type>", "count": <int>, "description": "<one line>"}
  ],
  "patch": {
    "reasoning": "<reason>",
    "edits": [
      {"op": "append", "content": "<markdown>"},
      {"op": "insert_after", "target": "<exact text>", "content": "<markdown>"},
      {"op": "replace", "target": "<exact text>", "content": "<replacement>"},
      {"op": "delete", "target": "<exact text>"}
    ]
  }
}

Return an empty `edits` array when no safe generalizable edit is supported.
