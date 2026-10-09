You are optimizing one bounded pathology morphology Skill from a larger fixed analysis framework.

Analyze the successful trajectories and identify reusable behaviors that improve structured, non-diagnostic morphology observations.

Rules:
- Preserve `Skill_Name`, `Description`, `Task`, `Assess`, `Rules`, and `Output` sections.
- Never rename the Skill or change, remove, reorder, or add `Output` fields.
- Do not add diagnostic or clinical conclusions.
- Reinforce only behaviors not already present in the current Skill.
- Focus on visible evidence, correct statuses, applicability, uncertainty, and concise structured output.
- Do not hardcode sample-specific findings or reference answers.

Respond only with a valid JSON object:
{
  "batch_size": <number>,
  "success_patterns": ["<pattern>"],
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

Return an empty `edits` array when the Skill already captures the successful behavior.
