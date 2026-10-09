# Phi-3.5 Vision Student experiment

## Research question

Can textual Skill or Prompt optimization improve a general-purpose,
matched-scale Student VLM on pathology morphology imitation when the frozen
reference Teacher is MedGemma 1.5 4B?

## Controlled design

- Teacher and optimizer: `google/medgemma-1.5-4b-it`, frozen.
- Student: `microsoft/Phi-3.5-vision-instruct` (4.2B), frozen.
- Student revision: `12b77fb40b63a2c73c68243d3f767aab688a1b2a`.
- Dataset and frozen references: reuse `data/pathology_morphology`.
- Split: train 106,076; valid seen 13,556; valid unseen 13,464.
- Seed and split seed: 2026.
- Profile: `one_week`; one epoch, batch size 2,048, 52 update steps.
- Selection gate: 64 valid-seen records, soft score.
- Final evaluation: all 13,464 valid-unseen records.
- Skill arm: original Prompt fixed; only the target morphology Skill changes.
- Prompt arm: original Skills fixed; only the full Prompt changes.
- The two arms are independent and must not be combined for this ablation.

## Compute layout

Each component is submitted as an independent 3-GPU requeueable job:

- GPU 0: frozen MedGemma Teacher/optimizer.
- GPUs 1-2: two data-parallel Phi-3.5 Vision replicas.

Results are appended without overwriting existing model cells under:

`outputs/vlm_ablation/one_week/seed_2026/phi_3_5_vision/{skill,prompt}/seed_2026`

## Submission

```bash
sbatch --job-name=phi35-skill slurm_phi35_one_week.sh skill
sbatch --job-name=phi35-prompt slurm_phi35_one_week.sh prompt
```

## Primary analysis

For each arm, report baseline soft, final soft, delta soft, hard-pass rate,
selection-to-unseen generalization gap, schema-validity rate, component scores,
wall time, and H200 allocation hours. Compare Phi with the existing Gemma,
Qwen, and Mistral cells, while describing Phi as the matched-scale general VLM
Student rather than assuming it is globally weaker than MedGemma.
