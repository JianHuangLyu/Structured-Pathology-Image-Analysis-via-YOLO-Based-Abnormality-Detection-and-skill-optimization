from __future__ import annotations

import json

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.envs.pathology_morphology.dataloader import PathologyMorphologyDataLoader
from skillopt.envs.pathology_morphology.project_context import ProjectContext
from skillopt.envs.pathology_morphology.rollout import run_batch


class PathologyMorphologyAdapter(EnvAdapter):
    """Official SkillOpt adapter for structured pathology morphology output."""

    def __init__(
        self,
        split_dir: str = "",
        data_path: str = "",
        split_mode: str = "split_dir",
        split_ratio: str = "2:1:7",
        split_seed: int = 2026,
        split_output_dir: str = "",
        project_root: str = "vlm_inputs/student",
        target_skill_filename: str = "Cellular_Cytoplasmic_and_Nuclear_Morphology.md",
        target_component: str = "skill",
        score_weights: dict | None = None,
        hard_pass_threshold: float = 0.85,
        workers: int = 4,
        analyst_workers: int = 4,
        failure_only: bool = False,
        minibatch_size: int = 4,
        edit_budget: int = 2,
        seed: int = 2026,
        limit: int = 0,
        image_detail: str = "high",
        max_completion_tokens: int = 12000,
        exec_timeout: int = 300,
        eval_shard_count: int = 1,
        eval_shard_index: int = 0,
    ) -> None:
        self.workers = int(workers)
        self.analyst_workers = int(analyst_workers)
        self.failure_only = bool(failure_only)
        self.minibatch_size = int(minibatch_size)
        self.edit_budget = int(edit_budget)
        self.image_detail = str(image_detail)
        self.max_completion_tokens = int(max_completion_tokens)
        self.exec_timeout = int(exec_timeout)
        self.eval_shard_count = int(eval_shard_count)
        self.eval_shard_index = int(eval_shard_index)
        if self.eval_shard_count < 1:
            raise ValueError("eval_shard_count must be at least 1")
        if not 0 <= self.eval_shard_index < self.eval_shard_count:
            raise ValueError(
                "eval_shard_index must satisfy "
                "0 <= eval_shard_index < eval_shard_count"
            )
        self.score_weights = dict(score_weights or {})
        self.hard_pass_threshold = float(hard_pass_threshold)
        self.project = ProjectContext(
            project_root,
            target_skill_filename,
            target_component=target_component,
        )
        self.dataloader = PathologyMorphologyDataLoader(
            split_dir=split_dir,
            data_path=data_path,
            split_mode=split_mode,
            split_ratio=split_ratio,
            split_seed=split_seed,
            split_output_dir=split_output_dir,
            seed=seed,
            limit=limit,
        )

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self):
        return self.dataloader

    def build_reference_text(self, item: dict) -> str:
        return json.dumps(item.get("reference_output", {}), ensure_ascii=False, indent=2)

    def get_reference_metadata(self, item: dict) -> dict:
        return {
            "fields": ["reference_output"],
            "preview": self.build_reference_text(item)[:400],
        }

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        batch = self.dataloader.build_train_batch(batch_size=batch_size, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        batch = self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed, **kwargs)
        items = self.build_env_from_batch(batch, **kwargs)
        if self.eval_shard_count == 1:
            return items
        return [
            item for position, item in enumerate(items)
            if position % self.eval_shard_count == self.eval_shard_index
        ]

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        return run_batch(
            items=list(env_manager),
            out_root=out_dir,
            skill_content=skill_content,
            project=self.project,
            workers=self.workers,
            image_detail=self.image_detail,
            max_completion_tokens=self.max_completion_tokens,
            exec_timeout=self.exec_timeout,
            score_weights=self.score_weights,
            hard_pass_threshold=self.hard_pass_threshold,
        )

    def get_task_types(self) -> list[str]:
        seen = []
        for item in self.dataloader.train_items + self.dataloader.val_items + self.dataloader.test_items:
            task_type = str(item.get("task_type") or "pathology_morphology")
            if task_type not in seen:
                seen.append(task_type)
        return seen or ["pathology_morphology"]
