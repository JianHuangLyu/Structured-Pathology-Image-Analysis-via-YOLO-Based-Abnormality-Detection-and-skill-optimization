#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train YOLO variants with resume, versioned outputs and one-line YOLO metrics."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from common import (  # noqa: E402
    atomic_write_json,
    exclusive_lock,
    make_unique_dir,
    sanitize_name,
    stable_hash,
    utc_timestamp,
)
from reporting import (  # noqa: E402
    copy_immutable_artifacts,
    create_ablation_summary,
    metrics_to_record,
    plot_training_curves,
    save_metrics_record,
)
from prepare_dataset import prepare_from_config, resolve_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO backbone ablation for pathology localization.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-new-run", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    return parser.parse_args()



def _flatten_parameter_groups(section: Mapping[str, Any], section_name: str) -> Dict[str, Any]:
    """
    Flatten grouped YAML parameters into Ultralytics keyword arguments.

    Supported form:
        parameters:
          training:
            runtime:
              epochs: 60
            optimization:
              optimizer: AdamW
              scheduler: cosine

    One additional nesting level is also accepted. Duplicate parameter names
    are rejected so a value cannot be silently replaced by another group.
    """
    flattened: Dict[str, Any] = {}

    def visit(mapping: Mapping[str, Any], prefix: str) -> None:
        for key, value in mapping.items():
            if str(key).startswith("_"):
                continue
            if isinstance(value, Mapping):
                visit(value, f"{prefix}.{key}")
                continue
            if key in flattened:
                raise ValueError(
                    f"Duplicate parameter {key!r} while flattening {section_name}; "
                    f"check grouped YAML sections."
                )
            flattened[str(key)] = value

    visit(section, section_name)
    return flattened


def get_training_parameters(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return validated Ultralytics train() keyword arguments."""
    parameters = cfg.get("parameters")
    if isinstance(parameters, Mapping) and isinstance(parameters.get("training"), Mapping):
        raw = parameters["training"]
    else:
        raw = cfg.get("training", {})

    if not isinstance(raw, Mapping):
        raise ValueError("Training parameters must be a YAML mapping.")

    values = _flatten_parameter_groups(raw, "training")

    # Friendly scheduler alias. Ultralytics natively exposes cos_lr=True/False.
    scheduler_value = values.pop("scheduler", None)
    if scheduler_value is None:
        scheduler_value = values.pop("lr_scheduler", None)
    else:
        values.pop("lr_scheduler", None)

    if scheduler_value is not None:
        scheduler = str(scheduler_value).strip().lower()
        if scheduler in {"cosine", "cos", "cosineannealing"}:
            values["cos_lr"] = True
        elif scheduler in {"linear", "default"}:
            values["cos_lr"] = False
        else:
            raise ValueError(
                "Unsupported scheduler={!r}. Use 'cosine' or 'linear'. "
                "Validation-metric ReduceLROnPlateau requires a custom trainer and "
                "is intentionally not mixed into this reproducible ablation runner."
                .format(scheduler)
            )
    else:
        # Preserve old flat configs that already specify cos_lr.
        values.setdefault("cos_lr", False)

    lr0 = float(values.get("lr0", 0.01))
    lrf = float(values.get("lrf", 0.01))
    warmup_epochs = float(values.get("warmup_epochs", 3.0))
    if lr0 <= 0:
        raise ValueError("training lr0 must be > 0.")
    if not 0 < lrf <= 1:
        raise ValueError("training lrf must be in the interval (0, 1].")
    if warmup_epochs < 0:
        raise ValueError("training warmup_epochs must be >= 0.")

    optimizer = str(values.get("optimizer", "auto"))
    if optimizer.casefold() == "auto" and any(k in values for k in ("lr0", "momentum")):
        logging.warning(
            "optimizer=auto lets Ultralytics choose optimizer/lr0/momentum; "
            "set optimizer=AdamW or SGD when you want explicit LR control."
        )

    return values


def get_evaluation_parameters(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Return flattened Ultralytics val() keyword arguments."""
    parameters = cfg.get("parameters")
    if isinstance(parameters, Mapping) and isinstance(parameters.get("evaluation"), Mapping):
        raw = parameters["evaluation"]
    else:
        raw = cfg.get("evaluation", {})

    if not isinstance(raw, Mapping):
        raise ValueError("Evaluation parameters must be a YAML mapping.")
    return _flatten_parameter_groups(raw, "evaluation")


def _finite_float(value: Any) -> Optional[float]:
    """Convert a scalar/tensor-like value into a finite float."""
    try:
        if hasattr(value, "item"):
            value = value.item()
        number = float(value)
    except (TypeError, ValueError, RuntimeError):
        return None
    return number if math.isfinite(number) else None


def _sum_metric_values(metrics: Mapping[str, Any], keys: Tuple[str, ...]) -> Optional[float]:
    """Sum available finite metrics. Return None when no requested key exists."""
    values: List[float] = []
    for key in keys:
        number = _finite_float(metrics.get(key))
        if number is not None:
            values.append(number)
    return sum(values) if values else None


def _format_metric(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def add_minimal_epoch_callback(model: Any, backbone_name: str) -> None:
    """
    Print one YOLO detection summary line after each completed epoch.

    Reported values:
    - train/validation box loss
    - train/validation classification loss
    - train/validation DFL loss
    - validation box Precision
    - validation box Recall
    - validation mAP50
    - validation mAP50-95

    Object-detection "accuracy" is intentionally not reported because YOLO
    localization is evaluated with Precision, Recall and mAP rather than
    ordinary classification accuracy.
    """
    state = {"last_epoch": -1}

    def metric(
        mapping: Mapping[str, Any],
        *keys: str,
    ) -> Optional[float]:
        """Return the first available finite metric among compatible keys."""
        for key in keys:
            value = _finite_float(mapping.get(key))
            if value is not None:
                return value
        return None

    def on_fit_epoch_end(trainer: Any) -> None:
        epoch_index = int(getattr(trainer, "epoch", -1))
        if epoch_index < 0 or epoch_index == state["last_epoch"]:
            return
        state["last_epoch"] = epoch_index

        train_metrics = dict(
            trainer.label_loss_items(trainer.tloss, prefix="train")
        )
        val_metrics = dict(getattr(trainer, "metrics", {}) or {})

        train_box = metric(train_metrics, "train/box_loss")
        train_cls = metric(train_metrics, "train/cls_loss")
        train_dfl = metric(train_metrics, "train/dfl_loss")

        val_box = metric(val_metrics, "val/box_loss")
        val_cls = metric(val_metrics, "val/cls_loss")
        val_dfl = metric(val_metrics, "val/dfl_loss")

        precision = metric(
            val_metrics,
            "metrics/precision(B)",
            "metrics/precision",
        )
        recall = metric(
            val_metrics,
            "metrics/recall(B)",
            "metrics/recall",
        )
        map50 = metric(
            val_metrics,
            "metrics/mAP50(B)",
            "metrics/mAP50",
        )
        map50_95 = metric(
            val_metrics,
            "metrics/mAP50-95(B)",
            "metrics/mAP50-95",
        )

        total_epochs = int(
            getattr(
                trainer,
                "epochs",
                getattr(getattr(trainer, "args", None), "epochs", 0),
            )
        )

        print(
            f"{backbone_name} | "
            f"epoch={epoch_index + 1}/{total_epochs} | "
            f"train_box={_format_metric(train_box)} | "
            f"train_cls={_format_metric(train_cls)} | "
            f"train_dfl={_format_metric(train_dfl)} | "
            f"val_box={_format_metric(val_box)} | "
            f"val_cls={_format_metric(val_cls)} | "
            f"val_dfl={_format_metric(val_dfl)} | "
            f"P={_format_metric(precision)} | "
            f"R={_format_metric(recall)} | "
            f"mAP50={_format_metric(map50)} | "
            f"mAP50-95={_format_metric(map50_95)}",
            flush=True,
        )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

def configure_quiet_ultralytics() -> None:
    """Suppress Ultralytics' normal tables/progress logs; keep errors visible."""
    try:
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(logging.ERROR)
    except Exception:
        pass


def selected_models(cfg: Mapping[str, Any], requested: Optional[List[str]]) -> List[Tuple[str, Dict[str, Any]]]:
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("config.yaml must contain a models mapping.")
    if requested:
        missing = [name for name in requested if name not in models]
        if missing:
            raise KeyError(f"Unknown model names: {missing}")
        names = requested
    else:
        names = [name for name, spec in models.items() if bool(spec.get("enabled", True))]
    return [(name, dict(models[name])) for name in names]


def training_hash_payload(
    cfg: Mapping[str, Any],
    dataset_metadata: Mapping[str, Any],
    backbone_name: str,
    model_spec: Mapping[str, Any],
    ultralytics_version: str,
) -> Dict[str, Any]:
    return {
        "dataset_fingerprint": dataset_metadata["dataset_fingerprint"],
        "backbone_name": backbone_name,
        "model_spec": dict(model_spec),
        "training": get_training_parameters(cfg),
        "evaluation": get_evaluation_parameters(cfg),
        "ultralytics_version": ultralytics_version,
    }


def read_metadata(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def find_matching_runs(backbone_dir: Path, run_hash: str) -> Tuple[List[Path], List[Path]]:
    incomplete: List[Path] = []
    completed: List[Path] = []
    if not backbone_dir.is_dir():
        return incomplete, completed
    for child in backbone_dir.iterdir():
        if not child.is_dir() or child.name in {"immutable_artifacts", "summaries"}:
            continue
        metadata_path = child / "run_metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = read_metadata(metadata_path)
        if metadata.get("run_hash") != run_hash:
            continue
        if metadata.get("status") == "complete" and (child / "test_metrics.json").is_file():
            completed.append(child)
        elif (child / "weights" / "last.pt").is_file():
            incomplete.append(child)
    incomplete.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    completed.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return incomplete, completed



def training_reached_target(run_dir: Path, target_epochs: int) -> bool:
    results_csv = run_dir / "results.csv"
    if not results_csv.is_file():
        return False
    try:
        import pandas as pd
        df = pd.read_csv(results_csv)
        if df.empty:
            return False
        df.columns = [str(c).strip() for c in df.columns]
        if "epoch" in df.columns:
            return int(float(df["epoch"].iloc[-1])) + 1 >= int(target_epochs)
        return len(df) >= int(target_epochs)
    except Exception:
        return False

def train_kwargs(cfg: Mapping[str, Any], dataset_yaml: Path, backbone_dir: Path, run_name: str) -> Dict[str, Any]:
    values = get_training_parameters(cfg)
    values.update(
        {
            "data": str(dataset_yaml),
            "project": str(backbone_dir),
            "name": run_name,
            "exist_ok": True,
            # Standard Ultralytics tables/progress bars are disabled.
            # Our callback prints one concise line per epoch instead.
            "verbose": True,
        }
    )
    return values


def evaluate_best(best_path: Path, dataset_yaml: Path, run_dir: Path, cfg: Mapping[str, Any]):
    from ultralytics import YOLO

    placeholder = make_unique_dir(run_dir, f"test_eval_{utc_timestamp()}")
    evaluation_name = placeholder.name
    placeholder.rmdir()
    kwargs = get_evaluation_parameters(cfg)
    kwargs.update(
        {
            "data": str(dataset_yaml),
            "split": "test",
            "project": str(run_dir),
            "name": evaluation_name,
            "exist_ok": False,
            "save_json": False,
            "verbose": True,
        }
    )
    model = YOLO(str(best_path))
    metrics = model.val(**kwargs)
    return model, metrics, run_dir / evaluation_name


def parameter_count(model: Any) -> int:
    module = getattr(model, "model", None)
    return int(sum(parameter.numel() for parameter in module.parameters())) if module is not None else 0


def run_one_model(
    cfg: Mapping[str, Any],
    dataset_dir: Path,
    dataset_metadata: Mapping[str, Any],
    backbone_name: str,
    model_spec: Mapping[str, Any],
    force_new_run: bool,
    rerun_completed: bool,
) -> Optional[Path]:
    from ultralytics import YOLO, __version__ as ultralytics_version

    output_root = Path(cfg["project"]["output_root"])
    backbone_dir = output_root / sanitize_name(backbone_name)
    backbone_dir.mkdir(parents=True, exist_ok=True)
    payload = training_hash_payload(
        cfg, dataset_metadata, backbone_name, model_spec, ultralytics_version
    )
    run_hash = stable_hash(payload, 16)
    dataset_yaml = dataset_dir / "dataset.yaml"

    with exclusive_lock(backbone_dir / f".train_{run_hash}.lock"):
        incomplete, completed = find_matching_runs(backbone_dir, run_hash)
        if completed and not (force_new_run or rerun_completed):
            logging.info("[%s] Completed matching run exists; skip: %s", backbone_name, completed[0])
            return completed[0]

        resume_dir: Optional[Path] = None
        if incomplete and not force_new_run:
            resume_dir = incomplete[0]

        if resume_dir is not None:
            run_dir = resume_dir
            metadata_path = run_dir / "run_metadata.json"
            metadata = read_metadata(metadata_path)
            training_done = (
                metadata.get("status") == "training_finished"
                or training_reached_target(run_dir, int(get_training_parameters(cfg).get("epochs", 100)))
            ) and (run_dir / "weights" / "best.pt").is_file()

            if training_done:
                logging.info(
                    "[%s] Training already reached target; continue with test evaluation: %s",
                    backbone_name,
                    run_dir,
                )
                metadata.update({"status": "training_finished", "updated_at_utc": utc_timestamp()})
                atomic_write_json(metadata_path, metadata)
            else:
                metadata.update({"status": "resuming", "resumed_at_utc": utc_timestamp()})
                atomic_write_json(metadata_path, metadata)
                last_path = run_dir / "weights" / "last.pt"
                logging.info("[%s] Resume from %s", backbone_name, last_path)
                model = YOLO(str(last_path))
                add_minimal_epoch_callback(model, backbone_name)
                try:
                    model.train(resume=True)
                except Exception as exc:
                    metadata.update(
                        {
                            "status": "interrupted_or_failed",
                            "updated_at_utc": utc_timestamp(),
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    )
                    atomic_write_json(metadata_path, metadata)
                    raise
        else:
            run_dir = make_unique_dir(
                backbone_dir, f"run_{utc_timestamp()}_{run_hash[:8]}"
            )
            run_name = run_dir.name
            metadata = {
                "status": "starting",
                "created_at_utc": utc_timestamp(),
                "backbone": backbone_name,
                "family": model_spec.get("family", ""),
                "scale": model_spec.get("scale", ""),
                "checkpoint": model_spec["checkpoint"],
                "run_hash": run_hash,
                "run_hash_payload": payload,
                "dataset_dir": str(dataset_dir.resolve()),
                "dataset_yaml": str(dataset_yaml.resolve()),
            }
            # Persist metadata before training starts. A Slurm kill or node failure
            # can then be discovered and resumed from weights/last.pt.
            atomic_write_json(run_dir / "run_metadata.json", metadata)
            logging.info("[%s] Start from %s", backbone_name, model_spec["checkpoint"])
            model = YOLO(str(model_spec["checkpoint"]))
            add_minimal_epoch_callback(model, backbone_name)
            kwargs = train_kwargs(cfg, dataset_yaml, backbone_dir, run_name)
            try:
                model.train(**kwargs)
            except Exception as exc:
                failed_dir = run_dir
                failed_dir.mkdir(parents=True, exist_ok=True)
                metadata.update(
                    {
                        "status": "interrupted_or_failed",
                        "updated_at_utc": utc_timestamp(),
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                atomic_write_json(failed_dir / "run_metadata.json", metadata)
                raise
            metadata["status"] = "training_finished"
            atomic_write_json(run_dir / "run_metadata.json", metadata)

        best_path = run_dir / "weights" / "best.pt"
        if not best_path.is_file():
            raise FileNotFoundError(f"Training did not produce best.pt: {best_path}")

        plot_training_curves(run_dir)
        evaluated_model, metrics, evaluation_dir = evaluate_best(
            best_path, dataset_yaml, run_dir, cfg
        )
        metadata = read_metadata(run_dir / "run_metadata.json")
        record = metrics_to_record(
            metrics=metrics,
            backbone_name=backbone_name,
            family=str(model_spec.get("family", "")),
            scale=str(model_spec.get("scale", "")),
            checkpoint=str(model_spec["checkpoint"]),
            run_dir=run_dir,
            best_path=best_path,
            parameter_count=parameter_count(evaluated_model),
        )
        record.update(
            {
                "test_evaluation_dir": str(evaluation_dir.resolve()),
                "dataset_fingerprint": dataset_metadata["dataset_fingerprint"],
                "run_hash": run_hash,
            }
        )
        save_metrics_record(run_dir / "test_metrics.json", record)
        metadata.update(
            {
                "status": "complete",
                "completed_at_utc": utc_timestamp(),
                "test_metrics": record,
            }
        )
        atomic_write_json(run_dir / "run_metadata.json", metadata)
        artifact_dir = copy_immutable_artifacts(
            backbone_dir, run_dir, best_path, metadata
        )
        metadata["immutable_artifact_dir"] = str(artifact_dir.resolve())
        atomic_write_json(run_dir / "run_metadata.json", metadata)
        logging.info(
            "[%s] Complete: mAP50=%.4f mAP50-95=%.4f F1=%.4f",
            backbone_name, record["mAP50"], record["mAP50_95"], record["f1"],
        )
        return run_dir


def main() -> int:
    logging.basicConfig(level=logging.ERROR, format="%(asctime)s | %(levelname)s | %(message)s")
    configure_quiet_ultralytics()
    args = parse_args()
    try:
        config_path = args.config.expanduser().resolve()
        cfg = resolve_config(config_path)
        resolved_training = get_training_parameters(cfg)
        resolved_evaluation = get_evaluation_parameters(cfg)
        logging.info("Resolved training parameters: %s", json.dumps(resolved_training, ensure_ascii=False, sort_keys=True))
        logging.info("Resolved evaluation parameters: %s", json.dumps(resolved_evaluation, ensure_ascii=False, sort_keys=True))
        dataset_dir, dataset_metadata = prepare_from_config(config_path)
        logging.info("Prepared dataset: %s", dataset_dir)
        if args.prepare_only:
            return 0

        models = selected_models(cfg, args.models)
        output_root = Path(cfg["project"]["output_root"])
        output_root.mkdir(parents=True, exist_ok=True)
        failures: Dict[str, str] = {}

        for backbone_name, model_spec in models:
            try:
                run_one_model(
                    cfg=cfg,
                    dataset_dir=dataset_dir,
                    dataset_metadata=dataset_metadata,
                    backbone_name=backbone_name,
                    model_spec=model_spec,
                    force_new_run=args.force_new_run,
                    rerun_completed=args.rerun_completed,
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                logging.exception("[%s] Failed: %s", backbone_name, exc)
                failures[backbone_name] = str(exc)
            summary_dir = create_ablation_summary(output_root)
            if summary_dir:
                logging.info("Versioned ablation summary: %s", summary_dir)

        if failures:
            failure_path = output_root / f"failures_{utc_timestamp()}.json"
            atomic_write_json(failure_path, failures)
            logging.error("Some models failed. See %s", failure_path)
            return 2
        return 0
    except KeyboardInterrupt:
        logging.error("Training interrupted. Re-run the same command to auto-resume.")
        return 130
    except Exception as exc:
        logging.exception("Ablation pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())