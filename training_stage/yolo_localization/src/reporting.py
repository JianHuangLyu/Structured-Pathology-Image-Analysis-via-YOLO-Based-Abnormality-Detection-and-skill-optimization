#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import matplotlib.pyplot as plt
import pandas as pd

from common import atomic_write_json, make_unique_dir, utc_timestamp


def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def metrics_to_record(
    metrics: Any,
    backbone_name: str,
    family: str,
    scale: str,
    checkpoint: str,
    run_dir: Path,
    best_path: Path,
    parameter_count: int,
) -> Dict[str, Any]:
    results_dict = dict(getattr(metrics, "results_dict", {}) or {})
    speed = dict(getattr(metrics, "speed", {}) or {})
    precision = safe_float(results_dict.get("metrics/precision(B)", 0.0), 0.0)
    recall = safe_float(results_dict.get("metrics/recall(B)", 0.0), 0.0)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "backbone": backbone_name,
        "family": family,
        "scale": scale,
        "initial_checkpoint": checkpoint,
        "run_dir": str(run_dir.resolve()),
        "best_model": str(best_path.resolve()),
        "parameters": int(parameter_count),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": safe_float(results_dict.get("metrics/mAP50(B)", 0.0), 0.0),
        "mAP50_95": safe_float(results_dict.get("metrics/mAP50-95(B)", 0.0), 0.0),
        "fitness": safe_float(results_dict.get("fitness", 0.0), 0.0),
        "preprocess_ms_per_image": safe_float(speed.get("preprocess")),
        "inference_ms_per_image": safe_float(speed.get("inference")),
        "loss_ms_per_image": safe_float(speed.get("loss")),
        "postprocess_ms_per_image": safe_float(speed.get("postprocess")),
    }


def save_metrics_record(path: Path, record: Mapping[str, Any]) -> None:
    atomic_write_json(path, dict(record))
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(record.keys()))
        writer.writeheader()
        writer.writerow(record)


def plot_training_curves(run_dir: Path) -> List[Path]:
    results_csv = run_dir / "results.csv"
    if not results_csv.is_file():
        return []
    df = pd.read_csv(results_csv)
    df.columns = [str(c).strip() for c in df.columns]
    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
    generated: List[Path] = []

    loss_specs = [
        ("train/box_loss", "Train box loss"),
        ("train/cls_loss", "Train class loss"),
        ("train/dfl_loss", "Train DFL loss"),
        ("val/box_loss", "Validation box loss"),
        ("val/cls_loss", "Validation class loss"),
        ("val/dfl_loss", "Validation DFL loss"),
    ]
    available = [(c, label) for c, label in loss_specs if c in df.columns]
    if available:
        fig, ax = plt.subplots(figsize=(10, 6))
        for column, label in available:
            ax.plot(df[epoch_col], df[column], label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and validation loss curves")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        out = run_dir / "loss_curves.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        generated.append(out)

    metric_specs = [
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
        ("metrics/mAP50(B)", "mAP50"),
        ("metrics/mAP50-95(B)", "mAP50–95"),
    ]
    available = [(c, label) for c, label in metric_specs if c in df.columns]
    if available:
        fig, ax = plt.subplots(figsize=(10, 6))
        for column, label in available:
            ax.plot(df[epoch_col], df[column], label=label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Validation metric curves")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        out = run_dir / "metric_curves.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        generated.append(out)
    return generated


def copy_immutable_artifacts(
    backbone_dir: Path,
    run_dir: Path,
    best_path: Path,
    metadata: Mapping[str, Any],
) -> Path:
    artifact_dir = make_unique_dir(
        backbone_dir / "immutable_artifacts", f"{run_dir.name}__{utc_timestamp()}"
    )
    shutil.copy2(best_path, artifact_dir / f"{run_dir.name}__best.pt")
    for filename in [
        "results.csv", "results.png", "loss_curves.png", "metric_curves.png",
        "args.yaml", "confusion_matrix.png", "confusion_matrix_normalized.png",
        "BoxF1_curve.png", "BoxP_curve.png", "BoxPR_curve.png", "BoxR_curve.png",
        "test_metrics.json", "test_metrics.csv",
    ]:
        source = run_dir / filename
        if source.is_file():
            shutil.copy2(source, artifact_dir / filename)
    atomic_write_json(artifact_dir / "artifact_metadata.json", dict(metadata))
    return artifact_dir


def collect_completed_metrics(output_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in output_root.glob("*/*/test_metrics.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(row, dict):
            rows.append(row)
    rows.sort(key=lambda r: (str(r.get("backbone")), str(r.get("run_dir"))))
    return rows


def create_ablation_summary(output_root: Path) -> Optional[Path]:
    rows = collect_completed_metrics(output_root)
    if not rows:
        return None
    summary_dir = make_unique_dir(output_root / "summaries", f"summary_{utc_timestamp()}")
    df = pd.DataFrame(rows)
    if "mAP50_95" in df.columns:
        df = df.sort_values("mAP50_95", ascending=False)
    df.to_csv(summary_dir / "ablation_summary.csv", index=False)
    atomic_write_json(summary_dir / "ablation_summary.json", df.to_dict(orient="records"))

    metrics = [
        ("mAP50_95", "mAP50–95"),
        ("mAP50", "mAP50"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    available = [(column, label) for column, label in metrics if column in df.columns]
    if available:
        x = list(range(len(df)))
        width = 0.8 / len(available)
        fig, ax = plt.subplots(figsize=(max(10, len(df) * 1.3), 6))
        for index, (column, label) in enumerate(available):
            offsets = [v + (index - (len(available) - 1) / 2) * width for v in x]
            ax.bar(offsets, df[column].astype(float), width=width, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(df["backbone"], rotation=30, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title("YOLO backbone ablation on the test split")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(summary_dir / "backbone_metric_comparison.png", dpi=180)
        plt.close(fig)

    if {"parameters", "mAP50_95", "backbone"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(df["parameters"], df["mAP50_95"])
        for _, row in df.iterrows():
            ax.annotate(
                str(row["backbone"]),
                (float(row["parameters"]), float(row["mAP50_95"])),
                xytext=(5, 5), textcoords="offset points",
            )
        ax.set_xlabel("Parameter count")
        ax.set_ylabel("mAP50–95")
        ax.set_title("Model size versus localization performance")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(summary_dir / "parameters_vs_map.png", dpi=180)
        plt.close(fig)
    return summary_dir
