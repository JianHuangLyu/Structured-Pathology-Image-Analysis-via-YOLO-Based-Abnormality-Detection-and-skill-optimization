#!/usr/bin/env python3
"""Run deterministic Teacher-reference shards concurrently, then freeze them."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ShardProgress:
    index: int
    processed: int | None
    total: int | None
    status: str
    failure_count: int
    activity_age_seconds: float | None


def command_text(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    remaining = max(0, round(seconds))
    days, remaining = divmod(remaining, 24 * 60 * 60)
    hours, remaining = divmod(remaining, 60 * 60)
    minutes, seconds = divmod(remaining, 60)
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def shard_report_path(dataset_root: Path, index: int, workers: int) -> Path:
    return (
        dataset_root
        / f"teacher_reference_failures.shard_{index:03d}_of_{workers:03d}.json"
    )


def load_shard_progress(
    *,
    dataset_root: Path,
    log_dir: Path,
    workers: int,
    now: float | None = None,
    not_before: float | None = None,
) -> list[ShardProgress]:
    current_time = time.time() if now is None else now
    rows: list[ShardProgress] = []
    for index in range(workers):
        report_path = shard_report_path(dataset_root, index, workers)
        log_path = log_dir / f"shard_{index:03d}.log"
        processed: int | None = None
        total: int | None = None
        status = "starting"
        failure_count = 0
        activity_times: list[float] = []

        try:
            report_mtime = report_path.stat().st_mtime
            if not_before is None or report_mtime >= not_before:
                payload = json.loads(report_path.read_text(encoding="utf-8"))
                raw_processed = payload.get("processed")
                raw_total = payload.get("total")
                raw_failures = payload.get("failure_count")
                if isinstance(raw_processed, int) and raw_processed >= 0:
                    processed = raw_processed
                if isinstance(raw_total, int) and raw_total >= 0:
                    total = raw_total
                if isinstance(raw_failures, int) and raw_failures >= 0:
                    failure_count = raw_failures
                status = str(payload.get("status") or "unknown")
                activity_times.append(report_mtime)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # A status refresh must never interrupt Teacher generation. Atomic
            # writes make this rare, but tolerate a missing or malformed report.
            pass

        try:
            log_mtime = log_path.stat().st_mtime
            if not_before is None or log_mtime >= not_before:
                activity_times.append(log_mtime)
        except OSError:
            pass

        activity_age = (
            max(0.0, current_time - max(activity_times))
            if activity_times
            else None
        )
        rows.append(
            ShardProgress(
                index=index,
                processed=processed,
                total=total,
                status=status,
                failure_count=failure_count,
                activity_age_seconds=activity_age,
            )
        )
    return rows


def progress_lines(
    rows: list[ShardProgress],
    *,
    elapsed_seconds: float | None,
    stale_after_seconds: float,
    process_returncodes: list[int | None] | None = None,
    rate_baseline_processed: int = 0,
) -> list[str]:
    reported_processed = sum(row.processed or 0 for row in rows)
    processed = max(reported_processed, rate_baseline_processed)
    totals_known = bool(rows) and all(row.total is not None for row in rows)
    total = sum(row.total or 0 for row in rows) if totals_known else None
    newly_processed = max(0, reported_processed - rate_baseline_processed)
    rate = (
        newly_processed / elapsed_seconds
        if elapsed_seconds is not None
        and elapsed_seconds > 0
        and newly_processed > 0
        else None
    )
    eta = (
        (total - processed) / rate
        if total is not None and rate is not None and rate > 0
        else None
    )
    if total:
        progress = f"{processed:,}/{total:,} ({processed / total:.1%})"
    elif totals_known:
        progress = f"{processed:,}/0"
    else:
        progress = f"{processed:,}/? (waiting for shard heartbeats)"

    summary = f"Teacher progress: {progress}"
    if rate is not None:
        summary += f" | {rate:.2f} items/s"
    if elapsed_seconds is not None:
        summary += f" | elapsed {format_duration(elapsed_seconds)}"
    if eta is not None:
        summary += f" | ETA {format_duration(eta)}"
    if rate_baseline_processed:
        summary += f" | resumed from {rate_baseline_processed:,}"

    if process_returncodes is not None:
        completed = sum(returncode == 0 for returncode in process_returncodes)
        running = sum(returncode is None for returncode in process_returncodes)
        failed = len(process_returncodes) - completed - running
        running_indexes = {
            index
            for index, returncode in enumerate(process_returncodes)
            if returncode is None
        }
    else:
        completed = sum(row.status.startswith("passed") for row in rows)
        failed = sum(
            row.status == "failed" or row.failure_count > 0
            for row in rows
        )
        running = len(rows) - completed - failed
        running_indexes = {
            row.index
            for row in rows
            if not row.status.startswith("passed")
            and row.status != "failed"
            and row.failure_count == 0
        }
    shard_summary = (
        f"Teacher shards: {completed}/{len(rows)} complete, {running} running"
    )
    if failed:
        shard_summary += f", {failed} failed"

    shard_values = []
    for row in rows:
        value = (
            f"{row.processed:,}/{row.total:,}"
            if row.processed is not None and row.total is not None
            else "starting"
        )
        shard_values.append(f"{row.index:03d}={value}")
    shard_lines = [
        "  shard progress: " + "  ".join(shard_values[offset : offset + 8])
        for offset in range(0, len(shard_values), 8)
    ]

    activity_ages = [
        row.activity_age_seconds
        for row in rows
        if row.activity_age_seconds is not None
    ]
    latest_activity = min(activity_ages) if activity_ages else None
    stalled = [
        row
        for row in rows
        if row.index in running_indexes
        and (
            (
                row.activity_age_seconds is None
                and (
                    elapsed_seconds is None
                    or elapsed_seconds >= stale_after_seconds
                )
            )
            or (
                row.activity_age_seconds is not None
                and row.activity_age_seconds >= stale_after_seconds
            )
        )
    ]
    activity = (
        "Teacher activity: "
        f"latest {format_duration(latest_activity)} ago"
    )
    if stalled:
        stalled_values = ", ".join(
            (
                f"{row.index:03d} "
                f"({format_duration(row.activity_age_seconds)} ago)"
            )
            for row in stalled
        )
        activity += (
            f" | WARNING no activity for >= "
            f"{format_duration(stale_after_seconds)}: {stalled_values}"
        )
    else:
        activity += " | all running shards active"

    return [summary, shard_summary, *shard_lines, activity]


def stop_processes(processes: list[subprocess.Popen[str]]) -> None:
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate missing frozen Teacher references through concurrent, "
            "non-overlapping shards and then write one validated manifest."
        )
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--target-skill", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--report-interval",
        type=float,
        default=60,
        help="Seconds between aggregate progress reports.",
    )
    parser.add_argument(
        "--stale-after",
        type=float,
        default=600,
        help="Warn when a running shard log has no activity for this many seconds.",
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Print one aggregate snapshot from existing shard reports and exit.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.report_interval <= 0:
        parser.error("--report-interval must be positive")
    if args.stale_after <= 0:
        parser.error("--stale-after must be positive")

    dataset_root = Path(args.dataset_root).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = ROOT / dataset_root
    dataset_root = dataset_root.resolve()
    log_dir = Path(args.log_dir).expanduser().resolve()
    if args.status_only:
        rows = load_shard_progress(
            dataset_root=dataset_root,
            log_dir=log_dir,
            workers=args.workers,
        )
        for line in progress_lines(
            rows,
            elapsed_seconds=None,
            stale_after_seconds=args.stale_after,
        ):
            print(line)
        return 0

    generator = ROOT / "Tools" / "generate_teacher_references.py"
    base = [
        args.python,
        "-u",
        str(generator),
        "--dataset-root",
        args.dataset_root,
        "--target-skill",
        args.target_skill,
    ]
    shard_commands = [
        [
            *base,
            "--shard-count",
            str(args.workers),
            "--shard-index",
            str(index),
            "--quiet-existing",
        ]
        for index in range(args.workers)
    ]
    finalize_command = [
        *base,
        "--quiet-existing",
        "--progress-interval",
        "1000",
    ]

    print(
        "Parallel Teacher generation: "
        f"{args.workers} deterministic shards",
        flush=True,
    )
    if args.dry_run:
        for index, command in enumerate(shard_commands):
            print(f"[shard {index:03d}] {command_text(command)}")
        print(f"[finalize] {command_text(finalize_command)}")
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    previous_rows = load_shard_progress(
        dataset_root=dataset_root,
        log_dir=log_dir,
        workers=args.workers,
    )
    rate_baseline_processed = sum(
        row.processed or 0 for row in previous_rows
    )
    if rate_baseline_processed:
        print(
            "Resuming Teacher generation from at least "
            f"{rate_baseline_processed:,} previously processed items.",
            flush=True,
        )
    processes: list[subprocess.Popen[str]] = []
    handles = []
    started_monotonic = time.monotonic()
    started_wall_time = time.time()
    try:
        for index, command in enumerate(shard_commands):
            log_path = log_dir / f"shard_{index:03d}.log"
            handle = log_path.open("a", encoding="utf-8")
            handles.append(handle)
            handle.write(f"$ {command_text(command)}\n")
            handle.flush()
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            processes.append(process)
            print(
                f"- shard {index:03d}: pid={process.pid}, log={log_path}",
                flush=True,
            )

        last_report = float("-inf")
        while True:
            running = [process for process in processes if process.poll() is None]
            failed = [
                (index, process.returncode)
                for index, process in enumerate(processes)
                if process.poll() not in (None, 0)
            ]
            if failed:
                stop_processes(processes)
                for index, returncode in failed:
                    log_path = log_dir / f"shard_{index:03d}.log"
                    tail = log_path.read_text(
                        encoding="utf-8",
                        errors="replace",
                    ).splitlines()[-30:]
                    print(
                        f"Teacher shard {index:03d} failed with "
                        f"return code {returncode}: {log_path}",
                        file=sys.stderr,
                    )
                    for line in tail:
                        print(f"  {line}", file=sys.stderr)
                return 1
            if not running:
                break
            now = time.monotonic()
            if now - last_report >= args.report_interval:
                rows = load_shard_progress(
                    dataset_root=dataset_root,
                    log_dir=log_dir,
                    workers=args.workers,
                    not_before=started_wall_time,
                )
                lines = progress_lines(
                    rows,
                    elapsed_seconds=now - started_monotonic,
                    stale_after_seconds=args.stale_after,
                    process_returncodes=[
                        process.poll() for process in processes
                    ],
                    rate_baseline_processed=rate_baseline_processed,
                )
                for line in lines:
                    print(line, flush=True)
                last_report = now
            time.sleep(2)
    except BaseException:
        stop_processes(processes)
        raise
    finally:
        for handle in handles:
            handle.close()

    print(
        "All Teacher shards completed; validating all references and "
        "writing the single frozen manifest.",
        flush=True,
    )
    return subprocess.run(finalize_command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
