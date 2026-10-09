#!/usr/bin/env python3
"""Move running SkillOpt jobs to another Slurm account at safe checkpoints.

The monitor snapshots every cell's ``last_completed_step``.  Once all cells
belonging to a component have completed the requested number of additional
steps, it submits a replacement job with an ``afterany`` dependency and only
then cancels the old job.  The replacement therefore cannot run concurrently
with the old job, and a submission failure never destroys the running job.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = ROOT / "outputs" / "vlm_ablation" / "one_week" / "seed_2026"
DEFAULT_STATE_PATH = ROOT / ".runtime" / "wallet_switch" / "state.json"
COMPONENTS = ("skill", "prompt")
ACCOUNT_OPTIONS = {"-A", "--account"}
DEPENDENCY_OPTIONS = {"-d", "--dependency"}
FLAG_OPTIONS_TO_DROP = {"--parsable", "--test-only"}


class WalletSwitchError(RuntimeError):
    """A fail-closed wallet switch error."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WalletSwitchError(f"Cannot read valid JSON from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise WalletSwitchError(f"Expected a JSON object in {path}")
    return payload


def checkpoint_step(path: Path) -> int:
    payload = load_json(path)
    value = payload.get("last_completed_step")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WalletSwitchError(
            f"Invalid last_completed_step={value!r} in {path}"
        )
    skill_path = payload.get("current_skill_path")
    if value > 0 and (not isinstance(skill_path, str) or not Path(skill_path).is_file()):
        raise WalletSwitchError(
            f"Checkpoint step {value} has no readable current_skill_path in {path}"
        )
    return value


def discover_checkpoints(run_root: Path, component: str) -> list[Path]:
    return sorted(
        run_root.glob(f"*/{component}/seed_*/skillopt/runtime_state.json")
    )


def checkpoint_status(
    baselines: dict[str, int],
    advances: int,
) -> tuple[bool, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    ready = True
    for raw_path, baseline in sorted(baselines.items()):
        path = Path(raw_path)
        current = checkpoint_step(path)
        target = baseline + advances
        reached = current >= target
        ready = ready and reached
        rows.append(
            {
                "path": raw_path,
                "baseline_step": baseline,
                "current_step": current,
                "target_step": target,
                "ready": reached,
            }
        )
    return ready, rows


def parse_job_argument(value: str) -> tuple[str, str]:
    component, separator, job_id = value.partition("=")
    if separator != "=" or component not in COMPONENTS or not job_id.isdigit():
        raise argparse.ArgumentTypeError(
            "--job must be skill=JOB_ID or prompt=JOB_ID"
        )
    return component, job_id


def run_command(
    command: Sequence[str],
    *,
    cwd: Path = ROOT,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            check=check,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise WalletSwitchError(f"Command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise WalletSwitchError(
            f"Command failed ({exc.returncode}): {shlex.join(command)}: {detail}"
        ) from exc


def inspect_slurm_job(job_id: str) -> dict[str, str] | None:
    result = run_command(["scontrol", "show", "job", job_id], check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        if "Invalid job id" in detail:
            return None
        raise WalletSwitchError(f"Cannot inspect Slurm job {job_id}: {detail}")

    fields: dict[str, str] = {}
    for key in ("Account", "JobName", "JobState", "Command", "WorkDir", "UserId"):
        match = re.search(rf"(?:^|\s){key}=(\S+)", result.stdout, re.MULTILINE)
        if match:
            fields[key] = match.group(1)
    submit_line = next(
        (
            line.strip()[len("SubmitLine=") :]
            for line in result.stdout.splitlines()
            if line.strip().startswith("SubmitLine=")
        ),
        "",
    )
    fields["SubmitLine"] = submit_line
    if not all(fields.get(key) for key in ("Account", "Command", "WorkDir", "SubmitLine")):
        raise WalletSwitchError(
            f"Slurm job {job_id} did not expose Account/Command/WorkDir/SubmitLine"
        )
    return fields


def remove_sbatch_option(tokens: list[str], names: set[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in names:
            index += 2
            continue
        if any(token.startswith(name + "=") for name in names if name.startswith("--")):
            index += 1
            continue
        result.append(token)
        index += 1
    return result


def replacement_command(
    submit_line: str,
    *,
    new_account: str,
    old_job_id: str,
    test_only: bool = False,
) -> list[str]:
    tokens = shlex.split(submit_line)
    if not tokens or Path(tokens[0]).name != "sbatch":
        raise WalletSwitchError(f"Unsupported SubmitLine: {submit_line!r}")
    arguments = remove_sbatch_option(tokens[1:], ACCOUNT_OPTIONS)
    arguments = remove_sbatch_option(arguments, DEPENDENCY_OPTIONS)
    arguments = [token for token in arguments if token not in FLAG_OPTIONS_TO_DROP]
    prefix = ["sbatch", f"--account={new_account}"]
    if test_only:
        prefix.append("--test-only")
    else:
        prefix.extend(["--parsable", f"--dependency=afterany:{old_job_id}"])
    return prefix + arguments


def validate_job_scope(
    *,
    component: str,
    job_id: str,
    details: dict[str, str],
    new_account: str,
) -> None:
    expected_command = (ROOT / "main.sh").resolve()
    actual_command = Path(details["Command"]).resolve()
    actual_workdir = Path(details["WorkDir"]).resolve()
    if actual_command != expected_command or actual_workdir != ROOT.resolve():
        raise WalletSwitchError(
            f"Refusing job {job_id}: expected {expected_command} in {ROOT}, "
            f"got {actual_command} in {actual_workdir}"
        )
    if component not in details.get("JobName", ""):
        raise WalletSwitchError(
            f"Refusing job {job_id}: JobName={details.get('JobName')!r} "
            f"does not match component {component!r}"
        )
    if details["Account"].lower() == new_account.lower():
        raise WalletSwitchError(
            f"Job {job_id} already uses account {new_account}; no switch is needed"
        )
    owner = details.get("UserId", "").split("(", 1)[0]
    if owner and owner != os.environ.get("USER", owner):
        raise WalletSwitchError(f"Refusing to manage job {job_id} owned by {owner}")


def initialise_state(args: argparse.Namespace) -> dict[str, Any]:
    jobs: dict[str, Any] = {}
    for component, job_id in args.job:
        if component in jobs:
            raise WalletSwitchError(f"Duplicate --job component: {component}")
        details = inspect_slurm_job(job_id)
        if details is None:
            raise WalletSwitchError(f"Slurm job {job_id} does not exist")
        validate_job_scope(
            component=component,
            job_id=job_id,
            details=details,
            new_account=args.new_account,
        )
        # Validate the new account and the complete resource request before
        # spending hours waiting for the checkpoint threshold.  Slurm's
        # --test-only performs admission testing without creating a job.
        run_command(
            replacement_command(
                details["SubmitLine"],
                new_account=args.new_account,
                old_job_id=job_id,
                test_only=True,
            )
        )
        paths = discover_checkpoints(args.run_root, component)
        if len(paths) != args.expected_cells:
            raise WalletSwitchError(
                f"Expected {args.expected_cells} {component} checkpoints under "
                f"{args.run_root}, found {len(paths)}"
            )
        baselines = {str(path.resolve()): checkpoint_step(path) for path in paths}
        jobs[component] = {
            "old_job_id": job_id,
            "old_account": details["Account"],
            "submit_line": details["SubmitLine"],
            "baselines": baselines,
            "replacement_job_id": None,
            "old_job_cancelled": False,
            "status": "waiting_for_checkpoint",
            "last_checkpoint_rows": [],
        }

    state = {
        "version": 1,
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "new_account": args.new_account,
        "run_root": str(args.run_root.resolve()),
        "checkpoint_advances": args.checkpoint_advances,
        "jobs": jobs,
    }
    return state


def validate_existing_state(state: dict[str, Any], args: argparse.Namespace) -> None:
    expected_jobs = {component: job_id for component, job_id in args.job}
    actual_jobs = {
        component: str(payload.get("old_job_id"))
        for component, payload in state.get("jobs", {}).items()
    }
    expected = {
        "new_account": args.new_account,
        "run_root": str(args.run_root.resolve()),
        "checkpoint_advances": args.checkpoint_advances,
        "jobs": expected_jobs,
    }
    actual = {
        "new_account": state.get("new_account"),
        "run_root": state.get("run_root"),
        "checkpoint_advances": state.get("checkpoint_advances"),
        "jobs": actual_jobs,
    }
    if actual != expected:
        raise WalletSwitchError(
            "Existing monitor state does not match this invocation. "
            f"Expected {expected}, found {actual}. Use a different --state-file."
        )


def print_rows(component: str, rows: list[dict[str, Any]]) -> None:
    summary = ", ".join(
        f"{Path(row['path']).parents[3].name}:"
        f"{row['current_step']}/{row['target_step']}"
        for row in rows
    )
    print(f"[{utc_now()}] {component}: {summary}", flush=True)


def submit_replacement(payload: dict[str, Any], new_account: str) -> str:
    old_job_id = str(payload["old_job_id"])
    submit_line = str(payload["submit_line"])
    test_command = replacement_command(
        submit_line,
        new_account=new_account,
        old_job_id=old_job_id,
        test_only=True,
    )
    run_command(test_command)
    command = replacement_command(
        submit_line,
        new_account=new_account,
        old_job_id=old_job_id,
    )
    result = run_command(command)
    replacement_id = result.stdout.strip().split(";", 1)[0]
    if not replacement_id.isdigit():
        raise WalletSwitchError(
            f"Could not parse replacement job ID from sbatch: {result.stdout!r}"
        )
    return replacement_id


def process_component(
    *,
    component: str,
    payload: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
    dry_run: bool,
) -> bool:
    if payload.get("status") in {"switched", "finished_without_switch"}:
        return True

    old_job_id = str(payload["old_job_id"])
    old_details = inspect_slurm_job(old_job_id)
    replacement_id = payload.get("replacement_job_id")

    if replacement_id:
        if old_details is not None and not payload.get("old_job_cancelled"):
            if dry_run:
                print(f"[dry-run] would scancel {old_job_id}", flush=True)
                return False
            run_command(["scancel", old_job_id])
            payload["old_job_cancelled"] = True
            payload["cancelled_at_utc"] = utc_now()
            state["updated_at_utc"] = utc_now()
            atomic_json(state_path, state)
            print(
                f"[{utc_now()}] cancelled old {component} job {old_job_id}; "
                f"replacement {replacement_id} is dependency-protected",
                flush=True,
            )
            return False
        if old_details is None:
            replacement = inspect_slurm_job(str(replacement_id))
            if replacement is None:
                raise WalletSwitchError(
                    f"Both old job {old_job_id} and replacement {replacement_id} disappeared"
                )
            if replacement["Account"].lower() != str(state["new_account"]).lower():
                raise WalletSwitchError(
                    f"Replacement {replacement_id} uses unexpected account "
                    f"{replacement['Account']}"
                )
            payload["status"] = "switched"
            payload["verified_at_utc"] = utc_now()
            state["updated_at_utc"] = utc_now()
            atomic_json(state_path, state)
            print(
                f"[{utc_now()}] verified {component}: old={old_job_id}, "
                f"replacement={replacement_id}, account={replacement['Account']}, "
                f"state={replacement.get('JobState', 'unknown')}",
                flush=True,
            )
            return True
        return False

    if old_details is None:
        payload["status"] = "finished_without_switch"
        payload["finished_at_utc"] = utc_now()
        state["updated_at_utc"] = utc_now()
        atomic_json(state_path, state)
        print(
            f"[{utc_now()}] {component} job {old_job_id} finished before the threshold; "
            "no replacement submitted",
            flush=True,
        )
        return True

    ready, rows = checkpoint_status(
        payload["baselines"], int(state["checkpoint_advances"])
    )
    payload["last_checkpoint_rows"] = rows
    payload["last_checked_at_utc"] = utc_now()
    print_rows(component, rows)
    if not ready:
        return False

    if dry_run:
        command = replacement_command(
            str(payload["submit_line"]),
            new_account=str(state["new_account"]),
            old_job_id=old_job_id,
        )
        print(f"[dry-run] would run: {shlex.join(command)}", flush=True)
        print(f"[dry-run] then would scancel {old_job_id}", flush=True)
        return False

    replacement_id = submit_replacement(payload, str(state["new_account"]))
    payload["replacement_job_id"] = replacement_id
    payload["status"] = "replacement_submitted"
    payload["submitted_at_utc"] = utc_now()
    state["updated_at_utc"] = utc_now()
    atomic_json(state_path, state)
    print(
        f"[{utc_now()}] submitted replacement {component} job {replacement_id} "
        f"under account {state['new_account']} afterany:{old_job_id}",
        flush=True,
    )
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Wait for SkillOpt checkpoints, then safely replace Slurm jobs under "
            "a new account."
        )
    )
    parser.add_argument(
        "--job",
        action="append",
        type=parse_job_argument,
        required=True,
        metavar="COMPONENT=JOB_ID",
        help="Job to manage; repeat for skill and prompt",
    )
    parser.add_argument("--new-account", required=True, help="New Slurm account/wallet ID")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
        help=f"Experiment root (default: {DEFAULT_RUN_ROOT})",
    )
    parser.add_argument(
        "--checkpoint-advances",
        type=int,
        default=1,
        help="Additional completed steps required in every cell (default: 1)",
    )
    parser.add_argument(
        "--expected-cells",
        type=int,
        default=3,
        help="Expected Student model cells per component (default: 3)",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=60,
        help="Polling interval (default: 60)",
    )
    parser.add_argument(
        "--max-wait-hours",
        type=float,
        default=12.0,
        help="Fail instead of monitoring forever (default: 12)",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help=f"Durable exactly-once state (default: {DEFAULT_STATE_PATH})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and report without sbatch/scancel",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Perform one poll and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.run_root = args.run_root.expanduser().resolve()
    args.state_file = args.state_file.expanduser().resolve()
    if args.checkpoint_advances < 0:
        raise WalletSwitchError("--checkpoint-advances must be non-negative")
    if args.expected_cells < 1 or args.poll_seconds < 1 or args.max_wait_hours <= 0:
        raise WalletSwitchError("expected cells, polling, and max wait must be positive")

    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.state_file.with_suffix(args.state_file.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise WalletSwitchError(
                f"Another wallet switch monitor holds {lock_path}"
            ) from exc

        if args.state_file.is_file():
            state = load_json(args.state_file)
            validate_existing_state(state, args)
            print(f"[{utc_now()}] resumed monitor state {args.state_file}", flush=True)
        else:
            state = initialise_state(args)
            if not args.dry_run:
                atomic_json(args.state_file, state)
            print(f"[{utc_now()}] checkpoint baselines captured", flush=True)
            for component, payload in state["jobs"].items():
                rows = [
                    {"path": path, "current_step": step, "target_step": step + args.checkpoint_advances}
                    for path, step in payload["baselines"].items()
                ]
                print_rows(component, rows)

        stop_requested = False

        def request_stop(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        deadline = time.monotonic() + args.max_wait_hours * 3600

        while not stop_requested:
            complete = True
            for component, payload in state["jobs"].items():
                complete = process_component(
                    component=component,
                    payload=payload,
                    state=state,
                    state_path=args.state_file,
                    dry_run=args.dry_run,
                ) and complete
            if complete:
                state["status"] = "completed"
                state["updated_at_utc"] = utc_now()
                if not args.dry_run:
                    atomic_json(args.state_file, state)
                print(f"[{utc_now()}] all requested wallet switches are complete", flush=True)
                return 0
            if args.once or args.dry_run:
                return 0
            if time.monotonic() >= deadline:
                raise WalletSwitchError(
                    f"Checkpoint threshold was not reached within {args.max_wait_hours} hours"
                )
            time.sleep(args.poll_seconds)

        print(f"[{utc_now()}] stop requested; durable state preserved", flush=True)
        return 130


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except WalletSwitchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
