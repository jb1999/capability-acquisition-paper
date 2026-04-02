"""Task queue and orchestration for multi-GPU experiment runs.

Uses a file-locked JSON queue on shared storage. Each server runs an
independent worker that atomically claims tasks. Faster GPUs naturally
process more checkpoints.

Usage:
    # Create a queue (once, from any server):
    python -m geometric.orchestrate create --model 160m --phase coarse

    # Check status:
    python -m geometric.orchestrate status

    # Reset failed/running tasks:
    python -m geometric.orchestrate reset-failed
    python -m geometric.orchestrate reset-running
"""

import argparse
import json
import os
import socket
import tempfile
import time
from pathlib import Path
from filelock import FileLock

from geometric import PYTHIA_STEPS
PROJECT_ROOT = Path(".")


QUEUE_DIR = PROJECT_ROOT / "queues"
QUEUE_DIR.mkdir(exist_ok=True)

# Legacy single-queue path (for migration)
_LEGACY_QUEUE = PROJECT_ROOT / "task_queue.json"


def _queue_file(model_size: str, phase: str) -> Path:
    """Get queue file path for a model/phase combo."""
    return QUEUE_DIR / f"pythia-{model_size}-deduped_{phase}.json"


def _lock_file(queue_file: Path) -> Path:
    return Path(str(queue_file) + ".lock")


def _find_active_queues() -> list[Path]:
    """Find all queue files that have pending or running tasks."""
    queues = []
    for qf in sorted(QUEUE_DIR.glob("*.json")):
        if qf.suffix == ".lock":
            continue
        queues.append(qf)
    return queues


def _atomic_write_json(path: Path, data):
    """Write JSON atomically: write to temp file, then os.rename().

    os.rename() is atomic on POSIX (even on NFS for same-directory renames),
    so readers never see a partially-written file.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.rename(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _safe_read_json(path: Path, retries: int = 3, delay: float = 0.5) -> list:
    """Read JSON with retries for transient NFS cache issues."""
    for attempt in range(retries):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                raise


# --- Queue operations (file-locked + atomic writes) ---

def create_queue(
    model_size: str,
    phase: str,
    steps: list[int] | None = None,
    measures: list[str] | None = None,
):
    """Create a new task queue."""
    steps = steps or PYTHIA_STEPS

    if measures is None:
        if phase == "coarse":
            measures = ["param_stats", "behavioral", "loss_barrier"]
        elif phase == "medium":
            measures = ["hessian_topk", "hessian_trace", "grad_covariance"]
        elif phase == "fine":
            measures = ["capability_hessian", "llc", "hessian_topk_200"]
        else:
            measures = []

    tasks = [
        {
            "id": i,
            "model_size": model_size,
            "step": step,
            "measures": measures,
            "phase": phase,
            "status": "pending",
            "worker": None,
            "started_at": None,
            "completed_at": None,
            "error": None,
        }
        for i, step in enumerate(steps)
    ]

    qf = _queue_file(model_size, phase)
    _atomic_write_json(qf, tasks)

    print(f"Created queue: {len(tasks)} tasks for pythia-{model_size}-deduped ({phase} pass)")
    print(f"Queue file: {qf}")
    print(f"Measures: {measures}")


def claim_next_task(model_size: str | None = None, phase: str | None = None) -> dict | None:
    """Atomically claim the next pending task.

    If model_size and phase are given, claim from that specific queue.
    Otherwise, scan all queues and claim from the first one with pending work.
    """
    if model_size and phase:
        queue_files = [_queue_file(model_size, phase)]
    else:
        queue_files = _find_active_queues()
        if _LEGACY_QUEUE.exists():
            queue_files.append(_LEGACY_QUEUE)

    for qf in queue_files:
        if not qf.exists():
            continue
        lock = FileLock(_lock_file(qf), timeout=30)
        with lock:
            tasks = _safe_read_json(qf)

            for task in tasks:
                if task["status"] == "pending":
                    task["status"] = "running"
                    task["worker"] = socket.gethostname()
                    task["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    task["_queue_file"] = str(qf)
                    _atomic_write_json(qf, tasks)
                    return task

    return None


def mark_complete(task_id: int, queue_file: Path | str | None = None):
    """Mark a task as completed."""
    qf = Path(queue_file) if queue_file else _LEGACY_QUEUE
    lock = FileLock(_lock_file(qf), timeout=30)
    with lock:
        tasks = _safe_read_json(qf)
        for task in tasks:
            if task["id"] == task_id:
                task["status"] = "completed"
                task["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                task["error"] = None
                break
        _atomic_write_json(qf, tasks)


def mark_failed(task_id: int, error_msg: str, queue_file: Path | str | None = None):
    """Mark a task as failed."""
    qf = Path(queue_file) if queue_file else _LEGACY_QUEUE
    lock = FileLock(_lock_file(qf), timeout=30)
    with lock:
        tasks = _safe_read_json(qf)
        for task in tasks:
            if task["id"] == task_id:
                task["status"] = "failed"
                task["error"] = error_msg[:500]
                break
        _atomic_write_json(qf, tasks)


def _reset_by_status(target_status: str, queue_file: Path | None = None):
    """Reset all tasks with target_status back to pending."""
    queue_files = [queue_file] if queue_file else _find_active_queues()
    if not queue_file and _LEGACY_QUEUE.exists():
        queue_files.append(_LEGACY_QUEUE)

    total = 0
    for qf in queue_files:
        if not qf.exists():
            continue
        lock = FileLock(_lock_file(qf), timeout=30)
        with lock:
            tasks = _safe_read_json(qf)
            count = 0
            for task in tasks:
                if task["status"] == target_status:
                    task["status"] = "pending"
                    task["worker"] = None
                    task["started_at"] = None
                    task["error"] = None
                    count += 1
            if count:
                _atomic_write_json(qf, tasks)
                print(f"  {qf.name}: reset {count} {target_status} → pending")
            total += count
    print(f"Total: reset {total} tasks")


def reset_failed(queue_file: Path | None = None):
    """Reset all failed tasks back to pending."""
    _reset_by_status("failed", queue_file)


def reset_running(queue_file: Path | None = None):
    """Reset all running tasks back to pending (for crashed workers)."""
    _reset_by_status("running", queue_file)


def get_status(queue_file: Path | None = None) -> list[dict]:
    """Get status for one or all queues."""
    if queue_file:
        queue_files = [queue_file]
    else:
        queue_files = _find_active_queues()
        if _LEGACY_QUEUE.exists():
            queue_files.append(_LEGACY_QUEUE)

    results = []
    for qf in queue_files:
        if not qf.exists():
            continue
        tasks = _safe_read_json(qf)

        by_status = {}
        for task in tasks:
            s = task["status"]
            by_status[s] = by_status.get(s, 0) + 1

        by_worker = {}
        for task in tasks:
            if task["worker"]:
                w = task["worker"]
                by_worker[w] = by_worker.get(w, 0) + 1

        results.append({
            "file": qf.name,
            "total": len(tasks),
            "by_status": by_status,
            "by_worker": by_worker,
            "phase": tasks[0]["phase"] if tasks else "unknown",
            "model": tasks[0]["model_size"] if tasks else "unknown",
        })
    return results


# --- CLI ---

def print_status():
    """Print queue status for all queues."""
    results = get_status()
    if not results:
        print("No queues found.")
        return
    for s in results:
        print(f"Queue: pythia-{s['model']}-deduped ({s['phase']} pass)  [{s['file']}]")
        print(f"  Total: {s['total']}")
        for status_name, count in sorted(s["by_status"].items()):
            print(f"    {status_name}: {count}")
        if s["by_worker"]:
            print("  Workers:")
            for worker, count in sorted(s["by_worker"].items()):
                print(f"    {worker}: {count} tasks")
        print()


def main():
    parser = argparse.ArgumentParser(description="Task queue management")
    sub = parser.add_subparsers(dest="command")

    p_create = sub.add_parser("create")
    p_create.add_argument("--model", required=True, help="Model size (e.g., 160m, 410m)")
    p_create.add_argument("--phase", required=True, choices=["coarse", "medium", "fine"])
    p_create.add_argument("--steps", type=int, nargs="*", default=None)

    sub.add_parser("status")
    sub.add_parser("reset-failed")
    sub.add_parser("reset-running")

    args = parser.parse_args()

    if args.command == "create":
        create_queue(args.model, args.phase, args.steps)
    elif args.command == "status":
        print_status()
    elif args.command == "reset-failed":
        reset_failed()
    elif args.command == "reset-running":
        reset_running()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
