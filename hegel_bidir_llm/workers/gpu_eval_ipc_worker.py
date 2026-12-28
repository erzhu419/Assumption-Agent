"""Serve strict FP32 KernelBench requests inside a scheduler-managed GPU job."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

if not __package__:  # Support launching the script directly from a scheduler.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegel_bidir_llm.adapters import kernelbench_eval
from hegel_bidir_llm.core.types import EvalFeedback, TaskSpec
from hegel_bidir_llm.workers import compute_verifier_revision, write_json


_DEVICE_FIELDS = ("device_name", "torch_version", "triton_version", "cuda_version", "gpu_uuid")


def _device_info() -> tuple[str, str, str, str, str]:
    import torch

    runtime = kernelbench_eval._runtime_metadata(torch)
    return tuple(runtime[field] for field in _DEVICE_FIELDS)


class _InvalidReference(ValueError):
    """A reference validation error safe to include in feedback."""


def _task(req: dict, root: Path) -> TaskSpec:
    relative = req.get("relative_path")
    code = req.get("task_code")
    metadata = {}
    if relative:
        path = (root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise _InvalidReference("Reference path outside the KernelBench directory")
        metadata = {"relative_path": relative, "path": str(path)}
        try:
            code = path.read_bytes().decode("utf-8")
        except FileNotFoundError:
            # The client may have the only copy of the reference.
            pass
    if not isinstance(code, str) or not code.strip():
        raise _InvalidReference("Missing KernelBench reference")
    digest = req.get("task_sha256")
    if digest is not None and hashlib.sha256(code.encode()).hexdigest() != digest:
        raise _InvalidReference("Reference SHA-256 mismatch")
    return TaskSpec(
        req["task_id"], req["family"], req["level"], code,
        baseline_eager_ms=req.get("baseline_eager_ms"),
        baseline_compile_ms=req.get("baseline_compile_ms"),
        roofline_ms=req.get("roofline_ms"), roofline_regime=req.get("roofline_regime", "unknown"),
        metadata=metadata,
    )


def _mock_feedback(task: TaskSpec) -> EvalFeedback:
    """Synthetic one-millisecond result for CPU transport tests only."""
    return EvalFeedback(
        True, "pass_mock", median_ms=1.0, speedup_vs_eager=task.baseline_eager_ms,
        speedup_vs_compile=task.baseline_compile_ms,
        over_roofline=1.0 / task.roofline_ms if task.roofline_ms else None,
        edge_shape_ok=True, triton_launch_count=3, strict_fp32=True, multi_seed_ok=True,
        peak_vram_mb=1.0, prescreen_hit_rules=("mock",),
    )


def _log(ipc: Path, message: str) -> None:
    with (ipc / "worker.log").open("a", encoding="utf-8") as log:
        log.write(f"{time.time():.3f} {message}\n")


def _write_feedback(path: Path, feedback: EvalFeedback, runtime: dict) -> None:
    write_json(path, {
        **asdict(feedback), **runtime, "edge_qualified": feedback.edge_qualified,
        "verifier_sha256": compute_verifier_revision(),
    })


def _process(path: Path, args: argparse.Namespace, runtime: dict) -> None:
    start = time.monotonic()
    # The unique request filename identifies this attempt, even for malformed JSON.
    response = args.ipc_dir / "resp" / path.name
    claimed = path.with_suffix(".processing")
    try:
        path.rename(claimed)
    except FileNotFoundError:
        return
    try:
        req = json.loads(claimed.read_bytes())
        if req.get("req_id", path.stem) != path.stem:
            raise ValueError("Mismatched request ID")
        task = _task(req, args.kernelbench_dir)
        code, job_id = req["candidate_code"], req["job_id"]
        if args.mock_eval:
            feedback = _mock_feedback(task)
        else:
            feedback = kernelbench_eval.evaluate_candidate(code, task, job_id)
        _write_feedback(response, feedback, runtime)
    except Exception as exc:
        message = str(exc) if isinstance(exc, _InvalidReference) else "IPC worker request failed"
        _log(args.ipc_dir, f"{path.name!r} {message} ({type(exc).__name__})")
        feedback = EvalFeedback(
            False, "evaluator_error", message, "remote_ipc", is_infra_error=True,
            wall_eval_s=time.monotonic() - start,
        )
        _write_feedback(response, feedback, runtime)
    finally:
        # Cancellation removes the claim before removing any existing reply.
        # If publication raced with cancellation, discard the late reply here.
        try:
            claimed.unlink()
        except FileNotFoundError:
            response.unlink(missing_ok=True)


def _serve(args: argparse.Namespace) -> None:
    ipc = args.ipc_dir
    requests = ipc / "req"
    # Give clients already uploading a request time to publish it during startup.
    stale_before = time.time() - 300
    for directory in (ipc, requests, ipc / "resp"):
        directory.mkdir(parents=True, exist_ok=True)
        for temp in directory.glob("*.tmp"):
            try:
                if temp.is_file() and temp.stat().st_mtime < stale_before:
                    temp.unlink()
            except FileNotFoundError:
                continue
    ready, done, stop = ipc / "READY.json", ipc / "DONE.json", ipc / "STOP"
    ready.unlink(missing_ok=True)
    done.unlink(missing_ok=True)
    stop.unlink(missing_ok=True)
    info = ("mock",) * len(_DEVICE_FIELDS) if args.mock_eval else _device_info()
    runtime = dict(zip(_DEVICE_FIELDS, info, strict=True))
    status = {
        "pid": os.getpid(), **runtime, "started_at": time.time(),
        "verifier_sha256": compute_verifier_revision(),
    }
    write_json(ready, {**status, "status": "ready"})
    deadline = time.monotonic() + args.idle_timeout_s
    while not stop.exists() and time.monotonic() < deadline:
        # Fixed-width nanosecond timestamps sort FIFO, with a random UUID tie-break.
        pending = sorted(requests.glob("*.json"), key=lambda path: path.name)
        if not pending:
            time.sleep(min(args.poll_s, max(0.0, deadline - time.monotonic())))
        for path in pending:
            if stop.exists():
                break
            _process(path, args, runtime)
            deadline = time.monotonic() + args.idle_timeout_s
    ready.unlink(missing_ok=True)
    write_json(done, {**status, "status": "done", "finished_at": time.time()})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc-dir", type=Path, required=True)
    parser.add_argument("--kernelbench-dir", type=Path, required=True)
    parser.add_argument("--idle-timeout-s", type=int, default=3600)
    parser.add_argument("--poll-s", type=float, default=0.5)
    parser.add_argument("--mock-eval", action="store_true", help="Synthetic results for local CPU tests only")
    args = parser.parse_args(argv)
    if args.idle_timeout_s < 0 or not math.isfinite(args.poll_s) or args.poll_s <= 0:
        parser.error("Use a nonnegative idle timeout and a positive finite polling interval")
    try:
        args.kernelbench_dir = args.kernelbench_dir.resolve()
        _serve(args)
    except Exception as exc:
        try:
            _log(args.ipc_dir, f"Worker stopped ({type(exc).__name__})")
            (args.ipc_dir / "READY.json").unlink(missing_ok=True)
        except OSError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
