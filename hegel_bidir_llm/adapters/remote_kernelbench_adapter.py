"""Send KernelBench evaluations to a worker over shared files or SSH."""
from __future__ import annotations

from dataclasses import fields
import hashlib
import json
from pathlib import Path
import re
from shlex import quote
import subprocess
import time
from uuid import uuid4

from .kernelbench_adapter import KernelBenchAdapter
from .. import checkpoint
from ..core.types import EvalFeedback, TaskSpec
from ..workers import compute_verifier_revision, write_json


class _InvalidWorkerResponse(ValueError):
    """A validation error safe to include in feedback."""


def _feedback(data: dict) -> EvalFeedback:
    if type(data.get("passed")) is not bool:
        raise ValueError("Invalid evaluation response")
    values = {f.name: data[f.name] for f in fields(EvalFeedback) if f.init and f.name in data}
    if "prescreen_hit_rules" in values:
        values["prescreen_hit_rules"] = tuple(values["prescreen_hit_rules"])
    return EvalFeedback(**values)


class RemoteKernelBenchAdapter(KernelBenchAdapter):
    def __init__(
        self, remote_host: str, remote_ipc_dir: str, timeout_s: int = 300,
        poll_s: float = 0.5, ssh_timeout_s: int = 30,
        allow_mock: bool = False, expected_device: str | None = None,
        expected_verifier_sha256: str | None = None,
    ):
        self.remote_host = remote_host
        self.remote_ipc_dir = Path(remote_ipc_dir)
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.ssh_timeout_s = ssh_timeout_s
        self.allow_mock = allow_mock
        self.expected_device = expected_device
        if not allow_mock and expected_verifier_sha256 is None:
            expected_verifier_sha256 = compute_verifier_revision()
        self.expected_verifier_sha256 = expected_verifier_sha256

    def _ssh(self, deadline: float, command: str, *, input_text: str | None = None) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", self.remote_host, command]
        return subprocess.run(
            cmd, check=True, timeout=min(self.ssh_timeout_s, remaining),
            input=input_text, stdin=subprocess.DEVNULL if input_text is None else None,
            capture_output=True, text=True, encoding="utf-8",
        ).stdout

    def _verify_device(self, deadline: float) -> None:
        ready = self.remote_ipc_dir / "READY.json"
        if self.remote_host == "local":
            text = ready.read_text(encoding="utf-8")
        else:
            text = self._ssh(deadline, f"cat -- {quote(str(ready))}")
        status = json.loads(text)
        if not isinstance(status, dict):
            raise _InvalidWorkerResponse("Invalid worker status")
        if self.expected_device is not None and status.get("device_name") != self.expected_device:
            raise _InvalidWorkerResponse("Worker device does not match the baseline")
        if (not self.allow_mock and self.expected_verifier_sha256 is not None
                and status.get("verifier_sha256") != self.expected_verifier_sha256):
            raise _InvalidWorkerResponse("Worker verifier revision mismatch")

    def _submit(self, path: Path, payload: dict, deadline: float) -> None:
        if self.remote_host == "local":
            write_json(path, payload)
            return
        temporary = quote(str(path.with_suffix(".tmp")))
        self._ssh(
            deadline, f"cat > {temporary} && mv -- {temporary} {quote(str(path))}",
            input_text=json.dumps(payload, allow_nan=False),
        )

    def _receive(self, path: Path, deadline: float) -> EvalFeedback | None:
        if self.remote_host == "local":
            if not path.is_file():
                return None
            text = path.read_text(encoding="utf-8")
            path.unlink()
        else:
            remote = quote(str(path))
            text = self._ssh(deadline, f"if test -f {remote}; then cat -- {remote}; fi")
            if not text:
                return None
            self._ssh(deadline, f"rm -- {remote}")
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Invalid evaluation response")
        if (not self.allow_mock and self.expected_verifier_sha256 is not None
                and data.get("verifier_sha256") != self.expected_verifier_sha256):
            raise _InvalidWorkerResponse("Worker response verifier revision mismatch")
        return _feedback(data)

    def _validate_feedback(self, result: EvalFeedback, task: TaskSpec) -> None:
        if type(result.is_infra_error) is not bool or (result.is_infra_error and result.passed):
            raise _InvalidWorkerResponse("Invalid worker infrastructure verdict")
        if result.is_infra_error:
            return
        timings = (task.baseline_eager_ms, task.baseline_compile_ms, task.roofline_ms)
        baselines = {task.task_id: timings} if not self.allow_mock and None not in timings else None
        try:
            checkpoint.validate_kernelbench_certificate(
                result, allow_mock=self.allow_mock, baselines=baselines, task_id=task.task_id,
            )
        except (ValueError, TypeError, ArithmeticError, KeyError) as exc:
            raise _InvalidWorkerResponse("Invalid KernelBench certificate from worker") from exc

    def evaluate(self, code: str, task: TaskSpec, job_id: str) -> EvalFeedback:
        start = time.monotonic()
        deadline = start + self.timeout_s
        prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", job_id)[:96]
        req_id = f"{prefix}_{uuid4().hex[:12]}"
        payload = {
            "job_id": job_id, "req_id": req_id, "task_id": task.task_id,
            "family": task.family, "level": task.level,
            "relative_path": task.metadata.get("relative_path"),
            "task_code": task.code, "task_sha256": hashlib.sha256(task.code.encode()).hexdigest(),
            "baseline_eager_ms": task.baseline_eager_ms, "baseline_compile_ms": task.baseline_compile_ms,
            "roofline_ms": task.roofline_ms, "roofline_regime": task.roofline_regime,
            "candidate_code": code,
        }
        if self.expected_verifier_sha256 is not None:
            payload["expected_verifier_sha256"] = self.expected_verifier_sha256
        request = self.remote_ipc_dir / "req" / f"{req_id}.json"
        response = self.remote_ipc_dir / "resp" / f"{req_id}.json"
        try:
            if not self.allow_mock:
                self._verify_device(deadline)
            self._submit(request, payload, deadline)
            while time.monotonic() < deadline:
                result = self._receive(response, deadline)
                if result is not None:
                    self._validate_feedback(result, task)
                    return result
                time.sleep(min(self.poll_s, max(0.0, deadline - time.monotonic())))
            raise TimeoutError
        except (TimeoutError, subprocess.TimeoutExpired):
            message = "Remote IPC evaluation timed out"
        except _InvalidWorkerResponse as exc:
            message = str(exc)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, RecursionError) as exc:
            message = f"Remote IPC evaluation failed ({type(exc).__name__})"
        return EvalFeedback(False, "evaluator_error", message, "remote_ipc",
                            is_infra_error=True, wall_eval_s=time.monotonic() - start)
