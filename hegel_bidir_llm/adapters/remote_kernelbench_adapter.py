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
from typing import Callable
from uuid import uuid4

from .kernelbench_adapter import KernelBenchAdapter
from .. import checkpoint
from ..core.types import EvalFeedback, TaskSpec
from ..workers import compute_verifier_revision, write_json


class _InvalidWorkerResponse(ValueError):
    """A validation error safe to include in feedback."""


def runtime_pin_from(data: dict, source: str) -> dict[str, str]:
    pin = {}
    for field in ("device_name", "gpu_uuid", "cuda_version", "torch_version", "triton_version"):
        value = data.get(field) if isinstance(data, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise _InvalidWorkerResponse(f"Missing {source} {field}")
        pin[field] = value
    return pin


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
        cancel_pending_on_timeout: bool = False,
        expected_gpu_uuid: str | None = None, expected_cuda_version: str | None = None,
        expected_torch_version: str | None = None, expected_triton_version: str | None = None,
        on_runtime_pin: Callable[[dict[str, str]], None] | None = None,
    ):
        self.remote_host = remote_host
        self.remote_ipc_dir = Path(remote_ipc_dir)
        self.timeout_s = timeout_s
        self.cancel_pending_on_timeout = cancel_pending_on_timeout
        self._unconfirmed: dict[str, str] = {}
        self._unacknowledged_replies: dict[str, str] = {}
        self.poll_s = poll_s
        self.ssh_timeout_s = ssh_timeout_s
        self.allow_mock = allow_mock
        self.expected_device = expected_device
        self.runtime_pin: dict[str, str] | None = None
        self._on_runtime_pin = on_runtime_pin
        self._expected_runtime = {
            "device_name": expected_device, "gpu_uuid": expected_gpu_uuid,
            "cuda_version": expected_cuda_version,
            "torch_version": expected_torch_version, "triton_version": expected_triton_version,
        }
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

    def _verify_runtime(self, data: dict, *, ready: bool) -> None:
        pin = runtime_pin_from(data, "worker")
        for field, expected in (self.runtime_pin or self._expected_runtime).items():
            if pin[field] != expected and (not ready or expected is not None):
                raise _InvalidWorkerResponse(f"Worker {field} mismatch")
        if ready and self.runtime_pin is None:
            # Persist before dispatch. A failed write must not leave a usable pin.
            if self._on_runtime_pin is not None:
                self._on_runtime_pin(pin.copy())
            self.runtime_pin = pin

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
        if not self.allow_mock:
            self._verify_runtime(status, ready=True)

    def verify_worker(self) -> None:
        """Check a persisted pin before reserving another evaluation on resume."""
        try:
            self._verify_device(time.monotonic() + self.ssh_timeout_s)
        except subprocess.SubprocessError as exc:
            raise RuntimeError("Unable to verify worker on resume") from exc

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
            try:
                self._ssh(deadline, f"rm -- {remote}")
            except (OSError, subprocess.SubprocessError):
                # The delete can succeed before SSH loses its acknowledgement.
                if self.cancel_pending_on_timeout:
                    self._unacknowledged_replies[path.stem] = text
                raise
        return self._parse_response(text)

    def _parse_response(self, text: str) -> EvalFeedback:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Invalid evaluation response")
        if (not self.allow_mock and self.expected_verifier_sha256 is not None
                and data.get("verifier_sha256") != self.expected_verifier_sha256):
            raise _InvalidWorkerResponse("Worker response verifier revision mismatch")
        if not self.allow_mock:
            self._verify_runtime(data, ready=False)
        return _feedback(data)

    def _cancel_pending(self, request: Path, response: Path) -> EvalFeedback | None:
        """Return a late reply, or None only after confirmed cancellation."""
        claim = request.with_suffix(".processing")
        upload = request.with_suffix(".tmp")
        # The worker claims by rename and publishes before dropping the claim.
        # After unlinking the queue entry, check the claim *before* the final
        # response read so a completion racing with unlink cannot be missed.
        if self.remote_host == "local":
            if response.is_file() or not claim.exists():
                upload.unlink(missing_ok=True)
                request.unlink(missing_ok=True)
            processing = claim.exists()
            if response.is_file():
                text = response.read_text(encoding="utf-8")
                response.unlink()
            elif processing:
                text = "processing"
            elif request.exists():
                raise OSError("Request still queued")
            else:
                return None
        else:
            req, busy, resp, temp = (quote(str(path)) for path in (request, claim, response, upload))
            command = (
                f"set -e; if test -f {resp} || ! test -e {busy}; then rm -f -- {temp} {req}; fi; "
                f"if test -e {busy} && ! test -f {resp}; then echo processing; "
                f"elif test -f {resp}; then cat -- {resp}; rm -- {resp}; "
                f"else test ! -e {req}; echo cancelled; fi"
            )
            text = self._ssh(time.monotonic() + self.ssh_timeout_s, command).strip()
            if text == "cancelled":
                return None
        if text == "processing":
            raise _InvalidWorkerResponse("Previous request still processing on worker")
        return self._parse_response(text)

    def _resolve_pending(self, base_job: str, task: TaskSpec) -> EvalFeedback | None:
        req_id = self._unconfirmed[base_job]
        name = f"{req_id}.json"
        result = self._cancel_pending(self.remote_ipc_dir / "req" / name, self.remote_ipc_dir / "resp" / name)
        received = self._unacknowledged_replies.pop(req_id, None)
        if result is None and received is not None:
            result = self._parse_response(received)
        if result is not None:
            self._validate_feedback(result, task)
        del self._unconfirmed[base_job]
        return result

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
        base_job = re.sub(r"_retry\d+$", "", job_id)
        prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", job_id)[:64]
        payload = {
            "job_id": job_id, "task_id": task.task_id,
            "family": task.family, "level": task.level,
            "relative_path": task.metadata.get("relative_path"),
            "task_code": task.code, "task_sha256": hashlib.sha256(task.code.encode()).hexdigest(),
            "baseline_eager_ms": task.baseline_eager_ms, "baseline_compile_ms": task.baseline_compile_ms,
            "roofline_ms": task.roofline_ms, "roofline_regime": task.roofline_regime,
            "candidate_code": code,
        }
        if self.expected_verifier_sha256 is not None:
            payload["expected_verifier_sha256"] = self.expected_verifier_sha256
        pending = False
        try:
            if base_job in self._unconfirmed:
                previous = self._resolve_pending(base_job, task)
                if previous is not None:
                    return previous
            if not self.allow_mock:
                self._verify_device(deadline)
            req_id = f"{time.time_ns():020d}_{uuid4().hex[:12]}_{prefix}"
            payload["req_id"] = req_id
            request = self.remote_ipc_dir / "req" / f"{req_id}.json"
            response = self.remote_ipc_dir / "resp" / f"{req_id}.json"
            # An SSH upload can time out after the worker has claimed the file.
            pending = True
            self._submit(request, payload, deadline)
            while time.monotonic() < deadline:
                result = self._receive(response, deadline)
                if result is not None:
                    pending = False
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
        if pending and self.cancel_pending_on_timeout:
            self._unconfirmed[base_job] = req_id
            try:
                result = self._resolve_pending(base_job, task)
                if result is not None:
                    return result
            except _InvalidWorkerResponse as exc:
                message = str(exc)
            except (OSError, subprocess.SubprocessError, ValueError, TypeError, RecursionError):
                message += f" (queue cleanup failed; req_id={req_id})"
        return EvalFeedback(False, "evaluator_error", message, "remote_ipc",
                            is_infra_error=True, wall_eval_s=time.monotonic() - start)
