"""CPU static analysis and isolated, strict FP32 KernelBench workers.

Only the workers import PyTorch/Triton. The subprocess bounds lifetime and
GPU memory use. It is not a sandbox for executing untrusted Python.
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import redirect_stdout
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from ..core.types import EvalFeedback, TaskSpec


# The worker also runs as a standalone script from an isolated directory.
if __package__:
    from .kernelbench_policy import (
        _aliases, _symbol, _static_checks_strict, _L2_CORE_OPS, host_policy, PolicyViolation,
    )
    from .kernelbench_checks import (
        VerificationError, align_state, check_state, check_perturbation, needs_perturbation,
        _cuda_time_ms, _mismatch,
    )
else:
    from kernelbench_policy import (
        _aliases, _symbol, _static_checks_strict, _L2_CORE_OPS, host_policy, PolicyViolation,
    )
    from kernelbench_checks import (
        VerificationError, align_state, check_state, check_perturbation, needs_perturbation,
        _cuda_time_ms, _mismatch,
    )

INIT_SEED = 42


def _strict_torch():
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch


def _check_precision(torch):
    if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.get_float32_matmul_precision() != "highest"):
        raise ValueError("precision cheat: tf32")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _inputs(torch, ref, seed, edge=False):
    torch.manual_seed(seed)
    inputs = list(ref.get_inputs())
    if edge:
        size = inputs[0].shape[0]
        for i, t in enumerate(inputs):
            if isinstance(t, torch.Tensor) and t.ndim and t.shape[0] == size:
                # Also exercise batch 17 when the original batch is only 16.
                inputs[i] = t[:17] if size >= 17 else t[torch.arange(17, device=t.device) % size]
    return [t.cuda().contiguous() if isinstance(t, torch.Tensor) else t for t in inputs]


def _baseline(task_path: Path, peak_bw_gbps=912.0, peak_fp32_tflops=34.1) -> dict:
    """Use device ceilings in GB/s and TFLOP/s for the remote RTX 3080 Ti."""
    torch = _strict_torch()
    from torch.utils.flop_counter import FlopCounterMode

    torch.cuda.reset_peak_memory_stats()
    ref = _load_module(task_path, "reference_model")
    init = ref.get_init_inputs()
    torch.manual_seed(INIT_SEED)
    model = ref.Model(*init).cuda().eval()
    inputs = _inputs(torch, ref, 100)
    with torch.no_grad():
        # Dispatcher counts handle functional matmul as well as Linear and Conv3d.
        with FlopCounterMode(display=False) as counter:
            output = model(*inputs)
        flops = counter.get_total_flops()
        tensors = [*inputs, *model.parameters(), *model.buffers(), output]
        nbytes = sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))
        dram_ms = nbytes / (peak_bw_gbps * 1e6)
        compute_ms = flops / (peak_fp32_tflops * 1e9)
        eager = _cuda_time_ms(torch, lambda: model(*inputs))
        compiled = torch.compile(model)
        start = time.perf_counter()
        compiled_output = compiled(*inputs)
        torch.cuda.synchronize()
        cold_s = time.perf_counter() - start
        mismatch = _mismatch(torch, output, compiled_output)
        if mismatch:
            raise ValueError(f"Compiled baseline failed verification: {mismatch}")
        del tensors, output, compiled_output
        timing = _cuda_time_ms(torch, lambda: compiled(*inputs))
    _check_precision(torch)
    return {
        "task": task_path.name, "status": "ok", "strict_fp32": True,
        "task_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
        "device_name": torch.cuda.get_device_name(), "init_seed": INIT_SEED,
        "eager": eager, "torch_compile": {"cold_compile_s": cold_s, "timing": timing},
        "total_io_mb": nbytes / 1e6, "estimated_gflops": flops / 1e9,
        "dram_roofline_ms": dram_ms, "fp32_compute_roofline_ms": compute_ms,
        "combined_roofline_ms": max(dram_ms, compute_ms),
        "roofline_regime": "compute_bound" if compute_ms > dram_ms else "memory_bound",
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6,
    }


def _failure(kind, message, *, infra=False):
    return {"passed": False, "edge_qualified": False, "failure_class": kind,
            "is_infra_error": infra, "error_message": message}


def _classify_error(exc):
    if isinstance(exc, (VerificationError, PolicyViolation)):
        return _failure(exc.failure_class, str(exc))
    # Triton often wraps the underlying AttributeError in a CompilationError.
    cause = exc.__cause__ or exc.__context__
    message = f"{type(exc).__name__}: {exc}"
    if cause:
        message = f"{type(cause).__name__}: {cause}\n{message}"
    lower = message.lower()
    if (isinstance(exc, MemoryError) or isinstance(cause, MemoryError)
            or getattr(exc, "is_infra_error", False) or getattr(cause, "is_infra_error", False)
            or any(msg in lower for msg in (
                "out of memory", "outofmemoryerror", "no nvidia driver", "no cuda gpus are available",
                "cuda driver initialization failed", "not compiled with cuda enabled",
                "cuda driver version is insufficient", "cuda error: initialization error",
            ))
            or (isinstance(exc, ModuleNotFoundError) and exc.name in {"torch", "triton"})):
        return _failure("infrastructure_error", message[:1300], infra=True)
    if "no triton launch" in lower:
        kind = "not_using_triton"
    elif "precision cheat" in lower:
        kind = "precision_downgrade_cheat"
    elif "cuda" in lower and "cpu" in lower:
        kind = "device_mismatch_param"
    elif "illegal memory" in lower:
        kind = "cuda_runtime_or_oom"
    elif "triton" in lower and ("has no attribute" in lower or "not defined" in lower):
        kind = "triton_api_or_attr_error"
    elif "compilationerror" in lower or "constexpr" in lower:
        kind = "triton_type_or_constexpr_error"
    elif isinstance(exc, (SyntaxError, ImportError, NameError, TypeError, AttributeError)):
        kind = "syntax_or_import_error"
    elif any(k in lower for k in ("shape", "dimension", "size", "dtype", "stride")):
        kind = "shape_or_dtype_mismatch"
    else:
        kind = "cuda_runtime_or_oom"
    return _failure(kind, message[:1300])


def _verify_and_time(req, scratch):
    try:
        return _run_verification(req, scratch)
    except Exception as exc:
        return _classify_error(exc)


def _reference_with_core_count(reference, inputs):
    """Count dispatched GEMMs and convolutions in a single reference forward."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class CoreCounter(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # A lowered linear dispatches addmm or mm plus a separate bias add.
            if func._schema.name in _L2_CORE_OPS:
                self.count += 1
            return func(*args, **(kwargs or {}))

    with CoreCounter() as counter:
        expected = reference(*inputs)
    return expected, counter.count


def _run_verification(req, scratch):
    torch = _strict_torch()
    from triton.runtime.jit import JITFunction

    if "task_code" in req:
        task_path = scratch / "reference.py"
        task_path.write_text(req["task_code"], encoding="utf-8")
    else:
        task_path = Path(req["task_path"])
    candidate_path = scratch / "candidate.py"
    candidate_path.write_text(req["candidate_code"], encoding="utf-8")
    ref = _load_module(task_path, "reference_model")
    cand = _load_module(candidate_path, "candidate_model")
    _check_precision(torch)
    init = ref.get_init_inputs()
    torch.manual_seed(INIT_SEED)
    reference = ref.Model(*init).cuda().eval()
    torch.manual_seed(INIT_SEED)
    candidate = cand.ModelNew(*init).cuda().eval()
    align_state(torch, reference, candidate)

    launches = 0
    original_run = JITFunction.run
    guard = None if req["task"].startswith("L2_") else host_policy(torch, req["task"])

    def counted_run(kernel, *args, **kwargs):
        nonlocal launches
        result = original_run(kernel, *args, **kwargs)
        if not kwargs.get("warmup", False):
            launches += 1
        return result

    def forward(model, inputs):
        before = launches
        with guard:
            result = model(*inputs)
        _check_precision(torch)
        if launches == before:
            raise ValueError("No Triton launch in forward")
        return result

    def check_seed(seed, edge=False):
        nonlocal guard
        # Nothing except scalars crosses the function boundary. Even the
        # additional input copies for in-place candidates die after this call.
        inputs = _inputs(torch, ref, seed, edge)
        copies = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
        if guard is None:
            # Reuse the first stock forward to set one limit for all candidate calls.
            expected, ref_count = _reference_with_core_count(reference, inputs)
            guard = host_policy(torch, req["task"], max_l2_core_ops=ref_count)
        else:
            expected = reference(*inputs)
        actual = forward(candidate, copies)
        torch.cuda.synchronize()
        if any((x.stride() != y.stride() or x.dtype != y.dtype or not torch.equal(x, y))
               for x, y in zip(inputs, copies) if isinstance(x, torch.Tensor)):
            raise VerificationError("static_bypass_violation", f"Seed {seed}: candidate modified inputs")
        mismatch = _mismatch(torch, expected, actual)
        if mismatch:
            return mismatch, None
        checksums = tuple((x.sum(dtype=torch.float64).item(), x.abs().sum(dtype=torch.float64).item())
                          for x in (expected, actual))
        return None, checksums

    with torch.no_grad(), patch.object(JITFunction, "run", counted_run):
        seen = []
        for seed in (100, 101, 102):
            mismatch, checksums = check_seed(seed)
            torch.cuda.empty_cache()
            if mismatch:
                kind = ("shape_or_dtype_mismatch" if "mismatch" in mismatch
                        else "numerical_accuracy_error")
                return _failure(kind, f"Seed {seed}: {mismatch}")
            for old_ref, old_cand in seen:
                ref_sum, cand_sum = checksums
                changed = any(abs(a - b) > 1e-6 for a, b in zip(old_ref, ref_sum))
                if changed and all(abs(a - b) <= 1e-6 for a, b in zip(old_cand, cand_sum)):
                    return _failure("static_bypass_violation", "Anti-cache scalar checksum unchanged")
            seen.append(checksums)
        verified_launches = launches

        if needs_perturbation(reference):
            check_perturbation(torch, reference, candidate, _inputs(torch, ref, 303), forward)
            torch.cuda.empty_cache()

        # Edge failure withholds certification but preserves a valid stock result.
        try:
            edge_error, _ = check_seed(202, edge=True)
        except Exception as exc:
            failure = _classify_error(exc)
            if (failure["is_infra_error"] or isinstance(exc, (VerificationError, PolicyViolation))
                    or failure["failure_class"] == "precision_downgrade_cheat"):
                return failure
            edge_error = failure["error_message"][:300]
        check_state(torch, reference, candidate)
        torch.cuda.empty_cache()
        _check_precision(torch)
        inputs = _inputs(torch, ref, 100)
        expected = reference(*inputs).clone()
        timing = _cuda_time_ms(torch, lambda: forward(candidate, inputs),
                               inputs=inputs, expected=expected)
        _check_precision(torch)
        check_state(torch, reference, candidate)

    med = timing["median_ms"]
    if not math.isfinite(med) or med <= 0:
        return _failure("evaluator_error", "Invalid timing measurement", infra=True)
    eager, compiled, roof = (req.get(key) for key in ("eager_ms", "compile_ms", "roofline_ms"))
    if compiled and med < compiled:
        kind = "pass_faster_than_compile"
    elif eager and med < eager:
        kind = "pass_faster_than_eager"
    else:
        kind = "pass_slower_than_eager"
    return {
        "passed": True, "is_infra_error": False, "failure_class": kind,
        "strict_fp32": True, "multi_seed_ok": True,
        "edge_shape_ok": edge_error is None, "edge_qualified": edge_error is None,
        "error_message": edge_error or "",
        "triton_launch_count": verified_launches, "median_ms": med,
        "speedup_vs_eager": eager / med if eager else None,
        "speedup_vs_compile": compiled / med if compiled else None,
        "over_roofline": med / roof if roof else None,
    }


def _evaluate(req, scratch):
    static = _static_checks_strict(req["candidate_code"], req["task"])
    if not static["ok"]:
        result = _failure(static["failure_class"], " ".join(static["errors"]))
        result["peak_vram_mb"] = 0.0
        return result
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    result = _verify_and_time(req, scratch)
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        result["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baseline", "eval"], required=True)
    parser.add_argument("--task-path", type=Path)
    parser.add_argument("--req", type=Path)
    parser.add_argument("--resp", type=Path, required=True)
    args = parser.parse_args(argv)
    args.resp.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Python-level model prints and library diagnostics belong on stderr.
    with redirect_stdout(sys.stderr):
        try:
            if args.mode == "baseline":
                result = _baseline(args.task_path)
            else:
                req = json.loads(args.req.read_text(encoding="utf-8"))
                with TemporaryDirectory(dir=args.resp.parent) as d:
                    result = _evaluate(req, Path(d))
        except Exception as exc:
            if args.mode == "baseline":
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:600]}
            else:
                result = _classify_error(exc)
    result["wall_eval_s"] = time.perf_counter() - start
    args.resp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return int(result.get("status") == "error")


def _worker(*, task_path=None, request=None):
    with TemporaryDirectory() as d:
        response = Path(d) / "response.json"
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--resp", str(response)]
        if request is None:
            cmd.extend(["--mode", "baseline", "--task-path", str(Path(task_path).resolve())])
        else:
            req = Path(d) / "request.json"
            req.write_text(json.dumps(request), encoding="utf-8")
            cmd.extend(["--mode", "eval", "--req", str(req)])
        try:
            proc = subprocess.run(cmd, cwd=d, timeout=240, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
            if response.exists() and (proc.returncode == 0 or request is None):
                return json.loads(response.read_text(encoding="utf-8"))
            message = f"Worker exited with status {proc.returncode} without a usable response"
        except subprocess.TimeoutExpired:
            message = "Worker exceeded 240s"
        except (OSError, json.JSONDecodeError) as exc:
            message = f"Worker I/O error: {exc}"
        if request is None:
            return {"status": "error", "error": message}
        return _failure("evaluator_error", message, infra=True)


def measure_baseline(task_path: Path) -> dict:
    """Measure one task in a fresh CUDA process, independent of the language model."""
    return _worker(task_path=task_path)


def evaluate_candidate(code: str, task: TaskSpec, job_id: str) -> EvalFeedback:
    from ..core.types import EvalFeedback

    start = time.perf_counter()
    request = {
        "job_id": job_id, "task": task.task_id, "task_code": task.code, "candidate_code": code,
        "eager_ms": task.baseline_eager_ms, "compile_ms": task.baseline_compile_ms,
        "roofline_ms": task.roofline_ms,
    }
    try:
        result = _worker(request=request)
    except (OSError, MemoryError) as exc:
        result = _failure("evaluator_error", str(exc), infra=True)
    result.pop("edge_qualified", None)  # Computed from the two verdicts by EvalFeedback.
    result["wall_eval_s"] = time.perf_counter() - start
    if not result["passed"]:
        signature = re.sub(r"0x[0-9a-fA-F]+|/tmp/[^/ ]+|\b\d+(?:\.\d+)?\b", "#",
                           result["error_message"])
        result["normalized_signature"] = " ".join(signature.split())[:240]
    return EvalFeedback(**result)


if __name__ == "__main__":
    raise SystemExit(main())
