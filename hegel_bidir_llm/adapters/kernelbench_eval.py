"""CPU static analysis and isolated, strict FP32 KernelBench workers.

Only the workers import PyTorch/Triton. The subprocess bounds lifetime and
GPU memory use. It is not a sandbox for executing untrusted Python.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from contextlib import contextmanager, nullcontext, redirect_stdout
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import patch

if TYPE_CHECKING:
    import torch

    from ..core.types import EvalFeedback, TaskSpec


# The worker also runs as a standalone script from an isolated directory.
if __package__:
    from .kernelbench_policy import (
        _aliases, _symbol, _static_checks_strict, _L2_CORE_OPS, host_policy, PolicyViolation,
    )
    from .kernelbench_checks import (
        VerificationError, align_state, check_state, check_perturbation, needs_perturbation,
        init_nondegenerate_norm_affine, input_checksums,
        make_contrast_inputs, max_tolerance_margin,
        _check_inputs, _check_output, _chunks, _cuda_time_ms, _mismatch, _storage_span,
    )
else:
    from kernelbench_policy import (
        _aliases, _symbol, _static_checks_strict, _L2_CORE_OPS, host_policy, PolicyViolation,
    )
    from kernelbench_checks import (
        VerificationError, align_state, check_state, check_perturbation, needs_perturbation,
        init_nondegenerate_norm_affine, input_checksums,
        make_contrast_inputs, max_tolerance_margin,
        _check_inputs, _check_output, _chunks, _cuda_time_ms, _mismatch, _storage_span,
    )

INIT_SEED = 42
_REMEASURE_WEIGHT_SEEDS = (1042, 2042, 3042)
_REMEASURE_WARMUPS = 10
_REMEASURE_SAMPLES = 50
_REMEASURE_PROBES = 3
_HOST_STAGE_BYTES = 1800 * 1024 * 1024
_BATCH_AXES = {"L3_34_VanillaRNNHidden": (1, 0)}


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


def _inputs(torch, ref, seed, edge=False, task_name=""):
    torch.manual_seed(seed)
    inputs = list(ref.get_inputs())
    if edge:
        axes = _BATCH_AXES.get(task_name)
        if axes is None:
            size = inputs[0].shape[0]
            axes = [0 if isinstance(t, torch.Tensor) and t.ndim and t.shape[0] == size else None
                    for t in inputs]
        elif len(axes) != len(inputs) or any(
            not isinstance(t, torch.Tensor) or t.ndim <= axis for t, axis in zip(inputs, axes)
        ):
            raise ValueError(f"Invalid input shapes for batch axes of {task_name}")
        for i, (t, axis) in enumerate(zip(inputs, axes)):
            if axis is None:
                continue
            size = t.shape[axis]
            inputs[i] = (t.narrow(axis, 0, 17) if size >= 17 else
                         t.index_select(axis, torch.arange(17, device=t.device) % size))
    return [t.cuda().contiguous() if isinstance(t, torch.Tensor) else t for t in inputs]


def _runtime_metadata(torch) -> dict:
    """Capture the physical device and software build before importing candidates."""
    import triton

    uuid = torch.cuda.get_device_properties(0).uuid
    if uuid is None:
        raise ValueError("Missing CUDA device UUID")
    return {
        "device_name": torch.cuda.get_device_name(0), "gpu_uuid": str(uuid),
        "torch_version": torch.__version__, "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
    }


def _baseline(task_path: Path, peak_bw_gbps=912.0, peak_fp32_tflops=34.1) -> dict:
    """Use device ceilings in GB/s and TFLOP/s for the remote RTX 3080 Ti."""
    torch = _strict_torch()
    from torch.utils.flop_counter import FlopCounterMode

    torch.cuda.reset_peak_memory_stats()
    ref = _load_module(task_path, "reference_model")
    init = ref.get_init_inputs()
    torch.manual_seed(INIT_SEED)
    model = ref.Model(*init).cuda().eval()
    norm_init_count = init_nondegenerate_norm_affine(torch, model, INIT_SEED)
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
    # CPU simulations of the timing loop have no CUDA properties.
    runtime = (_runtime_metadata(torch) if torch.cuda.is_initialized()
               else {"device_name": torch.cuda.get_device_name()})
    return {
        "task": task_path.name, "status": "ok", "strict_fp32": True,
        "task_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
        **runtime, "init_seed": INIT_SEED,
        "norm_affine_nondegenerate": True, "norm_affine_modified_tensors": norm_init_count,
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


def _verification_modules(req, scratch):
    if "task_code" in req:
        task_path = scratch / "reference.py"
        task_path.write_text(req["task_code"], encoding="utf-8")
    else:
        task_path = Path(req["task_path"])
    candidate_path = scratch / "candidate.py"
    candidate_path.write_text(req["candidate_code"], encoding="utf-8")
    ref = _load_module(task_path, "reference_model")
    cand = _load_module(candidate_path, "candidate_model")
    return ref, cand


@contextmanager
def _count_launches(jit_function):
    launches = 0
    original_run = jit_function.run

    def counted_run(kernel, *args, **kwargs):
        nonlocal launches
        result = original_run(kernel, *args, **kwargs)
        if not kwargs.get("warmup", False):
            launches += 1
        return result

    with patch.object(jit_function, "run", counted_run):
        yield lambda: launches


def _guarded_forward(torch, guard, launches, model, inputs):
    before = launches()
    with guard:
        result = model(*inputs)
    _check_precision(torch)
    if launches() <= before:
        raise ValueError("No Triton launch in forward")
    return result


def _clone_inputs(torch, inputs):
    return [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]


def _check_contrast(torch, reference, candidate, inputs, expected, forward, ref_digests):
    for mode in (0, 1, 2):
        probe_inputs = make_contrast_inputs(torch, inputs, mode)
        expected_probe = reference(*probe_inputs)
        if max_tolerance_margin(torch, expected, expected_probe) <= 5.0:
            del probe_inputs, expected_probe
            continue
        copies = _clone_inputs(torch, probe_inputs)
        del inputs, probe_inputs
        before = input_checksums(torch, copies)
        actual_probe = forward(candidate, copies)
        _check_output(torch, expected_probe, actual_probe, f"Input-dependence probe {mode}")
        _check_inputs(torch, copies, before)
        check_state(torch, reference, candidate, ref_digests=ref_digests)
        return
    raise VerificationError("static_bypass_violation", "Reference output invariant across contrast probes")


def _run_verification(req, scratch):
    torch = _strict_torch()
    from triton.runtime.jit import JITFunction

    ref, cand = _verification_modules(req, scratch)
    _check_precision(torch)
    init = ref.get_init_inputs()
    torch.manual_seed(INIT_SEED)
    reference = ref.Model(*init).cuda().eval()
    init_nondegenerate_norm_affine(torch, reference, INIT_SEED)
    torch.manual_seed(INIT_SEED)
    candidate = cand.ModelNew(*init).cuda().eval()
    ref_digests = align_state(torch, reference, candidate)

    guard = None if req["task"].startswith(("L2_", "L3_")) else host_policy(torch, req["task"])

    def forward(model, inputs):
        return _guarded_forward(torch, guard, launches, model, inputs)

    def clone_inputs(inputs):
        return _clone_inputs(torch, inputs)

    def check_seed(seed, edge=False):
        nonlocal guard
        inputs = _inputs(torch, ref, seed, edge=edge, task_name=req["task"])
        copies = clone_inputs(inputs)
        if guard is None:
            # Reuse the first stock forward to set one limit for all candidate calls.
            expected, ref_count = _reference_with_core_count(reference, inputs)
            guard = host_policy(torch, req["task"], max_core_ops=ref_count)
        else:
            expected = reference(*inputs)
        actual = forward(candidate, copies)
        torch.cuda.synchronize()
        if any((x.stride() != y.stride() or x.dtype != y.dtype or not torch.equal(x, y))
               for x, y in zip(inputs, copies) if isinstance(x, torch.Tensor)):
            raise VerificationError("static_bypass_violation", f"Seed {seed}: candidate modified inputs")
        return _mismatch(torch, expected, actual), expected.detach() if seed == 100 else None

    with torch.no_grad(), _count_launches(JITFunction) as launches:
        for seed in (100, 101, 102):
            mismatch, expected = check_seed(seed)
            if mismatch:
                kind = ("shape_or_dtype_mismatch" if "mismatch" in mismatch
                        else "numerical_accuracy_error")
                return _failure(kind, f"Seed {seed}: {mismatch}")
            if seed == 100:
                ref_100 = expected
            del expected
            torch.cuda.empty_cache()
        verified_launches = launches()
        _check_contrast(torch, reference, candidate, _inputs(torch, ref, 100), ref_100, forward, ref_digests)
        del ref_100
        torch.cuda.empty_cache()

        if needs_perturbation(reference):
            check_perturbation(torch, reference, candidate, _inputs(torch, ref, 303), forward,
                               ref_digests=ref_digests)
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
        check_state(torch, reference, candidate, ref_digests=ref_digests)
        torch.cuda.empty_cache()
        _check_precision(torch)
        inputs_seq = [_inputs(torch, ref, seed) for seed in (100, 101)]
        expected_seq = [reference(*inputs).clone() for inputs in inputs_seq]
        original_100 = input_checksums(torch, inputs_seq[0])

        def check_timing_forward(label):
            copies = clone_inputs(inputs_seq[0])
            _check_output(torch, expected_seq[0], forward(candidate, copies), label)
            _check_inputs(torch, copies, original_100)
            check_state(torch, reference, candidate, ref_digests=ref_digests)

        rng = random.SystemRandom()
        probe_seeds = set()

        def random_timing_probe(_idx):
            rand_seed = rng.randrange(10_000, 999_999)
            while rand_seed in probe_seeds:
                rand_seed = rng.randrange(10_000, 999_999)
            probe_seeds.add(rand_seed)
            rand_inputs = _inputs(torch, ref, rand_seed, task_name=req["task"])
            ref_rand = reference(*rand_inputs)
            rand_copies = clone_inputs(rand_inputs)
            before = input_checksums(torch, rand_inputs)
            out_rand = forward(candidate, rand_copies)
            _check_output(torch, ref_rand, out_rand, f"Random timing probe {rand_seed}")
            _check_inputs(torch, rand_copies, before)
            check_state(torch, reference, candidate, ref_digests=ref_digests)
            del rand_inputs, rand_copies, ref_rand, out_rand

        before_launches = launches()

        def on_before_call():
            nonlocal before_launches
            before_launches = launches()

        def on_after_call(out, cur_expected, label):
            if launches() <= before_launches:
                raise VerificationError("not_using_triton", "Missing Triton launch during timed call")
            _check_precision(torch)
            _check_output(torch, cur_expected, out, label)

        # Keep dispatch instrumentation outside the event intervals. Only the
        # lightweight JIT launch counter remains installed during measurement.
        iters = 50
        probe_indices = rng.sample(range(iters), min(3, iters))
        check_timing_forward("Before timing")
        timing = _cuda_time_ms(
            torch, candidate, iters=iters,
            inputs_seq=inputs_seq, expected_seq=expected_seq, clone_inputs=clone_inputs,
            on_before_call=on_before_call, on_after_call=on_after_call,
            probe_fn=random_timing_probe, probe_indices=probe_indices,
        )
        _check_precision(torch)
        check_state(torch, reference, candidate, ref_digests=ref_digests)
        check_timing_forward("After timing")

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


class _ReferenceError(RuntimeError):
    is_infra_error = True


@contextmanager
def _reference_step():
    """A broken reference or compile baseline cannot disqualify a proposal on merit."""
    try:
        yield
    except Exception as exc:
        raise _ReferenceError("Reference or torch.compile evaluation failed") from exc


def _check_inputs_equal_gpu(torch, copies, originals):
    """Compare disposable clones with their originals byte for byte on the input device."""
    def byte_view(chunk):
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        elif chunk.numel() == 1:
            # A singleton slice can be contiguous with a non-unit final stride.
            chunk = chunk.view(())
        return chunk.view(-1).view(torch.uint8)

    if len(copies) != len(originals):
        raise VerificationError("static_bypass_violation", "Candidate changed input count")
    for a, b in zip(copies, originals):
        a_tensor, b_tensor = isinstance(a, torch.Tensor), isinstance(b, torch.Tensor)
        if not (a_tensor or b_tensor):
            continue
        if (a_tensor != b_tensor or a.shape != b.shape or a.stride() != b.stride()
                or a.dtype != b.dtype or a.device != b.device):
            raise VerificationError("static_bypass_violation", "Candidate mutated input")
        for ca, cb in _chunks(a.detach(), b.detach(), bound_storage=True):
            if not torch.equal(byte_view(ca), byte_view(cb)):
                raise VerificationError("static_bypass_violation", "Candidate mutated input")


class _HostTensor(NamedTuple):
    data: torch.Tensor
    device: torch.device


def _transfer_strided(tensor, device=None):
    # A direct transfer can pack a sliced view. Copy its span and restore the exact strides.
    span = _storage_span(tensor) if tensor.numel() else 0
    flat = tensor.as_strided((span,), (1,))
    flat = flat.cpu() if device is None else flat.to(device)
    return flat.as_strided(tensor.shape, tensor.stride())


def _to_host(obj):
    import torch

    if isinstance(obj, torch.Tensor):
        return _HostTensor(_transfer_strided(obj.detach()), obj.device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_host(item) for item in obj)
    return obj


def _to_device(staged):
    if isinstance(staged, _HostTensor):
        return _transfer_strided(staged.data, staged.device)
    if isinstance(staged, (list, tuple)):
        return type(staged)(_to_device(item) for item in staged)
    return staged


def _prepare_timing_batches(torch, inputs_seq, expected_seq):
    snapshots = [input_checksums(torch, inputs) for inputs in inputs_seq]
    nbytes = sum(t.numel() * t.element_size() for batch in inputs_seq for t in batch
                 if isinstance(t, torch.Tensor))
    host_staged = nbytes > _HOST_STAGE_BYTES
    if host_staged:
        inputs_seq = [_to_host(batch) for batch in inputs_seq]
        expected_seq = [_to_host(expected) for expected in expected_seq]
    return inputs_seq, expected_seq, snapshots, host_staged


def _paired_timings(torch, compiled, candidate, launches, inputs_seq, expected_seq, probe,
                    *, snapshots=None, host_staged=False):
    """Alternate the pair order. Preparation and verification stay outside both event intervals."""
    if snapshots is None:
        inputs_seq, expected_seq, snapshots, host_staged = _prepare_timing_batches(
            torch, inputs_seq, expected_seq)
    if host_staged:
        gc.collect()
        torch.cuda.empty_cache()
    events = {"compile": [], "cand": []}
    probe_indices = random.SystemRandom().sample(range(_REMEASURE_SAMPLES), _REMEASURE_PROBES)
    staged_idx = orig = exp = None
    for i in range(-_REMEASURE_WARMUPS, _REMEASURE_SAMPLES):
        if i == 0:
            torch.cuda.synchronize()
        idx = (i // 2) % len(inputs_seq)
        if not host_staged:
            orig, exp = inputs_seq[idx], expected_seq[idx]
        elif idx != staged_idx:
            del orig, exp  # Free the previous pair before restoring the next one.
            orig, exp = _to_device(inputs_seq[idx]), _to_device(expected_seq[idx])
            staged_idx = idx
        order = ("compile", "cand") if i % 2 == 0 else ("cand", "compile")
        for side in order:
            baseline = side == "compile"
            with _reference_step() if baseline else nullcontext():
                model = compiled if baseline else candidate
                copies = _clone_inputs(torch, orig)
                before = launches()
                if i >= 0:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    events[side].append((start, end))
                    start.record()
                out = model(*copies)
                if i >= 0:
                    end.record()
                if not baseline and launches() <= before:
                    raise VerificationError("not_using_triton", "Missing Triton launch during remeasurement")
                _check_precision(torch)
                if not baseline or i < -_REMEASURE_WARMUPS + 2 * len(inputs_seq):
                    _check_output(torch, exp, out, f"{side} call {i}")
                _check_inputs_equal_gpu(torch, copies, orig)
                del copies, out
        if i in probe_indices:
            if host_staged:
                staged_idx = orig = exp = None
                torch.cuda.empty_cache()
            probe()
    del orig, exp
    torch.cuda.synchronize()
    for batch, before in zip(inputs_seq, snapshots):
        if host_staged:
            batch = _to_device(batch)
        _check_inputs(torch, batch, before)
        del batch
    result = {}
    for side, pairs in events.items():
        samples = [start.elapsed_time(end) for start, end in pairs]
        if not all(math.isfinite(t) and t > 0 for t in samples):
            raise _ReferenceError(f"Invalid {side} CUDA event timing")
        result[f"{side}_samples_ms"] = samples
        result[f"{side}_ms"] = median(samples)
    result["speedup"] = result["compile_ms"] / result["cand_ms"]
    return result


def _remeasure_condition(torch, ref, task, reference, candidate, ref_digests, row, *, perturb):
    from triton.runtime.jit import JITFunction

    def batch(seed):
        return _inputs(torch, ref, seed, edge=row["shape"] == "edge", task_name=task)

    seed = row["input_seed"]
    with _reference_step():
        first = batch(seed)
        expected, core_ops = _reference_with_core_count(reference, first)
        compiled = torch.compile(reference)
        # Finish lazy compilation before installing the Triton counter or recording events.
        _check_output(torch, expected, compiled(*_clone_inputs(torch, first)), "Compiled baseline")
        _check_precision(torch)
    guard = host_policy(torch, task, max_core_ops=core_ops)

    def forward(model, inputs):
        return _guarded_forward(torch, guard, launches, model, inputs)

    def check(inputs, target, label):
        copies = _clone_inputs(torch, inputs)
        _check_output(torch, target, forward(candidate, copies), label)
        _check_inputs_equal_gpu(torch, copies, inputs)
        check_state(torch, reference, candidate, ref_digests=None)

    rng = random.SystemRandom()
    probe_seeds = iter(rng.sample(range(2_000_000, 10_000_000), _REMEASURE_PROBES))

    def probe():
        with _reference_step():
            inputs = batch(next(probe_seeds))
            target = reference(*inputs)
        check(inputs, target, "Random timing probe")
        if host_staged:
            del inputs, target
            torch.cuda.empty_cache()

    with _count_launches(JITFunction) as launches:
        check(first, expected, "Before timing")
        _check_contrast(torch, reference, candidate, first, expected, forward, ref_digests)
        if perturb:
            check_perturbation(torch, reference, candidate, batch(seed + 2), forward,
                               ref_digests=ref_digests)
        with _reference_step():
            second = batch(seed + 1)
            other_expected = reference(*second)
        # Drop the caller's device references too, including the pair needed after timing.
        inputs_seq, expected_seq, snapshots, host_staged = _prepare_timing_batches(
            torch, [first, second], [expected, other_expected])
        if host_staged:
            del first, second, expected, other_expected
        timings = _paired_timings(torch, compiled, candidate, launches, inputs_seq, expected_seq,
                                  probe, snapshots=snapshots, host_staged=host_staged)
        if host_staged:
            first, expected = _to_device(inputs_seq[0]), _to_device(expected_seq[0])
        check(first, expected, "After timing")
        check_state(torch, reference, candidate, ref_digests=ref_digests)
        row.update(timings, passed=True)


def _release_compiled_buffers(torch):
    reset = getattr(getattr(torch, "_dynamo", None), "reset", None)
    if callable(reset):
        reset()
    gc.collect()
    torch.cuda.empty_cache()


def _remeasure_draw(torch, ref, cand, task, weight_seed, conditions):
    with _reference_step():
        torch.manual_seed(weight_seed)
        init = ref.get_init_inputs()
        # A randomized initializer must not advance the model's weight draw.
        torch.manual_seed(weight_seed)
        reference = ref.Model(*init).cuda().eval()
        init_nondegenerate_norm_affine(torch, reference, weight_seed)
        weighted = needs_perturbation(reference)
    torch.manual_seed(weight_seed)
    candidate = cand.ModelNew(*init).cuda().eval()
    _check_precision(torch)
    ref_digests = align_state(torch, reference, candidate)
    _check_precision(torch)
    with torch.no_grad():
        for edge in (False, True):
            # Use disjoint input seeds outside the search and timing-probe ranges.
            seed = 1_000_000 + 10 * weight_seed + 5 * int(edge)
            row = {"weight_seed": weight_seed, "shape": "edge" if edge else "stock",
                   "input_seed": seed, "input_seeds": [seed, seed + 1],
                   "warmups": _REMEASURE_WARMUPS, "passed": False}
            conditions.append(row)
            _remeasure_condition(torch, ref, task, reference, candidate, ref_digests, row,
                                 perturb=weighted and not edge)
            if not edge:
                _release_compiled_buffers(torch)
    del reference, candidate
    _release_compiled_buffers(torch)
    return weighted


def _remeasure(req, scratch):
    conditions = []
    runtime = {"device_name": None}
    try:
        with _reference_step():
            torch = _strict_torch()
            runtime = _runtime_metadata(torch)
        ref, cand = _verification_modules(req, scratch)
        _check_precision(torch)
        first, *remaining = _REMEASURE_WEIGHT_SEEDS
        weighted = _remeasure_draw(torch, ref, cand, req["task"], first, conditions)
        if weighted:
            for weight_seed in remaining:
                _remeasure_draw(torch, ref, cand, req["task"], weight_seed, conditions)
    except Exception as exc:
        failure = _classify_error(exc)
        if conditions and not conditions[-1]["passed"]:
            conditions[-1].update(failure)
        return {**failure, "conditions": conditions, **runtime,
                "all_passed": False, "geomean_speedup": None, "fast_110": False}
    speedup = math.exp(math.fsum(math.log(c["speedup"]) for c in conditions) / len(conditions))
    return {
        "conditions": conditions, **runtime, "strict_fp32": True,
        "needs_perturbation": weighted,
        "all_passed": True, "geomean_speedup": speedup, "fast_110": speedup > 1.10,
        "is_infra_error": False, "failure_class": "", "error_message": "",
    }


def _evaluate(req, scratch):
    static = _static_checks_strict(req["candidate_code"], req["task"])
    if not static["ok"]:
        result = _failure(static["failure_class"], " ".join(static["errors"]))
        result["peak_vram_mb"] = 0.0
        return result
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    if req.get("remeasure"):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(scratch / "inductor")
        result = _remeasure(req, scratch)
    else:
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


def _worker(*, task_path=None, request=None, timeout_s: int | None = None):
    if timeout_s is None:
        timeout_s = int(os.environ.get("HEGEL_EVAL_SUBPROCESS_TIMEOUT_S", "240"))
    if type(timeout_s) is not int or timeout_s <= 0:
        raise ValueError("Worker timeout_s must be a positive integer")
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
            proc = subprocess.run(cmd, cwd=d, timeout=timeout_s, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
            if response.exists() and (proc.returncode == 0 or request is None):
                return json.loads(response.read_text(encoding="utf-8"))
            message = f"Worker exited with status {proc.returncode} without a usable response"
        except subprocess.TimeoutExpired:
            message = f"Worker exceeded {timeout_s}s"
        except (OSError, json.JSONDecodeError) as exc:
            message = f"Worker I/O error: {exc}"
        if request is None:
            return {"status": "error", "error": message}
        return _failure("evaluator_error", message, infra=True)


def measure_baseline(task_path: Path) -> dict:
    """Measure one task in a fresh CUDA process, independent of the language model."""
    return _worker(task_path=task_path)


def evaluate_candidate(
    code: str, task: TaskSpec, job_id: str, *, timeout_s: int | None = None,
) -> EvalFeedback:
    from ..core.types import EvalFeedback

    start = time.perf_counter()
    request = {
        "job_id": job_id, "task": task.task_id, "task_code": task.code, "candidate_code": code,
        "eager_ms": task.baseline_eager_ms, "compile_ms": task.baseline_compile_ms,
        "roofline_ms": task.roofline_ms,
    }
    try:
        result = _worker(request=request, timeout_s=timeout_s)
    except (OSError, MemoryError) as exc:
        result = _failure("evaluator_error", str(exc), infra=True)
    result.pop("edge_qualified", None)  # Computed from the two verdicts by EvalFeedback.
    result["wall_eval_s"] = time.perf_counter() - start
    if not result["passed"]:
        signature = re.sub(r"0x[0-9a-fA-F]+|/tmp/[^/ ]+|\b\d+(?:\.\d+)?\b", "#",
                           result["error_message"])
        result["normalized_signature"] = " ".join(signature.split())[:240]
    return EvalFeedback(**result)


def remeasure_candidate(code: str, task: TaskSpec, *, timeout_s: int = 600) -> dict:
    """Blindly compare one frozen proposal with a fresh compile baseline in isolation."""
    start = time.perf_counter()
    request = {"remeasure": True, "task": task.task_id, "task_code": task.code, "candidate_code": code}
    try:
        result = _worker(request=request, timeout_s=timeout_s)
    except (OSError, MemoryError) as exc:
        result = _failure("evaluator_error", str(exc), infra=True)
    result.pop("passed", None)
    result.pop("edge_qualified", None)
    return {
        "all_passed": False, "geomean_speedup": None, "fast_110": False,
        "conditions": [], "device_name": None, **result,
        "wall_eval_s": time.perf_counter() - start,
    }


if __name__ == "__main__":
    raise SystemExit(main())
