"""State and timing checks shared by the isolated KernelBench workers."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from math import sqrt
from statistics import median


class VerificationError(ValueError):
    def __init__(self, failure_class, message):
        super().__init__(message)
        self.failure_class = failure_class


def _state_pairs(reference, candidate):
    # State dicts alone cannot distinguish parameters from buffers or detect
    # missing non-persistent buffers.
    for kind in ("named_parameters", "named_buffers"):
        source = dict(getattr(reference, kind)(remove_duplicate=False))
        target = dict(getattr(candidate, kind)(remove_duplicate=False))
        if source.keys() != target.keys():
            names = sorted(source.keys() ^ target.keys())
            raise VerificationError("shape_or_dtype_mismatch", f"{kind} mismatch: {names[:5]}")
        for name, x in source.items():
            y = target[name]
            if (x.shape != y.shape or x.dtype != y.dtype or x.device != y.device
                    or x.requires_grad != y.requires_grad):
                raise VerificationError("shape_or_dtype_mismatch", f"State mismatch at {name}")
            yield name, x, y


def check_state(torch, reference, candidate):
    for name, x, y in _state_pairs(reference, candidate):
        if not torch.equal(x, y):
            raise VerificationError("static_bypass_violation", f"State diverged at {name}")


def align_state(torch, reference, candidate):
    source = reference.state_dict()
    if source.keys() != candidate.state_dict().keys():
        raise VerificationError("shape_or_dtype_mismatch", "Persistent state keys differ")
    pairs = list(_state_pairs(reference, candidate))
    candidate.load_state_dict(source, strict=True)
    with torch.no_grad():
        for name, x, y in pairs:
            if name not in source:
                y.copy_(x)
    check_state(torch, reference, candidate)


def needs_perturbation(model):
    return any(t.is_floating_point() for t in (*model.parameters(), *model.buffers()))


def _perturbed(model):
    # Copy the module with its existing caches. Perturb the registered state
    # in place so a cached, detached copy of a weight will be stale.
    other = deepcopy(model)
    for t in (*other.parameters(), *other.buffers()):
        if not t.is_floating_point() or not t.numel():
            continue
        t.mul_(1.13)
        if t.ndim > 1:
            # One shifted logit is visible even after a wide softmax. For
            # convolutions, vary channels within each normalization group.
            channels = t[0] if t.ndim == 2 else t[::2]
            channels.add_(0.07 / sqrt(t[0].numel()))
        else:
            t.add_(0.07)
            if t.ndim:
                # Break channel symmetry for affine GroupNorm and BatchNorm.
                t[::2].add_(0.07)
    return other


def check_perturbation(torch, reference, candidate, inputs, forward):
    """Compare seed-303 outputs while keeping both seed-42 models intact."""
    check_state(torch, reference, candidate)
    with torch.no_grad():
        base = reference(*inputs)
        # Only one extra copy of the weights is live at a time.
        expected = _perturbed(reference)(*inputs)
        if _mismatch(torch, base, expected) is None:
            raise VerificationError("static_bypass_violation", "Perturbation left reference unchanged")
        del base
        before = input_checksums(torch, inputs)
        actual = forward(_perturbed(candidate), inputs)
        _check_output(torch, expected, actual, "Seed 303 perturbed state")
        _check_inputs(torch, inputs, before)


_CHUNK = 4 * 1024 * 1024


def input_checksums(torch, inputs):
    """Snapshot tensor metadata and bytes, including order and signs."""
    checksums = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            digest = sha256()
            for part in x.detach().reshape(-1).split(_CHUNK):
                digest.update(part.contiguous().view(torch.uint8).cpu().numpy())
            checksums.append((x.shape, x.stride(), x.dtype, x.device, digest.digest()))
    return tuple(checksums)


def _check_inputs(torch, inputs, before):
    if input_checksums(torch, inputs) != before:
        raise VerificationError("static_bypass_violation", "Candidate mutated input tensors")


def _mismatch(torch, ref, out):
    if not isinstance(out, torch.Tensor):
        return f"output type mismatch: {type(out).__name__}"
    if ref.shape != out.shape:
        return f"shape mismatch: expected {list(ref.shape)}, got {list(out.shape)}"
    if ref.dtype != out.dtype or ref.device != out.device:
        return f"dtype/device mismatch: expected {ref.dtype}/{ref.device}, got {out.dtype}/{out.device}"
    # Bound peak temporary storage for large elementwise outputs.
    a, b = ref.reshape(-1), out.reshape(-1)
    for i in range(0, a.numel(), _CHUNK):
        x, y = a[i:i + _CHUNK], b[i:i + _CHUNK]
        if not torch.isfinite(y).all() or not torch.allclose(y, x, atol=1e-3, rtol=1e-3):
            return f"numerical divergence: max abs diff {(x - y).abs().max().item():.6g} in chunk"
    return None


def _check_output(torch, expected, out, label):
    mismatch = _mismatch(torch, expected, out)
    if mismatch:
        raise VerificationError("numerical_accuracy_error", f"{label}: {mismatch}")


def _cuda_time_ms(torch, fn, warmup=10, iters=50, *, inputs=None, expected=None):
    """Verify sampled calls before any subsequent call can reuse their storage."""
    if (expected is None) != (inputs is None):
        raise ValueError("Verification requires both inputs and expected output")
    if inputs is not None:
        before = input_checksums(torch, inputs)
    for i in range(warmup):
        out = fn()
        if expected is not None and i == 0:
            _check_output(torch, expected, out, "First warmup")
        del out
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iters)]
    for i, (start, end) in enumerate(events, 1):
        start.record()
        out = fn()
        end.record()
        # Checks run outside the measured interval, including the midpoint.
        if expected is not None and i in (1, iters // 2, iters):
            _check_output(torch, expected, out, f"Timed call {i}")
        del out
    torch.cuda.synchronize()
    if inputs is not None:
        _check_inputs(torch, inputs, before)
    times = sorted(start.elapsed_time(end) for start, end in events)
    return {"median_ms": median(times), "min_ms": times[0], "p90_ms": times[int(.9 * (iters - 1))]}
