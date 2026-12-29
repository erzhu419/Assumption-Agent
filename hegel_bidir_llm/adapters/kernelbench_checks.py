"""State and timing checks shared by the isolated KernelBench workers."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from math import inf, isfinite, sqrt
from statistics import median

_CHUNK = 4 * 1024 * 1024


class VerificationError(ValueError):
    def __init__(self, failure_class, message):
        super().__init__(message)
        self.failure_class = failure_class


def _storage_span(x):
    """Number of storage elements spanned by a nonempty strided view."""
    return 1 + sum((n - 1) * stride for n, stride in zip(x.shape, x.stride()))


def _chunks(*tensors, bound_storage=False):
    """Yield matching slices in logical order without flattening strided storage."""
    first = tensors[0]
    if not first.numel():
        return
    if first.numel() <= _CHUNK and (not bound_storage or _storage_span(first) <= _CHUNK):
        yield tensors
    elif all(x.is_contiguous() for x in tensors):
        yield from zip(*(x.view(-1).split(_CHUNK) for x in tensors))
    else:
        dim = next(i for i, size in enumerate(first.shape) if size > 1)
        for parts in zip(*(x.chunk(2, dim) for x in tensors)):
            yield from _chunks(*parts, bound_storage=bound_storage)


def _tensor_digest(torch, tensor):
    digest = sha256()
    for part, in _chunks(tensor.detach(), bound_storage=True):
        # A strided device-to-host copy may create a contiguous GPU temporary.
        # Transfer its bounded storage span and pack only the logical bytes on CPU.
        if part.is_contiguous():
            cpu = part.cpu()
        else:
            span = part.as_strided((_storage_span(part),), (1,)).cpu()
            cpu = span.as_strided(part.shape, part.stride()).contiguous()
        digest.update(cpu.unsqueeze(-1).view(torch.uint8).numpy())
    return digest.digest()


def state_digests(torch, model) -> tuple:
    """Snapshot all registered state, including aliases and non-persistent buffers."""
    return tuple(
        (kind, name, x.shape, x.dtype, x.device, x.requires_grad, _tensor_digest(torch, x))
        for kind, named in (("parameter", model.named_parameters), ("buffer", model.named_buffers))
        for name, x in named(remove_duplicate=False)
    )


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


def _check_reference(torch, reference, ref_digests):
    if ref_digests is not None and state_digests(torch, reference) != ref_digests:
        raise VerificationError("static_bypass_violation", "Reference state mutated")


def check_state(torch, reference, candidate, *, ref_digests=None):
    _check_reference(torch, reference, ref_digests)
    for name, x, y in _state_pairs(reference, candidate):
        if not torch.equal(x, y):
            raise VerificationError("static_bypass_violation", f"State diverged at {name}")


def init_nondegenerate_norm_affine(torch, model, seed=42):
    """Break normalization channel symmetry and return the number of tensors changed."""
    nn = torch.nn
    norm_types = (
        nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.LayerNorm,
    )
    changed = 0
    with torch.no_grad():
        for idx, module in enumerate(model.modules()):
            if not isinstance(module, norm_types):
                continue
            weight, bias = module.weight, module.bias
            if (weight is not None and weight.is_floating_point() and weight.numel() > 1
                    and (weight.max() - weight.min()).item() == 0.0):
                g = torch.Generator(device=weight.device).manual_seed(seed + idx)
                weight.copy_(0.5 + torch.rand(
                    weight.shape, generator=g, device=weight.device, dtype=weight.dtype))
                changed += 1
            if (bias is not None and bias.is_floating_point() and bias.numel() > 1
                    and bias.abs().max().item() == 0.0):
                g = torch.Generator(device=bias.device).manual_seed(seed + 10_000 + idx)
                bias.copy_(0.5 * torch.rand(
                    bias.shape, generator=g, device=bias.device, dtype=bias.dtype) - 0.25)
                changed += 1
    return changed


def align_state(torch, reference, candidate) -> tuple:
    ref_digests = state_digests(torch, reference)
    source = reference.state_dict()
    if source.keys() != candidate.state_dict().keys():
        raise VerificationError("shape_or_dtype_mismatch", "Persistent state keys differ")
    pairs = list(_state_pairs(reference, candidate))
    # The candidate controls its loader. Never expose the reference's storage.
    cloned = {k: v.detach().clone() for k, v in source.items()}
    candidate.load_state_dict(cloned, strict=True)
    _check_reference(torch, reference, ref_digests)
    # Also detect a loader that overwrites its argument after copying it.
    if cloned.keys() != source.keys() or any(
        not isinstance(cloned[k], torch.Tensor) or not torch.equal(v, cloned[k])
        for k, v in source.items()
    ):
        raise VerificationError("static_bypass_violation", "Candidate modified state_dict during loading")
    del cloned
    with torch.no_grad():
        for name, x, y in pairs:
            if name not in source:
                y.copy_(x.detach().clone())
    check_state(torch, reference, candidate, ref_digests=ref_digests)
    return ref_digests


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


def check_perturbation(torch, reference, candidate, inputs, forward, *, ref_digests=None):
    """Compare seed-303 outputs while keeping both seed-42 models intact."""
    check_state(torch, reference, candidate, ref_digests=ref_digests)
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


def input_checksums(torch, inputs):
    """Snapshot tensor metadata and bytes, including order and signs."""
    checksums = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            checksums.append((x.shape, x.stride(), x.dtype, x.device, _tensor_digest(torch, x)))
    return tuple(checksums)


def output_checksums(torch, x):
    """Return the sum, absolute sum, position-weighted sum and squared L2 norm."""
    sum_f64 = abs_sum_f64 = weighted_sum_f64 = l2_sq_f64 = 0.0
    i = 0
    for part, in _chunks(x.detach()):
        chunk = part.reshape(-1)
        n = chunk.numel()
        idx = torch.arange(i, i + n, device=chunk.device, dtype=torch.float64)
        i += n
        w = torch.sin(idx * 0.0137 + 0.5)
        chunk64 = chunk.double()
        sum_f64 += chunk64.sum().item()
        abs_sum_f64 += chunk64.abs().sum().item()
        weighted_sum_f64 += (chunk64 * w).sum().item()
        l2_sq_f64 += (chunk64 * chunk64).sum().item()
    return sum_f64, abs_sum_f64, weighted_sum_f64, l2_sq_f64


def max_tolerance_margin(torch, ref, out, atol=1e-3, rtol=1e-3) -> float:
    """Largest elementwise distance in units of symmetric numerical tolerance."""
    if (not isinstance(ref, torch.Tensor) or not isinstance(out, torch.Tensor)
            or ref.shape != out.shape or ref.dtype != out.dtype or ref.device != out.device):
        return inf
    maximum = 0.0
    for a, b in _chunks(ref.detach(), out.detach()):
        # Avoid overflow in the subtraction for large, opposite-signed FP32 values.
        x, y = a.double(), b.double()
        tolerance = atol + rtol * torch.maximum(x.abs(), y.abs())
        margin = ((x - y).abs() / tolerance).amax().item()
        if not isfinite(margin):
            return inf
        maximum = max(maximum, margin)
    return maximum


def make_contrast_inputs(torch, base_inputs, mode: int) -> list:
    """Produce deterministic, independently owned inputs on the original devices."""
    if mode not in (0, 1, 2):
        raise ValueError(f"Unknown contrast mode: {mode}")
    result = []
    for x in base_inputs:
        if not isinstance(x, torch.Tensor):
            result.append(x)
            continue
        x = x.detach()
        if not x.is_floating_point():
            y = x.clone(memory_format=torch.contiguous_format)
        elif mode == 0:
            y = x.clone(memory_format=torch.contiguous_format)
            channels = y.transpose(0, 1) if y.ndim > 1 and y.shape[1] > 1 else y.view(-1)
            channels[::2].mul_(0.25).sub_(0.4)
            channels[1::2].mul_(2.25).add_(0.4)
        elif mode == 1:
            y = x.flip(-1).contiguous().mul_(1.8).sub_(0.6)
        else:
            y = torch.linspace(0, 1, x.numel(), dtype=x.dtype, device=x.device)
            y = y.view_as(x).mul_(3.0).add_(0.1)
        result.append(y)
    return result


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
    # Bound temporary storage and synchronize only once for a passing output.
    all_ok = None
    for x, y in _chunks(ref, out):
        chunk_ok = torch.isfinite(y).all() & torch.isclose(y, x, atol=1e-3, rtol=1e-3).all()
        all_ok = chunk_ok if all_ok is None else (all_ok & chunk_ok)
    if all_ok is None or all_ok.item():
        return None
    # Locate the first failing chunk for the original diagnostic.
    for x, y in _chunks(ref, out):
        if not torch.isfinite(y).all() or not torch.allclose(y, x, atol=1e-3, rtol=1e-3):
            return f"numerical divergence: max abs diff {(x - y).abs().max().item():.6g} in chunk"
    return None


def _check_output(torch, expected, out, label):
    mismatch = _mismatch(torch, expected, out)
    if mismatch:
        raise VerificationError("numerical_accuracy_error", f"{label}: {mismatch}")


def _cuda_time_ms(
    torch, fn, warmup=10, iters=50, *,
    inputs=None, expected=None, inputs_seq=None, expected_seq=None,
    clone_inputs=None, on_before_call=None, on_after_call=None, probe_fn=None, probe_indices=(),
):
    """Time only fn. With clone_inputs, pass fresh tensors and verify them outside the events."""
    if (expected is None) != (inputs is None):
        raise ValueError("Verification requires both inputs and expected output")
    if (inputs_seq is None) != (expected_seq is None):
        raise ValueError("Verification requires both input and expected sequences")
    if inputs_seq is not None:
        if inputs is not None or not inputs_seq or len(inputs_seq) != len(expected_seq):
            raise ValueError("Use one non-empty pair of matching input and expected sequences")
        batches = inputs_seq
    else:
        batches = () if inputs is None else (inputs,)
    if clone_inputs is not None and not batches:
        raise ValueError("Cloning requires verification inputs")
    snapshots = [input_checksums(torch, batch) for batch in batches]

    def invoke(i, label, events=None):
        idx = i % len(inputs_seq) if inputs_seq is not None else 0
        cur_expected = expected_seq[idx] if expected_seq is not None else expected
        args = (idx,) if inputs_seq is not None else ()
        if clone_inputs is not None:
            args = clone_inputs(batches[idx])
        if on_before_call is not None:
            on_before_call()
        if events is not None:
            events[0].record()
        out = fn(*args)
        if events is not None:
            events[1].record()
        if on_after_call is not None:
            on_after_call(out, cur_expected, label)
        elif cur_expected is not None:
            _check_output(torch, cur_expected, out, label)
        if clone_inputs is not None:
            _check_inputs(torch, args, snapshots[idx])
        del out, args
        if events is not None and probe_fn is not None and i in probe_indices:
            probe_fn(idx)

    for i in range(warmup):
        invoke(i, f"Warmup call {i + 1}")
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iters)]
    for i, pair in enumerate(events):
        invoke(i, f"Timed call {i + 1}", pair)
    torch.cuda.synchronize()
    for batch, before in zip(batches, snapshots):
        _check_inputs(torch, batch, before)
    times = sorted(start.elapsed_time(end) for start, end in events)
    return {"median_ms": median(times), "min_ms": times[0], "p90_ms": times[int(.9 * (iters - 1))]}
