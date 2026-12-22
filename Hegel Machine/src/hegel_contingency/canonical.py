"""Shared scalar quantization and trace encoding for the 3.8 evaluator and worker."""
from collections.abc import Mapping
from hashlib import sha256
import json
from math import floor, isfinite
from numbers import Real


def quantize_bp(value: float) -> int:
    """Clamp a finite fraction to [0, 1] and round half up to basis points."""
    # Saturate integers without converting an unbounded Python int to binary64.
    if type(value) is int:
        return 10000 if value >= 1 else 0
    return floor(max(0., min(1., _number(value))) * 10000. + .5)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def _canonical(value):
    if type(value) is float:
        if not isfinite(value):
            raise ValueError("nonfinite trace value")
        return ["float64", value.hex()]
    if isinstance(value, Mapping):
        if any(type(k) is not str for k in value):
            raise TypeError("trace keys must be strings")
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        # Tag arrays too, so a user array can never impersonate a float.
        return ["array", [_canonical(v) for v in value]]
    if value is None or type(value) in (str, bool, int):
        return value
    raise TypeError("expected JSON-compatible trace data")


def canonical_digest(value: object) -> str:
    """SHA-256 of canonical JSON with signed binary64 values, for traces or memory."""
    data = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()
