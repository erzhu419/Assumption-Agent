"""Kraft-valid context-conditioned prefix codec, exact Huber CDF bin likelihood,
negative log-posterior Hessian Laplace Empirical Bayes, shared robust fitter,
and regional coherence check for Hegel Machine U5 (`U5_FROZEN_SPEC_v2` + R2 amendments).

Implements:
- R2-P0-01: Context-conditioned prefix AST codec & full model framing with
  concatenated-record parsing and malformed-code rejection.
- R2-P1-01: Exact Huber CDF bin likelihood (with log-space tail stability) and
  decode-based execution `theta_tilde = Decode(Encode(theta_hat))`.
- R2-P1-02: Data Hessian by central differences with exact prior curvature,
  Laplace marginal evidence over RHO_GRID with proper baseline prior p_0,
  interior-box & conditioning validation, deterministic rho=0.0 fallback, and
  transitive provenance overlap rejection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
import struct
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, erfcx, log_ndtr

from hegel_machine.u5.u5_manifest import (
    BASELINE_PRIOR_SIGMA0,
    DATA_BIN_WIDTH,
    DEFAULT_U5_BUDGET,
    GRAMMAR_MAX_FRAGMENT_DEPTH,
    GRAMMAR_PRIMITIVES_BINARY,
    GRAMMAR_PRIMITIVES_UNARY,
    GRAMMAR_QUANTILE_THRESHOLDS,
    GUARD_GRID_STEP,
    HUBER_DELTA,
    LAPLACE_BOUNDARY_MARGIN,
    LAPLACE_INVALID_FALLBACK_RHO,
    LAPLACE_MAX_COND,
    LAPLACE_MIN_EIGENVALUE,
    PARAM_DEFAULT_BOX,
    PARAM_GRID_STEP,
    PriorHeritagePackage,
    REGIONAL_MEDIAN_TOL_MULT,
    REGIONAL_MIN_POINTS,
    RHO_GRID,
    RHO_GRID_CODE_BITS,
    U5BudgetConfig,
    U5ResourceLedger,
)

# =====================================================================
# 1. Bit-Level Stream I/O & Elias-Gamma Prefix Code
# =====================================================================


class BitWriter:
    """MSB-first bit-level writer for exact Kraft-valid binary prefix codes."""

    def __init__(self) -> None:
        self._bits: list[int] = []

    @property
    def bit_length(self) -> int:
        return len(self._bits)

    def write_bit(self, bit: int) -> None:
        if bit not in (0, 1):
            raise ValueError(f"Bit must be 0 or 1, got {bit!r}")
        self._bits.append(int(bit))

    def write_bits(self, value: int, n_bits: int) -> None:
        if n_bits < 0:
            raise ValueError(f"n_bits must be >= 0, got {n_bits}")
        if n_bits == 0:
            if value != 0:
                raise ValueError(f"Cannot encode non-zero value {value} in 0 bits")
            return
        if value < 0 or value >= (1 << n_bits):
            raise ValueError(f"Value {value} out of range for {n_bits} bits")
        for shift in range(n_bits - 1, -1, -1):
            self._bits.append((value >> shift) & 1)

    def to_bitstring(self) -> str:
        return "".join("1" if b else "0" for b in self._bits)

    def append(self, other: BitWriter) -> None:
        self._bits.extend(other._bits)

    def to_bytes(self) -> bytes:
        """Pack bits MSB-first into bytes, zero-padding the final partial byte."""
        n = len(self._bits)
        n_bytes = (n + 7) // 8
        out = bytearray(n_bytes)
        for idx, b in enumerate(self._bits):
            if b:
                out[idx >> 3] |= 1 << (7 - (idx & 7))
        return bytes(out)


class BitReader:
    """MSB-first bit-level reader with strict bounds and padding checks."""

    def __init__(self, data: bytes | bytearray | Sequence[int], *, bit_length: int | None = None) -> None:
        if isinstance(data, (bytes, bytearray)):
            bits: list[int] = []
            for byte in data:
                for shift in range(7, -1, -1):
                    bits.append((byte >> shift) & 1)
            self._bits = bits
        else:
            self._bits = [int(b) for b in data]
            for b in self._bits:
                if b not in (0, 1):
                    raise ValueError(f"Invalid bit value {b!r}")
        if bit_length is not None:
            if bit_length < 0 or bit_length > len(self._bits):
                raise ValueError(f"Invalid bit_length {bit_length} for buffer of {len(self._bits)} bits")
            self._limit = bit_length
        else:
            self._limit = len(self._bits)
        self._pos = 0

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def remaining(self) -> int:
        return self._limit - self._pos

    def read_bit(self) -> int:
        if self._pos >= self._limit:
            raise ValueError("Unexpected EOF while reading bit")
        b = self._bits[self._pos]
        self._pos += 1
        return b

    def read_bits(self, n_bits: int) -> int:
        if n_bits < 0:
            raise ValueError(f"n_bits must be >= 0, got {n_bits}")
        if n_bits == 0:
            return 0
        if self._pos + n_bits > self._limit:
            raise ValueError(
                f"Unexpected EOF: needed {n_bits} bits, only {self._limit - self._pos} remaining"
            )
        val = 0
        for _ in range(n_bits):
            val = (val << 1) | self._bits[self._pos]
            self._pos += 1
        return val

    def align_to_byte(self) -> None:
        """Verify any remaining padding bits in the current byte are 0 and advance to byte boundary."""
        rem = self._pos & 7
        if rem != 0:
            pad_bits = 8 - rem
            if self._pos + pad_bits > self._limit:
                raise ValueError("Truncated trailing byte padding")
            for _ in range(pad_bits):
                if self.read_bit() != 0:
                    raise ValueError("Malformed stream: non-zero byte-alignment padding bit")

    def assert_eof_aligned(self) -> None:
        """Assert that remaining padding in final byte is zero and no trailing bytes remain."""
        self.align_to_byte()
        if self._pos != self._limit:
            raise ValueError(
                f"Unconsumed trailing data: {self._limit - self._pos} bits left after decoding"
            )


def gamma_bit_length(n: int) -> int:
    """Exact Elias-gamma bit length for positive integer n >= 1: 2*floor(log2(n)) + 1."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"Elias-gamma requires integer n >= 1, got {n!r}")
    return 2 * (int(n).bit_length() - 1) + 1


def encode_gamma(n: int, writer: BitWriter) -> int:
    """Encode positive integer n >= 1 with Elias-gamma prefix code. Returns bits written."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError(f"Elias-gamma requires integer n >= 1, got {n!r}")
    n_int = int(n)
    k = n_int.bit_length() - 1
    for _ in range(k):
        writer.write_bit(0)
    writer.write_bits(n_int, k + 1)
    return 2 * k + 1


def decode_gamma(reader: BitReader) -> int:
    """Decode Elias-gamma prefix code for positive integer n >= 1."""
    k = 0
    while True:
        b = reader.read_bit()
        if b == 1:
            break
        k += 1
        if k > 62:
            raise ValueError("Malformed Elias-gamma code: excessive leading zeros")
    rem = reader.read_bits(k)
    return (1 << k) | rem


def encode_nonneg_gamma(n: int, writer: BitWriter) -> int:
    """Encode non-negative integer n >= 0 as Elias-gamma(n + 1)."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 0:
        raise ValueError(f"Non-negative gamma requires integer n >= 0, got {n!r}")
    return encode_gamma(int(n) + 1, writer)


def decode_nonneg_gamma(reader: BitReader) -> int:
    """Decode non-negative integer encoded as Elias-gamma(n + 1)."""
    return decode_gamma(reader) - 1


def bits_for_cardinality(size: int) -> int:
    """Fixed-width prefix code bit length ceil(log2(size)) for a table of `size` >= 1 symbols."""
    if size < 1:
        raise ValueError(f"Table cardinality must be >= 1, got {size}")
    if size == 1:
        return 0
    return (size - 1).bit_length()


# =====================================================================
# 2. Deterministic Parameter & Guard Quantization (Decode-Based Execution)
# =====================================================================


def _grid_spec(bounds: tuple[float, float], step: float) -> tuple[float, float, int, int]:
    """Return (lo, hi, n_bins, n_bits) with deterministic legal last-bin representative `hi`."""
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"Invalid bounds {bounds!r}")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"Invalid quantization step {step!r}")
    span = hi - lo
    if span == 0.0:
        return lo, hi, 1, 0
    raw_steps = span / step
    nearest_int = round(raw_steps)
    if abs(raw_steps - nearest_int) <= 1e-9:
        n_steps = int(nearest_int)
    else:
        n_steps = int(math.ceil(raw_steps))
    n_steps = max(1, n_steps)
    n_bins = n_steps + 1
    n_bits = bits_for_cardinality(n_bins)
    return lo, hi, n_bins, n_bits


def canonical_tick_value(tick: int, step: float) -> float:
    """Convert an integer tick on the decimal lattice to its canonical binary64 value."""
    if tick == 0:
        return 0.0
    return float(Decimal(int(tick)) * Decimal(str(step)))


def _bin_representative(idx: int, lo: float, hi: float, n_bins: int, step: float) -> float:
    """Deterministic legal representative for bin `idx` in [0, n_bins - 1], always inside [lo, hi]."""
    if idx < 0 or idx >= n_bins:
        raise ValueError(f"Bin index {idx} out of legal range [0, {n_bins - 1}]")
    if idx == 0:
        return 0.0 if lo == 0.0 else lo
    lo_in_ticks = lo / step
    lo_tick = round(lo_in_ticks) if math.isfinite(lo_in_ticks) else None
    if lo_tick is not None and lo == canonical_tick_value(lo_tick, step):
        val = min(canonical_tick_value(lo_tick + idx, step), hi)
    elif idx == n_bins - 1:
        val = hi
    else:
        val = min(lo + idx * step, hi)
    return 0.0 if val == 0.0 else val


def param_bit_length(bounds: tuple[float, float] = PARAM_DEFAULT_BOX, step: float = PARAM_GRID_STEP) -> int:
    """Exact bit length to encode a single quantized scalar in `bounds` at grid `step`."""
    _, _, _, n_bits = _grid_spec(bounds, step)
    return n_bits


def quantize_param(
    value: float,
    bounds: tuple[float, float] = PARAM_DEFAULT_BOX,
    step: float = PARAM_GRID_STEP,
) -> tuple[int, float]:
    """Quantize `value` onto the deterministic grid over `[lo, hi]`, returning `(bin_index, rep_value)`."""
    if not math.isfinite(float(value)):
        raise ValueError(f"Cannot quantize non-finite value {value!r}")
    lo, hi, n_bins, _ = _grid_spec(bounds, step)
    if n_bins == 1:
        return 0, _bin_representative(0, lo, hi, n_bins, step)
    clamped = min(max(float(value), lo), hi)
    est = int(round((clamped - lo) / step))
    est = min(max(est, 0), n_bins - 1)
    best_idx = est
    best_rep = _bin_representative(est, lo, hi, n_bins, step)
    best_err = abs(clamped - best_rep)
    for cand in (est - 1, est + 1):
        if 0 <= cand < n_bins:
            rep = _bin_representative(cand, lo, hi, n_bins, step)
            err = abs(clamped - rep)
            if err < best_err - 1e-15 or (abs(err - best_err) <= 1e-15 and cand < best_idx):
                best_idx = cand
                best_rep = rep
                best_err = err
    return best_idx, best_rep


def encode_param(
    value: float,
    bounds: tuple[float, float],
    writer: BitWriter,
    step: float = PARAM_GRID_STEP,
) -> float:
    """Quantize and encode `value` into `writer`. Returns the decoded representative."""
    _, _, _, n_bits = _grid_spec(bounds, step)
    idx, rep = quantize_param(value, bounds, step=step)
    writer.write_bits(idx, n_bits)
    return rep


def decode_param(
    bounds: tuple[float, float],
    reader: BitReader,
    step: float = PARAM_GRID_STEP,
) -> float:
    """Decode quantized parameter from `reader`, rejecting unused bin codewords."""
    lo, hi, n_bins, n_bits = _grid_spec(bounds, step)
    idx = reader.read_bits(n_bits)
    if idx >= n_bins:
        raise ValueError(
            f"Malformed quantized parameter codeword: index {idx} >= n_bins {n_bins}"
        )
    return _bin_representative(idx, lo, hi, n_bins, step)


def quantize_and_decode_params(
    params: dict[str, float] | Sequence[float],
    bounds: dict[str, tuple[float, float]] | Sequence[tuple[float, float]],
    step: float = PARAM_GRID_STEP,
) -> dict[str, float] | tuple[float, ...]:
    """Enforce decode-based execution `theta_tilde = Decode(Encode(theta_hat))` literally."""
    writer = BitWriter()
    if isinstance(params, dict):
        if not isinstance(bounds, dict):
            raise TypeError("When params is a dict, bounds must also be a dict")
        keys = sorted(params.keys())
        for k in keys:
            b = bounds.get(k, PARAM_DEFAULT_BOX)
            encode_param(float(params[k]), b, writer, step=step)
        reader = BitReader(writer.to_bytes(), bit_length=writer.bit_length)
        decoded: dict[str, float] = {}
        for k in keys:
            b = bounds.get(k, PARAM_DEFAULT_BOX)
            decoded[k] = decode_param(b, reader, step=step)
        return decoded
    else:
        if isinstance(bounds, dict):
            raise TypeError("When params is a sequence, bounds must be a sequence")
        if len(params) != len(bounds):
            raise ValueError(f"Length mismatch: {len(params)} params vs {len(bounds)} bounds")
        for val, b in zip(params, bounds):
            encode_param(float(val), b, writer, step=step)
        reader = BitReader(writer.to_bytes(), bit_length=writer.bit_length)
        return tuple(decode_param(b, reader, step=step) for b in bounds)


# =====================================================================
# 3. R2-P0-01 Context-Conditioned Prefix AST Codec & Model Framing
# =====================================================================


def ast_production_table(remaining_depth: int, n_vars: int, n_params: int) -> tuple[tuple[Any, ...], ...]:
    """Deterministic production table Sigma_c for context c = (remaining_depth,).

    - When remaining_depth == 0: terminals ONLY (`var_i`, `param_j`, `const_0`, `const_1`).
    - When remaining_depth > 0: terminals + GRAMMAR_PRIMITIVES_UNARY + GRAMMAR_PRIMITIVES_BINARY.
    The selected production uniquely determines operator AND arity (closing R2-P0-01).
    """
    if remaining_depth < 0:
        raise ValueError(f"remaining_depth must be >= 0, got {remaining_depth}")
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if n_params < 0:
        raise ValueError(f"n_params must be >= 0, got {n_params}")

    prods: list[tuple[Any, ...]] = []
    for i in range(n_vars):
        prods.append(("var", i))
    for j in range(n_params):
        prods.append(("param", j))
    prods.append(("const", 0))
    prods.append(("const", 1))
    if remaining_depth > 0:
        for op in GRAMMAR_PRIMITIVES_UNARY:
            prods.append(("unary", op))
        for op in GRAMMAR_PRIMITIVES_BINARY:
            prods.append(("binary", op))
    return tuple(prods)


def ast_depth(ast_node: tuple[Any, ...]) -> int:
    """Return depth of an AST node (0 for terminals)."""
    if not isinstance(ast_node, (tuple, list)) or len(ast_node) < 2:
        raise ValueError(f"Invalid AST node: {ast_node!r}")
    tag = ast_node[0]
    if tag in ("var", "param", "const"):
        return 0
    if tag in GRAMMAR_PRIMITIVES_UNARY:
        if len(ast_node) != 2:
            raise ValueError(f"Unary node {tag!r} must have 1 child, got {ast_node!r}")
        return 1 + ast_depth(ast_node[1])
    if tag in GRAMMAR_PRIMITIVES_BINARY:
        if len(ast_node) != 3:
            raise ValueError(f"Binary node {tag!r} must have 2 children, got {ast_node!r}")
        return 1 + max(ast_depth(ast_node[1]), ast_depth(ast_node[2]))
    raise ValueError(f"Unknown AST operator {tag!r}")


def ast_node_count(ast_node: tuple[Any, ...]) -> int:
    """Return total number of nodes in an AST."""
    tag = ast_node[0]
    if tag in ("var", "param", "const"):
        return 1
    if tag in GRAMMAR_PRIMITIVES_UNARY:
        return 1 + ast_node_count(ast_node[1])
    if tag in GRAMMAR_PRIMITIVES_BINARY:
        return 1 + ast_node_count(ast_node[1]) + ast_node_count(ast_node[2])
    raise ValueError(f"Unknown AST operator {tag!r}")


def normalize_ast(ast_node: Any) -> tuple[Any, ...]:
    """Recursively convert list-based ASTs (e.g. from JSON) into canonical immutable tuples."""
    if not isinstance(ast_node, (tuple, list)) or len(ast_node) < 2:
        raise ValueError(f"Invalid AST node: {ast_node!r}")
    tag = str(ast_node[0])
    if tag in ("var", "param", "const"):
        if len(ast_node) != 2:
            raise ValueError(f"Terminal node {tag!r} must have length 2")
        return (tag, int(ast_node[1]))
    if tag in GRAMMAR_PRIMITIVES_UNARY:
        if len(ast_node) != 2:
            raise ValueError(f"Unary node {tag!r} must have length 2")
        return (tag, normalize_ast(ast_node[1]))
    if tag in GRAMMAR_PRIMITIVES_BINARY:
        if len(ast_node) != 3:
            raise ValueError(f"Binary node {tag!r} must have length 3")
        return (tag, normalize_ast(ast_node[1]), normalize_ast(ast_node[2]))
    raise ValueError(f"Unknown AST operator {tag!r}")


def encode_ast(
    ast_node: tuple[Any, ...],
    max_depth: int,
    n_vars: int,
    n_params: int,
    writer: BitWriter,
) -> int:
    """Encode an AST node under context c = (remaining_depth,) using ceil(log2(|Sigma_c|)) bits/node."""
    start_bits = writer.bit_length
    node = normalize_ast(ast_node)
    table = ast_production_table(max_depth, n_vars, n_params)
    n_bits = bits_for_cardinality(len(table))
    tag = node[0]

    if tag in ("var", "param", "const"):
        key = (tag, int(node[1]))
        try:
            idx = table.index(key)
        except ValueError as exc:
            raise ValueError(
                f"Illegal terminal {key!r} for (n_vars={n_vars}, n_params={n_params})"
            ) from exc
        writer.write_bits(idx, n_bits)
        return writer.bit_length - start_bits

    if max_depth <= 0:
        raise ValueError(f"AST node {tag!r} exceeds remaining_depth=0")

    if tag in GRAMMAR_PRIMITIVES_UNARY:
        idx = table.index(("unary", tag))
        writer.write_bits(idx, n_bits)
        encode_ast(node[1], max_depth - 1, n_vars, n_params, writer)
        return writer.bit_length - start_bits

    if tag in GRAMMAR_PRIMITIVES_BINARY:
        idx = table.index(("binary", tag))
        writer.write_bits(idx, n_bits)
        encode_ast(node[1], max_depth - 1, n_vars, n_params, writer)
        encode_ast(node[2], max_depth - 1, n_vars, n_params, writer)
        return writer.bit_length - start_bits

    raise ValueError(f"Unknown AST operator {tag!r}")


def decode_ast(
    max_depth: int,
    n_vars: int,
    n_params: int,
    reader: BitReader,
) -> tuple[Any, ...]:
    """Decode an AST node from `reader` under context c = (remaining_depth,)."""
    table = ast_production_table(max_depth, n_vars, n_params)
    n_bits = bits_for_cardinality(len(table))
    idx = reader.read_bits(n_bits)
    if idx >= len(table):
        raise ValueError(
            f"Malformed AST production codeword {idx} >= |Sigma_c|={len(table)} (depth={max_depth})"
        )
    prod = table[idx]
    kind = prod[0]
    if kind in ("var", "param", "const"):
        return (kind, int(prod[1]))
    if kind == "unary":
        child = decode_ast(max_depth - 1, n_vars, n_params, reader)
        return (prod[1], child)
    if kind == "binary":
        left = decode_ast(max_depth - 1, n_vars, n_params, reader)
        right = decode_ast(max_depth - 1, n_vars, n_params, reader)
        return (prod[1], left, right)
    raise ValueError(f"Unexpected production entry {prod!r}")


def eval_ast(
    ast_node: tuple[Any, ...],
    x_mat: np.ndarray,
    params_vec: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Safely evaluate a canonical AST over design matrix `x_mat` (N, d) and `params_vec`."""
    x = np.asarray(x_mat, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n_rows = x.shape[0]
    tag = ast_node[0]

    if tag == "var":
        return x[:, int(ast_node[1])].copy()
    if tag == "param":
        return np.full(n_rows, float(params_vec[int(ast_node[1])]), dtype=np.float64)
    if tag == "const":
        return np.full(n_rows, float(ast_node[1]), dtype=np.float64)

    if tag == "neg":
        return -eval_ast(ast_node[1], x, params_vec)
    if tag == "square":
        v = np.clip(eval_ast(ast_node[1], x, params_vec), -1e6, 1e6)
        return v * v
    if tag == "pos_part":
        return np.maximum(0.0, eval_ast(ast_node[1], x, params_vec))
    if tag == "sin":
        return np.sin(np.clip(eval_ast(ast_node[1], x, params_vec), -1e6, 1e6))
    if tag == "exp":
        return np.exp(np.clip(eval_ast(ast_node[1], x, params_vec), -25.0, 25.0))
    if tag == "tanh":
        return np.tanh(eval_ast(ast_node[1], x, params_vec))

    if tag == "add":
        return eval_ast(ast_node[1], x, params_vec) + eval_ast(ast_node[2], x, params_vec)
    if tag == "mul":
        a = np.clip(eval_ast(ast_node[1], x, params_vec), -1e6, 1e6)
        b = np.clip(eval_ast(ast_node[2], x, params_vec), -1e6, 1e6)
        return a * b
    if tag == "pdiv":
        num = np.clip(eval_ast(ast_node[1], x, params_vec), -1e6, 1e6)
        den = eval_ast(ast_node[2], x, params_vec)
        safe_den = np.where(np.abs(den) < 1e-6, np.where(den >= 0.0, 1e-6, -1e-6), den)
        return np.clip(num / safe_den, -1e6, 1e6)

    raise ValueError(f"Unknown AST operator {tag!r}")


# --- Full Model Framing (Deterministic Shared Defs, Bindings, Guards, 3-bit Rho) ---


def _sorted_prior_templates(prior_pkg: PriorHeritagePackage | None) -> tuple[Any, ...]:
    if prior_pkg is None or not prior_pkg.templates:
        return ()
    return tuple(sorted(prior_pkg.templates, key=lambda t: (t.template_id, int(t.version))))


def _encode_model_scalar(
    value: float, bounds: tuple[float, float], step: float, writer: BitWriter
) -> None:
    """Use the grid when exact and reserve one codeword for a finite binary64 value."""
    _, _, n_bins, _ = _grid_spec(bounds, step)
    width = bits_for_cardinality(n_bins + 1)
    idx, representative = quantize_param(value, bounds, step)
    same_zero_sign = value != 0.0 or math.copysign(1.0, value) == math.copysign(1.0, representative)
    if value == representative and same_zero_sign:
        writer.write_bits(idx, width)
    else:
        writer.write_bits(n_bins, width)
        writer.write_bits(int.from_bytes(struct.pack(">d", value), "big"), 64)


def _decode_model_scalar(bounds: tuple[float, float], step: float, reader: BitReader) -> float:
    lo, hi, n_bins, _ = _grid_spec(bounds, step)
    idx = reader.read_bits(bits_for_cardinality(n_bins + 1))
    if idx < n_bins:
        return _bin_representative(idx, lo, hi, n_bins, step)
    if idx != n_bins:
        raise ValueError(f"Malformed model scalar codeword {idx}")
    value, = struct.unpack(">d", reader.read_bits(64).to_bytes(8, "big"))
    if not math.isfinite(value):
        raise ValueError("Malformed non-finite model scalar")
    return value


_GUARD_OPS = ("<=", ">", "<", ">=")
_GAUGE_KINDS = ("positive", "raw", "identity")


def _encode_rho_index(rho_index: int, writer: BitWriter) -> None:
    if not isinstance(rho_index, (int, np.integer)) or isinstance(rho_index, bool):
        raise ValueError(f"rho_index must be an int, got {rho_index!r}")
    idx = int(rho_index)
    if idx < 0 or idx >= len(RHO_GRID):
        raise ValueError(f"rho_index {idx} out of valid RHO_GRID range [0, {len(RHO_GRID) - 1}]")
    writer.write_bits(idx, RHO_GRID_CODE_BITS)


def _decode_rho_index(reader: BitReader) -> int:
    idx = reader.read_bits(RHO_GRID_CODE_BITS)
    if idx >= len(RHO_GRID):
        raise ValueError(f"Malformed rho codeword {idx}: unused codeword (>= {len(RHO_GRID)})")
    return idx


def _resolve_rho_index(entry: dict[str, Any]) -> int:
    if "rho_index" in entry:
        return int(entry["rho_index"])
    rho_val = float(entry.get("rho", 0.0))
    for idx, g in enumerate(RHO_GRID):
        if abs(rho_val - g) <= 1e-9:
            return idx
    raise ValueError(f"rho value {rho_val} is not in frozen RHO_GRID {RHO_GRID}")


def _encode_guards(
    guards: Sequence[dict[str, Any]],
    n_vars: int,
    writer: BitWriter,
) -> None:
    """Encode all conjunctive guards in canonical order."""
    canonical_guards = sorted(
        guards,
        key=lambda g: (int(g["feature_idx"]), _GUARD_OPS.index(g["op"]), float(g["threshold"])),
    )
    encode_nonneg_gamma(len(canonical_guards), writer)
    feat_bits = bits_for_cardinality(n_vars)
    for g in canonical_guards:
        f_idx = int(g["feature_idx"])
        if f_idx < 0 or f_idx >= n_vars:
            raise ValueError(f"Guard feature_idx {f_idx} out of range [0, {n_vars - 1}]")
        op = str(g["op"])
        writer.write_bits(f_idx, feat_bits)
        writer.write_bits(_GUARD_OPS.index(op), 2)
        _encode_model_scalar(float(g["threshold"]), PARAM_DEFAULT_BOX, GUARD_GRID_STEP, writer)


def _decode_guards(
    n_vars: int,
    reader: BitReader,
    guard_box: tuple[float, float] = PARAM_DEFAULT_BOX,
) -> list[dict[str, Any]]:
    n_guards = decode_nonneg_gamma(reader)
    if n_guards > 64:
        raise ValueError(f"Malformed guard count {n_guards}")
    feat_bits = bits_for_cardinality(n_vars)
    out: list[dict[str, Any]] = []
    for _ in range(n_guards):
        f_idx = reader.read_bits(feat_bits)
        if f_idx >= n_vars:
            raise ValueError(f"Malformed guard feature index {f_idx} >= n_vars {n_vars}")
        op = _GUARD_OPS[reader.read_bits(2)]
        thr = _decode_model_scalar(guard_box, GUARD_GRID_STEP, reader)
        out.append({"feature_idx": f_idx, "op": op, "threshold": thr, "bounds": guard_box})
    return out


def _encode_role_perm(role_perm: Sequence[int], n_vars: int, writer: BitWriter) -> tuple[int, ...]:
    if len(role_perm) != n_vars:
        raise ValueError(f"role_perm length {len(role_perm)} != n_vars {n_vars}")
    bits = bits_for_cardinality(n_vars)
    out: list[int] = []
    for r in role_perm:
        ri = int(r)
        if ri < 0 or ri >= n_vars:
            raise ValueError(f"role_perm entry {ri} out of range [0, {n_vars - 1}]")
        writer.write_bits(ri, bits)
        out.append(ri)
    return tuple(out)


def _decode_role_perm(n_vars: int, reader: BitReader) -> tuple[int, ...]:
    bits = bits_for_cardinality(n_vars)
    out: list[int] = []
    for _ in range(n_vars):
        ri = reader.read_bits(bits)
        if ri >= n_vars:
            raise ValueError(f"Malformed role_perm entry {ri} >= n_vars {n_vars}")
        out.append(ri)
    return tuple(out)


def _prior_template_index(spec: dict[str, Any], prior_templates: tuple[Any, ...]) -> int:
    tid = spec.get("template_id")
    version = spec.get("template_version")
    if "template_index" in spec:
        index = int(spec["template_index"])
        if index < 0 or index >= len(prior_templates):
            raise ValueError(f"template_index {index} out of range for prior package")
        template = prior_templates[index]
        if ((tid is not None and template.template_id != tid)
                or (version is not None and int(template.version) != int(version))):
            raise ValueError("Prior template_index disagrees with template identity")
        return index
    matches = [
        idx for idx, template in enumerate(prior_templates)
        if template.template_id == tid and (version is None or int(template.version) == int(version))
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one prior template for ({tid!r}, {version!r}), found {len(matches)}")
    return matches[0]


def _encode_operator_body(
    spec: dict[str, Any],
    n_vars: int,
    max_ast_depth: int,
    prior_templates: tuple[Any, ...],
    writer: BitWriter,
) -> None:
    """Encode either a prior-library template reference (bit 0) or fresh grammar AST (bit 1) + rho + params."""
    source = str(spec.get("source", "fresh"))
    if source == "prior":
        if not prior_templates:
            raise ValueError("Cannot encode source='prior' when prior_pkg has no templates")
        writer.write_bit(0)
        t_idx = _prior_template_index(spec, prior_templates)
        t_bits = bits_for_cardinality(len(prior_templates))
        writer.write_bits(t_idx, t_bits)
        tpl = prior_templates[t_idx]
        role_perm = spec.get("role_perm", tuple(range(n_vars)))
        _encode_role_perm(role_perm, n_vars, writer)
        _encode_rho_index(_resolve_rho_index(spec), writer)
        params = list(spec.get("params", ()))
        n_expected = len(tpl.parameter_names)
        if len(params) != n_expected:
            raise ValueError(
                f"Prior template {tpl.template_id!r} expects {n_expected} params, got {len(params)}"
            )
        for p_name, p_val in zip(tpl.parameter_names, params):
            b = tpl.parameter_bounds.get(p_name, PARAM_DEFAULT_BOX)
            _encode_model_scalar(float(p_val), b, PARAM_GRID_STEP, writer)
    elif source == "fresh":
        writer.write_bit(1)
        _encode_role_perm(spec.get("role_perm", tuple(range(n_vars))), n_vars, writer)
        params = list(spec.get("params", ()))
        n_params = int(spec.get("n_params", len(params)))
        if len(params) != n_params:
            raise ValueError(f"Fresh operator n_params={n_params} != len(params)={len(params)}")
        encode_nonneg_gamma(n_params, writer)
        encode_ast(spec["body_ast"], max_ast_depth, n_vars, n_params, writer)
        _encode_rho_index(_resolve_rho_index(spec), writer)
        for p_val in params:
            _encode_model_scalar(float(p_val), PARAM_DEFAULT_BOX, PARAM_GRID_STEP, writer)
    else:
        raise ValueError(f"Operator source must be 'prior' or 'fresh', got {source!r}")


def _decode_operator_body(
    n_vars: int,
    max_ast_depth: int,
    prior_templates: tuple[Any, ...],
    reader: BitReader,
) -> dict[str, Any]:
    source_bit = reader.read_bit()
    if source_bit == 0:
        if not prior_templates:
            raise ValueError("Malformed stream: references prior template with empty prior_pkg")
        t_bits = bits_for_cardinality(len(prior_templates))
        t_idx = reader.read_bits(t_bits)
        if t_idx >= len(prior_templates):
            raise ValueError(
                f"Malformed prior template index {t_idx} >= {len(prior_templates)}"
            )
        tpl = prior_templates[t_idx]
        role_perm = _decode_role_perm(n_vars, reader)
        rho_index = _decode_rho_index(reader)
        params: list[float] = []
        for p_name in tpl.parameter_names:
            b = tpl.parameter_bounds.get(p_name, PARAM_DEFAULT_BOX)
            params.append(_decode_model_scalar(b, PARAM_GRID_STEP, reader))
        return {
            "source": "prior",
            "template_index": t_idx,
            "template_id": tpl.template_id,
            "template_version": int(tpl.version),
            "role_perm": role_perm,
            "rho_index": rho_index,
            "rho": RHO_GRID[rho_index],
            "params": tuple(params),
        }
    else:
        role_perm = _decode_role_perm(n_vars, reader)
        n_params = decode_nonneg_gamma(reader)
        if n_params > 64:
            raise ValueError(f"Malformed n_params {n_params}")
        body_ast = decode_ast(max_ast_depth, n_vars, n_params, reader)
        rho_index = _decode_rho_index(reader)
        params = [_decode_model_scalar(PARAM_DEFAULT_BOX, PARAM_GRID_STEP, reader) for _ in range(n_params)]
        return {
            "source": "fresh",
            "n_params": n_params,
            "body_ast": body_ast,
            "role_perm": role_perm,
            "rho_index": rho_index,
            "rho": RHO_GRID[rho_index],
            "params": tuple(params),
        }


def _shared_parameter_bounds(spec: dict[str, Any], prior_templates: tuple[Any, ...]) -> tuple[Any, ...]:
    if spec.get("source", "fresh") == "prior":
        template = prior_templates[_prior_template_index(spec, prior_templates)]
        return tuple(template.parameter_bounds.get(name, PARAM_DEFAULT_BOX) for name in template.parameter_names)
    return (PARAM_DEFAULT_BOX,) * len(spec.get("params", ()))


def encode_model_state_bits(
    canonical_ir: dict[str, Any],
    prior_pkg: PriorHeritagePackage | None,
    writer: BitWriter,
) -> int:
    """Encode complete active model state `H` given side information `prior_pkg` into `writer`.

    Strictly prefix-free: two back-to-back calls into the same `BitWriter` can be decoded
    unambiguously with zero external length framing. Semantically equivalent Tree and Flat
    shared models produce identical bitstreams and exact bit lengths.
    """
    start_bits = writer.bit_length
    n_vars = int(canonical_ir.get("n_vars", 2))
    max_ast_depth = int(canonical_ir.get("max_ast_depth", GRAMMAR_MAX_FRAGMENT_DEPTH))
    if n_vars < 1:
        raise ValueError(f"n_vars must be >= 1, got {n_vars}")
    if max_ast_depth < 0:
        raise ValueError(f"max_ast_depth must be >= 0, got {max_ast_depth}")

    prior_templates = _sorted_prior_templates(prior_pkg)

    raw_shared = list(canonical_ir.get("shared_defs", ()))
    n_shared = len(raw_shared)
    id_to_index: dict[str, int] = {}
    shared_bodies = []
    for index, definition in enumerate(raw_shared):
        if definition.get("id") is not None:
            shared_id = str(definition["id"])
            if shared_id in id_to_index:
                raise ValueError(f"Duplicate shared_id {shared_id!r}")
            id_to_index[shared_id] = index
        body = BitWriter()
        _encode_operator_body(definition, n_vars, max_ast_depth, prior_templates, body)
        shared_bodies.append(body)

    # Within a domain the last matching branch wins, so retain its authored precedence.
    sorted_bindings = sorted(
        (dict(binding) for binding in canonical_ir.get("domain_bindings", ())),
        key=lambda binding: int(binding["domain_index"]),
    )
    first_reference: dict[int, int] = {}
    for position, binding in enumerate(sorted_bindings):
        if binding.get("kind", "direct") != "shared_ref":
            continue
        if binding.get("shared_id") is not None:
            shared_index = id_to_index.get(str(binding["shared_id"]), -1)
        else:
            shared_index = int(binding.get("shared_index", -1))
        if not 0 <= shared_index < n_shared:
            raise ValueError("Binding references an unknown shared definition")
        binding["shared_index"] = shared_index
        first_reference.setdefault(shared_index, position)

    # Encoded bytes distinguish every executed state. Equal bodies are interchangeable,
    # and first use fixes their reference indices without depending on definition order.
    sorted_shared_indices = sorted(
        range(n_shared),
        key=lambda index: (shared_bodies[index].to_bitstring(), first_reference.get(index, len(sorted_bindings))),
    )
    canonical_index = {index: position for position, index in enumerate(sorted_shared_indices)}
    encode_gamma(n_vars, writer)
    encode_nonneg_gamma(max_ast_depth, writer)
    encode_nonneg_gamma(n_shared, writer)
    for index in sorted_shared_indices:
        writer.append(shared_bodies[index])

    encode_nonneg_gamma(len(sorted_bindings), writer)

    shared_ptr_bits = bits_for_cardinality(max(1, n_shared))
    for b in sorted_bindings:
        encode_nonneg_gamma(int(b["domain_index"]), writer)
        _encode_guards(b.get("guards", ()), n_vars, writer)
        kind = str(b.get("kind", "direct"))
        if kind == "shared_ref":
            writer.write_bit(0)
            shared_index = b["shared_index"]
            writer.write_bits(canonical_index[shared_index], shared_ptr_bits)
            _encode_role_perm(b.get("role_perm", tuple(range(n_vars))), n_vars, writer)
            _encode_rho_index(_resolve_rho_index(b), writer)
            gauge = b.get("gauge_params")
            writer.write_bit(int(gauge is not None))
            if gauge is not None:
                if len(gauge) != 3:
                    raise ValueError("gauge_params must contain (loc_s, loc_a, loc_c)")
                writer.write_bits(_GAUGE_KINDS.index(b.get("gauge_kind", "positive")), 2)
                for value in gauge:
                    _encode_model_scalar(float(value), PARAM_DEFAULT_BOX, PARAM_GRID_STEP, writer)
            shared_bounds = _shared_parameter_bounds(raw_shared[shared_index], prior_templates)
            overrides = sorted((int(index), float(value)) for index, value in b.get("shared_param_overrides", ()))
            override_indices = {index for index, _ in overrides}
            if len(override_indices) != len(overrides) or any(not 0 <= i < len(shared_bounds) for i in override_indices):
                raise ValueError("Invalid shared parameter override indices")
            encode_nonneg_gamma(len(overrides), writer)
            for index, value in overrides:
                writer.write_bits(index, bits_for_cardinality(len(shared_bounds)))
                _encode_model_scalar(value, shared_bounds[index], PARAM_GRID_STEP, writer)
            local_params = tuple(b.get("local_params", ()))
            local_ast = b.get("local_ast")
            encode_nonneg_gamma(len(local_params), writer)
            for value in local_params:
                _encode_model_scalar(float(value), PARAM_DEFAULT_BOX, PARAM_GRID_STEP, writer)
            writer.write_bit(int(local_ast is not None))
            if local_ast is not None:
                encode_ast(local_ast, max_ast_depth, n_vars, len(local_params), writer)
                if gauge is not None:
                    writer.write_bit(int(bool(b.get("offset_after_residual", False))))
        elif kind == "direct":
            writer.write_bit(1)
            _encode_operator_body(b, n_vars, max_ast_depth, prior_templates, writer)
        else:
            raise ValueError(f"Binding kind must be 'shared_ref' or 'direct', got {kind!r}")

    return writer.bit_length - start_bits


def decode_model_state_bits(
    reader: BitReader,
    prior_pkg: PriorHeritagePackage | None = None,
) -> dict[str, Any]:
    """Decode one complete active model state from `reader` (stops at exact prefix boundary)."""
    prior_templates = _sorted_prior_templates(prior_pkg)
    n_vars = decode_gamma(reader)
    if n_vars < 1 or n_vars > 64:
        raise ValueError(f"Malformed n_vars {n_vars}")
    max_ast_depth = decode_nonneg_gamma(reader)
    if max_ast_depth > 16:
        raise ValueError(f"Malformed max_ast_depth {max_ast_depth}")
    n_shared = decode_nonneg_gamma(reader)
    if n_shared > 256:
        raise ValueError(f"Malformed n_shared {n_shared}")

    shared_defs = [
        _decode_operator_body(n_vars, max_ast_depth, prior_templates, reader)
        for _ in range(n_shared)
    ]

    n_bindings = decode_nonneg_gamma(reader)
    if n_bindings > 512:
        raise ValueError(f"Malformed n_bindings {n_bindings}")

    shared_ptr_bits = bits_for_cardinality(max(1, n_shared))
    domain_bindings: list[dict[str, Any]] = []
    for _ in range(n_bindings):
        domain_index = decode_nonneg_gamma(reader)
        guards = _decode_guards(n_vars, reader)
        kind_bit = reader.read_bit()
        if kind_bit == 0:
            if n_shared == 0:
                raise ValueError("Malformed binding: shared_ref when n_shared == 0")
            s_idx = reader.read_bits(shared_ptr_bits)
            if s_idx >= n_shared:
                raise ValueError(f"Malformed shared_index {s_idx} >= n_shared {n_shared}")
            role_perm = _decode_role_perm(n_vars, reader)
            rho_index = _decode_rho_index(reader)
            gauge_kind = None
            gauge_params = None
            if reader.read_bit():
                gauge_code = reader.read_bits(2)
                if gauge_code >= len(_GAUGE_KINDS):
                    raise ValueError(f"Malformed gauge kind {gauge_code}")
                gauge_kind = _GAUGE_KINDS[gauge_code]
                gauge_params = tuple(
                    _decode_model_scalar(PARAM_DEFAULT_BOX, PARAM_GRID_STEP, reader) for _ in range(3)
                )
            shared_bounds = _shared_parameter_bounds(shared_defs[s_idx], prior_templates)
            override_count = decode_nonneg_gamma(reader)
            if override_count > len(shared_bounds):
                raise ValueError(f"Malformed shared parameter override count {override_count}")
            overrides = []
            for _ in range(override_count):
                index = reader.read_bits(bits_for_cardinality(len(shared_bounds)))
                if index >= len(shared_bounds) or (overrides and index <= overrides[-1][0]):
                    raise ValueError(f"Malformed shared parameter override index {index}")
                overrides.append((index, _decode_model_scalar(shared_bounds[index], PARAM_GRID_STEP, reader)))
            n_lp = decode_nonneg_gamma(reader)
            if n_lp > 64:
                raise ValueError(f"Malformed n_local_params {n_lp}")
            local_params = tuple(_decode_model_scalar(PARAM_DEFAULT_BOX, PARAM_GRID_STEP, reader) for _ in range(n_lp))
            local_ast = decode_ast(max_ast_depth, n_vars, n_lp, reader) if reader.read_bit() else None
            offset_after_residual = bool(reader.read_bit()) if local_ast is not None and gauge_params is not None else False
            domain_bindings.append(
                {
                    "domain_index": domain_index,
                    "guards": guards,
                    "kind": "shared_ref",
                    "shared_index": s_idx,
                    "role_perm": role_perm,
                    "rho_index": rho_index,
                    "rho": RHO_GRID[rho_index],
                    "gauge_kind": gauge_kind,
                    "gauge_params": gauge_params,
                    "shared_param_overrides": tuple(overrides),
                    "local_params": local_params,
                    "local_ast": local_ast,
                    "offset_after_residual": offset_after_residual,
                }
            )
        else:
            op_body = _decode_operator_body(n_vars, max_ast_depth, prior_templates, reader)
            entry = {
                "domain_index": domain_index,
                "guards": guards,
                "kind": "direct",
                **op_body,
            }
            domain_bindings.append(entry)

    return {
        "n_vars": n_vars,
        "max_ast_depth": max_ast_depth,
        "shared_defs": shared_defs,
        "domain_bindings": domain_bindings,
    }


def encode_model_state(
    canonical_ir: dict[str, Any],
    prior_pkg: PriorHeritagePackage | None = None,
) -> bytes:
    """Encode complete active model state `H` into byte-aligned prefix-free bytes."""
    writer = BitWriter()
    encode_model_state_bits(canonical_ir, prior_pkg, writer)
    return writer.to_bytes()


def decode_model_state(
    data: bytes,
    prior_pkg: PriorHeritagePackage | None = None,
) -> dict[str, Any]:
    """Decode a single byte-encoded model state, rejecting malformed padding or trailing bytes."""
    if not data:
        raise ValueError("Cannot decode empty bytes")
    reader = BitReader(data)
    result = decode_model_state_bits(reader, prior_pkg)
    reader.assert_eof_aligned()
    return result


def decode_concatenated_models(
    data: bytes,
    prior_pkg: PriorHeritagePackage | None = None,
) -> list[dict[str, Any]]:
    """Decode one or more byte-concatenated encoded model states (`b1 + b2 + ...`)."""
    if not data:
        raise ValueError("Cannot decode empty concatenated bytes")
    reader = BitReader(data)
    models: list[dict[str, Any]] = []
    while reader.remaining > 0:
        models.append(decode_model_state_bits(reader, prior_pkg))
        reader.align_to_byte()
    return models


def model_code_length_bits(
    canonical_ir: dict[str, Any],
    prior_pkg: PriorHeritagePackage | None = None,
) -> int:
    """Exact prefix-code length L_pf(H | I) in bits (always matches encode_model_state_bits)."""
    writer = BitWriter()
    return encode_model_state_bits(canonical_ir, prior_pkg, writer)


# =====================================================================
# 4. R2-P1-01 Exact Huber CDF Bin Likelihood (Log-Space Tail Stability)
# =====================================================================

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)
_LN2 = math.log(2.0)


def huber_normalizer(delta: float = HUBER_DELTA) -> float:
    """Exact Huber density normalizing constant Z_delta."""
    if delta <= 0.0:
        raise ValueError(f"Huber delta must be > 0, got {delta}")
    phi_delta = 0.5 * (1.0 + math.erf(delta / _SQRT_2))
    return _SQRT_2PI * (2.0 * phi_delta - 1.0) + (2.0 * math.exp(-0.5 * delta * delta)) / delta


def huber_cdf(z: float | np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray | float:
    """Exact CDF F_delta(z) of the standard Huber density p_delta(t) = exp(-h_delta(t)) / Z_delta."""
    scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    z_norm = huber_normalizer(delta)
    p_tail = math.exp(-0.5 * delta * delta) / (delta * z_norm)
    phi_neg_delta = 0.5 * (1.0 + math.erf(-delta / _SQRT_2))

    out = np.empty_like(z_arr, dtype=np.float64)
    left = z_arr < -delta
    right = z_arr > delta
    mid = ~(left | right)

    if np.any(left):
        # F_delta(z) = exp(delta*z + 0.5*delta^2) / (delta * Z_delta)
        log_f = delta * z_arr[left] + 0.5 * delta * delta - math.log(delta * z_norm)
        out[left] = np.exp(log_f)
    if np.any(mid):
        phi_z = 0.5 * (1.0 + erf(z_arr[mid] / _SQRT_2))
        out[mid] = p_tail + (_SQRT_2PI / z_norm) * (phi_z - phi_neg_delta)
    if np.any(right):
        log_sf = -delta * z_arr[right] + 0.5 * delta * delta - math.log(delta * z_norm)
        out[right] = -np.expm1(log_sf)

    out = np.clip(out, 0.0, 1.0)
    return float(out[0]) if scalar else out


def _log_expm1_neg(diff_pos: float) -> float:
    """Compute log(1 - exp(-d)) stably for d > 0."""
    if diff_pos <= 0.0:
        return -math.inf
    if diff_pos < 0.6931471805599453:  # log(2)
        return math.log(-math.expm1(-diff_pos))
    return math.log1p(-math.exp(-diff_pos))


def _log_huber_segment_prob(a: float, b: float, delta: float, z_norm: float) -> float:
    """Exact log P_delta(a <= Z <= b) when [a, b] lies strictly inside one Huber piece."""
    if b <= a:
        return -math.inf
    log_dz = math.log(delta * z_norm)
    if b <= -delta:
        # Left exponential tail
        return delta * b + 0.5 * delta * delta - log_dz + _log_expm1_neg(delta * (b - a))
    if a >= delta:
        # Right exponential tail (symmetric to [-b, -a])
        return -delta * a + 0.5 * delta * delta - log_dz + _log_expm1_neg(delta * (b - a))
    # Central Gaussian region: -delta <= a < b <= delta
    log_scale = math.log(_SQRT_2PI / z_norm)
    if b <= 0.0:
        la = float(log_ndtr(a))
        lb = float(log_ndtr(b))
        return log_scale + lb + _log_expm1_neg(lb - la)
    if a >= 0.0:
        # Phi(b) - Phi(a) = Phi(-a) - Phi(-b)
        la = float(log_ndtr(-a))
        lb = float(log_ndtr(-b))
        return log_scale + la + _log_expm1_neg(la - lb)
    # Straddles 0: a < 0 < b -> erf difference has zero cancellation around 0
    diff_phi = 0.5 * (math.erf(b / _SQRT_2) - math.erf(a / _SQRT_2))
    return log_scale + math.log(max(diff_phi, 1e-300))


def _fixed_floor_bin_midpoints(y_obs: np.ndarray, bin_width: float) -> np.ndarray:
    """Return centers of the fixed bins [k * bin_width, (k + 1) * bin_width]."""
    with np.errstate(over="ignore", invalid="ignore"):
        k_idx = np.floor(y_obs / bin_width)
        midpoints = (k_idx + 0.5) * bin_width
    # If the quotient or midpoint overflows, the bin is narrower than the
    # observation's ULP. Its floating-point center is then the observation.
    return np.where(np.isfinite(midpoints), midpoints, y_obs)


def huber_bin_log_prob_nats(
    y_obs: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    s_o: float,
    delta: float = HUBER_DELTA,
    bin_width: float = DATA_BIN_WIDTH,
) -> np.ndarray:
    """Exact per-sample log probability in nats in the fixed-floor measurement partition."""
    if s_o <= 0.0 or not math.isfinite(s_o):
        raise ValueError(f"Scale s_o must be finite and > 0, got {s_o}")
    if bin_width <= 0.0 or not math.isfinite(bin_width):
        raise ValueError(f"bin_width must be finite and > 0, got {bin_width}")
    yo = np.atleast_1d(np.asarray(y_obs, dtype=np.float64))
    yp = np.atleast_1d(np.asarray(y_pred, dtype=np.float64))
    if yo.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_obs {yo.shape} vs y_pred {yp.shape}")

    z_norm = huber_normalizer(delta)
    y_bin_mid = _fixed_floor_bin_midpoints(yo, bin_width)
    with np.errstate(over="ignore", invalid="ignore"):
        z_mid = (y_bin_mid - yp) / s_o
    dz = 0.5 * bin_width / s_o
    scaled_half_width = delta * dz
    scaled_span = 2.0 * scaled_half_width
    # Even when the span underflows, its logarithm can still be represented.
    log_tail_interval = (
        _log_expm1_neg(scaled_span) if scaled_span > 0.0
        else math.log(delta) + math.log(bin_width) - math.log(s_o)
    )
    tail_constant = 0.5 * delta * delta - math.log(delta * z_norm) + log_tail_interval

    log_probs = np.empty(yo.shape[0], dtype=np.float64)
    for i, mid in enumerate(z_mid):
        if not math.isfinite(mid):
            log_probs[i] = -math.inf
            continue
        magnitude = abs(float(mid))
        tail_start = magnitude - dz
        if tail_start >= delta:
            # Keep the interval width separate from its location in the exponential tail.
            location = delta * magnitude
            if math.isfinite(location):
                log_probs[i] = -location + (scaled_half_width + tail_constant)
            else:
                log_probs[i] = -delta * tail_start + tail_constant
            continue
        a = float(mid) - dz
        b = float(mid) + dz
        # Split [a, b] at knots -delta and +delta if straddling
        knots = [a]
        if a < -delta < b:
            knots.append(-delta)
        if a < delta < b:
            knots.append(delta)
        knots.append(b)
        acc = -math.inf
        for m in range(len(knots) - 1):
            lp = _log_huber_segment_prob(knots[m], knots[m + 1], delta, z_norm)
            if acc == -math.inf:
                acc = lp
            elif lp != -math.inf:
                hi_v = acc if acc >= lp else lp
                lo_v = lp if acc >= lp else acc
                acc = hi_v + math.log1p(math.exp(lo_v - hi_v))
        log_probs[i] = acc
    return log_probs


def huber_bin_nll_bits(
    y_obs: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    s_o: float,
    delta: float = HUBER_DELTA,
    bin_width: float = DATA_BIN_WIDTH,
) -> float:
    """Exact discrete Huber bin negative log-likelihood in bits: -sum_i log2 P_delta(B_{k_i} | x_i, theta)."""
    lp_nats = huber_bin_log_prob_nats(y_obs, y_pred, s_o, delta=delta, bin_width=bin_width)
    return float(-np.sum(lp_nats) / _LN2)


def gaussian_mixture_bin_nll_bits(
    y_obs: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
    s_o: float,
    *,
    pi: float = 0.12,
    k_scale: float = 8.0,
    bin_width: float = DATA_BIN_WIDTH,
) -> float:
    """Two-component Gaussian-mixture bin NLL on the same fixed partition as Huber."""
    if s_o <= 0.0 or not math.isfinite(s_o):
        raise ValueError(f"Scale s_o must be finite and > 0, got {s_o}")
    if bin_width <= 0.0 or not math.isfinite(bin_width):
        raise ValueError(f"bin_width must be finite and > 0, got {bin_width}")
    yo = np.atleast_1d(np.asarray(y_obs, dtype=np.float64))
    yp = np.atleast_1d(np.asarray(y_pred, dtype=np.float64))
    if yo.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_obs {yo.shape} vs y_pred {yp.shape}")
    y_bin_mid = _fixed_floor_bin_midpoints(yo, bin_width)

    def _gauss_bin_logp(scale: float) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            z_mid = (y_bin_mid - yp) / scale
        dz = 0.5 * bin_width / scale
        log_width = math.log(bin_width) - math.log(scale)
        midpoint_limit = math.sqrt(np.finfo(np.float64).eps)
        log_density_normalizer = math.log(_SQRT_2PI)
        res = np.empty(yo.shape[0], dtype=np.float64)
        for i, mid in enumerate(z_mid):
            magnitude = abs(float(mid))
            if not math.isfinite(magnitude):
                res[i] = -math.inf
                continue
            if dz * max(1.0, magnitude) <= midpoint_limit:
                # The midpoint error is second order in normalized width,
                # already below machine precision before CDF gaps cancel.
                res[i] = -0.5 * magnitude * magnitude - log_density_normalizer + log_width
                continue
            a, b = magnitude - dz, magnitude + dz
            if a >= 0.0:
                # Gaussian survival S(a) = exp(-a*a/2) * erfcx(a/sqrt(2)) / 2.
                # Keep b*b-a*a factored in terms of the midpoint and width,
                # even when the rounded endpoints themselves coincide.
                log_tail = -0.5 * a * a
                if not math.isfinite(log_tail):
                    res[i] = -math.inf
                    continue
                log_erfcx_a = math.log(float(erfcx(a / _SQRT_2)))
                log_erfcx_b = math.log(float(erfcx(b / _SQRT_2))) if math.isfinite(b) else -math.inf
                gap = 2.0 * dz * magnitude + (log_erfcx_a - log_erfcx_b)
                log_mass = log_tail + log_erfcx_a - _LN2 + _log_expm1_neg(gap)
            else:
                mass = 0.5 * (math.erf(b / _SQRT_2) - math.erf(a / _SQRT_2))
                log_mass = math.log(mass) if mass > 0.0 else -math.inf
            res[i] = log_mass
        return res

    lp1 = math.log(1.0 - pi) + _gauss_bin_logp(s_o)
    lp2 = math.log(pi) + _gauss_bin_logp(k_scale * s_o)
    lpmix = np.logaddexp(lp1, lp2)
    return float(-np.sum(lpmix) / _LN2)


# =====================================================================
# 5. R2-P1-02 Exact Negative Log-Posterior Hessian Laplace & Shared Fitter
# =====================================================================


@dataclass
class U5FitResult:
    """Structured result from `u5_robust_fit` guaranteeing decode-based execution."""

    params_decoded: dict[str, float]
    params_vec_decoded: tuple[float, ...]
    params_raw: dict[str, float]
    nll_bits_decoded: float
    nll_nats_raw: float
    nfev: int
    success: bool
    budget_exhausted: bool
    rho: float
    posterior_prec_sqrt: np.ndarray | None = None


@dataclass
class EmpiricalBayesRhoResult:
    """Result of R2-P1-02 Laplace marginal evidence selection over RHO_GRID."""

    selected_rho: float
    rho_index: int
    params_decoded: dict[str, float]
    params_vec_decoded: tuple[float, ...]
    nll_bits_decoded: float
    laplace_valid: bool
    fallback_reason: str | None
    log_evidences: dict[float, float | None]
    diagnostics: dict[float, dict[str, Any]]
    posterior_prec_sqrt: np.ndarray | None = None
    fit_success: bool = False


def _build_prior_precision_and_mean(
    d: int,
    rho: float,
    prior_mean: Sequence[float] | np.ndarray | None,
    prior_prec_sqrt: np.ndarray | None,
    sigma0: float = BASELINE_PRIOR_SIGMA0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct exact normalized Gaussian prior p_rho(theta) over ALL `d` free coordinates.

    p_rho(theta) proportional to p_0(theta) * exp(-0.5 * rho * ||R_C (theta - mu_C)||^2),
    with proper baseline p_0(theta) = N(0, sigma0^2 I_d).
    Returns (Lambda_rho, m_rho, log_norm_const) where:
      log p_rho(theta) = -0.5 * (theta - m_rho)^T Lambda_rho (theta - m_rho) + log_norm_const.
    """
    lam0 = (1.0 / (sigma0 * sigma0)) * np.eye(d, dtype=np.float64)
    if rho <= 0.0 or prior_mean is None or prior_prec_sqrt is None:
        log_det = -2.0 * d * math.log(sigma0)
        log_norm = 0.5 * log_det - 0.5 * d * math.log(2.0 * math.pi)
        return lam0, np.zeros(d, dtype=np.float64), log_norm

    mu_raw = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
    r_raw = np.asarray(prior_prec_sqrt, dtype=np.float64)
    if r_raw.ndim == 1:
        r_raw = np.diag(r_raw)
    k_src = mu_raw.shape[0]
    if r_raw.shape[1] != k_src:
        raise ValueError(f"prior_prec_sqrt shape {r_raw.shape} incompatible with prior_mean len {k_src}")
    if k_src > d:
        raise ValueError(f"prior_mean dimension {k_src} exceeds free parameter dimension {d}")

    lam_src = np.zeros((d, d), dtype=np.float64)
    lam_src[:k_src, :k_src] = r_raw.T @ r_raw
    mu_pad = np.zeros(d, dtype=np.float64)
    mu_pad[:k_src] = mu_raw

    lam_rho = lam0 + float(rho) * lam_src
    lam_rho = 0.5 * (lam_rho + lam_rho.T)
    rhs = float(rho) * (lam_src @ mu_pad)
    m_rho = np.linalg.solve(lam_rho, rhs)
    sign, log_det = np.linalg.slogdet(lam_rho)
    if sign <= 0:
        raise ValueError("Non-PD precision matrix in prior construction")
    log_norm = 0.5 * float(log_det) - 0.5 * d * math.log(2.0 * math.pi)
    return lam_rho, m_rho, log_norm


def _neg_log_prior_nats(
    theta: np.ndarray,
    lam_rho: np.ndarray,
    m_rho: np.ndarray,
    log_norm: float,
) -> float:
    diff = theta - m_rho
    return float(0.5 * (diff @ (lam_rho @ diff)) - log_norm)


def _central_diff_hessian(
    fn: Callable[[np.ndarray], float],
    theta: np.ndarray,
    bounds_list: list[tuple[float, float]],
    base_step: float = 1e-4,
    *,
    ledger: U5ResourceLedger | None = None,
) -> np.ndarray:
    """Exact central-finite-difference Hessian of `fn` at interior point `theta`."""
    d = theta.shape[0]
    h = np.empty(d, dtype=np.float64)
    for j in range(d):
        lo, hi = bounds_list[j]
        margin = min(theta[j] - lo, hi - theta[j])
        h[j] = min(base_step, max(1e-7, 0.25 * margin))

    def _evaluate(point: np.ndarray) -> float:
        if ledger is not None:
            ledger.auxiliary_eval_count += 1
        return float(fn(point))

    f0 = _evaluate(theta)
    hess = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        ej = np.zeros(d, dtype=np.float64)
        ej[j] = h[j]
        fp = _evaluate(theta + ej)
        fm = _evaluate(theta - ej)
        hess[j, j] = ((fp - f0) + (fm - f0)) / (h[j] * h[j])
        for k in range(j + 1, d):
            ek = np.zeros(d, dtype=np.float64)
            ek[k] = h[k]
            fpp = _evaluate(theta + ej + ek)
            fpm = _evaluate(theta + ej - ek)
            fmp = _evaluate(theta - ej + ek)
            fmm = _evaluate(theta - ej - ek)
            val = ((fpp - fpm) - (fmp - fmm)) / (4.0 * h[j] * h[k])
            hess[j, k] = val
            hess[k, j] = val
    return 0.5 * (hess + hess.T)


def u5_robust_fit(
    eval_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    s_o: float,
    param_names: Sequence[str],
    bounds: dict[str, tuple[float, float]],
    init_params: dict[str, float] | Sequence[float] | None = None,
    prior_mean: Sequence[float] | np.ndarray | None = None,
    prior_prec_sqrt: np.ndarray | None = None,
    rho: float = 0.0,
    ledger: U5ResourceLedger | None = None,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    is_refit: bool = False,
    *,
    bin_width: float = DATA_BIN_WIDTH,
    delta: float = HUBER_DELTA,
    sigma0: float = BASELINE_PRIOR_SIGMA0,
) -> U5FitResult:
    """Shared robust MAP fitter used identically by Tree and Flat arms.

    Minimizes exact Huber bin NLL (nats) + negative log prior (with proper baseline p_0),
    counts every solve & nfev in `ledger`, enforces hard budget caps, and ALWAYS returns
    decode-based quantized parameters `theta_tilde = Decode(Encode(theta_hat))`.
    """
    names = tuple(param_names)
    d = len(names)
    x_arr = np.asarray(x_mat, dtype=np.float64)
    y_arr = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    bounds_dict = {name: tuple(bounds.get(name, PARAM_DEFAULT_BOX)) for name in names}
    bounds_list = [bounds_dict[name] for name in names]

    if d == 0:
        if ledger is not None:
            ledger.auxiliary_eval_count += 1
        yp = np.asarray(eval_fn(x_arr, {}), dtype=np.float64).reshape(-1)
        nll_bits = huber_bin_nll_bits(y_arr, yp, s_o, delta=delta, bin_width=bin_width)
        return U5FitResult(
            params_decoded={},
            params_vec_decoded=(),
            params_raw={},
            nll_bits_decoded=nll_bits,
            nll_nats_raw=nll_bits * _LN2,
            nfev=0,
            success=True,
            budget_exhausted=False,
            rho=float(rho),
            posterior_prec_sqrt=None,
        )

    # Initial vector
    x0 = np.empty(d, dtype=np.float64)
    if init_params is None:
        if prior_mean is not None and rho > 0.0:
            pm = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
            for j, (lo, hi) in enumerate(bounds_list):
                v = float(pm[j]) if j < pm.shape[0] else 0.5 * (lo + hi)
                x0[j] = min(max(v, lo), hi)
        else:
            for j, (lo, hi) in enumerate(bounds_list):
                x0[j] = 0.0 if (lo <= 0.0 <= hi) else 0.5 * (lo + hi)
    elif isinstance(init_params, dict):
        for j, name in enumerate(names):
            lo, hi = bounds_list[j]
            v = float(init_params.get(name, 0.0 if lo <= 0.0 <= hi else 0.5 * (lo + hi)))
            x0[j] = min(max(v, lo), hi)
    else:
        for j, (lo, hi) in enumerate(bounds_list):
            x0[j] = min(max(float(init_params[j]), lo), hi)

    # Hard budget check BEFORE solving
    if ledger is not None:
        if ledger.solve_count >= budget.max_solves_per_event or (
            is_refit and ledger.refit_count >= budget.max_refits_per_event
        ):
            raw_d = {name: float(x0[j]) for j, name in enumerate(names)}
            dec_d = quantize_and_decode_params(raw_d, bounds_dict, step=PARAM_GRID_STEP)
            assert isinstance(dec_d, dict)
            return U5FitResult(
                params_decoded=dec_d,
                params_vec_decoded=tuple(dec_d[name] for name in names),
                params_raw=raw_d,
                nll_bits_decoded=math.inf,
                nll_nats_raw=math.inf,
                nfev=0,
                success=False,
                budget_exhausted=True,
                rho=float(rho),
                posterior_prec_sqrt=None,
            )

    lam_rho, m_rho, log_norm = _build_prior_precision_and_mean(
        d, float(rho), prior_mean, prior_prec_sqrt, sigma0=sigma0
    )

    class ObjectiveBudgetExhausted(Exception):
        pass

    nfev_used = 0
    best_theta = x0
    best_value = math.inf
    init_value = math.inf

    def _objective(theta_vec: np.ndarray) -> float:
        nonlocal nfev_used, best_theta, best_value, init_value
        if nfev_used >= budget.max_nfev_per_solve:
            raise ObjectiveBudgetExhausted
        nfev_used += 1
        p_dict = {name: float(theta_vec[j]) for j, name in enumerate(names)}
        try:
            yp = np.asarray(eval_fn(x_arr, p_dict), dtype=np.float64).reshape(-1)
        except Exception:
            return 1e12
        if not np.all(np.isfinite(yp)):
            return 1e12
        nll_nats = float(-np.sum(huber_bin_log_prob_nats(y_arr, yp, s_o, delta=delta, bin_width=bin_width)))
        prior_pen = _neg_log_prior_nats(theta_vec, lam_rho, m_rho, log_norm)
        val = nll_nats + prior_pen
        if nfev_used == 1 and math.isfinite(val):
            init_value = val
        if val < best_value:
            best_theta = theta_vec.copy()
            best_value = val
        return val if math.isfinite(val) else 1e12

    t0 = time.perf_counter()
    try:
        res = minimize(
            _objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds_list,
            options={
                "maxfun": budget.max_nfev_per_solve,
                "maxiter": budget.max_nfev_per_solve,
                "ftol": 1e-6,
                "gtol": 1e-3,
            },
        )
    except ObjectiveBudgetExhausted:
        res = None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if ledger is not None:
        ledger.record_solve(nfev=nfev_used, is_refit=is_refit, cpu_ms=elapsed_ms)

    success = res is not None and bool(res.success) and math.isfinite(best_value)
    exhausted = res is None or (not success and nfev_used >= budget.max_nfev_per_solve)
    usable_partial = (
        exhausted
        and nfev_used > d + 1
        and math.isfinite(best_value)
        and best_value < 1e12
        and math.isfinite(init_value)
        and best_value < init_value - 1e-3
    )
    theta_hat = np.clip(
        np.asarray(best_theta if (res is None or not success) else res.x, dtype=np.float64),
        [b[0] for b in bounds_list],
        [b[1] for b in bounds_list],
    )
    raw_dict = {name: float(theta_hat[j]) for j, name in enumerate(names)}
    decoded_dict = quantize_and_decode_params(raw_dict, bounds_dict, step=PARAM_GRID_STEP)
    assert isinstance(decoded_dict, dict)

    nll_bits_dec = nll_nats_raw = math.inf
    if not exhausted or usable_partial:
        if ledger is not None:
            ledger.auxiliary_eval_count += 1
        yp_dec = np.asarray(eval_fn(x_arr, decoded_dict), dtype=np.float64).reshape(-1)
        nll_bits_dec = huber_bin_nll_bits(y_arr, yp_dec, s_o, delta=delta, bin_width=bin_width)
        if ledger is not None:
            ledger.auxiliary_eval_count += 1
        yp_raw = np.asarray(eval_fn(x_arr, raw_dict), dtype=np.float64).reshape(-1)
        nll_nats_raw = float(-np.sum(huber_bin_log_prob_nats(y_arr, yp_raw, s_o, delta=delta, bin_width=bin_width)))

    return U5FitResult(
        params_decoded=decoded_dict,
        params_vec_decoded=tuple(decoded_dict[name] for name in names),
        params_raw=raw_dict,
        nll_bits_decoded=nll_bits_dec,
        nll_nats_raw=nll_nats_raw,
        nfev=nfev_used,
        success=success,
        budget_exhausted=exhausted,
        rho=float(rho),
        posterior_prec_sqrt=None,
    )


def estimate_posterior_prec_sqrt(
    eval_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    s_o: float,
    param_names: Sequence[str],
    bounds: dict[str, tuple[float, float]],
    mode_params: dict[str, float],
    *,
    prior_mean: Sequence[float] | np.ndarray | None = None,
    prior_prec_sqrt: np.ndarray | None = None,
    rho: float = 0.0,
    bin_width: float = DATA_BIN_WIDTH,
    delta: float = HUBER_DELTA,
    sigma0: float = BASELINE_PRIOR_SIGMA0,
    ledger: U5ResourceLedger | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Compute data curvature by central differences and add the exact Gaussian prior precision."""
    names = tuple(param_names)
    d = len(names)
    if d == 0:
        return np.zeros((0, 0), dtype=np.float64), {"valid": True, "reason": None}

    x_arr = np.asarray(x_mat, dtype=np.float64)
    y_arr = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    bounds_list = [tuple(bounds.get(name, PARAM_DEFAULT_BOX)) for name in names]
    theta = np.array([float(mode_params[name]) for name in names], dtype=np.float64)

    # Interior box margin check
    for j, (lo, hi) in enumerate(bounds_list):
        if (theta[j] - lo) < LAPLACE_BOUNDARY_MARGIN or (hi - theta[j]) < LAPLACE_BOUNDARY_MARGIN:
            return None, {
                "valid": False,
                "reason": "boundary_mode",
                "param": names[j],
                "value": float(theta[j]),
                "bounds": (lo, hi),
            }

    lam_rho, m_rho, log_norm = _build_prior_precision_and_mean(
        d, float(rho), prior_mean, prior_prec_sqrt, sigma0=sigma0
    )

    def _data_nll(t_vec: np.ndarray) -> float:
        p_d = {name: float(t_vec[j]) for j, name in enumerate(names)}
        yp = np.asarray(eval_fn(x_arr, p_d), dtype=np.float64).reshape(-1)
        return float(-np.sum(huber_bin_log_prob_nats(y_arr, yp, s_o, delta=delta, bin_width=bin_width)))

    hess = _central_diff_hessian(_data_nll, theta, bounds_list, ledger=ledger) + lam_rho
    if not np.all(np.isfinite(hess)):
        return None, {"valid": False, "reason": "non_finite_hessian"}

    eigs = np.linalg.eigvalsh(hess)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    if min_eig <= LAPLACE_MIN_EIGENVALUE:
        return None, {
            "valid": False,
            "reason": "non_positive_definite_hessian",
            "min_eig": min_eig,
            "max_eig": max_eig,
        }
    cond = max_eig / min_eig
    if cond >= LAPLACE_MAX_COND:
        return None, {
            "valid": False,
            "reason": "ill_conditioned_hessian",
            "min_eig": min_eig,
            "max_eig": max_eig,
            "cond": cond,
        }

    # Upper triangular Cholesky R such that R^T R = H
    chol_lower = np.linalg.cholesky(hess)
    r_mat = chol_lower.T
    log_det_h = float(np.sum(np.log(eigs)))
    if ledger is not None:
        ledger.auxiliary_eval_count += 1   # Log-posterior at the mode for Laplace evidence
    return r_mat, {
        "valid": True,
        "reason": None,
        "min_eig": min_eig,
        "max_eig": max_eig,
        "cond": cond,
        "log_det_h": log_det_h,
        "neg_log_post": _data_nll(theta) + _neg_log_prior_nats(theta, lam_rho, m_rho, log_norm),
    }


def select_empirical_bayes_rho(
    eval_fn: Callable[[np.ndarray, dict[str, float]], np.ndarray],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    s_o: float,
    param_names: Sequence[str],
    bounds: dict[str, tuple[float, float]],
    prior_mean: Sequence[float] | np.ndarray | None,
    prior_prec_sqrt: np.ndarray | None,
    source_provenance_ids: Iterable[str] | None,
    target_evidence_ids: Iterable[str] | None,
    ledger: U5ResourceLedger | None,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    *,
    init_params: dict[str, float] | Sequence[float] | None = None,
    bin_width: float = DATA_BIN_WIDTH,
    delta: float = HUBER_DELTA,
    sigma0: float = BASELINE_PRIOR_SIGMA0,
) -> EmpiricalBayesRhoResult:
    """R2-P1-02 Laplace marginal evidence selection over RHO_GRID.

    - Enforces transitive provenance overlap check -> fallback rho=0.0 ('transitive_provenance_overlap').
    - Enforces ungrounded skeleton check -> fallback rho=0.0 ('ungrounded_prior_skeleton').
    - Evaluates exact negative log-posterior Hessian at each rho in RHO_GRID over ALL free params.
    - Checks interior box margin, min_eig > LAPLACE_MIN_EIGENVALUE, cond < LAPLACE_MAX_COND.
    - Deterministic fallback to rho=0.0 with explicit fallback_reason whenever Laplace is invalid.
    """
    names = tuple(param_names)
    d = len(names)
    src_set = set(source_provenance_ids or ())
    tgt_set = set(target_evidence_ids or ())
    rho_zero_idx = RHO_GRID.index(LAPLACE_INVALID_FALLBACK_RHO)

    # 1. Transitive provenance overlap check
    if src_set & tgt_set:
        fit0 = u5_robust_fit(
            eval_fn,
            x_mat,
            y_vec,
            s_o,
            names,
            bounds,
            init_params=init_params,
            prior_mean=None,
            prior_prec_sqrt=None,
            rho=LAPLACE_INVALID_FALLBACK_RHO,
            ledger=ledger,
            budget=budget,
            is_refit=False,
            bin_width=bin_width,
            delta=delta,
            sigma0=sigma0,
        )
        return EmpiricalBayesRhoResult(
            selected_rho=LAPLACE_INVALID_FALLBACK_RHO,
            rho_index=rho_zero_idx,
            params_decoded=fit0.params_decoded,
            params_vec_decoded=fit0.params_vec_decoded,
            nll_bits_decoded=fit0.nll_bits_decoded,
            laplace_valid=False,
            fallback_reason="transitive_provenance_overlap",
            log_evidences={r: None for r in RHO_GRID},
            diagnostics={
                LAPLACE_INVALID_FALLBACK_RHO: {
                    "overlap": sorted(src_set & tgt_set),
                    "valid": False,
                }
            },
            posterior_prec_sqrt=None,
            fit_success=fit0.success,
        )

    # 2. Ungrounded initial skeleton check
    if prior_mean is None or prior_prec_sqrt is None or d == 0:
        fit0 = u5_robust_fit(
            eval_fn,
            x_mat,
            y_vec,
            s_o,
            names,
            bounds,
            init_params=init_params,
            prior_mean=None,
            prior_prec_sqrt=None,
            rho=LAPLACE_INVALID_FALLBACK_RHO,
            ledger=ledger,
            budget=budget,
            is_refit=False,
            bin_width=bin_width,
            delta=delta,
            sigma0=sigma0,
        )
        r_mat = None
        precision_diag = {"valid": False, "reason": "budget_exhausted" if fit0.budget_exhausted else "optimizer_failed"}
        if fit0.success:
            r_mat, precision_diag = estimate_posterior_prec_sqrt(
                eval_fn,
                x_mat,
                y_vec,
                s_o,
                names,
                bounds,
                fit0.params_raw,
                rho=0.0,
                bin_width=bin_width,
                delta=delta,
                sigma0=sigma0,
                ledger=ledger,
            )
        return EmpiricalBayesRhoResult(
            selected_rho=LAPLACE_INVALID_FALLBACK_RHO,
            rho_index=rho_zero_idx,
            params_decoded=fit0.params_decoded,
            params_vec_decoded=fit0.params_vec_decoded,
            nll_bits_decoded=fit0.nll_bits_decoded,
            laplace_valid=False,
            fallback_reason="ungrounded_prior_skeleton",
            log_evidences={r: None for r in RHO_GRID},
            diagnostics={LAPLACE_INVALID_FALLBACK_RHO: {
                "valid": False,
                "reason": "ungrounded_prior_skeleton",
                "posterior_precision": precision_diag,
            }},
            posterior_prec_sqrt=r_mat,
            fit_success=fit0.success,
        )

    # 3. Sweep RHO_GRID under common solve budget
    fits_by_rho: dict[float, U5FitResult] = {}
    log_evidences: dict[float, float | None] = {r: None for r in RHO_GRID}
    diagnostics: dict[float, dict[str, Any]] = {}
    r_mats: dict[float, np.ndarray | None] = {}

    for rho in RHO_GRID:
        if ledger is not None and ledger.solve_count >= budget.max_solves_per_event:
            diagnostics[rho] = {"valid": False, "reason": "budget_exhausted"}
            continue
        fit_r = u5_robust_fit(
            eval_fn,
            x_mat,
            y_vec,
            s_o,
            names,
            bounds,
            init_params=init_params,
            prior_mean=prior_mean,
            prior_prec_sqrt=prior_prec_sqrt,
            rho=rho,
            ledger=ledger,
            budget=budget,
            is_refit=False,
            bin_width=bin_width,
            delta=delta,
            sigma0=sigma0,
        )
        fits_by_rho[rho] = fit_r
        if not fit_r.success:
            diagnostics[rho] = {
                "valid": False,
                "reason": "budget_exhausted" if fit_r.budget_exhausted else "optimizer_failed",
            }
            continue
        r_mat, diag = estimate_posterior_prec_sqrt(
            eval_fn,
            x_mat,
            y_vec,
            s_o,
            names,
            bounds,
            fit_r.params_raw,
            prior_mean=prior_mean,
            prior_prec_sqrt=prior_prec_sqrt,
            rho=rho,
            bin_width=bin_width,
            delta=delta,
            sigma0=sigma0,
            ledger=ledger,
        )
        diagnostics[rho] = diag
        r_mats[rho] = r_mat
        if diag.get("valid", False):
            # log p_hat(D | rho) = -neg_log_post(theta_hat) - 0.5*logdet(H) + (d/2)*log(2*pi)
            log_ev = -float(diag["neg_log_post"]) - 0.5 * float(diag["log_det_h"]) + 0.5 * d * math.log(2.0 * math.pi)
            log_evidences[rho] = log_ev
            diag["log_evidence"] = log_ev

    valid_rhos = [r for r in RHO_GRID if log_evidences[r] is not None]
    if valid_rhos:
        # Pick highest log evidence; deterministic tie-break: smaller rho
        best_rho = max(valid_rhos, key=lambda r: (float(log_evidences[r]), -r))
        best_idx = RHO_GRID.index(best_rho)
        best_fit = fits_by_rho[best_rho]
        return EmpiricalBayesRhoResult(
            selected_rho=best_rho,
            rho_index=best_idx,
            params_decoded=best_fit.params_decoded,
            params_vec_decoded=best_fit.params_vec_decoded,
            nll_bits_decoded=best_fit.nll_bits_decoded,
            laplace_valid=True,
            fallback_reason=None,
            log_evidences=log_evidences,
            diagnostics=diagnostics,
            posterior_prec_sqrt=r_mats.get(best_rho),
            fit_success=True,
        )

    # Fallback deterministically to rho = 0.0
    reasons = sorted({str(d_info.get("reason", "invalid")) for d_info in diagnostics.values() if d_info.get("reason")})
    fallback_reason = "laplace_invalid:" + ",".join(reasons) if reasons else "laplace_invalid"
    fit0 = fits_by_rho.get(LAPLACE_INVALID_FALLBACK_RHO)
    if fit0 is None:
        fit0 = u5_robust_fit(
            eval_fn,
            x_mat,
            y_vec,
            s_o,
            names,
            bounds,
            init_params=init_params,
            prior_mean=None,
            prior_prec_sqrt=None,
            rho=LAPLACE_INVALID_FALLBACK_RHO,
            ledger=ledger,
            budget=budget,
            is_refit=False,
            bin_width=bin_width,
            delta=delta,
            sigma0=sigma0,
        )
    return EmpiricalBayesRhoResult(
        selected_rho=LAPLACE_INVALID_FALLBACK_RHO,
        rho_index=rho_zero_idx,
        params_decoded=fit0.params_decoded,
        params_vec_decoded=fit0.params_vec_decoded,
        nll_bits_decoded=fit0.nll_bits_decoded,
        laplace_valid=False,
        fallback_reason=fallback_reason,
        log_evidences=log_evidences,
        diagnostics=diagnostics,
        posterior_prec_sqrt=r_mats.get(LAPLACE_INVALID_FALLBACK_RHO),
        fit_success=fit0.success,
    )


# =====================================================================
# 6. Regional Coherence Screening Heuristic (Frozen R2-P1-06 / P1-06)
# =====================================================================


@dataclass(frozen=True)
class RegionalCoherenceResult:
    """Result of frozen conservative regional coherence check (k_min=4, median > 2.5*tol)."""

    triggered: bool
    best_feature: int | None
    best_op: str | None
    best_threshold_decoded: float | None
    best_median_abs_resid: float
    best_count: int
    candidates: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def regional_coherence_check(
    x_mat: np.ndarray,
    residuals: np.ndarray | Sequence[float],
    tol: float,
    *,
    min_points: int = REGIONAL_MIN_POINTS,
    median_tol_mult: float = REGIONAL_MEDIAN_TOL_MULT,
    quantiles: Sequence[float] = GRAMMAR_QUANTILE_THRESHOLDS,
    guard_box: tuple[float, float] = PARAM_DEFAULT_BOX,
) -> RegionalCoherenceResult:
    """Detect spatially contiguous residual exceptions while rejecting isolated singleton outliers.

    Proposes a scope-split region R = {x : x_j op c_tilde} ONLY if:
      - |R intersect D| >= min_points (default 4)
      - median_{i in R} |r_i| > median_tol_mult * tol (default 2.5 * tol)
    All candidate thresholds are decoded through the GUARD_GRID_STEP quantizer.
    """
    x = np.asarray(x_mat, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    abs_r = np.abs(np.asarray(residuals, dtype=np.float64).reshape(-1))
    if x.shape[0] != abs_r.shape[0]:
        raise ValueError(f"Row mismatch: x_mat {x.shape[0]} vs residuals {abs_r.shape[0]}")

    threshold_val = float(median_tol_mult) * float(tol)
    n_rows, n_feats = x.shape
    if n_rows < min_points:
        return RegionalCoherenceResult(
            triggered=False,
            best_feature=None,
            best_op=None,
            best_threshold_decoded=None,
            best_median_abs_resid=0.0,
            best_count=0,
            candidates=(),
        )

    cands: list[dict[str, Any]] = []
    for j in range(n_feats):
        col = x[:, j]
        seen_thr: set[float] = set()
        for q in quantiles:
            raw_c = float(np.quantile(col, q))
            _, c_tilde = quantize_param(raw_c, guard_box, step=GUARD_GRID_STEP)
            if c_tilde in seen_thr:
                continue
            seen_thr.add(c_tilde)
            for op in (">", "<="):
                mask = (col > c_tilde) if op == ">" else (col <= c_tilde)
                cnt = int(np.sum(mask))
                if cnt < min_points:
                    continue
                med = float(np.median(abs_r[mask]))
                if med > threshold_val:
                    cands.append(
                        {
                            "feature_idx": j,
                            "op": op,
                            "threshold_decoded": c_tilde,
                            "median_abs_resid": med,
                            "count": cnt,
                        }
                    )

    if not cands:
        return RegionalCoherenceResult(
            triggered=False,
            best_feature=None,
            best_op=None,
            best_threshold_decoded=None,
            best_median_abs_resid=0.0,
            best_count=0,
            candidates=(),
        )

    cands.sort(
        key=lambda c: (-c["median_abs_resid"], -c["count"], c["feature_idx"], c["op"], c["threshold_decoded"])
    )
    best = cands[0]
    return RegionalCoherenceResult(
        triggered=True,
        best_feature=int(best["feature_idx"]),
        best_op=str(best["op"]),
        best_threshold_decoded=float(best["threshold_decoded"]),
        best_median_abs_resid=float(best["median_abs_resid"]),
        best_count=int(best["count"]),
        candidates=tuple(cands),
    )
