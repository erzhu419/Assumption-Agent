"""Bit-level prefix-free wire codec, continuous surrogate optimizer vs wire-decoded
scoring, aligned Huber MDL, and Clopper-Pearson holdout certification for U6
(`U6_FROZEN_SPEC_v5`, Appendix A.1, B.1, B.2, B.4).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as scipy_beta

from .u6_manifest import (
    ARITY_ROLE_BITS,
    CATALOG_BY_ID,
    ORDERED_PAIRS_4,
    REMAINING_UNORDERED_PAIRS_BY_ANCHOR,
    U6_CP_ALPHA,
    U6_CP_P0,
    U6_EMP_RMS_SCREEN_MULT,
    U6_GUARD_LEVELS,
    U6_GUARD_MAX,
    U6_GUARD_MIN,
    U6_GUARD_STEP,
    U6_HUBER_DELTA,
    U6_MAX_SURROGATE_FG_PER_SOLVE,
    U6_RIDGE_LAMBDA0,
    U6_TOL,
    UNORDERED_PAIRS_4,
    TemplateTypeSpec,
    check_public_domain_guard,
    eval_primitive,
    eval_primitive_and_jacobian,
    norm_zero,
    norm_zero_array,
    screening_basis_matrix,
)

LN2 = math.log(2.0)


# === Exact Elias-Gamma & Fixed-Width Bit Primitives ===
def encode_elias_gamma(n: int) -> str:
    """Encode positive integer n >= 1 with prefix-free Elias-gamma code."""
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"Elias-gamma requires integer >= 1, got {n}")
    b = bin(n)[2:]
    return ("0" * (len(b) - 1)) + b


def decode_elias_gamma(bits: str, pos: int) -> Tuple[int, int]:
    """Decode positive integer from bits[pos:], returning (value, new_pos)."""
    zeros = 0
    n_bits = len(bits)
    while pos + zeros < n_bits and bits[pos + zeros] == "0":
        zeros += 1
    end = pos + 2 * zeros + 1
    if end > n_bits or pos + zeros >= n_bits or bits[pos + zeros] != "1":
        raise ValueError("Truncated or malformed Elias-gamma code")
    val = int(bits[pos + zeros : end], 2)
    return val, end


def encode_uint(val: int, width: int) -> str:
    if width == 0:
        if val != 0:
            raise ValueError(f"Non-zero value {val} for 0-bit field")
        return ""
    if val < 0 or val >= (1 << width):
        raise ValueError(f"Value {val} out of range for {width}-bit uint")
    return format(val, f"0{width}b")


def decode_uint(bits: str, pos: int, width: int) -> Tuple[int, int]:
    if width == 0:
        return 0, pos
    if pos + width > len(bits):
        raise ValueError("Truncated fixed-width field")
    return int(bits[pos : pos + width], 2), pos + width


def pack_framed_bytes(bits: str) -> bytes:
    """Canonical binary storage: uint32_be(len_bits) || msb_first_zero_padded_bytes."""
    n_bits = len(bits)
    pad = (8 - (n_bits % 8)) % 8
    padded = bits + ("0" * pad)
    payload = bytes(int(padded[i : i + 8], 2) for i in range(0, len(padded), 8))
    return struct.pack(">I", n_bits) + payload


def unpack_framed_bytes(data: bytes) -> str:
    if len(data) < 4:
        raise ValueError("Framed bitstream shorter than 4 bytes")
    n_bits = struct.unpack(">I", data[:4])[0]
    expected_bytes = (n_bits + 7) // 8
    if len(data) != 4 + expected_bytes:
        raise ValueError("Framed byte length mismatch")
    if expected_bytes == 0:
        return ""
    raw_bits = "".join(format(b, "08b") for b in data[4:])
    pad_bits = raw_bits[n_bits:]
    if any(ch != "0" for ch in pad_bits):
        raise ValueError("Non-zero padding bits in framed bitstream")
    return raw_bits[:n_bits]


# === Role-Map Bit Encoding (Table B.1 Field 5) ===
def encode_role_map(arity: str, roles: Tuple[int, ...]) -> Tuple[str, int]:
    """Encode canonical ascending roles to exact fixed-width bitstring and sort key."""
    if arity == "0":
        if roles != ():
            raise ValueError(f"arity 0 expects empty roles, got {roles}")
        return "", 0
    if arity == "1":
        if len(roles) != 1 or not (0 <= roles[0] <= 3):
            raise ValueError(f"Invalid unary role {roles}")
        return encode_uint(roles[0], 2), roles[0]
    if arity == "2u":
        if len(roles) != 2 or roles not in UNORDERED_PAIRS_4:
            raise ValueError(f"Invalid 2u role {roles} (must be canonical ascending pair)")
        idx = UNORDERED_PAIRS_4.index(roles)
        return encode_uint(idx, 3), idx
    if arity == "2o":
        if len(roles) != 2 or roles not in ORDERED_PAIRS_4:
            raise ValueError(f"Invalid 2o role {roles}")
        idx = ORDERED_PAIRS_4.index(roles)
        return encode_uint(idx, 4), idx
    if arity == "3a":
        if len(roles) != 3:
            raise ValueError(f"Invalid 3a role {roles}")
        anchor = roles[0]
        pair = (roles[1], roles[2])
        if anchor not in REMAINING_UNORDERED_PAIRS_BY_ANCHOR or pair not in REMAINING_UNORDERED_PAIRS_BY_ANCHOR[anchor]:
            raise ValueError(f"Invalid 3a canonical role {roles}")
        p_idx = REMAINING_UNORDERED_PAIRS_BY_ANCHOR[anchor].index(pair)
        code = (anchor << 2) | p_idx
        return encode_uint(anchor, 2) + encode_uint(p_idx, 2), code
    raise ValueError(f"Unknown arity {arity}")


def decode_role_map(arity: str, bits: str, pos: int) -> Tuple[Tuple[int, ...], int, int]:
    """Decode canonical role_map; rejects out-of-range codes. Returns (roles, sort_key, new_pos)."""
    if arity == "0":
        return (), 0, pos
    if arity == "1":
        v, pos = decode_uint(bits, pos, 2)
        return (v,), v, pos
    if arity == "2u":
        idx, pos = decode_uint(bits, pos, 3)
        if idx >= len(UNORDERED_PAIRS_4):
            raise ValueError(f"Illegal 2u role_map code {idx}")
        return UNORDERED_PAIRS_4[idx], idx, pos
    if arity == "2o":
        idx, pos = decode_uint(bits, pos, 4)
        if idx >= len(ORDERED_PAIRS_4):
            raise ValueError(f"Illegal 2o role_map code {idx}")
        return ORDERED_PAIRS_4[idx], idx, pos
    if arity == "3a":
        anchor, pos = decode_uint(bits, pos, 2)
        p_idx, pos = decode_uint(bits, pos, 2)
        pairs = REMAINING_UNORDERED_PAIRS_BY_ANCHOR[anchor]
        if p_idx >= len(pairs):
            raise ValueError(f"Illegal 3a pair code {p_idx}")
        code = (anchor << 2) | p_idx
        return (anchor, pairs[p_idx][0], pairs[p_idx][1]), code, pos
    raise ValueError(f"Unknown arity {arity}")


# === Wire Model & Dictionary Snapshot Dataclasses ===
@dataclass(frozen=True)
class GuardClause:
    feat_idx: int     # 0..3
    op_ge: bool       # False -> '<=', True -> '>='
    thr_idx: int      # 0..2000 mapping to [-10.0, 10.0] at step 0.01

    @property
    def threshold(self) -> float:
        return norm_zero((self.thr_idx - 1000) / 100.0)

    @staticmethod
    def from_float(feat_idx: int, op_ge: bool, threshold: float) -> "GuardClause":
        clamped = min(U6_GUARD_MAX, max(U6_GUARD_MIN, float(threshold)))
        idx = int(math.floor((clamped - U6_GUARD_MIN) / U6_GUARD_STEP + 0.5))
        idx = max(0, min(U6_GUARD_LEVELS - 1, idx))
        return GuardClause(feat_idx=feat_idx, op_ge=bool(op_ge), thr_idx=idx)

    def sort_key(self) -> Tuple[int, int, int]:
        return (self.feat_idx, 1 if self.op_ge else 0, self.thr_idx)

    def matches_row(self, x_row: np.ndarray) -> bool:
        val = float(x_row[self.feat_idx])
        thr = self.threshold
        return (val >= thr) if self.op_ge else (val <= thr)


@dataclass(frozen=True)
class OrbitMember:
    roles: Tuple[int, ...]  # canonical ascending roles for wire encoding
    swap_bit: int = 0       # 0 = use theta_wire, 1 = use S_t(theta_wire) (for 2u/3a orbits)


@dataclass(frozen=True)
class ConceptSnapshotEntry:
    concept_id: str
    mint_seq: int
    type_id: int
    quantized_params: Tuple[float, ...]


@dataclass(frozen=True)
class PriorSnapshotEntry:
    template_id: str
    template_version: str
    type_id: int
    release_event_idx: int = 0

    def __post_init__(self) -> None:
        if "@" in self.template_id or "@" in self.template_version:
            raise ValueError(
                f"Character '@' reserved in prior reference identity: ({self.template_id!r}, {self.template_version!r})"
            )


@dataclass(frozen=True)
class CodingDictionary:
    """Canonical dictionary snapshot I = (I_active, I_prior) frozen during evaluation.

    V6 §2.3 Prefix-Monotone Ordering:
    - I_active is ordered strictly by mint_seq (append-only for archiving arms).
    - I_prior is ordered strictly by (release_event_idx, template_id, template_version)
      so mid-stream event-indexed prior releases strictly append without shifting
      historical ref_index positions.
    """
    active_concepts: Tuple[ConceptSnapshotEntry, ...] = ()
    prior_templates: Tuple[PriorSnapshotEntry, ...] = ()

    @staticmethod
    def build(
        active_concepts: Sequence[ConceptSnapshotEntry] = (),
        prior_templates: Sequence[PriorSnapshotEntry] = (),
    ) -> "CodingDictionary":
        act = tuple(sorted(active_concepts, key=lambda c: c.mint_seq))
        pri = tuple(
            sorted(
                prior_templates,
                key=lambda p: (p.release_event_idx, p.template_id, p.template_version),
            )
        )
        return CodingDictionary(active_concepts=act, prior_templates=pri)

    def snapshot_digest(self) -> str:
        """Canonical SHA-256 identifying this exact ordered dictionary snapshot."""
        act_repr = tuple(
            (c.concept_id, c.mint_seq, c.type_id, c.quantized_params)
            for c in self.active_concepts
        )
        pri_repr = tuple(
            (p.release_event_idx, p.template_id, p.template_version, p.type_id)
            for p in self.prior_templates
        )
        raw = f"u6_dict_v6|{act_repr}|{pri_repr}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def resolve_branch_ref_identity(self, br: "BranchState") -> Optional[str]:
        """Resolve immutable semantic identity of a branch reference in this snapshot."""
        if br.source_tag == "00":
            return None
        if br.source_tag == "01":
            if br.ref_index is None or not (0 <= br.ref_index < len(self.active_concepts)):
                raise KeyError(f"Illegal I_active ref_index={br.ref_index} (len={len(self.active_concepts)})")
            return self.active_concepts[br.ref_index].concept_id
        if br.source_tag == "10":
            if br.ref_index is None or not (0 <= br.ref_index < len(self.prior_templates)):
                raise KeyError(f"Illegal I_prior ref_index={br.ref_index} (len={len(self.prior_templates)})")
            p = self.prior_templates[br.ref_index]
            return f"{p.template_id}@{p.template_version}"
        raise ValueError(f"Unknown source_tag {br.source_tag!r}")

    def resolve_model_ref_identities(self, model: "ModelState") -> Tuple[Optional[str], ...]:
        return tuple(self.resolve_branch_ref_identity(br) for br in model.branches)

    def verify_model_ref_identities(
        self, model: "ModelState", expected_identities: Sequence[Optional[str]]
    ) -> None:
        """Fail-closed check that every branch ref_index resolves to its exact original identity."""
        actual = self.resolve_model_ref_identities(model)
        if tuple(expected_identities) != actual:
            raise RuntimeError(
                f"Prefix-monotone reference identity mismatch: expected={tuple(expected_identities)} != actual={actual}"
            )

    def active_index(self, concept_id: str) -> int:
        for i, c in enumerate(self.active_concepts):
            if c.concept_id == concept_id:
                return i
        raise KeyError(f"Concept {concept_id} not in I_active")

    def prior_index(self, template_id: str, template_version: str) -> int:
        for i, p in enumerate(self.prior_templates):
            if p.template_id == template_id and p.template_version == template_version:
                return i
        raise KeyError(f"Prior ({template_id}, {template_version}) not in I_prior")


@dataclass(frozen=True)
class BranchState:
    source_tag: str                 # '00' fresh, '01' active_concept, '10' prior_template
    type_id: int                    # 0..22
    orbit: Tuple[OrbitMember, ...]  # len == 1 (singleton) or >= 2 (unresolved orbit)
    params: Tuple[float, ...]       # wire-grid parameters (in stored wire order)
    guard_clauses: Tuple[GuardClause, ...] = ()
    ref_index: Optional[int] = None  # index in I_active ('01') or I_prior ('10')
    refit_flag: bool = True         # for '01': False -> inherit stored concept params; True -> refit

    @property
    def is_orbit(self) -> bool:
        return len(self.orbit) > 1


@dataclass(frozen=True)
class ModelState:
    branches: Tuple[BranchState, ...]

    @property
    def primary_branch(self) -> BranchState:
        return self.branches[0]

    @property
    def has_unresolved_orbit(self) -> bool:
        return any(b.is_orbit for b in self.branches)


def _dict_index_bits(n_entries: int) -> int:
    if n_entries <= 1:
        return 0
    return math.ceil(math.log2(n_entries))


def encode_bits(model: ModelState, dictionary: CodingDictionary) -> str:
    """Encode ModelState to exact prefix-free binary string over {'0', '1'}^* (Table B.1)."""
    if not model.branches:
        raise ValueError("ModelState must contain at least 1 branch")
    n_b = len(model.branches)
    if n_b >= 2 and len(model.branches[-1].guard_clauses) != 0:
        raise ValueError("Multi-branch model must have universal fallback (has_guard=0) on final branch")

    parts: List[str] = [encode_elias_gamma(n_b)]
    for br in model.branches:
        # Field 2: scope_guard
        if not br.guard_clauses:
            parts.append("0")
        else:
            clauses = tuple(sorted(br.guard_clauses, key=lambda c: c.sort_key()))
            parts.append("1")
            parts.append(encode_elias_gamma(len(clauses)))
            for cl in clauses:
                if not (0 <= cl.feat_idx <= 3):
                    raise ValueError(f"Guard feat_idx {cl.feat_idx} out of 0..3")
                if not (0 <= cl.thr_idx < U6_GUARD_LEVELS):
                    raise ValueError(f"Guard thr_idx {cl.thr_idx} out of 0..2000")
                parts.append(encode_uint(cl.feat_idx, 2))
                parts.append("1" if cl.op_ge else "0")
                parts.append(encode_uint(cl.thr_idx, 11))

        # Field 3 & 4: source_tag + template/ref ID
        if br.source_tag not in ("00", "01", "10"):
            raise ValueError(f"Illegal source_tag {br.source_tag!r}")
        parts.append(br.source_tag)
        if br.source_tag == "00":
            if br.type_id not in CATALOG_BY_ID:
                raise ValueError(f"Illegal type_id {br.type_id}")
            parts.append(encode_uint(br.type_id, 5))
            spec = CATALOG_BY_ID[br.type_id]
        elif br.source_tag == "01":
            n_act = len(dictionary.active_concepts)
            if n_act == 0:
                raise ValueError("source_tag '01' illegal when I_active is empty")
            if br.ref_index is None or not (0 <= br.ref_index < n_act):
                raise ValueError(f"Illegal I_active index {br.ref_index} (len={n_act})")
            entry = dictionary.active_concepts[br.ref_index]
            if entry.type_id != br.type_id:
                raise ValueError("Branch type_id does not match referenced active concept")
            parts.append(encode_uint(br.ref_index, _dict_index_bits(n_act)))
            spec = CATALOG_BY_ID[entry.type_id]
        else:  # '10'
            n_pri = len(dictionary.prior_templates)
            if n_pri == 0:
                raise ValueError("source_tag '10' illegal when I_prior is empty")
            if br.ref_index is None or not (0 <= br.ref_index < n_pri):
                raise ValueError(f"Illegal I_prior index {br.ref_index} (len={n_pri})")
            entry = dictionary.prior_templates[br.ref_index]
            if entry.type_id != br.type_id:
                raise ValueError("Branch type_id does not match referenced prior template")
            parts.append(encode_uint(br.ref_index, _dict_index_bits(n_pri)))
            spec = CATALOG_BY_ID[entry.type_id]

        # Field 5: orbit_and_roles
        if not br.orbit:
            raise ValueError("Branch orbit cannot be empty")
        uses_swap_bit = spec.arity in ("2u", "3a")
        if len(br.orbit) == 1:
            parts.append("0")
            rm_bits, _ = encode_role_map(spec.arity, br.orbit[0].roles)
            parts.append(rm_bits)
        else:
            parts.append("1")
            parts.append(encode_elias_gamma(len(br.orbit)))
            encoded_entries: List[Tuple[Tuple[int, int], str]] = []
            for mem in br.orbit:
                rm_bits, rm_key = encode_role_map(spec.arity, mem.roles)
                sb = int(mem.swap_bit) if uses_swap_bit else 0
                if sb not in (0, 1):
                    raise ValueError(f"Illegal swap_bit {sb}")
                entry_bits = rm_bits + (str(sb) if uses_swap_bit else "")
                encoded_entries.append(((rm_key, sb), entry_bits))
            encoded_entries.sort(key=lambda x: x[0])
            # Reject duplicate entries
            keys = [k for k, _ in encoded_entries]
            if len(set(keys)) != len(keys):
                raise ValueError("Duplicate orbit member entries are illegal")
            for _, eb in encoded_entries:
                parts.append(eb)

        # Field 6: refit_and_params
        emit_params = True
        if br.source_tag == "01":
            parts.append("1" if br.refit_flag else "0")
            emit_params = bool(br.refit_flag)
        if emit_params:
            qs = spec.quantize_indices(br.params)
            for p_spec, q in zip(spec.params, qs):
                parts.append(encode_uint(q, p_spec.bit_width))

    return "".join(parts)


def decode_bits(bits: str, dictionary: CodingDictionary) -> ModelState:
    """Strictly decode prefix-free binary string to ModelState; rejects any malformed wire."""
    if not bits or any(c not in ("0", "1") for c in bits):
        raise ValueError("Invalid bitstring")
    pos = 0
    n_b, pos = decode_elias_gamma(bits, pos)
    branches: List[BranchState] = []

    for _ in range(n_b):
        # Field 2: scope_guard
        has_guard, pos = decode_uint(bits, pos, 1)
        clauses: List[GuardClause] = []
        if has_guard == 1:
            n_cl, pos = decode_elias_gamma(bits, pos)
            prev_key: Optional[Tuple[int, int, int]] = None
            for _ in range(n_cl):
                feat_idx, pos = decode_uint(bits, pos, 2)
                op_bit, pos = decode_uint(bits, pos, 1)
                thr_idx, pos = decode_uint(bits, pos, 11)
                if thr_idx >= U6_GUARD_LEVELS:
                    raise ValueError(f"Illegal guard threshold index {thr_idx}")
                cl = GuardClause(feat_idx=feat_idx, op_ge=(op_bit == 1), thr_idx=thr_idx)
                key = cl.sort_key()
                if prev_key is not None and key < prev_key:
                    raise ValueError("Unsorted guard clauses")
                prev_key = key
                clauses.append(cl)

        # Field 3 & 4: source_tag + template/ref ID
        tag_val, pos = decode_uint(bits, pos, 2)
        tag_str = format(tag_val, "02b")
        if tag_str == "11":
            raise ValueError("Reserved source_tag '11' rejected")
        ref_index: Optional[int] = None
        inherited_params: Optional[Tuple[float, ...]] = None
        if tag_str == "00":
            type_id, pos = decode_uint(bits, pos, 5)
            if type_id not in CATALOG_BY_ID:
                raise ValueError(f"Illegal fresh type_id {type_id}")
        elif tag_str == "01":
            n_act = len(dictionary.active_concepts)
            if n_act == 0:
                raise ValueError("source_tag '01' illegal with empty I_active")
            ref_index, pos = decode_uint(bits, pos, _dict_index_bits(n_act))
            if ref_index >= n_act:
                raise ValueError(f"Out-of-range I_active index {ref_index}")
            entry = dictionary.active_concepts[ref_index]
            type_id = entry.type_id
            inherited_params = entry.quantized_params
        else:  # '10'
            n_pri = len(dictionary.prior_templates)
            if n_pri == 0:
                raise ValueError("source_tag '10' illegal with empty I_prior")
            ref_index, pos = decode_uint(bits, pos, _dict_index_bits(n_pri))
            if ref_index >= n_pri:
                raise ValueError(f"Out-of-range I_prior index {ref_index}")
            type_id = dictionary.prior_templates[ref_index].type_id

        spec = CATALOG_BY_ID[type_id]
        uses_swap_bit = spec.arity in ("2u", "3a")

        # Field 5: orbit_and_roles
        is_orbit, pos = decode_uint(bits, pos, 1)
        orbit_members: List[OrbitMember] = []
        if is_orbit == 0:
            roles, _, pos = decode_role_map(spec.arity, bits, pos)
            orbit_members.append(OrbitMember(roles=roles, swap_bit=0))
        else:
            n_orb, pos = decode_elias_gamma(bits, pos)
            if n_orb < 2:
                raise ValueError(f"Orbit size must be >= 2 when is_orbit_flag=1, got {n_orb}")
            prev_orb_key: Optional[Tuple[int, int]] = None
            for _ in range(n_orb):
                roles, rm_key, pos = decode_role_map(spec.arity, bits, pos)
                sb = 0
                if uses_swap_bit:
                    sb, pos = decode_uint(bits, pos, 1)
                okey = (rm_key, sb)
                if prev_orb_key is not None and okey <= prev_orb_key:
                    raise ValueError("Orbit entries must be strictly increasing and distinct")
                prev_orb_key = okey
                orbit_members.append(OrbitMember(roles=roles, swap_bit=sb))

        # Field 6: refit_and_params
        refit_flag = True
        if tag_str == "01":
            rf, pos = decode_uint(bits, pos, 1)
            refit_flag = (rf == 1)
        if refit_flag:
            qs: List[int] = []
            for p_spec in spec.params:
                q, pos = decode_uint(bits, pos, p_spec.bit_width)
                if q > p_spec.n_steps:
                    raise ValueError(f"Parameter grid index {q} > {p_spec.n_steps}")
                qs.append(q)
            params = spec.decode_indices(qs)
        else:
            assert inherited_params is not None
            params = inherited_params

        branches.append(
            BranchState(
                source_tag=tag_str,
                type_id=type_id,
                orbit=tuple(orbit_members),
                params=params,
                guard_clauses=tuple(clauses),
                ref_index=ref_index,
                refit_flag=refit_flag,
            )
        )

    if pos != len(bits):
        raise ValueError(f"Trailing unconsumed bits ({len(bits) - pos} bits left)")
    if len(branches) >= 2 and len(branches[-1].guard_clauses) != 0:
        raise ValueError("Multi-branch wire missing final universal fallback (has_guard=0)")
    return ModelState(branches=tuple(branches))


def wire_roundtrip(model: ModelState, dictionary: CodingDictionary) -> Tuple[ModelState, str, int, str]:
    """Encode -> decode round-trip. Returns (decoded_model, bits, L_pf_bits, wire_sha256)."""
    bits = encode_bits(model, dictionary)
    decoded = decode_bits(bits, dictionary)
    framed = pack_framed_bytes(bits)
    digest = hashlib.sha256(framed).hexdigest()
    return decoded, bits, len(bits), digest


def ast_structure_digest(model: ModelState) -> str:
    """Canonical digest of AST topology & role bindings (independent of parameter values)."""
    payload = [
        {
            "t": br.type_id,
            "src": br.source_tag,
            "orb": [(m.roles, m.swap_bit) for m in br.orbit],
            "g": [c.sort_key() for c in br.guard_clauses],
        }
        for br in model.branches
    ]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


def decoded_params_digest(model: ModelState) -> str:
    """Canonical digest of exact decoded float64 parameter values."""
    buf = bytearray()
    for br in model.branches:
        for v in br.params:
            buf.extend(struct.pack(">d", norm_zero(v)))
    return hashlib.sha256(bytes(buf)).hexdigest()


def scope_guard_digest(model: ModelState) -> str:
    payload = [[c.sort_key() for c in br.guard_clauses] for br in model.branches]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()


# === Wire-Decoded Prediction with Exact Symmetric Orbit Mean ===
def _eval_branch_rows(branch: BranchState, X: np.ndarray) -> np.ndarray:
    spec = CATALOG_BY_ID[branch.type_id]
    if len(branch.orbit) == 1:
        mem = branch.orbit[0]
        theta = spec.apply_swap(branch.params) if mem.swap_bit == 1 else branch.params
        return eval_primitive(branch.type_id, mem.roles, theta, X)

    # Unresolved orbit (|O| >= 2): evaluate all members, normalize -0.0 -> +0.0,
    # return vals[0] ONLY if bit-identical across all members, else math.fsum(sorted(vals))/n
    member_preds = []
    for mem in branch.orbit:
        theta = spec.apply_swap(branch.params) if mem.swap_bit == 1 else branch.params
        member_preds.append(eval_primitive(branch.type_id, mem.roles, theta, X))
    mat = np.vstack(member_preds)  # shape (M, N)
    n = X.shape[0]
    m = len(branch.orbit)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        vals = [norm_zero(float(mat[j, i])) for j in range(m)]
        if len(set(vals)) == 1:
            out[i] = vals[0]
        else:
            out[i] = norm_zero(math.fsum(sorted(vals)) / m)
    return out


def predict_decoded_model(model: ModelState, X: np.ndarray) -> np.ndarray:
    """Predict strictly from a wire-decoded ModelState (respects branch guards & orbit means)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if len(model.branches) == 1 and not model.branches[0].guard_clauses:
        return _eval_branch_rows(model.branches[0], X)

    out = np.full(n, np.nan, dtype=np.float64)
    assigned = np.zeros(n, dtype=bool)
    for br in model.branches:
        if not br.guard_clauses:
            mask = ~assigned
        else:
            mask = ~assigned
            for cl in br.guard_clauses:
                thr = cl.threshold
                if cl.op_ge:
                    mask = mask & (X[:, cl.feat_idx] >= thr)
                else:
                    mask = mask & (X[:, cl.feat_idx] <= thr)
        if np.any(mask):
            out[mask] = _eval_branch_rows(br, X[mask])
            assigned[mask] = True
    return norm_zero_array(out)


# === Zero-Centered 20%-Trimmed RMS & Aligned Huber Loss ===
def robust_residual_scale(residuals: np.ndarray) -> float:
    """Exact zero-centered 20%-trimmed RMS (Appendix B.2)."""
    r = np.asarray(residuals, dtype=np.float64).ravel()
    n = r.size
    if n == 0:
        return 0.0
    abs_sorted = np.sort(np.abs(r))
    m = max(1, int(math.floor(0.80 * n)))
    return float(math.sqrt(float(np.mean(abs_sorted[:m] ** 2))))


def adaptive_scale_sigma_w(residuals_w: np.ndarray, tol: float = U6_TOL) -> float:
    return max(robust_residual_scale(residuals_w), 0.15 * tol)


def huber_loss_bits(residuals: np.ndarray, scale: float, delta: float = U6_HUBER_DELTA) -> float:
    """Aligned Huber loss in bits: (1 / ln 2) * sum rho_delta(r / scale)."""
    u = np.abs(np.asarray(residuals, dtype=np.float64).ravel()) / float(scale)
    quad = 0.5 * (u * u)
    lin = delta * (u - 0.5 * delta)
    rho = np.where(u <= delta, quad, lin)
    return float(np.sum(rho) / LN2)


def fit_objective_bits_and_grad(
    type_id: int,
    roles: Sequence[int],
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    tol: float = U6_TOL,
    delta: float = U6_HUBER_DELTA,
    lambda0: float = U6_RIDGE_LAMBDA0,
) -> Tuple[float, np.ndarray]:
    """Continuous surrogate objective J_fit(theta) and exact analytic gradient (Appendix B.4)."""
    spec = CATALOG_BY_ID[type_id]
    pred, J = eval_primitive_and_jacobian(type_id, roles, theta, X)
    r = pred - y  # residual (hat_y - y), derivative w.r.t. hat_y is +1
    inv_s = 1.0 / float(tol)
    u = r * inv_s
    au = np.abs(u)
    rho = np.where(au <= delta, 0.5 * u * u, delta * (au - 0.5 * delta))
    drho_du = np.where(au <= delta, u, delta * np.sign(u))
    loss_huber = float(np.sum(rho) / LN2)
    grad_huber = (drho_du @ J) * (inv_s / LN2)

    mids = spec.midpoints_array()
    half_spans = spec.half_spans_array()
    z = (theta - mids) / half_spans
    loss_ridge = float(lambda0 * np.sum(z * z))
    grad_ridge = (2.0 * lambda0) * (z / half_spans)

    total_loss = loss_huber + loss_ridge
    total_grad = grad_huber + grad_ridge
    if not (math.isfinite(total_loss) and np.all(np.isfinite(total_grad))):
        raise FloatingPointError("Non-finite continuous surrogate evaluation")
    return total_loss, total_grad


def decoded_fit_objective_bits_from_residuals(
    model: ModelState,
    residuals: np.ndarray,
    tol: float = U6_TOL,
    delta: float = U6_HUBER_DELTA,
    lambda0: float = U6_RIDGE_LAMBDA0,
) -> float:
    """Wire-decoded J_fit(H_dec) computed directly from already-evaluated residuals (zero duplicate predict)."""
    if not np.all(np.isfinite(residuals)):
        return math.inf
    loss_h = huber_loss_bits(residuals, scale=tol, delta=delta)
    br = model.primary_branch
    spec = CATALOG_BY_ID[br.type_id]
    mids = spec.midpoints_array()
    half_spans = spec.half_spans_array()
    z = (np.asarray(br.params, dtype=np.float64) - mids) / half_spans
    loss_r = float(lambda0 * np.sum(z * z))
    val = loss_h + loss_r
    return val if math.isfinite(val) else math.inf


def decoded_fit_objective_bits(
    model: ModelState,
    X: np.ndarray,
    y: np.ndarray,
    tol: float = U6_TOL,
    delta: float = U6_HUBER_DELTA,
    lambda0: float = U6_RIDGE_LAMBDA0,
) -> float:
    """Wire-decoded J_fit(H_dec) for restart acceptance & selection (Appendix B.4)."""
    pred = predict_decoded_model(model, X)
    if not np.all(np.isfinite(pred)):
        return math.inf
    return decoded_fit_objective_bits_from_residuals(model, y - pred, tol=tol, delta=delta, lambda0=lambda0)


# === Hard Objective-Evaluation Budget Wrapper & 3-State Optimizer ===
class _BudgetExceeded(Exception):
    pass


class HardEvalBudget:
    """Strictly enforces <= max_evals continuous (f, g) calls (zero SciPy maxfun overshoot)."""

    def __init__(self, max_evals: int) -> None:
        self.max_evals = int(max_evals)
        self.used = 0
        self.best_theta: Optional[np.ndarray] = None
        self.best_f: float = math.inf
        self.budget_hit = False

    def wrap(self, fn: Callable[[np.ndarray], Tuple[float, np.ndarray]]) -> Callable[[np.ndarray], Tuple[float, np.ndarray]]:
        def wrapped(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.used >= self.max_evals:
                self.budget_hit = True
                raise _BudgetExceeded()
            self.used += 1
            f, g = fn(theta)
            if math.isfinite(f) and np.all(np.isfinite(theta)) and f < self.best_f:
                self.best_f = float(f)
                self.best_theta = np.array(theta, dtype=np.float64, copy=True)
            return f, g
        return wrapped


@dataclass(frozen=True)
class FitResult:
    status: str  # 'OK', 'OPT_TRUNCATED', 'OPT_FAILED'
    model: Optional[ModelState]
    wire_bits: str
    l_pf_bits: int
    wire_sha256: str
    decoded_j_fit: float
    train_rob_err: float
    surrogate_fg_evals: int
    candidate_evals_charged: int
    last_optimizer_message: str = ""
    train_residuals: Optional[Tuple[float, ...]] = None
    train_uids_sha256: str = ""


def _ridge_screening_init(type_id: int, semantic_roles: Sequence[int], X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Restart-1 continuous initializer from closed-form ridge projection."""
    spec = CATALOG_BY_ID[type_id]
    theta0 = spec.midpoints_array().copy()
    Phi, lin_indices = screening_basis_matrix(type_id, semantic_roles, X)
    d = Phi.shape[1]
    G = Phi.T @ Phi + U6_RIDGE_LAMBDA0 * np.eye(d, dtype=np.float64)
    c = Phi.T @ y
    try:
        beta = np.linalg.solve(G, c)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(G, c, rcond=None)[0]
    for b_val, p_idx in zip(beta, lin_indices):
        if math.isfinite(float(b_val)):
            p_spec = spec.params[p_idx]
            theta0[p_idx] = min(p_spec.hi, max(p_spec.lo, float(b_val)))
    return theta0


def _restart2_init(type_id: int) -> np.ndarray:
    """Deterministic swap-invariant Restart-2 initializer for nonlinear k >= 3."""
    spec = CATALOG_BY_ID[type_id]
    theta0 = spec.midpoints_array().copy()
    for s_idx in spec.shape_param_indices:
        p_spec = spec.params[s_idx]
        theta0[s_idx] = min(p_spec.hi, max(p_spec.lo, 0.75 * p_spec.mid + 0.25 * p_spec.hi))
    return theta0


def _normalized_l2_to_mid(type_id: int, params: Sequence[float]) -> float:
    spec = CATALOG_BY_ID[type_id]
    mids = spec.midpoints_array()
    half_spans = spec.half_spans_array()
    z = (np.asarray(params, dtype=np.float64) - mids) / half_spans
    return float(np.sum(z * z))


def fit_template_surrogate_and_decode(
    type_id: int,
    semantic_roles: Tuple[int, ...],
    orbit_members: Tuple[OrbitMember, ...],
    is_semantic_reversed_singleton: bool,
    source_tag: str,
    ref_index: Optional[int],
    dictionary: CodingDictionary,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    max_fg_evals_override: Optional[int] = None,
    max_iter_override: Optional[int] = None,
    max_ls_override: Optional[int] = None,
    train_uids_sha256: str = "",
) -> FitResult:
    """Execute deterministic continuous surrogate L-BFGS-B + wire-decoded finalization.

    Parameters:
    - `semantic_roles`: data-canonical semantic role tuple used for fitting.
    - `orbit_members`: wire-ready sorted OrbitMember tuple (len==1 singleton or len>=2 orbit).
    - `is_semantic_reversed_singleton`: if True (singleton 2u/3a where semantic a > b),
      applies S_t(theta_q) before wire encoding so ascending role_map decodes identically!
    """
    spec = CATALOG_BY_ID[type_id]
    bounds = spec.bounds_list()
    n_restarts = spec.n_restarts
    total_fg_cap = U6_MAX_SURROGATE_FG_PER_SOLVE if max_fg_evals_override is None else int(max_fg_evals_override)
    per_restart_cap = total_fg_cap if n_restarts == 1 else max(1, total_fg_cap // n_restarts)

    inits = [_ridge_screening_init(type_id, semantic_roles, X_tr, y_tr)]
    if n_restarts == 2:
        inits.append(_restart2_init(type_id))

    decoded_eval_cache: Dict[str, Tuple[ModelState, str, int, str, float, float, Optional[Tuple[float, ...]]]] = {}
    cand_evals_charged = 0
    total_fg_used = 0
    last_optimizer_message = ""

    def eval_quantized_candidate(
        theta_cont: np.ndarray,
    ) -> Tuple[ModelState, str, int, str, float, float, Optional[Tuple[float, ...]]]:
        nonlocal cand_evals_charged
        theta_q = spec.quantize_params(theta_cont)
        theta_wire = spec.apply_swap(theta_q) if (len(orbit_members) == 1 and is_semantic_reversed_singleton) else theta_q
        br = BranchState(
            source_tag=source_tag,
            type_id=type_id,
            orbit=orbit_members,
            params=theta_wire,
            guard_clauses=(),
            ref_index=ref_index,
            refit_flag=True,
        )
        m_raw = ModelState(branches=(br,))
        bits = encode_bits(m_raw, dictionary)
        if bits in decoded_eval_cache:
            return decoded_eval_cache[bits]
        m_dec = decode_bits(bits, dictionary)
        framed = pack_framed_bytes(bits)
        sha = hashlib.sha256(framed).hexdigest()
        cand_evals_charged += 1
        # Single-pass wire-decoded prediction: reuse exact TRAIN residual vector (V6 §2.3)!
        pred_dec = predict_decoded_model(m_dec, X_tr)
        if np.all(np.isfinite(pred_dec)):
            res_dec = y_tr - pred_dec
            j_dec = decoded_fit_objective_bits_from_residuals(m_dec, res_dec)
            rob = robust_residual_scale(res_dec)
            res_tup: Optional[Tuple[float, ...]] = tuple(float(v) for v in res_dec)
        else:
            j_dec = math.inf
            rob = math.inf
            res_tup = None
        rec = (m_dec, bits, len(bits), sha, j_dec, rob, res_tup)
        decoded_eval_cache[bits] = rec
        return rec

    ok_candidates: List[Tuple[float, float, int, Tuple[ModelState, str, int, str, float, float, Optional[Tuple[float, ...]]]]] = []
    trunc_candidates: List[Tuple[float, float, int, Tuple[ModelState, str, int, str, float, float, Optional[Tuple[float, ...]]]]] = []

    for r_idx, theta_init in enumerate(inits):
        try:
            init_rec = eval_quantized_candidate(theta_init)
        except Exception:
            continue
        j_init_dec = init_rec[4]
        if not math.isfinite(j_init_dec):
            continue

        budget = HardEvalBudget(per_restart_cap)

        def obj_fg(th: np.ndarray) -> Tuple[float, np.ndarray]:
            return fit_objective_bits_and_grad(type_id, semantic_roles, th, X_tr, y_tr)

        converged_ok = False
        aborted_nonfinite = False
        best_theta_cont = theta_init.copy()

        try:
            max_it = per_restart_cap if max_iter_override is None else int(max_iter_override)
            options = {"maxfun": per_restart_cap + 10, "maxiter": max_it, "ftol": 1e-10, "gtol": 1e-7}
            if max_ls_override is not None:
                options["maxls"] = int(max_ls_override)
            res = minimize(
                budget.wrap(obj_fg),
                theta_init,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=options,
            )
            last_optimizer_message = str(res.message)
            if bool(res.success) and not budget.budget_hit:
                converged_ok = True
            if res.x is not None and np.all(np.isfinite(res.x)):
                best_theta_cont = np.clip(np.asarray(res.x, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
            elif budget.best_theta is not None:
                best_theta_cont = budget.best_theta
        except _BudgetExceeded:
            converged_ok = False
            if budget.best_theta is not None:
                best_theta_cont = budget.best_theta
        except (FloatingPointError, ValueError, ZeroDivisionError, OverflowError):
            aborted_nonfinite = True
            if budget.best_theta is not None:
                best_theta_cont = budget.best_theta
        finally:
            total_fg_used += budget.used

        if aborted_nonfinite and budget.best_theta is None:
            continue

        try:
            end_rec = eval_quantized_candidate(best_theta_cont)
        except Exception:
            continue

        j_end_dec = end_rec[4]
        if not math.isfinite(j_end_dec) or j_end_dec > j_init_dec + 1e-9:
            # If the continuous step worsened after grid snapping, check if init itself is valid on non-aborted
            continue

        l2_mid = _normalized_l2_to_mid(type_id, end_rec[0].primary_branch.params)
        key_tuple = (round(j_end_dec, 12), l2_mid, r_idx, end_rec)
        if converged_ok:
            ok_candidates.append(key_tuple)
        else:
            trunc_candidates.append(key_tuple)

    if ok_candidates:
        ok_candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        chosen = ok_candidates[0][3]
        return FitResult(
            status="OK",
            model=chosen[0],
            wire_bits=chosen[1],
            l_pf_bits=chosen[2],
            wire_sha256=chosen[3],
            decoded_j_fit=chosen[4],
            train_rob_err=chosen[5],
            surrogate_fg_evals=total_fg_used,
            candidate_evals_charged=cand_evals_charged,
            last_optimizer_message=last_optimizer_message,
            train_residuals=chosen[6],
            train_uids_sha256=train_uids_sha256,
        )

    if trunc_candidates:
        trunc_candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        chosen = trunc_candidates[0][3]
        return FitResult(
            status="OPT_TRUNCATED",
            model=chosen[0],
            wire_bits=chosen[1],
            l_pf_bits=chosen[2],
            wire_sha256=chosen[3],
            decoded_j_fit=chosen[4],
            train_rob_err=chosen[5],
            surrogate_fg_evals=total_fg_used,
            candidate_evals_charged=cand_evals_charged,
            last_optimizer_message=last_optimizer_message,
            train_residuals=chosen[6],
            train_uids_sha256=train_uids_sha256,
        )

    return FitResult(
        status="OPT_FAILED",
        model=None,
        wire_bits="",
        l_pf_bits=0,
        wire_sha256="",
        decoded_j_fit=math.inf,
        train_rob_err=math.inf,
        surrogate_fg_evals=total_fg_used,
        candidate_evals_charged=cand_evals_charged,
        last_optimizer_message=last_optimizer_message,
        train_residuals=None,
        train_uids_sha256=train_uids_sha256,
    )


# === Exact Distribution-Free Clopper-Pearson Certificate & Empirical Screen (Appendix A.1) ===
def alpha_spend(attempt_m: int, alpha: float = U6_CP_ALPHA) -> float:
    """Sequential alpha-spending alpha_m = alpha / (m * (m + 1)), sum_{m>=1} = alpha."""
    if attempt_m < 1:
        raise ValueError(f"attempt_m must be >= 1, got {attempt_m}")
    return float(alpha) / float(attempt_m * (attempt_m + 1))


def clopper_pearson_lcb(k_successes: int, n_val: int, attempt_m: int, alpha: float = U6_CP_ALPHA) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound on p_in."""
    if n_val < 1:
        return 0.0
    if k_successes <= 0:
        return 0.0
    if k_successes > n_val:
        raise ValueError(f"k_successes {k_successes} > n_val {n_val}")
    a_m = alpha_spend(attempt_m, alpha=alpha)
    return float(scipy_beta.ppf(a_m, k_successes, n_val - k_successes + 1))


@dataclass(frozen=True)
class CertEvaluation:
    attempt_m: int
    n_val: int
    k_in_tol: int
    alpha_m: float
    p_lcb: float
    rob_rms_val: float
    formal_cp_pass: bool
    empirical_rms_pass: bool
    certified: bool


def evaluate_holdout_certification(
    y_val: np.ndarray,
    y_pred_val: np.ndarray,
    attempt_m: int,
    tol: float = U6_TOL,
    p0: float = U6_CP_P0,
    alpha: float = U6_CP_ALPHA,
    emp_mult: float = U6_EMP_RMS_SCREEN_MULT,
) -> CertEvaluation:
    """Evaluate BOTH formal Clopper-Pearson bound AND empirical trimmed-RMS screen."""
    y_val = np.asarray(y_val, dtype=np.float64).ravel()
    y_pred_val = np.asarray(y_pred_val, dtype=np.float64).ravel()
    n_val = int(y_val.size)
    a_m = alpha_spend(attempt_m, alpha=alpha)
    if n_val == 0 or not np.all(np.isfinite(y_pred_val)):
        return CertEvaluation(attempt_m, n_val, 0, a_m, 0.0, math.inf, False, False, False)
    res = y_val - y_pred_val
    k_in = int(np.sum(np.abs(res) <= tol))
    p_lcb = clopper_pearson_lcb(k_in, n_val, attempt_m, alpha=alpha)
    rob_val = robust_residual_scale(res)
    cp_ok = p_lcb >= p0
    emp_ok = rob_val <= (emp_mult * tol)
    return CertEvaluation(
        attempt_m=attempt_m,
        n_val=n_val,
        k_in_tol=k_in,
        alpha_m=a_m,
        p_lcb=p_lcb,
        rob_rms_val=rob_val,
        formal_cp_pass=cp_ok,
        empirical_rms_pass=emp_ok,
        certified=bool(cp_ok and emp_ok),
    )
