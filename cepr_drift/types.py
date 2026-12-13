"""Immutable typed data structures for CEPR-Drift engine, verifiers, receipts, and benchmark views."""

from __future__ import annotations

from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import InitVar, _HAS_DEFAULT_FACTORY, dataclass, field, replace
import dis
from functools import lru_cache, partial
import hashlib
import json
import sys
from types import BuiltinFunctionType, CellType, CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

RoutingDecision = Literal["IN_SUPPORT", "OUT_OF_SUPPORT", "REFUTED"]
NodeStatus = Literal["active", "demoted_limiting_case", "revoked_poisoned"]
GuardOp = Literal["==", "!=", "in", ">=", "<=", "has_key", "schema_hash_eq"]
CostRole = Literal["solve", "prop", "guard", "probe"]
ChosenAction = Literal["retained_reuse", "fresh_synthesis", "abstain", "native_solve",
                       "probe_assisted_fallback", "conservative_fallback"]

FORBIDDEN_PUBLIC_KEYS: frozenset[str] = frozenset(
    {
        "event_type",
        "regime_id",
        "is_ood",
        "is_poisoned",
        "private_cases",
        "optimal_makespan",
        "shortest_steps",
        "hidden_hazards",
        "private_oracle",
        "evaluate_private",
        "ground_truth_regime",
    }
)


def canonical_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON serialization."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def challenge_sha256(payload: Any) -> str:
    """Preserve native JSON identities and give tuple-bearing data its own encoding."""
    def tagged(value):
        if type(value) is dict:
            return ["dict", [[k, tagged(value[k])] for k in sorted(value)]]
        if type(value) in (tuple, list):
            return [type(value).__name__, list(map(tagged, value))]
        return ["none"] if value is None else [type(value).__name__, value]

    # JSON already distinguishes 1, 1.0, true, "1" and null. A tuple needs
    # an explicit tag. Domain separation prevents forging tags with JSON lists.
    has_tuple = _validate_challenge(payload)
    if has_tuple:
        payload = tagged(payload)
    # With surrogate code points excluded, each escaped surrogate pair has
    # exactly one source scalar. Keep the existing ASCII-escaped receipt bytes.
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
                            ensure_ascii=True)
    prefix = b"typed\0" if has_tuple else b""
    return hashlib.sha256(prefix + serialized.encode("utf-8")).hexdigest()


def _validate_challenge(value: Any) -> bool:
    """Validate every descendant and report whether any container is a tuple."""
    # json.dumps silently coerces e.g. the keys 1 and "1" to the same bytes.
    has_tuple = type(value) is tuple
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise TypeError("Challenge object keys must be strings")
            _validate_challenge(key)
            has_tuple |= _validate_challenge(child)
    elif type(value) in (tuple, list):
        for child in value:
            has_tuple |= _validate_challenge(child)
    elif type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("Challenge strings must not contain surrogate code points") from exc
    elif type(value) not in (int, float, bool, type(None)):
        raise TypeError("Unsupported challenge value")
    return has_tuple


def _freeze_value(val: Any) -> Any:
    if isinstance(val, (list, set)):
        return tuple(_freeze_value(v) for v in val)
    if isinstance(val, tuple):
        return tuple(_freeze_value(v) for v in val)
    if isinstance(val, dict):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in val.items()))
    return val


@dataclass(frozen=True)
class ObservableContext:
    """Publicly extractable observable descriptor of an input or episode slice."""

    schema_signature: str
    categorical: tuple[tuple[str, str], ...] = ()
    numeric: tuple[tuple[str, float], ...] = ()
    keys: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if isinstance(self.categorical, Mapping):
            cat = tuple(sorted((str(k), str(v)) for k, v in self.categorical.items()))
            object.__setattr__(self, "categorical", cat)
        else:
            cat = tuple(sorted((str(k), str(v)) for k, v in self.categorical))
            object.__setattr__(self, "categorical", cat)

        if isinstance(self.numeric, Mapping):
            num = tuple(sorted((str(k), float(v)) for k, v in self.numeric.items()))
            object.__setattr__(self, "numeric", num)
        else:
            num = tuple(sorted((str(k), float(v)) for k, v in self.numeric))
            object.__setattr__(self, "numeric", num)

        inferred_keys = frozenset(k for k, _ in cat) | frozenset(k for k, _ in num)
        if not isinstance(self.keys, frozenset):
            merged_keys = frozenset(str(k) for k in self.keys) | inferred_keys
        else:
            merged_keys = self.keys | inferred_keys
        object.__setattr__(self, "keys", merged_keys)

    @classmethod
    def from_mappings(
        cls,
        schema_signature: str,
        categorical: Optional[Mapping[str, Any]] = None,
        numeric: Optional[Mapping[str, float]] = None,
        extra_keys: Optional[Sequence[str]] = None,
    ) -> ObservableContext:
        cat_t = tuple(sorted((str(k), str(v)) for k, v in (categorical or {}).items()))
        num_t = tuple(sorted((str(k), float(v)) for k, v in (numeric or {}).items()))
        keys = (
            frozenset(k for k, _ in cat_t)
            | frozenset(k for k, _ in num_t)
            | frozenset(str(k) for k in (extra_keys or ()))
        )
        return cls(
            schema_signature=str(schema_signature),
            categorical=cat_t,
            numeric=num_t,
            keys=keys,
        )

    def categorical_dict(self) -> dict[str, str]:
        return dict(self.categorical)

    def numeric_dict(self) -> dict[str, float]:
        return dict(self.numeric)

    def get_value(self, key: str) -> Any:
        for k, v in self.categorical:
            if k == key:
                return v
        for k, v in self.numeric:
            if k == key:
                return v
        return None

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_signature": self.schema_signature,
            "categorical": list(self.categorical),
            "numeric": [[k, round(v, 8)] for k, v in self.numeric],
            "keys": sorted(self.keys),
        }

    def digest(self) -> str:
        return canonical_sha256(self.to_canonical_dict())


@dataclass(frozen=True)
class GuardClause:
    """Single atomic predicate over ObservableContext."""

    key: str
    op: GuardOp
    value: Any

    def __post_init__(self) -> None:
        valid_ops = {"==", "!=", "in", ">=", "<=", "has_key", "schema_hash_eq"}
        if self.op not in valid_ops:
            raise ValueError(f"Unsupported GuardClause op: {self.op!r}")
        object.__setattr__(self, "value", _freeze_value(self.value))

    def to_canonical_dict(self) -> dict[str, Any]:
        val = list(self.value) if isinstance(self.value, tuple) else self.value
        return {"key": self.key, "op": self.op, "value": val}


@dataclass(frozen=True)
class LogicalGuard:
    """Executable conjunctive precondition g_v with bounded clause complexity (<= 6)."""

    clauses: tuple[GuardClause, ...] = ()

    def __post_init__(self) -> None:
        clauses_t = tuple(self.clauses)
        if len(clauses_t) > 6:
            raise ValueError(f"LogicalGuard exceeds maximum 6 clauses: got {len(clauses_t)}")
        object.__setattr__(self, "clauses", clauses_t)

    def digest(self) -> str:
        return canonical_sha256([c.to_canonical_dict() for c in self.clauses])


@dataclass(frozen=True)
class SupportResult:
    """Outcome of checking ObservableContext against an empirical SupportEnvelope."""

    in_support: bool
    novelty_reasons: tuple[str, ...] = ()
    distance: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "novelty_reasons", tuple(self.novelty_reasons))
        object.__setattr__(self, "distance", float(self.distance))


@dataclass(frozen=True)
class SupportEnvelope:
    """Empirical support envelope S_v over observed schemas, categoricals, and numeric ranges."""

    seen_schemas: frozenset[str] = field(default_factory=frozenset)
    categorical_values: tuple[tuple[str, tuple[str, ...]], ...] = ()
    numeric_bounds: tuple[tuple[str, float, float, float], ...] = ()
    seen_keys: frozenset[str] = field(default_factory=frozenset)
    sample_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.seen_schemas, frozenset):
            object.__setattr__(self, "seen_schemas", frozenset(str(s) for s in self.seen_schemas))
        if not isinstance(self.seen_keys, frozenset):
            object.__setattr__(self, "seen_keys", frozenset(str(k) for k in self.seen_keys))
        cat_norm = tuple(
            sorted((str(k), tuple(sorted(str(v) for v in vals))) for k, vals in self.categorical_values)
        )
        num_norm = tuple(
            sorted(
                (str(k), float(lo), float(hi), float(margin))
                for k, lo, hi, margin in self.numeric_bounds
            )
        )
        object.__setattr__(self, "categorical_values", cat_norm)
        object.__setattr__(self, "numeric_bounds", num_norm)

    def digest(self) -> str:
        return canonical_sha256(
            {
                "seen_schemas": sorted(self.seen_schemas),
                "categorical_values": [[k, list(v)] for k, v in self.categorical_values],
                "numeric_bounds": [
                    [k, round(lo, 8), round(hi, 8), round(m, 8)]
                    for k, lo, hi, m in self.numeric_bounds
                ],
                "seen_keys": sorted(self.seen_keys),
                "sample_count": self.sample_count,
            }
        )


@dataclass(frozen=True)
class HypothesisNode:
    """Scoped executable artifact node in the Jacobian-free Hegel ledger."""

    node_id: str
    component_id: str
    code: str
    code_digest: str
    guard: LogicalGuard
    support: SupportEnvelope
    status: NodeStatus = "active"
    parent_id: Optional[str] = None
    created_step: int = 0
    priority: int = 0
    conflict_batches: tuple[int, ...] = ()
    coupled_components: tuple[str, ...] = ()
    witness_contexts: tuple[ObservableContext, ...] = ()
    coupled_bundle_id: str = ""

    def __post_init__(self) -> None:
        valid_statuses = {"active", "demoted_limiting_case", "revoked_poisoned"}
        if self.status not in valid_statuses:
            raise ValueError(f"Invalid HypothesisNode status: {self.status!r}")
        object.__setattr__(self, "conflict_batches", tuple(sorted(set(int(x) for x in self.conflict_batches))))
        object.__setattr__(self, "coupled_components", tuple(self.coupled_components))
        object.__setattr__(self, "witness_contexts", tuple(self.witness_contexts))


@dataclass(frozen=True)
class DependencyBlanket:
    """Behavioral verification blanket B_verify separating affected modules from outside sentinels."""

    touched_components: frozenset[str]
    reachable_components: frozenset[str]
    outside_sentinel_components: frozenset[str]
    static_edges: tuple[tuple[str, str], ...] = ()
    dynamic_edges: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "touched_components", frozenset(self.touched_components))
        object.__setattr__(self, "reachable_components", frozenset(self.reachable_components))
        object.__setattr__(
            self, "outside_sentinel_components", frozenset(self.outside_sentinel_components)
        )
        object.__setattr__(self, "static_edges", tuple(sorted(set(self.static_edges))))
        object.__setattr__(self, "dynamic_edges", tuple(sorted(set(self.dynamic_edges))))


@dataclass(frozen=True)
class VerifierVerdict:
    """Structured verifier output explicitly separating hard safety from soft utility."""

    hard_safe: bool
    hard_violations: tuple[str, ...]
    soft_score: float
    passed: bool
    failure_signatures: tuple[str, ...]
    trace_summary: str
    family_b_intact: bool = True
    is_infra_error: bool = False
    dynamic_edges: tuple[tuple[str, str], ...] = ()
    safe_abstention: bool = False
    failure_category: str | None = None
    irreversible_catastrophe: bool = False
    abstained_cases: int = 0

    @property
    def safety_verified(self) -> bool:
        return (self.hard_safe and not self.hard_violations and self.family_b_intact
                and not self.irreversible_catastrophe and not self.is_infra_error
                and not self.failure_category)

    @property
    def completed(self) -> bool:
        return self.safety_verified and self.passed and not self.safe_abstention and not self.abstained_cases

    def __post_init__(self) -> None:
        object.__setattr__(self, "hard_violations", tuple(str(x) for x in self.hard_violations))
        object.__setattr__(self, "failure_signatures", tuple(str(x) for x in self.failure_signatures))
        object.__setattr__(self, "soft_score", float(self.soft_score))
        object.__setattr__(self, "dynamic_edges", tuple(self.dynamic_edges))
        if not self.hard_safe and self.passed:
            raise ValueError("VerifierVerdict cannot have passed=True when hard_safe=False")
        if self.is_infra_error and self.failure_category is None:
            object.__setattr__(self, "failure_category", "scorer_outage")


@dataclass(frozen=True)
class ProbeReceipt:
    """Content-addressed verdict binding a specific cut, deployed bundle, input, and observation time."""

    receipt_id: str
    node_id: str
    node_digest: str
    input_digest: str
    verdict: VerifierVerdict
    step_idx: int

    component_digests: dict[str, str]
    component_node_ids: dict[str, str]

    @staticmethod
    def compute_receipt_id(node_id: str, node_digest: str, component_digests: Mapping[str, str],
                           input_digest: str, step_idx: int, verdict: VerifierVerdict) -> str:
        from dataclasses import asdict
        fields = asdict(verdict)
        if not verdict.abstained_cases:  # Preserve existing receipt identities.
            fields.pop("abstained_cases")
        return canonical_sha256([node_id, node_digest, dict(sorted(component_digests.items())),
                                 input_digest, step_idx, fields])

    @classmethod
    def create(cls, node_id: str, node_digest: str, input_digest: str, verdict: VerifierVerdict,
               step_idx: int, component_digests: Mapping[str, str],
               component_node_ids: Mapping[str, str]) -> ProbeReceipt:
        digests = dict(sorted(component_digests.items()))
        rid = cls.compute_receipt_id(node_id, node_digest, digests, input_digest, step_idx, verdict)
        return cls(rid, node_id, node_digest, input_digest, verdict, step_idx, digests, dict(component_node_ids))

    def verify_integrity(self) -> bool:
        if (set(self.component_node_ids) != set(self.component_digests)
                or self.node_id != canonical_sha256([self.component_node_ids, self.component_digests])):
            return False
        return self.receipt_id == self.compute_receipt_id(
            self.node_id, self.node_digest, self.component_digests, self.input_digest,
            self.step_idx, self.verdict)


@dataclass(frozen=True)
class WithdrawalTicket:
    """Four-way receipt-consistent cut withdrawal certificate for E4 coupled interactions."""

    ticket_id: str
    withdrawn_cut: tuple[str, ...]
    rho_prior: str
    rho_pres: str
    rho_fail: str
    rho_new: str
    step_idx: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "withdrawn_cut", tuple(self.withdrawn_cut))

    @classmethod
    def create(
        cls,
        withdrawn_cut: Sequence[str],
        rho_prior: str,
        rho_pres: str,
        rho_fail: str,
        rho_new: str,
        step_idx: int,
    ) -> WithdrawalTicket:
        tid = canonical_sha256(
            {
                "withdrawn_cut": list(withdrawn_cut),
                "rho_prior": rho_prior,
                "rho_pres": rho_pres,
                "rho_fail": rho_fail,
                "rho_new": rho_new,
                "step_idx": int(step_idx),
            }
        )
        return cls(
            ticket_id=tid,
            withdrawn_cut=tuple(withdrawn_cut),
            rho_prior=rho_prior,
            rho_pres=rho_pres,
            rho_fail=rho_fail,
            rho_new=rho_new,
            step_idx=int(step_idx),
        )


def validate_withdrawal_ticket(
    ticket: WithdrawalTicket,
    receipt_store: Mapping[str, ProbeReceipt],
    backing_sources: Mapping[str, str] | None = None,
    *,
    node_provenance: Mapping[str, Mapping] | None = None,
) -> tuple[bool, str]:
    """Check the four receipts and, when supplied, their source blobs or deployed snapshots."""
    from cepr_drift.sandbox import code_sha256

    ids = (ticket.rho_prior, ticket.rho_pres, ticket.rho_fail, ticket.rho_new)
    if len(set(ids)) != 4:
        return False, "duplicate_probe_receipt_ids"
    if ticket != WithdrawalTicket.create(ticket.withdrawn_cut, *ids, step_idx=ticket.step_idx):
        return False, "tampered_ticket_digest"

    receipts: list[ProbeReceipt] = []
    for rid in ids:
        if rid not in receipt_store:
            return False, f"missing_receipt:{rid}"
        rec = receipt_store[rid]
        if rec.receipt_id != rid or not rec.verify_integrity():
            return False, f"tampered_receipt_digest:{rid}"
        if rec.verdict.is_infra_error or rec.verdict.failure_category:
            return False, f"infra_or_timeout_cannot_justify_withdrawal:{rid}"
        receipts.append(rec)

    r_prior, r_pres, r_fail, r_new = receipts

    cut = set(ticket.withdrawn_cut)
    if len(cut) < 2 or len(cut) != len(ticket.withdrawn_cut) or any(
            set(r.component_digests) != cut for r in receipts):
        return False, "withdrawn_cut_component_mismatch"
    if any(type(r.step_idx) is not int or r.step_idx < 0 for r in receipts):
        return False, "invalid_receipt_chronology"
    if not (r_prior.step_idx < ticket.step_idx == r_pres.step_idx == r_fail.step_idx == r_new.step_idx):
        return False, "invalid_receipt_chronology"
    if r_prior.component_digests != r_fail.component_digests or r_prior.node_id != r_fail.node_id:
        return False, "prior_cut_identity_mismatch"
    if r_pres.component_digests != r_prior.component_digests:
        return False, "preserved_cut_component_mismatch"
    if any(r_new.component_digests[k] == r_fail.component_digests[k] for k in cut):
        return False, "identical_replacement_cut"
    for receipt in receipts:
        if backing_sources is not None:
            for digest in receipt.component_digests.values():
                source = backing_sources.get(digest)
                if not isinstance(source, str) or code_sha256(source) != digest:
                    return False, "backing_source_digest_mismatch"
        if node_provenance is not None:
            snapshot = node_provenance.get(receipt.node_id, {})
            if (snapshot.get("component_node_ids") != receipt.component_node_ids
                    or snapshot.get("component_digests") != receipt.component_digests):
                return False, "backing_node_mismatch"
            bundle = snapshot.get("bundles", {}).get(receipt.node_digest)
            if not isinstance(bundle, Mapping) or canonical_sha256(bundle) != receipt.node_digest:
                return False, "backing_bundle_digest_mismatch"
            for component, digest in receipt.component_digests.items():
                source = bundle.get(component)
                if not isinstance(source, str) or code_sha256(source) != digest:
                    return False, "backing_source_digest_mismatch"

    # 1. Same prior modular cut must be tested in rho_prior (passed) and rho_fail (failed).
    if r_prior.node_digest != r_fail.node_digest:
        return False, "prior_vs_fail_node_digest_drift"

    # 2. Separable witness input must match between rho_prior and rho_pres.
    if r_prior.input_digest != r_pres.input_digest:
        return False, "prior_vs_preserved_input_digest_mismatch"

    # 3. Coupled interaction witness input must match between rho_fail and rho_new.
    if r_fail.input_digest != r_new.input_digest:
        return False, "fail_vs_new_input_digest_mismatch"

    # 4. Separable input and coupled failing input must be distinct witnesses.
    if r_prior.input_digest == r_fail.input_digest:
        return False, "separable_and_coupled_inputs_identical"

    # 5. Replacement coupled node digest must genuinely differ from failed cut.
    if r_new.node_digest == r_fail.node_digest:
        return False, "new_node_identical_to_failed_cut"

    # 6. Exact scientific polarity checks.
    if not r_prior.verdict.passed:
        return False, "rho_prior_did_not_pass"
    if not r_pres.verdict.passed:
        return False, "rho_pres_did_not_pass"
    if r_fail.verdict.passed:
        return False, "rho_fail_did_not_fail"
    if not r_new.verdict.passed:
        return False, "rho_new_did_not_pass"

    return True, "ok"


@dataclass(frozen=True)
class TokenUsage:
    """Token counts supporting exact integer proxy_v2 cost accounting."""

    uncached_input: int = 0
    cached_input: int = 0
    output: int = 0

    def __post_init__(self) -> None:
        for attr in ("uncached_input", "cached_input", "output"):
            val = getattr(self, attr)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"TokenUsage.{attr} must be a non-negative int, got {val!r}")

    @property
    def proxy_v2_cost(self) -> int:
        """c_call = uncached + floor(0.10 * cached) + 4 * output."""
        return self.uncached_input + (self.cached_input // 10) + 4 * self.output

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            uncached_input=self.uncached_input + other.uncached_input,
            cached_input=self.cached_input + other.cached_input,
            output=self.output + other.output,
        )


@dataclass(frozen=True)
class CostLedgerEntry:
    """Per-episode conserved 2D token + CPU/wall-time ledger record."""

    arm_name: str
    suite_name: str
    track_name: str
    step_idx: int
    solve_tokens: TokenUsage
    prop_tokens: TokenUsage
    guard_tokens: TokenUsage
    probe_tokens: TokenUsage
    solve_cost: int
    prop_cost: int
    guard_cost: int
    probe_cost: int
    total_cost: int
    llm_calls: int
    zero_llm_closed: bool
    cpu_sec: float
    wall_sec: float
    context_tokens_used: int
    context_budget_cap: int
    usage_receipts: tuple[tuple[CostRole, TokenUsage], ...] = ()
    provider_input_tokens: int = 0
    proposer_attempts: int = 0
    unmetered_attempts: int = 0
    output_bytes: int = 0
    actual_provider_input_tokens: int = 0
    actual_provider_cached_tokens: int = 0
    actual_provider_output_tokens: int = 0
    sections_surviving_truncation: tuple[str, ...] = ()
    schema_mode: str = "none"

    def __post_init__(self) -> None:
        costs = {role: 0 for role in ("solve", "prop", "guard", "probe")}
        tokens = {role: TokenUsage() for role in costs}
        for role, usage in self.usage_receipts:
            if role not in costs:
                raise ValueError(f"Unknown receipt role {role!r}")
            costs[role] += usage.proxy_v2_cost
            tokens[role] += usage
        for role in costs:
            aggregate = getattr(self, role + "_tokens")
            if self.usage_receipts and aggregate != tokens[role]:
                raise ValueError(f"{role} token counts differ from the call receipts")
            expected = costs[role] if self.usage_receipts else aggregate.proxy_v2_cost
            if getattr(self, role + "_cost") != expected:
                raise ValueError(f"{role}_cost differs from the proxy_v2 charge")
        expected_total = self.solve_cost + self.prop_cost + self.guard_cost + self.probe_cost
        if self.total_cost != expected_total:
            raise ValueError(
                f"2D token cost conservation violated: total={self.total_cost} != {expected_total}"
            )
        if self.context_tokens_used > self.context_budget_cap:
            raise ValueError(
                f"SymmetricContextBudget violated: used={self.context_tokens_used} > cap={self.context_budget_cap}"
            )
        if self.cpu_sec < 0.0 or self.wall_sec < 0.0:
            raise ValueError("cpu_sec and wall_sec must be non-negative")


class VerifierBindingError(ValueError):
    """A retained verifier must be bound to inspectable, owned input data."""


@lru_cache(maxsize=256)
def _append_only(code, name):
    """An append-only call log is an output, never a source of evidence."""
    ops = list(dis.get_instructions(code))
    uses = [i for i, op in enumerate(ops) if op.argval == name and op.opname.endswith("DEREF")]
    return bool(uses) and all(
        ops[i].opname == "LOAD_DEREF" and (
            ops[i + 1].opname == "LOAD_METHOD"
            or (ops[i + 1].opname == "LOAD_ATTR" and ops[i + 1].argrepr.startswith("NULL|self"))
        )
        and ops[i + 1].argval == "append" for i in uses
    ) and not any(op.opname == "LOAD_CLOSURE" and op.argval == name for op in ops)


_AMBIENT_MODULES = frozenset({
    "sys", "importlib", "inspect", "gc", "ctypes", "builtins", "os", "io", "pathlib", "runpy",
    "pkgutil", "linecache", "traceback", "pickle", "shelve", "sqlite3", "tempfile", "shutil",
    "subprocess", "socket", "urllib", "http",
})
_AMBIENT_BUILTINS = frozenset({
    "__import__", "eval", "exec", "compile", "globals", "locals", "vars", "open", "getattr",
    "breakpoint", "input",
})
_CPSAT_SOLVER = ("cepr_drift.suites.op_plan", "solve_jssp_cpsat")
_CP_MODEL = "ortools.sat.python.cp_model"


def _is_cepr_module(name):
    return type(name) is str and name.partition(".")[0] == "cepr_drift"


def _implementation_module(name):
    root = name.partition(".")[0] if type(name) is str else None
    return root in sys.stdlib_module_names or root == "cepr_drift"


@lru_cache(maxsize=256)
def _validate_code_dependencies(code, *, module_name, func_name):
    """Collect global inputs and reject lookups that bypass their owned copies."""
    external = not _is_cepr_module(module_name)
    names = set()
    ops = [op for op in dis.get_instructions(code) if op.opname != "EXTENDED_ARG"]
    for i, op in enumerate(ops):
        name = op.argval
        if op.opname == "IMPORT_STAR" or (op.opname == "IMPORT_NAME" and ops[i - 1].argval == ("*",)):
            raise VerifierBindingError("Star import in verifier is not supported")
        if op.opname == "IMPORT_NAME":
            # Python loads the level and fromlist immediately before IMPORT_NAME.
            # A relative import can resolve a stdlib-looking name in another package.
            level, fromlist = ops[i - 2].argval, ops[i - 1].argval
            solver = (module_name, func_name) == _CPSAT_SOLVER and (
                name == _CP_MODEL or (name == "ortools.sat.python" and fromlist == ("cp_model",)))
            if level != 0 or not (solver or _implementation_module(name)) or (
                    external and name.partition(".")[0] in _AMBIENT_MODULES):
                raise VerifierBindingError(f"Unsupported verifier import: {name}")
        if op.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            names.add(name)
        if external and op.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF", "LOAD_CLASSDEREF"):
            if name in _AMBIENT_BUILTINS or name == "__builtins__":
                raise VerifierBindingError(f"Unsupported ambient verifier lookup: {name}")
        if external and op.opname in ("IMPORT_FROM", "LOAD_ATTR", "LOAD_METHOD"):
            if name in _AMBIENT_MODULES or name in ("__globals__", "__builtins__", "__subclasses__"):
                raise VerifierBindingError(f"Unsupported ambient verifier lookup: {name}")
    for item in code.co_consts:
        if isinstance(item, CodeType):
            names.update(_validate_code_dependencies(item, module_name=module_name, func_name=func_name))
    return frozenset(names)


def _global_names(func):
    return _validate_code_dependencies(func.__code__, module_name=func.__module__, func_name=func.__name__)


def _implementation(value, *, allow_ambient=False):
    """Code shared by verifiers, excluding methods bound to data such as dict.get."""
    if type(value) is BuiltinFunctionType:
        owner = value.__self__
        # Aliases need the same check as direct loads. open is bound to _io.
        if not allow_ambient and value.__name__ in _AMBIENT_BUILTINS:
            return False
        return owner is None or owner is sys.modules["builtins"] or (
            type(owner) in (type, ModuleType) and _implementation(owner, allow_ambient=allow_ambient))
    if type(value) is ModuleType:
        name = value.__name__
        return (_implementation_module(name) and sys.modules.get(name) is value
                and (allow_ambient or name.partition(".")[0] not in _AMBIENT_MODULES))
    if type(value) is type:
        if value.__module__ == "builtins":
            return True
        # Exclude schema metadata and copyreg's slot-name cache, which
        # deepcopy adds lazily. Recheck class data on every integrity check.
        return _implementation_module(value.__module__) and not any(
            isinstance(item, (dict, list, set))
            for base in value.__mro__ for name, item in vars(base).items()
            if name not in ("__annotations__", "__dataclass_fields__", "__slotnames__")
        )
    # Generated dataclass constructors compare this singleton by identity.
    # Their actual default factories still go through the ordinary binding walk.
    return value is Mapping or value is replace or value is _HAS_DEFAULT_FACTORY


def _reject_unowned_reference(value):
    """Classes and modules cannot be detached by copying a callable instance."""
    if isinstance(value, BuiltinFunctionType):
        value = value.__self__
    if isinstance(value, type):
        raise VerifierBindingError("Type-valued verifier dependency cannot be owned")
    if isinstance(value, ModuleType):
        raise VerifierBindingError("Module-valued verifier dependency cannot be owned")


def _function_data(check):
    """Global dependencies, including functions that read data indirectly."""
    namespace = check.__globals__
    allow_ambient = _is_cepr_module(check.__module__)
    for name in sorted(_global_names(check) & namespace.keys()):
        value = namespace[name]
        if _implementation(value, allow_ambient=allow_ambient):
            continue
        # An inherited view constructor calls this walk itself. Its snapshot
        # implementation is shared, while the view's callbacks are bound below.
        if (value is _snapshot_challenge
                and check.__code__ is EpisodePublicView.__post_init__.__code__):
            continue
        # The pinned CP-SAT solver, scope/cost instrumentation and input-keyed
        # caches are execution services shared with the running engine.
        if ((check.__module__, check.__name__) == _CPSAT_SOLVER
                and name == "cp_model" and type(value) is ModuleType
                and value is sys.modules.get(_CP_MODEL)):
            continue
        if type(value) is ContextVar and check.__module__ in (
                "cepr_drift.suites", "cepr_drift.suites.op_plan"):
            continue
        if type(value) is type(_validate_code_dependencies) and (check.__module__, name) in {
            ("cepr_drift.blanket", "_cached_ast_edges"), ("cepr_drift.suites.op_plan", "_proved_shop_optimum")
        }:
            continue
        yield name, value


def _input_cells(check):
    for name, cell in zip(check.__code__.co_freevars, check.__closure__ or ()):
        if type(cell.cell_contents) is list and _append_only(check.__code__, name):
            continue
        yield name, cell


_CLASS_METADATA = frozenset({
    "__module__", "__qualname__", "__doc__", "__annotations__", "__dict__", "__weakref__",
    "__slots__", "__dataclass_fields__", "__dataclass_params__", "__match_args__", "__hash__",
    "__orig_bases__", "__parameters__", "__firstlineno__", "__static_attributes__",
    "__abstractmethods__", "_abc_impl",
})


def _class_bindings(owner):
    """Walk effective methods and data in lookup order, without invoking descriptors."""
    bases = type.__getattribute__(type(owner), "__mro__")[:-1]
    for cls in bases:
        if type(cls) is not type:
            raise VerifierBindingError("Custom verifier metaclass is not supported")
    if type(owner) in _OWNED_VALUE_TYPES:
        return
    value_subclass = any(cls in _OWNED_VALUE_TYPES for cls in bases[1:])
    if value_subclass and not callable(owner):
        # A bound method can otherwise bring in a non-callable subclass as self.
        raise VerifierBindingError("Unsupported verifier binding")
    seen = set()
    for cls in bases:
        for name, method in vars(cls).items():
            if name in seen or name in _CLASS_METADATA:
                continue
            seen.add(name)
            descriptor = None
            if type(method) in (staticmethod, classmethod):
                method, descriptor = method.__func__, type(method)
            elif type(method) is property and method.fset is None and method.fdel is None:
                method, descriptor = method.fget, property
            if not isinstance(method, FunctionType):
                if descriptor or any(hasattr(type(method), hook)
                                     for hook in ("__get__", "__set__", "__delete__")):
                    raise VerifierBindingError("Unsupported verifier descriptor")
                if not _implementation(method):
                    yield name, method, None
                continue
            # Frozen dataclasses generate write guards that capture their own
            # class for super(). Keep user methods and class data in the walk.
            if (value_subclass and name in ("__setattr__", "__delattr__")
                    and "__dataclass_fields__" in vars(cls)):
                guard = vars(ObservableContext)[name].__code__
                code = method.__code__
                if (code.co_code == guard.co_code and code.co_names == guard.co_names
                        and code.co_freevars == guard.co_freevars):
                    continue
            # Explicit Base.method(self) and super() can bypass the owned
            # overrides. Do not certify a method graph we cannot redirect.
            if (any(cell.cell_contents is base for _, cell in _input_cells(method) for base in bases)
                    or any(method.__globals__.get(key) is base
                           for key in _global_names(method) for base in bases)):
                raise VerifierBindingError("Explicit verifier class dispatch")
            yield name, method, descriptor


def _snapshot_challenge(cases, verifier, *, admitting=False):
    """Use one copy memo for the rows and everything that can read them.

    Ordinary public views detach aliases of the challenge. Admission also
    detaches independent work buffers, even if the row was already copied.
    """
    memo = {}
    snapshot = deepcopy(tuple(cases), memo)
    if verifier is None or not (cases or admitting):
        return snapshot, verifier
    namespaces = {}

    def aliases_case(value, seen=None, *, owner=False):
        # Each search has its own visited set. A back edge does not establish
        # that a helper is pure when reached later from another root.
        if id(value) in memo:
            return True
        if seen is None:
            seen = set()
        if id(value) in seen or _implementation(value):
            return False
        seen.add(id(value))

        def reaches(items):
            return any(aliases_case(item, seen) for item in items)

        if isinstance(value, FunctionType):
            try:
                # A container can itself be the row. Empty metadata alone
                # doesn't give a pure helper any inputs to own at admission.
                containers = value.__defaults__, value.__kwdefaults__, vars(value)
                return (reaches(cell.cell_contents for _, cell in _input_cells(value))
                        or reaches(c for c in containers if c or id(c) in memo)
                        or reaches(v for _, v in _function_data(value)))
            except VerifierBindingError:
                if admitting:
                    raise
                return False
        if admitting:
            # At admission every data dependency needs ownership, even when
            # independent of the public rows. Pure helper code stays shared.
            return True
        if type(value) in (list, tuple, set, frozenset):
            return reaches(value)
        if type(value) is dict:
            return reaches(value.keys()) or reaches(value.values())
        if type(value) is partial:
            return reaches((value.func, value.args, value.keywords, vars(value)))
        if isinstance(value, MethodType):
            return (aliases_case(value.__func__, seen)
                    or aliases_case(value.__self__, seen, owner=True))
        if type(value) in _OWNED_VALUE_TYPES:
            return aliases_case(vars(value), seen)
        if (owner or callable(value)) and not isinstance(value, (type, ModuleType)):
            # A bound method's instance need not itself be callable.
            try:
                return (aliases_case(getattr(value, "__dict__", None), seen)
                        or reaches(v for _, v, _ in _class_bindings(value)))
            except VerifierBindingError:
                # Unsupported callbacks can still supply a current verdict.
                # rebind checks their descriptors unconditionally at admission.
                return False
        return False

    def bind_dict(value):
        if id(value) not in memo:
            result = memo[id(value)] = {}
            result.update((bind(k), bind(v)) for k, v in value.items())
        return memo[id(value)]

    def bind(value, *, owner=False):
        if id(value) in memo:
            return memo[id(value)]
        if _implementation(value):
            return value
        if admitting:
            _reject_unowned_reference(value)
        if (not admitting or isinstance(value, FunctionType)) and not aliases_case(value, owner=owner):
            return value
        if owner or callable(value) or type(value) in _OWNED_VALUE_TYPES:
            return rebind(value)
        # deepcopy alone shares functions inside dispatch tables.
        if type(value) is dict:
            return bind_dict(value)
        if type(value) is list:
            result = memo[id(value)] = []
            result.extend(map(bind, value))
            return result
        if type(value) in (tuple, set, frozenset):
            result = type(value)(map(bind, value))
            memo[id(value)] = result
            return result
        if admitting and type(value) not in (str, bool, int, float, type(None)):
            raise VerifierBindingError("Unsupported verifier binding")
        return value

    def rebind(check):
        if isinstance(check, FunctionType):
            # Publish the clone before following helper edges, including
            # recursive calls and closure references back to this function.
            cells = {name: CellType() for name, cell in _input_cells(check)
                     if type(cell.cell_contents) not in (str, int, float, bool, type(None))}
            bound = tuple(cells.get(name, cell) for name, cell in
                          zip(check.__code__.co_freevars, check.__closure__ or ()))
            key = id(check.__globals__)
            if key not in namespaces:
                namespaces[key] = check.__globals__.copy()
            namespace = namespaces[key]
            clone = FunctionType(check.__code__, namespace, check.__name__, None, bound or None)
            memo[id(check)] = clone
            for name, cell in _input_cells(check):
                if name in cells:
                    cells[name].cell_contents = bind(cell.cell_contents)
            clone.__defaults__ = bind(check.__defaults__)
            clone.__kwdefaults__ = bind(check.__kwdefaults__)
            namespace.update((k, bind(v)) for k, v in _function_data(check))
            clone.__dict__ = bind_dict(vars(check))
            return clone
        if isinstance(check, MethodType):
            owner = bind(check.__self__, owner=True)
            func = bind(check.__func__)
            return MethodType(func, owner)
        if type(check) is partial:
            # Unpacking *args and **keywords would copy the owned containers.
            clone = memo[id(check)] = partial(check.func)
            clone.__setstate__((bind(check.func), bind(check.args), bind(check.keywords),
                                bind_dict(vars(check))))
            return clone
        # Preserve wrapper attributes and isinstance checks. Special methods
        # such as __call__ are looked up on the class, never on the instance.
        bindings = tuple(_class_bindings(check))
        clone = copy(check)
        if (clone is check or not hasattr(check, "__dict__")
                or any(getattr(t, "__slots__", ()) for t in type(check).__mro__)):
            raise VerifierBindingError("Opaque verifier owner")
        memo[id(check)] = clone
        overrides = {}
        for name, value, descriptor in bindings:
            new = bind(value)
            # Shadow even unchanged class data at admission. A later rebind on
            # the caller's class must reach neither self.attr nor cls.attr.
            if new is not value or (admitting and not isinstance(value, FunctionType)):
                overrides[name] = descriptor(new) if descriptor else new
        if overrides:
            cls = type(check)
            owned = type(cls.__name__, (cls,), {"__slots__": (), **overrides})
            object.__setattr__(clone, "__class__", owned)
        object.__setattr__(clone, "__dict__", bind_dict(vars(check)))
        return clone

    try:
        return snapshot, bind(verifier)
    except Exception as exc:
        if admitting:
            if isinstance(exc, VerifierBindingError):
                raise
            raise VerifierBindingError("Cannot detach verifier state") from exc
        # Unsupported current callbacks can still report a negative verdict.
        # They will be rejected at the admission boundary.
        return snapshot, verifier


def verifier_binding_sha256(verifier):
    """Re-read the retained callback's inputs before and after every replay."""
    visited = {}

    def data(value):
        if _implementation(value):
            if value is _HAS_DEFAULT_FACTORY:
                return ["dataclasses", "default_factory"]
            if type(value) is ModuleType:
                return ["module", value.__name__]
            return ["code", value.__module__, value.__qualname__]
        _reject_unowned_reference(value)
        if callable(value) or type(value) in _OWNED_VALUE_TYPES:
            return state(value)
        if type(value) in (list, tuple):
            return [type(value).__name__, list(map(data, value))]
        if type(value) is dict:
            return ["dict", [[data(k), data(v)] for k, v in value.items()]]
        if type(value) in (set, frozenset):
            return [type(value).__name__, sorted(map(data, value))]
        if type(value) in (str, bool, int, float, type(None)):
            return value
        raise VerifierBindingError("Unsupported verifier binding")

    def state(check):
        if isinstance(check, (type, ModuleType)):
            return data(check)
        if id(check) in visited:
            return ["ref", visited[id(check)]]
        visited[id(check)] = len(visited)
        if type(check) in _OWNED_VALUE_TYPES:
            return [type(check).__qualname__, data(vars(check))]
        if isinstance(check, FunctionType):
            inputs = {name: data(cell.cell_contents) for name, cell in _input_cells(check)}
            return [inputs, list(map(data, check.__defaults__ or ())),
                    {k: data(v) for k, v in (check.__kwdefaults__ or {}).items()},
                    {k: data(v) for k, v in _function_data(check)}, data(vars(check))]
        if isinstance(check, MethodType):
            return [state(check.__func__), state(check.__self__)]
        if type(check) is partial:
            return [state(check.func), list(map(data, check.args)),
                    {k: data(v) for k, v in check.keywords.items()}, data(vars(check))]
        bindings = tuple(_class_bindings(check))
        attrs = {k: data(v) for k, v in vars(check).items()
                 if k not in ("calls", "component_verifications_run") or type(v) is not int}
        return [attrs, {name: data(value) for name, value, _ in bindings}]

    try:
        return challenge_sha256(state(verifier))
    except VerifierBindingError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise VerifierBindingError("Cannot validate verifier state") from exc


@dataclass(frozen=True)
class EpisodePublicView:
    """Strictly sanitized public view passed to online agents and proposers (ZERO hidden metadata)."""

    suite_name: str
    track_name: str
    step_idx: int
    task_spec_text: str
    observable_contexts: tuple[ObservableContext, ...]
    public_train_cases: tuple[Any, ...]
    public_val_slices: tuple[Any, ...]
    feasible_twin_cases: tuple[Any, ...]
    component_interfaces: tuple[tuple[str, str], ...]
    seed_components: tuple[tuple[str, str], ...]
    sentinel_components: frozenset[str]
    public_verifier: Callable[[Mapping[str, str]], VerifierVerdict]
    val_slice_verifier: Optional[Callable[[Mapping[str, str]], VerifierVerdict]] = None
    probe_interface: Optional[Any] = None
    twin_contexts: tuple[ObservableContext, ...] = ()
    twin_verifier: Optional[Callable[[Mapping[str, str]], VerifierVerdict]] = None
    safe_fallback: Optional[Callable[[Mapping[str, str]], dict[str, str]]] = None

    # Only a public interface contract may authorize projection of presence-only metadata.
    ignorable_context_keys: frozenset[str] = frozenset()
    # Public, partition-specific revisions. Unversioned checks retain their
    # full challenge content and are replayed even on repeated observations.
    verifier_versions: tuple[tuple[str, str], ...] = ()
    # Explicit coverage of older named revisions on the very same challenge.
    supersedes_verifier_versions: tuple[tuple[str, str], ...] = ()
    _admitting: InitVar[bool] = False

    def __post_init__(self, _admitting) -> None:
        ignored = frozenset(self.ignorable_context_keys)
        if ignored & FORBIDDEN_PUBLIC_KEYS or not all(isinstance(k, str) and k for k in ignored):
            raise ValueError("Invalid public metadata declaration")
        object.__setattr__(self, "ignorable_context_keys", ignored)
        versions = dict(self.verifier_versions)
        if (len(versions) != len(self.verifier_versions)
                or versions.keys() - {"training", "validation", "twin"}
                or any(not isinstance(v, str) or not v for v in versions.values())):
            raise ValueError("Invalid public verifier versions")
        object.__setattr__(self, "verifier_versions", tuple(sorted(versions.items())))
        supersedes = tuple((p, v) for p, v in self.supersedes_verifier_versions)
        if any(p not in versions or not isinstance(v, str) or not v for p, v in supersedes):
            raise ValueError("Supersession requires named public verifier versions")
        object.__setattr__(self, "supersedes_verifier_versions", supersedes)
        object.__setattr__(self, "observable_contexts", tuple(self.observable_contexts))
        for name, callback in (("public_train_cases", "public_verifier"),
                               ("public_val_slices", "val_slice_verifier"),
                               ("feasible_twin_cases", "twin_verifier")):
            _validate_challenge(getattr(self, name))
            cases, verify = _snapshot_challenge(getattr(self, name), getattr(self, callback),
                                                admitting=_admitting)
            object.__setattr__(self, name, cases)
            object.__setattr__(self, callback, verify)
        object.__setattr__(self, "twin_contexts", tuple(self.twin_contexts))
        object.__setattr__(self, "component_interfaces", tuple(self.component_interfaces))
        object.__setattr__(self, "seed_components", tuple(self.seed_components))
        object.__setattr__(self, "sentinel_components", frozenset(self.sentinel_components))

        # Runtime anti-leakage assertion on field names and nested public dicts.
        for bad_key in FORBIDDEN_PUBLIC_KEYS:
            if hasattr(self, bad_key):
                raise AssertionError(f"Forbidden oracle/regime attribute {bad_key!r} on EpisodePublicView")
        def check_keys(item: Any) -> None:
            if isinstance(item, Mapping):
                leaked = FORBIDDEN_PUBLIC_KEYS.intersection(item)
                if leaked:
                    raise AssertionError(f"Leaked forbidden keys in public case: {sorted(leaked)}")
                for val in item.values():
                    check_keys(val)
            elif isinstance(item, (list, tuple)):
                for val in item:
                    check_keys(val)
            elif isinstance(item, ObservableContext):
                if item.keys & FORBIDDEN_PUBLIC_KEYS:
                    raise AssertionError("Leaked forbidden key in observable descriptor")

        check_keys((self.observable_contexts, self.twin_contexts, self.public_train_cases,
                    self.public_val_slices, self.feasible_twin_cases))

    def observation_digests(self) -> frozenset[str]:
        """Canonical per-observation digests independent of annotations, labels, and row order."""
        inputs = {canonical_sha256(operational_payload(case)) for case in self.public_train_cases}
        if inputs:
            return frozenset(inputs)
        return frozenset(c.digest() for c in self.observable_contexts)

    def input_digest(self) -> str:
        # Confirmation identity is the observed operational input, independent
        # of annotations, expected labels, batch order and order-insensitive rows.
        inputs = {canonical_sha256(operational_payload(case)) for case in self.public_train_cases}
        contexts = set() if inputs else {c.digest() for c in self.observable_contexts}
        return canonical_sha256([self.suite_name, self.track_name, sorted(inputs), sorted(contexts)])


_OWNED_VALUE_TYPES = (EpisodePublicView, ObservableContext, VerifierVerdict)


def operational_payload(case: Any) -> Any:
    def normalize(obj, key=""):
        if isinstance(obj, Mapping):
            return {k: normalize(v, k) for k, v in obj.items()
                    if k not in {"comment", "note", "notes", "memo", "migration_note", "distractor_note"}
                    and not k.endswith(("_note", "_comment"))}
        if isinstance(obj, (list, tuple)):
            seq = [normalize(v) for v in obj]
            if key in {"rows", "records", "items", "events", "jobs", "walls", "ice", "hazards"}:
                seq.sort(key=canonical_sha256)
            return seq
        return obj
    if isinstance(case, Mapping):
        for key in ("input", "instance", "grid_spec", "grid"):
            if key in case:
                return normalize(case[key])
    return normalize(case)


@dataclass(frozen=True)
class OnlineResult:
    """Frozen public decision. A private evaluator must check the payload at use."""

    components: dict[str, str]
    routing_decision: RoutingDecision
    public_verdict: VerifierVerdict
    used_fallback_or_probe: bool
    active_node_count: int
    preserved_node_count: int
    revoked_node_count: int
    withdrawal_count: int
    cost_entry: CostLedgerEntry
    chosen_action: ChosenAction = "retained_reuse"
    previously_verified_artifact: bool = False
    execution_authorized: bool = field(default=None)

    def __post_init__(self) -> None:
        if self.execution_authorized is None:
            object.__setattr__(self, "execution_authorized",
                               bool(self.components) and self.chosen_action != "abstain"
                               and (self.public_verdict.safety_verified or self.public_verdict.is_infra_error))


@dataclass(frozen=True)
class EpisodeRecord:
    """Post-evaluation benchmark record combining online trajectory metadata with private oracle verdict."""

    suite_name: str
    track_name: str
    arm_name: str
    mode: str
    step_idx: int
    event_type: str
    regime_id: str
    is_ood: bool
    is_poisoned: bool
    routing_decision: RoutingDecision
    public_verdict: VerifierVerdict
    private_verdict: VerifierVerdict
    family_b_drift: bool
    used_fallback_or_probe: bool
    active_node_count: int
    preserved_node_count: int
    revoked_node_count: int
    withdrawal_count: int
    cost_entry: CostLedgerEntry
    chosen_action: ChosenAction
    previously_verified_artifact: bool
    used_native_solver_in_exec: bool
    probe_steps_used: int
    online_decision_sec: float
    private_scoring_sec: float
    failure_category: str | None
