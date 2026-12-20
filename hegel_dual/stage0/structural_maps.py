"""Positive Stage-0 maps B → τ(A), separate from both negative proofs.

The source of each map is already expressed in its translated coordinates.
The positive verifier never receives a witness, evidence store or solver.
Only target_exclusion can combine a map with a live source certificate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from ..adapters.lean435_verifier import Lean435, _term
from ..core.engine import _live
from ..core.schema import (
    ContextRecord, CoreState, EvidenceStatus as S, VerifierReceipt, canonical_semantic_hash,
)


_INPUTS = frozenset({
    "voltage", "cycle_index", "age_days", "cooler", "valve", "pump_leak", "accumulator",
    "batch", "pctid", "month", "floor",
})
_UNITS = MappingProxyType({
    "1": ("scalar", 1), "Hz": ("frequency", 1), "kHz": ("frequency", 1000),
    "A": ("current", 1), "mA": ("current", Fraction(1, 1000)),
    "V": ("voltage", 1), "mV": ("voltage", Fraction(1, 1000)),
    "Pa": ("pressure", 1), "MPa": ("pressure", 1_000_000),
    "W": ("power", 1), "kW": ("power", 1000),
    "Ah": ("charge", 1), "mAh": ("charge", Fraction(1, 1000)),
    "Ω": ("resistance", 1), "kΩ": ("resistance", 1000),
    "μg/m³": ("mass concentration", 1), "mg/m³": ("mass concentration", 1000),
    "mm/day": ("discharge", 1), "m/day": ("discharge", 1000),
    "°C": ("celsius", 1), "m/s²": ("acceleration", 1), "dBm": ("dBm", 1),
})


def _rational(x):
    return type(x) in (int, Fraction)


@dataclass(frozen=True)
class ArenaAClaim:
    """∀ x ∈ domain, guard(x) → slope*x + intercept ≥ lower, in the given unit.

    Guards are exact closed intervals on a single authorized input. The
    coefficients describe a hard contract, never fitted residuals or labels.
    """

    input_field: str
    domain: tuple[Fraction, ...]
    unit: str
    slope: Fraction
    intercept: Fraction
    lower: Fraction = Fraction(0)
    guard: tuple[Fraction, Fraction] | None = None

    def __post_init__(self):
        def rational(value):
            if not _rational(value):
                raise ValueError("an exact rational is required")
            return Fraction(value)

        domain = tuple(sorted(map(rational, self.domain)))
        if len(set(domain)) != len(domain):
            raise ValueError("duplicate domain point")
        object.__setattr__(self, "domain", domain)
        for name in ("slope", "intercept", "lower"):
            object.__setattr__(self, name, rational(getattr(self, name)))
        if self.guard is not None:
            object.__setattr__(self, "guard", tuple(map(rational, self.guard)))

    def in_scope(self, x):
        return self.guard is None or self.guard[0] <= x <= self.guard[1]

    def effective_domain(self):
        return tuple(x for x in self.domain if self.in_scope(x))

    def valid(self):
        return (
            type(self.input_field) is str and self.input_field in _INPUTS
            and type(self.unit) is str and self.unit in _UNITS
            and type(self.domain) is tuple and all(map(_rational, self.domain))
            and len(set(self.domain)) == len(self.domain)
            and all(map(_rational, (self.slope, self.intercept, self.lower)))
            and (self.guard is None or (type(self.guard) is tuple and len(self.guard) == 2
                                       and all(map(_rational, self.guard))))
            and any(map(self.in_scope, self.domain))
        )

    def normalized(self):
        dimension, scale = _UNITS[self.unit]
        return dimension, self.slope * scale, self.intercept * scale, self.lower * scale


@dataclass(frozen=True)
class ArenaAMap:
    source: ArenaAClaim
    target: ArenaAClaim
    kind: str

    def verify(self) -> bool:
        a, b = self.source, self.target
        if (type(a) is not ArenaAClaim or type(b) is not ArenaAClaim or type(self.kind) is not str
                or not a.valid() or not b.valid() or a.input_field != b.input_field
                or a.normalized() != b.normalized()):
            return False
        source, target = a.effective_domain(), b.effective_domain()
        if not set(source) <= set(target):
            return False
        if self.kind == "DOMAIN_INCLUSION":
            return a.unit == b.unit and a.guard == b.guard
        if self.kind == "SCOPE_RESTRICTION":
            # The source guard must entail the target guard for arbitrary x.
            return a.unit == b.unit and (b.guard is None or (
                a.guard is not None and b.guard[0] <= a.guard[0] <= a.guard[1] <= b.guard[1]))
        return self.kind == "DIMENSIONAL_UNIT_IDENTITY" and a.guard == b.guard and source == target


# Positive Nat propositions and a closed proof spine. In particular neither
# statements nor proofs can introduce local definitions, tactics or imports.
_NAT_TERM = r"(?:\b(?:n|min|max|Nat\.succ)\b|[0-9()+* /%-])+"
_CLAIM = re.compile(r"(?:∀|forall ) *n *(?:: *Nat *)?, *" + _NAT_TERM + r"[=≤<]" + _NAT_TERM)
_COMBINATORS = frozenset({
    "Nat.succ.inj", "Nat.add_left_cancel", "Nat.add_right_cancel", "Eq.symm",
    "congrArg Nat.succ", "Nat.succ_le_succ", "Nat.le_of_succ_le_succ", "Nat.le_of_lt",
    "Nat.succ_lt_succ", "Nat.lt_of_succ_lt_succ",
})


def _positive(proof: str) -> bool:
    """The sole leaf is an instantiation of the positive target hypothesis."""
    term = " ".join(proof.split())
    intro = re.match(r"fun (hB|h) (?:=> fun )?n => ", term)
    if not intro:
        return False
    term = term[intro.end():].strip()
    while "(" in term:
        op, _, inner = term.partition("(")
        if op.strip() not in _COMBINATORS or not inner.endswith(")"):
            return False
        term = inner[:-1].strip()
    return term == intro[1] + " n"


def _lean(statement: str, proof: str) -> bool:
    # Fixed header, no bridge, fresh bwrap, kernel replay and transitive
    # type/value quarantine. A missing pin or sandbox cannot certify a map.
    try:
        report = Lean435("B1").verify(statement, proof)
    except (OSError, RuntimeError, ValueError):
        return False
    return report["passed"] and not report["axioms"] and not report["forbidden_hits"]


def _nat_claim(statement):
    return (type(statement) is str and len(statement) <= 4096 and _term(statement)
            and _CLAIM.fullmatch(" ".join(statement.split())) is not None)


@dataclass(frozen=True)
class ArenaBMap:
    source: str
    target: str
    proof: str

    @property
    def implication(self):
        return f"({self.target}) → ({self.source})"

    def verify(self) -> bool:
        return (_nat_claim(self.source) and _nat_claim(self.target)
                and type(self.proof) is str and len(self.proof) <= 4096
                and _positive(self.proof) and _lean(self.implication, self.proof))


def claim_id(statement: ArenaAClaim | str) -> str:
    """Bind the Core claim to the exact statement used in both checks."""
    if type(statement) is ArenaAClaim:
        statement = (statement.input_field, statement.effective_domain(), statement.normalized())
    return canonical_semantic_hash(("stage0", statement))


def source_refutation(source: ArenaAClaim | str, witness: Fraction | str,
                      context_digest: str) -> VerifierReceipt | None:
    """Check just the source. Arena A takes an exact input, Arena B a proof."""
    if type(source) is ArenaAClaim:
        valid = (source.valid() and _rational(witness) and witness in source.domain and source.in_scope(witness)
                 and source.slope * witness + source.intercept < source.lower)
    else:
        valid = (_nat_claim(source) and type(witness) is str
                 and _lean(f"¬ ({source})", witness))
    if not valid:
        return None
    return VerifierReceipt(canonical_semantic_hash((source, witness, context_digest)),
                           claim_id(source), context_digest, S.T_MINUS_C0, verified=True)


def target_exclusion(mapping: ArenaAMap | ArenaBMap, state: CoreState,
                     witness_id: str, witness: Fraction | str) -> VerifierReceipt | None:
    """Recheck the map, liveness and source denial before contravariant reuse."""
    if type(mapping) not in (ArenaAMap, ArenaBMap) or not mapping.verify():
        return None
    source = next((e for e in state.evidence if e.evidence_id == witness_id), None)
    target = claim_id(mapping.target)
    if (not source or source.status != S.T_MINUS_C0 or source.claim_id != claim_id(mapping.source)
            or target == source.claim_id or not any(
                c.claim_id == target and ContextRecord(c.context_id, source.context_digest) in state.contexts
                for c in state.claims)):
        return None
    dependencies = ((source.evidence_id, source.version),)
    if not _live(state, dependencies) or source.receipt != source_refutation(
            mapping.source, witness, source.context_digest):
        return None
    if type(mapping) is ArenaBMap:
        # Check the whole application too. The source proof is outside the
        # scope of hB. The caller supplies no target-denial proof.
        a, b = mapping.source, mapping.target
        application = (f"(fun refute hB => refute (({mapping.proof} : {mapping.implication}) hB)"
                       f" : ¬ ({a}) → ¬ ({b})) ({witness} : ¬ ({a}))")
        if not _lean(f"¬ ({b})", application):
            return None
    return VerifierReceipt(
        canonical_semantic_hash(mapping), target, source.context_digest, S.T_MINUS_C0,
        verified=True, dependencies=dependencies, witness_id=witness_id, translation_checked=True,
        entailment_checked=True, neg_rechecked=True, direction="TARGET_IMPLIES_SOURCE",
    )
