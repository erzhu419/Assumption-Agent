"""Integer work, disjoint identities and the training/deployment boundary."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from types import MappingProxyType

from ..core.engine import _live
from ..core.schema import (
    ContextRecord, EvidenceStatus as S, VerifierReceipt, canonical_semantic_hash as digest,
)
from ..stage0 import CostPlan, arena_a_v2_models as a
from . import affine_work

COST_CATEGORIES = (
    "discovery", "minimization", "compilation", "verification",
    "indexing", "invalidation", "probe", "policy_update",
)


class BudgetExceededError(RuntimeError):
    """A charge must succeed before the operation is dispatched."""


@dataclass(frozen=True, slots=True)
class WorkReceipt:
    category: str
    units: int
    detail: str
    cumulative: int


class WorkLedger:
    """One arm, one cap. Failed operations retain their prepayment."""

    __slots__ = ("_budget", "_items")

    def __init__(self, budget: int):
        if type(budget) is not int or budget < 0:
            raise BudgetExceededError("expected a nonnegative integer cap")
        self._budget = budget
        self._items: list[WorkReceipt] = []

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def receipts(self) -> tuple[WorkReceipt, ...]:
        return tuple(self._items)

    @property
    def spent(self) -> int:
        return self._items[-1].cumulative if self._items else 0

    @property
    def remaining(self) -> int:
        return self.budget - self.spent

    @property
    def breakdown(self) -> dict[str, int]:
        totals = dict.fromkeys(COST_CATEGORIES, 0)
        for item in self._items:
            totals[item.category] += item.units
        return totals

    def charge(self, category: str, units: int = 1, *, detail: str | None = None) -> WorkReceipt:
        if detail is None:
            detail = category
        if (type(category) is not str or category not in COST_CATEGORIES
                or type(units) is not int or not 0 < units <= self.remaining
                or type(detail) is not str or not detail.strip()):
            raise BudgetExceededError("invalid, unpriced or unaffordable action")
        item = WorkReceipt(category, units, detail, self.spent + units)
        self._items.append(item)
        return item


def bind_affine_denial(initial, mapping, cert, index, ledger):
    """Bind a synthetic Farkas receipt and its transport to discovery versions.

    The frozen v2.0 source checker signs the rows, but its transport adapter
    would derive both endpoint versions from the later application state.
    Replay that same checker here with the original, versioned envelope.
    """
    if type(mapping) is not a.ModelClassPositiveMap:
        raise ValueError("expected a model-class map")
    claims = {c.claim_id: c for c in initial.claims}
    endpoints = tuple(claims[a.model_class_claim_id(m)] for m in (mapping.source, mapping.target))
    deps = tuple(("claim:" + c.claim_id, c.claim_version) for c in endpoints)
    context = next(c.digest for c in initial.contexts if c.context_id == endpoints[0].context_id)
    if any(type(c.claim_version) is not str or not c.claim_version.strip()
           or ContextRecord(c.context_id, context) not in initial.contexts for c in endpoints):
        raise ValueError("unbound affine endpoint")
    index = dict(index)

    def refute(work, detail):
        work.charge("verification", detail=detail)
        receipt = affine_work.source_model_refutation(mapping.source, cert, index, context, ledger=work)
        if receipt is None:
            return None
        return replace(receipt, receipt_id=digest((receipt.receipt_id, deps)), dependencies=deps)

    def transport(state, witness, *, work=ledger):
        evidence = next((e for e in state.evidence if e.evidence_id == witness), None)
        if (not evidence or evidence.status is not S.T_MINUS_C0 or evidence.claim_id != endpoints[0].claim_id
                or any(c not in state.claims or ContextRecord(c.context_id, context) not in state.contexts
                       for c in endpoints)):
            return None
        dependencies = ((witness, evidence.version), *deps)
        if (not _live(state, dependencies) or not mapping.verify()
                or evidence.receipt != refute(work, "replay live source denial")):
            return None
        key = digest((mapping.rule_kind, dependencies, evidence.receipt.receipt_id))
        return VerifierReceipt(key, endpoints[1].claim_id, context, S.T_MINUS_C0, verified=True,
                               dependencies=dependencies, witness_id=witness, translation_checked=True,
                               entailment_checked=True, neg_rechecked=True, direction="TARGET_IMPLIES_SOURCE")

    return refute(ledger, "verify versioned Farkas source"), transport


class PartitionViolationError(ValueError):
    verdict = "HOLD"


_VIEWS = ("K0_C0_WITNESS_VIEW", "CONFIRMATION_STAT_VIEW",
          "ADAPTIVE_DISCOVERY_VIEW", "UNSEEN_EVAL_VIEW")


@dataclass(frozen=True, slots=True)
class PartitionGuard:
    """Check all identities before dispatch. The confirmation descriptor is read-only."""

    witness: frozenset[str]
    confirmation: frozenset[str]
    adaptive: frozenset[str]
    unseen: frozenset[str]
    plan: CostPlan = CostPlan(51, 1, 2)
    blocks: int = 25
    borrowed: int = 0
    confirmation_schedule_count: int = 20
    statistical_ledger_count: int = 1
    lineage_groups: Mapping[str, frozenset[str]] | None = field(default=None, hash=False)

    def __post_init__(self):
        if (type(self.confirmation_schedule_count) is not int or self.confirmation_schedule_count != 20
                or type(self.statistical_ledger_count) is not int or self.statistical_ledger_count != 1):
            raise PartitionViolationError("HOLD")
        if (type(self.plan) is not CostPlan or self.plan != CostPlan(51, 1, 2)
                or type(self.blocks) is not int or self.blocks != self.plan.max_probes
                or self.plan.fixed_cost + self.blocks * self.plan.probe_cost != self.plan.budget
                or type(self.borrowed) is not int or self.borrowed != 0):
            raise PartitionViolationError("HOLD: confirmation is frozen with zero slack")
        fields = ("witness", "confirmation", "adaptive", "unseen")
        for key in fields:
            ids = getattr(self, key)
            if (type(ids) not in (set, frozenset, tuple, list) or not ids
                    or any(type(x) is not str or not x or x != x.strip() for x in ids)
                    or len(ids) != len(set(ids))):
                raise PartitionViolationError(f"HOLD: invalid or missing {key} identities")
            object.__setattr__(self, key, frozenset(ids))
        views = zip(_VIEWS, (getattr(self, key) for key in fields), strict=True)
        for (name, left), (other, right) in combinations(views, 2):
            if not left.isdisjoint(right):
                raise PartitionViolationError(f"HOLD: {name} overlaps {other}")

        # The optional metadata covers every view, using either the public
        # view names or the corresponding constructor fields throughout.
        groups = self.lineage_groups
        if groups is not None:
            if not isinstance(groups, Mapping) or set(groups) not in (set(fields), set(_VIEWS)):
                raise PartitionViolationError("HOLD")
            frozen = {}
            for key, clusters in groups.items():
                if (type(clusters) not in (set, frozenset) or not clusters
                        or any(type(c) is not str or not c or c != c.strip() for c in clusters)):
                    raise PartitionViolationError("HOLD")
                frozen[key] = frozenset(clusters)
            if any(not left.isdisjoint(right) for left, right in combinations(frozen.values(), 2)):
                raise PartitionViolationError("HOLD")
            object.__setattr__(self, "lineage_groups", MappingProxyType(frozen))

    def require_adaptive(self, row_id: str) -> None:
        if type(row_id) is not str or row_id not in self.adaptive:
            raise PartitionViolationError("HOLD: outside ADAPTIVE_DISCOVERY_VIEW")

    def require_unseen(self, row_id: str) -> None:
        if type(row_id) is not str or row_id not in self.unseen:
            raise PartitionViolationError("HOLD: outside UNSEEN_EVAL_VIEW")


class ArchiveAccessViolationError(PermissionError):
    """A deployed policy cannot request raw records, replay trees or proofs."""


@dataclass(frozen=True, slots=True)
class ArchiveSealedView:
    """A tombstone with no backing object, loader, path or record identifiers."""

    def read(self, *args, **kwargs):
        raise ArchiveAccessViolationError("training archive detached")

    __getitem__ = __iter__ = __len__ = get = keys = values = items = read

    @property
    def records(self):
        return self.read()


@dataclass(frozen=True, slots=True)
class DeployableDescendantPolicy:
    """Closed schema. Only coefficients or a channel priority cross the boundary."""

    arena: str
    coefficients: tuple[Fraction, ...] = ()
    preferred_channel: int | None = None
    archive: ArchiveSealedView = field(default_factory=ArchiveSealedView, init=False)

    def __post_init__(self):
        if (type(self.arena) is not str or self.arena not in ("A", "B")
                or type(self.coefficients) is not tuple
                or any(type(x) is not Fraction for x in self.coefficients)
                or (self.arena == "A" and (len(self.coefficients) != 3
                                           or self.preferred_channel is not None))
                or (self.arena == "B" and (self.coefficients
                                           or type(self.preferred_channel) is not int
                                           or self.preferred_channel < 0))):
            raise ArchiveAccessViolationError("only typed deployment parameters may leave training")

    def predict(self, x: Fraction, gain: Fraction = Fraction(1)) -> Fraction:
        if self.arena != "A":
            raise ValueError("expected physical policy")
        offset, slope, bend = self.coefficients
        return gain * (offset + slope * x + bend * max(0, x - 1))

    def channel_order(self, domain: tuple[int, ...]) -> tuple[int, ...]:
        if self.arena != "B":
            raise ValueError("expected repacking policy")
        return tuple(sorted(domain, key=lambda c: (c != self.preferred_channel, c)))
