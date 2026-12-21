"""Offline diagnosis of one leaf's common-prefix continuation experiments.

The caller must verify replay through each anchor and keep the meanings of
the continuation IDs fixed across worlds. These diagnoses carry no authority
to edit a tree, actuate, or certify a policy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass, replace
from enum import Enum
from math import inf
from types import MappingProxyType

from .conflict import (
    ConflictWorld, JointConflict, PredicateSplit, _finite, _name, _policy_panel,
    detect_joint_conflict, rank_predicate_splits,
)
from .continuation_bank import DISCOVER_REGIMES, continuation_policies
from .receipts import canonical_digest
from .tree_runtime import _valid
from .tree_schema import CUTS


CONTINUATION_BANK_V1 = frozenset(continuation_policies("v1"))
CONTINUATION_BANK_V2 = frozenset(continuation_policies("v2"))


def _require_discover(partition, regimes):
    if partition != "discover" or not regimes or any(r not in DISCOVER_REGIMES for r in regimes):
        raise ValueError("SEALED_WITNESS_VIOLATION: only Discover E/N/R/E_R worlds "
                         "may be diagnosed for revision")


class ResidualClass(str, Enum):
    CLASS_A_REPLACE = "CLASS_A_REPLACE"
    CLASS_B_SPLIT = "CLASS_B_SPLIT"
    CLASS_C_INFO_LIMIT = "CLASS_C_INFO_LIMIT"
    CLASS_D_LIBRARY_LIMIT = "CLASS_D_LIBRARY_LIMIT"


@dataclass(frozen=True, slots=True)
class ContinuationWorld(ConflictWorld):
    """Optional anchor information beyond the precomputed Boolean observables.

    Supply the causal, quantized feature vector to derive legal inclusive
    predicates from CUTS. Only features observed in every world can split
    the leaf. A twin ID identifies identical histories independently of bins.
    target_loss is the measured residual of the current leaf at this anchor.
    """
    features: Mapping[str, int] | None = None
    twin_id: str | None = None
    target_loss: float | None = None
    partition: str = "discover"
    regime: str = "E"
    library_version: str | None = None
    outcome_digest: str | None = None

    def __post_init__(self):
        ConflictWorld.__post_init__(self)
        if self.library_version is not None:
            continuation_policies(self.library_version)
        if self.twin_id is not None and not _name(self.twin_id):
            raise ValueError("invalid twin ID")
        if self.target_loss is not None and not _finite(self.target_loss):
            raise ValueError("expected finite current leaf loss")
        if self.features is not None:
            if not isinstance(self.features, Mapping):
                raise ValueError("expected a feature mapping")
            features = dict(self.features)
            if any(k not in CUTS or not _valid(k, v) for k, v in features.items()):
                raise ValueError("expected quantized tree features")
            object.__setattr__(self, "features", MappingProxyType(features))


@dataclass(frozen=True, slots=True)
class ResidualDiagnosis:
    leaf_path: str
    residual_class: ResidualClass | None
    conflict: JointConflict
    witness_world_ids: tuple[str, ...] = ()
    best_split: PredicateSplit | None = None
    replacement_policy: str | None = None
    v2_resolves: bool = False
    partition: str = "discover"
    regimes: tuple[str, ...] = ()
    evidence_digest: str = ""
    outcome_digest: str | None = None

    def __post_init__(self):
        _require_discover(self.partition, self.regimes)
        split = asdict(self.best_split) if self.best_split else None
        # Resolving disjoint feasible sets has infinite gain. Canonical traces
        # require a finite number or a distinct, explicit sentinel.
        if split and split["gain"] == inf:
            split["gain"] = "inf"
        digest = canonical_digest((
            self.partition, sorted(self.regimes), self.leaf_path,
            self.residual_class.value if self.residual_class else None,
            self.witness_world_ids, split,
        ))
        if self.evidence_digest and self.evidence_digest != digest:
            raise ValueError("residual evidence digest mismatch")
        object.__setattr__(self, "evidence_digest", digest)


def _revision_panel(worlds, bank, library_version):
    """Check provenance before opening losses, then freeze the scoped evidence."""
    worlds = tuple(worlds)
    for w in worlds:
        _require_discover(getattr(w, "partition", None), (getattr(w, "regime", None),))
        if hasattr(w, "regimes"):
            raise ValueError("SEALED_WITNESS_VIOLATION: expected a single regime per world")
    if bank is None:
        # Only a uniformly declared V1 panel may omit the lateral arm.
        if library_version is None:
            library_version = "v1" if all(getattr(w, "library_version", None) == "v1"
                                          for w in worlds) else "v2"
        bank = CONTINUATION_BANK_V2 if library_version == "v2" else CONTINUATION_BANK_V1
    for original, row in zip(worlds, _policy_panel(worlds, bank)):
        target = getattr(original, "target_loss", None)
        if target is None:
            target = getattr(original, "current_loss", None)
        if target is None and not hasattr(original, "records"):
            target = original.losses_by_policy.get("CURRENT")
        yield ContinuationWorld(
            row.world_id, row.root_id, row.group_key, row.losses_by_policy,
            row.acceptable_policies, row.predicates, row.policy_states,
            features=getattr(original, "features", None), twin_id=getattr(original, "twin_id", None),
            target_loss=target, partition=original.partition, regime=original.regime,
            library_version=getattr(original, "library_version", None),
            outcome_digest=getattr(original, "outcome_digest", None),
        )


def _twin_id(w):
    return getattr(w, "twin_id", None) or getattr(w.group_key, "twin_id", None)


def _observables(rows, forbidden_features=()):
    """Drop unavailable tests, repeated features and tests separating known twins."""
    vectors = [getattr(w, "features", None) for w in rows]
    if all(v is None for v in vectors):
        tests = [w.predicates for w in rows]
    else:
        tests = [{f"{k}>={cut}": x >= cut for k, x in (v or {}).items() for cut in CUTS[k]}
                 for v in vectors]
    common = set.intersection(*(set(values) for values in tests))
    common = {p for p in common if p.partition(">=")[0] not in forbidden_features}
    twins = {}
    for w, values in zip(rows, tests):
        twin = _twin_id(w)
        if twin is not None:
            first = twins.setdefault(twin, values)
            common = {p for p in common if values[p] == first[p]}
    return tuple(replace(w, predicates={p: values[p] for p in sorted(common)})
                 for w, values in zip(rows, tests))


def _information_witness(rows):
    """A shared action must exist for the whole indistinguishable group."""
    groups = defaultdict(list)
    for w in rows:
        twin = _twin_id(w)
        if twin is not None:
            groups["twin", twin].append(w)
        # Distinct numeric histories may lie in the same threshold bins.
        features = getattr(w, "features", None)
        if features:
            groups["features", tuple(sorted(features.items()))].append(w)
        elif features is None and twin is None and w.predicates:
            groups["predicates", tuple(sorted(w.predicates.items()))].append(w)
    for group in groups.values():
        if len(group) > 1 and not frozenset.intersection(*(w.feasible_policies for w in group)):
            return tuple(w.world_id for w in group)
    return ()


def _replacement(rows, common):
    targets = [w.target_loss for w in rows]
    if None in targets:
        return None
    choices = []
    for p in common:
        losses = [w.losses_by_policy[p] for w in rows]
        if all(loss <= target for loss, target in zip(losses, targets)) and losses != targets:
            choices.append((max(losses), p))
    return min(choices)[1] if choices else None


def diagnose_leaf_residuals(
    leaf_path: str,
    continuation_worlds: Sequence[ConflictWorld],
    *,
    v2_feasible_worlds: Set[str] | None = None,
    epsilon: float = 0.0,
    library_version: str | None = None,
    policy_universe: frozenset[str] | None = None,
    ancestor_features_by_leaf: Mapping[str, Set[str]] | None = None,
) -> ResidualDiagnosis:
    """Diagnose a frozen group, leaving unsupported conclusions unclassified.

    Only verified Discover rows may supply editable witnesses. Predicates
    must be frozen causal observables. Infer V1 only from explicitly V1 worlds.
    Record the current leaf's measured loss under the policy ID CURRENT or use
    ContinuationWorld.target_loss. A replacement must improve at least one
    target and worsen none. v2_feasible_worlds contains the IDs with verified
    pure-lateral feasibility in V2. All V1 failures need coverage to resolve D.
    Ancestor tests exclude every cut on that feature from Class B ranking.
    """
    if not isinstance(leaf_path, str) or len(leaf_path) > 3 or set(leaf_path) - {"0", "1"}:
        raise ValueError("expected a binary leaf path of depth at most three")
    if library_version not in (None, "v1", "v2"):
        raise ValueError("expected library_version v1 or v2")
    rows = tuple(sorted(_revision_panel(continuation_worlds, policy_universe, library_version),
                        key=lambda w: w.world_id))
    conflict = detect_joint_conflict(rows, epsilon)
    regimes = tuple(sorted({w.regime for w in rows}))
    # The public witness digest identifies a split. Swapping action outcomes
    # between worlds can leave that split and every conflict statistic intact.
    # Keep a separate local binding for replay of measured actions.
    outcome_digest = None
    if any(w.outcome_digest is not None for w in rows):
        outcome_digest = canonical_digest([(w.world_id, w.outcome_digest, w.features) for w in rows])

    def diagnosis(kind=None, witness=(), **kwargs):
        return ResidualDiagnosis(leaf_path, kind, conflict, witness, regimes=regimes,
                                 outcome_digest=outcome_digest, **kwargs)

    if conflict.conflict_status == "INCOMPLETE_EVIDENCE":
        return diagnosis()

    missing = tuple(w.world_id for w in rows if not w.feasible_policies)
    if missing:
        resolved = v2_feasible_worlds is not None and set(missing) <= v2_feasible_worlds
        return diagnosis(ResidualClass.CLASS_D_LIBRARY_LIMIT, missing, v2_resolves=resolved)

    witness = _information_witness(rows)
    if witness:
        return diagnosis(ResidualClass.CLASS_C_INFO_LIMIT, witness)

    if conflict.joint_conflict:
        forbidden = (ancestor_features_by_leaf or {}).get(leaf_path, ())
        splits = rank_predicate_splits(_observables(rows, forbidden))
        if splits and splits[0].gain > 0:
            return diagnosis(ResidualClass.CLASS_B_SPLIT, conflict.witness_world_ids,
                             best_split=splits[0])

    policy = _replacement(rows, conflict.joint_intersection)
    if policy is not None:
        return diagnosis(ResidualClass.CLASS_A_REPLACE, tuple(w.world_id for w in rows),
                         replacement_policy=policy)
    return diagnosis()
