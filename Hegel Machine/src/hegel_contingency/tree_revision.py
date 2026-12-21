"""Offline diagnosis of one leaf's common-prefix continuation experiments.

The caller must verify replay through each anchor and keep the meanings of
the continuation IDs fixed across worlds. These diagnoses carry no authority
to edit a tree, actuate, or certify a policy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType

from .conflict import (
    ConflictWorld, JointConflict, PredicateSplit, _finite, _name,
    detect_joint_conflict, rank_predicate_splits,
)
from .tree_runtime import _valid
from .tree_schema import CUTS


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

    def __post_init__(self):
        ConflictWorld.__post_init__(self)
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


def _twin_id(w):
    return getattr(w, "twin_id", None) or getattr(w.group_key, "twin_id", None)


def _observables(rows):
    """Drop unavailable tests and any test that separates a known twin pair."""
    vectors = [getattr(w, "features", None) for w in rows]
    if all(v is None for v in vectors):
        tests = [w.predicates for w in rows]
    else:
        tests = [{f"{k}>={cut}": x >= cut for k, x in (v or {}).items() for cut in CUTS[k]}
                 for v in vectors]
    common = set.intersection(*(set(values) for values in tests))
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
    targets = []
    for w in rows:
        target = getattr(w, "target_loss", None)
        if target is None:
            target = w.losses_by_policy.get("CURRENT")
        if target is None:
            return None
        targets.append(target)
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
) -> ResidualDiagnosis:
    """Diagnose a frozen group, leaving unsupported conclusions unclassified.

    For plain ConflictWorld rows, predicates must be frozen causal observables.
    Record the current leaf's measured loss under the policy ID CURRENT or use
    ContinuationWorld.target_loss. A replacement must improve at least one
    target and worsen none. v2_feasible_worlds contains the IDs with verified
    pure-lateral feasibility in V2. All V1 failures need coverage to resolve D.
    """
    if not isinstance(leaf_path, str) or len(leaf_path) > 3 or set(leaf_path) - {"0", "1"}:
        raise ValueError("expected a binary leaf path of depth at most three")
    rows = tuple(sorted(continuation_worlds, key=lambda w: w.world_id))
    conflict = detect_joint_conflict(rows, epsilon)
    if conflict.conflict_status == "INCOMPLETE_EVIDENCE":
        return ResidualDiagnosis(leaf_path, None, conflict)

    missing = tuple(w.world_id for w in rows if not w.feasible_policies)
    if missing:
        resolved = v2_feasible_worlds is not None and set(missing) <= v2_feasible_worlds
        return ResidualDiagnosis(leaf_path, ResidualClass.CLASS_D_LIBRARY_LIMIT, conflict,
                                 missing, v2_resolves=resolved)

    witness = _information_witness(rows)
    if witness:
        return ResidualDiagnosis(leaf_path, ResidualClass.CLASS_C_INFO_LIMIT, conflict, witness)

    if conflict.joint_conflict:
        splits = rank_predicate_splits(_observables(rows))
        if splits and splits[0].gain > 0:
            return ResidualDiagnosis(leaf_path, ResidualClass.CLASS_B_SPLIT, conflict,
                                     conflict.witness_world_ids, best_split=splits[0])

    policy = _replacement(rows, conflict.joint_intersection)
    if policy is not None:
        return ResidualDiagnosis(leaf_path, ResidualClass.CLASS_A_REPLACE, conflict,
                                 tuple(w.world_id for w in rows), replacement_policy=policy)
    return ResidualDiagnosis(leaf_path, None, conflict)
