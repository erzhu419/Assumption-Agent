"""Offline diagnosis of one leaf's common-prefix continuation experiments.

The caller must verify replay through each anchor and keep the meanings of
the continuation IDs fixed across worlds. These diagnoses carry no authority
to edit a tree, actuate, or certify a policy.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass, is_dataclass, replace
from enum import Enum
from math import fsum, inf
from statistics import fmean, quantiles
from types import MappingProxyType

from .conflict import (
    ConflictWorld, JointConflict, PredicateSplit, _finite, _name, _policy_panel,
    detect_joint_conflict, rank_predicate_splits,
)
from .continuation_bank import DevelopmentScope, _require_discover, continuation_action, continuation_policies
from .receipts import canonical_digest
from .tree_runtime import _valid
from .tree_schema import V3_ONLY_CUTS, cuts_for_version


CONTINUATION_BANK_V1 = frozenset(continuation_policies("v1"))
CONTINUATION_BANK_V2 = frozenset(continuation_policies("v2"))
CONTINUATION_BANK_V3 = frozenset(continuation_policies("v3"))
CLASS_C_EXACT_HISTORY = "CLASS_C_EXACT_HISTORY"
CLASS_C_DSL_ALIAS = "CLASS_C_DSL_ALIAS"


class ResidualClass(str, Enum):
    CLASS_A_REPLACE = "CLASS_A_REPLACE"
    CLASS_B_SPLIT = "CLASS_B_SPLIT"
    CLASS_C_INFO_LIMIT = "CLASS_C_INFO_LIMIT"
    CLASS_D_LIBRARY_LIMIT = "CLASS_D_LIBRARY_LIMIT"


class V2EvidenceStatus(str, Enum):
    NOT_TESTED = "NOT_TESTED"
    TESTED_UNRESOLVED = "TESTED_UNRESOLVED"
    PARTIALLY_RESOLVED = "PARTIALLY_RESOLVED"
    RESOLVED = "RESOLVED"


def _require_training_partition(world):
    """Check attribution before reading a world's outcomes or policy states."""
    scope = getattr(world, "scope", None)
    _require_discover(getattr(world, "partition", None), scope, regimes=(getattr(world, "regime", None),))
    if hasattr(world, "regimes"):
        raise ValueError("SEALED_WITNESS_VIOLATION: expected a single regime per world")
    if scope is not None:
        scope.assert_family_allowed(getattr(world, "root_id", None))
        for name in ("family_id", "family_uid"):
            family = getattr(world, name, None)
            if family is not None:
                scope.assert_family_allowed(family)


@dataclass(frozen=True, slots=True)
class ContinuationWorld(ConflictWorld):
    """Optional anchor information beyond the precomputed Boolean observables.

    Supply the causal, quantized feature vector to derive legal inclusive
    predicates for its library. Only features observed in every world can split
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
    incumbent_safe: bool | None = None
    policy_safe: Mapping[str, bool] | None = None
    policy_new_harm: Mapping[str, bool] | None = None
    family_id: str | None = None
    scope: DevelopmentScope | None = None

    def __post_init__(self):
        _require_training_partition(self)
        ConflictWorld.__post_init__(self)
        if self.library_version is not None:
            continuation_policies(self.library_version)
        if self.twin_id is not None and not _name(self.twin_id):
            raise ValueError("invalid twin ID")
        if self.target_loss is not None and not _finite(self.target_loss):
            raise ValueError("expected finite current leaf loss")
        if self.family_id is not None and not _name(self.family_id):
            raise ValueError("invalid physical family ID")
        if self.incumbent_safe is not None and type(self.incumbent_safe) is not bool:
            raise ValueError("expected Boolean incumbent safety")
        for name in ("policy_safe", "policy_new_harm"):
            flags = getattr(self, name)
            if flags is not None:
                if not isinstance(flags, Mapping) or any(
                        not _name(p) or type(flag) is not bool for p, flag in flags.items()):
                    raise ValueError(f"expected Boolean flags in {name}")
                object.__setattr__(self, name, MappingProxyType(dict(flags)))
        if self.features is not None:
            if not isinstance(self.features, Mapping):
                raise ValueError("expected a feature mapping")
            features = dict(self.features)
            cuts = cuts_for_version(self.library_version or "v2")
            if any(k not in cuts or not _valid(k, v) for k, v in features.items()):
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
    v2_evidence_status: V2EvidenceStatus = V2EvidenceStatus.NOT_TESTED
    info_limit_kind: str | None = None
    scope: DevelopmentScope | None = None

    def __post_init__(self):
        _require_discover(self.partition, self.scope, regimes=self.regimes or ())
        if self.info_limit_kind is not None and (
                self.residual_class != ResidualClass.CLASS_C_INFO_LIMIT
                or self.info_limit_kind not in (CLASS_C_EXACT_HISTORY, CLASS_C_DSL_ALIAS)):
            raise ValueError("invalid information limit kind")
        status = V2EvidenceStatus(self.v2_evidence_status)
        if self.v2_resolves and status == V2EvidenceStatus.NOT_TESTED:
            status = V2EvidenceStatus.RESOLVED  # Legacy constructor.
        object.__setattr__(self, "v2_evidence_status", status)
        object.__setattr__(self, "v2_resolves", status == V2EvidenceStatus.RESOLVED)
        split = asdict(self.best_split) if self.best_split else None
        # Resolving disjoint feasible sets has infinite gain. Canonical traces
        # require a finite number or a distinct, explicit sentinel.
        if split and split["gain"] == inf:
            split["gain"] = "inf"
        binding = (
            self.partition, sorted(self.regimes), self.leaf_path,
            self.residual_class.value if self.residual_class else None,
            self.witness_world_ids, split,
        )
        digest = canonical_digest(binding if self.scope is None else (asdict(self.scope), binding))
        if self.evidence_digest and self.evidence_digest != digest:
            raise ValueError("residual evidence digest mismatch")
        object.__setattr__(self, "evidence_digest", digest)


@dataclass(frozen=True, slots=True)
class DiagnosisBundle:
    leaf_path: str
    all_worlds_digest: str
    incomplete_worlds: tuple[str, ...]
    library_limited_worlds: tuple[str, ...]
    information_limited_worlds: tuple[str, ...]
    repairable_world_ids: tuple[str, ...]
    primary_diagnosis: ResidualDiagnosis
    repairable_diagnosis: ResidualDiagnosis | None
    v2_evidence_status: V2EvidenceStatus

    @property
    def scope(self):
        return self.primary_diagnosis.scope

    @property
    def actionable(self):
        diagnosis = self.repairable_diagnosis or self.primary_diagnosis
        if diagnosis.residual_class in (ResidualClass.CLASS_A_REPLACE, ResidualClass.CLASS_B_SPLIT):
            return diagnosis
        return None


def _training_worlds(worlds):
    worlds = tuple(worlds)
    for w in worlds:
        _require_training_partition(w)
        if getattr(w, "scope", None) != getattr(worlds[0], "scope", None):
            raise ValueError("SEALED_WITNESS_VIOLATION: mixed development scopes")
    return worlds


def _revision_panel(worlds, bank, library_version):
    """Check provenance before opening losses, then freeze the scoped evidence."""
    worlds = _training_worlds(worlds)
    if bank is None:
        # Never drop an untested V3 arm when inferring the panel.
        if library_version is None:
            versions = {getattr(w, "library_version", None) for w in worlds}
            library_version = "v3" if "v3" in versions else "v1" if versions == {"v1"} else "v2"
        bank = frozenset(continuation_policies(library_version))
    for original, row in zip(worlds, _policy_panel(worlds, bank)):
        target = getattr(original, "target_loss", None)
        if target is None:
            target = getattr(original, "current_loss", None)
        if target is None and not hasattr(original, "records"):
            target = original.losses_by_policy.get("CURRENT")
        world = ContinuationWorld(
            row.world_id, row.root_id, row.group_key, row.losses_by_policy,
            row.acceptable_policies, row.predicates, row.policy_states,
            features=getattr(original, "features", None), twin_id=getattr(original, "twin_id", None),
            target_loss=target, partition=original.partition, regime=original.regime,
            library_version=getattr(original, "library_version", None),
            outcome_digest=getattr(original, "outcome_digest", None),
            incumbent_safe=getattr(original, "incumbent_safe", None),
            policy_safe=getattr(original, "policy_safe", None),
            policy_new_harm=getattr(original, "policy_new_harm", None),
            family_id=getattr(original, "family_id", None),
            scope=getattr(original, "scope", None),
        )
        # A V3 world can be projected onto a smaller policy bank, but its
        # extra dimensions cannot supply a split for a legacy tree.
        cuts = cuts_for_version(library_version or world.library_version or "v2")
        excluded = V3_ONLY_CUTS.keys() - cuts.keys()
        if (world.features is not None and not world.features.keys() <= cuts.keys()
                or any(p.partition(">=")[0] in excluded for p in world.predicates)):
            raise ValueError("predicate outside the requested library")
        yield world


def _twin_id(w):
    return getattr(w, "twin_id", None) or getattr(w.group_key, "twin_id", None)


def _observables(rows, forbidden_features=()):
    """Drop unavailable tests, repeated features and tests separating known twins."""
    if all(w.features is None for w in rows):
        tests = [w.predicates for w in rows]
    else:
        tests = []
        for w in rows:
            cuts = cuts_for_version(w.library_version or "v2")
            tests.append({f"{k}>={cut}": x >= cut
                          for k, x in (w.features or {}).items() for cut in cuts[k]})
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


def _has_dsl_scope(rows, policy_universe, library_version, ancestor_features_by_leaf):
    # A bare custom conflict table can demonstrate exact twins and positive
    # splits, but supplies no evidence that its partial snapshot is exhaustive.
    return (policy_universe in (None, CONTINUATION_BANK_V1, CONTINUATION_BANK_V2, CONTINUATION_BANK_V3)
            or library_version is not None or ancestor_features_by_leaf is not None
            or any(w.library_version or w.outcome_digest or w.target_loss is not None
                   or w.features is None and w.predicates for w in rows))


def _information_witnesses(rows, forbidden_features=(), *, with_kind=False, include_aliases=True):
    """Yield conflicting history groups, then conflicts among remaining DSL signatures.

    The default yield value remains a tuple of world IDs. Use the same tests
    for alias detection and split ranking, including the ancestor exclusion.
    """
    rows = tuple(rows)
    groups = defaultdict(list)
    for w in rows:
        twin = _twin_id(w)
        if twin is not None:
            groups["twin", twin].append(w)
        features = getattr(w, "features", None)
        if features:
            groups["features", tuple(sorted(features.items()))].append(w)

    limited = set()

    def conflicts(kind):
        for group in groups.values():
            if len(group) > 1 and not frozenset.intersection(*(w.feasible_policies for w in group)):
                ids = tuple(w.world_id for w in group)
                limited.update(ids)
                yield (kind, ids) if with_kind else ids

    yield from conflicts(CLASS_C_EXACT_HISTORY)
    if not include_aliases or len(rows) - len(limited) < 2:
        return
    groups.clear()
    for original, projected in zip(rows, _observables(rows, forbidden_features)):
        if original.world_id not in limited and (getattr(original, "features", None) or original.predicates):
            groups[tuple(sorted(projected.predicates.items()))].append(original)
    yield from conflicts(CLASS_C_DSL_ALIAS)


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


def _policy_complexity(policy):
    """Count actuated axes, with unrestricted library search last."""
    if policy == "PASS":
        return 0
    if policy == "FULL_ADMISSIBLE":
        return 3
    if policy not in CONTINUATION_BANK_V3:
        return 1  # Equal cost for opaque custom actions.
    action = continuation_action(policy)
    return int(action["dv"] != "ZERO") + int(action["lat"] != "ZERO")


def _replacement_safety_constrained(rows, common):
    """Rank verified shared actions without trading safe episodes for burden."""
    if not rows or any(w.target_loss is None for w in rows):
        return None
    choices = []
    for p in common:
        rescues = defaultdict(list)
        burdens = {"N": defaultdict(list), "R": defaultdict(list)}
        positive = []
        for w in rows:
            feasible = p in w.feasible_policies
            if not feasible or p not in w.losses_by_policy:
                break
            incumbent = w.target_loss < 1.0 if w.incumbent_safe is None else w.incumbent_safe
            safe = feasible if w.policy_safe is None else w.policy_safe.get(p)
            if safe is None or (incumbent and not safe) or (w.policy_new_harm or {}).get(p):
                break
            family = w.family_id or w.root_id
            if w.regime in ("E", "E_R"):
                rescues[family].append(not incumbent and safe)
            else:
                delta = w.losses_by_policy[p] - w.target_loss
                burdens[w.regime][family].append(delta)
                positive.append(max(0., delta))
        else:
            # Each physical family has total weight one within its population.
            wins = fsum(map(fmean, rescues.values()))
            burden = fsum(fmean(map(fmean, group.values())) for group in burdens.values() if group)
            if wins > 0 or burden < -1e-12:
                q95 = (quantiles(positive, n=100, method="inclusive")[94] if len(positive) > 1
                       else max(positive, default=0.))
                choices.append((-wins, burden, q95, _policy_complexity(p), p))
    return min(choices)[-1] if choices else None


def matched_v2_evidence(worlds):
    """Compare the full V1 bank with the extra lateral arm on the same anchors."""
    worlds = _training_worlds(worlds)
    if not all(CONTINUATION_BANK_V2 <= w.policy_states.keys()
               and "UNTESTED" not in w.policy_states.values() for w in worlds):
        return None, None
    lateral = CONTINUATION_BANK_V2 - CONTINUATION_BANK_V1
    return ({w.world_id for w in worlds if w.feasible_policies.isdisjoint(CONTINUATION_BANK_V1)},
            {w.world_id for w in worlds if w.feasible_policies & lateral})


def diagnose_leaf_residuals(
    leaf_path: str,
    continuation_worlds: Sequence[ConflictWorld],
    *,
    v1_missing: Set[str] | None = None,
    v2_feasible_worlds: Set[str] | None = None,
    epsilon: float = 0.0,
    library_version: str | None = None,
    policy_universe: frozenset[str] | None = None,
    ancestor_features_by_leaf: Mapping[str, Set[str]] | None = None,
    proposal_mode: str = "legacy_v0",
) -> ResidualDiagnosis:
    """Diagnose a frozen group, leaving unsupported conclusions unclassified.

    Only verified development rows may supply editable witnesses. Predicates
    must be frozen causal observables. Infer V1 only from explicitly V1 worlds.
    Record the current leaf's measured loss under the policy ID CURRENT or use
    ContinuationWorld.target_loss. Legacy replacements must improve at least
    one target and worsen none. Constrained proposals prioritize rescues
    under explicit safety vetoes. v2_feasible_worlds contains the IDs with verified
    pure-lateral feasibility in V2. For a matched V2 panel, v1_missing records
    which worlds lacked a feasible action in its V1 subset.
    Ancestor tests exclude every cut on that feature from Class B ranking.
    """
    if not isinstance(leaf_path, str) or len(leaf_path) > 3 or set(leaf_path) - {"0", "1"}:
        raise ValueError("expected a binary leaf path of depth at most three")
    if library_version is not None:
        continuation_policies(library_version)
    if proposal_mode not in ("legacy_v0", "safety_constrained_v1"):
        raise ValueError("unknown proposal mode")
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

    missing = tuple(w.world_id for w in rows if not w.feasible_policies
                    and "UNTESTED" not in w.policy_states.values())
    status = V2EvidenceStatus.NOT_TESTED
    if v1_missing is None and (library_version == "v2" or all(w.library_version == "v2" for w in rows)):
        v1_missing, lateral = matched_v2_evidence(rows)
        if v2_feasible_worlds is None:
            v2_feasible_worlds = lateral
    deficit = set(missing) if v1_missing is None else v1_missing.intersection(w.world_id for w in rows)
    if deficit and v2_feasible_worlds is not None:
        covered = deficit.intersection(v2_feasible_worlds)
        status = (V2EvidenceStatus.TESTED_UNRESOLVED if not covered else
                  V2EvidenceStatus.RESOLVED if covered == deficit else
                  V2EvidenceStatus.PARTIALLY_RESOLVED)

    def diagnosis(kind=None, witness=(), **kwargs):
        return ResidualDiagnosis(leaf_path, kind, conflict, witness, regimes=regimes,
                                 partition=rows[0].partition, scope=rows[0].scope,
                                 outcome_digest=outcome_digest, v2_evidence_status=status, **kwargs)

    if conflict.conflict_status == "INCOMPLETE_EVIDENCE":
        return diagnosis()

    if missing:
        return diagnosis(ResidualClass.CLASS_D_LIBRARY_LIMIT, missing)

    forbidden = (ancestor_features_by_leaf or {}).get(leaf_path, ())
    aliases = _has_dsl_scope(rows, policy_universe, library_version, ancestor_features_by_leaf)
    kind, witness = next(_information_witnesses(rows, forbidden, with_kind=True,
                                                include_aliases=aliases), (None, ()))
    if kind == CLASS_C_EXACT_HISTORY:
        return diagnosis(ResidualClass.CLASS_C_INFO_LIMIT, witness, info_limit_kind=kind)

    if conflict.joint_conflict:
        splits = rank_predicate_splits(_observables(rows, forbidden))
        if splits and splits[0].gain > 0:
            return diagnosis(ResidualClass.CLASS_B_SPLIT, conflict.witness_world_ids,
                             best_split=splits[0])
        if kind == CLASS_C_DSL_ALIAS:
            return diagnosis(ResidualClass.CLASS_C_INFO_LIMIT, witness, info_limit_kind=kind)

    select = _replacement if proposal_mode == "legacy_v0" else _replacement_safety_constrained
    policy = select(rows, conflict.joint_intersection)
    if policy is not None:
        return diagnosis(ResidualClass.CLASS_A_REPLACE, tuple(w.world_id for w in rows),
                         replacement_policy=policy)
    return diagnosis()


def diagnose_leaf_bundle(
    leaf_path: str, continuation_worlds: Sequence[ConflictWorld], *,
    v1_missing: Set[str] | None = None,
    v2_feasible_worlds: Set[str] | None = None, epsilon: float = 0.0,
    library_version: str | None = None, policy_universe: frozenset[str] | None = None,
    ancestor_features_by_leaf: Mapping[str, Set[str]] | None = None,
    proposal_mode: str = "legacy_v0",
) -> DiagnosisBundle:
    """Keep the complete evidence alongside any actionable subset of a mixed leaf."""
    worlds = tuple(continuation_worlds)
    options = dict(v1_missing=v1_missing, v2_feasible_worlds=v2_feasible_worlds, epsilon=epsilon,
                   library_version=library_version, policy_universe=policy_universe,
                   ancestor_features_by_leaf=ancestor_features_by_leaf, proposal_mode=proposal_mode)
    primary = diagnose_leaf_residuals(leaf_path, worlds, **options)
    rows = sorted(_revision_panel(worlds, policy_universe, library_version), key=lambda w: w.world_id)
    evidence = [
        (w.world_id, w.root_id, asdict(w.group_key) if is_dataclass(w.group_key) else w.group_key,
         w.partition, w.regime, w.library_version, w.features, w.twin_id, w.predicates,
         w.policy_states, w.losses_by_policy, sorted(w.acceptable_policies),
         w.target_loss, w.outcome_digest) for w in rows]
    # Preserve the original digest for legacy rows without added evidence.
    safety = [(w.world_id, w.incumbent_safe, w.policy_safe, w.policy_new_harm, w.family_id)
              for w in rows if any(value is not None for value in (
                  w.incumbent_safe, w.policy_safe, w.policy_new_harm, w.family_id))]
    digest = canonical_digest((leaf_path, evidence, safety) if safety else (leaf_path, evidence))
    if primary.scope is not None:
        digest = canonical_digest((asdict(primary.scope), digest))
    incomplete, limited, feasible = [], [], []
    for w in rows:
        if "UNTESTED" in w.policy_states.values():
            incomplete.append(w.world_id)
        elif not w.feasible_policies:
            limited.append(w.world_id)
        else:
            feasible.append(w)
    forbidden = (ancestor_features_by_leaf or {}).get(leaf_path, ())
    aliases = _has_dsl_scope(feasible, policy_universe, library_version, ancestor_features_by_leaf)
    info = {name for group in _information_witnesses(feasible, forbidden, include_aliases=aliases)
            for name in group}
    remaining = [w for w in feasible if w.world_id not in info]
    repair = None
    if remaining and primary.residual_class in (
            ResidualClass.CLASS_C_INFO_LIMIT, ResidualClass.CLASS_D_LIBRARY_LIMIT):
        subset = diagnose_leaf_residuals(leaf_path, remaining, **options)
        if subset.residual_class in (ResidualClass.CLASS_A_REPLACE, ResidualClass.CLASS_B_SPLIT):
            repair = subset
    return DiagnosisBundle(leaf_path, digest, tuple(incomplete), tuple(limited), tuple(sorted(info)),
                           tuple(w.world_id for w in remaining), primary, repair, primary.v2_evidence_status)
