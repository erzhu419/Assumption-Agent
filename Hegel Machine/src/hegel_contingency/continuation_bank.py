"""Common-prefix evidence for developmental continuation experiments.

The evaluator can verify traces and assemble three-state tables on Python 3.8.
Only projection to conflict analysis or tree revision needs Python 3.10.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from hmac import compare_digest
from math import isfinite
import re
import sys
from types import MappingProxyType
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence, Tuple

from .canonical import canonical_digest
from .ipc_protocol import encode_msg, validate_feedback
from .tree_telemetry import control_diverged


CONTINUATION_BANK_V1 = (
    "PASS", "LIGHT_ZERO_FULL", "FIRM_ZERO_EARLY", "LIGHT_AWAY_FULL",
    "FIRM_AWAY_EARLY", "FULL_ADMISSIBLE",
)
CONTINUATION_BANK_V2 = (
    "PASS", "LIGHT_ZERO_FULL", "FIRM_ZERO_EARLY", "LIGHT_AWAY_FULL",
    "FIRM_AWAY_EARLY", "PURE_LAT_AWAY_EARLY", "FULL_ADMISSIBLE",
)
CONTINUATION_BANK_V3 = (
    "PASS", "LIGHT_ZERO_FULL", "FIRM_ZERO_EARLY", "FIRM_ZERO_FULL",
    "LIGHT_AWAY_FULL", "FIRM_AWAY_EARLY", "FIRM_AWAY_FULL",
    "PURE_LAT_AWAY_EARLY", "FULL_ADMISSIBLE",
)
# The unversioned public alias is pinned by legacy V2 callers. New experiments
# always select their complete bank through continuation_policies(version).
CONTINUATION_BANK = CONTINUATION_BANK_V2
FEASIBLE = "FEASIBLE"
INFEASIBLE = "INFEASIBLE"
UNTESTED = "UNTESTED"
DISCOVER_REGIMES = ("E", "N", "R", "E_R")
ALLOWED_TRAINING_SCOPES = frozenset({
    ("dev-roots/2", "discover"), ("dev-criticality/1", "dev_criticality"),
})


def _name(value):
    return type(value) is str and bool(value.strip())


@dataclass(frozen=True)
class DevelopmentScope:
    """Immutable attribution for evidence. Never sent to the controller."""
    manifest_schema: str
    manifest_sha256: str
    partition: str
    eligible_family_digest: str
    experiment_id: str
    timing: str
    regime_set: Tuple[str, ...]
    eligible_families: Tuple[str, ...] = ()

    def __post_init__(self):
        families = self.eligible_families
        if (not isinstance(families, Sequence) or isinstance(families, (str, bytes))
                or not families or not all(_name(family) for family in families)):
            raise ValueError("SEALED_WITNESS_VIOLATION: DevelopmentScope requires non-empty eligible_families")
        if (not all(_name(s) for s in (self.manifest_schema, self.partition, self.manifest_sha256,
                                      self.eligible_family_digest, self.experiment_id, self.timing))
                or (self.manifest_schema, self.partition) not in ALLOWED_TRAINING_SCOPES
                or not isinstance(self.regime_set, tuple) or not self.regime_set
                or any(r not in DISCOVER_REGIMES for r in self.regime_set)
                or len(set(self.regime_set)) != len(self.regime_set)):
            raise ValueError("SEALED_WITNESS_VIOLATION: invalid developmental scope or regimes")
        families = tuple(sorted(set(families)))
        if self.eligible_family_digest != canonical_digest(list(families)):
            raise ValueError("SEALED_WITNESS_VIOLATION: invalid eligible family digest or membership")
        object.__setattr__(self, "eligible_families", families)

    def assert_family_allowed(self, family_uid):
        if family_uid not in self.eligible_families:
            raise ValueError("SEALED_WITNESS_VIOLATION: family outside development scope")

    @classmethod
    def from_roots(cls, roots, **metadata):
        """Bind both the digest and the membership list to the same selected roots."""
        names = [root.get("family_uid") for root in roots]
        if not names or not all(_name(name) for name in names):
            raise ValueError("SEALED_WITNESS_VIOLATION: missing development families")
        families = sorted(set(names))
        return cls(**metadata, eligible_family_digest=canonical_digest(families),
                   eligible_families=tuple(families))

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping) or not isinstance(data.get("regime_set"), (list, tuple)):
            raise ValueError("SEALED_WITNESS_VIOLATION: expected a development scope")
        try:
            return cls(**dict(data, regime_set=tuple(data["regime_set"])))
        except TypeError as exc:
            raise ValueError("SEALED_WITNESS_VIOLATION: malformed development scope") from exc


def _require_discover(partition, scope=None, *, regimes=None):
    """Only legacy Discover callers may omit the experiment binding."""
    if scope is None:
        valid, allowed = partition == "discover", DISCOVER_REGIMES
    elif isinstance(scope, DevelopmentScope):
        valid, allowed = partition == scope.partition, scope.regime_set
    else:
        valid, allowed = False, ()
    if not valid or (regimes is not None and (
            not isinstance(regimes, (tuple, list, set, frozenset)) or not regimes
            or any(r not in allowed for r in regimes))):
        raise ValueError("SEALED_WITNESS_VIOLATION: unbound witness outside Discover or scoped dev_criticality")


def eligible_family_digest(roots):
    return canonical_digest(sorted({r["family_uid"] for r in roots}))


def continuation_policies(library_version: str) -> Tuple[str, ...]:
    if library_version == "v1":
        return CONTINUATION_BANK_V1
    if library_version == "v2":
        return CONTINUATION_BANK_V2
    if library_version == "v3":
        return CONTINUATION_BANK_V3
    raise ValueError("unknown continuation library_version")


def continuation_action(policy: str, library_version: str = "v3") -> dict:
    """Translate a bank ID into the same action used by the tree compiler."""
    if policy not in continuation_policies(library_version):
        raise ValueError("continuation policy outside requested library")
    if policy == "PASS":
        return dict(mode="PASS")
    if policy == "FULL_ADMISSIBLE":
        dv, lat, duration = "ANY", "ANY", "ANY"
    elif policy == "PURE_LAT_AWAY_EARLY":
        dv, lat, duration = "ZERO", "AWAY", "EARLY"
    else:
        dv, lat, duration = policy.split("_")
    return dict(mode="PREP", dv=dv, lat=lat, duration=duration, gate="STANDARD")


def _check_digest(value, name):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"expected lowercase SHA-256 {name}")


def _check_anchor(anchor_tick):
    if type(anchor_tick) is not int or anchor_tick < 0:
        raise ValueError("expected nonnegative integer anchor_tick")


def summarize_continuation_execution(branch_trace: Sequence[Mapping], anchor_tick: int,
                                     target_leaf: str, policy: str) -> dict:
    """Attribute preparation to its owner even if routing changes after selection.

    The trace starts at episode tick zero. Count an applied preparation only
    when the target owns a selected contract and the actual command differs
    from the same-tick base without an emergency override.
    """
    _check_anchor(anchor_tick)
    if (anchor_tick >= len(branch_trace) or type(target_leaf) is not str
            or policy not in CONTINUATION_BANK_V3):
        raise ValueError("expected a recorded anchor, target leaf and bank policy")
    reasons = Counter()
    feasible = passed = owned = applied = 0
    first = None
    at_anchor = False
    for tick in range(anchor_tick, len(branch_trace)):
        row = branch_trace[tick]
        if not isinstance(row, Mapping) or row.get("tick", tick) != tick:
            raise ValueError("invalid continuation tick")
        receipt = row.get("receipt", row)
        if not isinstance(receipt, Mapping):
            raise ValueError("invalid continuation receipt")
        reason = receipt.get("trigger_reason")
        if reason is not None:
            reasons[reason] += 1
        if receipt.get("continuation_policy") not in (None, policy):
            continue
        if receipt.get("node_path", target_leaf) == target_leaf:
            # Physical feasibility can later be overwritten by the monitor.
            feasible += (receipt["j_imm"] is not None if "j_imm" in receipt
                         else receipt.get("physically_feasible") is True)
            passed += receipt.get("trigger_activate") is True
        if (receipt.get("owner_leaf") != target_leaf or receipt.get("selected_contract_id") is None):
            continue
        owned += 1
        if tick == anchor_tick:
            at_anchor = True
        actual, base = receipt.get("u_applied"), receipt.get("u_base")
        if (receipt.get("emergency_active") is False and actual is not None and base is not None
                and control_diverged(actual, base)):
            applied += 1
            if first is None:
                first = tick
    return dict(selected_at_anchor=at_anchor, ever_selected_by_target_leaf=bool(owned),
                immediate_feasible_ticks=feasible, trigger_passed_ticks=passed,
                owned_preparation_ticks=owned, applied_preparation_ticks=applied,
                first_owned_divergence_tick=first, owner_applied_without_emergency=bool(applied),
                trigger_reason_counts=dict(reasons))


def _tick_digest(row, tick):
    if not isinstance(row, Mapping):
        raise ValueError(f"missing receipt at tick {tick}")
    index = row.get("tick", tick)
    if type(index) is not int or index != tick:
        raise ValueError(f"out-of-order trace at tick {tick}")
    receipt = row.get("receipt", row)
    if not isinstance(receipt, Mapping):
        raise ValueError(f"invalid receipt at tick {tick}")
    observation = receipt.get("observation_digest")
    memory = receipt.get("controller_memory_digest")
    _check_digest(observation, f"observation_digest at tick {tick}")
    _check_digest(memory, f"controller_memory_digest at tick {tick}")
    applied = receipt.get("u_applied")
    validate_feedback(dict(cmd="feedback", applied=applied))
    # The wire validator excludes strings and nonfinite numbers. Hex preserves
    # every binary64 bit, including signed zero, without coercing integers.
    control = {k: v.hex() if type(v) is float else v for k, v in applied.items()}
    frame = dict(tick=tick, observation_digest=observation, u_applied=control,
                 controller_memory_digest=memory)
    return sha256(encode_msg(frame).encode("utf-8")).digest()


def verify_common_prefix(anchor_trace: Sequence[Mapping], branch_trace: Sequence[Mapping],
                         anchor_tick: int) -> str:
    """Return the SHA-256 prefix digest or raise ValueError at the first bad tick.

    Accept decision sidecars or raw CARLA decisions with nested feedback receipts.
    The sequence starts at tick zero. The branch may differ from anchor_tick on.
    Observation and memory digests must come from the audited feedback log.
    """
    _check_anchor(anchor_tick)
    for trace in (anchor_trace, branch_trace):
        if (not isinstance(trace, Sequence) or isinstance(trace, (str, bytes))
                or len(trace) < anchor_tick):
            raise ValueError("missing common prefix ticks")
    prefix = sha256(b"hc-continuation-prefix/1\n")
    for tick in range(anchor_tick):
        left = _tick_digest(anchor_trace[tick], tick)
        right = _tick_digest(branch_trace[tick], tick)
        if not compare_digest(left, right):
            raise ValueError(f"common prefix differs at tick {tick}")
        prefix.update(left)
    return prefix.hexdigest()


@dataclass(frozen=True)
class ContinuationRecord:
    """One bank arm at a world anchor, bound to verify_common_prefix's digest.

    FEASIBLE records carry the measured loss and an independent acceptance flag.
    Use INFEASIBLE only for demonstrated infeasibility. Unrun arms are UNTESTED.
    """
    world_id: str
    root_id: str
    anchor_tick: int
    prefix_digest: str
    policy: str
    status: str
    loss: Optional[float] = None
    acceptable: Optional[bool] = None

    def __post_init__(self):
        if not _name(self.world_id) or not _name(self.root_id):
            raise ValueError("world and root required")
        _check_anchor(self.anchor_tick)
        _check_digest(self.prefix_digest, "prefix_digest")
        if self.policy not in CONTINUATION_BANK_V3 or self.status not in (FEASIBLE, INFEASIBLE, UNTESTED):
            raise ValueError("unknown continuation policy or status")
        if self.status == FEASIBLE:
            if (type(self.loss) not in (int, float) or not isfinite(self.loss)
                    or type(self.acceptable) is not bool):
                raise ValueError("feasible continuation needs finite loss and Boolean acceptance")
        elif self.loss is not None or self.acceptable is not None:
            raise ValueError("only feasible continuations can carry outcomes")


def build_verified_continuation_records(
    anchor_trace: Sequence[Mapping],
    branch_traces: Mapping[str, Sequence[Mapping]],
    *,
    world_id: str,
    root_id: str,
    anchor_tick: int,
    outcomes: Mapping[str, Mapping],
) -> Tuple[ContinuationRecord, ...]:
    """Verify every replay before recording any outcome.

    The two mappings must describe the same nonempty subset of the bank.
    Outcomes supply status and, for feasible branches, loss and acceptable.
    Only the observed prefix can supply the digest.
    """
    if (not isinstance(branch_traces, Mapping) or not branch_traces
            or not isinstance(outcomes, Mapping) or outcomes.keys() != branch_traces.keys()
            or not set(branch_traces).issubset(CONTINUATION_BANK_V3)):
        raise ValueError("expected one trace and outcome per requested continuation policy")
    prefixes = {policy: verify_common_prefix(anchor_trace, branch_traces[policy], anchor_tick)
                for policy in CONTINUATION_BANK_V3 if policy in branch_traces}
    records = []
    for policy, digest in prefixes.items():
        outcome = outcomes[policy]
        if (not isinstance(outcome, Mapping) or "status" not in outcome
                or set(outcome) - {"status", "loss", "acceptable"}):
            raise ValueError("invalid continuation outcome")
        records.append(ContinuationRecord(world_id, root_id, anchor_tick, digest, policy, **outcome))
    return tuple(records)


@dataclass(frozen=True)
class ContinuationWorld:
    """Measured outcomes and explicit unknowns for exactly one library."""
    world_id: str
    root_id: str
    anchor_tick: int
    prefix_digest: str
    group_key: Hashable
    predicates: Mapping[str, bool]
    records: Mapping[str, ContinuationRecord]
    partition: str = "discover"
    regime: str = "E"
    library_version: str = "v2"
    current_loss: Optional[float] = None
    scope: Optional[DevelopmentScope] = None

    def __post_init__(self):
        _check_anchor(self.anchor_tick)
        _require_discover(self.partition, self.scope, regimes=(self.regime,))
        if self.scope is not None:
            self.scope.assert_family_allowed(self.root_id)
        if self.current_loss is not None and (type(self.current_loss) not in (int, float)
                                              or not isfinite(self.current_loss)):
            raise ValueError("expected finite current_loss")
        policies = continuation_policies(self.library_version)
        records = dict(self.records)
        if not records or not set(records).issubset(policies):
            raise ValueError("expected records from the requested continuation library")
        if any(not isinstance(r, ContinuationRecord) or p != r.policy or r.world_id != self.world_id
               or r.root_id != self.root_id or r.anchor_tick != self.anchor_tick
               or r.prefix_digest != self.prefix_digest for p, r in records.items()):
            raise ValueError(f"inconsistent policy, world, root, anchor or prefix in {self.world_id}")
        object.__setattr__(self, "records", MappingProxyType(records))
        object.__setattr__(self, "predicates", MappingProxyType(dict(self.predicates)))

    @property
    def status_by_policy(self):
        return MappingProxyType({p: self.records[p].status if p in self.records else UNTESTED
                                 for p in continuation_policies(self.library_version)})

    @property
    def policy_states(self):
        return self.status_by_policy

    @property
    def target_loss(self):
        return self.current_loss

    @property
    def outcome_digest(self):
        """Bind each action to its measured outcome, anchor and experiment."""
        data = dict(partition=self.partition, regime=self.regime, library_version=self.library_version,
                    current_loss=self.current_loss, records={p: asdict(r) for p, r in self.records.items()})
        if self.scope is not None:
            data["scope"] = asdict(self.scope)
        return sha256(encode_msg(data).encode("utf-8")).hexdigest()

    @property
    def feasible_policies(self):
        return frozenset(p for p, r in self.records.items() if r.status == FEASIBLE)

    @property
    def losses_by_policy(self):
        return MappingProxyType({p: r.loss for p, r in self.records.items() if r.status == FEASIBLE})

    @property
    def acceptable_policies(self):
        return frozenset(p for p, r in self.records.items() if r.acceptable)

    def _conflict_fields(self):
        if sys.version_info < (3, 10):
            raise RuntimeError("conflict analysis requires Python 3.10 or newer")
        return dict(world_id=self.world_id, root_id=self.root_id, group_key=self.group_key,
                    losses_by_policy=self.losses_by_policy, acceptable_policies=self.acceptable_policies,
                    predicates=self.predicates, policy_states=self.status_by_policy)

    def to_conflict_world(self):
        # The ConflictWorld subclass preserves provenance even without an incumbent.
        return self.to_revision_world()

    def to_revision_world(self, *, features=None, twin_id=None):
        """Use the incumbent's loss as the replacement target, never as a bank arm."""
        fields = self._conflict_fields()
        from .tree_revision import ContinuationWorld as RevisionWorld
        return RevisionWorld(**fields, features=features, twin_id=twin_id,
                             target_loss=self.current_loss, partition=self.partition,
                             regime=self.regime, library_version=self.library_version,
                             outcome_digest=self.outcome_digest, scope=self.scope)


def build_conflict_worlds_from_continuations(
    records: Iterable[ContinuationRecord],
    group_features: Mapping[str, Mapping],
    predicate_fn: Callable[[Mapping], Mapping[str, bool]],
) -> Tuple[ContinuationWorld, ...]:
    """Assemble one bank per world with a single root, anchor and verified prefix.

    Supply each world's frozen group_key and predecision observables in
    group_features[world_id]. Metadata (partition, regime, library_version
    and current_loss or its target_loss alias) is stripped before evaluating
    observable predicates. A world must have one regime.
    Missing arms remain UNTESTED, including when only one arm was recorded.
    """
    banks = {}
    for record in records:
        if not isinstance(record, ContinuationRecord):
            raise ValueError("expected continuation records")
        bank = banks.setdefault(record.world_id, {})
        if record.policy in bank:
            raise ValueError("duplicate continuation policy for world")
        bank[record.policy] = record
    if not banks or banks.keys() != group_features.keys():
        raise ValueError("expected records and group features for the same nonempty set of worlds")

    worlds = []
    for world_id, bank in sorted(banks.items()):
        first = next(iter(bank.values()))
        features = dict(group_features[world_id])
        if "regimes" in features:
            raise ValueError("expected a single regime per continuation world")
        scope = features.get("scope")
        _require_discover(features.get("partition", "discover"), scope, regimes=(features.get("regime", "E"),))
        if scope is not None:
            for record in bank.values():
                scope.assert_family_allowed(record.root_id)
            for key in ("family_uid", "family_id", "root_id"):
                if key in features:
                    scope.assert_family_allowed(features.pop(key))
        if "target_loss" in features:
            target = features.pop("target_loss")
            current = features.setdefault("current_loss", target)
            if type(current) is not type(target) or current != target:
                raise ValueError("inconsistent target_loss and current_loss")
        metadata = {k: features.pop(k) for k in ("partition", "regime", "library_version", "current_loss", "scope")
                    if k in features}
        key = features.pop("group_key", None)
        if key is None or isinstance(key, str) and not _name(key):
            raise ValueError("missing frozen group_key")
        hash(key)
        predicates = dict(predicate_fn(features))
        if any(not _name(k) or type(v) is not bool for k, v in predicates.items()):
            raise ValueError("expected named Boolean predicates")
        worlds.append(ContinuationWorld(world_id, first.root_id, first.anchor_tick,
                                        first.prefix_digest, key, predicates, bank, **metadata))
    return tuple(worlds)
