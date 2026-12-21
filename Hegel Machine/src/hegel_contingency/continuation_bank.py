"""Common-prefix evidence for offline continuation experiments.

The evaluator can verify traces and assemble three-state tables on Python 3.8.
Only the optional projection to the original conflict module needs Python 3.10.
"""
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from math import isfinite
import re
import sys
from types import MappingProxyType
from typing import Callable, Hashable, Iterable, Mapping, Optional, Sequence, Tuple

from .ipc_protocol import encode_msg, validate_feedback


CONTINUATION_BANK = (
    "PASS", "LIGHT_ZERO_FULL", "FIRM_ZERO_EARLY", "LIGHT_AWAY_FULL",
    "FIRM_AWAY_EARLY", "PURE_LAT_AWAY_EARLY", "FULL_ADMISSIBLE",
)
FEASIBLE = "FEASIBLE"
INFEASIBLE = "INFEASIBLE"
UNTESTED = "UNTESTED"


def _check_digest(value, name):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"expected lowercase SHA-256 {name}")


def _check_anchor(anchor_tick):
    if type(anchor_tick) is not int or anchor_tick < 0:
        raise ValueError("expected nonnegative integer anchor_tick")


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


def _name(value):
    return type(value) is str and bool(value.strip())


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
        if self.policy not in CONTINUATION_BANK or self.status not in (FEASIBLE, INFEASIBLE, UNTESTED):
            raise ValueError("unknown continuation policy or status")
        if self.status == FEASIBLE:
            if (type(self.loss) not in (int, float) or not isfinite(self.loss)
                    or type(self.acceptable) is not bool):
                raise ValueError("feasible continuation needs finite loss and Boolean acceptance")
        elif self.loss is not None or self.acceptable is not None:
            raise ValueError("only feasible continuations can carry outcomes")


@dataclass(frozen=True)
class ContinuationWorld:
    """Keep unknown arms visible while guarding the legacy two-state interface."""
    world_id: str
    root_id: str
    anchor_tick: int
    prefix_digest: str
    group_key: Hashable
    predicates: Mapping[str, bool]
    records: Mapping[str, ContinuationRecord]

    @property
    def status_by_policy(self):
        return MappingProxyType({p: self.records[p].status if p in self.records else UNTESTED
                                 for p in CONTINUATION_BANK})

    def _require_complete(self):
        statuses = self.status_by_policy.values()
        if UNTESTED in statuses:
            raise ValueError(f"UNTESTED policies in world {self.world_id}")
        if FEASIBLE not in statuses:
            raise ValueError("ConflictWorld needs at least one feasible policy")

    @property
    def losses_by_policy(self):
        self._require_complete()
        return MappingProxyType({p: r.loss for p, r in self.records.items() if r.status == FEASIBLE})

    @property
    def acceptable_policies(self):
        self._require_complete()
        return frozenset(p for p, r in self.records.items() if r.acceptable)

    def to_conflict_world(self):
        """Project a fully observed bank for the Python 3.10+ conflict analyzer."""
        self._require_complete()
        if sys.version_info < (3, 10):
            raise RuntimeError("conflict analysis requires Python 3.10 or newer")
        from .conflict import ConflictWorld
        return ConflictWorld(self.world_id, self.root_id, self.group_key, self.losses_by_policy,
                             self.acceptable_policies, self.predicates)


def build_conflict_worlds_from_continuations(
    records: Iterable[ContinuationRecord],
    group_features: Mapping[str, Mapping],
    predicate_fn: Callable[[Mapping], Mapping[str, bool]],
) -> Tuple[ContinuationWorld, ...]:
    """Assemble one bank per world with a single root, anchor and verified prefix.

    Supply each world's frozen group_key and predecision observables in
    group_features[world_id]. The predicate receives only those observables.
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
        if any(r.root_id != first.root_id or r.anchor_tick != first.anchor_tick
               or r.prefix_digest != first.prefix_digest for r in bank.values()):
            raise ValueError(f"inconsistent root, anchor or prefix in world {world_id}")
        features = dict(group_features[world_id])
        key = features.pop("group_key", None)
        if key is None or isinstance(key, str) and not _name(key):
            raise ValueError("missing frozen group_key")
        hash(key)
        predicates = dict(predicate_fn(features))
        if any(not _name(k) or type(v) is not bool for k, v in predicates.items()):
            raise ValueError("expected named Boolean predicates")
        worlds.append(ContinuationWorld(world_id, first.root_id, first.anchor_tick,
                                        first.prefix_digest, key, MappingProxyType(predicates),
                                        MappingProxyType(bank)))
    return tuple(worlds)
