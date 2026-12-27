"""Causal, bounded request routing. Physical checks and actuation stay external."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import isfinite
import re
from typing import Dict, Optional, Tuple, Union

from .canonical import quantize_bp
from .tree_compile import CompiledTree
from .tree_schema import cuts_for_version


_FLAGS = frozenset(("heavy", "emerged", "left_clear", "right_clear"))
_RAW_NAMES = {
    "heavy": "is_heavy_occluder", "overlap_bp": "in_corridor_overlap",
    "edge_proximity_bp": "near_occluder_edge", "expansion_milli": "dlogh_dt",
    "closing_milli": "corridor_closing_rate", "emerged": "sudden_emergence_flag",
    "priority_bp": "priority", "rear_ref_mm": "rear_ref_m", "vop500_bp": "vop500",
    "stop_margin_mm": "stop_margin_m", "opt_loss_500_bp": "opt_loss_500",
    "full_rear_margin_mm": "full_rear_margin_m",
}


def _valid(feature, x):
    return (type(x) is int and abs(x) <= 2147483647
            and (feature not in _FLAGS or x in (0, 1))
            and (not feature.endswith("_bp") or 0 <= x <= 10000))


def quantize_snapshot(raw_features: dict, library_version: str = "v1") -> Dict[str, int]:
    """Quantize fresh values in natural units for the selected predicate catalog.

    Bare scalars are pre-verified by the adapter. A measurement may instead
    carry value, valid, fresh and stale fields. Conflicting sources are absent.
    A catalog edge_proximity_bp input already represents 1 - near_occluder_edge.
    """
    snapshot = {}
    for feature in cuts_for_version(library_version):
        source = _RAW_NAMES.get(feature)
        if source is not None and source in raw_features:
            if feature in raw_features:
                continue
            key = source
        else:
            key = feature
        value = raw_features.get(key)
        if isinstance(value, dict):
            if (value.get("valid", True) is not True or value.get("fresh", True) is not True
                    or value.get("stale", False) is not False):
                continue
            value = value.get("value")
        if feature in _FLAGS:
            if _valid(feature, value):
                snapshot[feature] = value
            continue
        if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
            continue
        if feature.endswith("_bp"):
            if key == "near_occluder_edge":
                value = 1 - value
            integer = quantize_bp(value)
        else:
            integer = round(Fraction(value) * 1000)
        if _valid(feature, integer):
            snapshot[feature] = integer
    return snapshot


@dataclass(frozen=True)
class RouteDecision:
    path: str
    mask: int
    gamma_b_bp: int
    gamma_d_bp: int
    status: str
    predicate_trace: Tuple[Tuple[str, int, Optional[int], str], ...]


def route(compiled: Union[CompiledTree, tuple], obs: dict, sign: int = 0) -> RouteDecision:
    """Walk trusted bytecode. Trace rows record feature, cut, value and result."""
    code = compiled.bytecode if isinstance(compiled, CompiledTree) else compiled
    if type(sign) is not int or sign not in (-1, 0, 1):
        sign = 0
    trace = []
    pc = 0
    for _ in range(4):
        if type(pc) is not int or not 0 <= pc < len(code):
            raise ValueError("invalid tree jump")
        row = code[pc]
        if row[0] == "L":
            _, path, masks = row
            mask = masks[sign + 1]
            return RouteDecision(path, mask, masks[3], masks[4],
                                 "REQUEST" if mask else "PASS", tuple(trace))
        if row[0] != "P":
            raise ValueError("invalid tree opcode")
        _, path, feature, cut, no, yes = row
        value = obs.get(feature)
        if not _valid(feature, value):
            trace.append((feature, cut, None, "UNKNOWN"))
            return RouteDecision(path, 0, 0, 0, "UNKNOWN", tuple(trace))
        result = value >= cut
        trace.append((feature, cut, value, "YES" if result else "NO"))
        pc = yes if result else no
    raise ValueError("tree traversal exceeded depth bound")


def _revision_limit(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("expected a positive revision limit")
    return value


def _request_path(leaf: Optional[Union[str, RouteDecision]]) -> str:
    if isinstance(leaf, RouteDecision):
        if leaf.status != "REQUEST" or type(leaf.mask) is not int or leaf.mask <= 0:
            raise ValueError("expected a nonempty requesting leaf")
        leaf = leaf.path
    if type(leaf) is not str or not re.fullmatch("[01]{0,3}", leaf):
        raise ValueError("expected a requesting leaf")
    return leaf


@dataclass
class ManeuverOwnershipTracker:
    """One per episode. Observe the recovery machine's phase after each tick."""

    max_revisions: int = 1
    owner_leaf_path: Optional[str] = field(default=None, init=False)
    _phase: str = field(default="BASE", init=False)
    revision_count: int = field(default=0, init=False)
    revision_history: Tuple[str, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        _revision_limit(self.max_revisions)

    def __setattr__(self, name, value) -> None:
        if name == "max_revisions" and name in self.__dict__:
            raise AttributeError("max_revisions is immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name) -> None:
        if name == "max_revisions":
            raise AttributeError("max_revisions is immutable")
        super().__delattr__(name)

    @property
    def can_start(self) -> bool:
        return self._phase == "BASE"

    def revise(self, leaf_path: Union[str, RouteDecision], *, max_revisions: Optional[int] = None) -> str:
        """Transfer the current maneuver. History records the original leaf then each new owner."""
        limit = self.max_revisions
        if max_revisions is not None:
            limit = min(limit, _revision_limit(max_revisions))
        if self._phase not in ("PREPARING", "COMMITTED") or self.owner_leaf_path is None:
            raise ValueError("revision requires an owned maneuver")
        if self.revision_count >= limit:
            raise ValueError("revision limit reached")
        leaf_path = _request_path(leaf_path)
        self.revision_history = (self.revision_history or (self.owner_leaf_path,)) + (leaf_path,)
        self.owner_leaf_path = leaf_path
        self.revision_count += 1
        return self.owner_leaf_path

    def update(self, phase: str, leaf_path: Optional[Union[str, RouteDecision]] = None) -> Optional[str]:
        """Claim a verified start once. Only the handoff to BASE releases it."""
        if phase == "BASE":
            self.owner_leaf_path = None
            self.revision_count = 0
            self.revision_history = ()
        elif phase in ("PREPARING", "COMMITTED"):
            if self.owner_leaf_path is None:
                if not self.can_start:
                    raise ValueError("a maneuver start requires a requesting leaf")
                self.owner_leaf_path = _request_path(leaf_path)
        elif phase not in ("RECOVERING", "PHYSICAL_FALLBACK"):
            raise ValueError("unknown maneuver phase")
        self._phase = phase
        return self.owner_leaf_path
