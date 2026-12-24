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


@dataclass
class ManeuverOwnershipTracker:
    """One per episode. Observe the recovery machine's phase after each tick."""

    owner_leaf_path: Optional[str] = field(default=None, init=False)
    _phase: str = field(default="BASE", init=False)

    @property
    def can_start(self) -> bool:
        return self._phase == "BASE"

    def update(self, phase: str, leaf_path: Optional[Union[str, RouteDecision]] = None) -> Optional[str]:
        """Claim a verified start once. Only the handoff to BASE releases it."""
        if phase == "BASE":
            self.owner_leaf_path = None
        elif phase in ("PREPARING", "COMMITTED"):
            if self.owner_leaf_path is None:
                if isinstance(leaf_path, RouteDecision):
                    leaf_path = leaf_path.path if leaf_path.status == "REQUEST" else None
                if (not self.can_start or type(leaf_path) is not str
                        or not re.fullmatch("[01]{0,3}", leaf_path)):
                    raise ValueError("a maneuver start requires a requesting leaf")
                self.owner_leaf_path = leaf_path
        elif phase not in ("RECOVERING", "PHYSICAL_FALLBACK"):
            raise ValueError("unknown maneuver phase")
        self._phase = phase
        return self.owner_leaf_path
