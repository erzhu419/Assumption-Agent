"""Evaluator-only contact evidence on the 20 Hz episode clock (Python 3.8)."""
from dataclasses import dataclass, fields
from math import hypot, isfinite
import re
from typing import FrozenSet, Mapping, Optional, Tuple

from .ipc_protocol import make_packet_digest


_WINDOWS_MS = (100, 250, 500, 1000, 2000)


def _windows(first, by_role):
    return tuple((ms, tuple(role for role, tick in by_role if tick <= first + ms // 50))
                 for ms in _WINDOWS_MS)


def _role(name):
    return type(name) is str and bool(name.strip())


@dataclass(frozen=True)
class ContactProfile:
    """K=0 primary roles and descriptive windows, retaining all later contacts."""

    first_tick: Optional[int]
    primary_roles: FrozenSet[str]
    all_roles: FrozenSet[str]
    first_tick_by_role: Tuple[Tuple[str, int], ...]
    event_count: int
    followup_ticks: int
    raw_events_digest: str
    window_roles: Tuple[Tuple[int, Tuple[str, ...]], ...]

    def __post_init__(self):
        if (self.first_tick is not None and type(self.first_tick) is not int
                or type(self.event_count) is not int or type(self.followup_ticks) is not int
                or self.followup_ticks < 0 or type(self.raw_events_digest) is not str
                or not re.fullmatch("[0-9a-f]{64}", self.raw_events_digest)):
            raise ValueError("invalid contact clock, count or event digest")
        pairs = self.first_tick_by_role
        if (type(pairs) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or not _role(pair[0])
                or type(pair[1]) is not int or pair[1] < 0 for pair in pairs)):
            raise ValueError("expected immutable role and tick pairs")
        first = min((tick for _, tick in pairs), default=None)
        if (type(self.all_roles) is not frozenset or type(self.primary_roles) is not frozenset
                or tuple(role for role, _ in pairs) != tuple(sorted(self.all_roles))
                or self.primary_roles != {role for role, tick in pairs if tick == first}
                or first != self.first_tick or self.event_count < len(pairs)
                or first is None and (self.event_count or self.followup_ticks
                                      or self.raw_events_digest != make_packet_digest([]))):
            raise ValueError("inconsistent contact profile")
        if (self.window_roles != _windows(first, pairs)
                or any(type(ms) is not int for ms, _ in self.window_roles)):
            raise ValueError("inconsistent contact windows")

    def to_dict(self) -> dict:
        return dict(first_tick=self.first_tick, primary_roles=sorted(self.primary_roles),
                    all_roles=sorted(self.all_roles), first_tick_by_role=[list(p) for p in self.first_tick_by_role],
                    event_count=self.event_count, followup_ticks=self.followup_ticks,
                    raw_events_digest=self.raw_events_digest,
                    window_roles=[[ms, list(roles)] for ms, roles in self.window_roles])

    @classmethod
    def from_dict(cls, data: Mapping) -> "ContactProfile":
        """Accept only the canonical JSON representation, without coercing numbers."""
        if not isinstance(data, Mapping) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("invalid contact profile fields")
        try:
            profile = cls(data["first_tick"], frozenset(data["primary_roles"]), frozenset(data["all_roles"]),
                          tuple(tuple(p) for p in data["first_tick_by_role"]), data["event_count"],
                          data["followup_ticks"], data["raw_events_digest"],
                          tuple((ms, tuple(roles)) for ms, roles in data["window_roles"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid contact profile") from exc
        if profile.to_dict() != data:
            raise ValueError("noncanonical contact profile")
        return profile


def _impulse_norm(event):
    """Keep missing severity distinct from a measured zero impulse."""
    if "normal_impulse" in event:
        vector = event["normal_impulse"]
        if (not isinstance(vector, (list, tuple)) or len(vector) != 3
                or any(type(x) not in (int, float) or not isfinite(x) for x in vector)):
            raise ValueError("invalid contact impulse")
        norm = hypot(*vector)
    elif "impulse_norm" in event:
        norm = event["impulse_norm"]
    else:
        return None
    if type(norm) not in (int, float) or not isfinite(norm) or norm < 0:
        raise ValueError("invalid contact impulse norm")
    return abs(float(norm))  # Canonicalize a supplied negative zero as well.


def extract_contact_profile(run: Mapping) -> ContactProfile:
    """Reject unaligned evidence. Never sort or rewrite the raw callback log."""
    if not isinstance(run, Mapping) or not isinstance(run.get("timeline"), Mapping):
        raise ValueError("missing contact timeline")
    timeline = run["timeline"]
    start = timeline.get("observation_start_frame")
    if type(start) is not int:
        raise ValueError("invalid observation_start_frame")
    actors = run.get("actors")
    if not isinstance(actors, Mapping) or any(
            not _role(role) or type(actor) is not int for role, actor in actors.items()):
        raise ValueError("invalid actor role map")
    roles = {actor: role for role, actor in actors.items()}
    if len(roles) != len(actors):
        raise ValueError("ambiguous actor role map")
    events, decisions = run.get("collisions"), run.get("decisions", ())
    if not isinstance(events, (list, tuple)) or not isinstance(decisions, (list, tuple)):
        raise ValueError("expected collision and decision sequences")

    by_role = {}
    raw = []
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("invalid collision event")
        frame, other = event.get("frame"), event.get("other_actor_id")
        if type(frame) is not int or frame < start or type(other) is not int:
            raise ValueError("invalid collision frame or other_actor_id")
        if "actor_id" in event and (type(event["actor_id"]) is not int or event["actor_id"] != actors.get("ego")):
            raise ValueError("collision not bound to ego")
        tick, role = frame - start, roles.get(other, "external")
        by_role[role] = min(tick, by_role.get(role, tick))
        raw.append((tick, role, other, _impulse_norm(event)))

    first = min(by_role.values(), default=None)
    recorded = timeline.get("first_collision_frame")
    if recorded is not None and (type(recorded) is not int or recorded - start != first):
        raise ValueError("inconsistent first_collision_frame")
    pairs = tuple(sorted(by_role.items()))
    primary = frozenset(role for role, tick in pairs if tick == first)
    followup = 0 if first is None else max(0, len(decisions) - first - 1)
    raw.sort(key=lambda row: (row[:3], -1. if row[3] is None else row[3]))
    return ContactProfile(first, primary, frozenset(by_role), pairs, len(raw), followup,
                          make_packet_digest(raw), _windows(first, pairs))


@dataclass(frozen=True)
class ContactComparison:
    safe_loss: bool
    first_earlier: bool
    new_primary_roles: FrozenSet[str]
    new_all_roles: FrozenSet[str]
    new_secondary_roles: FrozenSet[str]
    primary_regression: bool
    secondary_regression: bool
    full_horizon_regression: bool
    legacy_veto: bool


def compare_contact_profiles(ref: ContactProfile, cand: ContactProfile, *,
                             ref_safe: bool, cand_safe: bool) -> ContactComparison:
    if type(ref_safe) is not bool or type(cand_safe) is not bool:
        raise ValueError("expected explicit Boolean safety outcomes")
    loss = ref_safe and not cand_safe
    earlier = ref.first_tick is not None and cand.first_tick is not None and cand.first_tick < ref.first_tick
    primary = cand.primary_roles - ref.primary_roles
    new = cand.all_roles - ref.all_roles
    secondary = new - cand.primary_roles
    regression = loss or bool(primary) or earlier
    return ContactComparison(loss, earlier, primary, new, secondary, regression, bool(secondary),
                             regression or bool(new), loss or bool(new))
