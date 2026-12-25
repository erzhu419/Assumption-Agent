"""Evaluator-only contact evidence on the 20 Hz episode clock (Python 3.8)."""
from collections import defaultdict
from dataclasses import dataclass, field, fields
from math import fsum, hypot, isfinite
import re
from typing import FrozenSet, Mapping, Optional, Tuple

from .ipc_protocol import make_packet_digest


_WINDOWS_MS = (100, 250, 500, 1000, 2000)


def _windows(first, by_role):
    return tuple((ms, tuple(role for role, tick in by_role if tick <= first + ms // 50))
                 for ms in _WINDOWS_MS)


def _role(name):
    return type(name) is str and bool(name.strip())


def _event_key(row):
    return row[:3], -1. if row[3] is None else row[3]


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
    # Legacy serialized profiles retained only the callback count and digest.
    raw_events: Optional[Tuple[Tuple[int, str, int, Optional[float]], ...]] = None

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
        if self.raw_events is not None:
            raw = self.raw_events
            if type(raw) is not tuple or len(raw) != self.event_count:
                raise ValueError("inconsistent raw contact count")
            onsets = {}
            for row in raw:
                if (type(row) is not tuple or len(row) != 4 or type(row[0]) is not int or row[0] < 0
                        or not _role(row[1]) or type(row[2]) is not int
                        or row[3] is not None and (type(row[3]) is not float or not isfinite(row[3]) or row[3] < 0)):
                    raise ValueError("invalid raw contact")
                onsets.setdefault(row[1], row[0])
            if (tuple(sorted(raw, key=_event_key)) != raw or tuple(sorted(onsets.items())) != pairs
                    or make_packet_digest(raw) != self.raw_events_digest):
                raise ValueError("inconsistent raw contact evidence")

    def to_dict(self) -> dict:
        data = dict(first_tick=self.first_tick, primary_roles=sorted(self.primary_roles),
                    all_roles=sorted(self.all_roles), first_tick_by_role=[list(p) for p in self.first_tick_by_role],
                    event_count=self.event_count, followup_ticks=self.followup_ticks,
                    raw_events_digest=self.raw_events_digest,
                    window_roles=[[ms, list(roles)] for ms, roles in self.window_roles])
        if self.raw_events is not None:
            data["raw_events"] = [list(row) for row in self.raw_events]
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "ContactProfile":
        """Accept only the canonical JSON representation, without coercing numbers."""
        names = {f.name for f in fields(cls)}
        if not isinstance(data, Mapping) or set(data) not in (names, names - {"raw_events"}):
            raise ValueError("invalid contact profile fields")
        # asdict() includes a null default when replaying a pre-callback profile.
        if "raw_events" in data and data["raw_events"] is None:
            data = {k: v for k, v in data.items() if k != "raw_events"}
        try:
            profile = cls(data["first_tick"], frozenset(data["primary_roles"]), frozenset(data["all_roles"]),
                          tuple(tuple(p) for p in data["first_tick_by_role"]), data["event_count"],
                          data["followup_ticks"], data["raw_events_digest"],
                          tuple((ms, tuple(roles)) for ms, roles in data["window_roles"]),
                          tuple(tuple(row) for row in data["raw_events"]) if "raw_events" in data else None)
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
    raw.sort(key=_event_key)
    return ContactProfile(first, primary, frozenset(by_role), pairs, len(raw), followup,
                          make_packet_digest(raw), _windows(first, pairs), tuple(raw))


@dataclass(frozen=True)
class NormalizedContactEpisode:
    """One sensor/other-actor pair on the relative observation clock."""

    actor_role: str
    other_role: str
    actor_id: int
    other_actor_id: int
    first_tick: int
    last_tick: int
    occupied_frames: int
    recontact_count: int
    peak_impulse: Optional[float]
    accumulated_impulse: Optional[float]
    missing_impulse: bool
    common_followup_ticks: int


@dataclass(frozen=True)
class NormalizedContactTimelines:
    ego_episodes: Tuple[NormalizedContactEpisode, ...]
    scene_episodes: Tuple[NormalizedContactEpisode, ...]


def extract_normalized_contact_episodes(run: Mapping, *, separation_ticks: int = 4
                                        ) -> NormalizedContactTimelines:
    """Group callbacks without changing the raw evidence or conflating the two sensors.

    A recontact follows at least separation_ticks unoccupied ticks. Follow-up
    is measured from onset to the last observed decision, so paired reports
    can use the shorter of the two observed horizons. Severity sums include
    every available impulse, even when several arrive in the same frame.
    """
    if type(separation_ticks) is not int or separation_ticks < 1:
        raise ValueError("expected positive separation_ticks")
    extract_contact_profile(run)  # Validate ego actor bindings, clock and callbacks.
    actors = run["actors"]
    roles = {actor: role for role, actor in actors.items()}
    start = run["timeline"]["observation_start_frame"]
    last = len(run.get("decisions", ())) - 1

    def timeline(events, ego):
        if not isinstance(events, (list, tuple)):
            raise ValueError("invalid contact sequence")
        grouped = defaultdict(list)
        for event in events:
            if not isinstance(event, Mapping):
                raise ValueError("invalid contact event")
            role = "ego" if ego else event.get("actor_role")
            actor = event.get("actor_id", actors.get(role) if _role(role) else None)
            other, frame = event.get("other_actor_id"), event.get("frame")
            if (type(frame) is not int or frame < start or type(actor) is not int
                    or type(other) is not int or actor not in roles
                    or role is not None and roles[actor] != role
                    or event.get("other_role", roles.get(other, "external")) != roles.get(other, "external")):
                raise ValueError("invalid contact clock or actor pair")
            grouped[actor, other].append((frame - start, _impulse_norm(event)))

        episodes = []
        for (actor, other), callbacks in grouped.items():
            ticks = sorted({tick for tick, _ in callbacks})
            impulses = [v for _, v in callbacks if v is not None]
            episodes.append(NormalizedContactEpisode(
                roles[actor], roles.get(other, "external"), actor, other, ticks[0], ticks[-1], len(ticks),
                sum(b - a > separation_ticks for a, b in zip(ticks, ticks[1:])),
                max(impulses, default=None), fsum(impulses) if impulses else None,
                len(impulses) != len(callbacks), max(0, last - ticks[0])))
        return tuple(sorted(episodes, key=lambda e: (e.first_tick, e.actor_id, e.other_actor_id)))

    return NormalizedContactTimelines(timeline(run["collisions"], True),
                                      timeline(run.get("scene_contacts", ()), False))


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
    earlier_role_onsets: Tuple[Tuple[str, int, int], ...] = ()
    earlier_secondary: bool = False


def compare_contact_profiles(ref: ContactProfile, cand: ContactProfile, *,
                             ref_safe: bool, cand_safe: bool, onset_tolerance_ticks: int = 0) -> ContactComparison:
    if type(ref_safe) is not bool or type(cand_safe) is not bool:
        raise ValueError("expected explicit Boolean safety outcomes")
    if type(onset_tolerance_ticks) is not int or onset_tolerance_ticks < 0:
        raise ValueError("expected nonnegative onset_tolerance_ticks")
    loss = ref_safe and not cand_safe
    earlier = (ref.first_tick is not None and cand.first_tick is not None
               and cand.first_tick < ref.first_tick - onset_tolerance_ticks)
    onset = dict(ref.first_tick_by_role)
    earlier_roles = tuple((role, onset[role], tick) for role, tick in cand.first_tick_by_role
                          if role in onset and tick < onset[role] - onset_tolerance_ticks)
    earlier_secondary = any(role not in cand.primary_roles or not earlier for role, _, _ in earlier_roles)
    primary = cand.primary_roles - ref.primary_roles
    new = cand.all_roles - ref.all_roles
    secondary = new - cand.primary_roles
    regression = loss or bool(primary) or earlier
    secondary_regression = bool(secondary) or earlier_secondary
    return ContactComparison(loss, earlier, primary, new, secondary, regression, secondary_regression,
                             regression or secondary_regression, loss or bool(new),
                             earlier_roles, earlier_secondary)


@dataclass(frozen=True, order=True)
class HarmAtom:
    """Containment uses the five identity fields. Timing is separate audit evidence."""

    episode_id: str
    family_uid: str
    regime: str
    actor_role: str
    kind: str
    onset_tick: Optional[int] = field(default=None, compare=False)

    def __post_init__(self):
        if (not all(_role(s) for s in (self.episode_id, self.family_uid, self.regime, self.actor_role, self.kind))
                or self.onset_tick is not None and (type(self.onset_tick) is not int or self.onset_tick < 0)):
            raise ValueError("invalid harm atom")


def extract_harm_atoms(episode_id: str, family_uid: str, regime: str,
                       ref_profile: ContactProfile, cand_profile: ContactProfile, *,
                       ref_safe: bool, cand_safe: bool, onset_tolerance_ticks: int = 0) -> FrozenSet[HarmAtom]:
    change = compare_contact_profiles(ref_profile, cand_profile, ref_safe=ref_safe, cand_safe=cand_safe,
                                      onset_tolerance_ticks=onset_tolerance_ticks)
    onsets = dict(cand_profile.first_tick_by_role)
    identity = episode_id, family_uid, regime
    atoms = set()
    if change.safe_loss:
        atoms.add(HarmAtom(*identity, "safe", "safe_loss", cand_profile.first_tick))
    for role in change.new_primary_roles:
        atoms.add(HarmAtom(*identity, role, "primary_role", onsets[role]))
    for role in change.new_secondary_roles:
        atoms.add(HarmAtom(*identity, role, "secondary_role", onsets[role]))
    if change.first_earlier:
        for role in cand_profile.primary_roles:
            atoms.add(HarmAtom(*identity, role, "earlier_primary", onsets[role]))
    for role, _, tick in change.earlier_role_onsets:
        if role not in cand_profile.primary_roles or not change.first_earlier:
            atoms.add(HarmAtom(*identity, role, "earlier_secondary", tick))
    return frozenset(atoms)
