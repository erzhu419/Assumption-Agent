"""Custodian lock for one domain of active_revocation_v1.

The only inputs to grouping are eligibility and individual ancestry keys.
Keep every candidate, including exclusions, in the commitment so an audit can
recompute the entire assignment without consulting diagnostic or outcome data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

from .preflight import PROTOCOL_NAME, canonical_json_bytes, strict_sha256
from .seal import assert_ancestry_allowed, assert_not_sealed_manifest


class UnionFind:
    """Connect families on any shared, namespaced ancestry key, transitively."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._size: dict[str, int] = {}
        self._first: dict[str, str] = {}

    def find(self, member: str) -> str:
        if member not in self._parent:
            self._parent[member] = member
            self._size[member] = 1
        while self._parent[member] != member:
            self._parent[member] = self._parent[self._parent[member]]
            member = self._parent[member]
        return member

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            if self._size[a] < self._size[b]:
                a, b = b, a
            self._parent[b] = a
            self._size[a] += self._size.pop(b)

    def add(self, family_id: str, ancestry_keys: Iterable[str] = ()) -> None:
        self.find(family_id)
        if isinstance(ancestry_keys, str):
            ancestry_keys = (ancestry_keys,)
        for key in ancestry_keys:
            self.union(family_id, self._first.setdefault(key, family_id))


@dataclass(frozen=True, slots=True)
class RegistryCandidate:
    family_id: str
    domain: str
    sort_key: str
    immutable_hash: str
    ancestry_keys: tuple[str, ...]
    eligible: bool
    rejection_reasons: tuple[str, ...]
    dossier_sha256: str
    manifest: dict[str, Any]

    def __post_init__(self) -> None:
        assert_not_sealed_manifest(self.manifest, context="registry candidate")
        assert_ancestry_allowed((self.family_id,), context="registry candidate")
        assert_ancestry_allowed(self.ancestry_keys, context=self.family_id)
        if type(self.ancestry_keys) not in (list, tuple) or type(self.rejection_reasons) not in (list, tuple):
            raise ValueError("expected arrays of ancestry keys and exclusion reasons")
        if not all(type(x) is str and x.strip() for x in (
            self.family_id, self.domain, self.sort_key, self.immutable_hash,
            *self.ancestry_keys, *self.rejection_reasons,
        )):
            raise ValueError("missing registry identity, ancestry key or exclusion reason")
        if type(self.eligible) is not bool or self.eligible == bool(self.rejection_reasons):
            raise ValueError("eligibility conflicts with exclusion reasons")
        if self.eligible and not self.ancestry_keys:
            raise ValueError("eligible candidate requires ancestry")
        if self.dossier_sha256 != strict_sha256(self.manifest):
            raise ValueError("dossier digest mismatch")
        object.__setattr__(self, "ancestry_keys", tuple(sorted(set(self.ancestry_keys))))
        object.__setattr__(self, "rejection_reasons", tuple(self.rejection_reasons))
        object.__setattr__(self, "manifest", json.loads(canonical_json_bytes(self.manifest)))


def _components(rows: tuple[RegistryCandidate, ...]) -> dict[str, tuple[str, ...]]:
    graph = UnionFind()
    for row in rows:
        if row.eligible:
            graph.add(row.family_id, row.ancestry_keys)

    # Rows are already ordered by the frozen selection criteria. A union-find
    # root depends on insertion order and need not be the representative.
    groups: dict[str, list[RegistryCandidate]] = {}
    for row in rows:
        if row.eligible:
            groups.setdefault(graph.find(row.family_id), []).append(row)

    components = {}
    seen_keys: set[str] = set()
    for group in groups.values():
        members = tuple(row.family_id for row in group)
        keys = sorted({key for row in group for key in row.ancestry_keys})
        assert_not_sealed_manifest({"ancestry_keys": keys, "members": members}, context="component")
        assert_ancestry_allowed((*members, *keys), context="component")
        if not seen_keys.isdisjoint(keys):
            raise ValueError("shared ancestry across components")
        seen_keys.update(keys)
        components[members[0]] = members
    return components


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate registry field")
    return result


@dataclass(frozen=True, slots=True)
class FrozenFamilyRegistry:
    protocol: str
    candidates: tuple[RegistryCandidate, ...]
    components: dict[str, tuple[str, ...]]
    development: tuple[str, ...]
    controlled: tuple[str, ...]
    conditional_canary: tuple[str, ...]
    reserve: tuple[str, ...]
    sufficient_support: bool
    registry_commitment: str

    @classmethod
    def freeze(cls, candidates: Iterable[RegistryCandidate]) -> FrozenFamilyRegistry:
        # Revalidate and detach caller-owned dossiers, even for rejected rows.
        rows = tuple(sorted((replace(row) for row in candidates),
                            key=lambda row: (row.sort_key, row.immutable_hash, row.family_id)))
        if len({row.domain for row in rows}) > 1:
            raise ValueError("split each domain independently")
        if len({row.family_id for row in rows}) != len(rows):
            raise ValueError("duplicate family id")
        components = _components(rows)
        reps = tuple(components)
        if len({(r.sort_key, r.immutable_hash) for r in rows if r.family_id in components}) != len(reps):
            raise ValueError("ambiguous order between independent components")
        development, controlled, canary = reps[:8], reps[8:20], reps[20:23]
        sufficient = (len(development), len(controlled), len(canary)) == (8, 12, 3)
        registry = cls(PROTOCOL_NAME, rows, components, development, controlled, canary,
                       reps[23:], sufficient, "")
        payload = asdict(registry)
        del payload["registry_commitment"]
        return replace(registry, registry_commitment=strict_sha256(payload))

    def verify_integrity(self) -> bool:
        """Independently replay grouping and phase assignment, even for a rehashed lock."""
        try:
            replay = type(self).freeze(self.candidates)
            return canonical_json_bytes(asdict(self)) == canonical_json_bytes(asdict(replay))
        except (TypeError, ValueError):
            return False

    def save(self, path: str | Path) -> None:
        if not self.verify_integrity():
            raise ValueError("invalid registry")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical_json_bytes(asdict(self)) + b"\n")

    @classmethod
    def load(cls, path: str | Path) -> FrozenFamilyRegistry:
        payload = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique_object)
        assert_not_sealed_manifest(payload, context="family registry")
        assert_not_sealed_manifest({"ancestry": payload.get("components", {})}, context="locked components")
        try:
            replay = cls.freeze(RegistryCandidate(**row) for row in payload["candidates"])
        except (TypeError, KeyError) as exc:
            raise ValueError("malformed family registry") from exc
        if canonical_json_bytes(asdict(replay)) != canonical_json_bytes(payload):
            raise ValueError("registry differs from deterministic freeze")
        return replay
