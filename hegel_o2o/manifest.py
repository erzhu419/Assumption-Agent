"""Canonical external clients, parent assignments and finite calibration tasks."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from copy import copy
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Iterable, Mapping

from .types import FrozenMap, Obligation, ProbeQuery, TariffTable


EXTERNAL_OBLIGATIONS = FrozenMap({
    "D1": (
        Obligation("checkout", 8, "D1", ("payments.debit", 25)),
        Obligation("return", 2, "D1", ("payments.refund", 15)),
        Obligation("audit", 1, "D1", ("audit.archive", 101), True, True),
    ),
    "D2": (
        Obligation("recurrence", 4, "D2", ("square.crossless", 2)),
        Obligation("stable", 4, "D2", ("sort.lexical", ((1, "b"), (1, "a")))),
        Obligation("identity", 1, "D2", ("square.increment", 5), True, True),
    ),
    "D3": (
        Obligation("left", 4, "D3", (Fraction(1, 2), 1, 0)),
        Obligation("right", 4, "D3", (Fraction(3, 2), 1, 0)),
        Obligation("reset", 1, "D3", (1, 1, 0), True, True),
    ),
})


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    LOCKED_PILOT = "locked_pilot"
    CONFIRM = "confirm"
    SEALED_D4 = "sealed_d4"


class SplitCustodyError(ValueError):
    """An operation would cross a frozen split or change its accounting."""


@dataclass(frozen=True, eq=False)
class _EpisodeSeal:
    """A kernel, its journal and its scoring view share this exact seal."""

    manifest_digest: str | None
    episode_id: str = field(init=False, default_factory=lambda: secrets.token_hex(16))


def family_hash(parent_id: str) -> str:
    """Hash the parent alone, before domain selection or variant generation."""
    if not isinstance(parent_id, str) or not parent_id.strip():
        raise ValueError("A nonempty parent identifier is required")
    return hashlib.sha256(parent_id.encode()).hexdigest()


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _canonical(value):
    """Normalize exact task data, including nested mappings, before hashing."""
    if isinstance(value, Mapping):
        entries = [(_canonical(k), _canonical(v)) for k, v in value.items()]
        return "map", sorted(entries, key=json.dumps)
    if isinstance(value, tuple):
        return "tuple", tuple(map(_canonical, value))
    if isinstance(value, Fraction):
        return "rational", value.numerator, value.denominator
    if isinstance(value, ProbeQuery):
        return "probe", value.name, _canonical(value.arguments)
    return value


def denominator_digest(obligations: Iterable[Obligation]) -> str:
    rows = sorted(
        ((o.domain, o.obligation_id, str(o.weight), o.legacy_scope_member, o.untouched_sentinel,
          _canonical(o.query), _canonical(o.metadata)) for o in obligations),
        key=lambda row: row[:2],
    )
    if not any(Fraction(row[2]) for row in rows) or len({row[:2] for row in rows}) != len(rows):
        raise SplitCustodyError("The client denominator must be nonempty and unique")
    return _digest(rows)


def _assignment(parent_hash: str) -> Split:
    buckets = (Split.TRAIN,) * 7 + (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM)
    return buckets[int(parent_hash, 16) % len(buckets)]


def parent_for_split(prefix: str, split: Split) -> str:
    """Generate a new synthetic parent in the requested immutable hash partition."""
    if not isinstance(split, Split) or split is Split.SEALED_D4:
        raise SplitCustodyError("Inaccessible split")
    family_hash(prefix)
    index = 0
    while True:
        parent = f"{prefix}-{index}"
        if _assignment(family_hash(parent)) is split:
            return parent
        index += 1


@dataclass(frozen=True)
class SplitManifest:
    assignments: tuple[tuple[str, Split], ...]
    tariff_digest: str
    denominator_digest: str

    def __post_init__(self):
        seen = set()
        for key, split in self.assignments:
            if (not re.fullmatch("[0-9a-f]{64}", key) or key in seen
                    or not isinstance(split, Split) or split is Split.SEALED_D4):
                raise SplitCustodyError("Duplicate parent or inaccessible split")
            if split is not _assignment(key):
                raise SplitCustodyError("Parent assigned outside its canonical partition")
            seen.add(key)
        if not seen:
            raise SplitCustodyError("Empty split manifest")
        object.__setattr__(self, "assignments", tuple(sorted((k, v) for k, v in self.assignments)))

    @classmethod
    def freeze(
        cls, splits: Mapping[Split, Iterable[str]], tariffs: TariffTable,
        obligations: Iterable[Obligation],
    ) -> SplitManifest:
        rows = tuple((family_hash(p), split) for split, parents in splits.items() for p in parents)
        return cls(rows, tariffs.digest(), denominator_digest(obligations))

    @classmethod
    def allocate(cls, parents: Iterable[str], tariffs: TariffTable,
                 obligations: Iterable[Obligation]) -> SplitManifest:
        """Default reproducible 70/10/10/10 partition for generated families."""
        splits = {}
        for parent_id in parents:
            splits.setdefault(_assignment(family_hash(parent_id)), []).append(parent_id)
        return cls.freeze(splits, tariffs, obligations)

    def split_for(self, parent_id: str) -> Split:
        try:
            return dict(self.assignments)[family_hash(parent_id)]
        except KeyError as error:
            raise SplitCustodyError("Unknown parent") from error

    def check(self, tariffs: TariffTable, obligations: Iterable[Obligation]) -> None:
        if (tariffs.digest(), denominator_digest(obligations)) != (
            self.tariff_digest, self.denominator_digest
        ):
            raise SplitCustodyError("Frozen tariff or client denominator changed")

    def digest(self) -> str:
        return _digest((self.assignments, self.tariff_digest, self.denominator_digest))


@dataclass(frozen=True)
class DecisionFamily:
    """Private finite support for calibration. Only the menu and weights are public."""

    clients: tuple[tuple[tuple[int, ...], Fraction], ...]
    tests: Mapping[str, tuple[int, ...]]
    prior: tuple[Fraction, ...]

    def __post_init__(self):
        object.__setattr__(self, "tests", FrozenMap(self.tests))

    @property
    def queries(self) -> dict[str, ProbeQuery]:
        return {name: ProbeQuery(name) for name in self.tests}


def build_decision_family(name: str, signals: Mapping[str, tuple[int, ...]]) -> DecisionFamily:
    """Keep the measurement tasks identical across twins and swap only their demand."""
    a, b = signals.values()
    prior = (Fraction(1, 4),) * 4
    if name in ("demand", "swap"):
        left, right = (8, 2) if name == "demand" else (2, 8)
        clients = ((a, Fraction(left)), (b, Fraction(right)))
    elif name == "xor":
        clients = ((tuple(x ^ y for x, y in zip(a, b)), Fraction(1)),)
    elif name == "rare":
        prior = tuple(Fraction(i, 100) for i in (49, 49, 1, 1))
        clients = ((a, Fraction(1)),)
    elif name == "sham":
        # Both observations vary but the client contract is unchanged.
        clients = (((0,) * 4, Fraction(1)),)
    elif name == "nuisance":
        clients = ((a, Fraction(1)),)
    else:
        raise ValueError("Unknown decision task")
    return DecisionFamily(clients, dict(sorted(signals.items())), prior)


FAMILIES = ("demand", "swap", "xor", "rare", "sham", "nuisance")


def public_alias(salt: tuple[str, str], kind: str, name: str) -> str:
    return kind + _digest((salt, kind, name))[:20]


@dataclass(frozen=True)
class ExperimentManifest:
    """A domain cohort has one partition, one tariff schedule and one set of tasks.

    The task definitions are fixed before sampling any world. Measurement vectors
    encode the canonical world order 00, 01, 10, 11 independently of paid probes.
    Price sweeps have separate digests and cannot reprice an existing episode.
    """

    allocation: SplitManifest
    domain: str
    tariffs: TariffTable
    obligations: tuple[Obligation, ...] = field(init=False)
    families: FrozenMap = field(init=False)
    _episode: _EpisodeSeal | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.allocation) is not SplitManifest or self.domain not in EXTERNAL_OBLIGATIONS:
            raise SplitCustodyError("Unknown experiment cohort")
        obligations = EXTERNAL_OBLIGATIONS[self.domain]
        self.allocation.check(self.tariffs, obligations)
        object.__setattr__(self, "obligations", obligations)
        tasks = {}
        for parent, _ in self.allocation.assignments:
            signals = {
                public_alias((self.domain, parent), "p", f"measurement{i}"): vector
                for i, vector in enumerate(((0, 0, 1, 1), (0, 1, 0, 1)))
            }
            for name in FAMILIES:
                tasks[parent, name] = build_decision_family(name, signals)
        object.__setattr__(self, "families", FrozenMap(tasks))

    @classmethod
    def allocate(cls, parents: Iterable[str], domain: str,
                 tariffs: TariffTable = TariffTable()) -> ExperimentManifest:
        allocation = SplitManifest.allocate(parents, tariffs, EXTERNAL_OBLIGATIONS[domain])
        return cls(allocation, domain, tariffs)

    def split_for(self, parent_id: str) -> Split:
        return self.allocation.split_for(parent_id)

    def decision_family(self, parent_id: str, name: str) -> DecisionFamily:
        try:
            return self.families[family_hash(parent_id), name]
        except KeyError as exc:
            raise SplitCustodyError("Unknown parent or decision task") from exc

    def check(self, tariffs: TariffTable, obligations: Iterable[Obligation]) -> None:
        self.allocation.check(tariffs, obligations)
        # Reconstruct the canonical cohort even for a deserialized manifest.
        allocation = SplitManifest(self.allocation.assignments, tariffs.digest(),
                                   denominator_digest(EXTERNAL_OBLIGATIONS[self.domain]))
        canonical = ExperimentManifest(allocation, self.domain, tariffs)
        if self != canonical:
            raise SplitCustodyError("Experiment parameters differ from their canonical definitions")

    def manifest_digest(self) -> str:
        rows = tuple((key, task.clients, task.tests, task.prior)
                     for key, task in sorted(self.families.items()))
        return _digest(("g0-v1", self.domain, self.allocation.assignments, self.tariffs.digest(),
                        denominator_digest(self.obligations), _canonical(rows)))

    def _for_episode(self, journal) -> ExperimentManifest:
        """Bind a scoring view without modifying the reusable cohort or its digest."""
        if self.manifest_digest() != journal._episode.manifest_digest:
            raise SplitCustodyError("Journal belongs to a different frozen experiment")
        view = copy(self)
        object.__setattr__(view, "_episode", journal._episode)
        return view

    def expenditure(self, journal) -> Fraction:
        """Check the original episode binding and independently reprice every receipt."""
        if self._episode is None or self._episode is not getattr(journal, "_episode", None):
            raise SplitCustodyError("Journal does not belong to this episode")
        self.check(self.tariffs, self.obligations)
        if self.manifest_digest() != self._episode.manifest_digest:
            raise SplitCustodyError("Journal belongs to a different frozen experiment")
        cost = journal.reconstructed_tariff_spend(self.tariffs)
        if cost != journal.total_spend:
            raise SplitCustodyError("Episode spending disagrees with the tariff ledger")
        return cost
