"""Semantic parents, split custody and exact release serialization for G1a."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field, fields
from fractions import Fraction as F
from pathlib import Path
from random import Random
from string import ascii_lowercase

from .manifest import Split, SplitCustodyError, _assignment, family_hash, parent_for_split
from .reward_and_replay import CONSTRAINTS
from .types import FrozenMap, Obligation, TariffTable, exact


LAMBDA_C_GRID = (F(1, 4), F(1, 2), F(1))
_TWINS = ("demand_twin", "xor_twin")
REGIMES = FrozenMap({
    "D1": ("aligned", "shift_primary", "sham_noise", *_TWINS),
    "D2": ("aligned", "shift_poly", "shift_sort", "shift_both", *_TWINS),
    "D3": ("stationary", "mechanism", "sensor_shift", "confounded", *_TWINS),
})
_PARAM_KEYS = {
    "D1": frozenset(("scale", "legacy_unit", "shifted_unit", "disc_div", "tax_div",
                     "credit_div", "audit_mod", "checkout_amt", "return_amt", "audit_amt",
                     "probe_amt", "noise")),
    "D2": frozenset(("c", "n_query", "n_sentinel", "records")),
    "D3": frozenset(("alpha", "gamma", "beta", "sensor_bias", "lag_a", "lag_b", "x", "action")),
}
_TWIN_PARAM_KEYS = frozenset(("world", "mask", "stimulus"))
_SPLITS = (Split.TRAIN, Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM)
_SCALES = (10, 20, 25, 50, 100, 120, 200, 250, 500, 1000)
_UNITS = (("cent", "dollar"), ("mm", "m"), ("ms", "s"), ("gram", "kg"),
          ("bps", "pct"), ("ml", "l"), ("minor", "major"), ("unit", "pack"))
_LAGS = tuple(F(i, 2) for i in range(-4, 5) if i)


def _check_split(split):
    if type(split) is not Split or split not in _SPLITS:
        raise SplitCustodyError("Inaccessible split")


def _check_exact(value):
    if isinstance(value, FrozenMap):
        for key, item in value.items():
            if type(key) is not str or key == "$fraction":
                raise ValueError("Invalid parameter name")
            _check_exact(item)
    elif isinstance(value, tuple):
        for item in value:
            _check_exact(item)
    elif type(value) not in (str, int, F):
        raise TypeError("Expected exact semantic parameters")


@dataclass(frozen=True)
class FamilySpec:
    parent_id: str
    domain: str
    split: Split
    regime: str
    params: FrozenMap
    obligations_spec: tuple[Obligation, ...]
    budget: F
    tariffs: TariffTable
    lambda_c: F
    extra_nodes: int
    alias_seed: int

    def __post_init__(self):
        _check_split(self.split)
        family_hash(self.parent_id)
        if self.domain not in REGIMES or self.regime not in REGIMES[self.domain]:
            raise SplitCustodyError("Unknown domain or regime")
        if (type(self.alias_seed) is not int or type(self.extra_nodes) is not int
                or not 0 <= self.extra_nodes <= (6 if self.domain == "D1" else 5)):
            raise ValueError("Invalid alias seed or topology")
        if type(self.tariffs) is not TariffTable or min(exact(self.lambda_c), exact(self.budget)) < 0:
            raise ValueError("Invalid tariff, multiplier or budget")
        params = FrozenMap(self.params)
        required = _PARAM_KEYS[self.domain]
        if self.regime in _TWINS:
            required = required | _TWIN_PARAM_KEYS
        if frozenset(params) != required:
            raise ValueError(f"Invalid parameter keys for {self.domain}/{self.regime}")
        _check_exact(params)
        clients = tuple(self.obligations_spec)
        if (not clients or any(type(o) is not Obligation or o.domain != self.domain for o in clients)
                or len({o.obligation_id for o in clients}) != len(clients)
                or not sum(o.weight for o in clients)):
            raise SplitCustodyError("Invalid client denominator")
        for client in clients:
            _check_exact(client.query)
            _check_exact(client.metadata)
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "obligations_spec", clients)
        object.__setattr__(self, "lambda_c", exact(self.lambda_c))
        object.__setattr__(self, "budget", exact(self.budget))


def _encode(value):
    if isinstance(value, F):
        return {"$fraction": [value.numerator, value.denominator]}
    if isinstance(value, FrozenMap):
        return dict(value)
    return {f.name: getattr(value, f.name) for f in fields(value)}


def _json(data, default=_encode):
    return json.dumps(data, default=default, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data, default=_encode):
    return hashlib.sha256(_json(data, default).encode()).hexdigest()


def canonical_semantic_signature(spec: FamilySpec) -> str:
    """The pre-alias program includes all client queries and the graph shape.

    Presentation order is immaterial for clients. Order within a query (in
    particular a stable-sort input) is part of the task.
    """
    def semantic_value(value):
        # Changing the representation of 1 to Fraction(1) cannot buy a new parent.
        if isinstance(value, F) and value.denominator == 1:
            return value.numerator
        return _encode(value)

    clients = sorted(spec.obligations_spec, key=lambda o: o.obligation_id)
    return _digest((spec.domain, spec.regime, spec.params, spec.extra_nodes, clients,
                    spec.budget, spec.tariffs, spec.lambda_c), semantic_value)


def _contracts(rng):
    checkout, refund, audit = rng.sample(range(10, 100), 3)
    legacy, shifted = rng.choice(_UNITS)
    params = dict(scale=rng.choice(_SCALES), legacy_unit=legacy, shifted_unit=shifted,
                  disc_div=rng.randint(4, 12), tax_div=rng.randint(3, 10),
                  credit_div=rng.randint(10, 25), audit_mod=rng.choice((31, 43, 59, 71, 97)),
                  checkout_amt=checkout, return_amt=refund, audit_amt=audit,
                  probe_amt=rng.randint(1, 9))
    return params, (
        Obligation("checkout", rng.randint(6, 9), "D1", ("payments.debit", checkout)),
        Obligation("return", rng.randint(2, 5), "D1", ("payments.refund", refund)),
        Obligation("audit", 1, "D1", ("audit.archive", audit), True, True),
    )


def _formal_specs(rng):
    query, sentinel = rng.sample(range(1, 10), 2)
    length, key_count = rng.randint(2, 4), rng.randint(2, 10)
    labels = rng.sample(ascii_lowercase, length)
    tie = rng.randrange(key_count)
    records = [(tie, max(labels[:2])), (tie, min(labels[:2]))]
    # Insert the other rows at arbitrary positions while keeping an inversion
    # in at least one tie group. Every lexical bug is observable.
    for label in labels[2:]:
        records.insert(rng.randrange(len(records) + 1), (rng.randrange(key_count), label))
    params = dict(c=rng.randint(1, 24), n_query=query, n_sentinel=sentinel, records=tuple(records))
    # Keep the normalized stable-sort weight at 4/9 so its marginal break-even
    # is exactly 20/27 with the default verification and lift prices.
    k = rng.randint(1, 2)
    recurrence = rng.randint(3 * k, 5 * k - 1)
    return params, (
        Obligation("recurrence", recurrence, "D2", ("square.crossless", query)),
        Obligation("stable", 4 * k, "D2", ("sort.lexical", tuple(records))),
        Obligation("identity", 5 * k - recurrence, "D2", ("square.increment", sentinel), True, True),
    )


def _dynamics(rng, regime):
    # Always draw both latent parameters. A change of regime with fixed
    # generation seed leaves public inputs and nominal coefficients unchanged.
    beta = rng.choice((F(3, 4), F(1, 2), F(5, 4), F(-3, 4), F(5, 8), F(7, 8), F(-1, 2)))
    bias = rng.choice((F(3, 8), F(5, 8), F(-3, 8), F(1, 2), F(-1, 4)))
    lag_a, lag_b, left, right = rng.sample(_LAGS, 4)
    params = dict(alpha=rng.choice((F(1), F(2), F(1, 2), F(3, 2))),
                  gamma=rng.choice((F(1), F(2), F(-1))),
                  beta=beta if regime in ("mechanism", "confounded") else F(),
                  sensor_bias=bias if regime == "sensor_shift" else F(),
                  lag_a=lag_a, lag_b=lag_b, x=F(rng.randint(1, 3)), action=F(rng.randint(-2, 2)))

    def query(lag):
        x = F(rng.randint(1, 3))
        return x - lag, x, F(rng.randint(-2, 2))

    return params, (
        Obligation("left", rng.randint(3, 8), "D3", query(left)),
        Obligation("right", rng.randint(3, 8), "D3", query(right)),
        Obligation("reset", 1, "D3", query(0), True, True),
    )


def make_family_spec(domain: str, regime: str, *, seed: int = 0, split: Split = Split.TRAIN,
                     parent_id: str | None = None, alias_seed: int | None = None,
                     lambda_c: F = F(1, 4), tariffs: TariffTable = TariffTable(),
                     budget: F = F(3), extra_nodes: int | None = None) -> FamilySpec:
    """Draw a semantic program independently of the alias and split streams."""
    _check_split(split)
    if domain not in REGIMES or regime not in REGIMES[domain]:
        raise SplitCustodyError("Unknown domain or regime")
    if type(seed) is not int:
        raise TypeError("Expected an integer generation seed")
    if parent_id is None:
        lineage = _digest((domain, regime, seed))[:32]
        parent_id = parent_for_split(f"g1a-{lineage}", split)
    rng = Random(f"g1a-program/{domain}/{seed}")
    if domain == "D1":
        params, clients = _contracts(rng)
        params["noise"] = (Random(f"g1a-noise/{seed}").randint(1, 9)
                           if regime == "sham_noise" else 0)
    elif domain == "D2":
        params, clients = _formal_specs(rng)
    else:
        params, clients = _dynamics(rng, regime)
    if extra_nodes is None:
        extra_nodes = rng.randrange(7 if domain == "D1" else 6)
    if regime in _TWINS:
        private = Random(f"g1a-world/{domain}/{seed}")
        params.update(world=private.randrange(4), mask=private.randrange(4), stimulus=rng.randint(1, 99))
        if regime == "demand_twin":
            weights = [rng.randint(7, 9), rng.randint(1, 3)]
            rng.shuffle(weights)
            clients = tuple(Obligation(name, weights[i], domain, ("bit", i))
                            for i, name in enumerate(("a", "b")))
        else:
            clients = (Obligation("parity", rng.randint(1, 9), domain, ("parity",)),)
    if alias_seed is None:
        alias_seed = Random(f"g1a-alias/{domain}/{seed}").getrandbits(64)
    return FamilySpec(parent_id, domain, split, regime, FrozenMap(params), clients, budget,
                      tariffs, lambda_c, extra_nodes, alias_seed)


_CONSTRAINT_DIGEST = _digest((sorted(CONSTRAINTS.keys), CONSTRAINTS.lower, CONSTRAINTS.upper))


@dataclass(frozen=True)
class DomainReleaseManifest:
    domain: str
    parent_ids: tuple[str, ...]
    split_counts: FrozenMap
    split_digests: FrozenMap


def _split_summary(rows, splits):
    grouped = {s: [] for s in splits}
    for row in rows:
        grouped[row[1]].append(row)
    return (FrozenMap({s: len(group) for s, group in grouped.items()}),
            FrozenMap({s: _digest((s, group)) for s, group in grouped.items()}))


@dataclass(frozen=True)
class ReleaseManifest:
    release_id: str
    seed: int
    families: tuple[FamilySpec, ...]
    tariffs: TariffTable = TariffTable()
    lambda_c_grid: tuple[F, ...] = LAMBDA_C_GRID
    schema_version: str = "g1a-1"
    constraint_spec_digest: str = _CONSTRAINT_DIGEST
    scoring_version: str = "g1a-1"
    domain_manifests: FrozenMap = field(init=False)
    split_counts: FrozenMap = field(init=False)
    split_digests: FrozenMap = field(init=False)

    def __post_init__(self):
        families = tuple(self.families)
        grid = tuple(map(exact, self.lambda_c_grid))
        if (not families or type(self.release_id) is not str or not self.release_id.strip()
                or type(self.seed) is not int or type(self.tariffs) is not TariffTable
                or self.constraint_spec_digest != _CONSTRAINT_DIGEST
                or self.schema_version != "g1a-1" or self.scoring_version != "g1a-1"
                or not grid or not 0 <= min(grid) < F(20, 27) < max(grid)
                or len(set(grid)) != len(grid)):
            raise SplitCustodyError("Invalid or unsupported release configuration")
        by_domain = {d: [] for d in REGIMES}
        rows = []
        parents, signatures = set(), set()
        for spec in families:
            if type(spec) is not FamilySpec or spec.domain not in REGIMES:
                raise SplitCustodyError("Unknown family")
            _check_split(spec.split)
            if spec.tariffs != self.tariffs or spec.lambda_c not in grid:
                raise SplitCustodyError("Family prices differ from the frozen release")
            signature = canonical_semantic_signature(spec)
            if spec.parent_id in parents or signature in signatures:
                raise SplitCustodyError("Repeated parent or semantic program")
            if _assignment(family_hash(spec.parent_id)) is not spec.split:
                raise SplitCustodyError("Parent belongs to a different split")
            parents.add(spec.parent_id)
            signatures.add(signature)
            row = (spec.parent_id, spec.split, spec.alias_seed, signature)
            by_domain[spec.domain].append(row)
            rows.append(row)
        splits = _SPLITS if any(s.split is Split.CONFIRM for s in families) else _SPLITS[:3]
        domains = {d: DomainReleaseManifest(d, tuple(r[0] for r in group),
                                            *_split_summary(group, splits))
                   for d, group in by_domain.items()}
        counts, digests = _split_summary(rows, splits)
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "lambda_c_grid", grid)
        object.__setattr__(self, "domain_manifests", FrozenMap(domains))
        object.__setattr__(self, "split_counts", counts)
        object.__setattr__(self, "split_digests", digests)

    def manifest_digest(self) -> str:
        return _digest(self)


def build_release_manifest(seed: int = 0, train_count: int = 1024, dev_count: int = 256,
                           locked_pilot_count: int = 256, *, confirm_count: int = 0,
                           release_id: str = "g1a-1", tariffs: TariffTable = TariffTable(),
                           lambda_c_grid: tuple[F, ...] = LAMBDA_C_GRID, budget: F = F(3)
                           ) -> ReleaseManifest:
    """Balance domains per split, then rotate each regime through the price grid."""
    counts = (train_count, dev_count, locked_pilot_count, confirm_count)
    grid = tuple(map(exact, lambda_c_grid))
    if any(type(n) is not int or n < 0 for n in counts) or not grid:
        raise ValueError("Invalid split counts or price grid")
    if not min(grid) < F(20, 27) < max(grid):
        raise ValueError("Price grid must straddle 20/27")
    domains = tuple(REGIMES)
    families = []
    for offset, (split, count) in enumerate(zip(_SPLITS, counts)):
        rng = Random(f"g1a-release/{seed}/{split.value}")
        for index in range(count):
            ordinal, position = divmod(index, len(domains))
            domain = domains[(position + offset) % len(domains)]
            cycle, slot = divmod(ordinal, len(REGIMES[domain]))
            families.append(make_family_spec(
                domain, REGIMES[domain][slot], seed=rng.getrandbits(96), split=split,
                tariffs=tariffs, budget=budget, lambda_c=grid[(slot + cycle + position) % len(grid)],
            ))
    return ReleaseManifest(release_id, seed, tuple(families), tariffs, grid)


def iter_split(manifest: ReleaseManifest, split: Split, *, allow_locked: bool = False
               ) -> Iterator[FamilySpec]:
    _check_split(split)
    if split in (Split.LOCKED_PILOT, Split.CONFIRM) and allow_locked is not True:
        raise SplitCustodyError("Locked split requires explicit access")
    if type(manifest) is not ReleaseManifest:
        raise SplitCustodyError("A frozen release is required")
    return (spec for spec in manifest.families if spec.split is split)


def training_families(manifest: ReleaseManifest) -> tuple[FamilySpec, ...]:
    return tuple(iter_split(manifest, Split.TRAIN))


def dev_families(manifest: ReleaseManifest) -> tuple[FamilySpec, ...]:
    return tuple(iter_split(manifest, Split.DEV))


def save_release_manifest(manifest: ReleaseManifest, path: str | Path) -> None:
    data = _encode(manifest)
    data["manifest_digest"] = manifest.manifest_digest()
    Path(path).write_text(_json(data) + "\n", encoding="utf-8")


def _decode(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise SplitCustodyError("Duplicate release field")
    if "$fraction" in data:
        parts = data["$fraction"]
        if (len(data) != 1 or type(parts) is not list or len(parts) != 2
                or any(type(i) is not int for i in parts) or parts[1] <= 0):
            raise SplitCustodyError("Invalid exact quantity")
        value = F(*parts)
        if [value.numerator, value.denominator] != parts:
            raise SplitCustodyError("Non-canonical exact quantity")
        return value
    return data


def load_release_manifest(path: str | Path) -> ReleaseManifest:
    """Check the file, rebuild every derived index, and check the rebuilt release."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_decode)
        expected = data.pop("manifest_digest")
        if expected != _digest(data):
            raise SplitCustodyError("Release digest mismatch")
        for key in ("domain_manifests", "split_counts", "split_digests"):
            del data[key]
        data["tariffs"] = TariffTable(**data["tariffs"])
        families = []
        for row in data.pop("families"):
            row["split"] = Split(row["split"])
            row["tariffs"] = TariffTable(**row["tariffs"])
            row["obligations_spec"] = tuple(Obligation(**o) for o in row["obligations_spec"])
            families.append(FamilySpec(**row))
        manifest = ReleaseManifest(families=tuple(families), **data)
        if manifest.manifest_digest() != expected:
            raise SplitCustodyError("Release indices differ from the frozen cohort")
        return manifest
    except SplitCustodyError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SplitCustodyError("Malformed release") from exc
