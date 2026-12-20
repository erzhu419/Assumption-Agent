"""Offline-first K0 acquisition, metadata screening and prospective power.

Acquisition never runs on import. Neither candidate selector receives
performance or power. A download receipt alone confers no eligibility.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import re
import tempfile
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from http.client import HTTPException
from math import isfinite
from pathlib import Path
from statistics import median
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen
from weakref import WeakValueDictionary

from ..adapters import lean435_verifier as lean
from ..core.betting import alpha_spend
from ..core.schema import canonical_semantic_hash, exact
from . import CostPlan, _exact_loss, k0_catalog as _k0_catalog
from .k0_catalog import (
    ARENA_A_SOURCES, ARENA_B_CLASSES, DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL, MATHLIB_REPO,
    AdmissionCode, AdmissionRecord, AppendOnlyAdmissionLog, ArenaASource, ArenaBCandidate,
    FamilyLineage, RosterDecision, Screening, _screened, lineage_conflicts,
)

MAX_LOCAL_BYTES = 1_073_741_824
_CHUNK = 1024 * 1024
_SCREENED_ELIG_RECORDS = WeakValueDictionary()


def _source_key(source):
    if isinstance(source, ArenaASource):
        return ("A", source.rank, source.name, source.version)
    if isinstance(source, ArenaBCandidate):
        return ("B", source.class_rank, source.rank, source.module, source.repository, source.tag)
    return None


def _authorize_screened_records(source, records):
    key = _source_key(source)
    if key is None:
        return
    for row in records:
        if type(row) is AdmissionRecord and row.code == AdmissionCode.ELIG_PASS:
            _SCREENED_ELIG_RECORDS[(key, row._identity())] = row


def _is_authenticated_screening(source, record):
    key = _source_key(source)
    if key is None or type(record) is not AdmissionRecord or record.code != AdmissionCode.ELIG_PASS:
        return False
    try:
        return _SCREENED_ELIG_RECORDS.get((key, record._identity())) is record
    except TypeError:
        return False


_k0_catalog._SCREENING_VALIDATOR = _is_authenticated_screening


@dataclass(frozen=True)
class CrossingPower:
    n: int
    threshold: Fraction
    power: Fraction | None
    lower_bound: Fraction
    terminal_wealth: Fraction | None

    @property
    def status(self):
        return "PASS" if self.lower_bound >= Fraction(9, 10) else "HOLD"


def prospective_crossing_power(
    distribution: Mapping | None = None, *, p=Fraction(1, 10), stake=Fraction(40, 9),
    j: int = 1, m_j: int = 1, n: int | None = None, budget: int | None = None,
    fixed_cost: int = 1, probe_cost: int = 2, unavailable: int = 0,
    population: Mapping | None = None, mean_lower_bound=None, cut=None,
    max_states: int = 100_000,
) -> CrossingPower:
    """Absorb first crossings, including paths which subsequently fall.

    Supply an i.i.d. loss -> probability law, an eligible loss -> count
    histogram for sampling without replacement, or a conditional mean floor
    and cut. P(Z >= cut | past) >= (floor-cut)/(1-cut) on [0,1]. Replacing
    successes by cut and failures by zero gives a conservative lower bound.
    Any pruned states also contribute zero to the bound.

    n includes paid unavailable probes. An explicit budget caps even a
    scheduled horizon. The default episode has 16 units.
    """
    p, stake = exact(p), exact(stake)
    threshold = 1 / alpha_spend(j, m_j)
    if not 0 < p <= 1 or not 0 <= stake <= 1 / p:
        raise ValueError("invalid prospective null or stake")
    if n is None and budget is None:
        budget = 16
    plan = CostPlan(budget if budget is not None else 16, fixed_cost, probe_cost)
    if (any(type(i) is not int or i < 0 for i in (unavailable, max_states))
            or n is not None and (type(n) is not int or n < 0) or not max_states):
        raise ValueError("invalid schedule")
    if budget is not None:
        slots = plan.max_probes
        n = slots if n is None else min(n, slots)
    n = max(0, n - unavailable)
    if sum(x is not None for x in (distribution, population, mean_lower_bound)) != 1:
        raise ValueError("supply one predeclared alternative")
    is_exact = mean_lower_bound is None
    if not is_exact:
        if cut is None:
            raise ValueError("a loss cut is required")
        cut, floor = _exact_loss(cut), _exact_loss(mean_lower_bound)
        if not 0 < cut < floor <= 1:
            raise ValueError("expected 0 < cut < conditional mean floor <= 1")
        prob = (floor - cut) / (1 - cut)
        distribution = {cut: prob, 0: 1 - prob}
    finite = population is not None
    law = population if finite else distribution
    if finite and any(type(v) is not int or v <= 0 for v in law.values()):
        raise ValueError("positive eligible population counts required")
    losses = tuple(_exact_loss(z) for z in law)
    weights = tuple(exact(v) for v in law.values())
    if (not losses or len(set(losses)) != len(losses) or any(not 0 <= z <= 1 for z in losses)
            or min(weights) < 0 or not finite and sum(weights) != 1):
        raise ValueError("invalid bounded loss distribution")
    size = sum(weights)
    if finite:
        n = min(n, int(size))

    # Keep the terminal wealth of a deterministic path for budget audits.
    terminal = Fraction(1) if is_exact and sum(v > 0 for v in weights) == 1 else None
    paths = {(Fraction(1), weights): Fraction(1)}
    crossed = Fraction(0)
    for i in range(n):
        following = defaultdict(Fraction)
        for (wealth, counts), mass in paths.items():
            bound = p
            if finite:
                total = sum(z * (a - b) for z, a, b in zip(losses, weights, counts, strict=True))
                bound = min(Fraction(1), (size * p - total) / (size - i))
            bet = min(stake, 1 / bound) if bound > p else stake
            for k, (z, weight) in enumerate(zip(losses, counts, strict=True)):
                if not weight:
                    continue
                value = wealth * (1 + bet * (z - bound))
                chance = mass * weight / (size - i if finite else 1)
                if terminal is not None:
                    terminal = value
                if value >= threshold:
                    crossed += chance
                    if terminal is None:
                        continue
                    chance = Fraction(0)
                rest = counts[:k] + (weight - 1,) + counts[k + 1:] if finite else counts
                following[value, rest] += chance
        if len(following) > max_states:
            is_exact = False
            following = dict(sorted(following.items(), key=lambda kv: -kv[1])[:max_states])
        paths = following
        if not paths:
            break
    return CrossingPower(n, threshold, crossed if is_exact else None, crossed, terminal)


def _digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(_CHUNK), b""):
        h.update(chunk)
    return h.hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return _digest(stream)


def _normalized(header):
    return re.sub("[^a-z0-9]+", "_", header.lower()).strip("_")


def resolve_fields(source: ArenaASource, headers: Iterable[str]) -> dict[str, str]:
    """Apply the catalog's first-match rule to joined/reshaped columns."""
    columns = {}
    for name in headers:
        key = _normalized(name)
        if not key or key in columns:
            raise ValueError("ambiguous normalized field")
        columns[key] = name
    chosen = {}
    for role, aliases in source.field_aliases:
        for alias in aliases:
            if _normalized(alias) in columns:
                chosen[role] = columns[_normalized(alias)]
                break
        else:
            raise ValueError(f"missing field {role}")
    return chosen


_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TEMPORAL = {"5", "7", "8", "R1"}


def _number(value):
    text = str(value).strip()
    if not _NUMBER.fullmatch(text):
        raise ValueError("expected a finite numeric measurement")
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal") from exc


def _canonical_id(value):
    if type(value) not in (str, int, float, Decimal):
        raise ValueError("missing identity")
    text = str(value).strip()
    if not text or re.fullmatch(r"[+-]?(?:s?nan|inf(?:inity)?)", text, re.I):
        raise ValueError("invalid identity")
    if not _NUMBER.fullmatch(text):
        return text
    number = _number(text)
    if not number:
        return "0"
    # Fixed point avoids rounding distinct long IDs to Decimal's default precision.
    if abs(number.adjusted()) > 4096:
        raise ValueError("oversized numeric identity")
    digits = format(number, "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def _numeric_key(value):
    return (0, Decimal(value)) if _NUMBER.fullmatch(value) else (1, value)


def assign_bundles(source_id: str, ids: Iterable[str], *, formal=False, periods=None):
    """Split independent parents. Temporal spans may never cross a split boundary."""
    keys = tuple(map(_canonical_id, ids))
    if len(set(keys)) != len(keys) or len(keys) < (16 if formal else 8):
        raise ValueError("insufficient independent units")
    labels = ("Cal", "D1", "D2", "Eval")
    ordered = sorted(keys, key=_numeric_key)
    if not formal and source_id in _TEMPORAL:
        if periods is None:
            periods = {key: (i, i) for i, key in enumerate(ordered)}
        # Treat overlapping parent ranges (including ties) as inseparable.
        windows, last = [], None
        for key in sorted(ordered, key=periods.__getitem__):
            start, end = periods[key]
            if last is None or start > last:
                windows.append([])
            last = max(last, end) if last is not None else end
            windows[-1].append(key)
        if len(windows) < len(labels):
            raise ValueError("insufficient disjoint forward windows")
        return tuple((key, labels[i * len(labels) // len(windows)])
                     for i, window in enumerate(windows) for key in window)
    offset = int.from_bytes(sha256(source_id.encode()).digest(), "big") % len(keys)
    ordered = ordered[offset:] + ordered[:offset]
    if formal:
        # Largest remainders preserve 2:4:4:4:2 even between full 16-item panels.
        weights = (2, 4, 4, 4, 2)
        counts = [w * len(keys) // 16 for w in weights]
        by_remainder = sorted(range(5), key=lambda i: weights[i] * len(keys) % 16, reverse=True)
        for i in by_remainder[:len(keys) - sum(counts)]:
            counts[i] += 1
        labels = tuple(label for label, count in zip((*labels, "Regression"), counts, strict=True)
                       for _ in range(count))
    return tuple((key, labels[i % len(labels)]) for i, key in enumerate(ordered))


def assign_outer_folds(roster):
    """One held-out project or lineage per fold, even on a hash collision."""
    if type(roster) is not RosterDecision or roster.status != "PASS":
        raise ValueError("incomplete roster")
    sources = roster.selected
    formal = all(isinstance(s, ArenaBCandidate) for s in sources)
    if formal:
        catalog = {c for group in ARENA_B_CLASSES for c in group.candidates}
        if not set(sources) <= catalog or sorted(s.class_rank for s in sources) != [1, 2, 3, 4, 5]:
            raise ValueError("expected one catalog module per class")
    elif len(sources) != 8 or any(s not in ARENA_A_SOURCES for s in sources):
        raise ValueError("expected eight catalog projects")
    ids = tuple(s.module if formal else s.rank for s in sources)
    if len(set(ids)) != len(ids):
        raise ValueError("repeated source")
    if not roster.verified:
        raise ValueError("unverified screening roster")
    folds = {}
    for key in sorted(ids, key=_numeric_key):
        slot = int.from_bytes(sha256(key.encode()).digest(), "big") % len(ids)
        while slot in folds:
            slot = (slot + 1) % len(ids)
        folds[slot] = key
    return tuple(folds[i] for i in range(len(ids)))


@dataclass(frozen=True)
class ParsedRow:
    """Frozen project parsers supply pre-outcome split metadata.

    unit_id identifies the smallest physical dependency to keep together.
    parent_group_id can merge source entities, e.g. stations into a cluster.
    It cannot split an entity identified by the source's own fields.
    """
    fields: Mapping[str, object]
    group_id: str
    unit_id: str
    challenge: bool
    available: bool = True
    parent_group_id: str | None = None


@dataclass(frozen=True)
class AssetHashes:
    raw: tuple[tuple[str, str], ...]
    members: tuple[tuple[str, str, str], ...]
    tables: tuple[tuple[str, str], ...]


def _verified_fetch(log, url, digest, size, verified_receipts):
    """Authenticate the exact bytes via a logged fetch or its issued receipt."""
    if isinstance(verified_receipts, Mapping):
        verified_receipts = (verified_receipts.get(url),)
    elif isinstance(verified_receipts, (AdmissionRecord, DownloadResult)):
        verified_receipts = (verified_receipts,)
    for row in verified_receipts:
        if type(row) is DownloadResult:
            if (row.code != AdmissionCode.FETCH_OK or row.url != url
                    or row.sha256 != digest or type(row.byte_count) is not int or row.byte_count != size):
                continue
            row = row._record
        if (type(row) is AdmissionRecord and row.logged and row.code == AdmissionCode.FETCH_OK
                and row.url == url and row.sha256 == digest and type(row.bytes) is int and row.bytes == size):
            return True
    try:
        with Path(log.path).open(encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH)
            for line in stream:
                row = json.loads(line)
                if (row["code"] == AdmissionCode.FETCH_OK and row["url"] == url
                        and row["sha256"] == digest and type(row["bytes"]) is int and row["bytes"] == size):
                    return True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False


def _members(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            seen = set()
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                if entry.filename in seen:
                    raise ValueError("duplicate archive member")
                seen.add(entry.filename)
                with archive.open(entry) as stream:
                    yield entry.filename, _digest(stream)
            if not seen:
                raise ValueError("empty archive")
    elif path.suffix == ".gz":
        with gzip.open(path) as stream:
            yield path.stem, _digest(stream)
    elif path.suffix == ".zip":
        raise ValueError("damaged archive")
    else:
        yield path.name, _file_digest(path)


def _table_hash(rows, visit=None):
    """Canonical JSON lines in parser order. Preserve every column, even time."""
    def cell(value):
        # Record exact decimals and numeric missing-value sentinels as tagged
        # values, keeping this digest computable even for a rejected table.
        if isinstance(value, Decimal) or isinstance(value, float) and not isfinite(value):
            return {type(value).__name__: str(value)}
        return value

    h = sha256()
    for row in rows:
        if visit is not None:
            visit(row)
        record = [cell(row.group_id), cell(row.unit_id), cell(row.parent_group_id), row.challenge,
                  row.available, {key: cell(value) for key, value in row.fields.items()}]
        h.update(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                            allow_nan=False).encode() + b"\n")
    return h.hexdigest()


def asset_hashes(assets: Mapping[str, Path], tables: Mapping[str, Iterable[ParsedRow]]) -> AssetHashes:
    """Measure a local snapshot before pinning it for independent replay."""
    return AssetHashes(
        tuple(sorted((url, _file_digest(path)) for url, path in assets.items())),
        tuple(sorted((url, name, h) for url, p in assets.items() for name, h in _members(p))),
        tuple(sorted((name, _table_hash(rows)) for name, rows in tables.items())),
    )


# RMS is computed from all three measured components of a complete fan run.
_RESPONSES = {
    "1": ("current",), "2": ("q_rem",), "3": ("strength",), "4": ("ts1",),
    "5": ("s1_f1",), "6": ("x", "y", "z"), "7": ("pm2_5",),
    "8": ("discharge_spec",), "R1": ("load",), "R2": ("rssi",),
}
_PARENTS = {
    "1": ("model",), "2": ("condition_id",), "3": (),
    "4": ("cooler", "valve", "pump_leak", "accumulator"), "5": ("batch",),
    "6": ("wconfid", "pctid"), "7": ("station",), "8": ("region",),
    "R1": ("client_id",), "R2": ("building_id", "floor", "space_id", "phone_id"),
}
_PHYSICAL = {
    "1": ("module_id",), "2": ("cell_id",),
    "3": ("cement", "slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate"),
    "7": ("station",), "8": ("catchment_id",), "R1": ("client_id",),
}


def _row_metadata(rank, values, group):
    for field in _RESPONSES[rank]:
        response = _number(values[field])
        if rank == "R2" and response == 100:
            raise ValueError("non-detection sentinel")
    parent_keys = ("cluster",) if "cluster" in values else _PARENTS[rank]
    keys = tuple(_canonical_id(values[key]) for key in parent_keys)
    # Concrete's recipe cluster is a frozen parser output. Also check every
    # ingredient tuple independently of the supplied cluster and unit IDs.
    parent = group
    if keys:
        parent = keys[0] if len(keys) == 1 else json.dumps(keys)
    physical = tuple(_canonical_id(values[key]) for key in _PHYSICAL.get(rank, ()))
    period = challenge = None
    if rank in ("5", "7"):
        value = _number(values["batch" if rank == "5" else "year"])
        if not 1 <= value <= (10 if rank == "5" else 9999) or value != int(value):
            raise ValueError("invalid batch or year")
        period = int(value)
        if rank == "5":
            challenge = period >= 7
        else:
            month = _number(values["month"])
            if month not in range(1, 13):
                raise ValueError("invalid calendar month")
            challenge = month in (11, 12, 1, 2)
    elif rank == "8":
        date = datetime.fromisoformat(str(values["date"]).strip())
        period = date.year + (date.month >= 10)
        challenge = date.month in (11, 12, 1, 2, 3)
    elif rank == "R1":
        date = datetime.fromisoformat(str(values["timestamp"]).strip())
        period = date.year * 4 + (date.month - 1) // 3
        challenge = date.month in (6, 7, 8, 12, 1, 2)
    elif rank == "3":
        challenge = _number(values["age_days"]) > 28
    elif rank == "4":
        cooler, valve, leak, accumulator = map(_number, keys)
        challenge = cooler < 100 or valve < 100 or leak > 0 or accumulator < 130
    elif rank == "6":
        challenge = _number(values["pctid"]) >= 75
    elif rank == "R2":
        challenge = _number(values["floor"]) >= 3
    # The first two projects need the final Cal split to check their flags.
    return parent, physical, period, challenge


def _calibration_flags_match(rank, measurements, splits):
    calibration = ((module, value) for parent, module, value, _ in measurements
                   if splits[parent] == "Cal")
    if rank == "1":
        maxima = {}
        for module, voltage in calibration:
            maxima[module] = max(maxima.get(module, voltage), voltage)
        threshold = Fraction(3, 4) * median(maxima.values())
    else:
        threshold = median(value for _, value in calibration)
    return all(flag == (value > threshold) for _, _, value, flag in measurements)


def _recipe_overlap(recipes):
    # Checking each edge enforces one group throughout a connected component.
    # Sweep the first ingredient, comparing the other six only inside its window.
    tolerance = Fraction(1, 1_000_000)
    ordered = sorted(recipes)
    start = 0
    for i, recipe in enumerate(ordered):
        while recipe[0] - ordered[start][0] > tolerance:
            start += 1
        for j in range(start, i):
            other = ordered[j]
            if recipes[recipe] != recipes[other] and all(
                    abs(recipe[k] - other[k]) <= tolerance for k in range(1, len(recipe))):
                return True
    return False


def _beijing_groups(stations, panel):
    # Cluster labels may be arbitrary, but must name precisely the frozen
    # lexicographic partition. Each calendar year starts a new set of parents.
    clusters = {station: i // 4 for i, station in enumerate(sorted(stations))}
    groups, periods = {}, {}
    labels, indices, parents, parent_clusters = {}, {}, {}, {}
    for station, year, group, label, parent in panel:
        index = clusters[station]
        if label is not None and (labels.setdefault(index, label) != label
                                  or indices.setdefault(label, index) != index):
            raise ValueError("inconsistent station cluster")
        block = f"{index}:{year}"
        # A parser may repeat a cluster label in later calendar years.
        if parent is not None and (parents.setdefault(block, parent) != parent
                                   or parent_clusters.setdefault(parent, index) != index):
            raise ValueError("inconsistent cluster-year parent")
        if groups.setdefault(group, block) != block:
            raise ValueError("group spans cluster-year blocks")
        periods[block] = (year, year)
    return groups, periods


def screen_arena_a(source: ArenaASource, assets: Mapping[str, Path], *, license_id: str,
                   measured: bool, expected: AssetHashes, parse, log: AppendOnlyAdmissionLog,
                   verified_receipts=()) -> Screening:
    """Replay the project parser on URL -> local component paths, including reserves.

    parse(assets) returns named iterables of ParsedRow. A chronological batch
    may lie entirely in one region. Both regions must exist across the source.
    """
    if source not in ARENA_A_SOURCES or not assets:
        raise ValueError("catalog source and component URLs required")
    raw, sizes = {}, {}
    groups, units, regions = {}, {}, set()
    entities, physical, periods = {}, {}, {}
    measurements, recipes, panel = [], {}, set()
    overlap = region_mismatch = False

    def finish(code, bundles=()):
        records = tuple(log.append(source.name, url, raw.get(url), sizes.get(url), code,
                                   tag=source.version) for url in sorted(assets))
        if code == AdmissionCode.ELIG_PASS:
            _authorize_screened_records(source, records)
        return _screened(source, records, code=code, bundles=bundles)

    try:
        for url, path in assets.items():
            sizes[url] = path.stat().st_size
            raw[url] = _file_digest(path)
        if license_id != source.license:
            return finish(AdmissionCode.REJ_LICENSE)
        if measured is not True:
            return finish(AdmissionCode.REJ_NON_MEASURED)
        if tuple(sorted(raw.items())) != expected.raw:
            return finish(AdmissionCode.REJ_HASH_MISMATCH)
        if not all(_verified_fetch(log, url, raw[url], sizes[url], verified_receipts) for url in assets):
            return finish(AdmissionCode.REJ_HASH_MISMATCH)
        members = tuple(sorted((url, name, h) for url, p in assets.items() for name, h in _members(p)))
        if members != expected.members:
            return finish(AdmissionCode.REJ_HASH_MISMATCH)
    except (zipfile.BadZipFile, gzip.BadGzipFile, ValueError, EOFError):
        return finish(AdmissionCode.REJ_HASH_MISMATCH)
    except OSError:
        return finish(AdmissionCode.REJ_UNAVAILABLE)

    def support(row):
        nonlocal overlap, region_mismatch, headers, columns
        if headers is None:
            columns = resolve_fields(source, row.fields)
            headers = frozenset(row.fields)
            cluster = {"7": "station_cluster", "R1": "client_cluster"}.get(source.rank)
            for name in headers:
                if _normalized(name) == cluster:
                    columns["cluster"] = name
        if (headers != row.fields.keys() or type(row.available) is not bool
                or type(row.challenge) is not bool):
            raise ValueError("inconsistent row metadata")
        group, unit = _canonical_id(row.group_id), _canonical_id(row.unit_id)
        if not row.available:
            return
        values = {role: row.fields[key] for role, key in columns.items()}
        entity, item, time_block, challenge = _row_metadata(source.rank, values, group)
        region_mismatch |= challenge is not None and row.challenge != challenge
        regions.add(row.challenge)
        parent = None if row.parent_group_id is None else _canonical_id(row.parent_group_id)
        if source.rank == "7":
            label = entity if "cluster" in values else None
            panel.add((item[0], time_block, group, label, parent))
            overlap |= units.setdefault((unit, time_block), group) != group
            return
        if parent is None:
            parent = entity
        if source.rank in ("1", "2"):
            field = "voltage" if source.rank == "1" else "cycle_index"
            measurements.append((parent, item, Fraction(_number(values[field])), row.challenge))
        elif source.rank == "3":
            recipe = tuple(Fraction(_number(value)) for value in item)
            overlap |= recipes.setdefault(recipe, group) != group
        overlap |= groups.setdefault(group, parent) != parent
        overlap |= units.setdefault(unit, group) != group
        overlap |= entities.setdefault(entity, parent) != parent
        if item:
            overlap |= physical.setdefault(item, parent) != parent
        if time_block is not None:
            start, end = periods.get(parent, (time_block, time_block))
            periods[parent] = (min(start, time_block), max(end, time_block))

    try:
        hashes = []
        for name, rows in parse(assets).items():
            headers = columns = None
            hashes.append((name, _table_hash(rows, support)))
            if headers is None:
                return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    if tuple(sorted(hashes)) != expected.tables:
        return finish(AdmissionCode.REJ_HASH_MISMATCH)
    if source.rank == "7":
        stations = {station for station, *_ in panel}
        years = {year for _, year, *_ in panel}
        if len(stations) < 12 or len(stations) % 4 or len(years) < 4:
            return finish(AdmissionCode.REJ_INSUFFICIENT_GROUPS)
        try:
            groups, periods = _beijing_groups(stations, panel)
        except ValueError:
            return finish(AdmissionCode.REJ_DEPENDENCY_OVERLAP)
    if source.rank == "3" and (overlap or _recipe_overlap(recipes)):
        return finish(AdmissionCode.REJ_DEPENDENCY_OVERLAP)
    parents = set(groups.values())
    if len(groups) < 8 or len(parents) < 8:
        return finish(AdmissionCode.REJ_INSUFFICIENT_GROUPS)
    if overlap:
        return finish(AdmissionCode.REJ_DEPENDENCY_OVERLAP)
    try:
        splits = dict(assign_bundles(source.rank, parents, periods=periods))
    except ValueError:
        return finish(AdmissionCode.REJ_DEPENDENCY_OVERLAP)
    if measurements and not _calibration_flags_match(source.rank, measurements, splits):
        return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    if len(regions) != 2:
        return finish(AdmissionCode.REJ_EMPTY_REGION)
    if region_mismatch:
        return finish(AdmissionCode.REJ_SCHEMA_MISSING)
    bundles = tuple((group, splits[groups[group]]) for group in sorted(groups, key=_numeric_key))
    return finish(AdmissionCode.ELIG_PASS, bundles)


# Build only the requested module and its local dependency closure. The
# checkout contains source files only. Neither Lake hooks nor package
# resolution run. Only tmpfs is writable inside the networkless namespace.
_BUILD = """
cp -R /src/. .
build() {
    test ! -f "${1%.lean}.olean" || return 0
    test -f "$1" || exit 66
    test ! -f "$1.busy" || exit 1
    touch "$1.busy"
    deps=$(lean --deps "$1")
    for dep in $deps; do
        case "$dep" in
            /lean/lib/lean/*) ;;
            /tmp/*.olean) build "$(realpath --relative-to=/tmp "${dep%.olean}.lean")" ;;
            *) exit 1 ;;
        esac
    done
    lean -j1 -o "${1%.lean}.olean" "$1" >&2
}
build "$1"
build K0Challenges.lean
lean -j1 Audit.lean
"""


def _exposed_m0_targets():
    path = Path(__file__).resolve().parents[1] / "data" / "exposed_dev_v2_m0_streams.json"
    data = path.read_bytes()
    if sha256(data).hexdigest() != "b5246416c6a5d64ddc3d53d68335d9669077fd8b4fbc481ae7569224682c2a35":
        raise ValueError("unexpected exposed M0 inventory")
    manifest = json.loads(data)
    targets = frozenset(t["fq_name"] for m in manifest["modules"] for t in m["targets"])
    if (len(targets) != 40 or manifest["source_manifest_sha256"] !=
            "40b4f6ae9ed375995cbd17b92021acb3e323a766d1ff73232f82fd2089870d07"):
        raise ValueError("incomplete exposed M0 inventory")
    return targets


# Only this auditor sees upstream proofs. The compiled module, never the
# supplied proposition dictionary, determines the entire ordered selection.
_AUDIT = """import Lean.Environment
import Lean.DeclarationRange
import Lean.Util.CollectLevelParams
import Lean.Util.FoldConsts
open Lean

-- Unfold all local let-bindings so ghost universe references inside proposition
-- terms cannot alter collected universes or bypass definitional equivalence.
partial def stripLets : Expr → Expr
  | .letE _ _ v b _ => stripLets (b.instantiate1 (stripLets v))
  | .forallE n d b bi => .forallE n (stripLets d) (stripLets b) bi
  | .lam n d b bi => .lam n (stripLets d) (stripLets b) bi
  | .app f a => .app (stripLets f) (stripLets a)
  | .mdata _ e => stripLets e
  | .proj s i e => .proj s i (stripLets e)
  | e => e

-- Proof-only and let-bound ghost universes do not distinguish propositions.
-- Rename the universes used in each cleaned expression in deterministic order.
def canonicalType (params : List Name) (ty : Expr) : Nat × Expr :=
  let clean := stripLets ty
  let used := (collectLevelParams {} clean).params
  let levels := params.map fun p =>
    let i := used.idxOf p
    if i < used.size then Level.param (Name.mkSimple s!"_k0u{i}") else Level.zero
  (used.size, clean.instantiateLevelParams params levels)

def zeroType (params : List Name) (ty : Expr) : Expr :=
  let clean := stripLets ty
  clean.instantiateLevelParams params (params.map fun _ => Level.zero)

def equivalent (env : Environment) (a b : Expr) : IO Bool := do
  let .ok equal := Kernel.isDefEq env {} a b | throw (IO.userError "defeq failed")
  return equal

-- Index by kernel weak head normal form at ground universe level 0 so reducible
-- aliases and redundant universe parameters always share a bucket.
abbrev TypeKey := Bool × Option Name
abbrev TypeIndex := Std.HashMap TypeKey (List Expr)

def whnf (env : Environment) (ty : Expr) : IO Expr := do
  let .ok e := Kernel.whnf env {} ty | throw (IO.userError "normalization failed")
  return e

def indexedType (env : Environment) (ci : ConstantInfo) : IO (TypeKey × Expr) := do
  let expr := zeroType ci.levelParams ci.type
  let ty ← whnf env expr
  let head ← if ty.isForall then whnf env ty.bindingDomain! else pure ty
  return ((ty.isForall, head.getAppFn.constName?), expr)

def indexType (env : Environment) (types : TypeIndex) (ci : ConstantInfo) : IO TypeIndex := do
  let (key, ty) ← indexedType env ci
  return types.insert key (ty :: types.getD key [])

def matchesType (env : Environment) (types : TypeIndex) (ci : ConstantInfo) : IO Bool := do
  let (key, ty) ← indexedType env ci
  for other in types.getD key [] do
    if ← equivalent env ty other then return true
  return false

-- Reject any dependency, including a non-theorem definition or an opaque
-- value, with the type of a quarantined proposition.
def closure (env : Environment) (banned : NameSet) (excluded : TypeIndex)
    (prior : NameSet) (name : Name) : IO (Except String NameSet) := do
  let mut seen : NameSet := {}
  let mut todo := [name]
  while !todo.isEmpty do
    let key := todo.head!
    todo := todo.tail!
    if seen.contains key then continue
    seen := seen.insert key
    let some entry := env.find? key | throw (IO.userError "incomplete proof closure")
    let isCore := match env.getModuleIdxFor? key with
      | some mIdx =>
        let mName := env.header.moduleNames[mIdx.toNat]!.toString
        mName == "Init" || mName.startsWith "Init." || mName == "Std" || mName.startsWith "Std."
      | none => false
    if prior.contains key || banned.contains key || ((key == name || !isCore) && (← matchesType env excluded entry)) then
      return .error "REJ_DEPENDENCY_OVERLAP"
    if entry.isAxiom && ![TRUST].contains key then
      return .error "REJ_ELAB_FAIL"
    todo := entry.type.getUsedConstants.toList ++ todo
    if let some body := entry.value? (allowOpaque := true) then
      todo := body.getUsedConstants.toList ++ todo
  return .ok seen

def sourceOrder (env : Environment) (idx : ModuleIdx) : Array (Nat × Nat × String × Name) := Id.run do
  let mut positions := #[]
  for ci in env.header.moduleData[idx.toNat]!.constants do
    let name := ci.name
    unless ci.isTheorem && env.getModuleIdxFor? name == some idx do continue
    -- Compiler-generated helpers without source ranges aren't declarations
    -- in the source. They still participate in every proof-closure check.
    let some loc := declRangeExt.find? (level := .exported) env name <|>
                    declRangeExt.find? (level := .server) env name | continue
    positions := positions.push (loc.range.pos.line, loc.range.pos.column, name.toString, name)
  return positions.qsort fun (l,c,n,_) (l',c',n',_) =>
    l < l' || (l == l' && (c < c' || (c == c' && n < n')))

#eval do
  let mod := `MODULE
  let background ← importModules #[{module := `K0Challenges}] {}
  if (background.getModuleIdx? mod).isSome then
    return ← IO.println "REJ_DEPENDENCY_OVERLAP"
  let env ← importModules #[{module := mod}, {module := `K0Challenges},
    {module := `Init.Data.Nat.MinMax}, {module := `Init.Data.Char.Lemmas}] {}
  let some idx := env.getModuleIdx? mod | throw (IO.userError "missing module")
  let supplied : Array Name := #[NAMES]
  let challengeBg ← if supplied.isEmpty then do
    let directImports := env.header.moduleData[idx.toNat]!.imports.map fun (imp : Import) => ({module := imp.module} : Import)
    let bg ← importModules (if directImports.isEmpty then #[{module := `Init}] else directImports) {}
    if (bg.getModuleIdx? mod).isSome then
      return ← IO.println "REJ_DEPENDENCY_OVERLAP"
    pure bg
  else
    pure background
  let banned := NameSet.ofList [BANNED]
  let mut excluded : TypeIndex := {}
  for name in banned do
    let some ci := env.find? name | throw (IO.userError s!"missing exclusion {name}")
    excluded ← indexType env excluded ci
  let mut solved : TypeIndex := {}
  for (_, ci) in challengeBg.constants.toList do
    if ci.isTheorem || ci.isAxiom then solved ← indexType env solved ci
  let mut prior : NameSet := {}
  let mut used : NameSet := {}
  let mut accepted := #[]
  for (line, column, text, name) in sourceOrder env idx do
    let some ci := env.find? name | throw (IO.userError "missing theorem")
    if ← matchesType env solved ci then
      if supplied.contains name then return ← IO.println "REJ_DEPENDENCY_OVERLAP"
      continue
    if supplied.isEmpty then
      -- Replay the compiled type as a proposition in the module's own strict
      -- proper imports, with zero import of the candidate module's solutions.
      match Kernel.check challengeBg {} ci.type with
      | .ok sort => if !sort.isProp then continue
      | .error _ => continue
    match ← closure env banned excluded prior name with
    | .error reason =>
      if supplied.contains name then return ← IO.println reason
    | .ok deps =>
      prior := prior.insert name
      solved ← indexType env solved ci
      if accepted.size >= 32 then continue
      used := used.append deps
      accepted := accepted.push (line, column, text, toString ci.type)
      if !supplied.isEmpty then
        let i := supplied.idxOf name
        if i == supplied.size then return ← IO.println "REJ_CHALLENGE_TYPE_MISMATCH"
        let some goal := background.find? (Name.mkSimple ("K0Goal" ++ toString i))
          | throw (IO.userError "missing challenge")
        let some expr := goal.value? | throw (IO.userError "missing proposition")
        let (arity, ty) := canonicalType ci.levelParams ci.type
        let (goalArity, prop) := canonicalType goal.levelParams expr
        unless arity == goalArity do
          return ← IO.println "REJ_CHALLENGE_TYPE_MISMATCH"
        unless ← equivalent env ty prop do return ← IO.println "REJ_CHALLENGE_TYPE_MISMATCH"
  if !supplied.isEmpty && accepted.size != supplied.size then
    return ← IO.println "REJ_CHALLENGE_TYPE_MISMATCH"
  let mut deps := #[]
  for name in used do deps := deps.push name.toString
  -- Walk only the candidate's DAG, never the challenge-only imports.
  let mut modules : NameSet := {}
  let mut todo := [mod]
  while !todo.isEmpty do
    let key := todo.head!
    todo := todo.tail!
    if modules.contains key then continue
    modules := modules.insert key
    let some i := env.getModuleIdx? key | throw (IO.userError "missing import")
    for dep in env.header.moduleData[i.toNat]!.imports do todo := dep.module :: todo
  let mut imports := #[]
  for name in modules do imports := imports.push name.toString
  IO.println (toJson (imports, accepted, deps)).compress
"""

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")


def _stage_sources(release, prefix, namespace, root):
    """Copy only this package's Lean sources. Never run a Lake build hook."""
    if len(set(release.namelist())) != len(release.namelist()):
        return AdmissionCode.REJ_HASH_MISMATCH
    copied = False
    for item in release.infolist():
        relative = item.filename.removeprefix(prefix)
        if (not item.filename.startswith(prefix) or not relative.endswith(".lean")
                or not (relative.startswith(namespace + "/") or relative == namespace + ".lean")):
            continue
        if not all(s.replace("'", "_").isidentifier() for s in relative[:-5].split("/")):
            continue
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(release.read(item))
        copied = True
    return None if copied else AdmissionCode.REJ_UNAVAILABLE


def _checkout(candidate, archive, root, extra_package_archives: Mapping[str, tuple[Path, str]] = ()):
    """Stage a hash-pinned release and its pinned Lake package graph."""
    extras = dict(extra_package_archives)
    package = candidate.repository.split("/")[-1]
    prefix = f"{package}-{candidate.tag.removeprefix('v')}/"
    namespace = candidate.module.split(".")[0]
    with zipfile.ZipFile(archive) as release:
        if prefix + "LICENSE" not in release.namelist():
            return AdmissionCode.REJ_LICENSE
        license_text = " ".join(release.read(prefix + "LICENSE").decode().split())
        if not license_text.startswith("Apache License Version 2.0, January 2004"):
            return AdmissionCode.REJ_LICENSE
        if release.read(prefix + "lean-toolchain").decode().strip() != "leanprover/lean4:" + candidate.tag:
            return AdmissionCode.REJ_ELAB_FAIL
        packages = None
        if candidate.repository == MATHLIB_REPO:
            try:
                manifest = json.loads(release.read(prefix + "lake-manifest.json"))
                packages = {p["name"]: p["rev"] for p in manifest["packages"]}
            except (ValueError, TypeError, KeyError):
                return AdmissionCode.REJ_UNAVAILABLE
            if (len(packages) != len(manifest["packages"]) or packages.keys() != extras.keys()
                    or any(not isinstance(rev, str) or not rev for rev in packages.values())):
                return AdmissionCode.REJ_UNAVAILABLE
        if code := _stage_sources(release, prefix, namespace, root):
            return code

    for name, (path, digest) in extras.items():
        # Lake package names may use lower camel case (importGraph, proofwidgets).
        ns = "ProofWidgets" if name == "proofwidgets" else name[:1].upper() + name[1:]
        if not ns.isidentifier() or ns in {namespace, "Lean", "Init", "Std", "Audit", "K0Challenges"}:
            return AdmissionCode.REJ_UNAVAILABLE
        if _file_digest(path) != digest:
            return AdmissionCode.REJ_HASH_MISMATCH
        with zipfile.ZipFile(path) as dependency:
            dirs = {p.split("/")[0] for p in dependency.namelist()}
            if len(dirs) != 1:
                return AdmissionCode.REJ_UNAVAILABLE
            directory = dirs.pop()
            if packages is not None and not directory.endswith("-" + packages[name]):
                return AdmissionCode.REJ_HASH_MISMATCH
            if code := _stage_sources(dependency, directory + "/", ns, root):
                return code
    return None


def _audit_lean(candidate, root, challenges, background):
    if (not all(_NAME.fullmatch(n) and lean._term(q) for n, q in challenges.items())
            or any(not _NAME.fullmatch(m) or m == candidate.module for m in background)):
        return AdmissionCode.REJ_SCHEMA_MISSING, None, ()
    lean._check_pins()
    if not lean._isolation()["passed"]:
        raise ValueError("unqualified Lean or bubblewrap")
    names = sorted(challenges)
    header = "prelude\n" + "".join(f"import {m}\n" for m in background)
    goals = "".join(f"def K0Goal{i} : Prop := ({challenges[n]})\n" for i, n in enumerate(names))
    (root / "K0Challenges.lean").write_text(header + "universe u v w\n" + goals, encoding="utf-8")

    def constants(keys):
        return ", ".join("`" + key for key in sorted(keys))

    audit = (_AUDIT.replace("MODULE", candidate.module)
             .replace("BANNED", constants(_exposed_m0_targets()))
             .replace("TRUST", constants(lean.ALLOWED_TRUST_AXIOMS)).replace("NAMES", constants(names)))
    (root / "Audit.lean").write_text(audit, encoding="utf-8")
    module_file = candidate.module.replace(".", "/") + ".lean"
    if not (root / module_file).is_file():
        return AdmissionCode.REJ_UNAVAILABLE, None, ()
    result = lean._run(("/bin/sh", "-ec", _BUILD, "audit", module_file),
                       mounts=lean._TOOLS + ("--ro-bind", str(root), "/src"), timeout=120)
    if result.code == 66 or (result.code and "unknown module prefix" in result.err):
        return AdmissionCode.REJ_UNAVAILABLE, None, ()
    output = result.require().strip()
    if output.startswith("REJ_"):
        return AdmissionCode(output), None, ()
    modules, (positions, used) = json.loads(output)
    ordered = tuple((line, col, name, ty) for line, (col, (name, ty)) in positions)
    selected = frozenset(row[2] for row in ordered)
    if (candidate.module not in modules or len(selected) != len(ordered) or len(ordered) > 32
            or sorted(ordered) != list(ordered) or names and selected != frozenset(names)):
        raise ValueError("missing compiled module provenance")
    if len(ordered) < 16:
        return AdmissionCode.REJ_INSUFFICIENT_GROUPS, None, ()
    imports = frozenset(m for m in modules if m.startswith(("Batteries.", "Mathlib."))
                        and m != candidate.module)
    family = FamilyLineage(candidate.module, imports, selected, frozenset(used))
    return AdmissionCode.ELIG_PASS, family, ordered


def screen_arena_b(candidate: ArenaBCandidate, archive: Path, *, expected_sha256: str,
                   log: AppendOnlyAdmissionLog, challenges: Mapping[str, str] | None = None,
                   claimed=(), background=("Init",), verified_receipts=(),
                   extra_package_archives: Mapping[str, tuple[Path, str]] = ()) -> Screening:
    """Enumerate the first eligible upstream theorems in compiled source order.

    If supplied, challenges must verify the entire selected set, never a subset.
    Extra packages map Lake names to independently pinned ZIPs and SHA-256s.
    """
    if candidate not in tuple(c for family in ARENA_B_CLASSES for c in family.candidates):
        raise ValueError("outside the external catalog")
    if type(background) is not tuple or background != ("Init",) or type(background[0]) is not str:
        raise ValueError("Arena B background is fixed to Init")
    url = f"https://github.com/{candidate.repository}/archive/refs/tags/{candidate.tag}.zip"
    size = digest = family = None
    packages = dict(extra_package_archives)
    detail = ""
    try:
        size = archive.stat().st_size
        digest = _file_digest(archive)
        if digest != expected_sha256 or not _verified_fetch(log, url, digest, size, verified_receipts):
            code = AdmissionCode.REJ_HASH_MISMATCH
        elif challenges is not None and len(challenges) < 16:
            code = AdmissionCode.REJ_INSUFFICIENT_GROUPS
        else:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                code = _checkout(candidate, archive, root, packages)
                if code is None:
                    code, family, ordered = _audit_lean(candidate, root, dict(challenges or {}), background)
                    if family and lineage_conflicts(family, claimed):
                        code = AdmissionCode.REJ_DEPENDENCY_OVERLAP
                        family = None
    except (OSError, KeyError, zipfile.BadZipFile):
        code = AdmissionCode.REJ_UNAVAILABLE
    except (ValueError, RuntimeError) as exc:
        code = AdmissionCode.REJ_ELAB_FAIL
        detail = str(exc)[:600]
    bundles = receipts = ()
    if code == AdmissionCode.ELIG_PASS:
        indices = assign_bundles(candidate.module, map(str, range(len(ordered))), formal=True)
        bundles = tuple((ordered[int(i)][2], split) for i, split in indices)
        pins = tuple(sorted((key, pin) for key, (_, pin) in packages.items()))
        receipts = tuple((row[2], canonical_semantic_hash(
            (candidate, digest, pins, lean.COMMIT, background, row))) for row in ordered)
        detail = json.dumps(dict(module_imports=sorted(family.module_imports), packages=pins,
                                 transitive_used_consts=sorted(family.transitive_used_consts),
                                 challenge_receipts=receipts))
    record = log.append(candidate.module, url, digest, size, code, tag=candidate.tag, detail=detail)
    if code == AdmissionCode.ELIG_PASS:
        _authorize_screened_records(candidate, (record,))
    return _screened(candidate, (record,), code=code, bundles=bundles, challenge_receipts=receipts, family=family)


def _https(url):
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or any(c.isspace() for c in url) or "\\" in url):
        raise ValueError("HTTPS URL required")
    return url


class _HeadRedirect(HTTPRedirectHandler):
    """Preserve method and range. urllib otherwise turns HEAD into GET."""

    def http_error_302(self, req, fp, code, msg, headers):
        # Return the response to open_https. urllib's default handler consumes
        # the entire redirect body before following Location.
        return fp

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.get_method() not in ("GET", "HEAD"):
            return None
        return Request(_https(newurl), method=req.get_method(), headers=req.headers)

    def open_https(self, opener, request, timeout):
        for _ in range(self.max_redirections + 1):
            response = opener(request, timeout=timeout)
            if response.status not in (301, 302, 303, 307, 308):
                return response, getattr(response, "url", request.full_url)
            with response:
                location = response.headers.get("Location") or response.headers.get("location")
                if not location:
                    raise ValueError("missing redirect destination")
                target = urljoin(request.full_url, location)
                request = self.redirect_request(request, response, response.status, "", response.headers, target)
        raise ValueError("too many redirects")


@dataclass(frozen=True)
class DownloadResult:
    code: AdmissionCode | str
    byte_count: int | None
    sha256: str | None
    url: str
    _record: AdmissionRecord | None = field(default=None, init=False, repr=False, compare=False)


class _TooLarge(Exception):
    def __init__(self, size):
        self.size = size


def _length(response):
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    if not re.fullmatch("[0-9]+", value):
        raise ValueError("invalid Content-Length")
    return int(value)


def _receive(response, part, offset, length, limit):
    """Count actual bytes, reading at most one byte beyond the allowed ceiling."""
    if response.status == 200:
        offset = 0
    elif response.status == 206 and offset:
        span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if not span:
            raise ValueError("missing range")
        start, end, total = map(int, span.groups())
        if start != offset or end < start or end + 1 != total or length not in (None, total):
            raise ValueError("inconsistent range")
        length = total
    else:
        raise ValueError("invalid GET response")
    declared = _length(response)
    if declared is not None:
        if length is not None and offset + declared != length:
            raise ValueError("GET disagrees with HEAD")
        length = offset + declared
    if response.headers.get("Content-Encoding", "identity") != "identity":
        raise ValueError("unexpected transfer encoding")
    if length is not None and limit is not None and length > limit:
        raise _TooLarge(length)
    total = offset
    with part.open("ab" if offset else "wb") as stream:
        while True:
            count = _CHUNK
            if limit is not None:
                count = min(count, limit - total + 1)
            if length is not None:
                count = min(count, length - total + 1)
            chunk = response.read(count)
            if not chunk:
                if length is not None and total != length:
                    raise OSError("truncated body")
                break
            total += len(chunk)
            if limit is not None and total > limit:
                raise _TooLarge(total)
            if length is not None and total > length:
                raise ValueError("body exceeds declared length")
            stream.write(chunk)
        stream.flush()
        os.fsync(stream.fileno())
    return total


def download(url: str, destination: Path, *, source: str, expected_sha256: str | None = None,
             log: AppendOnlyAdmissionLog, tag: str = "", max_local_bytes: int = MAX_LOCAL_BYTES,
             allow_large_local: bool = False, max_retries: int = 3, timeout: float = 30,
             opener=urlopen, sleep=time.sleep) -> DownloadResult:
    """Capture a fresh HTTPS digest or replay an independently supplied pin.

    HEAD and GET share the retry budget. Capture never trusts preexisting
    local bytes. Only a hash-pinned replay may resume a prior partial file.
    """
    _https(url)
    if (type(max_retries) is not int or not 0 <= max_retries <= 3
            or type(max_local_bytes) is not int or max_local_bytes < 0
            or type(allow_large_local) is not bool or not 0 < timeout < float("inf")
            or expected_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", expected_sha256)
            or not source.strip()):
        raise ValueError("invalid acquisition parameters")
    redirect = _HeadRedirect()
    if opener is urlopen:
        opener = build_opener(redirect).open
    destination = Path(destination)
    part = destination.with_name(destination.name + ".part")
    headers = {"Accept-Encoding": "identity"}
    limit = None if allow_large_local else max_local_bytes
    length = digest = target = None
    code = AdmissionCode.REJ_UNAVAILABLE
    detail = "download only"
    for attempt in range(max_retries + 1):
        try:
            if target is None:
                request = Request(url, headers=headers, method="HEAD")
                head, final = redirect.open_https(opener, request, timeout)
                with head:
                    if head.status != 200:
                        raise ValueError("invalid HEAD response")
                    length = _length(head)
                    target = _https(final)
            if limit is not None and length is not None and length > limit:
                raise _TooLarge(length)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink() or part.is_symlink():
                raise ValueError("unexpected symlink")
            offset = part.stat().st_size if expected_sha256 and part.exists() else 0
            if length is not None and offset >= length:
                offset = 0
            if limit is not None and offset > limit:
                raise _TooLarge(offset)
            request = Request(target, headers=headers, method="GET")
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            response, final = redirect.open_https(opener, request, timeout)
            with response:
                _https(final)
                length = _receive(response, part, offset, length, limit)
            digest = _file_digest(part)
            if (expected_sha256 is not None and digest != expected_sha256
                    or destination.exists() and digest != _file_digest(destination)):
                code = AdmissionCode.REJ_HASH_MISMATCH
                part.unlink()
                break
            part.replace(destination)
            code = AdmissionCode.FETCH_OK
            break
        except _TooLarge as exc:
            part.unlink(missing_ok=True)
            length = exc.size
            code = DEFERRED_LARGE_ASSET_NEEDS_REMOTE_OR_APPROVAL
            break
        except ValueError as exc:
            detail += f", {exc}"
            break
        except (HTTPException, OSError) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
            if attempt == max_retries:
                detail += f", {type(exc).__name__}"
                break
            sleep(2 ** attempt)
    record = log.append(source, url, digest, length, code, tag=tag, detail=detail)
    result = DownloadResult(code, length, digest, url)
    object.__setattr__(result, "_record", record)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch one K0 artifact and log its download receipt.")
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--tag", default="")
    parser.add_argument("--log", type=Path, default=AppendOnlyAdmissionLog().path)
    parser.add_argument("--max-local-bytes", type=int, default=MAX_LOCAL_BYTES)
    parser.add_argument("--allow-large-local", action="store_true")
    args = parser.parse_args(argv)
    receipt = download(args.url, args.destination, source=args.source, expected_sha256=args.sha256,
                       log=AppendOnlyAdmissionLog(args.log), tag=args.tag,
                       max_local_bytes=args.max_local_bytes, allow_large_local=args.allow_large_local)
    print(json.dumps({"code": receipt.code, "bytes": receipt.byte_count, "sha256": receipt.sha256}))
    return 0 if receipt.code == AdmissionCode.FETCH_OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
