"""Custodian-only K0 v2.0 execution and order-independent opportunity accounting.

No statistical authority is opened by a census. The prospective designs stay
in the manifest. Even an intervened origin submits only its neutral demand.
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import re
import stat
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from statistics import median
from types import MappingProxyType
from zipfile import ZipFile

from ..core.schema import (
    ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus,
    VerifierReceipt, canonical_semantic_hash, semantic,
)
from . import arena_a_v2_models as models
from . import arena_b_v2_formal as formal
from . import k0_3_census as prior
from . import k0_v2_manifest as panel
from . import structural_maps as maps
from .arena_a_parsers import _dst, _quartiles, _recipe_clusters
from .k0_admission import ParsedRow, _canonical_id, _file_digest, resolve_fields
from .k0_catalog import ARENA_A_SOURCES
from .k0_v2_manifest import (
    AUDITOR_FILE, DEFAULT_V2_CUSTODY_DIR, LOCK_FILE, REPORT_FILE, canonical_json,
)


_ROOT = panel.ROOT
_ACTIVE = ContextVar("k0_v2_custodian", default=None)
_MINIMA = dict(opportunities_total=10, distinct_groups=3, unmodified_opportunities=2,
               transition_candidates=1)
_MAX_RECORDS = 256
_MAX_PROOFS = 3
# Direction follows the declared relationship, including a falling PV curve.
# The unit slope bound denotes one displayed response unit per input unit.
_FALLING = ("NONINCREASING", "NONINCREASING_AFFINE")
_RISING = ("NONDECREASING", "NONDECREASING_AFFINE")
_COMMON = ("CONSTANT", "AFFINE", "CONVEX", "CONCAVE", "LIPSCHITZ",
           "BOUNDED_SLOPE_AFFINE", "PIECEWISE_HINGE")


def _families(rank):
    return _COMMON + (_FALLING if rank == "1" else _RISING)


def enumerator_spec():
    """Bind the search language, independent per-demand budgets and collapse policy."""
    return semantic(dict(
        version="k0-neutral-enum-v2.0", order="A then B after both inventories and joins are durable",
        minima=_MINIMA, attribution="unmodified first, then lexical group and canonical incidence",
        arena_a=dict(projects=dict(models.ARENA_A_V2_SPECS),
                     families={r: _families(r) for r in models.ARENA_A_V2_SPECS},
                     slope_limit="1 response unit per covariate unit",
                     scope="client-local source to another client's justified pooled demand in the same stratum",
                     evidence=panel.K0_C0_WITNESS_VIEW, controls=[1, 2], primary=3,
                     search="repeated inputs diagnostic only, distinct-x geometric search in SHA-256 row order",
                     strictness="exact synthetic separation on the realized source design", max_records=_MAX_RECORDS,
                     transition="affine to fixed hinge in one controlled reserved Eval stratum",
                     exogenous_transitions=dict(_EXOGENOUS_TRANSITION_SPECS)),
        arena_b=dict(imports={k: list(v) for k, v in formal.V2_PROPER_IMPORTS.items()},
                     rules=maps.BATTERIES_RULES,
                     subgoals=["DROP_HYP", "SPECIALIZE_GOAL", "SPLIT_CONJ_OR_IFF",
                               "STRENGTHEN_EQ_OF_LE", "DROP_CONGRUENCE_WRAPPER", "GENERALIZE_TERM"],
                     max_counterexamples=_MAX_PROOFS, transition="authenticated guard edit, O1..O5 in two families",
                     strictness="bounded structural separation after Phase-2 trace seal"),
    ))


class DualLedgerAccumulator:
    """Retain every verified incidence and collapse both equivalence relations.

    An incidence can connect a previously seen semantic pair to a different
    ladder. Taking connected components prevents a bridge from crediting two
    groups, even when it is the last incidence submitted.
    """

    def __init__(self):
        self.origin_ledger = []
        self.semantic_ledger = {}
        self.secondary_ladders = []
        self.transition_candidates = None

    def add(self, *, source_origin, target_origin, source_semantic_key, target_semantic_key,
            demand_ladder_key, rule_kind, derivation_trace, source_settled_seq, target_lookup_seq,
            witness_digest):
        a, b = source_origin, target_origin
        if (type(source_settled_seq) is not int or type(target_lookup_seq) is not int
                or not 0 <= source_settled_seq < target_lookup_seq):
            raise ValueError("source must settle before target lookup")
        if (a.client == b.client or a.bundle_id == b.bundle_id
                or (a.group, a.split, a.stream_kind) != (b.group, b.split, b.stream_kind)
                or a.split not in ("D1", "D2", "Eval")
                or a.stream_kind not in ("intervened", "unmodified")
                or source_semantic_key == target_semantic_key or not derivation_trace
                or not all(type(s) is str and s.strip() for s in (
                    a.group, a.client, b.client, a.bundle_id, b.bundle_id, rule_kind,
                    source_semantic_key, target_semantic_key, demand_ladder_key, witness_digest))):
            raise ValueError("unauthorized incidence")
        row = semantic(dict(
            source_origin=a, target_origin=b, source_semantic_key=source_semantic_key,
            target_semantic_key=target_semantic_key, demand_ladder_key=demand_ladder_key,
            group=a.group, stream_kind=a.stream_kind, rule_kind=rule_kind,
            derivation_trace=derivation_trace, source_settled_seq=source_settled_seq,
            target_lookup_seq=target_lookup_seq, witness_digest=witness_digest))
        self.origin_ledger.append(row)
        return row

    def finalize(self, transition_candidates=0):
        if type(transition_candidates) is not int or transition_candidates < 0:
            raise ValueError("invalid number of transitions")
        self.transition_candidates = transition_candidates
        parents = {}

        def root(key):
            parents.setdefault(key, key)
            while key != parents[key]:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        def pair(row):
            return row["source_semantic_key"], row["target_semantic_key"]

        for row in self.origin_ledger:
            x, y = root(pair(row)), root((row["demand_ladder_key"],))
            parents[max(x, y)] = min(x, y)
        ordered = sorted(self.origin_ledger, key=lambda r: (
            r["stream_kind"] != "unmodified", r["group"], pair(r), r["rule_kind"], canonical_json(r)))
        self.semantic_ledger.clear()
        self.secondary_ladders.clear()
        credited, unique = set(), set()
        for row in ordered:
            key = pair(row)
            if key in unique:
                continue
            unique.add(key)
            family = root(key)
            if family in credited:
                self.secondary_ladders.append(row)
                continue
            credited.add(family)
            self.semantic_ledger[(*key, row["demand_ladder_key"])] = row
        primary = list(self.semantic_ledger.values())
        natural = [r for r in primary if r["stream_kind"] == "unmodified"]
        rules = Counter(r["rule_kind"] for r in primary)
        return dict(opportunities_total=len(primary), distinct_groups=len({r["group"] for r in primary}),
                    unmodified_opportunities=len(natural), unmodified_groups=len({r["group"] for r in natural}),
                    per_rule_kind=dict(sorted(rules.items())), transition_candidates=transition_candidates,
                    verified_incidences=len(ordered), unique_semantic_pairs=len(unique),
                    secondary_ladder_variants=len(self.secondary_ladders),
                    distinct_witnesses=len({r["witness_digest"] for r in ordered}))


def _passes_v2(totals):
    try:
        _validate_totals(totals)
    except ValueError:
        return False
    return all(totals[k] >= minimum for k, minimum in _MINIMA.items())


def _validate_totals(totals, ledger=None):
    """Reject inconsistent counts and reconcile a completed ledger independently."""
    fields = (*_MINIMA, "unmodified_groups", "verified_incidences", "unique_semantic_pairs",
              "secondary_ladder_variants", "distinct_witnesses")
    if (not isinstance(totals, dict) or totals.keys() != {*fields, "per_rule_kind"}
            or any(type(totals[k]) is not int or totals[k] < 0 for k in fields)):
        raise ValueError("missing or invalid census totals")
    counts = totals["per_rule_kind"]
    n, groups = totals["opportunities_total"], totals["distinct_groups"]
    natural, natural_groups = totals["unmodified_opportunities"], totals["unmodified_groups"]
    pairs, incidences = totals["unique_semantic_pairs"], totals["verified_incidences"]
    witnesses = totals["distinct_witnesses"]
    if (not isinstance(counts, dict)
            or any(type(k) is not str or not k.strip() or type(v) is not int or v < 0
                   for k, v in counts.items())
            or sum(counts.values()) != n or not n <= pairs <= incidences
            or (n == 0) != (groups == 0) or (n == 0) != (incidences == 0)
            or (natural == 0) != (natural_groups == 0)
            or not natural_groups <= groups <= n or not natural_groups <= natural <= n
            or groups - natural_groups > n - natural
            or witnesses > incidences or (witnesses == 0) != (incidences == 0)
            or totals["secondary_ladder_variants"] != pairs - n):
        raise ValueError("inconsistent census totals")
    if ledger is not None:
        replay = DualLedgerAccumulator()
        replay.origin_ledger = ledger.origin_ledger
        expected = replay.finalize(ledger.transition_candidates)
        if (totals != expected or ledger.semantic_ledger != replay.semantic_ledger
                or ledger.secondary_ladders != replay.secondary_ladders):
            raise ValueError("unreconciled census ledger")


_EXOGENOUS_TRANSITION_SPECS = MappingProxyType({
    "1": ("V", "V"), "3": ("Age_days", "day"), "4": ("TS1_mean_exact", "°C"),
    "5": ("concentration", "1"), "6": None, "7": ("TEMP_lag_24h", "°C"),
    "8": ("precipitation_cehgear_lag_1d", "mm/day"), "R1": None,
})


@dataclass(frozen=True)
class _RawAsset:
    path: Path
    size: int
    digest: str

    @property
    def name(self):
        return self.path.name

    def open(self, mode="rb", **kwargs):
        if mode not in ("rb", "r") or (mode == "rb" and kwargs):
            raise ValueError("raw assets require explicit 'r' for text decoding")
        # Authenticate the exact snapshot used by each decoder, even when a
        # path changed after the initial inventory check. Hold one file at
        # a time so the gauge archive need not fit in memory as a whole.
        raw = self.path.read_bytes()
        if len(raw) != self.size or sha256(raw).hexdigest() != self.digest:
            raise ValueError("raw archive mismatch")
        stream = io.BytesIO(raw)
        return stream if mode == "rb" else io.TextIOWrapper(stream, **kwargs)


def _assets(root, source):
    """Authenticate opaque files against the pinned screening receipts."""
    paths = {}
    for asset in source["assets"]:
        relative = Path(asset["path"]).relative_to("workflow/stage0_k0")
        path = root / relative
        receipt = asset["receipt"]
        if (".." in relative.parts or path.resolve() != root.resolve() / relative
                or receipt["url"] in paths or type(receipt["bytes"]) is not int
                or not path.is_file() or path.stat().st_size != receipt["bytes"]
                or _file_digest(path) != receipt["sha256"]):
            raise ValueError("raw archive mismatch")
        paths[receipt["url"]] = _RawAsset(path, receipt["bytes"], receipt["sha256"])
    if not paths or len(paths) != len({p.name for p in paths.values()}):
        raise ValueError("missing or ambiguous raw archive")
    return paths


def _cell(line, index, delimiter=b","):
    """Decode just one field of a flat, numeric archive row.

    Unselected cells remain opaque bytes, including values before the chosen
    column. Header strings use the separate CSV header reader.
    """
    start = 0
    for _ in range(index):
        boundary = line.find(delimiter, start)
        if boundary < 0:
            raise ValueError("missing archive column")
        start = boundary + 1
    end = line.find(delimiter, start)
    return line[start:end if end >= 0 else None].strip().strip(b'"').decode("ascii")


def _header(stream, delimiter=","):
    return next(csv.reader([next(stream).decode("utf-8-sig")], delimiter=delimiter))


def _sandia_rows(assets, splits):
    files = {p.name: p for p in assets.values()}
    modules = {}
    with files["AnonDB.csv"].open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            names = (row["Make"].strip(), row["Model"].strip())
            model = "_".join(_canonical_id(v) for v in names if v)
            module = _canonical_id(row["Mod_ID"])
            static = (model, row["Cell_Wafer_Type"])
            if modules.setdefault(module, static) != static:
                raise ValueError("inconsistent module metadata")
    with files["IV.zip"].open("rb") as raw, ZipFile(raw) as archive:
        curves = {name: _canonical_id(Path(name).name.split("_", 1)[0])
                  for name in sorted(archive.namelist()) if name.startswith("IV/") and name.endswith(".csv")}
        if set(curves.values()) != modules.keys():
            raise ValueError("Sandia module inventory mismatch")

        def voltages(name):
            with archive.open(name) as member:
                if _header(member) != ["", "V", "I"]:
                    raise ValueError("unexpected IV columns")
                for ordinal, line in enumerate(member):
                    yield Decimal(_cell(line, 1)), ordinal, line

        peaks = {}
        for name, module in curves.items():
            if splits[modules[module][0]] == "Cal":
                peak = max(v for v, _, _ in voltages(name))
                peaks[module] = max(peaks.get(module, peak), peak)
        knee = Fraction(3, 4) * median(map(Fraction, peaks.values()))
        for name, module in curves.items():
            client, wafer = modules[module]
            points = sorted(voltages(name))
            n = len(points)
            above = bisect_right(points, knee, key=lambda point: point[0])
            keep = set(range(0, n, 40)) | {n-1, max(0, above-1), min(above, n-1)}
            for i in sorted(keep):
                voltage, ordinal, line = points[i]
                fields = dict(V=voltage, I=partial(_cell, line, 2), Cell_Wafer_Type=wafer,
                              sweep_position=(name, ordinal, _cell(line, 0)))
                yield ParsedRow(fields, client, module, voltage > knee)


def _sweep_positions(assets, splits):
    for row in _sandia_rows(assets, splits):
        yield row.unit_id, row.fields["V"], row.fields["sweep_position"]


def _concrete_rows(path):
    source = next(s for s in ARENA_A_SOURCES if s.rank == "3")
    with path.open("rb") as stream:
        header = ["Compressive_Strength" if h.strip().lower() == "concrete compressive strength"
                  else h for h in _header(stream)]
        indices = {role: header.index(column) for role, column in resolve_fields(source, header).items()}
        rows = [(tuple(Fraction(_cell(line, indices[role])) for role, _ in source.field_aliases[:7]), line)
                for line in stream]
    clusters = _recipe_clusters(recipe for recipe, _ in rows)
    for recipe, line in rows:
        client, unit = clusters[recipe]
        fields = dict(Age_days=partial(_cell, line, indices["age_days"]),
                      Compressive_Strength=partial(_cell, line, indices["strength"]))
        yield ParsedRow(fields, client, unit, False)


def _ts1_mean(line, late):
    start, stop = (50, 60) if late else (0, 20)
    tokens = [m.group() for m in islice(re.finditer(rb"\S+", line), start, stop)]
    if len(tokens) != (10 if late else 20):
        raise ValueError("invalid TS1 interval")
    return sum(Fraction(v.decode("ascii")) for v in tokens) / len(tokens)


def _hydraulic_rows(path, phase):
    with path.open("rb") as raw, ZipFile(raw) as archive, archive.open("profile.txt") as profile, ExitStack() as stack:
        ts1 = stack.enter_context(archive.open("TS1.txt")) if phase in ("design", "reserved", "evidence") else None
        for cycle, state in enumerate(profile):
            controls = tuple(map(int, state.split()[:4]))
            fields = dict(zip(models.ARENA_A_V2_SPECS["4"].condition_fields, controls, strict=True))
            if ts1 is not None:
                line = next(ts1, None)
                if line is None:
                    raise ValueError("hydraulic cycle alignment changed")
                fields["TS1_mean_exact"] = partial(_ts1_mean, line, False)
                fields["TS1"] = partial(_ts1_mean, line, True)
            yield ParsedRow(fields, json.dumps(controls), str(cycle), False)
        if ts1 is not None and next(ts1, None) is not None:
            raise ValueError("hydraulic cycle alignment changed")


def _gas_response(line):
    key, value = line.split(maxsplit=2)[1].split(b":")
    if key != b"1":
        raise ValueError("unexpected gas channel")
    return value.decode("ascii")


def _gas_rows(path):
    with path.open("rb") as raw, ZipFile(raw) as archive:
        for batch in range(1, 11):
            with archive.open(f"batch{batch}.dat") as member:
                for i, line in enumerate(member):
                    label = re.match(rb"\s*(\S+)", line).group(1)
                    fields = dict(gas_class=_cell(label, 0, b";"), concentration=partial(_cell, label, 1, b";"),
                                  S1_f1=partial(_gas_response, line))
                    yield ParsedRow(fields, str(batch), f"b{batch}_{i}", batch >= 7)


def _window_rms(window, axes):
    with localcontext(Context(prec=50)):
        squares = [sum(Decimal(_cell(line, i)) ** 2 for line in window) for i in axes]
        return (sum(squares) / len(window)).sqrt()


def _fan_rows(path):
    samples = defaultdict(list)
    with path.open("rb") as raw, ZipFile(raw) as archive, archive.open("accelerometer (1).csv") as member:
        header = _header(member)
        config, speed = header.index("wconfid"), header.index("pctid")
        axes = tuple(header.index(axis) for axis in ("x", "y", "z"))
        for line in member:
            samples[int(_cell(line, config)), int(_cell(line, speed))].append(line)
    for key, data in sorted(samples.items()):
        for start in range(0, len(data) - 49, 100):
            fields = dict(wconfid=key[0], rms_mag=partial(_window_rms, data[start:start+100], axes))
            yield ParsedRow(fields, json.dumps(key), f"{key[0]}_{key[1]}", key[1] >= 75)


def _beijing_rows(path):
    with path.open("rb") as raw, ZipFile(raw) as outer:
        nested = outer.read("PRSA2017_Data_20130301-20170228.zip")
    with ZipFile(io.BytesIO(nested)) as archive:
        stations = sorted((Path(name).stem.split("_")[2], name) for name in archive.namelist()
                          if Path(name).match("PRSA_Data_*.csv"))
        if len({s for s, _ in stations}) != len(stations):
            raise ValueError("duplicate Beijing station")
        for i, (station, name) in enumerate(stations):
            hourly = {}
            with archive.open(name) as stream:
                header = _header(stream)
                clock = tuple(header.index(k) for k in ("year", "month", "day", "hour"))
                for line in stream:
                    stamp = datetime(*(int(_cell(line, j)) for j in clock))
                    if stamp in hourly or _cell(line, header.index("station")) != station:
                        raise ValueError("inconsistent station hour")
                    if 2013 <= stamp.year <= 2016:
                        hourly[stamp] = line
            for stamp in sorted(hourly):
                if stamp.hour or (stamp - timedelta(hours=47)).year != stamp.year:
                    continue
                if any(stamp - timedelta(hours=h) not in hourly for h in range(24, 48)):
                    continue
                fields = {"Station_Cluster": i // 4, "Year": stamp.year, "Month": stamp.month,
                          "Day": stamp.day, "PM2.5": partial(_cell, hourly[stamp], header.index("PM2.5")),
                          "TEMP_lag_24h": partial(_cell, hourly[stamp - timedelta(days=1)], header.index("TEMP"))}
                yield ParsedRow(fields, f"{i // 4}:{stamp.year}", station, stamp.month in (11, 12, 1, 2))


def _camels_rows(files):
    daily = {str(int(name.split("_")[-2])): path for name, path in files.items()
             if name.startswith("camels_gb_v2_hydromet_daily_timeseries_")}
    regions = {g: str(int(g) // 1000) for g in daily}
    blocks = _quartiles("8", regions.values())
    for gauge in sorted(daily, key=int):
        region = regions[gauge]
        start = 1980 + blocks[region] * 10
        first, stop = date(start, 10, 1), date(start + 10, 10, 1)
        with daily[gauge].open("rb") as stream:
            header = _header(stream)
            lines = stream.readlines()
        initial = date.fromisoformat(_cell(lines[0], 0))
        for delta in range(0, (stop - first).days - 1, 7):
            origin = first + timedelta(days=delta)
            target = origin + timedelta(days=1)
            i = (origin - initial).days
            if i < 0 or i + 1 >= len(lines):
                continue
            previous, current = lines[i], lines[i+1]
            if _cell(previous, 0) != origin.isoformat() or _cell(current, 0) != target.isoformat():
                raise ValueError("misaligned hydrometeorology")
            # Weekly origins never overlap any other screened target.
            fields = dict(Date=target.isoformat(),
                          precipitation_cehgear_lag_1d=partial(_cell, previous, header.index("precipitation_cehgear")),
                          discharge_spec_lag_1d=partial(_cell, previous, header.index("discharge_spec")),
                          discharge_spec=partial(_cell, current, header.index("discharge_spec")))
            yield ParsedRow(fields, region, gauge, target.month in (11, 12, 1, 2, 3))


def _daily_peak(block, column):
    return max(Decimal(_cell(line, column, b";").replace(",", ".")) for line in block)


def _electricity_rows(path):
    years = _quartiles("R1", range(16))
    with path.open("rb") as raw, ZipFile(raw) as archive, archive.open("LD2011_2014.txt") as member:
        clients = _header(member, ";")[1:]
        clusters = {client: i % 16 for i, client in enumerate(sorted(clients))}
        if len(clusters) != len(clients):
            raise ValueError("duplicate electricity client")
        previous_day = None
        while block := tuple(islice(member, 96)):
            end = datetime.fromisoformat(_cell(block[0], 0, b";"))
            midnight = end - timedelta(minutes=15)
            day = midnight.date()
            if (len(block) != 96 or midnight.time() != datetime.min.time()
                    or any(datetime.fromisoformat(_cell(line, 0, b";")) != midnight + timedelta(minutes=i*15)
                           for i, line in enumerate(block, 1))):
                raise ValueError("misaligned electricity day")
            if _dst(day):
                previous_day = None
                continue
            if previous_day == day - timedelta(days=1) and previous_day.year == day.year:
                for column, client in enumerate(clients, 1):
                    cluster = clusters[client]
                    if day.year == 2011 + years[cluster]:
                        fields = dict(Timestamp=day.isoformat(), Load_kW=partial(_daily_peak, block, column))
                        yield ParsedRow(fields, f"cluster_{cluster}", client, day.month in (6, 7, 8, 12, 1, 2))
            previous_day = day


def _archive_rows(rank, assets, source, phase):
    """Enumerate the response-free candidate universe, with deferred value readers."""
    files = {p.name: p for p in assets.values()}
    if rank == "1":
        yield from _sandia_rows(assets, source["bundles"])
    elif rank == "3":
        yield from _concrete_rows(files["data.csv"])
    elif rank == "4":
        yield from _hydraulic_rows(files["hydraulic.zip"], phase)
    elif rank == "5":
        yield from _gas_rows(files["gas_drift.zip"])
    elif rank == "6":
        yield from _fan_rows(files["accelerometer.zip"])
    elif rank == "7":
        yield from _beijing_rows(files["beijing_aq.zip"])
    elif rank == "8":
        yield from _camels_rows(files)
    elif rank == "R1":
        yield from _electricity_rows(files["electricity.zip"])
    else:
        raise ValueError("unknown measured project")


def _target_day(rank, fields):
    if rank == "7":
        return date(fields["Year"], fields["Month"], fields["Day"])
    if rank == "8":
        return date.fromisoformat(fields["Date"])
    if rank == "R1":
        return date.fromisoformat(fields["Timestamp"][:10])
    return None


def _field(row, name):
    value = row.fields[name]
    if callable(value):
        value = value()
    if type(value) not in (int, Decimal, str, Fraction):
        raise ValueError("non-decimal input")
    return Fraction(value)


def _screened(root, arena, rank, phase, *, lag_predecessors=None):
    """Authenticate ownership and counts before dereferencing any measurement.

    The frozen split and counts come from the pinned screening JSON. Replay
    calendar exclusions solely from the authenticated admission export.
    """
    if phase not in ("identities", "strata", "design", "reserved", "evidence"):
        raise ValueError("unknown evidence projection")
    source = arena["sources"][rank]
    mask = source.get("eligible_dates")
    if rank in panel._CALENDAR_RANKS:
        if not mask or panel._digest(mask) != source.get("eligible_dates_sha256"):
            raise ValueError("missing or altered frozen eligibility mask")
    elif mask is not None:
        raise ValueError("unexpected frozen eligibility mask")
    assets = _assets(root, source)
    clients = {c.client: c.split for c in prior._clients(arena)
               if c.group == rank and c.split in ("D1", "D2")}
    reserved = {c["client"] for c in arena["transition_clients"] if c["group"] == rank}
    spec = models.ARENA_A_V2_SPECS[rank]
    transition = _EXOGENOUS_TRANSITION_SPECS[rank]
    dates = {(unit, day) for unit, days in (mask or {}).items() for day in days}
    if mask is not None and len(dates) != sum(map(len, mask.values())):
        raise ValueError("invalid frozen eligibility mask")
    counts, challenges, seen = Counter(), Counter(), set()
    histories, spans = {}, {}
    projection, pending = [], []
    index = 0
    for row in _archive_rows(rank, assets, source, phase):
        client = row.group_id
        if mask is not None:
            key = row.unit_id, _target_day(rank, row.fields).isoformat()
            if key not in dates:
                continue
            dates.remove(key)
        split = source["bundles"].get(client)
        if (split not in ("D1", "D2", "Cal", "Eval") or clients.get(client, split) != split
                or client in reserved and split != "Eval"):
            raise ValueError("unknown or reassigned screened client")
        if mask is not None:
            challenges[split] += row.challenge
            day = key[1]
            first, last = spans.get(split, (day, day))
            spans[split] = min(day, first), max(day, last)
        identity = rank, split, client, row.unit_id, index
        counts[split] += 1
        seen.add(client)
        index += 1
        if not row.available:
            continue
        previous = None
        if rank in ("6", "7", "R1") and phase in ("identities", "design", "evidence"):
            unit = client, row.unit_id
            day = _target_day(rank, row.fields)
            previous = histories.get(unit)
            histories[unit] = identity, row, day
            if previous and ((day is not None and day != previous[2] + timedelta(days=1))
                             or (rank == "6" and previous[0][-1] + 1 != identity[-1])):
                previous = None
            if previous and lag_predecessors is not None:
                lag_predecessors[identity] = previous[0]
                if (isinstance(lag_predecessors, panel.LagPredecessors) and day is not None
                        and previous[0][-1] + 1 < identity[-1]):
                    lag_predecessors.calendar_days[previous[0], identity] = (previous[2].isoformat(), key[1])
        if phase == "identities":
            projection.append(identity)
            continue
        if phase == "reserved":
            if split != "Eval" or client not in reserved or transition is None:
                continue
        elif (split not in ("D1", "D2") or client not in clients
              or panel.row_view(identity) != panel.K0_C0_WITNESS_VIEW):
            continue
        conditions = _conditions(rank, row)
        if any(not value for _, value in conditions):
            continue
        if phase == "strata":
            projection.append((client, conditions))
            continue
        if (phase in ("design", "evidence") and rank in ("6", "7", "R1")
                and (previous is None or panel.row_view(previous[0]) != panel.K0_C0_WITNESS_VIEW)):
            continue
        pending.append((identity, row, conditions, previous))

    split_rows = {s: d["rows"] for s, d in source["splits"].items()}
    groups = Counter(source["bundles"].values())
    for split, span in spans.items():
        summary = source["splits"].get(split, {})
        calendar = dict(first=span[0], last=span[1], groups=groups[split],
                        challenge=challenges[split], core=counts[split] - challenges[split])
        if any(summary[key] != value for key, value in calendar.items() if key in summary):
            raise ValueError("unexpected frozen eligibility mask split")
    if (dates or seen != source["bundles"].keys() or index != source["rows"]
            or any(type(v) is not int or v < 0 for v in (source["rows"], *split_rows.values()))
            or counts != Counter(split_rows)):
        raise ValueError("screened row identity mismatch or missing frozen eligibility mask")
    transform = canonical_semantic_hash((
        "v2.0", rank, spec.covariate, spec.response, spec.response_time_index,
        sorted((url, asset.size, asset.digest) for url, asset in assets.items())))
    for identity, row, conditions, previous in pending:
        _, split, client, _, _ = identity
        if phase == "reserved":
            projection.append(((rank, client, conditions), _field(row, transition[0])))
            continue
        if previous:
            x, link = _field(previous[1], spec.response), previous[0]
        else:
            x, link = _field(row, spec.covariate), row.fields.get("sweep_position")
        if phase == "design":
            projection.append(((rank, client, conditions), x))
            continue
        provenance = ("v2.0", source["raw_set_sha256"], transform, identity, link)
        row_id = canonical_semantic_hash(("v2_row", *identity))
        record = models.ExactRecord(row_id, client, x, _field(row, spec.response), conditions,
                                    project_id=rank, split=split, evidence_view_id=panel.K0_C0_WITNESS_VIEW,
                                    covariate_unit=spec.covariate_unit, response_unit=spec.response_unit,
                                    transform_digest=canonical_semantic_hash(provenance))
        projection.append((provenance, record))
    return projection


def _row_identities(root, arena_a, *, lag_predecessors=None):
    """Return split, owning client, physical unit and screened parser ordinal."""
    for rank in arena_a["selected"]:
        yield from _screened(root, arena_a, rank, "identities", lag_predecessors=lag_predecessors)


@dataclass(frozen=True)
class _PhysicalDemand:
    origin: prior._Origin
    claim: models.ModelClassClaim
    key: str
    trace: dict
    demand_role: str

    def wire(self):
        return dict(origin=self.origin, claim=self.claim.wire(), key=self.key, trace=self.trace,
                    demand_role=self.demand_role)


@dataclass(frozen=True)
class _PhysicalPair:
    source: _PhysicalDemand
    target: _PhysicalDemand
    rule: str
    proof: dict | None = None

    @property
    def mapping(self):
        return models.ModelClassPositiveMap(self.source.claim, self.target.claim, self.rule)


@dataclass(frozen=True)
class _Plan:
    inventory: tuple
    pairs: tuple
    transitions: tuple
    joins: tuple = ()


def _conditions(rank, row):
    names = models.ARENA_A_V2_SPECS[rank].condition_fields
    return tuple(sorted((field, str(row.fields[field]).strip()) for field in names))


def _authorized_designs(root, arena):
    designs = defaultdict(list)
    for rank in arena["selected"]:
        for key, x in _screened(root, arena, rank, "design"):
            designs[key].append(x)
    return designs


def _target_supported(family, xs, knot):
    if len(xs) < 2:
        return False
    if family in ("CONVEX", "CONCAVE"):
        return len(xs) >= 3
    if family == "PIECEWISE_HINGE":
        return len(xs) >= 3 and xs[0] < knot < xs[-1]
    return True


def _questions(origin, condition, samples, members, cohort_guard):
    rank = origin.group
    spec = models.ARENA_A_V2_SPECS[rank]
    xs = sorted(set(samples))
    span = xs[0], xs[-1]
    fingerprint = canonical_semantic_hash((origin, condition, samples))
    for role in ("LOCAL_SOURCE", "POOLED_TARGET"):
        local = role == "LOCAL_SOURCE"
        if not local and (len(members) < 2 or len(samples) < 2 or len(xs) < 2):
            continue
        scope = models.PopulationScope(
            origin.split, origin.stream_kind, panel.K0_C0_WITNESS_VIEW,
            frozenset({origin.client}) if local else members, condition,
            "CLIENT_LOCAL" if local else "SHARED_POOLED")
        if local:
            trace = dict(rule="CLIENT_LOCAL_SOURCE_DEMAND", source_client=origin.client,
                         source_row_count=len(samples), source_distinct_x=len(xs),
                         source_x_span=span, source_design_digest=fingerprint)
        else:
            trace = dict(rule="CLIENT_POOLED_TARGET_DEMAND", target_client=origin.client,
                         target_row_count=len(samples), target_distinct_x=len(xs),
                         target_x_span=span, target_design_digest=fingerprint)
        for family, tol in product(_families(rank), spec.tolerances):
            if not local and not _target_supported(family, xs, spec.transition_knot):
                continue
            param = {"BOUNDED_SLOPE_AFFINE": Fraction(1), "LIPSCHITZ": Fraction(1),
                     "PIECEWISE_HINGE": spec.transition_knot}.get(family)
            claim = models.ModelClassClaim(
                rank, scope, spec.covariate, spec.covariate_unit, spec.response,
                spec.response_unit, spec.response_time_index, span if local else cohort_guard,
                family, param, tol, spec.tolerance_justification)
            yield _PhysicalDemand(origin, claim, models.model_class_claim_id(claim),
                                  dict(trace, purpose=spec.purpose, condition=condition,
                                       family=family, tolerance=tol), role)


def _physical_inventory(arena, designs):
    """Group only clients represented in this exact controlled stratum."""
    cohorts = defaultdict(dict)
    origins = defaultdict(list)
    for c in prior._clients(arena):
        if c.split in ("D1", "D2"):
            if arena["sources"][c.group]["bundles"][c.client] != c.split:
                raise ValueError("unassigned client")
            origins[c.group, c.client].append(c)
    for (rank, client, condition), values in designs.items():
        lo, hi = models.ARENA_A_V2_SPECS[rank].guard
        samples = tuple(sorted(x for x in values if lo <= x <= hi))
        if not samples:
            continue
        for c in origins[rank, client]:
            cohort = cohorts[rank, c.split, c.stream_kind, condition]
            if client in cohort:
                raise ValueError("duplicate client")
            cohort[client] = c, samples
    for (_, _, _, condition), cohort in sorted(cohorts.items()):
        members = frozenset(cohort)
        guard = (min(xs[0] for _, xs in cohort.values()), max(xs[-1] for _, xs in cohort.values()))
        for client in sorted(members):
            origin, samples = cohort[client]
            yield from _questions(origin, condition, samples, members, guard)


def _design_key(demand):
    return demand.origin.group, demand.origin.client, demand.claim.population.condition_filter


def _primary_physical_pair(source, target, designs, cache):
    """Inputs are independently generated demands, with client traces bound to X."""
    a, b = source.claim.population, target.claim.population
    c1, c2 = source.origin.client, target.origin.client
    if (source.demand_role != "LOCAL_SOURCE" or target.demand_role != "POOLED_TARGET"
            or a.param_sharing != "CLIENT_LOCAL" or a.member_clients != frozenset({c1})
            or c2 in a.member_clients or b.param_sharing != "SHARED_POOLED"
            or not {c1, c2} <= b.member_clients or a.condition_filter != b.condition_filter
            or source.claim.model_family == target.claim.model_family):
        return None
    key = source.key, target.key
    rule = "FAMILY_RESTRICTION"
    if key not in cache:
        mapping = models.ModelClassPositiveMap(source.claim, target.claim, rule)
        cache[key] = models.verify_design_separation(mapping, designs[_design_key(source)])
    if cache[key]["verified"]:
        return _PhysicalPair(source, target, rule, cache[key])
    return None


def _physical_plan(arena, designs):
    inventory = tuple(_physical_inventory(arena, designs))
    sources, targets = defaultdict(list), defaultdict(list)
    for demand in inventory:
        p = demand.claim.population
        bucket = sources if demand.demand_role == "LOCAL_SOURCE" else targets
        bucket[demand.origin.group, p.split, p.stream_kind, p.condition_filter].append(demand)
    pairs, cache = [], {}
    for key, local in sources.items():
        for source, target in product(local, targets[key]):
            if pair := _primary_physical_pair(source, target, designs, cache):
                pairs.append(pair)
    transitions = []
    for c in arena["transition_clients"]:
        rank = c["group"]
        if (c["split"] != "Eval" or c["stream_kind"] != "reserved"
                or arena["sources"][rank]["bundles"][c["client"]] != "Eval"):
            raise ValueError("invalid transition origin")
        transitions.append((c, models.ARENA_A_V2_SPECS[rank].transition_knot))
    return _Plan(tuple(inventory), tuple(pairs), tuple(transitions))


@contextmanager
def _prepare_plans(run):
    """Only eligibility, type replay and positive construction occur here."""
    run.check()
    a, b = run.manifest["arena_a"], run.manifest["arena_b"]
    physical = _physical_plan(a, _authorized_designs(panel.INPUT_ROOT, a))
    if b["archive_sha256"] != maps.BATTERIES_SHA256:
        raise ValueError("unexpected formal archive")
    with formal.v2_batteries_session(panel.INPUT_ROOT / b["archive"]) as session:
        if maps.lean.run_lean435_requalification()["passed"] is not True:
            raise ValueError("failed Lean requalification")
        session.prepare()
        goals = formal.inspect_types(session, b["details"])
        inventory = formal.formal_inventory(b, goals, session)
        joins = []
        proofs = _Plan(inventory, formal.plan_v2_formal_pairs(inventory, session, audit=joins),
                       formal.formal_transitions(b, goals, session), tuple(joins))
        yield physical, proofs, session


def canonical_pair_key(pair):
    """Use the same causal order for plan commitment, witness search and settlement."""
    a, b = pair.source, pair.target
    return (a.origin.stream_kind != "unmodified", a.origin.group, a.origin.split,
            a.key, b.key, pair.rule, a.origin.client, b.origin.client,
            a.origin.bundle_id, b.origin.bundle_id)


def _commitment(plan):
    """Index the ordered pair plan into its separately committed inventory."""
    candidates = [d.wire() if isinstance(d, _PhysicalDemand) else d for d in plan.inventory]
    positions = {id(d): i for i, d in enumerate(plan.inventory)}
    joins = [dict(source=positions[id(p.source)], target=positions[id(p.target)],
                  rule=p.rule, proof=getattr(p, "proof", None))
             for p in sorted(plan.pairs, key=canonical_pair_key)]
    return semantic(dict(inventory=candidates, pair_plan=joins, transitions=plan.transitions,
                         joinable_candidates=plan.joins))


class _Custodian:
    def __init__(self, root, directory, manifest, lock, marker_path, marker):
        self.root, self.directory, self.manifest = root, directory, manifest
        self.lock, self.marker_path, self.marker = lock, marker_path, marker
        self.digest = manifest["manifest_sha256"]
        self.pid = os.getpid()
        self.phase = "RESERVED"
        self.sequence = 0
        self.log = None
        self.hasher = sha256()
        self.settled_targets: set[tuple[str, str]] = set()
        self.ledgers = {}
        self.release_current = None

    def check(self):
        if (_ACTIVE.get() is not self or self.pid != os.getpid() or self.lock.closed
                or not os.path.samestat(os.fstat(self.directory), self.root.lstat())
                or not os.path.samestat(os.fstat(self.lock.fileno()), self.marker_path.lstat())
                or os.pread(self.lock.fileno(), len(self.marker) + 1, 0) != self.marker):
            raise ValueError("lost v2.0 reservation")

    def write(self, kind, **details):
        self.sequence += 1
        record = dict(record_type=kind, sequence=self.sequence, manifest_sha256=self.digest,
                      phase=self.phase, **details)
        line = canonical_json(semantic(record)) + b"\n"
        self.log.write(line)
        self.hasher.update(line)
        return self.sequence

    def sync(self):
        self.check()
        if not os.path.samestat(os.fstat(self.log.fileno()), (self.root / AUDITOR_FILE).lstat()):
            raise ValueError("auditor log replaced")
        prior._persist(self.log, b"", self.directory)

    def seal(self, arena, plan):
        commitment = _commitment(plan)
        digest = panel._digest(commitment)
        self.write("inventory", arena=arena, demands=commitment["inventory"],
                   transitions=commitment["transitions"])
        for candidate in commitment["joinable_candidates"]:
            self.write("formal_join", arena=arena, **candidate)
        self.write("pair_plan", arena=arena, pairs=commitment["pair_plan"],
                   commitment_sha256=digest)
        self.sync()
        return digest

    def reconcile(self, arena, totals):
        ledger = self.ledgers.get(arena)
        if type(ledger) is not DualLedgerAccumulator:
            raise ValueError("missing arena ledger")
        _validate_totals(totals, ledger)

    def log_digest(self):
        self.sync()
        self.log.seek(0)
        actual = sha256()
        for chunk in iter(lambda: self.log.read(1 << 20), b""):
            actual.update(chunk)
        return actual.hexdigest()

    def complete(self, plan, digest, totals):
        self.reconcile(self.phase, totals)
        if digest != panel._digest(_commitment(plan)):
            raise ValueError("inventory or pair plan changed")
        self.sync()


@dataclass(frozen=True)
class _VerifiedExclusion:
    order: int
    pair: _PhysicalPair | formal.FormalPair
    receipt: VerifierReceipt
    source_settled_seq: int
    target_lookup_seq: int
    witness_digest: str


def _apply(run, i, pair, denial, witness, *, records=None, session=None):
    """The target lookup can only follow a durable, live source settlement."""
    a, b = pair.source, pair.target
    if denial.status != EvidenceStatus.T_MINUS_C0 or denial.verified is not True:
        raise ValueError("inadmissible denial")
    if records is not None:
        if denial.claim_id != a.key:
            raise ValueError("wrong source model")
        claims = tuple(ClaimRecord(key, "panel") for key in (a.key, b.key))
        evidence = EvidenceRecord(denial.receipt_id, a.key, denial.context_digest, denial.status, denial)
        state = CoreState(claims, (ContextRecord("panel", denial.context_digest),), (evidence,))
    else:
        state = prior._state(a.claim, b.claim, denial)
    settled = run.write("source_settled", order=i, denial=denial, witness=witness,
                        source_origin=a.origin, source_semantic_key=a.key)
    run.sync()
    run.settled_targets.add((a.origin.group, a.key))
    target = (b.origin.group, b.key)
    known = target in run.settled_targets
    lookup = run.write("target_lookup", order=i, source_settled_seq=settled,
                       target_origin=b.origin, target_semantic_key=b.key,
                       rejection_reason="TARGET_ALREADY_SETTLED" if known else None)
    if known:
        return
    if records is not None:
        receipt = models.target_model_exclusion(pair.mapping, state, denial.receipt_id, witness, records)
        target_id = b.key
    else:
        receipt = formal.v2_formal_target_exclusion(
            pair, state, denial.receipt_id, witness, session, run.digest)
        target_id = maps.claim_id(b.claim)
    dependencies = ((denial.receipt_id, state.evidence[0].version),
                    *((f"claim:{c.claim_id}", c.claim_version) for c in state.claims))
    if (receipt is None or receipt.claim_id != target_id or not receipt.verified
            or receipt.status != EvidenceStatus.T_MINUS_C0 or not receipt.neg_rechecked
            or not receipt.translation_checked or not receipt.entailment_checked
            or receipt.dependencies != dependencies):
        raise ValueError("contravariant replay failed")
    # Novelty depends only on verified knowledge, even if no credit is awarded.
    run.settled_targets.add(target)
    digest = canonical_semantic_hash(witness) if records is not None else formal.witness_digest(a, witness)
    run.write("verified_exclusion", order=i, source_settled_seq=settled, target_lookup_seq=lookup,
              source_semantic_key=a.key, target_semantic_key=b.key, source_origin=a.origin,
              target_origin=b.origin, rule_kind=pair.rule, witness_digest=digest, receipt=receipt)
    return _VerifiedExclusion(i, pair, receipt, settled, lookup, digest)


def _credit(run, ledger, exclusion):
    pair = exclusion.pair
    a, b = pair.source, pair.target
    ladder = (models.demand_ladder_key(a.claim, b.claim, pair.rule)
              if isinstance(pair, _PhysicalPair) else formal.formal_ladder_key(pair))
    row = ledger.add(
        source_origin=a.origin, target_origin=b.origin, source_semantic_key=a.key, target_semantic_key=b.key,
        demand_ladder_key=ladder, rule_kind=pair.rule, derivation_trace=(a.trace, b.trace),
        source_settled_seq=exclusion.source_settled_seq, target_lookup_seq=exclusion.target_lookup_seq,
        witness_digest=exclusion.witness_digest)
    run.write("origin_ledger", order=exclusion.order, incidence=row, receipt=exclusion.receipt)


def _finalize(run, ledger, transitions):
    totals = ledger.finalize(transitions)
    _validate_totals(totals, ledger)
    if isinstance(run, _Custodian):
        run.ledgers[run.phase] = ledger
    run.write("semantic_ledger", primary=list(ledger.semantic_ledger.values()),
              secondary_ladders=ledger.secondary_ladders, totals=totals)
    run.sync()
    return totals


def _evaluate_a(run, plan):
    ledger = DualLedgerAccumulator()
    arena = run.manifest["arena_a"]
    records, reserved, provenance = defaultdict(list), defaultdict(list), {}
    local, designs = defaultdict(dict), defaultdict(list)
    for rank in arena["selected"]:
        for ref, value in _screened(panel.INPUT_ROOT, arena, rank, "evidence"):
            if value.row_id in provenance:
                raise ValueError("duplicate physical record")
            records[rank].append(value)
            provenance[value.row_id] = ref
            key = rank, value.client_id, value.conditions
            local[key][value.row_id] = value
            designs[key].append(value.x)
        for key, value in _screened(panel.INPUT_ROOT, arena, rank, "reserved"):
            reserved[key].append(value)

    # Reconstruct each owner's demand and trace from covariates alone. Even a
    # symbolically valid pooled-to-pooled edge cannot enter the primary path.
    authorized = {(d.origin, d.key): d for d in _physical_inventory(arena, designs)} if designs else {}
    committed = {(d.origin, d.key): d for d in plan.inventory}
    independent = 0
    for key, demand in authorized.items():
        # One common-value contradiction per local scope and tolerance.
        if (demand.demand_role != "LOCAL_SOURCE" or demand.claim.model_family != "CONSTANT"
                or demand != committed.get(key)):
            continue
        index = local[_design_key(demand)]
        cert = models.find_farkas_certificate(demand.claim, index.values(), max_records_cap=_MAX_RECORDS)
        if cert is None or cert.certificate_kind != "REPEATED_X":
            continue
        context = canonical_semantic_hash((run.digest, demand.origin, demand.key))
        denial = models.source_model_refutation(demand.claim, cert, index, context)
        if denial is None:
            raise ValueError("repeated-coordinate contradiction failed replay")
        run.write("family_independent_denial", source_origin=demand.origin, witness=cert, denial=denial,
                  records={r: provenance[r] for r in cert.row_ids}, counts_toward_k0_minima=False)
        independent += 1

    cached, separation = {}, {}
    for i, pair in enumerate(sorted(plan.pairs, key=canonical_pair_key)):
        a, b = pair.source, pair.target
        if (any(d != authorized.get((d.origin, d.key)) or d != committed.get((d.origin, d.key))
                for d in (a, b)) or pair != _primary_physical_pair(a, b, designs, separation)):
            run.write("ineligible_physical_pair", order=i, counts_toward_k0_minima=False)
            continue
        index = local[_design_key(a)]
        if a.key not in cached:
            cached[a.key] = models.find_farkas_certificate(
                a.claim, index.values(), max_records_cap=_MAX_RECORDS, allow_repeated_x=False)
        cert = cached[a.key]
        if cert is None:
            run.write("no_source_witness", order=i)
            continue
        context = canonical_semantic_hash((run.digest, a.origin, a.key))
        denial = models.source_model_refutation(a.claim, cert, index, context)
        if (denial is None or cert.certificate_kind != a.claim.model_family
                or {index[r].client_id for r in cert.row_ids} != {a.origin.client}
                or len({index[r].x for r in cert.row_ids}) != len(cert.row_ids)):
            raise ValueError("exact certificate failed independent replay")
        run.write("witness_provenance", order=i, records={r: provenance[r] for r in cert.row_ids})
        exclusion = _apply(run, i, pair, denial, cert, records=index)
        if exclusion is not None:
            _credit(run, ledger, exclusion)
    uses = set()
    for origin, knot in plan.transitions:
        rank = origin["group"]
        spec = _EXOGENOUS_TRANSITION_SPECS[rank]
        strata = sorted(key for key in reserved if key[:2] == (rank, origin["client"]))
        if not strata or spec is None:
            run.write("transition", origin=origin, knot=knot,
                      check=dict(verified=False, condition_filter=(), covariate_spec=spec))
            continue
        for key in strata:
            check = models.verify_arena_a_v2_transition(reserved[key], knot)
            check.update(condition_filter=key[2], covariate_spec=spec)
            run.write("transition", origin=origin, knot=knot, check=check)
            if check["verified"]:
                uses.add(rank)

    # Neither diagnostic enters the accumulator or its admission path.
    controls = {"option_1": {}, "option_2": {}, "family_independent_denials": independent,
                "counts_toward_k0_minima": False}
    for rank in arena["selected"]:
        spec = models.ARENA_A_V2_SPECS[rank]
        rows = records[rank]
        controls["option_1"][rank] = models.PhysicalSpecBoundControl(*spec.response_bounds).evaluate(rows)
        controls["option_2"][rank] = models.ResponseFreeIntervalControl(*spec.guard).evaluate(r.x for r in rows)
    run.write("diagnostic_controls", controls=controls)
    return _finalize(run, ledger, int(len(uses) >= 2)), controls


def _evaluate_b(run, plan, session):
    # The custodian enters arena_b only after both plans have been sealed.
    if run.phase != "arena_b":
        raise ValueError("formal witness search requires committed plans")
    ledger = DualLedgerAccumulator()
    verified_exclusions = []
    accounting = {(family, rule): dict(candidates=0, joinable_pairs=0, accepted_maps=0,
                                       source_denials=0, verified_exclusions=0)
                  for family in formal.V2_PROPER_IMPORTS for rule in maps.BATTERIES_RULES}
    for key, count in formal.candidate_counts(plan.inventory).items():
        accounting[key]["candidates"] = count
    for join in plan.joins:
        accounting[join["family"], join["rule_kind"]]["joinable_pairs"] += 1
    for i, pair in enumerate(sorted(plan.pairs, key=canonical_pair_key)):
        counts = accounting[pair.source.origin.group, pair.rule]
        counts["accepted_maps"] += 1
        if not formal.verify_structural_properness(pair.mapping, session)[0]:
            raise ValueError("committed formal map no longer verifies")
        attempts = tuple(formal.formal_counterexamples(pair.source))
        if len(attempts) > _MAX_PROOFS:
            raise ValueError("formal search exceeded its frozen budget")
        context = formal.formal_context(pair, run.digest)
        accepted = False
        for proof in attempts:
            denial = formal.v2_batteries_source_refutation(
                pair.mapping.imports, pair.source.claim, proof, context, session.archive)
            run.write("proof_attempt", order=i, proof=proof, verified=denial is not None)
            if denial is not None:
                counts["source_denials"] += 1
                exclusion = _apply(run, i, pair, denial, proof, session=session)
                if exclusion is not None:
                    verified_exclusions.append(exclusion)
                    counts["verified_exclusions"] += 1
                accepted = True
                break
        if not accepted:
            run.write("no_source_witness", order=i)
    uses = set()
    for origin, imports, candidate in plan.transitions:
        theorem = candidate.theorem
        if (candidate.family not in formal.V2_PROPER_IMPORTS or origin.group != candidate.family
                or origin.split != "Eval" or origin.stream_kind != "reserved"
                or theorem is None or (origin.group, origin.client, origin.challenge_receipt)
                != (theorem.module, theorem.name, theorem.receipt)
                or tuple(imports) != formal.V2_PROPER_IMPORTS[candidate.family]):
            check = dict(verified=False, rejection_reason="UNAUTHORIZED_TRANSITION")
        else:
            check = formal.verify_v2_formal_transition(candidate, imports, session, source_theorem=theorem)
        run.write("transition", origin=origin, check=check)
        if check["verified"]:
            uses.add(origin.group)
    run.write("per_family_rule_accounting", rows=[
        dict(family=family, rule_kind=rule, **values)
        for (family, rule), values in sorted(accounting.items())])
    sealed = tuple(verified_exclusions)
    run.write("phase2_trace_sealed", verified_exclusions=len(sealed),
              prefix_sha256=run.hasher.hexdigest() if isinstance(run, _Custodian) else None)
    run.sync()
    for exclusion in sealed:
        result = formal.certify_instantiated_nonreversibility(exclusion.pair, session)
        verified, proposition, proof = result
        run.write("instantiated_properness", order=exclusion.order, receipt=exclusion.receipt,
                  sep_prop=proposition, witness_proof=proof, verified=verified, allowed_axioms=[],
                  classification=getattr(result, "classification", None),
                  reverse_proof=getattr(result, "reverse_proof", None),
                  countermodel=getattr(result, "countermodel", None),
                  rejection_reason=getattr(result, "rejection_reason",
                                           None if verified else "UNPROVED_INSTANTIATED_PROPERNESS"))
        if verified:
            _credit(run, ledger, exclusion)
    return _finalize(run, ledger, int(len(uses) >= 2))


def _publish_report(run, report):
    """Make only a complete, flushed report visible, without replacing any result."""
    pending = "." + REPORT_FILE + ".pending"
    with prior._exclusive(run.directory, pending) as output:
        try:
            prior._persist(output, canonical_json(report), run.directory)
            run.check()
            if not os.path.samestat(os.fstat(output.fileno()), (run.root / pending).lstat()):
                raise ValueError("staged report replaced")
            os.link(pending, REPORT_FILE, src_dir_fd=run.directory, dst_dir_fd=run.directory,
                    follow_symlinks=False)
            try:
                os.fsync(run.directory)
            except (OSError, KeyboardInterrupt, SystemExit):
                if os.path.samestat(os.fstat(output.fileno()), (run.root / REPORT_FILE).lstat()):
                    os.unlink(REPORT_FILE, dir_fd=run.directory)
                raise
        finally:
            if os.path.samestat(os.fstat(output.fileno()), (run.root / pending).lstat()):
                os.unlink(pending, dir_fd=run.directory)


def execute_v2_dual_arena(run):
    """Seal both plans before opening either search. Ordinary misses never skip B."""
    if type(run) is not _Custodian or run.phase != "RESERVED":
        raise ValueError("expected a fresh v2.0 reservation")
    run.check()
    a_status = b_status = "UNSCORED"
    with prior._exclusive(run.directory, AUDITOR_FILE) as run.log:
        try:
            run.phase = "PLANNING"
            run.write("reservation", protocol_version=panel.PROTOCOL_VERSION)
            run.sync()
            if run.release_current is None or not run.release_current():
                raise ValueError("release withdrawn")
            with _prepare_plans(run) as (physical, proofs, session):
                physical_digest = run.seal("arena_a", physical)
                formal_digest = run.seal("arena_b", proofs)
                if not run.release_current():
                    raise ValueError("release withdrawn during planning")
                run.phase = "arena_a"
                arena_a_totals, controls = _evaluate_a(run, physical)
                run.complete(physical, physical_digest, arena_a_totals)
                a_status = "COMPLETED"
                run.phase = "arena_b"
                arena_b_totals = _evaluate_b(run, proofs, session)
                run.complete(proofs, formal_digest, arena_b_totals)
                b_status = "COMPLETED"
            run.reconcile("arena_a", arena_a_totals)
            run.reconcile("arena_b", arena_b_totals)
            run.phase = "FINALIZED"
            actual = run.log_digest()
            if actual != run.hasher.hexdigest():
                raise ValueError("auditor log changed during execution")
            passed = _passes_v2(arena_a_totals) and _passes_v2(arena_b_totals)
            public = dict(manifest_sha256=run.digest, verdict="CENSUS_PASS" if passed else "HOLD",
                          a_status=a_status, b_status=b_status, auditor_log_sha256=actual,
                          arena_a=arena_a_totals, arena_b=arena_b_totals, diagnostic_controls=controls)
            _publish_report(run, public)
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            run.log.seek(0, os.SEEK_END)
            run.write("abort", failure=type(error).__name__)
            run.phase = "FINALIZED"
            actual = run.log_digest()
            public = dict(manifest_sha256=run.digest, verdict="HOLD", reason="CENSUS_ABORTED",
                          a_status=a_status, b_status=b_status, auditor_log_sha256=actual)
            _publish_report(run, public)
    return public


_COORD = ".v2_release.coord"


def _coordination_lock(stack, custody):
    """Pin a private version slot and serialize validation with reservation."""
    if custody.resolve() != custody:
        raise ValueError("indirect custody root")
    slot = prior._custody(stack, custody, panel.PROTOCOL_VERSION)
    version = custody / panel.PROTOCOL_VERSION
    root_info = custody.lstat()
    coord = os.open(_COORD, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                    0o600, dir_fd=slot)
    stack.callback(os.close, coord)

    def check():
        for path, expected in ((custody, root_info), (version, os.fstat(slot))):
            info = path.lstat()
            if (not os.path.samestat(info, expected) or not stat.S_ISDIR(info.st_mode)
                    or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700):
                raise ValueError("insecure custody directory")
        info = os.fstat(coord)
        if (version.resolve() != version or not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_nlink != 1 or not os.path.samestat((version / _COORD).lstat(), info)):
            raise ValueError("insecure coordination file")

    check()
    fcntl.flock(coord, fcntl.LOCK_EX)
    check()
    return slot, check


def run_v2_one_shot_census(root=_ROOT, *, authorization_path=None, tier1_report_sha256=None,
                           custody_dir=None) -> dict:
    """A release is specific to a revision and manifest. Its slot is version-wide."""
    root = Path(root).absolute()
    if custody_dir is not None and not prior._active_pytest():
        raise ValueError("alternate custody requires an active pytest session")
    if root != _ROOT or root.resolve() != root:
        return dict(verdict="HOLD", reason="UNTRUSTED_PANEL_DIRECTORY")
    missing = dict(verdict="HOLD", reason="RELEASE_AUTHORIZATION_REQUIRED")
    already = dict(verdict="HOLD", reason="ONE_SHOT_ALREADY_EXECUTED")
    if authorization_path is None or tier1_report_sha256 is None:
        return missing
    reserved = False
    run = None
    try:
        custody = panel.authoritative_custody_dir() if custody_dir is None else Path(custody_dir).absolute()
        with ExitStack() as stack:
            slot, check_slot = _coordination_lock(stack, custody)
            try:
                auth_fd = stack.enter_context(panel._open_regular(authorization_path))
            except (OSError, ValueError, TypeError):
                return missing
            snapshot = panel._release_snapshot(authorization_path, auth_fd)
            if snapshot is None or snapshot[0].tier1_report_sha256 != tier1_report_sha256:
                return missing
            authorization, authorization_digest = snapshot
            directory = prior._directory(stack, root)
            manifest = panel.verify_v2_panel_manifest(root)
            if (manifest["protocol_version"] != panel.PROTOCOL_VERSION
                    or (manifest["git_head"], manifest["manifest_sha256"]) !=
                    (authorization.git_head, authorization.manifest_sha256)):
                return missing
            marker_path = custody / panel.PROTOCOL_VERSION / LOCK_FILE
            if any(os.path.lexists(p) for p in (marker_path, root / AUDITOR_FILE, root / REPORT_FILE)):
                return already
            if manifest["power_audit"]["verdict"] != "PASS":
                return dict(verdict="HOLD", reason="POWER_PRE_GATE")
            b = manifest.get("arena_b", {})
            if b.get("archive_sha256") == maps.BATTERIES_SHA256 and "details" in b:
                # Keep the pinned workers for planning, but authenticate only
                # client types before the final custody and release checks.
                session = stack.enter_context(formal.v2_batteries_session(panel.INPUT_ROOT / b["archive"]))
                session.prepare()
                formal.verify_v2_arena_b_type_compatibility(session, b["details"])
            if not os.path.samestat(os.fstat(directory), root.lstat()):
                raise ValueError("panel directory replaced")
            check_slot()
            if panel._release_snapshot(authorization_path, auth_fd) != snapshot:
                return missing
            try:
                lock = stack.enter_context(prior._exclusive(slot, LOCK_FILE))
            except FileExistsError:
                return already
            if panel._release_snapshot(authorization_path, auth_fd) != snapshot:
                # Only an empty, still-owned provisional file may be rolled back.
                # A committed reservation is never removed, including on abort.
                info = os.fstat(lock.fileno())
                if info.st_size == 0 and os.path.samestat(info, marker_path.lstat()):
                    os.unlink(LOCK_FILE, dir_fd=slot)
                    os.fsync(slot)
                return missing
            check_slot()
            reserved = True
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = canonical_json(dict(protocol_version=panel.PROTOCOL_VERSION,
                                         manifest_sha256=manifest["manifest_sha256"],
                                         git_head=manifest["git_head"],
                                         tier1_report_sha256=authorization.tier1_report_sha256,
                                         tier2_ruling_sha256=authorization.tier2_ruling_sha256,
                                         authorization_sha256=authorization_digest))
            prior._persist(lock, marker, slot)
            run = _Custodian(root, directory, manifest, lock, marker_path, marker)
            token = _ACTIVE.set(run)
            try:
                def release_current():
                    check_slot()
                    return panel._release_snapshot(authorization_path, auth_fd) == snapshot

                run.release_current = release_current
                return execute_v2_dual_arena(run)
            finally:
                _ACTIVE.reset(token)
    except (Exception, KeyboardInterrupt, SystemExit):
        if reserved:
            return dict(manifest_sha256=manifest["manifest_sha256"], verdict="HOLD",
                        reason="CENSUS_ABORTED", a_status="UNSCORED", b_status="UNSCORED",
                        auditor_log_sha256=run.hasher.hexdigest() if run is not None else sha256().hexdigest())
        return dict(verdict="HOLD", reason="INVALID_PANEL")
