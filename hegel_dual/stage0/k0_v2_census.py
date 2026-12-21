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
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from ..core.schema import (
    ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus,
    canonical_semantic_hash, semantic,
)
from . import arena_a_v2_models as models
from . import arena_b_v2_formal as formal
from . import k0_3_census as prior
from . import k0_v2_manifest as panel
from . import structural_maps as maps
from .arena_a_parsers import parse_arena_a
from .k0_admission import _canonical_id, _file_digest, _table_hash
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
                     scope="same project, split, stream and controlled stratum, shared parameters",
                     evidence=panel.K0_C0_WITNESS_VIEW, controls=[1, 2], primary=3,
                     search="all repeated inputs then SHA-256 row order", max_records=_MAX_RECORDS,
                     transition="affine to fixed hinge, reserved Eval covariates only"),
        arena_b=dict(imports=prior._PROPER, rules=maps.BATTERIES_RULES,
                     subgoals=["DROP_HYP", "SPECIALIZE_GOAL", "SPLIT_CONJ_OR_IFF",
                               "STRENGTHEN_EQ_OF_LE", "DROP_CONGRUENCE_WRAPPER", "GENERALIZE_TERM"],
                     max_counterexamples=_MAX_PROOFS, transition="four obligations in two reserved families"),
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
    return all(type(totals.get(k)) is int and totals[k] >= minimum for k, minimum in _MINIMA.items())


def _validate_totals(totals):
    """An invalid result is unscored, even when the other arena already missed."""
    if not isinstance(totals, dict) or any(type(totals.get(k)) is not int or totals[k] < 0
                                          for k in (*_MINIMA, "unmodified_groups")):
        raise ValueError("missing or invalid census totals")
    counts = totals.get("per_rule_kind")
    if (not isinstance(counts, dict) or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != totals["opportunities_total"]
            or not totals["unmodified_groups"] <= totals["distinct_groups"] <= totals["opportunities_total"]
            or not totals["unmodified_groups"] <= totals["unmodified_opportunities"] <= totals["opportunities_total"]):
        raise ValueError("inconsistent census totals")


def _assets(root, source):
    paths = {}
    for asset in source["assets"]:
        path = root / Path(asset["path"]).relative_to("workflow/stage0_k0")
        receipt = asset["receipt"]
        if (not path.is_file() or path.stat().st_size != receipt["bytes"]
                or _file_digest(path) != receipt["sha256"]):
            raise ValueError("raw archive mismatch")
        paths[receipt["url"]] = path
    return paths


def _sweep_positions(assets, splits):
    """Recover the exact sweep and raw row ordinal lost in the flat Sandia table."""
    paths = {p.name: p for p in assets.values()}
    calibration = set()
    with paths["AnonDB.csv"].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            names = (row["Make"].strip(), row["Model"].strip())
            model = "_".join(_canonical_id(v) for v in names if v)
            if splits[model] == "Cal":
                calibration.add(_canonical_id(row["Mod_ID"]))
    with ZipFile(paths["IV.zip"]) as archive:
        curves = {name: _canonical_id(Path(name).name.split("_", 1)[0])
                  for name in sorted(archive.namelist()) if name.startswith("IV/") and name.endswith(".csv")}

        def voltages(name):
            with archive.open(name) as member, io.TextIOWrapper(member, encoding="ascii") as text:
                reader = csv.reader(text)
                next(reader)
                for ordinal, (identifier, voltage, _) in enumerate(reader):
                    yield Decimal(voltage), ordinal, identifier

        peaks = {}
        for name, module in curves.items():
            if module in calibration:
                peak = max(v for v, _, _ in voltages(name))
                peaks[module] = max(peaks.get(module, peak), peak)
        knee = Fraction(3, 4) * median(map(Fraction, peaks.values()))
        for name, module in curves.items():
            points = sorted(voltages(name))
            n = len(points)
            above = bisect_right(points, knee, key=lambda point: point[0])
            keep = set(range(0, n, 40)) | {n-1, max(0, above-1), min(above, n-1)}
            for i in sorted(keep):
                voltage, ordinal, identifier = points[i]
                yield module, voltage, (name, ordinal, identifier)


def _screened(root, arena, rank, phase):
    """Keep the complete legacy table inside the admission hash replay.

    The only data released for planning are authenticated identities and
    controlled strata. Evaluation gets hard evidence for authorized D1/D2
    origins and a separate projection of reserved covariates.
    """
    source = arena["sources"][rank]
    assets = _assets(root, source)
    counts = Counter()
    rows = parse_arena_a(rank, assets)["measurements"]
    projection = []
    clients = {c.client for c in prior._clients(arena) if c.group == rank and c.split in ("D1", "D2")}
    reserved = {c["client"] for c in arena["transition_clients"] if c["group"] == rank}
    spec = models.ARENA_A_V2_SPECS[rank]
    histories = {}
    hydraulic = sweeps = None
    fan_lags = {}

    def project(row):
        client = row.group_id
        split = source["bundles"][client]
        index = counts.total()
        counts[split] += 1
        identity = rank, split, row.unit_id, index
        line = next(hydraulic) if hydraulic is not None else None
        position = None
        if sweeps is not None:
            module, voltage, position = next(sweeps)
            if module != row.unit_id or voltage != Decimal(row.fields["V"]):
                raise ValueError("sweep alignment changed")
        if not row.available:
            return
        if phase == "identities":
            projection.append(identity)
            return
        witness = client in clients and panel.row_view(identity) == panel.K0_C0_WITNESS_VIEW
        transition = split == "Eval" and client in reserved
        previous = None
        if phase == "evidence" and rank in ("6", "7", "R1") and (client in clients or transition):
            unit = client, row.unit_id
            day = _target_day(rank, row.fields)
            previous, last_day = histories.get(unit, (None, None))
            histories[unit] = identity, day
            if last_day is not None and day != last_day + timedelta(days=1):
                previous = None
        if not witness and not transition:
            return
        conditions = _conditions(rank, row) if witness else ()
        if any(not value for _, value in conditions):
            return
        if phase == "strata":
            if witness:
                projection.append((client, conditions))
            return
        if phase != "evidence":
            raise ValueError("unknown evidence projection")
        # A lagged input may itself be a response in the preceding row.
        # Never import a confirmation label through a witness's lag.
        if witness and previous is not None and panel.row_view(previous) != panel.K0_C0_WITNESS_VIEW:
            return
        if rank == "4":
            if row.unit_id != str(index):
                raise ValueError("cycle alignment changed")
            x, y = models.hydraulic_means(line.split(), include_response=witness)
        else:
            if rank == "6":
                if previous is None:
                    return
                x = fan_lags.get(identity[3])
                if x is None or previous[3] + 1 != index:
                    raise ValueError("fan lag alignment changed")
            else:
                x = _fraction(row.fields[spec.covariate])
            y = _fraction(row.fields[spec.response]) if witness else None
        if transition:
            projection.append((client, x))
            return
        provenance = ("v2.0", source["raw_set_sha256"], source["table_sha256"], identity,
                      position if rank == "1" else previous)
        row_id = canonical_semantic_hash(provenance)
        record = models.ExactRecord(row_id, client, x, y, conditions)
        projection.append((provenance, record))

    with ExitStack() as stack:
        if phase == "evidence" and rank == "1":
            sweeps = _sweep_positions(assets, source["bundles"])
            stack.callback(sweeps.close)
        if phase == "evidence" and rank == "4":
            archive = stack.enter_context(ZipFile(next(iter(assets.values()))))
            hydraulic = stack.enter_context(archive.open("TS1.txt"))
        if phase == "evidence" and rank == "6":
            fan_lags = _fan_lags(next(iter(assets.values())), source, clients, reserved)
        if (_table_hash(rows, project) != source["table_sha256"] or counts.total() != source["rows"]
                or any(counts[s] != summary["rows"] for s, summary in source["splits"].items())
                or (hydraulic is not None and next(hydraulic, None) is not None)
                or (sweeps is not None and next(sweeps, None) is not None)):
            raise ValueError("screened row identity mismatch")
    return projection


def _target_day(rank, fields):
    if rank == "7":
        return date(fields["Year"], fields["Month"], fields["Day"])
    if rank == "R1":
        return date.fromisoformat(fields["Timestamp"][:10])
    return None


def _fraction(value):
    if type(value) not in (int, Decimal, str, Fraction):
        raise ValueError("non-decimal input")
    return Fraction(value)


def _fan_lags(path, source, clients, reserved):
    """Rebuild only prior-window inputs, without querying a reserved response field."""
    samples = defaultdict(list)
    with ZipFile(path) as archive, archive.open("accelerometer (1).csv") as member:
        with io.TextIOWrapper(member, encoding="ascii", newline="") as text:
            for row in csv.DictReader(text):
                key = int(row["wconfid"]), int(row["pctid"])
                samples[key].append((row["x"], row["y"], row["z"]))
    lags = {}
    index = 0
    for key, data in sorted(samples.items()):
        client = json.dumps(key)
        windows = (len(data) + 50) // 100
        if not windows:
            continue
        unit = f"{key[0]}_{key[1]}"
        split = source["bundles"][client]
        for i in range(1, windows):
            if client not in reserved and (client not in clients or any(
                    panel.row_view(("6", split, unit, j)) != panel.K0_C0_WITNESS_VIEW
                    for j in (index+i-1, index+i))):
                continue
            window = data[(i-1)*100:i*100]
            with localcontext(Context(prec=50)):
                squares = [sum(Decimal(v)**2 for v in axis) for axis in zip(*window)]
                lags[index+i] = Fraction((sum(squares) / len(window)).sqrt())
        index += windows
    if index != source["rows"]:
        raise ValueError("fan window count changed")
    return lags


def _row_identities(root, arena_a):
    """The manifest receives only split, physical unit and parser ordinals."""
    for rank in arena_a["selected"]:
        yield from _screened(root, arena_a, rank, "identities")


@dataclass(frozen=True)
class _PhysicalDemand:
    origin: prior._Origin
    claim: models.ModelClassClaim
    key: str
    trace: tuple

    def wire(self):
        return dict(origin=self.origin, claim=self.claim.wire(), key=self.key, trace=self.trace)


@dataclass(frozen=True)
class _PhysicalPair:
    source: _PhysicalDemand
    target: _PhysicalDemand
    rule: str

    @property
    def mapping(self):
        return models.ModelClassPositiveMap(self.source.claim, self.target.claim, self.rule)


@dataclass(frozen=True)
class _Plan:
    inventory: tuple
    pairs: tuple
    transitions: tuple


def _conditions(rank, row):
    names = models.ARENA_A_V2_SPECS[rank].condition_fields
    return tuple(sorted((field, str(row.fields[field]).strip()) for field in names))


def _questions(origin, members, conditions):
    """Emit each client's controlled pooled-regime questions before any join."""
    rank = origin.group
    spec = models.ARENA_A_V2_SPECS[rank]
    models.validate_arena_a_question_spec(rank, spec.covariate, spec.response)
    for condition in sorted(conditions):
        scope = models.PopulationScope(origin.split, origin.stream_kind, panel.K0_C0_WITNESS_VIEW,
                                       members, condition, "SHARED_POOLED")
        for family, tol in product(_families(rank), spec.tolerances):
            param = {"BOUNDED_SLOPE_AFFINE": Fraction(1), "LIPSCHITZ": Fraction(1),
                     "PIECEWISE_HINGE": spec.transition_knot}.get(family)
            claim = models.ModelClassClaim(
                rank, scope, spec.covariate, spec.covariate_unit, spec.response,
                spec.response_unit, spec.response_time_index, spec.guard, family, param,
                tol, spec.tolerance_justification)
            trace = ("NEUTRAL_MODEL_QUESTION", spec.purpose, condition, family, tol)
            yield _PhysicalDemand(origin, claim, models.model_class_claim_id(claim), trace)


def _physical_plan(arena, strata):
    partitions = defaultdict(list)
    for c in prior._clients(arena):
        if c.split in ("D1", "D2"):
            if arena["sources"][c.group]["bundles"][c.client] != c.split:
                raise ValueError("unassigned client")
            partitions[c.group, c.split, c.stream_kind].append(c)
    inventory, pairs = [], []
    for clients in partitions.values():
        members = frozenset(c.client for c in clients)
        if len(members) != len(clients):
            raise ValueError("duplicate client")
        demands = {c: tuple(_questions(c, members, strata.get((c.group, c.client), ()))) for c in clients}
        inventory.extend(d for rows in demands.values() for d in rows)
        for a, b in permutations(clients, 2):
            for source, target in product(demands[a], demands[b]):
                rule = ("FAMILY_RESTRICTION" if source.claim.model_family != target.claim.model_family
                        else "TOLERANCE_RESTRICTION")
                pair = _PhysicalPair(source, target, rule)
                if pair.mapping.verify():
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
    strata = defaultdict(set)
    for rank in a["selected"]:
        for client, condition in _screened(panel.INPUT_ROOT, a, rank, "strata"):
            strata[rank, client].add(condition)
    physical = _physical_plan(a, strata)
    if b["archive_sha256"] != maps.BATTERIES_SHA256:
        raise ValueError("unexpected formal archive")
    with maps.batteries_session(panel.INPUT_ROOT / b["archive"]) as session:
        if maps.lean.run_lean435_requalification()["passed"] is not True:
            raise ValueError("failed Lean requalification")
        session.prepare()
        goals = prior._inspect_types(session, b["details"])
        inventory = formal.formal_inventory(b, goals, session)
        proofs = _Plan(inventory, formal.plan_v2_formal_pairs(inventory, session),
                       formal.formal_transitions(b, goals))
        yield physical, proofs, session


def _commitment(plan):
    """Index the ordered pair plan into its separately committed inventory."""
    candidates = [d.wire() if isinstance(d, _PhysicalDemand) else d for d in plan.inventory]
    positions = {id(d): i for i, d in enumerate(plan.inventory)}
    joins = [dict(source=positions[id(p.source)], target=positions[id(p.target)],
                  rule=p.rule, proof=getattr(p, "proof", None)) for p in plan.pairs]
    return semantic(dict(inventory=candidates, pair_plan=joins, transitions=plan.transitions))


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
        self.write("pair_plan", arena=arena, pairs=commitment["pair_plan"],
                   commitment_sha256=digest)
        self.sync()
        return digest

    def complete(self, plan, digest, totals):
        _validate_totals(totals)
        if digest != panel._digest(_commitment(plan)):
            raise ValueError("inventory or pair plan changed")
        self.sync()


def _apply(run, ledger, i, pair, denial, witness, *, records=None, session=None):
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
        ladder = models.demand_ladder_key(a.claim, b.claim, pair.rule)
    else:
        state = prior._state(a.claim, b.claim, denial)
        ladder = formal.formal_ladder_key(pair)
    settled = run.write("source_settled", order=i, denial=denial, witness=witness)
    run.sync()
    lookup = run.write("target_lookup", order=i, source_settled_seq=settled)
    if records is not None:
        receipt = models.target_model_exclusion(pair.mapping, state, denial.receipt_id, witness, records)
        target_id = b.key
    else:
        receipt = formal.v2_formal_target_exclusion(
            pair, state, denial.receipt_id, witness, session, run.digest)
        target_id = maps.claim_id(b.claim)
    if (receipt is None or receipt.claim_id != target_id or not receipt.verified
            or receipt.status != EvidenceStatus.T_MINUS_C0 or not receipt.neg_rechecked
            or not receipt.translation_checked or not receipt.entailment_checked
            or receipt.dependencies != ((denial.receipt_id, state.evidence[0].version),)):
        raise ValueError("contravariant replay failed")
    row = ledger.add(
        source_origin=a.origin, target_origin=b.origin, source_semantic_key=a.key, target_semantic_key=b.key,
        demand_ladder_key=ladder, rule_kind=pair.rule, derivation_trace=(a.trace, b.trace),
        source_settled_seq=settled, target_lookup_seq=lookup, witness_digest=canonical_semantic_hash(witness))
    run.write("origin_ledger", order=i, incidence=row, receipt=receipt)


def _finalize(run, ledger, transitions):
    totals = ledger.finalize(transitions)
    run.write("semantic_ledger", primary=list(ledger.semantic_ledger.values()),
              secondary_ladders=ledger.secondary_ladders, totals=totals)
    run.sync()
    return totals


def _evaluate_a(run, plan):
    ledger = DualLedgerAccumulator()
    arena = run.manifest["arena_a"]
    records, reserved, provenance = defaultdict(dict), defaultdict(list), {}
    for rank in arena["selected"]:
        for ref, value in _screened(panel.INPUT_ROOT, arena, rank, "evidence"):
            if isinstance(value, models.ExactRecord):
                if value.row_id in provenance:
                    raise ValueError("duplicate physical record")
                records[rank][value.row_id] = value
                provenance[value.row_id] = ref
            else:
                reserved[rank, ref].append(value)

    cached = {}
    for i, pair in enumerate(plan.pairs):
        a = pair.source
        if not pair.mapping.verify():
            raise ValueError("committed physical map no longer verifies")
        index = records[a.origin.group]
        if a.key not in cached:
            cached[a.key] = models.find_farkas_certificate(
                a.claim, index.values(), max_records_cap=_MAX_RECORDS)
        cert = cached[a.key]
        if cert is None:
            run.write("no_source_witness", order=i)
            continue
        context = canonical_semantic_hash((run.digest, a.origin, a.key))
        denial = models.source_model_refutation(a.claim, cert, index, context)
        if denial is None:
            raise ValueError("exact certificate failed independent replay")
        run.write("witness_provenance", order=i, records={r: provenance[r] for r in cert.row_ids})
        _apply(run, ledger, i, pair, denial, cert, records=index)
    uses = set()
    for origin, knot in plan.transitions:
        rank = origin["group"]
        check = models.verify_arena_a_v2_transition(reserved[rank, origin["client"]], knot)
        run.write("transition", origin=origin, knot=knot, check=check)
        if check["verified"]:
            uses.add(rank)

    # Neither diagnostic enters the accumulator or its admission path.
    controls = {"option_1": {}, "option_2": {}, "counts_toward_k0_minima": False}
    for rank in arena["selected"]:
        spec = models.ARENA_A_V2_SPECS[rank]
        rows = records[rank].values()
        controls["option_1"][rank] = models.PhysicalSpecBoundControl(*spec.response_bounds).evaluate(rows)
        controls["option_2"][rank] = models.ResponseFreeIntervalControl(*spec.guard).evaluate(r.x for r in rows)
    run.write("diagnostic_controls", controls=controls)
    return _finalize(run, ledger, int(len(uses) >= 2)), controls


def _evaluate_b(run, plan, session):
    ledger = DualLedgerAccumulator()
    for i, pair in enumerate(plan.pairs):
        if not formal.verify_structural_properness(pair.mapping, session)[0]:
            raise ValueError("committed formal map no longer verifies")
        attempts = tuple(formal.formal_counterexamples(pair.source))
        if len(attempts) > _MAX_PROOFS:
            raise ValueError("formal search exceeded its frozen budget")
        context = formal.formal_context(pair, run.digest)
        accepted = False
        for proof in attempts:
            denial = maps.batteries_source_refutation(
                pair.mapping.imports, pair.source.claim, proof, context, session.archive)
            run.write("proof_attempt", order=i, proof=proof, verified=denial is not None)
            if denial is not None:
                _apply(run, ledger, i, pair, denial, proof, session=session)
                accepted = True
                break
        if not accepted:
            run.write("no_source_witness", order=i)
    uses = set()
    for origin, imports, candidate in plan.transitions:
        check = formal.verify_v2_formal_transition(candidate, imports, session)
        run.write("transition", origin=origin, check=check)
        if check["verified"]:
            uses.add(origin.group)
    return _finalize(run, ledger, int(len(uses) >= 2))


def execute_v2_dual_arena(run):
    """Seal both plans before opening either search. Ordinary misses never skip B."""
    if type(run) is not _Custodian or run.phase != "RESERVED":
        raise ValueError("expected a fresh v2.0 reservation")
    run.check()
    public = dict(manifest_sha256=run.digest, verdict="HOLD",
                  a_status="UNSCORED", b_status="UNSCORED")
    with prior._exclusive(run.directory, AUDITOR_FILE) as run.log:
        try:
            run.phase = "PLANNING"
            run.write("reservation", protocol_version=panel.PROTOCOL_VERSION)
            run.sync()
            with _prepare_plans(run) as (physical, proofs, session):
                physical_digest = run.seal("arena_a", physical)
                formal_digest = run.seal("arena_b", proofs)
                run.phase = "arena_a"
                arena_a_totals, controls = _evaluate_a(run, physical)
                run.complete(physical, physical_digest, arena_a_totals)
                public.update(a_status="COMPLETED", arena_a=arena_a_totals, diagnostic_controls=controls)
                run.phase = "arena_b"
                arena_b_totals = _evaluate_b(run, proofs, session)
                run.complete(proofs, formal_digest, arena_b_totals)
                public.update(b_status="COMPLETED", arena_b=arena_b_totals)
            a_status, b_status = public["a_status"], public["b_status"]
            public["verdict"] = "CENSUS_PASS" if (
                a_status == "COMPLETED" and b_status == "COMPLETED"
                and _passes_v2(arena_a_totals) and _passes_v2(arena_b_totals)
            ) else "HOLD"
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            public.update(reason="CENSUS_ABORTED", verdict="HOLD")
            run.write("abort", failure=type(error).__name__)
        run.phase = "FINALIZED"
        run.sync()
        run.log.seek(0)
        actual = sha256()
        for chunk in iter(lambda: run.log.read(1 << 20), b""):
            actual.update(chunk)
        if actual.digest() != run.hasher.digest():
            raise ValueError("auditor log changed during execution")
    public["auditor_log_sha256"] = run.hasher.hexdigest()
    run.check()
    with prior._exclusive(run.directory, REPORT_FILE) as output:
        prior._persist(output, canonical_json(public), run.directory)
    return public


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
    snapshot = panel._release_snapshot(authorization_path)
    if snapshot is None or snapshot[0].tier1_report_sha256 != tier1_report_sha256:
        return missing
    authorization, authorization_digest = snapshot

    custody = DEFAULT_V2_CUSTODY_DIR if custody_dir is None else Path(custody_dir).absolute()
    reserved = False
    try:
        with ExitStack() as stack:
            directory = prior._directory(stack, root)
            manifest = panel.verify_v2_panel_manifest(root)
            if (manifest["protocol_version"] != panel.PROTOCOL_VERSION
                    or (manifest["git_head"], manifest["manifest_sha256"]) !=
                    (authorization.git_head, authorization.manifest_sha256)
                    or panel._release_snapshot(authorization_path) != snapshot):
                return missing
            marker_path = custody / panel.PROTOCOL_VERSION / LOCK_FILE
            if any(os.path.lexists(p) for p in (marker_path, root / AUDITOR_FILE, root / REPORT_FILE)):
                return already
            if manifest["power_audit"]["verdict"] != "PASS":
                return dict(verdict="HOLD", reason="POWER_PRE_GATE")
            if not os.path.samestat(os.fstat(directory), root.lstat()):
                raise ValueError("panel directory replaced")
            slot = prior._custody(stack, custody, panel.PROTOCOL_VERSION)
            info = os.fstat(slot)
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("insecure v2.0 slot")
            try:
                lock = stack.enter_context(prior._exclusive(slot, LOCK_FILE))
            except FileExistsError:
                return already
            reserved = True
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = canonical_json(dict(protocol_version=panel.PROTOCOL_VERSION,
                                         manifest_sha256=manifest["manifest_sha256"],
                                         git_head=manifest["git_head"],
                                         tier1_report_sha256=authorization.tier1_report_sha256,
                                         authorization_sha256=authorization_digest))
            prior._persist(lock, marker, slot)
            run = _Custodian(root, directory, manifest, lock, marker_path, marker)
            token = _ACTIVE.set(run)
            try:
                return execute_v2_dual_arena(run)
            finally:
                _ACTIVE.reset(token)
    except (Exception, KeyboardInterrupt, SystemExit):
        if reserved:
            return dict(verdict="HOLD", reason="CENSUS_ABORTED", a_status="UNSCORED", b_status="UNSCORED")
        return dict(verdict="HOLD", reason="INVALID_PANEL")
