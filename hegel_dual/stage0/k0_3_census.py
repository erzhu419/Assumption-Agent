"""K0-3 custodian entry point. Only run_one_shot_census opens the frozen panel.

A failed attempt consumes the lock, including interruption after reservation.
No enumerator has access to policy state, statistical observations or solutions.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from pathlib import Path

from ..core.schema import (
    ClaimRecord, ContextRecord, CoreState, EvidenceRecord, EvidenceStatus,
    canonical_semantic_hash,
)
from . import k0_3_manifest as panel
from . import structural_maps as maps
from .arena_a_parsers import parse_arena_a
from .k0_admission import _file_digest, _table_hash


REPORT_FILE = "k0_3_census_report.json"
AUDITOR_FILE = "k0_3_census_auditor_log.jsonl"
_ROOT = Path(__file__).resolve().parents[2] / "workflow/stage0_k0"
_ACTIVE_RUN = ContextVar("k0_3_custodian", default=None)
_VERSION = "k0-neutral-enum-v1"
_MAX_INPUTS = 256
_DEPTH = 2
# Canonical field, parser column, physical unit, envelope breakpoints. These
# constrain the input itself. A learned response cannot falsify a contract.
_GRID = {
    "1": ("voltage", "V", "V", (12, 24, 48)),
    "3": ("age_days", "Age_days", "day", (7, 28, 90)),
    "4": ("cooler", "cooler", "%", (20, 50, 100)),
    "5": ("batch", "Batch", "1", (3, 6, 9)),
    "6": ("pctid", "pctid", "%", (25, 50, 75)),
    "7": ("month", "Month", "1", (3, 6, 9)),
    "8": ("catchment_area", "area", "km²", (10, 100, 1000)),
    "R1": ("load_lag", "Load_kW_lag_1d", "kW", (10, 100, 1000)),
}


@dataclass(frozen=True)
class _View:
    """Ground projection of a receiver in a screened public theorem type."""

    module: str
    carrier: str
    observation: str
    empty: str
    step: str
    case_depth: int = _DEPTH

    def terms(self):
        # Constructor search starts at the base case, including bounded indices.
        value = self.empty
        for i in range(_DEPTH + 1):
            yield f"({value} : {self.carrier})"
            value = self.step.format(prev=f"({value} : {self.carrier})", i=i, succ=i + 1)


# Erase parameters to Nat, retain the receiver type and project the indexing
# or cardinality subgoal. A declaration can only use its own namespace's view.
_VIEWS = {
    "Vector": _View("Batteries.Data.Vector.Basic", "Vector Nat 2", "x.toList.headD 0",
                    "⟨Array.mk [0, 0], rfl⟩", "⟨Array.mk [{succ}, {i}], rfl⟩"),
    "Batteries.AssocList": _View("Batteries.Data.AssocList.Basic", "Batteries.AssocList Nat Nat",
                                 "x.length", ".nil", ".cons {i} {i} {prev}"),
    "RBTree.RBNode": _View("Batteries.Recycling.RBTree.Basic", "RBTree.RBNode Nat",
                           "x.toList.length", ".nil", ".node .black {prev} {i} .nil"),
    "RBTree.RBSet": _View("Batteries.Recycling.RBTree.Basic", "RBTree.RBSet Nat compare",
                          "x.toList.length", "RBTree.RBSet.empty", "RBTree.RBSet.single {i}", 1),
    "RBTree.RBMap": _View("Batteries.Recycling.RBTree.Basic", "RBTree.RBMap Nat Nat compare",
                          "x.toList.length", "RBTree.RBMap.empty", "RBTree.RBMap.single {i} {i}", 1),
    "Fin": _View("Batteries.Data.Fin.Basic", "Fin 4", "x.val", "⟨0, by decide⟩", "⟨{succ}, by decide⟩"),
    "List": _View("Batteries.Data.List.Basic", "List Nat", "x.length", "[]", "{i} :: {prev}"),
}
_PROVERS = ("rfl", "exact Nat.zero_le _", "decide")


def enumerator_spec():
    """JSON wire specification bound to the manifest digest."""
    return dict(
        version=_VERSION, lock_file=panel.LOCK_FILE,
        order="unmodified before intervened, then frozen bundle order, ordered pairs, grid order",
        isolation="same project/family, split and stream, distinct client IDs, exclude twins and reserved Eval",
        normalization="exact effective domain and SI scale or tokenized alpha-normal prenex Lean",
        deduplication="ordered canonical claim IDs across clients, folds and copies, also collapse repeated grid guards",
        arena_a=dict(grid={k: [f, c, u, list(xs)] for k, (f, c, u, xs) in _GRID.items()},
                     rules=["SCOPE_RESTRICTION", "DOMAIN_INCLUSION", "DIMENSIONAL_UNIT_IDENTITY"],
                     contracts="x >= cut and x <= cut on lower and upper half vs full input support",
                     max_distinct_inputs_per_client=_MAX_INPUTS, input_order="available in canonical parser order",
                     transition="affine to affine plus hinge at the middle breakpoint on reserved Eval"),
        arena_b=dict(views={k: asdict(v) for k, v in _VIEWS.items()}, depth=_DEPTH,
                     rules=list(maps.BATTERIES_RULES), proof_attempts=list(_PROVERS),
                     counterexample_attempts=_DEPTH + 1, imports=list(maps.BATTERIES_IMPORTS),
                     subgoals="drop the receiver guard of a checked constructor equation, then weaken equality to order",
                     transition="unguarded to guarded observation congruence on reserved Eval"),
        minima=dict(opportunities_total=10, distinct_groups=3, unmodified_groups=2,
                    unmodified_opportunities=2, transition_candidates=1),
    )


@dataclass(frozen=True)
class _Origin:
    group: str
    split: str
    client: str
    stream_kind: str
    bundle_id: str
    challenge_receipt: str | None = None


def _clients(arena):
    for key in ("unmodified", "base_bundles"):
        for item in arena[key]:
            yield _Origin(item["group"], item["split"], item["client"], item["stream_kind"],
                          item["id"], item.get("challenge_receipt"))


def _partitions(arena):
    groups = defaultdict(list)
    for c in _clients(arena):
        groups[c.group, c.split, c.stream_kind].append(c)
    return groups


def canonical_claim_id(claim):
    if isinstance(claim, str):
        claim = maps.canonical_batteries_claim(claim)
    return maps.claim_id(claim)


@dataclass(frozen=True)
class _Candidate:
    origin: _Origin
    claim: maps.ArenaAClaim | str
    key: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "key", canonical_claim_id(self.claim))


@dataclass(frozen=True)
class _Proposal:
    source: _Candidate
    target: _Candidate
    rule: str
    # The same physical contract on a new fold must not earn fresh credit.
    template: tuple


def _commit(proposals):
    """Materialize and seal the whole ordered inventory before witness search."""
    plans = tuple(proposals)
    digest = canonical_semantic_hash(plans)
    for index, plan in enumerate(plans):
        a, b = plan.source.origin, plan.target.origin
        if (a.client != b.client and (a.group, a.split, a.stream_kind) ==
                (b.group, b.split, b.stream_kind) and plan.source.key != plan.target.key):
            yield plan, digest, index


def _state(source, target, receipt):
    if (receipt.status != EvidenceStatus.T_MINUS_C0 or not receipt.verified
            or receipt.claim_id != maps.claim_id(source)):
        raise ValueError("missing exact source denial")
    evidence = EvidenceRecord(receipt.receipt_id, receipt.claim_id, receipt.context_digest,
                              receipt.status, receipt)
    claims = tuple(ClaimRecord(maps.claim_id(s), "panel") for s in (source, target))
    return CoreState(claims, (ContextRecord("panel", receipt.context_digest),), (evidence,))


def _record(plan, commitment, index, witness, exclusion):
    a, b = plan.source.origin, plan.target.origin
    if (not exclusion or exclusion.status != EvidenceStatus.T_MINUS_C0
            or not exclusion.verified or not exclusion.entailment_checked or not exclusion.neg_rechecked
            or exclusion.claim_id != maps.claim_id(plan.target.claim)):
        raise ValueError("unverified contravariant application")
    record = dict(source_claim_id=plan.source.key, target_claim_id=plan.target.key,
                source_client=a.client, target_client=b.client, group=a.group,
                source_bundle=a.bundle_id, target_bundle=b.bundle_id, split=a.split,
                stream_kind=a.stream_kind, rule_kind=plan.rule, map_verified=True,
                exclusion_verified=True, proof_or_witness_digest=canonical_semantic_hash((witness, exclusion)),
                commitment_sha256=commitment, order=index)
    if plan.rule == "EQ_TO_LE":
        view, k, _ = plan.template
        record.update(source_type_receipt=a.challenge_receipt, target_type_receipt=b.challenge_receipt,
                      constructor_case=k, receiver=view.carrier, observation=view.observation)
    return record


def _inputs(root, rank, source, clients):
    """Replay the pinned full table while retaining only authorized inputs."""
    name, column, _, _ = _GRID[rank]
    if name not in maps._INPUTS:
        raise ValueError("unauthorized physical input")
    assets = {}
    for asset in source["assets"]:
        path = root / Path(asset["path"]).relative_to("workflow/stage0_k0")
        receipt = asset["receipt"]
        if path.stat().st_size != receipt["bytes"] or _file_digest(path) != receipt["sha256"]:
            raise ValueError("raw archive mismatch")
        assets[receipt["url"]] = path
    selected = {c.client: {} for c in clients}
    counts = Counter()

    def visit(row):
        counts[row.group_id] += 1
        values = selected.get(row.group_id)
        if row.available and values is not None and len(values) < _MAX_INPUTS:
            values[Fraction(str(row.fields[column]))] = None

    rows = parse_arena_a(rank, assets)["measurements"]
    if (_table_hash(rows, visit) != source["table_sha256"] or counts.total() != source["rows"]
            or set(counts) != source["bundles"].keys() or not all(selected.values())):
        raise ValueError("canonical table or group mismatch")
    return {k: tuple(v) for k, v in selected.items()}


def _physical_plans(rank, clients, values):
    field, _, unit, cuts = _GRID[rank]
    domain = tuple(sorted({x for c in clients for x in values[c.client]}))
    mid = cuts[1]
    # Each client independently emits *both* the local and universal contracts.
    # The order is fixed even if a client never produces any negative evidence.
    inventories = {}
    for c in clients:
        grid = {}
        for limit in cuts:
            for sign in (1, -1):
                whole = maps.ArenaAClaim(field, domain, unit, sign, 0, sign * limit)
                low = maps.ArenaAClaim(field, domain, unit, sign, 0, sign * limit, (domain[0], mid))
                high = maps.ArenaAClaim(field, tuple(x for x in domain if x >= mid),
                                        unit, sign, 0, sign * limit)
                for kind, part in (("SCOPE_RESTRICTION", low), ("DOMAIN_INCLUSION", high)):
                    if part.valid():
                        grid[limit, sign, kind] = _Candidate(c, part), _Candidate(c, whole)
        inventories[c] = grid
    for a, b in permutations(clients, 2):
        for key, (part, _) in inventories[a].items():
            yield _Proposal(part, inventories[b][key][1], key[-1], (rank, *key))


def _transition_a(arena, inputs):
    # u(a,b)=(a,b,0), with exact extra column max(0,x-k). A nonzero
    # 3x3 minor proves strict expressivity. Require the new basis to be
    # evaluable and non-affine on *two fresh clients' actual covariates*.
    uses = []
    for c in arena["transition_clients"]:
        rank = c["group"]
        knee = _GRID[rank][3][1]
        xs = sorted(inputs[rank][c["client"]])
        if len(xs) < 3:
            continue
        old = [(1, x) for x in xs]
        new = [(1, x, max(0, x - knee)) for x in xs]
        # The two columns of u suffice by linearity for every affine model.
        embedding = ((1, 0, 0), (0, 1, 0))
        lifted = [tuple(sum(v*w for v, w in zip(row, col, strict=True)) for col in embedding)
                  for row in new]
        if lifted != old:
            return 0
        _, left, lo = new[0]
        _, right, hi = new[-1]
        for _, x, hinge in new[1:-1]:
            minor = (x - left)*(hi - lo) - (right - left)*(hinge - lo)
            if minor:
                uses.append((rank, c["id"], knee, left, x, right, minor))
                break
    return int(len({use[0] for use in uses}) >= 2)


def run_arena_a_census(run):
    root, arena = _enter(run, "arena_a")
    clients = list(_clients(arena))
    inputs = {}
    for rank in arena["selected"]:
        reserved = [_Origin(rank, "Eval", c["client"], "reserved", c["id"])
                    for c in arena["transition_clients"] if c["group"] == rank]
        inputs[rank] = _inputs(root, rank, arena["sources"][rank],
                               [c for c in clients if c.group == rank] + reserved)
    plans = (p for (rank, _, _), group in _partitions(arena).items()
             for p in _physical_plans(rank, group, inputs[rank]))
    records, seen = [], set()
    for p, commitment, i in _commit(plans):
        if p.template in seen:
            continue
        a, b = p.source, p.target
        context = canonical_semantic_hash((run.digest, a.origin.group, a.origin.split, a.origin.stream_kind))
        for x in inputs[a.origin.group][a.origin.client]:
            denial = maps.source_refutation(a.claim, x, context)
            if denial:
                mapping = maps.ArenaAMap(a.claim, b.claim, p.rule)
                if not mapping.verify():
                    raise ValueError("invalid physical transport")
                state = _state(a.claim, b.claim, denial)
                exclusion = maps.target_exclusion(mapping, state, denial.receipt_id, x)
                records.append(_record(p, commitment, i, x, exclusion))
                seen.add(p.template)
                break
    return records, _transition_a(arena, inputs)


def _view(client):
    return next(v for prefix, v in _VIEWS.items() if client.startswith(prefix + "."))


def _subgoals(origin):
    """Project the client's receiver before looking up any prior conjecture.

    Opening an index or container produces the base and successive size/value
    cases. Generalize the receiver, retaining each case's equality and its
    order side conditions. No statement mentions a client proof or denial.
    """
    view = _view(origin.client)
    head = f"∀ (x : {view.carrier}), "
    for k in range(view.case_depth + 1):
        eq = _Candidate(origin, f"{head}{view.observation} = {k}")
        for symmetric in (False, True):
            if k == 0 and not symmetric:
                continue  # Nat upper bound zero is just equality to zero.
            body = f"{k} ≤ {view.observation}" if symmetric else f"{view.observation} ≤ {k}"
            yield (view, k, symmetric), (_Candidate(origin, head + body), eq)


def _formal_plans(arena):
    for clients in _partitions(arena).values():
        inventories = {c: dict(_subgoals(c)) for c in clients}
        for a, b in permutations(clients, 2):
            for key, (order, _) in inventories[a].items():
                if key in inventories[b]:
                    yield _Proposal(order, inventories[b][key][1], "EQ_TO_LE", key)


def _constructor_case(session, view, k):
    # Require a constructive derivation for the original case *with* the
    # constructor guard. The generalization dropping the guard is a conjecture.
    term = tuple(view.terms())[k]
    statement = f"∀ (x : {view.carrier}), x = {term} → {view.observation} = {k}"
    proof = f"fun x h => congrArg (fun x : {view.carrier} => {view.observation}) h"
    return session.check((view.module,), statement, proof)


def _source_search(session, archive, source, view, context):
    imports = (view.module,)
    body = source.split(", ", 1)[1]
    # Equal caps on both sides. An unsuccessful proof attempt never counts as
    # a denial. Only a complete proof applying h to a generated term can count.
    for tactic, term in zip(_PROVERS, view.terms(), strict=True):
        proved = session.check(imports, source, f"by intro x; {tactic}")
        instance = body.replace("x.", term + ".")
        witness = f"fun h => (by decide : ¬ ({instance})) (h {term})"
        receipt = maps.batteries_source_refutation(imports, source, witness, context, archive)
        if proved and receipt:
            raise ValueError("inconsistent kernel receipts")
        if proved or receipt:
            return receipt, witness
    return None, None


def _transition_b(arena, session):
    # S0 contains unconditional observation equations. S1 also permits a
    # data-dependent equality guard. Embed every old predicate with an
    # ignored guard, then exhibit guarded rules with no unconditional version.
    uses = set()
    for c in arena["transition_clients"]:
        view = _view(c["client"])
        ty, obs, imports = view.carrier, view.observation, (view.module,)
        equation = f"{obs} = {obs.replace('x.', 'y.')}"
        general = f"∀ (x y : {ty}), "
        a, b, *_ = view.terms()
        instance = equation.replace("x.", a + ".").replace("y.", b + ".")
        checks = (
            (f"∀ (P G : {ty} → {ty} → Prop), (∀ x y, P x y) → ∀ x y, G x y → P x y",
             "fun P G h x y _ => h x y"),
            (general + "x = y → " + equation,
             f"fun x y h => congrArg (fun x : {ty} => {obs}) h"),
            (f"¬ ({general}{equation})", f"fun h => (by decide : ¬ ({instance})) (h {a} {b})"),
            (f"∃ (x y : {ty}), x = y", f"⟨{a}, {a}, rfl⟩"),
        )
        if all(session.check(imports, statement, proof) for statement, proof in checks):
            uses.add(c["group"])
    return int(len(uses) >= 2)


def run_arena_b_census(run):
    root, arena = _enter(run, "arena_b")
    archive = root / arena["archive"]
    if arena["archive_sha256"] != maps.BATTERIES_SHA256:
        raise ValueError("unexpected archive pin")
    records, seen = [], set()
    with maps.batteries_session(archive) as session:
        for p, commitment, i in _commit(_formal_plans(arena)):
            a, b = p.source, p.target
            key = a.key, b.key
            if key in seen:
                continue
            seen.add(key)
            view, k, symmetric = p.template
            if not _constructor_case(session, view, k):
                raise ValueError("unverified constructor case")
            context = canonical_semantic_hash((run.digest, a.origin, view.module))
            proof = "fun hB x => Nat.le_of_eq " + ("(Eq.symm (hB x))" if symmetric else "(hB x)")
            mapping = maps.BatteriesPositiveMap((view.module,), a.claim, b.claim, proof, p.rule)
            receipt, witness = _source_search(session, archive, a.claim, view, context)
            if receipt is None:
                continue
            if not mapping.verify(archive):
                raise ValueError("invalid formal transport")
            state = _state(a.claim, b.claim, receipt)
            exclusion = maps.batteries_target_exclusion(mapping, state, receipt.receipt_id, witness, archive)
            records.append(_record(p, commitment, i, witness, exclusion))
        transition = _transition_b(arena, session)
    return records, transition


def _distinct(records):
    seen = set()
    for r in records:
        key = r["source_claim_id"], r["target_claim_id"]
        if (key in seen or key[0] == key[1] or r["source_client"] == r["target_client"]
                or r["map_verified"] is not True or r["exclusion_verified"] is not True
                or r["stream_kind"] not in {"unmodified", "intervened"}):
            continue
        seen.add(key)
        yield r


def _aggregate(records, transitions):
    natural = [r for r in records if r["stream_kind"] == "unmodified"]
    return dict(opportunities_total=len(records), distinct_groups=len({r["group"] for r in records}),
                unmodified_groups=len({r["group"] for r in natural}), unmodified_opportunities=len(natural),
                transition_candidates=transitions,
                per_rule_kind=dict(Counter(r["rule_kind"] for r in records)))


def _passes(totals):
    return all(totals[k] >= minimum for k, minimum in enumerator_spec()["minima"].items())


def _enter(run, name):
    if type(run) is not _Run or _ACTIVE_RUN.get() is not run:
        raise ValueError("no active census custodian")
    return run.enter(name)


class _Run:
    """Single-use arena access while the original custodian owns the lock."""

    def __init__(self, root, manifest, lock, directory):
        self.root, self.manifest, self.lock, self.directory = root, manifest, lock, directory
        self.digest = manifest["manifest_sha256"]
        self.marker = panel.canonical_json(dict(version=_VERSION, manifest_sha256=self.digest))
        self.pid = os.getpid()
        self.remaining = ["arena_a", "arena_b"]

    def check(self):
        if (self.pid != os.getpid() or self.lock.closed
                or not os.path.samestat(os.fstat(self.directory), self.root.lstat())
                or not os.path.samestat(os.fstat(self.lock.fileno()), (self.root / panel.LOCK_FILE).lstat())
                or os.pread(self.lock.fileno(), len(self.marker) + 1, 0) != self.marker):
            raise ValueError("lost census lock")

    def enter(self, name):
        self.check()
        if not self.remaining or self.remaining.pop(0) != name:
            raise ValueError("out-of-order or repeated arena")
        return self.root, self.manifest[name]


def _exclusive(directory, name):
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    return os.fdopen(os.open(name, flags, 0o600, dir_fd=directory), "w+b")


def _persist(file, data, directory):
    file.write(data)
    file.flush()
    os.fsync(file.fileno())
    os.fsync(directory)


def _execute(run):
    run.check()
    public = {"manifest_sha256": run.digest, "verdict": "HOLD"}
    h = sha256()
    with _exclusive(run.directory, AUDITOR_FILE) as log:
        os.fsync(run.directory)
        for name, enumerate_arena in (("arena_a", run_arena_a_census), ("arena_b", run_arena_b_census)):
            records, transitions = enumerate_arena(run)
            run.check()
            eligible = list(_distinct(records))
            for r in eligible:
                line = panel.canonical_json(dict(arena=name, manifest_sha256=run.digest, **r)) + b"\n"
                h.update(line)
                log.write(line)
            _persist(log, b"", run.directory)
            public[name] = _aggregate(eligible, transitions)
            if not _passes(public[name]):
                break
        else:
            public["verdict"] = "CENSUS_PASS"
    public["auditor_log_sha256"] = h.hexdigest()
    run.check()
    with _exclusive(run.directory, REPORT_FILE) as output:
        _persist(output, panel.canonical_json(public), run.directory)
    return public


def run_one_shot_census(root: Path) -> dict:
    """Custodian only. Never retry, resume or substitute a different lock root."""
    root = Path(root).absolute()
    already = dict(verdict="HOLD", reason="ONE_SHOT_ALREADY_EXECUTED")
    if root != _ROOT:
        return dict(verdict="HOLD", reason="UNTRUSTED_PANEL_DIRECTORY")
    if any(os.path.lexists(root / file) for file in (panel.LOCK_FILE, AUDITOR_FILE, REPORT_FILE)):
        return already
    try:
        manifest = panel.verify_panel_manifest(root)
        if manifest["power_audit"]["verdict"] != "PASS":
            return dict(verdict="HOLD", reason="POWER_PRE_GATE")
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError):
        return dict(verdict="HOLD", reason="INVALID_PANEL")
    try:
        # O_EXCL also treats an empty, crashed, symlinked or concurrently
        # opened reservation as burned. No work can precede both fsyncs.
        with _exclusive(directory, panel.LOCK_FILE) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run = _Run(root, manifest, lock, directory)
            _persist(lock, run.marker, directory)
            token = _ACTIVE_RUN.set(run)
            try:
                return _execute(run)
            finally:
                _ACTIVE_RUN.reset(token)
    except (FileExistsError, BlockingIOError):
        return already
    except Exception:
        # Never expose failed candidates through public diagnostics.
        return dict(verdict="HOLD", reason="CENSUS_ABORTED")
    finally:
        os.close(directory)
