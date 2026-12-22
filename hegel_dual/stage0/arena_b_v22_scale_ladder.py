"""B2_FCC_REGIONAL, DESIGN_ONLY. Abstract selection and invented requests only.

The ladder takes no data or outcome inputs. Only wall measurements vary.
Nothing in this module admits a source, reserves clients or awards study credit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import combinations, product
from time import perf_counter
from types import MappingProxyType

from ..adapters import PairedExecution
from ..core import engine
from .arena_b_v21_repacking import (
    RepackingEnvironment, RepackingProjectionMap, RepackingRequest,
    _authentic, _canonical_graph, _kernel, classify_repacking_bridge, encode_repacking_to_cnf,
    find_minimal_obstruction, generate_synthetic_lrat_proof, solve_synthetic_repacking,
    verify_cnf_unsat_lean435, verify_repacking_assignment, verify_repacking_transition_o1_o5,
    verify_semantic_to_cnf_embedding,
)


@dataclass(frozen=True)
class RegionCandidate:
    region_id: str
    selection_rank: int
    station_ids: frozenset[int]
    boundary_partner_stations: frozenset[int] = frozenset()
    parent_run_ids: frozenset[str] = frozenset()
    profile_ids: frozenset[str] = frozenset()
    seed_ids: frozenset[str] = frozenset()
    derived_request_ids: frozenset[str] = frozenset()
    lineage_resolved: bool = False
    derived_requests_audited: bool = False

    def __post_init__(self):
        if (type(self.region_id) is not str or not self.region_id.strip()
                or type(self.selection_rank) is not int or type(self.lineage_resolved) is not bool
                or type(self.derived_requests_audited) is not bool):
            raise ValueError("invalid region identity, priority or lineage flag")
        for name in ("station_ids", "boundary_partner_stations", "parent_run_ids",
                     "profile_ids", "seed_ids", "derived_request_ids"):
            values = getattr(self, name)
            if not isinstance(values, (set, frozenset)):
                raise ValueError(f"expected a set for {name}")
            if name in ("station_ids", "boundary_partner_stations"):
                if any(type(s) is not int or s < 0 for s in values):
                    raise ValueError("invalid station")
            elif any(type(key) is not str or not key.strip() for key in values):
                raise ValueError("invalid lineage identifier")
            object.__setattr__(self, name, frozenset(values))
        if self.station_ids & self.boundary_partner_stations:
            raise ValueError("a boundary partner must be outside the region")


RegionPair = tuple[str, str]


@dataclass(frozen=True)
class RegionConflictGraph:
    eligible_ids: tuple[str, ...]
    disqualified: frozenset[str]
    conflict_reasons: Mapping[RegionPair, frozenset[str]]

    @property
    def edges(self) -> frozenset[RegionPair]:
        return frozenset(self.conflict_reasons)


@dataclass(frozen=True)
class RegionSelectionResult:
    status: str
    region_ids: tuple[str, ...]
    conflict_check: tuple[RegionPair, ...]
    graph: RegionConflictGraph


def build_region_conflict_graph(candidates: Iterable[RegionCandidate]) -> RegionConflictGraph:
    """Preserve every reason, including one-sided reports and edges of excluded vertices."""
    roster = sorted(candidates, key=lambda c: c.region_id)
    if len({c.region_id for c in roster}) != len(roster):
        raise ValueError("duplicate region ID")
    excluded = frozenset(
        c.region_id for c in roster
        if not (c.station_ids and c.lineage_resolved and c.parent_run_ids and c.profile_ids
                and c.seed_ids and c.derived_requests_audited)
    )
    priority = tuple(c.region_id for c in sorted(roster, key=lambda c: (c.selection_rank, c.region_id))
                     if c.region_id not in excluded)
    edges = {}
    for a, b in combinations(roster, 2):
        overlap = {
            "shared_station": a.station_ids & b.station_ids,
            "cross_boundary_ban": (a.station_ids & b.boundary_partner_stations
                                   or b.station_ids & a.boundary_partner_stations),
            "parent_run": a.parent_run_ids & b.parent_run_ids,
            "profile": a.profile_ids & b.profile_ids,
            "seed": a.seed_ids & b.seed_ids,
            "derived_request": a.derived_request_ids & b.derived_request_ids,
        }
        reasons = frozenset(name for name, shared in overlap.items() if shared)
        if reasons:
            edges[a.region_id, b.region_id] = reasons
    return RegionConflictGraph(priority, excluded, MappingProxyType(edges))


def select_independent_regions(candidates: Iterable[RegionCandidate],
                               required_count: int = 5) -> RegionSelectionResult:
    """First feasible fixed-size tuple in (rank, ID) order, reported in ID order."""
    if type(required_count) is not int or required_count < 1:
        raise ValueError("expected a positive region count")
    graph = build_region_conflict_graph(candidates)
    adjacent = {key: set() for key in graph.eligible_ids}
    for a, b in graph.edges:
        if a in adjacent and b in adjacent:
            adjacent[a].add(b)
            adjacent[b].add(a)

    def search(pool, need):
        if not need:
            return ()
        for i in range(len(pool) - need + 1):
            head = pool[i]
            suffix = search(tuple(k for k in pool[i + 1:] if k not in adjacent[head]), need - 1)
            if suffix is not None:
                return (head, *suffix)
        return None

    chosen = search(graph.eligible_ids, required_count)
    if chosen is None:
        return RegionSelectionResult("STOP_INSUFFICIENT_INDEPENDENT_REGIONS", (), (), graph)
    ids = tuple(sorted(chosen))
    conflicts = tuple(pair for pair in combinations(ids, 2) if pair in graph.conflict_reasons)
    if conflicts:
        raise AssertionError("selected regions conflict")
    return RegionSelectionResult("SELECTED", ids, conflicts, graph)


_TRIO = {"Classical.choice", "Quot.sound", "propext"}
_CHECKER = "Std.Tactic.BVDecide.LRAT.check_sound"
_KERNEL_CAP = 30.0
_SEARCH_CAP = 10_000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _timed(fn, *args, **kwargs):
    start = perf_counter()
    value = fn(*args, **kwargs)
    return value, round(perf_counter() - start, 6)


def _fixture(name, n, k, edges, extra=()):
    stations = tuple(range(1, n + 1))
    channels = tuple(range(1, k + 1))
    domains = dict.fromkeys(stations, channels)
    bans = tuple(((u, c), (v, c)) for u, v in edges for c in channels)
    env = RepackingEnvironment(stations, domains, bans + tuple(extra), "invented")
    req = RepackingRequest(name, name, "synthetic", name, name, stations, domains, (), env.policy_id)
    return req, env


def _part(root, stations):
    ids = tuple(sorted(stations))
    return replace(root, active_stations=ids, active_domains={s: root.active_domains[s] for s in ids},
                   is_proof_aid=True)


def _inherited(root, sub, env):
    if not set(sub.active_stations) < set(root.active_stations) or sub != _part(root, sub.active_stations):
        return False
    parent = encode_repacking_to_cnf(root, env)
    child = encode_repacking_to_cnf(sub, env)
    return child.interference == tuple(e for e in parent.interference
                                       if all(s in sub.active_domains for s, _ in e))


def _denial(encoded, proof, bridge=None):
    report = verify_cnf_unsat_lean435(encoded, proof, timeout=_KERNEL_CAP, bridge=bridge)
    names = {_CHECKER, "cnf_unsat", "semantic_to_cnf", "repacking_unsat"}
    if bridge is not None:
        names.update(("transport", "target_unsat"))
    deps = report.get("theorem_axioms", {})
    _require(report["verified"] and deps.keys() == names and set(deps[_CHECKER]) == _TRIO
             and all(set(xs) <= _TRIO for xs in deps.values()) and set(report["axioms"]) == _TRIO
             and report["cnf_sha256"] == encoded.semantic_digest
             and report["proof_sha256"] == engine.canonical_semantic_hash(proof),
             f"unqualified LRAT replay: {report}")
    return dict(report, transport_id=bridge.bridge_id if bridge else None)


def _identity_bridge(q, env):
    """A second claim for exactly the same question, solely for cache diagnostics."""
    name = q.request_id + "-copy"
    target = replace(q, request_id=name, client_id=name, trajectory_id=name, profile_id=name)
    mapping = RepackingProjectionMap({s: s for s in q.active_stations},
                                     {s: {c: c for c in cs} for s, cs in q.active_domains.items()})
    return classify_repacking_bridge(q, target, env, env, mapping)


def _attempt(pair, bridge, report=None, *, restriction=None):
    """Bind a native replay to its exact claim, optionally lifting a checked denial."""
    claim = bridge.claims[0]
    receipt = None
    if report is not None:
        q, env = bridge.source, bridge.env_source
        native = report["theorem_axioms"]
        negative = "repacking_unsat" in native
        _require(report["verified"] and (negative or "repacking_sat" in native), "unverified source")
        if restriction is not None:
            _require(negative and _inherited(q, restriction, env), "illegal lift to root")
            q = restriction
        _require(report["cnf_sha256"] == encode_repacking_to_cnf(q, env).semantic_digest,
                 "certificate bound to another request")
        status = engine.S.T_MINUS_C0 if negative else engine.S.T_PLUS_CERT
        key = engine.canonical_semantic_hash((claim, report["cnf_sha256"], report["source_sha256"]))
        receipt = engine.VerifierReceipt(key, claim.claim_id, claim.context_id, status, verified=True,
                                         dependencies=(("claim:" + claim.claim_id, claim.claim_version),))
    return pair.commit(engine.ActionTuple("ATTEMPT_CANDIDATE", claim.claim_id),
                       engine.ObservationRecord(receipt=receipt), "synthetic")


def _lean_sat(req, env, encoded, assignment):
    if (not _authentic(encoded) or encoded.request != req or encoded.environment != env
            or not verify_semantic_to_cnf_embedding(req, env, encoded, assignment)):
        return dict(verified=False, reason="INVALID_ENCODING", axioms=[], theorem_axioms={})
    # The proposition quantifies over a *single* assignment for the entire
    # native table. Explicit recursion keeps each declaration axiom-free.
    domains = [(s, list(cs)) for s, cs in encoded.domains]
    rows = "".join(f"  | {s} => {assignment[s]}\n" for s, _ in domains)
    source = f"""prelude
import Init
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000
def domains : List (Nat × List Nat) := {domains}
def bans : List ((Nat × Nat) × (Nat × Nat)) := {list(encoded.interference)}
def answer : Nat → Nat
{rows}  | _ => 0
def inside (a : Nat) : List Nat → Bool
  | [] => false
  | b :: bs => Nat.beq a b || inside a bs
def each {{α : Type}} (p : α → Bool) : List α → Bool
  | [] => true
  | b :: bs => p b && each p bs
theorem repacking_sat : ∃ y : Nat → Nat,
    each (fun r => inside (y r.1) r.2) domains = true ∧
    each (fun e => !(Nat.beq (y e.1.1) e.1.2 && Nat.beq (y e.2.1) e.2.2)) bans = true :=
  ⟨answer, rfl, rfl⟩
"""
    names = ("repacking_sat", "domains", "bans", "answer", "inside", "each")
    report = _kernel(source, names, allowed=frozenset(), timeout=_KERNEL_CAP)
    _require(report["verified"] and report["axioms"] == []
             and report["theorem_axioms"] == dict.fromkeys(names, []), f"unqualified SAT replay: {report}")
    return dict(report, cnf_sha256=encoded.semantic_digest)


def _disjoint_extension(root, env, pieces):
    """Require exact cover, inherited restrictions, no active cut and direct root replay."""
    full = {}
    active = encode_repacking_to_cnf(root, env).interference
    for sub, assignment in pieces:
        ids = set(sub.active_stations)
        if (not _inherited(root, sub, env) or ids.intersection(full)
                or any((u in ids) != (v in ids) for (u, _), (v, _) in active)
                or not verify_repacking_assignment(sub, env, assignment)):
            return None
        full.update(assignment)
    return full if verify_repacking_assignment(root, env, full) else None


def verify_root_protection_laws() -> dict:
    """Check both directions on a triangle with a rider and two disjoint edges."""
    root, env = _fixture("cut", 4, 2, ((1, 2), (1, 3), (2, 3), (3, 4)))
    sub = _part(root, (1, 2, 3))
    _require(_inherited(root, sub, env), "altered restriction")
    denials = []
    for q in (sub, root):
        encoded = encode_repacking_to_cnf(q, env)
        denials.append(_denial(encoded, generate_synthetic_lrat_proof(encoded)))

    def halves(q, e):
        pieces = []
        for stations in ((1, 2), (3, 4)):
            region = _part(q, stations)
            assignment = solve_synthetic_repacking(region, e)
            _require(verify_repacking_assignment(region, e, assignment), "bad regional assignment")
            pieces.append((region, assignment))
        return pieces

    split = halves(root, env)
    joined = _disjoint_extension(root, env, split)
    _require(not verify_repacking_assignment(root, env, split[0][1])
             and not verify_repacking_assignment(root, env, split[0][1] | split[1][1])
             and joined is None, "unsound regional SAT promotion")
    # Replay the absence of an admissible full witness in both engines.
    bridge = _identity_bridge(root, env)
    pair = PairedExecution(bridge.initial_state())
    unknown = _attempt(pair, bridge)
    _require(unknown.verdict == "UNKNOWN" and not pair.state.evidence, "regional SAT settled root")
    lifted = _attempt(pair, bridge, denials[0], restriction=sub)
    direct = _attempt(PairedExecution(bridge.initial_state()), bridge, denials[1])
    _require(lifted.verdict == direct.verdict == engine.S.T_MINUS_C0, "root denial refused")

    feasible, other = _fixture("disjoint", 4, 2, ((1, 2), (3, 4)))
    full = _disjoint_extension(feasible, other, halves(feasible, other))
    cnf = encode_repacking_to_cnf(feasible, other)
    _require(verify_semantic_to_cnf_embedding(feasible, other, cnf, full), "incomplete extension")
    positive = _lean_sat(feasible, other, cnf, full)
    bridge = _identity_bridge(feasible, other)
    settled = _attempt(PairedExecution(bridge.initial_state()), bridge, positive)
    _require(settled.verdict == engine.S.T_PLUS_CERT, "full extension refused")
    return dict(unsat_restriction_refutes_root=lifted.verdict == engine.S.T_MINUS_C0,
                subrequest_axioms=denials[0]["axioms"], root_axioms=denials[1]["axioms"],
                root_unsat_verified=denials[1]["verified"], regional_sat_verified=True,
                regional_sat_root_status=unknown.verdict, boundary_disjoint_extension=full,
                extension_axioms=positive["axioms"], extension_root_status=settled.verdict)


def _invalidation(bridge, report):
    """Exercise paid, cached, then stale reuse on three independent state forks."""
    source, target = bridge.claims
    pair = PairedExecution(bridge.initial_state())
    first = _attempt(pair, bridge, report)
    _require(first.evidence_id, "source verification failed")
    evidence, = pair.state.evidence
    negative = evidence.status == engine.S.T_MINUS_C0
    # The only nonidentity map allowed here must have been replayed with
    # the LRAT source in the very same Lean file.
    if bridge != _identity_bridge(bridge.source, bridge.env_source):
        _require(negative and report["transport_id"] == bridge.bridge_id
                 and {"transport", "target_unsat"} <= report["theorem_axioms"].keys(),
                 "missing native transport")
    receipt = engine.VerifierReceipt(
        bridge.bridge_id, target.claim_id, target.context_id, evidence.status, verified=True,
        dependencies=((first.evidence_id, evidence.version), ("claim:" + source.claim_id, source.claim_version),
                      ("claim:" + target.claim_id, target.claim_version)),
        witness_id=first.evidence_id, translation_checked=True, entailment_checked=True,
        neg_rechecked=negative, direction="TARGET_IMPLIES_SOURCE" if negative else "SOURCE_IMPLIES_TARGET")
    action = engine.ActionTuple("REUSE_WITNESS", target.claim_id, first.evidence_id, bridge.bridge_id)
    obs = engine.ObservationRecord(receipt=receipt)
    paid = pair.commit(action, obs, "paid")
    cached = pair.commit(action, engine.ObservationRecord(), "cached")
    _require(paid.verdict == cached.verdict == evidence.status and (paid.charged, cached.charged) == (2, 1),
             "missing live positive control")
    live, tables = pair.state, pair.flat
    refusals = {}
    for change in ("source_version", "target_version", "revoke_source"):
        if change == "revoke_source":
            pair.state = engine.revoke_dependency(live, first.evidence_id)
            # Flat independently computes the stale closure at its next dispatch.
            pair.flat = replace(tables, revoked=(*tables.revoked, first.evidence_id))
        else:
            changed = source if change == "source_version" else target
            claims = tuple(replace(c, claim_version="changed") if c == changed else c for c in live.claims)
            pair.state = replace(live, claims=claims)
            pair.flat = replace(tables, claims_tbl={c.claim_id: c for c in claims})
        retry = pair.commit(action, obs, change)
        expected = tuple(e if change == "target_version" and e.claim_id == source.claim_id
                         else replace(e, status=engine.S.STALE) for e in live.evidence)
        _require(retry.verdict == "TRANSPORT_REFUSED" and retry.charged == 2 and not retry.evidence_id
                 and not pair.state.cached_maps and not pair.flat.maps_tbl
                 and pair.state.evidence == expected,
                 f"stale use after {change}")
        refusals[change] = retry.verdict
    return refusals


@dataclass
class _Budget:
    limit: int = _SEARCH_CAP
    spent: int = 0

    def debit(self, category, *, detail):
        if self.spent >= self.limit:
            raise TimeoutError("synthetic search budget exhausted")
        self.spent += 1


def _timeout_control(bridge, search):
    budget = _Budget(1)
    try:
        search(budget)
    except TimeoutError:
        pair = PairedExecution(bridge.initial_state())
        event = _attempt(pair, bridge)
        _require(budget.spent == budget.limit and event.verdict == "UNKNOWN" and not event.evidence_id
                 and not pair.state.evidence and not pair.flat.evidence_tbl, "timeout credited")
        return dict(timeout_status=event.verdict, timeout_hard_credit=len(pair.state.evidence),
                    timeout_unsolved_verified=True)
    raise ValueError("tight cap did not bind")


def _tagged(q, env, k):
    """Split every colour in two. Preserve all preimages and forbid one extra colour pair."""
    stations = q.active_stations
    channels = tuple(range(1, 2 * k + 1))
    color = {c: 1 + (c - 1) % k for c in channels}
    domains = dict.fromkeys(stations, channels)
    bans = tuple(((u, x), (v, y)) for u, v in combinations(stations, 2)
                 for x, y in product(channels, repeat=2)
                 if color[x] == color[y]
                 or ((u, v) == (1, stations[-1]) and (color[x], color[y]) == (1, 2))
                 or (v == u + 1 and (x > k) != (y > k)))
    other = RepackingEnvironment(stations, domains, bans, env.policy_id)
    name = q.request_id + "-tagged"
    target = RepackingRequest(name, name, "synthetic", name, name, stations, domains, (), env.policy_id)
    mapping = RepackingProjectionMap({s: s for s in stations}, dict.fromkeys(stations, color))
    return target, other, mapping


def _shape(encoded):
    n = len(encoded.domains)
    k, = {len(cs) for _, cs in encoded.domains}
    m = len({(u, v) for (u, _), (v, _) in encoded.interference})
    return dict(stations=n, channels_per_station=k, edge_count=m, density=m / (n * (n - 1) // 2),
                ban_count=len(encoded.interference), clause_count=len(encoded.clauses))


def _audit(bridge, report, search):
    refusals, seconds = _timed(_invalidation, bridge, report)
    return dict(lean_verified=report["verified"], axioms=report["axioms"],
                theorem_axioms=report["theorem_axioms"], invalidation_sec=seconds,
                invalidation_refused=all(v == "TRANSPORT_REFUSED" for v in refusals.values()),
                invalidations=refusals, **_timeout_control(bridge, search))


def _transition(q, env):
    obstruction = find_minimal_obstruction((), q, env)
    result = verify_repacking_transition_o1_o5(obstruction)
    _require(result["verified"] and obstruction.stations == q.active_stations
             and result["o5_theorem_axioms"] == {"binary": [], "unary": [], "conjunction": []},
             "minimal support or O1–O5 failed")
    return dict(support=obstruction.stations, o5_axioms=result["o5_axioms"],
                o5_theorem_axioms=result["o5_theorem_axioms"], verified=result["verified"])


def _unsat_rung(name, k, riders, tagged, core):
    n = k + 1
    edges = tuple(combinations(range(1, n + 1), 2)) + riders
    q, env = _fixture(name, max(v for _, v in edges), k, edges)
    base, fixed = core
    # Only borrow the support size of a certified, identical induced graph.
    # The full request always gets its own CNF, LRAT and native replay.
    restricted = _part(q, base.active_stations)
    _require((not riders or _inherited(q, restricted, env)) and fixed.policy_id == env.policy_id
             and restricted.active_domains == base.active_domains
             and encode_repacking_to_cnf(restricted, env).interference == fixed.interference,
             "support differs from predeclared clique")
    identity = _identity_bridge(q, env)
    if tagged:
        target, other, mapping = _tagged(q, env, k)

    def canonicalize():
        _canonical_graph(q, env)
        if tagged:
            _canonical_graph(target, other)

    def compare():
        if tagged:
            bridge = classify_repacking_bridge(q, target, env, other, mapping)
        elif riders:
            bridge = classify_repacking_bridge(base, q, fixed, env, _identity_bridge(base, fixed).mapping)
        else:
            bridge = _identity_bridge(q, env)
        kind = bridge.kind  # Force lazy support preparation and baseline search.
        expected = ("STRICT_PROJECTION_TRANSPORT" if tagged else
                    "SYNTACTIC_INCLUSION" if riders else "IDENTICAL_QUERY")
        _require(kind == expected and (not tagged or bridge.witness), f"{name} classification: {kind}")
        return bridge, kind

    _, canonical_sec = _timed(canonicalize)
    (bridge, kind), baseline_sec = _timed(compare)
    budget = _Budget()

    def emit():
        encoded = encode_repacking_to_cnf(q, env)
        target_shape = _shape(encode_repacking_to_cnf(target, other)) if tagged else None
        proof = generate_synthetic_lrat_proof(encoded, prepay=budget.debit)
        return encoded, target_shape, proof

    (cnf, target_shape, proof), emit_sec = _timed(emit)
    report = _denial(cnf, proof, bridge if tagged else None)
    audit = _audit(bridge if tagged else identity, report,
                   lambda cap: generate_synthetic_lrat_proof(cnf, prepay=cap.debit))
    return dict(rung=name, **_shape(cnf), target=target_shape, minimal_support_size=n,
                lrat_steps=report["steps"], lrat_bytes=report["proof_bytes"],
                dpll_propagations=budget.spent, canonicalization_sec=canonical_sec,
                baseline_kind=kind, baseline_check_sec=baseline_sec, encode_emit_sec=emit_sec,
                lean_replay_sec=round(report["wall_seconds"], 6), **audit)


def _sat_search(q, env, budget):
    """Depth-first enumeration with early rejection of already violated bans."""
    previous = {s: {} for s in q.active_stations}
    for a, b in env.interference:
        previous[b[0]].setdefault(b[1], set()).add(a)
    partial = {}

    def visit(i):
        if i == len(q.active_stations):
            return dict(partial)
        s = q.active_stations[i]
        for c in q.active_domains[s]:
            budget.debit("discovery", detail=(s, c))
            if any(partial.get(t) == d for t, d in previous[s].get(c, ())):
                continue
            partial[s] = c
            answer = visit(i + 1)
            if answer is not None:
                return answer
            del partial[s]
        return None

    return visit(0)


def _sat_rung(name, q, env, core):
    def compare():
        # Expose a real negative cache miss, including eligible subsets.
        # The deliberately lossy proposal cannot pull SAT back to the triangle.
        base, fixed = core
        images = {s: {c: 1 + (c - 1) % 2 for c in q.active_domains[s]} for s in base.active_stations}
        proposal = RepackingProjectionMap({s: s for s in images}, images)
        return classify_repacking_bridge(base, q, fixed, env, proposal).kind

    _, canonical_sec = _timed(_canonical_graph, q, env)
    kind, baseline_sec = _timed(compare)
    _require(kind == "INVALID", f"unexpected negative cache result: {kind}")
    budget = _Budget()
    assignment, search_sec = _timed(_sat_search, q, env, budget)
    direct, direct_sec = _timed(verify_repacking_assignment, q, env, assignment)
    cnf, encode_sec = _timed(encode_repacking_to_cnf, q, env)
    embedded, embedding_sec = _timed(verify_semantic_to_cnf_embedding, q, env, cnf, assignment)
    _require(direct and embedded, "invalid SAT witness or translation")
    report = _lean_sat(q, env, cnf, assignment)
    audit = _audit(_identity_bridge(q, env), report, lambda cap: _sat_search(q, env, cap))
    return dict(rung=name, **_shape(cnf), canonicalization_sec=canonical_sec,
                baseline_kind=kind, baseline_check_sec=baseline_sec, search_sec=search_sec,
                search_nodes=budget.spent, direct_verified=direct, direct_verify_sec=direct_sec,
                encode_sec=encode_sec, embedding_verified=embedded, embedding_verify_sec=embedding_sec,
                lean_sat_verify_sec=round(report["wall_seconds"], 6), **audit)


def _feasible_graphs():
    tree = tuple((i, i + 1) for i in range(1, 6))
    grid = (tuple((i, i + 1) for i in range(1, 10) if i != 5)
            + tuple((i, i + 5) for i in range(1, 6)) + ((1, 7),))
    mesh = tuple((u, v) for u, v in combinations(range(1, 15), 2) if v - u <= 3 and (u, v) != (1, 4))
    for name, n, k, edges in (("S1", 6, 3, tree), ("S2", 10, 3, grid), ("S3", 14, 4, mesh)):
        # Break colour symmetry on the horizontal links of the two larger fixtures.
        extra = (((u, 2), (v, 1)) for u, v in edges if n > 6 and v == u + 1)
        yield name, *_fixture(name, n, k, edges, extra)


def _baseline_controls(q, env):
    """Time a positive control for each competing explanation on the same triangle."""
    timings = {}
    for expected, shift, extra, narrow in (
        ("IDENTICAL_QUERY", 0, False, False),
        ("RENAMED_DUPLICATE", 10, False, False),
        ("SYNTACTIC_INCLUSION", 0, True, False),
        ("ELEMENTARY_CONTAINMENT", 0, False, True),
        ("RENAMED_CONTAINMENT", 10, True, False),
    ):
        def classify():
            return classify_repacking_bridge(q, target, env, other, mapping).kind

        domains = {s: tuple(c + shift for c in cs if not (narrow and s == 1 and c == 2))
                   for s, cs in q.active_domains.items()}
        bans = env.interference + ((((1, 1), (2, 2)),) if extra else ())
        edges = tuple(((u, x + shift), (v, y + shift)) for (u, x), (v, y) in bans
                      if x + shift in domains[u] and y + shift in domains[v])
        other = RepackingEnvironment(q.active_stations, domains, edges, env.policy_id)
        target = replace(q, request_id=expected, active_domains=domains)
        mapping = RepackingProjectionMap({s: s for s in domains},
                                         {s: {c: c - shift for c in cs} for s, cs in domains.items()})
        actual, timings[expected] = _timed(classify)
        _require(actual == expected, f"expected {expected}, got {actual}")
    return timings


def run_synthetic_scale_ladder() -> dict:
    """Replay all fixed rungs serially. Fail closed on any missing qualification."""
    start = perf_counter()
    cores = {k: _fixture(f"K{k + 1}", k + 1, k, combinations(range(1, k + 2), 2)) for k in (2, 3)}
    controls = _baseline_controls(*cores[2])
    transitions = {}
    for k, core in cores.items():
        transition, elapsed = _timed(_transition, *core)
        transitions[f"K{k + 1}"] = dict(**transition, transition_sec=elapsed)

    designs = (
        ("U1", 2, (), False),
        ("U2", 3, (), False),
        ("U3", 2, ((3, 4), (4, 5), (5, 6)), False),
        ("U4", 3, ((1, 5), (2, 6), (3, 8), (5, 6), (6, 7), (7, 8)), False),
        ("U5", 3, (), True),
        ("U6", 2, (), True),
    )
    unsat = [_unsat_rung(name, k, riders, tagged, cores[k]) for name, k, riders, tagged in designs]
    sat = [_sat_rung(name, q, env, cores[2]) for name, q, env in _feasible_graphs()]
    return dict(status="DESIGN_ONLY", lean_version="4.35.0", baseline_controls_sec=controls,
                transitions=transitions, unsat=unsat, sat=sat, wall_sec=round(perf_counter() - start, 6))
