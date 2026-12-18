"""M1 K-service replay, edit policies, and the offline small-DAG upper bound.

Only E0 certificates and measured extraction costs are shared inputs. The cold
references never enter the online invalidator, scheduler, verifier or publisher.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import resource
from time import perf_counter

from . import m14_lean_kernel as kernel, m14_oracle as oracle
from .m14_contracts import (
    CertifiedArtifact, ClientRoute, DependencyMetadata,
    PublishedManifest, _canonical_bytes, canonical_topo_order,
)
from .m14_demand_store import DemandStore
from .m14_formal_blanket import _closure, _reverse
from .m14_index_adapter import IndexAdapter
from .m14_m1_lean_runner import (
    _m1_policy, assert_zero_live_dispatch as _offline, build_certified_artifact,
    extract_m1_metadata_batch, verify_decl_k_combined,
)
from .m14_m1_streams import M1DeclSpec, M1StreamSpec


SOUND_K_ARMS = (
    "M3_full_wipe", "F_01_inc_coarse", "Flat-CAS", "F_01_inc_decl_fifo",
    "F_01_inc_decl_priority", "Lazy_demand_only", "G_11_formal",
)
ABLATION_K_ARMS = ("G_11_conservative_reuse", "G_11_no_cas_history", "G_11_no_quarantine")
NEGATIVE_CONTROL_ARMS = ("M0_unchecked_stale",)
ALL_K_ARMS = SOUND_K_ARMS + ABLATION_K_ARMS + NEGATIVE_CONTROL_ARMS
_DEMAND = {"Flat-CAS", "G_11_formal", "Lazy_demand_only", *ABLATION_K_ARMS}
_INDEXED = (_DEMAND - {"Flat-CAS"}) | {"F_01_inc_decl_fifo", "F_01_inc_decl_priority"}
_CACHED = (_INDEXED - {"G_11_conservative_reuse", "G_11_no_cas_history"}) | {"Flat-CAS"}
_PINS_DIGEST = sha256(_canonical_bytes(kernel._PINS)).hexdigest()


@dataclass(frozen=True)
class ColdPreparation:
    stream: M1StreamSpec
    base_artifacts: dict[str, CertifiedArtifact]
    oracle_refs: tuple[PublishedManifest, ...]
    base_verify_sec: float


@dataclass(frozen=True)
class StreamOracleBundle:
    stream: M1StreamSpec
    epoch_meta: tuple[dict[str, DependencyMetadata], ...]
    base_artifacts: dict[str, CertifiedArtifact]
    oracle_refs: tuple[PublishedManifest, ...]
    extract_sec_by_epoch: tuple[float, ...]
    base_verify_sec: float = 0.0
    extract_cpu_by_epoch: tuple[float, ...] = (0., 0., 0.)
    extract_rss_by_epoch: tuple[int, ...] = (0, 0, 0)


@dataclass(frozen=True)
class CellArmResult:
    stream_id: str
    population: str
    scale_m: int
    supporting_decl_count: int
    workspace_decl_count_e2: int
    budget: int | None
    arm: str
    service_class: str
    total_possible_value: float
    delivered_value: float
    normalized_utility_u_tilde: float
    total_ops: int
    demand_ops: int
    completeness_drain_ops: int
    failed_ops: int
    cas_cache_hits: int
    blocked_jobs: int
    unstarted_jobs: int
    quarantined_jobs: int
    blocked_or_skipped_jobs: int
    unsafe_publication_count: int
    finite_oracle_pass: bool
    unlimited_oracle_pass: bool | None
    unlimited_missing_by_epoch: dict[int, int]
    verification_failures: list[tuple[int, str, str]]
    oracle_fault_messages: list[str]
    stage_timings: dict[str, float]
    op_trace: list[tuple[int, int, float, float]]
    fixed_wall_u_tilde: dict[float, float]
    matched_utility_checkpoints: dict[float, dict[str, float]]


def _usage():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
    return cpu, own.ru_maxrss


def _parents(name, forward):
    return canonical_topo_order(_closure(forward[name], forward), forward)


def _extract_epoch(stream, epoch):
    # Wave 1 binds env_digest and the fallback flag to the entire input text.
    # Batch only sibling query sinks with precisely the same authorized cut.
    # Unrelated edits (including an unchanged instance elsewhere in the file)
    # must not enter an independent declaration's environment.
    pool = stream.decls_for_epoch(epoch)
    forward = {n: d.cut for n, d in pool.items()}
    changed = bool(epoch and stream.edits[epoch - 1].header_changed)
    groups = defaultdict(list)
    for n in canonical_topo_order(pool, forward):
        d = pool[n]
        groups[d.header, _parents(n, forward), None if d.is_query_target else n].append(n)
    meta = {}
    for (header, parents, _), names in groups.items():
        source = "\n".join(pool[n].source for n in (*parents, *names))
        meta.update(extract_m1_metadata_batch(
            header, source, tuple(names), header_changed=changed))
    # decls_for_epoch excludes failed clients. Their raw jobs still enter the
    # oracle and the no-quarantine arm, with no fabricated current metadata.
    return meta


def epoch_fallback(bundle: StreamOracleBundle, epoch: int) -> bool:
    if epoch == 0:
        return False
    edit = bundle.stream.edits[epoch - 1]
    current, previous = bundle.epoch_meta[epoch], bundle.epoch_meta[epoch - 1]
    if edit.header_changed or edit.unsupported_effect:
        return True
    for name, decl in edit.changes.items():
        rows = previous if decl is None else current
        if name in rows and rows[name].conservative_fallback_required:
            return True
    return False


def _check(name, pool, parents):
    d = pool[name]
    result = verify_decl_k_combined(
        d.header, "\n".join(pool[p].source for p in parents), d.source, name,
        d.target, d.stored, predecessors=parents, decl_kind=d.decl_kind_hint,
    )
    if result["timed_out"]:
        raise TimeoutError(f"Unknown K validity for {name}")
    return result


def _certificate(name, pool, parents, active, result):
    d = pool[name]
    if not result["ok"]:
        return None
    if not (kernel.workspace_identities_match(
            result["replay"], {p: active[p] for p in parents}, active, pool, d.world_id)
            and kernel.workspace_identities_match(result["source"], {}, active, pool, d.world_id)):
        return None
    return build_certified_artifact(d.world_id, name, d.version, result)


def _freeze(stream):
    """Authorize only the base and explicit replacements, never a passive dependent."""
    start = perf_counter()
    pool = stream.base_decls.copy()
    forward = {n: d.cut for n, d in pool.items()}
    active = {}
    for name in canonical_topo_order(pool, forward):
        parents = _parents(name, forward)
        result = _check(name, pool, parents)
        artifact = _certificate(name, pool, parents, active, result)
        if artifact is None:
            raise RuntimeError(f"E0 verification failed for {stream.stream_id}/{name}: {result['reason']}")
        active[name] = artifact
        pool[name] = replace(pool[name], stored=result["replay"]["stored_term"])
    base_sec = perf_counter() - start
    base = pool.copy()
    edits = []
    for edit in stream.edits:
        changes = edit.changes.copy()
        # Apply the entire raw patch before elaborating any replacement. The
        # oracle needs even the jobs excluded from the source build by quarantine.
        for name, decl in changes.items():
            if decl is None:
                del pool[name]
            else:
                pool[name] = decl
        forward = {n: d.cut for n, d in pool.items()}
        for name in canonical_topo_order(pool, forward):
            if name not in changes:
                continue
            result = _check(name, pool, _parents(name, forward))
            if result["ok"]:
                changes[name] = pool[name] = replace(pool[name], stored=result["replay"]["stored_term"])
            # A failed edit has no authorized replacement. Keep its exact
            # submitted input so that each independent verifier can reject it.
        edits.append(replace(edit, changes=changes))
    return replace(stream, base_decls=base, edits=tuple(edits)), active, base_sec


def freeze_stream_expressions(stream: M1StreamSpec) -> M1StreamSpec:
    """Freeze the Lean Expr of every successfully authorized declaration version."""
    _offline()
    return _freeze(stream)[0]


def _publish(demand, active, budget):
    routes = []
    ids = {n: a.artifact_id for n, a in active.items()}
    for key, use in sorted(demand.uses.items()):
        target = demand.answer_name(use)
        support = {target, *use.dependencies}
        if (support <= active.keys() and active[target].decl_version == use.target_version
                and active[target].expected_type_digest == use.goal_digest
                and all(active[n].world_id == use.world_id for n in support)):
            routes.append(ClientRoute(key, use.query_id, use.goal_digest,
                                      tuple(ids[n] for n in sorted(support))))
    return PublishedManifest(demand.current_epoch, budget, tuple(active.values()), tuple(routes))


def measure_extraction(stream: M1StreamSpec):
    """Time each registered source pool in the current worker environment."""
    _offline()
    metadata, elapsed, cpu, rss = [], [], [], []
    epochs = range(len(stream.edits) + 1)
    for epoch in epochs:
        before = _usage()[0]
        start = perf_counter()
        metadata.append(_extract_epoch(stream, epoch))
        elapsed.append(perf_counter() - start)
        after, peak = _usage()
        cpu.append(after - before)
        rss.append(peak)
    return tuple(metadata), tuple(elapsed), tuple(cpu), tuple(rss)


def prepare_cold_oracle(
    stream: M1StreamSpec, *, oracle_executor=None,
) -> ColdPreparation:
    """Phase 0a. Freeze once, then replay the resulting worlds independently."""
    _offline()
    stream, active, base_sec = _freeze(stream)
    epochs = range(len(stream.edits) + 1)
    # An optional process pool lets a single large layout run independent
    # cold worlds concurrently. The campaign parallelizes by layout instead.
    cold = ([oracle_executor.submit(oracle.reference_k, *stream.oracle_inputs(i)) for i in epochs]
            if oracle_executor else [])
    refs = (tuple(f.result() for f in cold) if cold else
            tuple(oracle.reference_k(*stream.oracle_inputs(i)) for i in epochs))
    oracle.audit_unlimited_drain(
        _publish(DemandStore(stream.queries, stream.client_uses), active, None), refs[0])
    return ColdPreparation(stream, active, refs, base_sec)


def with_extraction(cold: ColdPreparation) -> StreamOracleBundle:
    """Phase 0b. Call only after all cold verification has completed."""
    metadata, elapsed, cpu, rss = measure_extraction(cold.stream)
    return StreamOracleBundle(cold.stream, metadata, cold.base_artifacts, cold.oracle_refs,
                              elapsed, cold.base_verify_sec, cpu, rss)


def build_stream_oracle_bundle(
    stream: M1StreamSpec, *, oracle_executor=None,
) -> StreamOracleBundle:
    """Standalone preparation for a single layout."""
    return with_extraction(prepare_cold_oracle(stream, oracle_executor=oracle_executor))


def _exact_helper_sets(routes, ancestors, free, budget, carry=()):
    """Enumerate unions of closed prerequisite cuts, charging each helper once.

    In a minimum-work optimum each verified helper supports either a selected
    leaf this epoch or an E2 prerequisite carried from E1. Removing all other
    work preserves feasibility. Thus unions of just these cuts suffice, even
    when an E1 choice pays off only as partial progress towards an E2 route.
    """
    cuts = {ancestors[leaf] - free for _, leaf in routes}
    cuts.update((ancestors[n] | {n}) - free for n in carry)
    states = {frozenset()}
    for cut in cuts:
        states |= {s | cut for s in states if len(s | cut) <= budget}
    for state in sorted(states, key=lambda s: (len(s), sorted(s))):
        available = free | state
        leaves = {q: leaf for q, leaf in routes if ancestors[leaf] <= available}
        yield state, leaves


def _pack_exact_leaves(queries, first, second, cap1, cap2):
    """Exact unit-cost bipartite matching for the two remaining op budgets.

    A query can use one slot in E1, E2, or either. Hall's conditions reduce to
    the two exclusive counts and the combined count fitting their capacities.
    Matchable query sets form a transversal matroid, so descending-value greedy
    with this exact independence test maximizes value. Defer flexible slot
    assignments until the end so no early assignment blocks a later query.
    """
    left, right, flexible = [], [], []
    for q in queries:
        if len(left) + len(right) + len(flexible) == cap1 + cap2:
            break
        if q in first and q in second:
            flexible.append(q)
        elif q in first and len(left) < cap1:
            left.append(q)
        elif q in second and len(right) < cap2:
            right.append(q)
    split = cap1 - len(left)
    return left + flexible[:split], right + flexible[split:]


def solve_exact_small_dag(bundle: StreamOracleBundle, budget: int) -> dict:
    """Optimize both epochs jointly on the registered M=16 sink-leaf DAGs."""
    _offline()
    stream = bundle.stream
    if stream.scale_m != 16 or type(budget) is not int or budget < 0 or len(stream.edits) != 2:
        raise ValueError("Exact_small_DAG_ref requires M=16 and a finite two-epoch budget")
    queries = {q.query_id: q for q in stream.queries}
    answers = {u.route_id: u.answer_decl or queries[u.query_id].target_decl
               for u in stream.client_uses}
    leaves = set(answers.values())
    if len(leaves) != len(answers) or any(q.target_decl not in leaves for q in stream.queries):
        raise ValueError("Exact leaf packing requires distinct route targets")

    pools = [stream.decls_for_epoch(i) for i in range(3)]
    valid = [{a.decl_name: a for a in ref.artifacts} for ref in bundle.oracle_refs]
    ancestors, routes = [], []
    for epoch, ref in enumerate(bundle.oracle_refs):
        graph = {n: pools[epoch][n].cut for n in valid[epoch]}
        if any(leaves.intersection(d.cut) for d in pools[epoch].values()):
            raise ValueError("Exact leaf packing requires query targets to be sinks")
        needs = {}
        for n in canonical_topo_order(graph, graph):
            needs[n] = frozenset(graph[n]).union(*(needs[p] for p in graph[n]))
        ancestors.append(needs)
        routes.append({(r.query_id, answers[r.route_id]) for r in ref.routes})
        for use in stream.client_uses:
            leaf = answers[use.route_id]
            if leaf in needs and not needs[leaf].issuperset(use.dependencies):
                raise ValueError("Route requires support outside the answer's cut")

    def reusable(src, dst):
        if epoch_fallback(bundle, dst):
            return set()
        # Adjacent unchanged cuts stay active. Historical E0 -> E2 restores
        # additionally require the same metadata under the arm's CAS key.
        stable = set()
        for n, cut in ancestors[dst].items():
            if (n in valid[src] and pools[src][n] == pools[dst][n]
                    and valid[src][n] == valid[dst][n] and cut <= stable
                    and (dst == src + 1 or bundle.epoch_meta[src][n] == bundle.epoch_meta[dst][n])):
                stable.add(n)
        return stable

    free1 = reusable(0, 1)
    initial_pending = len(pools[1].keys() - free1)
    survives = reusable(1, 2)
    free2 = reusable(0, 2) | (survives & free1)
    t1, t2 = (edit.epoch_time for edit in stream.edits)
    second = {(q, n) for q, n in routes[2]
              if queries[q].release_time <= t2 <= queries[q].deadline_time}
    first = {(q, n) for q, n in routes[1]
             if queries[q].release_time <= t1 <= queries[q].deadline_time
             or (n in survives and (q, n) in second)}
    paid = {q for q, n in first if n in free1} | {q for q, n in second if n in free2}
    r1 = sorted((q, n) for q, n in first if q not in paid)
    r2 = sorted((q, n) for q, n in second if q not in paid)
    carry = {p for _, n in r2 for p in ancestors[2][n]} & (survives - free2)
    order = sorted(queries.keys() - paid, key=lambda q: (-queries[q].value, q))

    best = -1
    for h1, a1 in _exact_helper_sets(r1, ancestors[1], free1, budget, carry):
        available = free2 | (h1 & survives)
        for h2, a2 in _exact_helper_sets(r2, ancestors[2], available, budget):
            l1, l2 = _pack_exact_leaves(order, a1, a2, budget - len(h1), budget - len(h2))
            delivered = paid.union(l1, l2)
            value = sum(queries[q].value for q in delivered)
            if value > best:
                best = value
                winners = sorted(delivered)
                schedule = {
                    "E1": canonical_topo_order(h1 | {a1[q] for q in l1}, ancestors[1]),
                    "E2": canonical_topo_order(h2 | {a2[q] for q in l2}, ancestors[2]),
                }
    total = sum(q.value for q in stream.queries)
    return dict(stream_id=stream.stream_id, population=stream.population, scale_m=stream.scale_m,
                budget=budget, arm="Exact_small_DAG_ref", optimal_value=best,
                initial_e1_pending_count=initial_pending, in_strict_v20_subset=initial_pending <= 20,
                total_possible_value=total, exact_u_tilde=best / total,
                normalized_utility_u_tilde=best / total, schedule=schedule,
                delivered_query_ids=winners)


def cas_key(decl: M1DeclSpec, meta: DependencyMetadata, parents, active) -> str:
    """Parents are the full authorized cut, in canonical topological order."""
    return sha256(_canonical_bytes((
        _PINS_DIGEST, decl.decl_name, decl.version, meta.digest, decl.header,
        decl.target, decl.stored, decl.source, tuple((p, active[p].artifact_id) for p in parents),
    ))).hexdigest()


def _flat_scan(pool, metadata, header_changed=False):
    """Visit each vertex and edge once, using only forward links."""
    hashes = {}
    effects = set()

    def visit(n):
        if n not in hashes:
            d = pool[n]
            parents = tuple((p, visit(p)) for p in d.cut)
            meta = metadata[n]
            if header_changed:
                # The header event forces a wipe now. Seed the next comparison
                # with the steady state of this same cut: a one-epoch flag
                # clearing is not a new edit. The import text remains pinned.
                if any(p in effects for p in d.cut):
                    effects.add(n)
                else:
                    meta = _m1_policy(meta, d.header, d.source, False)
                    if meta.conservative_fallback_required:
                        effects.add(n)
            hashes[n] = sha256(_canonical_bytes((
                _PINS_DIGEST, n, d.version, d.header, meta.digest, d.source, d.target,
                d.stored, parents,
            ))).hexdigest()
        return hashes[n]

    for name in pool:
        visit(name)
    return hashes


def _index_edges(index, forward, meta, changed):
    # The adapter maintains immutable input generations. Its numerical queue
    # never certifies K terms. Scheduling below is over ready declarations.
    ids = {n: meta[n].digest if n in meta else "unelaborated:" + n for n in forward}
    index.refresh({n: {p: ids[p] for p in (n, *parents)}
                   for n, parents in forward.items()}, changed)
    return _reverse({n: {p for p, _ in rec.inputs if p != n}
                     for n, rec in index.records.items()})


def _module_impact(stream, old, new, changed):
    touched = {pool[n].module for n in changed for pool in (old, new) if n in pool}
    affected = _closure(touched, _reverse(stream.module_imports))
    return {n for n, d in old.items() if d.module in affected}


def _epoch_pool(stream, epoch, arm):
    if arm not in ("M0_unchecked_stale", "G_11_no_quarantine"):
        return stream.decls_for_epoch(epoch)
    pool = stream.base_decls.copy()
    for edit in stream.edits[:epoch]:
        for n, d in edit.changes.items():
            if d is None:
                pool.pop(n)
            else:
                pool[n] = d
    return pool


def _route_requirements(demand, pool, forward):
    routes = defaultdict(list)
    for use in demand.uses.values():
        target = demand.answer_name(use)
        if target in pool and pool[target].version == use.target_version:
            needs = _closure([target, *use.dependencies], forward)
            if needs <= pool.keys():
                routes[use.query_id].append(needs)
    return routes


def _demand_choice(demand, routes, active, ready, failed, now, remaining, proactive):
    """One common Tier 1. A query's alternative proofs never multiply its value."""
    current, carry = {}, {}
    future = defaultdict(float)
    for qid, options in routes.items():
        q = demand.schedule[qid]
        if (qid in demand.deliveries or now > q.deadline_time
                or (q.release_time > now and not proactive)
                or any(route <= active.keys() for route in options)):
            continue
        best = {}
        for route in options:
            if route & failed:
                continue
            cost = len(route - active.keys())
            for n in route & ready:
                best[n] = min(best.get(n, cost), cost)
        for n, cost in best.items():
            score = q.value / cost
            if q.release_time > now:
                future[n] += score
                continue
            if remaining is None or cost <= remaining:
                tier = current
            elif q.deadline_time > now:
                tier = carry
            else:
                continue
            rank = (-score * (1.5 if q.deadline_time == now else 1.), cost, n)
            if n not in tier or rank < tier[n]:
                tier[n] = rank
    if current or carry:
        return min((current or carry).values())[-1]
    if future:
        return min(future, key=lambda n: (-future[n], n))
    return None


def _structural_order(forward, reverse, prioritize):
    layers, order = {}, {}
    for n in canonical_topo_order(forward, forward):
        layers[n] = 1 + max((layers[p] for p in forward[n]), default=-1)
        gain = len(_closure([n], reverse)) if prioritize else 0
        order[n] = (layers[n], -gain, n)
    return order


class _Cell:
    """All mutable state is confined to one (layout, budget, arm)."""

    def __init__(self, bundle, arm, budget):
        start = perf_counter()
        self.bundle, self.arm, self.budget = bundle, arm, budget
        stream = self.stream = bundle.stream
        self.demand = DemandStore(stream.queries, stream.client_uses)
        self.pool = stream.base_decls.copy()
        self.active = bundle.base_artifacts.copy()
        forward = {n: d.cut for n, d in self.pool.items()}
        meta = bundle.epoch_meta[0]
        self.index = IndexAdapter() if arm in _INDEXED else None
        if self.index:
            self.reverse = _index_edges(self.index, forward, meta, ())
        if arm == "Flat-CAS":
            self.hashes = _flat_scan(self.pool, meta)
        self.cache = {}
        if arm in _CACHED:
            for n, d in self.pool.items():
                self.cache[cas_key(d, meta[n], _parents(n, forward), self.active)] = self.active[n]

        self.possible = float(sum(q.value for q in stream.queries))
        self.value = 0.
        self.ops = self.drain = self.hits = 0
        self.blocked = self.unstarted = self.quarantined = 0
        self.failures = []
        self.trace = []
        self.publications = []
        self.timing = dict.fromkeys(("extract_sec", "index_build_sec", "invalidate_or_scan_sec",
                                     "schedule_sec", "lean_verify_sec", "in_memory_publish_sec",
                                     "lean_cpu_sec"), 0.)
        self.timing["lean_peak_rss_kb"] = 0
        self.timing["preprocess_sec"] = (bundle.extract_sec_by_epoch[0] + bundle.base_verify_sec
                                         + (perf_counter() - start))

    def _elapsed(self):
        return perf_counter() - self.start + self.timing["extract_sec"]

    def _publish_and_deliver(self, edit):
        start = perf_counter()
        manifest = _publish(self.demand, self.active, self.budget)
        self.publications.append(manifest)
        now = edit.epoch_time
        for q in self.stream.queries:
            if q.query_id not in self.demand.deliveries and q.release_time <= now <= q.deadline_time:
                self.value += self.demand.deliver(q.query_id, now, manifest)
        u = self.value / self.possible if self.possible else 0.
        self.trace.append((self.ops, edit.epoch_index, self._elapsed(), u))
        self.timing["in_memory_publish_sec"] += perf_counter() - start

    def _edit(self, edit, fallback):
        start = perf_counter()
        i = edit.epoch_index
        old, self.pool = self.pool, _epoch_pool(self.stream, i, self.arm)
        meta = self.bundle.epoch_meta[i]
        forward = {n: d.cut for n, d in self.pool.items()}
        self.demand.sync_epoch(i)
        changed = {n for n in edit.changes if old.get(n) != self.pool.get(n)}
        changed.update(old.keys() - self.pool.keys())
        if self.index:
            new_reverse = _index_edges(self.index, forward, meta, changed)
        self.timing["index_build_sec"] += perf_counter() - start

        start = perf_counter()
        if self.arm in NEGATIVE_CONTROL_ARMS:
            # Deliberately unsound. Even an unelaborable quarantined job
            # keeps its previously recorded type and stale positive.
            previous = self.bundle.epoch_meta[i - 1]
            impacted = {n for n in self.active if n not in self.pool or
                        (n in meta and n in previous and
                         meta[n].type_digest != previous[n].type_digest)}
        elif self.arm == "Flat-CAS":
            current = _flat_scan(self.pool, meta, edit.header_changed)
            impacted = {n for n in self.active if current.get(n) != self.hashes.get(n)}
            self.hashes = current
        elif self.arm == "M3_full_wipe" or fallback:
            impacted = set(self.active)
        elif self.arm == "F_01_inc_coarse":
            impacted = _module_impact(self.stream, old, self.pool, changed)
        else:
            impacted = _closure(changed, self.reverse, new_reverse)
            if self.arm == "G_11_conservative_reuse":
                impacted.update(_module_impact(self.stream, old, self.pool, changed))
        if self.index:
            self.reverse = new_reverse
        if fallback and self.arm not in NEGATIVE_CONTROL_ARMS:
            self.active.clear()
        else:
            for n in impacted:
                self.active.pop(n, None)
        self.timing["invalidate_or_scan_sec"] += perf_counter() - start
        return forward

    def _run_epoch(self, edit):
        i = edit.epoch_index
        self.timing["extract_sec"] += self.bundle.extract_sec_by_epoch[i]
        meta = self.bundle.epoch_meta[i]
        fallback = epoch_fallback(self.bundle, i)
        forward = self._edit(edit, fallback)
        self._publish_and_deliver(edit)  # retained routes can pay at zero ops

        start = perf_counter()
        if self.arm in _DEMAND:
            routes = _route_requirements(self.demand, self.pool, forward)
        else:
            order = _structural_order(forward, getattr(self, "reverse", {}),
                                      self.arm == "F_01_inc_decl_priority")
        pending = self.pool.keys() - self.active.keys()
        failed, keys = set(), {}
        used = 0
        while pending:
            ready = {n for n in pending if all(p in self.active for p in forward[n])}
            remaining = None if self.budget is None else self.budget - used
            hit = None
            if self.arm in _CACHED and not fallback:
                # Zero-cost restoration remains legal on the budget boundary.
                for n in sorted(ready):
                    if n not in meta:
                        continue
                    if n not in keys:
                        keys[n] = cas_key(self.pool[n], meta[n], _parents(n, forward), self.active)
                    if keys[n] in self.cache:
                        hit = n
                        break
            drain = False
            if hit:
                name = hit
            elif not ready or remaining == 0:
                break
            elif self.arm in _DEMAND:
                name = _demand_choice(self.demand, routes, self.active, ready, failed,
                                      edit.epoch_time, remaining, self.arm != "Lazy_demand_only")
                if name is None:
                    if remaining is not None:
                        break
                    name, drain = min(ready), True
            else:
                name = min(ready, key=order.get)

            pending.remove(name)
            if hit:
                self.active[name] = self.cache[keys[name]]
                self.hits += 1
            else:
                parents = _parents(name, forward)
                self.timing["schedule_sec"] += perf_counter() - start
                start = perf_counter()
                result = _check(name, self.pool, parents)
                artifact = _certificate(name, self.pool, parents, self.active, result)
                self.timing["lean_cpu_sec"] += result["cpu_sec"]
                self.timing["lean_peak_rss_kb"] = max(
                    self.timing["lean_peak_rss_kb"], result["peak_rss_kb"])
                self.timing["lean_verify_sec"] += perf_counter() - start
                start = perf_counter()
                used += 1
                self.ops += 1
                self.drain += int(drain)
                if artifact is None:
                    failed.add(name)
                    reason = result["reason"] if not result["ok"] else "workspace_mismatch"
                    self.failures.append((i, name, reason))
                else:
                    self.active[name] = artifact
                    if self.arm in _CACHED and i == 1 and name in meta:
                        key = keys.get(name) or cas_key(self.pool[name], meta[name], parents, self.active)
                        self.cache[key] = artifact
            self.timing["schedule_sec"] += perf_counter() - start
            self._publish_and_deliver(edit)
            start = perf_counter()
        # Count each job once at this epoch's publication boundary. Jobs with
        # missing prerequisites are blocked, ready but unattempted jobs unstarted.
        blocked = sum(any(p not in self.active for p in forward[n]) for n in pending)
        self.blocked += blocked
        self.unstarted += len(pending) - blocked
        self.quarantined += len(set(edit.quarantined_decls) - self.pool.keys())
        self.timing["schedule_sec"] += perf_counter() - start

    def run(self):
        before = _usage()[0]
        self.start = perf_counter()
        for edit in self.stream.edits:
            self._run_epoch(edit)
        self.timing["total_e2e_sec"] = self._elapsed()
        self.timing["journal_sec"] = self.timing["in_memory_publish_sec"]
        cpu, peak = _usage()
        self.timing["cpu_sec"] = cpu - before + sum(self.bundle.extract_cpu_by_epoch[1:])
        self.timing["peak_rss_kb"] = peak

        # Stop timing before auditing even the first publication.
        faults = []
        for published in self.publications:
            try:
                oracle.audit_finite_budget(published, self.bundle.oracle_refs[published.epoch])
            except oracle.PublicationFault as exc:
                faults.append(f"E{published.epoch} PublicationFault: {exc}")
        unsafe = len(faults)
        parity = None
        missing = {}
        if self.budget is None:
            final = {p.epoch: p for p in self.publications}
            parity = True
            for edit in self.stream.edits:
                i = edit.epoch_index
                ref = self.bundle.oracle_refs[i]
                missing[i] = len({a.decl_name for a in ref.artifacts}
                                 - {a.decl_name for a in final[i].artifacts})
                try:
                    oracle.audit_unlimited_drain(final[i], ref)
                except oracle.PublicationFault as exc:
                    faults.append(f"E{i} Unlimited PublicationFault: {exc}")
                    parity = False

        fixed = {t: max((u for _, _, sec, u in self.trace if sec <= t), default=0.)
                 for t in (2., 4., 8., 16.)}
        # Per-arm fractions of attained utility. Paired inference recomputes
        # first crossings at fractions of the lower of the two endpoints.
        endpoint = self.trace[-1][-1]
        checkpoints = {}
        for op, _, sec, u in self.trace:
            for fraction in (.5, .75, 1.):
                if endpoint > 0 and u >= fraction * endpoint - 1e-12:
                    checkpoints.setdefault(fraction, dict(ops=op, e2e_sec=sec))
        stream = self.stream
        return CellArmResult(
            stream.stream_id, stream.population, stream.scale_m, stream.supporting_decl_count,
            len(self.pool), self.budget, self.arm,
            "negative_control" if self.arm in NEGATIVE_CONTROL_ARMS else "K",
            self.possible, self.value, endpoint, self.ops, self.ops - self.drain,
            self.drain, len(self.failures), self.hits, self.blocked, self.unstarted,
            self.quarantined, self.blocked + self.unstarted + self.quarantined,
            unsafe, not unsafe, parity, missing, self.failures, faults, self.timing,
            self.trace, fixed, checkpoints,
        )


def run_cell_arm(bundle: StreamOracleBundle, arm: str, budget: int | None) -> CellArmResult:
    """Run one isolated policy. A finite budget resets at each edit."""
    _offline()
    if arm not in ALL_K_ARMS:
        raise ValueError(f"Unknown M1 K arm {arm!r}")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("Expected a nonnegative per-epoch budget or None")
    return _Cell(bundle, arm, budget).run()
