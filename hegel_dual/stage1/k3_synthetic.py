"""Paired two-round acquisition on four invented source lineages.

The evaluator checks the common first block once, then replays its price
tape and observations into independent engine pairs. Only the evaluator
constructs unseen requests and scores deployed policies.
"""

import json
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from typing import Callable

from ..adapters import PairedExecution
from ..controls.flat_exact import flat_revoke_dependency, flat_select_action
from ..core.engine import negative_frontier, revoke_dependency
from ..core.schema import (
    ActionTuple, CheckedLink, CoreState, EvidenceStatus as S, ObservationRecord, VerifierReceipt,
    TraceEvent, VisibleFeatures, canonical_json, canonical_semantic_hash as digest,
)
from ..policy.policies import P000, mask_training_view
from ..stage0 import arena_a_v2_models as a
from ..stage0 import arena_b_v21_repacking as b
from .accounting import (
    COST_CATEGORIES, BudgetExceededError, DeployableDescendantPolicy, PartitionGuard,
    WorkLedger, WorkReceipt,
)
from .k1_synthetic import affine_bridge, paid_commit
from .k2_synthetic import verify_conflict_transition, verify_hinge_transition

K3_ARMS = (
    "hegel_dual_full", "exact_solver_containment_cache", "local_only",
    "flat_exact", "flat_strong", "open_loop", "replay_only_dream_rsi",
    "capability_routing_trinity", "one_shot_refit_same_pool",
    "masked_recursion", "value_withheld_probes",
)
_FULL, _SOLVER, _LOCAL, _FLAT, _STRONG, _OPEN, _REPLAY, _ROUTE, _REFIT, _MASK, _HIDE = K3_ARMS
K3_BUDGET = 80
_Q0, _UPDATE, _Q1, _FIT = range(4)  # indices in a common online event clock


@dataclass(frozen=True)
class Probe:
    idx: int
    query_id: str
    value: tuple[Fraction, ...] | None


@dataclass(frozen=True)
class Decision:
    idx: int
    reads: tuple[int, ...]
    summary: str
    policy: DeployableDescendantPolicy


@dataclass(frozen=True)
class K3ArmReport:
    budget: int
    receipts: tuple[WorkReceipt, ...]
    queries: tuple[Probe, Probe]
    decisions: tuple[Decision, ...]
    transition: tuple[bool, ...]
    link_id: str | None
    engine_trace: tuple[TraceEvent, ...]
    client_utilities: tuple[Fraction, ...]

    @property
    def engine_trace_sha256(self):
        return digest(self.engine_trace)

    @property
    def spent(self):
        return self.receipts[-1].cumulative

    @property
    def breakdown(self):
        return {k: sum(r.units for r in self.receipts if r.category == k) for k in COST_CATEGORIES}

    @property
    def policy(self):
        return self.decisions[-1].policy

    @property
    def utility(self):
        return sum(self.client_utilities) / len(self.client_utilities)

    @property
    def accuracy(self):
        target = 0 if self.policy.arena == "A" else 1
        return Fraction(self.client_utilities.count(target), len(self.client_utilities))


@dataclass(frozen=True)
class CausalAttributionTrace:
    first_differing_query_idx: int
    query_id: str
    observed_value: tuple[Fraction, ...]
    first_decision_reading_idx: int
    decision_summary: str
    unseen_client_outcome_delta: Fraction
    causal_chain_verified: bool


@dataclass(frozen=True)
class K3GroupReport:
    arena: str
    group_id: str
    partitions: PartitionGuard
    arms: dict[str, K3ArmReport]
    trace: CausalAttributionTrace


@dataclass(frozen=True)
class K3SyntheticReport:
    groups: tuple[K3GroupReport, ...]
    online_bytes: bytes
    phase2_trace_sealed: str
    offline_credits: tuple[bool, ...]


@dataclass(frozen=True)
class _Trial:
    arena: str
    index: int

    @property
    def name(self):
        return f"synthetic/{self.arena}/{self.index}"

    @property
    def source(self):
        return f"{self.name}/source"

    @property
    def menu(self):
        return (f"{self.name}/routine", f"{self.name}/extension")

    @property
    def clients(self):
        return tuple(f"{self.name}/unseen/{i}" for i in range(3))

    def partition(self):
        adaptive = {self.source, self.source + "/peer", *self.menu}
        if self.arena == "A":
            adaptive.update(f"{self.source}/{i}" for i in range(3))
        return PartitionGuard({self.name + "/witness"}, {self.name + "/confirm"},
                              adaptive, self.clients)


@dataclass(frozen=True)
class _Discovery:
    initial: CoreState
    value: tuple[Fraction, ...]
    source: VerifierReceipt
    transition: tuple[bool, ...]
    history: tuple[tuple[int, bool], ...]
    transport: Callable
    solve: Callable
    prices: tuple[WorkReceipt, ...]


def _current(index, x, loaded):
    # A load change alters the post-knee slope. Instrument gain is public.
    offset, slope, free, load = ((1, 2, 1, 3), (3, 4, -1, -4))[index]
    return Fraction(offset + slope * x + (load if loaded else free) * max(0, x - 1))


def _cycle_bridge(trial):
    n = 3 + 2 * trial.index
    stations = tuple(range(n))
    edges = tuple((u, (u + 1) % n) for u in stations)

    def graph(name, second, restricted):
        domains = {s: (1,) if restricted and s == 0 else (1, second) for s in stations}
        bans = tuple(((u, c), (v, c)) for u, v in edges
                     for c in domains[u] if c in domains[v])
        env = b.RepackingEnvironment(stations, domains, bans, trial.name)
        q = b.RepackingRequest(name, name, trial.name, name, name, stations, domains, (), trial.name)
        return q, env

    src, left = graph(trial.source, 2, False)
    dst, right = graph(trial.source + "/peer", 3, True)
    project = b.RepackingProjectionMap(
        {s: s for s in stations},
        {s: {c: 1 if c == 1 else 2 for c in cs} for s, cs in dst.active_domains.items()})
    return b.classify_repacking_bridge(src, dst, left, right, project)


def _containment(core, env, target, other):
    """SATFC-style UNSAT lookup on a checked core, with surviving bans."""
    domains = target.active_domains
    if core.policy_id != target.policy_id or not all(
            s in domains and set(domains[s]) <= set(cs) for s, cs in core.active_domains.items()):
        return False
    for (u, x), (v, y) in env.interference:
        if (u in core.active_domains and v in core.active_domains
                and x in domains[u] and y in domains[v]
                and ((u, x), (v, y)) not in other.interference):
            return False
    return True


def _physical_source(trial, guard, ledger):
    ledger.charge("discovery", detail="bind pooled demand and source voltage grid")
    grid = (0, 1, 2)
    for x in grid:
        guard.require_adaptive(f"{trial.source}/{x}")
    ys = tuple(_current(trial.index, x, False) for x in grid)
    mapping, rows, initial = affine_bridge(trial.source, ys)
    ledger.charge("verification", detail="strict affine design and hinge O1-O5")
    if not a.verify_design_separation(mapping, grid)["verified"]:
        raise ValueError("invalid affine map")
    proof = verify_hinge_transition(grid, 1)
    ledger.charge("minimization", detail="exact affine contradiction support")
    cert = a.find_farkas_certificate(mapping.source, rows)
    ledger.charge("indexing", detail="index Farkas rows")
    index = {row.row_id: row for row in rows}
    ledger.charge("verification", detail="verify source and deletion fits")
    receipt = a.source_model_refutation(mapping.source, cert, index, initial.contexts[0].digest)
    # Each child of the failed affine search is a two-point refit.
    history = ((1, receipt is None),) + tuple(
        (0, a.find_farkas_certificate(mapping.source, pair) is None)
        for pair in combinations(rows, 2))

    def transport(state, witness):
        return a.target_model_exclusion(mapping, state, witness, cert, index)

    def solve(work):
        work.charge("indexing", detail="affine minimal-core inequality cache")
        left, bounds = a.reconstruct_linear_system(mapping.source, rows)
        right, limits = a.reconstruct_linear_system(mapping.target, rows)
        if set(zip(left, bounds, strict=True)) <= set(zip(right, limits, strict=True)):
            return True
        work.charge("discovery", detail="direct pooled feasibility")
        witness = a.find_farkas_certificate(mapping.target, rows)
        work.charge("verification", detail="direct Farkas replay")
        return a.verify_farkas_certificate(mapping.target, witness, index)["verified"]

    return initial, ys, receipt, proof, history, transport, solve


def _station_source(trial, ledger):
    ledger.charge("discovery", detail="bind independent odd cycle and projected demand")
    bridge = _cycle_bridge(trial)
    if not bridge.primary_credit:
        raise ValueError("unqualified cycle projection")
    q, env = bridge.source, bridge.env_source
    obstruction, proof = verify_conflict_transition(q, env, ledger)
    ledger.charge("indexing", detail="index verified minimal conflict")
    ledger.charge("compilation", detail="authenticated repacking CNF")
    encoded = b.encode_repacking_to_cnf(q, env)
    ledger.charge("verification", detail="Lean source refutation")
    receipt = b.repacking_source_refutation(q, env, encoded, obstruction.actions, env.semantic_digest)
    history = tuple((int(p.stations == q.active_stations), isinstance(p.answer, dict))
                    for p in obstruction.probes)

    def transport(state, witness):
        return b.repacking_target_exclusion(bridge, state, witness, encoded, obstruction.actions)

    def solve(work):
        work.charge("indexing", detail="SATFC minimal-core containment lookup")
        target, other = bridge.target, bridge.env_target
        if _containment(q, env, target, other):
            return True
        work.charge("discovery", detail="exact search on cache miss")
        result = b.solve_synthetic_repacking(target, other)
        work.charge("verification", detail="verify independent solver proof")
        if isinstance(result, dict):
            if not b.verify_repacking_assignment(target, other, result):
                raise ValueError("invalid solver assignment")
            return False
        work.charge("compilation", detail="solver CNF")
        if not b.verify_cnf_unsat_lean435(b.encode_repacking_to_cnf(target, other), result)["verified"]:
            raise ValueError("uncertified solver denial")
        return True

    return (bridge.initial_state(), tuple(map(Fraction, obstruction.stations)), receipt,
            proof, history, transport, solve)


def _discover(trial, guard, budget):
    guard.require_adaptive(trial.source)
    guard.require_adaptive(trial.source + "/peer")
    work = WorkLedger(budget)
    work.charge("probe", 2, detail="source block")
    result = (_physical_source(trial, guard, work) if trial.arena == "A"
              else _station_source(trial, work))
    initial, values, source, proof, history, transport, solve = result
    checks = tuple(proof[f"O{i}"] for i in range(1, 6))
    if source is None or not proof["verified"] or not all(checks):
        raise ValueError("unqualified discovery")
    return _Discovery(initial, values, source, checks, history, transport, solve, work.receipts)


def _path_request(trial, name, length, forced, leaves=0):
    """A two-channel path with optional side branches and one asymmetric end.

    One additional terminal ban breaks the colour symmetry. Its consequence
    at the first station depends on the parity of the entire path.
    """
    stations = tuple(range(length + leaves))
    channels = (1, 2 + trial.index)
    domains = dict.fromkeys(stations, channels)
    links = [(j, j + 1) for j in range(length - 1)]
    links.extend((j + 1, length + j) for j in range(leaves))
    bans = [((u, c), (v, c)) for u, v in links for c in channels]
    if trial.index:
        # The second network also carries a three-channel spur. It cannot
        # be obtained by relabeling any path in the first network.
        spur = len(stations)
        stations += (spur,)
        domains[spur] = (*channels, 4)
        bans.extend(((0, c), (spur, c)) for c in channels)
    if forced is not None:
        bad_end = (1 - forced + length - 1) % 2
        bans.append(((length - 2, channels[1 - bad_end]), (length - 1, channels[bad_end])))
    env = b.RepackingEnvironment(stations, domains, tuple(bans), trial.name)
    q = b.RepackingRequest(name, name, trial.name, name, name, stations, domains, (), trial.name)
    return q, env


def _observe(trial, slot, work):
    """Read only the chosen operating point or solved calibration request."""
    if trial.arena == "A":
        x = Fraction(2 * slot)
        return x, _current(trial.index, x, True)
    q, env = _path_request(trial, trial.menu[slot], 2 + trial.index + slot, slot)
    answer = b.solve_synthetic_repacking(q, env)
    work.charge("verification", detail="check calibration assignment")
    if not b.verify_repacking_assignment(q, env, answer):
        raise ValueError("invalid calibration solution")
    return tuple(Fraction(answer[s]) for s in q.active_stations)


def _probe(pair, work, name, read, withheld):
    # The engine and the learner both see the redacted payload when withheld.
    def response():
        value = read()
        return ObservationRecord(S.OBS_RAW, probe_slot=name,
                                 payload=canonical_json(None if withheld else value))

    event = paid_commit(pair, work, ActionTuple("REQUEST_PROBE", pair.state.claims[0].claim_id,
                                               probe_slot=name), response, name)
    if event.verdict != S.OBS_RAW:
        raise ValueError("probe refused")
    payload = json.loads(event.observation.payload)
    return None if payload is None else tuple(map(Fraction, payload))


def _link(pair, work, evidence, witness):
    work.charge("verification", detail="replay live source and target implication")
    denial = evidence.transport(pair.state, witness)
    if denial is None:
        raise ValueError("missing target certificate")
    action = ActionTuple("REUSE_WITNESS", denial.claim_id, witness, denial.receipt_id)
    event = paid_commit(pair, work, action, ObservationRecord(receipt=denial), "transport")
    work.charge("indexing", detail="live negative frontier")
    link = negative_frontier(pair.state, denial.claim_id, witness, denial.receipt_id).get("checked_neg_link")
    row = pair.flat.maps_tbl.get((denial.receipt_id, denial.claim_id, witness))
    if (event.verdict != S.T_MINUS_C0 or not link or row != denial
            or pair.flat.evidence_tbl[event.evidence_id].status != S.T_MINUS_C0):
        raise ValueError("unsettled target")
    flat_link = CheckedLink(row.claim_id, row.witness_id, row.receipt_id, cached=True)
    if link != flat_link:
        raise ValueError("frontier parity failure")
    return link, flat_link


def _needs_extension(arena, observed):
    """A nonzero second difference or a conflict beyond binary memory."""
    if observed is None:
        return False
    if arena == "A":
        lo, mid, hi = observed
        return lo + hi != 2 * mid
    return len(set(observed)) >= 3


def _route(arm, trial, evidence, pair, first, work, witness):
    """Return the selected menu index and the independently checked link, if any."""
    if arm in (_FULL, _FLAT, _MASK, _HIDE):
        core, flat = _link(pair, work, evidence, witness)
        link = flat if arm == _FLAT else core
        # Only a checked exclusion can retire the routine follow-up in P000.
        view = VisibleFeatures(prior_offered=True, claim_id=link.target_claim,
                               checked_neg_link=link, unprobed_slot=trial.menu[0])
        view = mask_training_view(view, int(arm != _MASK))
        choice = flat_select_action("P000", view) if arm == _FLAT else P000(view)
        if choice != flat_select_action("P000", view) or choice != P000(view):
            raise ValueError("controller parity failure")
        extend = (choice.op == "REUSE_WITNESS" and all(evidence.transition)
                  and _needs_extension(trial.arena, first.value))
        return int(extend), link.map_receipt
    if arm == _SOLVER:
        return int(evidence.solve(work)), None
    if arm == _LOCAL:
        # Retain local repair, but no use of the peer or proof transport.
        return int(pair.state.evidence[-1].status == S.T_MINUS_C0), None
    if arm == _OPEN:
        return 0, None
    if arm == _STRONG:
        work.charge("discovery", detail="compare design leverage or search space")
        # Maximize hinge excitation or number of search paths before solving.
        scores = [max(0, 2 * i - 1) if trial.arena == "A"
                  else (2 ** (2 + trial.index + i)) * (3 if trial.index else 1)
                  for i in range(len(trial.menu))]
        return scores.index(max(scores)), None
    if arm == _REPLAY:
        work.charge("policy_update", len(evidence.history), detail="replay discovery tree")
        # Empirical success rates with one pseudo-success and one pseudo-failure.
        wins, total = [1, 1], [2, 2]
        for branch, success in evidence.history:
            wins[branch] += success
            total[branch] += 1
        return max(range(2), key=lambda i: Fraction(wins[i], total[i])), None
    if arm == _ROUTE:
        work.charge("indexing", detail="match observed demand to specialist capacity")
        # Match minimum adequate basis dimension or memory arity.
        demand = len(first.value)
        if trial.arena == "A":
            lo, mid, hi = first.value
            demand = 2 + int(lo + hi != 2 * mid)
        capacities = (2, 3 if trial.arena == "A" else 5)
        return next(i for i, cap in enumerate(capacities) if demand <= cap), None
    raise ValueError("unknown collection policy")


def _initial(arena, first):
    if arena == "B":
        return DeployableDescendantPolicy("B", preferred_channel=1)
    if first.value is None:
        return DeployableDescendantPolicy("A", (Fraction(0),) * 3)
    lo, mid, hi = first.value
    return DeployableDescendantPolicy("A", (lo, mid - lo, hi - 2 * mid + lo))


def _update(policy, observation):
    if observation.value is None:
        return policy
    if policy.arena == "B":
        return DeployableDescendantPolicy("B", preferred_channel=int(observation.value[0]))
    x, y = observation.value
    offset, slope, bend = policy.coefficients
    error = y - policy.predict(x)
    if x > 1:
        bend += error / (x - 1)
    else:
        offset += error
    return DeployableDescendantPolicy("A", (offset, slope, bend))


def _refit(arena, pool):
    """Single batch interpolation, without a checkpoint or an updated collector."""
    first, second = pool
    if arena == "B":
        return DeployableDescendantPolicy("B", preferred_channel=int(second.value[0]))
    lo, mid, hi = first.value
    x, y = second.value
    if x == 2:
        hi = y
    else:
        lo = y
    return DeployableDescendantPolicy("A", (lo, mid - lo, hi - 2 * mid + lo))


def _train(trial, guard, evidence, arm, work, shared=None):
    if arm == _REFIT:
        # Pay the entire collection invoice, including the adaptive policy,
        # without carrying that policy or its training archive into the fit.
        pool, invoice, events = shared
        for query in pool:
            guard.require_adaptive(query.query_id)
        for item in invoice:
            work.charge(item.category, item.units, detail=item.detail)
        replay = PairedExecution(evidence.initial)
        for event in events:
            if replay.commit(event.action, event.observation, event.rng_token) != event:
                raise ValueError("unsupported collector replay")
        _expire(replay, next(e.action.witness_id for e in events if e.action.op == "REUSE_WITNESS"))
        work.charge("policy_update", detail="one batch fit on paid pool")
        fit = Decision(_FIT, (_Q0, _Q1), "one-shot fit", _refit(trial.arena, pool))
        return pool, (fit,), None, replay.state.audit

    pair = PairedExecution(evidence.initial)
    value = _probe(pair, work, trial.source, lambda: evidence.value, arm == _HIDE)
    first = Probe(_Q0, trial.source, value)
    for item in evidence.prices[1:]:  # _probe already charged the first block
        work.charge(item.category, item.units, detail=item.detail)
    source = paid_commit(pair, work, ActionTuple("ATTEMPT_CANDIDATE", evidence.source.claim_id),
                         ObservationRecord(receipt=evidence.source), "source")
    if source.verdict != S.T_MINUS_C0:
        raise ValueError("source refusal")
    work.charge("compilation", detail="install verified basis or membership memory")
    work.charge("policy_update", detail="round one and acquisition")
    checkpoint = _initial(trial.arena, first)
    slot, link = _route(arm, trial, evidence, pair, first, work, source.evidence_id)
    name = trial.menu[slot]
    acquire = Decision(_UPDATE, () if value is None else (_Q0,), f"query {name}", checkpoint)
    guard.require_adaptive(name)
    answer = _probe(pair, work, name, lambda: _observe(trial, slot, work), arm == _HIDE)
    second = Probe(_Q1, name, answer)
    work.charge("invalidation", detail="expire acquisition evidence before deployment")
    _expire(pair, source.evidence_id)
    work.charge("policy_update", detail="round two fit")
    fitted = _update(checkpoint, second)
    summary = ("withheld" if answer is None else
               "update coefficients" if trial.arena == "A" else "order channels")
    fit = Decision(_FIT, () if answer is None else (_Q1,), summary, fitted)
    return (first, second), (acquire, fit), link, pair.state.audit


def _expire(pair, witness):
    pair.state = revoke_dependency(pair.state, witness)
    pair.flat = flat_revoke_dependency(pair.flat, witness)
    pair.compare()
    if pair.state.cached_maps:
        raise ValueError("stale map")


def _search(q, env, policy, work):
    """Depth-first propagation with one extra branch attempt per client."""
    left = len(q.active_stations) + 1

    def visit(residual):
        nonlocal left
        if not residual.active_stations:
            return dict(residual.branch_path)
        pivot = residual.active_stations[0]
        for channel in policy.channel_order(residual.active_domains[pivot]):
            if not left:
                return None
            work.charge("discovery", detail=f"{q.client_id} branch {pivot}/{channel}")
            left -= 1
            try:
                child = b.condition_repacking(residual, env, pivot, channel)
            except ValueError as exc:
                if str(exc) != "empty station domain":
                    raise
                continue
            solution = visit(child)
            if solution is not None:
                return solution
        return None

    answer = visit(q)
    work.charge("verification", detail=f"{q.client_id} original request")
    return Fraction(b.verify_repacking_assignment(q, env, answer))


def _evaluate(trial, guard, policy, work):
    """Deployment accepts no source, discovery state, cache or query pool."""
    results = []
    for i, name in enumerate(trial.clients):
        guard.require_unseen(name)
        if trial.arena == "A":
            work.charge("verification", detail=f"{name} prediction and scaled loss")
            x = (Fraction(1, 2), Fraction(3, 2), Fraction(7, 4))[i]
            gain = Fraction(3 + i + trial.index, 2)
            prediction = policy.predict(x, gain)
            results.append(-abs(prediction - gain * _current(trial.index, x, True)) / gain)
        else:
            # New branched graphs, including a symmetric request. Every solve
            # needs a concrete, independently checked original assignment.
            q, env = _path_request(trial, name, 4 + i + trial.index, None if i == 0 else 1, i)
            results.append(_search(q, env, policy, work))
    return tuple(results)


def _attribution(arms):
    full, masked, hidden = (arms[k] for k in (_FULL, _MASK, _HIDE))
    different = next((x for x, y in zip(full.queries, masked.queries, strict=True)
                      if x.query_id != y.query_id), None)
    if different is None:
        return CausalAttributionTrace(-1, "", (), -1, "", Fraction(0), False)
    reader = next((d for d in full.decisions if different.idx in d.reads), None)
    delta = full.utility - masked.utility
    # Intervention on the actual reader. Erasing the answer must change
    # the fitted checkpoint, with an observed change on matched clients.
    before = full.decisions[0].policy
    erased = _update(before, Probe(different.idx, different.query_id, None))
    verified = bool(
        full.link_id and full.link_id == masked.link_id and len(full.transition) == 5
        and all(full.transition) and full.transition == masked.transition
        and full.budget == masked.budget == hidden.budget
        and full.queries[0] == masked.queries[0] and different.value is not None
        and different.idx == _Q1 and full.queries[0].idx == _Q0
        and full.decisions[0].summary == f"query {different.query_id}"
        and full.decisions[0].reads == (_Q0,)
        and before == masked.decisions[0].policy == _initial(before.arena, full.queries[0])
        and masked.queries[1].query_id == hidden.queries[1].query_id
        and all(q.value is None for q in hidden.queries)
        and not any(d.reads for d in hidden.decisions)
        and reader and reader.idx == _FIT and reader.reads == (_Q1,)
        and reader.policy == _update(before, different) != erased
        and masked.policy == _update(before, masked.queries[1]) == erased and delta != 0)
    return CausalAttributionTrace(different.idx, different.query_id, different.value or (),
                                  reader.idx if reader else -1, reader.summary if reader else "",
                                  delta, verified)


def verify_causal_trace(group: K3GroupReport) -> bool:
    """Offline replay of the observed values, fitted policies and original client outcomes."""
    trials = (_Trial(group.arena, i) for i in range(2))
    trial = next((t for t in trials if t.name == group.group_id), None)
    if not trial or trial.arena not in ("A", "B") or trial.partition() != group.partitions:
        return False
    try:
        replay = _attribution(group.arms)
        if not replay.causal_chain_verified or replay != group.trace:
            return False
        for name in (_FULL, _MASK, _HIDE):
            report = group.arms[name]
            first, second = report.queries
            probes = tuple(e for e in report.engine_trace if e.action.op == "REQUEST_PROBE")
            if first.query_id != trial.source or len(probes) != 2:
                return False
            if any(e.action.probe_slot != q.query_id or e.verdict != S.OBS_RAW
                   or e.observation.payload != canonical_json(q.value)
                   for e, q in zip(probes, report.queries, strict=True)):
                return False
            if not any(e.action.op == "REUSE_WITNESS" and e.verdict == S.T_MINUS_C0
                       and e.action.guard_id == report.link_id for e in report.engine_trace):
                return False
            audit = WorkLedger(report.budget)
            slot = trial.menu.index(second.query_id)
            if name != _HIDE:
                audit.charge("probe", 2, detail="offline query replay")
                if _observe(trial, slot, audit) != second.value:
                    return False
            if _evaluate(trial, group.partitions, report.policy, audit) != report.client_utilities:
                return False
        return True
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError, BudgetExceededError):
        return False


def _collect(trial, guard, budget):
    """All training states, proof closures and indices go out of scope here."""
    evidence = _discover(trial, guard, budget)
    training, shared = {}, None
    for arm in K3_ARMS:
        work = WorkLedger(budget)
        queries, decisions, link, events = _train(trial, guard, evidence, arm, work, shared)
        if arm == _FULL:
            shared = queries, work.receipts[:-1], events  # replace only the final fit
        training[arm] = work, queries, decisions, link, events
    return training, evidence.transition


def _run_group(trial, budget):
    guard = trial.partition()
    training, transition = _collect(trial, guard, budget)
    arms = {}
    for arm, (work, queries, decisions, link, events) in training.items():
        scores = _evaluate(trial, guard, decisions[-1].policy, work)
        arms[arm] = K3ArmReport(budget, work.receipts, queries, decisions, transition, link, events, scores)
    return K3GroupReport(trial.arena, trial.name, guard, arms, _attribution(arms))


def run_k3_synthetic(*, offline_auditor="all-accept", budget=K3_BUDGET) -> K3SyntheticReport:
    """Finish all collection and scoring before disclosing any items to the auditor."""
    groups = tuple(_run_group(_Trial(arena, index), budget) for arena in ("A", "B") for index in range(2))
    online = canonical_json(tuple((g.group_id, g.arms, g.trace) for g in groups)).encode()
    seal = sha256(online).hexdigest()
    auditors = {"all-accept": lambda _: True, "all-reject": lambda _: False,
                "mixed": lambda name: name.endswith("/0")}
    auditor = auditors[offline_auditor] if isinstance(offline_auditor, str) else offline_auditor
    credits = tuple(bool(auditor(g.group_id)) for g in groups)
    return K3SyntheticReport(groups, online, seal, credits)
