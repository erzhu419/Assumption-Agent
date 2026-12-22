"""Paired two-round acquisition on six invented source lineages.

The evaluator checks the common first block once, then replays its price
tape and observations into independent engine pairs. Only the evaluator
constructs unseen requests and scores deployed policies.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from typing import Callable

from ..adapters import PairedExecution
from ..controls.flat_exact import flat_revoke_dependency, flat_select_action
from ..core.engine import negative_frontier, revoke_dependency
from ..core.schema import (
    ActionTuple, CheckedLink, CoreState, EvidenceStatus as S, ObservationRecord, VerifierReceipt,
    TraceEvent, VisibleFeatures, canonical_json, canonical_semantic_hash as digest,
)
from ..policy.policies import P000
from ..stage0 import arena_b_v21_repacking as b
from . import affine_work as a
from .accounting import (
    COST_CATEGORIES, BudgetExceededError, DeployableDescendantPolicy, PartitionGuard,
    WorkLedger, WorkReceipt, bind_affine_denial,
)
from .k1_synthetic import affine_bridge, paid_commit, repacking_fixture
from .k2_synthetic import verify_conflict_transition, verify_hinge_transition

K3_ARMS = (
    "hegel_dual_full", "exact_solver_containment_cache", "local_only",
    "flat_exact", "flat_strong", "open_loop", "replay_only_dream_rsi",
    "capability_routing_trinity", "one_shot_refit_same_pool",
    "masked_recursion", "value_withheld_probes",
)
_FULL, _SOLVER, _LOCAL, _FLAT, _STRONG, _OPEN, _REPLAY, _ROUTE, _REFIT, _MASK, _HIDE = K3_ARMS
K3_BUDGET = 256
_Q0, _UPDATE, _Q1, _FIT = range(4)  # indices in a common online event clock
# Evaluator-only first channels in (routine, extension) order.
_ORIENTATIONS = ((1, 1), (1, 2), (2, 1), (2, 2))
_LOADED_BENDS = (3, -2)
_LINK_CONDITIONS = ("present", "absent", "stale", "wrong_scope", "shuffled")
_ROUTINE_RULES = ("direct", "inverse")


@dataclass(frozen=True, slots=True)
class Probe:
    idx: int
    query_id: str
    value: tuple[Fraction, ...] | None


@dataclass(frozen=True, slots=True)
class RedactedDiscoveryView:
    """The complete input available to the response-free collector."""
    first_query_id: str
    menu: tuple[str, str]


@dataclass(frozen=True, slots=True)
class CertifiedLinkView:
    """Public slots only. Receipt, witness and claim IDs remain evaluator-side."""
    source: str
    destination: str


@dataclass(frozen=True, slots=True)
class Round2View:
    menu: tuple[str, str]
    first: Probe
    transition: tuple[bool, ...]
    usable_negative_link: CertifiedLinkView | None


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
    queries: tuple[Probe, ...]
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
    def net_utility(self):
        return self.utility - Fraction(self.spent, self.budget)

    @property
    def accuracy(self):
        target = 0 if self.policy.arena == "A" else 1
        return Fraction(self.client_utilities.count(target), len(self.client_utilities))


@dataclass(frozen=True)
class ReaderIntervention:
    response: Probe
    checkpoint: DeployableDescendantPolicy
    client_utilities: tuple[Fraction, ...]
    receipts: tuple[WorkReceipt, ...]


@dataclass(frozen=True)
class CausalAttributionTrace:
    first_differing_query_idx: int
    query_id: str
    observed_value: tuple[Fraction, ...]
    first_decision_reading_idx: int
    decision_summary: str
    unseen_client_outcome_delta: Fraction
    replay_verified: bool
    link_dependence_verified: bool
    numeric_response_dependence_verified: bool
    downstream_effect_verified: bool
    replay_receipts: tuple[WorkReceipt, ...]
    interventions: tuple[ReaderIntervention, ...]

    @property
    def causal_chain_verified(self):
        return (self.replay_verified and self.link_dependence_verified
                and self.numeric_response_dependence_verified and self.downstream_effect_verified)


@dataclass(frozen=True)
class K3GroupReport:
    arena: str
    group_id: str
    partitions: PartitionGuard
    arms: dict[str, K3ArmReport]
    trace: CausalAttributionTrace
    open_loop_z0: K3ArmReport
    open_loop_invariance_verified: bool
    d1_only_learner: K3ArmReport
    routine_decoder: dict[str, K3ArmReport]

    @property
    def open_loop_z1(self):
        return self.arms[_OPEN]

    @property
    def interaction_contrast(self):
        if not self.open_loop_invariance_verified or not _invariant(self.open_loop_z1, self.open_loop_z0):
            raise ValueError("open-loop leakage")
        return self.arms[_FULL].utility - self.arms[_MASK].utility

    @property
    def outcomes(self):
        return self.arms | {"d1_only_learner": self.d1_only_learner} | {
            f"routine_{rule}": result for rule, result in self.routine_decoder.items()}

    def _deltas(self, field):
        # Flat-Exact is a parity requirement, never a competitor win.
        return {name: getattr(self.arms[_FULL], field) - getattr(arm, field)
                for name, arm in self.outcomes.items() if name not in (_FULL, _FLAT)}

    @property
    def utility_deltas(self):
        return self._deltas("utility")

    @property
    def net_deltas(self):
        return self._deltas("net_utility")


@dataclass(frozen=True)
class K3SyntheticReport:
    groups: tuple[K3GroupReport, ...]
    online_bytes: bytes
    phase2_trace_sealed: str
    offline_credits: tuple[bool, ...]

    @property
    def mean_utilities(self):
        """Every frozen group has equal weight, including ties and failed solves."""
        means = {}
        for arena in ("A", "B"):
            rows = [g.outcomes for g in self.groups if g.arena == arena]
            means[arena] = {name: sum(row[name].utility for row in rows) / len(rows)
                            for name in rows[0]}
        return means

    @property
    def interaction_contrast(self):
        return {arena: sum(g.interaction_contrast for g in groups) / len(groups)
                for arena in ("A", "B") if (groups := [g for g in self.groups if g.arena == arena])}

    @property
    def causal_chain_verified(self):
        if tuple((g.arena, g.group_id) for g in self.groups) != tuple((t.arena, t.name) for t in _trials()):
            return False
        for arena in ("A", "B"):
            groups = [g for g in self.groups if g.arena == arena]
            if (sum(g.trace.unseen_client_outcome_delta > 0 for g in groups) < 2
                    or not all(g.trace.causal_chain_verified and g.open_loop_invariance_verified
                               for g in groups)
                    or sum(g.utility_deltas["d1_only_learner"] for g in groups) <= 0):
                return False
            if arena == "B" and (any(set(g.routine_decoder) != set(_ROUTINE_RULES) for g in groups)
                                 or any(sum(g.utility_deltas[f"routine_{rule}"] for g in groups) <= 0
                                        for rule in _ROUTINE_RULES)):
                return False
        return True


@dataclass(frozen=True, slots=True)
class PublicTrialSpec:
    """Arena-local names only, identical across worlds in the same arena."""
    arena: str
    source_query: str
    menu: tuple[str, str]
    partitions: PartitionGuard


@dataclass(frozen=True)
class _Trial:
    arena: str
    index: int

    @property
    def name(self):
        return f"synthetic/{self.arena}/{self.index}"

    @property
    def source(self):
        return self.row_id(self.source_query)

    @property
    def source_query(self):
        return f"{self.arena}/source"

    @property
    def menu(self):
        return (f"{self.arena}/routine", f"{self.arena}/extension")

    def row_id(self, query_id):
        """Resolve a public slot to an immutable, group-local row for the guard."""
        if query_id not in (self.source_query, *self.menu):
            raise ValueError("outside the precommitted query menu")
        return f"{self.name}/{query_id.split('/')[-1]}"

    @property
    def clients(self):
        return tuple(f"{self.name}/unseen/{i}" for i in range(3))

    def partition(self):
        adaptive = {self.source, self.source + "/peer", *map(self.row_id, self.menu)}
        if self.arena == "A":
            adaptive.update(f"{self.source}/{i}" for i in range(3))
        return PartitionGuard({self.name + "/witness"}, {self.name + "/confirm"},
                              adaptive, self.clients)

    def public(self, guard):
        # Project the authenticated rows, never the group prefix or lineage labels.
        prefix = self.name + "/"

        def local(rows):
            return {f"{self.arena}/{row.removeprefix(prefix)}" for row in rows if row.startswith(prefix)}

        partitions = PartitionGuard(local(guard.witness), local(guard.confirmation),
                                    local(guard.adaptive), local(guard.unseen))
        return PublicTrialSpec(self.arena, self.source_query, self.menu, partitions)


def _trials():
    return tuple(_Trial(arena, i) for arena, tape in (("A", _LOADED_BENDS), ("B", _ORIENTATIONS))
                 for i in range(len(tape)))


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


def _current(x, bend=1):
    return Fraction(1 + 2 * x + bend * max(0, x - 1))


def _cycle_bridge(trial):
    source, env = repacking_fixture(trial.source_query, dict.fromkeys((1, 2, 3), (1, 2)))
    return b.tagged_projection(source, env, trial.source_query + "/peer")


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
    ys = tuple(_current(x) for x in grid)
    # The evaluator checked the group-local rows above. Receipts and claim
    # contexts crossing into training must use only the public slot names.
    mapping, rows, initial = affine_bridge(trial.source_query, ys)
    ledger.charge("verification", detail="strict affine design")
    if not a.verify_design_separation(mapping, grid, ledger=ledger)["verified"]:
        raise ValueError("invalid affine map")
    proof = verify_hinge_transition(grid, 1, ledger)
    ledger.charge("minimization", detail="exact affine contradiction support")
    cert = a.find_farkas_certificate(mapping.source, rows, ledger=ledger)
    ledger.charge("indexing", detail="index Farkas rows")
    index = {row.row_id: row for row in rows}
    receipt, transport = bind_affine_denial(initial, mapping, cert, index, ledger)
    history = [(1, receipt is None)]
    for pair in combinations(rows, 2):
        ledger.charge("minimization", detail=f"affine deletion fit {pair[0].row_id} {pair[1].row_id}")
        history.append((0, a.find_farkas_certificate(mapping.source, pair, ledger=ledger) is None))

    def solve(work):
        work.charge("indexing", detail="affine minimal-core inequality cache")
        work.charge("compilation", detail="source linear system")
        left, bounds = a.reconstruct_linear_system(mapping.source, rows)
        work.charge("compilation", detail="target linear system")
        right, limits = a.reconstruct_linear_system(mapping.target, rows)
        work.charge("verification", detail="check pooled inequality containment")
        if set(zip(left, bounds, strict=True)) <= set(zip(right, limits, strict=True)):
            return True
        work.charge("discovery", detail="direct pooled feasibility")
        witness = a.find_farkas_certificate(mapping.target, rows, ledger=work)
        work.charge("verification", detail="direct Farkas replay")
        return a.verify_farkas_certificate(mapping.target, witness, index, ledger=work)["verified"]

    return initial, ys, receipt, proof, tuple(history), transport, solve


def _station_source(trial, ledger):
    ledger.charge("discovery", detail="bind independent odd cycle and projected demand")
    bridge = _cycle_bridge(trial)
    bridge.prepare_support(ledger.charge)
    ledger.charge("verification", detail="check strict cycle projection")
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

    # Rebill the verified common prefix on each ledger. Each distinct state
    # and witness requires native replay, scoped to this one discovery.
    @lru_cache(maxsize=3)
    def certify(state, witness):
        return b.repacking_target_exclusion(bridge, state, witness, encoded, obstruction.actions)

    def transport(state, witness, *, work=ledger):
        work.charge("verification", detail="replay live source denial")
        return certify(state, witness)

    def solve(work):
        work.charge("indexing", detail="SATFC minimal-core containment lookup")
        target, other = bridge.target, bridge.env_target
        work.charge("verification", detail="check repacking containment")
        if _containment(q, env, target, other):
            return True
        work.charge("discovery", detail="exact search on cache miss")
        result = b.solve_synthetic_repacking(target, other, prepay=work.charge)
        if isinstance(result, dict):
            work.charge("verification", detail="verify independent solver assignment")
            if not b.verify_repacking_assignment(target, other, result):
                raise ValueError("invalid solver assignment")
            return False
        work.charge("compilation", detail="solver CNF")
        cnf = b.encode_repacking_to_cnf(target, other)
        work.charge("verification", detail="verify independent solver proof")
        if not b.verify_cnf_unsat_lean435(cnf, result)["verified"]:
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
    work.charge("verification", detail="check discovery obligations and source receipt")
    checks = tuple(proof[f"O{i}"] for i in range(1, 6))
    if source is None or not source.verified or not proof["verified"] or not all(checks):
        raise ValueError("unqualified discovery")
    return _Discovery(initial, values, source, checks, history, transport, solve, work.receipts)


def _path_request(trial, name, length, forced, leaves=0):
    """A two-channel path with optional side branches and one asymmetric end.

    One additional terminal ban breaks the colour symmetry. Its consequence
    at the first station depends on the parity of the entire path.
    """
    stations = tuple(range(length + leaves))
    channels = (1, 2)
    domains = dict.fromkeys(stations, channels)
    links = [(j, j + 1) for j in range(length - 1)]
    links.extend((j + 1, length + j) for j in range(leaves))
    bans = [((u, c), (v, c)) for u, v in links for c in channels]
    if forced is not None:
        bad_end = (2 - forced + length - 1) % 2
        bans.append(((length - 2, channels[1 - bad_end]), (length - 1, channels[bad_end])))
    if leaves:
        # The common pre-fit priority 0 is a real, unproductive choice on
        # both asymmetric clients. It forces adjacent stations to agree.
        domains[0] = (0, *channels)
        bans.extend(((0, 0), (s, 1)) for s in (1, 2))
    env = b.RepackingEnvironment(stations, domains, tuple(bans), trial.name)
    q = b.RepackingRequest(name, name, trial.name, name, name, stations, domains, (), trial.name)
    return q, env


def _observe(trial, slot, work, *, extension=None):
    """Only the evaluator can supply a different potential extension response."""
    if extension is not None and slot != 1:
        raise ValueError("only extension admits an intervention")
    if trial.arena == "A":
        x = Fraction(2 * slot)
        bend = _LOADED_BENDS[trial.index] if extension is None else extension
        return x, _current(x, bend)
    work.charge("discovery", detail="dispatch calibration search")
    channel = _ORIENTATIONS[trial.index][slot] if extension is None else extension
    q, env = _path_request(trial, trial.row_id(trial.menu[slot]), 3, channel)
    # Check uniqueness on a fixed schedule. An early return would reveal
    # the orientation through the invoice before the first numeric read.
    answers = []
    for values in product(*q.active_domains.values()):
        work.charge("verification", detail=f"calibration assignment {values}")
        candidate = dict(zip(q.active_stations, values, strict=True))
        if b.verify_repacking_assignment(q, env, candidate):
            answers.append(candidate)
    answer, = answers
    work.charge("verification", detail="check calibration assignment")
    if not b.verify_repacking_assignment(q, env, answer):
        raise ValueError("invalid calibration solution")
    return tuple(Fraction(answer[s]) for s in q.active_stations)


_RESPONSE = ContextVar("k3_evaluator_response")


@contextmanager
def _training_view(trial, guard, *, extension=None, erase=False, reads=None):
    """Keep the world and response setting scoped to this evaluator invocation."""
    def read_response(slot, work):
        guard.require_adaptive(trial.row_id(trial.menu[slot]))
        if reads is not None:
            reads.append((slot, work.receipts))
        # Erasure still pays for the entire calibration search and check.
        answer = _observe(trial, slot, work, extension=extension if slot == 1 else None)
        return None if erase else answer

    token = _RESPONSE.set(read_response)
    try:
        yield trial.public(guard)
    finally:
        _RESPONSE.reset(token)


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
    work.charge("verification", detail="verify target implication")
    denial = evidence.transport(pair.state, witness, work=work)
    if denial is None or not denial.verified:
        raise ValueError("missing target certificate")
    action = ActionTuple("REUSE_WITNESS", denial.claim_id, witness, denial.receipt_id)
    event = paid_commit(pair, work, action, ObservationRecord(receipt=denial), "transport")
    work.charge("indexing", detail="live negative frontier")
    link = negative_frontier(pair.state, denial.claim_id, witness, denial.receipt_id).get("checked_neg_link")
    work.charge("verification", detail="check frontier parity")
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


def _link_offer(checked: CheckedLink, condition: str) -> CheckedLink | None:
    """Vary only the offer, leaving the verified frontier intact."""
    if condition == "present":
        return checked
    if condition == "absent":
        return None
    if condition == "stale":
        return replace(checked, live=False)
    if condition == "wrong_scope":
        return replace(checked, target_claim="other")
    if condition == "shuffled":
        return replace(checked, map_receipt="unrelated")
    raise ValueError("unknown link condition")


def _gate(menu, first, transition, checked, offered):
    """Expose only an exact live match to the verifier's current frontier."""
    usable = None
    if checked.live and checked.cached and checked == offered:
        usable = CertifiedLinkView(first.query_id, menu[1])
    return Round2View(menu, first, transition, usable)


def select_round2_query(view: Round2View) -> int:
    """Same pure decision rule under either acquisition mask."""
    public = view.usable_negative_link
    link = CheckedLink(public.destination, public.source, "certified", cached=True) if public else None
    features = VisibleFeatures(prior_offered=True, claim_id=view.menu[1],
                               checked_neg_link=link, unprobed_slot=view.menu[0])
    core, flat = P000(features), flat_select_action("P000", features)
    if core != flat:
        raise ValueError("controller parity failure")
    return int(core.op == "REUSE_WITNESS" and all(view.transition)
               and _needs_extension(view.first.query_id.split("/")[0], view.first.value))


def _select_withheld(view: RedactedDiscoveryView):
    if type(view) is not RedactedDiscoveryView:
        raise ValueError("unexpected input to withheld collector")
    return 0


def _open_schedule(view: Round2View):
    """The precommitted first menu slot, regardless of certified access."""
    return 0


def _dispatch_round2(arm, view: Round2View) -> int:
    return _open_schedule(view) if arm == _OPEN else select_round2_query(view)


def _alternative(arm, arena, evidence, pair, first, work):
    if arm == _SOLVER:
        return int(evidence.solve(work)), None
    if arm == _LOCAL:
        # Retain local repair, but no use of the peer or proof transport.
        return int(pair.state.evidence[-1].status == S.T_MINUS_C0), None
    if arm == _STRONG:
        work.charge("discovery", detail="compare design leverage or search space")
        # Equal calibration search volumes break ties toward extension.
        scores = (0, 1) if arena == "A" else (8, 8)
        return max(range(len(scores)), key=lambda i: (scores[i], i)), None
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
        if arena == "A":
            lo, mid, hi = first.value
            demand = 2 + int(lo + hi != 2 * mid)
        capacities = (2, 3 if arena == "A" else 5)
        return next(i for i, cap in enumerate(capacities) if demand <= cap), None
    raise ValueError("unknown collection policy")


def _initial(arena, first):
    if arena == "B":
        return DeployableDescendantPolicy("B", preferred_channel=0)
    if first.value is None:
        return DeployableDescendantPolicy("A", (Fraction(0),) * 3)
    lo, mid, hi = first.value
    return DeployableDescendantPolicy("A", (lo, mid - lo, hi - 2 * mid + lo))


def _update(policy, observation, error=None):
    if observation.value is None:
        return policy
    if policy.arena == "B":
        return DeployableDescendantPolicy("B", preferred_channel=int(observation.value[0]))
    x = observation.value[0]
    offset, slope, bend = policy.coefficients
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


def _round_one(trial: PublicTrialSpec, evidence, work, withheld):
    if evidence.source is None or evidence.source.verified is not True:
        raise ValueError("unverified discovery source")
    pair = PairedExecution(evidence.initial)
    trial.partitions.require_adaptive(trial.source_query)
    value = _probe(pair, work, trial.source_query, lambda: evidence.value, withheld)
    first = Probe(_Q0, trial.source_query, value)
    for item in evidence.prices[1:]:  # _probe already charged the first block
        work.charge(item.category, item.units, detail=item.detail)
    source = paid_commit(pair, work, ActionTuple("ATTEMPT_CANDIDATE", evidence.source.claim_id),
                         ObservationRecord(receipt=evidence.source), "source")
    if source.verdict != S.T_MINUS_C0:
        raise ValueError("source refusal")
    work.charge("compilation", detail="install verified basis or membership memory")
    work.charge("policy_update", detail="round one fit")
    return pair, first, source, _initial(trial.arena, first)


def _read_round2(checkpoint, second, work, *, routine_rule=None):
    """Shared online and intervention reader, including numeric feature extraction."""
    error = None
    if checkpoint.arena == "A" and second.value is not None:
        x, y = second.value
        work.charge("policy_update", detail="round two inference")
        prediction = checkpoint.predict(x)
        work.charge("verification", detail="round two residual")
        error = y - prediction
    work.charge("policy_update", detail="round two fit")
    if routine_rule is not None:
        if (routine_rule not in _ROUTINE_RULES or second.query_id != "B/routine"
                or not second.value or second.value[0] not in (1, 2)):
            raise ValueError("expected a paid routine calibration")
        c = int(second.value[0])
        priority = c if routine_rule == "direct" else 3 - c
        return Decision(_FIT, (_Q1,), f"routine {routine_rule}",
                        DeployableDescendantPolicy("B", preferred_channel=priority))
    fitted = _update(checkpoint, second, error)
    summary = ("withheld" if second.value is None else
               "update coefficients" if checkpoint.arena == "A" else "order channels")
    return Decision(_FIT, () if second.value is None else (_Q1,), summary, fitted)


def _train(trial: PublicTrialSpec, evidence, arm, work, shared=None, *, open_access=True,
           link_condition_override: str | None = None, routine_rule=None):
    if arm == _REFIT:
        # Pay the entire collection invoice, including the adaptive policy,
        # without carrying that policy or its training archive into the fit.
        pool, invoice, events = shared
        for query in pool:
            trial.partitions.require_adaptive(query.query_id)
        # Rebill each event at its independently computed price, in place
        # in the collector invoice. No event can run on a missing charge.
        replay = PairedExecution(evidence.initial)
        pending = iter(events)
        event = next(pending, None)
        for item in invoice[:-3]:  # replace the final fit, then expire
            if event is not None and item.detail == f"{event.rng_token}/{event.action.op}":
                actual = paid_commit(replay, work, event.action, event.observation, event.rng_token)
                if actual != event:
                    raise ValueError("unsupported collector replay")
                event = next(pending, None)
            else:
                work.charge(item.category, item.units, detail=item.detail)
        if event is not None:
            raise ValueError("missing collector payment")
        witness = next(e.action.witness_id for e in events if e.action.op == "REUSE_WITNESS")
        work.charge("policy_update", detail="one batch fit on paid pool")
        fit = Decision(_FIT, (_Q0, _Q1), "one-shot fit", _refit(trial.arena, pool))
        _expire(replay, witness, work)
        if (work.receipts[:-3] != invoice[:-3] or work.receipts[-2:] != invoice[-2:]
                or invoice[-3].detail != "round two fit"):
            raise ValueError("collector invoice mismatch")
        return pool, (fit,), None, replay.state.audit

    pair, first, source, checkpoint = _round_one(trial, evidence, work, arm == _HIDE)
    work.charge("policy_update", detail="select round two acquisition")
    if arm in (_FULL, _FLAT, _MASK, _HIDE, _OPEN):
        core, flat = _link(pair, work, evidence, source.evidence_id)
        checked = flat if arm == _FLAT else core
        link = checked.map_receipt
        work.charge("verification", detail="check controller inputs and parity")
        if arm == _HIDE:
            slot = _select_withheld(RedactedDiscoveryView(first.query_id, trial.menu))
        else:
            condition = link_condition_override
            if condition is None:
                masked = arm == _MASK or (arm == _OPEN and not open_access)
                condition = "absent" if masked else "present"
            offered = _link_offer(checked, condition)
            view = _gate(trial.menu, first, evidence.transition, checked, offered)
            slot = _dispatch_round2(arm, view)
    else:
        slot, link = _alternative(arm, trial.arena, evidence, pair, first, work)
    name = trial.menu[slot]
    acquire = Decision(_UPDATE, () if first.value is None else (_Q0,), f"query {name}", checkpoint)
    trial.partitions.require_adaptive(name)
    answer = _probe(pair, work, name, lambda: _RESPONSE.get()(slot, work), arm == _HIDE)
    second = Probe(_Q1, name, answer)
    fit = _read_round2(checkpoint, second, work, routine_rule=routine_rule)
    _expire(pair, source.evidence_id, work)
    return (first, second), (acquire, fit), link, pair.state.audit


def _expire(pair, witness, work):
    work.charge("invalidation", detail="expire acquisition evidence before deployment")
    pair.state = revoke_dependency(pair.state, witness)
    pair.flat = flat_revoke_dependency(pair.flat, witness)
    work.charge("verification", detail="check invalidation parity")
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
        if not left:
            return None
        pivot = residual.active_stations[0]
        work.charge("policy_update", detail=f"{q.client_id} channel order at {pivot}")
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
            work.charge("policy_update", detail=f"{name} inference")
            x = (Fraction(1, 2), Fraction(3, 2), Fraction(7, 4))[i]
            gain = Fraction(3 + i + trial.index, 2)
            prediction = policy.predict(x, gain)
            work.charge("verification", detail=f"{name} scaled loss")
            results.append(-abs(prediction - gain * _current(x, _LOADED_BENDS[trial.index])) / gain)
        else:
            # New branched graphs, including a symmetric request. Every solve
            # needs a concrete, independently checked original assignment.
            orientation = None if i == 0 else _ORIENTATIONS[trial.index][1]
            q, env = _path_request(trial, name, 4 + i, orientation, i)
            results.append(_search(q, env, policy, work))
    return tuple(results)


def verify_link_dependence(full, trial, audit=None, *, evidence=None):
    """Cross all five offers and three histories through live acquisition."""
    if audit is None:
        audit = WorkLedger(full.budget)
    receipt = next(e.observation.receipt for e in full.engine_trace if e.action.op == "REUSE_WITNESS")
    if not receipt or not receipt.verified or receipt.receipt_id != full.link_id:
        return False
    guard = trial.partition()
    if evidence is None:
        evidence = _discover(trial, guard, full.budget)
    if (evidence.transition != full.transition or not all(full.transition)
            or evidence.source != full.engine_trace[1].observation.receipt
            or evidence.value != full.queries[0].value):
        return False

    # Vary only the controller input. The affine triple or feasible two-station
    # face and the unavailable O3 bit issue no replacement proof.
    control = (1, 3, 5) if trial.arena == "A" else (1, 2)
    histories = (evidence, replace(evidence, value=tuple(map(Fraction, control))),
                 replace(evidence, transition=(True, True, False, True, True)))
    probes = [i for i, r in enumerate(full.receipts) if r.category == "probe"]
    if len(probes) != 2:
        return False
    cutoff = probes[1]
    valid = True
    for history in histories:
        first = replace(full.queries[0], value=history.value)
        for condition in _LINK_CONDITIONS:
            audit.charge("policy_update", detail=f"paired link test {condition}")
            slot = int(history is evidence and condition == "present")
            expected = trial.menu[slot]
            debit = replace(full.receipts[cutoff], detail=f"{expected}/REQUEST_PROBE")
            invoice = (*full.receipts[:cutoff], debit)
            for arm in (_FULL, _MASK, _FLAT):
                work = WorkLedger(full.budget)
                reads = []

                with _training_view(trial, guard, reads=reads) as spec:
                    queries, decisions, link, events = _train(
                        spec, history, arm, work, link_condition_override=condition)
                last = events[-1]
                if (queries[0] != first or link != full.link_id
                        or events[0].observation.payload != canonical_json(first.value)
                        or events[1:-1] != full.engine_trace[1:-1]
                        or decisions[0].idx != _UPDATE or decisions[0].reads != (_Q0,)
                        or decisions[0].summary != f"query {expected}"
                        or reads != [(slot, invoice)]
                        or tuple(r for r in work.receipts if r.category == "probe") != (invoice[0], debit)
                        or last.action != replace(full.engine_trace[-1].action, probe_slot=expected)
                        or last.charged != debit.units or last.rng_token != expected
                        or last.observation.probe_slot != expected
                        or (queries[1].idx, queries[1].query_id) != (_Q1, expected) or queries[1].value is None
                        or last.observation.payload != canonical_json(queries[1].value)):
                    valid = False
    return valid


def _expected_checkpoint(arena, world):
    # Derived directly from the hidden potential outcomes, independently
    # of the fitting routine, residual and observation payload.
    if arena == "A":
        return DeployableDescendantPolicy("A", tuple(map(Fraction, (1, 2, _LOADED_BENDS[world]))))
    return DeployableDescendantPolicy("B", preferred_channel=_ORIENTATIONS[world][1])


def _expected_scores(trial, policy):
    truth = _expected_checkpoint(trial.arena, trial.index)
    if trial.arena == "A":
        gap = abs(policy.coefficients[2] - truth.coefficients[2])
        return (Fraction(0), -gap / 2, -3 * gap / 4)
    # The symmetric request accepts either priority. Both forced paths
    # exhaust the branch allowance under the opposite priority or zero.
    hit = Fraction(policy.preferred_channel == truth.preferred_channel)
    return (Fraction(1), hit, hit)


def verify_numeric_response_dependence(full, trial, *, record=None, evidence=None):
    """Perturb only the evaluator's paid D2 response and deploy the collected policy."""
    guard = trial.partition()
    if evidence is None:
        evidence = _discover(trial, guard, full.budget)
    cutoff = next(i for i, r in enumerate(full.receipts)
                  if r.detail in ("round two inference", "round two fit"))
    if trial.arena == "A":
        settings = (*_LOADED_BENDS, None)
        values = ((2, 8), (2, 3), None)
        before = DeployableDescendantPolicy("A", tuple(map(Fraction, (1, 2, 1))))
    else:
        settings = (1, 2, None)
        values = ((1, 2, 1), (2, 1, 2), None)
        before = DeployableDescendantPolicy("B", preferred_channel=0)
    policies = (_expected_checkpoint(trial.arena, 0), _expected_checkpoint(trial.arena, 1), before)
    reports = []
    valid = full.queries[1].query_id == trial.menu[1] and full.decisions[0].policy == before
    for setting, value, policy in zip(settings, values, policies, strict=True):
        result = _execute(trial, guard, full.budget, (_FULL,), evidence=evidence,
                          extension=setting, erase=setting is None)[_FULL]
        reports.append(result)
        second = result.queries[1]
        event = result.engine_trace[-1]
        fit = result.decisions[-1]
        if (result.queries[0] != full.queries[0] or result.decisions[0] != full.decisions[0]
                or result.link_id != full.link_id or result.transition != full.transition
                or result.engine_trace[:-1] != full.engine_trace[:-1]
                or event.action != full.engine_trace[-1].action
                or event.spent != full.engine_trace[-1].spent or event.charged != full.engine_trace[-1].charged
                or event.observation.payload != canonical_json(second.value)
                or result.receipts[:cutoff] != full.receipts[:cutoff]
                or sum(r.category == "invalidation" for r in result.receipts) != 1
                or second != replace(full.queries[1], value=value)
                or fit.idx != _FIT or fit.reads != (() if value is None else (_Q1,))
                or result.policy != policy or result.client_utilities != _expected_scores(trial, policy)):
            valid = False
        if record is not None:
            record.append(ReaderIntervention(second, result.policy, result.client_utilities, result.receipts))

    left, right, erased = reports
    return (valid and full in (left, right) and left.policy != right.policy
            and left.client_utilities != right.client_utilities
            and erased.policy != full.policy and erased.client_utilities != full.client_utilities)


def _invariant(z1, z0):
    return (z1.queries == z0.queries and z1.receipts == z0.receipts
            and z1.utility == z0.utility and z1 == z0 and canonical_json(z1) == canonical_json(z0))


def _attribution(arms, trial, open_z0, diagnostic, routine_decoder):
    """Fresh replay checks provenance. Independent interventions check necessity."""
    full, masked, hidden = (arms[k] for k in (_FULL, _MASK, _HIDE))
    audit = WorkLedger(full.budget)

    def failed():
        return CausalAttributionTrace(-1, "", (), -1, "", Fraction(0),
                                      False, False, False, False, audit.receipts, ())

    audit.charge("verification", detail="check complete arm schedule and caps")
    if tuple(arms) != K3_ARMS or any(a.budget != full.budget or not a.receipts for a in arms.values()):
        return failed()
    replay, paired, d1, decoders = _execute_group(trial, trial.partition(), full.budget)
    for name, expected in replay.items():
        audit.charge("verification", len(expected.engine_trace), detail=f"{name} ordered events")
        audit.charge("verification", detail=f"{name} invoice, decisions and unseen scores")
        supplied = arms[name]
        if supplied != expected or canonical_json(supplied) != canonical_json(expected):
            return failed()
    audit.charge("verification", detail="verify Flat-Exact parity, open pair and paid diagnostics")
    replay_ok = (full == arms[_FLAT] and _invariant(arms[_OPEN], paired)
                 and _invariant(paired, open_z0) and _invariant(d1, diagnostic)
                 and decoders == routine_decoder and canonical_json(decoders) == canonical_json(routine_decoder))

    evidence = _discover(trial, trial.partition(), full.budget)
    link_ok = verify_link_dependence(full, trial, audit, evidence=evidence)
    interventions = []
    numeric_ok = verify_numeric_response_dependence(full, trial, record=interventions, evidence=evidence)
    audit.charge("verification", detail="locate first divergence and first reader")
    different = next((x for x, y in zip(full.queries, masked.queries, strict=True)
                      if x.query_id != y.query_id), None)
    reader = next((d for d in full.decisions if different and different.idx in d.reads), None)
    delta = full.utility - masked.utility
    audit.charge("verification", detail="check matched causal contrast")
    # A concordant B cell must tie under the fixed update. Count positive
    # chains separately over the entire design, without dropping the ties.
    expected_delta = (Fraction(2, 3) if trial.arena == "B"
                      and len(set(_ORIENTATIONS[trial.index])) == 2 else Fraction(0))
    downstream_ok = bool(
        different and full.link_id and full.link_id == masked.link_id and len(full.transition) == 5
        and all(full.transition) and full.transition == masked.transition
        and full.budget == masked.budget == hidden.budget
        and full.queries[0] == masked.queries[0] and different.value is not None
        and different.idx == _Q1 and full.queries[0].idx == _Q0
        and full.decisions[0].summary == f"query {different.query_id}"
        and full.decisions[0].reads == (_Q0,)
        and full.decisions[0].policy == masked.decisions[0].policy
        and masked.queries[1].query_id == hidden.queries[1].query_id == trial.menu[0]
        and all(q.value is None for q in hidden.queries)
        and not any(d.reads for d in hidden.decisions)
        and reader and reader.idx == _FIT and reader.reads == (_Q1,)
        and reader.policy == full.policy == _expected_checkpoint(trial.arena, trial.index)
        and full.client_utilities == _expected_scores(trial, full.policy)
        and masked.client_utilities == _expected_scores(trial, masked.policy)
        and interventions[-1].client_utilities != full.client_utilities
        and (delta > 0 if trial.arena == "A" else delta == expected_delta))
    return CausalAttributionTrace(
        different.idx if different else -1, different.query_id if different else "",
        different.value if different else (), reader.idx if reader else -1,
        reader.summary if reader else "", delta, replay_ok, link_ok, numeric_ok, downstream_ok,
        audit.receipts, tuple(interventions))


def verify_causal_trace(group: K3GroupReport) -> bool:
    """Replay all eleven online histories against the evaluator's fixed fixtures."""
    try:
        if group.arena not in ("A", "B"):
            return False
        trial = next((t for t in _trials() if t.arena == group.arena and t.name == group.group_id), None)
        if (not trial or trial.partition() != group.partitions or not group.trace.causal_chain_verified
                or not group.open_loop_invariance_verified
                or not _invariant(group.open_loop_z1, group.open_loop_z0)):
            return False
        replay = _attribution(group.arms, trial, group.open_loop_z0, group.d1_only_learner,
                              group.routine_decoder)
        return (replay.causal_chain_verified and replay == group.trace
                and canonical_json(replay) == canonical_json(group.trace))
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError,
            BudgetExceededError, StopIteration):
        return False


def _collect(trial: PublicTrialSpec, evidence, budget, schedule):
    """Every scheduled learner returns its final decision after invalidation."""
    training, shared = {}, None
    for arm in schedule:
        work = WorkLedger(budget)
        if arm == "d1_only_learner":
            pair, first, source, policy = _round_one(trial, evidence, work, False)
            if trial.arena == "B":
                work.charge("policy_update", detail="D1-only obstruction size rule")
                policy = DeployableDescendantPolicy("B", preferred_channel=(len(first.value) - 1) // 2)
            decision = Decision(_UPDATE, (_Q0,), "D1-only fit", policy)
            _expire(pair, source.evidence_id, work)
            training[arm] = work, (first,), (decision,), None, pair.state.audit
            continue
        # Each routine rule independently buys the open schedule and fits
        # only from the numeric response to its own paid routine probe.
        collector = _OPEN if arm in ("open_loop_z0", *_ROUTINE_RULES) else arm
        queries, decisions, link, events = _train(
            trial, evidence, collector, work, shared if arm == _REFIT else None,
            open_access=arm != "open_loop_z0",
            routine_rule=arm if arm in _ROUTINE_RULES else None)
        if arm == _FULL:
            shared = queries, work.receipts, events
        training[arm] = work, queries, decisions, link, events
    return training, evidence.transition


def _execute(trial, guard, budget, schedule, *, evidence=None, extension=None, erase=False):
    """Only projected parameters cross from the collected checkpoint to inference."""
    if evidence is None:
        evidence = _discover(trial, guard, budget)
    with _training_view(trial, guard, extension=extension, erase=erase) as spec:
        training, transition = _collect(spec, evidence, budget, schedule)
    reports = {}
    for arm, (work, queries, decisions, link, events) in training.items():
        fitted = decisions[-1].policy
        policy = DeployableDescendantPolicy(fitted.arena, fitted.coefficients, fitted.preferred_channel)
        scores = _evaluate(trial, guard, policy, work)
        deployed = (*decisions[:-1], replace(decisions[-1], policy=policy))
        reports[arm] = K3ArmReport(budget, work.receipts, queries, deployed, transition, link, events, scores)
    return reports


def _execute_group(trial, guard, budget):
    rules = _ROUTINE_RULES if trial.arena == "B" else ()
    schedule = (*K3_ARMS, "open_loop_z0", "d1_only_learner", *rules)
    reports = _execute(trial, guard, budget, schedule)
    arms = {arm: reports[arm] for arm in K3_ARMS}
    decoders = {rule: reports[rule] for rule in rules}
    return arms, reports["open_loop_z0"], reports["d1_only_learner"], decoders


def _run_group(trial, budget):
    guard = trial.partition()
    arms, paired, diagnostic, decoder = _execute_group(trial, guard, budget)
    invariant = _invariant(arms[_OPEN], paired)
    trace = _attribution(arms, trial, paired, diagnostic, decoder)
    return K3GroupReport(trial.arena, trial.name, guard, arms, trace, paired, invariant, diagnostic, decoder)


def run_k3_synthetic(*, offline_auditor="all-accept", budget=K3_BUDGET) -> K3SyntheticReport:
    """Finish all collection and scoring before disclosing any items to the auditor."""
    groups = tuple(_run_group(trial, budget) for trial in _trials())
    online = canonical_json(tuple((g.group_id, g.arms, g.trace, g.open_loop_z0,
                                   g.open_loop_invariance_verified, g.d1_only_learner, g.routine_decoder)
                                  for g in groups)).encode()
    seal = sha256(online).hexdigest()
    auditors = {"all-accept": lambda _: True, "all-reject": lambda _: False,
                "mixed": lambda name: name.endswith("/0")}
    auditor = auditors[offline_auditor] if isinstance(offline_auditor, str) else offline_auditor
    credits = tuple(bool(auditor(g.group_id)) for g in groups)
    return K3SyntheticReport(groups, online, seal, credits)
