"""Auditor-only finite histories. Policies receive a single visible row at a time."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from types import MappingProxyType

from ..controls.flat_exact import (
    FlatState, compare_canonical_parity, flat_select_action, flat_step, flat_update_policy,
)
from ..core.engine import step
from ..core.schema import (
    ActionTuple, BudgetRecord, CheckedLink, ClaimRecord, ContextRecord, CoreState,
    Decision, DependencyEdge, Episode, EvidenceRecord, EvidenceStatus as S,
    MapProposal, ObservationRecord, TraceEvent, UpdaterResult, VerifierReceipt, VisibleFeatures,
    canonical_semantic_hash,
)
from ..policy.policies import POLICIES
from ..policy.updater import update_policy

UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class World:
    name: str
    seed_sign: S
    # Outcomes for both choices, in breadth-first order of the seven internal nodes.
    outcomes: tuple[str, ...]


W_A1 = World("W_A1", S.T_MINUS_C0, ("01", "10", "00", "11", "01", "10", "11"))
W_A2 = World("W_A2", S.T_PLUS_CERT, ("10", "01", "11", "10", "00", "01", "00"))
W_B1 = World("W_B1", S.T_MINUS_C0, ("11", "00", "01", "10", "11", "00", "10"))
W_B2 = World("W_B2", S.T_PLUS_CERT, ("00", "11", "10", "01", "00", "11", "01"))
WORLDS = (W_A1, W_A2, W_B1, W_B2)
HISTORIES = tuple("".join(bits) for depth in range(4) for bits in product("01", repeat=depth))


@dataclass(frozen=True)
class Query:
    world_id: str
    history: str
    context_digest: str
    budget: int
    action: ActionTuple
    rng_token: str


@dataclass(frozen=True)
class ReplayEdge:
    query: Query
    observation: ObservationRecord
    successor: CoreState


@dataclass(frozen=True)
class AuditResult:
    nodes: int
    edges: int
    unvisited_edges: int
    pre_divergence_changes: int


def _root(world: World) -> CoreState:
    # The three decisions start after a paid null offer, with one frozen background fact.
    digest = canonical_semantic_hash(world.name)
    claims = tuple(ClaimRecord(q, "ctx") for q in ("base", "q0", "q1", "q2"))
    r = VerifierReceipt("background", "base", digest, world.seed_sign, verified=True)
    seed = EvidenceRecord("w", "base", digest, world.seed_sign, r)
    offer = TraceEvent(ActionTuple("OFFER_PRIOR", "NULL_PRIOR"), "init", ObservationRecord(),
                       "UNKNOWN", 1, 1)
    return CoreState(claims, (ContextRecord("ctx", digest),), (seed,), prior_offered=True,
                     budget=BudgetRecord(1), audit=(offer,))


def _menu(state: CoreState) -> tuple[VisibleFeatures, tuple[ActionTuple, ActionTuple]]:
    depth = len(state.audit) - 1
    q, slot = f"q{depth}", f"s{depth}"
    source = state.evidence[-1]
    # Each new depth proposes a fresh map and pays the two-unit check.
    available = state.audit[-1].observation.payload != "0"
    args = (q, source.evidence_id, f"m{depth}")
    x = VisibleFeatures(state.budget.remaining, True, claim_id=q, unprobed_slot=slot,
                        unverified_neg_proposal=MapProposal(*args) if available and source.status == S.T_MINUS_C0 else None,
                        checked_pos_link=CheckedLink(*args) if available and source.status == S.T_PLUS_CERT else None)
    left = (ActionTuple("REUSE_WITNESS", *args) if available
            else ActionTuple("ATTEMPT_CANDIDATE", q))
    return x, (left, ActionTuple("REQUEST_PROBE", probe_slot=slot))


def _respond(state: CoreState, action: ActionTuple, bit: str) -> ObservationRecord:
    """Native finite checker. Its only exogenous input is the current response bit."""
    if action.probe_slot:
        return ObservationRecord(S.OBS_RAW, probe_slot=action.probe_slot, payload=bit)
    digest = state.contexts[0].digest
    if action.op == "ATTEMPT_CANDIDATE":
        sign = S.T_PLUS_CERT if bit == "1" else S.T_MINUS_C0
        r = VerifierReceipt("direct", action.claim_id, digest, sign, verified=True)
    else:
        source = state.evidence[-1]
        neg = source.status == S.T_MINUS_C0
        r = VerifierReceipt(
            action.guard_id, action.claim_id, digest, source.status, verified=True,
            dependencies=((source.evidence_id, source.version),), witness_id=source.evidence_id,
            translation_checked=True, entailment_checked=True, neg_rechecked=neg,
            direction="TARGET_IMPLIES_SOURCE" if neg else "SOURCE_IMPLIES_TARGET",
        )
    return ObservationRecord(r.status, r, payload=bit)


def _register() -> dict[tuple[str, str], ReplayEdge]:
    """Enumerate the specification without invoking either transition or any policy."""
    table = {}
    for world in WORLDS:
        states = {"": _root(world)}
        for history, outcomes in zip(HISTORIES[:7], world.outcomes, strict=True):
            parent = states[history]
            digest = parent.contexts[0].digest
            for choice, action in enumerate(_menu(parent)[1]):
                child = history + str(choice)
                token = canonical_semantic_hash((world.name, child))
                query = Query(world.name, history, digest, 15 - 2 * len(history), action, token)
                obs = _respond(parent, action, outcomes[choice])
                # All edges cost two. Left edges commit one signed row and right edges
                # release one slot. These expectations do not use production accounting.
                spent = 1 + 2 * len(child)
                successor = parent
                eid = None
                if choice == 1:
                    successor = replace(parent, probed_slots=parent.probed_slots + (action.probe_slot,))
                else:
                    eid = canonical_semantic_hash((len(child), action, obs, token, digest))
                    e = EvidenceRecord(eid, action.claim_id, digest, obs.status, obs.receipt)
                    deps = tuple(DependencyEdge(eid, k, v) for k, v in obs.receipt.dependencies)
                    maps = (obs.receipt,) if deps else ()
                    successor = replace(parent, evidence=parent.evidence + (e,),
                                        dependencies=parent.dependencies + deps,
                                        cached_maps=parent.cached_maps + maps)
                event = TraceEvent(action, token, obs, obs.status.value, 2, spent, eid)
                states[child] = replace(successor, budget=BudgetRecord(spent), audit=parent.audit + (event,))
                table[world.name, child] = ReplayEdge(query, obs, states[child])
    return table


REGISTERED = MappingProxyType(_register())
Tape = Mapping[tuple[str, str], ReplayEdge]


def supported_replay(table: Tape, query: Query) -> ReplayEdge | str:
    for branch in "01":
        key = (query.world_id, query.history + branch)
        edge = table.get(key)
        if edge and edge.query == query and edge == REGISTERED.get(key):
            return edge
    return UNSUPPORTED


def _rollout(world: World, pid: str, swap_from: int = 3) -> tuple[tuple[str, TraceEvent], ...]:
    state, history = _root(world), ""
    trace = []
    for depth in range(3):
        x, menu = _menu(state)
        action = POLICIES[pid](x)
        compare_canonical_parity(action, flat_select_action(pid, x))
        choice = menu.index(action)
        bit = world.outcomes[int("1" + history, 2) - 1][choice]
        if depth >= swap_from:
            bit = "1" if bit == "0" else "0"
        history += str(choice)
        state, event = step(state, action, _respond(state, action, bit),
                            canonical_semantic_hash((world.name, history)))
        trace.append((history, event))
    return tuple(trace)


def future_swap_changes() -> int:
    changes = 0
    for world, pid in product(WORLDS, POLICIES):
        original = _rollout(world, pid)
        for depth in range(3):
            swapped = _rollout(world, pid, depth)
            if original[depth][1].observation == swapped[depth][1].observation:
                raise AssertionError("counterfactual did not change the future")
            # The decision at depth is also made before seeing that response.
            changes += sum(original[i][1].action != swapped[i][1].action for i in range(depth + 1))
    return changes


def exhaustive_audit(table: Tape = REGISTERED) -> AuditResult | str:
    # Fail the entire support check before executing or scoring even one edge.
    if table.keys() != REGISTERED.keys() or any(
        supported_replay(table, e.query) == UNSUPPORTED for e in REGISTERED.values()
    ):
        return UNSUPPORTED
    visited = {(w.name, h) for w, pid in product(WORLDS, POLICIES) for h, _ in _rollout(w, pid)}
    nodes = set()
    count = 0
    for world in WORLDS:
        for child in HISTORIES[1:]:
            # Start afresh even for prefixes that have already been verified.
            state = _root(world)
            flat = FlatState({c.claim_id: c for c in state.claims}, {"ctx": state.contexts[0]},
                             {"w": state.evidence[0]}, budgets_tbl={"episode": 1},
                             prior_offered=True, log_tbl={0: state.audit[0]})
            compare_canonical_parity(state, flat)
            nodes.add((world.name, ""))
            history = ""
            for branch in child:
                action = _menu(state)[1][int(branch)]
                token = canonical_semantic_hash((world.name, history + branch))
                query = Query(world.name, history, state.contexts[0].digest, state.budget.remaining,
                              action, token)
                edge = supported_replay(table, query)
                if edge == UNSUPPORTED:
                    return UNSUPPORTED
                bit = world.outcomes[int("1" + history, 2) - 1][int(branch)]
                obs = _respond(state, action, bit)
                compare_canonical_parity(edge.observation, obs)
                state, _ = step(state, action, obs, token)
                flat, _ = flat_step(flat, action, edge.observation, token)
                compare_canonical_parity(edge.successor, state)
                compare_canonical_parity(state, flat)
                history += branch
            nodes.add((world.name, child))
            count += 1
    changes = future_swap_changes()
    if changes or len(nodes) != 60 or count != 56:
        raise AssertionError("incomplete or anticipatory replay")
    return AuditResult(len(nodes), count, count - len(visited), changes)


def signed_score_sentinel() -> dict[str, UpdaterResult]:
    """An analytic eight-policy oracle, independent of the exhaustive histories."""
    neg = CheckedLink("q", "minus", "mn", cached=True)
    pos = CheckedLink("q", "plus", "mp")
    x = VisibleFeatures(prior_offered=True, claim_id="q", unprobed_slot="s", checked_neg_link=neg)
    y = replace(x, checked_neg_link=None, checked_pos_link=pos)
    a = Decision(x, ActionTuple("REUSE_WITNESS", "q", "minus", "mn"))
    b = Decision(y, ActionTuple("REUSE_WITNESS", "q", "plus", "mp"))
    first = Episode((a,), Fraction(1, 2), Fraction())
    second = Episode((b,), Fraction(-1, 4), Fraction())
    irrelevant = replace(x, checked_neg_link=replace(neg, target_claim="other"))
    cases = {
        "full": (1, first, second, Fraction(1, 4), "P000"),
        "masked": (0, first, second, Fraction(-1, 4), "P100"),
        "irrelevant": (1, replace(first, decisions=(Decision(irrelevant, a.action),)),
                       second, Fraction(-1, 4), "P100"),
        "nonnegative": (1, first, replace(second, reward=Fraction(1, 4)), Fraction(3, 4), "P000"),
    }
    results = {}
    for label, (z, left, right, value, winner) in cases.items():
        expected = {f"P{i:03b}": value if i < 4 else Fraction() for i in range(8)}
        core = update_policy("P000", (left, right), z)
        flat = flat_update_policy("P000", (left, right), z)
        for result in (core, flat):
            if result.scores != expected or result.winner != winner:
                raise AssertionError(f"wrong sentinel scores or checkpoint for {label}")
        compare_canonical_parity(core, flat)
        results[label] = core
    return results
