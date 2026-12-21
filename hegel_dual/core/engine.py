"""Episode transitions with a shared prospective allocation authority. The checker supplies receipts, never policy code."""

from collections import defaultdict
from dataclasses import replace
from types import MappingProxyType

from .betting import BettingProcess, RegisteredTest, TestAllocationRegistry
from .schema import (
    EPISODE_BUDGET_CAP, ActionTuple, BudgetRecord, CheckedLink, ClaimRecord, ContextRecord, CoreState,
    DependencyEdge, EvidenceRecord, EvidenceStatus as S, MapProposal, ObservationRecord,
    StatisticalTestDescriptor, TraceEvent, VerifierReceipt,
    Versions, canonical_semantic_hash,
)

WORK_UNITS = MappingProxyType({
    "OFFER_PRIOR": 1, "REQUEST_PROBE": 2, "ATTEMPT_CANDIDATE": 2,
    "REUSE_WITNESS": 2, "RESTRICT_AND_REVERIFY": 3, "EXTEND_ONCE": 4,
    "ABSTAIN_OR_STOP": 0,
})
_HARD = (S.T_PLUS_CERT, S.T_MINUS_C0)


def _current(state: CoreState, evidence: EvidenceRecord) -> bool:
    claim = next((c for c in state.claims if c.claim_id == evidence.claim_id), None)
    return bool(claim and ContextRecord(claim.context_id, evidence.context_digest) in state.contexts)


def _live(state: CoreState, dependencies: Versions) -> bool:
    """Check the complete upstream closure again, even for prechecked maps."""
    sources = {e.evidence_id: e for e in state.evidence}
    claims = {f"claim:{c.claim_id}": c.claim_version for c in state.claims}
    external = dict(state.external_versions)
    pending = list(dependencies)
    seen = set()
    while pending:
        key, version = pending.pop()
        if key in state.revoked or not version:
            return False
        if key.startswith("claim:"):
            if claims.get(key) != version:
                return False
            continue
        if key in external:
            if external[key] != version:
                return False
            continue
        e = sources.get(key)
        if not e or e.status not in _HARD or e.version != version or not _current(state, e):
            return False
        if key not in seen:
            proof = e.receipt
            if (not isinstance(proof, VerifierReceipt) or proof.verified is not True
                    or (proof.claim_id, proof.context_digest, proof.status) !=
                    (e.claim_id, e.context_digest, e.status)):
                return False
            stored = {(d.parent_id, d.version) for d in state.dependencies if d.child_id == key}
            if stored != set(proof.dependencies):
                return False
            seen.add(key)
            pending.extend(proof.dependencies)
    return True


def _map_evidence(state: CoreState, r: VerifierReceipt) -> EvidenceRecord | None:
    original = ActionTuple("REUSE_WITNESS", r.claim_id, r.witness_id, r.receipt_id)
    paid = {e.evidence_id for e in state.audit if e.action == original and e.charged == 2
            and e.verdict == r.status and e.observation and e.observation.receipt == r}
    return next((e for e in state.evidence if e.evidence_id in paid and e.receipt == r
                 and _live(state, ((e.evidence_id, e.version),))), None)


def _expire(state: CoreState, roots: set[str]) -> CoreState:
    children: dict[str, list[str]] = defaultdict(list)
    for edge in state.dependencies:
        children[edge.parent_id].append(edge.child_id)
    stale = set()
    pending = list(roots)
    while pending:
        key = pending.pop()
        if key not in stale:
            stale.add(key)
            pending.extend(children[key])
    evidence = tuple(replace(e, status=S.STALE) if e.evidence_id in stale else e
                     for e in state.evidence)
    state = replace(state, evidence=evidence)
    return replace(state, cached_maps=tuple(r for r in state.cached_maps if _map_evidence(state, r)))


def revoke_dependency(state: CoreState, dependency_id: str) -> CoreState:
    if dependency_id in state.revoked:
        return state
    return _expire(replace(state, revoked=state.revoked + (dependency_id,)), {dependency_id})


def update_context(state: CoreState, context_id: str, digest: str) -> CoreState:
    contexts = {c.context_id: c for c in state.contexts}
    current = contexts.get(context_id)
    if current is not None:
        if current.digest == digest:
            return state
        contexts[context_id] = ContextRecord(context_id, digest)
        state = replace(state, contexts=tuple(contexts.values()))
    return _expire(state, {e.evidence_id for e in state.evidence if not _current(state, e)})


def certified_map(state: CoreState, action: ActionTuple) -> VerifierReceipt | None:
    """Return the required application of a paid, still-live map for this target."""
    if action.op != "REUSE_WITNESS":
        return None
    claim = next((c for c in state.claims if c.claim_id == action.claim_id), None)
    for r in state.certified_maps:
        if not claim or r.status not in _HARD or (
                r.claim_id != claim.claim_id and claim.claim_id not in r.map_targets):
            continue
        paid = _map_evidence(state, r)
        if not paid:
            continue
        # Revoking the original certification also expires later applications.
        instance = r if claim.claim_id == r.claim_id else replace(
            r, claim_id=claim.claim_id, dependencies=(*r.dependencies, (paid.evidence_id, paid.version)))
        if _permitted(state, action, claim, instance):
            return instance
    return None


def negative_frontier(state: CoreState, target: str, witness: str, map_id: str):
    """Only a prior successful verification can turn a proposal into a link."""
    action = ActionTuple("REUSE_WITNESS", target, witness, map_id)
    receipt = certified_map(state, action)
    if receipt and receipt.status == S.T_MINUS_C0:
        return dict(checked_neg_link=CheckedLink(target, witness, map_id, cached=True))
    return dict(unverified_neg_proposal=MapProposal(target, witness, map_id))


def _bound(state: CoreState, claim: ClaimRecord, r: VerifierReceipt) -> bool:
    if not (r.verified is True and r.receipt_id and r.context_digest and r.claim_id == claim.claim_id
            and ContextRecord(claim.context_id, r.context_digest) in state.contexts):
        return False
    if (claim.family_id, claim.param_id) != (r.family_id, r.param_id):
        return False
    if claim.param_id is not None:
        if r.scope_level != "PARAMETER":
            return False
    elif claim.family_id is not None and r.status == S.T_MINUS_C0:
        if r.scope_level != "FAMILY_UNIVERSAL":
            return False
    elif r.scope_level != "CLAIM":
        return False
    return len(dict(r.dependencies)) == len(r.dependencies) and _live(state, r.dependencies)


def _transport(state: CoreState, action: ActionTuple, r: VerifierReceipt) -> bool:
    source = next((e for e in state.evidence if e.evidence_id == action.witness_id), None)
    if not (source and source.claim_id != action.claim_id and source.status == r.status
            and r.witness_id == source.evidence_id and r.receipt_id == action.guard_id
            and (source.evidence_id, source.version) in r.dependencies
            and r.translation_checked is True and r.entailment_checked is True):
        return False
    if source.status == S.T_PLUS_CERT:
        return r.direction == "SOURCE_IMPLIES_TARGET"
    return r.direction == "TARGET_IMPLIES_SOURCE" and r.neg_rechecked is True


def _permitted(state: CoreState, action: ActionTuple, claim: ClaimRecord,
               r: VerifierReceipt) -> bool:
    if not _bound(state, claim, r):
        return False
    if r.map_targets and (action.op != "REUSE_WITNESS" or claim.claim_id not in r.map_targets):
        return False
    if claim.guard_id != r.guard_id:
        return False
    if claim.guard_id is not None and r.status == S.T_PLUS_CERT:
        if not (r.core_nonempty is True and r.core_covered is True and r.guard_admissible is True
                and (not r.strict_narrowing or r.excluded_witness)):
            return False
    if action.op == "REUSE_WITNESS":
        return _transport(state, action, r)
    if r.witness_id is not None or action.witness_id is not None or r.direction is not None:
        return False
    if action.op == "RESTRICT_AND_REVERIFY":
        return bool(r.status == S.T_PLUS_CERT and action.guard_id and action.guard_id == claim.guard_id)
    return (action.guard_id is None and claim.guard_id is None
            and action.op in ("ATTEMPT_CANDIDATE", "REQUEST_PROBE", "EXTEND_ONCE"))


def _advance_test(state: CoreState, claim: ClaimRecord | None, process: BettingProcess,
                  registry: TestAllocationRegistry | None) -> tuple[RegisteredTest, ...] | None:
    if (type(registry) is not TestAllocationRegistry or registry is not state.allocation
            or registry.tape.token is not state.allocation_token
            or not claim or type(process.descriptor) is not StatisticalTestDescriptor):
        return None
    d = process.descriptor
    if (d.experiment_id != state.experiment_id or d.experiment_id != registry.experiment_id
            or d.test_index != process.j or registry.descriptors.get(d.test_index) != d
            or (d.claim_id, d.claim_version, d.param_scope) !=
               (claim.claim_id, claim.claim_version, claim.param_scope)
            or ContextRecord(claim.context_id, d.context_digest) not in state.contexts):
        return None
    entry = registry._admit(process)
    if entry is None:
        return None
    admitted = {row.process.j: row for row in state.registered_tests}
    admitted[process.j] = entry
    return tuple(admitted.values())


def step(state: CoreState, action: ActionTuple, obs: ObservationRecord,
         rng_token: str, *, registry: TestAllocationRegistry | None = None) -> tuple[CoreState, TraceEvent]:
    if state.terminal:
        raise ValueError("episode already closed")
    # An external version may have changed since action selection. Refresh
    # before pricing the cache and before admitting any opposite certificate.
    expired = {e.evidence_id for e in state.evidence if e.status in _HARD
               and not _live(state, ((e.evidence_id, e.version),))}
    if expired or state.cached_maps:
        state = _expire(state, expired)
    op = action.op
    cached = certified_map(state, action)
    cost = 1 if cached else WORK_UNITS[op]
    denied = state.budget.spent + cost > EPISODE_BUDGET_CAP
    charged = 0 if denied else cost
    state = replace(state, budget=BudgetRecord(state.budget.spent + charged))

    def finish(verdict: str, evidence_id: str | None = None, *, close: bool = False):
        event = TraceEvent(action, rng_token, None if denied else obs, verdict, charged,
                           state.budget.spent, evidence_id)
        return replace(state, audit=state.audit + (event,), terminal=verdict if close else None), event

    if denied:
        return finish("BUDGET_EXHAUSTED", close=True)
    if obs.bet is not None and (obs.outcome != "OK" or op not in (
            "ATTEMPT_CANDIDATE", "REQUEST_PROBE", "EXTEND_ONCE")):
        return finish("PROMOTION_DENIED")
    if op == "ABSTAIN_OR_STOP":
        return finish("ABSTAIN_OR_STOP", close=True)
    if op == "OFFER_PRIOR":
        if state.prior_offered:
            return finish("ALREADY_OFFERED")
        state = replace(state, prior_offered=True)
    if op == "EXTEND_ONCE":
        if state.extension_used:
            return finish("ALREADY_EXTENDED")
        state = replace(state, extension_used=True)
    if obs.outcome != "OK":
        return finish("UNKNOWN" if obs.outcome == "UNAVAILABLE" else "OBS_RAW")
    if op == "REQUEST_PROBE":
        if not action.probe_slot or action.probe_slot != obs.probe_slot or action.probe_slot in state.probed_slots:
            return finish("PROMOTION_DENIED" if obs.bet is not None else "PROBE_REFUSED")
        state = replace(state, probed_slots=state.probed_slots + (action.probe_slot,))
    elif obs.probe_slot is not None:
        return finish("PROMOTION_DENIED" if obs.bet is not None else "PROBE_REFUSED")

    claim = next((c for c in state.claims if c.claim_id == action.claim_id), None)
    if obs.receipt is not None and not isinstance(obs.receipt, VerifierReceipt):
        return finish("PROMOTION_DENIED")
    # A new instance must supply its own checked application of the schema.
    r = obs.receipt or (cached if cached in state.certified_maps else None)
    status = obs.status
    if r and status == S.UNKNOWN:
        status = r.status
    if not isinstance(status, S) or status == S.STALE:
        return finish("PROMOTION_DENIED")
    if obs.bet is not None:
        if type(obs.bet) is not BettingProcess:
            return finish("PROMOTION_DENIED")
        soft = obs.bet.status
        if (r or not isinstance(soft, S) or soft not in (S.S_MINUS_STAT, S.UNKNOWN)
                or (soft == S.S_MINUS_STAT) != (obs.bet.first_crossing_step is not None)
                or status not in (S.UNKNOWN, soft)):
            return finish("PROMOTION_DENIED")
        registered = _advance_test(state, claim, obs.bet, registry)
        if registered is None:
            return finish("PROMOTION_DENIED")
        status = soft
    elif status == S.S_MINUS_STAT:
        return finish("PROMOTION_DENIED")

    if op in ("REUSE_WITNESS", "RESTRICT_AND_REVERIFY") or r or status in _HARD:
        if not (claim and r and status in _HARD and r.status == status
                and (not cached or cached == r) and _permitted(state, action, claim, r)):
            return finish("TRANSPORT_REFUSED" if op == "REUSE_WITNESS" else "PROMOTION_DENIED")
    if obs.bet is not None:
        # Non-crossing blocks also consume their positions and fix the next prefix.
        state = replace(state, registered_tests=registered)
    if status == S.UNKNOWN or not claim:
        return finish(status.value)

    digest = next(c.digest for c in state.contexts if c.context_id == claim.context_id)
    eid = canonical_semantic_hash((len(state.audit), action, obs, rng_token, digest))
    record = EvidenceRecord(eid, claim.claim_id, digest, status, r)
    edges = tuple(DependencyEdge(eid, key, version) for key, version in r.dependencies) if r else ()
    conflict = status in _HARD and any(
        e.claim_id == claim.claim_id and e.context_digest == digest
        and e.status in _HARD and e.status != status
        and _live(state, ((e.evidence_id, e.version),)) for e in state.evidence
    )
    maps = state.cached_maps
    if op == "REUSE_WITNESS" and r and not cached:
        entries = {(m.receipt_id, m.claim_id, m.witness_id): m for m in maps}
        entries[r.receipt_id, r.claim_id, r.witness_id] = r
        maps = tuple(entries.values())
    state = replace(state, evidence=state.evidence + (record,),
                    dependencies=state.dependencies + edges, cached_maps=maps)
    if conflict:
        return finish("HALT_INCONSISTENCY", eid, close=True)
    return finish(status.value, eid)
