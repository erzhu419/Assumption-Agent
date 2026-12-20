"""Relational M0 reference. Only the immutable wire types and codec are shared."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations, product
from types import MappingProxyType

from ..core.betting import BettingProcess, RegisteredTest, TestAllocationRegistry
from ..core.schema import (
    ActionTuple, CheckedLink, ClaimRecord, ContextRecord, Episode, EvidenceRecord,
    EvidenceStatus as S, ObservationRecord, TraceEvent, UpdaterResult, VerifierReceipt,
    VisibleFeatures, canonical_json, canonical_semantic_hash,
)

policy_tbl = MappingProxyType({f"P{i:03b}": row for i, row in enumerate(product((0, 1), repeat=3))})
_COST = {"ABSTAIN_OR_STOP": 0, "OFFER_PRIOR": 1, "ATTEMPT_CANDIDATE": 2, "REQUEST_PROBE": 2,
         "REUSE_WITNESS": 2, "RESTRICT_AND_REVERIFY": 3, "EXTEND_ONCE": 4}
_DIRECTIONS = {S.T_PLUS_CERT: "SOURCE_IMPLIES_TARGET", S.T_MINUS_C0: "TARGET_IMPLIES_SOURCE"}


@dataclass(frozen=True)
class FlatState:
    claims_tbl: dict[str, ClaimRecord]
    contexts_tbl: dict[str, ContextRecord]
    evidence_tbl: dict[str, EvidenceRecord] = field(default_factory=dict)
    deps_tbl: dict[tuple[str, str], str] = field(default_factory=dict)
    budgets_tbl: dict[str, int] = field(default_factory=lambda: {"episode": 0})
    versions_tbl: dict[str, str] = field(default_factory=dict)
    maps_tbl: dict[tuple[str, str, str], VerifierReceipt] = field(default_factory=dict)
    revoked: tuple[str, ...] = ()
    prior_offered: bool = False
    probed_slots: tuple[str, ...] = ()
    extension_used: bool = False
    terminal: str | None = None
    log_tbl: dict[int, TraceEvent] = field(default_factory=dict)
    tests_tbl: dict[int, RegisteredTest] = field(default_factory=dict)

    def snapshot(self) -> dict:
        """Project rows into the common wire order, preserving event order."""
        return dict(
            claims=tuple(self.claims_tbl.values()), contexts=tuple(self.contexts_tbl.values()),
            evidence=tuple(self.evidence_tbl.values()),
            dependencies=tuple(dict(child_id=c, parent_id=p, version=v)
                               for (c, p), v in self.deps_tbl.items()),
            external_versions=tuple(self.versions_tbl.items()), revoked=self.revoked,
            cached_maps=tuple(self.maps_tbl.values()), budget={"spent": self.budgets_tbl["episode"]},
            prior_offered=self.prior_offered, probed_slots=self.probed_slots,
            extension_used=self.extension_used, terminal=self.terminal, audit=tuple(self.log_tbl.values()),
            registered_tests=tuple(self.tests_tbl.values()),
        )


def _join_versions(t: FlatState) -> dict[str, str]:
    """Least fixed point of certified rows whose complete parent joins succeed."""
    live = {k: v for k, v in t.versions_tbl.items() if k not in t.revoked and v}
    while True:
        before = len(live)
        for key, e in t.evidence_tbl.items():
            if key in live or key in t.revoked or e.status not in _DIRECTIONS or not e.receipt:
                continue
            r = e.receipt
            if (not isinstance(r, VerifierReceipt) or r.verified is not True or
                    (r.status, r.context_digest, r.claim_id) != (e.status, e.context_digest, e.claim_id)):
                continue
            c = t.claims_tbl[e.claim_id]
            parents = {(p, v) for (child, p), v in t.deps_tbl.items() if child == key}
            if (t.contexts_tbl[c.context_id].digest == e.context_digest
                    and parents == set(e.receipt.dependencies) and parents <= live.items()):
                live[key] = canonical_semantic_hash(e)
        if len(live) == before:
            return live


def _paid_maps(t: FlatState, live: dict[str, str]) -> dict:
    paid = {}
    for row in t.log_tbl.values():
        a = row.action
        key = (a.guard_id, a.claim_id, a.witness_id)
        r = t.maps_tbl.get(key)
        if (a.op == "REUSE_WITNESS" and row.charged == 2 and r and row.verdict == r.status
                and row.observation and row.observation.receipt == r and row.evidence_id in live
                and t.evidence_tbl[row.evidence_id].receipt == r):
            paid[key] = (row.evidence_id, live[row.evidence_id])
    return paid


def _purge(t: FlatState, expired: set[str]) -> FlatState:
    while True:
        children = {child for child, parent in t.deps_tbl if parent in expired}
        if children <= expired:
            break
        expired |= children
    rows = {k: replace(v, status=S.STALE) if k in expired else v for k, v in t.evidence_tbl.items()}
    t = replace(t, evidence_tbl=rows)
    live = _join_versions(t)
    paid = _paid_maps(t, live)
    maps = {k: r for k, r in t.maps_tbl.items() if k in paid}
    return replace(t, maps_tbl=maps)


def flat_revoke_dependency(t: FlatState, key: str) -> FlatState:
    if key in t.revoked:
        return t
    return _purge(replace(t, revoked=t.revoked + (key,)), {key})


def flat_update_context(t: FlatState, key: str, digest: str) -> FlatState:
    if t.contexts_tbl[key].digest == digest:
        return t
    t = replace(t, contexts_tbl={**t.contexts_tbl, key: ContextRecord(key, digest)})
    return _purge(t, {k for k, e in t.evidence_tbl.items()
                      if t.contexts_tbl[t.claims_tbl[e.claim_id].context_id].digest != e.context_digest})


def _proof_join(t: FlatState, a: ActionTuple, r: VerifierReceipt, live: dict[str, str]) -> bool:
    c = t.claims_tbl.get(a.claim_id)
    if not c or r.verified is not True or not r.receipt_id or not r.context_digest:
        return False
    level = "CLAIM"
    if c.param_id is not None:
        level = "PARAMETER"
    elif c.family_id is not None and r.status == S.T_MINUS_C0:
        level = "FAMILY_UNIVERSAL"
    target = (c.claim_id, t.contexts_tbl[c.context_id].digest, c.family_id, c.param_id, level, c.guard_id)
    if target != (r.claim_id, r.context_digest, r.family_id, r.param_id, r.scope_level, r.guard_id):
        return False
    if r.map_targets and (a.op != "REUSE_WITNESS" or a.claim_id not in r.map_targets):
        return False
    if r.status == S.T_PLUS_CERT and r.guard_id is not None:
        if any(check is not True for check in (r.guard_admissible, r.core_covered, r.core_nonempty)):
            return False
        if r.strict_narrowing and not r.excluded_witness:
            return False
    parents = dict(r.dependencies)
    if len(parents) != len(r.dependencies) or not parents.items() <= live.items():
        return False
    if a.op == "REUSE_WITNESS":
        e = t.evidence_tbl.get(a.witness_id)
        return bool(e and e.claim_id != c.claim_id and e.status == r.status
                    and (e.evidence_id, r.receipt_id) == (r.witness_id, a.guard_id)
                    and e.evidence_id in parents and r.translation_checked is True and r.entailment_checked is True
                    and r.direction == _DIRECTIONS[e.status]
                    and (r.status == S.T_PLUS_CERT or r.neg_rechecked is True))
    if (r.witness_id, r.direction, a.witness_id) != (None, None, None):
        return False
    if a.op == "RESTRICT_AND_REVERIFY":
        return bool(r.status == S.T_PLUS_CERT and c.guard_id and a.guard_id == c.guard_id)
    return (c.guard_id is None and a.guard_id is None and
            a.op in {"ATTEMPT_CANDIDATE", "REQUEST_PROBE", "EXTEND_ONCE"})


def _test_join(t: FlatState, bet: BettingProcess,
               registry: TestAllocationRegistry | None) -> RegisteredTest | None:
    saved = t.tests_tbl.get(bet.j)
    head = registry.snapshot(bet, saved) if isinstance(registry, TestAllocationRegistry) else None
    if not head or len(head.blocks) != bet.n:
        return None
    n = saved.process.n if saved else 0
    if bet.n <= n:
        return None
    if saved:
        old = saved.process
        if (old.m_j, old.archive_size, old.p, old.stake) != (
                bet.m_j, bet.archive_size, bet.p, bet.history[n][0]):
            return None
        if (saved.blocks, old.history) != (head.blocks[:n], bet.history[:n]):
            return None
    used = {block for row in t.tests_tbl.values() for block in row.blocks}
    return head if used.isdisjoint(head.blocks[n:]) else None


def flat_step(t: FlatState, action: ActionTuple, obs: ObservationRecord,
              rng_token: str, *, registry: TestAllocationRegistry | None = None) -> tuple[FlatState, TraceEvent]:
    if t.terminal:
        raise ValueError("closed episode")
    op = action.op
    live = _join_versions(t)
    expired = {key for key, e in t.evidence_tbl.items()
               if e.status in _DIRECTIONS and key not in live}
    if expired or t.maps_tbl:
        t = _purge(t, expired)
    key = (action.guard_id, action.claim_id, action.witness_id)
    cache = None
    if op == "REUSE_WITNESS":
        for mid, target, witness in t.maps_tbl:
            if (mid, witness) != (action.guard_id, action.witness_id):
                continue
            proof = t.maps_tbl[mid, target, witness]
            if target != action.claim_id:
                if action.claim_id not in proof.map_targets:
                    continue
                parent = _paid_maps(t, live)[mid, target, witness]
                proof = replace(proof, claim_id=action.claim_id, dependencies=(*proof.dependencies, parent))
            if proof.status in _DIRECTIONS and _proof_join(t, action, proof, live):
                cache = proof
                break
    price = 1 if cache else _COST[op]
    spent = t.budgets_tbl["episode"]
    blocked = spent + price > 16
    debit = 0 if blocked else price
    t = replace(t, budgets_tbl={"episode": spent + debit})
    seq = len(t.log_tbl)

    def log(code: str, eid: str | None = None):
        terminal = code if code in {"BUDGET_EXHAUSTED", "ABSTAIN_OR_STOP", "HALT_INCONSISTENCY"} else None
        row = TraceEvent(action, rng_token, None if blocked else obs, code, debit, spent + debit, eid)
        return replace(t, terminal=terminal, log_tbl={**t.log_tbl, seq: row}), row

    if blocked:
        return log("BUDGET_EXHAUSTED")
    if op == "ABSTAIN_OR_STOP":
        return log(op)
    if op == "OFFER_PRIOR" and t.prior_offered:
        return log("ALREADY_OFFERED")
    if op == "EXTEND_ONCE" and t.extension_used:
        return log("ALREADY_EXTENDED")
    t = replace(t, prior_offered=t.prior_offered or op == "OFFER_PRIOR",
                extension_used=t.extension_used or op == "EXTEND_ONCE")
    if obs.outcome != "OK":
        return log("UNKNOWN" if obs.outcome == "UNAVAILABLE" else "OBS_RAW")
    if op == "REQUEST_PROBE":
        if not obs.probe_slot or obs.probe_slot != action.probe_slot or obs.probe_slot in t.probed_slots:
            return log("PROBE_REFUSED")
        t = replace(t, probed_slots=(*t.probed_slots, obs.probe_slot))
    elif obs.probe_slot is not None:
        return log("PROBE_REFUSED")

    if obs.receipt is not None and not isinstance(obs.receipt, VerifierReceipt):
        return log("PROMOTION_DENIED")
    r = obs.receipt
    if r is None and cache and cache == t.maps_tbl.get(key):
        r = cache
    status = r.status if r and obs.status == S.UNKNOWN else obs.status
    if not isinstance(status, S) or status == S.STALE:
        return log("PROMOTION_DENIED")
    if obs.bet is not None:
        if not isinstance(obs.bet, BettingProcess):
            return log("PROMOTION_DENIED")
        soft = obs.bet.status
        expected = S.UNKNOWN if obs.bet.first_crossing_step is None else S.S_MINUS_STAT
        if r or soft is not expected or status not in (S.UNKNOWN, soft):
            return log("PROMOTION_DENIED")
        registered = _test_join(t, obs.bet, registry)
        if registered is None:
            return log("PROMOTION_DENIED")
        status = soft
    elif status == S.S_MINUS_STAT:
        return log("PROMOTION_DENIED")
    if r or status in _DIRECTIONS or op in ("REUSE_WITNESS", "RESTRICT_AND_REVERIFY"):
        if (not r or status not in _DIRECTIONS or status != r.status
                or (cache and r != cache)
                or not _proof_join(t, action, r, live)):
            return log("TRANSPORT_REFUSED" if op == "REUSE_WITNESS" else "PROMOTION_DENIED")
    if obs.bet is not None:
        t = replace(t, tests_tbl={**t.tests_tbl, obs.bet.j: registered})
    if status == S.UNKNOWN or action.claim_id not in t.claims_tbl:
        return log(status.value)

    c = t.claims_tbl[action.claim_id]
    digest = t.contexts_tbl[c.context_id].digest
    eid = canonical_semantic_hash([seq, action, obs, rng_token, digest])
    row = EvidenceRecord(eid, c.claim_id, digest, status, r)
    parents = {(eid, k): v for k, v in r.dependencies} if r else {}
    t = replace(t, evidence_tbl={**t.evidence_tbl, eid: row}, deps_tbl={**t.deps_tbl, **parents})
    if op == "REUSE_WITNESS" and not cache:
        t = replace(t, maps_tbl={**t.maps_tbl, key: r})
    opposite = status in _DIRECTIONS and any(
        e.evidence_id in live and (e.claim_id, e.context_digest) == (c.claim_id, digest)
        and e.status != status for e in t.evidence_tbl.values())
    return log("HALT_INCONSISTENCY" if opposite else status.value, eid)


def flat_select_action(policy_id: str, x: VisibleFeatures) -> ActionTuple:
    """Select the first affordable row of the priority-ordered action relation."""
    probe_first, extend_first, late = policy_tbl[policy_id]
    rows: list[tuple[int, int, ActionTuple]] = []
    if not x.prior_offered:
        rows.append((0, 1, ActionTuple("OFFER_PRIOR", x.pending_prior or "NULL_PRIOR")))
    probe = ActionTuple("REQUEST_PROBE", probe_slot=x.unprobed_slot)
    if x.claim_id is not None and not x.resolved:
        for rank, link in ((10, x.checked_neg_link), (20, x.checked_pos_link)):
            if isinstance(link, CheckedLink) and link.live and x.claim_id == link.target_claim:
                if probe_first and x.unprobed_slot is not None:
                    rows.append((rank, 2, probe))
                reuse = ActionTuple("REUSE_WITNESS", link.target_claim, link.witness_id, link.map_receipt)
                rows.append((rank + 1, 2 - int(link.cached), reuse))
        proposal = x.unverified_neg_proposal
        if proposal and x.claim_id == proposal.target_claim:
            rows.append((25, 2, ActionTuple("REUSE_WITNESS", x.claim_id, proposal.witness_id, proposal.map_id)))
        if x.needs_revision and x.guard_id is not None:
            repair = ActionTuple("RESTRICT_AND_REVERIFY", x.claim_id, guard_id=x.guard_id)
            rows.append((30 + extend_first, 3, repair))
        if x.needs_revision and x.extension_id is not None and not x.extension_used:
            rows.append((31 - extend_first, 4, ActionTuple("EXTEND_ONCE", x.extension_id)))
        if x.untried:
            rows.append((60, 2, ActionTuple("ATTEMPT_CANDIDATE", x.claim_id)))
    if not late and (x.risk_flag or (x.fallback_better and x.budget <= 4)):
        rows.append((40, 0, ActionTuple("ABSTAIN_OR_STOP", "EARLY_DEFER")))
    if x.unprobed_slot is not None:
        rows.append((50, 2, probe))
    rows.append((70, 0, ActionTuple("ABSTAIN_OR_STOP", "NO_LEGAL_ACTION")))
    return min((row for row in rows if row[1] <= x.budget), key=lambda row: row[0])[2]


def flat_update_policy(incumbent_id: str, episodes: Iterable[Episode], z: int) -> UpdaterResult:
    if z not in (0, 1) or incumbent_id not in policy_tbl:
        raise ValueError("unknown policy or view")
    examples = [(d.features, d.action, (e.reward - e.baseline) / len(e.decisions))
                for e in episodes for d in e.decisions]
    scores = {}
    for view, pid in product((0, 1), policy_tbl):
        scores[view, pid] = sum((
            weight for x, action, weight in examples
            if flat_select_action(pid, x if view else replace(x, checked_neg_link="MASKED_NEG_LINK")) == action
        ), Fraction())
    selected = {pid: scores[z, pid] for pid in policy_tbl}
    order = sorted(policy_tbl, key=lambda p: (-selected[p], p != incumbent_id, p))
    tied = tuple(p for p in order if selected[p] == selected[order[0]])
    margins = {f"{p}-{q}": (scores[1, p] - scores[1, q]) - (scores[0, p] - scores[0, q])
               for p, q in combinations(policy_tbl, 2)}
    return UpdaterResult(selected, tied, order[0], margins)


def compare_canonical_parity(core_report: object, flat_report: object) -> None:
    if isinstance(flat_report, FlatState):
        flat_report = flat_report.snapshot()
    if canonical_json(core_report) != canonical_json(flat_report):
        raise AssertionError(f"semantic mismatch {canonical_semantic_hash(core_report)} "
                             f"!= {canonical_semantic_hash(flat_report)}")


def run_parity_fault_injections() -> dict[str, tuple[bool, bool]]:
    """Both the hand-specified two-step oracle and full comparison must reject each fault."""
    t = FlatState({k: ClaimRecord(k, "c") for k in ("q", "target")}, {"c": ContextRecord("c", "d")})
    proof = VerifierReceipt("source", "q", "d", S.T_MINUS_C0, verified=True)
    t, event = flat_step(t, ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(receipt=proof), "0")
    source = t.evidence_tbl[event.evidence_id]
    action = ActionTuple("REUSE_WITNESS", "target", source.evidence_id, "map")
    wrong_way = VerifierReceipt(
        "map", "target", "d", S.T_MINUS_C0, verified=True, witness_id=source.evidence_id,
        dependencies=((source.evidence_id, source.version),), translation_checked=True,
        entailment_checked=True, neg_rechecked=True, direction="SOURCE_IMPLIES_TARGET",
    )
    tape = ObservationRecord(receipt=wrong_way)
    reference, refusal = flat_step(t, action, tape, "1")

    def oracle(result: FlatState) -> None:
        last = result.log_tbl[1]
        if (last.verdict, last.charged, last.spent, result.budgets_tbl["episode"],
                tuple(result.evidence_tbl.values())) != ("TRANSPORT_REFUSED", 2, 4, 4, (source,)):
            raise AssertionError("wrong entailment or charge")

    oracle(reference)
    # Simulate a join that reads the implication backwards, keeping the recorded input fixed.
    flipped = replace(wrong_way, direction="TARGET_IMPLIES_SOURCE")
    wrong, accepted = flat_step(t, action, ObservationRecord(receipt=flipped), "1")
    wrong = replace(wrong, log_tbl={0: event, 1: replace(accepted, observation=tape)})
    underpaid = replace(reference, budgets_tbl={"episode": 3},
                        log_tbl={0: event, 1: replace(refusal, charged=1, spent=3)})
    caught = {}
    for name, faulty in (("entailment", wrong), ("debit", underpaid)):
        for check in (oracle, lambda report: compare_canonical_parity(reference.snapshot(), report)):
            try:
                check(faulty)
            except AssertionError:
                continue
            raise AssertionError(f"undetected {name} fault")
        caught[name] = (True, True)
    return caught
