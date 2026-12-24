"""M0 Build 1. No archives, external services or native benchmark inputs."""

import ast
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from threading import Barrier

import pytest

from hegel_dual.adapters import PairedExecution, reference_ledger
from hegel_dual.controls import flat_exact as flat
from hegel_dual.core.betting import BettingProcess, StatisticalTestDescriptor, TestAllocationRegistry, alpha_spend
from hegel_dual.core.engine import (
    EPISODE_BUDGET_CAP, WORK_UNITS, revoke_dependency, step, update_context,
)
from hegel_dual.core.schema import (
    ActionTuple, BudgetRecord, CheckedLink, ClaimRecord, ContextRecord, CoreState,
    Decision, Episode, EvidenceRecord, EvidenceStatus as S, ObservationRecord, VerifierReceipt,
    VisibleFeatures, canonical_json, canonical_semantic_hash,
)
from hegel_dual.policy.policies import (
    MASKED_NEG_LINK, POLICIES, P000, P001, P010, P100, mask_training_view, select_action,
)
from hegel_dual.policy.updater import combine_episode_multisets, update_policy
from hegel_dual.worlds.finite_worlds import (
    HISTORIES, REGISTERED, UNSUPPORTED, WORLDS, exhaustive_audit, signed_score_sentinel,
    supported_replay,
)

ROOT = Path(__file__).resolve().parents[2]
PLUS, MINUS = S.T_PLUS_CERT, S.T_MINUS_C0


class Pair:
    """Compare the entire semantic state after every step, even on rejected actions."""

    def __init__(self, *extra, spent=0, allocation=None):
        claims = (ClaimRecord("q", "src"), ClaimRecord("t", "dst"), ClaimRecord("g", "dst"),
                  ClaimRecord("sibling", "dst"), *extra)
        contexts = (ContextRecord("src", "d0"), ContextRecord("dst", "d1"))
        self.s = CoreState(claims, contexts, budget=BudgetRecord(spent),
                           external_versions=(("lib", "v1"),), allocation=allocation)
        self.f = flat.FlatState({q.claim_id: q for q in claims}, {c.context_id: c for c in contexts},
                                budgets_tbl={"episode": spent}, versions_tbl={"lib": "v1"},
                                allocation=reference_ledger(allocation), alloc_experiment_id=self.s.experiment_id,
                                alloc_token=self.s.allocation_token)

    def run(self, action, obs=ObservationRecord(), *, registry=None):
        token = str(len(self.s.audit))
        self.s, event = step(self.s, action, obs, token, registry=registry)
        self.f, other = flat.flat_step(self.f, action, obs, token, tape=registry.tape if registry else None)
        flat.compare_canonical_parity(self.s, self.f)
        assert event == other
        return event

    def prove(self, q="q", sign=MINUS, **kwargs):
        r = VerifierReceipt("p", q, "d0" if q == "q" else "d1", sign, verified=True, **kwargs)
        return self.run(ActionTuple("ATTEMPT_CANDIDATE", q), ObservationRecord(receipt=r))


def transport(source, target="t", map_id="m"):
    neg = source.status == MINUS
    r = VerifierReceipt(
        map_id, target, "d1", source.status, verified=True, witness_id=source.evidence_id,
        dependencies=((source.evidence_id, source.version),), translation_checked=True,
        entailment_checked=True, neg_rechecked=neg,
        direction="TARGET_IMPLIES_SOURCE" if neg else "SOURCE_IMPLIES_TARGET",
    )
    return ActionTuple("REUSE_WITNESS", target, source.evidence_id, map_id), r


def test_canonical_wire_format_and_immutability():
    a = ActionTuple("REQUEST_PROBE", probe_slot="g")
    with pytest.raises(FrozenInstanceError):
        a.probe_slot = "other"
    x = {"value": 1.00000000000004, "q": F(3, 7), "meta": {"timestamp": 12, "pid": 1, "host_path": "/x"}}
    y = {"meta": {}, "q": F(3, 7), "value": 1.0}
    assert canonical_json(x) == '{"meta":{},"q":"3/7","value":1.0}'
    assert canonical_semantic_hash(x) == canonical_semantic_hash(y)
    assert canonical_semantic_hash(a) != canonical_semantic_hash(replace(a, probe_slot="b"))
    with pytest.raises(ValueError):
        canonical_json(float("nan"))
    assert Episode((), 0.49999999999999, 0).reward == F(1, 2)
    assert P000(VisibleFeatures(budget=0.99999999999999)).op == "OFFER_PRIOR"


def test_frozen_accounting_and_read_before_reveal():
    assert EPISODE_BUDGET_CAP == 16
    assert dict(WORK_UNITS) == {"OFFER_PRIOR": 1, "REQUEST_PROBE": 2, "ATTEMPT_CANDIDATE": 2,
                                "REUSE_WITNESS": 2, "RESTRICT_AND_REVERIFY": 3, "EXTEND_ONCE": 4,
                                "ABSTAIN_OR_STOP": 0}
    p = Pair()
    assert p.run(P000(VisibleFeatures())).charged == 1
    probe = ActionTuple("REQUEST_PROBE", probe_slot="one")
    obs = ObservationRecord(probe_slot="one")
    assert p.run(ActionTuple("ATTEMPT_CANDIDATE", "q"), obs).verdict == "PROBE_REFUSED"
    assert p.run(probe, replace(obs, probe_slot="two")).verdict == "PROBE_REFUSED"
    assert not p.s.probed_slots
    assert p.run(probe, obs).charged == 2
    assert p.run(probe, obs).verdict == "PROBE_REFUSED"
    assert p.s.probed_slots == ("one",)
    assert p.run(ActionTuple("EXTEND_ONCE", "x"), ObservationRecord(outcome="TIMEOUT")).charged == 4
    assert p.s.extension_used
    assert p.run(ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(outcome="FAILED")).charged == 2
    event = p.run(probe, obs)
    assert (event.charged, event.spent, event.observation, p.s.terminal) == (0, 15, None, "BUDGET_EXHAUSTED")
    with pytest.raises(ValueError):
        step(p.s, probe, obs, "late")


def test_exact_cap_stop_and_extension_once():
    p = Pair(spent=8)
    action = ActionTuple("EXTEND_ONCE", "e")
    assert p.run(action).spent == 12
    assert p.run(action).verdict == "ALREADY_EXTENDED"
    event = p.run(ActionTuple("ABSTAIN_OR_STOP", "NO_LEGAL_ACTION"))
    assert (event.charged, event.spent, p.s.terminal) == (0, 16, "ABSTAIN_OR_STOP")


@pytest.fixture
def registry(request):
    return TestAllocationRegistry(request.node.nodeid)


def descriptor(registry, blocks, *, j=1, stake=10):
    blocks = tuple(blocks)
    return StatisticalTestDescriptor(
        registry.experiment_id, j, "fixed", 1, "q", "v1", (None, None, None), "d0", "mean loss",
        1, "fraction", F(1, 10), stake, blocks, blocks, "predeclared")


def bet(counts, registry):
    b = registry.allocate(descriptor(registry, map(str, range(len(counts))), stake=F(40, 9)))
    for i, count in enumerate(counts):
        b = registry.observe(b.j, str(i), F(count, 14))
    return b


@pytest.mark.parametrize("counts, wealth, alarm", [
    ([0, 0, 0, 2, 14, 14], F(78125, 15309), False),
    ([5] * 6, F(11390625, 117649), True),
])
def test_d02_paths(counts, wealth, alarm, registry):
    b = bet(counts, registry)
    assert b.threshold == 40 and b.wealth == wealth and b.alarm_triggered is alarm
    p = Pair(allocation=registry)
    event = p.run(ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(bet=b), registry=registry)
    assert event.verdict == ("S_MINUS_STAT" if alarm else "UNKNOWN")
    assert all(e.status != MINUS and e.receipt is None for e in p.s.evidence)


def test_d02_latched_first_crossing_spending_and_bounds(registry):
    b = bet([5] * 5, registry)
    assert b.wealth >= 40 and b.first_crossing_step == 5
    falling = b.observe(None).observe(0)
    assert falling.wealth < 40 and falling.alarm_triggered and falling.first_crossing_step == 5
    assert falling.with_stake(0).observe(1).wealth == falling.wealth
    assert BettingProcess(F(1, 10), 2, j=2).threshold == 120
    assert alpha_spend(2, 3) == F(1, 360)
    assert sum(alpha_spend(i) for i in range(1, 100)) == F(99, 2000)
    for bad in (-1, 11):
        with pytest.raises(ValueError):
            b.with_stake(bad)
        with pytest.raises(ValueError):
            b.observe(bad)
    with pytest.raises(ValueError):
        b.positive_support()
    with pytest.raises(ValueError):
        S("S_PLUS_STAT")


def test_d02_without_replacement():
    b = BettingProcess(F(1, 2), 2, archive_size=4)
    assert b.archive_only and b.next_bound == F(1, 2)
    assert '"archive_only":true' in canonical_json(b)
    b = b.observe(1)
    assert b.next_bound == F(1, 3)
    b = b.observe(F(1, 2))
    assert b.next_bound == F(1, 4) and b.wealth == F(8, 3)
    b = b.observe(0).observe(F(1, 2))
    assert b.status == S.UNKNOWN
    with pytest.raises(ValueError):
        b.observe(0)
    assert BettingProcess(F(3, 4), 1, archive_size=2).observe(0).next_bound == 1


def test_betting_rejects_forged_history_and_preserves_stakes(registry):
    with pytest.raises(ValueError):
        BettingProcess(F(1, 10), 1, first_crossing_step=1)
    path = bet([5] * 5, registry).with_stake(3).observe(0)
    assert path.first_crossing_step == 5 and path.history[-1] == (3, 0)
    for changes in (dict(total=0), dict(n=1), dict(wealth=40), dict(first_crossing_step=None),
                    dict(first_crossing_step=6), dict(history=path.history[:-1] + ((11, 0),))):
        with pytest.raises(ValueError):
            replace(path, **changes)


def test_allocation_registry_preserves_ownership_and_wealth_across_forks(registry):
    first = descriptor(registry, (*map(str, range(5)), "failed", "fresh"), stake=F(40, 9))
    registry.allocate(first)
    second = registry.allocate(replace(first, test_index=2))
    registry.declare_unavailable(1, "failed")
    for i in range(5):
        live = registry.observe(1, str(i), F(5, 14))
    fork = registry.fork()
    assert fork.current(1) == live and live.alarm_triggered
    assert second.threshold == 120 and fork.alpha_spent == F(1, 30)
    for process in (first, second.descriptor, replace(first, test_index=3)):
        with pytest.raises(ValueError):
            registry.allocate(process)
    for j in (1, 2):
        with pytest.raises(ValueError):
            fork.observe(j, "0", 1)
    falling = fork.observe(1, "fresh", 0)
    assert registry.current(1) == falling and falling.first_crossing_step == 5
    assert falling.wealth < falling.threshold and falling.n == 6


def test_malformed_bet_cannot_write_alarm_in_either_engine():
    p = Pair()
    fake = EvidenceRecord("fake", "q", "d0", S.S_MINUS_STAT)
    event = p.run(ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(bet=fake))
    assert event.verdict == "PROMOTION_DENIED" and not p.s.evidence


def test_abandoned_branch_denied_twice_in_both_engines(registry):
    first = registry.allocate(descriptor(registry, ("lost", "next")))
    lost = registry.observe(1, "lost", 0)
    branch = first.observe(1).observe(1)
    assert lost.wealth == 0 and branch.status == S.S_MINUS_STAT
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    p = Pair(allocation=registry)
    assert p.run(action, ObservationRecord(bet=lost), registry=registry).verdict == "UNKNOWN"
    # Reject even if the abandoned branch is the first submission to this engine.
    for pair in (p, Pair(allocation=registry)):
        before = pair.s.registered_tests
        for _ in range(2):
            event = pair.run(action, ObservationRecord(bet=branch), registry=registry)
            assert event.verdict == "PROMOTION_DENIED" and not event.evidence_id
            assert not pair.s.evidence and not pair.f.evidence_tbl
            assert pair.s.registered_tests == before
            assert registry.current(1).wealth == 0
    assert p.s.registered_tests[0].process == p.f.tests_tbl[1].process == lost


def test_bet_admission_requires_current_registry_and_strict_history_extension(registry):
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    p = Pair(allocation=registry)
    first = descriptor(registry, ("first", "second", "third"))
    registry.allocate(first)
    one = registry.observe(1, "first", 1)
    two = registry.fork().observe(1, "second", 1)
    assert p.run(action, ObservationRecord(bet=two)).verdict == "PROMOTION_DENIED"
    assert p.run(action, ObservationRecord(bet=one), registry=registry).verdict == "PROMOTION_DENIED"
    assert p.run(action, ObservationRecord(bet=two), registry=registry).verdict == S.S_MINUS_STAT
    assert p.run(action, ObservationRecord(bet=two), registry=registry).verdict == "PROMOTION_DENIED"
    # A fresh ledger cannot change an admitted prefix, reset wealth or recycle a block.
    other = TestAllocationRegistry(registry.experiment_id)
    other.allocate(first)
    other.observe(1, "first", 0)
    other.observe(1, "second", 1)
    reset = other.observe(1, "third", 1)
    assert p.run(action, ObservationRecord(bet=reset), registry=other).verdict == "PROMOTION_DENIED"
    other = TestAllocationRegistry(registry.experiment_id)
    other.allocate(replace(first, test_index=2))
    reused = other.observe(2, "first", 1)
    assert p.run(action, ObservationRecord(bet=reused), registry=other).verdict == "PROMOTION_DENIED"
    assert len(p.s.evidence) == 1 and p.f.tests_tbl[1].process == two
    next_bet = registry.observe(1, "third", 0)
    assert p.run(action, ObservationRecord(bet=next_bet), registry=registry).verdict == S.S_MINUS_STAT
    assert p.f.tests_tbl[1].process == next_bet and next_bet.wealth == 0


def test_new_registry_with_same_prefix_cannot_abandon_failed_observation(registry):
    action = ActionTuple("ATTEMPT_CANDIDATE", "q")
    p = Pair(allocation=registry)
    first = descriptor(registry, ("one", "two"))
    registry.allocate(first)
    head = registry.observe(1, "one", 1)
    assert p.run(action, ObservationRecord(bet=head), registry=registry).verdict == "UNKNOWN"
    lost = registry.observe(1, "two", 0)
    other = TestAllocationRegistry(registry.experiment_id)
    other.allocate(first)
    assert other.observe(1, "one", 1) == head
    abandoned = other.observe(1, "two", 1)
    assert abandoned.status == S.S_MINUS_STAT
    assert p.run(action, ObservationRecord(bet=abandoned), registry=other).verdict == "PROMOTION_DENIED"
    assert p.run(action, ObservationRecord(bet=lost), registry=registry.fork()).verdict == "UNKNOWN"
    assert p.f.tests_tbl[1].process.wealth == 0 and not p.s.evidence


def test_malformed_bet_status_denied_in_both_engines(registry):
    class Malformed(BettingProcess):
        @property
        def status(self):
            return S.OBS_RAW

    d = descriptor(registry, ("fresh",))
    registry.allocate(d)
    registry.observe(1, "fresh", 1)
    bad = Malformed(F(1, 10), 10, descriptor=d).observe(1, block_id="fresh")
    assert bad.status == S.OBS_RAW
    p = Pair(allocation=registry)
    event = p.run(ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(bet=bad), registry=registry)
    assert event.verdict == "PROMOTION_DENIED" and not event.evidence_id
    assert not p.s.evidence and not p.f.evidence_tbl and not p.s.registered_tests


def _stat_pair(registry):
    return PairedExecution(CoreState(
        claims=(ClaimRecord("q", "src"), ClaimRecord("wrapper", "dst", claim_version="v2")),
        contexts=(ContextRecord("src", "d0"), ContextRecord("dst", "d1")), allocation=registry))


def _submit(pair, registry, bet, expected, claim="q", status=S.UNKNOWN):
    authority, ledger = pair.state.allocation, pair.flat.allocation
    before = authority.checkpoint(), pair.state.evidence, pair.state.registered_tests
    tables = (ledger.alloc_heads_tbl.copy(), ledger.alloc_admitted_tbl.copy(),
              ledger.alloc_consumed_blocks_tbl.copy(), ledger.alloc_unavailable_tbl.copy())
    event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", claim), ObservationRecord(status, bet=bet),
                        str(len(pair.state.audit)), registry=registry)
    assert event.verdict == expected
    if expected == "PROMOTION_DENIED":
        assert event.evidence_id is None
        assert before == (authority.checkpoint(), pair.state.evidence, pair.state.registered_tests)
        assert tables == (ledger.alloc_heads_tbl, ledger.alloc_admitted_tbl,
                          ledger.alloc_consumed_blocks_tbl, ledger.alloc_unavailable_tbl)
    else:
        assert ledger.alloc_admitted_tbl[bet.j] == bet.n
        assert authority.admitted[bet.j].process is bet
        assert bool(event.evidence_id) == (expected == S.S_MINUS_STAT)
    assert all(e.status == S.S_MINUS_STAT and not e.receipt for e in pair.state.evidence)


def test_immutable_descriptor_prospective_offers_and_spending(registry):
    d = descriptor(registry, ("a", "b"))
    with pytest.raises(FrozenInstanceError):
        d.claim_version = "v2"
    with pytest.raises(AttributeError):
        registry.experiment_id = "foreign"
    payload = {k: v for k, v in vars(d).items() if k != "descriptor_digest"}
    assert len(payload) == 16 and d.descriptor_digest == canonical_semantic_hash(payload)
    for field, value in dict(experiment_id="other", test_index=2, variant_id="alt", family_size=2,
                             claim_id="wrapper", claim_version="v2", param_scope=("f", "x", None),
                             context_digest="changed", estimand="other", bound=2, units="scaled",
                             null_p=F(1, 11), stake_rule=1, reveal_order=("b", "a")).items():
        assert replace(d, **{field: value}).descriptor_digest != d.descriptor_digest
    for bad in (dict(reveal_order=("a", "a")), dict(block_universe=("a", "a")),
                dict(missingness_policy="retroactive"), dict(stake_rule=11)):
        with pytest.raises(ValueError):
            replace(d, **bad)
    registry.allocate(d)
    with pytest.raises(ValueError):
        registry.allocate(replace(d, claim_id="wrapper"))
    with pytest.raises(ValueError):
        registry.allocate(replace(d, experiment_id="other", test_index=2))
    registry.allocate(replace(d, test_index=2, family_size=3))
    assert registry.alpha_spent == alpha_spend(1) + alpha_spend(2, 3)
    assert set(registry.descriptors) == {1, 2}
    with pytest.raises(TypeError):
        registry.descriptors[1] = d
    registry.observe(1, "a", 0)
    with pytest.raises(ValueError):
        registry.allocate(replace(d, test_index=3))


def test_t2_04a_replacement_on_first_submission_at_second_index(registry):
    authority = registry
    pair = _stat_pair(authority)
    authority.allocate(descriptor(registry, ("x",)))
    d = descriptor(registry, ("a", "b", "c", "d"), j=2)
    authority.allocate(d)
    _submit(pair, authority, authority.observe(1, "x", 1), S.UNKNOWN)
    for block, z in zip(d.reveal_order, (0, 1, 1, 1), strict=True):
        lost = authority.observe(2, block, z)
    other = TestAllocationRegistry(registry.experiment_id)
    other.allocate(d)
    for block in d.reveal_order[:3]:
        substituted = other.observe(2, block, 1)
    assert substituted.wealth == 1000 and not lost.wealth
    _submit(pair, other, substituted, "PROMOTION_DENIED")
    _submit(pair, authority, substituted, "PROMOTION_DENIED")
    assert 2 not in authority.admitted
    _submit(pair, authority, lost, S.UNKNOWN)


def test_t2_04b_same_registry_cannot_rebind_to_wrapper(registry):
    pair = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("a", "b")))
    one = registry.observe(1, "a", 1)
    _submit(pair, registry, one, S.UNKNOWN)
    two = registry.observe(1, "b", 1)
    assert one.wealth == 10 and two.wealth == 100
    _submit(pair, registry, two, "PROMOTION_DENIED", claim="wrapper")
    _submit(pair, registry, two, "PROMOTION_DENIED", status=MINUS)
    _submit(pair, registry, two, S.S_MINUS_STAT)


@pytest.mark.parametrize("same_id", [True, False])
def test_foreign_ledger_denied_before_first_submission(same_id, registry):
    pair = _stat_pair(registry)
    replacement = TestAllocationRegistry(registry.experiment_id if same_id else registry.experiment_id + "-other")
    replacement.allocate(descriptor(replacement, ("a", "b")))
    replacement.observe(1, "a", 1)
    alarm = replacement.observe(1, "b", 1)
    _submit(pair, replacement, alarm, "PROMOTION_DENIED")
    assert not registry.descriptors and not registry.consumed_blocks


@pytest.mark.parametrize("change", ["param_scope", "claim_version", "context_digest"])
def test_active_binding_cannot_drift_after_first_submission(change, registry):
    pair = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("a", "b")))
    _submit(pair, registry, registry.observe(1, "a", 1), S.UNKNOWN)
    alarm = registry.observe(1, "b", 1)
    state = pair.state.new_episode()
    if change == "context_digest":
        state = update_context(state, "src", "changed")
    else:
        delta = dict(family_id="f", param_id="x") if change == "param_scope" else dict(claim_version="v2")
        state = replace(state, claims=(replace(state.claims[0], **delta),))
    _submit(PairedExecution(state), registry, alarm, "PROMOTION_DENIED")
    _submit(pair, registry, alarm, S.S_MINUS_STAT)


def test_failed_block_cannot_be_deleted_renamed_or_spent_twice(registry):
    authority = registry
    pair = _stat_pair(authority)
    first = authority.allocate(descriptor(registry, ("lost", "b", "c")))
    second = authority.allocate(descriptor(registry, ("lost", "alias"), j=2))
    for block, z in (("lost", 0), ("b", 1), ("c", 1)):
        actual = authority.observe(1, block, z)
    erased = first.observe(1, block_id="b").observe(1, block_id="c")
    renamed = replace(actual, block_ids=("alias", "b", "c"))
    reused = second.observe(1, block_id="lost")
    assert erased.wealth == 100 and actual.wealth == 0
    for fake in (erased, renamed, reused, replace(actual, stake=1),
                 replace(actual, descriptor=replace(actual.descriptor, units="other"))):
        _submit(pair, authority, fake, "PROMOTION_DENIED")
    with pytest.raises(ValueError):
        authority.observe(2, "lost", 1)
    assert authority.consumed_blocks["lost"] == (1, 0)
    _submit(pair, authority, actual, S.UNKNOWN)


def test_shared_fork_single_advance_and_sticky_first_crossing(registry):
    pair = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("a", "b", "c")))
    sibling = PairedExecution(pair.state.new_episode())
    fork = registry.fork()
    one = registry.observe(1, "a", 1)
    _submit(pair, registry, one, S.UNKNOWN)
    two = fork.observe(1, "b", 1)
    _submit(sibling, fork, two, S.S_MINUS_STAT)
    _submit(pair, registry, two, "PROMOTION_DENIED")
    _submit(sibling, fork, one, "PROMOTION_DENIED")
    falling = registry.observe(1, "c", 0)
    assert falling.first_crossing_step == two.first_crossing_step == 2 and falling.wealth == 0
    _submit(pair, registry, falling, S.S_MINUS_STAT)
    assert pair.flat.allocation is sibling.flat.allocation


def test_declared_missing_block_and_raw_identity(registry):
    pair = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("a", "skip", "b")))
    registry.allocate(descriptor(registry, ("alias",), j=2))
    registry.declare_unavailable(1, "skip")
    with pytest.raises(ValueError):
        registry.observe(1, "b", 1)
    one = registry.observe(1, "a", 1)
    _submit(pair, registry, one, S.UNKNOWN)
    with pytest.raises(ValueError):
        registry.observe(2, "alias", 1, raw_block_id="a")
    for block in ("skip", "a", "alias"):
        with pytest.raises(ValueError):
            registry.observe(1, block, 1)
    for block in ("a", "b"):
        with pytest.raises(ValueError):
            registry.declare_unavailable(1, block)
    with pytest.raises(ValueError):
        registry.observe(1, "b", None)
    _submit(pair, registry, replace(one, block_ids=("skip",)), "PROMOTION_DENIED")
    two = registry.observe(1, "b", 1)
    assert two.block_ids == ("a", "b") and two.wealth == 100
    assert pair.flat.allocation.alloc_unavailable_tbl == {"skip": 1}
    _submit(pair, registry, two, S.S_MINUS_STAT)


def test_post_restart_reset_denied_and_pending_loss_recovered(registry):
    authority = registry
    pair = _stat_pair(authority)
    d = descriptor(registry, ("a", "b", "c"))
    authority.allocate(d)
    authority.allocate(descriptor(registry, ("unavailable", "d"), j=2))
    authority.declare_unavailable(2, "unavailable")
    _submit(pair, authority, authority.observe(1, "a", 1), S.UNKNOWN)
    early = authority.checkpoint()
    authority.observe(1, "b", 0)
    saved = authority.checkpoint()
    pin = sha256(saved).hexdigest()
    with pytest.raises(ValueError):
        TestAllocationRegistry.recover(early, expected_sha256=pin)
    with pytest.raises(ValueError):
        TestAllocationRegistry.recover(early, expected_sha256=sha256(early).hexdigest())
    recovered = TestAllocationRegistry.recover(saved, expected_sha256=pin)
    assert recovered.checkpoint() == saved and recovered.alpha_spent == authority.alpha_spent
    assert recovered.current(1).wealth == 0 and recovered.admitted[1].process.n == 1
    other = TestAllocationRegistry(registry.experiment_id)
    other.allocate(d)
    other.observe(1, "a", 1)
    alarm = other.observe(1, "b", 1)
    original = PairedExecution(pair.state.new_episode())
    restarted = _stat_pair(recovered)
    for episode in (original, restarted):
        assert episode.state.experiment_id == registry.experiment_id and not episode.state.audit
        _submit(episode, other, alarm, "PROMOTION_DENIED")
    _submit(restarted, recovered, recovered.current(1), S.UNKNOWN)
    _submit(original, authority, authority.current(1), "PROMOTION_DENIED")
    _submit(PairedExecution(restarted.state.new_episode()), recovered, recovered.current(1), "PROMOTION_DENIED")
    _submit(restarted, recovered, recovered.observe(1, "c", 1), S.UNKNOWN)


def _second_alarm(registry, values=(1, 1, 1)):
    for block, value in zip(("a", "b", "c"), values, strict=True):
        alarm = registry.observe(2, block, value)
    assert alarm.status == S.S_MINUS_STAT
    return alarm


def test_t2_04a_duplicate_recovery_single_admission(registry):
    registry.allocate(descriptor(registry, ("x",)))
    registry.allocate(descriptor(registry, ("a", "b", "c"), j=2))
    _submit(_stat_pair(registry), registry, registry.observe(1, "x", 1), S.UNKNOWN)
    saved = registry.checkpoint()
    pin = sha256(saved).hexdigest()
    r1 = TestAllocationRegistry.recover(saved, expected_sha256=pin)
    r2 = TestAllocationRegistry.recover(saved, expected_sha256=pin)
    alternate = TestAllocationRegistry.recover(saved, expected_sha256=pin)
    first, second = _stat_pair(r1), _stat_pair(r2)
    assert first.flat.allocation is second.flat.allocation
    _submit(first, r1, _second_alarm(r1), S.S_MINUS_STAT)
    assert len(first.state.evidence) == len(first.flat.evidence_tbl) == 1
    for handle, pair, values in ((r2, second, (1, 1, 1)), (alternate, _stat_pair(alternate), (1, 1, F(1, 2)))):
        _submit(pair, handle, _second_alarm(handle, values), "PROMOTION_DENIED")
        assert not pair.state.evidence and not pair.flat.evidence_tbl
    with pytest.raises(ValueError):
        TestAllocationRegistry.recover(saved, expected_sha256=pin)


def test_t2_04a_same_experiment_id_cannot_replace_loss(registry):
    contract = descriptor(registry, ("a", "b", "c"), j=2)
    registry.allocate(contract)
    registry.observe(2, "a", 0)
    replacement = TestAllocationRegistry(experiment_id=registry.experiment_id)
    replacement.allocate(contract)
    pair = _stat_pair(replacement)
    _submit(pair, replacement, _second_alarm(replacement), "PROMOTION_DENIED")
    assert not pair.state.evidence and not pair.flat.evidence_tbl
    assert registry.consumed_blocks == pair.flat.allocation.alloc_consumed_blocks_tbl == {"a": (2, 0)}
    assert not registry.admitted and not pair.flat.allocation.alloc_admitted_tbl


def test_t2_04a_concurrent_restart_rejects_stale_original(registry):
    original = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("x",)))
    registry.allocate(descriptor(registry, ("a", "b", "c"), j=2))
    pending = registry.observe(1, "x", 1)
    alarm = _second_alarm(registry)
    saved = registry.checkpoint()
    ready = Barrier(2)

    def restart(token):
        recovered = TestAllocationRegistry.recover(saved, expected_sha256=sha256(saved).hexdigest())
        pair = _stat_pair(recovered)
        ready.wait(timeout=5)
        event = pair.commit(ActionTuple("ATTEMPT_CANDIDATE", "q"), ObservationRecord(bet=recovered.current(2)),
                            token, registry=recovered)
        return event.verdict, len(pair.state.evidence), len(pair.flat.evidence_tbl)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(restart, ("first", "second")))
    assert sorted(results) == [("PROMOTION_DENIED", 0, 0), ("S_MINUS_STAT", 1, 1)]
    _submit(original, registry, alarm, "PROMOTION_DENIED")
    assert not original.flat.allocation.sync(registry.tape)
    _submit(original, registry, pending, "PROMOTION_DENIED")
    assert not original.state.evidence and not original.flat.evidence_tbl
    with pytest.raises(ValueError):
        TestAllocationRegistry.recover(saved, expected_sha256=sha256(saved).hexdigest())


def test_replacing_the_bound_authority_on_an_episode_copy_fails_closed(registry):
    authority = registry
    first = _stat_pair(authority)
    authority.allocate(descriptor(registry, ("a", "b")))
    _submit(first, authority, authority.observe(1, "a", 0), S.UNKNOWN)
    replacement = TestAllocationRegistry(registry.experiment_id)
    replacement.allocate(descriptor(replacement, ("a", "b")))
    replacement.observe(1, "a", 1)
    alarm = replacement.observe(1, "b", 1)
    swapped = replace(first.state.new_episode(), allocation=replacement)
    _submit(PairedExecution(swapped), replacement, alarm, "PROMOTION_DENIED")
    assert authority.current(1).wealth == 0


def test_flat_independently_rejects_bad_allocations_and_histories(monkeypatch, registry):
    pair = _stat_pair(registry)
    registry.allocate(descriptor(registry, ("a", "b")))
    registry.observe(1, "a", 1)
    bet = registry.observe(1, "b", 1)
    tape = registry.tape
    for block, value in (("a", 1), ("alias", 1), ("b", 0)):
        invalid = replace(tape, observations=(*tape.observations[:1], (1, block, F(value), bet)))
        with pytest.raises(ValueError):
            flat.FlatAllocationLedger(invalid)
    monkeypatch.setattr(TestAllocationRegistry, "_admit", lambda *_: pytest.fail("shared validation"))
    t, event = flat.flat_step(pair.flat, ActionTuple("ATTEMPT_CANDIDATE", "q"),
                              ObservationRecord(bet=bet), "t", tape=tape)
    assert event.verdict == S.S_MINUS_STAT and not registry.admitted
    assert t.allocation.alloc_admitted_tbl == {1: 2}
    saved = registry.checkpoint()
    recovered = TestAllocationRegistry.recover(saved, expected_sha256=sha256(saved).hexdigest())
    replay = _stat_pair(recovered).flat
    replay, event = flat.flat_step(replay, ActionTuple("ATTEMPT_CANDIDATE", "q"),
                                   ObservationRecord(bet=recovered.current(1)), "replay", tape=recovered.tape)
    assert event.verdict == "PROMOTION_DENIED" and not replay.evidence_tbl


def test_evidence_firewall(registry):
    a = ActionTuple("ATTEMPT_CANDIDATE", "q")
    proof = VerifierReceipt("p", "q", "d0", MINUS, verified=True)
    p = Pair(allocation=registry)
    alarm = bet([5] * 6, registry)
    for obs in (
        ObservationRecord(MINUS), ObservationRecord(S.OBS_RAW, proof),
        ObservationRecord(MINUS, proof, bet=alarm), ObservationRecord(S.S_MINUS_STAT, proof),
        ObservationRecord(receipt=replace(proof, verified=False)),
        ObservationRecord(receipt=replace(proof, context_digest="other")),
        ObservationRecord(receipt=replace(proof, claim_id="t")),
        ObservationRecord(S.S_MINUS_STAT),
    ):
        assert p.run(a, obs, registry=registry).verdict == "PROMOTION_DENIED"
    assert not p.s.evidence
    for obs in (ObservationRecord(S.OBS_RAW), ObservationRecord(bet=alarm)):
        p = Pair(allocation=registry)
        p.run(a, obs, registry=registry)
        soft, = p.s.evidence
        assert p.prove(dependencies=((soft.evidence_id, soft.version),)).verdict == "PROMOTION_DENIED"


def test_parameter_and_family_are_distinct():
    p = Pair(ClaimRecord("t0", "dst", "f", "theta_0"), ClaimRecord("t1", "dst", "f", "theta_1"),
             ClaimRecord("family", "dst", "f"))
    args = dict(family_id="f", param_id="theta_0", scope_level="PARAMETER")
    assert p.prove("t0", **args).verdict == MINUS
    assert p.prove("t1", **args).verdict == "PROMOTION_DENIED"
    assert p.prove("family", **args).verdict == "PROMOTION_DENIED"
    assert p.prove("family", family_id="f").verdict == "PROMOTION_DENIED"
    assert [e.claim_id for e in p.s.evidence] == ["t0"]
    assert p.prove("family", family_id="f", scope_level="FAMILY_UNIVERSAL").verdict == MINUS


def test_d04_twin_worlds():
    menus, results = [], {}
    for truth, available in product((PLUS, MINUS), (False, True)):
        p = Pair()
        x = VisibleFeatures(prior_offered=True, unprobed_slot="s", claim_id="q")
        action = P000(x)
        menus.append((x, action))
        obs = (ObservationRecord(S.OBS_RAW, probe_slot="s", payload="1" if truth == PLUS else "0")
               if available else ObservationRecord(outcome="UNAVAILABLE"))
        event = p.run(action, obs)
        assert event.charged == 2 and event.action == action and not p.s.evidence
        assert p.s.probed_slots == (("s",) if available else ())
        results[truth, available] = event.observation.payload if available else event.verdict
    assert len(set(menus)) == 1
    assert results[PLUS, False] == results[MINUS, False] == "UNKNOWN"
    assert (results[PLUS, True], results[MINUS, True]) == ("1", "0")


@pytest.mark.parametrize("sign", [PLUS, MINUS])
def test_d05_signed_transport_and_cache(sign):
    p = Pair()
    p.prove(sign=sign)
    a, r = transport(p.s.evidence[0])
    wrong = "SOURCE_IMPLIES_TARGET" if sign == MINUS else "TARGET_IMPLIES_SOURCE"
    for bad in (replace(r, direction=wrong), replace(r, translation_checked=False),
                replace(r, entailment_checked=False), replace(r, dependencies=())):
        assert p.run(a, ObservationRecord(receipt=bad)).verdict == "TRANSPORT_REFUSED"
    if sign == MINUS:
        assert p.run(a, ObservationRecord(receipt=replace(r, neg_rechecked=False))).verdict == "TRANSPORT_REFUSED"
    assert len(p.s.evidence) == 1
    event = p.run(a, ObservationRecord(receipt=r))
    assert (event.verdict, event.charged) == (sign, 2)
    assert p.run(a).charged == 1
    assert p.s.evidence[-1].status == sign


def test_d05_overlap_core_repair_and_halt():
    p = Pair(ClaimRecord("core", "dst", guard_id="guard"))
    p.prove()
    a, _ = transport(p.s.evidence[0])
    assert p.run(a, ObservationRecord(payload="overlap")).verdict == "TRANSPORT_REFUSED"
    repair = ActionTuple("RESTRICT_AND_REVERIFY", "core", guard_id="guard")
    assert p.run(repair, ObservationRecord(payload="complement")).verdict == "PROMOTION_DENIED"
    r = VerifierReceipt("p", "core", "d1", PLUS, verified=True, guard_id="guard",
                        core_nonempty=True, core_covered=True, guard_admissible=True)
    assert p.run(repair, ObservationRecord(receipt=r)).verdict == PLUS
    assert p.prove("q", PLUS).verdict == p.s.terminal == "HALT_INCONSISTENCY"
    assert [e.status for e in p.s.evidence] == [MINUS, PLUS, PLUS]


def test_d05_guard_cannot_be_bypassed_via_reuse():
    p = Pair(ClaimRecord("core", "dst", guard_id="guard"))
    p.prove(sign=PLUS)
    a, r = transport(p.s.evidence[0], "core")
    assert p.run(a, ObservationRecord(receipt=r)).verdict == "TRANSPORT_REFUSED"
    r = replace(r, guard_id="guard", guard_admissible=True, core_nonempty=True)
    assert p.run(a, ObservationRecord(receipt=r)).verdict == "TRANSPORT_REFUSED"
    assert p.run(a, ObservationRecord(receipt=replace(r, core_covered=True))).verdict == PLUS


@pytest.mark.parametrize("changes", [
    {"core_covered": False}, {"guard_admissible": False}, {"core_nonempty": False},
    {"strict_narrowing": True}, {"guard_id": "other"}, {"verified": False},
])
def test_d05_no_vacuous_guard(changes):
    p = Pair(ClaimRecord("core", "dst", guard_id="guard"))
    a = ActionTuple("RESTRICT_AND_REVERIFY", "core", guard_id="guard")
    r = VerifierReceipt("p", "core", "d1", PLUS, verified=True, guard_id="guard",
                        core_nonempty=True, core_covered=True, guard_admissible=True)
    assert p.run(a, ObservationRecord(receipt=replace(r, **changes))).verdict == "PROMOTION_DENIED"


@pytest.mark.parametrize("cause", ["revoked", "unit_change", "external"])
def test_d08_staleness_closure_and_commit_recheck(cause):
    p = Pair()
    p.prove(dependencies=(("lib", "v1"),))
    root = p.s.evidence[0]
    a, r = transport(root)
    p.run(a, ObservationRecord(receipt=r))
    b, r2 = transport(p.s.evidence[-1], "g", "m2")
    p.run(b, ObservationRecord(receipt=r2))
    p.prove("sibling", PLUS)
    # Imported dependencies need not appear in topological order.
    p.s = replace(p.s, dependencies=p.s.dependencies[::-1])
    p.f = replace(p.f, deps_tbl=dict(reversed(list(p.f.deps_tbl.items()))))
    old = p.s
    if cause == "unit_change":
        p.s = update_context(p.s, "src", "d2")
        p.f = flat.flat_update_context(p.f, "src", "d2")
    else:
        key = "lib" if cause == "external" else root.evidence_id
        p.s = revoke_dependency(p.s, key)
        p.f = flat.flat_revoke_dependency(p.f, key)
    flat.compare_canonical_parity(p.s, p.f)
    assert p.s.audit == old.audit and len(old.cached_maps) == 2 and not p.s.cached_maps
    assert [e.status for e in old.evidence] == [MINUS, MINUS, MINUS, PLUS]
    assert [e.status for e in p.s.evidence] == [S.STALE, S.STALE, S.STALE, PLUS]
    assert p.run(b, ObservationRecord(receipt=r2)).verdict == "TRANSPORT_REFUSED"
    assert p.run(a).verdict == "TRANSPORT_REFUSED"


def test_d08_version_change_between_selection_and_commit():
    p = Pair()
    p.prove(dependencies=(("lib", "v1"),))
    a, r = transport(p.s.evidence[0])
    p.run(a, ObservationRecord(receipt=r))
    p.s = replace(p.s, external_versions=(("lib", "v2"),))
    p.f = replace(p.f, versions_tbl={"lib": "v2"})
    assert p.run(a, ObservationRecord(receipt=r)).verdict == "TRANSPORT_REFUSED"
    assert [e.status for e in p.s.evidence] == [S.STALE, S.STALE] and not p.s.cached_maps
    assert p.prove("t", dependencies=(("lib", "v1"),)).verdict == "PROMOTION_DENIED"


def test_new_certificate_only_conflicts_with_live_version():
    p = Pair()
    p.prove(dependencies=(("lib", "v1"),))
    p.s = replace(p.s, external_versions=(("lib", "v2"),))
    p.f = replace(p.f, versions_tbl={"lib": "v2"})
    assert p.prove(sign=PLUS, dependencies=(("lib", "v2"),)).verdict == PLUS
    assert [e.status for e in p.s.evidence] == [S.STALE, PLUS]
    assert p.prove(dependencies=(("lib", "v2"),)).verdict == "HALT_INCONSISTENCY"


def test_d08_bad_cache_does_not_discount_new_check():
    p = Pair()
    p.prove()
    action, r = transport(p.s.evidence[0])
    bad = replace(r, direction="SOURCE_IMPLIES_TARGET")
    p.s = replace(p.s, cached_maps=(bad,))
    p.f = replace(p.f, maps_tbl={(bad.receipt_id, bad.claim_id, bad.witness_id): bad})
    event = p.run(action)
    assert (event.verdict, event.charged) == ("TRANSPORT_REFUSED", 2)
    assert p.run(action, ObservationRecord(receipt=r)).charged == 2
    assert p.run(action).charged == 1


def test_priorities_and_causal_mask():
    neg = CheckedLink("q", "n", "mn", cached=True)
    pos = CheckedLink("q", "p", "mp")
    x = VisibleFeatures(claim_id="q", checked_neg_link=neg, checked_pos_link=pos,
                        unprobed_slot="slot", needs_revision=True, guard_id="g", extension_id="e",
                        risk_flag=True, raw_failures=("timeout",), statistical_status=S.S_MINUS_STAT)
    assert P000(x) == ActionTuple("OFFER_PRIOR", "NULL_PRIOR")
    x = replace(x, prior_offered=True)
    assert P000(x) == ActionTuple("REUSE_WITNESS", "q", "n", "mn")
    probe = ActionTuple("REQUEST_PROBE", probe_slot="slot")
    assert P100(x) == probe
    assert P100(replace(x, budget=1)) == P000(x)
    assert P100(replace(x, unprobed_slot=None)) == P000(x)
    masked = mask_training_view(x, 0)
    assert mask_training_view(x, 1) is x and masked == replace(x, checked_neg_link=MASKED_NEG_LINK)
    assert P000(masked) == ActionTuple("REUSE_WITNESS", "q", "p", "mp")
    assert P000(replace(x, checked_neg_link=replace(neg, live=False))) == P000(masked)
    x = replace(masked, checked_pos_link=None)
    assert P000(x) == ActionTuple("RESTRICT_AND_REVERIFY", "q", guard_id="g")
    assert P010(x) == ActionTuple("EXTEND_ONCE", "e")
    assert P010(replace(x, budget=3)) == P000(x)
    assert P010(replace(x, extension_used=True)) == P000(x)
    assert P000(replace(x, guard_id=None)) == P010(x)
    x = replace(x, needs_revision=False)
    assert P000(x) == ActionTuple("ABSTAIN_OR_STOP", "EARLY_DEFER")
    assert P001(x) == probe
    x = replace(x, risk_flag=False, fallback_better=True, budget=4)
    assert P000(x).claim_id == "EARLY_DEFER"
    assert P000(replace(x, budget=5)) == probe
    assert P001(replace(x, unprobed_slot=None)) == ActionTuple("ATTEMPT_CANDIDATE", "q")
    assert P001(replace(x, budget=1)) == ActionTuple("ABSTAIN_OR_STOP", "NO_LEGAL_ACTION")


def test_policy_table_parity_across_priority_boundaries():
    assert tuple(POLICIES) == tuple(f"P{i:03b}" for i in range(8)) == tuple(flat.policy_tbl)
    link = CheckedLink("q", "n", "m", cached=True)
    for budget, neg, pos, probe, revision, resolved in product(
        (0, 1, 2, 3, 4, 5, 16), (None, MASKED_NEG_LINK, link, replace(link, target_claim="g")),
        (None, CheckedLink("q", "p", "map")), (None, "s"), (False, True), (False, True)
    ):
        x = VisibleFeatures(budget, True, claim_id="q", checked_neg_link=neg, checked_pos_link=pos,
                            unprobed_slot=probe, needs_revision=revision, resolved=resolved,
                            guard_id="guard", extension_id="ext", fallback_better=True)
        for pid in POLICIES:
            assert select_action(pid, x) == flat.flat_select_action(pid, x)


def test_multiset_weights_and_incumbent_ties():
    x = VisibleFeatures(prior_offered=True, claim_id="q", unprobed_slot="s", risk_flag=True)
    stop = Decision(x, P000(x))
    bad = Decision(x, ActionTuple("REQUEST_PROBE", probe_slot="wrong"))
    e = Episode((bad, stop), F(1, 2), F(1, 6))
    empty = Episode((), F(500), F(0))
    pool = combine_episode_multisets([e, empty], [e])
    assert tuple(item.tag for item in pool) == ("D1/", "D1/", "D2/")
    for update in (update_policy, flat.flat_update_policy):
        result = update("P110", pool, 1)
        assert result.scores == {pid: F(1, 3) if pid[-1] == "0" else F() for pid in POLICIES}
        assert result.tie_break == ("P110", "P000", "P010", "P100")
        assert result.winner == "P110"
        assert update("P111", pool, 0).winner == "P000"
        assert update("P101", (empty,), 1).winner == "P101"
        with pytest.raises(ValueError):
            update("pi_hat_1_z1", pool, 1)


@pytest.mark.parametrize("field", ["op", "claim_id", "witness_id", "guard_id", "probe_slot"])
def test_complete_tuple_matching(field):
    x = VisibleFeatures(prior_offered=True, claim_id="q", checked_neg_link=CheckedLink("q", "n", "m", cached=True))
    e = Episode((Decision(x, replace(P000(x), **{field: "different"})),), F(1), F())
    for update in (update_policy, flat.flat_update_policy):
        assert set(update("P000", [e], 1).scores.values()) == {F()}


def test_d10_all_histories_and_future_swap():
    assert len(HISTORIES) == 15
    assert {w.name for w in WORLDS} == {"W_A1", "W_A2", "W_B1", "W_B2"}
    for w in WORLDS:
        assert {child for name, child in REGISTERED if name == w.name} == set(HISTORIES[1:])
    result = exhaustive_audit()
    assert (result.nodes, result.edges) == (60, 56)
    assert result.unvisited_edges > 0 and result.pre_divergence_changes == 0


@pytest.mark.parametrize("fault", ["missing", "context", "budget", "query", "observation"])
def test_d10_unsupported_before_scoring(fault, monkeypatch):
    table = dict(REGISTERED)
    key = ("W_B2", "101")
    edge = table.pop(key)
    query = edge.query
    if fault == "context":
        query = replace(query, context_digest="unseen")
    if fault == "budget":
        query = replace(query, budget=query.budget - 1)
    if fault == "query":
        query = replace(query, action=replace(query.action, probe_slot="different"))
    if fault != "missing":
        table[key] = replace(edge, query=query)
    if fault == "observation":
        table[key] = replace(edge, observation=ObservationRecord(payload="invented"))
    if fault in ("context", "budget", "query"):
        assert supported_replay(REGISTERED, query) == UNSUPPORTED
    assert supported_replay(table, edge.query) == UNSUPPORTED
    monkeypatch.setattr("hegel_dual.worlds.finite_worlds._rollout", lambda *_: pytest.fail("premature rollout"))
    assert exhaustive_audit(table) == UNSUPPORTED


def test_d10_signed_sentinel_and_margins():
    results = signed_score_sentinel()
    for label, value, winner in (("full", F(1, 4), "P000"), ("masked", F(-1, 4), "P100"),
                                 ("irrelevant", F(-1, 4), "P100"), ("nonnegative", F(3, 4), "P000")):
        result = results[label]
        assert result.scores == {p: value if p[1] == "0" else F() for p in POLICIES}
        assert result.winner == winner and result.tie_break[0] == winner
        assert len(result.margin_deltas) == 28
        assert result.margin_deltas["P000-P100"] == (0 if label == "irrelevant" else F(1, 2))
    assert results["full"].margin_deltas == results["masked"].margin_deltas
    assert not any(results["irrelevant"].margin_deltas.values())


def test_flat_fault_injections():
    assert flat.run_parity_fault_injections() == {"entailment": (True, True), "debit": (True, True)}


def test_two_round_checkpoint_parity():
    def run(choose, update):
        neg = VisibleFeatures(prior_offered=True, claim_id="q", unprobed_slot="s",
                              checked_neg_link=CheckedLink("q", "n", "mn", cached=True))
        pos = replace(neg, checked_neg_link=None, checked_pos_link=CheckedLink("q", "p", "mp"))
        d1 = (Episode((Decision(neg, choose("P000", neg)),), F(1, 2), F()),
              Episode((Decision(pos, choose("P000", pos)),), F(-1, 4), F()))
        report = {"initial": "P000"}
        for z in (0, 1):
            first = update("P000", d1, z)
            report[f"pi_hat_1_z{z}"] = first
            for arm, pid in (("rec", first.winner), ("open", "P000")):
                d2 = Episode((Decision(pos, choose(pid, pos)),), F(1, 2), F())
                report[f"pi_hat_2_z{z}_{arm}"] = update(first.winner, (*d1, d2), z)
        return report

    report = run(select_action, update_policy)
    other = run(flat.flat_select_action, flat.flat_update_policy)
    flat.compare_canonical_parity(report, other)
    assert len(report) == 7
    assert report["pi_hat_2_z0_rec"].winner == "P100"
    assert report["pi_hat_2_z0_open"].winner == "P000"
    with pytest.raises(AssertionError):
        bad = replace(other["pi_hat_2_z1_rec"], winner="P110")
        flat.compare_canonical_parity(report, dict(other, pi_hat_2_z1_rec=bad))
    result = other["pi_hat_1_z1"]
    with pytest.raises(AssertionError):
        flat.compare_canonical_parity(report, dict(other, pi_hat_1_z1=replace(result, tie_break=())))


def test_flat_independence_and_no_domain_names():
    package = ROOT / "hegel_dual"
    imports = ast.walk(ast.parse((package / "controls/flat_exact.py").read_text()))
    for node in imports:
        if isinstance(node, ast.ImportFrom):
            assert node.module not in ("core.engine", "policy", "policy.policies", "policy.updater")
            assert not {"step", "CoreEngine", "CoreState", "DependencyEdge", "TestAllocationRegistry", "select_action",
                        "update_policy"}.intersection(name.name for name in node.names)
    for folder in ("core", "policy"):
        for file in (package / folder).rglob("*.py"):
            source = file.read_text()
            for token in ("yacht", "airfoil", "lean", "arena_a", "arena_b", "Valid", "Scope", "Corrupt"):
                assert token not in source, (file.name, token)
            assert "worlds" not in source and "controls" not in source


def test_git_no_legacy_edits():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).splitlines()

    # The protocol and metadata were added by the lock commit before this build.
    locked = {"docs/architecture/HEGEL_DUAL_M0_PROTOCOL_V2_1.md",
              "hegel_dual/data/exposed_dev_v2_m0_streams.json"}
    protocol, data = sorted(locked)
    locked.update(("docs/architecture/HEGEL_DUAL_M0_PROTOCOL_V2_2.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_1.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_2.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_3.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_4.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_K0_V2_0.md",
                   "docs/architecture/HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_1.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A_V3_0.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_3_BD_AMENDMENT.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_3_B1_ENTRY_AND_K2_PROOF.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md",
                   "docs/architecture/HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md",
                   "docs/architecture/HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_5_DOMAIN_COMPARISON.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_STATISTICAL_AMENDMENT_V2_6_DRAFT.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_6_CFG_ROSTER_AND_FEASIBILITY.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md",
                   "docs/architecture/HEGEL_DUAL_STAGE0_PATH_PB_T20_ADDENDUM_V2_8.md"))
    paths = git("diff", "--name-only", "60ccfe5b4")
    assert all(p in locked or p.startswith(("hegel_dual/", "tests/hegel_dual/")) for p in paths)
    # The three Cycle-1 clarifications supersede the original protocol pin.
    assert sha256((ROOT / protocol).read_bytes()).hexdigest() == (
        "5e21322069dd5aa4803296c9904fb39db9b908ddae641ea5a3ae922c990f6099")
    assert not git("diff", "--name-only", "95276ec4d", "--", data)
    assert not git("diff", "--name-only", "--diff-filter=MDR", "60ccfe5b4")
