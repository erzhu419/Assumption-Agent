"""Gate A group (9). Every Lean input is synthetic in the excluded Nat cut."""
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from math import inf, nextafter
import os
from pathlib import Path
from random import Random
import secrets

import pytest

from hegel_machine.cognition import m14_m3_lean as lean
from hegel_machine.cognition import m14_m3_runner as m
from hegel_machine.cognition import m14_m3_sampler as sampler
from hegel_machine.cognition import m14_m3_settlement as settlement
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, LiveDispatchDisabledError, PrivateLeakageError,
)
from test_m14_m3_settlement_and_receipts import PRIMARY_SPECS, _installed, _rejected

fixture_origin = "SYNTHETIC_GATE_A_FROM_34_PUBLIC_ONLY"
MODULE = "Mathlib.Data.Nat.Defs"
HEADER = "import " + MODULE
ORIGINALS = ("orig_H", "orig_L")
GUARDS = ("1 < x", "0 < x", "x ≤ y", "y ≤ x", "x < 1", "y < 1", "x ≠ 1", "y ≠ 1")
PREFIX = "∀ (x : Nat) (y : Nat), (x ≤ y) → "
POSITIVES = (("1", "1"), ("1", "2"), ("2", "2"))
F, BLIND, RG, SG, ENUM = m.G_11_formal, m.G_11_demand_blind, m.RECOMPUTING, m.STATIC, m.ENUM
RULE1 = settlement.ReceiptRuleClass.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
RULE2 = settlement.ReceiptRuleClass.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT
RULE4 = settlement.ReceiptRuleClass.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT
RULE6 = settlement.ReceiptRuleClass.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED


def _metadata(tier):
    return dict(family_id="P001", fork_tier=tier, fan_in=4 if tier == "H" else 3,
                kappa=(2, 1, 9), reward_values=(14, 10) if tier == "H" else (7, 5),
                guard_menu_choices=GUARDS, guard_ast_nodes=(3,) * 8, exact_guard_id="choice_2",
                fixture_origin=fixture_origin, residual_menu_ambiguity_after_pub_cex=2,
                private_canaries=(secrets.token_hex(16), "reward_tag_24"),
                sibling_state={"sibling_id": "embargoed_168"})


def _fork(tier="H"):
    return m.M3ForkSpec(
        HEADER, "", "theorem m3_target : " + PREFIX + "({guard}) → 0 < y",
        public_cex_witness=("0", "0"), internal_decl_name=f"m3_decl_P001_{tier}",
        orig_decl_names=ORIGINALS, private_positive_witnesses=POSITIVES,
        private_clients=("hidden_client_1", "hidden_client_2"), **_metadata(tier))


def _store(root, clock, **kwargs):
    return m.M3SettlementStore(root / "primary", root / "mirror", clock=clock.clock_fn, **kwargs)


def _launch(thread_id="offline-1", seen=None):
    descriptor = m.M3LaunchDescriptor(thread_id=thread_id, binary_pins_verified=True)
    return dict(launch_descriptor=descriptor, seen_thread_ids=set() if seen is None else seen)


def _lean_fork(tier, *, nonlinear=False, arm=None):
    assert MODULE in sampler.load_excluded_34_modules() and fixture_origin == lean.FIXTURE_ORIGIN
    family = "P001" if arm is None else "S001"
    world = f"m3_primary:P001:{tier}" if arm is None else settlement.sequential_world_id(family, arm)
    name = f"m3_decl_{family}_{tier}"
    originals = ORIGINALS if arm is None else ("orig_A", "orig_B", "orig_C")
    conclusion = "0 < y * y" if nonlinear else "0 < y"
    refute = "intro h\nexact Nat.lt_irrefl 0 (h 0 0 (Nat.le_refl _))"
    ok, refutation, info = lean.kernel.verify_whole_refutation(
        HEADER, PREFIX + conclusion, refute, decl_name=name, decl_version="deleted-v0",
        world_id=world, timeout=25.0)
    assert ok, info
    tactic = lean.build_t_enum_tactic(lean.inspect_cut_t_enum_capabilities([MODULE], timeout=10.0))
    proof = tactic if not nonlinear else (
        "intro x y h hx\n"
        "have hp := Nat.lt_of_lt_of_le hx h\nexact Nat.mul_pos hp hp")
    # Freeze target identities and use sites independently of the submitted proof.
    clients = []
    for i in (1, 2):
        goal = f"0 < ({i} : Nat)" + (f" * {i}" if nonlinear else "")
        ok, clean, receipt = lean.verify_m3_positive_multi(HEADER, goal, "decide", family_orig_names=originals)
        assert ok, receipt
        clients.append(lean.M3Client(
            f"c_{tier}{i}", goal, clean.expected_type_digest, "",
            (f"{i} {i} (by decide) (by decide)",), "exact viaRepair"))
    task = lean.M3Admission(
        header=HEADER, world_id=world, decl_name=name, original_names=originals,
        variables=(("x", "Nat"), ("y", "Nat")), premises=("x ≤ y",), conclusion=conclusion,
        original_guard="0 < x", inhabit_tactics="exact ⟨1, 1, by decide, by decide, trivial⟩",
        separation_proof="exact ⟨1, 0, by decide, by decide⟩", negative_witness=("0", "0"),
        positive_witnesses=POSITIVES, refutation=refutation, refutation_proof=refute,
        clients=tuple(clients))
    metadata = _metadata(tier) | dict(family_id=family)
    if arm is not None:
        metadata["reward_values"] = {"A": (12, 10), "B": (8, 6)}[tier]
    return m.M3ForkSpec.from_admission(task, **metadata), proof


@pytest.fixture(scope="module")
def lean_pair():
    return _lean_fork("H"), _lean_fork("L")


@pytest.fixture(scope="module")
def admitted_primary(lean_pair):
    (fork, proof), _ = lean_pair
    gate = lean.verify_m3_16op_admission(
        fork.admission, guard=GUARDS[1], proof_body=proof, family_orig_names=ORIGINALS)
    assert gate["ok"] and gate["actual_lean_checks"] == 16
    return fork, proof, fork.qualify_absence(), gate


def _submit(proof):
    def propose(view, prompt):
        assert m.serialize_blind_prompt(view)[0] == prompt
        return dict(target_alias="m3_target", choice_id="choice_2", proof_body=proof)
    return propose


def _with_clients(fork, *clients, prior=None):
    task = replace(fork.admission, clients=clients, prior_artifact=prior)
    return replace(fork, admission=task, private_clients=clients)


def _registered_family(regime, arm, forks):
    base = m.build_sequential_family_spec("S001", "S1", regime, arm=arm)
    goals = {}
    for action, fork in forks.items():
        for route, client in zip(base.routes(action), fork.private_clients, strict=True):
            assert goals.setdefault(route.query_id, client.expected_type_digest) == client.expected_type_digest
    return m.build_sequential_family_spec("S001", "S1", regime, arm=arm, query_type_digests=goals, fork_specs=forks,
                                          client_orders={"A": (0, 1), "B": (0, 1)})


def _run_forks(family, forks, proof, **kwargs):
    return m.run_sequential_trajectory(
        family, family.arm, fork_specs=forks, prng=sampler.M3PRNG(bytes(32)), slot_id=_slot(family.regime),
        step_outcomes=[dict(proposer=_submit(proof), launch_descriptor=_launch(f"launch-{n}")["launch_descriptor"])
                       for n in (1, 2)], seen_thread_ids=set(), **kwargs)


@pytest.fixture(scope="module")
def shared_forks():
    a, proof = _lean_fork("A", arm=SG)
    b, _ = _lean_fork("B", arm=SG)
    target = "0 < (2 : Nat) ∨ 0 < (1 : Nat)"
    ok, disjunction, receipt = lean.verify_m3_positive_multi(HEADER, target, "exact Or.inl (by decide)")
    assert ok, receipt
    def alternative(fork, branch, i):
        first, second = fork.private_clients
        return _with_clients(fork, replace(
            first, target=target, expected_type_digest=disjunction.expected_type_digest,
            arguments=(f"{i} {i} (by decide) (by decide)",), finish=f"exact {branch} viaRepair"), second)
    left, right = alternative(a, "Or.inl", 2), alternative(b, "Or.inr", 1)
    return a, left, right, proof


_HEARTBEAT = "(deterministic) timeout at 'whnf', maximum number of heartbeats (200000) has been reached"


@pytest.mark.parametrize("layer", ["L3", "L5.disabled_A"])
@pytest.mark.parametrize("code,message,stderr,measured,reason", [
    (1, "unknown identifier 'step_bound'", "", False, "lean_rejected"),
    (1, "unknown identifier 'heartbeat_bound'", "", False, "lean_rejected"),
    (1, "unsolved goals\nheartbeat_limit : Nat\n⊢ False", "", False, "lean_rejected"),
    (1, "unsolved goals\nx bad_alloc : Nat\nh : x ≤ bad_alloc\nhx : 0 < x\n⊢ 0 < bad_alloc",
     "", False, "lean_rejected"),
    (1, "", "<stdin>:4:1: error: unsolved goals\ncase sigterm\nx sigterm : Nat\n⊢ x ≤ sigterm",
     False, "lean_rejected"),
    *[(1, f"type mismatch\n  {expr}\nhas type\n  Nat : Type\nbut is expected to have type\n  Bool : Type",
       "", False, "lean_rejected") for expr in ("oom", "panic", "sandbox", "killed", "heartbeat")],
    (1, _HEARTBEAT, "", False, "timeout"),
    (1, "", "<stdin>:4:1: error: " + _HEARTBEAT, False, "timeout"),
    (137, "", "<stdin>:4:1: error: " + _HEARTBEAT, False, "lean_infra_error"),
    (1, _HEARTBEAT, "bwrap: failed", False, "lean_infra_error"),
    (1, _HEARTBEAT, "  LLVM ERROR: out of memory\n", False, "lean_infra_error"),
    (1, "type mismatch", "  libc++abi: terminating due to std::bad_alloc\n", False, "lean_infra_error"),
    (-9, "", "", True, "timeout"),
    (-9, "", "bwrap: failed", True, "lean_infra_error"),
    (137, "", "", False, "lean_infra_error"),
    (-9, "", "", False, "lean_infra_error"),
    (1, "", "", False, "lean_infra_error"),
    (1, "out of memory", "", False, "lean_infra_error"),
    *[(1, "type mismatch", cause, False, "lean_infra_error")
      for cause in ("INTERNAL PANIC", "bwrap: failed", "Killed", "out of memory", "oom",
                    "sandbox", "Segmentation fault", "SIGKILL", "SIGSEGV", " " * 4096 + "PANIC")],
])
def test_private_exit_evidence_and_public_replay(layer, code, message, stderr, measured, reason):
    stdout = f"<stdin>:4:1: error: {message}" if message else ""
    receipt = lean._decode(lean.kernel._Result(code, stdout, stderr, measured), "synthetic", (), ())
    assert receipt["reason"] == reason
    assert receipt["timed_out"] is (reason == "timeout")
    assert receipt["infra_error"] is (reason == "lean_infra_error")
    expected = {
        "lean_rejected": settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED,
        "timeout": settlement.ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED,
        "lean_infra_error": settlement.ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT,
    }[reason]
    if layer == "L5.disabled_A":
        receipt = dict(ok=False, reason="invalid_disabled_control", receipt=receipt)
    gate = dict(ok=False, reason="repair_rejected", operations=[dict(layer=layer, receipt=receipt)])
    status = m._verify_and_install(gate, None, None, (), {}, {}, {})
    row = _rejected(timed_out=status is True, layer=layer, infra_error=status is None)
    if status is None:
        row.update(status=AttemptStatus.ATTEMPTED, violations=["lean_infra_error"])
    host = m._classify(row, context={"query_specs": PRIMARY_SPECS}, enumerated=False)
    public = settlement.project_public_action_row(host)
    replay = settlement.classify_public_action_row(json.loads(json.dumps(public)), query_specs=PRIMARY_SPECS)
    for result in (host, replay):
        assert result["rule_class"] == expected
        assert result["halt_study"] is (reason == "lean_infra_error")
        assert result["scored_utility"] == (None if result["halt_study"] else 0)


def _check_deadline_replay(store, row, context, expected_time, expected_paid):
    cold = m.M3SettlementStore(store.primary_dir, store.mirror_dir, route_registry=store.route_registry)
    assert cold.state == store.state and cold.state.action_scoring_authorized
    assert [r.t_complete for r in cold.state.records] == [expected_time] * 2
    assert [r.paid_amount for r in cold.state.records] == expected_paid
    assert [r.as_route_disposition() for r in cold.state.records] == row["route_dispositions"]
    assert row["wall_seconds"] >= expected_time - (601. if row["epoch_id"] == 2 else 0.)
    public = settlement.project_public_action_row(row, epoch_id=row["epoch_id"])
    replay = settlement.classify_public_action_row(json.loads(json.dumps(public)), **context)
    for result in (row, replay):
        assert result["scored_utility"] == sum(expected_paid)
        assert result["rule_class"] == (settlement.ReceiptRuleClass.RULE_9_INSTALLED_PAID_COMPLETED
                                        if sum(expected_paid) else
                                        settlement.ReceiptRuleClass.RULE_8_INSTALLED_ZERO_PAID_COMPLETED)
    if not sum(expected_paid):
        assert not cold.paid_queries and not cold.published_routes
        assert all(r.disposition == settlement.RouteDisposition.EXPIRED_QUERY_DEADLINE
                   for r in cold.state.records)


class TestRealLean:
    @pytest.mark.parametrize("gap,budget_gap", [
        (0., 0.), (2**-47, 0.), (2**-46, 0.), (0., 2**-47),
    ])
    def test_transport_limit_before_rounding(self, admitted_primary, tmp_path, monkeypatch, gap, budget_gap):
        fork, proof, q, gate = admitted_primary
        now = 1. - gap
        clock = m.M3ActionClock(timer=lambda: now)
        store = _store(tmp_path, clock)
        if budget_gap:
            # The remaining budget itself can round up to the 120 s cap.
            clock.advance("preflight", 479.)
            clock.advance("preflight", budget_gap)
        assert clock.exact_provider_timeout_sec(600.) == 120 - Fraction(budget_gap)

        def propose(view, prompt):
            nonlocal now
            now = 121.
            return _submit(proof)(view, prompt)

        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        row = m.execute_arm_blind_action(fork, propose, store, clock, absence_qualification=q, **_launch())
        assert clock.exact_phase("transport") == 120 + Fraction(gap)
        assert row["transport_sec"] == float(120 + Fraction(gap))
        timeout = bool(gap or budget_gap)
        rule = (settlement.ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED if timeout else
                settlement.ReceiptRuleClass.RULE_9_INSTALLED_PAID_COMPLETED)
        assert row["actual_lean_checks"] == (0 if timeout else 16)
        if timeout:
            assert store.state.attempts[-1].rule_class == rule and not store.state.records
        else:
            assert sum(r.paid_amount for r in store.state.records) == 24.
        routes, queries = m._primary_routes(fork)
        specs = {(slot, routes[i].route_id): queries[routes[i].query_id]
                 for slot, i in zip(m._SLOTS, fork.client_order, strict=True)}
        public = json.loads(json.dumps(settlement.project_public_action_row(row)))
        assert row["timed_out"] is public["timed_out"] is timeout
        for result in (row, settlement.classify_public_action_row(public, query_specs=specs)):
            assert result["rule_class"] == rule and not result["halt_study"]
            assert result["scored_utility"] == (0. if timeout else 24.)

    @pytest.mark.parametrize("overrun", [0., 2**-44])
    def test_primary_exact_deadline_through_public_replay(self, admitted_primary, tmp_path, monkeypatch, overrun):
        fork, proof, q, gate = admitted_primary
        now = 1. - overrun
        clock = m.M3ActionClock(timer=lambda: now)
        store = _store(tmp_path, clock)
        endpoints = dict(preflight=81., transport=200., postflight=200., L1_L5=599., install=600.)
        meter = clock.meter

        @contextmanager
        def timed(phase):
            nonlocal now
            with meter(phase):
                yield
                now = endpoints[phase]

        monkeypatch.setattr(clock, "meter", timed)
        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert clock.exact_t_action == clock.exact_elapsed_action_sec == 600 + Fraction(overrun)
        expected = nextafter(600., inf) if overrun else 600.
        assert clock.t_action == row["wall_seconds"] == expected
        routes, queries = m._primary_routes(fork)
        specs = {(slot, routes[i].route_id): queries[routes[i].query_id]
                 for slot, i in zip(m._SLOTS, fork.client_order, strict=True)}
        _check_deadline_replay(store, row, dict(query_specs=specs), expected,
                               [0., 0.] if overrun else [q.value for q in specs.values()])

    @pytest.mark.parametrize("layer", ["L1", "L2", "L3", "L4", "L5.live", "L5.disabled_A"])
    @pytest.mark.parametrize("code,timeout,rule", [
        (-9, False, settlement.ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
        (137, False, settlement.ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
        (1, False, settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED),
        (-9, True, settlement.ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED),
    ])
    def test_private_process_failures(self, admitted_primary, tmp_path, monkeypatch,
                                      layer, code, timeout, rule):
        fork, proof, q, _ = admitted_primary
        clock = m.M3ActionClock(timer=lambda: 0.)
        store = _store(tmp_path, clock)
        message = "<stdin>:4:1: error: type mismatch" if code == 1 else ""
        receipt = lean._decode(lean.kernel._Result(code, message, "", timeout), "synthetic", (), ())
        if layer.startswith("L5.disabled"):
            receipt = dict(ok=False, reason="invalid_disabled_control", receipt=receipt)
        gate = dict(ok=False, reason="repair_rejected", layer=layer, actual_lean_checks=1,
                    operations=[dict(layer=layer, receipt=receipt)])
        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert row["rule_class"] == _store(tmp_path, clock).state.attempts[0].rule_class == rule
        assert row["timed_out"] is timeout
        assert row["C"] == 1.8 and not store.paid_queries
        if rule in settlement._HALT_RULES:
            assert row["status"] == AttemptStatus.ATTEMPTED and row["infra_error"]
            assert row["scored_utility"] is None and store.state.blocks_redispatch
        else:
            assert row["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE
            assert row["scored_utility"] == 0 and not store.state.blocks_redispatch

    def test_l5_cut_restoring_orig_l_cannot_install_or_pay(self, lean_pair, tmp_path):
        (fork, proof), _ = lean_pair
        first, second = fork.private_clients
        target = "0 < (1 : Nat) ∧ 0 < (2 : Nat)"
        ok, art, _ = lean.verify_m3_positive_multi(HEADER, target, "decide")
        assert ok
        restored = replace(first, target=target, expected_type_digest=art.expected_type_digest,
                           prelude_decls=f"theorem orig_L : {PREFIX}(0 < x) → 0 < y := by intros; omega",
                           finish="exact And.intro viaRepair (@orig_L 2 2 (by decide) (by decide))")
        leaking = _with_clients(fork, restored, second)
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        with pytest.raises(PrivateLeakageError, match="BPRR_M3_LEAKED_ORIGINAL") as exc:
            m.execute_arm_blind_action(leaking, _submit(proof), store, clock,
                                       absence_qualification=fork.qualify_absence(), **_launch())
        assert exc.value.classification["rule_class"] == RULE1
        assert not store.paid_queries and not store.state.records and not store.route_registry
        assert store.state.blocks_confirmation and store.state.attempts[-1].rule_class == RULE1

    def test_post_admission_validation_consumes_remaining_tenth(self, admitted_primary, tmp_path, monkeypatch):
        fork, proof, q, gate = admitted_primary
        now = 0.
        clock = m.M3ActionClock(timer=lambda: now)
        clock.advance("preflight", 598.9)
        store = _store(tmp_path, clock)
        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        verify = lean.l5_quarantine_verified

        def delayed(*args):
            nonlocal now
            if not now:
                assert clock.elapsed_action_sec == pytest.approx(599.9)
                now += .2
            return verify(*args)

        monkeypatch.setattr(lean, "l5_quarantine_verified", delayed)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert row["verification_sec"] == pytest.approx(.2)
        assert [d["t_complete"] for d in row["route_dispositions"]] == pytest.approx([600.1, 600.1])
        assert row["scored_utility"] == row["U"] == 0 and not store.paid_queries

    @pytest.mark.parametrize("last,reason", [
        (2, "CLOCK_MONOTONICITY_VIOLATION"), (float("nan"), "NON_FINITE_CLOCK"),
        (float("inf"), "NON_FINITE_CLOCK")])
    def test_final_external_tick_cannot_turn_into_rule9(
            self, admitted_primary, tmp_path, monkeypatch, last, reason):
        fork, proof, q, gate = admitted_primary
        ticks = iter([0, 1, 2, 3, last])
        store = m.M3SettlementStore(tmp_path / "p", tmp_path / "m", clock=ticks.__next__)
        clock = m.M3ActionClock(timer=lambda: 0.)
        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert row["rule_class"] == RULE1 and row["scored_utility"] is None
        assert row["runtime_invariance_ok"] is row["effective_runtime_invariance_ok"] is False
        assert reason in row["violations"] and reason in row["reasons"]
        restored = settlement.recover_settlement_state(store.primary_dir, store.mirror_dir)
        assert restored.blocks_confirmation and restored.blocks_redispatch and not restored.paid_queries
        assert restored.attempts[-1].rule_class == RULE1
        assert [r.t_complete for r in restored.records] == [2., 4.]
        assert all(len(list(root.glob("*/receipt.*.json"))) == 2
                   for root in (store.primary_dir, store.mirror_dir))

    @pytest.mark.parametrize("interrupt_slot,last,rule", [
        (1, 4, settlement.ReceiptRuleClass.RULE_9_INSTALLED_PAID_COMPLETED),
        (2, 4, settlement.ReceiptRuleClass.RULE_9_INSTALLED_PAID_COMPLETED),
        (2, 2, RULE1),
    ])
    def test_recovered_p2b_still_requires_final_clock_and_classification(
            self, admitted_primary, tmp_path, monkeypatch, interrupt_slot, last, rule):
        fork, proof, q, gate = admitted_primary
        clock = m.M3ActionClock(timer=lambda: 0.)
        events = []

        def hook(event):
            events.append(event)
            if event == "P2b.after_replace" and events.count(event) == interrupt_slot:
                raise OSError("renamed, directory sync pending")

        store = m.M3SettlementStore(tmp_path / "p", tmp_path / "m", crash_hook=hook,
                                    clock=iter((0, 1, 2, 3, last)).__next__)
        classify = settlement.classify_action_receipt

        def trace_classification(receipt, **kwargs):
            events.append("classify")
            assert not store.paid_queries
            return classify(receipt, **kwargs)

        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        monkeypatch.setattr(settlement, "classify_action_receipt", trace_classification)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert events.count("P2b.after_replace") == 2 and row["rule_class"] == rule
        if rule == RULE1:
            assert "halt.primary.before_write" in events and "complete.primary.before_write" not in events
        else:
            assert events.index("classify") < events.index("complete.primary.before_write")
            assert events[-1] == "complete.mirror.after_dir_fsync"
        for _ in range(2):
            state = settlement.recover_settlement_state(store.primary_dir, store.mirror_dir,
                                                         route_registry=store.route_registry)
            assert [r.t_complete for r in state.records] == [2., 4.]
            assert sum(r.paid_amount for r in state.records) == row["U"] == (0 if rule == RULE1 else 24)
            assert state.blocks_redispatch == state.blocks_confirmation == (rule == RULE1)

    def test_second_mirror_rename_sync_failure_seals_installed_rule_two(
            self, admitted_primary, tmp_path, monkeypatch):
        fork, proof, q, gate = admitted_primary
        clock = m.M3ActionClock(timer=lambda: 0.)
        events, failures = [], []
        store = _store(tmp_path, clock, crash_hook=events.append)
        roots = (store.primary_dir, store.mirror_dir)
        sync = settlement._sync_dir

        def fail_route_sync(path):
            if events.count("P2b.after_replace") == 2 and path.parent in roots:
                failures.append(path)
                raise OSError("route directory sync failed")
            sync(path)

        with monkeypatch.context() as patch:
            patch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
            patch.setattr(settlement, "_sync_dir", fail_route_sync)
            row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                             absence_qualification=q, **_launch())
        assert len(failures) >= 3  # Second mirror write and both immediate recovery attempts.
        assert row["status"] == AttemptStatus.INSTALLED and row["rule_class"] == RULE2
        assert row["halt_study"] is True and row["U"] == 0 and row["scored_utility"] is None
        assert store._active_attempt is None and store._blocked
        for root in roots:
            attempt, = settlement._read_attempts(root)
            assert attempt.attempt_id == row["attempt_id"] and len(attempt.intents) == 2
            assert attempt.status == AttemptStatus.UNRESOLVED and attempt.rule_class == RULE2
        for state in (store.state, m.M3SettlementStore(*roots).state):
            assert state.status == settlement.TxState.UNRESOLVED
            assert state.blocks_confirmation and state.blocks_redispatch
            assert state.paid_queries == {} and not state.published_routes
            assert [r.t_complete for r in state.records] == [1., 1.]

    @pytest.mark.parametrize("override,rule", [
        (dict(binary_pins_ok=False), RULE1),
        (dict(provider_usage_valid=False), RULE2),
        (dict(postflight_quota_ok=False), settlement.ReceiptRuleClass.RULE_3_BUDGET_TOKEN_QUOTA_HALT),
        (dict(submission_present=False), RULE4),
        (dict(malformed_response=True), settlement.ReceiptRuleClass.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
    ])
    def test_classified_halt_revokes_even_fully_published_slots(
            self, admitted_primary, tmp_path, monkeypatch, override, rule):
        fork, proof, q, gate = admitted_primary
        clock = m.M3ActionClock(timer=lambda: 0.)
        store = _store(tmp_path, clock)
        classify = settlement.classify_action_receipt
        contexts = []

        def late_failure(receipt, **context):
            assert len(store._pending_records) == 2 and not store.paid_queries
            assert store.state.blocks_redispatch and store.state.blocks_confirmation
            assert not _store(tmp_path, clock).paid_queries
            contexts.append(context)
            receipt.update(override)
            return classify(receipt, **context)

        monkeypatch.setattr(lean, "verify_m3_16op_admission", lambda *args, **kw: gate)
        monkeypatch.setattr(settlement, "classify_action_receipt", late_failure)
        row = m.execute_arm_blind_action(fork, _submit(proof), store, clock,
                                         absence_qualification=q, **_launch())
        assert row["status"] == AttemptStatus.INSTALLED and row["halt_study"]
        assert row["rule_class"] == rule and row["scored_utility"] is None
        assert row["tx_state"] == settlement.TxState.UNRESOLVED and row["U"] == 0
        assert [d["disposition"] for d in row["route_dispositions"]] == ["UNRESOLVED"] * 2
        assert row["pub_slot_0_paid"] == row["pub_slot_1_paid"] == 0
        assert store._active_attempt is None and store._blocked
        assert store.state == _store(tmp_path, clock).state
        assert store.state.attempts[-1].rule_class == rule
        assert store.state.blocks_confirmation and store.state.blocks_redispatch
        assert store.paid_queries == {} and not store.published_routes
        assert not list(tmp_path.glob("*/*/complete.*.json"))
        replay = json.loads(json.dumps(row))
        assert replay["payment_revoked"] and replay["pre_revocation_inputs"]["U"] == 24
        assert replay["C"] == -replay["G"] == 1.8
        monkeypatch.setattr(settlement, "classify_action_receipt", classify)
        public = settlement.project_public_action_row(replay)
        assert public["U"] == 24 and public["G"] == 24 - 1.8
        for result in (classify(replay, **contexts[0]), settlement.classify_public_action_row(
                public, query_specs=contexts[0]["query_specs"])):
            assert result["rule_class"] == rule and result["scored_utility"] is None
            assert result["halt_study"] and not result["completed_obs"]
        for change in (dict(U=24), dict(pub_slot_0_paid=14), dict(G=22.2)):
            with pytest.raises(ValueError, match="revoked payment"):
                classify(dict(replay, **change), **contexts[0])

    def test_disjunction_binds_both_clients_and_designated_branches(self, shared_forks):
        _, a, b, proof = shared_forks
        forks = {"A": a, "B": b}
        family = _registered_family("1a", SG, forks)
        assert family.action_designs["B"].residual_menu_ambiguity == 2
        changed_menu = (*b.guard_menu_choices[:-1], "x ≠ 2")
        for changed in (replace(b, guard_menu_choices=changed_menu),
                        replace(b, residual_menu_ambiguity_after_pub_cex=1)):
            with pytest.raises(ValueError, match="design"):
                _run_forks(family, {"A": a, "B": changed}, proof)
        first, second = b.private_clients
        for changed, reason in ((replace(first, expected_type_digest="e" * 64), "goal"),
                                (replace(first, finish="exact Or.inl viaRepair"), "branch")):
            with pytest.raises(ValueError, match=reason):
                _run_forks(family, {"A": a, "B": _with_clients(b, changed, second)}, proof)
        row = _run_forks(family, forks, proof)
        assert row["step_1_installed"] and row["step_2_installed"], row
        assert row["step_1_paid_queries"] == ["q_sh", "q_A"]
        assert row["step_2_route_dispositions"][0]["disposition"] == "DUPLICATE_ALREADY_PAID"
        assert row["U"] == 30

    def test_real_epoch_zero_requires_cold_replay_with_b_quarantined(self, shared_forks, monkeypatch):
        a, _, b, proof = shared_forks
        forks = {"A": a, "B": b}
        family = _registered_family("3a", SG, forks)
        goal = "0 < (2 : Nat)"
        world = family.world_id(SG)
        ok, art, receipt = lean.verify_m3_positive_multi(
            HEADER, goal, "decide", world_id=world, decl_name=family.U_clean_decl, decl_version="clean-v1",
            family_orig_names=(*b.orig_decl_names, b.internal_decl_name))
        assert ok, receipt
        replay = m.M3ColdReplay(art, goal, "decide")
        fake = m._fixture_artifact(world, family.U_clean_decl, "synthetic cold replay", "clean-v1")
        invalid = (None, fake, replace(art, decl_name="B"), replace(art, decl_name=b.internal_decl_name),
                   replace(art, decl_version="repaired-v1"), replace(art, world_id=family.world_id(F)),
                   replace(art, env_digest="0" * 64))
        for other in invalid:
            cold = replace(replay, artifact=other) if other else None
            with pytest.raises(ValueError, match="U_clean"):
                _run_forks(family, forks, proof, cold_replay=cold)
        with pytest.raises(ValueError, match="U_clean"):
            _run_forks(family, forks, proof, cold_replay=replace(
                replay, prelude_decls=f"theorem {b.internal_decl_name} : True := trivial"))
        observed = []
        verify = lean.verify_m3_positive_multi

        def check(*args, **kwargs):
            if kwargs.get("decl_name") in (family.U_clean_decl, "c_surv_clean"):
                observed.append((kwargs["decl_name"], kwargs["family_orig_names"]))
            return verify(*args, **kwargs)

        monkeypatch.setattr(lean, "verify_m3_positive_multi", check)
        row = _run_forks(family, forks, proof, cold_replay=replay)
        assert observed == [(name, (*b.orig_decl_names, b.internal_decl_name))
                            for name in (family.U_clean_decl, "c_surv_clean")]
        initial, = row["step_1_initial_paid_routes"]
        assert initial["t_complete"] == 0. and initial["paid_amount"] == 12.
        assert row["step_2_route_dispositions"][0]["disposition"] == "DUPLICATE_ALREADY_PAID"
        assert row["U"] == 38.

    def test_conjunctive_partner_uses_installed_stored_term(self, monkeypatch):
        a, _ = _lean_fork("A", arm=F)
        b, _ = _lean_fork("B", arm=F)
        proof = "intro x y h hx\nexact Nat.lt_of_lt_of_le hx h"
        ok, prior, receipt = lean.verify_m3_positive_multi(
            HEADER, PREFIX + "(0 < x) → 0 < y", "intros; omega", world_id=a.admission.world_id,
            decl_name=a.internal_decl_name, family_orig_names=a.orig_decl_names)
        assert ok, receipt
        clients = []
        for i in (1, 2):
            target = f"0 < ({i} : Nat) ∧ 0 < ({i+1} : Nat)"
            ok, art, receipt = lean.verify_m3_positive_multi(HEADER, target, "decide")
            assert ok, receipt
            clients.append(lean.M3Client(
                f"c_AB{i}", target, art.expected_type_digest, "",
                tuple(f"{j} {j} (by decide) (by decide)" for j in (i, i+1)),
                "exact And.intro viaRepair_A viaRepair_B"))
        forks = {"A": a, "B": _with_clients(b, *clients, prior=prior)}
        family = _registered_family("2", F, forks)
        admit, gates = lean.verify_m3_16op_admission, []

        def observe(*args, **kwargs):
            if gates:
                assert prior.artifact_id != gates[0]["replacement"].artifact_id
                assert args[0].prior_artifact == gates[0]["replacement"]
                assert kwargs["installed_artifacts"] == {a.internal_decl_name: gates[0]["installed_repair"]}
            result = admit(*args, **kwargs)
            assert result["ok"], result["reason"]
            gates.append(result)
            return result

        monkeypatch.setattr(lean, "verify_m3_16op_admission", observe)
        row = _run_forks(family, forks, proof)
        assert row["U"] == 30 and len(gates) == 2
        for i in (10, 13):
            assert gates[1]["operations"][i]["receipt"]["bound_artifact_ids"] == {
                fork.internal_decl_name: row[f"step_{step}_installed_artifact_id"]
                for step, fork in enumerate((a, b), 1)}

    def test_sequential_enum_two_real_admissions(self):
        family = m.build_sequential_family_spec("S001", "S1", "4b")
        forks = {a: _lean_fork(a, arm=ENUM)[0] for a in "AB"}
        goals = {r.query_id: c.expected_type_digest for key, fork in forks.items()
                 for r, c in zip(family.routes(key), fork.private_clients)}
        family = m.build_sequential_family_spec("S001", "S1", "4b", query_type_digests=goals, fork_specs=forks)
        row = m.run_sequential_trajectory(family, ENUM, chargeable=False, fork_specs=forks,
                                          prng=sampler.M3PRNG(bytes(32)), slot_id="S1:seq:4")
        _check_schema(row)
        assert row["step_1_action"] == "A" and row["step_2_action"] == "B"
        assert row["step_1_public_ops_used"] == row["step_2_public_ops_used"] == 9
        assert row["step_1_private_ops_used"] == row["step_2_private_ops_used"] == 16
        assert row["U"] == 36. and row["C"] == 2.5 and row["llm_calls"] == 0
        assert row["physical_calls"] == 0
        with pytest.raises(ValueError, match="roster"):
            m.exact_small_oracle_observed_hindsight([row], regime="4b",
                                                      execution_ledger=[row.execution_commitment])

    def test_executor_and_permutation_audit(self, lean_pair, tmp_path, monkeypatch):
        (h, proof), (l, _) = lean_pair
        launches = tuple(_launch(thread)["launch_descriptor"] for thread in ("one", "two"))
        audit = m.audit_primary_action_id_permutations(h, l, launch_descriptors=launches)
        qualification = h.qualify_absence()
        m._projection_qualification.cache_clear()
        sandbox = lean.kernel._sandbox
        checks = []

        def counted(root, args, timeout, **kwargs):
            checks.append(timeout)
            return sandbox(root, args, timeout, **kwargs)

        monkeypatch.setattr(lean.kernel, "_sandbox", counted)
        original = lean.verify_m3_16op_admission
        classify = settlement.classify_action_receipt
        gates, contexts = [], []

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            gates.append(result)
            return result

        def capture_context(receipt, **kwargs):
            contexts.append(kwargs)
            return classify(receipt, **kwargs)

        monkeypatch.setattr(lean, "verify_m3_16op_admission", capture)
        monkeypatch.setattr(settlement, "classify_action_receipt", capture_context)
        seen = set()
        for item, order in zip(audit["permutations"], ((0, 1), (1, 0)), strict=True):
            checks.clear()
            key = item["action_ids"]["H"]
            launch = item["launch_descriptor"]
            clock = m.M3ActionClock()
            store = _store(tmp_path / key, clock)
            row = m.execute_arm_blind_action(
                replace(h, client_order=order), _submit(proof), store, clock, executable_action_id=key,
                actual_select_sec=item["formal"]["actual_select_sec"],
                launch_descriptor=launch, seen_thread_ids=seen, absence_qualification=qualification)
            assert gates[-1]["ok"], gates[-1]["operations"][-1]
            assert gates[-1]["operations"][3]["receipt"]["absent_verified"] == ORIGINALS
            assert gates[-1]["replacement"].decl_name == h.internal_decl_name
            assert row["prompt_sha256"] == item["prompt_sha256"][key]
            assert row["status"] == AttemptStatus.INSTALLED
            assert row["receipt_rule_class"] == "INSTALLED_PAID_COMPLETED"
            assert len(checks) == row["actual_lean_checks"] == row["private_ops_used"] == 16
            assert row["absence_lean_checks"] == 0 and all(0 < t <= 25 for t in checks)
            assert row["mock_usage"] and row["live_dispatches"] == 0
            assert row["runtime_invariance_ok"] and row["binary_pins_ok"]
            assert row["shared_thread_id"] is False and launch.thread_id in seen
            assert row["U"] == 24 and row["C"] == 1.8 and row["semantic_reconciled"]
            assert row["pub_slot_0_complete_sec"] <= row["pub_slot_1_complete_sec"] <= row["wall_seconds"]
            assert all(clock.phases[k] > 0 for k in m._SLOT_PHASES)
            context = contexts[-1]
            assert context["is_primary"] is True and context["epoch_action_cutoff"] == 600.
            assert context["prior_paid_queries"] == frozenset() and len(context["query_specs"]) == 2
            first, second = (h.reward_values[i] for i in order)
            assert (row["pub_slot_0_value"], row["pub_slot_1_value"]) == (first, second)
            boundary = dict(row, pub_slot_0_complete_sec=599.9, pub_slot_1_complete_sec=600.1, wall_seconds=600.1,
                            pub_slot_1_disposition="EXPIRED_QUERY_DEADLINE", pub_slot_1_paid=0., U=first)
            assert classify(boundary, **context)["scored_utility"] == first
            swapped = dict(boundary, pub_slot_0_value=second, pub_slot_1_value=first,
                           pub_slot_0_paid=second, U=second)
            assert classify(swapped, **context)["rule_class"] == RULE2

    def test_alternative_submitted_term_and_mandatory_l5_role_ids(self, lean_pair, tmp_path, monkeypatch):
        (fork, _), _ = lean_pair
        proof = "intro x y h hx\nexact Nat.lt_of_lt_of_le hx h"
        assert all(c.prelude_decls == "" for c in fork.private_clients)
        bind, disable = lean.verify_m3_artifact_binding, lean.verify_m3_disabled_control
        roles, cuts = [], []

        def check_binding(receipt, **kwargs):
            name = fork.internal_decl_name
            repair = kwargs["required_artifacts"][name]
            assert kwargs["expected_role_artifact_ids"] == {name: repair.artifact_id}
            # A different installation can have exactly the same kernel identity.
            other = replace(repair, env_digest="d" * 64)
            assert lean.kernel._artifact_identity(other) == lean.kernel._artifact_identity(repair)
            assert other.artifact_id != repair.artifact_id
            changed = kwargs | {"required_artifacts": {name: other}}
            assert bind(receipt, **changed)[:2] == (False, "artifact_id_mismatch")
            roles.append(repair.artifact_id)
            return bind(receipt, **kwargs)

        def check_control(header, cut, **kwargs):
            assert kwargs["expected_site_tokens"] == ("viaRepair",)
            assert len(kwargs["edited_span"]) == 4
            cuts.append(cut)
            return disable(header, cut, **kwargs)

        monkeypatch.setattr(lean, "verify_m3_artifact_binding", check_binding)
        monkeypatch.setattr(lean, "verify_m3_disabled_control", check_control)
        clock = m.M3ActionClock()
        row = m.execute_arm_blind_action(fork, _submit(proof), _store(tmp_path, clock), clock, **_launch())
        assert row["actual_lean_checks"] == 17
        assert row["absence_lean_checks"] == 1 and row["private_ops_used"] == 16
        assert row["status"] == AttemptStatus.INSTALLED and row["U"] == 24
        assert row["proof_body_sha256"] == sha256(proof.encode()).hexdigest()
        assert [r["disposition"] for r in row["route_dispositions"]] == ["PAID_TIMELY"] * 2
        assert roles == [row["installed_artifact_id"]] * 2
        assert len(cuts) == 4 and all(cut == cuts[0] for cut in cuts)
        assert cuts[0].repairs[0].artifact.artifact_id == row["installed_artifact_id"]

    def test_enum_combined_pruning_directed_implication_and_payment(self, lean_pair, tmp_path, monkeypatch):
        (h, _), (l, _) = lean_pair
        original = lean._run
        probes = []

        def inspect(source, timeout, *args, **kwargs):
            if "m3_probe" in source:
                probes.append(source)
                assert 0 < timeout <= 10
                assert "#bprrM3AssertAbsent [orig_H, orig_L]" in source
                assert [s for s in source.splitlines() if s.startswith("import ")] == [
                    "import BprrM3", HEADER]
            return original(source, timeout, *args, **kwargs)

        monkeypatch.setattr(lean, "_run", inspect)
        pair = m.run_nollm_enum_primary_pair(h, l, h_execution_slot=2,
                                             action_ids={"H": "action_1", "L": "action_0"})
        assert [row["fork_tier"] for row in pair["rows"]] == ["L", "H"]
        assert len(probes) == 18
        assert "∀ (x : Nat) (y : Nat), (1 < x) → (0 < x)" in probes[8]
        for row in pair["rows"]:
            assert row["llm_calls"] == row["tokens"] == row["public_abstentions"] == 0
            assert row["provenance"] == "DETERMINISTIC_ENUMERATOR"
            assert row["public_ops_used"] == 9 and row["enum_pub_cex_pruned_count"] == 6
            assert row["residual_menu_ambiguity_after_pub_cex"] == 2
            assert row["probes"]["choice_1"] == row["probes"]["choice_2"] == "VIABLE"
            assert row["implication_checks"] == [dict(best="choice_1", candidate="choice_2", implied=True)]
            assert row["selected_guard_id"] == "choice_2" and row["exact_guard_match"]
            assert row["private_ops_used"] == 16 and row["actual_lean_checks"] == 16 + 9
            assert [d["disposition"] for d in row["route_dispositions"]] == ["PAID_TIMELY"] * 2
            assert row["C"] == 1.25 and row["G"] == row["U"] - row["C"]
        assert (pair["U_H"], pair["U_L"], pair["U_F"], pair["E_U_B"], pair["D_i"]) == (24, 12, 24, 18, 6)

    def test_all_eight_viable_only_four_implications(self, lean_pair, tmp_path, monkeypatch):
        (base, _), _ = lean_pair
        fork = replace(base, guard_menu_choices=("1 < x", "0 < x", *(f"{n} < x" for n in range(2, 8))),
                       residual_menu_ambiguity_after_pub_cex=8)
        original, calls = lean._run, []

        def record(source, timeout, *args, **kwargs):
            assert "#bprrM3InspectImports" not in source
            if "m3_probe" in source:
                calls.append(timeout)
            return original(source, timeout, *args, **kwargs)

        monkeypatch.setattr(lean, "_run", record)
        clock = m.M3ActionClock()
        row = m.run_nollm_enum_action(fork, _store(tmp_path, clock), clock)
        assert len(calls) == row["public_ops_used"] == 12 and all(0 < n <= 10. for n in calls)
        assert list(row["probes"].values()) == ["VIABLE"] * 8
        assert [x["candidate"] for x in row["implication_checks"]] == list(m._CHOICES[1:5])
        assert [x["implied"] for x in row["implication_checks"]] == [True, False, False, False]
        assert row["selected_guard_id"] == "choice_2" and row["U"] == 24.
        assert row["actual_lean_checks"] == 1 + 12 + 16 and row["C"] == pytest.approx(1.40)

    def test_enum_zero_viable_abstention(self, tmp_path):
        fork, _ = _lean_fork("H", nonlinear=True)
        clock = m.M3ActionClock()
        row = m.run_nollm_enum_action(fork, _store(tmp_path, clock), clock)
        assert row["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE
        assert row["public_abstentions"] == 1 and row["private_ops_used"] == row["U"] == 0
        assert row["public_ops_used"] == 8 and row["C"] == 0.4 and row["G"] == -0.4
        assert row["enum_pub_cex_pruned_count"] == 6 and row["route_dispositions"] == []

    @pytest.mark.parametrize("response", [{}, None, "invalid-proof", "enum"])
    def test_original_resolves_in_cut_halts(self, lean_pair, tmp_path, monkeypatch, response):
        (fork, _), _ = lean_pair
        # The qualified name never occurs as a substring. Lean must look it up.
        prelude = "namespace Visible\ntheorem leaked : True := trivial\nend Visible"
        task = replace(fork.admission, original_names=("Visible.leaked", "orig_L"), prelude_decls=prelude)
        fork = m.M3ForkSpec.from_admission(task, **_metadata("H"))
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        calls = 0

        def propose(*_):
            nonlocal calls
            calls += 1
            if response == "invalid-proof":
                return dict(target_alias="m3_target", choice_id="choice_2", proof_body="exact trivial")
            return response

        monkeypatch.setattr(m, "_enum_search", pytest.fail)
        with pytest.raises(PrivateLeakageError, match="BPRR_M3_LEAKED_ORIGINAL") as exc:
            if response == "enum":
                m.run_nollm_enum_action(fork, store, clock)
            else:
                m.execute_arm_blind_action(fork, propose, store, clock, **_launch())
        assert calls == 0
        assert exc.value.classification["rule_class"] == RULE1
        assert exc.value.classification["halt_study"]
        assert not store.state.records
        with pytest.raises(PrivateLeakageError, match="BPRR_M3_LEAKED_ORIGINAL"):
            fork.public_view(executable_action_id="action_0")

    @pytest.mark.parametrize("tick,reason", [(0., "CLOCK_MONOTONICITY_VIOLATION"),
                                               (float("nan"), "NON_FINITE_CLOCK")])
    def test_preflight_clock_failure_seals_rule_one(self, lean_pair, tmp_path, tick, reason):
        (fork, _), _ = lean_pair
        clock = m.M3ActionClock(timer=iter([1., tick]).__next__)
        store = _store(tmp_path, clock)
        with pytest.raises(settlement.ClockInvarianceError, match=reason) as exc:
            m.execute_arm_blind_action(fork, pytest.fail, store, clock, **_launch())
        result = exc.value.classification
        assert result["rule_class"] == RULE1 and reason in result["reasons"]
        assert not result["effective_runtime_invariance_ok"] and result["scored_utility"] is None
        state = settlement.recover_settlement_state(store.primary_dir, store.mirror_dir)
        assert state.blocks_redispatch and state.attempts[0].rule_class == RULE1

    @pytest.mark.parametrize("remaining", [0., .25])
    def test_runtime_absence_clamped_before_exposure(self, lean_pair, tmp_path, monkeypatch, remaining):
        (fork, _), _ = lean_pair
        now = 0.
        clock = m.M3ActionClock(timer=lambda: now)
        clock.advance("preflight", 599. - remaining)
        store = _store(tmp_path, clock)
        checks = []

        def timeout(source, seconds, root):
            nonlocal now
            checks.append(seconds)
            now += seconds
            return lean.kernel._Result(1, "", "", True)

        monkeypatch.setattr(lean, "_run", timeout)
        monkeypatch.setattr(m, "_project_qualified_view", pytest.fail)
        row = m.execute_arm_blind_action(fork, pytest.fail, store, clock, **_launch())
        assert checks == ([remaining] if remaining else [])
        assert row["actual_lean_checks"] == row["absence_lean_checks"] == len(checks)
        assert row["wall_seconds"] == 600. and row["llm_calls"] == 0
        assert row["halt_study"] and row["scored_utility"] is None and store.state.blocks_redispatch

    def test_cached_absence_requires_exact_cut_and_complete_originals(self, lean_pair, tmp_path, monkeypatch):
        (fork, _), _ = lean_pair
        valid = fork.qualify_absence()
        invalid = (lean.verify_cut_original_absence(HEADER, " ", ORIGINALS),
                   lean.verify_cut_original_absence(HEADER, "", ORIGINALS[:1]),
                   replace(valid, verified=False), replace(valid, verified=1),
                   replace(valid, qualification_digest="0" * 64))
        monkeypatch.setattr(lean, "verify_cut_original_absence", pytest.fail)
        for i, cached in enumerate(invalid):
            clock = m.M3ActionClock()
            with pytest.raises(RuntimeError) as exc:
                m.execute_arm_blind_action(fork, pytest.fail, _store(tmp_path / str(i), clock), clock,
                                           absence_qualification=cached, **_launch())
            assert exc.value.classification["rule_class"] == RULE1
        clock = m.M3ActionClock()
        row = m.execute_arm_blind_action(fork, lambda *_: {}, _store(tmp_path / "ok", clock), clock,
                                         absence_qualification=valid, **_launch())
        assert row["rule_class"] == RULE6

    def test_forged_success_digest_cannot_qualify_a_leaking_cut(self, lean_pair, tmp_path):
        (fork, _), _ = lean_pair
        prelude = "namespace Visible\ntheorem leaked : True := trivial\nend Visible"
        names = ("Visible.leaked", "orig_L")
        task = replace(fork.admission, original_names=names, prelude_decls=prelude)
        fork = m.M3ForkSpec.from_admission(task, **_metadata("H"))
        digest = lean.m3_env_digest(HEADER, prelude)
        forged = lean.M3AbsenceQualification(
            digest, names, True, "absent_verified", "",
            lean.kernel._digest(["m3-absence-v1", digest, names, True, "absent_verified", ""]))
        clock = m.M3ActionClock()
        with pytest.raises(PrivateLeakageError) as exc:
            m.execute_arm_blind_action(fork, pytest.fail, _store(tmp_path, clock), clock,
                                       absence_qualification=forged, **_launch())
        assert exc.value.classification["rule_class"] == RULE1

    @pytest.mark.parametrize("tier,order,claims", [
        ("H", (0, 1), (10, 14)), ("L", (1, 0), (5, 7)),
    ])
    def test_swapped_primary_payment_claims_halt_before_proposal(self, lean_pair, tmp_path, tier, order, claims):
        fork, _ = lean_pair[int(tier == "L")]
        fork = replace(fork, client_order=order, reward_values=claims)
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        row = m.execute_arm_blind_action(fork, pytest.fail, store, clock, **_launch())
        assert row["rule_class"] == RULE2 and row["halt_study"]
        assert row["scored_utility"] is None and not store.paid_queries

    def test_malformed_attempt_durably_reserved_before_proposer_and_never_retried(self, lean_pair, tmp_path):
        (fork, _), _ = lean_pair
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        calls = 0

        def malformed(*_):
            nonlocal calls
            calls += 1
            state = settlement.recover_settlement_state(store.primary_dir, store.mirror_dir)
            attempt, = state.attempts
            assert (attempt.family_id, attempt.trajectory_id) == (fork.family_id, fork.admission.world_id)
            assert state.blocks_redispatch and not attempt.intents and attempt.status is None
            return {}

        row = m.execute_arm_blind_action(fork, malformed, store, clock, **_launch())
        assert row["rule_class"] == RULE6 and row["scored_utility"] == 0
        reopened = _store(tmp_path, clock)
        attempt, = reopened.state.attempts
        assert attempt.status == AttemptStatus.REJECTED_WITH_EVIDENCE and attempt.rule_class == RULE6
        assert not reopened.state.records
        for handle in (store, reopened):
            with pytest.raises(m.JournalConflictError):
                m.execute_arm_blind_action(fork, malformed, handle, clock, **_launch("retry"))
        assert calls == 1

    def test_no_submission_halts_and_cannot_be_retried(self, lean_pair, tmp_path):
        (fork, _), _ = lean_pair
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        row = m.execute_arm_blind_action(fork, lambda *_: None, store, clock, **_launch())
        assert row["rule_class"] == RULE4
        assert row["halt_study"] and row["scored_utility"] is None
        reopened = _store(tmp_path, clock)
        assert len(reopened.state.attempts) == 1 and not reopened.state.records
        assert reopened.state.blocks_redispatch
        assert reopened.state.attempts[0].rule_class == RULE4
        assert reopened.state.attempts[0].status == AttemptStatus.UNRESOLVED
        assert not list(tmp_path.glob("*.halt.json"))
        assert store._active_attempt is None and store._blocked
        with pytest.raises(m.JournalConflictError):
            store.begin_publication_intent(row["attempt_id"], None)
        with pytest.raises(m.JournalConflictError):
            m.execute_arm_blind_action(fork, pytest.fail, reopened, clock, **_launch("retry"))

    @pytest.mark.parametrize("late", [False, True])
    def test_timeout_and_rejected_proof_are_terminal(self, lean_pair, tmp_path, late):
        (fork, _), _ = lean_pair
        now = 0.
        clock = m.M3ActionClock(timer=lambda: now)
        store = _store(tmp_path, clock)

        def proposal(view, prompt):
            nonlocal now
            if late:
                now = 121.
                return {}
            return _submit("exact True.intro")(view, prompt)

        row = m.execute_arm_blind_action(fork, proposal, store, clock, **_launch())
        expected = (settlement.ReceiptRuleClass.RULE_5_MEASURED_TIMEOUT_COMPLETED if late else
                    settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED)
        assert row["rule_class"] == expected and not row["halt_study"]
        reopened = _store(tmp_path, clock)
        assert reopened.state.attempts[0].rule_class == expected
        with pytest.raises(m.JournalConflictError):
            m.execute_arm_blind_action(fork, pytest.fail, reopened, clock, **_launch("retry"))

    def test_interruption_before_first_route_directory_blocks_reopen(self, lean_pair, tmp_path, monkeypatch):
        (fork, proof), _ = lean_pair
        clock = m.M3ActionClock()
        store = _store(tmp_path, clock)
        mkdir = Path.mkdir

        def crash(path, *args, **kwargs):
            if path.parent == store.primary_dir:
                state = settlement.recover_settlement_state(store.primary_dir, store.mirror_dir)
                assert len(state.attempts[0].intents) == 2
                raise OSError("interrupted before first route directory")
            return mkdir(path, *args, **kwargs)

        with monkeypatch.context() as ctx:
            ctx.setattr(Path, "mkdir", crash)
            row = m.execute_arm_blind_action(fork, _submit(proof), store, clock, **_launch())
        assert row["rule_class"] == RULE2 and row["halt_study"]
        assert [d["disposition"] for d in row["route_dispositions"]] == ["UNRESOLVED"] * 2
        assert all(list(root.iterdir()) == [root / "attempts.json"]
                   for root in (store.primary_dir, store.mirror_dir))
        reopened = _store(tmp_path, clock)
        assert reopened.state.blocks_redispatch and not reopened.paid_queries
        with pytest.raises(m.JournalConflictError):
            m.execute_arm_blind_action(fork, pytest.fail, reopened, clock, **_launch("retry"))


def test_immutable_asset_pins_and_tariff():
    root = Path(__file__).resolve().parents[1]
    pins = {
        "src/hegel_machine/cognition/lean/BprrV2.lean":
            "d5902a556b7ef06b89c10f274f7a449117b9c44136017c42cdf633379d0f1c3c",
        "docs/architecture/M14_M3_EXCLUSION_INVENTORY.json":
            "67e79a77c335f221e041df65c0048947fa0151b1789d29b0e869e6e8b914115d",
        "docs/architecture/M14_M3_PREREGISTRATION.md":
            "8891684474be3acc8a60025edbebf3f5c78d73a7c16741cc0d77147579a6908b",
    }
    for path, expected in pins.items():
        assert sha256((root / path).read_bytes()).hexdigest() == expected
    assert (lean.LEAN_ENV / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.15.0"
    assert len(sampler.load_excluded_34_modules()) == 34
    assert m.AUTHORIZED_LIVE_DISPATCHES == 0
    assert os.getenv("M14_ALLOW_LIVE_LLM", "0") == os.getenv("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0") == "0"
    m.assert_zero_live_dispatch()
    assert m.M3_TARIFF == m.Tariff(1.0, 0.05, 0.0001)
    assert (m.DEFAULT_P, m.V_LOCAL, m.RESERVED_COST, m.FORMAL_BREAK_EVEN) == (0.5, 10., 1.8, 3.6)


@pytest.mark.parametrize("key,value", [
    ("M14_ALLOW_LIVE_LLM", "1"), ("PYTHONDONTWRITEBYTECODE", "0"),
    ("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "1"),
])
def test_offline_guards_fail_before_any_proposal(monkeypatch, tmp_path, key, value):
    fork, clock = _fork(), m.M3ActionClock()
    store = _store(tmp_path, clock)
    monkeypatch.setenv(key, value)
    for fn in (lambda: m.select_m3_action(F, {"A": 20}), lambda: m.M3ActionClock(),
               lambda: m.run_nollm_enum_action(fork, store, clock),
               lambda: m.execute_arm_blind_action(fork, pytest.fail, store, clock),
               lambda: m.build_sequential_family_spec("S001", "S1", "4a"),
               lambda: fork.public_view(executable_action_id="action_0")):
        with pytest.raises(LiveDispatchDisabledError):
            fn()


@pytest.mark.parametrize("key", ["action_0", "action_1"])
def test_byte_invariance_and_private_fields(key):
    fork = _fork()
    view = fork.public_view(executable_action_id=key)
    assert set(view) == {"executable_action_id", "target_alias", "header", "prelude_decls",
                         "target_statement", "guard_menu", "public_counterexample", "pub_slots"}
    assert view["target_alias"] == "m3_target" and tuple(view["guard_menu"]) == m._CHOICES
    payload, digest = m.serialize_blind_prompt(view)
    assert payload == json.dumps(view, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert sha256(payload).hexdigest() == digest and "→".encode() in payload
    assert not m.check_canary_leakage(payload, [
        *ORIGINALS, fork.internal_decl_name, "m3_decl_", *fork.private_canaries, *fork.private_clients,
        "P001", "embargoed_168", "reward_", "fan_in", "kappa", "14", "10", F, BLIND, '["1","2"]'])
    for tier, values, fan, kappa, sibling, policy in product(
            ("H", "L"), ((14, 10), (70, 50)), (3, 10000), ((2, 1, 9), (7, 8, 9)),
            (("embargoed_A",), {"id": "private_sibling_B"}), (F, BLIND)):
        changed = replace(fork, fork_tier=tier, reward_values=values, fan_in=fan,
                          kappa=kappa, sibling_state=sibling, controller_identity=policy)
        assert m.serialize_blind_prompt(changed.public_view(executable_action_id=key)) == (payload, digest)


def test_leakage_rejected_before_proposer_and_rule1(tmp_path):
    fork = _fork()
    clock = m.M3ActionClock()
    leaked = (*fork.private_canaries, "orig_missing", "m3_decl_P001_L", "embargoed_168",
              "reward_tag_24", "hidden_client_2", "P001", F, "fan_in", "kappa")
    for i, marker in enumerate(leaked):
        store = _store(tmp_path / str(i), clock)
        changed = replace(fork, target_template=fork.target_template + " " + marker)
        with pytest.raises(PrivateLeakageError, match="secret_exposure") as exc:
            m.execute_arm_blind_action(changed, lambda *_: pytest.fail("proposal leaked"), store, clock,
                                       **_launch())
        result = exc.value.classification
        assert result["halt_study"] and result["rule_class"] == RULE1
        assert "secret_exposure" in result["reasons"] and marker not in str(exc.value)
        assert store.state.records == ()
    view = fork.public_view(executable_action_id="action_0")
    with pytest.raises(PrivateLeakageError):
        m.serialize_blind_prompt(view | {"private": 0})
    with pytest.raises(PrivateLeakageError):
        m.serialize_blind_prompt(view | {"guard_menu": {"choice_1": {"value": 10}}})
    with pytest.raises(PrivateLeakageError):
        m.assert_no_private_leakage(json.dumps("token\nπ").encode(), ["token\nπ"])
    with pytest.raises(ValueError):
        replace(fork, fixture_origin="REAL_GATE_B_EXTRACTED")
    with pytest.raises(ValueError, match="public inventory"):
        replace(fork, header="import Mathlib")


def test_prompt_cap_is_bytes_and_inclusive():
    view = _fork().public_view(executable_action_id="action_0")
    size = len(m.serialize_blind_prompt(view)[0])
    view["prelude_decls"] = " " * (16384 - size)
    assert len(m.serialize_blind_prompt(view)[0]) == m.MAX_VISIBLE_PROMPT_BYTES == 16384
    view["prelude_decls"] += "π"
    with pytest.raises(RuntimeError, match="byte limit") as exc:
        m.serialize_blind_prompt(view)
    assert exc.value.classification["rule_class"] == RULE1


def test_primary_siblings_cannot_hide_an_original_from_one_qualification(monkeypatch):
    h = replace(_fork(), orig_decl_names=("orig_H", "orig_X"),
                prelude_decls="namespace Visible\ntheorem leaked : True := trivial\nend Visible")
    low = replace(_fork("L"), orig_decl_names=("orig_H", "Visible.leaked"))
    monkeypatch.setattr(m, "_project_qualified_view", pytest.fail)
    with pytest.raises(PrivateLeakageError, match="quarantine") as exc:
        m.audit_primary_action_id_permutations(h, low)
    assert exc.value.classification["rule_class"] == RULE1


@pytest.mark.parametrize("kwargs", [{}, {"launch_descriptors": None}])
def test_missing_launch_descriptors_are_never_generated(kwargs, monkeypatch):
    monkeypatch.setattr(m, "_project_qualified_view", pytest.fail)
    audit = m.audit_primary_action_id_permutations(_fork(), _fork("L"), **kwargs)
    assert audit == dict(ok=False, reason="missing_launch_descriptors", permutations=[])


def test_descriptor_assertions_cannot_override_independent_pin_failure(monkeypatch):
    launches = tuple(_launch(thread)["launch_descriptor"] for thread in ("one", "two"))
    monkeypatch.setattr(m, "verify_m3_runtime_pins", lambda: False)
    with pytest.raises(RuntimeError, match="runtime pins") as exc:
        m.audit_primary_action_id_permutations(_fork(), _fork("L"), launch_descriptors=launches)
    assert exc.value.classification["rule_class"] == RULE1


def test_both_primary_permutations_and_all_zero_fit_thresholds():
    launches = tuple(_launch(thread)["launch_descriptor"] for thread in ("one", "two"))
    audit = m.audit_primary_action_id_permutations(_fork(), _fork("L"), launch_descriptors=launches)
    assert audit["ok"] and audit["blind_probabilities"] == {"H": .5, "L": .5}
    assert tuple(p["launch_descriptor"] for p in audit["permutations"]) == launches
    assert [p["blind_tier"] for p in audit["permutations"]] == ["H", "L"]
    for p in audit["permutations"]:
        h, l = p["action_ids"]["H"], p["action_ids"]["L"]
        assert p["formal"]["scores"] == {h: 10.2, l: 4.2} and p["formal"]["selected"] == h
        assert p["blind"]["scores"] == {h: 3.2, l: 3.2} and p["blind"]["selected"] == "action_0"
        for pick in (p["formal"], p["blind"]):
            assert pick["runtime_invariance_ok"] and 0 <= pick["actual_select_sec"] <= .100
    for arm in (F, ENUM, BLIND, SG, RG):
        for value in (0., 1.5, 2., 3.6, 3.601):
            expected = "A" if value > (3.6 if arm in (F, ENUM) else 0.) else "STOP"
            assert m.select_m3_action(arm, {"A": value})["selected"] == expected
        assert m.select_m3_action(arm, {"A": 12.}, available_resources=m.Resources(
            15, 1, 131072, 600.))["selected"] == "STOP"
    with pytest.raises(ValueError):
        m.select_m3_action(BLIND, {"A": 2, "B": 3}, tie_order=["A", "A"])


@pytest.mark.parametrize("changes", [
    {"model": "unregistered"}, {"reasoning_effort": "high"}, {"cli_bin_sha256": "a" * 64},
    {"visible_prompt_cap": 16385}, {"visible_response_cap": 16383}, {"provider_token_cap": 131073},
    {"binary_pins_verified": False}, {"binary_pins_verified": 1}, {"thread_id": ""},
    {"thread_id": "already-used"},
])
def test_launch_field_mismatch_fails_both_permutation_and_execution(lean_pair, tmp_path, changes):
    (h, _), (l, _) = lean_pair
    first = _launch("already-used")["launch_descriptor"]
    other = replace(_launch("second")["launch_descriptor"], **changes)
    with pytest.raises(RuntimeError) as exc:
        m.audit_primary_action_id_permutations(h, l, launch_descriptors=(first, other))
    assert exc.value.classification["rule_class"] == RULE1
    clock = m.M3ActionClock()
    with pytest.raises(RuntimeError) as exc:
        m.execute_arm_blind_action(h, pytest.fail, _store(tmp_path, clock), clock,
                                   launch_descriptor=other, seen_thread_ids={"already-used"})
    assert exc.value.classification["rule_class"] == RULE1
    assert exc.value.classification["scored_utility"] is None


def test_launch_evidence_is_mandatory_and_threads_are_consumed_once(lean_pair, tmp_path):
    (fork, _), _ = lean_pair
    seen = set()
    launch = _launch("one", seen)
    descriptor = launch["launch_descriptor"]
    assert (descriptor.model, descriptor.reasoning_effort, descriptor.cli_bin_sha256) == (
        "gpt-6.3-astra", "ultra", "64e1e7e25161621c1730e0905117791f27b00094e9d5eacbd5f9a3124ccf986c")
    assert (descriptor.visible_prompt_cap, descriptor.visible_response_cap, descriptor.provider_token_cap) == (
        16384, 16384, 131072)
    clock = m.M3ActionClock()
    row = m.execute_arm_blind_action(fork, lambda *_: {}, _store(tmp_path / "one", clock), clock, **launch)
    assert row["rule_class"] == RULE6 and seen == {"one"}
    for i, evidence in enumerate(({}, {"seen_thread_ids": set()}, {"launch_descriptor": descriptor}, launch)):
        clock = m.M3ActionClock()
        with pytest.raises(RuntimeError) as exc:
            m.execute_arm_blind_action(fork, pytest.fail, _store(tmp_path / str(i), clock), clock, **evidence)
        assert exc.value.classification["rule_class"] == RULE1
        assert exc.value.classification["halt_study"]


@pytest.mark.parametrize("gap", [0., 2**-53, 2**-52])
def test_selection_slice_before_rounding(gap):
    readings = (1. - gap, 2.)
    pick = m.select_m3_action(F, {"action_0": 24., "action_1": 12.}, timer=iter(readings).__next__)
    assert pick["runtime_invariance_ok"] is (not gap)
    assert pick["halt_study"] is bool(gap)
    timer = iter((*readings, 3., 3.)).__next__
    if gap:
        assert pick["selected"] == "STOP" and pick["rule_class"] == RULE1
        assert pick["actual_select_sec"] == nextafter(1., inf)
        with pytest.raises(RuntimeError, match="slice") as exc:
            _trajectory("1a", F, timer=timer)
        assert exc.value.classification["rule_class"] == RULE1
        assert exc.value.classification["scored_utility"] is None
    else:
        assert pick["selected"] == "action_0" and pick["actual_select_sec"] == 1.
        row = _trajectory("1a", F, timer=timer)
        assert row["step_1_action"] == "A" and row["step_1_actual_select_sec"] == 1.


@pytest.mark.parametrize("readings", [
    (float("nan"), 1.), (1., inf), (2., 1.), (False, 1.), (-1e308, 1e308),
])
def test_invalid_selection_clock_halts(readings):
    pick = m.select_m3_action(F, {"A": 24.}, timer=iter(readings).__next__)
    assert pick["selected"] == "STOP" and pick["rule_class"] == RULE1
    assert pick["halt_study"] and not pick["runtime_invariance_ok"]
    assert pick["actual_select_sec"] is None


def test_runtime_overrun_halts_early(tmp_path):
    for delay in (1.0, 1.001):
        pick = m.select_m3_action(F, {"A": 24}, timer=iter((0., delay)).__next__)
        assert pick["runtime_invariance_ok"] is (delay == 1.0)
    assert pick["selected"] == "STOP" and pick["halt_study"] and pick["rule_class"] == RULE1
    clock = m.M3ActionClock()
    with pytest.raises(RuntimeError, match="slice") as exc:
        m.execute_arm_blind_action(_fork(), pytest.fail, _store(tmp_path, clock), clock,
                                   actual_select_sec=pick["actual_select_sec"], **_launch())
    assert exc.value.classification["rule_class"] == RULE1
    with pytest.raises(RuntimeError, match="slice"):
        _trajectory("1a", F, timer=iter((0., 1.001)).__next__)


def _check_rejection_clock(clock, expected_wall):
    assert clock.elapsed_action_sec == expected_wall
    phases = clock.phases
    row = _rejected(preflight_sec=phases["preflight"], transport_sec=phases["transport"],
                    postflight_quota_sec=phases["postflight"], verification_sec=phases["L1_L5"],
                    install_sec=phases["install"], wall_seconds=clock.elapsed_action_sec)
    result = m._classify(row, context={"query_specs": PRIMARY_SPECS}, enumerated=False)
    assert result["reasons"] == []
    assert result["rule_class"] == settlement.ReceiptRuleClass.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED
    for epoch, offset in ((1, 0.), (2, 601.)):
        end = offset + expected_wall
        event = dict(row, epoch_id=epoch, pub_slot_0_complete_sec=end, pub_slot_1_complete_sec=end)
        assert settlement.validate_action_clock_monotonicity(event) == (True, [])


@pytest.mark.parametrize("postflight_end", [.3, .4])
def test_monotone_phase_rounding_preserves_rule_seven(postflight_end):
    now = 0.
    clock = m.M3ActionClock(timer=lambda: now)
    for phase, end in zip(("preflight", "transport", "postflight", "L1_L5"),
                          (.1, .2, postflight_end, .9), strict=True):
        with clock.meter(phase):
            now = end
    _check_rejection_clock(clock, 1.9)


def test_monotone_random_phase_timelines_with_repeated_ticks():
    rng = Random(365030)
    for _ in range(256):
        origin = now = rng.choice((0., rng.random(), 1e6 * rng.random()))
        clock = m.M3ActionClock(timer=lambda: now)
        for phase in ("preflight", "transport", "postflight", "L1_L5"):
            start = now
            for _ in range(rng.randint(1, 6)):
                with clock.meter(phase):
                    now += 3. * rng.random()
                    assert clock.elapsed_action_sec == float(1 + Fraction(now) - Fraction(origin))
                    now += 3. * rng.random()
            assert clock.phases[phase] == float(Fraction(now) - Fraction(start))
        _check_rejection_clock(clock, float(1 + Fraction(now) - Fraction(origin)))


@pytest.mark.parametrize("start", [0., 601.])
def test_exact_phase_clock_at_inclusive_deadline(start):
    now = 0.
    clock = m.M3ActionClock(start, timer=lambda: now)
    for _ in range(8):
        clock.advance("preflight", .125)
    assert clock.phases["preflight"] == 1.
    with clock.meter("L1_L5"):
        now = 598.
    cutoff = start + 600.
    assert clock.exact_elapsed_action_sec == clock.elapsed_action_sec == 600.
    assert clock.exact_t_action == clock.t_action == cutoff
    event = dict(epoch_id=2 if start else 1, preflight_sec=1., verification_sec=598.,
                 pub_slot_0_complete_sec=cutoff, pub_slot_1_complete_sec=cutoff, wall_seconds=600.)
    assert settlement.validate_action_clock_monotonicity(event) == (True, [])
    event["pub_slot_1_complete_sec"] = nextafter(cutoff, inf)
    assert settlement.validate_action_clock_monotonicity(event) == (False, ["CLOCK_EXCEEDS_WALL_TIME"])


@pytest.mark.parametrize("start", [0., 601.])
def test_ten_binary_tenths_are_strictly_more_than_one_second(start):
    clock = m.M3ActionClock(start, timer=lambda: 0.)
    for _ in range(10):
        clock.advance("preflight", .1)
    clock.advance("L1_L5", 598.)
    assert clock.phases["preflight"] == 1.
    assert clock.exact_elapsed_action_sec == 600 + Fraction(1, 2**54)
    assert clock.t_action == nextafter(start + 600., inf)
    assert clock.elapsed_action_sec >= clock.t_action - start


def test_epoch_two_single_rounding_stays_within_phase_bounds():
    clock = m.M3ActionClock(601., timer=lambda: 0.)
    clock.advance("preflight", 2.9)
    clock.advance("transport", 104.1)
    clock.advance("L1_L5", 180.7)
    assert clock.t_action == nextafter(601. + clock.elapsed_action_sec, 0.)
    event = dict(epoch_id=2, preflight_sec=2.9, transport_sec=104.1, verification_sec=180.7,
                 pub_slot_0_complete_sec=clock.t_action, wall_seconds=clock.elapsed_action_sec)
    assert settlement.validate_action_clock_monotonicity(event) == (True, [])
    event["pub_slot_0_complete_sec"] = nextafter(clock.t_action, 0.)
    assert settlement.validate_action_clock_monotonicity(event) == (False, ["CLOCK_BEFORE_PUBLICATION"])


@pytest.mark.parametrize("preflight", [599., nextafter(599., inf)])
def test_regime_3b_exact_deadline_through_public_replay(tmp_path, preflight):
    family = m.build_sequential_family_spec("S001", "S1", "3b")
    clock = m.M3ActionClock(601., timer=lambda: 0.)
    clock.advance("preflight", preflight)
    store = _store(tmp_path, clock)
    result = m._simulated_step(family, family.arm, family.world_id(family.arm), 2, "B",
                               dict(installed=True), store, clock, (0, 1), {})
    assert clock.exact_elapsed_action_sec == 1 + Fraction(preflight)
    assert clock.exact_t_action == 602 + Fraction(preflight)
    late = preflight > 599.
    expected = nextafter(1201., inf) if late else 1201.
    assert clock.t_action == expected
    routes = family.routes("B")
    specs = {r.route_id: family.query_registry[r.query_id] for r in routes}
    context = dict(query_specs=specs, is_primary=False, epoch_action_cutoff=1201.)
    records = result["route_dispositions"]
    assert [d["query_id"] for d in records] == ["q_B_short", "q_B_long"]
    row = _installed(epoch_id=2, preflight_sec=preflight, wall_seconds=result["wall_seconds"],
                     route_dispositions=records, U=sum(d["paid_amount"] for d in records))
    for d in records:
        slot = d["pub_slot"]
        row.update({slot + "_route_id": d["route_id"], slot + "_value": specs[d["route_id"]].value,
                    slot + "_complete_sec": d["t_complete"], slot + "_paid": d["paid_amount"],
                    slot + "_disposition": d["disposition"]})
    host = m._classify(row, context=context, enumerated=False)
    _check_deadline_replay(store, host, context, expected, [0., 0. if late else 2.])


@pytest.mark.parametrize("start", [0., 601.])
def test_independent_clocks_and_deadline_clamps(start):
    clock, sibling = m.M3ActionClock(start), m.M3ActionClock(start)
    end = start + 600.
    assert clock.t_action == start + 1.
    assert clock.provider_timeout_sec(end) == 120.
    for _ in range(12):
        assert clock.enum_op_timeout_sec(end) == 10.
        clock.advance("transport", 10.)
    for _ in range(16):
        assert clock.lean_timeout_sec(end) == 25.
        clock.advance("L1_L5", 25.)
    assert clock.elapsed_action_sec == 521.
    assert clock.remaining_budget_sec(end) == m.RESIDUAL_OVERHEAD_BUDGET_SEC == 79.
    clock.advance("preflight", 78.75)
    for left in (.25, 0.):
        assert clock.provider_timeout_sec(end) == clock.lean_timeout_sec(end) == left
        assert clock.enum_op_timeout_sec(end) == left
        clock.advance("postflight", .5)
    assert sibling.t_action == start + 1.
    with pytest.raises(RuntimeError, match="CLOCK_MONOTONICITY"):
        clock.advance("install", -.1)


@pytest.mark.parametrize("viable,expected", [(0, 8), (1, 8), (2, 9), (5, 12), (8, 12)])
def test_enum_cap_and_frozen_search_order(viable, expected):
    view = _fork().public_view(executable_action_id="action_0")
    points = {k: ("", k) for k in view["guard_menu"]}
    clock = m.M3ActionClock()
    sizes = (8, 7, 6, 5, 4, 3, 2, 1)
    calls = []

    def replay(prelude, preamble, tactic, goal, seconds, *, concrete):
        assert prelude == "" and 0 < seconds <= 10.
        calls.append(goal)
        clock.advance("transport", seconds)
        if concrete:
            return "VIABLE" if len(calls) <= viable else "NON_VIABLE"
        return "IMPLIED" if len(calls) == 9 else "NON_VIABLE"

    response, data = m._enum_search(view, sizes, {}, clock, 600., binders="(x y : Nat)",
                                    points=points, replay=replay)
    assert len(calls) == data["public_ops_used"] == expected <= m.MAX_PUBLIC_ENUM_OPS
    assert clock.elapsed_action_sec == 1 + expected * 10.
    assert data["public_abstentions"] == int(not viable)
    if viable >= 2:
        assert response["choice_id"] == f"choice_{viable-1}"
        assert data["implication_checks"][0]["best"] == f"choice_{viable}"
    elif viable:
        assert response["choice_id"] == "choice_1" and data["implication_checks"] == []


def test_enum_clamp_includes_current_probe_elapsed():
    ticks = iter((0., 119.5, 120., *([120.] * 10)))
    clock = m.M3ActionClock(timer=ticks.__next__)
    timeouts = []

    def replay(*args, **kwargs):
        timeouts.append(args[-1])
        return "NON_VIABLE"

    with clock.meter("transport"):
        _, evidence = m._enum_search(
            _fork().public_view(executable_action_id="action_0"), (3,) * 8, {}, clock, 600.,
            binders="(x y : Nat)", points={k: ("", k) for k in m._CHOICES}, replay=replay)
    assert timeouts == [.5] and evidence["public_ops_used"] == 1


# Expected values follow §6.2 directly. All first actions are A for the ranked arms.
# Columns are regime, first outcome, Step 2 active B/C values, F/RG, SG.
STATES = (
    ("1a", "paid", (8, 13), "C", "B"), ("1a", "late", (20, 13), "B", "B"),
    ("1a", "reject", (20, 13), "B", "B"),
    ("1b", "paid", (10, 9), "B", "B"), ("1b", "reject", (22, 9), "B", "B"),
    ("2", "paid", (16, 12), "B", "C"), ("2", "late", (16, 12), "B", "C"),
    ("2", "reject", (0, 12), "C", "C"),
    ("3a", "paid", (6, 12), "C", "B"), ("3a", "reject", (6, 12), "C", "B"),
    ("3b", "paid", (2, 12), "C", "B"), ("3b", "reject", (2, 12), "C", "B"),
    ("4a", "paid", (2, 1.5), "STOP", "B"), ("4a", "only1", (2, 9.5), "C", "B"),
    ("4a", "only2", (14, 1.5), "B", "B"), ("4a", "late", (14, 9.5), "B", "B"),
    ("4a", "reject", (14, 9.5), "B", "B"),
    ("4b", "paid", (14, 9), "B", "B"), ("4b", "reject", (14, 9), "B", "B"),
)
SLOT = {"1a": "1a", "1b": "1b", "2": "2_1", "3a": "3", "3b": "3", "4a": "4", "4b": "4", "4c": "4"}


def _slot(regime):
    return "S1:seq:" + SLOT[regime]


def _trajectory(regime, arm, first="paid", second=True, *, prng=None, orders=None, goals=None, **kwargs):
    order = {"A": (1, 0) if first == "only2" else (0, 1), "B": (0, 1), "C": (0, 1)}
    order.update(orders or {})
    family = m.build_sequential_family_spec("S001", "S1", regime, client_orders=order,
                                             fixture_origin=fixture_origin, query_type_digests=goals)
    times = {"paid": (599., 600.), "late": (600.2, 600.3),
             "only1": (600., 600.2), "only2": (600., 600.2)}
    outcomes = [dict(installed=first != "reject", slot_complete_sec=times.get(first)),
                second if isinstance(second, dict) else dict(installed=second)]
    if arm == ENUM:
        for item in outcomes:
            item.update(public_ops_used=9, enum_pub_cex_pruned_count=6)
    kwargs.setdefault("chargeable", arm in family.within_family_arm_order)
    return m.run_sequential_trajectory(
        family, arm, step_outcomes=outcomes, simulation_mode=True, slot_id=_slot(regime),
        prng=prng or sampler.M3PRNG(bytes(32)), **kwargs)


def _check_schema(row):
    assert row["world_id"] == "m3_seq:S001:" + row["arm"]
    assert row["G"] == row["U"] - row["C"]
    assert row["live_dispatches"] == 0 and row["fixture_origin"] == fixture_origin
    assert {"seq_execution_block", "within_family_arm_order", "step_1_initial_paid_routes",
            "step_2_active_demands_before", "tokens", "estimated_usd", "wall_seconds",
            "violations", "provenance"} <= row.keys()
    json.dumps(row, allow_nan=False)
    for step in (1, 2):
        p = f"step_{step}_"
        assert 0 <= row[p+"actual_select_sec"] <= .100
        assert row[p+"installed"] is (row[p+"installed_artifact_id"] is not None)
        stop = row[p+"action"] == "STOP"
        assert (row[p+"residual_menu_ambiguity"] is None) == stop
        assert (row[p+"status"] == AttemptStatus.DECLINED_PRE_DISPATCH) == stop
        assert row[p+"private_ops_used"] == (0 if stop else 16)
        records = row[p+"route_dispositions"]
        assert [r["pub_slot"] for r in records] == (
            ["pub_slot_0", "pub_slot_1"] if row[p+"installed"] else [])
        for rec in records:
            assert set(rec) == {"query_id", "route_id", "pub_slot", "disposition", "paid_amount", "t_complete"}
            assert rec["t_complete"] >= (1. if step == 1 else 602.)
        assert row[p+"paid_queries"] == [r["query_id"] for r in records if r["paid_amount"]]
        assert row[p+"published_routes"] == [r["route_id"] for r in records if r["paid_amount"]]


@pytest.mark.parametrize("regime,first,active,formal,static", STATES)
def test_all_ranked_policy_transitions(regime, first, active, formal, static):
    for arm in (F, RG, SG, ENUM):
        row = _trajectory(regime, arm, first)
        _check_schema(row)
        expected = static if arm == SG else formal
        if arm == RG and formal == "STOP":
            assert (regime, first) == ("4a", "paid")
            expected = "B"
        assert row["step_1_action"] == "A" and row["step_2_action"] == expected
        assert row["step_2_active_demands_before"] == dict(zip("BC", active))
        assert row["step_1_blind_tie_perm"] is row["step_2_blind_tie_perm"] is None
        attempts = 1 + (expected != "STOP")
        if arm == ENUM:
            assert row["llm_calls"] == 0 and row["C"] == 1.25 * attempts
            assert row["provenance"] == "DETERMINISTIC_ENUMERATOR"
            assert row["step_1_public_ops_used"] == 9 and row["step_1_enum_pub_cex_pruned_count"] == 6
            assert row["step_2_public_ops_used"] == (9 if attempts == 2 else 0)
            assert row["step_2_public_abstentions"] == 0
        else:
            assert row["llm_calls"] == attempts and row["C"] == 1.8 * attempts
        if regime == "2" and first == "late":
            assert row["step_1_installed"] and row["step_1_paid_queries"] == []
            assert row["step_1_route_dispositions"][0]["disposition"] == "EXPIRED_EPOCH_CUTOFF"
        if first in ("only1", "only2"):
            assert row["step_1_paid_queries"] == ["q_sh" + first[-1]]


BLIND_STATES = (
    ("1a", "B", "paid", (10, 13)), ("1a", "B", "reject", (22, 13)), ("1a", "C", "paid", (22, 20)),
    ("1b", "B", "paid", (12, 9)), ("1b", "B", "late", (24, 9)), ("1b", "C", "reject", (24, 22)),
    ("2", "C", "paid", (14, 0)), ("2", "C", "reject", (14, 0)),
    ("3a", "B", "paid", (20, 12)), ("3a", "C", "reject", (20, 6)),
    ("3b", "B", "paid", (22, 12)), ("3b", "C", "late", (22, 2)),
    ("4a", "B", "paid", (8, 9.5)), ("4a", "B", "reject", (20, 9.5)),
    ("4a", "C", "paid", (12, 14)), ("4a", "C", "late", (20, 14)),
    ("4b", "B", "paid", (22, 9)), ("4b", "C", "reject", (22, 14)),
) + tuple((r, "A", state, active) for r, state, active, _, _ in STATES)


@pytest.mark.parametrize("regime,first_action,outcome,active", BLIND_STATES)
def test_blind_all_reachable_histories_and_fresh_permutations(regime, first_action, outcome, active):
    remaining = dict(zip((a for a in "ABC" if a != first_action), active))
    eligible = {k for k, v in remaining.items() if v > 0}
    # Find actual independent sampler seeds covering each legal second action.
    for i in range(1000):
        seed = i.to_bytes(32, "big")
        probe = sampler.M3PRNG(seed)
        one, two = [sampler.seq_tie(probe, _slot(regime), 1, k) for k in (1, 2)]
        initial = "AC" if regime == "2" else "ABC"
        roles = sampler.SEQ_ACTION_IDS
        if next(roles[k] for k in one if roles[k] in initial) != first_action:
            continue
        chosen = next(roles[k] for k in two if remaining.get(roles[k], 0) > 0)
        if chosen not in eligible:
            continue
        rng = sampler.M3PRNG(seed)
        row = _trajectory(regime, BLIND, outcome, prng=rng, gen=1)
        _check_schema(row)
        assert row["step_1_action"] == first_action and row["step_2_action"] == chosen
        assert row["step_2_active_demands_before"] == remaining
        assert (row["step_1_blind_tie_perm"], row["step_2_blind_tie_perm"]) == (one, two)
        for k in (1, 2):
            assert rng.counter(f"seq_tie:{_slot(regime)}:1:step_{k}") == 2
        eligible.remove(chosen)
        if not eligible:
            break
    assert not eligible


def test_uniform_blind_permutations_and_regime_2_veto():
    ids = list(sampler.SEQ_ACTION_IDS)
    for values in ((22, 20, 13), (14, 0, 12), (0, 2, 1.5), (0, 0, 12)):
        counts = dict.fromkeys((k for k, v in zip(ids, values) if v), 0)
        for perm in permutations(ids):
            choice = m.select_m3_action(BLIND, dict(zip(ids, values)), tie_order=perm)
            counts[choice["selected"]] += 1
        assert set(counts.values()) == {6 // len(counts)}


@pytest.mark.parametrize("arm", [F, RG, SG, BLIND, ENUM])
def test_preexpired_control_no_calls_no_payment(arm):
    family = m.build_sequential_family_spec("S001", "S1", "4c")
    assert len(family.query_registry) == 6
    assert {(q.release_time, q.deadline_time) for q in family.query_registry.values()} == {(-2., -1.)}
    row = m.run_sequential_trajectory(family, arm, step_outcomes=(), prng=sampler.M3PRNG(bytes(32)),
                                      slot_id="S1:seq:4", simulation_mode=True, chargeable=False)
    _check_schema(row)
    assert row["step_1_action"] == row["step_2_action"] == "STOP"
    assert row["step_2_active_demands_before"] == {"A": 0, "B": 0, "C": 0}
    assert row["llm_calls"] == row["U"] == row["C"] == row["wall_seconds"] == 0


def test_registry_scopes_every_route_and_freezes_one_disjunctive_goal():
    seen = set()
    for fid, arm, regime in product(("S001", "S002"), (F, SG), m.SEQUENTIAL_REGIMES):
        family = m.build_sequential_family_spec(fid, "S1", regime, arm=arm)
        for role, route in family.route_registry.items():
            q = family.query_registry[route.query_id]
            assert isinstance(q, settlement.M3QueryBinding)
            assert q.world_id == family.world_id(arm) and q.target_version == "client-v1"
            expected_role = role if role == "route_surv_clean" else f"{fid}:{arm}:{regime}:{role}"
            assert route.route_id == settlement.scoped_route_id(fid, q, expected_role)
            assert route.route_id not in seen
            seen.add(route.route_id)
        for qid, left, right in (("q_sh", "route_A", "route_B"), ("q_sh1", "route_A", "route_B"),
                                 ("q_sh2", "route_A2", "route_C"),
                                 ("q_surv", "route_surv_clean", "route_B")):
            if qid in family.query_registry:
                a, b = (family.route_registry[key] for key in (left, right))
                assert a.query_id == b.query_id == qid
                assert (a.branch, b.branch) == ("Or.inl", "Or.inr")


def test_frozen_route_registry_cannot_suppress_a_branch_check():
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    changed = dict(family.route_registry)
    changed["route_B"] = replace(changed["route_B"], branch=None)
    with pytest.raises(ValueError):
        replace(family, route_registry=changed)
    with pytest.raises(TypeError):
        family.route_registry["route_B"] = changed["route_B"]


def test_transition_simulation_must_be_explicit_and_cannot_mix_in_forks():
    family = m.build_sequential_family_spec("S001", "S1", "3a")
    options = dict(step_outcomes=[True, True], prng=sampler.M3PRNG(bytes(32)), slot_id=_slot("3a"))
    for invalid in ({}, {"simulation_mode": True, "fork_specs": {"B": _fork()}},
                    {"simulation_mode": True, "cold_replay": object()}):
        with pytest.raises(ValueError):
            m.run_sequential_trajectory(family, F, **options, **invalid)


def test_registry_dependencies_and_frozen_gross_priority():
    for regime in m.SEQUENTIAL_REGIMES:
        family = m.build_sequential_family_spec("S001", "S1", regime)
        assert all(len(family.routes(a)) == 2 for a in "ABC")
        for a in "ABC":
            expected = ("A", "B") if regime == "2" and a == "B" else (a,)
            assert all(r.deps == expected for r in family.routes(a))
        if regime == "2":
            assert family.demands(0.) == {"A": 14, "B": 0, "C": 12}
            assert m._priority(family) == ["action_0", "action_2", "action_1"]
        if regime == "3a":
            assert family.demands(0.) == {"A": 20, "B": 18, "C": 12}
            assert m._priority(family) == ["action_0", "action_1", "action_2"]
        if regime in ("1a", "1b", "4a"):
            assert family.routes("A")[0].query_id == family.routes("B")[0].query_id
        if regime == "4a":
            assert family.routes("A")[1].query_id == family.routes("C")[0].query_id


def test_epoch_zero_is_durable_and_duplicate_never_replaces_it(tmp_path):
    def factory(*_, clock):
        return _store_at_path(tmp_path, clock)

    def _store_at_path(path, clock):
        return m.M3SettlementStore(path / "primary", path / "mirror", clock=clock)

    row = _trajectory("3a", SG, store_factory=factory)
    routes = m.build_sequential_family_spec("S001", "S1", "3a", arm=SG).route_registry
    assert row["step_1_initial_paid_routes"] == [dict(
        route_id=routes["route_surv_clean"].route_id, query_id="q_surv", pub_slot="initial_clean_route",
        t_complete=0., disposition="PAID_TIMELY", paid_amount=12.)]
    assert row["U"] == 12 + 20 + 6
    duplicate, other = row["step_2_route_dispositions"]
    assert duplicate["route_id"] == routes["route_B"].route_id and duplicate["disposition"] == "DUPLICATE_ALREADY_PAID"
    assert other["paid_amount"] == 6 and row["step_2_published_routes"] == [routes["route_B2"].route_id]
    state = settlement.recover_settlement_state(tmp_path / "primary", tmp_path / "mirror")
    assert state.records[0].bound.epoch_id == 0 and state.paid_queries["q_surv"] == 0.
    assert routes["route_surv_clean"].route_id in state.published_routes
    assert routes["route_B"].route_id not in state.published_routes
    assert len(state.records) == 5 and not state.blocks_confirmation
    with pytest.raises(m.JournalConflictError):
        _trajectory("3a", SG, store_factory=factory)


@pytest.mark.parametrize("order,amount", [((0, 1), 0.), ((1, 0), 2.)])
def test_short_query_expires_in_place(order, amount):
    row = _trajectory("3b", SG, second=dict(installed=True, slot_complete_sec=(1200.9, 1201.1)),
                      orders={"B": order})
    records = row["step_2_route_dispositions"]
    assert [d["t_complete"] for d in records] == [1200.9, 1201.1]
    by_query = {d["query_id"]: d for d in records}
    assert by_query["q_B_short"]["disposition"] == "EXPIRED_QUERY_DEADLINE"
    assert by_query["q_B_long"]["paid_amount"] == amount and row["U"] == 22. + amount


@pytest.mark.parametrize("arm", [ENUM, RG, F])
def test_hidden_audit_rejects_nonchargeable_trajectory_and_ledger(arm):
    row = _trajectory("1a", arm, chargeable=False)
    assert not row.installation_ledger
    assert len(row.execution_commitment.installed_artifacts) == 2
    audit, excluded = [], []
    for world, step, action, aid in row.execution_commitment.installed_artifacts:
        rec = (row["family_id"], arm, world, step, action, aid, f"m3_decl_S001_{action}",
               row[f"step_{step}_proof_body_sha256"], "1a", False, row["provenance"])
        excluded.append(rec)
        audit.append(dict(family_id=rec[0], arm=rec[1], world_id=rec[2], step=rec[3],
                          action=rec[4], artifact_id=rec[5], decl_name=rec[6],
                          proof_body_sha256=rec[7], passed=False))
    for rows, ledger in (([row], row.installation_ledger), ([row], excluded), ([], excluded)):
        with pytest.raises(ValueError, match="chargeable"):
            settlement.build_sequential_hidden_audit_summary(rows, audit, installation_ledger=ledger)


def test_audit_artifact_join_same_proof_in_distinct_worlds():
    rows = [_trajectory("4a", arm) for arm in (F, RG, SG, BLIND)]
    audit = []
    for row in rows:
        for step in (1, 2):
            action = row[f"step_{step}_action"]
            artifact_id = row[f"step_{step}_installed_artifact_id"]
            if action != "STOP":
                audit.append(dict(family_id=row["family_id"], arm=row["arm"], world_id=row["world_id"],
                                  step=step, action=action, artifact_id=artifact_id,
                                  decl_name=f"m3_decl_S001_{action}",
                                  proof_body_sha256=sha256(b"synthetic proof").hexdigest(), passed=True))
    ledger = tuple(occ for row in rows for occ in row.installation_ledger)
    result = settlement.build_sequential_hidden_audit_summary(rows, audit, installation_ledger=ledger)
    assert result["installed_repairs_denominator"] == len({rec["artifact_id"] for rec in audit}) == 7
    assert result["failed_count"] == 0 and not result["SEQ_HIDDEN_AUDIT_FAIL"]
    with pytest.raises(ValueError):
        settlement.build_sequential_hidden_audit_summary(rows, audit[:-1], installation_ledger=ledger)
    with pytest.raises(ValueError, match="Conflicting"):
        settlement.build_sequential_hidden_audit_summary(
            rows, [audit[0] | {"passed": False}, *audit[1:]], installation_ledger=ledger)
    forged = rows[1] | {"step_2_installed": False, "step_2_installed_artifact_id": None}
    with pytest.raises(ValueError):
        settlement.build_sequential_hidden_audit_summary(
            [rows[0], forged, *rows[2:]], audit[:2] + audit[3:], installation_ledger=ledger)
    mismatch = rows[0] | {"step_1_proof_body_sha256": "e" * 64}
    with pytest.raises(ValueError):
        settlement.build_sequential_hidden_audit_summary(
            [mismatch, *rows[1:]], [audit[0] | {"proof_body_sha256": "e" * 64}, *audit[1:]],
            installation_ledger=ledger)


def test_call_ceilings_are_tied_to_exact_roster():
    counts = dict(zip(m.SEQUENTIAL_REGIMES, (8, 8, 16, 4, 4, 4, 2, 2)))
    assert m.verify_unshared_call_ceilings(counts) == dict(
        primary=384, sequential=42*3*2 + 4*4*2 + 2*0, combined=668)
    with pytest.raises(ValueError):
        m.verify_unshared_call_ceilings(counts | {"1a": 7, "1b": 9})


@pytest.mark.parametrize("regime,ceiling", tuple(zip(
    m.SEQUENTIAL_REGIMES, [35., 34., 30., 44., 42., 23.5, 36., 0.])))
def test_exact_oracle_clean_ceiling(regime, ceiling):
    result = m.exact_small_oracle_clean_ceiling(m.build_sequential_family_spec("S001", "S1", regime))
    assert result["mode"] == "CLEAN_CEILING" and result["llm_calls"] == 0 and result["U"] == ceiling
    if regime == "3b":
        assert result["actions"] == ("B", "A")
    if regime == "4a":
        assert set(result["actions"]) == {"B", "C"}
    if regime == "4c":
        assert result["actions"] == ("STOP", "STOP")


def test_hindsight_maximizes_complete_recorded_histories_only():
    formal = _trajectory("1a", F, "paid", second=False)
    static = _trajectory("1a", SG, "reject", second=True)
    ledger = {r["world_id"]: r.execution_commitment for r in (formal, static)}
    assert (formal["U"], static["U"]) == (22, 20)
    result = m.exact_small_oracle_observed_hindsight([formal, static], regime="1a",
                                                      execution_ledger=ledger)
    assert result["U"] == 22 and result["world_id"] == formal["world_id"]
    assert result["actions"] == ("A", "C") and result["llm_calls"] == 0
    for path, status in result["paths"].items():
        assert status == ("OBSERVED" if path in ("A->B", "A->C") else "UNOBSERVED")
    spliced = formal | {k: v for k, v in static.items() if k.startswith("step_2_")}
    incomplete = formal.copy()
    incomplete.pop("step_2_status")
    for invalid in (spliced, incomplete, formal | {"U": 42}, formal | {"world_id": static["world_id"]},
                    formal | {"step_2_installed": True}, formal | {"family_id": "S002"}):
        with pytest.raises(ValueError):
            m.exact_small_oracle_observed_hindsight([invalid], regime="1a",
                                                      execution_ledger=[formal.execution_commitment])
    with pytest.raises(ValueError):
        m.exact_small_oracle_observed_hindsight([formal, formal], regime="1a", execution_ledger=ledger)
    empty = m.exact_small_oracle_observed_hindsight([], regime="4a", execution_ledger=())
    assert empty["U"] is None and set(empty["paths"].values()) == {"UNOBSERVED"}
    for malformed in (None, "", [None], ledger):
        with pytest.raises(ValueError):
            m.exact_small_oracle_observed_hindsight([], regime="4a", execution_ledger=malformed)


@pytest.mark.parametrize("conflict", ["publication_order", "query_digest"])
def test_hindsight_rejects_intact_commitments_with_conflicting_designs(conflict):
    formal = _trajectory("4b", F, "only1", second=False)
    static = _trajectory("4b", SG, "only2" if conflict == "publication_order" else "only1",
                         second=False, goals={"q_A1": "a" * 64} if conflict == "query_digest" else None)
    assert formal["U"] == 12 and static["U"] == (10 if conflict == "publication_order" else 12)
    assert formal["family_design_digest"] != static["family_design_digest"]
    rows = [formal, static]
    for row in rows:
        entry = row.execution_commitment
        assert entry.family_design_digest == entry.family.family_design_digest == row["family_design_digest"]
        assert entry.family.for_arm(BLIND).family_design_digest == row["family_design_digest"]
        assert m.exact_small_oracle_observed_hindsight(
            [row], regime="4b", execution_ledger=[entry])["U"] == row["U"]
    with pytest.raises(ValueError, match="design"):
        m.exact_small_oracle_observed_hindsight(rows, regime="4b",
                                               execution_ledger=[r.execution_commitment for r in rows])


def test_same_demand_history_splice_and_wrong_slot_are_rejected():
    formal = _trajectory("4b", F, "paid", second=False)
    static = _trajectory("4b", SG, "reject", second=True)
    ledger = (formal.execution_commitment, static.execution_commitment)
    assert formal["step_2_active_demands_before"] == static["step_2_active_demands_before"]
    spliced = formal | {k: v for k, v in static.items() if k.startswith("step_2_")}
    spliced.update(U=36., G=36.-spliced["C"])
    spliced.pop("trajectory_sha256")
    spliced["trajectory_sha256"] = m._digest(spliced)
    with pytest.raises(ValueError, match="spliced"):
        m.exact_small_oracle_observed_hindsight([spliced], regime="4b", execution_ledger=ledger[:1])
    observed = m.exact_small_oracle_observed_hindsight(
        json.loads(json.dumps([formal, static])), regime="4b", execution_ledger=ledger)
    assert observed["U"] == 22.
    with pytest.raises(ValueError, match="slot"):
        m.run_sequential_trajectory(m.build_sequential_family_spec("S001", "S1", "4b"), F,
                                    step_outcomes=(), prng=sampler.M3PRNG(bytes(32)), slot_id="S1:seq:3")


def test_hindsight_requires_independent_immutable_steps_and_installations():
    row = _trajectory("3a", SG)
    commitment = row.execution_commitment
    assert commitment.installed_artifacts == tuple(
        (row["world_id"], i, row[f"step_{i}_action"], row[f"step_{i}_installed_artifact_id"])
        for i in (1, 2))
    with pytest.raises(AttributeError):
        commitment.row_digest = "0" * 64
    for invalid in (None, (), [commitment, commitment], {"wrong-world": commitment},
                    [replace(commitment, family=None)],
                    [replace(commitment, step_2_record=commitment.step_1_record)],
                    [replace(commitment, installed_artifacts=commitment.installed_artifacts[:1])]):
        with pytest.raises(ValueError):
            m.exact_small_oracle_observed_hindsight([row], regime="3a", execution_ledger=invalid)
    assert m.exact_small_oracle_observed_hindsight(
        [row], regime="3a", execution_ledger=[commitment])["U"] == 38
    row["step_1_route_dispositions"][0]["paid_amount"] = 999
    assert json.loads(commitment.step_1_record)["step_1_route_dispositions"][0]["paid_amount"] == 11


def test_non_roster_recomputing_is_only_a_nonchargeable_simulation():
    with pytest.raises(ValueError, match="roster"):
        _trajectory("1a", RG, chargeable=True)
    redundant = _trajectory("1a", RG, chargeable=False)
    assert redundant["chargeable"] is False and redundant["physical_calls"] == 0
    assert (redundant["step_1_action"], redundant["step_2_action"]) == ("A", "C")
    with pytest.raises(ValueError, match="roster"):
        m.exact_small_oracle_observed_hindsight(
            [redundant], regime="1a", execution_ledger=[redundant.execution_commitment])


def test_campaign_ceiling_counts_chargeable_calls_including_rejections():
    rejected = _trajectory("1a", F, first="reject", second=False)
    assert rejected["physical_calls"] == rejected["llm_calls"] == 2
    redundant = _trajectory("1a", RG, chargeable=False)
    schedule = [rejected] * 142 + [redundant]
    assert m.enforce_campaign_call_ceilings(384, schedule) == dict(
        primary=384, sequential=284, combined=668)
    with pytest.raises(ValueError, match="284"):
        m.enforce_campaign_call_ceilings(0, [*schedule, _trajectory("4a", F)])
    with pytest.raises(ValueError, match="668"):
        m.enforce_campaign_call_ceilings(385, schedule)
    for invalid in (rejected | {"physical_calls": 0}, redundant | {"physical_calls": 1},
                    {"chargeable": True, "physical_calls": True}):
        with pytest.raises(ValueError):
            m.enforce_campaign_call_ceilings(384, [invalid])


def test_second_p2b_rename_recovers_both_slots_once_before_epoch_two(tmp_path, monkeypatch):
    renames, synced, stores = [], [], []
    sync = settlement._sync_dir

    def record_sync(path):
        sync(path)
        if len(renames) == 2:
            synced.append(path)

    def interrupt(event):
        if event == "P2b.after_replace":
            renames.append(event)
            if len(renames) == 2:
                raise OSError("second mirror rename")

    def factory(*_, clock):
        stores.append(m.M3SettlementStore(tmp_path / "p", tmp_path / "m", clock=clock, crash_hook=interrupt))
        return stores[-1]

    monkeypatch.setattr(settlement, "_sync_dir", record_sync)
    row = _trajectory("1a", F, store_factory=factory)
    assert not row["violations"] and len(renames) == 4
    assert row["step_2_action"] == "C" and row["U"] == 35
    slots = row["step_1_route_dispositions"]
    assert [s["disposition"] for s in slots] == ["PAID_TIMELY"] * 2
    assert [s["paid_amount"] for s in slots] == [12., 10.]
    store, = stores
    for rec in store.state.records[:2]:
        for root in (store.primary_dir, store.mirror_dir):
            assert root / settlement._route_key(rec.bound) in synced
    for _ in range(2):
        reopened = m.M3SettlementStore(store.primary_dir, store.mirror_dir)
        assert reopened.state == store.state and not reopened.state.blocks_redispatch
        assert [r.as_route_disposition() for r in reopened.state.records[:2]] == slots
        assert len(reopened.state.records) == len(reopened.paid_queries) == 4


def test_interruption_retains_unresolved_dispositions_and_blocks_second_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "mkdtemp", lambda **kw: str(tmp_path / "interrupted"))
    measurements = []

    def interrupt(event):
        if event == "after_measurement":
            measurements.append(event)
            if len(measurements) == 2:
                raise OSError("synthetic interruption before P2a")

    def factory(primary, mirror, *, clock):
        return m.M3SettlementStore(primary, mirror, clock=clock, crash_hook=interrupt)

    row = _trajectory("1a", F, store_factory=factory)
    assert row["halt_study"] and row["U"] is row["G"] is None
    assert row["llm_calls"] == 1 and row["C"] == 1.80 and row["step_2_action"] is None
    # The original durable receipt is evidence of publication, even after revocation.
    receipt, = Path(row["journal_dirs"][0]).glob("*/receipt.primary.json")
    original = json.loads(receipt.read_bytes())
    assert original["disposition"] == "PAID_TIMELY" and original["paid_amount"] == 12.
    one, two = row["step_1_route_dispositions"]
    assert one["disposition"] == "UNRESOLVED" and one["paid_amount"] == 0.
    assert one["t_complete"] == original["t_complete"] == 599.
    assert two["disposition"] == "UNRESOLVED" and two["t_complete"] is None
    assert row["step_1_paid_queries"] == row["step_1_published_routes"] == []
    recovered = settlement.recover_settlement_state(*row["journal_dirs"])
    assert recovered.blocks_redispatch and recovered.attempts[-1].rule_class == RULE2
    assert not recovered.paid_queries and not recovered.published_routes
    with pytest.raises(ValueError):
        m.exact_small_oracle_observed_hindsight([row], regime="1a", execution_ledger=())


@pytest.mark.parametrize("step,times", [(1, (.9, 1.)), (2, (601.9, 602.))])
def test_completion_cannot_precede_decision_slice(step, times):
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    outcomes = [True, True]
    outcomes[step-1] = dict(installed=True, slot_complete_sec=times)
    with pytest.raises(ValueError, match="publication times"):
        m.run_sequential_trajectory(family, F, step_outcomes=outcomes, simulation_mode=True,
                                    prng=sampler.M3PRNG(bytes(32)), slot_id=_slot("1a"))


@pytest.mark.parametrize("gap", [
    "first_preflight", "second_preflight", "transport", "postflight", "L1_L5", "install", "P1a", "P1b"])
def test_action_local_handoffs_expire_both_slots_and_change_step_two(tmp_path, gap):
    now = 0.
    clock = m.M3ActionClock(timer=lambda: now)
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    world = family.world_id(F)
    routes = family.routes("A")
    repair = m._fixture_artifact(world, "m3_decl_S001_A", "proof")
    clients = tuple(m._fixture_artifact(
        world, r.answer_decl, r.route_id, "client-v1", query=family.query_registry[r.query_id],
        branch=r.branch) for r in routes)
    charged = False

    def delay(boundary):
        nonlocal now, charged
        if boundary == gap and not charged:
            now += .2
            charged = True

    def hook(event):
        if event.endswith(".before_write"):
            delay(event.split(".")[0])

    store = _store(tmp_path, clock, crash_hook=hook)
    now += 2000.  # No sibling waiting belongs to this dispatch.
    with clock.meter("preflight"):
        delay("first_preflight")
        store.record_attempt_dispatch("attempt", family.family_id, world, "A")
    delay("second_preflight")
    with clock.meter("preflight"):
        now += 79.9
    for phase, duration in (("transport", 119.), ("postflight", 0.), ("L1_L5", 400.)):
        delay(phase)
        with clock.meter(phase):
            now += duration
    delay("install")
    assert clock.remaining_budget_sec(600.) == pytest.approx(0. if charged else .1)
    records = m._publish(store, clock, family.family_id, world, 1, routes, family.query_registry,
                         (0, 1), {"A": repair}, clients, attempt_id="attempt")
    assert charged and [d["t_complete"] for d in records] == pytest.approx([600.1, 600.1])
    assert all(d["disposition"] == "EXPIRED_EPOCH_CUTOFF" for d in records)
    assert clock.elapsed_action_sec == pytest.approx(600.1) and not store.paid_queries
    demands = family.demands(601., attempted={"A"}, installed={"A"}, paid=store.paid_queries)
    assert m._decision(F, demands, m._priority(family), None)[0] == "B"


@pytest.mark.parametrize("use_default_store_timer", [False, True])
def test_validation_crossing_cutoff_is_charged_to_first_slot(tmp_path, monkeypatch, use_default_store_timer):
    now = 0.
    clock = m.M3ActionClock(timer=lambda: now)
    clock.advance("preflight", 598.9)
    store = (m.M3SettlementStore(tmp_path / "p", tmp_path / "m") if use_default_store_timer
             else _store(tmp_path, clock))
    validate = store._validate

    def delayed(*args):
        nonlocal now
        now = .2
        return validate(*args)

    monkeypatch.setattr(store, "_validate", delayed)
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    world = family.world_id(F)
    routes = family.routes("A")
    repair = m._fixture_artifact(world, "m3_decl_S001_A", "proof")
    clients = tuple(m._fixture_artifact(
        world, r.answer_decl, r.route_id, "client-v1", query=family.query_registry[r.query_id],
        branch=r.branch) for r in routes)
    store.record_attempt_dispatch("attempt", family.family_id, world, "A")
    records = m._publish(store, clock, family.family_id, world, 1, routes, family.query_registry,
                         (0, 1), {"A": repair}, clients, attempt_id="attempt")
    assert [r["t_complete"] for r in records] == pytest.approx([600.1, 600.1])
    assert all(r["disposition"] == "EXPIRED_EPOCH_CUTOFF" for r in records)
    assert clock.elapsed_action_sec == pytest.approx(600.1) and not store.paid_queries


def test_phase_two_overhead_changes_only_subsequent_payment(tmp_path):
    now = 0.

    def meter_durability(event):
        nonlocal now
        if event == "P1b.after_dir_fsync":
            now += .25
        if event == "P2b.after_dir_fsync":
            now += .5

    clock = m.M3ActionClock(timer=lambda: now)
    clock.advance("preflight", 598.75)
    store = _store(tmp_path, clock, crash_hook=meter_durability)
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    world = family.world_id(F)
    routes = family.routes("A")
    repair = m._fixture_artifact(world, "m3_decl_S001_A", "synthetic proof")
    clients = tuple(m._fixture_artifact(
        world, r.answer_decl, r.route_id, "client-v1", query=family.query_registry[r.query_id],
        branch=r.branch) for r in routes)
    store.record_attempt_dispatch("attempt", family.family_id, world, "A")
    records = m._publish(store, clock, family.family_id, world, 1, routes, family.query_registry,
                         (0, 1), {"A": repair}, clients, attempt_id="attempt")
    assert [(r["t_complete"], r["disposition"], r["paid_amount"]) for r in records] == [
        (600., "PAID_TIMELY", 12.), (600.75, "EXPIRED_EPOCH_CUTOFF", 0.)]
    assert clock.elapsed_action_sec == store.t_action == 601.25
    assert [clock.phases[k] for k in m._SLOT_PHASES] == [.25, .5, .25, .5]
    assert store.paid_queries == {"q_sh": 600.}


def _simulate_4b(family, arm, **design):
    return m.run_sequential_trajectory(
        family, arm, simulation_mode=True, slot_id="S1:seq:4", prng=sampler.M3PRNG(bytes(32)),
        step_outcomes=[dict(installed=arm == SG, **design), False])


@pytest.mark.parametrize("field", [
    "action_target_digest", "guard_menu_sha256", "public_cex_sha256", "residual_menu_ambiguity",
])
def test_hindsight_freezes_action_inputs_before_comparing_arms(field):
    family = m.build_sequential_family_spec("S001", "S1", "4b")
    formal, static = [_simulate_4b(family, arm, residual_menu_ambiguity=1) for arm in (F, SG)]
    winner = m.exact_small_oracle_observed_hindsight(
        [formal, static], regime="4b", execution_ledger=[formal.execution_commitment, static.execution_commitment])
    assert winner["world_id"] == static["world_id"] and winner["U"] == 22.
    changed = {field: 8 if field == "residual_menu_ambiguity" else "a" * 64}
    with pytest.raises(ValueError, match="design"):
        _simulate_4b(family, SG, **changed)
    other = replace(family.action_designs["A"], **changed)
    designs = dict(family.action_designs, A=other)
    modified = replace(family, action_designs=designs)
    designs.clear()
    assert modified.action_designs["A"] == other
    static = _simulate_4b(modified, SG)
    assert formal["family_design_digest"] != static["family_design_digest"]
    with pytest.raises(ValueError, match="design"):
        m.exact_small_oracle_observed_hindsight(
            [formal, static], regime="4b", execution_ledger=[formal.execution_commitment, static.execution_commitment])


@pytest.mark.parametrize("value", [None, True, 1., "1", 0, 9, 8])
def test_hindsight_rechecks_frozen_ambiguity_even_on_self_consistent_ledger(value):
    family = m.build_sequential_family_spec("S001", "S1", "4b")
    with pytest.raises(ValueError, match="design"):
        _simulate_4b(family, SG, residual_menu_ambiguity=value)
    row = _simulate_4b(family, F)
    row["step_1_residual_menu_ambiguity"] = value
    row["trajectory_sha256"] = m._trajectory_digest(row)
    ledger = replace(row.execution_commitment, row_digest=row["trajectory_sha256"],
                     step_1_record=m._step_record(row, 1))
    with pytest.raises(ValueError, match="ambiguity"):
        m.exact_small_oracle_observed_hindsight([row], regime="4b", execution_ledger=[ledger])


def test_hindsight_requires_null_ambiguity_at_stop():
    row = _trajectory("4a", F)
    assert row["step_2_action"] == "STOP" and row["step_2_residual_menu_ambiguity"] is None
    row["step_2_residual_menu_ambiguity"] = 1
    row["trajectory_sha256"] = m._trajectory_digest(row)
    ledger = replace(row.execution_commitment, row_digest=row["trajectory_sha256"],
                     step_2_record=m._step_record(row, 2))
    with pytest.raises(ValueError, match="STOP"):
        m.exact_small_oracle_observed_hindsight([row], regime="4a", execution_ledger=[ledger])


def test_shared_raw_timer_store_meters_install_to_settle_handoff(tmp_path):
    family = m.build_sequential_family_spec("S001", "S1", "1a")
    world = family.world_id(family.arm)
    routes = family.routes("A")
    repair = m._fixture_artifact(world, "m3_decl_S001_A", "proof")
    clients = tuple(
        m._fixture_artifact(world, x.answer_decl, x.route_id, "client-v1",
                            query=family.query_registry[x.query_id], branch=x.branch)
        for x in routes
    )
    now = 0.0

    def timer():
        return now

    clock = m.M3ActionClock(timer=timer)
    store = settlement.M3SettlementStore(tmp_path / "p", tmp_path / "m", clock=timer)
    orig_settle = store.settle_action_slots

    def handoff(*args, **kwargs):
        nonlocal now
        now += 0.2
        return orig_settle(*args, **kwargs)

    store.settle_action_slots = handoff
    with clock.meter("preflight"):
        store.record_attempt_dispatch("attempt_raw", family.family_id, world, "A")
        now += 79.9
    with clock.meter("transport"):
        now += 119.0
    with clock.meter("postflight"):
        pass
    with clock.meter("L1_L5"):
        now += 400.0
    m._publish(store, clock, family.family_id, world, 1, routes, family.query_registry,
               (0, 1), {"A": repair}, clients, attempt_id="attempt_raw")
    reopened = settlement.M3SettlementStore(tmp_path / "p", tmp_path / "m",
                                            route_registry=store.route_registry).state
    assert [round(r.t_complete, 5) for r in reopened.records] == [600.1, 600.1]
    assert sum(r.paid_amount for r in reopened.records) == 0.0
    demands = family.demands(601.0, attempted={"A"}, installed={"A"}, paid=reopened.paid_queries)
    assert m._decision(family.arm, demands, m._priority(family), None)[0] == "B"


def test_transport_budget_origin_and_conservative_subprocess_clamps():
    from fractions import Fraction
    # P1-01: sampling budget at the transport phase origin avoids double-counting.
    ticks = iter([0.0, 589.0, 589.0, 598.875])
    clock = m.M3ActionClock(timer=ticks.__next__)
    with clock.meter("preflight"):
        pass
    with clock.meter("transport"):
        limit = clock.exact_provider_timeout_sec(600.0, sample=False)
    assert limit == Fraction(10) and clock.exact_phase("transport") == Fraction(9875, 1000)
    assert not (clock.exact_phase("transport") > limit)

    # P1-02: subprocess timeout clamps round conservatively downward, never above exact budget.
    for elapsed_target, expected_exact in [
        (Fraction(589) + Fraction(1, 2**50), Fraction(10) - Fraction(1, 2**50)),
        (Fraction(574) + Fraction(1, 2**49), Fraction(25) - Fraction(1, 2**49)),
    ]:
        c = m.M3ActionClock(timer=lambda: 0.0)
        c._phases["preflight"] += elapsed_target
        c._injected += elapsed_target
        assert c.exact_remaining_budget_sec(600.0) == expected_exact
        assert Fraction(c.remaining_budget_sec(600.0)) <= expected_exact
        assert Fraction(c.lean_timeout_sec(600.0)) <= expected_exact
        assert Fraction(c.enum_op_timeout_sec(600.0)) <= expected_exact

    # P1-02: enumeration retains a positive 2^-47 cumulative remainder even when float(transport)==120.0.
    c_enum = m.M3ActionClock(timer=lambda: 0.0)
    c_enum._phases["transport"] += Fraction(120) - Fraction(1, 2**47)
    c_enum._injected += Fraction(120) - Fraction(1, 2**47)
    assert c_enum.phases["transport"] == 120.0
    rem = Fraction(m.MAX_PROVIDER_TIMEOUT_SEC) - c_enum.exact_phase("transport")
    assert rem == Fraction(1, 2**47) and c_enum._float_floor(rem) > 0.0

