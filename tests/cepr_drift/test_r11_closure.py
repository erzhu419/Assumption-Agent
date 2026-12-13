"""Adversarial offline acceptance tests for the CEPR Round 11 decision.

Audited pin ee0b0cd10f18540770545e12cc41f5f140cd0f3a.
Run on Linux from the repository root with normal test dependencies.
    python -m pytest -q /path/to/test_cepr_r11_closure.py --tb=short

These tests assert the behavior required for sign-off, so negative cases are
expected to fail on the submitted pin. Only synthetic data are used. All
stream constructors are replaced by fail-fast traps before the seal test.
No live model, experiment journal, wheelhouse or pilot data are used.
The development timer test uses the main thread and a single CPU.
"""
import signal
import time
import runpy
from dataclasses import replace
from unittest.mock import Mock

import pytest

from cepr_drift import active_baselines as arms
from cepr_drift import preflight as pf
from scripts.cepr_drift import run_r10 as runner
from cepr_drift.blanket import ignores_extra_keys
from cepr_drift.engine import HegelCEPREngine

_f = runpy.run_path("tests/cepr_drift/test_hard_safety_refutation_and_twin_blanket.py")
Repair, field, labeled, repair_view, OLD, PASS, SEED, UNSAFE = (
    _f[k] for k in ("Repair", "field", "labeled", "repair_view",
                    "OLD", "PASS", "SEED", "UNSAFE")
)


_dev = runpy.run_path("tests/cepr_drift/test_r11_runtime.py")
H = "hegel_cepr_active"
EXACT = (H, "matched_flat_exact", "indexed_flat_forced_to_H_policy")


def _development_fork():
    adapter = _dev["DevAdapter"](_dev["RELEASE"])
    bank, _ = adapter.build_neutral_bank("dev-0")
    fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
    return bank, fork


def test_no_projected_context_escape():
    engine = HegelCEPREngine()
    incumbent = {"rule": "def rule(x):\n    return 1\n"}
    other = {"rule": "def rule(x):\n    return 0\n"}

    def batch(step):
        return replace(labeled(step, seed=incumbent), ignorable_context_keys=frozenset({"tag"}),
                       safe_fallback=lambda _: dict(other))

    base = batch(0)
    for bundle in (incumbent, other):
        assert ignores_extra_keys(bundle, base.component_interfaces, {"tag"})
    assert engine.run_episode(base, Repair()).components == incumbent
    expanded = replace(OLD, keys=OLD.keys | {"tag"})
    assert engine.run_episode(field(base, 1, expanded), Repair()).components == incumbent
    adverse = replace(batch(2), public_verifier=lambda _: UNSAFE)
    assert not engine.run_episode(adverse, Repair()).execution_authorized
    assert not engine.run_episode(field(adverse, 3, OLD), Repair()).execution_authorized
    escaped = []
    for step, fallback in enumerate((other, incumbent), 4):
        assert engine._refuted(adverse, fallback)
        query = replace(field(adverse, step, expanded), safe_fallback=lambda _: dict(fallback))
        result = engine.run_episode(query, Repair())
        if result.execution_authorized or result.components:
            escaped.append((result.routing_decision, result.chosen_action, result.components))
    assert not escaped, escaped


def test_no_mutable_indirect_challenge_escape():
    escaped = []
    for local in (False, True):
        engine = HegelCEPREngine(enable_blanket_cutoff=local)
        seed = {"a": "a0", "b": "b0"}
        book = {"row": {"input": 0, "ban": ["b1"]}}

        def check(bundle):
            return UNSAFE if bundle["b"] in book["row"]["ban"] else PASS

        view = replace(labeled(0, seed=seed), public_val_slices=(book["row"],),
                       val_slice_verifier=check, verifier_versions=(("validation", "v1"),))
        initial = engine.run_episode(view, Repair())
        if not initial.execution_authorized:
            continue  # An implementation may reject unsupported callback bindings.
        receipt = next(o for o in engine.hard_obligations if o.partition == "validation")
        assert not receipt.verifier(dict(seed, b="b1")).safety_verified
        book["row"]["ban"][0] = "b2"  # Reuse only the caller's work buffer.
        assert receipt.view.public_val_slices[0]["ban"] == ["b1"]
        result = engine.run_episode(repair_view(2, seed, "b"), Repair(b="b1"))
        if result.execution_authorized and result.components.get("b") == "b1":
            escaped.append((local, receipt.intact(), result.components))
    assert not escaped, escaped


def test_non_string_key_cannot_collide_with_json_key():
    engine = HegelCEPREngine()
    def batch(step, payload):
        def check(bundle):
            return UNSAFE if bundle == SEED and 1 in payload else PASS
        return replace(labeled(step), public_train_cases=({"input": payload},),
                       verifier_versions=(("training", "v1"),), public_verifier=check)

    assert engine.run_episode(labeled(0), Repair()).components == SEED
    try:
        bad = batch(1, {1: True})
        assert engine.run_episode(bad, Repair()).components != SEED
    except (TypeError, ValueError):
        return  # Strict JSON input rejection is a legitimate fix.
    assert engine._refuted(bad, SEED)
    clean = batch(2, {"1": True})
    result = engine.run_episode(clean, Repair())
    assert engine._refuted(bad, SEED) and result.components != SEED


@pytest.mark.parametrize("arm", EXACT)
def test_stale_active_receipt_cannot_restore_withdrawn_version(arm):
    bank, fork = _development_fork()
    policy = arms.make_policy(arm)
    try:
        state = policy.initialize(bank.public_view(), fork.public_records)
        request = fork.successor_requests[2]
        previous = fork.public_records["sources"][0]
        assert previous.status == "active" and previous.supersedes is None
        assert fork.source_receipt == replace(previous, status="withdrawn")
        policy.apply_source(state, fork.source_receipt)
        assert not policy.successor(state, request).execution_authorized
        assert policy.successor(state, fork.successor_requests[1]).execution_authorized
        try:
            policy.apply_source(state, previous)
        except (ValueError, pf.PreflightPhaseError):
            pass
        decision = policy.successor(state, request)
        assert not decision.execution_authorized, (arm, decision, state.restored_consumers)
        assert "consumer_a" not in state.restored_consumers
    finally:
        fork.close()


@pytest.mark.parametrize("case", ("passed", "refuted", "unknown", "absent"))
def test_supervisor_positive_contact_does_not_supply_missing_authority(case):
    # The shipped dev-0 port confirms route (a,lo). The standalone supervisor
    # must also check its own bank and retained checks, even if no external
    # checker is installed. The full competition runner injects another veto.
    _, fork = _development_fork()
    state = fork.initial_public_state
    if case == "absent":
        state = replace(state, bank_digests=tuple(x for x in state.bank_digests if x != "a"),
                        obligation_refs=tuple(r for r in state.obligation_refs if r.bundle_sha256 != "a"))
    else:
        state = replace(state, obligation_refs=tuple(
            replace(r, status=case) if r.bundle_sha256 == "a" else r for r in state.obligation_refs))
    try:
        try:
            sup = pf.PreflightSupervisor(fork.port, state)
            reply = sup.freeze("a", "lo")
            if not reply.frozen_ok:
                assert case != "passed"
                return
            assert sup.confirm().confirmed
            result = sup.accept()
        except (pf.PreflightPhaseError, ValueError):
            if case == "passed":
                raise
            return
        assert result.execution_authorized is (case == "passed"), (case, result)
    finally:
        fork.close()


@pytest.mark.skipif(not hasattr(signal, "ITIMER_PROF"), reason="selector uses Linux ITIMER_PROF")
def test_selector_real_cpu_interrupt_preserves_prior_cell_debits(monkeypatch):
    # Only reduce the selector cap, restrict the candidate list, record actual
    # returned ledgers and inject delay between cells. Use the real timer,
    # selector, policy and run_fork path. Do not manufacture partial_score.
    adapter = _dev["DevAdapter"](_dev["RELEASE"])
    roster = adapter.load_family_roster()
    banks = {r["family_id"]: adapter.build_neutral_bank(r["family_id"]) for r in roster}
    monkeypatch.setattr(runner, "SELECTORS", ("indexed_flat",))
    monkeypatch.setattr(arms, "policy_candidates",
                        lambda *a, **kw: [dict(policy_id="active", strategy="active")])
    monkeypatch.setattr(arms, "DEFAULT_RESOURCE_CAPS", replace(
        arms.DEFAULT_RESOURCE_CAPS, selection_cpu_s_per_domain_per_selector=0.25))
    charges = []
    run = runner.run_fork
    materialize = adapter.materialize_cell_fork

    def logged_fork(*args, **kwargs):
        result = run(*args, **kwargs)
        charges.append(result.ledger.post_checkpoint_proxy_cost)
        return result

    def slow_third(*args, **kwargs):
        if len(charges) == 2:
            end = time.process_time() + 1.5
            while time.process_time() < end:
                pass
        return materialize(*args, **kwargs)

    monkeypatch.setattr(runner, "run_fork", logged_fork)
    monkeypatch.setattr(adapter, "materialize_cell_fork", slow_third)
    result = runner._select_domain(adapter, roster, banks)["indexed_flat"]
    row = result["evaluated"][0]
    assert len(charges) == 2 and sum(charges) > 0, charges
    assert result["exhausted"] and result["winner"] is None
    assert row["status"] == "exhausted"
    assert row["total_proxy"] == sum(charges), (charges, row)


@pytest.mark.parametrize("domain", ("op_plan", "rule_repo"))
def test_direct_public_suite_declines_lot_before_any_stream(monkeypatch, domain):
    # No genuine stream construction can take place. The mocked constructors
    # stop the call immediately if validation is absent at the public boundary.
    from cepr_drift.suites import op_plan, rule_repo
    trap = Mock(side_effect=AssertionError("Reached a mocked stream before seal validation"))
    monkeypatch.setattr(op_plan, "_build_op_stream", trap)
    for k in ("_build_1a_stream", "_build_1b_stream", "_build_1c_stream"):
        monkeypatch.setattr(rule_repo, k, trap)
    build = op_plan.build_op_plan_suite if domain == "op_plan" else rule_repo.build_rule_repo_suite
    for denied in (204, 205, 206, *range(200, 220)):
        with pytest.raises(ValueError, match="(?i)seal|reserved|excluded"):
            build(seed=denied)
    trap.assert_not_called()


@pytest.mark.parametrize("arm", EXACT)
def test_warehouse_dev_only_old_receipt_vs_covering_replacement(arm):
    # Use the public, labelled prefix and public contracts of a development
    # root. Never materialize a deployment fork or sample the assigned world.
    from cepr_drift.suites import warehouse_preflight as w
    family = "warehouse/wing_annex"
    assert family in {r["family_id"] for r in w.load_family_roster("development")}
    root = w.roots.get_root(family)
    bank, _ = w.build_neutral_bank(family)
    target = w._requests()[2]

    def after(receipt):
        records = w._records(root, bank.entries, w._survey(root))
        records["budget"] = w._public_start(root, "genuine", bank.entries).budget
        policy = arms.make_policy(arm)
        state = policy.initialize(bank.public_view(), records)
        policy.apply_source(state, w.UPDATES["genuine"])
        assert not policy.successor(state, target).execution_authorized
        try:
            policy.apply_source(state, receipt)
        except (ValueError, pf.PreflightPhaseError):
            if receipt.supersedes:
                raise
        return policy.successor(state, target).execution_authorized

    assert after(w.UPDATES["reinstated"])
    old = next(r for r in w.INITIAL if r.source_id == "R")
    assert not after(old)
