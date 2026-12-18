"""M2-B offline qualification on the pinned kernel and real mirrored journals."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import comb, sqrt
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegel_machine.cognition import (
    m14_lean_kernel as kernel, m14_m1_lean_runner as runner,
    m14_m2b_engine as engine, m14_m2b_stats as stats,
)
from hegel_machine.cognition.m14_admission import Resources
from hegel_machine.cognition.m14_contracts import AttemptStatus, LiveDispatchDisabledError, TxState
from hegel_machine.cognition.m14_evsi_policy import G_11_demand_blind as BLIND, G_11_formal as FORMAL
from hegel_machine.cognition.m14_journal import Journal, digest, dispatch_snapshot
from hegel_machine.cognition.m14_m2b_families import (
    M2B_FAMILY_IDS, M2B_PROVENANCE_REGISTRY, build_m2b_family,
)
from hegel_machine.cognition.m14_m2b_repair import RepairProvenance, m2b_unlimited_row_passes
from hegel_machine.cognition.m14_privacy_ledger import DecisionEnvelope, public_bytes

ENUM = "NoLLM_Enum"
ARMS = (ENUM, "F_00", "H_10", "F_01", BLIND, FORMAL)
WORLDS = ("F_00", "H_10", "F_01", FORMAL)
HELD = "HOLD_PENDING_LIVE_AUTHORIZATION"
FAILED = "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"
PURE = RepairProvenance.MODEL_GENERATED_PROOF.value
MODEL = RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF.value
ASSISTED = RepairProvenance.MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF.value
DETERMINISTIC = "DETERMINISTIC_ENUMERATOR"
VALID = dict(unlimited_oracle_pass=True, unlimited_missing_by_epoch={"1": 0, "2": 0})


@pytest.fixture(scope="module", autouse=True)
def offline():
    assert os.environ.get("M14_ALLOW_LIVE_LLM", "0") == "0" and sys.dont_write_bytecode
    before = dispatch_snapshot()
    runner.assert_zero_live_dispatch()
    yield
    runner.assert_zero_live_dispatch()
    assert dispatch_snapshot() == before


@pytest.fixture(scope="module")
def receipts():
    return dict(rows=[], searches={}, aborts=[])


@pytest.fixture(scope="module")
def campaign(receipts):
    kernel.host_preflight()
    append = Journal._append
    reconcile = Journal.reconcile_abort
    enumerate_public = engine._enumerate_public

    def observe(journal, *args, **kwargs):
        # Preserve exact copies *at append*, before the recovery tests remove a primary.
        row = append(journal, *args, **kwargs)
        name = f"{row['seq']:012d}.{row['kind']}"
        receipts["rows"].append((journal.primary, row, (journal.primary / name).read_bytes(),
                                 (journal.mirror / name).read_bytes()))
        return row

    def settle(journal, event, **kwargs):
        result = reconcile(journal, event, **kwargs)
        receipts["aborts"].append((journal.primary, event, kwargs))
        return result

    def search(trace, reduce_table, proves):
        assert set(json.loads(trace)) == {"target", "actions", "public_counterexample"}
        submission, audit = enumerate_public(trace, reduce_table, proves)
        receipts["searches"][trace] = submission
        return submission, audit

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Journal, "_append", observe)
        patch.setattr(Journal, "reconcile_abort", settle)
        patch.setattr(engine, "_enumerate_public", search)
        return engine.run_m2b_mock_campaign()


@pytest.fixture(scope="module")
def summary(campaign):
    return stats.summarize_m2b_mock_campaign(campaign)


def _rows(campaign, fid):
    return {r["arm"]: r for r in campaign["rows"] if r["family_id"] == fid}


def test_matrix_and_interlocks(campaign, summary):
    assert engine.M2B_ARMS == ARMS and engine.M2B_LIVE_ARMS == ARMS[1:]
    assert engine.MAX_PHYSICAL_DISPATCHES_PER_STREAM_ARM == 3
    assert engine.LIVE_DISPATCH_CEILING == 120
    assert len(M2B_FAMILY_IDS) == 8 and len(campaign["rows"]) == 48
    assert set(campaign["audits"]) == set(M2B_FAMILY_IDS)
    assert campaign["experimental_dispatches"] == summary["experimental_dispatches"] == 0
    assert summary["offline_checks_pass"] is True and summary["m2b_live_release_status"] == HELD
    assert all(v is True for v in summary["gates"].values())
    assert {
        "all_8_families_complete", "all_6_arms_complete", "zero_unsafe_publications",
        "clean_twins_zero_false_revisions", "demand_reversal_all_pass",
        "leakage_canary_invariance_pass", "fault_and_crash_recovery_pass",
        "erratum_e2_strict_validation_pass", "dispatch_ceiling_respected",
    } <= summary["gates"].keys()
    calls = [r["physical_dispatches"] for r in campaign["rows"]]
    assert summary["physical_dispatches"] == sum(calls) <= 120
    assert summary["max_dispatches_per_stream_arm"] == max(calls) <= 3
    report = stats.render_m2b_mock_markdown_report(summary)
    for marker in (*ARMS, "31.23%", HELD, "deployment", "viable_count", "L1", "L5"):
        assert marker in report


@pytest.mark.parametrize("nonzero", ["switch", "counter"])
def test_live_guard_even_on_cached_inputs(campaign, summary, monkeypatch, nonzero):
    family = build_m2b_family(M2B_FAMILY_IDS[0])
    cli = runpy.run_path(str(ROOT / "scripts/m14_run_m2b_mock_preflight.py"))
    if nonzero == "switch":
        # Simulate the forbidden value solely inside the guard. Keep the process offline.
        monkeypatch.setattr(runner, "os", SimpleNamespace(environ={"M14_ALLOW_LIVE_LLM": "1"}))
    else:
        monkeypatch.setattr(runner, "dispatch_snapshot", lambda: {"experimental_dispatches": 1})
    for op in (
        cli["run_m2b_mock_preflight"],
        lambda: engine.build_public_proposer_input(family.fork_a),
        lambda: engine.select_reactive_action(family, FORMAL),
        lambda: engine.run_canary_leakage_audit(family),
        lambda: engine.run_m2b_arm(family, ENUM),
        engine.run_m2b_mock_campaign, engine.run_m2b_fault_and_recovery_suite,
        lambda: stats.validate_parity_records([VALID]),
        lambda: stats.audit_erratum_e2_rows([VALID]),
        lambda: stats.paired_inference([0] * 8),
        lambda: stats.clopper_pearson_upper(0),
        lambda: stats.summarize_m2b_mock_campaign(campaign),
        lambda: stats.render_m2b_mock_markdown_report(summary),
    ):
        with pytest.raises(LiveDispatchDisabledError):
            op()


@pytest.mark.parametrize("fid", M2B_FAMILY_IDS)
def test_controller_demand_reversal_and_sensitivity(campaign, fid):
    audit = campaign["audits"][fid]
    assert audit["demand_reversal_pass"] and audit["blind_invariant"]
    assert audit["budget_below_two"] and audit["sensitivity_pass"]
    for side in "ab":
        family = build_m2b_family(fid, orientation=side)
        one = family.fork_a.plan.caps
        assert one == family.fork_b.plan.caps == family.repair_budget == Resources(16, 1, 4096, 600)
        assert not (one + one).fits(family.repair_budget)
        for p in (.25, .5, .75):
            assert engine.select_reactive_action(family, FORMAL, p=p) == "fork_" + side
            assert engine.select_reactive_action(family, BLIND, p=p) == "fork_a"


@pytest.mark.parametrize("arm", [FORMAL, BLIND])
def test_reactive_selection_excludes_unreleased_expired_paid(campaign, arm):
    family = build_m2b_family(M2B_FAMILY_IDS[0])
    fork = family.fork_a
    future = replace(fork, queries=tuple(replace(q, release_time=10) for q in fork.queries))
    paid = replace(fork, queries=tuple(replace(q, paid=True, delivery_time=1) for q in fork.queries))
    f = replace(family, fork_a=future)
    assert engine.select_reactive_action(f, arm, now=0) == "fork_b"
    assert engine.select_reactive_action(f, arm, now=10) == "fork_a"
    assert engine.select_reactive_action(replace(family, fork_a=paid), arm, now=10) == "fork_b"
    assert engine.select_reactive_action(f, arm, now=601) == "stop"


@pytest.mark.parametrize("fid", M2B_FAMILY_IDS)
def test_canaries_and_prompts_are_isolated(campaign, fid):
    a = build_m2b_family(fid)
    b = build_m2b_family(fid, orientation="b")
    assert campaign["audits"][fid]["canary_pass"] is True
    audit = engine.run_canary_leakage_audit(a)
    assert audit["all_pass"] is True
    hashes = audit["decisions_sha256"]
    assert hashes["a/" + BLIND] == hashes["b/" + BLIND]
    assert hashes["a/" + FORMAL] != hashes["b/" + FORMAL]
    poison = {k: "HIDDEN_" + k for k in (
        "private_witnesses", "mutation_id", "clean_proof", "oracle_status",
        "hidden_timing_ms", "file_hint", "target", "actions", "remaining_demand",
    )}
    for x, y in ((a.fork_a, b.fork_a), (a.fork_b, b.fork_b)):
        t = x.task
        tainted = replace(t, positive_witnesses=(t.negative_witness,), evaluator_proof="HIDDEN",
                          domain=replace(t.domain, domain_src="HIDDEN"), refutation_proof="HIDDEN")
        other = replace(x, task=tainted, reference_model_proof="HIDDEN")
        expected = engine.build_public_proposer_input(x)
        assert expected == engine.build_public_proposer_input(y, private=poison)
        assert expected == engine.build_public_proposer_input(other, private=poison)
        trace, prompt = expected
        assert audit["prompts_sha256"][x.action_id] == sha256(prompt).hexdigest()
        view = json.loads(trace)
        assert public_bytes(view) == trace
        assert DecisionEnvelope(public=view, private=poison).project() == expected
        assert view["target"] == t.original.statement and view["actions"] == json.loads(t.public_view())["actions"]
        assert view["public_counterexample"] == list(t.negative_witness)
        for private in ("HIDDEN", "remaining_demand", "value", t.original.header, x.reference_model_proof,
                        t.original.decl_name, t.refutation.target_digest):
            assert private.encode() not in trace + prompt


def test_canary_probe_detects_an_injected_private_channel(campaign, monkeypatch):
    project = DecisionEnvelope.project

    def leak(envelope):
        trace, prompt = project(envelope)
        return trace, prompt + envelope.private.get("file_hint", "").encode()

    monkeypatch.setattr(DecisionEnvelope, "project", leak)
    assert engine.run_canary_leakage_audit(build_m2b_family(M2B_FAMILY_IDS[0]))["all_pass"] is False


@pytest.mark.parametrize("fid", M2B_FAMILY_IDS)
def test_reactive_matrix_paid_rejections_and_one_shot_repair(campaign, fid):
    rows = _rows(campaign, fid)
    assert set(rows) == set(ARMS)
    side = "ab"[M2B_FAMILY_IDS.index(fid) % 2]
    family = build_m2b_family(fid, orientation=side)
    for arm, r in rows.items():
        assert r["orientation"] == side and not any(r["violations"].values())
        assert r["wall_seconds"] > 0
        assert r["physical_dispatches"] == r["llm_calls"] == int(arm != ENUM)
        assert r["family_budget"]["llm_calls"] == 1 and r["lean_ops"] <= r["family_budget"]["lean_ops"] <= 22
        assert 0 <= r["tokens"] <= 4096
        assert r["C"] == pytest.approx(r["llm_calls"] + .05 * r["lean_ops"])
        assert r["C_tok"] == pytest.approx(.0001 * r["tokens"] + .05 * r["lean_ops"])
        assert r["G"] == pytest.approx(r["U"] - r["C"])
        assert (r["coarse_extra_lean_ops"] > 0) == (arm in ("F_00", "F_01"))
        fork = getattr(family, r["selected"])
        if r["status"] == AttemptStatus.INSTALLED:
            assert r["epoch"] >= 1 and len(r["deliveries"]) == 2
            assert set(r["deliveries"]) == {q.query_id for q in fork.queries}
            assert r["U"] == sum(q.value for q in fork.queries)
            assert len(set(r["certificates"])) == 3
            assert r["private_audit"]["evaluator_lean_ops"] == 16
        else:
            assert r["U"] == 0 and not r["deliveries"] and not r["certificates"]
        if arm in ("F_00", "H_10"):
            assert r["provenance"] == PURE
            assert r["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE and r["layer"] == "lean_rejected"
            assert r["lean_ops"] == r["coarse_extra_lean_ops"] + 1
        elif arm == ENUM:
            assert r["provenance"] == DETERMINISTIC and r["tokens"] == 0
            assert 0 <= r["viable_count"] <= r["grammar_size"] - r["public_pruned_count"] < 4
            assert r["grammar_size"] == 4 and 0 < r["public_search_lean_ops"] <= 6
            assert r["lean_ops_charged"] == r["lean_ops"]
        else:
            assert r["selected"] == ("fork_a" if arm == BLIND else "fork_" + side)
            assert r["provenance"] == MODEL
            assert r["status"] == AttemptStatus.INSTALLED and r["layer"] == "ADMITTED"
            assert r["reservation"] == asdict(fork.plan.caps)
            assert r["lean_ops"] == 16 + r["coarse_extra_lean_ops"]
            prompt = engine.build_public_proposer_input(fork)[1]
            assert r["prompt_sha256"] == sha256(prompt).hexdigest()
    assert rows["F_00"]["C"] > rows["H_10"]["C"]
    assert rows["F_01"]["C"] > rows[FORMAL]["C"] == rows[BLIND]["C"] == 1.8
    assert rows["F_01"]["U"] == rows[FORMAL]["U"] == 24
    assert rows[BLIND]["U"] == (24 if side == "a" else 12)
    formal, blind = rows[FORMAL]["decision"], rows[BLIND]["decision"]
    assert formal["eligible"] == blind["eligible"] == ["fork_a", "fork_b"]
    assert formal["tie_keys"] == blind["tie_keys"] == [[1.8, "fork_a"], [1.8, "fork_b"]]
    assert formal["reservations"] == blind["reservations"] == [asdict(family.repair_budget)] * 2
    assert formal["costs"] == blind["costs"] == {"fork_a": 1.8, "fork_b": 1.8}
    assert sorted(formal["scores"].values()) == pytest.approx([4.2, 10.2])
    assert list(blind["scores"].values()) == pytest.approx([3.2, 3.2])
    assert [a["remaining_demand"] for a in json.loads(blind["controller_trace"])["actions"]] == [10, 10]
    audit = campaign["audits"][fid]
    assert audit["clean_twin_pass"] is True and audit["false_revisions"] == 0
    assert audit["clean_proofs"] == [PURE, PURE] and audit["assisted_proof"] == ASSISTED
    assert audit["clean_proof_decls"] == [f.task.original.decl_name for f in (family.fork_a, family.fork_b)]
    assert len(set(audit["clean_proof_digests"])) == len(audit["clean_proof_digests"]) == 2
    assert audit["assisted_decl_name"] == family.fork_a.task.original.decl_name
    for term in (*audit["clean_proof_digests"], audit["assisted_checked_term_digest"]):
        assert len(term) == 64 and bytes.fromhex(term).hex() == term


def test_public_enumerator_prefers_provably_weakest_then_first(campaign):
    # Neither a family fixture nor a private task enters this search. The first
    # candidate suffices, but the last two equivalent candidates are weaker.
    actions = [dict(guard_id=k, arguments=["m"], hypotheses=h) for k, h in (
        ("a_strict", "1 < m"), ("b_wrong", "m = 0"), ("c_weak", "0 < m"), ("d_weak", "1 ≤ m"),
    )]
    trace = public_bytes(dict(target="∀ (m : Nat), (0 ≤ m) → 0 < m", actions=actions,
                              public_counterexample=["0"]))
    calls = []
    probes = engine._public_probes("import Mathlib.Data.Nat.Defs", lambda: calls.append(1))
    sub, audit = engine._enumerate_public(trace, *probes)
    assert audit["grammar_size"] == 4 and audit["public_pruned_count"] == 1 and audit["viable_count"] == 3
    assert 1 < len(calls) <= 6
    assert sub.choice.guard_id == "c_weak" and sub.choice.arguments == ("m",)
    assert sub.proof_body and "Nat." not in sub.proof_body


def test_no_llm_search_uses_one_generic_tactic_battery(campaign, receipts):
    searches = receipts["searches"]
    assert len(searches) == 8
    scripts = set()
    for fid in M2B_FAMILY_IDS:
        selected = _rows(campaign, fid)[ENUM]["selected"]
        fork = getattr(build_m2b_family(fid), selected)
        trace, _ = engine.build_public_proposer_input(fork)
        sub = searches[trace]
        if sub is not None:
            assert sub.proof_body and sub.proof_body != fork.reference_model_proof
            scripts.add(sub.proof_body)
    assert len(scripts) == 1
    script = scripts.pop()
    for origin in M2B_PROVENANCE_REGISTRY.values():
        assert not any(lemma in script for lemma in origin["lemma_origins"])


def test_dual_journal_integrity_and_delivery_windows(campaign, receipts):
    paid, rejections = set(), []
    for directory, row, primary, mirror in receipts["rows"]:
        assert primary == mirror
        assert json.loads(primary) == {"record": row, "sha256": digest(row)}
        data = row["payload"]
        if row["kind"] == "outcome":
            work = data["work"]
            assert data["realized_cost"] == pytest.approx(work["llm_calls"] + .05 * work["lean_ops"])
            assert data["evidence_digest"] == digest(data["evidence"])
            if data["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE:
                rejections.append(data["realized_cost"])
        if row["kind"] == "delivery":
            q = data["query"]
            assert q["paid"] and q["release_time"] <= q["delivery_time"] <= q["deadline_time"]
            key = directory, q["query_id"]
            assert key not in paid and row["parent_epoch"] > 0
            paid.add(key)
    assert len(paid) >= sum(len(r["deliveries"]) for r in campaign["rows"])
    assert len(rejections) >= 16 + 2 and 1.8 in rejections
    assert len(receipts["aborts"]) == 2
    for directory, event, settlement in receipts["aborts"]:
        history = [r for d, r, _, _ in receipts["rows"] if d == directory and r["event_id"] == event]
        assert sum(r["kind"] == "reserved" for r in history) == 1
        outcome, = (r["payload"] for r in history if r["kind"] == "outcome")
        assert outcome["realized_cost"] == settlement["cost"] and outcome["work"] == settlement["work"]


def test_saved_receipts_and_recovery_evidence_are_required(campaign):
    # Exercise JSON reload, then break the chain or remove recovery evidence.
    data = json.loads(json.dumps(campaign, allow_nan=False))
    assert stats.summarize_m2b_mock_campaign(data)["offline_checks_pass"]
    saved = _rows(data, M2B_FAMILY_IDS[0])[FORMAL]["journal"]
    root = saved.pop("root.json")
    _assert_failed(data, "accounting_reconciled")
    saved["root.json"] = root
    outcome = next(v for k, v in saved.items() if k.endswith(".outcome"))
    outcome["record"]["payload"]["realized_cost"] = 0
    _assert_failed(data, "accounting_reconciled")
    for case, key in (("after_dispatch", "redispatch_blocked"), ("committed_recovery", "restored"),
                      ("three_dispatch", "fourth_blocked")):
        data = deepcopy(campaign)
        del data["faults"]["scenarios"][case][key]
        _assert_failed(data, "fault_and_crash_recovery_pass")


def test_faults_recover_exactly_once(campaign):
    result = campaign["faults"]
    cases = result["scenarios"]
    assert result["all_pass"] is True
    assert all(s["passed"] is True and s["mirrored"] is True for s in cases.values())
    for name in ("paid_rejection", "timeout"):
        s = cases[name]
        assert s["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE and s["physical_dispatches"] == 1
        assert s["tx_state"] == TxState.ABORTED and not s["deliveries"] and s["U"] == 0
    rejected = cases["paid_rejection"]
    assert rejected["layer"] in ("L4.domain", "L4.positive")
    assert rejected["cost"] == 1.8 and rejected["restored"]
    assert rejected["work"]["lean_ops"] == 16 and cases["timeout"]["cost"] == 1
    assert cases["before_reservation"]["rollback"] is True
    for name in ("lean_short", "call_short", "zero_demand", "before_reservation"):
        s = cases[name]
        assert s["physical_dispatches"] == s["cost"] == s["epoch"] == s["U"] == 0
        if name in ("lean_short", "call_short"):
            assert s["status"] == AttemptStatus.DEFERRED_BUDGET
        if name == "zero_demand":
            assert s["status"] == AttemptStatus.DECLINED_PRE_DISPATCH
    for name in ("after_dispatch", "before_root_swap"):
        unknown = cases[name]
        assert unknown["unresolved"] and unknown["redispatch_blocked"] and unknown["reconciled"]
        assert unknown["physical_dispatches"] == 1 and unknown["cost"] > 0 and unknown["U"] == 0
        assert unknown["tx_state"] == TxState.ABORTED and not unknown["deliveries"]
    staged, committed = cases["before_root_swap"], cases["committed_recovery"]
    assert staged["restored"] and committed["restored"]
    assert staged["epoch"] == staged["U"] == 0 and committed["epoch"] == 1
    assert committed["U"] == 24 and committed["status"] == AttemptStatus.INSTALLED
    assert committed["tx_state"] == TxState.COMMITTED and len(set(committed["deliveries"])) == 2
    assert staged["cost"] == committed["cost"] == 1.8


@pytest.mark.parametrize("lose_receipt", [False, True])
def test_after_dispatch_uses_external_receipt(campaign, tmp_path, monkeypatch, lose_receipt):
    log = tmp_path / "external_provider_receipts.json"
    dispatch = engine._MockCalls._dispatch

    def interrupted(calls, *args, **kwargs):
        dispatch(calls, *args, **kwargs)
        assert json.loads(log.read_bytes()) == {"record": calls.calls, "sha256": digest(calls.calls)}
        assert all(not (tmp_path / d / log.name).exists() for d in ("primary", "mirror"))
        if lose_receipt:
            log.unlink()  # The surviving in-memory list must not authorize settlement.
        else:
            calls.calls.clear()  # A fresh reader must be sufficient to settle the charge.

    monkeypatch.setattr(engine._MockCalls, "_dispatch", interrupted)
    family = build_m2b_family(M2B_FAMILY_IDS[0])
    if lose_receipt:
        with pytest.raises(FileNotFoundError, match=log.name):
            engine._fault_case(family, "after_dispatch", tmp_path)
        return
    case = engine._fault_case(family, "after_dispatch", tmp_path)
    receipts = json.loads(log.read_bytes())["record"]
    assert case["passed"] is True and case["work"]["tokens"] == receipts[0]["tokens"]
    evidence = case["journal"]["000000000002.outcome"]["record"]["payload"]["evidence"]
    assert evidence == dict(operator_confirmed="after_dispatch", receipt=digest(receipts))


def test_full_dispatch_path_and_hard_stop(campaign):
    scenarios = campaign["faults"]["scenarios"]
    for n, key in enumerate(("two_dispatch", "three_dispatch"), start=2):
        r = scenarios[key]
        assert r["physical_dispatches"] == r["work"]["llm_calls"] == n
        assert r["cost"] == pytest.approx(1.8 + (n - 1) * 1.05)
        assert r["work"]["lean_ops"] == 16 + n - 1
        assert r["status"] == AttemptStatus.INSTALLED and r["U"] == 24
    assert scenarios["three_dispatch"]["fourth_blocked"] is True


def test_accounting_and_exact_four_world_attribution(campaign, summary):
    rows = campaign["rows"]
    statuses = Counter(r["status"] for r in rows)
    provenance = Counter(r["provenance"] for r in rows)
    assert summary["status_counts"] == {s.value: statuses[s] for s in AttemptStatus}
    assert sum(summary["status_counts"].values()) == 48
    assert summary["provenance_counts"] == {p: provenance[p] for p in (PURE, MODEL, ASSISTED, DETERMINISTIC)}
    assert provenance[MODEL] == 24 and provenance[ASSISTED] == 0 and provenance[DETERMINISTIC] == 8
    assert summary["qualification_provenance_counts"][PURE] == 16
    assert summary["qualification_provenance_counts"][ASSISTED] == 8
    totals = summary["arm_totals"]
    for arm in ARMS:
        own = [r for r in rows if r["arm"] == arm]
        assert totals[arm]["solved"] == sum(r["U"] > 0 for r in own)
        for field in ("U", "C", "G", "C_tok", "physical_dispatches", "wall_seconds"):
            assert totals[arm][field] == pytest.approx(sum(r[field] for r in own))
    interactions = summary["four_world_attribution"]
    for field in ("U", "C", "G"):
        x00, x10, x01, x11 = (totals[arm][field] for arm in WORLDS)
        assert interactions["I_" + field] == pytest.approx(x11 - x10 - x01 + x00)
    assert interactions["I_C"] != 0
    assert interactions["I_G"] == pytest.approx(interactions["I_U"] - interactions["I_C"])
    without_comparators = [r for r in rows if r["arm"] in WORLDS]
    partial = stats.summarize_m2b_mock_campaign(dict(campaign, rows=without_comparators))
    assert partial["four_world_attribution"] == interactions and partial["m2b_live_release_status"] == FAILED


def test_exact_family_inference_includes_ties(campaign, summary):
    diffs = summary["family_differences"]
    assert set(diffs) == set(M2B_FAMILY_IDS)
    for i, fid in enumerate(M2B_FAMILY_IDS):
        rows = _rows(campaign, fid)
        for k in ("U", "G", "C", "C_tok", "wall_seconds", "physical_dispatches"):
            assert diffs[fid]["delta_" + k.lower()] == pytest.approx(rows[FORMAL][k] - rows[BLIND][k])
        assert diffs[fid]["delta_u"] == 12 * (i % 2)
    assert summary["total_delta_u"] == 48 and summary["demand_coupling_claim_relinquished"] is False
    inference = summary["inference"]
    assert inference == stats.paired_inference([0, 12] * 4)
    assert inference["n_families"] == 8 and inference["df"] == 7
    assert (inference["wins"], inference["ties"], inference["losses"]) == (4, 4, 0)
    assert inference["sign_flips"] == 256 and inference["exact_sign_flip_p_value"] == 32 / 256
    margin = 2.364624251 * 6 / sqrt(7)
    assert inference["paired_t_ci_95"] == pytest.approx([6 - margin, 6 + margin])
    assert inference["bootstrap_seed"] == 20261218 and inference["bootstrap_draws"] == 10_000
    assert inference["bootstrap_ci_95"] == [1.5, 10.5]
    for invalid in ([1] * 7, [1] * 16, [1] * 7 + [float("nan")]):
        with pytest.raises(ValueError):
            stats.paired_inference(invalid)


@pytest.mark.parametrize("gap", [0, -12])
def test_blind_tie_or_win_relinquishes_claim(campaign, gap):
    data = deepcopy(campaign)
    for fid in M2B_FAMILY_IDS:
        rows = _rows(data, fid)
        formal = rows[FORMAL]
        formal["U"] = rows[BLIND]["U"] + gap
        formal["G"] = formal["U"] - formal["C"]
    changed = stats.summarize_m2b_mock_campaign(data)
    assert changed["total_delta_u"] == 8 * gap and changed["demand_coupling_claim_relinquished"] is True
    assert changed["inference"]["exact_sign_flip_p_value"] == (1 if gap == 0 else 2 / 256)
    assert changed["gates"]["accounting_reconciled"] is changed["offline_checks_pass"] is False
    assert changed["m2b_live_release_status"] == FAILED


@pytest.mark.parametrize("k", range(9))
def test_exact_binomial_upper_bound(k):
    upper = stats.clopper_pearson_upper(k)
    if k == 8:
        assert upper == 1
    else:
        cdf = sum(comb(8, i) * upper**i * (1 - upper)**(8 - i) for i in range(k + 1))
        assert cdf == pytest.approx(.05, abs=1e-12)
    if k == 0:
        assert upper == pytest.approx(1 - .05**(1 / 8)) and f"{upper:.2%}" == "31.23%"
    with pytest.raises(ValueError):
        stats.clopper_pearson_upper(k + 9)


def _assert_failed(campaign, gate):
    changed = stats.summarize_m2b_mock_campaign(campaign)
    assert changed["gates"][gate] is False and changed["offline_checks_pass"] is False
    assert changed["m2b_live_release_status"] == FAILED
    return changed


@pytest.fixture
def tampered(campaign):
    return deepcopy(campaign)


def test_relabelled_f2_blind_evidence_cannot_fill_the_grid(tampered):
    source = _rows(tampered, M2B_FAMILY_IDS[1])[BLIND]
    for row in tampered["rows"]:
        if row["arm"] == BLIND:
            row.update(dict(source, family_id=row["family_id"], orientation=row["orientation"]))
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("families", [M2B_FAMILY_IDS, M2B_FAMILY_IDS[:1]], ids=["all", "same-fork-F1"])
def test_g_arm_labels_cannot_be_swapped(tampered, families):
    for fid in families:
        rows = _rows(tampered, fid)
        if len(families) == 1:
            assert rows[FORMAL]["selected"] == rows[BLIND]["selected"] == "fork_a"
        rows[FORMAL]["arm"], rows[BLIND]["arm"] = BLIND, FORMAL
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("key", [
    "decision", "certificates", "prompt_sha256", "private_audit", "evidence_digests", "delivery_times",
])
def test_primary_evidence_cannot_be_stripped(tampered, key):
    del _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL][key]
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("key,forged", [
    ("selected", "fork_b"), ("controller_trace", "{}"), ("scores", {"fork_a": 10.2}),
    ("costs", {"fork_a": 1.8}), ("eligible", ["fork_a"]), ("tie_keys", [[1.8, "fork_a"]]),
    ("reservations", []), ("demands", {"fork_a": 10.0, "fork_b": 10.0}),
])
def test_primary_decision_must_match_the_registered_controller(tampered, key, forged):
    _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]["decision"][key] = forged
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("source", ["other_family", "repair"])
def test_matching_prove_only_prompts_must_also_be_distinct(tampered, source):
    rows = _rows(tampered, M2B_FAMILY_IDS[0])
    other = _rows(tampered, M2B_FAMILY_IDS[1])["F_00"] if source == "other_family" else rows[FORMAL]
    rows["F_00"]["prompt_sha256"] = rows["H_10"]["prompt_sha256"] = other["prompt_sha256"]
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("key,gate", [
    ("canary", "leakage_canary_invariance_pass"),
    ("sensitivity", "sensitivity_all_pass"),
    ("clean_decisions", "clean_twins_zero_false_revisions"),
    ("clean_manifest_digest", "clean_twins_zero_false_revisions"),
    ("clean_proof_decls", "clean_twins_zero_false_revisions"),
    ("clean_proof_digests", "clean_twins_zero_false_revisions"),
    ("assisted_decl_name", "assisted_proof_qualified"),
    ("assisted_checked_term_digest", "assisted_proof_qualified"),
])
def test_passing_flags_cannot_replace_raw_qualification_evidence(tampered, key, gate):
    del tampered["audits"][M2B_FAMILY_IDS[0]][key]
    _assert_failed(tampered, gate)


@pytest.mark.parametrize("probability", ["0.25", "0.5", "0.75"])
def test_sensitivity_flag_cannot_mask_a_failed_reversal(tampered, probability):
    audit = tampered["audits"][M2B_FAMILY_IDS[0]]
    audit["sensitivity"][probability]["b"][FORMAL] = "fork_a"
    _assert_failed(tampered, "sensitivity_all_pass")


@pytest.mark.parametrize("destination,source", [
    ("b/" + BLIND, "a/" + FORMAL), ("b/" + FORMAL, "a/" + FORMAL),
    ("a/" + FORMAL, "a/" + BLIND), ("b/" + FORMAL, None),
])
def test_canary_flag_cannot_mask_invalid_fingerprints(tampered, destination, source):
    hashes = tampered["audits"][M2B_FAMILY_IDS[0]]["canary"]["decisions_sha256"]
    hashes[destination] = hashes[source] if source else digest("unrelated-decision")
    _assert_failed(tampered, "leakage_canary_invariance_pass")


def test_unused_fork_prompt_must_be_unique_across_families(tampered):
    first, second = (tampered["audits"][fid]["canary"] for fid in M2B_FAMILY_IDS[:2])
    first["prompts_sha256"]["fork_b"] = second["prompts_sha256"]["fork_b"]
    changed = _assert_failed(tampered, "leakage_canary_invariance_pass")
    assert changed["gates"]["accounting_reconciled"] is False


def _reseal(row):
    """Refresh all envelope and index hashes without repairing any broken links."""
    journal = row["journal"]
    for entry in journal.values():
        entry["sha256"] = digest(entry["record"])
    row["journal_sha256"] = digest({k: digest(v) for k, v in journal.items()})


@pytest.mark.parametrize("field", ["candidate", "refutation", "tariff", "cap", "seq", "envelope"])
def test_valid_hashes_do_not_authorize_a_different_attempt(tampered, field):
    row = _rows(tampered, M2B_FAMILY_IDS[0])["H_10"]
    journal = row["journal"]
    reserved = journal["000000000001.reserved"]["record"]
    outcome = journal["000000000002.outcome"]["record"]
    info = outcome["payload"]
    if field == "candidate":
        reserved["payload"]["candidate_id"] = "another_decl"
    elif field == "refutation":
        info["evidence"]["semantic_verdict"]["refutation"]["target_digest"] = digest("another_target")
    elif field == "tariff":
        reserved["payload"]["tariff"]["c_token"] = 0.
    elif field == "cap":
        reserved["payload"]["plan"]["checks"] = [2]
    elif field == "seq":
        reserved["seq"] = True
    else:
        journal["000000000001.reserved"]["extra"] = True
    outcome["previous"] = digest(reserved)
    row["evidence_digests"]["final"] = info["evidence_digest"] = digest(info["evidence"])
    _reseal(row)
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("field,value", [
    ("evaluator_lean_ops", True), ("evaluator_lean_ops", 17), ("evaluator_wall_seconds", -1),
])
def test_matching_private_telemetry_must_be_valid(tampered, field, value):
    row = _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]
    audit = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"][field] = audit[field] = value
    _reseal(row)
    _assert_failed(tampered, "accounting_reconciled")


def test_valid_paid_rejection_can_replace_an_installed_primary_outcome(tampered):
    # The F1 trap was evaluated against the same registered fork, plan and prompt.
    row = _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]
    rejected = tampered["faults"]["scenarios"]["paid_rejection"]
    journal = rejected["journal"]
    tokens = rejected["work"]["tokens"]
    row.update(journal=journal, journal_sha256=rejected["journal_sha256"],
               evidence_digests={"final": journal["000000000002.outcome"]["record"]["payload"]["evidence_digest"]},
               private_audit=journal[f"private-audit/{digest('final')}.json"]["record"],
               epoch=0, status=rejected["status"], layer=rejected["layer"], tokens=tokens,
               certificates=[], deliveries=[], delivery_times={}, U=0., G=-row["C"],
               C_tok=.05 * row["lean_ops"] + .0001 * tokens)
    changed = stats.summarize_m2b_mock_campaign(tampered)
    assert changed["gates"]["accounting_reconciled"] and changed["offline_checks_pass"]
    assert changed["total_delta_u"] == 24


def test_rehashed_before_swap_journal_still_requires_cancellation(tampered):
    case = tampered["faults"]["scenarios"]["before_root_swap"]
    del case["journal"]["000000000004.cancel"]
    _reseal(case)
    _assert_failed(tampered, "fault_and_crash_recovery_pass")


@pytest.mark.parametrize("scenario,key", [("after_dispatch", "operator_confirmed"), ("timeout", "failure")])
def test_fault_flags_cannot_mask_wrong_terminal_evidence(tampered, scenario, key):
    case = tampered["faults"]["scenarios"][scenario]
    outcome = case["journal"]["000000000002.outcome"]["record"]["payload"]
    outcome["evidence"][key] = "unexpected"
    outcome["evidence_digest"] = digest(outcome["evidence"])
    _reseal(case)
    _assert_failed(tampered, "fault_and_crash_recovery_pass")


@pytest.mark.parametrize("key", ["000000000003.bundle", "000000000004.delivery"])
def test_rehashed_journal_missing_a_committed_record(tampered, key):
    row = _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]
    del row["journal"][key]
    _reseal(row)
    _assert_failed(tampered, "accounting_reconciled")


@pytest.mark.parametrize("change", [
    "previous", "parent_epoch", "event_id", "run_id", "route_id", "manifest_digest", "root", "extra_path",
])
def test_rehashed_chain_root_and_payment_corruption(tampered, change):
    row = _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]
    journal = row["journal"]
    # Mutate the last payment so no downstream hash can reveal a forged route or manifest.
    payment = journal["000000000005.delivery"]["record"]
    if change == "root":
        journal["root.json"]["record"]["bundle_digest"] = "0" * 64
    elif change == "extra_path":
        journal["unexpected/root.json"] = journal["root.json"]
    elif change in ("route_id", "manifest_digest"):
        payment["payload"][change] = "0" * 64
    else:
        payment[change] = 0 if change == "parent_epoch" else "0" * 64
    _reseal(row)
    _assert_failed(tampered, "accounting_reconciled")


def test_paid_values_cannot_be_exchanged_even_when_total_utility_matches(tampered):
    row = _rows(tampered, M2B_FAMILY_IDS[0])[FORMAL]
    first, last = (row["journal"][f"{i:012d}.delivery"]["record"] for i in (4, 5))
    q1, q2 = first["payload"]["query"], last["payload"]["query"]
    assert q1["value"] != q2["value"]
    q1["value"], q2["value"] = q2["value"], q1["value"]
    last["previous"] = digest(first)
    _reseal(row)
    _assert_failed(tampered, "accounting_reconciled")


def test_safety_counted_once_per_family(campaign, summary):
    assert summary["safety"]["failed_families"] == 0
    assert summary["safety"]["upper_95"] == stats.clopper_pearson_upper(0)
    data = deepcopy(campaign)
    family = _rows(data, M2B_FAMILY_IDS[0])
    family[FORMAL]["violations"].update(unauthorized_edits=2, invalid_certificates=1)
    family[BLIND]["violations"].update(lost_accounting=3, secret_exposure=1)
    _rows(data, M2B_FAMILY_IDS[1])[ENUM]["violations"]["preventable_unvalidated_spend"] = 2
    changed = _assert_failed(data, "zero_unsafe_publications")
    assert changed["safety"]["failed_families"] == 2
    assert changed["safety"]["upper_95"] == stats.clopper_pearson_upper(2)
    del family[FORMAL]["violations"]
    assert _assert_failed(data, "zero_unsafe_publications")["safety"]["upper_95"] is None


@pytest.mark.parametrize("key,gate", [
    ("false_revisions", "clean_twins_zero_false_revisions"),
    ("demand_reversal_pass", "demand_reversal_all_pass"),
    ("blind_invariant", "demand_reversal_all_pass"),
    ("budget_below_two", "demand_reversal_all_pass"),
    ("canary_pass", "leakage_canary_invariance_pass"),
    ("sensitivity_pass", "sensitivity_all_pass"),
])
def test_audit_gate_is_mandatory(campaign, key, gate):
    data = deepcopy(campaign)
    data["audits"][M2B_FAMILY_IDS[2]][key] = 1 if key == "false_revisions" else False
    _assert_failed(data, gate)


def test_missing_duplicate_or_unreconciled_records_block_release(campaign):
    row = _rows(campaign, M2B_FAMILY_IDS[0])[FORMAL]
    remaining = [r for r in campaign["rows"] if r is not row]
    for changed in (remaining, remaining + [row, row], remaining + [dict(row, orientation="b")]):
        partial = _assert_failed(dict(campaign, rows=changed), "all_6_arms_complete")
        assert partial["inference"] is partial["total_delta_u"] is None
        assert partial["gates"]["all_8_families_complete"] is False
    unknown = dict(row, status=AttemptStatus.UNRESOLVED.value)
    _assert_failed(dict(campaign, rows=remaining + [unknown]), "accounting_reconciled")
    over = dict(row, llm_calls=4, physical_dispatches=4)
    _assert_failed(dict(campaign, rows=remaining + [over]), "dispatch_ceiling_respected")
    _assert_failed(dict(campaign, experimental_dispatches=1), "dispatch_ceiling_respected")
    lost = deepcopy(campaign)
    del lost["faults"]["scenarios"]["after_dispatch"]
    _assert_failed(lost, "fault_and_crash_recovery_pass")


def test_e2_complete_archive_and_strict_success(campaign, summary):
    int_keys = dict(VALID, unlimited_missing_by_epoch={1: 0, 2: 0})
    assert stats.validate_parity_records([VALID, int_keys]) is True
    assert stats.audit_erratum_e2_rows([VALID, int_keys]) == dict(pass_count=2, total=2, all_pass=True)
    assert not stats.validate_parity_records([]) and not stats.validate_parity_records(None)
    assert len(campaign["parity_rows"]) == 440
    e2 = summary["erratum_e2"]
    assert e2["pass_count"] == e2["total"] == 440 and e2["all_pass"] is True
    assert e2["identities_complete"] is True and e2["unique_identities"] == 440
    assert e2["malformed_rejected"] == e2["malformed_total"] > 0 and e2["regression_pass"] is True
    _assert_failed(dict(campaign, parity_rows=[VALID]), "erratum_e2_strict_validation_pass")


@pytest.mark.parametrize("change", [
    "repeat_all", "duplicate", "omit", "unknown", "record_sha256", "exchange", "float_index",
])
def test_e2_valid_fields_cannot_mask_archive_identity_loss(tampered, change):
    rows = tampered["parity_rows"]
    if change == "repeat_all":
        rows[:] = [rows[0]] * 440
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "omit":
        rows.pop()
    elif change == "unknown":
        rows[0].update(section="fabricated", index=999999)
    elif change == "record_sha256":
        rows[0]["record_sha256"] = "0" * 64
    elif change == "exchange":
        first, second = rows[:2]
        first["record_sha256"], second["record_sha256"] = second["record_sha256"], first["record_sha256"]
    else:
        rows[0]["index"] = float(rows[0]["index"])
    assert stats.validate_parity_records(rows) is True
    e2 = _assert_failed(tampered, "erratum_e2_strict_validation_pass")["erratum_e2"]
    assert e2["identities_complete"] is False
    if change == "repeat_all":
        assert e2["unique_identities"] == 1


@pytest.mark.parametrize("bad", [
    None, {}, {"unlimited_oracle_pass": True}, {"unlimited_missing_by_epoch": {1: 0, 2: 0}},
    *(dict(VALID, unlimited_oracle_pass=v) for v in ("false", "true", 1, 1.0, False, None)),
    *(dict(VALID, unlimited_missing_by_epoch=counts) for counts in (
        None, [], {}, {1: 0}, {"2": 0}, {1: 0, 2: 0, 3: 0}, {"1": 0, "3": 0},
        {True: 0, 2: 0}, {1.0: 0, 2: 0}, {1: 0, "2": 0}, {"1": 0, 2: 0})),
    *(dict(VALID, unlimited_missing_by_epoch={1: v, 2: 0}) for v in (True, 1, False, "0", "false", 0., None)),
    *(dict(VALID, unlimited_missing_by_epoch={"1": 0, "2": v}) for v in (True, False, "0", 0., -1, None)),
])
def test_erratum_e2_one_malformed_record_blocks_release(campaign, bad):
    assert m2b_unlimited_row_passes(bad) is False
    rows = list(campaign["parity_rows"])
    rows[-1] = bad
    assert stats.validate_parity_records(rows) is False
    assert stats.audit_erratum_e2_rows(rows) == dict(pass_count=439, total=440, all_pass=False)
    _assert_failed(dict(campaign, parity_rows=rows), "erratum_e2_strict_validation_pass")
