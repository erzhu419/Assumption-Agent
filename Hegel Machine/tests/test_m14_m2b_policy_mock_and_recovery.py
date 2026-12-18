"""M2-B offline qualification on the pinned kernel and real mirrored journals."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, JournalConflictError, LiveDispatchDisabledError, TxState,
)
from hegel_machine.cognition.m14_evsi_policy import G_11_demand_blind as BLIND, G_11_formal as FORMAL
from hegel_machine.cognition.m14_journal import Journal, digest, dispatch_snapshot
from hegel_machine.cognition.m14_m2b_families import (
    M2B_FAMILY_IDS, M2B_PROVENANCE_REGISTRY, build_m2b_family,
)
from hegel_machine.cognition.m14_m2b_repair import (
    M2BRevisionSession, M2BSubmission, RepairProvenance, _cut, m2b_unlimited_row_passes,
)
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


def _replace_primary(campaign, row):
    previous = _rows(campaign, row["family_id"])[row["arm"]]
    campaign["rows"][campaign["rows"].index(previous)] = row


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
    for marker in (*ARMS, "31.23%", HELD, "deployment", "viable_count", "L1", "L5",
                   "equality-lifted", "direct forks", "F2 A/B", "F4 B", "40", "120", "80",
                   "two_dispatch", "three_dispatch", "24 > 22"):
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
    extra_private = {k: "HIDDEN_" + k for k in (
        "private_witnesses", "mutation_id", "clean_proof", "oracle_status",
        "hidden_timing_ms", "file_hint", "target", "actions", "remaining_demand",
    )}
    for x, y in ((a.fork_a, b.fork_a), (a.fork_b, b.fork_b)):
        t = x.task
        modified_task = replace(t, positive_witnesses=(t.negative_witness,), evaluator_proof="HIDDEN",
                                domain=replace(t.domain, domain_src="HIDDEN"), refutation_proof="HIDDEN")
        other = replace(x, task=modified_task, reference_model_proof="HIDDEN")
        expected = engine.build_public_proposer_input(x)
        assert expected == engine.build_public_proposer_input(y, private=extra_private)
        assert expected == engine.build_public_proposer_input(other, private=extra_private)
        trace, prompt = expected
        assert audit["prompts_sha256"][x.action_id] == sha256(prompt).hexdigest()
        view = json.loads(trace)
        assert public_bytes(view) == trace
        assert DecisionEnvelope(public=view, private=extra_private).project() == expected
        assert view["target"] == t.original.statement and view["actions"] == json.loads(t.public_view())["actions"]
        assert view["public_counterexample"] == list(t.negative_witness)
        for private in ("HIDDEN", "remaining_demand", "value", t.original.header, x.reference_model_proof,
                        t.original.decl_name, t.refutation.target_digest):
            assert private.encode() not in trace + prompt


def test_canary_probe_detects_an_injected_private_channel(campaign, monkeypatch):
    project = DecisionEnvelope.project

    def include_private_hint(envelope):
        trace, prompt = project(envelope)
        return trace, prompt + envelope.private.get("file_hint", "").encode()

    monkeypatch.setattr(DecisionEnvelope, "project", include_private_hint)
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
        assert r["expired_deliveries"] == {}
        assert r["provider_receipts_sha256"] == digest(r["provider_receipts"])
        assert len(r["provider_receipts"]) == r["llm_calls"]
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
    forks = family.fork_a, family.fork_b
    assert audit["clean_proof_decls"] == [f.clean_proof_repair_task.original.decl_name for f in forks]
    for proof, fork in zip(audit["clean_proof_records"], forks, strict=True):
        task = fork.clean_proof_repair_task
        assert proof["fork"] == fork.action_id and proof["decl_name"] == task.original.decl_name
        assert proof["expected_type_digest"] == task.expected_type_digest
        assert proof["clients"][0]["decl_name"] == task.clients[0].name
        assert proof["evaluator_lean_ops"] == 4 and proof["layer"] == "ADMITTED"
        assert proof["evidence"] == [digest(proof["replacement"]), digest(proof["clients"][0])]
    assisted = audit["assisted_record"]
    assert assisted["evaluator_lean_ops"] == 16 and len(assisted["evidence"]) == 11
    assert len(set(audit["clean_proof_digests"])) == len(audit["clean_proof_digests"]) == 2
    assert audit["assisted_decl_name"] == family.fork_a.task.original.decl_name
    for term in (*audit["clean_proof_digests"], audit["assisted_checked_term_digest"]):
        assert len(term) == 64 and bytes.fromhex(term).hex() == term


def _final_verdict(row):
    return next(entry["record"]["payload"]["evidence"]["semantic_verdict"]
                for entry in row["journal"].values()
                if entry["record"].get("kind") == "outcome" and entry["record"]["event_id"] == "final")


def _checked_terms(record):
    return tuple(a["checked_term_digest"] for a in (record["replacement"], *record["clients"]))


def test_lean_415_fixture_digests_match_every_registered_fork(campaign):
    def check_outcome(row, expected):
        verdict = _final_verdict(row)
        audit = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
        assert verdict["submission_digest"] == expected.submission_digest
        assert row["layer"] == verdict["layer"] == expected.layer
        assert audit["evaluator_lean_ops"] == expected.evaluator_lean_ops
        assert tuple(verdict["evidence"]) == expected.evidence
        terms = _checked_terms(verdict) if verdict["replacement"] is not None else ()
        assert terms == expected.checked_terms

    assert kernel.LEAN_TOOLCHAIN == "leanprover/lean4:v4.15.0"
    assert kernel.MATHLIB_REV == "9837ca9d65d9de6fad1ef4381750ca688774e608"
    check_outcome(campaign["faults"]["scenarios"]["paid_rejection"], stats._PAID_REJECTION)
    assert set(stats._FAMILY_DIGESTS) == set(M2B_FAMILY_IDS)
    for fid, fixture in stats._FAMILY_DIGESTS.items():
        assert campaign["audits"][fid]["clean_manifest_digest"] == fixture.clean_manifest_digest
        rows = _rows(campaign, fid)
        enum = rows[ENUM]
        assert enum["public_pruned_count"] == fixture.public_pruned_count
        assert enum["viable_count"] == fixture.viable_count
        assert enum["public_search_lean_ops"] == fixture.public_search_lean_ops
        check_outcome(enum, fixture.enumerator)
        for arm in ("F_00", "H_10"):
            assert _final_verdict(rows[arm])["evidence"][1] == fixture.prove_only_diagnostic_digest
    keys = {(fid, key) for fid in M2B_FAMILY_IDS for key in ("fork_a", "fork_b")}
    assert set(stats._FIXTURE_DIGESTS) == keys
    repairs = {(r["family_id"], r["selected"]): _final_verdict(r)
               for r in campaign["rows"] if r["arm"] in (BLIND, FORMAL)}

    # Four fork_b repairs are never selected in the primary matrix. Replay
    # those directly through the frozen evaluator, outside the measured cells.
    def replay(pair):
        fid, key = pair
        fork = getattr(build_m2b_family(fid), key)
        session = M2BRevisionSession(fork.task)
        session.submit(M2BSubmission(RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF,
                                     fork.exact_choice, fork.reference_model_proof))
        result = session.evaluate()
        assert result.installable
        return pair, asdict(result)

    assert len(repairs) == 12
    with ThreadPoolExecutor(4) as pool:
        repairs.update(pool.map(replay, sorted(keys - repairs.keys())))
    for fid, key in sorted(keys):
        fixture = stats._FIXTURE_DIGESTS[fid, key]
        fork = getattr(build_m2b_family(fid), key)
        view = fork.task.public_view().decode()

        def submission(choice, proof):
            return digest([view, asdict(M2BSubmission(RepairProvenance(MODEL), choice, proof))])

        known = stats._guard_submissions(fid, key)
        assert known.enumerated == {submission(choice, engine._TACTICS) for choice in (
            fork.exact_choice, fork.overstrengthened_choice, fork.wrong_guard_choice, fork.impossible_choice)}
        assert known.exact_enum == submission(fork.exact_choice, engine._TACTICS)
        assert known.exact_mock == submission(fork.exact_choice, fork.reference_model_proof)
        assert known.trap_mock == submission(fork.overstrengthened_choice, fork.overstrengthened_proof)
        audit = campaign["audits"][fid]
        clean = next(r for r in audit["clean_proof_records"] if r["fork"] == key)
        assert _checked_terms(clean) == fixture.pure_terms
        assert tuple(clean["evidence"]) == fixture.pure_evidence
        assert clean["submission_digest"] == stats._qualification_submission(fid, key, RepairProvenance(PURE))
        records = [repairs[fid, key]]
        if key == "fork_a":
            assisted = audit["assisted_record"]
            assert assisted["submission_digest"] == stats._qualification_submission(
                fid, key, RepairProvenance(ASSISTED))
            records.append(assisted)
        for record in records:
            assert _checked_terms(record) == fixture.repair_terms
            assert tuple(record["evidence"]) == fixture.repair_evidence
            assert record["refutation"]["checked_term_digest"] == fixture.repair_evidence[5]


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


def test_standalone_replay_needs_no_lean_process(campaign, monkeypatch):
    def unexpected_check(*args, **kwargs):
        pytest.fail("Standalone replay requested a fresh Lean check")

    for name in ("verify_positive_artifact", "verify_whole_refutation", "audit_premise_status", "_check"):
        monkeypatch.setattr(kernel, name, unexpected_check)
    for cached in (stats._qualification_submission, stats._fingerprints, stats._prompt_bytes,
                   stats._public_view, stats._guard_submissions):
        cached.cache_clear()
    saved = json.loads(json.dumps(campaign, allow_nan=False))
    assert stats.summarize_m2b_mock_campaign(saved)["offline_checks_pass"]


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
    for case in cases.values():
        assert case["expired_deliveries"] == {}
        assert case["provider_receipts_sha256"] == digest(case["provider_receipts"])
        assert len(case["provider_receipts"]) == case["physical_dispatches"]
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
        assert calls.calls[0]["settlement_status"] == "DISPATCHED"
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
    assert receipts == case["provider_receipts"] and receipts[0]["settlement_status"] == "RECONCILED_ABORTED"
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
def modified_campaign(campaign):
    return deepcopy(campaign)


def test_relabelled_f2_blind_evidence_cannot_fill_the_grid(modified_campaign):
    source = _rows(modified_campaign, M2B_FAMILY_IDS[1])[BLIND]
    for row in modified_campaign["rows"]:
        if row["arm"] == BLIND:
            row.update(dict(source, family_id=row["family_id"], orientation=row["orientation"]))
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("families", [M2B_FAMILY_IDS, M2B_FAMILY_IDS[:1]], ids=["all", "same-fork-F1"])
def test_g_arm_labels_cannot_be_swapped(modified_campaign, families):
    for fid in families:
        rows = _rows(modified_campaign, fid)
        if len(families) == 1:
            assert rows[FORMAL]["selected"] == rows[BLIND]["selected"] == "fork_a"
        rows[FORMAL]["arm"], rows[BLIND]["arm"] = BLIND, FORMAL
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("key", [
    "decision", "certificates", "prompt_sha256", "private_audit", "evidence_digests", "delivery_times",
    "expired_deliveries", "provider_receipts", "provider_receipts_sha256",
])
def test_primary_evidence_cannot_be_stripped(modified_campaign, key):
    del _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL][key]
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("key,mismatched_value", [
    ("selected", "fork_b"), ("controller_trace", "{}"), ("scores", {"fork_a": 10.2}),
    ("costs", {"fork_a": 1.8}), ("eligible", ["fork_a"]), ("tie_keys", [[1.8, "fork_a"]]),
    ("reservations", []), ("demands", {"fork_a": 10.0, "fork_b": 10.0}),
])
def test_primary_decision_must_match_the_registered_controller(modified_campaign, key, mismatched_value):
    _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]["decision"][key] = mismatched_value
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("source", ["other_family", "repair"])
def test_matching_prove_only_prompts_must_also_be_distinct(modified_campaign, source):
    rows = _rows(modified_campaign, M2B_FAMILY_IDS[0])
    other = _rows(modified_campaign, M2B_FAMILY_IDS[1])["F_00"] if source == "other_family" else rows[FORMAL]
    rows["F_00"]["prompt_sha256"] = rows["H_10"]["prompt_sha256"] = other["prompt_sha256"]
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("key,gate", [
    ("canary", "leakage_canary_invariance_pass"),
    ("sensitivity", "sensitivity_all_pass"),
    ("clean_decisions", "clean_twins_zero_false_revisions"),
    ("clean_manifest_digest", "clean_twins_zero_false_revisions"),
    ("clean_proof_decls", "clean_twins_zero_false_revisions"),
    ("clean_proof_digests", "clean_twins_zero_false_revisions"),
    ("clean_proof_records", "clean_twins_zero_false_revisions"),
    ("assisted_record", "assisted_proof_qualified"),
    ("assisted_decl_name", "assisted_proof_qualified"),
    ("assisted_checked_term_digest", "assisted_proof_qualified"),
])
def test_passing_flags_cannot_replace_raw_qualification_evidence(modified_campaign, key, gate):
    del modified_campaign["audits"][M2B_FAMILY_IDS[0]][key]
    _assert_failed(modified_campaign, gate)


def test_pure_proof_must_name_the_apply_client(modified_campaign):
    audit = modified_campaign["audits"][M2B_FAMILY_IDS[0]]
    upstream = audit["assisted_decl_name"]
    assert audit["clean_proof_decls"][0] == upstream + "_apply"
    audit["clean_proof_decls"][0] = audit["clean_proof_records"][0]["decl_name"] = upstream
    _assert_failed(modified_campaign, "clean_twins_zero_false_revisions")


@pytest.mark.parametrize("assisted,gate", [
    (False, "clean_twins_zero_false_revisions"), (True, "assisted_proof_qualified"),
])
@pytest.mark.parametrize("field", [
    "submission_digest", "checked_term_digest", "evaluator_lean_ops", "client_audits", "routes", "evidence",
])
def test_proof_qualification_requires_family_specific_evidence(modified_campaign, assisted, gate, field):
    first, second = (modified_campaign["audits"][fid] for fid in M2B_FAMILY_IDS[:2])
    record, other = (a["assisted_record"] if assisted else a["clean_proof_records"][0]
                     for a in (first, second))
    if field == "submission_digest":
        record[field] = other[field]
    elif field == "checked_term_digest":
        # Keep the local projection, evidence and route supports consistent.
        term = record["replacement"][field] = other["replacement"][field]
        if assisted:
            first["assisted_checked_term_digest"] = term
        else:
            first["clean_proof_digests"][0] = term
        replacement_id = digest(record["replacement"])
        record["evidence"][2 if assisted else 0] = replacement_id
        for route in record["routes"]:
            route["support_artifact_ids"] = [replacement_id, route["support_artifact_ids"][1]]
    elif field == "evaluator_lean_ops":
        record[field] -= 1
    elif field == "client_audits":
        record[field][0]["disabled_reasons"] = ["lean_rejected"]
    elif field == "routes":
        record[field][0]["query_id"] = other[field][0]["query_id"]
    else:
        record[field].pop()
    _assert_failed(modified_campaign, gate)


def _refresh_artifact_ids(record, *, pure=False):
    repair = digest(record["replacement"])
    ids = [digest(c) for c in record["clients"]]
    if pure:
        record["evidence"] = [repair, *ids]
    else:
        record["evidence"][2] = repair
        record["evidence"][9:] = ids
    for route, client in zip(record["routes"], ids, strict=True):
        route["support_artifact_ids"] = [repair, client]


@pytest.mark.parametrize("assisted,gate", [
    (False, "clean_twins_zero_false_revisions"), (True, "assisted_proof_qualified"),
])
@pytest.mark.parametrize("field", ["submission_digest", "replacement", "client"])
def test_qualification_digests_exchanged_between_f1_and_f2(modified_campaign, assisted, gate, field):
    audits = [modified_campaign["audits"][fid] for fid in M2B_FAMILY_IDS[:2]]
    records = [a["assisted_record"] if assisted else a["clean_proof_records"][0] for a in audits]
    first, second = records
    if field == "submission_digest":
        first[field], second[field] = second[field], first[field]
    else:
        left, right = (r["replacement"] if field == "replacement" else r["clients"][0] for r in records)
        key = "checked_term_digest"
        left[key], right[key] = right[key], left[key]
        for audit, record in zip(audits, records, strict=True):
            _refresh_artifact_ids(record, pure=not assisted)
            if assisted:
                audit["assisted_checked_term_digest"] = record["replacement"][key]
            else:
                audit["clean_proof_digests"][0] = record["replacement"][key]
    _assert_failed(modified_campaign, gate)


@pytest.mark.parametrize("source,gate", [
    ("assisted", "assisted_proof_qualified"), ("H_10", "accounting_reconciled"),
    ("paid_rejection", "fault_and_crash_recovery_pass"),
])
@pytest.mark.parametrize("field", [
    "transitive_axioms", "trust_policy_id", "level_scope", "checked_term_digest",
])
def test_refutation_matches_registered_policy_and_term(modified_campaign, source, gate, field):
    fid = M2B_FAMILY_IDS[0]
    if source == "assisted":
        verdict = modified_campaign["audits"][fid]["assisted_record"]
    else:
        row = (_rows(modified_campaign, fid)[source] if source in ARMS
               else modified_campaign["faults"]["scenarios"][source])
        verdict = _final_verdict(row)
    ref = verdict["refutation"]
    if field == "transitive_axioms":
        ref[field] = [*ref[field], "sorryAx"]
    elif field == "trust_policy_id":
        ref[field] = "unregistered"
    elif field == "level_scope":
        assert ref[field] == "monomorphic"
        ref[field] = "specialized_zero"
    else:
        ref[field] = digest("another term")
        env = kernel._environment_digest(M2B_PROVENANCE_REGISTRY[fid]["entry_import"], "")
        ref["refutation_id"] = digest([fid, ref["decl_name"], ref["decl_version"], ref[field], env, None])
        if source != "paid_rejection":
            verdict["evidence"][0 if source == "H_10" else 5] = ref[field]
    if source != "assisted":
        _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, gate)


@pytest.mark.parametrize("probability", ["0.25", "0.5", "0.75"])
def test_sensitivity_flag_cannot_mask_a_failed_reversal(modified_campaign, probability):
    audit = modified_campaign["audits"][M2B_FAMILY_IDS[0]]
    audit["sensitivity"][probability]["b"][FORMAL] = "fork_a"
    _assert_failed(modified_campaign, "sensitivity_all_pass")


@pytest.mark.parametrize("destination,source", [
    ("b/" + BLIND, "a/" + FORMAL), ("b/" + FORMAL, "a/" + FORMAL),
    ("a/" + FORMAL, "a/" + BLIND), ("b/" + FORMAL, None),
])
def test_canary_flag_cannot_mask_invalid_fingerprints(modified_campaign, destination, source):
    hashes = modified_campaign["audits"][M2B_FAMILY_IDS[0]]["canary"]["decisions_sha256"]
    hashes[destination] = hashes[source] if source else digest("unrelated-decision")
    _assert_failed(modified_campaign, "leakage_canary_invariance_pass")


def test_unused_fork_prompt_must_be_unique_across_families(modified_campaign):
    first, second = (modified_campaign["audits"][fid]["canary"] for fid in M2B_FAMILY_IDS[:2])
    first["prompts_sha256"]["fork_b"] = second["prompts_sha256"]["fork_b"]
    changed = _assert_failed(modified_campaign, "leakage_canary_invariance_pass")
    assert changed["gates"]["accounting_reconciled"] is False


def _recompute_journal_digests(row):
    """Refresh all envelope and index hashes without repairing any broken links."""
    journal = row["journal"]
    for entry in journal.values():
        entry["sha256"] = digest(entry["record"])
    row["journal_sha256"] = digest({k: digest(v) for k, v in journal.items()})


def _recompute_outcome_chain(row):
    """Recompute all links so replay must inspect the semantic evidence itself."""
    journal = row["journal"]
    previous = None
    for key in sorted(journal):
        if not key[0].isdigit():
            continue
        record = journal[key]["record"]
        record["previous"] = previous
        if record["kind"] == "outcome":
            info = record["payload"]
            info["evidence_digest"] = digest(info["evidence"])
            if "evidence_digests" in row:
                row["evidence_digests"][record["event_id"]] = info["evidence_digest"]
        previous = digest(record)
        if "root.json" in journal and journal["root.json"]["record"]["seq"] == record["seq"]:
            journal["root.json"]["record"]["bundle_digest"] = previous
    _recompute_journal_digests(row)


def _refresh_publication(row):
    verdict = _final_verdict(row)
    _refresh_artifact_ids(verdict)
    records = [entry["record"] for entry in row["journal"].values()]
    bundle = next(r["payload"] for r in records if r.get("kind") == "bundle" and r["event_id"] == "final")
    bundle.update(artifacts=[verdict["replacement"], *verdict["clients"]], routes=verdict["routes"])
    for record in records:
        if record.get("kind") == "outcome" and record["event_id"] == "final":
            record["payload"]["evidence"]["manifest_digest"] = digest(bundle)
        elif record.get("kind") == "delivery":
            record["payload"]["manifest_digest"] = digest(bundle)
    row["certificates"] = list(_checked_terms(verdict))
    _recompute_outcome_chain(row)
    stats._replay_journal(row, Resources(**row["family_budget"]))


def test_clean_manifest_matches_the_registered_twin(modified_campaign):
    modified_campaign["audits"][M2B_FAMILY_IDS[0]]["clean_manifest_digest"] = "0" * 64
    _assert_failed(modified_campaign, "clean_twins_zero_false_revisions")


@pytest.mark.parametrize("arm", ["F_00", "H_10"])
def test_proof_only_rejection_requires_the_kernel_diagnostic(modified_campaign, arm):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[arm]
    _final_verdict(row)["evidence"][1] = "0" * 64
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("substitution", ["model", "submission_only", "reconciled_clients"])
def test_enumerator_cannot_credit_model_proofs_as_public_search(modified_campaign, substitution):
    for fid in M2B_FAMILY_IDS:
        rows = _rows(modified_campaign, fid)
        row, source = rows[ENUM], rows["F_01"]
        if row["layer"] == "ADMITTED":
            continue
        assert row["selected"] == source["selected"]
        # Both journals have one public phase. Keep enumeration, the zero-call
        # reservation and all charges, then transplant the model evaluation.
        journal, model = row["journal"], source["journal"]
        final = "000000000005.outcome"
        outcome = journal[final]["record"]["payload"]
        outcome.update(status=AttemptStatus.ADMITTED.value,
                       evidence=deepcopy(model[final]["record"]["payload"]["evidence"]))
        verdict = outcome["evidence"]["semantic_verdict"]
        if substitution != "model":
            verdict["submission_digest"] = stats._guard_submissions(fid, row["selected"]).exact_enum
        if substitution == "reconciled_clients":
            # Claim the generic proof in both client preludes while retaining the model terms.
            family = build_m2b_family(fid, orientation=row["orientation"])
            repair = getattr(family, row["selected"]).clean_declarations[0]
            cut = _cut(repair.decl_name, repair.target, engine._TACTICS)
            env = kernel._environment_digest(family.header, cut)
            for client in verdict["clients"]:
                assert client["env_digest"] != env
                client["env_digest"] = env
        for name in ("000000000006.bundle", "000000000007.delivery", "000000000008.delivery",
                     f"private-audit/{digest('final')}.json", "root.json"):
            journal[name] = deepcopy(model[name])
        for field in ("layer", "status", "epoch", "certificates", "private_audit", "deliveries", "U"):
            row[field] = deepcopy(source[field])
        row["G"] = row["U"] - row["C"]
        search_wall = journal["000000000002.outcome"]["record"]["payload"]["work"]["wall_seconds"]
        row["wall_seconds"] = source["wall_seconds"] + search_wall
        for seq in (7, 8):
            query = journal[f"{seq:012d}.delivery"]["record"]["payload"]["query"]
            query["delivery_time"] += search_wall
            row["delivery_times"][query["query_id"]] = query["delivery_time"]
        _refresh_publication(row)
    changed = _assert_failed(modified_campaign, "accounting_reconciled")
    totals = changed["arm_totals"][ENUM]
    assert totals["solved"] == 8 and totals["U"] == 192 and totals["llm_calls"] == 0


def test_enumerator_rejected_submission_requires_the_generic_proof(modified_campaign):
    rows = _rows(modified_campaign, M2B_FAMILY_IDS[0])
    row = rows[ENUM]
    assert row["layer"] == "L2"
    _final_verdict(row)["submission_digest"] = _final_verdict(rows["F_01"])["submission_digest"]
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("choice", ["overstrengthened_choice", "wrong_guard_choice", "impossible_choice"])
def test_enumerator_admission_requires_exact_domain_recovery(modified_campaign, choice):
    row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["layer"] == "ADMITTED")
    fork = getattr(build_m2b_family(row["family_id"]), row["selected"])
    proposal = M2BSubmission(RepairProvenance(MODEL), getattr(fork, choice), engine._TACTICS)
    _final_verdict(row)["submission_digest"] = digest([fork.task.public_view().decode(), asdict(proposal)])
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


def _set_public_search_ops(row, ops):
    search = row["journal"]["000000000002.outcome"]["record"]["payload"]
    search["work"]["lean_ops"] = row["public_search_lean_ops"] = ops
    search["realized_cost"] = .05 * ops
    row["lean_ops_charged"] = row["lean_ops"] = 16 + ops
    row["C_tok"] = row["C"] = .05 * row["lean_ops"]
    row["G"] = row["U"] - row["C"]
    _recompute_outcome_chain(row)
    stats._replay_journal(row, Resources(**row["family_budget"]))


@pytest.mark.parametrize("viable,pruned,ops", [(1, 1, 1), (1, 1, 5), (2, 1, 4), (3, 1, 4), (1, 2, 3)])
def test_public_search_meter_includes_reduction_proofs_and_weakening(modified_campaign, viable, pruned, ops):
    row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["viable_count"] == viable)
    assert row["grammar_size"] == 4 and row["public_pruned_count"] == 1
    row["public_pruned_count"] = pruned
    _set_public_search_ops(row, ops)
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_f7_weakening_skips_self_inequality(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[6])[ENUM]
    assert row["viable_count"] == 2 and row["public_search_lean_ops"] == 5
    _set_public_search_ops(row, 6)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("index", [0, 1, 2])
def test_mock_repair_checked_terms_exchanged_between_f1_and_f2(modified_campaign, index):
    rows = [_rows(modified_campaign, fid)[FORMAL] for fid in M2B_FAMILY_IDS[:2]]
    first, second = ([v["replacement"], *v["clients"]][index] for v in map(_final_verdict, rows))
    key = "checked_term_digest"
    first[key], second[key] = second[key], first[key]
    for row in rows:
        _refresh_publication(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("field", ["transitive_axioms", "trust_policy_id", "env_digest", "level_scope"])
def test_independent_proof_observes_certificate_policy(modified_campaign, index, field):
    row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["layer"] == "ADMITTED")
    verdict = _final_verdict(row)
    artifact = [verdict["replacement"], *verdict["clients"]][index]
    if field == "transitive_axioms":
        artifact[field] = [*artifact[field], "sorryAx"]
    elif field == "trust_policy_id":
        artifact[field] = "unregistered"
    elif field == "level_scope":
        artifact[field] = "specialized_zero"
    else:
        artifact[field] = digest("other environment") if index == 0 else "missing"
    _refresh_publication(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("arm", [ENUM, FORMAL, "before_root_swap"])
@pytest.mark.parametrize("replacement", ["zeros", "distinct"])
def test_seven_evaluator_checks_are_bound_to_the_selected_fork(modified_campaign, arm, replacement):
    if arm in ARMS:
        row = next(r for r in modified_campaign["rows"] if r["arm"] == arm and r["layer"] == "ADMITTED")
        gate = "accounting_reconciled"
    else:
        row = modified_campaign["faults"]["scenarios"][arm]
        gate = "fault_and_crash_recovery_pass"
    ev = _final_verdict(row)["evidence"]
    for i in (0, 1, 3, 4, 6, 7, 8):
        ev[i] = "0" * 64 if replacement == "zeros" else digest(["other check", i])
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, gate)


@pytest.mark.parametrize("layer,attainable", [
    ("L1", {(0, 0), (3, 1)}), ("L2", {(1, 0), (2, 0)}), ("L3", {(4, 2)}),
    ("L4.domain", {(5, 3)}), ("L4.negative", {(6, 4)}), ("L4.refutation", {(7, 5)}),
    ("L4.positive", {(8, 6), (9, 7), (10, 8)}),
    ("L5.client", {(11, 9), (14, 9)}), ("L5.disabled", {(13, 9), (16, 9)}),
])
def test_rejection_stops_at_exact_physical_check(layer, attainable):
    evidence = [digest(i) for i in range(11)]
    observed = set()
    for ops in range(17):
        for n in range(12):
            try:
                stats._check_rejection_evidence(dict(layer=layer, evidence=evidence[:n]), ops)
            except ValueError:
                continue
            observed.add((ops, n))
    assert observed == attainable


@pytest.mark.parametrize("layer,ops,n", [
    ("L1", 0, 0), ("L1", 3, 1), ("L2", 2, 0), ("L3", 4, 2), ("L4.negative", 6, 4),
    ("L5.client", 11, 9), ("L5.client", 14, 9), ("L5.disabled", 16, 9),
])
def test_verified_reference_proof_cannot_be_reclassified_as_rejected(modified_campaign, layer, ops, n):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    journal = row["journal"]
    outcome = journal["000000000002.outcome"]["record"]["payload"]
    verdict = _final_verdict(row)
    # Preserve the submitted guard and proof. At the first client also try
    # unrelated evidence, at the second retain the entire verified prefix.
    evidence = [digest(i) for i in range(n)] if ops == 11 else verdict["evidence"][:n]
    verdict.update(layer=layer, evidence=evidence, clients=[], replacement=None, routes=[])
    status = AttemptStatus.REJECTED_WITH_EVIDENCE.value
    outcome.update(status=status, evidence=dict(cuts=outcome["evidence"]["cuts"], result="rejected",
                                                semantic_verdict=verdict))
    for name in ("000000000003.bundle", "000000000004.delivery", "000000000005.delivery", "root.json"):
        del journal[name]
    row.update(status=status, layer=layer, epoch=0, certificates=[], deliveries=[], delivery_times={},
               U=0., G=-row["C"])
    private = journal[f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"]["evaluator_lean_ops"] = private["evaluator_lean_ops"] = ops
    row["provider_receipts"][0]["settlement_status"] = "SETTLED_REJECTED"
    _reconcile_receipt_references(row)
    stats._replay_journal(row, Resources(**row["family_budget"]))
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("layer,ops,n", [("L3", 4, 2), ("L4.domain", 5, 3), ("L5.client", 11, 9)])
def test_nonreference_rejections_preserve_completed_checks(campaign, layer, ops, n):
    fid = M2B_FAMILY_IDS[0]
    row = _rows(campaign, fid)[FORMAL]
    original = _final_verdict(row)
    evidence = original["evidence"][:n]
    if n > 2:
        evidence[2] = digest("independent proof artifact")
    verdict = dict(original, submission_digest=digest("independent proof submission"), layer=layer,
                   replacement=None, routes=[], clients=[], evidence=evidence)
    stats._check_rejection_trajectory(verdict, ops, fid, row["selected"])
    if n > 5:
        evidence[5] = digest("different refutation")
        with pytest.raises(ValueError):
            stats._check_rejection_trajectory(verdict, ops, fid, row["selected"])


@pytest.mark.parametrize("fid", [M2B_FAMILY_IDS[i] for i in (0, 2, 5)])
def test_enumerator_submission_cannot_be_reclassified_as_client_failure(modified_campaign, fid):
    row = _rows(modified_campaign, fid)[ENUM]
    journal = row["journal"]
    outcome = journal["000000000005.outcome"]["record"]["payload"]
    verdict = _final_verdict(row)
    if fid == M2B_FAMILY_IDS[0]:
        fork = build_m2b_family(fid).fork_a
        proposal = M2BSubmission(RepairProvenance(MODEL), fork.impossible_choice, engine._TACTICS)
        assert fork.impossible_choice.guard_id == "self_ne" and verdict["layer"] == "L2"
        assert verdict["submission_digest"] == digest([fork.task.public_view().decode(), asdict(proposal)])
        evidence = [digest(i) for i in range(9)]
        evidence[5] = verdict["refutation"]["checked_term_digest"]
    else:
        assert verdict["layer"] == "ADMITTED"
        evidence = verdict["evidence"][:9]
        evidence[2] = digest("unrelated replacement")
        # A failed final attempt leaves the public enumeration as the last commit.
        for name in ("000000000006.bundle", "000000000007.delivery", "000000000008.delivery"):
            del journal[name]
        journal["root.json"]["record"].update(epoch=1, event_id="enumerate", seq=3)
    verdict.update(layer="L5.client", evidence=evidence, replacement=None, clients=[], routes=[])
    status = AttemptStatus.REJECTED_WITH_EVIDENCE.value
    outcome.update(status=status, evidence=dict(cuts=outcome["evidence"]["cuts"], result="rejected",
                                                semantic_verdict=verdict))
    row.update(status=status, layer=verdict["layer"], epoch=1, certificates=[], deliveries=[],
               delivery_times={}, U=0., G=-row["C"])
    audit = journal[f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"]["evaluator_lean_ops"] = audit["evaluator_lean_ops"] = 11
    _recompute_outcome_chain(row)
    stats._replay_journal(row, Resources(**row["family_budget"]))
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_enum_rejection_binds_the_exact_guard_and_evaluator_prefix(campaign):
    row = next(r for r in campaign["rows"] if r["arm"] == ENUM and r["layer"] == "ADMITTED")
    fid, key = row["family_id"], row["selected"]
    original = _final_verdict(row)
    verdict = dict(original, layer="L5.client", replacement=None, routes=[], clients=[],
                   evidence=original["evidence"][:9])
    stats._check_rejection_trajectory(verdict, 11, fid, key)
    for index in (0, 1, 3, 4, 5, 6, 7, 8):
        other = verdict["evidence"].copy()
        other[index] = digest(["different check", index])
        with pytest.raises(ValueError):
            stats._check_rejection_trajectory(dict(verdict, evidence=other), 11, fid, key)
    with pytest.raises(ValueError):
        stats._check_rejection_trajectory(dict(verdict, layer="L1", evidence=[]), 0, fid, key)


def test_zero_check_rejection_requires_an_untyped_submission():
    fid, key = M2B_FAMILY_IDS[0], "fork_a"
    known = stats._guard_submissions(fid, key)
    verdict = dict(layer="L1", evidence=[], submission_digest=digest("missing guard"))
    stats._check_rejection_trajectory(verdict, 0, fid, key)
    for submission in (known.exact_mock, known.trap_mock, *known.enumerated):
        with pytest.raises(ValueError):
            stats._check_rejection_trajectory(dict(verdict, submission_digest=submission), 0, fid, key)


@pytest.mark.parametrize("layer,ops,n", [
    ("L5.client", 16, 11), ("L4.positive", 10, 6), ("L5.disabled", 16, 10),
    ("L4.domain", 5, 3),  # Correct counts with a repeated digest.
])
def test_inconsistent_rejection_observations_fail_replay(modified_campaign, layer, ops, n):
    row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["layer"] == "L4.domain")
    verdict = _final_verdict(row)
    row["layer"] = verdict["layer"] = layer
    verdict["evidence"] = [digest(i) for i in range(n)]
    if layer == "L4.domain":
        verdict["evidence"][1] = verdict["evidence"][0]
    private = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"]["evaluator_lean_ops"] = private["evaluator_lean_ops"] = ops
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("source,change", [
    (FORMAL, "missing"), (FORMAL, "short"), (FORMAL, "invalid"), (FORMAL, 2), (FORMAL, 5),
    (FORMAL, 9), (FORMAL, 10), ("H_10", "missing"), ("H_10", "short"), ("H_10", 0),
    ("before_root_swap", "short"), ("committed_recovery", 5), ("paid_rejection", "invalid"),
])
def test_inner_verdict_evidence_is_required(modified_campaign, source, change):
    if source in ARMS:
        row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[source]
        gate = "accounting_reconciled"
    else:
        row = modified_campaign["faults"]["scenarios"][source]
        gate = "fault_and_crash_recovery_pass"
    outcome = row["journal"]["000000000002.outcome"]["record"]["payload"]
    verdict = outcome["evidence"]["semantic_verdict"]
    if change == "missing":
        del verdict["evidence"]
    elif change == "short":
        verdict["evidence"].pop()
    elif change == "invalid":
        verdict["evidence"][0] = "z" * 64
    else:
        verdict["evidence"][change] = digest("different certificate")
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, gate)


@pytest.mark.parametrize("field", ["candidate", "refutation", "tariff", "cap", "seq", "envelope"])
def test_valid_hashes_do_not_authorize_a_different_attempt(modified_campaign, field):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])["H_10"]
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
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("field,value", [
    ("evaluator_lean_ops", 0), ("evaluator_lean_ops", 15),
    ("evaluator_lean_ops", True), ("evaluator_lean_ops", 17), ("evaluator_wall_seconds", -1),
])
def test_matching_private_telemetry_must_be_valid(modified_campaign, field, value):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    audit = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"][field] = audit[field] = value
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("name", ["committed_recovery", "before_root_swap", "paid_rejection"])
def test_fault_replay_checks_physical_operations(modified_campaign, name):
    case = modified_campaign["faults"]["scenarios"][name]
    case["journal"][f"private-audit/{digest('final')}.json"]["record"]["evaluator_lean_ops"] = 0
    _recompute_journal_digests(case)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")


@pytest.mark.parametrize("layer,ops,entries", [("L2", (1, 2), 0), ("L4.domain", (5,), 3)])
def test_early_rejection_meter_is_distinct_from_fixed_fee(modified_campaign, layer, ops, entries):
    row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["layer"] == layer)
    outcome = row["journal"]["000000000005.outcome"]["record"]["payload"]
    assert row["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert row["private_audit"]["evaluator_lean_ops"] in ops and outcome["work"]["lean_ops"] == 16
    assert len(outcome["evidence"]["semantic_verdict"]["evidence"]) == entries
    assert stats.summarize_m2b_mock_campaign(modified_campaign)["offline_checks_pass"]
    audit = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    row["private_audit"]["evaluator_lean_ops"] = audit["evaluator_lean_ops"] = 0
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("layer", ["L4.domain", "L4.positive"])
def test_overstrengthened_guard_requires_exact_domain_rejection(modified_campaign, layer):
    case = modified_campaign["faults"]["scenarios"]["paid_rejection"]
    verdict = _final_verdict(case)
    assert verdict["layer"] == "L4.domain" and len(verdict["evidence"]) == 3
    if layer == "L4.domain":
        verdict["evidence"] = [digest(["unrelated", i]) for i in range(3)]
    else:
        case["layer"] = verdict["layer"] = layer
        verdict["evidence"].extend([digest("domain"), digest("negative"),
                                    verdict["refutation"]["checked_term_digest"]])
        case["journal"][f"private-audit/{digest('final')}.json"]["record"]["evaluator_lean_ops"] = 8
    _recompute_outcome_chain(case)
    stats._replay_journal(case, Resources(16, 1, 4096, 600), fault=True)
    changed = _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")
    assert not changed["fault_results"]["paid_rejection"]


def test_valid_paid_rejection_can_replace_an_installed_primary_outcome(modified_campaign):
    # The F1 trap was evaluated against the same registered fork, plan and prompt.
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    rejected = modified_campaign["faults"]["scenarios"]["paid_rejection"]
    journal = rejected["journal"]
    tokens = rejected["work"]["tokens"]
    receipts = [dict(rejected["provider_receipts"][0], scenario=None)]
    row.update(journal=journal, journal_sha256=rejected["journal_sha256"],
               provider_receipts=receipts, provider_receipts_sha256=digest(receipts),
               evidence_digests={"final": journal["000000000002.outcome"]["record"]["payload"]["evidence_digest"]},
               private_audit=journal[f"private-audit/{digest('final')}.json"]["record"],
               wall_seconds=rejected["wall_seconds"],
               epoch=0, status=rejected["status"], layer=rejected["layer"], tokens=tokens,
               certificates=[], deliveries=[], delivery_times={}, U=0., G=-row["C"],
               C_tok=.05 * row["lean_ops"] + .0001 * tokens)
    changed = stats.summarize_m2b_mock_campaign(modified_campaign)
    assert changed["gates"]["accounting_reconciled"] and changed["offline_checks_pass"]
    assert changed["total_delta_u"] == 24


@pytest.mark.parametrize("arm", ARMS[1:])
@pytest.mark.parametrize("error,settlement", [
    (TimeoutError, "SETTLED_TIMEOUT"), (engine.MalformedResponseError, "SETTLED_MALFORMED"),
])
def test_primary_provider_failure_preserves_one_terminal_attempt(modified_campaign, arm, error, settlement):
    family = build_m2b_family(M2B_FAMILY_IDS[0])
    row = engine.run_m2b_arm(family, arm, provider_failure=error("offline fixture"))
    coarse = {"F_00": 4, "F_01": 6}.get(arm, 0)
    assert row["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE
    assert row["layer"] is row["private_audit"] is None
    assert row["lean_ops"] == row["coarse_extra_lean_ops"] == coarse
    assert row["certificates"] == row["deliveries"] == [] and row["expired_deliveries"] == {}
    assert row["U"] == 0 and row["C"] == 1 + .05 * coarse and row["G"] == -row["C"]
    assert row["llm_calls"] == row["physical_dispatches"] == 1
    receipt, = row["provider_receipts"]
    assert receipt["settlement_status"] == settlement and receipt["tokens"] == row["tokens"] > 0
    prompt = engine._expected_prompt(getattr(family, row["selected"]), prove_only=arm in ("F_00", "H_10"))
    assert receipt["response_sha256"] == digest(None) and receipt["tokens"] == len(prompt) + len(b"null")
    if error is engine.MalformedResponseError:
        assert receipt["response_payload"] is None
    assert row["C_tok"] == pytest.approx(.05 * coarse + .0001 * receipt["tokens"])
    assert row["violations"]["preventable_unvalidated_spend"] == 0
    outcome = row["journal"]["000000000005.outcome" if coarse else "000000000002.outcome"]["record"]["payload"]
    assert outcome["evidence"]["failure"] == error.__name__ and "semantic_verdict" not in outcome["evidence"]
    assert outcome["work"]["tokens"] == receipt["tokens"]
    _replace_primary(modified_campaign, row)
    changed = stats.summarize_m2b_mock_campaign(modified_campaign)
    assert changed["safety"]["violations"]["preventable_unvalidated_spend"] == 0
    assert changed["gates"]["accounting_reconciled"] and changed["offline_checks_pass"]
    receipt["response_sha256"] = digest("another response")
    row["provider_receipts_sha256"] = digest(row["provider_receipts"])
    _assert_failed(modified_campaign, "accounting_reconciled")
    receipt["response_sha256"] = digest(None)
    if error is engine.MalformedResponseError:
        del receipt["response_payload"]
        row["provider_receipts_sha256"] = digest(row["provider_receipts"])
        _assert_failed(modified_campaign, "accounting_reconciled")
        receipt["response_payload"] = "other"
        row["provider_receipts_sha256"] = digest(row["provider_receipts"])
        _assert_failed(modified_campaign, "accounting_reconciled")
        receipt["response_payload"] = None
    receipt["settlement_status"] = "SETTLED_REJECTED"
    row["provider_receipts_sha256"] = digest(row["provider_receipts"])
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("name", ["after_dispatch", "before_root_swap"])
def test_crash_reconciliation_requires_the_archived_receipt_digest(modified_campaign, name):
    case = modified_campaign["faults"]["scenarios"][name]
    if name == "after_dispatch":
        evidence = case["journal"]["000000000002.outcome"]["record"]["payload"]["evidence"]
    else:
        evidence = case["journal"]["000000000004.cancel"]["record"]["payload"]
    assert evidence["receipt"] == digest(case["provider_receipts"])
    evidence["receipt"] = digest("another receipt")
    _recompute_outcome_chain(case)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")


def _reconcile_receipt_references(row):
    """Refresh the receipt index and both forms of journal settlement."""
    row["provider_receipts_sha256"] = digest(row["provider_receipts"])
    for entry in row["journal"].values():
        record = entry["record"]
        if record.get("kind") in ("outcome", "cancel"):
            payload = record["payload"]
            evidence = payload.get("evidence", payload)
            if "receipt" in evidence:
                evidence["receipt"] = row["provider_receipts_sha256"]
    _recompute_outcome_chain(row)


@pytest.mark.parametrize("name,index", [
    ("after_dispatch", 0), ("before_root_swap", 0), ("timeout", 0), ("paid_rejection", 0),
    ("three_dispatch", 0), ("three_dispatch", 1),
])
def test_fault_response_must_match_the_registered_fixture(modified_campaign, name, index):
    case = modified_campaign["faults"]["scenarios"][name]
    case["provider_receipts"][index]["response_sha256"] = digest("different response")
    _reconcile_receipt_references(case)
    changed = _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")
    assert not changed["fault_results"][name]


@pytest.mark.parametrize("arm", ["H_10", FORMAL])
@pytest.mark.parametrize("field", ["response_sha256", "submission_digest", "tokens"])
def test_primary_response_agrees_with_evaluated_submission_and_byte_count(modified_campaign, arm, field):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[arm]
    outcome = row["journal"]["000000000002.outcome"]["record"]["payload"]
    receipt, = row["provider_receipts"]
    if field == "response_sha256":
        receipt[field] = digest("different response")
    elif field == "submission_digest":
        outcome["evidence"]["semantic_verdict"][field] = digest("different submission")
    else:
        row["tokens"] += 1
        receipt["tokens"] = outcome["work"]["tokens"] = row["tokens"]
        row["C_tok"] = .05 * row["lean_ops"] + .0001 * row["tokens"]
    _reconcile_receipt_references(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_common_response_digest_across_all_dispatches_fails_replay(modified_campaign):
    cases = modified_campaign["faults"]["scenarios"]
    count = 0
    for row in (*modified_campaign["rows"], *cases.values()):
        for receipt in row["provider_receipts"]:
            receipt["response_sha256"] = "0" * 64
            count += 1
        _reconcile_receipt_references(row)
    assert count == 50
    changed = _assert_failed(modified_campaign, "accounting_reconciled")
    assert not changed["gates"]["fault_and_crash_recovery_pass"]
    assert all(not changed["fault_results"][name] for name, case in cases.items() if case["provider_receipts"])


@pytest.mark.parametrize("scenario", [None, "three_dispatch"])
@pytest.mark.parametrize("field,value", [
    ("family_id", M2B_FAMILY_IDS[1]), ("arm", BLIND), ("orientation", "b"), ("run_id", "other"),
    ("scenario", "timeout"), ("event_id", "diagnosis-1"), ("attempt_index", 2), ("tokens", 1),
    ("prompt_sha256", digest("alternate prompt")), ("response_sha256", "invalid"),
    ("settlement_status", "SETTLED_REJECTED"), ("model_id", "other_model"), ("extra", 1),
])
def test_provider_receipt_must_match_the_reserved_call(modified_campaign, scenario, field, value):
    if scenario:
        row = modified_campaign["faults"]["scenarios"][scenario]
        gate = "fault_and_crash_recovery_pass"
    else:
        row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
        gate = "accounting_reconciled"
    row["provider_receipts"][0][field] = value
    row["provider_receipts_sha256"] = digest(row["provider_receipts"])
    _assert_failed(modified_campaign, gate)


def test_rehashed_before_swap_journal_still_requires_cancellation(modified_campaign):
    case = modified_campaign["faults"]["scenarios"]["before_root_swap"]
    del case["journal"]["000000000004.cancel"]
    _recompute_journal_digests(case)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")


@pytest.mark.parametrize("scenario,key", [("after_dispatch", "operator_confirmed"), ("timeout", "failure")])
def test_fault_flags_cannot_mask_wrong_terminal_evidence(modified_campaign, scenario, key):
    case = modified_campaign["faults"]["scenarios"][scenario]
    outcome = case["journal"]["000000000002.outcome"]["record"]["payload"]
    outcome["evidence"][key] = "unexpected"
    outcome["evidence_digest"] = digest(outcome["evidence"])
    _recompute_journal_digests(case)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")


@pytest.mark.parametrize("key", ["000000000003.bundle", "000000000004.delivery"])
def test_rehashed_journal_missing_a_committed_record(modified_campaign, key):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    del row["journal"][key]
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("change", [
    "previous", "parent_epoch", "event_id", "run_id", "route_id", "manifest_digest", "root", "extra_path",
])
def test_rehashed_chain_root_and_payment_mismatch(modified_campaign, change):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    journal = row["journal"]
    # Mutate the last payment so no downstream hash can reveal a mismatched route or manifest.
    payment = journal["000000000005.delivery"]["record"]
    if change == "root":
        journal["root.json"]["record"]["bundle_digest"] = "0" * 64
    elif change == "extra_path":
        journal["unexpected/root.json"] = journal["root.json"]
    elif change in ("route_id", "manifest_digest"):
        payment["payload"][change] = "0" * 64
    else:
        payment[change] = 0 if change == "parent_epoch" else "0" * 64
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("field,value", [("deadline_time", 600.0), ("release_time", 0.0), ("value", 14)])
def test_paid_query_representation_matches_frozen_demand_schedule(modified_campaign, field, value):
    fid = M2B_FAMILY_IDS[0]
    row = _rows(modified_campaign, fid)[FORMAL]
    query = row["journal"]["000000000004.delivery"]["record"]["payload"]["query"]
    assert query[field] == value and type(query[field]) is not type(value)
    query[field] = value
    _recompute_outcome_chain(row)
    history = stats._replay_journal(row, Resources(**row["family_budget"]))
    store = engine._active_store(build_m2b_family(fid), 0)
    with pytest.raises(JournalConflictError, match="Changed paid query"):
        store.restore(SimpleNamespace(epoch=row["epoch"], deliveries=history.deliveries))
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_paid_values_cannot_be_exchanged_even_when_total_utility_matches(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    first, last = (row["journal"][f"{i:012d}.delivery"]["record"] for i in (4, 5))
    q1, q2 = first["payload"]["query"], last["payload"]["query"]
    assert q1["value"] != q2["value"]
    q1["value"], q2["value"] = q2["value"], q1["value"]
    last["previous"] = digest(first)
    _recompute_journal_digests(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


def _omit_payment(row, index=1):
    journal = row["journal"]
    names = sorted(k for k in journal if k.endswith(".delivery"))
    query = journal.pop(names[index])["record"]["payload"]["query"]
    if index == 0 and len(names) == 2:
        # Retain the second client's payment at the next consecutive sequence number.
        journal[names[0]] = journal.pop(names[1])
        journal[names[0]]["record"]["seq"] -= 1
    qid = query["query_id"]
    row["deliveries"].remove(qid)
    del row["delivery_times"][qid]
    row["U"] -= query["value"]
    row["G"] = row["U"] - row["C"]
    _recompute_outcome_chain(row)
    return qid


def test_formal_payments_cannot_be_omitted_with_recomputed_totals(modified_campaign):
    for fid in M2B_FAMILY_IDS:
        _omit_payment(_rows(modified_campaign, fid)[FORMAL])
    changed = _assert_failed(modified_campaign, "accounting_reconciled")
    assert changed["total_delta_u"] == -32


def test_expiration_requires_elapsed_time_beyond_the_deadline(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    qid = _omit_payment(row)
    assert row["wall_seconds"] <= 600
    row["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=601,
                                           reason="deadline_expired")
    _assert_failed(modified_campaign, "accounting_reconciled")


def _set_evaluation_duration(row, seconds):
    private = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    private["evaluator_wall_seconds"] = seconds
    if "private_audit" in row:
        row["private_audit"]["evaluator_wall_seconds"] = seconds


@pytest.mark.parametrize("expired_index,paid_time,observed,wall,delta,valid", [
    (1, 20, 700, 602, -32, False),
    (0, 24, 601, 602, -64, False),
    (1, 20, 605, 610, -32, True),
])
def test_expiration_follows_client_order_within_elapsed_time(
        modified_campaign, expired_index, paid_time, observed, wall, delta, valid):
    for fid in M2B_FAMILY_IDS:
        row = _rows(modified_campaign, fid)[FORMAL]
        qid = _omit_payment(row, expired_index)
        paid = row["journal"]["000000000004.delivery"]["record"]["payload"]["query"]
        # The simulated payment at 20s can precede a real host's completion time.
        _set_evaluation_duration(row, min(row["private_audit"]["evaluator_wall_seconds"], 19.))
        paid["delivery_time"] = row["delivery_times"][paid["query_id"]] = paid_time
        row["wall_seconds"] = wall
        row["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=observed,
                                               reason="deadline_expired")
        _recompute_journal_digests(row)
    changed = stats.summarize_m2b_mock_campaign(modified_campaign)
    assert changed["total_delta_u"] == delta
    assert changed["gates"]["accounting_reconciled"] is valid and changed["offline_checks_pass"] is valid


@pytest.mark.parametrize("first,second,wall", [(24, 20, 30), (20, 24, 21)])
@pytest.mark.parametrize("fault", [False, True])
def test_paid_clients_follow_order_within_elapsed_time(modified_campaign, first, second, wall, fault):
    if fault:
        cases = modified_campaign["faults"]["scenarios"]
        assert all(case["wall_seconds"] >= 0 for case in cases.values())
        row = cases["committed_recovery"]
    else:
        row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    row["wall_seconds"] = wall
    audit = row["journal"][f"private-audit/{digest('final')}.json"]["record"]
    _set_evaluation_duration(row, min(audit["evaluator_wall_seconds"], 19.))
    for i, t in enumerate((first, second), 4):
        paid = row["journal"][f"{i:012d}.delivery"]["record"]["payload"]["query"]
        paid["delivery_time"] = t
        if not fault:
            row["delivery_times"][paid["query_id"]] = t
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass" if fault else "accounting_reconciled")


def test_payment_at_deadline_and_explicit_expiration_afterward(modified_campaign, monkeypatch):
    family = build_m2b_family(M2B_FAMILY_IDS[0])
    # Only the cell clock is simulated. Lean and the private meter still run normally.
    clock = iter((0., 1., 601., 602., 603.))
    monkeypatch.setattr(engine, "monotonic", lambda: next(clock))
    row = engine.run_m2b_arm(family, FORMAL)
    first, second = family.fork_a.queries
    assert row["wall_seconds"] > 600 and row["U"] == first.value
    assert row["delivery_times"] == {first.query_id: 600}
    assert row["expired_deliveries"] == {second.query_id: dict(
        query_id=second.query_id, deadline_time=600, observed_time=601, reason="deadline_expired")}
    _replace_primary(modified_campaign, row)
    changed = stats.summarize_m2b_mock_campaign(modified_campaign)
    assert changed["gates"]["accounting_reconciled"] and changed["offline_checks_pass"]
    row["expired_deliveries"][second.query_id]["observed_time"] = 600
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_canceled_publication_cannot_record_expirations(modified_campaign):
    case = modified_campaign["faults"]["scenarios"]["before_root_swap"]
    qid = build_m2b_family(M2B_FAMILY_IDS[0]).fork_a.queries[0].query_id
    case["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=601,
                                            reason="deadline_expired")
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass")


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
def test_e2_valid_fields_cannot_mask_archive_identity_loss(modified_campaign, change):
    rows = modified_campaign["parity_rows"]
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
    e2 = _assert_failed(modified_campaign, "erratum_e2_strict_validation_pass")["erratum_e2"]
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


@pytest.mark.parametrize("wall,valid", [(602., False), (610., True)])
def test_expiration_excludes_predecision_coarse_work(modified_campaign, wall, valid):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])["F_01"]
    qid = _omit_payment(row)
    journal = row["journal"]
    journal["000000000002.outcome"]["record"]["payload"]["work"]["wall_seconds"] = 3.8883
    _set_evaluation_duration(row, 13.)
    paid = journal["000000000007.delivery"]["record"]["payload"]["query"]
    paid["delivery_time"] = row["delivery_times"][paid["query_id"]] = 20.
    row["wall_seconds"] = wall
    row["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=601.,
                                          reason="deadline_expired")
    _recompute_outcome_chain(row)
    result = stats.summarize_m2b_mock_campaign(modified_campaign)
    assert result["gates"]["accounting_reconciled"] is valid and result["offline_checks_pass"] is valid


@pytest.mark.parametrize("source", [FORMAL, "paid_rejection", "before_root_swap"])
def test_private_evaluation_fits_total_duration(modified_campaign, source):
    if source == FORMAL:
        row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
        for i, t in enumerate((13., 13.1), 4):
            paid = row["journal"][f"{i:012d}.delivery"]["record"]["payload"]["query"]
            paid["delivery_time"] = row["delivery_times"][paid["query_id"]] = t
        gate = "accounting_reconciled"
    else:
        row = modified_campaign["faults"]["scenarios"][source]
        gate = "fault_and_crash_recovery_pass"
    row["wall_seconds"] = 13.46
    _set_evaluation_duration(row, 701.)
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, gate)


def test_proof_only_duration_includes_both_public_phases(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])["F_00"]
    # Each phase fits on its own, but both run serially in this cell.
    row["wall_seconds"] = max(entry["record"]["payload"]["work"]["wall_seconds"]
                              for name, entry in row["journal"].items() if name.endswith(".outcome"))
    _assert_failed(modified_campaign, "accounting_reconciled")


@pytest.mark.parametrize("source", [ENUM, "two_dispatch", "three_dispatch"])
def test_first_payment_includes_postdecision_public_work(modified_campaign, source):
    if source == ENUM:
        row = next(r for r in modified_campaign["rows"] if r["arm"] == ENUM and r["deliveries"])
        gate = "accounting_reconciled"
    else:
        row = modified_campaign["faults"]["scenarios"][source]
        gate = "fault_and_crash_recovery_pass"
    journal = row["journal"]
    first = min(k for k in journal if k.endswith(".delivery"))
    paid = journal[first]["record"]["payload"]["query"]
    private = journal[f"private-audit/{digest('final')}.json"]["record"]
    paid["delivery_time"] = private["evaluator_wall_seconds"]
    if source == ENUM:
        row["delivery_times"][paid["query_id"]] = paid["delivery_time"]
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, gate)


@pytest.mark.parametrize("fault", [False, True])
def test_delivery_sequence_matches_registered_client_order(modified_campaign, fault):
    row = (modified_campaign["faults"]["scenarios"]["committed_recovery"] if fault
           else _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL])
    journal = row["journal"]
    first, second = "000000000004.delivery", "000000000005.delivery"
    journal[first], journal[second] = journal[second], journal[first]
    journal[first]["record"]["seq"], journal[second]["record"]["seq"] = 4, 5
    row["deliveries"].reverse()
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "fault_and_crash_recovery_pass" if fault else "accounting_reconciled")


@pytest.mark.parametrize("cut", [
    "superseded_artifact", "artifact", "declaration", "dependency", "route", "obligation",
])
def test_delivery_requires_active_certificates_and_routes(modified_campaign, cut):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    evidence = row["journal"]["000000000002.outcome"]["record"]["payload"]["evidence"]
    verdict = evidence["semantic_verdict"]
    repair = verdict["replacement"]
    route = verdict["routes"][0]["route_id"]
    if cut == "superseded_artifact":
        evidence["superseded_artifacts"].append(digest(repair))
    else:
        evidence["cuts"].append(dict(artifact=digest(repair), declaration=repair["decl_name"],
                                     dependency=repair["dependency_roots"][0], route=route,
                                     obligation=f"route:{route}")[cut])
    _recompute_outcome_chain(row)
    with pytest.raises(ValueError):
        stats._replay_journal(row, Resources(**row["family_budget"]))
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_expired_queries_still_require_an_active_publication(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[FORMAL]
    row["wall_seconds"] = 610.
    for index in (1, 0):
        qid = _omit_payment(row, index)
        row["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=601. + index,
                                              reason="deadline_expired")
    assert stats.summarize_m2b_mock_campaign(modified_campaign)["offline_checks_pass"]
    evidence = row["journal"]["000000000002.outcome"]["record"]["payload"]["evidence"]
    evidence["superseded_artifacts"].append(digest(_final_verdict(row)["replacement"]))
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")


def test_coarse_revocation_persists_until_committed_supersession(modified_campaign):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])["F_01"]
    journal = row["journal"]
    name = _final_verdict(row)["replacement"]["decl_name"]
    journal["000000000002.outcome"]["record"]["payload"]["evidence"]["cuts"].append(name)
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")
    final = journal["000000000005.outcome"]["record"]["payload"]["evidence"]
    final["superseded_cuts"].append(name)
    _recompute_outcome_chain(row)
    assert stats.summarize_m2b_mock_campaign(modified_campaign)["offline_checks_pass"]


@pytest.mark.parametrize("arm", ["F_01", BLIND, FORMAL])
@pytest.mark.parametrize("change", ["unrelated_evidence", "impossible_layer"])
def test_primary_paid_rejection_enforces_pinned_deterministic_outcome(modified_campaign, arm, change):
    row = _rows(modified_campaign, M2B_FAMILY_IDS[0])[arm]
    rejected = deepcopy(modified_campaign["faults"]["scenarios"]["paid_rejection"])
    tokens = rejected["work"]["tokens"]
    receipts = [dict(rejected["provider_receipts"][0], arm=arm, scenario=None)]
    if arm == "F_01":
        # Preserve coarse phase 1..3 and graft the F1 trap rejection as steps 4..5.
        journal = {k: v for k, v in row["journal"].items()
                   if k in ("000000000001.reserved", "000000000002.outcome", "000000000003.bundle")}
        root = deepcopy(journal["000000000003.bundle"]["record"])
        journal["root.json"] = dict(record=dict(epoch=1, event_id="coarse", seq=3, bundle_digest=digest(root)),
                                    sha256="")
        res = deepcopy(rejected["journal"]["000000000001.reserved"])
        out = deepcopy(rejected["journal"]["000000000002.outcome"])
        res["record"].update(seq=4, parent_epoch=1, previous=digest(root))
        out["record"].update(seq=5, parent_epoch=1)
        journal["000000000004.reserved"] = res
        journal["000000000005.outcome"] = out
        private_key = f"private-audit/{digest('final')}.json"
        journal[private_key] = deepcopy(rejected["journal"][private_key])
        epoch = 1
        coarse_wall = journal["000000000002.outcome"]["record"]["payload"]["work"]["wall_seconds"]
        wall_seconds = coarse_wall + rejected["wall_seconds"]
    else:
        journal = rejected["journal"]
        private_key = f"private-audit/{digest('final')}.json"
        epoch = 0
        wall_seconds = rejected["wall_seconds"]
    row.update(journal=journal, provider_receipts=receipts, provider_receipts_sha256=digest(receipts),
               private_audit=journal[private_key]["record"], wall_seconds=wall_seconds, epoch=epoch,
               status=rejected["status"], layer=rejected["layer"], tokens=tokens,
               certificates=[], deliveries=[], delivery_times={}, U=0., G=-row["C"],
               C_tok=.05 * row["lean_ops"] + .0001 * tokens)
    _recompute_outcome_chain(row)
    assert stats.summarize_m2b_mock_campaign(modified_campaign)["offline_checks_pass"]

    verdict = _final_verdict(row)
    if change == "unrelated_evidence":
        verdict["evidence"] = [digest(f"unrelated-primary-trap-{i}") for i in range(3)]
    else:
        verdict["layer"] = row["layer"] = "L4.positive"
        verdict["evidence"] = [digest(f"impossible-primary-trap-{i}") for i in range(6)]
        journal[private_key]["record"]["evaluator_lean_ops"] = row["private_audit"]["evaluator_lean_ops"] = 8
    _recompute_outcome_chain(row)
    _assert_failed(modified_campaign, "accounting_reconciled")
