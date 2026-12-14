"""Offline regressions for the Tier-L Phase 1E forensic reproductions."""

from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

import test_phase1e_a_proof_and_credit as A
import test_phase1e_b_shadow_and_cost as B
from rht_2d import EvidenceStatus, PermissionTier, RHT2DEngine, canonical_sha256
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, TxRecoveryArena
from rht_2d.arenas.tx_recovery import TxEpisodeSpec, TxWrite
from rht_2d.economics import CostAwareController
from rht_2d.fork_eval import evaluate_diagonal_snapshot_fork
from rht_2d.llm import ScriptedProposer


def _run(engine):
    return [engine.run_episode(eid) for eid in engine.arena.episode_ids()]


def test_withdrawal_requires_host_bound_laws_and_consistent_scores():
    engine, row, original = A.law_replacement.__wrapped__()
    verify = engine.graph.proof.verify_withdrawal
    assert verify(original) and not verify(replace(original, evidence_refs={}))
    legal = next(r for r in row["receipts"]
                 if r["kind"] == "solve" and r["subject_id"] == original.target_node_id)
    rid = legal["receipt_id"]
    refs = {**original.evidence_refs, "new": asdict(engine._evidence[rid])}
    assert not verify(replace(original, rho_new=rid, evidence_refs=refs))

    def substituted(roles, **changes):
        ticket = deepcopy(original)
        for role in roles:
            key = "rho_" + role
            previous = getattr(ticket, key)
            receipt = replace(engine.ledger.get(previous), receipt_id=f"variant-{len(engine.ledger)}",
                              sha256="", **changes)
            engine.ledger.append(receipt)
            ticket = replace(ticket, **{key: receipt.receipt_id})
            # Keep the references internally consistent to isolate the artifact
            # and scored-output checks from missing-reference rejection.
            ref = replace(engine._evidence[previous], receipt_id=receipt.receipt_id,
                          code_digest=receipt.code_digest, episode_id=receipt.episode_id)
            engine._evidence[receipt.receipt_id] = ref
            ticket.evidence_refs[role] = asdict(ref)
        return ticket

    assert not verify(substituted(["new"], episode_id="other"))
    assert not verify(substituted(["pres", "new"], code_digest="unrelated"))
    for role in original.evidence_refs:
        assert not verify(substituted([role], code_digest="unrelated"))
        receipt = engine.ledger.get(getattr(original, "rho_" + role))
        for change in (dict(passed=not receipt.passed), dict(episode_id="other"),
                       dict(utility=receipt.utility + 1)):
            assert not verify(substituted([role], output={**receipt.output, **change}))
        for key in ("rep_version", "protocol_version"):
            for invalid in (True, 1.0):
                forged = deepcopy(original)
                forged.evidence_refs[role][key] = invalid
                assert not verify(forged)
        frozen = engine._evidence.pop(receipt.receipt_id)
        assert not verify(original)
        for field in ("rep_version", "protocol_version"):
            engine._evidence[receipt.receipt_id] = replace(frozen, **{field: True})
            assert not verify(original)
        engine._evidence[receipt.receipt_id] = frozen
    engine.graph.representation_version += 1
    engine.graph.observation_protocol_version += 1
    assert verify(original)


def test_first_failed_trial_cannot_publish_a_changed_representation():
    class FirstFailure(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            return dict(predicate_code="def extract_features(p): return dict(complete=True)",
                        solver_code='def solve(p,f,r): return list(p["available_actions"])')

    arena = TxRecoveryArena([B._transaction(0, undos=1), B._transaction(1)])
    engine = RHT2DEngine(arena, "full_no_diag", FirstFailure())
    failed = engine.run_episode("ep_00")
    assert not failed["optimal"] and not failed["withdrawals"]
    assert not failed["shadow_promoted"] and engine.graph.representation_version == 1
    assert B._only_shadow_record(engine).status == "shadow"
    assert engine.graph.nodes[failed["solver_id"]].status == EvidenceStatus.SUSPENDED
    recovered = engine.run_episode("ep_01")
    assert recovered["optimal"] and recovered["shadow_rejected"] == 1
    assert not recovered["shadow_promoted"] and engine.graph.representation_version == 1


def test_first_failed_repair_can_earn_prospective_promotion_without_a_withdrawal():
    class Repair(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            proposal = super().propose_horizontal_revision(bundle)
            proposal["predicate_code"] += "\n"
            return proposal

    arena = TxRecoveryArena([B._transaction(0, undos=1), B._transaction(1), B._transaction(2, 2),
                             B._transaction(3, undos=1)])
    engine = RHT2DEngine(arena, "full_no_diag", Repair())
    failed, trial, validated, active = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert not failed["optimal"] and not failed["withdrawals"]
    assert not failed["shadow_promoted"] and not trial["shadow_promoted"]
    assert trial["solver_id"] == validated["solver_id"] != failed["solver_id"]
    assert validated["shadow_promoted"] and active["optimal"]
    assert active["solver_id"] == B._only_shadow_record(engine).candidate_id
    assert engine.graph.nodes[failed["solver_id"]].status == EvidenceStatus.SUSPENDED


@pytest.mark.parametrize("mode", ["full_no_diag", "full"])
@pytest.mark.parametrize("change_predicate", [False, True])
@pytest.mark.parametrize("other", [{"family_tag": "other"}, {"deploy_mode": "other"}])
def test_withdrawing_a_transferred_law_preserves_the_source(mode, change_predicate, other):
    class Repair(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            proposal = super().propose_horizontal_revision(bundle)
            if change_predicate:
                proposal["predicate_code"] += "\n"
            return proposal

    arena = TxRecoveryArena([B._transaction(0), replace(B._transaction(1, undos=1), **other),
                             B._transaction(2), replace(B._transaction(3, undos=1), **other)])
    engine = RHT2DEngine(arena, mode, Repair())
    source, failed, resumed, repaired = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert source["optimal"] and not failed["optimal"] and failed["withdrawals"]
    assert failed["solver_id"] == source["solver_id"] == resumed["solver_id"]
    assert resumed["optimal"] and resumed["llm_calls"] == 0 and not resumed.get("blocked")
    assert repaired["optimal"] and repaired["solver_id"] != failed["solver_id"]
    proof = engine.graph.proof
    assert proof.is_valid(source["solver_id"], engine._cases[0].features)
    assert not proof.is_valid(source["solver_id"], engine._cases[1].features)


def test_rejected_shadow_does_not_quarantine_the_promoted_solver():
    arena = TxRecoveryArena([B._transaction(i, undos=i, probe_budget=4.0 if i == 3 else 10.0)
                             for i in range(5)])
    restricted = B._PARITY.replace("    a, b,", '    if public["probe_budget"] < 5: return []\n    a, b,')
    engine = RHT2DEngine(arena, "full_no_diag", B._ProbeThenPassive(restricted))
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert rows[2]["shadow_promoted"] and rows[3]["shadow_rejected"]
    assert any(event["error_kind"] == "schema_error" for event in rows[3]["dispatch_events"])
    assert not engine.health.incidents
    assert rows[4]["optimal"] and not rows[4]["probe_cost"]
    assert not rows[4]["dispatch_events"][0]["skipped"]


def test_equal_utility_does_not_distinguish_shadow_from_rival():
    arena = TxRecoveryArena([B._transaction(i, writes=(TxWrite("A", offset=-1), TxWrite("B")))
                             for i in range(3)] + [B._transaction(3, 2)])
    for eid in arena.episode_ids()[:3]:
        assert [arena.execute_production(eid, list(word)).utility for word in ("ABC", "BAC")] == [1, 1]
    engine = RHT2DEngine(arena, "full_no_diag", B._ProbeThenPassive(B._REPEAT))
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    candidate = B._only_shadow_record(engine)
    assert candidate.distinguishable_count == 0 and candidate.status == "rejected"
    assert all(r["optimal"] and not r["shadow_promoted"] for r in rows)


@pytest.mark.parametrize("invalid", ["", "invalid", "def solve(p,f,r): return []"])
def test_unusable_refinement_leaves_opportunity_for_a_valid_fit(invalid):
    proposer = B._ProbeThenPassive(invalid)
    arena = TxRecoveryArena([B._transaction(i, undos=i) for i in range(5)])
    engine = RHT2DEngine(arena, "full_no_diag", proposer)
    engine.run_episode("ep_00")
    assert not engine._rep_refine_attempts
    proposer.solver = B._PARITY
    second = engine.run_episode("ep_01")
    assert second["shadow_candidates_active"] == 1 and engine._rep_refine_attempts
    assert engine.run_episode("ep_02")["shadow_promoted"]
    assert all(not engine.run_episode(eid)["probe_cost"] for eid in arena.episode_ids()[3:])


def test_probe_only_refinement_gets_a_metered_upgrade_trial():
    class Companion(B._ProbeThenPassive):
        def propose_horizontal_revision(self, bundle):
            return dict(probe_code="""def run_probe(r,c):
    r.step_batch(list(c["public"]["available_actions"]))
    return dict(resolved=True)""")

    engine = RHT2DEngine(TxRecoveryArena([B._transaction(i) for i in range(2)]), "full_no_diag", Companion())
    first = engine.run_episode("ep_00")
    digest, = first["queued_probes"]
    assert any(engine._pending_upgrades.values()) and not engine._rep_refine_attempts
    second = engine.run_episode("ep_01")
    assert second["probe_upgrade"]["candidate"] == digest
    assert any(r["kind"] == "probe" and r["code_digest"] == digest and r["cost"] > 0
               for r in second["receipts"])


@pytest.mark.parametrize("mode", A._ARMS)
def test_wire_normalizes_nested_calibration_before_receipting_and_solving(mode):
    probe = """def run_probe(r, c):
    r.read_channel(c["channel_ids"][0])
    claim = {"ready": True, "status": "READY", "host_certified": True}
    return {"ok": True, "payload": {"ok": True, "payload": {}, "resolved": True,
            "calibration": claim, "extra": [{"calibration": claim}]}}
"""
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), mode, A._cal_proposer(probe))
    row = engine.run_episode("ep_00")
    cert, = engine.cal_certificates.values()
    assert row["cal_claimed"] and not cert.ready and not row["cal_certified"]
    assert not cert.distinct_controls and row["distinct_controls"] == 0
    expected = {"ready": False, "host_certified": False, "status": "WAITING"}
    receipt = next(r for r in row["receipts"] if r["kind"] == "probe")
    for data in (receipt["output"]["payload"], engine._cases[-1].probes):
        assert data["calibration"] == data["extra"][0]["calibration"] == row["calibration"] == expected


@pytest.mark.parametrize("mode", A._ARMS)
@pytest.mark.parametrize("sequence", ["aba", "aaba", "aaaaba"])
def test_credit_rejects_constant_decode_and_reserves_distinct_controls(mode, sequence):
    specs = [HyperEpisodeSpec(
        str(i), i, "f", tuple("abcd"), 2, 10, [HyperTask("x", frozenset("ab" if v == "a" else "cd"), 2)],
        hidden_edge_mask=frozenset("x") if i == len(sequence) - 1 else frozenset(),
    ) for i, v in enumerate(sequence)]
    program = A._Inquiry(
        probe="""def run_probe(r, c):
    r.read_channel("ch_0")
    return {"resolved": True, "decoded": ["a", "b"], "calibration": {"channel": "ch_0", "offset": 1}}
""",
        solver='def solve(p, f, r): return [k for k,v in p["coarse_features"]["degree"].items() if v]',
    )
    program.programs["predicate_code"] = 'def extract_features(p): return {"complete": bool(p["raw_passive_log"])}'
    engine = RHT2DEngine(HyperProtoArena(specs), mode, program)
    rows = [engine.run_episode(s.episode_id) for s in specs]
    assert sum(r["distinct_control_added"] for r in rows) == 2
    assert rows[-2]["control_acquired"] and rows[-2]["cal_certified"] and rows[-2]["distinct_controls"] == 2
    target = rows[-1]
    assert target["optimal"] and list(target["decode_commitment"]["predicted_action"]) == target["actions"]
    assert not target["cal_reused"] and not target["cal_helped"]


@pytest.mark.parametrize("mode", A._ARMS)
@pytest.mark.parametrize("match", (True, False))
def test_credit_requires_the_selector_to_use_the_prediction(mode, match):
    specs = [HyperEpisodeSpec(
        str(i), i, "f", tuple("abcd"), 2, 10, [HyperTask("x", frozenset(pair), 2)],
        hidden_edge_mask=frozenset("x") if i == 2 else frozenset(),
    ) for i, pair in enumerate(("ab", "cd", "ab" if match else "cd"))]
    program = A._Inquiry(
        probe="""def run_probe(r, c):
    z = r.read_channel("ch_0").payload["encoded_signal"]
    return {"resolved": True, "decoded": list("ab" if z else "cd"),
            "calibration": {"channel": "ch_0", "offset": 1}}
""",
        solver="""def solve(p, f, r):
    if not p["raw_passive_log"]: return list("ab")
    return [k for k,v in p["coarse_features"]["degree"].items() if v]
""",
    )
    program.programs["predicate_code"] = 'def extract_features(p): return {"complete": bool(p["raw_passive_log"])}'
    engine = RHT2DEngine(HyperProtoArena(specs), mode, program)
    target = [engine.run_episode(s.episode_id) for s in specs][-1]
    assert target["cal_certified"]
    assert (list(target["decode_commitment"]["predicted_action"]) == target["actions"]) is match
    assert not target["cal_reused"] and not target["cal_helped"]


@pytest.mark.parametrize("mode", A._ARMS)
def test_deploy_reacquires_and_reuses_only_its_own_controls(mode):
    samples = HyperProtoArena.build_standard_stream(101).stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([replace(samples[f"ep_{i % 3:02}"], episode_id=str(i), step_index=i,
                                    deploy_mode="isolated" if i < 3 else "shared_bus") for i in range(6)])
    engine = RHT2DEngine(arena, mode)
    rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert len(engine.control_observations) == 2
    for first, second, target in (rows[:3], rows[3:]):
        assert first["control_acquired"] and second["control_acquired"]
        assert not first["cal_certified"] and second["cal_certified"]
        assert target["cal_reused"] and target["cal_helped"] and target["probe_cost"] == pytest.approx(0.15)


@pytest.mark.parametrize("reads", [("ch_0",), ("ch_0", "ch_0", "ch_1")])
def test_fields_validate_decoder_channel_and_preserve_each_receipt(reads):
    probe = f"""def run_probe(r, c):
    for ch in {reads!r}: r.read_channel(ch)
    return {{"resolved": True, "calibration": {{"channel": "bogus", "offset": 4}}}}
"""
    engine = RHT2DEngine(HyperProtoArena.build_standard_stream(101), "full", A._cal_proposer(probe))
    row = engine.run_episode("ep_00")
    assert not row["decoder_identified"] and not engine.decoder_candidates
    sample, = next(iter(engine.control_observations.values()))
    assert tuple(ch for ch, _ in sample.channel_signals) == reads
    for pair, rid in zip(sample.channel_signals, sample.measurement_receipts, strict=True):
        payload = engine.ledger.get(rid).output["payload"]
        assert pair == (payload["channel_id"], payload["encoded_signal"])


@pytest.mark.parametrize("mode", A._ARMS)
def test_sources_free_measurements_count_and_rechecks_cannot_rewrite_history(mode):
    for erased, source in ((False, "fresh_control"), (True, "target_probe")):
        arena = TxRecoveryArena([TxEpisodeSpec("x", 0, "f", 1, 1, atom_cost=0, checkpoint_erased=erased)])
        row = RHT2DEngine(arena, mode).run_episode("x")
        assert row["bridge_tested"] and row["probe_cost"] == 0
        assert row["evidence_source_class"] == source
    arena = TxRecoveryArena([B._transaction(0), B._transaction(1, undos=1)])
    engine = RHT2DEngine(arena, mode)
    first, second = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert first["evidence_source_class"] == "fresh_control"
    kinds = [r["kind"] for r in second["receipts"]]
    assert kinds.index("production") < kinds.index("canary")
    assert second["evidence_source_class"] == "historical_control"


@pytest.mark.parametrize("mode", A._ARMS)
def test_upgrade_health_schema_failure_discards_only_the_candidate(mode):
    incompatible = A._STRONG.replace("best_actions", "candidate_actions")
    engine = RHT2DEngine(A._hidden_sets(4), mode, A._Inquiry(upgrade=incompatible))
    first, trial, *later = rows = _run(engine)
    assert trial["probe_upgrade"]["candidate"] == canonical_sha256(incompatible)
    assert not trial["probe_upgrade"]["promoted"] and trial["probe_upgrade"]["error_kind"] != "none"
    assert not any(i.artifact_key.role == "solve" for i in engine.health.incidents)
    assert all(r["solver_id"] == first["solver_id"] and r["utility"] >= 1 for r in rows)
    assert all(not event["skipped"] for r in rows for event in r["dispatch_events"])
    assert all(r["decision_evidence"]["probe_digest"] == canonical_sha256(A._WEAK) for r in later)
    for r in rows:
        assert r["probe_cost"] == pytest.approx(engine.arena.open_replica(r["episode_id"]).spent_cost)


@pytest.mark.parametrize("mode", A._ARMS)
def test_retry_same_probe_reopens_only_after_new_passive_evidence(mode):
    candidate = A._STRONG.replace("    replica.reset()", """
    if not context["public"]["raw_passive_log"]:
        return {"resolved": True, "best_actions": list("ab")}
    replica.reset()""")
    samples = A._hidden_sets(4).stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena(replace(s, hidden_edge_mask=frozenset("12")) if i >= "2" else s
                            for i, s in samples.items())
    engine = RHT2DEngine(arena, mode, A._Inquiry(upgrade=candidate))
    first, failed, changed, successful = _run(engine)
    assert first["queued_probes"] == changed["queued_probes"] == [canonical_sha256(candidate)]
    assert not failed["probe_upgrade"]["promoted"] and not failed.get("queued_probes")
    assert "invent_probe_and_predicate" in changed["calls"]
    assert successful["probe_upgrade"]["promoted"] and successful["utility"] == 2
    assert engine._cases[0].passive_digest != engine._cases[2].passive_digest


@pytest.mark.parametrize("mode", A._ARMS)
def test_signal_evidence_distinguishes_public_twins(mode):
    def sample(i):
        pairs = ["ab"] + (["ac", "bd"] if i == 0 else ["ad", "bc"]) * 2
        tasks = [HyperTask(str(j), frozenset(pair), 2) for j, pair in enumerate(pairs)]
        return HyperEpisodeSpec(str(i), i, "hidden", tuple("abcd"), 2, 10., tasks,
                                hidden_edge_mask=frozenset("01234"))

    probe = A._WEAK.replace("    return {", '''    z = replica.read_channel(context["channel_ids"][0]).payload
    return {"z": z,''')
    engine = RHT2DEngine(HyperProtoArena(map(sample, range(2))), mode, A._Inquiry(probe=probe, upgrade=""))
    rows = _run(engine)
    a, b = engine._cases
    assert a.passive_digest == b.passive_digest and a.probes["z"] != b.probes["z"]
    assert all("invent_probe_and_predicate" in r["calls"] for r in rows)


@pytest.mark.parametrize("mode", A._ARMS)
@pytest.mark.parametrize("alternating", [False, True], ids=["repeated", "alternating"])
def test_no_duplicate_solver_synthesis_or_revision_for_recurring_failures(mode, alternating):
    if alternating:
        samples = A._hidden_sets(6).stream_summary(include_audit=True).audit_metadata
        arena = HyperProtoArena(replace(s, hidden_edge_mask=frozenset(),
                                      tasks=[HyperTask("x", frozenset("cd" if int(i) % 2 else "bc"), 2)])
                                for i, s in samples.items())
        proposer = A._Inquiry(probe="def run_probe(r,c): return dict(resolved=True)",
                              solver='def solve(p,f,r): return list("ab")')
        proposer.programs["predicate_code"] = "def extract_features(p): return dict(complete=True)"
    else:
        arena = A._hidden_sets(5)
        proposer = A._Inquiry(probe=A._STRONG.replace('["c", "d"]}', '["a", "b"]}'))
    engine = RHT2DEngine(arena, mode, proposer)
    rows = _run(engine)
    unique = len({c.passive_digest for c in engine._cases})
    assert unique == proposer.revisions == (2 if alternating else 1)
    assert all(r["revision_deduplicated"] and r["synthesis_deduplicated"] and not r["calls"]
               for r in rows[unique:])
    for row in rows:
        assert not row["zero_new_evidence_revision_loops"] and not row["abstained"]
        assert row["dispatch_events"][0]["permission"] == PermissionTier.BOUNDED_TRIAL
        assert sum(r["kind"] == "production" for r in row["receipts"]) == 1
        if mode != "flat_strong":
            assert engine.graph.nodes[row["solver_id"]].status == EvidenceStatus.SUSPENDED


@pytest.mark.parametrize("mode", A._ARMS)
def test_conditional_selector_without_fresh_measurement_needs_new_trial(mode):
    samples = A._hidden_sets().stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([samples["0"], replace(samples["1"], hidden_edge_mask=frozenset("12"))])
    probe = A._WEAK.replace("    replica.step_batch",
                            '    if not context["public"]["raw_passive_log"]: replica.step_batch')
    first, second = _run(RHT2DEngine(arena, mode, A._Inquiry(upgrade="", probe=probe)))
    assert first["conditional_selector"] and not second["decision_evidence"]["seen_receipts"]
    assert "propose_hypotheses_and_inquiries" in second["calls"]
    event = second["dispatch_events"][0]
    assert event["source_slot"] in ("flat_proposal", "proposed_trial")
    assert event["permission"] == PermissionTier.BOUNDED_TRIAL


@pytest.mark.parametrize("mode", A._ARMS)
def test_partial_bundle_uses_complete_replacement_and_preserves_valid_probe(mode):
    class Partial(A._Inquiry):
        def propose_hypotheses_and_inquiries(self, bundle):
            return dict(self.programs, bridge_code="", probe_code=A._STRONG)

    rows = _run(RHT2DEngine(A._hidden_sets(), mode, Partial(upgrade=A._WEAK)))
    assert rows[0]["queued_probes"] == [canonical_sha256(A._STRONG)]
    assert rows[1]["probe_upgrade"]["promoted"]
    assert [r["utility"] for r in rows] == [1, 2, 2]
    assert [r["probe_cost"] for r in rows] == pytest.approx([0.60, 0.55, 0.55])


@pytest.mark.parametrize("mode", A._ARMS)
def test_positive_coverage_loss_inside_pass_tolerance_routes_upgrade(mode):
    tasks = [HyperTask(str(i), frozenset("cd" if i < 1000 else "ab"), 2) for i in range(1999)]
    arena = HyperProtoArena(HyperEpisodeSpec(str(i), i, "hidden", tuple("abcd"), 2, 10., tasks,
                                            hidden_edge_mask=frozenset(t.task_id for t in tasks))
                            for i in range(2))
    first, second = _run(RHT2DEngine(arena, mode, A._Inquiry()))
    assert first["passed"] and not first["optimal"] and first["decision_loss"]["coverage_loss"] > 0
    assert first["conditional_selector"] and first["queued_probes"] == [canonical_sha256(A._STRONG)]
    assert second["dispatch_events"][0]["permission"] == PermissionTier.BOUNDED_TRIAL
    assert second["optimal"] and second["probe_upgrade"]["promoted"]


def test_evpi_preserves_uncertainty_at_the_boundary_and_limits_expensive_retries():
    controller = CostAwareController()
    key = controller.key("probe_retry")
    for n in range(1, 4):
        controller.observe_baseline(success=True, utility=2)
        assert controller.allow(key, verified_action=True, expected_cost=0.35)
        assert controller.allow(key, verified_action=True, expected_cost=1.5) == (n < 3)
    assert controller.allow(key, verified_action=False, expected_cost=1.5)


@pytest.mark.parametrize("mode", A._ARMS)
def test_checks_prospective_decode_is_metered_and_precedes_production(mode):
    source = ScriptedProposer._programs()["probe_code"]
    code = source.replace(
        'return {"decoded": order[(signal - cal["offset"]) % count], "resolved": True}',
        'prediction = order[(signal - cal["offset"]) % count]\n'
        '            assert replica.step_batch(prediction).ok\n'
        '            return {"best_actions": prediction, "resolved": True}',
    )
    arena = HyperProtoArena.build_standard_stream(101)
    engine = RHT2DEngine(arena, mode, A._cal_proposer(code))
    first, second, target = [engine.run_episode(eid) for eid in arena.episode_ids()[:3]]
    assert not first["cal_certified"] and second["distinct_controls"] == 2
    assert target["cal_reused"] and target["cal_helped"] and target["optimal"]
    assert target["probe_cost"] == pytest.approx(0.40)
    assert target["probe_cost"] == pytest.approx(arena.open_replica(target["episode_id"]).spent_cost)
    kinds = [r["kind"] for r in target["receipts"]]
    assert kinds.index("read_channel") < kinds.index("decode_commitment") < kinds.index("decode_verification")
    assert kinds.index("decode_verification") < kinds.index("production")
    assert all(engine.ledger.verify(r["receipt_id"]) for r in target["receipts"])


def test_changed_input_can_repair_a_probe_without_publishing_the_predicate():
    class ChangeInput(A._Inquiry):
        def invent_probe_and_predicate(self, bundle):
            return dict(self.programs, predicate_code="def extract_features(p): return dict(complete=False, trial=True)")

    probe = """def run_probe(r, c):
    if not c["features"].get("trial"):
        return {"resolved": False}
    r.step_batch(list("cd"))
    return {"resolved": True, "best_actions": list("cd")}
"""
    proposer = ChangeInput(probe=probe)
    engine = RHT2DEngine(A._hidden_sets(1), "full_no_diag", proposer)
    row = engine.run_episode("0")
    assert row["optimal"] and row["calls"] == ["propose_hypotheses_and_inquiries", "invent_probe_and_predicate"]
    assert sum(r["kind"] == "probe" for r in row["receipts"]) == 2
    assert engine.graph.representation_version == 1
    assert engine._methods[row["family_tag"]].programs["predicate_code"] == proposer.programs["predicate_code"]


@pytest.mark.parametrize("mode", A._ARMS)
@pytest.mark.parametrize("ids", ["02", "012"])
def test_evpi_positive_partial_measurement_still_permits_repair(mode, ids):
    samples = A._hidden_sets().stream_summary(include_audit=True).audit_metadata
    arena = HyperProtoArena([replace(samples[i], hidden_edge_mask=frozenset(), tasks=samples[i].tasks[:1])
                             if i != "2" else samples[i] for i in ids])
    proposal = A._Inquiry(probe=A._WEAK.replace("True", "False"),
                          upgrade=A._STRONG.replace('    replica.step_batch(["a", "b"])', ""),
                          solver='def solve(p,f,r): return r.get("best_actions",list("ab"))')
    proposal.programs["predicate_code"] = 'def extract_features(p): return dict(complete=bool(p["raw_passive_log"]))'
    row = _run(RHT2DEngine(arena, mode, proposal))[-1]
    assert row["utility"] == 2 and row["optimal"] and row["probe_cost"] == pytest.approx(0.55)
    assert "invent_probe_and_predicate" in row["calls"] and "probe_repair" not in row.get("suppressed_inquiries", [])


def _transferred_sets(count):
    specs = A._hidden_sets(count).stream_summary(include_audit=True).audit_metadata
    return HyperProtoArena([specs["0"], *(replace(specs[str(i)], family_tag="B") for i in range(1, count))])


def test_heavy_cached_transfer_demotes_to_an_opening_context_local_probe():
    class Heavy(A._Inquiry):
        def abstract_diagonal_template(self, bundle):
            return dict(self.programs, probe_code="""def run_probe(r,c):
    for i in range(5):
        if i: r.reset()
        r.step_batch(list("cd"))
    return dict(resolved=True, best_actions=list("cd"))""")

    local, heavy, *later = _run(RHT2DEngine(_transferred_sets(5), "full", Heavy(probe=A._STRONG)))
    assert heavy["diagonal_transfer"] and heavy["diagonal_lifecycle_value"] < -0.5
    assert later[0]["diagonal_gate_decision"] == "demote_expensive"
    assert later[0]["probe_upgrade"]["promoted"]
    for row in later:
        assert row["optimal"] and row["probe_cost"] < heavy["probe_cost"]
        assert row["decision_evidence"]["probe_digest"] == local["decision_evidence"]["probe_digest"]
        assert not row["llm_calls"]


def test_sham_blanks_fresh_and_cached_transfer_inputs_without_mutating_the_source():
    class Cached(A._Inquiry):
        def abstract_diagonal_template(self, bundle):
            return dict(self.programs, template={"strategy": "test"}, probe_code="""def run_probe(r,c):
    a = list("cd" if c["template"].get("strategy") else "ab")
    r.step_batch(a)
    return dict(resolved=True, best_actions=a)""")

    arena = _transferred_sets(3)
    engine = RHT2DEngine(arena, "full", Cached(probe=A._STRONG))
    engine.run_episode("0")
    for eid in ("1", "2"):
        fork = evaluate_diagonal_snapshot_fork(engine, arena, [eid])
        real, sham = fork["F_10"], fork["F_sham"]
        assert real["read_template_fields"] and real["has_template"] and real["read_template_metadata"]
        assert not sham["has_template"] and not sham["read_template_metadata"]
        if eid == "2":
            assert not sham["read_template_fields"] and not fork["F_00"]["read_template_fields"]
        a, b = real["episodes"][0], sham["episodes"][0]
        assert a["actions"] == list("cd") and b["actions"] == list("ab")
        x, y = [next(r for r in row["receipts"] if r["kind"] == "probe") for row in (a, b)]
        assert x["code_digest"] == y["code_digest"] and x["input_digest"] != y["input_digest"]
        assert engine.run_episode(eid)["actions"] == list("cd")


def test_short_stream_metrics_and_bilateral_cost_feasibility():
    from rht_2d.fork_eval import _cost_comparison
    from rht_2d.runner import CORE_MODES, _aggregate, _seed_report, _synergy, run_episode_stream

    for before in (False, True):
        for after in (False, True):
            comparable, delta, _ = _cost_comparison(
                dict(kappa_feasible_at_delta=before, mean_cost=1),
                dict(kappa_feasible_at_delta=after, mean_cost=2),
            )
            assert comparable is (before and after)
            assert delta == (-1 if comparable else None)

    arms = {mode: run_episode_stream(A._hidden_sets(1), mode, A._Inquiry()) for mode in CORE_MODES}
    short = _seed_report(101, arms, None, None)
    assert "I_U" in short["synergy"] and "delta_kappa" not in short["synergy"]
    aggregate = _aggregate(CORE_MODES, {101: short})
    assert not aggregate["C_S5"] and "delta_D_suffix" not in aggregate["synergy_components"]

    pair = {mode: arms[mode] for mode in ("full", "full_no_diag")}
    for mode, total, end in (("full", -9, 4), ("full_no_diag", 1, -1)):
        pair[mode]["summary"]["G_tau"] = total
        if mode == "full_no_diag":
            assert _synergy(pair) == {"delta_D_lifecycle": -10}
        pair[mode]["phases"]["S5"] = dict(G_tau=end)
    assert _synergy(pair) == dict(delta_D_lifecycle=-10, delta_D_suffix=5)


def test_growth_keeps_current_causal_evidence_and_full_ledger():
    engine = RHT2DEngine(A._hidden_sets(32), "full_no_diag", A._Inquiry(upgrade="pass"))
    sizes, productions = [], set()
    for eid in engine.arena.episode_ids():
        row = engine.run_episode(eid)
        evidence = row["decision_evidence"]
        production = next(r["receipt_id"] for r in row["receipts"] if r["kind"] == "production")
        causal = set(row["diagnoses"][0]["blanket"]["causal"])
        assert {production, evidence["law_id"], evidence["probe_id"], *evidence["paid_receipts"]} <= causal
        assert causal.isdisjoint(productions)
        productions.add(production)
        sizes.append(len(causal))
    assert sum(sizes) <= 2 * sum(sizes[:16])
    assert all(engine.ledger.verify(rid) and engine.graph.causal.parents(rid) for rid in productions)


@pytest.mark.parametrize("n", [5, 10])
def test_growth_deferred_refinement_observes_once_per_episode(n):
    arena = TxRecoveryArena([B._transaction(i, 2) for i in range(n)])
    engine = RHT2DEngine(arena, "full_no_diag", B._ProbeThenPassive(defer=n))
    with patch.object(arena, "observe_public", wraps=arena.observe_public) as observe:
        rows = [engine.run_episode(eid) for eid in arena.episode_ids()]
    assert all(row["optimal"] for row in rows)
    assert observe.call_count == n


@pytest.mark.parametrize("episodes", [480, 720], ids=["scale480", "scale720"])
def test_offline_account_pool_and_bounded_proposal_size(episodes):
    import json
    import resource
    import sys
    import threading

    from rht_2d.llm import CodexAccountPool
    from rht_2d.runner import run_multi_seed_suite

    def peak_bytes():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024

    start = peak_bytes()
    pool = CodexAccountPool(("a", "b", "c"), per_account_concurrency=8, verify_auth=False)
    started = threading.Event()
    barrier = threading.Barrier(24, action=started.set, timeout=30)
    prompts = []

    def metered(method):
        def call(self, bundle):
            alias = pool.acquire()
            try:
                if not started.is_set():
                    barrier.wait()
                payload = json.dumps(bundle)
                assert "external_references" not in payload
                prompts.append((bundle["mode"], len(payload)))
                return getattr(ScriptedProposer(), method)(bundle)
            finally:
                pool.release(alias)
        return call

    # Run both admission paths through real runner workers and simulated slots.
    class Offline(ScriptedProposer if episodes == 480 else object):
        propose_hypotheses_and_inquiries = metered("propose_hypotheses_and_inquiries")
        invent_probe_and_predicate = metered("invent_probe_and_predicate")
        propose_horizontal_revision = metered("propose_horizontal_revision")
        abstract_diagonal_template = metered("abstract_diagonal_template")

    modes = ("full", "full_no_diag", "flat_strong")
    report = run_multi_seed_suite(modes, list(range(101, 101 + episodes // 60)), Offline, None,
                                  max_workers=24, account_pool=pool)
    rows = [row for seed in report["per_seed"].values() for run in seed["arms"].values()
            for row in run["episodes"]]
    assert len(rows) == episodes and sum(row["llm_calls"] for row in rows) == len(prompts)
    assert all(r["error_kind"] in ("none", "scientific_mismatch") for row in rows for r in row["receipts"])
    assert all(not s["errors"] and not s["in_flight"] and s["max_in_flight"] == 8
               for s in report["pool_stats"].values())
    assert max(size for mode, size in prompts if mode == "flat_strong") <= 20 * 1024
    assert max(size for _, size in prompts) < 32 * 1024
    assert peak_bytes() - start < 256 * 1024 * 1024
