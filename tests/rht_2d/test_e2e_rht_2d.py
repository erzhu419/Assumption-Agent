"""Paired end-to-end checks using real replicas, Python programs and production."""

from dataclasses import replace
import json
import subprocess
from unittest.mock import patch

import pytest

from rht_2d import RHT2DEngine, run_synergy_suite
from rht_2d.arenas import HyperEpisodeSpec, HyperProtoArena, HyperTask, StatefulServiceArena
from rht_2d.contracts import CounterexampleRecord, EvidenceStatus, ExecutionReceipt, KleeneValue, canonical_sha256
from rht_2d.llm import CodexCLIProposer, ScriptedProposer
from rht_2d.sandbox import ReceiptLedger, SafeCodeSandbox
from rht_2d.wormholes import DiagonalInquiryTemplate, HorizontalBridge


class PublicArena:
    """Expose only the protocol and reject scoring a candidate before committing."""

    def __init__(self, arena):
        self.episode_ids = arena.episode_ids
        self.observe_public = arena.observe_public
        self.open_replica = arena.open_replica
        self.check_bridge_probe = arena.check_bridge_probe
        self.committed = {}

        def production(episode_id, chosen_actions):
            assert episode_id not in self.committed
            outcome = arena.execute_production(episode_id, chosen_actions)
            self.committed[episode_id] = outcome
            return outcome

        def replay(episode_id, *args, **kwargs):
            assert episode_id in self.committed
            return arena.evaluate_solver_replay(episode_id, *args, **kwargs)

        self.execute_production = production
        self.evaluate_solver_replay = replay


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    directory = tmp_path_factory.mktemp("paired")
    build = HyperProtoArena.build_standard_stream
    streams = []

    def public_stream(seed):
        streams.append(PublicArena(build(seed)))
        return streams[-1]

    with patch.object(HyperProtoArena, "build_standard_stream", public_stream):
        report = run_synergy_suite(seed=42, proposer_factory=ScriptedProposer, output_dir=directory)
    return report, directory, streams


@pytest.fixture(scope="module")
def full(suite):
    return suite[0]["arms"]["full"]["episodes"]


def receipts(row, kind):
    return [r for r in row["receipts"] if r["kind"] == kind]


def test_matched_streams_costs_and_receipts(suite):
    report, directory, streams = suite
    assert set(report["arms"]) == {"full", "full_no_diag", "vertical_only", "horizontal_only",
                                   "flat_base", "flat_strong"}
    assert json.loads((directory / "summary.json").read_text())["synergy"] == report["synergy"]
    views = [streams[0].observe_public(k) for k in streams[0].episode_ids()]
    assert len(views) == 20
    for (mode, run), arena in zip(report["arms"].items(), streams, strict=True):
        assert [arena.observe_public(k) for k in arena.episode_ids()] == views
        assert [p["episodes"] for p in run["phases"].values()] == [5, 4, 3, 3, 5]
        assert json.loads((directory / mode / "summary.json").read_text())["summary"] == run["summary"]
        saved = (directory / mode / "trace.jsonl").read_text().splitlines()
        ledger = ReceiptLedger()
        for row, view, line in zip(run["episodes"], views, saved, strict=True):
            assert row["episode_id"] == view.episode_id
            assert row["llm_calls"] == len(row["calls"]) <= view.task_view.llm_call_budget
            cost = arena.open_replica(view.episode_id).spent_cost
            assert row["probe_cost"] == pytest.approx(cost)
            assert cost <= view.probe_budget
            outcome = arena.committed.get(view.episode_id)
            assert row["abstained"] == (outcome is None)
            assert row["utility"] == (outcome.utility if outcome else 0)
            assert row["G_tau"] == pytest.approx(row["utility"] - cost - row["llm_cost"])
            assert row["D_tau"] == pytest.approx(row["G_tau"] - row["baseline_payoff"])
            for data in json.loads(line)["receipts"]:
                ledger.append(ExecutionReceipt(**data))
            assert all(ledger.verify(r["sha256"]) for r in row["receipts"])
            if mode in ("flat_base", "horizontal_only"):
                assert "invent_probe_and_predicate" not in row["calls"]
                assert cost == 0
            if mode != "full":
                assert not row["diagonal_transfer"]
                assert "abstract_diagonal_template" not in row["calls"]


def test_s1_passive_recovery_calibration_and_paid_distinction(suite, full):
    arena = suite[2][0]
    a, b, hidden, x, y = full[:5]
    views = [arena.observe_public(row["episode_id"]) for row in full[:5]]
    assert views[0].coarse_features == views[1].coarse_features
    assert "invent_probe_and_predicate" in a["calls"]
    assert a["option_nvoi"] > 0 and a["baseline_action"] == []
    assert b["baseline_action"] == b["actions"] and b["baseline_payoff"] == a["utility"]
    assert receipts(a, "predicate") and receipts(a, "probe") and receipts(a, "bridge_check")
    assert a["feature_digest"] != b["feature_digest"] and a["actions"] != b["actions"]
    assert b["calibration"]["ready"]
    assert hidden["probe_cost"] == pytest.approx(0.04)
    assert views[3].coarse_features == views[4].coarse_features
    assert views[3].raw_passive_log == views[4].raw_passive_log == {}
    assert x["actions"] != y["actions"] and x["probe_cost"] > 0 and y["probe_cost"] > 0
    assert all(row["pre_regret"] > row["regret"] == 0 for row in (hidden, x, y))
    assert y["suffix"]["information_level"] == "ACTIVE_ACQUISITION"
    assert y["suffix"]["operation_slots"] == [0, 1]
    assert all(row["optimal"] for row in full[:5])


def test_s2_s3_verified_revisions_confine_negative_evidence(full):
    failed = full[5]
    assert not failed["passed"]
    assert failed["revision"]["kind"] == "conservative_lift"
    assert "propose_horizontal_revision" in failed["calls"]
    assert failed["solver_id"] in failed["counterexamples"][0]["conflict_assumptions"]
    assert all(r["passed"] for r in full[6:9])
    lifted = full[8]["solver_id"]
    assert lifted != failed["solver_id"]
    bus = full[9:12]
    assert any(row["revision"] and row["revision"]["kind"] == "bridge_exclusion" for row in bus)
    for row in bus:
        assert row["bridge_consistent"] is False and row["optimal"]
        assert any(d["classification"] == "bridge_mismatch" for d in row["diagnoses"])
        assert all(lifted not in c["conflict_assumptions"] for c in row["counterexamples"])
    evidence = {r["receipt_id"]: r for row in full for r in row["receipts"]}
    for row in (failed, *bus):
        assert row["counterexamples"] and row["diagnoses"]
        for record in row["counterexamples"]:
            witness = evidence[record["witness"]["receipt_id"]]
            assert witness["error_kind"] == "scientific_mismatch" and not witness["passed"]
            assert record["status"] == "suspended" and record["conflict_assumptions"]
            assert record["interpretation_note"] and record["scope_guard"]
        for diagnosis in row["diagnoses"]:
            assert diagnosis["minimal_repair"]
            blanket = diagnosis["blanket"]
            assert set(blanket["edit"]) <= set(blanket["verify"]) <= set(blanket["inspect"])
    assert failed["withdrawals"] and any(r["withdrawals"] for r in bus)
    for row in (failed, *bus):
        for ticket in row["withdrawals"]:
            ids = [ticket[key] for key in ("rho_prior", "rho_pres", "rho_fail", "rho_new")]
            assert len(set(ids)) == 4
            assert [evidence[i]["passed"] for i in ids] == [True, True, False, True]
            assert evidence[ticket["rho_pres"]]["kind"] == "replay"


def test_s4_limiting_case_runs_original_code_without_calls_or_probes(full):
    original = receipts(full[0], "solve")[0]["code_digest"]
    for row in full[12:15]:
        assert row["limiting_case"] and row["optimal"]
        assert row["llm_calls"] == row["probe_cost"] == 0
        assert row["amortized"] > 0
        assert original in {r["code_digest"] for r in receipts(row, "solve")}


def test_scripted_horizontal_solver_revision_preserves_passive_predicate(suite):
    rows = suite[0]["arms"]["horizontal_only"]["episodes"]
    assert any(row["revision"] and row["revision"]["kind"] == "conservative_lift" for row in rows)
    assert len({r["code_digest"] for row in rows for r in receipts(row, "predicate")}) == 1


@pytest.mark.parametrize("guard", [None, [{"field_name": "complete", "op": "==", "value": True}]])
def test_verified_lift_synthesizes_a_missing_or_ineffective_guard(guard):
    class Unguarded(ScriptedProposer):
        def propose_horizontal_revision(self, bundle):
            proposal = super().propose_horizontal_revision(bundle)
            proposal.pop("limiting_guard")
            if guard is not None:
                proposal["limiting_guard"] = guard
            return proposal

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Unguarded())
    ids = arena.episode_ids()
    first, second, failed, recovered, returned = [engine.run_episode(ids[i]) for i in (0, 1, 5, 6, 12)]
    assert first["passed"] and second["passed"] and not failed["passed"]
    assert failed["revision"]["kind"] == "conservative_lift" and failed["withdrawals"]
    replays = receipts(failed, "replay")
    assert len(replays) == 3 and all(r["passed"] for r in replays)
    assert recovered["passed"] and returned["passed"] and returned["limiting_case"]
    assert returned["llm_calls"] == returned["probe_cost"] == 0
    limiting = engine.graph.nodes[returned["solver_id"]]
    assert limiting.limiting_case_of == recovered["solver_id"]
    assert len(limiting.guard.clauses) == 1
    assert [limiting.guard.evaluate(c.features) for c in engine._cases[:3]] == [
        KleeneValue.TRUE, KleeneValue.TRUE, KleeneValue.FALSE,
    ]


def test_verified_lift_without_scalar_separator_withdraws_only_the_old_law():
    class Passive(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            proposal = super().propose_hypotheses_and_inquiries(bundle)
            proposal["predicate_code"] = '''def extract_features(public):
    events = public["raw_passive_log"]["partial_incidence_events"]
    return {"complete": True, "episode_id": public["episode_id"], "step_index": public["step_index"],
            "dependencies": {str(e["event_id"]): e["actions"] for e in events}}
'''
            return proposal

        def propose_horizontal_revision(self, bundle):
            return {"solver_code": '''def solve(public, features, probe_results):
    from itertools import combinations
    threshold = int(next(iter(public["coarse_features"]["deficit_histogram"])))
    def score(batch):
        return sum(len(set(batch).intersection(edge)) >= threshold for edge in features["dependencies"].values())
    return list(max(combinations(public["available_actions"], public["action_budget"]), key=score))
'''}

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="horizontal_only", proposer=Passive())
    ids = arena.episode_ids()
    first, failed, returned = [engine.run_episode(ids[i]) for i in (0, 5, 12)]
    assert first["passed"] and not failed["passed"]
    assert failed["revision"]["kind"] == "generalization_lift" and failed["withdrawals"]
    assert engine.graph.nodes[first["solver_id"]].status == EvidenceStatus.REFUTED_IN_SCOPE
    assert not any(n.limiting_case_of for n in engine.graph.nodes.values())
    assert returned["passed"] and returned["llm_calls"] == 0
    assert returned["solver_id"] != first["solver_id"]


def test_failed_first_trial_can_be_repaired_without_fabricating_prior_support():
    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=ScriptedProposer())
    failed, recovered = [engine.run_episode(key) for key in arena.episode_ids()[5:7]]
    assert not failed["passed"] and failed["revision"]["kind"] == "generalization_lift"
    assert [r["passed"] for r in receipts(failed, "replay")] == [True]
    assert not failed["withdrawals"] and not recovered["limiting_case"]
    assert engine.graph.nodes[failed["solver_id"]].status == EvidenceStatus.SUSPENDED
    assert recovered["passed"] and recovered["llm_calls"] == 0
    assert recovered["solver_id"] != failed["solver_id"]


def test_s5_diagonal_reuses_method_and_recalibrates(suite, full):
    report, _, streams = suite
    views = [streams[0].observe_public(row["episode_id"]) for row in full]
    first = set(views[0].available_actions)
    assert all(first.isdisjoint(v.available_actions) for v in views[15:])
    assert max(v.action_budget for v in views[15:]) > views[0].action_budget
    assert any("abstract_diagonal_template" in r["calls"] for r in full[:5])
    assert full[15]["diagonal_transfer"]
    assert "invent_probe_and_predicate" not in full[15]["calls"]
    assert full[16]["calibration"]["ready"]
    assert full[18]["optimal"] and full[18]["probe_cost"] == pytest.approx(0.04)
    phases = {m: run["phases"]["S5"] for m, run in report["arms"].items()}
    assert phases["full"]["probe_cost"] < phases["full_no_diag"]["probe_cost"]
    assert phases["full"]["llm_calls"] < phases["full_no_diag"]["llm_calls"]
    delta = phases["full_no_diag"]["cost"] - phases["full"]["cost"]
    assert report["synergy"]["delta_kappa"] == pytest.approx(delta)
    assert delta > 0 and phases["full"]["cost"] < phases["vertical_only"]["cost"]


@pytest.mark.parametrize("valid", [True, False])
def test_abstraction_without_metadata_is_attempted_once_per_representation(valid):
    class NoMetadata(ScriptedProposer):
        def abstract_diagonal_template(self, bundle):
            programs = bundle["programs"]
            if not valid:
                programs["bridge_code"] = "  "
            return programs

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=NoMetadata())
    rows = [engine.run_episode(key) for key in arena.episode_ids()[:4]]
    assert rows[0]["option_nvoi"] > 0 and rows[-1]["option_nvoi"] > 0
    assert sum(r["calls"].count("abstract_diagonal_template") for r in rows) == 1
    templates = [b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate)]
    assert len(templates) == int(valid)
    if valid:
        programs = templates[0].postcondition_contract["programs"]
        assert set(programs) == {"template", "predicate_code", "bridge_code", "probe_code"}
        assert programs["template"] == {"source_family": rows[0]["family_tag"],
                                        "strategy": "surface_independent_inquiry"}


class RevisingPredicate(ScriptedProposer):
    """Start with a strict completeness check, then supply a different feature schema."""

    def invent_probe_and_predicate(self, bundle):
        programs = super().invent_probe_and_predicate(bundle)
        programs["predicate_code"] = programs["predicate_code"].replace(
            '"relaxation": shift, "complete": len(edges) == n', '"complete": len(edges) == n and shift == 0')
        programs["probe_code"] = '''def run_probe(replica, context):
    replica.read_channel(context["channel_ids"][0])
    return {"resolved": True, "calibration": {"ready": False}}
'''
        return programs

    def abstract_diagonal_template(self, bundle):
        return bundle["programs"]

    def propose_horizontal_revision(self, bundle):
        programs = super().propose_horizontal_revision(bundle)
        for key in ("predicate_code", "probe_code"):
            programs[key] = programs[key].replace("calibration_key", "visible_rank")
        programs["solver_code"] = programs["solver_code"].replace(
            'if "relaxation" in features:', 'if features["relaxation"] >= 0:')
        return programs


def test_representation_refinement_upgrades_false_incomplete_predicate_after_paid_success():
    class Strict(RevisingPredicate):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["probe_code"] = '''def run_probe(replica, context):
    from itertools import combinations
    public = context["public"]
    rows = []
    for batch in combinations(public["available_actions"], public["action_budget"]):
        if rows:
            replica.reset()
        utility = replica.step_batch(batch).payload["utility"]
        rows.append({"actions": batch, "utility": utility})
    return {"resolved": True, "observations": rows}
'''
            return programs

        def propose_horizontal_revision(self, bundle):
            assert "refinement_reason" in bundle and "failure" not in bundle
            assert bundle["prior_passed_count"] == 1
            return super().propose_horizontal_revision(bundle)

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Strict())
    first = engine.run_episode("ep_00")
    version = engine.graph.representation_version
    with patch.object(arena, "evaluate_solver_replay", wraps=arena.evaluate_solver_replay) as replay:
        paid = engine.run_episode("ep_05")
    assert first["passed"] and paid["optimal"] and paid["probe_cost"] > 0
    assert paid["calls"] == ["propose_horizontal_revision"] and paid["revision"]["kind"] == "representation_refinement"
    assert paid["G_tau"] == pytest.approx(paid["utility"] - paid["probe_cost"] - paid["llm_cost"])
    assert not paid["counterexamples"] and not paid["withdrawals"] and not paid["diagnoses"]
    assert engine._cases[-1].features["complete"] is False and engine._cases[-1].probes["observations"]
    assert engine.graph.representation_version == version + 1
    assert [call.args[0] for call in replay.call_args_list] == ["ep_05", "ep_00", "ep_00"]
    assert all(call.args[2]["complete"] and call.args[3] == {} for call in replay.call_args_list)
    assert all(r["passed"] for r in receipts(paid, "replay"))

    cached = engine.run_episode("ep_06")
    assert cached["optimal"] and cached["probe_cost"] == cached["llm_calls"] == 0
    assert receipts(cached, "predicate")[0]["output"]["relaxation"] == 1
    assert cached["solver_id"] != paid["solver_id"]
    assert engine.graph.nodes[paid["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert any(n.limiting_case_of == cached["solver_id"] for n in engine.graph.nodes.values())


def test_lift_reextracts_committed_cases_and_transfers_only_the_upgraded_inquiry():
    arena = PublicArena(HyperProtoArena.build_standard_stream())
    proposer = RevisingPredicate()
    engine = RHT2DEngine(arena, proposer=proposer)
    ids = arena.episode_ids()
    first = engine.run_episode(ids[0])
    old = engine._methods[first["family_tag"]].predicate
    version = engine.graph.representation_version
    failed = engine.run_episode(ids[5])
    assert failed["calls"] == ["propose_horizontal_revision"]
    assert failed["revision"]["kind"] == "conservative_lift" and failed["withdrawals"]
    assert engine.graph.representation_version == version + 1
    method = engine._methods[first["family_tag"]]
    assert method.predicate is not old and method.predicate.scale_map.representation_version == version + 1
    assert method.predicate.claim.artifact_code == method.programs["predicate_code"]
    assert "relaxation" not in engine._cases[0].features
    checks = receipts(failed, "predicate")
    assert checks[0]["output"]["complete"] is False
    assert [r["episode_id"] for r in checks[1:]] == [ids[5], ids[0]]
    assert all(r["output"]["complete"] and r["code_digest"] == method.predicate.claim.artifact_digest
               for r in checks[1:])
    assert all(r["passed"] for r in receipts(failed, "replay"))
    template, = (b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate))
    inquiry = template.postcondition_contract["programs"]
    assert set(inquiry) == {"template", "probe_code", "predicate_code", "bridge_code"}
    revision = proposer.propose_horizontal_revision({})
    for key in ("predicate_code", "probe_code", "bridge_code"):
        assert inquiry[key] == method.programs[key] == revision[key]

    recovered, transferred, reused, larger, hidden, partial = [
        engine.run_episode(ids[i]) for i in (6, 15, 16, 17, 18, 19)]
    assert transferred["diagonal_transfer"] and transferred["family_tag"] != first["family_tag"]
    assert receipts(hidden, "canary") and receipts(hidden, "probe")
    assert "abstract_diagonal_template" not in hidden["calls"]
    lifted = engine.graph.nodes[recovered["solver_id"]]
    assert lifted.scale_map.predicate_ids == (method.predicate.node_id,)
    assert lifted.support.observed_categorical_values["representation"] == {method.predicate.claim.artifact_digest}
    for row in (recovered, transferred, reused, larger, partial):
        assert row["optimal"] and row["solver_id"] == lifted.node_id
        assert row["llm_calls"] == 0
    assert all(row["probe_cost"] == 0 for row in (recovered, transferred, reused, larger))
    # An incomplete transferred view always verifies on the target replica.
    assert receipts(partial, "predicate")[0]["output"]["complete"] is False
    assert partial["evidence_source_class"] == "target_probe" and partial["probe_cost"] == pytest.approx(0.20)
    assert any(isinstance(b, HorizontalBridge) and b.source_id == lifted.node_id
               and engine.graph.nodes[b.target_id].observation_map.channel_id == transferred["family_tag"]
               for b in engine.graph.bridges.values())


def test_lift_does_not_retain_a_solver_that_requires_a_removed_feature():
    class OldSchema(RevisingPredicate):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["predicate_code"] = programs["predicate_code"].replace('"dependencies"', '"old_edges"')
            programs["solver_code"] = programs["solver_code"].replace(
                'features.get("dependencies", {})', 'features["old_edges"]')
            return programs

        def propose_horizontal_revision(self, bundle):
            return {**super().propose_horizontal_revision(bundle), "probe_code": "pass"}

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=OldSchema())
    ids = arena.episode_ids()
    first = engine.run_episode(ids[0])
    original_probe = engine._methods[first["family_tag"]].programs["probe_code"]
    failed = engine.run_episode(ids[5])
    assert failed["revision"]["kind"] == "generalization_lift" and failed["withdrawals"]
    assert engine._methods[first["family_tag"]].programs["probe_code"] == original_probe
    assert [r["passed"] for r in receipts(failed, "replay")] == [True, True, False]
    returned = engine.run_episode(ids[12])
    assert returned["optimal"] and not returned["limiting_case"]
    assert returned["llm_calls"] == returned["probe_cost"] == 0


@pytest.mark.parametrize("failure", ["predicate", "retained"])
def test_failed_predicate_upgrade_preserves_method_and_template(failure):
    class InvalidRevision(RevisingPredicate):
        def propose_horizontal_revision(self, bundle):
            programs = super().propose_horizontal_revision(bundle)
            if failure == "predicate":
                programs["predicate_code"] = programs["predicate_code"].replace(
                    "if plan and k == 2", "if shift == 0: return None\n        if plan and k == 2")
            else:
                programs["solver_code"] = programs["solver_code"].replace(
                    'if features["relaxation"] >= 0:', 'if not features["relaxation"]: return []\n    if True:')
            return programs

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=InvalidRevision())
    ids = arena.episode_ids()
    first = engine.run_episode(ids[0])
    old = engine._methods[first["family_tag"]].predicate
    version = engine.graph.representation_version
    failed = engine.run_episode(ids[5])
    assert failed["revision"] is None and not failed["withdrawals"]
    assert not receipts(failed, "predicate" if failure == "predicate" else "replay")[-1]["passed"]
    assert engine.graph.representation_version == version
    assert engine._methods[first["family_tag"]].predicate is old
    template, = (b for b in engine.graph.bridges.values() if isinstance(b, DiagonalInquiryTemplate))
    assert template.postcondition_contract["programs"]["predicate_code"] == old.claim.artifact_code


def test_external_payoff_and_shapley_efficiency(suite):
    report = suite[0]
    f = {m: sum(r["G_tau"] for r in run["episodes"]) for m, run in report["arms"].items()}
    metrics = report["synergy"]
    assert report["arms"]["full"]["summary"]["optimal_rate"] >= 0.9
    assert all(p["optimal_rate"] >= 0.75 for p in report["arms"]["full"]["phases"].values())
    assert report["arms"]["horizontal_only"]["phases"]["S4"]["optimal_rate"] == 1
    assert f["full"] > max(f[m] for m in ("flat_base", "vertical_only", "horizontal_only"))
    interaction = f["full"] - f["vertical_only"] - f["horizontal_only"] + f["flat_base"]
    assert metrics["I_VH"] == pytest.approx(interaction)
    assert interaction > 0
    assert metrics["phi_V"] == pytest.approx(f["vertical_only"] - f["flat_base"] + interaction / 2)
    assert metrics["phi_V"] + metrics["phi_H"] == pytest.approx(f["full"] - f["flat_base"])
    assert metrics["delta_D"] == pytest.approx(f["full"] - f["full_no_diag"])
    assert metrics["delta_D"] > 0


def test_unaffordable_canary_does_not_refute_the_bridge():
    view = HyperEpisodeSpec("tiny", 0, "surface", tuple("abcd"), 2, 0.08,
                            [HyperTask("edge", frozenset("ad"), 2)])
    arena = PublicArena(HyperProtoArena([view]))
    engine = RHT2DEngine(arena, proposer=ScriptedProposer())
    row = engine.run_episode("tiny")
    assert row["abstained"] and not arena.committed
    assert row["bridge_consistent"] is None and not row["counterexamples"]
    assert row["probe_cost"] == 0 and row["G_tau"] == -row["llm_cost"]
    assert len(engine.credit.settlements) == 1


def test_untrusted_checker_cannot_overrule_a_negative_canary():
    class Optimist(ScriptedProposer):
        def invent_probe_and_predicate(self, aliasing_bundle):
            proposal = super().invent_probe_and_predicate(aliasing_bundle)
            proposal["bridge_code"] = "def check_bridge(replica, payload): return True"
            return proposal

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=Optimist())
    row = engine.run_episode(arena.episode_ids()[9])
    assert row["bridge_consistent"] is False and not receipts(row, "probe")
    assert row["counterexamples"][0]["witness"]["receipt_id"] == receipts(row, "canary")[0]["receipt_id"]
    assert row["diagnoses"][0]["classification"] == "bridge_mismatch"
    assert not row["withdrawals"]  # no historical support to certify preservation


def test_last_live_call_cannot_retry_or_generate_a_second_proposal():
    arena = PublicArena(HyperProtoArena.build_standard_stream())
    view = arena.observe_public(arena.episode_ids()[0])
    arena.observe_public = lambda key: replace(view, task_view=replace(view.task_view, llm_call_budget=1))
    proposer = CodexCLIProposer()
    with patch("rht_2d.llm.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "malformed")) as run:
        row = RHT2DEngine(arena, proposer=proposer).run_episode(view.episode_id)
    assert row["abstained"] and not arena.committed and not row["counterexamples"]
    assert run.call_count == proposer.call_count == row["llm_calls"] == 1
    assert run.call_args.kwargs["timeout"] == 300.0
    assert row["baseline_payoff"] == 0 and row["D_tau"] == -row["llm_cost"] < 0


@pytest.mark.parametrize("block", ["gray", "nogood", "out_of_bounds", "suspended", "refuted_in_scope"])
def test_no_budget_cannot_bypass_applicability_or_proof(block):
    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=ScriptedProposer())
    first, second = arena.episode_ids()[:2]
    node_id = engine.run_episode(first)["solver_id"]
    node = engine.graph.nodes[node_id]
    if block in ("gray", "out_of_bounds"):
        size = len(arena.observe_public(second).available_actions)
        node.support.gray_zone_bounds["num_actions"] = (size - 1, size + 1 if block == "gray" else size)
    elif block == "nogood":
        engine.graph.add_counterexample(CounterexampleRecord("block", {}, frozenset({node_id})))
    else:
        node.status = EvidenceStatus(block)
    view = arena.observe_public(second)
    arena.observe_public = lambda key: replace(view, task_view=replace(view.task_view, llm_call_budget=0))
    result = engine.run_episode(second)
    assert result["abstained"] and not result["llm_calls"] and second not in arena.committed
    assert len(engine.credit.settlements) == 2


def test_suspended_candidate_requires_budget_for_a_fresh_trial():
    arena = PublicArena(HyperProtoArena.build_standard_stream())
    proposer = ScriptedProposer()
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=proposer)
    ids = arena.episode_ids()
    with patch.object(proposer, "propose_horizontal_revision", return_value={}):
        failed = engine.run_episode(ids[5])
    old = engine.graph.nodes[failed["solver_id"]]
    assert old.status == EvidenceStatus.SUSPENDED
    view = arena.observe_public(ids[6])
    with patch.object(arena, "observe_public", return_value=replace(
            view, task_view=replace(view.task_view, llm_call_budget=0))):
        blocked = engine.run_episode(view.episode_id)
    assert blocked["abstained"] and not blocked["llm_calls"] and not receipts(blocked, "solve")
    with patch.object(proposer, "propose_hypotheses_and_inquiries", proposer.propose_horizontal_revision):
        recovered = engine.run_episode(ids[8])
    assert recovered["passed"] and recovered["llm_calls"] == 1
    assert recovered["solver_id"] != old.node_id and old.status == EvidenceStatus.SUSPENDED
    assert engine.graph.nodes[recovered["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert all(r["code_digest"] != old.claim.artifact_digest for r in receipts(recovered, "solve"))


def test_revision_and_post_suspension_receive_counterexample_behavioral_feedback():
    revisions, trials = [], []

    class RepeatDecision(ScriptedProposer):
        def propose_hypotheses_and_inquiries(self, bundle):
            if "recent_counterexample" in bundle:
                trials.append(bundle)
            return super().propose_hypotheses_and_inquiries(bundle)

        def propose_horizontal_revision(self, bundle):
            revisions.append(bundle)
            if len(revisions) == 3:
                return {"solver_code": "def solve(p, f, r): return list(reversed(p['available_actions'][:2]))"}
            return {"solver_code": bundle["failed_code"]}

    # After a successful control the same best-looking pair incurs a production penalty.
    tasks = [HyperTask(pair, frozenset(pair), 2) for pair in ("ab", "bc")]
    specs = [HyperEpisodeSpec(str(i), i, "family", tuple("abc"), 2, 2.0, tasks,
                              conflict_locks=[frozenset("ab")] if i else [],
                              deploy_mode="shared_bus" if i == 2 else "isolated")
             for i in range(7)]
    arena = PublicArena(HyperProtoArena(specs))
    engine = RHT2DEngine(arena, mode="horizontal_only", proposer=RepeatDecision())
    control, first, other, *later = [engine.run_episode(key) for key in arena.episode_ids()]
    assert control["passed"] and not first["passed"] and not other["passed"]
    assert revisions[0]["prior_passed_count"] == 1
    assert revisions[0]["counterexample_summary"] == {
        "failed_actions": ["a", "b"], "utility": -1, "max_possible_utility": 1,
        "penalty": 2, "unlocked_count": 1, "deploy_mode": "isolated",
    }
    assert revisions[0]["prior_failed_revisions"] == revisions[1]["prior_failed_revisions"] == []
    prior = [{
        "episode_id": "1", "failed_actions": ["a", "b"], "revised_actions": ["a", "b"],
        "same_decision_as_failed": True, "utility": -1, "max_possible_utility": 1,
        "penalty": 2, "error_kind": "scientific_mismatch",
    }]
    assert trials[0]["recent_counterexample"] == first["counterexamples"][0]["witness"]
    assert trials[0]["prior_failed_revisions"] == revisions[2]["prior_failed_revisions"] == prior
    assert revisions[2]["prior_passed_count"] == 0
    assert trials[1]["recent_counterexample"] == later[0]["counterexamples"][0]["witness"]
    reversed_attempt = trials[1]["prior_failed_revisions"][-1]
    assert reversed_attempt["revised_actions"] == ["b", "a"] and not reversed_attempt["same_decision_as_failed"]
    assert [r["episode_id"] for r in engine._failed_revisions["family", "isolated"]] == ["3", "4", "5", "6"]
    assert all(len(receipts(row, "replay")) == 1 and not row["withdrawals"] for row in [first, other, *later])
    assert engine.graph.nodes[first["solver_id"]].status == EvidenceStatus.SUSPENDED


def test_cached_predicate_crash_triggers_bounded_repair_and_recovers():
    broken = '''def extract_features(public):
    event, = public["raw_passive_log"]["partial_incidence_events"]
    return {"complete": True, "dependencies": {"only": event["actions"]}}
'''

    class Repair(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            if "predicate_error" in bundle:
                assert bundle["failed_predicate"] == broken
                assert bundle["predicate_error"].startswith("ValueError: too many values to unpack")
                assert bundle["features"]["num_tasks"] == 2
                return {"predicate_code": programs["predicate_code"], "solver_code": ""}
            return {**programs, "predicate_code": broken}

    specs = [HyperEpisodeSpec(f"ep_{i:02d}", i, "family", tuple("abc"), 2, 2.0,
                              [HyperTask(str(j), frozenset(pair), 2) for j in range(count)])
             for i, (pair, count) in enumerate((("ab", 1), ("ac", 2), ("bc", 2)))]
    engine = RHT2DEngine(PublicArena(HyperProtoArena(specs)), mode="full_no_diag", proposer=Repair())
    first = engine.run_episode("ep_00")
    original = engine._methods["family"]
    assert first["passed"]
    repaired = engine.run_episode("ep_01")
    assert repaired["passed"] and not repaired["abstained"]
    assert repaired["calls"] == ["invent_probe_and_predicate"]
    assert len(repaired["predicate_errors"]) == 1
    failed, retry = receipts(repaired, "predicate")
    assert failed["error_kind"] == "execution_error" and retry["passed"]
    current = engine._methods["family"]
    assert current.predicate is not original.predicate
    assert original.predicate.claim.artifact_code == original.programs["predicate_code"] == broken
    assert current.predicate.justifications == [frozenset({retry["receipt_id"]})]
    for key in ("probe_code", "bridge_code", "solver_code"):
        assert current.programs[key] == original.programs[key]
    cached = engine.run_episode("ep_02")
    assert cached["passed"] and cached["llm_calls"] == 0
    assert [r["code_digest"] for r in receipts(cached, "predicate")] == [retry["code_digest"]]


def test_cached_solver_shape_crash_falls_back_to_trial_proposal():
    pair_solver = '''def solve(public, features, probe_results):
    from collections import Counter
    pairs = Counter(tuple(edge[:2]) for edge in features["dependencies"].values())
    return list(pairs.most_common(1)[0][0])
'''

    class Repair(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            return {**super().invent_probe_and_predicate(bundle), "solver_code": pair_solver}

        def propose_hypotheses_and_inquiries(self, bundle):
            if "solver_errors" in bundle:
                assert bundle["failed_code"] == pair_solver
                assert bundle["features"]["action_budget"] == 3 and bundle["observations"] == {}
                return self._programs(revise=True)
            return super().propose_hypotheses_and_inquiries(bundle)

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Repair())
    first = engine.run_episode("ep_15")
    assert first["passed"] and len(first["actions"]) == 2
    repaired = engine.run_episode("ep_17")
    assert repaired["passed"] and not repaired["abstained"] and len(repaired["actions"]) == 3
    assert repaired["calls"] == ["propose_hypotheses_and_inquiries"]
    assert repaired["solver_errors"] == [{"law_id": first["solver_id"],
                                          "error": "Solver did not produce a legal action"}]
    assert [len(r["output"]) for r in receipts(repaired, "solve")] == [2, 3]
    law = engine.graph.nodes[repaired["solver_id"]]
    assert law.node_id != first["solver_id"] and law.status == EvidenceStatus.SUPPORTED_IN_SCOPE
    assert engine.graph.nodes[first["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    reused = engine.run_episode("ep_19")
    assert reused["passed"] and reused["llm_calls"] == 0 and reused["solver_id"] == law.node_id


def test_partial_cached_laws_survive_when_one_law_fails_solve():
    class PairsOnly(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            programs["solver_code"] = '''def solve(public, features, probe_results):
    from collections import Counter
    pairs = Counter((x, y) for x, y in features["dependencies"].values())
    return list(pairs.most_common(1)[0][0])
'''
            return programs

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=PairsOnly())
    assert engine.run_episode("ep_00")["passed"]
    assert engine.run_episode("ep_05")["revision"]["kind"] == "conservative_lift"
    # Both the preserved pair solver and the general law match this mixed-arity log.
    row = engine.run_episode("ep_13")
    assert row["passed"] and not row["abstained"] and row["llm_calls"] == 0
    failed, survived = receipts(row, "solve")
    assert failed["error_kind"] == "execution_error" and survived["passed"]
    error, = row["solver_errors"]
    assert error["error"].startswith("ValueError: too many values to unpack")
    assert engine.graph.nodes[error["law_id"]].limiting_case_of == row["solver_id"]
    assert row["regret"] == 0 and not row["counterexamples"]


def test_calibration_missing_ready_defaults_false_and_receives_passive_decision():
    empty = '''def run_probe(replica, context):
    if context["calibration"]:
        replica.read_channel(context["channel_ids"][0])
    return {"resolved": True, "calibration": {}}
'''
    fixed = '''def run_probe(replica, context):
    signal = replica.read_channel(context["channel_ids"][0]).payload["encoded_signal"]
    cal = {"signal": signal, "decision": context["passive_decision"]}
    if "signal" in context["calibration"]:
        cal["ready"] = True
    return {"resolved": True, "calibration": cal}
'''

    class Repair(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            if "failed_probe" in bundle:
                assert bundle["failed_probe"] == empty
                assert bundle["probe_error"] == (
                    "Optional calibration returned empty calibration without reading channels")
                return {"probe_code": fixed, "predicate_code": "pass", "solver_code": "pass"}
            return {**self.propose_hypotheses_and_inquiries(bundle), "probe_code": empty}

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Repair())
    first = engine.run_episode("ep_00")
    assert first["optimal"] and first["calls"].count("invent_probe_and_predicate") == 2
    noop, retry = receipts(first, "probe")
    assert noop["passed"] and noop["cost"] == 0 and noop["output"]["calibration"] == {}
    assert retry["passed"] and retry["cost"] > 0 and "ready" not in first["calibration"]
    assert retry["output"]["calibration"]["decision"] == first["baseline_action"] == []
    method = engine._methods[first["family_tag"]]
    assert method.optional_calibrations_left == 1 and method.optional_calibration_attempts == 2
    assert canonical_sha256(method.programs["predicate_code"]) == receipts(first, "predicate")[0]["code_digest"]
    assert canonical_sha256(method.programs["solver_code"]) == receipts(first, "solve")[0]["code_digest"]

    second = engine.run_episode("ep_01")
    assert second["optimal"] and second["llm_calls"] == 0 and second["calibration"]["ready"] is False
    cached, = receipts(second, "probe")
    assert cached["passed"] and cached["cost"] > 0 and cached["code_digest"] == retry["code_digest"]
    assert cached["output"]["calibration"]["decision"] == second["baseline_action"] == second["actions"]


def test_transferred_new_family_runs_optional_calibration_without_scripted_key():
    class OtherPredicate(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            for key in ("predicate_code", "probe_code"):
                programs[key] = programs[key].replace("calibration_key", "visible_rank")
            return programs

        def abstract_diagonal_template(self, bundle):
            return bundle["programs"]

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=OtherPredicate())
    engine.run_episode("ep_00")
    alpha = engine.run_episode("ep_01")
    first, second = [engine.run_episode(key) for key in ("ep_15", "ep_16")]
    assert alpha["calibration"]["ready"] and first["diagonal_transfer"]
    assert first["family_tag"] == second["family_tag"] == "fam_beta"
    assert [r["passed"] for r in receipts(first, "canary")] == [True]
    assert [r["passed"] for r in receipts(first, "bridge_check")] == [True]
    assert not receipts(second, "canary")
    for row, ready in ((first, False), (second, True)):
        assert row["optimal"] and row["llm_calls"] == 0 and row["bridge_consistent"] is True
        assert "calibration_key" not in receipts(row, "predicate")[0]["output"]
        probe, = receipts(row, "probe")
        assert probe["passed"] and probe["cost"] > 0
        assert probe["output"]["calibration"] == row["calibration"]
        assert row["calibration"]["ready"] is ready


def test_visible_channel_calibration_does_not_require_a_specific_predicate_key():
    class OtherPredicate(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().invent_probe_and_predicate(bundle)
            for key in ("predicate_code", "probe_code"):
                programs[key] = programs[key].replace("calibration_key", "visible_rank")
            return programs

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=OtherPredicate())
    first, second, hidden = [engine.run_episode(key) for key in arena.episode_ids()[:3]]
    assert first["calibration"]["ready"] is False and second["calibration"]["ready"] is True
    assert hidden["passed"] and hidden["probe_cost"] == pytest.approx(0.04)
    assert hidden["llm_calls"] == 0


def test_verified_probe_earns_diagonal_transfer_despite_one_time_build_cost():
    class Economical(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = super().propose_hypotheses_and_inquiries(bundle)
            programs["probe_code"] = '''def run_probe(replica, context):
    from itertools import combinations
    public = context["public"]
    info = {k: context[k] for k in ("bridge_consistent", "channel_ids", "probe_budget")}
    observations = []
    if context["bridge_consistent"]:
        for batch in combinations(public["available_actions"], public["action_budget"]):
            if observations:
                replica.reset()
            utility = replica.step_batch(batch).payload["utility"]
            observations.append({"actions": batch, "utility": utility})
            if utility >= max(public["coarse_features"]["degree"].values()) or len(observations) >= 3:
                break
    return {"resolved": bool(observations), "observations": observations, "calibration": info}
'''
            return programs

    tasks = [HyperTask(str(i), frozenset(pair), 2) for i, pair in enumerate(("ac", "ac", "bd", "bd"))]
    spec = HyperEpisodeSpec("hidden", 0, "family", tuple("abcd"), 2, 3.0, tasks,
                            hidden_edge_mask=frozenset(t.task_id for t in tasks))
    arena = PublicArena(HyperProtoArena([spec]))
    engine = RHT2DEngine(arena, proposer=Economical(), llm_call_cost=1.0)
    row = engine.run_episode("hidden")
    view = arena.observe_public("hidden")
    assert row["passed"] and row["baseline_payoff"] == 0 and row["G_tau"] < 0
    assert row["calibration"]["bridge_consistent"] is True
    assert row["calibration"]["channel_ids"] == list(view.context["channel_ids"])
    remaining = view.probe_budget - receipts(row, "canary")[0]["cost"]
    assert row["calibration"]["probe_budget"] == pytest.approx(remaining)
    assert row["probe_cost"] == pytest.approx(0.22)  # Canary, two batches and a reset.
    assert row["option_nvoi"] == pytest.approx(row["utility"] - row["probe_cost"])
    assert row["option_nvoi"] > 0 and "abstract_diagonal_template" in row["calls"]
    assert any(isinstance(b, DiagonalInquiryTemplate) for b in engine.graph.bridges.values())


def test_probe_context_normalizes_rivals_and_preflight_catches_bad_probe_at_zero_cost():
    invalid = "def run_probe(r, c): return getattr(r, 'remaining_budget')"
    nested = "def helper():\n    def run_probe(r, c): return r.reset()"
    fixed = '''def run_probe(replica, context):
    assert context["rivals"] == [] and context["suffix"] == []
    assert context["calibration"] == {} and context["template"] == {}
    batch = context["public"]["available_actions"][:2]
    result = replica.step_batch(batch)
    return {"resolved": result.ok, "observations": [{"actions": batch, "utility": result.payload["utility"]}]}
'''
    repairs = []

    class Repair(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            if "failed_probe" in bundle:
                repairs.append((bundle["failed_probe"], bundle["probe_error"]))
                return {"probe_code": nested if len(repairs) == 1 else fixed}
            return {**self.propose_hypotheses_and_inquiries(bundle), "probe_code": invalid, "template": None}

    specs = [HyperEpisodeSpec(str(i), i, "family", tuple("abc"), 2, 2.0,
                              [HyperTask("edge", frozenset("ab"), 2)],
                              hidden_edge_mask=frozenset({"edge"}) if i else frozenset())
             for i in range(3)]
    arena = PublicArena(HyperProtoArena(specs))
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Repair())
    assert engine.run_episode("0")["passed"]  # Establish bridge trust on a visible control.
    with patch.object(engine.sandbox, "execute", wraps=engine.sandbox.execute) as execute:
        rejected = engine.run_episode("1")
    assert all(call.args[1] != "run_probe" for call in execute.call_args_list)
    assert rejected["abstained"] and "1" not in arena.committed
    assert rejected["probe_cost"] == 0.0 and arena.open_replica("1").inspect_state()["history"] == []
    assert repairs == [(invalid, "ValueError: Disallowed name: getattr")]
    assert rejected["calls"] == ["invent_probe_and_predicate"]
    assert [r["error_kind"] for r in receipts(rejected, "probe")] == ["execution_error", "schema_error"]
    assert all(engine.ledger.verify(r["sha256"]) for r in receipts(rejected, "probe"))
    cached = engine._methods["family"]
    assert "probe_code" not in cached.programs and cached.failed_probe_code == nested
    repaired = engine.run_episode("2")
    assert repairs[1] == (nested, rejected["probe_errors"][1])
    assert "top-level def run_probe" in repairs[1][1]
    assert repaired["passed"] and repaired["probe_cost"] == pytest.approx(0.06)
    assert engine._methods["family"].failed_probe_code == ""


def test_sandbox_reports_offending_disallowed_name():
    with pytest.raises(ValueError, match="Disallowed name: getattr"):
        SafeCodeSandbox.validate("def run_probe(r, c): return getattr(r, 'remaining_budget')")
    sandbox = SafeCodeSandbox()
    receipt, _ = sandbox.execute("def extract_features(view): return eval('1')", "extract_features", {})
    assert not receipt.passed and sandbox.last_error == "ValueError: Disallowed name: eval"


@pytest.mark.parametrize(("failure", "message"), [
    ("getattr(replica, 'remaining_budget')", "ValueError: Disallowed name: getattr"),
    ("context['missing']", "KeyError: 'missing'"),
])
def test_delayed_probe_error_repairs_only_the_probe_and_reuses_it(failure, message):
    broken = f"def run_probe(replica, context): return {failure}"
    fixed = '''def run_probe(replica, context):
    from itertools import combinations
    public = context["public"]
    observations = []
    for batch in combinations(public["available_actions"], public["action_budget"]):
        if observations:
            replica.reset()
        if replica.remaining_budget <= 0.07:
            break
        result = replica.step_batch(batch)
        observations.append({"actions": batch, "utility": result.payload["utility"]})
    return {"resolved": True, "observations": observations, "best_actions": None, "calibration": {}}
'''

    class Repair(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            if "failed_probe" in bundle:
                assert bundle["failed_probe"] == broken and bundle["probe_error"] == message
                return {"probe_code": fixed}
            return {**self.propose_hypotheses_and_inquiries(bundle), "probe_code": broken}

    specs = [HyperEpisodeSpec(str(i), i, "family", tuple("abc"), 2, 2.0,
                              [HyperTask("edge", frozenset(pair), 2)],
                              hidden_edge_mask=frozenset({"edge"}) if i else frozenset())
             for i, pair in enumerate(("ab", "ac", "bc"))]
    arena = PublicArena(HyperProtoArena(specs))
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Repair())
    first, repaired, cached = [engine.run_episode(key) for key in arena.episode_ids()]
    assert first["passed"] and not receipts(first, "probe")
    assert repaired["passed"] and repaired["calls"] == ["invent_probe_and_predicate"]
    failed, retry = receipts(repaired, "probe")
    assert failed["error_kind"] == "execution_error" and retry["passed"]
    assert repaired["probe_errors"] == [message]
    assert repaired["probe_cost"] == pytest.approx(arena.open_replica("1").spent_cost)
    assert engine._methods["family"].programs["probe_code"] == fixed
    assert engine.sandbox.last_error == ""
    assert cached["passed"] and cached["llm_calls"] == 0
    assert [r["code_digest"] for r in receipts(cached, "probe")] == [retry["code_digest"]]


def test_exhausted_repair_budget_preserves_passive_method_without_rerunning_bad_probe():
    class BrokenCalibration(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            proposal = super().invent_probe_and_predicate(bundle)
            if "probe_error" in bundle:
                assert bundle["probe_error"] == "ValueError: Disallowed name: getattr"
                assert bundle["failed_probe"] == "def run_probe(r, c): return getattr(r, 'remaining_budget')"
            else:
                proposal["probe_code"] = "def run_probe(r, c): return getattr(r, 'remaining_budget')"
            return proposal

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=BrokenCalibration())
    ids = arena.episode_ids()
    for key, budget in zip(ids[:2], (1, 0)):
        view = arena.observe_public(key)
        limited = replace(view, task_view=replace(view.task_view, llm_call_budget=budget))
        with patch.object(arena, "observe_public", return_value=limited):
            row = engine.run_episode(key)
        assert row["passed"] and row["llm_calls"] == budget
        assert len(receipts(row, "probe")) == (1 if key == ids[0] else 0)
        assert "probe_code" not in engine._methods[view.family_tag].programs
    repaired = engine.run_episode(ids[3])
    assert repaired["passed"] and repaired["calls"] == ["invent_probe_and_predicate"]
    assert [r["passed"] for r in receipts(repaired, "probe")] == [True]


@pytest.mark.parametrize(("budget", "attempts"), [(0.13, 1), (1.0, 2)])
def test_failing_probe_retry_is_bounded_by_remaining_replica_budget(budget, attempts):
    class BadReading(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            proposal = self.propose_hypotheses_and_inquiries(bundle)
            key = "other" if "failed_probe" in bundle else "missing"
            proposal["probe_code"] = f'''def run_probe(replica, context):
    channel = context["public"]["context"]["channel_ids"][0]
    return replica.read_channel(channel).payload["{key}"]
'''
            return proposal

    spec = HyperEpisodeSpec("probe", 0, "family", tuple("abc"), 2, budget,
                            [HyperTask("edge", frozenset("ac"), 2)], hidden_edge_mask=frozenset({"edge"}))
    arena = PublicArena(HyperProtoArena([spec]))
    engine = RHT2DEngine(arena, proposer=BadReading())
    row = engine.run_episode("probe")
    assert row["abstained"] and not arena.committed and not row["counterexamples"]
    assert len(receipts(row, "probe")) == row["calls"].count("invent_probe_and_predicate") == attempts
    assert row["probe_cost"] == pytest.approx(0.09 + attempts * 0.04)
    cached = engine._methods["family"]
    assert "probe_code" not in cached.programs
    assert canonical_sha256(cached.failed_probe_code) == receipts(row, "probe")[-1]["code_digest"]
    assert cached.probe_error == row["probe_errors"][-1]


@pytest.mark.parametrize(("budget", "attempts", "edge"), [(0.49, 1, "bd"), (0.50, 2, "bd"), (0.50, 2, "ab")])
def test_probe_retry_passes_prior_observations_and_avoids_duplicate_batches(budget, attempts, edge):
    first = [{"actions": list(pair), "utility": float(pair == edge)} for pair in ("ab", "ac", "ad", "bc")]
    retries = []

    class ContinueSearch(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = self.propose_hypotheses_and_inquiries(bundle)
            retry = "failed_probe" in bundle
            if retry:
                retries.append(bundle.get("prior_observations"))
            programs["probe_code"] = f'''def run_probe(replica, context):
    from itertools import combinations
    prior = context.get("prior_observations", [])
    seen = {{tuple(row["actions"]) for row in prior}}
    observations = []
    for batch in combinations(context["public"]["available_actions"], 2):
        if batch in seen:
            continue
        if prior or observations:
            replica.reset()
        utility = replica.step_batch(batch).payload["utility"]
        observations.append({{"actions": batch, "utility": utility}})
        if len(observations) == {1 if retry else 4}:
            break
    return {{"resolved": utility > 0, "observations": observations, "prior": prior}}
'''
            return programs

    # Canary, four batches and three resets leave 0.13 or 0.14.
    spec = HyperEpisodeSpec("hidden", 0, "family", tuple("abcd"), 2, budget,
                            [HyperTask("edge", frozenset(edge), 2)], hidden_edge_mask=frozenset({"edge"}))
    arena = PublicArena(HyperProtoArena([spec]))
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=ContinueSearch())
    row = engine.run_episode("hidden")
    probes = receipts(row, "probe")
    assert len(probes) == row["calls"].count("invent_probe_and_predicate") == attempts
    assert all(engine.ledger.verify(r["sha256"]) for r in probes)
    assert probes[0]["output"]["observations"] == first
    history = arena.open_replica("hidden").inspect_state()["history"]
    batches = [entry["args"] for entry in history if entry["method"] == "step_batch"]
    assert batches == [item["actions"] for item in first] + ([["b", "d"]] if attempts == 2 else [])
    assert row["probe_cost"] == pytest.approx(0.36 if attempts == 1 else 0.43)
    if attempts == 2:
        assert retries == [first] and probes[1]["output"]["prior"] == first
        assert engine._cases[-1].probes["observations"] == first + probes[1]["output"]["observations"]
        assert row["optimal"] and row["actions"] == list(edge)
    else:
        assert not retries and row["abstained"] and not arena.committed


class InconclusiveProbe(ScriptedProposer):
    def invent_probe_and_predicate(self, bundle):
        programs = super().invent_probe_and_predicate(bundle)
        programs["predicate_code"] = '''def extract_features(public):
    events = public["raw_passive_log"].get("partial_incidence_events", [])
    return {"complete": False, "dependencies": {str(e["event_id"]): e["actions"] for e in events}}
'''
        programs["probe_code"] = '''def run_probe(replica, context):
    return {"resolved": False, "observations": []}
'''
        return programs


def test_probe_failure_falls_back_to_passive_when_visible_log_exists():
    for arena_type in (HyperProtoArena, StatefulServiceArena):
        arena = PublicArena(arena_type.build_standard_stream())
        engine = RHT2DEngine(arena, mode="full", proposer=InconclusiveProbe())
        row = engine.run_episode("ep_00")
        assert receipts(row, "predicate")[0]["output"]["complete"] is False
        assert row["probe_fallback"] == "No distinguishing experiment proposed"
        assert not row["abstained"] and row["passed"] and row["utility"] > 0
        assert receipts(row, "solve")[0]["output"] == row["actions"]
        assert engine._cases[-1].probes == {}


def test_probe_failure_still_abstains_on_hidden_log():
    for arena_type in (HyperProtoArena, StatefulServiceArena):
        arena = PublicArena(arena_type.build_standard_stream())
        assert arena.observe_public("ep_02").raw_passive_log == {}
        row = RHT2DEngine(arena, mode="full", proposer=InconclusiveProbe()).run_episode("ep_02")
        assert row["abstained"] and row["reason"] == "No distinguishing experiment proposed"
        assert "probe_fallback" not in row
        assert not receipts(row, "solve") and not arena.committed


@pytest.mark.parametrize(("edge", "report", "exhausted"), [
    ("ac", True, False), ("ac", False, False), ("ac", True, True), ("bc", True, False),
])
def test_unresolved_final_probe_requires_a_measured_positive_batch(edge, report, exhausted):
    class Cautious(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            programs = self.propose_hypotheses_and_inquiries(bundle)
            if "failed_probe" not in bundle and not exhausted:
                programs["probe_code"] = 'def run_probe(r, c): return {"resolved": False, "observations": []}'
            else:
                programs["probe_code"] = f'''def run_probe(replica, context):
    actions = context["public"]["available_actions"][::2]
    measured = replica.step_batch(actions)
    row = {{"actions": actions, "utility": measured.payload["utility"]}}
    return {{"resolved": False, "budget_exhausted": {exhausted}, "best_actions": actions,
            "observations": [row] if {report} else []}}
'''
            return programs

    spec = HyperEpisodeSpec("hidden", 0, "surface", tuple("abc"), 2, 2.0,
                            [HyperTask("edge", frozenset(edge), 2)], hidden_edge_mask=frozenset({"edge"}))
    arena = PublicArena(HyperProtoArena([spec]))
    engine = RHT2DEngine(arena, mode="full_no_diag", proposer=Cautious())
    row = engine.run_episode("hidden")
    probes = receipts(row, "probe")
    assert len(probes) == row["calls"].count("invent_probe_and_predicate") == (1 if exhausted else 2)
    assert probes[-1]["output"]["resolved"] is False
    assert row["probe_cost"] == pytest.approx(0.09 + 0.06)
    if edge == "ac":
        assert row["optimal"] and row["actions"] == ["a", "c"]
        assert engine._cases[-1].probes["observations"] == [{"actions": ["a", "c"], "utility": 1.0}]
        if not report:
            assert probes[-1]["output"]["observations"] == []
    else:
        assert row["abstained"] and row["reason"] == "Unresolved after bounded inquiry"
        assert not arena.committed


def test_new_representation_can_commit_its_own_law_with_last_proposal():
    class PerFamily(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            proposal = self.propose_hypotheses_and_inquiries(bundle)
            proposal["predicate_code"] += "# " + bundle["public"]["family_tag"]
            return proposal

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=PerFamily())
    ids = arena.episode_ids()
    alpha = engine.run_episode(ids[0])
    view = arena.observe_public(ids[15])
    with patch.object(arena, "observe_public", return_value=replace(
            view, task_view=replace(view.task_view, llm_call_budget=1))):
        beta = engine.run_episode(view.episode_id)
    assert alpha["passed"] and beta["passed"] and beta["llm_calls"] == 1
    assert beta["solver_id"] != alpha["solver_id"] and "blocked" not in beta
    assert engine.graph.nodes[beta["solver_id"]].status == EvidenceStatus.SUPPORTED_IN_SCOPE
    reused = engine.run_episode(ids[16])
    assert reused["passed"] and reused["solver_id"] == beta["solver_id"]
    assert reused["llm_calls"] == reused["probe_cost"] == 0


def test_incomplete_passive_bridge_revision_and_scoped_hedge_reuse():
    class Cautious(ScriptedProposer):
        def invent_probe_and_predicate(self, bundle):
            proposal = super().invent_probe_and_predicate(bundle)
            proposal["predicate_code"] = proposal["predicate_code"].replace(
                "len(edges) == n", "len(edges) == n and shift == 0")
            return proposal

    arena = PublicArena(HyperProtoArena.build_standard_stream())
    engine = RHT2DEngine(arena, proposer=Cautious())
    ids = arena.episode_ids()
    assert engine.run_episode(ids[0])["passed"]
    first, reused = [engine.run_episode(key) for key in ids[9:11]]
    for row in (first, reused):
        assert receipts(row, "predicate")[0]["output"]["complete"] is False
        assert row["bridge_consistent"] is False and not receipts(row, "probe")
        assert row["passed"]
    assert first["calls"] == ["propose_horizontal_revision"] and receipts(first, "canary")
    assert reused["solver_id"] == first["solver_id"]
    assert reused["probe_cost"] == reused["llm_calls"] == 0
    assert not receipts(reused, "canary") and not reused["withdrawals"]
    assert reused["counterexamples"] == first["counterexamples"]
    ticket = engine.graph.withdrawals[first["withdrawals"][0]["ticket_id"]]
    engine.graph.withdraw_counterexample(first["counterexamples"][0]["ce_id"], ticket)
    assert receipts(engine.run_episode(ids[11]), "canary")
    assert engine.run_episode(ids[12])["bridge_consistent"] is True


def test_bridge_mismatch_without_passive_structure_still_abstains():
    spec = HyperEpisodeSpec("empty", 0, "bus", tuple("abc"), 2, 2.0,
                            [HyperTask("edge", frozenset("ab"), 2)],
                            conflict_locks=[frozenset("ac")], deploy_mode="shared_bus",
                            hidden_edge_mask=frozenset({"edge"}))
    arena = PublicArena(HyperProtoArena([spec]))
    row = RHT2DEngine(arena).run_episode("empty")
    assert row["bridge_consistent"] is False and row["abstained"] and not arena.committed
    assert "propose_horizontal_revision" not in row["calls"] and not receipts(row, "probe")
