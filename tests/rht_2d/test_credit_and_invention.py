"""Behavioral tests for RHT-2D Subpackage B. No live model or arena required."""

import ast
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from itertools import product
import json
import math
import subprocess
from unittest.mock import patch

import pytest

from rht_2d.contracts import (
    EpisodeOutcome, EpisodePublicView, ExecutionReceipt, KleeneValue, PermissionTier,
    ProbeResult, SupportEnvelope, TaskView,
)
from rht_2d.credit import (
    AssetLedgerEntry, CreditLedger2D, DiagnosticProbe, InquiryOptionRecord,
    classify_horizontal_failure, compute_distinguish_cost_delta, compute_dual_axis_synergy,
    compute_synergy_metrics, evaluate_option_nvoi, external_advantage, external_window_payoff,
    grouped_counterfactual_shapley, her_relabel_record, nogood_pruning_dividend,
    select_diagnostic_probe_by_voi,
)
from rht_2d.invention import (
    ArbitrationDecision, ArbitrationOption, DistinguishingSuffixCompiler, InformationLevel,
    arbitrate, compute_decision_regret, compute_minimax_decision_regret,
    compute_predicate_mdl_delta, compute_randomized_decision_regret,
)
from rht_2d.llm import CodexCLIProposer, ScriptedProposer


def receipt(kind="lemma"):
    return ExecutionReceipt(
        "verify", "replay", "episode", "input", "code", True, 7.0, 0.1,
        {"verified": True, "kind": kind, "claim": {"id": "A"}},
    )


@pytest.mark.parametrize("baseline_risk, expected", [(0, -2), (0.1, 8)])
def test_falsification_credit_comes_only_from_frozen_baseline(baseline_risk, expected):
    ledger = CreditLedger2D()
    baseline = external_window_payoff([0], [0], [baseline_risk * 100])
    ledger.freeze_baseline("decision", baseline)
    with pytest.raises(ValueError):
        ledger.freeze_baseline("decision", -100)  # Rejected candidate cannot become the baseline.
    actual = external_window_payoff([0], [1 + 1], [0])
    entry = ledger.settle_window(
        "decision", actual, action="propose_and_check", regime="A",
        detector_id="falsifier", detector_diagnostic_score=1,
    )
    assert entry.advantage == external_advantage(actual, baseline) == expected
    assert ledger.score_action("propose_and_check", "A", beta=0) == expected
    assert ledger.detector_score("falsifier", "A") == 1
    assert ledger.detector_score("falsifier", "B") is None
    for invalid in ("decision", "not_frozen"):
        with pytest.raises(ValueError):
            ledger.settle_window(invalid, 100, action="duplicate", regime="A")
    assert ledger.settlements == (entry,)


def test_discounted_window_and_alignment():
    payoff = external_window_payoff([5, 9], [1, 2], [1, 1], gamma=0.5, lambda_c=2, lambda_r=3)
    assert payoff == (5 - 2 - 3) + 0.5 * (9 - 4 - 3)
    with pytest.raises(ValueError):
        external_window_payoff([1, 2], [1], [0, 0])


@pytest.mark.parametrize("reward, cost, gain", [(1, 0.1, 0.3), (2, 0.2, 0.6)])
def test_complementary_xor_option_and_local_credit(reward, cost, gain):
    # Choose the most likely Y in each observation cell of the four equiprobable worlds.
    def value(coalition):
        cells = defaultdict(Counter)
        for r, y in product((0, 1), repeat=2):
            readings = {"q1": r, "q2": r ^ y}
            cells[tuple(readings[q] for q in sorted(coalition))][y] += 1
        return reward * sum(max(counts.values()) for counts in cells.values()) / 4

    pre = value(set())
    for q in ("q1", "q2"):
        assert evaluate_option_nvoi(pre, value({q}), [cost]) == pytest.approx(-cost)
    option = InquiryOptionRecord("xor", pre, value({"q1", "q2"}), (cost, cost))
    assert option.nvoi == pytest.approx(gain)
    assert option.q_value(1) - pre == pytest.approx(gain)
    assert option.q_value(0.5, [0, 1]) == pytest.approx(-cost + 0.5 * (1 - cost) + 0.25 * reward)
    split = grouped_counterfactual_shapley(
        {"q1": ["first"], "q2": ["second"]}, lambda s: value(s) - cost * len(s),
    )
    assert split == pytest.approx({"first": gain / 2, "second": gain / 2})


def test_shapley_clones_cannot_inflate_source_share():
    calls = Counter()

    def game(groups):
        calls[groups] += 1
        return 7 + int(bool(groups & {"A", "B"}))

    original = grouped_counterfactual_shapley({"A": ["A"], "B": ["B"]}, game)
    assert original == {"A": 0.5, "B": 0.5}
    calls.clear()
    cloned = grouped_counterfactual_shapley({"A": ["A1", "A2"], "B": ["B"]}, game)
    assert cloned == {"A1": 0.25, "A2": 0.25, "B": 0.5}
    assert cloned["A1"] + cloned["A2"] == original["A"]
    assert len(calls) == 4 and set(calls.values()) == {1}
    with pytest.raises(ValueError):
        grouped_counterfactual_shapley({"A": ["same"], "B": ["same"]}, game)


def test_eight_group_shapley_with_complementarity_and_dummy_players():
    groups = {g: [g] for g in "ABCDEFGH"}

    def game(coalition):
        return 6 * ({"A", "B", "C"} <= coalition) - 1 * ("B" in coalition)

    values = grouped_counterfactual_shapley(groups, game)
    assert values == pytest.approx(dict(zip("ABCDEFGH", (2, 1, 2, 0, 0, 0, 0, 0))))


def test_repair_voi_ranks_joint_fault_diagnosis_by_net_value():
    a, b = frozenset("A"), frozenset("B")
    belief = {a: 0.2, b: 0.3, a | b: 0.5}
    probes = [
        DiagnosticProbe("A only", 0.5, {s: "A" in s for s in belief}),
        DiagnosticProbe("joint", 1, {s: s for s in belief}),
        DiagnosticProbe("expensive", 6, {s: s for s in belief}),
    ]
    # A repair succeeds only when it targets precisely the actual set of faults.
    ranking = select_diagnostic_probe_by_voi(belief, probes, lambda p: 10 * max(p.values()))
    assert ranking == [("joint", 4), ("A only", 2.5), ("expensive", -1)]


def test_repair_voi_uses_posterior_likelihoods():
    likelihood = {"A": {0: 0.9, 1: 0.1}, "B": {0: 0.1, 1: 0.9}}
    probe = DiagnosticProbe("noisy", 0.1, likelihood)
    belief = {"A": 0.5, "B": 0.5}
    ranking = select_diagnostic_probe_by_voi(belief, [probe], lambda p: max(p.values()), lambda_c=2)
    assert ranking[0][1] == pytest.approx(0.9 - 0.5 - 0.2)
    with pytest.raises(ValueError):
        select_diagnostic_probe_by_voi({"A": 1, "B": 1}, [probe], lambda p: max(p.values()))


def test_asset_discount_and_nogood_dividend_use_baseline_opportunities():
    ledger = CreditLedger2D(gamma=0.5, lambda_c=2)
    asset = AssetLedgerEntry("nogood", build_step=2, build_cost=3)
    ledger.assets[asset.asset_id] = asset
    for copies in (1, 100):
        # The no-Nogood policy verifies the highest-ranked candidate once.
        verification_costs = [2.0] * copies
        baseline = sum(verification_costs[:1])
        assert nogood_pruning_dividend(baseline, 0, 0) == 2
    assert nogood_pruning_dividend(2, 0.5, 3) == -1.5
    with pytest.raises(ValueError):
        nogood_pruning_dividend(2, -100, 0)
    asset.record_use(3, delta_utility=1, delta_cost=2, maintenance_cost=1)
    asset.record_use(6, delta_utility=4)
    assert ledger.asset_value("nogood", 2) == -3
    assert ledger.asset_value("nogood", 5) == -3 + 0.5 * (1 + 2 * 2 - 1)
    assert ledger.asset_value("nogood") == -1 + 0.5**4 * 4
    with pytest.raises(ValueError):
        asset.record_use(3, delta_cost=2)


def test_horizontal_blame_respects_support_bridge_and_vertical_collision():
    envelope = SupportEnvelope()
    envelope.record_positive({"size": 4}, "ok")
    envelope.record_negative({"size": 8}, "bad")
    supported = envelope.classify({"size": 4})
    assert classify_horizontal_failure(supported) == "mechanism_failure"
    assert classify_horizontal_failure(supported, kq_collision=True) == "kq_in_support_collision"
    assert classify_horizontal_failure(supported, bridge_ok=False) == "bridge_mismatch"
    assert classify_horizontal_failure(supported, bridge_ok=KleeneValue.FALSE) == "bridge_mismatch"
    with pytest.raises(ValueError):
        classify_horizontal_failure(supported, bridge_ok=KleeneValue.UNKNOWN)
    assert classify_horizontal_failure(envelope.classify({"size": 8})) == "guard_overreach"
    gray = envelope.classify({"size": 6})
    assert classify_horizontal_failure(gray, bridge_ok=False) == "gray_zone_routing_violation"


def test_verified_her_never_pays_external_utility():
    for kind in ("lemma", "necessary_condition", "subscope"):
        proof = receipt(kind)
        relabeled = her_relabel_record(kind, proof)
        assert relabeled["external_utility"] == 0
        assert relabeled["receipt_id"] == proof.receipt_id
        assert relabeled["claim"] == {"id": "A"}
    with pytest.raises(ValueError):
        her_relabel_record("original_goal", receipt("original_goal"))
    with pytest.raises(ValueError):
        her_relabel_record("lemma", replace(receipt(), passed=False))
    with pytest.raises(ValueError):
        her_relabel_record("lemma", receipt("subscope"))
    with pytest.raises(ValueError):
        her_relabel_record("lemma", replace(receipt(), output=False))


def test_regime_clock_permanent_facts_and_family_prior():
    ledger = CreditLedger2D(gamma=0.5, policy_decay=0.8)
    proof = receipt()
    ledger.record_fact(proof)
    proof.output["claim"].clear()
    ledger.facts[0].output.clear()

    def observe(i, regime, value):
        ledger.freeze_baseline(str(i), 0)
        return ledger.settle_window(str(i), value, action="probe", family="joint", regime=regime)

    first = observe(0, "A", 4)
    score = ledger.score_action("probe", "A")
    for i in range(1, 1001):
        observe(i, "B", -8)
    assert ledger.policy_weight(first, "A") == 1
    assert ledger.policy_weight(first, "B") == 0
    assert ledger.score_action("probe", "A") == score
    assert ledger.score_action("invented", "A", family="joint", beta=0) == 4
    assert ledger.score_action("invented", "A", family="other", beta=0) == 0
    assert ledger.score_action("invented", "A", family="joint", beta=1) > 4
    observe(1001, "A", 1)
    assert ledger.policy_weight(first, "A") == 0.8
    assert ledger.score_action("probe", "A", beta=0) == pytest.approx((0.8 * 4 + 1) / 1.8)
    assert ledger.facts[0].output["claim"] == {"id": "A"}


def test_policy_kernel_discounts_in_the_source_context():
    ledger = CreditLedger2D(policy_decay=0.5, context_similarity=lambda now, old: 1 if now == old else 0.2)
    for window in ("a1", "a2"):
        ledger.freeze_baseline(window, 0)
        ledger.settle_window(window, 10, regime="A", action="test")
    assert ledger.policy_weight(ledger.settlements[0], "B") == 0.2 * 0.5


def test_synergy_efficiency_diagonal_and_infinite_cost_transitions():
    scores = compute_dual_axis_synergy(0, 3, 1, 10, 8)
    assert scores == {"I_VH": 6, "phi_V": 6, "phi_H": 4, "Delta_D": 2}
    other = compute_dual_axis_synergy(4, 8, 10, 5)
    assert other["phi_V"] + other["phi_H"] == 5 - 4
    assert "Delta_D" not in other
    summary = compute_synergy_metrics(0, 3, 1, 10, 8, kappa_before=math.inf, kappa_after=4)
    assert summary["became_distinguishable"] and summary["delta_kappa"] == math.inf
    assert compute_distinguish_cost_delta(math.inf, math.inf)["delta_kappa"] == 0
    assert compute_distinguish_cost_delta(5, 2)["delta_kappa"] == 3
    assert compute_distinguish_cost_delta(2, math.inf)["became_indistinguishable"]


RIVALS = {"world1": {"ab": 2, "ac": 0}, "world2": {"ab": 0, "ac": 2}}


def test_unresolved_theories_with_common_optimum_skip_inquiry():
    theories = {"low": {"safe": 2, "other": 1}, "high": {"safe": 5, "other": 4}}
    assert compute_minimax_decision_regret(theories) == (0, "safe")
    assert compute_randomized_decision_regret(theories) == (0, {"safe": 1})
    decision = arbitrate(theories, [ArbitrationOption("costly_probe", q_ext=1000)])
    assert isinstance(decision, ArbitrationDecision)
    assert decision.action == "safe" and decision.regret == 0
    assert "costly_probe" not in decision.admissible
    denied = ArbitrationOption("safe", kind="execute", rooted=False)
    assert arbitrate(theories, [denied]).action == "Abstain"


def test_pure_and_randomized_minimax_regret():
    assert compute_minimax_decision_regret(RIVALS) == (2, "ab")
    assert compute_randomized_decision_regret(RIVALS) == (1, {"ab": 0.5, "ac": 0.5})
    asymmetric = {"a": {"x": 2, "y": 0}, "b": {"x": 0, "y": 1}}
    assert compute_decision_regret(asymmetric, ["x", "y"], lambda r, a: asymmetric[r][a]) == (1, "x")
    rho, policy = compute_randomized_decision_regret(asymmetric)
    assert rho == pytest.approx(2 / 3)
    assert policy == pytest.approx({"x": 2 / 3, "y": 1 / 3})
    with pytest.raises(ValueError):
        compute_minimax_decision_regret({"a": {"x": 1}, "b": {"y": 2}})


def test_arbitration_invents_when_probes_cannot_help_and_stops_safely():
    assert arbitrate(RIVALS).action == "InventProbe"
    blind = ArbitrationOption("same_reading", separates_rivals=False, q_ext=100)
    assert arbitrate(RIVALS, [blind]).action == "InventProbe"
    assert arbitrate(RIVALS, budget=0).action == "Abstain"
    assert arbitrate(RIVALS, [blind], allow_invention=False).action == "Abstain"
    assert arbitrate(RIVALS, tau_regret=2).action == "ab"
    invent = ArbitrationOption("InventPredicate", "invention", q_ext=3, cost=2)
    assert arbitrate(RIVALS, [blind, invent], budget=2).action == "InventPredicate"
    assert arbitrate(RIVALS, [invent], budget=1).action == "Abstain"
    assert arbitrate(RIVALS, [replace(invent, safe=False)]).action == "Abstain"
    assert arbitrate(RIVALS, [ArbitrationOption("bad_bargain", q_ext=-1)]).action == "Abstain"


def test_arbitration_filters_permissions_before_single_economic_score():
    joint = ArbitrationOption("joint", q_ext=3, explore=2, delta_l_model=1, cost=2)
    unsafe = ArbitrationOption("invalid", q_ext=1000)
    options = [
        joint, ArbitrationOption("other", q_ext=4), replace(unsafe, rooted=False),
        replace(unsafe, name="over_budget", cost=3),
        replace(unsafe, name="lost_history", preserves_history=False),
        replace(unsafe, name="no_permission", required_permission=PermissionTier.VALIDATED_PRUNING),
        ArbitrationOption("InventProbe", "invention", q_ext=1000),
    ]
    decision = arbitrate(RIVALS, options, budget=2, beta_t=2, lambda_m=0.5)
    assert decision.scores == {"joint": 3 + 2 * 2 - 0.5, "other": 4, "Abstain": 0}
    assert decision.action == "joint"
    collision = classify_horizontal_failure("IN_SUPPORT", kq_collision=True)
    patch_rule = ArbitrationOption("add_exception", "revision", q_ext=20)
    assert arbitrate(RIVALS, [patch_rule], horizontal_failure=collision).action == "InventProbe"
    assert arbitrate(RIVALS, [patch_rule, joint], horizontal_failure=collision).action == "joint"


def replay(history, steps):
    """Only an ordered unlock and read on one copy expose the hidden bit."""
    history["executed"] = list(steps)
    if steps == ("broken",):
        return ProbeResult(False, 0.1, {"bit": history["hidden"]}, "measurement fault")
    unlocked = False
    bit = 0
    for step in steps:
        if step == "unlock":
            unlocked = True
        if step == "read" and unlocked:
            bit = history["hidden"]
    return ProbeResult(True, 0.2 * len(steps), {"bit": bit})


TRACE = ("noise", "unlock", "broken", "read", "irrelevant")


def test_suffix_minimization_recovery_mdl_and_template():
    left = {"hidden": 0, "raw": {"signal": 0}}
    right = {"hidden": 1, "raw": {"signal": 1}}
    compiler = DistinguishingSuffixCompiler(replay, passive_view=lambda h: 0, raw_view=lambda h: h["raw"])
    assert compiler.minimize_suffix(left, right, TRACE) == ("unlock", "read")
    delta = compute_predicate_mdl_delta(3, 2, 1, 10)
    assert delta == -4
    result = compiler.compile(left, right, TRACE, predicate=lambda x: {"bit": x["signal"]}, mdl_delta=delta)
    assert result.suffix == ("unlock", "read")
    assert result.level == InformationLevel.INFO_RECOVERY and result.promote
    assert result.predicate(right) == result.probe(right) == {"bit": 1}
    assert "executed" not in left and "executed" not in right
    assert result.template["operation_slots"] == [0, 1]
    assert result.template["requires_bridge_check"]
    with pytest.raises(ValueError):
        compiler.compile(left, right, ("read", "unlock"))
    with pytest.raises(ValueError):
        compiler.compile(left, right, ("broken",))


def test_reorganization_without_compression_is_not_promoted():
    compiler = DistinguishingSuffixCompiler(replay, passive_view=lambda h: h["visible"])
    delta = compute_predicate_mdl_delta(1, 4, 0, 4)
    result = compiler.compile(
        {"hidden": 0, "visible": 2}, {"hidden": 1, "visible": 3}, TRACE,
        predicate=lambda x: {"bit": x % 2}, mdl_delta=delta,
    )
    assert result.level == InformationLevel.REORGANIZATION
    assert result.predicate({"visible": 5}) == {"bit": 1}
    assert delta == 1 and not result.promote


def test_identical_predecision_inputs_force_paid_active_acquisition():
    compiler = DistinguishingSuffixCompiler(replay, passive_view=lambda h: {}, raw_view=lambda h: h["raw"])
    left, right = ({"hidden": bit, "raw": {"signal": 0}} for bit in (0, 1))
    result = compiler.compile(
        left, right, TRACE, predicate=lambda x: pytest.fail("identical inputs cannot predict different outcomes"),
        mdl_delta=-100,
    )
    assert result.level == InformationLevel.ACTIVE_ACQUISITION
    assert result.predicate is None and not result.promote
    assert result.probe_cost == pytest.approx(0.4)
    assert result.probe(left) != result.probe(right)
    missing_log = compiler.compile(left, {"hidden": 1}, TRACE, predicate=lambda raw: {"bit": raw["signal"]})
    assert missing_log.level == InformationLevel.ACTIVE_ACQUISITION


def test_predictor_must_also_match_validation_histories():
    compiler = DistinguishingSuffixCompiler(replay, passive_view=lambda h: h["visible"])
    result = compiler.compile(
        {"hidden": 0, "visible": 0}, {"hidden": 1, "visible": 1}, TRACE,
        predicate=lambda x: {"bit": x % 2}, mdl_delta=-1,
        validation_histories=[{"hidden": 1, "visible": 2}],
    )
    assert result.level == InformationLevel.ACTIVE_ACQUISITION and result.predicate is None


def scripted_functions(proposal):
    """Execute only trusted offline templates, each in an independent namespace."""
    functions = {}
    for key, name in (
        ("predicate_code", "extract_features"), ("probe_code", "run_probe"),
        ("solver_code", "solve"), ("bridge_code", "check_bridge"),
    ):
        tree = ast.parse(proposal[key])
        namespace = {}
        exec(compile(tree, "<scripted>", "exec"), namespace)
        functions[name] = namespace[name]
    return functions


def public_view(actions, log, k=2):
    view = EpisodePublicView(
        episode_id="e", step_index=0, family_tag="anonymous",
        context={"batch_cost": 0.5}, coarse_features={}, raw_passive_log=log,
        available_actions=tuple(actions), action_budget=k, probe_budget=1.0,
        task_view=TaskView("unlock", "count", 0.0, action_budget=k, probe_budget=1.0),
    )
    return asdict(view)


@pytest.mark.parametrize("n, k", [(5, 2), (9, 3), (17, 2)])
def test_scripted_programs_generalize_to_renamed_graphs(n, k):
    actions = [f"自由-{n * 23 - i}" for i in range(n)]
    target = actions[1:k] + [actions[-1]]
    log = {
        "events": [{"task": "ticket", "action": a} for a in target],
        "dependencies": {"competing": actions[:k], **{str(i): target for i in range(n)}},
    }
    public = public_view(actions, log, k)
    proposer = ScriptedProposer()
    proposal = proposer.propose_hypotheses_and_inquiries(public)
    assert proposal == proposer.propose_hypotheses_and_inquiries(public)
    functions = scripted_functions(proposal)
    features = functions["extract_features"](public)
    assert features["cooccurrence"][target[0]][target[-1]] == n + 1
    plan = functions["run_probe"](public, features)
    assert len(plan) == 2 and plan[0] == target
    assert functions["solve"](public, features, {}) == target
    check = functions["check_bridge"]
    assert check({"actions": target, "utility": n + 1}, {"actions": target, "utility": n + 1})
    measured = ProbeResult(True, 0.5, {"actions": target, "utility": n + 1})
    deployed = EpisodeOutcome("e", tuple(target), n + 1, n + 1, True, True)
    assert check(asdict(measured), asdict(deployed))
    assert not check(asdict(replace(measured, ok=False)), asdict(deployed))
    assert not check({"actions": target, "utility": 1}, {"actions": [], "utility": 1})
    assert not check(1, 0) and not check({}, {}) and not check(True, 1)


def test_compiler_synthesizes_from_scripted_features_without_revealing_hidden_state():
    def history(edges):
        log = {"dependencies": {str(i): list(edge) for i, edge in enumerate(edges)}}
        return {"truth": edges, "public": public_view("abcd", log)}

    def run(h, suffix):
        count = sum(set(edge).issubset(suffix) for edge in h["truth"])
        return ProbeResult(True, 0.5, {"unlocked": count})

    def synthesize(bundle):
        assert bundle["information_level"] == "INFO_RECOVERY"
        assert len(bundle["examples"]) == 2
        assert all("truth" not in item["input"] for item in bundle["examples"])
        x, y = bundle["suffix"]
        proposal = ScriptedProposer().invent_probe_and_predicate(bundle)
        extract = scripted_functions(proposal)["extract_features"]

        def predict(public):
            pairs = extract(public)["cooccurrence"]
            return {"unlocked": pairs.get(x, {}).get(y, 0)}

        return predict

    compiler = DistinguishingSuffixCompiler(
        run, passive_view=lambda h: h["public"]["coarse_features"], raw_view=lambda h: h["public"],
    )
    held_out = history(["ab", "ad", "cd"])
    result = compiler.compile(
        history(["ab", "ab", "cd", "cd"]), history(["ac", "ac", "bd", "bd"]), ("a", "b"),
        synthesize_predicate=synthesize, validation_histories=[held_out], mdl_delta=-1,
    )
    assert result.level == InformationLevel.INFO_RECOVERY and result.promote
    assert result.predicate(held_out) == result.probe(held_out) == {"unlocked": 1}


def test_scripted_combinations_resolve_real_aliasing_on_reset_replicas():
    class Replica:
        spent_cost = 0.0
        resets = 0

        def __init__(self, dependencies):
            self.dependencies = dependencies

        @property
        def remaining_budget(self):
            return 1 - self.spent_cost

        def reset(self):
            self.resets += 1

        def step_batch(self, batch):
            self.spent_cost += 0.5
            unlocked = sum(set(edge).issubset(batch) for edge in self.dependencies)
            return ProbeResult(True, 0.5, {"unlocked": unlocked})

    public = public_view("abcd", {})
    functions = scripted_functions(ScriptedProposer().invent_probe_and_predicate(public))
    features = functions["extract_features"](public)
    for edges, best in [(("ab", "ab", "cd", "cd"), "ab"), (("ac", "ac", "bd", "bd"), "ac")]:
        replica = Replica(edges)
        data = functions["run_probe"](public, features, replica)
        assert data["cost"] == public["probe_budget"] and replica.resets == 2
        assert functions["solve"](public, features, data) == list(best)


def test_horizontal_revision_and_diagonal_template_preserve_conjunctions():
    public = public_view("abcd", {"dependencies": {"t1": ["a", "b"], "t2": ["a", "b"], "t3": ["c", "d"]}})
    evidence = {
        "thresholds": {"t1": 1, "t2": 1, "t3": 1},
        "conflicts": [["a", "c"], ["a", "d"]],
    }
    proposer = ScriptedProposer()
    revision = proposer.propose_horizontal_revision(evidence)
    transfer = proposer.abstract_diagonal_template({"history": evidence})
    assert transfer["template"]["steps"]
    for proposal in (revision, transfer):
        functions = scripted_functions(proposal)
        features = functions["extract_features"](public)
        assert functions["solve"](public, features, {}) == ["a", "b"]
        assert functions["solve"](public, features, evidence) == ["b", "c"]


def test_cli_extracts_raw_and_fenced_json_preserving_python_strings():
    expected = {"code": 'def f():\n    return {"odd": "}```"}', "claims": [{"id": "p"}]}
    raw = json.dumps(expected)
    for text in (raw, "Here is the proposal.\n```json\n" + raw + "\n```\nDone.", "Result\n" + raw):
        assert CodexCLIProposer.extract_json_object(text) == expected
    for invalid in ("", "{} {}", '[{"nested": 1}]', '{"broken": {"nested": 1}', '{"x": NaN}'):
        with pytest.raises(ValueError):
            CodexCLIProposer.extract_json_object(invalid)


def test_cli_retries_bad_json_once_and_accounts_for_both_attempts():
    proposer = CodexCLIProposer(timeout_sec=8, cost_per_token=0.01)
    results = [
        subprocess.CompletedProcess([], 0, stdout="malformed"),
        subprocess.CompletedProcess([], 0, stdout='```json\n{"hypotheses": []}\n```'),
    ]
    with patch("rht_2d.llm.subprocess.run", side_effect=results) as run:
        assert proposer.propose_hypotheses_and_inquiries({"symbols": ["λ"]}) == {"hypotheses": []}
    assert run.call_count == proposer.call_count == 2
    first, last = proposer.call_ledger
    assert not first.ok and first.error and first.parsed_json is None
    assert last.ok and last.parsed_json == {"hypotheses": []}
    for response, call in zip(proposer.call_ledger, run.call_args_list):
        assert call.args[0] == [
            "/home/erzhu419/.local/bin/codex", "exec", "--sandbox", "read-only",
            "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="medium"', "-",
        ]
        assert call.kwargs["timeout"] == 8 and "λ" in call.kwargs["input"]
        assert response.prompt_chars == len(call.kwargs["input"])
        assert response.completion_chars == len(response.text)
        assert response.model == "gpt-6.3-astra" and response.effort == "medium"
        assert response.latency_sec >= 0 and response.est_cost > 0
    assert proposer.total_cost == pytest.approx(proposer.estimated_tokens * 0.01)


def test_cli_stops_after_second_malformed_object():
    proposer = CodexCLIProposer()
    with patch("rht_2d.llm.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="[]")):
        with pytest.raises(RuntimeError, match="malformed JSON"):
            proposer.invent_probe_and_predicate({})
    assert proposer.call_count == 2 and not any(r.ok for r in proposer.call_ledger)


def test_cli_accounts_for_timeout_and_process_failure_without_json_retry():
    proposer = CodexCLIProposer(model="configured", effort="high", timeout_sec=3)
    with patch("rht_2d.llm.subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 3, output=b"partial")):
        with pytest.raises(RuntimeError, match="timeout"):
            proposer.propose_horizontal_revision({})
    assert proposer.call_count == 1 and proposer.call_ledger[0].text == "partial"
    failed = subprocess.CompletedProcess([], 1, stdout="{}", stderr="unavailable")
    with patch("rht_2d.llm.subprocess.run", return_value=failed):
        with pytest.raises(RuntimeError, match="unavailable"):
            proposer.abstract_diagonal_template({})
    assert proposer.call_count == 2
    assert all(r.model == "configured" and r.effort == "high" and not r.ok for r in proposer.call_ledger)
