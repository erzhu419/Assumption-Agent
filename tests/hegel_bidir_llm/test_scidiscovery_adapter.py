"""CPU regression tests for continual equation discovery on the staged stream."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegel_bidir_llm import sci_runner
from hegel_bidir_llm.adapters import scidiscovery_data, scidiscovery_eval
from hegel_bidir_llm.adapters.scidiscovery_adapter import SciDiscoveryAdapter
from hegel_bidir_llm.adapters.scidiscovery_data import (
    DEFAULT_SCI_STREAM_16, Problem, build_probe, build_train_summary, load_problem, load_tasks,
    train_stats,
)
from hegel_bidir_llm.adapters.scidiscovery_eval import (
    MAX_AST_NODES, _edge_checks, analyze_expression, compile_expression, fit_and_evaluate,
    fit_classical_sparse_baseline,
)
from hegel_bidir_llm.core.controller import ARMS, MAX_PROMPT_CHARS, ContinualController
from hegel_bidir_llm.core.negative_tree import NegativeTree
from hegel_bidir_llm.core.prior_bridge import PriorBridge
from hegel_bidir_llm.core.types import CandidateArtifact, EvalFeedback

DATA = ROOT / "workflow/06_routeA_scidiscovery/data"
FORBIDDEN = re.compile(
    r"test_id|test_ood|bactgrow|hahn1|oscillator|predprey|shearflow|chwirut|enso|"
    r"nelson|vdp|barmag|bacres|glider|stressstrain", re.IGNORECASE,
)


@pytest.fixture(scope="module")
def tasks():
    return load_tasks(DATA)


def test_real_stream_order_splits_and_probes(tasks):
    assert len(tasks) == len(DEFAULT_SCI_STREAM_16) == 16
    assert [t.task_id for t in tasks] == [
        "P01", "P05", "P09", "P13", "P02", "P06", "P10", "P14",
        "P03", "P07", "P11", "P15", "P04", "P08", "P12", "P16",
    ]
    assert {t.family for t in tasks[:4]} == {"llmsr", "ode", "nist"}
    for half in (tasks[:8], tasks[8:]):
        assert Counter(t.family for t in half) == {"llmsr": 2, "ode": 4, "nist": 2}
    for task, other in zip(tasks, load_tasks(DATA), strict=True):
        p, q = (t.metadata["problem"] for t in (task, other))
        assert p.problem_id == task.task_id
        assert task.code == other.code and len(task.code) <= 850
        assert f"problem_id={task.task_id} n_vars={p.n_vars} n_train={len(p.y_train)}" in task.code
        assert not FORBIDDEN.search(task.code)
        assert task.metadata["internal_name"] not in task.code
        assert task.metadata["data_sha256"] == other.metadata["data_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", task.metadata["data_sha256"])
        assert set(p.indices) == {"train", "val", "test_id", "test_ood"}
        indices = np.concatenate(list(p.indices.values()))
        assert len(np.unique(indices)) == len(indices)
        for split in p.indices:
            np.testing.assert_array_equal(p.indices[split], q.indices[split])
            for prefix in ("X_", "y_"):
                np.testing.assert_array_equal(getattr(p, prefix + split), getattr(q, prefix + split))
        assert p.X_probe.shape == (96, p.n_vars)
        np.testing.assert_array_equal(p.X_probe, q.X_probe)
        np.testing.assert_array_equal(p.X_probe, build_probe(p.X_train))
        stats = task.metadata["train_stats"]
        assert not FORBIDDEN.search(json.dumps(stats))
        assert "val" not in task.code and "val" not in json.dumps(stats)
        assert stats["nonlinear_residual"] is bool(stats["ols_train_nrmse"] > 0.35)
        np.testing.assert_array_equal(stats["x_has_nonpos"], (p.X_train <= 0).any(axis=0))
        np.testing.assert_array_equal(stats["x_has_neg"], (p.X_train < 0).any(axis=0))

    # Freeze a few row IDs per split strategy to catch drift in the RNG or distance ordering.
    for task, expected in zip(tasks[:4], ([6089, 6798, 1951], [253, 357, 130],
                                           [26, 33, 371], [81, 8, 62]), strict=True):
        np.testing.assert_array_equal(task.metadata["problem"].indices["train"][:3], expected)
    flat = load_problem(DATA / "external_real_science", "P13")
    np.testing.assert_array_equal(flat.X_train, tasks[3].metadata["problem"].X_train)


def test_order_modes_permute_whole_stream_before_slicing(tasks):
    original = [t.task_id for t in tasks]
    assert [t.task_id for t in load_tasks(DATA, 5, order_mode="reversed")] == original[::-1][:5]
    assert [t.task_id for t in load_tasks(DATA, order_mode="original", order_seed=42)] == original
    shuffled = load_tasks(DATA, order_mode="shuffled", order_seed=42)
    order = [t.task_id for t in shuffled]
    assert sorted(order) == sorted(original) and order != original
    assert [t.task_id for t in load_tasks(DATA, 7, order_mode="shuffled", order_seed=42)] == order[:7]
    assert [t.task_id for t in load_tasks(DATA, order_mode="shuffled", order_seed=43)] != order
    for start in range(0, 16, 4):
        assert Counter(t.family for t in shuffled[start:start+4]) == {"llmsr": 1, "ode": 2, "nist": 1}
    assert {t.task_id: t.code for t in shuffled} == {t.task_id: t.code for t in tasks}
    assert [t.metadata["phase"] for t in shuffled] == ["Early"] * 8 + ["Late"] * 8
    with pytest.raises(ValueError, match="order_mode"):
        load_tasks(DATA, order_mode="invalid")


def test_summary_and_training_features_ignore_all_other_splits(tasks):
    for task in tasks:
        p = task.metadata["problem"]
        altered = replace(p, y_val=-p.y_val, y_test_id=-p.y_test_id, y_test_ood=-p.y_test_ood,
                          X_val=-p.X_val, X_test_id=-p.X_test_id, X_test_ood=-p.X_test_ood)
        assert build_train_summary(altered) == task.code
        assert train_stats(altered) == task.metadata["train_stats"]


@pytest.mark.parametrize("arm", ARMS)
def test_all_rendered_prompts_are_anonymous_and_fit_the_shared_budget(tasks, arm):
    adapter = SciDiscoveryAdapter()
    prompts = []

    def generate(prompt, seed):
        prompts.append(prompt)
        code = "x0 ^ 2" if seed % 100_000 <= 2 else "x0"
        return f"```expr\n{code}\n```", 5, False, 0.0

    controller = ContinualController(adapter, arm, generate, turns=6,
                                     render_prompt=lambda text: f"<user>{text}</user>")
    learned = set()
    for i, task in enumerate(tasks, 1):
        prompts.clear()
        rows = controller.run_task(task, i)
        assert len(rows) == len(prompts) == 6
        for prompt, row in zip(prompts, rows, strict=True):
            assert len(prompt) == row.prompt_chars <= MAX_PROMPT_CHARS == 4200
            assert task.code in prompt and adapter.build_rules_block(task) in prompt
            assert ("Output ONLY one fenced code block containing the expression, "
                    "with zero prose or step-by-step explanation.") in prompt
            assert f"```\n{adapter.one_shot_example}\n```" in prompt
            assert not FORBIDDEN.search(prompt + row.error_message)
            assert bool(row.retrieved_principles) == ARMS[arm].priors
        assert rows[2].aufhebung_triggered == ARMS[arm].priors
        if controller.negative:
            learned.update(n.pattern_kind for n in controller.negative.nodes.values())
            assert not FORBIDDEN.search(json.dumps(controller.negative.snapshot()))
    if controller.negative:
        assert "pure_linear_on_nonlinear" in learned


def test_principle_weights_remain_soft_after_repeated_failures():
    cards = SciDiscoveryAdapter().get_principles()
    assert 18 <= len(cards) <= 20
    assert [c.principle_id for c in cards] == [f"S{i:02}" for i in range(1, len(cards) + 1)]
    assert not FORBIDDEN.search(json.dumps([asdict(c) for c in cards]))
    bridge = PriorBridge(cards)
    for gap in ("syntax", "domain", "extrapolation", "periodic", "saturation",
                "interaction", "parsimony", "general"):
        assert len({c.principle_id for c in cards if gap in c.trigger_classes}) >= 4
        assert all(gap in c.trigger_classes for c in bridge.retrieve(gap, k=4))
    for _ in range(10):
        bridge.update(["S02"], 0.0)
    card = bridge.cards["S02"]
    assert (card.alpha, card.beta, card.uses) == (1.0, 11.0, 10)
    assert card in bridge.retrieve("domain", k=10)
    assert cards[1].beta == 1.0


@pytest.mark.parametrize("raw", [
    "```expr\nx0\n```", "```python\nreturn x0\n```", "```text\ny = x0\n```",
    "```\nx0\n```", "y = x0", "expr: x0",
])
def test_extract_expression(raw):
    assert SciDiscoveryAdapter().extract_code(raw) == ("x0", None)


@pytest.mark.parametrize("raw", [
    "", "Try an exponential", "```python\n", "```expr\ny = x0", "```\n\n```",
    "```js\nx0\n```", "```\nx0\n```\n```\nx1\n```",
    "```text\nthis is prose\n```", "expr: prose", "y = x0 # extra commentary",
])
def test_reject_ambiguous_or_incomplete_output(raw):
    code, error = SciDiscoveryAdapter().extract_code(raw)
    assert code is None and error


@pytest.mark.parametrize("code", [
    "x0 ^ 2", "x0 +", "0x1f", "x0.real", "x0[0]", "import math", "foo(x0)",
    "x99", "c10", "x0 // 3", "+".join(["x0"] * 50), pytest.param("9" * 1000, id="oversized-integer"),
])
def test_invalid_ast_is_rejected_with_and_without_lint(tasks, code):
    task = tasks[0]
    assert SciDiscoveryAdapter().generic_lint(code, task)
    feedback, _ = fit_and_evaluate(code, task.metadata["problem"])
    assert not feedback.passed and not FORBIDDEN.search(feedback.error_message)
    expected = "oob_variable_or_param" if code in ("x99", "c10") else "invalid_syntax_or_operator"
    assert feedback.failure_class == expected


def test_static_features_and_domain_aware_lint(tasks):
    adapter = SciDiscoveryAdapter()
    features = analyze_expression("c0 + c2 * sin(x0 * x1) / (1 + abs(x0))", 2)
    assert features["n_params"] == 2 and features["param_names"] == ["c0", "c2"]
    assert 0 < features["ast_nodes"] <= MAX_AST_NODES == 80
    assert features["has_cross_term"] and features["has_trig"] and features["has_div"]
    assert not features["is_pure_poly"]
    assert analyze_expression("exp(x0**2)", 1)["exp_high_degree"]
    assert analyze_expression("x0*x1**3", 2)["max_poly_degree"] == 4
    assert adapter.generic_lint("c0*c1*x0", tasks[0])
    for expr in ("log(x0)", "sqrt(x0)"):
        assert not adapter.generic_lint(expr, tasks[0])
        assert adapter.generic_lint(expr, tasks[4])
    assert not adapter.generic_lint("log(abs(x0) + 1e-6) + sqrt(abs(x0))", tasks[4])


def test_invalid_identifiers_cannot_be_echoed_into_future_prompts(tasks):
    adapter = SciDiscoveryAdapter()
    expr = "test_ood(x0)"
    feedback = adapter.evaluate(expr, tasks[0], "example")
    rule = adapter.extract_failure_rule(expr, feedback, tasks[0])
    assert not feedback.passed
    assert not FORBIDDEN.search(feedback.error_message)
    assert not FORBIDDEN.search(" ".join(adapter.generic_lint(expr, tasks[0])))
    if rule is not None:
        assert not FORBIDDEN.search(rule.signature + rule.fix_hint)


@pytest.mark.parametrize("expr", ["x0 ^ 2", "test_ood(x0)", "log(x0)"])
def test_lint_skips_learn_only_the_reported_pattern(tasks, expr):
    adapter = SciDiscoveryAdapter()
    task = tasks[4]
    message = adapter.generic_lint(expr, task)[0]
    kind = message.split(":", 1)[0]
    feedback = EvalFeedback(False, f"lint/{kind}", message, message, lint_skipped=True)
    rule = adapter.extract_failure_rule(expr, feedback, task)
    assert rule.failure_class == rule.pattern_kind == kind
    assert not FORBIDDEN.search(json.dumps(asdict(rule)))
    assert adapter.prescreen_with_t_minus(expr, [rule], task)


@pytest.mark.parametrize(("term", "signature"), [
    ("sqrt(-1)", "unguarded_sqrt_negative"),
    ("log(-1)", "unguarded_log_nonpositive"),
    ("(-1)**0.5", "fractional_power_negative"),
    ("exp(1000)", "unguarded_exp_overflow"),
])
def test_unrelated_domain_failure_does_not_teach_denominator_rule(tasks, term, signature):
    adapter = SciDiscoveryAdapter()
    expr = f"{term} + x0 / (10 + x0)"
    assert analyze_expression(expr, 1)["has_unguarded_denom"]
    feedback = adapter.evaluate(expr, tasks[0], "domain")
    assert feedback.failure_class == "domain_nan_or_inf"
    assert feedback.normalized_signature == signature
    rule = adapter.extract_failure_rule(expr, feedback, tasks[0])
    assert rule is None or rule.pattern_kind != "unguarded_rational_denom"


@pytest.mark.parametrize("failure", ["extrapolation_blowup", "domain_nan_or_inf"])
def test_signed_denominator_rule_transfers_to_late_task(tasks, failure):
    adapter = SciDiscoveryAdapter()
    source, target = tasks[2], tasks[9]
    assert source.task_id == "P09" and target.metadata["phase"] == "Late"
    expr = "c0 + c1*x0 / (1.0 + c2*x1)"
    assert not adapter.generic_lint(expr, source)
    signature = "unguarded_div_zero" if failure == "domain_nan_or_inf" else failure
    feedback = EvalFeedback(False, failure, normalized_signature=signature)
    rule = adapter.extract_failure_rule(expr, feedback, source)
    assert rule.pattern_kind == "unguarded_rational_denom"
    assert source.task_id not in json.dumps(asdict(rule))
    assert not FORBIDDEN.search(json.dumps(asdict(rule)))
    for candidate in (expr, "x0/(abs(x0) + x1)", "x0/(1 + x1**3)", "1/abs(x0/x1)"):
        assert analyze_expression(candidate, 2)["has_unguarded_denom"]
        assert adapter.prescreen_with_t_minus(candidate, [rule], target)
    for guard in ("abs(c2*x1)", "(c2*x1)**2", "x1**4", "x1**+2", "exp(x1)", "cosh(x1)", "c2"):
        candidate = f"c0 + c1*x0 / (1.0 + {guard})"
        assert not analyze_expression(candidate, 2)["has_unguarded_denom"]
        assert not adapter.prescreen_with_t_minus(candidate, [rule], target)


@pytest.mark.parametrize(("source", "expr", "kind", "safe"), [
    (0, "x0 ^ 2", "caret_power", "x0 ** 2"),
    (0, "ln(x0)", "disallowed_name", "log(abs(x0) + 1e-6)"),
    (0, "x99", "oob_var", "x0"),
    (4, "log(x0)", "unguarded_log_nonpos", "log(abs(x0) + 1e-6)"),
    (4, "sqrt(x0)", "unguarded_sqrt_neg", "sqrt(abs(x0))"),
    (4, "1/0", "unguarded_div_zero_risk", "1/(1+x0**2)"),
    (4, "exp(1e6*x0**2)", "exp_high_degree_arg", "exp(x0)"),
    (0, "c0*c1", "redundant_const_product", "c0"),
])
def test_reusable_failure_rules_follow_the_new_training_domain(tasks, source, expr, kind, safe):
    adapter = SciDiscoveryAdapter()
    tree = NegativeTree()
    feedback = adapter.evaluate(expr, tasks[source], f"job{source}")
    node = adapter.extract_failure_rule(expr, feedback, tasks[source])
    assert node.pattern_kind == kind
    assert tasks[source].task_id not in node.rule_id + node.signature
    tree.record_failure(node, source + 1)
    assert tree.prescreen(adapter, expr, tasks[10])[0][0].rule_id == node.rule_id
    assert not tree.prescreen(adapter, safe, tasks[10])
    if kind in {"unguarded_log_nonpos", "unguarded_sqrt_neg"}:
        assert not tree.prescreen(adapter, expr, tasks[9])


def _problem(law):
    train = np.linspace(-1, 1, 101)[:, None]
    val = np.linspace(-0.99, 0.99, 80)[:, None]
    outer = np.linspace(1.1, 1.3, 30)[:, None]
    return Problem("P00", train, law(train[:, 0]), val, law(val[:, 0]),
                   val, law(val[:, 0]), outer, law(outer[:, 0]), build_probe(train))


def test_all_reflection_arms_get_the_same_incumbent_and_loss_unit(tasks):
    problem = _problem(lambda x: x)
    task = replace(tasks[0], metadata={"problem": problem, "train_stats": train_stats(problem)})
    adapter = SciDiscoveryAdapter()
    assert "c0..c9" in adapter.build_rules_block(task)
    for arm, config in ARMS.items():
        prompts = []

        def generate(prompt, seed):
            prompts.append(prompt)
            return "y = x0", 3, False, 0

        rows = ContinualController(adapter, arm, generate, turns=2).run_task(task, 1)
        assert rows[0].edge_qualified
        expected = ("T+ verified best 1e-09 loss edge_shape_ok=True\n"
                    "Best verified equation: x0\nTurn 1 PASS 1e-09 loss, edge=True")
        assert (expected in prompts[1]) == config.reflect
        assert not re.search(r"\bms\b", prompts[1])
        assert "Best verified equation" not in prompts[0]
    stock = CandidateArtifact("", "x0  +\n  0.01", True)
    assert adapter.format_incumbent_code(None, None, stock, None) == "Best candidate so far: x0 + 0.01"
    assert adapter.format_incumbent_code(None, None, None, None) == ""
    assert len(adapter.format_incumbent_code(replace(stock, code="x0+" * 100), None, stock, None)) <= 220


def test_ten_parameters_and_relative_perturbation_of_small_rates():
    expr = " + ".join(f"c{i}" for i in range(10))
    assert analyze_expression(expr, 1)["n_params"] == 10
    assert compile_expression(expr, 1)(np.array([[1.0]]), np.arange(10))[0] == 45
    p = _problem(lambda x: 5.6e-9 * x)
    checks = _edge_checks(compile_expression("c9*x0", 1), p, np.array([5.6e-9]), 0.0, [])
    assert checks["parameter_stability"]


def test_sparse_baseline_certifies_only_the_train_selected_equation(monkeypatch):
    p = _problem(lambda x: 1 + 2*x)
    changed = replace(p, y_val=np.sin(p.y_val), y_test_id=-p.y_test_id, y_test_ood=-p.y_test_ood,
                      X_probe=p.X_probe + 10, X_val=-p.X_val, X_test_id=-p.X_test_id)
    calls = []

    def certify(expr, problem, wall_budget_s):
        calls.append((expr, wall_budget_s))
        return fit_and_evaluate(expr, problem, wall_budget_s=wall_budget_s)

    monkeypatch.setattr(scidiscovery_eval, "fit_and_evaluate", certify)
    original, other = [fit_classical_sparse_baseline(problem, wall_budget_s=3.0) for problem in (p, changed)]
    assert calls == [(original["expr"], 3.0)] * 2
    assert original["expr"] == other["expr"]
    assert 0 < original["subsets_evaluated"] == other["subsets_evaluated"] <= 469
    assert original["feedback"].edge_qualified and not other["feedback"].edge_qualified
    assert original["details"]["train_nrmse"] < 1e-4
    assert original["details"]["penalized_loss"] == original["details"]["bic_loss"]


def test_train_only_fit_and_validation_parsimony():
    p = _problem(lambda x: 1 + 2*x)
    # Give both exact training fits a common nonzero validation error above the BIC floor.
    p = replace(p, y_val=p.y_val + 0.05)
    compact, d = fit_and_evaluate("c0 + c1*x0", p)
    bloated, b = fit_and_evaluate("c0 + c1*x0 + c2*x0**2 + c3*x0**3", p)
    assert compact.edge_qualified and bloated.edge_qualified
    for feedback, details in ((compact, d), (bloated, b)):
        val = details["val_nrmse"]
        assert details["train_nrmse"] < 1e-4
        assert val == pytest.approx(0.05 / np.std(p.y_val), rel=1e-3)
        penalty = 1 + 0.03 * details["n_params"] + 0.005 * details["ast_nodes"]
        assert feedback.median_ms == details["bic_loss"] == pytest.approx(val * penalty)
    assert compact.median_ms < bloated.median_ms
    assert fit_and_evaluate("1 + 2*x0", _problem(lambda x: 1 + 2*x))[0].median_ms == 1e-9


def test_held_out_changes_affect_only_post_hoc_logging():
    p = _problem(lambda x: 1 + 2*x)
    altered = replace(p, y_test_id=-p.y_test_id, y_test_ood=-p.y_test_ood)
    original, d = fit_and_evaluate("c0 + c1*x0", p)
    other, e = fit_and_evaluate("c0 + c1*x0", altered)
    assert replace(original, wall_eval_s=0) == replace(other, wall_eval_s=0)
    for key in ("train_nrmse", "val_nrmse", "bic_loss", "fitted_params", "edge_checks"):
        assert d[key] == e[key]
    assert d["test_id_nrmse"] < e["test_id_nrmse"]
    assert d["test_ood_nrmse"] < e["test_ood_nrmse"]
    assert d["ood_recovered_005"] and not e["ood_recovered_005"]


def test_held_out_labels_never_influence_continual_state(tasks):
    def run(change_labels):
        prompts, outcomes = [], []
        adapter = SciDiscoveryAdapter()

        def generate(prompt, seed):
            prompts.append(prompt)
            expr = ("x0/0", "x0/0", "x0", "tanh(x0)")[seed % 100_000 - 1]
            return f"```expr\n{expr}\n```", 4, False, 0.0

        controller = ContinualController(adapter, "arm4_hegel_bidir_full", generate, turns=4)
        for i, task in enumerate((tasks[0], tasks[10]), 1):
            p = task.metadata["problem"]
            if change_labels:
                p = replace(p, y_test_id=p.y_test_id + 100, y_test_ood=p.y_test_ood - 100)
            changed = replace(task, metadata={**task.metadata, "problem": p})
            outcomes.extend(replace(r, eval_s=0) for r in controller.run_task(changed, i))
        state = (prompts, outcomes, controller.negative.snapshot(), controller.bridge.cards)
        scores = [d["test_ood_nrmse"] for d in adapter.details_by_job.values()]
        return state, scores

    original, before = run(False)
    altered, after = run(True)
    assert before != after
    assert original == altered


def test_invalid_held_out_domain_cannot_disqualify_a_candidate():
    p = _problem(lambda x: np.log(x + 2))
    altered = replace(p, X_test_ood=np.full_like(p.X_test_ood, -3))
    feedback, details = fit_and_evaluate("log(x0 + 2)", altered)
    assert feedback.edge_qualified and not feedback.error_message
    assert details["test_ood_nrmse"] is None and not details["ood_recovered_005"]


def test_extreme_finite_predictions_do_not_overflow_json_scores():
    feedback, details = fit_and_evaluate("1.79e308*x0", _problem(lambda x: x))
    assert not feedback.edge_qualified
    json.dumps([asdict(feedback), details], allow_nan=False)


@pytest.mark.parametrize(("expr", "law"), [
    ("1e-6*x0/(1+x0**2)", lambda x: 1e-6*x/(1+x**2)),
    ("1e5*exp(-x0)", lambda x: 1e5*np.exp(-x)),
    ("sin(40*x0)", lambda x: np.sin(40*x)),
])
def test_scale_free_probe_accepts_regular_laws(expr, law):
    feedback, details = fit_and_evaluate(expr, _problem(law))
    assert feedback.edge_qualified and details["ood_recovered_005"]


@pytest.mark.parametrize(("expr", "law", "failure"), [
    ("exp(100*x0)", lambda x: np.exp(100*x), "extrapolation_blowup"),
    ("c0 + 0.001*x0", lambda x: 1 + 0.001*x, "param_instability"),
])
def test_accurate_stock_fit_can_still_fail_edge_checks(expr, law, failure):
    feedback, _ = fit_and_evaluate(expr, _problem(law))
    assert feedback.passed and feedback.edge_shape_ok is False
    assert feedback.failure_class == failure


@pytest.mark.parametrize(("expr", "culprit"), [
    ("log(x0)", "unguarded_log_nonpositive"),
    ("sqrt(x0)", "unguarded_sqrt_negative"),
    ("1/x0", "unguarded_div_zero"),
    ("exp(1000*x0)", "unguarded_exp_overflow"),
    ("x0**0.5", "fractional_power_negative"),
])
def test_executable_domain_diagnosis(expr, culprit):
    feedback, details = fit_and_evaluate(expr, _problem(lambda x: x))
    assert feedback.failure_class == "domain_nan_or_inf"
    assert culprit in feedback.normalized_signature
    assert not feedback.passed and not FORBIDDEN.search(feedback.error_message)
    json.dumps(details, allow_nan=False)


@pytest.mark.parametrize("expr", ["log(x0)**0", "1**sqrt(x0)", "1/exp(1000*x0)"])
def test_invalid_intermediate_cannot_be_hidden_by_outer_operation(expr):
    X = np.array([[-1.0], [1.0]])
    assert not np.isfinite(compile_expression(expr, 1)(X, [])).all()


@pytest.mark.parametrize(("task_id", "expr", "expected"), [
    ("P09", "c0 + c1*x0 + c2*x1", {"underfit_interaction_residual"}),
    ("P13", "c0 + c1*x0", {"underfit_saturation_residual", "underfit_linear_on_nonlinear"}),
    ("P15", "c0 + c1*x0", {"underfit_periodic_residual"}),
])
def test_real_affine_residuals_agree_with_training_signals(tasks, task_id, expr, expected):
    task = next(t for t in tasks if t.task_id == task_id)
    adapter = SciDiscoveryAdapter()
    feedback = adapter.evaluate(expr, task, "affine")
    assert feedback.failure_class in expected
    assert not FORBIDDEN.search(feedback.error_message)
    stats = task.metadata["train_stats"]
    assert stats["ols_train_nrmse"] == pytest.approx(adapter.last_details["train_nrmse"], abs=1e-5)
    rule = adapter.extract_failure_rule(expr, feedback, task)
    assert adapter.prescreen_with_t_minus(expr, [rule], task)


def test_affine_baseline_distinguishes_weak_error_from_saturation(tasks):
    stats = {task.task_id: task.metadata["train_stats"] for task in tasks}
    assert not stats["P05"]["nonlinear_residual"]
    assert stats["P14"]["nonlinear_residual"]
    assert stats["P14"]["has_saturation_signal"]
    assert not stats["P14"]["has_periodic_signal"]


def test_validation_error_alone_does_not_imply_nonlinear_residual():
    problem = _problem(lambda x: x)
    feedback, details = fit_and_evaluate("x0", replace(problem, y_val=problem.y_val + 1))
    assert details["train_nrmse"] <= 0.35 < details["val_nrmse"]
    assert feedback.failure_class == "underfit_general"


def test_linear_rule_transfers_only_to_nonlinear_tasks(tasks):
    adapter = SciDiscoveryAdapter()
    source, target = tasks[0], tasks[9]
    assert source.metadata["phase"] == "Early" and target.metadata["phase"] == "Late"
    expr = "c0 + c1*x0"
    feedback = adapter.evaluate(expr, source, "affine")
    assert feedback.failure_class == "underfit_linear_on_nonlinear"
    assert adapter.extract_gap_class(feedback, None, source, {}) in {"general", "saturation", "interaction"}
    rule = adapter.extract_failure_rule(expr, feedback, source)
    assert rule.pattern_kind == "pure_linear_on_nonlinear"
    assert source.task_id not in json.dumps(asdict(rule))
    assert adapter.prescreen_with_t_minus("c0 + c1*x0 + c2*x1", [rule], target)
    assert not adapter.prescreen_with_t_minus("c0 + c1*x0**2", [rule], target)

    rng = np.random.default_rng(2026)
    p = _problem(lambda x: 1 + 2*x + rng.normal(0, 1e-6, len(x)))
    stats = train_stats(p)
    assert not any(stats[key] for key in ("nonlinear_residual", "has_interaction_signal",
                                          "has_saturation_signal", "has_periodic_signal"))
    linear = replace(target, metadata={"problem": p, "train_stats": stats})
    assert not adapter.prescreen_with_t_minus(expr, [rule], linear)
    assert adapter.evaluate(expr, linear, "linear").failure_class == ""


@pytest.mark.parametrize(("law", "gap", "kind"), [
    (lambda x: np.sin(10*x), "periodic", "pure_poly_on_periodic"),
    (lambda x: 1 - np.exp(-3*(x+1)), "saturation", "pure_poly_saturation_miss"),
])
def test_residual_diagnoses_drive_retrieval_and_screening(tasks, law, gap, kind):
    p = _problem(law)
    task = replace(tasks[3], metadata={"problem": p, "train_stats": train_stats(p)})
    adapter = SciDiscoveryAdapter()
    feedback = adapter.evaluate("0*x0", task, "underfit")
    assert feedback.failure_class == f"underfit_{gap}_residual"
    assert adapter.extract_gap_class(feedback, None, task, {}) == gap
    rule = adapter.extract_failure_rule("0*x0", feedback, task)
    assert rule.pattern_kind == kind
    tree = NegativeTree()
    tree.record_failure(rule, 1)
    assert not FORBIDDEN.search(json.dumps(tree.snapshot()))
    assert adapter.prescreen_with_t_minus("x0**2", [rule], task)
    assert not adapter.prescreen_with_t_minus("sin(x0) + tanh(x0)", [rule], task)


@pytest.mark.parametrize(("strength", "expected"), [(0.27, False), (0.29, True)])
def test_interaction_threshold_is_independent_of_input_offsets(strength, expected):
    X = np.array([(a, b) for a in range(-5, 6) for b in range(-5, 6)], dtype=float)
    cross = X[:, 0] * X[:, 1]
    curve = X[:, 0] ** 2
    # Orthogonal unit-variance components give the desired residual correlation.
    y = strength * cross / cross.std() + np.sqrt(1 - strength**2) * curve / curve.std()
    for features in (X, X + [100, 200]):
        p = Problem("P00", features, y, X, y, X, y, X, y, build_probe(features))
        assert train_stats(p)["has_interaction_signal"] is expected


def test_interaction_residual_matches_missing_cross_term(tasks):
    X = np.array([(a, b) for a in range(-5, 6) for b in range(-5, 6)], dtype=float)
    y = X[:, 0] * X[:, 1]
    p = Problem("P00", X, y, X, y, X, y, X, y, build_probe(X))
    task = replace(tasks[1], metadata={"problem": p, "train_stats": train_stats(p)})
    adapter = SciDiscoveryAdapter()
    feedback = adapter.evaluate("0*x0", task, "underfit")
    assert feedback.failure_class == "underfit_interaction_residual"
    rule = adapter.extract_failure_rule("0*x0", feedback, task)
    assert rule.pattern_kind == "pure_additive_missing_cross"
    assert adapter.prescreen_with_t_minus("x0 + x1", [rule], task)
    assert not adapter.prescreen_with_t_minus("x0*x1", [rule], task)


@pytest.mark.parametrize("root", [0, 1])
@pytest.mark.parametrize("template", [
    "hf_cache/hub/models--unsloth--{}/snapshots/pinned", "hf_models/{}",
])
def test_offline_qwen_model_search(tmp_path, monkeypatch, root, template):
    roots = [tmp_path / "a", tmp_path / "b"]
    monkeypatch.setattr(sci_runner, "MODEL_DIRS", roots)
    model = roots[root] / template.format(sci_runner.MODEL)
    model.mkdir(parents=True)
    assert sci_runner._model_path() == model.resolve()


def _mock_args(output):
    return ["--mock", "--data-dir", str(DATA), "--out-dir", str(output),
            "--max-tasks", "4", "--turns", "4"]


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("checks", [
    {}, {"probe_finite": True, "bounded_extrapolation": True, "parameter_stability": True},
])
def test_sci_resume_rejects_forged_p05_certification(tmp_path, tasks, monkeypatch, checks):
    task = next(t for t in tasks if t.task_id == "P05")
    monkeypatch.setattr(scidiscovery_data, "load_tasks", lambda *args, **kwargs: [task])
    # An affine model with a large cancelling intercept fits validation but is unstable.
    monkeypatch.setattr(sci_runner, "_mock_generator",
                        lambda _: lambda *_: ("y = c0 + c1*x0 + c2*x1 + 100", 8, False, 0))
    args = [*_mock_args(tmp_path), "--max-tasks", "1", "--turns", "1", "--arms", "arm0_best_of_n"]
    assert sci_runner.main(args) == 0
    trial_path, detail_path = (tmp_path / name for name in ("trials.jsonl", "sci_eval_details.jsonl"))
    row, = _jsonl(trial_path)
    detail, = _jsonl(detail_path)
    assert row["passed"] and not row["edge_qualified"] and row["failure_class"] == "param_instability"
    assert detail["edge_checks"]["parameter_stability"] is False
    monkeypatch.setattr(scidiscovery_eval, "_fit", lambda *_: pytest.fail("unexpected refit"))
    assert sci_runner.main([*args, "--resume"]) == 0
    row.update(edge_shape_ok=True, edge_qualified=True, reward=1.0,
               failure_class="", normalized_signature="", error_message="")
    detail["edge_checks"] = checks
    _write_jsonl(trial_path, [row])
    _write_jsonl(detail_path, [detail])
    assert sci_runner.main([*args, "--resume"]) == 1
    assert "ValueError" in (tmp_path / "error_detail.log").read_text()


@pytest.mark.parametrize(("trial_changes", "detail_changes"), [
    ({"timing_ms": 0.01}, {"penalized_loss": 0.01, "bic_loss": 0.01}),
    ({}, {"penalized_loss": 0.01}),
    ({}, {"n_params": 1}),
    ({}, {"n_params": False}),
    ({}, {"ast_nodes": 42}),
    ({}, {"val_nrmse": True}),
    ({}, {"val_nrmse": -1}),
    ({}, {"val_nrmse": float("inf")}),
    ({}, {"fitted_params": {"c0": 1}}),
    ({}, {"edge_checks": {"probe_finite": 1, "bounded_extrapolation": True,
                          "parameter_stability": True}}),
    ({}, {"edge_checks": {"probe_finite": True, "bounded_extrapolation": True}}),
    ({"candidate_code": "x99"}, {}),
    ({"candidate_code": " "}, {}),
    ({"normalized_signature": "param_instability"}, {}),
    ({"normalized_signature": "extrapolation_blowup", "failure_class": "extrapolation_blowup"}, {}),
    ({"passed": True}, {}),
])
def test_scientific_details_reject_inconsistent_scores(tmp_path, tasks, trial_changes, detail_changes):
    task = tasks[1]
    adapter = SciDiscoveryAdapter()
    controller = ContinualController(adapter, "arm0_best_of_n", lambda *_: ("y = x0", 3, False, 0), turns=1)
    row, = controller.run_task(task, 1)
    assert row.edge_shape_ok and not row.passed and row.failure_class.startswith("underfit_")
    detail = {**sci_runner._job_key(row), **adapter.last_details,
              "shadow_evaluated": False, "cross_task_skip": False, "false_skip": False}
    path = tmp_path / "details.jsonl"
    _write_jsonl(path, [{**detail, **detail_changes}])
    with pytest.raises(ValueError):
        sci_runner._load_details(path, [replace(row, **trial_changes)], {task.task_id: task},
                                 {row.arm: controller})


@pytest.mark.parametrize(("index", "key", "value"), [
    (0, "shadow_evaluated", None), (0, "cross_task_skip", None),
    (0, "cross_task_skip", 0), (0, "false_skip", True),
    (1, "shadow_evaluated", None), (1, "shadow_evaluated", 1),
    (1, "shadow_passed", None), (1, "shadow_edge_qualified", None),
    (1, "false_skip", None), (1, "false_skip", True),
    (1, "shadow_edge_qualified", True),
    (4, "cross_task_skip", False), (7, "cross_task_skip", True),
])
def test_sci_resume_requires_complete_shadow_evidence(tmp_path, monkeypatch, index, key, value):
    monkeypatch.setattr(sci_runner, "_mock_generator", lambda _: lambda *_: ("y = x0/0", 3, False, 0))
    args = [*_mock_args(tmp_path), "--max-tasks", "2", "--turns", "2",
            "--arms", "arm2_t_minus_only", "arm4S_reset"]
    assert sci_runner.main(args) == 0
    path = tmp_path / "sci_eval_details.jsonl"
    details = _jsonl(path)
    assert [i for i, d in enumerate(details) if d["shadow_evaluated"]] == [1, 3, 4, 5, 7]
    assert [i for i, d in enumerate(details) if d["cross_task_skip"]] == [4, 5]
    if value is None:
        del details[index][key]
    else:
        details[index][key] = value
    if key == "shadow_edge_qualified" and value is True:
        details[index]["false_skip"] = True
        assert details[index]["shadow_passed"] is False
    _write_jsonl(path, details)
    assert sci_runner.main([*args, "--resume"]) == 1
    assert "shadow" in (tmp_path / "error_detail.log").read_text()


def test_classical_cli_never_constructs_a_generator(tmp_path, monkeypatch):
    monkeypatch.setattr(sci_runner, "_backend", lambda _: pytest.fail("unexpected model load"))
    assert sci_runner.main(["--run-classical-baseline", "--data-dir", str(DATA), "--out-dir", str(tmp_path),
                            "--order-mode", "reversed", "--max-tasks", "2"]) == 0
    results = json.loads((tmp_path / "classical_sparse_baseline.json").read_text())
    assert [r["problem_id"] for r in results] == ["P16", "P12"]
    for row in results:
        assert 0 < row["subsets_evaluated"] <= 469
        assert "edge_qualified" in row["feedback"]
        assert row["details"]["penalized_loss"] == row["details"]["bic_loss"]
    assert not (tmp_path / "generations.jsonl").exists()


def test_shadow_certification_never_updates_the_policy(tmp_path, tasks, monkeypatch):
    problem = _problem(lambda x: x / (2 + x))
    stream = [replace(t, code=build_train_summary(problem),
                      metadata={**t.metadata, "problem": problem, "train_stats": train_stats(problem)})
              for t in tasks[:2]]
    monkeypatch.setattr(scidiscovery_data, "load_tasks", lambda *args, **kwargs: stream)

    def generate(prompt, seed):
        expr = "1/x0" if seed == 100001 else "x0/(2+x0)"
        return f"y = {expr}", 5, False, 0

    monkeypatch.setattr(sci_runner, "_mock_generator", lambda _: generate)
    args = [*_mock_args(tmp_path), "--turns", "2", "--max-tasks", "2", "--arms", "arm2L_t_minus_lint"]
    assert sci_runner.main(args) == 0
    rows, details = [_jsonl(tmp_path / path) for path in ("trials.jsonl", "sci_eval_details.jsonl")]
    assert not details[0]["shadow_evaluated"] and not details[0]["false_skip"]
    assert [d["cross_task_skip"] for d in details] == [False, False, True, True]
    for row, detail in zip(rows[1:], details[1:], strict=True):
        assert row["prescreen_skipped"] and not row["passed"] and not row["reward"]
        assert row["timing_ms"] is detail["penalized_loss"] is None
        assert detail["shadow_evaluated"] and detail["shadow_passed"]
        assert detail["shadow_edge_qualified"] and detail["false_skip"]
        assert detail["shadow_penalized_loss"] == 1e-9
        assert detail["shadow_val_nrmse"] == detail["shadow_test_ood_nrmse"] == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    arm = summary["arms"]["arm2L_t_minus_lint"]
    node, = arm["t_minus"]["nodes"]
    assert node["count"] == 1 and node["reversal_count"] == 0
    stats = arm["overall"]
    assert stats["shadow_skipped_evaluated"] == stats["shadow_false_skips"] == 3
    assert stats["shadow_false_skip_rate"] == 1 and stats["shadow_true_skip_rate"] == 0
    assert stats["cross_task_skips"] == 2
    assert stats["mean_imputed_loss"] == 0.60 and stats["mean_utility"] == 0
    assert stats["mean_bounded_cert_ood"] == 1 and stats["mean_time_to_cert"] == 3
    assert stats["pass@k"] == 0
    # The committed skips determine the denominator even in an in-memory report.
    trials = [sci_runner._trial_from_dict({k: v for k, v in row.items()
                                           if k not in {"wall_eval_s", "edge_qualified"}}) for row in rows]
    for detail in details:
        del detail["shadow_evaluated"]
    assert sci_runner._metrics(zip(trials, details, strict=True), turns=2) == stats
    monkeypatch.setattr(scidiscovery_eval, "fit_and_evaluate", lambda *_: pytest.fail("repeated audit"))
    assert sci_runner.main([*args, "--resume"]) == 0
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_sci_order_and_block_are_bound_to_resume(tmp_path):
    args = [*_mock_args(tmp_path), "--arms", "arm4_warn", "--turns", "1", "--order-mode", "shuffled",
            "--order-seed", "32", "--block-id", "b", "--account-offset", "1"]
    assert sci_runner.main(args) == 0
    run = json.loads((tmp_path / "run.json").read_text())
    assert (run["order_mode"], run["order_seed"], run["block_id"], run["account_offset"]) == (
        "shuffled", 32, "b", 1)
    assert [t["task_id"] for t in run["manifest"]] == [
        t.task_id for t in load_tasks(DATA, 4, order_mode="shuffled", order_seed=32)]
    for field, value in (("--block-id", "a"), ("--account-offset", "2"), ("--order-seed", "5"),
                         ("--order-mode", "reversed")):
        assert sci_runner.main([*args, "--resume", field, value]) == 1


@pytest.mark.parametrize("accounts", ["unlisted-account", "unknown", "zl701465,zl701465"])
def test_sci_cli_rejects_invalid_codex_accounts(tmp_path, accounts, capsys):
    with pytest.raises(SystemExit) as error:
        sci_runner.main(["--backend", "codex_low", "--codex-accounts", accounts,
                         "--data-dir", str(DATA), "--out-dir", str(tmp_path)])
    assert error.value.code == 2 and not list(tmp_path.iterdir())
    stderr = capsys.readouterr().err
    assert "--codex-accounts" in stderr and "Traceback" not in stderr


def test_sci_codex_account_order_controls_generation_and_resume(tmp_path, monkeypatch):
    from hegel_bidir_llm.backends.codex_low import CodexLowGenerator

    seen = []

    def generate(self, prompt, seed):
        seen.append((self.accounts, self.start_offset))
        self.last_call_meta = {"account": self.accounts[self.start_offset % len(self.accounts)],
                               "attempts": 2, "input_tokens": 31, "cached_input_tokens": 12}
        return "```expr\nx0\n```", 3, False, 0.0

    monkeypatch.setattr(CodexLowGenerator, "__call__", generate)
    args = ["--backend", "codex_low", "--data-dir", str(DATA), "--out-dir", str(tmp_path),
            "--max-tasks", "1", "--turns", "1", "--arms", "arm0_best_of_n", "--account-offset", "1"]
    assert sci_runner.main([*args, "--codex-accounts", "zl701465,erzhu419-gmail"]) == 0
    assert seen == [(("zl701465", "erzhu419-gmail"), 1)]
    row, = _jsonl(tmp_path / "trials.jsonl")
    assert (row["llm_account"], row["llm_attempts"], row["llm_input_tokens"],
            row["llm_cached_input_tokens"]) == ("erzhu419-gmail", 2, 31, 12)
    assert json.loads((tmp_path / "summary.json").read_text())["account_telemetry"] == {"erzhu419-gmail": 1}
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["codex_accounts"] == ["zl701465", "erzhu419-gmail"]
    assert sci_runner.main([*args, "--resume"]) == 1
    assert "Resume configuration" in (tmp_path / "error_detail.log").read_text()


@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize("key", ["account", "attempts"])
def test_sci_resume_enforces_single_account_limits(tmp_path, monkeypatch, pending, key):
    from hegel_bidir_llm.backends.codex_low import ALLOWED_ACCOUNTS, CodexLowGenerator

    selected, other = ALLOWED_ACCOUNTS

    def generate(self, prompt, seed):
        self.last_call_meta = {"account": selected, "attempts": 1, "input_tokens": 9, "cached_input_tokens": 0}
        return "y = x0", 3, False, 0

    monkeypatch.setattr(CodexLowGenerator, "__call__", generate)
    args = ["--backend", "codex_low", "--codex-accounts", selected, "--data-dir", str(DATA),
            "--out-dir", str(tmp_path), "--max-tasks", "1", "--turns", "1", "--arms", "arm0_best_of_n"]
    assert sci_runner.main(args) == 0
    value = other if key == "account" else 2
    # Keep both journal copies consistent to isolate the configured account and attempt limits.
    path = tmp_path / "generations.jsonl"
    generation, = _jsonl(path)
    generation["llm_" + key] = generation["call_meta"][key] = value
    _write_jsonl(path, [generation])
    path = tmp_path / "trials.jsonl"
    row, = _jsonl(path)
    row["llm_" + key] = value
    _write_jsonl(path, [] if pending else [row])
    assert sci_runner.main([*args, "--resume"]) == 1
    assert "generation metadata" in (tmp_path / "error_detail.log").read_text()


@pytest.mark.parametrize("mode", [["--mock"], ["--backend", "qwen3_local"]])
def test_sci_non_codex_config_ignores_account_order(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(sci_runner, "_backend", lambda args: (sci_runner._mock_generator(args.base_seed),
                                                             str, "test-model"))
    args = [*mode, "--data-dir", str(DATA), "--out-dir", str(tmp_path),
            "--max-tasks", "1", "--turns", "1", "--arms", "arm0_best_of_n"]
    assert sci_runner.main(args) == 0
    run = json.loads((tmp_path / "run.json").read_text())
    assert "codex_accounts" not in run
    assert sci_runner.main([*args, "--resume", "--codex-accounts", "zl701465,erzhu419-gmail"]) == 0


def test_certified_bic_excludes_blowup_and_uses_the_winners_ood(tasks):
    p = _problem(lambda x: x)
    task = replace(tasks[0], metadata={"problem": p, "train_stats": train_stats(p)})
    adapter = SciDiscoveryAdapter()
    # The exponential is negligible on validation but explodes outside the training range.
    expressions = iter(["x0 + 1e-46*exp(100*x0)", "x0 + 0.1", "0.9*x0 + 0.12"])

    def generate(prompt, seed):
        return f"```expr\n{next(expressions)}\n```", 5, False, 0.0

    controller = ContinualController(adapter, "arm0_best_of_n", generate, turns=3)
    rows = controller.run_task(task, 1)
    details = list(adapter.details_by_job.values())
    blowup, bounded, low_ood = details
    assert rows[0].passed and rows[0].failure_class == "extrapolation_blowup"
    assert [r.edge_qualified for r in rows] == [False, True, True]
    assert blowup["bic_loss"] < bounded["bic_loss"] < low_ood["bic_loss"]
    assert low_ood["test_ood_nrmse"] < bounded["test_ood_nrmse"] < blowup["test_ood_nrmse"]

    stats = sci_runner._metrics(zip(rows, details, strict=True))
    assert stats["best_bic_loss"][task.task_id] == stats["med_val_bic"] == blowup["bic_loss"]
    assert stats["med_test_ood"] == blowup["test_ood_nrmse"]
    assert stats["best_test_ood_nrmse"][task.task_id] == low_ood["test_ood_nrmse"]
    assert stats["best_cert_bic"][task.task_id] == stats["med_cert_bic"] == bounded["bic_loss"]
    assert stats["med_cert_ood"] == bounded["test_ood_nrmse"]
    assert stats["mean_imputed_loss"] == bounded["penalized_loss"]
    assert stats["mean_utility"] == 0.60 - bounded["penalized_loss"]
    e = bounded["test_ood_nrmse"]
    assert stats["mean_bounded_cert_ood"] == e / (1 + e)
    assert stats["mean_time_to_cert"] == 2

    failed = sci_runner._metrics([(rows[0], blowup)])
    assert failed["best_cert_bic"] == {task.task_id: None}
    assert failed["med_cert_bic"] is failed["med_cert_ood"] is None
    arms = {"a": {"overall": failed}, "b": {"overall": stats}}
    pair, = sci_runner._paired_wins(arms, "overall", "cert_bic")
    assert (pair["wins_a"], pair["wins_b"], pair["ties"]) == (0, 1, 0)


def test_paired_wins_compare_independent_minima_and_tie_on_two_missing_scores():
    arms = {
        "a": {"overall": {"best_bic_loss": dict(p=0.1, q=None, r=0.5, s=None),
                          "best_test_ood_nrmse": dict(p=0.5, q=0.1, r=0.3, s=None)}},
        "b": {"overall": {"best_bic_loss": dict(p=0.2, q=0.1, r=0.5, s=None),
                          "best_test_ood_nrmse": dict(p=0.3, q=None, r=0.1, s=None)}},
    }
    for metric, expected in (("bic_loss", (1, 1, 2)), ("test_ood_nrmse", (1, 2, 1))):
        pair, = sci_runner._paired_wins(arms, "overall", metric)
        assert (pair["wins_a"], pair["wins_b"], pair["ties"]) == expected


@pytest.mark.parametrize("dependency", ["numpy", "scipy"])
def test_missing_scientific_dependency_logs_traceback_only_to_file(tmp_path, dependency):
    script = ROOT / "hegel_bidir_llm" / "sci_runner.py"
    bootstrap = (
        "import runpy, sys\n"
        f"sys.modules[{dependency!r}] = None\n"
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", bootstrap, str(script), *_mock_args(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "Run stopped. Check the output directory and error_detail.log.\n"
    detail = (tmp_path / "error_detail.log").read_text()
    assert "Traceback" in detail and "ModuleNotFoundError" in detail and dependency in detail


def test_mock_cli_checkpoint_reporting_and_resume(tmp_path, capsys):
    args = _mock_args(tmp_path)
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-m", "hegel_bidir_llm.sci_runner", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    run = json.loads((tmp_path / "run.json").read_text())
    assert run["max_new_tokens"] == 768
    assert len(run["config_hash"]) == 64
    assert len(run["manifest"]) == 4 and all(len(t["data_sha256"]) == 64 for t in run["manifest"])
    assert {"scidiscovery_data.py", "scidiscovery_eval.py", "scidiscovery_adapter.py"} <= set(run["adapter_sources"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    report = (tmp_path / "report.md").read_text()
    for label in ("Overall", "Early [1..8]", "Late [9..16]", "pass@1", "pass@k",
                  "stock_pass@k", "med_penalized_val_loss", "med_test_id", "med_cert_penalized_val_loss",
                  "### Paired wins on best cert_penalized_val_loss", "mean_imputed_loss", "mean_utility",
                  "ood_rec(<0.05)", "Lint", "T-", "Aufhebung", "Escape", "Infra"):
        assert label in report
    assert "bic" not in report.lower()
    assert set(summary["arms"]) == set(ARMS)
    assert all(summary[k] > 0 for k in ("t_minus_activations", "k_human_activations", "aufhebung_activations"))
    rows = _jsonl(tmp_path / "trials.jsonl")
    details = _jsonl(tmp_path / "sci_eval_details.jsonl")
    assert len(_jsonl(tmp_path / "generations.jsonl")) == len(rows) == len(details) == 4*len(ARMS)*4
    assert summary["total_trials"] == len(rows)
    assert any(d["bic_loss"] is not None for d in details)
    assert summary["shadow_skipped_evaluated"] == summary["prescreen_skipped"] > 0
    assert summary["lint_t_minus_overlap"] > 0 and summary["cross_task_skips"] > 0
    assert any(r["arm"] == "arm4_warn" and r["t_minus_would_skip"] and not r["prescreen_skipped"]
               and not r["lint_skipped"] for r in rows)
    for row, d in zip(rows, details, strict=True):
        assert all(row[k] == d[k] for k in ("task_idx", "task_id", "arm", "turn"))
        assert {"test_id_nrmse", "test_ood_nrmse", "val_nrmse", "train_nrmse",
                "n_params", "ast_nodes", "ood_recovered_005"} <= d.keys()
        assert row["timing_ms"] == d["bic_loss"] == d["penalized_loss"]
        assert d["shadow_evaluated"] == row["prescreen_skipped"]
        assert d["false_skip"] == d.get("shadow_edge_qualified", False)
        assert not FORBIDDEN.search(json.dumps(row))
        assert row["seed"] == 100_000 * row["task_idx"] + row["turn"]
    for arm, stats in summary["arms"].items():
        trials = [row for row in rows if row["arm"] == arm]
        assert stats["overall"]["tasks"] == stats["early"]["tasks"] == 4
        assert stats["late"]["tasks"] == 0
        for metric, verdict in (("pass@k", "edge_qualified"), ("stock_pass@k", "passed")):
            assert stats["overall"][metric] == len({r["task_idx"] for r in trials if r[verdict]})
    for section, size in (("overall", 4), ("early", 4), ("late", 0)):
        for metric in ("bic_loss", "test_ood_nrmse", "cert_bic"):
            pairs = [r for r in summary["paired_wins"] if r["section"] == section and r["metric"] == metric]
            assert len({(r["arm_a"], r["arm_b"]) for r in pairs}) == len(ARMS) * (len(ARMS) - 1) // 2
            assert all(r["wins_a"] + r["wins_b"] + r["ties"] == size for r in pairs)

    saved = {p: p.read_bytes() for p in tmp_path.iterdir() if p.suffix in (".json", ".jsonl", ".md")}
    assert sci_runner.main([*args, "--resume"]) == 0
    assert all(path.read_bytes() == content for path, content in saved.items())
    assert sci_runner.main([*args, "--resume", "--base-seed", "1"]) == 1
    assert all(path.read_bytes() == content for path, content in saved.items())
    assert "Traceback" not in capsys.readouterr().err
    assert "Traceback" in (tmp_path / "error_detail.log").read_text()

    # Simulate interruption between flushing the last details row and its trial.
    trials_path = tmp_path / "trials.jsonl"
    trials_path.write_bytes(b"".join(saved[trials_path].splitlines(keepends=True)[:-1]))
    assert sci_runner.main([*args, "--resume"]) == 0
    assert all(path.read_bytes() == content for path, content in saved.items() if path != trials_path)
    resumed = _jsonl(trials_path)
    assert len(resumed) == len(rows)
    assert resumed[:-1] == rows[:-1]
    for key in ("eval_s", "wall_eval_s"):
        resumed[-1].pop(key)
        rows[-1].pop(key)
    assert resumed[-1] == rows[-1]


def test_pending_generation_survives_interrupted_evaluation(tmp_path, monkeypatch, capsys):
    args = [*_mock_args(tmp_path), "--arms", "arm0_best_of_n", "--max-tasks", "1", "--turns", "1"]

    def interrupt(*args):
        raise RuntimeError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(SciDiscoveryAdapter, "evaluate", interrupt)
        assert sci_runner.main(args) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert "synthetic interruption" in (tmp_path / "error_detail.log").read_text()
    generations = tmp_path / "generations.jsonl"
    saved = generations.read_bytes()
    assert len(saved.splitlines()) == 1
    with generations.open("ab") as journal:
        journal.write(b'{"torn"')
    assert sci_runner.main([*args, "--resume"]) == 0
    assert generations.read_bytes() == saved
    assert len(_jsonl(tmp_path / "trials.jsonl")) == len(_jsonl(tmp_path / "sci_eval_details.jsonl")) == 1


def test_resumed_codex_rotation_counts_pending_generation_once(tmp_path, monkeypatch):
    from hegel_bidir_llm.backends.codex_low import ALLOWED_ACCOUNTS

    calls = []

    def run(command, **kwargs):
        calls.append(kwargs["env"]["CODEX_ROUTER_ACCOUNT"])
        events = [
            {"type": "agent_message", "text": "y = x0"},
            {"type": "turn.completed", "usage": {"input_tokens": 11 * len(calls), "output_tokens": 3}},
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, events)))

    def interrupt(*args):
        raise RuntimeError("synthetic interruption before evaluation")

    monkeypatch.setattr(subprocess, "run", run)
    args = ["--backend", "codex_low", "--data-dir", str(DATA), "--out-dir", str(tmp_path),
            "--max-tasks", "1", "--turns", "2", "--arms", "arm0_best_of_n", "--account-offset", "1"]
    with monkeypatch.context() as patch:
        patch.setattr(SciDiscoveryAdapter, "evaluate", interrupt)
        assert sci_runner.main(args) == 1
    assert sci_runner.main([*args, "--resume"]) == 0
    rows = _jsonl(tmp_path / "trials.jsonl")
    assert calls == [r["llm_account"] for r in rows] == list(reversed(ALLOWED_ACCOUNTS))
    assert [r["llm_input_tokens"] for r in rows] == [11, 22]
    assert json.loads((tmp_path / "summary.json").read_text())["account_telemetry"] == dict.fromkeys(calls, 1)
