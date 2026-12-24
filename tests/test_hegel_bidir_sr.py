"""Regression tests for the blind splits, mechanisms, accounting and replay."""

import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hegel_bidir_sr import analyze, benchmarks as bench, evaluator, llm_client as client, runner
from hegel_bidir_sr.cliff_tree import CliffTree, allocate_restarts
from hegel_bidir_sr.evaluator import (
    CLIFFS, PENALTY, compile_expression, detect_cliffs, evaluate_candidate,
    extract_structural_signature, nmse,
)
from hegel_bidir_sr.prior_alignment import (
    PRINCIPLES, PriorAlignmentState, align_principles, profile_train_data,
)


SIZES = [
    (4, 400, 200, 2500, 15000), (2, 400, 200, 10000, 10000),
    (3, 400, 200, 10000, 10000), (2, 400, 200, 1442, 738),
    *[(2, 180, 60, 60, 100)] * 8,
    (1, 112, 38, 38, 48), (1, 101, 34, 34, 45), (1, 80, 27, 27, 34), (2, 60, 20, 20, 28),
]


@pytest.mark.parametrize("key,expected", zip(bench.SUBSET_FULL, SIZES, strict=True))
def test_split_integrity_and_train_only_inputs(key, expected):
    d, *sizes = expected
    problem = bench.load_problem(key)
    assert problem.problem_id == key[:3] and problem.n_vars == d
    all_ids = []
    features = []
    for split, size in zip(("train", "val", "test_id", "test_ood"), sizes, strict=True):
        X, y = getattr(problem, "X_" + split), getattr(problem, "y_" + split)
        assert X.shape == (size, d) and y.shape == (size,)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        assert problem.indices[split].shape == (size,)
        all_ids.extend(problem.indices[split])
        features.append(X)
        if "_llmsr_" in key and split.startswith("test"):
            filename = ROOT / "hegel_bidir_sr/data/raw/llm_sr" / key.split("_")[-1] / (split + ".csv")
            np.testing.assert_array_equal(np.column_stack([X, y]),
                                          np.loadtxt(filename, delimiter=",", skiprows=1))
    assert len(set(all_ids)) == sum(sizes)
    if "_llmsr_" not in key:
        assert sorted(all_ids) == list(range(sum(sizes)))
        X = np.vstack(features)
        radius = (X[:, 0] if d == 1 else np.linalg.norm(
            (X - np.median(X, axis=0)) / (X.std(axis=0) + 1e-8), axis=1))
        assert radius[:-sizes[-1]].max() < radius[-sizes[-1]:].min()
        assert set(map(tuple, problem.X_test_ood)).isdisjoint(map(tuple, X[:-sizes[-1]]))
    probe = problem.X_probe
    assert probe.shape == (96, d) and np.isfinite(probe).all()
    lo, hi = problem.X_train.min(axis=0), problem.X_train.max(axis=0)
    left, right = lo - 0.30 * (hi - lo), hi + 0.30 * (hi - lo)
    left[lo > 0] = np.maximum(left[lo > 0], 0.25 * lo[lo > 0])
    np.testing.assert_allclose(probe[64:].min(axis=0), left)
    np.testing.assert_allclose(probe[64:].max(axis=0), right)
    strata = np.floor(64 * (probe[:64] - left) / (right - left))
    for column in strata.T:
        np.testing.assert_array_equal(np.sort(column), np.arange(64))
    np.testing.assert_array_equal(probe, bench.build_probe(problem.X_train))
    contaminated = replace(problem, **{
        f"{axis}_{part}": None for axis in ("X", "y") for part in ("val", "test_id", "test_ood")
    })
    summary = bench.build_train_summary(contaminated)
    assert summary == bench.build_train_summary(problem)
    assert len(summary.split("Rows [x...,y]\n")[1].splitlines()) == 6
    assert all(s not in summary.lower() for s in runner.SPOILERS)
    assert "problem_id=" + key[:3] in summary
    rerun = bench.load_problem(key)
    np.testing.assert_array_equal(rerun.X_train, problem.X_train)
    np.testing.assert_array_equal(rerun.X_probe, probe)


def test_subsets():
    assert len(bench.SUBSET_FULL) == len(set(bench.SUBSET_FULL)) == 16
    for key, numbers in [("canary", [5]), ("cp1", [1, 2, 5, 6, 9, 12, 13, 15]),
                         ("misaligned", [2, 5, 13, 15])]:
        assert bench.SUBSETS[key] == [bench.SUBSET_FULL[i-1] for i in numbers]


@pytest.mark.parametrize("subset", bench.SUBSETS)
def test_cli_default_and_explicit_arms(subset, monkeypatch):
    run = Mock(return_value=[])
    monkeypatch.setattr(runner, "run_experiment", run)
    args = ["--mock", "--subset", subset]
    runner.main(args)
    assert run.call_args.args[0] == bench.SUBSETS[subset]
    expected = runner.ARMS[-1:] if subset == "misaligned" else runner.ARMS[:5]
    assert tuple(run.call_args.args[1]) == expected
    runner.main([*args, "--arms", ",".join(runner.ARMS)])
    assert tuple(run.call_args.args[1]) == runner.ARMS


@pytest.mark.parametrize("expr", [
    "__import__('os')", "open('x')", "eval('2')", "x0.real", "x0[0]", "c8", "x1", "1j",
    "False", "abs()", "sin(x0, x0)", "(lambda: 1)()", "x0 # text", "x0\n+1", "1e999",
    "x0//2", "x0%2", "x0 if 1 else 0", "x00", "1+" * 50 + "1",
])
def test_ast_rejects_unavailable_expressions(expr):
    with pytest.raises(ValueError):
        compile_expression(expr, 1)


def test_ast_budget_includes_operators_and_loads():
    polynomial = "+".join(f"c{i}*x0**{i}" for i in range(8))
    assert compile_expression(polynomial, 1).n_params == 8
    # Replacing the final constant with a name adds one Load node to the 150.
    compile_expression("x0+" * 37 + "1", 1)
    with pytest.raises(ValueError, match="Expression exceeds 150 AST nodes"):
        compile_expression("x0+" * 37 + "x0", 1)


def test_safe_math_and_sparse_parameters():
    model = compile_expression("c7*x0-c2", 1)
    assert model.param_names == ("c2", "c7") and model.n_params == 2
    X = np.array([0.1, 0.3, 0.6])[:, None]
    np.testing.assert_allclose(model(X, [1, 2]), 2 * X[:, 0] - 1)
    for fn in "sin cos tan exp log sqrt abs tanh sinh cosh arctan".split():
        np.testing.assert_allclose(compile_expression(f"{fn}(+x0)", 1)(X), getattr(np, fn)(X[:, 0]))
    for expr in ["log(-x0)", "exp(1e4)", "1/(x0-x0)", "sqrt(-1)**0", "tanh(1e300*1e300)"]:
        assert nmse(X[:, 0], compile_expression(expr, 1)(X)) == PENALTY
    bad = evaluate_candidate("c0/(x0-x0)", X, X[:, 0], X, X[:, 0], bench.build_probe(X))
    assert bad["train_nmse"] == bad["val_nmse"] == PENALTY
    assert set(CLIFFS[:2]) <= set(bad["cliffs"])
    assert nmse(np.array([1., 3.]), np.array([0., 2.])) == 1 / (1 + 1e-12)


@pytest.mark.parametrize("expr,lo,hi,truth", [
    ("c0*x0/(c1+x0)", 0.1, 5, lambda x: 2.3*x/(1.3+x)),
    ("c0*sin(c1*x0)+c2", -2, 2, lambda x: 1.8*np.sin(1.4*x)-0.25),
    ("c0*x0**3+c1*x0+c2", -3, 3, lambda x: 3*x**3-2*x+0.1),
    ("c0+c1*x0+c2*x0**2+c3*x0**3", 1, 500, lambda x: 4+0.1*x+0.005*x**2-1e-5*x**3),
    ("c0*exp(-c1*x0)+c2", 0.1, 500, lambda x: 50*np.exp(-0.005*x)+8),
])
def test_fast_train_only_fits_and_exact_continuation(expr, lo, hi, truth):
    X = np.linspace(lo, hi, 256)[:, None]
    v = (X[:-1] + X[1:]) / 2
    args = (expr, X, truth(X[:, 0]), v, truth(v[:, 0]), bench.build_probe(X))
    fit = evaluate_candidate(*args)
    assert fit["val_nmse"] < 1e-4 and fit["train_nmse"] < 1e-4
    assert fit["eval_ms"] < 50 and fit["bfgs_restarts_used"] == 3
    first = evaluate_candidate(*args, n_restarts=1)
    continued = evaluate_candidate(*args, previous=first, n_restarts=2)
    assert continued["restart_thetas"] == fit["restart_thetas"]
    assert continued["theta"] == fit["theta"]
    changed = evaluate_candidate(*args[:4], -5 * args[4], args[5])
    assert changed["theta"] == fit["theta"]
    with pytest.raises(ValueError):
        evaluate_candidate(*args, previous=continued, n_restarts=7)


def test_families_and_constant_trials():
    for expr, family in [
        ("x0**3-x0", "poly_high_deg"), ("c1*x0+x1", "additive_only"),
        ("x0*x1", "multiplicative_cross"), ("x0/(1+x0)", "rational"),
        ("sin(x0*x1)", "trig_coupled"), ("tanh(c1*x0)", "sigmoidal"), ("exp(-x0)", "exp_form"),
    ]:
        assert extract_structural_signature(expr)["family_tag"] == family
    sig = extract_structural_signature("x0*x1**3 + log(x0)")
    assert sig["max_poly_degree"] == 4 and sig["has_cross_term"] and sig["has_log"]
    X = np.linspace(0, 1, 80)[:, None]
    clean = evaluate_candidate("x0", X, X[:, 0], X, X[:, 0], bench.build_probe(X))
    assert clean["bfgs_restarts_used"] == 0 and clean["cliffs"] == []


def test_executable_diagnostics_and_clean_curves():
    X = np.linspace(0.1, 10, 128)[:, None]
    v = X[::2] + 0.001
    probe = bench.build_probe(X)
    truth = "1-exp(-x0)"

    def check(expr, target=truth):
        model = compile_expression(target, 1)
        return evaluate_candidate(expr, X, model(X), v, model(v), probe)["diagnoses"]

    assert check(truth) == {}
    assert CLIFFS[0] in check("exp(5*x0)")
    assert CLIFFS[1] in check("-x0")
    assert CLIFFS[1] in check("x0", "-x0")
    assert CLIFFS[2] in check("x0")
    assert CLIFFS[3] in check("0", "sin(5*x0)")
    assert check("x0+x0**8", "x0")[CLIFFS[4]] == "high_mag"
    assert check("x0+1/x0", "x0")[CLIFFS[4]] == "low_mag"
    y, w, p = X[:, 0], v[:, 0], probe[:, 0]
    for params, pred in [([10001], w), ([0.1], -w)]:
        assert CLIFFS[5] in detect_cliffs(X, y, v, w, probe, y, pred, p, theta=params)
    assert CLIFFS[5] in detect_cliffs(X, y, v, w, probe, -y, -w, -p, unstable=True)
    X = np.linspace(-2, 2, 128)[:, None]
    probe = bench.build_probe(X)
    v = X[::2]
    assert check("x0**3", "x0**3") == {}
    assert "Odd" in check("x0**2", "x0**3")[CLIFFS[3]]
    assert "Even" in check("x0", "x0**2")[CLIFFS[3]]


def test_oscillation_requires_multiple_cycles_on_an_even_grid():
    x = np.random.default_rng(2026).permutation(2 * np.pi * np.linspace(0, 1, 48)**2)
    X = x[:, None]
    probe = bench.build_probe(X)
    zero = np.zeros_like(x)

    def oscillates(r):
        return CLIFFS[3] in detect_cliffs(X, r, X, r, probe, zero, zero, np.zeros(len(probe)))

    assert not oscillates(x - x.mean())
    assert not oscillates((x - x.mean())**2 - 0.1)
    assert oscillates(np.sin(4 * x))


def test_extra_crossings_without_a_higher_harmonic_peak_are_ignored():
    x = np.arange(128)
    r = np.sin(2 * np.pi * x / len(x))
    # Two isolated sign flips add four crossings but only bin one has a peak.
    r[[32, 96]] *= -1
    assert not evaluator._structured_residual(x, r)


def test_boundary_detects_a_nearby_pole_despite_an_exact_fit():
    X = np.linspace(1, 2, 128)[:, None]
    expr = "1/(x0-0.66)"
    y = compile_expression(expr, 1)(X)
    result = evaluate_candidate(expr, X, y, X, y, bench.build_probe(X))
    assert result["val_nmse"] == 0
    assert result["diagnoses"][CLIFFS[0]] == (
        "Nonfinite or blowup on extrapolated box (avoid poles/unbounded growth)")


def _row(expr, score, *cliffs):
    return dict(expr=expr, val_nmse=score, cliffs=list(cliffs), diagnoses={})


def test_validation_regression_requires_more_than_2_5_times_the_incumbent():
    tree = CliffTree()
    tree.record_evaluation(_row("x0", 1))
    tree.record_evaluation(_row("x0**2", 2.5))
    assert tree.validation_regressions == 0
    tree.record_evaluation(_row("x0**3", 2.51))
    assert tree.validation_regressions == 1


def test_tree_preseeding_soft_reversal_and_strict_budget():
    tree = CliffTree()
    X = np.linspace(0.1, 4, 120)[:, None]
    probe = bench.build_probe(X)
    tree.seed_prior_cliff(CLIFFS[0], "poly_high_deg", "Check growth.")
    tree.record_evaluation(_row("x0**4", 7, CLIFFS[0]))
    tree.record_evaluation(_row("x0**3", 3, CLIFFS[0]))
    start = perf_counter()
    risk, ids = tree.score_cliff_risk("c0*x0**3", X, probe)
    assert (perf_counter() - start) * 1000 < 3
    assert 0.65 <= risk <= 1 and ids == [CLIFFS[0]]
    assert tree.score_cliff_risk("log(-x0)", X, probe)[0] == 1
    candidates = ["c0*x0**3", "c0+x0", "c0*sin(x0)"]
    risks = [risk, 0.2, 0.1]
    assert allocate_restarts(candidates, risks) == [1, 3, 5]
    counts = tree.allocate_restarts(candidates, risks, first_scores=[0.1, 1, 2])
    assert counts == [3, 3, 3] and tree.soft_promotions == tree.cliff_risk_flags == 1
    assert tree.soft_deprioritizations == 0
    tree.record_evaluation(_row(candidates[0], 0.1))
    node = tree.branches[CLIFFS[0]]["poly_high_deg"]
    assert (node.count, node.best_val_nmse, node.worst_val_nmse) == (1, 3, 7)
    assert node.weakened and tree.cliff_weakening_events == 1
    assert tree.score_cliff_risk(candidates[0], X, probe)[0] < 0.65
    assert len(tree.render_cliff_summary(50)) <= 50
    for risks in itertools.product((0, 0.64, 0.65, 1), repeat=3):
        for budget in range(3, 10):
            counts = allocate_restarts(candidates, risks, budget, [0.3, 0.2, 0.1])
            assert min(counts) >= 1 and sum(counts) == budget


def test_promotions_use_strict_history_and_residual_trials_follow_risk():
    candidates = ["x0", "x0**2", "x0**3"]
    risks = [0.65, 0.2, 0.1]
    assert allocate_restarts(candidates, risks, first_scores=[1, 2, 3]) == [3, 3, 3]
    assert allocate_restarts(candidates, risks, first_scores=[1, 1, 3]) == [1, 3, 5]
    tree = CliffTree()
    tree.top3 = [0.1, 0.2, 0.3]
    for score in (0.3, 0.4):
        assert tree.allocate_restarts(candidates, risks, first_scores=[score, 2, 3]) == [1, 3, 5]
    all_high = [0.65, 0.75, 1]
    assert allocate_restarts(candidates, all_high) == [7, 1, 1]
    counts = tree.allocate_restarts(candidates, all_high, first_scores=[0.25, 2, 3])
    assert counts == [7, 1, 1]
    snapshot = tree.snapshot()
    assert snapshot["cliff_risk_flags"] == 5
    assert snapshot["soft_deprioritizations"] == 4
    assert snapshot["soft_promotions"] == 1


@pytest.mark.parametrize("expr,expected", [
    ("c0 + exp(x0**2)", False), ("exp(+x0**2)", False), ("exp((-x0)**2)", False),
    ("exp(-x0) + x0**2", False), ("1/(1-x0**2)", False),
    ("c0 * exp(-c1 * (x0 - c2)**2)", True), ("exp(-x0**2)", True),
    ("exp(-((x0-c0)/c1)**2)", True), ("1/(c0+(x0-c1)**2)", True),
])
def test_localized_peak_requires_decay(expr, expected):
    matcher = PRINCIPLES["M07_localized_bell_peak"].ast_matcher
    assert matcher(extract_structural_signature(expr)) is expected


def test_empirical_profiles_and_principle_matchers():
    assert len(PRINCIPLES) == 12
    for principle in PRINCIPLES.values():
        template = principle.generic_templates[0]
        expr = template.replace("_i", "0").replace("_j", "1").replace("_k", "2")
        assert principle.ast_matcher(extract_structural_signature(expr))
    x = np.linspace(0, 10, 240)
    for X, y, expected in [(x, x/(1+x), "M03"), (x, np.sin(4*x), "M06"),
                           (x-5, (x-5)**3, "M11")]:
        signature = profile_train_data(X[:, None], y)
        alignment = align_principles(signature)
        assert any(k.startswith(expected) for k in alignment["top_positive"])
        scores = alignment["scores"]
        assert len(scores) == 12 and all(-1 <= score <= 1 for score in scores.values())
        assert all(scores[k] > 0.15 for k in alignment["top_positive"])
        assert all(scores[k] < -0.15 for k in alignment["top_negative"])
        wrong = align_principles(signature, misaligned=True)["top_positive"]
        assert [scores[k] for k in wrong] == sorted(scores.values())[:3]
    X = np.random.default_rng(2026).normal(size=(256, 2))
    assert profile_train_data(X, X[:, 0]*X[:, 1])["nonadditivity_gain"] > 0.8
    assert profile_train_data(X, np.ones(len(X)))["oscillation_score"] == 0


def test_withdrawal_and_discovery_are_evidence_based():
    x = np.linspace(0, 10, 200)
    state = PriorAlignmentState(profile_train_data(x[:, None], x/(1+x)), misaligned=True)
    assert {key[:3] for key in state.initial_ids} == {"M06", "M07", "M12"}
    # The two bad candidates cover three motifs. One fails by repeated cliffs,
    # the other by validation loss alone.
    proposals = [_row("c0*sin(x0)", 25, CLIFFS[3]),
                 _row("c0/(1+x0)*exp(-x0**2)", 50), _row("c0+x0", 1)]
    for turn in range(2):
        state.update_after_turn(proposals, turn == 0)
        for key in state.initial_ids:
            assert state.principles[key]["status"] == ("active" if turn == 0 else "withdrawn")
    assert state.withdrawals_count == 3
    assert all(e["turn"] == 2 for e in state.withdrawal_events)
    assert len({e["reason"] for e in state.withdrawal_events}) == 2
    assert "FALSIFIED" in state.render_prior_summary()
    state.update_after_turn([_row("c0+x0", 0.01)], True)
    assert state.discovery_promotions == 1 and state.prior_matched_candidates == 4


@pytest.mark.parametrize("score,cliffs,expected", [
    (8.99, [CLIFFS[3]], "active"), (9, [CLIFFS[3]], "withdrawn"),
    (12.5, [], "active"), (12.51, [], "withdrawn"),
])
def test_withdrawal_boundaries_against_unaligned_median(score, cliffs, expected):
    x = np.linspace(0, 10, 200)
    state = PriorAlignmentState(profile_train_data(x[:, None], x/(1+x)), misaligned=True)
    principle = state.principles["M06_periodic_trigonometric"]
    proposals = [_row("sin(x0)", score, *cliffs), _row("x0", 1), _row("x0**2", 19)]
    state.update_after_turn(proposals, True)
    assert principle["status"] == "active"
    state.update_after_turn(proposals, False)
    assert principle["status"] == expected


def _events(message, tool=None):
    entries = [
        {"type": "item.completed", "item": {"type": "agent_message", "text": "earlier"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": message}},
        {"type": "turn.completed", "usage": {
            "input_tokens": 110, "cached_input_tokens": 31, "output_tokens": 24}},
    ]
    if tool:
        entries.insert(0, {"type": "item.started", "item": {"type": tool}})
    return "\n".join(map(json.dumps, entries))


def _fake_cli(monkeypatch, replies):
    requests = []
    events = iter(replies)

    def run(command, **kwargs):
        assert command == ["codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check",
                           "--json", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="low"', "-"]
        assert kwargs["timeout"] == 120 and kwargs["capture_output"] and kwargs["text"]
        assert "env" not in kwargs and len(kwargs["input"]) <= 3000
        requests.append(kwargs["input"])
        return SimpleNamespace(returncode=0, stdout=next(events))

    monkeypatch.setattr(client.subprocess, "run", run)
    return requests


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_live_syntax_repair_and_inclusive_billing(monkeypatch, tmp_path):
    valid = client._mock_response("", 2, 0)
    unsafe = valid.replace("c0+100*x0**6", "open(x0)")
    requests = _fake_cli(monkeypatch, [_events("bad"), _events(unsafe),
                                       _events("```json\n" + valid + "\n```")])
    result = runner.run_one(bench.SUBSET_CANARY[0], runner.ARMS[0], tmp_path, turns=1)
    assert len(requests) == result["call_count"] == 3
    assert tuple(result[k] for k in client.TOKENS) == (330, 93, 72)
    row, = _read(next((tmp_path / "traces").glob("*.jsonl")))
    assert [a["status"] for a in row["attempts"]] == ["syntax_error", "syntax_error", "accepted"]
    assert [a["prompt"] for a in row["attempts"]] == requests
    for i, error in enumerate(("Missing JSON object", "Unsupported syntax, literal, variable or function")):
        assert row["attempts"][i]["parse_error"] == error
        assert requests[i + 1] == (
            f"Repair ({error}). Follow exact JSON schema & expression grammar.\n" + requests[0])
    assert all("open(" not in p for p in requests)
    assert row["raw_response"].startswith("```json") and row["tool_activity"] is False
    report = analyze.analyze(tmp_path)
    assert report["arms"][runner.ARMS[0]]["input_tokens"] == 330
    assert client.parse_codex_events(_events("a") + "\n" + _events("b"))["input_tokens"] == 220
    row["attempts"][1]["parse_error"] = row["attempts"][0]["parse_error"]
    with pytest.raises(ValueError, match="Invalid call ledger"):
        runner._validate_turn(row)


def test_repair_prompt_bounds_and_normalizes_the_error():
    error = "  Bad\n\texpression   " + "x" * 100
    prefix = f"Repair (Bad expression {'x' * 50}). Follow exact JSON schema & expression grammar.\n"
    assert len(prefix) <= runner.REPAIR_RESERVE == 130
    prompt = "p" * (3000 - runner.REPAIR_RESERVE)
    assert client.repair_prompt(prompt, error) == prefix + prompt
    assert client.repair_prompt("p" * 3000, error) == prefix + "p" * (3000 - len(prefix))


@pytest.mark.parametrize("tool", ["command_execution", "file_change", "mcp_tool_call",
                                  "image_generation", "web_search_call", "unknown_item"])
def test_tool_activity_aborts_without_retry_and_stays_visible(tool, tmp_path, monkeypatch):
    assert client.parse_codex_events(_events("{}", tool))["tool_activity"] is True
    requests = _fake_cli(monkeypatch, [_events("{}", tool)])
    for resume in (False, True):
        with pytest.raises(RuntimeError, match="Tool activity"):
            runner.run_one(bench.SUBSET_CANARY[0], runner.ARMS[0], tmp_path, turns=1, resume=resume)
    assert len(requests) == 1
    row, = _read(next((tmp_path / "traces").glob("*.jsonl")))
    call, = row["attempts"]
    assert call["tool_activity"] and call["status"] == "rejected" and call["input_tokens"] == 110
    with pytest.raises(ValueError, match="Incomplete"):
        analyze.analyze(tmp_path)


@pytest.mark.parametrize("kind", ["agent_message", "reasoning", "error"])
def test_safe_cli_items_do_not_flag_tools(kind):
    assert client.parse_codex_events(_events("{}", kind))["tool_activity"] is False


def test_bounded_failures(monkeypatch):
    requests = _fake_cli(monkeypatch, [_events("[]")] * 3)
    attempts = []
    for _ in range(2):
        with pytest.raises(ValueError, match="exhausted"):
            client.propose("Infer y", 1, 0, attempts=attempts)
    assert len(attempts) == len(requests) == 3
    assert client.parse_codex_events("")["error"]
    with pytest.raises(ValueError):
        client.parse_candidates(json.dumps({"candidates": [{"expr": "x0", "rationale": ""}]*3}), 1)
    with pytest.raises(ValueError):
        client.propose("x" * 3001, 1, 0)


def test_incomplete_billing_is_never_recorded_as_zero(monkeypatch):
    def time_out(*args, **kwargs):
        raise client.subprocess.TimeoutExpired(client.COMMAND, 120)

    monkeypatch.setattr(client.subprocess, "run", time_out)
    attempts = []
    with pytest.raises(RuntimeError, match="timed out"):
        client.propose("Infer y", 1, 0, attempts=attempts)
    assert len(attempts) == 1 and attempts[0]["status"] == "rejected"
    assert all(attempts[0][k] is None for k in client.TOKENS)


def test_inconsistent_ledgers_fail_closed(tmp_path):
    runner.run_one(bench.SUBSET_CANARY[0], runner.ARMS[0], tmp_path, turns=1, mock=True)
    path = next((tmp_path / "traces").glob("*.jsonl"))
    original = json.loads(path.read_text())
    for fields in [{"input_tokens": 1}, {"bfgs_restarts_used": 10}, {"turn": 3}, {"fit_status": "fitting"}]:
        path.write_text(json.dumps({**original, **fields}) + "\n")
        with pytest.raises(ValueError, match="Inconsistent"):
            analyze.analyze(tmp_path)
    original["candidates"][0]["expr"] = "c0*x0"
    path.write_text(json.dumps(original) + "\n")
    with pytest.raises(ValueError, match="Inconsistent fitted proposals"):
        analyze.analyze(tmp_path)
    with pytest.raises(ValueError, match="Inconsistent fitted proposals"):
        runner.run_one(bench.SUBSET_CANARY[0], runner.ARMS[0], tmp_path, turns=1, mock=True, resume=True)


def test_resume_rejects_shorter_search(tmp_path):
    p, arm = bench.SUBSET_CANARY[0], runner.ARMS[0]
    runner.run_one(p, arm, tmp_path, turns=2, mock=True)
    with pytest.raises(ValueError, match="fewer turns"):
        runner.run_one(p, arm, tmp_path, turns=1, mock=True, resume=True)


def test_interrupted_turn_reuses_received_proposal_and_completed_prefix(monkeypatch, tmp_path):
    p, arm = bench.SUBSET_CANARY[0], runner.ARMS[4]
    out = tmp_path / "partial"
    runner.run_one(p, arm, out, turns=1, mock=True)
    path = next((out / "traces").glob("*.jsonl"))
    prefix = path.read_bytes()
    with monkeypatch.context() as m:
        def crash_after_acceptance(*args, **kwargs):
            client.propose(*args, **kwargs)
            raise InterruptedError

        m.setattr(runner, "propose", crash_after_acceptance)
        with pytest.raises(InterruptedError):
            runner.run_one(p, arm, out, turns=2, mock=True, resume=True)
    assert _read(path)[1]["status"] == "pending"
    with monkeypatch.context() as m:
        m.setattr(client, "_request", lambda *args: pytest.fail("Duplicate request"))
        runner.run_one(p, arm, out, turns=2, mock=True, resume=True)
    resumed = runner.run_one(p, arm, out, turns=4, mock=True, resume=True)
    reference = runner.run_one(p, arm, tmp_path / "whole", turns=4, mock=True)
    assert path.read_bytes().startswith(prefix)
    for k in ["cliff_tree", "prior_alignment", "call_count", "bfgs_restarts_used"]:
        assert resumed[k] == reference[k]
    assert resumed["best"]["theta"] == reference["best"]["theta"]
    assert [r["prompt"] for r in _read(path)] == [
        r["prompt"] for r in _read(next((tmp_path / "whole/traces").glob("*.jsonl")))]
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run_one(p, arm, out, turns=4, resume=True)
    with pytest.raises(FileExistsError):
        runner.run_one(p, arm, out, turns=4, mock=True)


@pytest.mark.parametrize("arm", runner.ARMS)
def test_interrupted_holdout_reuses_fits_without_extra_optimizer_calls(arm, monkeypatch, tmp_path):
    p = bench.SUBSET_CANARY[0]
    reference = runner.run_one(p, arm, tmp_path / "reference", turns=1, mock=True)
    # Wrap the scipy.optimize.minimize binding used by the evaluator, keeping real fits.
    optimizer = Mock(wraps=evaluator.minimize)
    monkeypatch.setattr(evaluator, "minimize", optimizer)
    with monkeypatch.context() as m:
        m.setattr(runner, "holdout_metrics", Mock(side_effect=InterruptedError))
        with pytest.raises(InterruptedError):
            runner.run_one(p, arm, tmp_path, turns=1, mock=True)
    path = next((tmp_path / "traces").glob("*.jsonl"))
    pending, = _read(path)
    assert pending["status"] == "pending" and pending["fit_status"] == "fitted"
    assert optimizer.call_count == pending["bfgs_restarts_used"] == 9
    assert len(pending["fitted_candidates"]) == 3
    monkeypatch.setattr(client, "_request", lambda *args: pytest.fail("Duplicate request"))
    resumed = runner.run_one(p, arm, tmp_path, turns=1, mock=True, resume=True)
    completed, = _read(path)
    assert optimizer.call_count == resumed["bfgs_restarts_used"] == completed["bfgs_restarts_used"] == 9
    for saved, result in zip(pending["fitted_candidates"], completed["candidates"], strict=True):
        assert saved == {k: result[k] for k in saved}
    for key in ("cliff_tree", "prior_alignment", "call_count"):
        assert resumed[key] == reference[key]


def test_interrupted_optimizer_fails_closed(monkeypatch, tmp_path):
    p, arm = bench.SUBSET_CANARY[0], runner.ARMS[4]
    minimize = evaluator.minimize

    def interrupt(*args, **kwargs):
        minimize(*args, **kwargs)
        raise InterruptedError

    optimizer = Mock(side_effect=interrupt)
    monkeypatch.setattr(evaluator, "minimize", optimizer)
    with pytest.raises(InterruptedError):
        runner.run_one(p, arm, tmp_path, turns=1, mock=True)
    path = next((tmp_path / "traces").glob("*.jsonl"))
    pending, = _read(path)
    assert pending["fit_status"] == "fitting" and "fitted_candidates" not in pending
    with pytest.raises(RuntimeError, match="Unresolved fit"):
        runner.run_one(p, arm, tmp_path, turns=1, mock=True, resume=True)
    assert _read(path) == [pending]
    # A legacy accepted proposal cannot prove that fitting never started.
    del pending["fit_status"]
    path.write_text(json.dumps(pending) + "\n")
    with pytest.raises(RuntimeError, match="Unresolved fit"):
        runner.run_one(p, arm, tmp_path, turns=1, mock=True, resume=True)
    assert optimizer.call_count == 1


def test_holdout_perturbation_never_changes_search(tmp_path, monkeypatch):
    key, arm = bench.SUBSET_CANARY[0], runner.ARMS[4]
    original = bench.load_problem(key)
    changed = replace(original, X_test_ood=-original.X_test_ood, y_test_ood=original.y_test_ood+500,
                      X_test_id=original.X_test_id+10, y_test_id=-original.y_test_id)
    traces = []
    for i, problem in enumerate([original, changed]):
        monkeypatch.setattr(runner, "load_problem", lambda _: problem)
        out = tmp_path / str(i)
        runner.run_one(key, arm, out, turns=3, mock=True)
        traces.append(_read(next((out / "traces").glob("*.jsonl"))))
    assert traces[0][0]["candidates"][2]["test_ood_nmse"] != traces[1][0]["candidates"][2]["test_ood_nmse"]
    for left, right in zip(*traces):
        for key in ("prompt", "cliff_tree", "prior_alignment"):
            assert left[key] == right[key]
        for a, b in zip(left["candidates"], right["candidates"]):
            for key in set(a) - {"test_id_nmse", "test_ood_nmse", "eval_ms"}:
                assert a[key] == b[key]


def test_prompt_budget_and_arm_boundaries():
    p = bench.load_problem(bench.SUBSET_FULL[0])
    history = [_row(f"c0+x0+{i}", i) for i in reversed(range(10))]
    for arm in runner.ARMS:
        search = runner._Search(arm, p)
        prompt = runner.build_prompt(p, arm, history, search.tree, search.prior)
        assert "Max 150 AST nodes and 150 chars per expression." in prompt
        assert ("K_human" in prompt) == (arm in runner.PRIOR_ARMS)
        assert ("\nT-\n" in prompt) == (arm in runner.TREE_ARMS)
        assert ("Worst expressions" in prompt) == (arm == runner.ARMS[1])
        assert ("c0+x0+4" in prompt) == (arm == runner.ARMS[0])
        assert ("c0+x0+5" in prompt) == (arm == runner.ARMS[1])
        long = [_row("x0+" + str(i)*147, i) for i in range(1, 10)]
        assert len(runner.build_prompt(p, arm, long, search.tree, search.prior)) <= 3000 - 130
    with pytest.raises(AssertionError, match="identifier"):
        runner.build_prompt(p, runner.ARMS[0], [_row("x0 # HaHN", 1)])


def test_two_problems_all_arms_mock_end_to_end(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("Mock attempted a live call")

    monkeypatch.setattr(client.subprocess, "run", no_network)
    problems = [bench.SUBSET_FULL[1], bench.SUBSET_FULL[12]]
    runs = runner.run_experiment(problems, runner.ARMS, tmp_path, turns=5, workers=2, mock=True)
    paths = sorted((tmp_path / "traces").glob("*.jsonl"))
    assert len(paths) == len(runs) == len(list((tmp_path / "summaries").glob("*.json"))) == 12
    seen = set()
    for path in paths:
        rows = _read(path)
        assert len(rows) == 5
        for turn, row in enumerate(rows, 1):
            assert row["turn"] == turn and row["status"] == "completed"
            assert row["prompt_chars"] == len(row["prompt"]) <= 3000
            assert all(s not in row["prompt"].lower() for s in runner.SPOILERS)
            assert not row["tool_activity"] and all(row[k] == 0 for k in client.TOKENS)
            assert row["bfgs_restarts_used"] == sum(r["bfgs_restarts_used"] for r in row["candidates"]) == 9
            assert len(row["parsed_candidates"]) == len(row["candidates"]) == 3
            for result in row["candidates"]:
                assert 1 <= result["bfgs_restarts_used"] <= 7
                assert 0 <= result["cliff_risk"] <= 1
                for k in ("train_nmse", "val_nmse", "test_id_nmse", "test_ood_nmse", "eval_ms"):
                    assert np.isfinite(result[k])
                seen.update(result["cliffs"])
        best = min((r for row in rows for r in row["candidates"]), key=lambda r: r["val_nmse"])
        assert json.loads((tmp_path / "summaries" / (path.stem + ".json")).read_text())["best"] == best
    assert seen == set(CLIFFS)
    before = [p.stat().st_mtime_ns for p in paths]
    assert runner.run_experiment(problems, runner.ARMS, tmp_path, turns=5, mock=True,
                                 workers=3, resume=True) == runs
    assert before == [p.stat().st_mtime_ns for p in paths]
    analyze.main(["--run-dir", str(tmp_path)])
    report = json.loads((tmp_path / "summary_metrics.json").read_text())
    markdown = (tmp_path / "summary_report.md").read_text()
    assert "Mechanism activation audit" in markdown and "Risk flags | Deprioritizations" in markdown
    assert "Median log10 OOD ratio" in markdown
    assert set(report["arms"]) == set(runner.ARMS)
    counts = report["mechanisms"][runner.ARMS[4]]
    for metric in (*analyze.TREE_KEYS[:6], "prior_matched_candidates", "withdrawals_count"):
        assert counts[metric] > 0
    screened = [r for path in paths for row in _read(path) if row["arm"] == runner.ARMS[4]
                for r in row["candidates"]]
    assert counts["cliff_risk_flags"] == sum(r["cliff_risk"] >= 0.65 for r in screened)
    assert counts["soft_deprioritizations"] == sum(r["allocated_restarts"] < 3 for r in screened)
    assert report["activation_count"] > 0 and report["misaligned_control"]["withdrawal_rate"] > 0
    pair = report["paired"][runner.ARMS[4]][runner.ARMS[0]]
    assert pair["n"] == 2 and np.isfinite(pair["median_log10_ood_ratio"])
    assert report["arms"][runner.ARMS[0]]["mean_bfgs_restarts"] == 45
    with pytest.raises(ValueError):
        runner.run_experiment(problems, runner.ARMS, tmp_path, workers=4)


def test_paired_statistics_and_unequal_turn_exclusion():
    def group(scores):
        return {i: {"best": {"test_ood_nmse": score}, "turns": 10} for i, score in enumerate(scores)}

    a, b = group(range(7)), group(range(1, 8))
    b[6]["turns"] = 9
    result = analyze._paired(a, b)
    assert result["n"] == result["wins"] == 6 and result["unequal_turns"] == 1
    expected = np.median([np.log10((i + 1e-12) / (i + 1 + 1e-12)) for i in range(6)])
    assert result["median_log10_ood_ratio"] == pytest.approx(expected)
    assert analyze._paired(b, a)["median_log10_ood_ratio"] == pytest.approx(-expected)
    assert analyze._paired(a, {})["median_log10_ood_ratio"] is None
    assert analyze._paired(group([PENALTY]), group([0]))["median_log10_ood_ratio"] == 312
    assert 0 < result["wilcoxon_p"] < 0.05
    assert analyze._paired(a, a)["wilcoxon_p"] == 1.0
    assert analyze._paired(group([1]), group([2]))["wilcoxon_p"] is None


def test_solve_thresholds_are_strict(tmp_path):
    runner.run_one(bench.SUBSET_CANARY[0], runner.ARMS[0], tmp_path, turns=2, mock=True)
    rows = _read(next((tmp_path / "traces").glob("*.jsonl")))
    for turn, loss in zip(rows, [1e-4, 1e-2], strict=True):
        for result in turn["candidates"]:
            result.update(val_nmse=1 / turn["turn"], test_ood_nmse=loss)
    first = runner._summary(rows[:1])
    second = runner._summary(rows)
    assert first["turns_to_solve"] is second["turns_to_solve"] is None
    rates = analyze._aggregate({"first": first, "second": second})
    assert rates["ood_solve_1e-4"] == 0 and rates["ood_solve_1e-2"] == 0.5
    rows[1]["candidates"][0]["test_ood_nmse"] = 0.99e-4
    assert runner._summary(rows)["turns_to_solve"] == 2
