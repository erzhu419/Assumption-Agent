"""Offline Path B invariants, numerical checks and end-to-end replay."""

import json
import os
import socket
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from hegel_bidir_sr import evaluator
from hegel_bidir_sr.active_dev.canonical_scope import (
    assign_region, extract_canonical_scopes, extract_edit_scope,
)
from hegel_bidir_sr.active_dev.dev_panels import real_exposed16, synth_dev24
from hegel_bidir_sr.active_dev.policies import (
    POLICIES, CandidateBank, Split, _distinct_points, _flat_table, _hierarchy, acquisition_scores,
    clipped_loss, group_evidence, run_policy, terminal_selector, verify_equivalence,
)
from hegel_bidir_sr.active_dev.run_feasibility import practical_comparison, run_feasibility


@pytest.mark.parametrize("first,second", [
    ("x0 + c0*cos(x1)/x0", "x0 + c0*(1/x0)*cos(x1)"),
    ("c0 + c1*x0 + c2*x0**2", "c2*x0**2 + c1*x0 + c0"),
    ("(a + b)*x0", "a*x0 + b*x0"),
])
def test_rewrites_preserve_scopes_and_edit_context(first, second):
    a, b = (extract_canonical_scopes(expr, 2) for expr in (first, second))
    assert a == b
    ref = extract_canonical_scopes("x1", 2)
    assert extract_edit_scope(a, ref) == extract_edit_scope(b, ref)
    assert all(isinstance(label, str) and label for label in extract_edit_scope(a, ref))


def test_scope_axes_and_domain_restrictions():
    scopes = extract_canonical_scopes("x0 + c0*cos(x1)/x0", 2)
    assert scopes["active_vars"] == ("x0", "x1")
    assert scopes["singular_vars"] == ("x0",)
    assert isinstance(scopes["operator_axis_pairs"], frozenset)
    assert {("trig", ("x1",)), ("reciprocal", ("x0",))} <= scopes["operator_axis_pairs"]
    assert scopes["complexity_mdl"] > extract_canonical_scopes("x0", 2)["complexity_mdl"]
    for expr in ("log(x1)", "sqrt(x1)", "tan(x1)", "x1**-2"):
        assert extract_canonical_scopes(expr, 2)["singular_vars"] == ("x1",)
    for expr, op, axes in (
        ("1/(1+x0)", "rational_denom", ("x0",)), ("exp(-x0)", "exp_decay", ("x0",)),
        ("x0**3", "poly_deg>=3", ("x0",)), ("tanh(x1)", "sigmoidal", ("x1",)),
        ("x0*x1", "cross_prod", ("x0", "x1")), ("log(x0)", "log", ("x0",)),
        ("sqrt(x0)", "power_frac", ("x0",)),
    ):
        assert (op, axes) in extract_canonical_scopes(expr, 2)["operator_axis_pairs"]


@pytest.mark.parametrize("expr", [
    "__import__('os')", "x0.real", "x0[0]", "(lambda: x0)()", "x2", "1e999",
])
def test_scope_parser_rejects_unsafe_or_undeclared_inputs(expr):
    with pytest.raises(ValueError):
        extract_canonical_scopes(expr, 2)


def test_regions_depend_only_on_training_box():
    train = np.array([[-1., -10.], [1., 10.]])
    points = np.array([[-1., 10.], [-1.2, 0.], [0., 12.], [1.1, -11.], [10., 0.]])
    expected = ["interior", "low_edge", "high_edge", "outer_multi", "outer_multi"]
    np.testing.assert_array_equal(assign_region(points, train), expected)
    for point, label in zip(points, expected, strict=True):
        assert assign_region(point[None], train)[0] == label
    np.testing.assert_array_equal(
        assign_region(np.array([[-100.], [0.], [100.]]), train[:, :1]),
        ["low_edge", "interior", "high_edge"],
    )


def _toy_bank():
    def split(values, *, square=False):
        x = np.array(values, dtype=float)
        predictions = np.stack((x + 5e-10, x, x, x**2, np.sin(x)))
        return Split(x[:, None], x**2 if square else x, predictions, np.zeros_like(predictions))

    return CandidateBank(
        "toy", "fixture", "synthetic", np.array([[-1.], [1.]]), np.array([-1., 1.]),
        ("c0*x0+c1", "x0", "x0", "x0**2", "sin(x0)"),
        split([-.7, .2]), split([-.5, .5]), split([-3., -2., 1.5, 4.], square=True),
        split([2.5, 3.], square=True),
    )


def test_shared_representatives_and_terminal_parity():
    bank = _toy_bank()
    # Prefer the shorter second proposal and break its tie with the third by order.
    assert set(bank.representatives) == {1, 3, 4}
    assert set(POLICIES) == {"passive_val", "space_filling", "flat_qbc", "flat_local",
                             "hegel_bidir_active", "sham_hierarchy"}
    assert terminal_selector(bank, ()) == 1
    assert terminal_selector(bank, (3, 2, 1, 0)) == 3
    for policy in POLICIES:
        result = run_policy(bank, policy, 4)
        if policy == "passive_val":
            assert result.queries == () and result.winner == 1
        else:
            assert sorted(result.queries) == [0, 1, 2, 3]
            assert result.winner == 3


@pytest.mark.parametrize("split", ["feedback_val", "query_pool"])
def test_deduplication_requires_agreement_on_both_splits(split):
    bank = _toy_bank()
    original = getattr(bank, split)
    predictions = original.predictions.copy()
    predictions[0, -1] += 1e-9
    perturbed = replace(bank, **{split: replace(original, predictions=predictions)})
    assert set(perturbed.representatives) == {0, 1, 3, 4}


def test_terminal_uses_equal_split_weight_and_never_clips_invalid_predictions():
    bank = _toy_bank()
    # One acquired row and many selection rows still carry equal total weight.
    val = bank.selection_val
    repeated = Split(*(np.repeat(values, 50, axis=axis) for values, axis in (
        (val.X, 0), (val.y, 0), (val.predictions, 1), (val.variances, 1))))
    bank = replace(bank, selection_val=repeated)
    assert terminal_selector(bank, (2,)) == 3
    predictions = repeated.predictions.copy()
    predictions[3, 0] = np.nan
    invalid = replace(bank, selection_val=replace(repeated, predictions=predictions))
    assert terminal_selector(invalid, (2,)) != 3


def test_eval_ood_is_invisible_and_query_targets_are_revealed_sequentially():
    bank = _toy_bank()
    holdout = bank.eval_ood
    altered = replace(bank, eval_ood=Split(
        holdout.X * -1e8, holdout.y + 1e12, np.full_like(holdout.predictions, np.nan),
        np.full_like(holdout.variances, np.inf)))
    selection = replace(bank, selection_val=replace(bank.selection_val, y=np.full(2, 1e6)))
    for policy in POLICIES:
        result = run_policy(bank, policy, 3)
        replay = run_policy(altered, policy, 3)
        assert (replay.queries, replay.winner) == (result.queries, result.winner)
        assert run_policy(selection, policy, 3).queries == result.queries
        y = bank.query_pool.y.copy()
        y[[i for i in range(len(y)) if i not in result.queries]] = -1e12
        changed = replace(bank, query_pool=replace(bank.query_pool, y=y))
        replay = run_policy(changed, policy, 3)
        assert (replay.queries, replay.winner) == (result.queries, result.winner)


def test_loss_cap_and_weighted_disagreement_match_formula():
    predictions = np.array([[1., 12., np.inf, np.nan, 1e300]])
    np.testing.assert_array_equal(clipped_loss(predictions, np.zeros(5), 4.),
                                  [[.25, 10., 10., 10., 10.]])
    pred = np.array([[0., 0.], [1., 100.], [3., 5.]])
    var = np.array([[0., .2], [.1, .2], [.2, .3]])
    loss = np.array([[0., .25], [.5, .5], [.25, 0.]])
    weight = np.exp(-4 * loss)
    weight /= weight.sum(axis=0)
    for noise in (0., .1):
        expected = sum(
            weight[i] * weight[j] * np.minimum(100., (pred[i] - pred[j])**2)
            / (max(noise, .0004) + var[i] + var[j] + .000004)
            for i, j in ((0, 1), (0, 2), (1, 2))
        )
        np.testing.assert_allclose(acquisition_scores(pred, var, loss, 4., noise), expected)
    pred[1] = [np.nan, np.inf]
    assert np.isfinite(acquisition_scores(pred, var, loss, 4., 0.)).all()


def test_degenerate_disagreement_uses_maximin_without_replacement():
    bank = _toy_bank()
    identical = replace(bank.query_pool, predictions=np.zeros_like(bank.query_pool.predictions))
    bank = replace(bank, query_pool=identical)
    assert len(bank.representatives) > 1
    for policy in POLICIES:
        if policy != "passive_val":
            assert run_policy(bank, policy, 4).queries == (3, 0, 1, 2)


def test_each_group_counts_distinct_observations_once():
    for copies in (1, 6):
        labels = ["motif"] * copies + ["other"]
        losses = np.array([[3.]] * copies + [[7.]])
        assert group_evidence(losses, labels) == {"motif": (3., 1), "other": (7., 1)}
    losses = np.array([[1., 2.], [5., 4.], [2., 6.]])
    assert group_evidence(losses, ["a", "a", "b"]) == {"a": (6., 2), "b": (8., 2)}
    points, averaged = _distinct_points(np.array([[1.], [1.]]), losses)
    assert len(points) == 1
    assert group_evidence(averaged, ["a", "a", "b"]) == {"a": (3., 1), "b": (4., 1)}


def test_global_prior_empty_region_and_flat_kernel():
    bank = _toy_bank()
    committee = bank.committee
    feedback = committee.feedback.mean(axis=1)
    point = clipped_loss(committee.predictions[:, 0], bank.query_pool.y[0], bank.train_var)
    prior = 0.5 * (feedback + point)
    for policy in ("flat_qbc", "sham_hierarchy", "hegel_bidir_active"):
        estimate = committee._estimate(policy, [0], [bank.query_pool.y[0]], False)
        # The only purchased response was below the box. The high edge is empty.
        np.testing.assert_allclose(estimate[:, -1], prior)

    # Directly sum the flat kernel over observed point / candidate pairs.
    values = committee._estimate("flat_local", [0], [bank.query_pool.y[0]], False)
    same, other = committee.similarities
    np.testing.assert_allclose(same.sum(axis=1), 1.)
    assert np.all(other < same)
    weighted, mass = 2 * prior[0], 2.
    for t, x in enumerate([-.7, .2, -3.]):
        for i in range(len(prior)):
            weight = np.exp(-0.5 * (x + 2)**2) * (same if t == 2 else other)[0, i]
            weighted += weight * (point[i] if t == 2 else committee.feedback[i, t])
            mass += weight
    assert values[0, 1] == pytest.approx(weighted / mass)


def test_hierarchy_shrinks_each_level_and_sham_preserves_joint_labels():
    losses = np.array([[1.], [5.], [9.], [1.]])
    labels = [("m", "a"), ("m", "a"), ("m", "b"), ("n", "a")]
    prior = np.full(4, 2.)
    # For the first candidate the means are 4 (region), 5 (motif), 3 (context), 1 (direct).
    expected = prior[0]
    for evidence in (4., 5., 3., 1.):
        expected = (evidence + 2 * expected) / 3
    nested = _hierarchy(losses, labels, prior)
    assert nested[0] == pytest.approx(expected)
    np.testing.assert_array_equal(nested, _flat_table(losses, labels, prior))
    committee = _toy_bank().committee
    perm = np.random.default_rng(2026).permutation(len(committee.labels))
    assert committee.sham == [committee.labels[i] for i in perm]


def test_practical_margins_invalid_ties_and_exact_one_sided_tail():
    a = [8., 1., 0., 1e300, np.inf, .99e-4, 1.]
    b = [10., np.inf, .99e-4, 2., 1e300, 1.25e-4, 1.24]
    stats = practical_comparison(a, b)
    assert (stats["wins"], stats["ties"], stats["losses"], stats["net"]) == (3, 3, 1, 2)
    assert stats["p"] == pytest.approx(5 / 16)
    assert practical_comparison(a, a)["p"] == 1.


def test_saved_restart_replay_and_flat_table_equivalence():
    banks = list(real_exposed16(limit=2))
    bank = banks[0]
    assert {item.arm for item in banks} == {"arm0_base_pos", "arm1_raw_reflect"}
    for key in ("feedback_val", "selection_val", "query_pool", "eval_ood"):
        left, right = (getattr(item, key) for item in banks)
        np.testing.assert_array_equal(left.X, right.X)
        np.testing.assert_array_equal(left.y, right.y)
    for a, b in ((bank.feedback_val, bank.selection_val), (bank.query_pool, bank.eval_ood)):
        assert set(map(tuple, a.X)).isdisjoint(map(tuple, b.X))
    traces = Path(evaluator.__file__).parent / "runs/live_pilot_v2/traces"
    first = next(traces.glob(f"P01_*__{bank.arm}.jsonl"))
    rows = [json.loads(line) for line in first.read_text().splitlines()]
    candidates = [c for row in rows for c in row["candidates"]]
    assert len(candidates) == len(bank.expressions) == 30
    assert tuple(c["expr"] for c in candidates) == bank.expressions
    candidate = candidates[0]
    model = evaluator.compile_expression(candidate["expr"], bank.X_train.shape[1])
    for split in (bank.feedback_val, bank.selection_val, bank.query_pool, bank.eval_ood):
        np.testing.assert_allclose(split.predictions[0], model(split.X, candidate["theta"]))
        restarts = [model(split.X, theta) for theta in candidate["restart_thetas"]]
        np.testing.assert_allclose(split.variances[0], np.var(restarts, axis=0))
    for bank in banks:
        assert verify_equivalence(bank)
        hierarchy, table = (run_policy(bank, "hegel_bidir_active", 8, flat_table=flat)
                            for flat in (False, True))
        assert np.asarray((*hierarchy.queries, hierarchy.winner), dtype="<i8").tobytes() == (
            np.asarray((*table.queries, table.winner), dtype="<i8").tobytes())


def test_synthetic_split_sizes_regions_and_disjoint_support():
    for dimension, bank in zip((1, 2, 3), synth_dev24(limit=3), strict=True):
        parts = bank.feedback_val, bank.selection_val, bank.query_pool, bank.eval_ood
        assert bank.X_train.shape == (120, dimension)
        assert [len(part.y) for part in parts] == [40, 40, 128, 256]
        X = np.vstack([bank.X_train, *(part.X for part in parts)])
        assert len(np.unique(X, axis=0)) == len(X)
        regions = {"low_edge", "high_edge"}
        if dimension > 1:
            regions.add("outer_multi")
        assert set(assign_region(bank.query_pool.X, bank.X_train)) == regions
        assert verify_equivalence(bank)


def test_offline_six_bank_smoke(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline replay attempted a network request or external command")

    # The repository's live client launches Codex through subprocess.run.
    for target, name in ((socket.socket, "connect"), (socket.socket, "connect_ex"),
                         (socket, "getaddrinfo"), (os, "system"), (subprocess, "run")):
        monkeypatch.setattr(target, name, forbidden)
    minimize = evaluator.minimize
    starts = []

    def count_starts(*args, **kwargs):
        starts.append(kwargs["method"])
        return minimize(*args, **kwargs)

    monkeypatch.setattr(evaluator, "minimize", count_starts)
    start = perf_counter()
    run_feasibility(tmp_path, real_limit=3, synth_limit=3)
    assert perf_counter() - start < 5
    assert starts == ["L-BFGS-B"] * (3 * 30 * 3)
    report = (tmp_path / "report.md").read_text()
    assert "EXPOSED-16 DEV DIAGNOSTIC ONLY" in report
    metrics = json.loads((tmp_path / "metrics.json").read_text(), parse_constant=pytest.fail)
    assert metrics["primary_budget"] == 4
    assert set(metrics["panels"]) == {"real_exposed16", "synth_dev24"}
    for panel in metrics["panels"].values():
        assert sum(group["n"] for group in panel.values()) == 3
        for group in panel.values():
            assert len(group["episodes"]) == group["n"]
            assert set(group["budgets"]) == {"1", "2", "4", "8"}
            for key, summary in group["budgets"].items():
                assert set(summary["policies"]) == set(POLICIES) | {"oracle_bank"}
                runs = [episode["budgets"][key] for episode in group["episodes"]]
                for rival in ("flat_qbc", "flat_local"):
                    counts = summary["comparisons"][rival]
                    assert counts["wins"] + counts["ties"] + counts["losses"] == group["n"]
                    changed = sum(row[rival]["queries"] != row["hegel_bidir_active"]["queries"]
                                  for row in runs)
                    assert counts["action_divergence_rate"] == pytest.approx(changed / group["n"])
                    assert counts["different_winners"] == sum(
                        row[rival]["winner"] != row["hegel_bidir_active"]["winner"] for row in runs)
                for episode, row in zip(group["episodes"], runs, strict=True):
                    oracle = row["oracle_bank"]["eval_ood_nmse"]
                    winners = {}
                    for policy in POLICIES:
                        queries = row[policy]["queries"]
                        expected = 0 if policy == "passive_val" else int(key)
                        assert len(queries) == len(set(queries)) == expected
                        assert queries == episode["budgets"]["8"][policy]["queries"][:expected]
                        winner = row[policy]["winner"]
                        assert winner in episode["representatives"]
                        assert winners.setdefault(tuple(sorted(queries)), winner) == winner
                        risk = row[policy]["eval_ood_nmse"]
                        assert risk is None or (oracle is not None and oracle <= risk)
