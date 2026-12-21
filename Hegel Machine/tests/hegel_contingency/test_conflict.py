import unittest
from dataclasses import replace
from math import inf, nan

from hegel_contingency.conflict import (
    ConflictWorld, FrozenGrouping, compute_minimax_regret, detect_joint_conflict,
    rank_predicate_splits,
)


def world(name, acceptable, **predicates):
    losses = {p: float(p not in acceptable) for p in "abc"}
    return ConflictWorld(name, "root-" + name, "approach", losses,
                         frozenset(acceptable), predicates)


class GroupingTests(unittest.TestCase):
    def test_bin_boundaries_and_frozen_schema(self):
        edges = {"range": [3., 6.], "speed": [10.]}
        grouping = FrozenGrouping(edges)
        features = {"speed": 11., "range": 3.}
        key = grouping.group_key(features)
        self.assertEqual(key, grouping.group_key({"range": 5.99, "speed": 10.}))
        self.assertNotEqual(key, grouping.group_key({"speed": 11., "range": 2.99}))
        self.assertEqual(key, FrozenGrouping(dict(reversed(edges.items()))).group_key(features))
        edges["range"][1] = 7.
        self.assertEqual(key, grouping.group_key(features))
        self.assertNotEqual(key, FrozenGrouping(edges).group_key(features))
        for bad in ({"speed": 10.}, dict(features, range=nan), dict(features, speed=False)):
            with self.assertRaises(ValueError):
                grouping.group_key(bad)
        for cuts in ([1., 1.], [2., 1.], [inf], []):
            with self.assertRaises(ValueError):
                FrozenGrouping({"range": cuts})

    def test_exact_twins_kept_separate_and_unsplittable(self):
        grouping = FrozenGrouping({"range": [3.]})
        features = {"range": 5.}
        twins = grouping.group_key(features, twin_id="shared-prefix")
        self.assertNotEqual(twins, grouping.group_key(features))
        self.assertNotEqual(twins, grouping.group_key(features, twin_id="another-prefix"))
        a = replace(world("1", "a", cue=True), group_key=twins)
        b = replace(world("2", "b", cue=True), group_key=twins)
        self.assertTrue(detect_joint_conflict([a, b]).joint_conflict)
        self.assertEqual(rank_predicate_splits([a, b])[0].gain, 0.)
        with self.assertRaises(ValueError):
            rank_predicate_splits([a, replace(b, predicates={"cue": False})])

    def test_freeze_world_and_validate_inputs(self):
        table, observable = {"a": 1.}, {"seen": False}
        row = ConflictWorld("1", "r", "g", table, frozenset("a"), observable)
        table["a"], observable["seen"] = nan, True
        self.assertEqual(row.losses_by_policy["a"], 1.)
        self.assertFalse(row.predicates["seen"])
        with self.assertRaises(TypeError):
            row.predicates["seen"] = True
        for changes in ({"root_id": ""}, {"losses_by_policy": {"a": inf}},
                        {"acceptable_policies": {"b"}}, {"predicates": {"cue": 1}}):
            with self.assertRaises(ValueError):
                replace(row, **changes)
        for bank in ([], [row, row], [row, world("2", "a")]):
            with self.assertRaises(ValueError):
                compute_minimax_regret(bank)


class JointConflictTests(unittest.TestCase):
    def test_no_pairwise_edge_but_empty_joint_intersection(self):
        rows = [world("3", "ac"), world("1", "ab"), world("2", "bc")]
        result = detect_joint_conflict(rows)
        self.assertEqual(result.pairwise_edges, ())
        self.assertEqual(result.joint_intersection, frozenset())
        self.assertEqual(result.minimax_regret, 1.)
        self.assertTrue(result.higher_order_only)
        self.assertTrue(result.joint_conflict)
        self.assertEqual(result.witness_world_ids, ("1", "2", "3"))
        self.assertEqual(detect_joint_conflict(rows[::-1]), result)
        # A split resolves this group despite the absence of any graph edge.
        split = [replace(w, predicates={"cue": w.world_id == "1"}) for w in rows]
        self.assertEqual(rank_predicate_splits(split)[0].gain, 1.)

    def test_pairwise_edges_and_independent_acceptable_gate(self):
        rows = [world("1", "a"), world("3", "ab"), world("2", "b")]
        result = detect_joint_conflict(rows, epsilon=1.)
        self.assertEqual(result.pairwise_edges, (("1", "2"),))
        self.assertTrue(result.joint_conflict)
        self.assertFalse(result.higher_order_only)

    def test_regret_uses_each_world_optimum_and_strict_epsilon(self):
        a = replace(world("1", "ab"), losses_by_policy={"a": 10., "b": 13.})
        b = replace(world("2", "ab"), losses_by_policy={"a": 2., "b": 0.})
        self.assertEqual(compute_minimax_regret([a, b]), 2.)
        self.assertTrue(detect_joint_conflict([a, b], epsilon=1.99).joint_conflict)
        result = detect_joint_conflict([a, b], epsilon=2.)
        self.assertFalse(result.joint_conflict)
        self.assertEqual(result.witness_world_ids, ())
        self.assertEqual(result.joint_intersection, frozenset("ab"))
        for bad in (-1., nan, inf):
            with self.assertRaises(ValueError):
                detect_joint_conflict([a, b], epsilon=bad)

    def test_no_shared_feasible_policy(self):
        a = replace(world("1", "a", cue=True, other=True), losses_by_policy={"a": 2.})
        b = replace(world("2", "b", cue=False, other=True), losses_by_policy={"b": 1.})
        self.assertEqual(compute_minimax_regret([a, b]), inf)
        scores = rank_predicate_splits([a, b])
        self.assertEqual([(s.predicate, s.gain) for s in scores], [("cue", inf), ("other", 0.)])


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [world("1", "a", p=True, q=False),
                     world("2", "b", p=False, q=False),
                     world("3", "a", p=False, q=True)]
        self.weights = {"1": 1., "2": 2., "3": 3.}
        self.held = [replace(w, world_id="h" + w.world_id, root_id="h" + w.root_id)
                     for w in self.rows]

    def test_discovery_mass_and_stable_tie_order(self):
        splits = rank_predicate_splits(self.rows, self.weights)
        self.assertEqual([s.predicate for s in splits], ["q", "p"])
        self.assertAlmostEqual(splits[0].gain, .5)
        self.assertAlmostEqual(splits[1].gain, 1. / 6)
        self.assertEqual(splits, rank_predicate_splits(self.rows[::-1], self.weights))
        equal_mass = rank_predicate_splits(self.rows)
        self.assertEqual([s.predicate for s in equal_mass], ["p", "q"])
        self.assertIsNone(equal_mass[0].confirmed)

    def test_unchanged_branches_have_exactly_zero_gain(self):
        # Both branches retain regret 7. Rounding 7*(1/3) + 7*(2/3) can fake a gain.
        rows = [replace(world(str(i), choice, cue=i < 2),
                        losses_by_policy={p: 0. if p == choice else 7. for p in "ab"})
                for i, choice in enumerate("abab")]
        scores = rank_predicate_splits(rows, {"0": 1, "1": 1, "2": 2, "3": 2})
        self.assertEqual(scores[0].gain, 0.)

    def test_frozen_selection_and_held_out_mass(self):
        held = [replace(w, predicates=dict(w.predicates, q=False)) for w in self.held]
        top, other = rank_predicate_splits(self.rows, self.weights, confirmation=held)
        self.assertEqual(top.predicate, "q")
        self.assertFalse(top.confirmed)
        self.assertIsNone(other.confirmed)
        top, other = rank_predicate_splits(self.rows, self.weights, confirmation=self.held,
                                          confirmation_weights={"h1": 2, "h2": 1, "h3": 1},
                                          top_k=2)
        self.assertEqual((top.confirmation_gain, other.confirmation_gain), (.25, .5))
        self.assertTrue(top.confirmed)

    def test_reject_root_leakage_and_group_drift(self):
        for changes in ({"root_id": self.rows[2].root_id}, {"group_key": "elsewhere"},
                        {"world_id": self.rows[2].world_id}):
            with self.assertRaises(ValueError):
                rank_predicate_splits(self.rows, confirmation=[replace(self.held[0], **changes)])

    def test_reject_partial_predicates_and_invalid_masses(self):
        with self.assertRaises(ValueError):
            rank_predicate_splits([self.rows[0], world("2", "b", p=True)])
        for weights in ({}, {"1": 2.}, dict(self.weights, x=3.), {"1": 0., "2": 1., "3": 1.},
                        {"1": nan, "2": 1., "3": 1.}):
            with self.assertRaises(ValueError):
                rank_predicate_splits(self.rows, weights)
