"""Synthetic V4 contract, continuation and development-admission checks."""
from dataclasses import replace
from hashlib import sha256
from math import inf, nan
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from hegel_contingency.conflict import ConflictWorld, detect_joint_conflict, rank_predicate_splits
from hegel_contingency.guard import ManeuverPhase, SupportSample
from hegel_contingency.lattice import GRID
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.tree_compile import (
    GRID24, GRID28, PASS, action_masks, apply_patch, compile_tree,
)
from hegel_contingency.tree_guard import LeafSupportStatus, calibrate_radii, fit_leaf_guards
from hegel_contingency.tree_promotion import (
    DevEpisodeOutcome, PromotionStatus, compute_aulc, evaluate_dev_promotion,
)
from hegel_contingency.tree_provenance import (
    TreeExecutionSeal, TreePathReceipt, TreeProvenanceSeal, compute_source_manifest, summarize_smoke,
)
from hegel_contingency.tree_revision import (
    ContinuationWorld, ResidualClass, diagnose_leaf_residuals,
)
from hegel_contingency.tree_runtime import ManeuverOwnershipTracker, quantize_snapshot, route
from hegel_contingency.tree_schema import (
    EMPTY_TREE, build_json_schema, parse, tree_digest, validate_patch, validate_tree,
)


EVIDENCE = tree_digest({"fixture": "artificial only"})
PREP = dict(mode="PREP", dv="LIGHT", lat="AWAY", duration="FULL", gate="STANDARD")
BASE = {"mode": "PASS"}


def split(tree=EMPTY_TREE, path="", feature="heavy", ge=1):
    return dict(schema="tree-patch/1", parent=tree_digest(tree), target=path, evidence=EVIDENCE,
                op="SPLIT", test=dict(feature=feature, ge=ge), no=BASE, yes=PREP)


def revise(tree, proposal, **kwargs):
    return apply_patch(tree, proposal, allowed_evidence={EVIDENCE}, **kwargs)


def full_depth():
    tree = EMPTY_TREE
    for i, name in enumerate(("heavy", "emerged", "left_clear")):
        tree = revise(tree, split(tree, "1" * i, name))
    return compile_tree(tree)


class ReferenceCases(unittest.TestCase):
    def test_unknown_never_false(self):
        compiled = compile_tree(revise(EMPTY_TREE, split()))
        for x in (None, True, 2, 1.0):
            self.assertEqual(route(compiled, {"heavy": x}).status, "UNKNOWN")
        self.assertEqual(route(compiled, {}).status, "UNKNOWN")
        self.assertEqual(route(compiled, {"heavy": 0}).path, "0")
        self.assertEqual(route(compiled, {"heavy": 1}, 1).path, "1")

    def test_masks(self):
        compiled = compile_tree(revise(EMPTY_TREE, split()))
        self.assertEqual(route(compiled, {"heavy": 1}, 1).mask, (1 << 1) | (1 << 7))
        self.assertEqual(route(compiled, {"heavy": 1}, -1).mask, (1 << 5) | (1 << 11))
        self.assertEqual(route(compiled, {"heavy": 1}, 0).mask, 0)
        self.assertEqual(action_masks(dict(PREP, dv="ANY", lat="ANY", duration="ANY"))[0],
                         2**24 - 1)
        self.assertEqual(action_masks(BASE), PASS)

    def test_bad_inputs(self):
        for raw in (b'{"x":1,"x":2}', b'NaN', b'1.0', b'Infinity', b' ' * 16385):
            with self.assertRaises(ValueError):
                parse(raw)

    def test_closed_world(self):
        for proposal in (dict(split(), arbitrary=1), split(feature="town_id"), split(ge=True),
                         split(ge=2), dict(split(), yes=dict(PREP, brake=1)),
                         dict(split(), parent="1" * 64), dict(split(), evidence="0" * 64),
                         split(path="0"), dict(split(), no=PREP)):
            with self.assertRaises(ValueError):
                revise(EMPTY_TREE, proposal)

    def test_offline(self):
        proposal = split(feature="rear_ref_mm", ge=0)
        with self.assertRaises(ValueError):
            revise(EMPTY_TREE, proposal, offline=True)
        with self.assertRaises(ValueError):
            revise(EMPTY_TREE, split(feature="priority_bp", ge=7500), allow_priority=False)
        compiled = compile_tree(revise(EMPTY_TREE, proposal))
        self.assertEqual(route(compiled, {"rear_ref_mm": 0}, 1).status, "REQUEST")
        self.assertEqual(route(compiled, {"rear_ref_mm": -1}, 1).status, "PASS")

    def test_depth(self):
        t = revise(EMPTY_TREE, split())
        with self.assertRaises(ValueError):
            revise(t, split(t))
        with self.assertRaises(ValueError):
            revise(t, split(t, "1"))
        t = revise(t, split(t, "1", "emerged"))
        t = revise(t, split(t, "11", "left_clear"))
        obs = dict(heavy=1, emerged=1, left_clear=1)
        self.assertEqual(route(compile_tree(t), obs, 1).path, "111")
        with self.assertRaises(ValueError):
            revise(t, split(t, "111", "right_clear"))

    def test_count(self):
        t = revise(EMPTY_TREE, split())
        for path in ("0", "1"):
            t = revise(t, split(t, path, "left_clear"))
        for path in ("00", "01"):
            t = revise(t, split(t, path, "right_clear"))
        self.assertEqual(len(compile_tree(t).leaf_paths), 6)
        with self.assertRaises(ValueError):
            revise(t, split(t, "10", "right_clear"))

    def test_replace(self):
        p = dict(schema="tree-patch/1", parent=tree_digest(EMPTY_TREE), target="",
                 evidence=EVIDENCE, op="REPLACE", action=PREP)
        t = revise(EMPTY_TREE, p, offline=True)
        self.assertEqual(t["root"]["leaf"], PREP)
        self.assertNotEqual(tree_digest(EMPTY_TREE), tree_digest(t))
        with self.assertRaises(ValueError):
            revise(t, dict(p, parent=tree_digest(t)))

    def test_example(self):
        # The reference example_patch.json is embedded so checkout paths do not matter.
        p = parse(b'''{
            "schema": "tree-patch/1",
            "parent": "be7c8a3eaaed73a44003106bc7c9e68fc58e5ff47f8215a4f162d594610c92cd",
            "target": "",
            "evidence": "62b950e26cf91cb7ac1f3b489a45b650fa0c4edfcb221d5a5cb3706bb02c5f98",
            "op": "SPLIT", "test": {"feature": "heavy", "ge": 1}, "no": {"mode": "PASS"},
            "yes": {"mode": "PREP", "dv": "LIGHT", "lat": "AWAY",
                    "duration": "FULL", "gate": "STANDARD"}
        }''')
        self.assertEqual(p, split())
        c = compile_tree(revise(EMPTY_TREE, p), offline=True)
        self.assertEqual(c.bytecode[0], ("P", "", "heavy", 1, 1, 2))
        self.assertEqual(c.bytecode_sha256, canonical_digest(c.bytecode))

    def test_summary(self):
        control = {"brake": 0}
        ticks = [dict(observation=dict(decision_ns=i * 50_000_000), frame=i, applied_frame=i + 1,
                      receipt=dict(u_base=control, u_applied=control, prior_sha256=None))
                 for i in range(40)]
        run = dict(prior_sha256=None, decisions=ticks, timeline=dict(launch_frame=19))
        info = summarize_smoke(dict(status="PASS", arm="G6", run=run))
        self.assertEqual(info["first_full_clock_frame"], 30)
        self.assertEqual(info["flags"], ["launch_before_full_history", "no_G6_video_file"])
        self.assertIn("failed_attempt", summarize_smoke(dict(status="FAIL"))["flags"])


class CompilerTests(unittest.TestCase):
    def test_catalog_schema_and_grid_order(self):
        # Canonical digest of the published Draft 2020-12 V1 schema.
        self.assertEqual(canonical_digest(build_json_schema()),
                         "d8fde4f39bfa24038514478f59230e1532eb64afd9fa7bb2d649fa0db6180827")
        self.assertEqual(GRID24, tuple((round(q.delta_v * 1000), round(q.lateral * 1000),
                                       {.6: "EARLY", 1.: "FULL"}[q.duration_fraction])
                                      for q in GRID[1:]))
        self.assertEqual(GRID28, GRID24 + ((0, -400, "EARLY"), (0, -400, "FULL"),
                                           (0, 400, "EARLY"), (0, 400, "FULL")))

    def test_strict_json_and_addresses(self):
        self.assertEqual(parse(b"{}" + b" " * 16382), {})
        for raw in (b"{}" + b" " * 16383, b'{"a":"\xff"}', b'{"a": {"a": 1, "a": 2}}',
                    b'{"x":1e0}', b'{"x":-Infinity}', b'{"x":NaN}', b'{"x":1.5}',
                    b'{"a":' * 1500 + b'0' + b'}' * 1500, "{}", None):
            with self.assertRaises(ValueError):
                parse(raw)
        for key, bad in (("target", "1\n"), ("target", "0000"), ("target", 0),
                         ("evidence", "a" * 63), ("parent", "A" * 64), ("parent", "g" * 64)):
            with self.assertRaises(ValueError):
                validate_patch(dict(split(), **{key: bad}))
        for tree in (dict(EMPTY_TREE, extra=1), dict(EMPTY_TREE, library_version="v3"),
                     dict(EMPTY_TREE, root={"leaf": dict(BASE, gate="STRICT")}),
                     dict(EMPTY_TREE, root={"test": {"feature": "heavy", "ge": True},
                                            "no": {"leaf": BASE}, "yes": {"leaf": BASE}})):
            with self.assertRaises(ValueError):
                validate_tree(tree)

    def test_v2_masks(self):
        zero = dict(PREP, dv="ZERO", duration="ANY", gate="STRICT")
        with self.assertRaises(ValueError):
            action_masks(zero)
        self.assertEqual(action_masks(zero, library_version="v2"),
                         (3 << 26, 0, 3 << 24, 1000, 1000))
        self.assertEqual(action_masks(dict(zero, lat="ANY"), library_version="v2")[:3],
                         (15 << 24,) * 3)
        self.assertEqual(action_masks(dict(zero, dv="ANY", lat="ANY"), library_version="v2")[:3],
                         (2**28 - 1,) * 3)
        for band in ("LIGHT", "FIRM"):
            action = dict(PREP, dv=band, lat="ANY", duration="ANY")
            self.assertEqual(action_masks(action, library_version="v2"), action_masks(action))
        invalid = dict(zero, lat="ZERO")
        with self.assertRaises(ValueError):
            action_masks(invalid, library_version="v2")
        with self.assertRaises(ValueError):
            revise(EMPTY_TREE, dict(split(), yes=invalid), library_version="v2")

    def test_v2_tag_or_parameter(self):
        p = dict(split(), yes=dict(PREP, dv="ZERO"))
        with self.assertRaises(ValueError):
            validate_patch(p)
        tagged = revise(EMPTY_TREE, dict(p, library_version="v2"))
        self.assertEqual(compile_tree(tagged).library_version, "v2")
        from_option = revise(EMPTY_TREE, p, library_version="v2")
        self.assertEqual(compile_tree(from_option, library_version="v2").bytecode,
                         compile_tree(tagged).bytecode)
        self.assertEqual(route(compile_tree(tagged), {"heavy": 1}, 1).mask, 1 << 25)
        with self.assertRaises(ValueError):
            compile_tree(tagged, library_version="v3")

    def test_v2_proposal_cannot_widen_a_sibling_mask(self):
        any_speed = dict(PREP, dv="ANY")
        parent = revise(EMPTY_TREE, dict(split(), yes=any_speed))
        p = dict(split(parent, "0", "emerged"), library_version="v2", yes=dict(PREP, dv="ZERO"))
        with self.assertRaises(ValueError):
            revise(parent, p)
        self.assertEqual(compile_tree(revise(parent, p, library_version="v2")).library_version,
                         "v2")

    def test_native_objects_reject_integer_subclasses_and_cycles(self):
        class Cut(int):
            pass

        with self.assertRaises(ValueError):
            validate_patch(split(ge=Cut(1)))
        cyclic = dict(EMPTY_TREE)
        cyclic["root"] = cyclic
        with self.assertRaises(ValueError):
            validate_tree(cyclic)

    def test_patch_is_local_and_offline_caps_are_tighter(self):
        shared = {"leaf": BASE}
        tree = dict(EMPTY_TREE, root=dict(test=split()["test"], no=shared, yes=shared))
        new = revise(tree, split(tree, "0", "emerged"), offline=True)
        self.assertEqual(new["root"]["yes"], shared)
        self.assertEqual(tree["root"]["no"], shared)
        for path in ("00", "1"):
            with self.assertRaises(ValueError):
                revise(new, split(new, path, "overlap_bp", 1000), offline=True)


class RuntimeTests(unittest.TestCase):
    def test_edge_complement_has_one_rounding_step(self):
        for edge, cut in ((.15005, 8500), (.06505, 9350), (.02505, 9750)):
            self.assertEqual(quantize_snapshot({"near_occluder_edge": edge}),
                             {"edge_proximity_bp": cut})

    def test_exact_rounding_and_unavailable_inputs(self):
        raw = dict(is_heavy_occluder=1, near_occluder_edge=.125, overlap_bp=1 / 32,
                   priority_bp=3 / 32, expansion_milli=.0005, rear_ref_mm=-.0625,
                   closing_milli=nan, left_clear=True, right_clear=2, emerged=None,
                   vop500_bp={"value": .5, "stale": True}, town_id=5)
        # .0005 is slightly above the half tie in binary64. Scaling first loses this.
        self.assertEqual(quantize_snapshot(raw), dict(heavy=1, edge_proximity_bp=8750,
                         overlap_bp=312, priority_bp=938, expansion_milli=1, rear_ref_mm=-62))
        c = compile_tree(revise(EMPTY_TREE, split(feature="priority_bp", ge=5000)))
        for value in (None, True, nan, inf, -1e-8, 1.01, "1", {"value": 1., "fresh": False},
                      {"value": .7, "valid": False}, {"stale": True, "value": 1.}):
            self.assertEqual(route(c, quantize_snapshot({"priority_bp": value})).status, "UNKNOWN")

    def test_invalid_read_stops_at_current_path(self):
        tree = revise(EMPTY_TREE, split())
        for key, ge, bad in (("overlap_bp", 1000, (-1, 10001, False, 1000.)),
                             ("rear_ref_mm", 0, (-2**31, 2**31, True, 0.))):
            c = compile_tree(revise(tree, split(tree, "1", key, ge)))
            for x in bad:
                r = route(c.bytecode, {"heavy": 1, key: x}, 1)
                self.assertEqual((r.path, r.mask, r.gamma_b_bp, r.gamma_d_bp, r.status),
                                 ("1", 0, 0, 0, "UNKNOWN"))
                self.assertEqual(r.predicate_trace, (("heavy", 1, 1, "YES"),
                                                     (key, ge, None, "UNKNOWN")))
            for sign in (None, True, 1., 2, 0):
                self.assertEqual(route(c, {"heavy": 1, key: ge}, sign).status, "PASS")
        with self.assertRaises(ValueError):
            route((("P", "", "heavy", 1, 0, 0),), {"heavy": 1})

    def test_owner_survives_threshold_crossing_fallback_and_recovery(self):
        c = compile_tree(revise(EMPTY_TREE, split()))
        tracker = ManeuverOwnershipTracker()
        self.assertTrue(tracker.can_start)
        start = route(c, {"heavy": 1}, 1)
        self.assertEqual(tracker.update(ManeuverPhase.PREPARING, start), "1")
        for phase in ("PREPARING", "COMMITTED", "PHYSICAL_FALLBACK", "RECOVERING"):
            self.assertFalse(tracker.can_start)
            self.assertEqual(tracker.update(phase, route(c, {"heavy": 0})), "1")
        self.assertIsNone(tracker.update("BASE"))
        with self.assertRaises(ValueError):
            tracker.update("PREPARING", route(c, {}))
        self.assertEqual(tracker.update("COMMITTED", ""), "")
        self.assertEqual(tracker.update("RECOVERING", "1"), "")

    def test_route_median_under_50_us(self):
        c = full_depth()
        obs = dict(heavy=1, emerged=1, left_clear=1)
        expected = route(c, obs, 1)
        self.assertEqual((expected.path, expected.status), ("111", "REQUEST"))
        timings = []
        for _ in range(3000):
            start = perf_counter_ns()
            result = route(c, obs, 1)
            timings.append(perf_counter_ns() - start)
            self.assertEqual(result, expected)
        self.assertLess(median(timings), 50_000)


class EvidenceTests(unittest.TestCase):
    @staticmethod
    def world(name, feasible, rear, **kwargs):
        states = {p: "FEASIBLE" if p in feasible else "INFEASIBLE" for p in "abc"}
        return ContinuationWorld(name, "root-" + name, "anchor", {p: 0. for p in feasible},
                                 frozenset(feasible), {}, states, {"rear_ref_mm": rear}, **kwargs)

    def test_missing_evidence_never_proves_a_conflict(self):
        a = self.world("a", "a", -1)
        b = self.world("b", "b", 0)
        for states in (dict(b.policy_states, a="UNTESTED"), {"b": "FEASIBLE", "c": "INFEASIBLE"}):
            rows = [replace(a, predicates={"rear": False}),
                    replace(b, policy_states=states, predicates={"rear": True})]
            result = detect_joint_conflict(rows)
            self.assertEqual(result.conflict_status, "INCOMPLETE_EVIDENCE")
            self.assertEqual(result.untested_policies, {"a"})
            self.assertEqual(result.unresolved_policies, {"a"})
            self.assertFalse(result.joint_conflict or result.witness_world_ids or result.pairwise_edges)
            self.assertEqual(rank_predicate_splits(rows)[0].gain, 0.)
            self.assertIsNone(diagnose_leaf_residuals("1", rows).residual_class)
        self.assertEqual(detect_joint_conflict([a, b]).conflict_status, "CONFLICT")
        with self.assertRaises(ValueError):
            replace(a, policy_states={"a": "MAYBE"})

    def test_mixed_evidence_and_explicit_shared_policy(self):
        legacy = ConflictWorld("1", "root-1", "anchor", {"a": 1.}, frozenset("a"), {})
        self.assertEqual(detect_joint_conflict([legacy, self.world("2", "b", 1)]).conflict_status,
                         "INCOMPLETE_EVIDENCE")
        group = [self.world("1", "ab", -1), self.world("2", "bc", 2)]
        joint = detect_joint_conflict(group)
        self.assertEqual(joint.joint_intersection, {"b"})
        self.assertEqual(joint.conflict_status, "RESOLVED")

    def test_a_shared_action_requires_a_strict_improvement(self):
        a = self.world("1", "ab", -1, target_loss=1.)
        b = self.world("2", "bc", 0, target_loss=0.)
        result = diagnose_leaf_residuals("01", [a, b])
        self.assertEqual(result.residual_class, ResidualClass.CLASS_A_REPLACE)
        self.assertEqual(result.replacement_policy, "b")
        tied = replace(a, target_loss=0.)
        self.assertIsNone(diagnose_leaf_residuals("01", [tied, b]).residual_class)

    def test_b_requires_positive_observable_gain(self):
        a = self.world("1", "a", -1)
        b = self.world("2", "b", 0)
        result = diagnose_leaf_residuals("", [a, b])
        self.assertEqual(result.residual_class, ResidualClass.CLASS_B_SPLIT)
        self.assertEqual(result.best_split.predicate, "rear_ref_mm>=0")
        self.assertGreater(result.best_split.gain, 0)
        # Different snapshots within one bin are neither legal splits nor twins.
        for features in ({"rear_ref_mm": -2}, {}):
            self.assertIsNone(diagnose_leaf_residuals("", [a, replace(b, features=features)])
                              .residual_class)
        with self.assertRaises(ValueError):
            replace(b, features={"heavy": 2})

    def test_c_indistinguishable_worlds(self):
        a, b = self.world("1", "a", 0), self.world("2", "b", 0)
        for rows in ([a, b], [replace(w, features=None, twin_id="identical") for w in (a, b)]):
            result = diagnose_leaf_residuals("00", rows)
            self.assertEqual(result.residual_class, ResidualClass.CLASS_C_INFO_LIMIT)
            self.assertEqual(result.witness_world_ids, ("1", "2"))
            self.assertIsNone(result.best_split)

    def test_c_joint_twin_conflict_with_no_pairwise_edge(self):
        rows = [self.world(str(i), actions, 1000) for i, actions in enumerate(("ab", "ac", "bc"))]
        diagnosis = diagnose_leaf_residuals("1", rows)
        self.assertTrue(diagnosis.conflict.higher_order_only)
        self.assertEqual(diagnosis.residual_class, ResidualClass.CLASS_C_INFO_LIMIT)
        self.assertEqual(diagnosis.witness_world_ids, ("0", "1", "2"))

    def test_d_verified_library_exhaustion_only(self):
        failed = self.world("1", "", 0)
        rows = [failed, self.world("2", "a", 1)]
        diagnosis = diagnose_leaf_residuals("1", rows)
        self.assertEqual(diagnosis.residual_class, ResidualClass.CLASS_D_LIBRARY_LIMIT)
        self.assertFalse(diagnosis.v2_resolves)
        self.assertTrue(diagnose_leaf_residuals("1", rows, v2_feasible_worlds={"1"}).v2_resolves)
        uncertain = replace(failed, policy_states=dict(failed.policy_states, a="UNTESTED"))
        self.assertIsNone(diagnose_leaf_residuals("1", [uncertain]).residual_class)


class LeafGuardTests(unittest.TestCase):
    def setUp(self):
        self.samples = [SupportSample(str(i), ("front",), "10", (float(i),)) for i in range(4)]
        self.towns = {"0": "A", "1": "B", "2": "A", "3": "B"}

    def fit(self, samples, **kwargs):
        return fit_leaf_guards(samples, training_roots=self.towns, root_to_town=self.towns,
                               **kwargs)["10"]

    def test_sparse_roots_and_towns(self):
        sparse = self.fit(self.samples[:3] * 5)
        self.assertEqual(sparse.n_independent_roots, 3)
        self.assertEqual(sparse.fallback, "PASS")
        self.towns = dict.fromkeys(self.towns, "A")
        same_town = self.fit(self.samples, verified_parents={"10": "1"})
        self.assertEqual(same_town.n_distinct_towns, 1)
        self.assertEqual(same_town.fallback, LeafSupportStatus.INHERIT_PARENT)
        for entry in (sparse, same_town):
            self.assertEqual(entry.status, LeafSupportStatus.SHADOW_SPARSE)
            self.assertFalse(entry.eligible)
            self.assertIsNone(entry.region)
            with self.assertRaises(ValueError):
                entry.as_guard(("x",), radii=(1., 2.))
        with self.assertRaises(ValueError):
            self.fit(self.samples, verified_parents={"10": "0"})

    def test_out_of_root_calibration(self):
        entry = self.fit(self.samples)
        self.assertEqual(entry.status, LeafSupportStatus.ACTIVE_ELIGIBLE)
        self.assertEqual(entry.region.independent_roots, 4)
        held = [replace(self.samples[0], root_id=str(i), point=(i,)) for i in (4, 5)]
        with self.assertRaises(ValueError):
            self.fit(self.samples + held)
        with self.assertRaises(ValueError):
            calibrate_radii(entry, self.samples, calibration_roots=self.towns)
        radii = calibrate_radii(entry, held, calibration_roots={"4", "5"},
                                enter_quantile=0., exit_quantile=1.)
        self.assertLess(radii[0], radii[1])
        guard = entry.as_guard(("x",), radii=radii)
        self.assertEqual(guard.assess(("front",), {"x": 4.5})[0], "GRAY")
        self.assertEqual(guard.assess(("front",), {"x": 4.5}, "10")[0], "ACTIVE")
        self.assertEqual(guard.assess(("front",), {})[0], "OUT")


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.b0 = [DevEpisodeOutcome(k, "root-" + k, regime, regime != "E")
                   for k, regime in zip("123nr", ("E", "E", "E", "N", "R"))]
        self.parent = [replace(self.b0[0], safe=True), *self.b0[1:]]
        self.candidate = self.parent.copy()
        self.candidate[1] = replace(self.parent[1], safe=True)
        self.candidate[3] = replace(self.parent[3], burden=.05)
        self.options = dict(b5_rescue_ids={"1", "3"}, support_ok=True, panel_complete=True)

    def evaluate(self, **kwargs):
        return evaluate_dev_promotion(self.parent, self.candidate, self.b0, **(self.options | kwargs))

    def test_two_ledgers_and_frozen_denominator(self):
        result = self.evaluate()
        self.assertEqual(result.status, PromotionStatus.ADMITTED_FOR_DEV)
        self.assertEqual(result.vs_parent.wins, {"2"})
        self.assertEqual(result.vs_b0.wins, {"1", "2"})
        self.assertEqual(result.retained_b5_rescue_ids, {"1"})
        self.assertEqual(result.b5_retention, .5)
        self.assertLess(result.delta_target_residual, 0.)
        self.assertEqual((result.delta_c_n, result.delta_c_r), (.05, 0.))
        self.assertAlmostEqual(result.safety_score(lambda_n=2.), 2 / 3 - .1)
        self.parent = self.candidate.copy()
        self.candidate[2] = replace(self.parent[2], safe=True)
        updated = self.evaluate()
        self.assertEqual(updated.b5_rescue_ids, result.b5_rescue_ids)
        self.assertEqual(updated.b5_retention, 1.)
        self.assertEqual(updated.vs_parent.wins, {"3"})

    def test_gates_and_panel_pairing(self):
        self.assertEqual(self.evaluate(support_ok=False).status, PromotionStatus.REJECTED)
        self.assertIn("panel_complete", self.evaluate(panel_complete=False).failed_gates)
        self.assertIn("delta_c_n", self.evaluate(eps_n=.049).failed_gates)
        self.candidate[4] = replace(self.parent[4], burden=.051)
        self.assertIn("delta_c_r", self.evaluate().failed_gates)
        self.candidate = self.parent.copy()
        self.assertIn("delta_target_residual", self.evaluate().failed_gates)
        with self.assertRaises(ValueError):
            self.evaluate(b5_rescue_ids={"n"})
        self.candidate.pop()
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_loss_of_previous_win_and_hard_veto(self):
        self.candidate[0] = self.b0[0]
        self.candidate[2] = replace(self.b0[2], safe=True)
        result = self.evaluate()
        self.assertLess(result.delta_target_residual, 0.)
        self.assertEqual(result.status, PromotionStatus.REJECTED)
        self.assertEqual((result.new_protected_harm, result.lost_protected_wins), (1, 1))
        self.assertEqual(result.safety_score(), -inf)
        self.assertEqual(compute_aulc([(0., 0.), (1., result.safety_score())]), -inf)

    def test_dual_failure_harm_and_incomplete_evidence(self):
        self.candidate[2] = replace(self.b0[2], protected_harm=True, verified=False)
        result = self.evaluate()
        self.assertEqual(result.new_protected_harm, 1)
        self.assertIn("panel_complete", result.failed_gates)
        self.assertEqual(result.safety_score(), -inf)

    def test_missing_regime_and_inherited_b0_harm(self):
        for regime in ("E", "N", "R"):
            arms = [[e for e in arm if e.regime != regime]
                    for arm in (self.parent, self.candidate, self.b0)]
            result = evaluate_dev_promotion(*arms, b5_rescue_ids=set(), support_ok=True,
                                            panel_complete=True)
            self.assertEqual(result.status, PromotionStatus.REJECTED)
            self.assertFalse(result.panel_complete)
        self.parent[4] = self.candidate[4] = replace(self.b0[4], safe=False)
        result = self.evaluate()
        self.assertEqual(result.new_protected_harm, 0)
        self.assertEqual(result.vs_b0.protected_harms, {"r"})
        self.assertIn("b0_protected_harm", result.failed_gates)
        self.assertEqual(result.safety_score(), -inf)

    def test_aulc_uneven_budget(self):
        points = [(0., 0.), (2., 1.), (8., .5)]
        self.assertEqual(compute_aulc(points), 5.5)
        self.assertEqual(compute_aulc(points, normalize=True), 5.5 / 8.)
        for invalid in ([], [(1., 0.)], [(1., 0.), (1., 1.)], [(0., nan), (2., 1.)]):
            with self.assertRaises(ValueError):
                compute_aulc(invalid)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tree = revise(EMPTY_TREE, split())
        self.compiled = compile_tree(self.tree)
        self.parts = dict(guard_bank_sha256="1" * 64, prior_sha256=None,
                          physical_library_sha256="2" * 64, follower_model_sha256="3" * 64,
                          recovery_sha256="4" * 64)

    def test_policy_binding_and_separate_lineage(self):
        policy = PolicySeal("S", "a" * 40, tuple((name, "0" * 64) for name in PARTS))
        seal = TreeExecutionSeal.create(self.compiled, tree=self.tree, **self.parts)
        bound = seal.bind(policy)
        self.assertEqual(dict(bound.components).keys(), PARTS)
        self.assertNotEqual(bound.digest(), policy.digest())
        lineage = TreeProvenanceSeal(tree_digest(EMPTY_TREE), tree_digest(split()),
                                    EVIDENCE, "f" * 64)
        self.assertNotEqual(lineage.digest(), replace(lineage, evidence_sha256="5" * 64).digest())
        self.assertEqual(seal.bind(policy), bound)
        changed = replace(seal, prior_sha256="6" * 64)
        self.assertNotEqual(changed.bind(policy).digest(), bound.digest())
        with self.assertRaises(ValueError):
            TreeExecutionSeal.create(self.compiled, tree=EMPTY_TREE, **self.parts)

    def test_nested_json_asset_changes_execution_identity(self):
        # Simulate a package with two identically named assets without writing fixtures.
        root = Path(__file__).parent
        paths = [root / name for name in ("a/rules.json", "b/rules.json", "a/tool.py", "data.txt")]
        data = dict.fromkeys(paths, b"{}")
        read = Path.read_bytes
        with patch.object(Path, "rglob", return_value=paths), patch.object(Path, "is_file",
                return_value=True), patch.object(Path, "read_bytes",
                lambda p: data[p] if p in data else read(p)):
            before = compute_source_manifest(root)
            self.assertEqual(set(before), {"a/rules.json", "b/rules.json", "a/tool.py"})
            first = TreeExecutionSeal.create(self.compiled, root_dir=root, **self.parts)
            data[paths[1]] = b'{"changed":1}'
            after = compute_source_manifest(root)
            second = TreeExecutionSeal.create(self.compiled, root_dir=root, **self.parts)
        self.assertEqual(before["a/rules.json"], after["a/rules.json"])
        self.assertEqual(after["b/rules.json"], sha256(data[paths[1]]).hexdigest())
        self.assertNotEqual(first.digest(), second.digest())

    def test_replay_rejects_changed_owner_trace_and_bytecode(self):
        c = self.compiled
        obs = {"heavy": 0}
        receipt = TreePathReceipt.create(c, route(c, obs), owner_leaf="1")
        receipt.verify(c, obs, owner_leaf="1")
        with self.assertRaises(AssertionError):
            receipt.verify(c, obs)
        with self.assertRaises(AssertionError):
            receipt.verify(c, {"heavy": 1}, owner_leaf="1")
        for changed in (replace(receipt, mask=False), replace(receipt, receipt_digest="1" * 64),
                        replace(receipt, predicate_trace=(("heavy", 1, False, "NO"),))):
            with self.assertRaises(AssertionError):
                changed.verify(c, obs, owner_leaf="1")
        with self.assertRaises(AssertionError):
            receipt.verify(replace(c, bytecode=c.bytecode[:-1]), obs, owner_leaf="1")
        unknown = TreePathReceipt.create(c, route(c, {}))
        unknown.verify(c, {})
        self.assertEqual(unknown.status, "UNKNOWN")
