"""Synthetic V4 contract, continuation and development-admission checks."""
from dataclasses import replace
from hashlib import sha256
from math import inf, nan
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import unittest
from unittest.mock import patch

from hegel_contingency import continuation_bank
from hegel_contingency.certification import REGIMES, PairedEpisodeOutcome, certify_composed_policy
from hegel_contingency.conflict import ConflictWorld, detect_joint_conflict, rank_predicate_splits
from hegel_contingency.guard import ManeuverPhase, SupportSample
from hegel_contingency.lattice import GRID
from hegel_contingency.receipts import EpisodeCouplingOutcome, canonical_digest
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.tree_compile import (
    GRID24, GRID28, PASS, action_masks, apply_patch, compile_tree, compiled_bytecode_digest,
)
from hegel_contingency.tree_guard import (
    LeafGuardSample, LeafSupportStatus, TreeGuardTable, calibrate_radii, fit_leaf_guards,
)
from hegel_contingency.tree_promotion import (
    DevEpisodeOutcome, PromotionStatus, compute_aulc, evaluate_dev_promotion,
    evaluate_engineering_screen, evaluate_release_certification, frozen_b5_rescue_ids,
)
from hegel_contingency.tree_provenance import (
    TreeExecutionSeal, TreePathReceipt, TreeProvenanceSeal, audit_cold_start,
    canonical_leaf_uid, compute_source_manifest, summarize_smoke, verify_tree_path_receipt,
)
from hegel_contingency.tree_revision import (
    CONTINUATION_BANK_V1, CONTINUATION_BANK_V2, ContinuationWorld, ResidualClass,
    diagnose_leaf_residuals,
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


def history_ticks(count=31):
    """20 Hz decisions, each with a fresh front view and a 10 Hz rolling history."""
    ticks = []
    for i in range(count):
        stamp = i * 50_000_000
        packet = dict(sensor="front", capture_ns=stamp, arrival_ns=stamp, digest=EVIDENCE)
        receipt = dict(prior_sha256=None, history_valid_count=min(16, i // 2 + 1),
                       history_ready=i >= 30, trigger_activate=False)
        ticks.append(dict(observation=dict(decision_ns=stamp, packets=[packet]),
                          frame=i, receipt=receipt))
    return ticks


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
        ticks = history_ticks(40)
        run = dict(prior_sha256=None, decisions=ticks, timeline=dict(launch_frame=19))
        info = summarize_smoke(dict(status="PASS", arm="G6", run=run))
        self.assertEqual(info["first_full_clock_frame"], 30)
        self.assertEqual(info["first_history_ready_frame"], 30)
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

    def test_compiled_identity_and_explicit_version_mismatch(self):
        action = dict(PREP, dv="ANY", lat="ANY", duration="ANY")
        tree = dict(EMPTY_TREE, root={"leaf": action})
        for version, mask in (("v1", 0xffffff), ("v2", 0xfffffff)):
            compiled = compile_tree(tree, library_version=version)
            self.assertEqual(route(compiled, {}).mask, mask)
            expected = canonical_digest(dict(schema="hc-compiled-tree/1",
                                             tree_sha256=tree_digest(tree), library_version=version,
                                             code=[list(row) for row in compiled.bytecode]))
            self.assertEqual(compiled_bytecode_digest(tree, library_version=version), expected)
            self.assertEqual(compiled.compiled_bytecode_digest, expected)
        for doc in (tree, EMPTY_TREE):  # PASS has identical code in both versions.
            self.assertNotEqual(compiled_bytecode_digest(doc),
                                compiled_bytecode_digest(doc, library_version="v2"))
        tagged = dict(tree, library_version="v2")
        self.assertEqual(compiled_bytecode_digest(tagged),
                         compiled_bytecode_digest(tagged, library_version="v2"))
        for fn in (validate_tree, compile_tree, compiled_bytecode_digest):
            with self.assertRaises(ValueError):
                fn(tagged, library_version="v1")
            with self.assertRaises(ValueError):
                fn(dict(tree, library_version="v1"), library_version="v2")
        with self.assertRaises(ValueError):
            revise(EMPTY_TREE, dict(split(), library_version="v2"), library_version="v1")
        priority = revise(EMPTY_TREE, split(feature="priority_bp", ge=5000))
        for options in (dict(offline=True), dict(allow_priority=False)):
            with self.assertRaises(ValueError):
                compiled_bytecode_digest(priority, **options)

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
    def test_basis_points_match_offline_at_half_ties_and_edges(self):
        from hegel_contingency.offline_synthesis import _quantize_front
        for feature in ("edge_proximity_bp", "overlap_bp", "vop500_bp", "priority_bp"):
            for value, expected in ((.935, 9350), (.93495, 9350), (1 / 32, 313),
                                    (-1e-8, 0), (1.01, 10000)):
                self.assertEqual(quantize_snapshot({feature: value}), {feature: expected})
        c = compile_tree(revise(EMPTY_TREE, split(feature="edge_proximity_bp", ge=9350)))
        for edge in (.065, .06505):
            offline = _quantize_front({"near_occluder_edge": edge})
            self.assertEqual(offline, {"edge_proximity_bp": 9350})
            live = quantize_snapshot({"edge_proximity_bp": 1 - edge})
            self.assertEqual(live, offline)
            self.assertEqual(route(c, live, 1).path, "1")

    def test_edge_complement_has_one_rounding_step(self):
        for edge, cut in ((.15005, 8500), (.06505, 9350), (.02505, 9750)):
            self.assertEqual(quantize_snapshot({"near_occluder_edge": edge}),
                             {"edge_proximity_bp": cut})

    def test_translated_locus_uses_the_same_raw_complement_in_both_paths(self):
        from hegel_contingency.locus_features import (
            DetectionBox, FrameDetections, extract_bound_front_snapshot,
        )
        from hegel_contingency.offline_synthesis import CausalPrefixView

        boxes = [DetectionBox(.52, .25, .58, .85, "vru"),
                 DetectionBox(.1, .3, .48495, .7, "heavy_occluder")]
        frames = [FrameDetections(i, boxes) for i in range(16)]
        raw, _ = extract_bound_front_snapshot(frames)
        self.assertEqual(raw["edge_proximity_bp"], 1 - ((.52 + .58) / 2 - .48495))
        self.assertEqual(quantize_snapshot(raw), CausalPrefixView.from_frames(frames).front)
        self.assertEqual(quantize_snapshot(raw)["edge_proximity_bp"], 9350)

    def test_exact_rounding_and_unavailable_inputs(self):
        raw = dict(is_heavy_occluder=1, near_occluder_edge=.125, overlap_bp=1 / 32,
                   priority_bp=3 / 32, expansion_milli=.0005, rear_ref_mm=-.0625,
                   closing_milli=nan, left_clear=True, right_clear=2, emerged=None,
                   vop500_bp={"value": .5, "stale": True}, town_id=5)
        # .0005 is slightly above the half tie in binary64. Scaling first loses this.
        self.assertEqual(quantize_snapshot(raw), dict(heavy=1, edge_proximity_bp=8750,
                         overlap_bp=313, priority_bp=938, expansion_milli=1, rear_ref_mm=-62))
        c = compile_tree(revise(EMPTY_TREE, split(feature="priority_bp", ge=5000)))
        for value in (None, True, nan, inf, "1", {"value": 1., "fresh": False},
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
    def diagnose(path, rows, **kwargs):
        return diagnose_leaf_residuals(path, rows, policy_universe=frozenset("abc"), **kwargs)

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
            self.assertIsNone(self.diagnose("1", rows).residual_class)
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
        result = self.diagnose("01", [a, b])
        self.assertEqual(result.residual_class, ResidualClass.CLASS_A_REPLACE)
        self.assertEqual(result.replacement_policy, "b")
        tied = replace(a, target_loss=0.)
        self.assertIsNone(self.diagnose("01", [tied, b]).residual_class)

    def test_b_requires_positive_observable_gain(self):
        a = self.world("1", "a", -1)
        b = self.world("2", "b", 0)
        result = self.diagnose("", [a, b])
        self.assertEqual(result.residual_class, ResidualClass.CLASS_B_SPLIT)
        self.assertEqual(result.best_split.predicate, "rear_ref_mm>=0")
        self.assertGreater(result.best_split.gain, 0)
        # Different snapshots within one bin are neither legal splits nor twins.
        for features in ({"rear_ref_mm": -2}, {}):
            self.assertIsNone(self.diagnose("", [a, replace(b, features=features)]).residual_class)
        with self.assertRaises(ValueError):
            replace(b, features={"heavy": 2})

    def test_c_indistinguishable_worlds(self):
        a, b = self.world("1", "a", 0), self.world("2", "b", 0)
        for rows in ([a, b], [replace(w, features=None, twin_id="identical") for w in (a, b)]):
            result = self.diagnose("00", rows)
            self.assertEqual(result.residual_class, ResidualClass.CLASS_C_INFO_LIMIT)
            self.assertEqual(result.witness_world_ids, ("1", "2"))
            self.assertIsNone(result.best_split)

    def test_c_joint_twin_conflict_with_no_pairwise_edge(self):
        rows = [self.world(str(i), actions, 1000) for i, actions in enumerate(("ab", "ac", "bc"))]
        diagnosis = self.diagnose("1", rows)
        self.assertTrue(diagnosis.conflict.higher_order_only)
        self.assertEqual(diagnosis.residual_class, ResidualClass.CLASS_C_INFO_LIMIT)
        self.assertEqual(diagnosis.witness_world_ids, ("0", "1", "2"))

    def test_d_verified_library_exhaustion_only(self):
        failed = self.world("1", "", 0)
        rows = [failed, self.world("2", "a", 1)]
        diagnosis = self.diagnose("1", rows)
        self.assertEqual(diagnosis.residual_class, ResidualClass.CLASS_D_LIBRARY_LIMIT)
        self.assertFalse(diagnosis.v2_resolves)
        self.assertTrue(self.diagnose("1", rows, v2_feasible_worlds={"1"}).v2_resolves)
        uncertain = replace(failed, policy_states=dict(failed.policy_states, a="UNTESTED"))
        self.assertIsNone(self.diagnose("1", [uncertain]).residual_class)

    def test_omitted_arms_never_prove_exhaustion(self):
        w = ContinuationWorld("w", "r", "g", {"PASS": 1}, frozenset(), {},
                              {"PASS": "INFEASIBLE"})
        diagnosis = diagnose_leaf_residuals("", [w])
        self.assertIsNone(diagnosis.residual_class)
        result = detect_joint_conflict([w], policy_universe=CONTINUATION_BANK_V2)
        self.assertEqual(diagnosis.conflict, result)
        self.assertEqual(result.conflict_status, "INCOMPLETE_EVIDENCE")
        self.assertFalse(result.joint_conflict)
        self.assertEqual(result.untested_policies, CONTINUATION_BANK_V2 - {"PASS"})
        self.assertEqual(len(result.untested_policies), 6)
        other = replace(w, world_id="x", policy_states=dict.fromkeys(
            CONTINUATION_BANK_V2, "INFEASIBLE"))
        self.assertEqual(diagnose_leaf_residuals("", [other, w]).conflict.untested_policies,
                         result.untested_policies)
        with self.assertRaises(ValueError):
            diagnose_leaf_residuals("", [w], policy_universe=frozenset())

    def test_every_arm_verified_infeasible_without_losses(self):
        self.assertEqual(CONTINUATION_BANK_V2, frozenset(continuation_bank.CONTINUATION_BANK))
        for version, bank in (("v2", CONTINUATION_BANK_V2), ("v1", CONTINUATION_BANK_V1)):
            states = dict.fromkeys(bank, "INFEASIBLE")
            world = ContinuationWorld("w", "r", "g", {}, frozenset(), {}, states)
            conflict = detect_joint_conflict([world], policy_universe=bank)
            self.assertEqual(conflict.conflict_status, "CONFLICT")
            self.assertTrue(conflict.joint_conflict)
            self.assertEqual(conflict.joint_intersection, frozenset())
            self.assertFalse(conflict.untested_policies)
            result = diagnose_leaf_residuals("", [world], library_version=version)
            self.assertEqual(result.residual_class, ResidualClass.CLASS_D_LIBRARY_LIMIT)
            self.assertEqual(result.witness_world_ids, ("w",))
        # The six V1 failures say nothing about the seventh, pure lateral arm.
        partial = diagnose_leaf_residuals("", [world])
        self.assertIsNone(partial.residual_class)
        self.assertEqual(partial.conflict.untested_policies, {"PURE_LAT_AWAY_EARLY"})

    def test_unacceptable_can_still_be_physically_feasible(self):
        states = dict.fromkeys(CONTINUATION_BANK_V2, "INFEASIBLE")
        states["PASS"] = "FEASIBLE"
        w = ContinuationWorld("w", "r", "g", {"PASS": 0.}, frozenset(), {}, states,
                              target_loss=1.)
        diagnosis = diagnose_leaf_residuals("", [w])
        self.assertEqual(w.feasible_policies, {"PASS"})
        self.assertEqual(diagnosis.conflict.minimax_regret, 0.)
        self.assertFalse(diagnosis.conflict.joint_intersection)
        self.assertIsNone(diagnosis.residual_class)
        self.assertIsNone(diagnosis.replacement_policy)

    def test_sealed_and_unverified_witnesses_cannot_influence_revisions(self):
        a, b = self.world("a", "a", -1), self.world("b", "b", 1)
        for fields in (dict(partition="confirmation"), dict(partition="selection"),
                       dict(partition=None), dict(regime="T"), dict(regime="unverified")):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                self.diagnose("", [a, replace(b, **fields)])
        with self.assertRaisesRegex(ValueError, "expected records"):
            continuation_bank.ContinuationWorld("w", "r", 0, EVIDENCE, "g", {}, {})
        # A projection without provenance is rejected even before classifying its unknowns.
        bank = ConflictWorld("w", "r", "g", {}, frozenset(), {}, {"PASS": "UNTESTED"})
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            diagnose_leaf_residuals("", [bank])

    def test_foreign_continuation_records_and_discover_metadata(self):
        def bank(arms):
            records = {p: continuation_bank.ContinuationRecord(
                "w", "r", 0, EVIDENCE, p, "INFEASIBLE") for p in arms}
            return continuation_bank.ContinuationWorld("w", "r", 0, EVIDENCE, "g", {}, records,
                                                       partition="discover", regime="E_R")

        partial = diagnose_leaf_residuals("", [bank(["PASS"])])
        self.assertIsNone(partial.residual_class)
        self.assertEqual(partial.conflict.conflict_status, "INCOMPLETE_EVIDENCE")
        complete = bank(CONTINUATION_BANK_V2)
        result = diagnose_leaf_residuals("", [complete])
        self.assertEqual(result.residual_class, ResidualClass.CLASS_D_LIBRARY_LIMIT)
        self.assertEqual(result.regimes, ("E_R",))
        self.assertEqual(result.evidence_digest, canonical_digest((
            "discover", ["E_R"], "", "CLASS_D_LIBRARY_LIMIT", ("w",), None)))
        self.assertEqual(diagnose_leaf_residuals("", [complete.to_revision_world()]), result)
        for fields in (dict(partition="confirmation"), dict(regime="T")):
            with self.assertRaises(ValueError):
                replace(complete, **fields)
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                diagnose_leaf_residuals("", [replace(complete.to_revision_world(), **fields)])

    def test_evidence_digest_is_canonical_and_binds_the_split(self):
        a = self.world("a", "a", -1, regime="R")
        b = self.world("b", "b", 1, regime="N")
        result = self.diagnose("1", [a, b])
        self.assertEqual((result.partition, result.regimes), ("discover", ("N", "R")))
        self.assertEqual(result.best_split.gain, inf)
        self.assertEqual(result.evidence_digest, self.diagnose("1", [b, a]).evidence_digest)
        for path, rows in (("0", [a, b]), ("1", [a, replace(b, regime="E")]),
                           ("1", [a, replace(b, world_id="c")]),
                           ("1", [replace(a, features={"heavy": 0}),
                                  replace(b, features={"heavy": 1})])):
            self.assertNotEqual(result.evidence_digest, self.diagnose(path, rows).evidence_digest)
        with self.assertRaises(ValueError):
            replace(result, evidence_digest="0" * 64)


class LeafGuardTests(unittest.TestCase):
    def setUp(self):
        self.compiled = full_depth()
        self.samples = [SupportSample(str(i), ("front",), "10", (float(i),)) for i in range(4)]
        self.towns = {"0": "A", "1": "B", "2": "A", "3": "B"}

    def fit(self, samples, **kwargs):
        return fit_leaf_guards(samples, compiled=self.compiled, training_roots=self.towns,
                               root_to_town=self.towns, **kwargs)["10"]

    def test_scenario_variants_are_not_independent_corridors(self):
        records = [dict(root_id=str(i), category=("front",), region_id="10", point=(i,),
                        family_uid=f"corridor-{i % 2}") for i in range(4)]
        for samples in (records, [LeafGuardSample(**r) for r in records]):
            entry = self.fit(samples, min_roots=1, min_towns=1)
            self.assertEqual((entry.n_families, entry.n_towns), (2, 2))
            self.assertEqual(entry.n_independent_roots, 2)
            self.assertFalse(entry.eligible)
            self.assertIsNone(entry.region)
        for uid in ("", None, " "):
            with self.assertRaises(ValueError):
                self.fit([dict(records[0], family_uid=uid), *records[1:]])
        with self.assertRaises(ValueError):
            self.fit([*records, dict(records[0], family_uid="other")])

    def test_family_weighted_fit_and_disjoint_calibration(self):
        samples = [LeafGuardSample(str(i), ("front",), "10", (i,), f"c{i}") for i in range(4)]
        self.towns["4"] = "A"
        entry = self.fit([*samples, replace(samples[0], root_id="4")])
        self.assertTrue(entry.eligible)
        self.assertEqual(entry.region.independent_roots, 4)
        self.assertEqual(tuple(entry.region.center), (1.5,))
        with self.assertRaisesRegex(ValueError, "families"):
            calibrate_radii(entry, [replace(samples[0], root_id="5")], calibration_roots={"5"})
        self.towns = dict.fromkeys(self.towns, "A")
        self.assertFalse(self.fit(samples, min_towns=1).eligible)

    def test_guard_table_bound_to_tree_code_and_terminal_path(self):
        options = dict(training_roots=self.towns, root_to_town=self.towns)
        tree = revise(EMPTY_TREE, split())
        tree = revise(tree, split(tree, "1", "emerged"))
        compiled = compile_tree(tree)
        table = fit_leaf_guards(self.samples, compiled=compiled, **options)
        self.assertIsInstance(table, TreeGuardTable)
        table.verify(compiled)
        for report in (table, table["10"]):
            self.assertEqual(report.tree_sha256, tree_digest(tree))
            self.assertEqual(report.compiled_bytecode_digest, compiled_bytecode_digest(tree))
        self.assertEqual(table["10"].leaf_uid, canonical_leaf_uid(tree_digest(tree), "10"))
        for other in (self.compiled, compile_tree(tree, library_version="v2"),
                      replace(compiled, bytecode=compiled.bytecode[:-1])):
            with self.assertRaises(ValueError):
                table.verify(other)
        with self.assertRaises(ValueError):
            self.fit([replace(self.samples[0], region_id="1")])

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
        self.b5 = [replace(e, safe=True) if e.episode_id in {"1", "3"} else e for e in self.b0]
        self.candidate = self.parent.copy()
        self.candidate[1] = replace(self.parent[1], safe=True)
        self.candidate[3] = replace(self.parent[3], burden=.05)
        self.options = dict(b5_rescue_ids={"1", "3"}, support_ok=True, panel_complete=True)

    def evaluate(self, **kwargs):
        return evaluate_dev_promotion(self.parent, self.candidate, self.b0, **(self.options | kwargs))

    def test_frozen_b5_is_derived_and_checked_before_candidate_comparison(self):
        ids = frozen_b5_rescue_ids(iter(self.b0), iter(reversed(self.b5)))
        self.assertIsInstance(ids, frozenset)
        self.assertEqual(ids, {"1", "3"})
        result = self.evaluate(b5_rescue_ids=None, b5_outcomes=iter(self.b5))
        self.assertEqual(result, self.evaluate(b5_outcomes=self.b5))
        self.assertEqual(result.b5_retention, .5)
        for bad in (set(), {"1"}, {"1", "2", "3"}, {"missing"}):
            with self.assertRaises(ValueError):
                self.evaluate(b5_outcomes=self.b5, b5_rescue_ids=bad)
        with self.assertRaises(ValueError):
            self.evaluate(b5_rescue_ids={"missing"})
        for panel in (self.b5[:-1], self.b5 + [self.b5[0]],
                      [replace(self.b5[0], root_id="other"), *self.b5[1:]],
                      [replace(self.b5[0], regime="R"), *self.b5[1:]]):
            with self.assertRaises(ValueError):
                self.evaluate(b5_outcomes=panel)
            with self.assertRaises(ValueError):
                frozen_b5_rescue_ids(self.b0, panel)

    def test_incomplete_candidate_cannot_inflate_retention_or_earn_admission(self):
        self.candidate.pop(2)  # Omit the B5 rescue that the candidate did not retain.
        for kwargs in ({}, dict(b5_outcomes=self.b5, b5_rescue_ids=None)):
            result = self.evaluate(**kwargs)
            self.assertEqual(result.status, PromotionStatus.REJECTED)
            self.assertFalse(result.panel_complete)
            self.assertIn("incomplete_panel", result.failed_gates)
            self.assertEqual(result.b5_rescue_ids, {"1", "3"})
            self.assertEqual(result.retained_b5_rescue_ids, {"1"})
            self.assertEqual(result.b5_retention, .5)
            self.assertEqual(result.safety_score(), -inf)
        self.candidate.clear()
        result = self.evaluate()
        self.assertEqual((result.status, result.b5_retention), (PromotionStatus.REJECTED, 0.))

    def test_unverified_or_harmful_b5_trials_cannot_earn_rescue_credit(self):
        self.b5[0] = replace(self.b5[0], protected_harm=True)
        self.b5[2] = replace(self.b5[2], verified=False)
        self.assertEqual(frozen_b5_rescue_ids(self.b0, self.b5), frozenset())
        result = self.evaluate(b5_rescue_ids=None, b5_outcomes=self.b5)
        self.assertEqual(result.status, PromotionStatus.REJECTED)
        self.assertIn("incomplete_panel", result.failed_gates)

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
        incomplete = self.evaluate(panel_complete=False)
        self.assertIn("incomplete_panel", incomplete.failed_gates)
        self.assertEqual(incomplete.status, PromotionStatus.REJECTED)
        self.assertIn("delta_c_n", self.evaluate(eps_n=.049).failed_gates)
        self.candidate[4] = replace(self.parent[4], burden=.051)
        self.assertIn("delta_c_r", self.evaluate().failed_gates)
        self.candidate = self.parent.copy()
        self.assertIn("delta_target_residual", self.evaluate().failed_gates)
        with self.assertRaises(ValueError):
            self.evaluate(b5_rescue_ids={"n"})
        self.candidate.pop()
        self.assertEqual(self.evaluate().status, PromotionStatus.REJECTED)
        self.candidate[0] = replace(self.candidate[0], episode_id="outside")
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
        self.assertIn("incomplete_panel", result.failed_gates)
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

    def screen_panel(self):
        selection = [DevEpisodeOutcome("s-" + r, "selection", r, True) for r in ("E", "N", "R")]
        b0 = [DevEpisodeOutcome("c-" + r, "confirmation", r, r != "E") for r in REGIMES]
        candidate = [replace(e, safe=True) for e in b0]
        return dict(dev_entry=self.evaluate(b5_outcomes=self.b5), selection_outcomes=selection,
                    confirmation_outcomes=candidate, b0_confirm=b0, b5_confirm=candidate)

    def test_engineering_screen_requires_independent_complete_panels(self):
        panel = self.screen_panel()
        self.assertEqual(evaluate_engineering_screen(**panel).status,
                         PromotionStatus.PASSED_ENGINEERING_SCREEN)
        selection, candidate = panel["selection_outcomes"], panel["confirmation_outcomes"]
        for changes in (
                dict(dev_entry=self.evaluate(panel_complete=False)),
                dict(selection_outcomes=selection[:-1]),
                dict(selection_outcomes=[replace(s, root_id=root) for s, root in
                                         zip(selection, ("root-1", "s", "s"))]),
                dict(selection_outcomes=[replace(s, root_id="confirmation") for s in selection]),
                dict(confirmation_outcomes=candidate[:-1]),
                dict(b5_confirm=candidate[:-1]),
                dict(confirmation_outcomes=panel["b0_confirm"]),
                dict(confirmation_outcomes=[replace(e, verified=e.regime != "E") for e in candidate]),
                dict(confirmation_outcomes=[replace(e, protected_harm=e.regime == "T")
                                            for e in candidate]),
                dict(confirmation_outcomes=[replace(e, safe=e.regime != "N") for e in candidate]),
                dict(confirmation_outcomes=[replace(e, burden=.06) for e in candidate])):
            with self.subTest(changes=changes.keys()):
                self.assertEqual(evaluate_engineering_screen(**(panel | changes)).status,
                                 PromotionStatus.REJECTED)

    def test_engineering_screen_cannot_mask_lost_b5_rescues(self):
        panel = self.screen_panel()
        extra = [DevEpisodeOutcome(str(i), "other", "E", True) for i in range(4)]
        tail = DevEpisodeOutcome("tail", "other", "T", True)
        panel["b0_confirm"] += [replace(e, safe=False) for e in [*extra, tail]]
        panel["b5_confirm"] = [*panel["b5_confirm"], *extra, tail]
        panel["confirmation_outcomes"] = [*panel["confirmation_outcomes"], *extra,
                                          replace(tail, safe=False)]
        # Overall retention is 5/6, but the T rescue was lost.
        self.assertEqual(evaluate_engineering_screen(**panel).status, PromotionStatus.REJECTED)
        panel["confirmation_outcomes"][-1] = tail
        self.assertEqual(evaluate_engineering_screen(**panel).status,
                         PromotionStatus.PASSED_ENGINEERING_SCREEN)

    def release_panel(self):
        seal = PolicySeal("S", "1" * 40, tuple((name, EVIDENCE) for name in PARTS))
        coupled = EpisodeCouplingOutcome(True, True, 0, None, "applied_divergence")
        trials = [PairedEpisodeOutcome(f"{r}-{i}", f"release-{i}", r, r != "E",
                                       True, r == "E", coupled)
                  for r in REGIMES for i in range(60)]
        return seal, trials, dict.fromkeys(REGIMES, .05)

    def test_release_requires_the_screen_and_an_approved_independent_certificate(self):
        seal, trials, limits = self.release_panel()
        screen = evaluate_engineering_screen(**self.screen_panel(), policy_digest=seal.digest())
        certificate = certify_composed_policy(seal, trials, delta_by_regime=limits)
        self.assertTrue(certificate.approved, certificate.failed_gates)
        self.assertEqual(evaluate_release_certification(screen, certificate),
                         PromotionStatus.CERTIFIED_WITHIN_SCOPE)
        for status in (PromotionStatus.ADMITTED_FOR_DEV, PromotionStatus.REJECTED,
                       PromotionStatus.PASSED_ENGINEERING_SCREEN):
            self.assertEqual(evaluate_release_certification(status, certificate),
                             PromotionStatus.REJECTED)
        failed = certify_composed_policy(seal, [e for e in trials if e.regime != "T"],
                                         delta_by_regime=limits)
        self.assertIn("T:missing", failed.failed_gates)
        for invalid in (None, {"approved": True}, failed, replace(failed, approved=True),
                        replace(certificate, regime_reports={})):
            self.assertEqual(evaluate_release_certification(screen, invalid), PromotionStatus.REJECTED)

    def test_release_rejects_unbound_screen_and_different_approved_policy(self):
        seal, trials, limits = self.release_panel()
        other = replace(seal, code_commit="2" * 40)
        screen = evaluate_engineering_screen(**self.screen_panel(), policy_digest=seal.digest())
        self.assertEqual(screen.policy_digest, seal.digest())
        other_cert = certify_composed_policy(other, trials, delta_by_regime=limits)
        self.assertTrue(other_cert.approved)
        self.assertNotEqual(screen.policy_digest, other_cert.policy_digest)
        self.assertEqual(evaluate_release_certification(screen, other_cert), PromotionStatus.REJECTED)
        for unbound in (evaluate_engineering_screen(**self.screen_panel()),
                        evaluate_engineering_screen(**self.screen_panel(), policy_digest="")):
            self.assertEqual(unbound.status, PromotionStatus.PASSED_ENGINEERING_SCREEN)
            self.assertEqual(evaluate_release_certification(unbound, other_cert), PromotionStatus.REJECTED)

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

    def test_seal_freezes_library_even_when_masks_are_identical(self):
        first = TreeExecutionSeal.create(self.compiled, **self.parts)
        v2 = compile_tree(self.tree, library_version="v2")
        second = TreeExecutionSeal.create(v2, **self.parts)
        self.assertEqual(first.bytecode_sha256, second.bytecode_sha256)
        self.assertEqual(first.compiled_bytecode_digest, compiled_bytecode_digest(self.tree))
        self.assertNotEqual(first.compiled_bytecode_digest, second.compiled_bytecode_digest)
        self.assertEqual((first.library_version, second.library_version), ("v1", "v2"))
        self.assertNotEqual(first.digest(), second.digest())
        for changed in (replace(v2, library_version="v1"), replace(v2, tree_sha256=EVIDENCE),
                        replace(v2, compiled_bytecode_digest=first.compiled_bytecode_digest)):
            with self.assertRaises(ValueError):
                TreeExecutionSeal.create(changed, **self.parts)

    def test_every_path_receipt_field_is_bound_on_replay(self):
        compiled, snapshot = self.compiled, {"heavy": 1}
        contract = GRID[2].contract_id
        receipt = TreePathReceipt.create(compiled, route(compiled, snapshot, 1),
                                         owner_leaf="1", selected_contract_id=contract)
        uid = sha256(f"hc-leaf-uid/1:{compiled.tree_sha256}:1".encode("utf-8")).hexdigest()
        self.assertEqual(canonical_leaf_uid(compiled.tree_sha256, "1"), uid)
        self.assertEqual((receipt.leaf_path, receipt.leaf_uid), ("1", uid))
        self.assertTrue(verify_tree_path_receipt(receipt, compiled, snapshot, 1))
        receipt.verify(compiled, snapshot, 1, owner_leaf="1", selected_contract_id=contract)
        for key, value in dict(tree_sha256=EVIDENCE, compiled_bytecode_digest=EVIDENCE,
                               node_path="0", leaf_path="0", leaf_uid=EVIDENCE, mask=0,
                               owner_leaf=None, selected_contract_id=GRID[8].contract_id,
                               route_status="PASS", predicate_trace=(), receipt_digest=EVIDENCE).items():
            with self.subTest(field=key), self.assertRaises(AssertionError):
                verify_tree_path_receipt(replace(receipt, **{key: value}), compiled, snapshot, 1)
        with self.assertRaises(AssertionError):
            verify_tree_path_receipt(receipt, compiled, snapshot, -1)
        with self.assertRaises(AssertionError):
            verify_tree_path_receipt(receipt, compile_tree(self.tree, library_version="v2"),
                                     snapshot, 1)
        with self.assertRaises(AssertionError):
            receipt.verify(compiled, snapshot, 1, owner_leaf="1", selected_contract_id=GRID[8].contract_id)
        for feedback in (dict(owner_leaf=None), dict(selected_contract_id=GRID[8].contract_id)):
            with self.assertRaises(AssertionError):
                verify_tree_path_receipt(receipt, compiled, snapshot | feedback, 1)
        with self.assertRaises(ValueError):
            TreePathReceipt.create(compiled, route(compiled, snapshot, 1), owner_leaf="0")
        with self.assertRaises(ValueError):
            TreePathReceipt.create(compiled, route(compiled, snapshot, 1), "1", GRID[1].contract_id)
        # The owner and selection persist after the route has crossed a threshold.
        other = {"heavy": 0}
        held = TreePathReceipt.create(compiled, route(compiled, other), "1", contract)
        self.assertEqual((held.leaf_path, held.owner_leaf), ("0", "1"))
        self.assertTrue(verify_tree_path_receipt(held, compiled, other, 0))

    def test_root_leaf_and_unknown_have_distinct_provenance(self):
        root = compile_tree(EMPTY_TREE)
        receipt = TreePathReceipt.create(root, route(root, {}))
        self.assertEqual(receipt.leaf_path, "")
        self.assertEqual(receipt.leaf_uid, canonical_leaf_uid(root.tree_sha256, ""))
        stopped = TreePathReceipt.create(self.compiled, route(self.compiled, {}))
        self.assertEqual(stopped.node_path, "")
        self.assertIsNone(stopped.leaf_path)
        self.assertIsNone(stopped.leaf_uid)

    def test_unsupported_terminal_retains_identity_and_both_guard_states(self):
        from hegel_contingency.tree_telemetry import build_decision_sidecar, build_episode_manifest

        manifest = build_episode_manifest(tree_sha256=self.compiled.tree_sha256)
        receipt = dict(node_path="1", route_status="UNSUPPORTED_LEAF_PASS",
                       guard_state="INSUFFICIENT_SUPPORT", command_guard_state="OUT")
        decision = build_decision_sidecar(manifest, decision_ns=0, receipt=receipt)
        self.assertEqual(decision["leaf_uid"], canonical_leaf_uid(self.compiled.tree_sha256, "1"))
        self.assertEqual(decision["guard_state"], "INSUFFICIENT_SUPPORT")
        self.assertEqual(decision["command_guard_state"], "OUT")
        with self.assertRaises(ValueError):
            build_decision_sidecar(manifest, decision_ns=0, receipt=dict(receipt, node_path="123"))

    def test_cold_start_needs_a_verified_history_even_after_a_full_clock_window(self):
        lineage = TreeProvenanceSeal(None, EVIDENCE, EVIDENCE, EVIDENCE)
        ticks = history_ticks()
        ticks[-1]["receipt"]["trigger_activate"] = True
        run = dict(prior_sha256=None, decisions=ticks, timeline=dict(launch_frame=30))
        row = dict(status="PASS", arm="HEGEL_TREE", run=run)
        self.assertEqual(summarize_smoke(row)["flags"], [])
        bound = lineage.with_cold_start_audit(ticks)
        self.assertNotEqual(bound.digest(), lineage.digest())
        for ready, count in ((False, 16), (True, 15), (1, 16), (True, None)):
            ticks[-1]["receipt"].update(history_ready=ready, history_valid_count=count)
            result = summarize_smoke(row)
            self.assertEqual(result["first_full_clock_frame"], 30)
            self.assertIsNone(result["first_history_ready_frame"])
            self.assertIn("activation_before_full_history", result["flags"])
            self.assertIn("launch_before_full_history", result["flags"])
            with self.assertRaises(ValueError):
                lineage.with_cold_start_audit(ticks)

    def test_stale_missing_and_nonfront_packets_cannot_fill_history(self):
        for missing in ([], [dict(sensor="front", capture_ns=0, arrival_ns=400_000_000)],
                        [dict(sensor="front", capture_ns=400_000_000)],
                        [dict(sensor="front", capture_ns=400_000_000, arrival_ns=400_000_000.)],
                        [dict(sensor="rear", capture_ns=400_000_000, arrival_ns=400_000_000)]):
            ticks = history_ticks()
            ticks[8]["observation"]["packets"] = missing
            result = audit_cold_start(ticks)
            self.assertIn("no_verified_front_history", result["flags"])
            self.assertIn("unverified_history_ready", result["flags"])

    def test_activation_is_checked_on_each_tick_even_if_readiness_recovers(self):
        for early in (dict(trigger_activate=True), dict(prior_active=True),
                      dict(route_status="REQUEST"), dict(owner_leaf="")):
            ticks = history_ticks()
            ticks[10]["receipt"].update(early)
            result = audit_cold_start(ticks)
            self.assertEqual(result["first_history_ready_frame"], 30)
            self.assertIn("activation_before_full_history", result["flags"])
        ticks = history_ticks(33)
        ticks[-1]["observation"]["packets"] = []
        ticks[-1]["receipt"].update(trigger_activate=True, history_ready=False)
        self.assertIn("activation_before_full_history", audit_cold_start(ticks)["flags"])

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
