"""Offline Stage 4B development, replay, and authority checks on synthetic data."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hegel_contingency import (
    contingency_arms as arms, continuation_bank as bank, dev_criticality_v1 as dev,
    dev_manifest_v2, ipc_protocol, tree_compile, tree_promotion as promotion,
    tree_guard, tree_provenance, tree_revision, tree_runtime, tree_schema,
)
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import extract_contact_profile
from hegel_contingency.continuation_bank import DevelopmentScope
from hegel_contingency.receipts import EpisodeCouplingOutcome
from hegel_contingency.track_s import TrackSObservation
from hegel_contingency.tree_schema import EMPTY_TREE

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import evaluate_dev_criticality_v1 as evaluator
    import evaluate_v4_engineering_screen as screen
    import run_crossed_speed_delay_probe as probe

loop = screen.loop
matrix = loop.matrix


class ScopeAndRevisionTests(unittest.TestCase):
    def setUp(self):
        self.scope = DevelopmentScope(dev.SCHEMA, "c" * 64, "dev_criticality", canonical_digest(["family"]),
                                      "experiment", "exogenous", loop.REGIMES, ("family",))
        self.tree = dict(EMPTY_TREE, library_version="v3")

    def world(self, i, policy):
        records = {p: bank.ContinuationRecord(str(i), "family", 0, "a" * 64, p, bank.FEASIBLE, 0., True)
                   if p == policy else bank.ContinuationRecord(str(i), "family", 0, "a" * 64, p, bank.INFEASIBLE)
                   for p in bank.continuation_policies("v3")}
        return bank.ContinuationWorld(str(i), "family", 0, "a" * 64, (loop.tree_digest(self.tree), ""),
                                      {}, records, partition=self.scope.partition, scope=self.scope,
                                      regime="E", library_version="v3", current_loss=1.)

    def test_only_validated_development_pairs_and_regime_subsets(self):
        self.assertEqual(bank.ALLOWED_TRAINING_SCOPES, {
            (dev_manifest_v2.SCHEMA, "discover"), (dev.SCHEMA, "dev_criticality")})
        discover = replace(self.scope, manifest_schema=dev_manifest_v2.SCHEMA, partition="discover",
                           regime_set=("N",))
        self.assertEqual(discover, DevelopmentScope.from_dict(loop._json(discover)))
        world = self.world(0, "FIRM_ZERO_FULL")
        projected = world.to_revision_world()
        diagnosis = tree_revision.diagnose_leaf_residuals("", [projected])
        self.assertEqual(diagnosis.partition, self.scope.partition)
        for item in (self.scope, world, projected, diagnosis):
            for partition in ("selection", "unopened_confirmation", "replication_sealed", "T", "discover"):
                with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                    replace(item, partition=partition)
        for regimes in ((), ("T",), ("N", "T")):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                replace(self.scope, regime_set=regimes)
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                replace(diagnosis, regimes=regimes)
        for change in (dict(scope=None), dict(scope=discover), dict(regime="T")):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                replace(world, **change)
        changed = replace(self.scope, experiment_id="other")
        other = replace(self.world(1, "FIRM_ZERO_FULL"), scope=changed)
        self.assertNotEqual(world.outcome_digest, replace(world, scope=changed).outcome_digest)
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            tree_revision.diagnose_leaf_bundle("", [world, other])

    def test_scope_requires_membership_even_with_a_valid_digest(self):
        metadata = asdict(self.scope)
        del metadata["eligible_families"]
        denial = "SEALED_WITNESS_VIOLATION: DevelopmentScope requires non-empty eligible_families"
        with self.assertRaisesRegex(ValueError, denial):
            DevelopmentScope(**metadata)
        with self.assertRaisesRegex(ValueError, denial):
            DevelopmentScope.from_dict(metadata)
        for families in ((), [], "family", ("",), ("family", " "), ("family", 12)):
            with self.subTest(families=families), self.assertRaisesRegex(ValueError, denial):
                DevelopmentScope(**metadata, eligible_families=families)
        names = ["second", "family", "second"]
        scope = replace(self.scope, eligible_family_digest=canonical_digest(["family", "second"]),
                        eligible_families=names)
        names.append("sealed")
        self.assertEqual(scope.eligible_families, ("family", "second"))
        with self.assertRaisesRegex(ValueError, "family outside development scope"):
            scope.assert_family_allowed("sealed")

    def test_scope_binds_families_before_reading_witness_outcomes(self):
        scope = self.scope
        self.assertEqual(DevelopmentScope.from_dict(loop._json(scope)), scope)
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            replace(scope, eligible_families=("sealed",))
        w = replace(self.world(0, "PASS"), scope=scope)
        denial = "SEALED_WITNESS_VIOLATION: family outside development scope"
        with self.assertRaisesRegex(ValueError, denial):
            replace(w, root_id="sealed")
        for change in (dict(root_id="sealed"), dict(family_id="sealed")):
            with self.assertRaisesRegex(ValueError, denial):
                replace(w.to_revision_world(), **change)
        forged = SimpleNamespace(partition=scope.partition, scope=scope, regime="E", root_id="sealed")
        with self.assertRaisesRegex(ValueError, denial):
            tree_revision.diagnose_leaf_residuals("", [forged])
        metadata = dict(scope=scope, partition=scope.partition, group_key=w.group_key)
        for record, extra in ((replace(w.records["PASS"], root_id="sealed"), {}),
                              (w.records["PASS"], {"family_uid": "sealed"})):
            with self.assertRaisesRegex(ValueError, denial):
                bank.build_conflict_worlds_from_continuations(
                    [record], {w.world_id: dict(metadata, **extra)}, lambda _: self.fail("opened sealed data"))

    def test_matched_v2_rejects_sealed_rows_even_after_an_incomplete_world(self):
        incomplete = SimpleNamespace(partition="discover", regime="E", policy_states={})
        for partition, regime in (("selection", "E"), ("unopened_confirmation", "E"), ("discover", "T")):
            forged = SimpleNamespace(partition=partition, regime=regime)
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                tree_revision.matched_v2_evidence(iter((incomplete, forged)))

    def test_v3_banks_and_scoped_replace_and_split_proposals(self):
        v1 = ("PASS", "LIGHT_ZERO_FULL", "FIRM_ZERO_EARLY", "LIGHT_AWAY_FULL",
              "FIRM_AWAY_EARLY", "FULL_ADMISSIBLE")
        self.assertEqual(bank.CONTINUATION_BANK_V1, v1)
        self.assertEqual(bank.CONTINUATION_BANK_V2, v1[:-1] + ("PURE_LAT_AWAY_EARLY", "FULL_ADMISSIBLE"))
        self.assertEqual(bank.continuation_policies("v3"), bank.CONTINUATION_BANK_V3)
        self.assertEqual(set(bank.CONTINUATION_BANK_V3) - set(bank.CONTINUATION_BANK_V2),
                         {"FIRM_ZERO_FULL", "FIRM_AWAY_FULL"})
        for lat in ("ZERO", "AWAY"):
            policy = f"FIRM_{lat}_FULL"
            self.assertEqual(bank.continuation_action(policy, "v3"),
                             dict(mode="PREP", dv="FIRM", lat=lat, duration="FULL", gate="STANDARD"))
            for version in ("v1", "v2"):
                with self.assertRaises(ValueError):
                    bank.continuation_action(policy, version)
        evidence = []
        for i, policy in enumerate(("FIRM_ZERO_FULL", "FIRM_AWAY_FULL")):
            w = self.world(i, policy)
            evidence.append(dict(world_id=w.world_id, group_key=w.group_key, scope=loop._json(w.scope),
                                 partition=w.partition, regime=w.regime, library_version=w.library_version,
                                 snapshot={"stop_margin_mm": -2001 + i}, current_loss=w.current_loss,
                                 records=[asdict(r) for r in w.records.values()]))
            bundle = loop._diagnose_group("", evidence, "v3", return_bundle=True)
            self.assertEqual(bundle.scope, self.scope)
            self.assertEqual(bundle.actionable.residual_class, ("CLASS_A_REPLACE", "CLASS_B_SPLIT")[i])
            proposer = loop._proposer(SimpleNamespace(rounds=1, proposer_backend="deterministic"))
            result = loop._propose(proposer, self.tree, [bundle], evidence, "v3")
            self.assertEqual(result["library_version"], "v3")
            self.assertEqual(proposer.provenance[0]["scope"], asdict(self.scope))
            self.assertEqual(proposer.provenance[0]["partition"], "dev_criticality")
            if i:
                self.assertEqual(result["root"]["test"], dict(feature="stop_margin_mm", ge=-2000))
                self.assertEqual(result["root"]["yes"]["leaf"], bank.continuation_action(policy))
            else:
                self.assertEqual(result["root"]["leaf"], bank.continuation_action(policy))


class ProfileAndGateTests(unittest.TestCase):
    def test_burden_parity_through_both_online_metrics(self):
        def motion(v):
            tick = dict(observation=dict(ego=dict(speed_mps=v, accel_mps2=0.)),
                        receipt=dict(u_applied=dict(brake=0., steer=0.)))
            return matrix.telemetry.reference_motion(dict(decisions=[tick] * 157, prehistory_s=3.5, completed=True))

        panel = object.__new__(loop.DiscoverPanel)
        panel.roots, panel.reference, trials = {}, {}, {}
        panel.emergency_reference = None
        for name, profile in dev.STRATA.items():
            speed = profile["ego_speed_mps"]
            panel.roots[name] = dict(criticality_profile=profile)
            for regime in ("N", "R"):
                key = name, regime, "exogenous"
                base = dict(motion=motion(speed), safe=True, family_uid=name, contacts=set())
                panel.reference[key] = {"B0": base}
                trials[key] = {loop.ARM: dict(base, motion=motion(speed - 1.))}
        coupling = EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence")
        with patch.object(panel, "_load", return_value=trials), patch.object(matrix, "_couple", return_value=coupling):
            outcomes, _, _ = panel.evaluate("test", None, None, None, replay_shard="test")
        for row in outcomes:
            key = tuple(row.episode_id.split("/"))
            base = panel.reference[key]["B0"]
            expected, full = evaluator._burdens(panel.roots, {key: dict(trials[key], B0=base)}, loop.ARM, key[1])
            speed = dev.STRATA[key[0]]["ego_speed_mps"]
            self.assertEqual(expected, loop._burden(base, trials[key][loop.ARM]["motion"], v_ref=speed))
            self.assertEqual(expected, row.burden)
            self.assertEqual(full, panel.burden_vectors[row.episode_id])
        self.assertEqual(loop._reference_speed({}), 13.)

    def test_causal_stopping_anchor_independent_of_suffix(self):
        def tick(overlap, j):
            return {"receipt": dict(history_ready=True, bound=True, route_status="PASS", j_base=1.,
                                    emergency_active=False, library_complete=True, leaf_support_state="ACTIVE",
                                    j_imm_full=j, w_wait_full=.5, phase="BASE",
                                    snapshot=dict(overlap_bp=overlap, edge_proximity_bp=8500))}
        prefix = [tick(9000, .1), tick(6000, .1)]
        self.assertEqual(loop.choose_anchor_causal(prefix + [tick(2000, .9)]), 1)
        self.assertEqual(loop.choose_anchor_causal(prefix + [tick(8500, .2)]), 1)
        self.assertEqual(loop.choose_anchor_v2(prefix + [tick(2000, .9)]), 2)

    def test_missing_or_regressed_emergency_cannot_pass_either_gate(self):
        parent = [promotion.DevEpisodeOutcome(r, "family", r, r in ("N", "R")) for r in loop.REGIMES]
        trial = [replace(e, safe=True) if e.regime == "E" else e for e in parent]
        emergency = [replace(e, safe=True) for e in parent]
        for initial in (True, False):
            options = dict(support_ok=True, panel_complete=True, b5=(), qualify_t0=initial, noncontact_failures=set())
            missing = loop._dev_gate(parent, trial, parent, **options, require_b0_emg=True)
            self.assertIn("missing_emergency_reference", missing.failed_gates)
            veto = loop._dev_gate(parent, trial, parent, **options, b0_emg=emergency)
            self.assertIn("b0_emg_protected_harm", veto.failed_gates)
            self.assertEqual(veto.status, "REJECTED")
            unclocked = loop._dev_gate(parent, trial, parent, **options, b0_emg=parent)
            self.assertEqual(unclocked.status, "REJECTED")
            self.assertFalse(unclocked.panel_complete)
            self.assertFalse(promotion.has_formal_admission(unclocked))
            self.assertIn("missing_emergency_contact_clock", unclocked.evidence_errors)


class RepairAdvancementTests(unittest.TestCase):
    @staticmethod
    def profile(*events):
        actors = dict(ego=1, cross=2, rear=3, van=4, other=5)
        return extract_contact_profile(dict(
            timeline=dict(observation_start_frame=100), actors=actors,
            collisions=[dict(frame=100 + tick, other_actor_id=actors[role]) for role, tick in events]))

    def setUp(self):
        clean = self.profile()
        cross = self.profile(("cross", 3))
        self.emg = [promotion.DevEpisodeOutcome(
            f"0/{r}/exogenous", "family", r, r in ("N", "R"),
            contact_profile=clean if r in ("N", "R") else cross) for r in ("E", "E_R", "N", "R")]
        self.base = self.emg.copy()
        self.base[1] = replace(self.emg[1], contact_profile=self.profile(("cross", 3), ("rear", 6), ("van", 9)))
        self.parent = [replace(self.base[0], safe=True, contact_profile=clean), *self.base[1:]]
        self.child = self.parent.copy()
        self.child[1] = replace(self.parent[1], contact_profile=self.profile(("cross", 3), ("rear", 6)))
        self.options = dict(b0_emg_outcomes=self.emg, require_b0_emg=True, support_ok=True, panel_complete=True)

    def advance(self, **kwargs):
        return promotion.evaluate_repair_advancement(
            iter(self.parent), iter(self.child), iter(self.base), **dict(self.options, **kwargs))

    def test_all_development_gates_reject_unauthorized_families_and_missing_scope_regimes(self):
        scope = DevelopmentScope(dev.SCHEMA, "c" * 64, "dev_criticality", canonical_digest(["family"]),
                                 "exp", "exogenous", loop.REGIMES, ("family",))
        for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion,
                     promotion.evaluate_repair_advancement):
            for sealed in (False, True):
                def panel(rows):
                    if sealed:
                        return [replace(e, root_id="replication-family") for e in rows]
                    return [e for e in rows if e.regime != "E_R"]

                args = [panel(self.child), panel(self.base)]
                if gate != promotion.evaluate_t0_qualification:
                    args.insert(0, panel(self.parent))
                options = dict(self.options, scope=scope, partition=scope.partition,
                               b5_rescue_ids=(), b0_emg_outcomes=panel(self.emg))
                if sealed:
                    with self.assertRaisesRegex(ValueError, "family outside development scope"):
                        gate(*args, **options)
                else:
                    entry = gate(*args, **options)
                    self.assertEqual(entry.status, "REJECTED")
                    self.assertIn("incomplete_panel", entry.failed_gates)

    def test_scoped_panel_requires_each_regime_for_each_family(self):
        families = ("family", "other")
        scope = DevelopmentScope(dev.SCHEMA, "c" * 64, "dev_criticality", canonical_digest(list(families)),
                                 "exp", "exogenous", loop.REGIMES, families)

        def panel(rows):
            return rows + [replace(e, root_id="other", episode_id="1/" + e.regime + "/exogenous")
                           for e in rows]

        base, candidate = panel(self.base), panel(self.child)
        for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion,
                     promotion.evaluate_search_advancement, promotion.evaluate_repair_advancement):
            def evaluate(reference, trial):
                args = (trial, reference) if gate == promotion.evaluate_t0_qualification else (
                    reference, trial, reference)
                return gate(*args, scope=scope, partition=scope.partition, b5_rescue_ids=(),
                            support_ok=True, panel_complete=True, b0_emg_outcomes=reference)

            with self.subTest(gate=gate.__name__):
                self.assertNotEqual(evaluate(base, candidate).status, "REJECTED")
                seven = [e for e in base if e.episode_id != "1/E_R/exogenous"]
                self.assertEqual(len(seven), 7)
                self.assertEqual({e.regime for e in seven}, set(scope.regime_set))
                entry = evaluate(seven, [e for e in candidate if e.episode_id != "1/E_R/exogenous"])
                self.assertEqual(entry.status, "REJECTED")
                self.assertIn("incomplete_panel", entry.failed_gates)
                self.assertFalse(entry.panel_complete)

    def test_optional_emergency_cannot_hide_a_contact_regression_by_stripping_one_clock(self):
        # The child rescues E but adds a secondary rear contact against self.emg on E_R.
        def strip(rows):
            self.assertEqual(rows[1].regime, "E_R")
            return [rows[0], replace(rows[1], contact_profile=None), *rows[2:]]

        options = dict(support_ok=True, panel_complete=True, b5_rescue_ids=())
        for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion,
                     promotion.evaluate_search_advancement, promotion.evaluate_repair_advancement):
            def evaluate(candidate, emergency, parent):
                args = (candidate, self.base)
                if gate != promotion.evaluate_t0_qualification:
                    args = (parent, *args)
                return gate(*args, b0_emg_outcomes=emergency, **options)

            cases = [(self.emg, self.base, "b0_emg_protected_harm")]
            if gate != promotion.evaluate_t0_qualification:
                cases.extend([(self.base, self.emg, "new_protected_harm"),
                              (None, self.emg, "new_protected_harm")])
            for emergency, parent, harm in cases:
                intact = evaluate(self.child, emergency, parent)
                self.assertIn(harm, getattr(intact, "formal_failed_gates", intact.failed_gates))
                panels = dict(candidate=self.child, emergency=emergency, parent=parent)
                for arm in ("candidate", "emergency" if harm == "b0_emg_protected_harm" else "parent"):
                    with self.subTest(gate=gate.__name__, arm=arm, emergency=emergency is not None):
                        entry = evaluate(**dict(panels, **{arm: strip(panels[arm])}))
                        self.assertEqual(entry.status, "REJECTED")
                        self.assertIn("missing_emergency_contact_clock", entry.failed_gates)
                        self.assertFalse(entry.panel_complete)

    def test_optional_emergency_clocks_triggered_by_scope_or_native_b0_alone(self):
        scope = DevelopmentScope(dev_manifest_v2.SCHEMA, "c" * 64, "discover", canonical_digest(["family"]),
                                 "exp", "exogenous", loop.REGIMES, ("family",))
        base = [replace(e, contact_profile=None) for e in self.base]
        candidate = [replace(e, safe=True) for e in base]
        options = dict(b5_rescue_ids=(), support_ok=True, panel_complete=True)
        for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion):
            def evaluate(native, **kwargs):
                args = (candidate, native) if gate == promotion.evaluate_t0_qualification else (
                    base, candidate, native)
                return gate(*args, **options, **kwargs)

            legacy = evaluate(base, b0_emg_outcomes=base)
            self.assertTrue(promotion.has_formal_admission(legacy))
            for entry in (evaluate(base, b0_emg_outcomes=base, scope=scope),
                          evaluate([self.base[0], *base[1:]], b0_emg_outcomes=base)):
                self.assertEqual(entry.status, "REJECTED")
                self.assertIn("missing_emergency_contact_clock", entry.failed_gates)

    def test_removing_any_contact_clock_cannot_qualify_promote_or_advance(self):
        for gate in (promotion.evaluate_t0_qualification, promotion.evaluate_dev_promotion,
                     promotion.evaluate_search_advancement, promotion.evaluate_repair_advancement):
            panels = dict(candidate=self.child, emergency=self.emg)
            if gate != promotion.evaluate_t0_qualification:
                panels["parent"] = self.parent
            if gate == promotion.evaluate_repair_advancement:
                panels["base"] = self.base
            for label, panel in panels.items():
                for i, episode in enumerate(panel):
                    with self.subTest(gate=gate.__name__, arm=label, regime=episode.regime):
                        rows = panel.copy()
                        rows[i] = replace(episode, contact_profile=None)
                        modified = dict(panels, **{label: rows})
                        args = [modified["candidate"], modified.get("base", self.base)]
                        if "parent" in modified:
                            args.insert(0, modified["parent"])
                        entry = gate(*args, **dict(self.options, b5_rescue_ids=(),
                                                  b0_emg_outcomes=iter(modified["emergency"])))
                        self.assertEqual(entry.status, "REJECTED")
                        self.assertFalse(promotion.has_formal_admission(entry))
                        self.assertIn("missing_emergency_contact_clock", entry.failed_gates)
        self.base[1] = replace(self.base[1], contact_profile=None)
        rejected = self.advance(b0_emg_outcomes=None, require_b0_emg=False)
        self.assertEqual(rejected.status, "REJECTED")
        self.assertFalse(rejected.admitted_eligible)
        self.assertIn("missing_emergency_contact_clock", rejected.failed_gates)
        with self.assertRaisesRegex(ValueError, "missing_emergency_contact_clock"):
            promotion.violation_set(self.child, self.base, self.emg)

    def test_repair_loop_cannot_admit_through_the_parallel_formal_gate(self):
        panel = object.__new__(loop.DiscoverPanel)
        panel.args = SimpleNamespace(search_mode="repair_staged_v1", require_b0_emg=False)
        panel.b0, panel.b5, panel.b0_emg, panel.noncontact_failures = self.base, (), None, set()
        panel.keys = {e.episode_id for e in self.base}
        self.child[1] = replace(self.child[1], safe=True, contact_profile=self.profile())
        self.assertEqual(panel.gate(self.parent, self.child, True).status, "ADMITTED_FOR_DEV")
        self.base[1] = replace(self.base[1], contact_profile=None)
        blocked = panel.gate(self.parent, self.child, True)
        self.assertEqual(blocked.status, "REJECTED")
        self.assertIn("missing_emergency_contact_clock", blocked.failed_gates)

    def test_strict_subset_repair_and_formal_admission_are_distinct(self):
        scope = DevelopmentScope("dev-criticality/1", "a"*64, "dev_criticality", canonical_digest(["family"]),
                                 "sprint-c", "exogenous", ("E", "E_R", "N", "R"), ("family",))
        entry = self.advance(partition=scope.partition, scope=scope, b0_emg_outcomes=iter(self.emg))
        self.assertEqual(entry.scope, scope)
        self.assertEqual(entry.status, "REPAIR_ONLY")
        self.assertFalse(entry.admitted_eligible)
        self.assertIn("b0_emg_protected_harm", entry.formal_failed_gates)
        self.assertEqual(entry.vs_b0.wins, {"0/E/exogenous"})
        self.assertLess(entry.candidate_violations, entry.parent_violations)
        self.assertEqual(entry.candidate_violations, {("0/E_R/exogenous", "B0_emg", "secondary_role", "rear")})
        self.child[1] = replace(self.child[1], safe=True, contact_profile=self.profile())
        admitted = self.advance()
        self.assertTrue(admitted.admitted_eligible)
        self.assertEqual(admitted.status, "ADMITTED_FOR_DEV")

    def test_new_comparator_role_veto_even_with_fewer_total_violations(self):
        self.child[1] = replace(self.child[1], contact_profile=self.profile(("cross", 3), ("other", 8)))
        for comparator in ("B0", "B0_emg"):
            native, emergency = self.child, self.emg
            if comparator == "B0":
                native, emergency = emergency, native
            result = promotion.evaluate_repair_advancement(
                self.parent, self.child, native, **dict(self.options, b0_emg_outcomes=emergency))
            self.assertEqual(result.status, "REJECTED")
            self.assertIn("new_violation", result.failed_gates)
            self.assertIn(("0/E_R/exogenous", comparator, "secondary_role", "other"),
                          result.candidate_violations - result.parent_violations)

    def test_boolean_fallback_and_clocked_primary_harms(self):
        ref = [promotion.DevEpisodeOutcome("id", "family", "E", True)]
        trial = [replace(ref[0], safe=False, protected_harm=True)]
        self.assertEqual(promotion.violation_set(trial, ref),
                         {("id", "B0", "safe_loss", "safe"), ("id", "B0", "protected_harm", "any")})
        earlier = [replace(self.emg[0], contact_profile=self.profile(("cross", 2), ("rear", 2)))]
        self.assertEqual(promotion.violation_set(earlier, self.emg[:1]), {
            ("0/E/exogenous", "B0", "primary_role", "cross"), ("0/E/exogenous", "B0", "primary_role", "rear")})

    def test_verified_complete_supported_panel_and_retained_wins_required(self):
        unverified = [replace(self.emg[0], verified=False), *self.emg[1:]]
        for overrides in (dict(support_ok=False), dict(panel_complete=False),
                          dict(b0_emg_outcomes=None), dict(b0_emg_outcomes=unverified)):
            self.assertEqual(self.advance(**overrides).status, "REJECTED")
        self.child[0] = self.base[0]
        lost = self.advance()
        self.assertEqual(lost.status, "REJECTED")
        self.assertIn("lost_protected_wins", lost.failed_gates)

    def test_equal_violations_require_strict_safety_or_cost_improvement(self):
        self.parent = self.child.copy()
        self.parent[2] = replace(self.parent[2], burden=.04)
        for delta, status in ((0., "REJECTED"), (-1e-9, "REJECTED"), (-2e-9, "REPAIR_ONLY")):
            self.child[2] = replace(self.parent[2], burden=.04 + delta)
            self.assertEqual(self.advance().status, status)
        self.parent[0] = self.base[0]
        self.child[2] = self.parent[2]
        self.assertEqual(self.advance().status, "REPAIR_ONLY")

    def test_sealed_repair_inputs_rejected(self):
        for partition in ("selection", "unopened_confirmation", "replication_sealed", "T", "dev_criticality"):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                self.advance(partition=partition)
        self.child[0] = replace(self.child[0], regime="T")
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            self.advance()

    def test_repair_cannot_authorize_any_screen(self):
        entry = self.advance()
        self.assertEqual(promotion.evaluate_engineering_screen(entry, [], [], [], []).status, "REJECTED")
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=({}, entry, "a"*64)),
              patch.object(screen, "_partition") as read):
            self.assertEqual(screen.evaluate_selection_only(None, None, None, [1], [2])["status"], "REJECTED")
            self.assertEqual(screen.evaluate_locked_confirmation(None, None, None, [1], [2], [3])["status"],
                             "REJECTED")
            read.assert_not_called()

    def test_matched_physical_budget_holds_scores_without_interpolation(self):
        curves = dict(a=[(0, 0.), (2, .5), (6, 1.), (8, 1.)],
                      b=[(0, 0.), (4, .25), (4, .75), (10, 1.)])
        report = screen.matched_physical_budget_aulc(curves)
        self.assertEqual(report["B_common"], 8)
        self.assertEqual(report["arms"]["a"]["matched_physical_budget_aulc"], .5)
        self.assertEqual(report["arms"]["b"]["matched_physical_budget_aulc"], .375)
        cut = screen.matched_physical_budget_aulc(curves, common_budget=4)
        self.assertEqual(cut["arms"]["a"]["matched_physical_budget_aulc"], .25)
        self.assertEqual(cut["arms"]["b"]["matched_physical_budget_aulc"], 0.)
        held = screen.matched_physical_budget_aulc(dict(a=[(0, 0.)], b=[(2, .75)]), common_budget=6)
        self.assertEqual(held["arms"]["a"]["matched_physical_budget_aulc"], 0.)
        self.assertEqual(held["arms"]["b"]["matched_physical_budget_aulc"], .5)
        for invalid in (0, -1, True, float("inf")):
            with self.assertRaises(ValueError):
                screen.matched_physical_budget_aulc(curves, common_budget=invalid)
        with self.assertRaises(ValueError):
            screen.matched_physical_budget_aulc(dict(curves, a=[(0, 0.), (5, .5), (4, 1.)]), common_budget=3)

    def test_repair_loop_changes_search_only_and_replays_zero_admitted_area(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tree = dict(EMPTY_TREE, library_version="v3")
            split = dict(tree, root=dict(test=dict(feature="stop_margin_mm", ge=0),
                                         no=tree["root"], yes=tree["root"]))
            initial = loop._write(folder / "initial.json", tree)
            refs = loop._write(folder / "refs.json", {})
            args = loop.parse_args([
                "--init-tree-json", str(initial), "--manifest-criticality-v1", str(folder / "dev.json"),
                "--partition", "dev_criticality", "--official-xmls", str(folder / "routes.xml"),
                "--b0-b5-shard", str(refs), "--library-version", "v3", "--search-mode", "repair_staged_v1",
                "--out-dir", str(folder / "out"), "--arm-name", "repair", "--rounds", "3"])
            self.assertTrue(args.require_b0_emg)
            panel = object.__new__(loop.DiscoverPanel)
            panel.args, panel.out, panel.cost, panel.version = args, args.out_dir, 0, "v3"
            panel.partition, panel.manifest_digest = args.partition, "a"*64
            panel.scope = DevelopmentScope("dev-criticality/1", panel.manifest_digest, panel.partition,
                                           loop.canonical_digest(["family"]), "repair", "exogenous", loop.REGIMES,
                                           ("family",))
            panel.reference_digest = panel.emergency_digest = loop._digest(refs)
            panel.seal_digests = dict(B0="0"*64, B5="5"*64, B0_emg="e"*64)
            panel.stack = ("continuous_gap_delayed", dict(client="0.9.15", server="0.9.15"), {}, "f"*40)
            panel.execution_options = ("predictive_v1", True)
            panel.b0, panel.b0_emg, panel.b5, panel.noncontact_failures = self.base, self.emg, set(), set()
            panel.keys = {tuple(e.episode_id.split("/")) for e in panel.b0}
            coupled = EpisodeCouplingOutcome(True, True, 5, None, "applied_divergence")
            panel.parent_coupling = panel.emergency_coupling = {e.episode_id: coupled for e in panel.b0}
            panel.last_trials = {}

            def probe(stem, doc, path):
                panel.cost += len(panel.keys)
                return loop._fit_support(doc, [], {}, "v3")

            def evaluate(stem, doc, *args, **kwargs):
                panel.cost += len(panel.keys)
                panel.policy_digest = loop.tree_digest(doc)
                return (self.parent if doc == tree else self.child), [], []

            panel.evaluate, panel.probe = evaluate, probe
            with (patch.object(loop, "DiscoverPanel", return_value=panel),
                  patch.object(loop, "_propose", side_effect=(split, None, None))):
                ledger = loop.run_loop(args)
            row = screen._read(panel.out / "round_0.json")
            self.assertEqual(row["status"], "REPAIR_ONLY")
            self.assertEqual(row["promotion"]["status"], "REJECTED")
            self.assertFalse(row["search_advancement"]["admitted_eligible"])
            self.assertEqual(row["scope"], ledger["scope"])
            self.assertEqual(row["scope"]["partition"], "dev_criticality")
            self.assertEqual(ledger["search_tree"], split)
            self.assertEqual(ledger["admitted_status"], "B0_FALLBACK")
            self.assertIsNone(ledger["admitted_tree"])
            self.assertEqual(ledger["admitted_curve"], [[0, 0.]])
            self.assertEqual(ledger["AULC_admitted"], 0.)
            self.assertEqual(ledger["AULC_physical"], 0.)
            self.assertEqual(screen._verified_admitted_curve(panel.out, ledger), ([[0, 0.]], 0.))
            second = folder / "second"
            second.mkdir()
            for record in ledger["rounds"]:
                (second / record["file"]).write_bytes((panel.out / record["file"]).read_bytes())
            alternative = dict(ledger, arm_name="second")
            loop._write(second / "ledger.json", alternative)
            self.assertEqual(screen.compare_aulc_dirs([panel.out, second])["arms"]["second"]["AULC_physical"], 0.)
            alternative["scope"] = dict(ledger["scope"], experiment_id="unmatched")
            (second / "ledger.json").write_text(json.dumps(alternative))
            with self.assertRaisesRegex(ValueError, "mismatched.*scope"):
                screen.compare_aulc_dirs([panel.out, second])


class EmergencyScreenTests(unittest.TestCase):
    def test_full_screen_requires_complete_clocks_and_vetoes_either_partition(self):
        from test_sprint_b_geometry_verifier import StagedScreenTests

        dev_rows = [promotion.DevEpisodeOutcome(r, "dev", r, True) for r in loop.REGIMES]
        admitted = promotion.evaluate_t0_qualification(dev_rows, dev_rows, support_ok=True, panel_complete=True)
        seals = {"B0_emg": SimpleNamespace(digest=lambda: "emergency")}
        args = (None, None, None, ["selection"], ["confirmation"])
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=({}, admitted, "a" * 64)),
              patch.object(screen, "_partition") as read):
            with self.assertRaisesRegex(ValueError, "B0_emg"):
                screen.evaluate_screen(*args, require_b0_emg=True)
            with self.assertRaisesRegex(ValueError, "B0_emg"):
                screen.evaluate_screen(*args, b0_emg_shards=[])
            read.assert_not_called()
            for harm in (None, "selection", "confirmation"):
                selection = StagedScreenTests.panel(False, harm=harm == "selection")
                confirmation = StagedScreenTests.panel(True, harm=harm == "confirmation")

                def evaluate():
                    read.side_effect = [(selection, seals), (confirmation, seals)]
                    return screen.evaluate_screen(*args, b0_emg_shards=["emergency"])

                report = evaluate()
                if harm is None:
                    self.assertEqual(report["status"], "PASSED_ENGINEERING_SCREEN")
                    for partition in (selection, confirmation):
                        for arm in ("B0_emg", loop.ARM):
                            with (patch.dict(next(iter(partition.values()))[arm], contact_profile=None),
                                  self.assertRaisesRegex(ValueError, "clocked contact_profile")):
                                evaluate()
                else:
                    self.assertEqual(report["status"], "REJECTED_EMERGENCY_HARM")
                    self.assertTrue(report[harm + "_vs_b0_emg"]["protected_harms"])
                    self.assertIn("b0_emg_protected_harm", report["failed_gates"])


class PhysicalPredicateTests(unittest.TestCase):
    CUTS = dict(stop_margin_mm=(-2000, 0, 3000, 8000),
                opt_loss_500_bp=(1000, 2500, 5000, 7500),
                full_rear_margin_mm=(0, 1000, 3000, 6000))

    def _step(self, version, *, gap=20., rear=True, block_left=False, limit=20.):
        ego = dict(speed_mps=14., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
                   speed_limit_mps=limit, curvature_inv_m=0., red_light_stop_dist_m=None)
        van = dict(kind="occluder", gap_m=gap, speed_mps=0., lateral_m=3.5)
        back = dict(kind="vehicle", gap_m=30., speed_mps=13., lateral_m=0.)
        left = dict(kind="vehicle", gap_m=1., speed_mps=14., lateral_m=-2.5)
        msg = ipc_protocol.make_step(0, ego, [van], [back] if rear else [],
                                     [left] if block_left else [], [[10., 0.]], [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            path.write_text(json.dumps(tree_schema.EMPTY_TREE, sort_keys=True))
            worker = arms.UnifiedPolicyWorkerServer()
            config = dict(arm="HEGEL_TREE", tree_json_path=str(path), library_version=version)
            worker.handle(dict(cmd="reset", episode_id="check", mode="contingency", config=config))
            receipt = worker.handle(msg)
        return worker.executor, receipt, TrackSObservation.from_step(msg)

    def test_legacy_worker_and_schema_bytes(self):
        # Same single-step worker fixture at 77f0e24e9, including the full snapshot.
        for version, settings, code, schema in (
            ("v1", "550f4dc46db097c1e03c9bfc973da4b36c0869c299b64d1255dd5931ce51fb5c",
             "f078b3019bcb44b5539d387675ebdd8a0662c85c6b5e68d8c537648d5b97cbd9",
             "d8fde4f39bfa24038514478f59230e1532eb64afd9fa7bb2d649fa0db6180827"),
            ("v2", "51f9d20d1859867512774ae8eec9cd945e3bf8df1005ff1a98ff568a54c92c12",
             "d9d459c54f787f65d36d1457a4ea0f55d535429a7cd06689aedf4c91a81a8891",
             "a7c607815057e9c24d9f42ba0cb621109099e751b206ad65683a9676fc9efab3"),
        ):
            executor, receipt, _ = self._step(version)
            self.assertEqual(receipt["observation_digest"],
                             "7cf83b1c00e536c321e8e69fe1e178d4bf078f8d02a8b0040bec565188fbc8aa")
            self.assertEqual(receipt["settings_digest"], settings)
            self.assertEqual(receipt["compiled_bytecode_digest"], code)
            self.assertEqual(canonical_digest(tree_schema.build_json_schema(version)), schema)
            self.assertEqual(executor.snapshot, dict(heavy=1, overlap_bp=4333, edge_proximity_bp=0,
                                                     rear_ref_mm=-8931, left_clear=1, right_clear=1,
                                                     vop500_bp=0))

    def test_v3_only_predicates_compile_and_fail_closed(self):
        for feature, cuts in self.CUTS.items():
            self.assertNotIn(feature, tree_schema.CUTS)
            self.assertEqual(tree_schema.CUTS_V3[feature], cuts)
            node = dict(test=dict(feature=feature, ge=cuts[0]), no=dict(leaf=dict(mode="PASS")),
                        yes=dict(leaf=dict(mode="PREP", dv="FIRM", lat="ZERO",
                                           duration="FULL", gate="STANDARD")))
            tree = dict(schema="hegel-tree/1", root=node)
            for version in ("v1", "v2"):
                with self.assertRaises(ValueError):
                    tree_compile.compile_tree(tree, library_version=version)
            compiled = tree_compile.compile_tree(tree, library_version="v3")
            self.assertEqual(tree_runtime.route(compiled, {}).status, "UNKNOWN")
            self.assertEqual(tree_runtime.route(compiled, {feature: cuts[0]}).status, "REQUEST")
        self.assertTrue(tree_schema.CUTS_V3.keys().isdisjoint(
            {"speed_limit_mps", "obs_delay_s", "criticality_stratum", "town", "map", "decision_ns"}))

    def test_execution_catalog_and_guard_dimensions_follow_the_compiled_version(self):
        self.assertEqual(len(tree_schema.CUTS), 11)
        self.assertEqual(tree_schema.V3_ONLY_CUTS, self.CUTS)
        for version in ("v1", "v2", "v3"):
            compiled = tree_compile.compile_tree(EMPTY_TREE, library_version=version)
            seal = tree_provenance.TreeExecutionSeal.create(
                compiled, guard_bank_sha256="1" * 64, prior_sha256=None, physical_library_sha256="2" * 64,
                follower_model_sha256="3" * 64, recovery_sha256="4" * 64)
            self.assertEqual(seal.predicate_catalog_sha256,
                             "a37187354ce1f35fd09316616d91f6f55197edc5fcb11415547a2e6551b90f1b" if version == "v3"
                             else "6ded1c2ec577191dffb2ba3344814a1e0278b137a123dd5c8174a4b478d74e6b")
            for feature in self.CUTS:
                leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, dimensions=[feature],
                            n_families=4, n_independent_roots=4, n_towns=2, n_distinct_towns=2,
                            category=["tree"], center=[0.], covariance=[[1.]], shrinkage=.1)
                support = dict(tree_sha256=compiled.tree_sha256, leaves={"": leaf},
                               compiled_bytecode_digest=compiled.compiled_bytecode_digest)
                if version == "v3":
                    self.assertIn("", tree_guard.load_leaf_guards(compiled, support))
                else:
                    with self.assertRaisesRegex(ValueError, "invalid active leaf support"):
                        tree_guard.load_leaf_guards(compiled, support)

    def test_rear_margin_requires_feasibility_and_side_filtered_pool_membership(self):
        executor, _, obs = self._step("v3", gap=26., block_left=True)
        scene = arms.observation_to_scene_geometry(obs)
        library = executor._verified_library(obs, scene)
        rows = {r.contract_id: r for r in library.evaluations if r.delay_s == 0.}
        straight = rows["dv2/y0/full"]._replace(rear_margin=2.)
        left = rows["dv2/y-0.4/full"]._replace(rear_margin=10.)
        right = rows["dv2/y0.4/full"]._replace(rear_margin=15.)
        self.assertTrue(all(r.status == arms.Feasibility.FEASIBLE for r in (straight, left, right)))
        self.assertNotIn(left.policy_id, library.pools[0.])
        self.assertIn(straight.policy_id, library.pools[0.])
        self.assertIn(right.policy_id, library.pools[0.])
        executor._immediate = {r.contract_id: r for r in (straight, left, right)}
        executor._route(obs, scene, None, library)
        self.assertEqual(executor.snapshot["full_rear_margin_mm"], 15000)
        for reason in ("front", "rear", "road", "dynamics", "benign_solid"):
            veto = right._replace(status=arms.Feasibility.PHYSICALLY_INFEASIBLE, reason=reason)
            executor._immediate = {r.contract_id: r for r in (straight, left, veto)}
            executor._route(obs, scene, None, library)
            self.assertEqual(executor.snapshot["full_rear_margin_mm"], 2000)
            del executor._immediate[straight.contract_id]
            executor._route(obs, scene, None, library)
            self.assertNotIn("full_rear_margin_mm", executor.snapshot)

    def test_v3_exact_margins_and_side_filtered_option_loss(self):
        executor, _, _ = self._step("v3")
        # 20 m measured bumper gap, 14 m/s, 0.2 s reaction, 8 m/s² braking.
        self.assertEqual(executor.snapshot["stop_margin_mm"], 4950)
        self.assertNotIn("full_rear_margin_mm", executor.snapshot)
        self.assertNotIn("opt_loss_500_bp", executor.snapshot)
        self.assertEqual(self._step("v3", limit=10.)[0].snapshot, executor.snapshot)
        clear, _, _ = self._step("v3", gap=16., rear=False)
        self.assertEqual(clear.snapshot["opt_loss_500_bp"], 5000)
        self.assertNotIn("full_rear_margin_mm", clear.snapshot)
        blocked, _, _ = self._step("v3", gap=16., rear=False, block_left=True)
        self.assertNotIn("opt_loss_500_bp", blocked.snapshot)

    def test_missing_packets_and_incomplete_verification(self):
        for rear in (False, True):
            executor, _, obs = self._step("v3", gap=26. if rear else 16., rear=rear)
            scene = arms.observation_to_scene_geometry(obs)
            library = executor._verified_library(obs, scene)
            executor._immediate = {r.contract_id: r for r in library.evaluations if r.delay_s == 0.}
            for missing in ("front", "speed", "rear", "lidar"):
                stale = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != missing))
                executor._route(stale, scene, None, library)
                self.assertNotIn("opt_loss_500_bp", executor.snapshot)
                self.assertEqual("stop_margin_mm" in executor.snapshot, missing in ("rear", "lidar"))
                self.assertEqual("full_rear_margin_mm" in executor.snapshot, rear and missing == "lidar")
            executor._route(obs, scene, None, replace(library, complete=False))
            self.assertNotIn("opt_loss_500_bp", executor.snapshot)


class CrossedProbeTests(unittest.TestCase):
    @staticmethod
    def design():
        return dict(schema="dev-criticality/1", sha256="c" * 64,
                    corridors=[dict(corridor_uid=c, family_uid="family-" + c, town="Town12",
                                    partition="dev_criticality", criticality_stratum="S0")
                               for c in ("a", "b")],
                    scenarios=[dict(root_id=i, corridor_uid=c, mechanism=m,
                                    partition="dev_criticality", prehistory_s=3.5)
                               for i, (c, m) in enumerate([("a", "adj_cut_in"), ("b", "adj_cut_in"),
                                                           ("b", "lead_hard_brake")])])

    def test_crossed_grid_holds_actor_speeds_and_preserves_identity(self):
        design = self.design()
        rows = probe.build_crossed_probe_roots(design, roots="1")
        self.assertEqual(len(rows), 18)
        self.assertEqual({r["corridor_uid"] for r in rows}, {"b"})
        self.assertEqual(len({r["variant_uid"] for r in rows}), 18)
        cells = set()
        for r in rows:
            self.assertEqual(r["probe"], "crossed_speed_delay_v1")
            self.assertNotEqual(r["source_manifest_digest"], design["sha256"])
            self.assertNotIn("criticality_stratum", r)
            p = probe.matrix._root_physics(r)
            cells.add((p["ego_speed_mps"], p["obs_delay_s"]))
            self.assertEqual((p["rear_speed_mps"], p["ped_speed_mps"], p["cross_speed_mps"],
                              p["lead_speed_mps"], p["cut_in_speed_mps"]), (16., 2.8, 7., 15., 15.))
        self.assertEqual(cells, {(v, d) for v in (13, 15, 16) for d in (0, .15, .30)})
        subset = probe.build_crossed_probe_roots(design, roots="1", speeds=[16], delays=[0.])
        self.assertEqual(subset, [r for r in rows if r["criticality_profile"]["ego_speed_mps"] == 16
                                  and r["criticality_profile"]["obs_delay_s"] == 0.])
        self.assertEqual(design, self.design())
        with self.assertRaises(ValueError):
            probe.matrix._root_physics(dict(rows[0], criticality_profile=dict(
                rows[0]["criticality_profile"], rear_speed_mps=42.)))

    def test_probe_checks_manifest_membership_and_copies_nested_geometry_per_cell(self):
        design = self.design()
        corridor = design["corridors"][0]
        corridor.update(route=[[1., 2., 3.]], upstream_extension={"lane_widths": [3.5]})
        a, b = probe.build_crossed_probe_roots(design, roots="0", speeds=[13], delays=[0., .15])
        a["route"][0][0] = 10.
        a["upstream_extension"]["lane_widths"][0] = 20.
        for original in (corridor, b):
            self.assertEqual(original["route"], [[1., 2., 3.]])
            self.assertEqual(original["upstream_extension"]["lane_widths"], [3.5])
        design["corridors"].append(dict(corridor_uid="sealed", family_uid="private",
                                        partition="replication_sealed"))
        with (patch.dict(design["corridors"][-1], corridor_uid="a"),
              self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION")):
            probe.build_crossed_probe_roots(design)
        with (patch.dict(design["scenarios"][1], partition="replication_sealed", corridor_uid="sealed",
                         family_uid="family-a"),
              self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION")):
            probe.build_crossed_probe_roots(design)
        for override in (dict(family_uid="private"), dict(family_uid="unknown"),
                         dict(corridor_uid="sealed"), dict(family_uid="family-b")):
            with (patch.dict(design["scenarios"][0], override),
                  self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION")):
                probe.build_crossed_probe_roots(design, roots="1")
        design["corridors"][-1]["family_uid"] = "family-a"
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            probe.build_crossed_probe_roots(design)

    def test_probe_rejects_sealed_inputs_before_io(self):
        for name in ("discover", "selection", "unopened_confirmation", "replication_sealed", "T"):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                probe.build_crossed_probe_roots({}, partition=name)
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
            probe.build_crossed_probe_roots([dict(partition="replication_sealed")])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            probe.main(["--partition", "replication_sealed", "--manifest-criticality-v1", "missing"])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            probe.main(["--partition", "dev_criticality", "--manifest-criticality-v1", "missing",
                        "--regimes", "E,T"])

    def test_probe_batched_gzip_and_sidecars_are_tagged(self):
        runner = probe.matrix
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.jsonl.gz"
            batch = Path(tmp) / "arms.json"
            sidecars = Path(tmp) / "records"
            batch.write_text(json.dumps(dict(schema="arm-batch/1", entries=[
                dict(label="emergency", arm="B0_emg", out_jsonl=str(out), telemetry_dir=str(sidecars))])))
            with patch.object(probe.criticality, "load_manifest_criticality_v1", return_value=self.design()), \
                    patch.object(runner, "_connect", return_value=(None, None, {})), \
                    patch.object(runner, "_load_rollout_town", return_value=object()), \
                    patch.object(runner, "_episode", return_value=nullcontext(object())), \
                    patch.object(runner, "_rollout", return_value={}), \
                    patch.object(runner, "_finalize_rear_tracking"), \
                    patch.object(runner, "_adjudicate", return_value=True), \
                    patch.object(runner, "_decision_records", return_value=[{}]):
                self.assertEqual(probe.main(["--manifest-criticality-v1", "fake.json", "--roots", "0",
                                             "--speeds", "13", "--delays", "0.30", "--regimes", "E",
                                             "--hold-actor-speeds-from", "S2", "--arm-batch-json", str(batch)]), 0)
            for path in [out] + [sidecars / name for name in runner.SIDECARS]:
                record, = runner.iter_jsonl(path)
                self.assertEqual(record["probe"], "crossed_speed_delay_v1")
            row, = runner.iter_jsonl(out)
            self.assertEqual(row["root"]["criticality_profile"]["rear_speed_mps"], 17.)
            self.assertEqual(row["root"]["source_manifest_digest"], row["run"]["source_manifest_digest"])
            with self.assertRaisesRegex(ValueError, "probe"):
                runner._load_panels([out])
            with self.assertRaisesRegex(ValueError, "probe"):
                runner._completed(out, True, {})


class CriticalityReplayTests(unittest.TestCase):
    """Exercise real reset, feedback, coupling, seals and gzip I/O without a CARLA server."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = folder = Path(tmp.name)
        self.initial = dict(EMPTY_TREE, library_version="v3")
        self.tree_file = loop._write(folder / "tree.json", self.initial)
        self.manifest = dict(
            schema=dev.SCHEMA, sha256="c" * 64,
            corridors=[dict(corridor_uid="a", family_uid="family", town="Town12")],
            scenarios=[dict(root_id=i, partition="dev_criticality", corridor_uid="a",
                            mechanism=mechanism, criticality_stratum="S1", prehistory_s=3.5,
                            criticality_profile=dev.STRATA["S1"])
                       for i, mechanism in enumerate(dev.MECHANISMS[:2])])
        manifest_path = loop._write(folder / "manifest.json", self.manifest)
        self.design = ["--manifest-criticality-v1", str(manifest_path),
                       "--partition", "dev_criticality", "--library-version", "v3",
                       "--official-xmls", str(folder / "routes.xml"), "--monitor-version", "legacy_v0",
                       "--no-conditional-recovery", "--lane-verifier-version", "actual_v1"]
        self.cli = self.design + ["--init-tree-json", str(self.tree_file), "--out-dir", str(folder / "out"),
                                  "--arm-name", "test", "--rounds", "1", "--exclude-roots", "1",
                                  "--anchor-version", "causal_stopping_v1", "--no-rendering-rollout",
                                  "--include-lane-geometry", "--corridor-triggers-cache", str(folder / "cache"),
                                  "--require-cached-triggers"]
        loader = patch.object(dev, "load_manifest_criticality_v1", return_value=self.manifest)
        loader.start()
        self.addCleanup(loader.stop)

    def write(self, name, rows):
        path = self.folder / (name + ".jsonl.gz")
        with gzip.open(path, "wt") as stream:
            for row in rows:
                stream.write(matrix.encode_msg(row))
        return path

    @staticmethod
    def simulate(config, steps, *, apply_selected=False):
        worker = matrix._tree_worker()
        reset = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="offline"))
        decisions = []
        for i, msg in enumerate(steps):
            offer = worker.handle(msg)
            applied = offer["u_selected"] if apply_selected else dict(
                throttle=0., steer=0., brake=0. if i else .02, gear=1, hand_brake=False,
                reverse=False, manual_gear_shift=False)
            receipt = worker.handle(dict(cmd="feedback", applied=applied))
            decisions.append(dict(observation=msg, receipt=receipt, offered_trace=offer["trace_digest"]))
        return dict(reset, config=config, decisions=decisions)

    def test_gzip_combined_and_split_references_exclusions_and_guarded_replay(self):
        from test_dev_criticality_v1 import synthetic_rows

        groups = {arm: list(synthetic_rows(self.manifest, arm)) for arm in ("B0", "B5", "B0_emg")}
        paths = {arm: str(self.write(arm, rows)) for arm, rows in groups.items()}
        combined = self.write("combined", (r for rows in groups.values() for r in rows))
        args = loop.parse_args(self.cli + ["--b0-b5-shard", str(combined), "--dry-run-replay"])
        separate = loop.parse_args(self.cli + ["--b0-shards", paths["B0"], "--b5-shards", paths["B5"],
                                               "--b0-emg-shard", paths["B0_emg"]])
        panel = loop.DiscoverPanel(separate)
        self.assertEqual(len(panel.b0), 4)
        self.assertEqual(panel.scope.eligible_families, ("family",))
        self.assertEqual(panel.scope.eligible_family_digest, bank.eligible_family_digest([{"family_uid": "family"}]))
        with patch.object(loop.subprocess, "run") as launch:
            panel.run("T_0_probe", self.tree_file)
        cmd = launch.call_args.args[0]
        for flag in ("--manifest-criticality-v1", "--no-rendering-rollout", "--include-lane-geometry",
                     "--corridor-triggers-cache", "--require-cached-triggers"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--manifest-v2", cmd)
        self.assertEqual(cmd[cmd.index("--partition") + 1], "dev_criticality")
        self.assertEqual(cmd[cmd.index("--roots") + 1], "0")
        self.assertEqual(cmd[cmd.index("--t0-reference-jsonl") + 1], paths["B0"])
        self.assertEqual(cmd[cmd.index("--lane-verifier-version") + 1], "actual_v1")
        self.assertEqual(cmd[cmd.index("--anchor-version") + 1], "causal_stopping_v1")
        options = matrix._matrix_parser().parse_args(self.design + ["--tree-json", str(self.tree_file)])
        steps = [tick["observation"] for tick in groups["B0"][0]["run"]["decisions"]]
        support = loop._fit_support(self.initial, [], panel.towns, "v3")
        for stem in ("T_0_probe", "incumbent_0"):
            options.discover_prior_probe = stem == "T_0_probe"
            if not options.discover_prior_probe:
                options.leaf_support_json = loop._write(self.folder / "support.json", support)
            config = matrix._policy_config(options, loop.ARM)
            trace = self.simulate(config, steps)
            seal = matrix.policy_seal(loop.ARM, config)
            rows = [dict(row, arm=loop.ARM, seal=seal, safe=True, run=dict(row["run"], **trace, collisions=[]))
                    for row in groups["B0"] if row["root_id"] == 0]
            self.write(stem, rows)
        result = loop.run_loop(args)
        self.assertEqual(result["partition"], "dev_criticality")
        self.assertEqual(result["scope"], loop._json(panel.scope))
        self.assertEqual(result["dev_criticality_root_ids"], [0])
        self.assertNotIn("discover_root_ids", result)
        self.assertEqual(result["b0_emg_seal_digest"], panel.seal_digests["B0_emg"])
        self.assertEqual(result["admitted_status"], "QUALIFIED_T0")
        self.assertTrue(result["require_b0_emg"])
        missing = self.write("incomplete", groups["B0"] + groups["B5"])
        with self.assertRaisesRegex(ValueError, "missing_emergency_reference"):
            loop.DiscoverPanel(loop.parse_args(self.cli + ["--b0-b5-shard", str(missing)]))

    def test_discover_t0_reference_rejects_sealed_rows_before_connection(self):
        root = dict(root_id=0, partition="discover", family_uid="dev")
        manifest = dict(sha256="a" * 64, corridors=[dict(root, corridor_uid="a")],
                        scenarios=[dict(root, corridor_uid="a")])
        expected, = matrix._partition_roots(manifest, "discover")
        for change in (dict(root=dict(expected, partition="selection")), dict(regime="T"),
                       dict(root_id=99, root=None), dict(root=None)):
            row = dict(dict(root_id=0, regime="E", root=expected, arm="B0", status="PASS"), **change)
            reference = self.write("t0", [row])
            with (patch.object(matrix, "_v2_manifest", return_value=manifest),
                  patch.object(matrix, "_connect") as connect,
                  self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION")):
                matrix.main(["--manifest-v2", str(self.folder / "v2.json"), "--partition", "discover",
                             "--regimes", "E", "--arms", loop.ARM, "--t0-reference-jsonl", str(reference),
                             "--out-jsonl", str(self.folder / "out.jsonl")])
            connect.assert_not_called()

    def test_t0_reference_rejects_sealed_rows_without_expected_roots(self):
        row = dict(root_id=0, partition="discover", root=dict(partition="discover"), regime="E",
                   timing="exogenous", arm="B0", status="PASS", run=dict(decisions=[dict(observation={})]))
        self.assertIn((0, "E", "exogenous"), matrix._load_t0_reference(self.write("reference", [row])))
        changes = [dict(regime="T")]
        for partition in ("selection", "unopened_confirmation", "replication_sealed"):
            changes.extend([dict(partition=partition), dict(root=dict(partition=partition))])
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                matrix._load_t0_reference(self.write("reference", [dict(row, **change)]))

    def test_causal_stopping_replays_the_first_opportunity_before_accepting_a_later_anchor(self):
        from test_v4_p0_phys_exec import step

        compiled = tree_compile.compile_tree(self.initial, library_version="v3")
        leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, dimensions=["heavy"], category=["tree"],
                    n_families=4, n_independent_roots=4, n_towns=2, n_distinct_towns=2,
                    center=[1.], covariance=[[1.]], shrinkage=.1)
        support = loop._write(self.folder / "support.json", dict(
            leaves={"": leaf}, tree_sha256=compiled.tree_sha256,
            compiled_bytecode_digest=compiled.compiled_bytecode_digest))
        request = self.folder / "request.json"
        cli = self.design + ["--tree-json", str(self.tree_file), "--leaf-support-json", str(support),
                             "--regimes", "N", "--anchor-version", "causal_stopping_v1",
                             "--continuation-request-json", str(request),
                             "--continuation-out-jsonl", str(self.folder / "branches.jsonl")]
        config = matrix._policy_config(matrix._matrix_parser().parse_args(cli), loop.ARM)
        trace = self.simulate(config, [step(i, van=20.) for i in range(32)], apply_selected=True)["decisions"]
        self.assertEqual(matrix.choose_anchor_causal(trace), 30)
        scope = DevelopmentScope.from_roots(
            matrix._partition_roots(self.manifest, "dev_criticality"),
            manifest_schema=dev.SCHEMA, manifest_sha256=self.manifest["sha256"],
            partition="dev_criticality", experiment_id="exp", timing="exogenous", regime_set=("N",))
        anchor = dict(partition=scope.partition, root_id=0, regime="N", timing=scope.timing, scope=asdict(scope),
                      anchor_version="causal_stopping_v1", anchor_trace_decisions=trace, library_version="v3")
        request.write_text(json.dumps(dict(anchor, anchor_tick=30)))
        with (patch.object(matrix, "_connect", side_effect=RuntimeError("verified anchor")),
              self.assertRaisesRegex(RuntimeError, "verified anchor")):
            matrix.main(cli)

        receipt = trace[30]["receipt"]
        for key, value in (("library_complete", False), ("j_imm_full", 42.), ("w_wait_full", 42.),
                           ("leaf_support_state", "OUT")):
            for omit in (False, True):
                with self.subTest(field=key, omit=omit), patch.dict(receipt, {key: value}):
                    if omit:
                        del receipt[key]
                    tick = matrix.choose_anchor_causal(trace)
                    if key == "library_complete":
                        self.assertEqual(tick, 31)
                    request.write_text(json.dumps(dict(anchor, anchor_tick=tick)))
                    with (patch.object(matrix, "_connect") as connect,
                          self.assertRaisesRegex(ValueError, "causal_stopping_v1 replay|tree routing|tree decision")):
                        matrix.main(cli)
                    connect.assert_not_called()

    def test_matrix_v3_replays_all_scoped_branches_and_checks_family_digest(self):
        from test_dev_criticality_v1 import observation

        roots = matrix._partition_roots(self.manifest, "dev_criticality")
        scope = DevelopmentScope.from_roots(
            roots, manifest_schema=dev.SCHEMA, manifest_sha256=self.manifest["sha256"],
            partition="dev_criticality", experiment_id="exp", timing="exogenous", regime_set=("N",))
        request, output = self.folder / "request.json", self.folder / "branches.jsonl.gz"
        cli = self.design + ["--tree-json", str(self.tree_file), "--regimes", "N", "--discover-prior-probe",
                             "--continuation-request-json", str(request), "--continuation-out-jsonl", str(output)]
        options = matrix._matrix_parser().parse_args(cli)
        config = matrix._policy_config(options, loop.ARM)
        steps = [observation(i, 15.) for i in range(3)]
        prefix = self.simulate(config, steps)["decisions"]
        anchor = dict(partition=scope.partition, root_id=0, regime="N", timing=scope.timing, anchor_tick=1,
                      scope=asdict(scope), anchor_trace_decisions=prefix, library_version="v3")
        for invalid in (None, dict(asdict(scope), eligible_family_digest="f" * 64)):
            request.write_text(json.dumps(dict(anchor, scope=invalid)))
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                matrix.main(cli)
        request.write_text(json.dumps(dict(anchor, anchor_version="causal_stopping_v1")))
        self.assertIsNone(loop.choose_anchor_causal(prefix[:2]))
        with patch.object(matrix, "_connect") as connect:
            with self.assertRaisesRegex(ValueError, "causal_stopping_v1"):
                matrix.main(cli)
            with (patch.object(matrix, "choose_anchor_causal", return_value=0) as choose,
                  self.assertRaisesRegex(ValueError, "causal_stopping_v1")):
                matrix.main(cli + ["--anchor-version", "causal_stopping_v1"])
            self.assertEqual(len(choose.call_args.args[0]), 2)
            connect.assert_not_called()
        request.write_text(json.dumps(anchor))

        def rollout(run, root, regime, timing, *, expected_t0_obs):
            self.assertEqual(expected_t0_obs, matrix.encode_msg(steps[0]))
            self.assertEqual(run["config"]["lane_verifier_version"], "actual_v1")
            run.update(self.simulate(run["config"], steps), timeline={})
            return dict(completed=True, legal=True, script_executed=True, follower_tracking_ok=True, timeout=False)

        def episode(api, client, world, args, root, run):
            return nullcontext(SimpleNamespace(run=run))

        with (patch.object(matrix, "_connect", return_value=(None, None, {})),
              patch.object(matrix, "_load_rollout_town"), patch.object(matrix, "_episode", side_effect=episode),
              patch.object(matrix, "_rollout", side_effect=lambda e, *a, **k: rollout(e.run, *a, **k))):
            self.assertEqual(matrix.main(cli), 0)
        rows = list(matrix.iter_jsonl(output))
        self.assertEqual(tuple(row["policy"] for row in rows), bank.CONTINUATION_BANK_V3)
        for row in rows:
            self.assertEqual(row["partition"], "dev_criticality")
            self.assertEqual(row["scope"], loop._json(scope))
            self.assertEqual(row["prefix_digest"], bank.verify_common_prefix(prefix, row["branch_trace"], 1))
            self.assertEqual(row["branch_trace"][1]["receipt"]["continuation_policy"], row["policy"])
