"""Release-blocking Turn 8 checks. All manifests, trials and contacts are synthetic."""
import contextlib
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hegel_contingency import cert_cohort_adapter as cohort, certification as cert
from hegel_contingency import contact_adjudication as contact, dev_criticality_v1 as critical
from hegel_contingency import dev_manifest_v2 as dev, overlay_screen as overlay, tree_promotion as promotion
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
from hegel_contingency.ipc_protocol import make_packet_digest, make_step
from hegel_contingency.receipts import EpisodeCouplingOutcome
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.tree_schema import EMPTY_TREE

import test_turn7_preselection_repairs as fx
import test_v4_carla_dev29_and_telemetry as v4

matrix, screen, loop = fx.matrix, fx.screen, fx.loop
ENTRANTS = ("empty_v3_T1", "video_v3_cand0", "empty_v3_cand1")
REFERENCES = ("B0", "B0_emg", "B5")
PIN = "56640365092962653c94c3543c0d32d265651bee"
REPO = Path(__file__).resolve().parents[3]


class ChronologyTests(unittest.TestCase):
    def test_r3_p0_04_entirely_frame_free_native_and_strict_traces_rejected(self):
        with TemporaryDirectory() as tmp:
            run, seal, _ = _synthetic_policy(Path(tmp), "B0")
        start = run["decisions"][0]["frame"]
        for step in run["decisions"]:
            del step["frame"], step["applied_frame"]
        run.update(timeline=dict(observation_start_frame=start), seed=419, collisions=[])
        row = dict(root_id=0, root=dict(partition="discover", prehistory_s=3.5), regime="E",
                   arm="B0", mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=True,
                   run=run, seal=seal, metrics=dict(ticks=157, horizon_seconds=7.85, completed=True))
        for version, verifier, strict in (("v3", "legacy", False), ("v2", "actual_v1", False),
                                           ("v2", "legacy", True)):
            run["config"].update(library_version=version, lane_verifier_version=verifier)
            with self.subTest(version=version, verifier=verifier), self.assertRaisesRegex(ValueError, "frame"):
                matrix._load_panels([[row]], iter_rows=iter, require_decision_frames=strict)
            if not strict:
                with self.assertRaisesRegex(ValueError, "frame"):
                    loop._verify_trajectory(row["root"], run, row["metrics"], "discover")
        hit, clean = fx._arm([0]*12, (4, 2)), fx._arm([0]+[1]*11)
        panel = {("0", "E", "exogenous"): dict(B0=hit, B0_emg=hit.copy(), B5=clean)}
        for arm in panel[("0", "E", "exogenous")].values():
            arm.update(decision_rel_frames=tuple(range(12)), applied_rel_frames=tuple(range(1, 13)),
                       reconstructed_frames=True)
        with self.assertRaisesRegex(ValueError, "frame"):
            fx.critical._couple_panel(panel)

    def test_r2_p0_03_terminal_application_cannot_extend_a_157_decision_trace(self):
        with TemporaryDirectory() as tmp:
            run, seal, _ = _synthetic_policy(Path(tmp), "B0")
        start = run["decisions"][0]["frame"]
        run.update(timeline=dict(observation_start_frame=start), seed=419,
                   snapshots=[dict(frame=start+i) for i in range(158)],
                   collisions=[dict(frame=start+157, actor_id=1, other_actor_id=2)])
        row = dict(root_id=0, root=dict(partition="discover", prehistory_s=3.5), regime="E",
                   arm="B0", mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=False,
                   run=run, seal=seal, metrics=dict(ticks=157, horizon_seconds=7.85, completed=True))

        readers = (contact.extract_contact_profile, contact.extract_normalized_contact_episodes,
                   lambda data: loop._verify_trajectory(row["root"], data, row["metrics"], "discover"),
                   lambda data: matrix._load_panels([[dict(row, run=data)]], iter_rows=iter))
        for reader in readers:
            reader(run)
        for failure in ("terminal", "gap", "snapshot", "no_contact"):
            changed = deepcopy(run)
            if failure == "terminal":
                changed["decisions"][-1]["applied_frame"] = changed["collisions"][0]["frame"] = start+99999
            elif failure == "gap":
                changed["decisions"][4].update(frame=start+5, applied_frame=start+6)
            elif failure == "snapshot":
                changed["snapshots"][1]["frame"] = start+158
            else:
                changed["collisions"] = []
                changed["decisions"][-1]["applied_frame"] = start+99999
            for reader in readers:
                with self.subTest(failure=failure, reader=reader), self.assertRaisesRegex(ValueError, "frame"):
                    reader(changed)

    def test_r2_p0_04_missing_applied_frames_rejected_on_native_dev(self):
        with TemporaryDirectory() as tmp:
            run, seal, _ = _synthetic_policy(Path(tmp), "B5")
        start = run["decisions"][0]["frame"]
        run.update(timeline=dict(observation_start_frame=start), seed=419, collisions=[])
        row = dict(root_id=0, root=dict(partition="discover", prehistory_s=3.5), regime="E",
                   arm="B5", mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=True,
                   run=run, seal=seal, metrics=dict(ticks=157, horizon_seconds=7.85, completed=True))
        for steps in (run["decisions"][-1:], run["decisions"][:-1]):
            for step in steps:
                del step["applied_frame"]
            with self.assertRaisesRegex(ValueError, "applied_frame"):
                matrix._load_panels([[row]], iter_rows=iter)
            with self.assertRaisesRegex(ValueError, "applied_frame"):
                loop._verify_trajectory(row["root"], run, row["metrics"], "discover")

    def test_r2_p0_04_native_rescues_require_profiles_and_direct_clocks(self):
        ref = promotion.DevEpisodeOutcome("0/E", "family", "E", False, rescue_eligible=True)
        trial = replace(ref, safe=True)
        self.assertFalse(promotion.frozen_b5_rescue_ids([ref], [trial]))
        timed = replace(trial, diverged=True, first_divergence_tick=1, first_divergence_applied_frame=2)
        for left, right in ((ref, timed), (replace(ref, contact_profile=fx._profile((4, 2))), timed),
                            (ref, replace(timed, contact_profile=fx._profile()))):
            self.assertFalse(promotion.frozen_b5_rescue_ids([left], [right], require_clocks=True))
        key = "0", "E", "exogenous"
        clocks = dict(decision_rel_frames=tuple(range(12)), applied_rel_frames=tuple(range(1, 13)))
        hit = dict(fx._arm([0]*12, (4, 2)), **clocks)
        clean = dict(fx._arm([0]+[1]*11), **clocks, diverged_vs_ref={"B0": True, "B0_emg": True},
                     los=dict(ticks=0, bootstrap=False, censored=False))
        panel = {key: dict(B0=hit, B0_emg=hit.copy(), B5=clean)}
        full = {("0", regime, "exogenous"): panel[key] for regime in fx.critical.REGIMES}
        for expected in (0, 1):
            if expected:
                fx.critical._couple_panel(panel)
            with patch.object(fx.critical, "_burdens", return_value=(0., {})):
                report = fx.critical._arm_report({}, full, "B5")
            for edge in ("vs_b0", "vs_b0_emg"):
                self.assertEqual(report[edge]["r2_rescues"], 2 * expected)
            for reference in ("B0", "B0_emg"):
                comparison = fx.critical._comparison(panel, "B5", reference, require_clocks=True)
                self.assertEqual(comparison["r2_rescues"], expected)
                self.assertEqual(comparison["r2_outcome_reversals"], 1)

    def test_p0_03_ego_and_scene_contacts_stop_at_the_final_application(self):
        for decisions in ([dict(frame=i, applied_frame=i + 1) for i in range(100, 257)],
                          [dict(frame=i) for i in range(100, 257)], [{}] * 157):
            for sensor in ("collisions", "scene_contacts"):
                run = fx._contact_run()
                run["decisions"] = decisions
                run["timeline"]["end_frame"] = 100 + 99999
                actor = 1 if sensor == "collisions" else 3
                run[sensor] = [dict(frame=257, actor_id=actor, other_actor_id=2)]
                with self.subTest(sensor=sensor, clock=tuple(decisions[0])):
                    profile = contact.extract_contact_profile(run)
                    self.assertEqual(profile.first_tick, 157 if sensor == "collisions" else None)
                    events = contact.extract_normalized_contact_episodes(run)
                    self.assertEqual((events.ego_episodes + events.scene_episodes)[0].first_tick, 157)
                    for frame in (258, 100 + 99999):
                        run[sensor][0]["frame"] = frame
                        for extract in (contact.extract_contact_profile, contact.extract_normalized_contact_episodes):
                            with self.assertRaisesRegex(ValueError, "collision frame exceeds observed trajectory horizon"):
                                extract(run)

    def test_p0_04_native_b5_and_criticality_use_both_clocks(self):
        key = "0", "E", "exogenous"
        ref = fx._outcome("0/E", "E", (4, 2), rescue_eligible=True)
        hit = fx._arm([0]*12, (4, 2))
        for decision, applied, credit in ((3, 4, True), (7, 8, False), (4, 4, False),
                                          (3, 5, False), (3, None, False)):
            with self.subTest(decision=decision, applied=applied):
                receipt = EpisodeCouplingOutcome(True, True, decision, None, "applied_divergence", applied)
                trial = fx._outcome("0/E", "E", diverged=True, first_divergence_tick=decision,
                                    first_divergence_applied_frame=applied)
                expected = frozenset({"0/E"}) if credit else frozenset()
                self.assertEqual(promotion.frozen_b5_rescue_ids([ref], [trial]), expected)
                self.assertEqual(promotion._b5_reference({"0/E": ref}, None, [trial]), (expected, True))
                arm = dict(fx._arm([1]*12), coupling=receipt)
                panel = dict(B0=hit, B0_emg=hit, B5=arm)
                self.assertIs(matrix._paired_outcome(key, panel, "B5").b5_rescued, credit)
                for evidence in (receipt, dict(diverged=True, first_divergence_tick=decision,
                                                first_divergence_applied_frame=applied)):
                    arm["diverged_vs_ref"] = {"B0_emg": evidence}
                    result = fx.critical._comparison({key: panel}, "B5", "B0_emg")
                    self.assertEqual(result["r2_rescues"], int(credit))
                    self.assertEqual(result["r2_outcome_reversals"], 1)
        self.assertFalse(promotion.frozen_b5_rescue_ids([ref], [fx._outcome("0/E", "E")]))

    def test_p0_04_noncontact_failures_never_change_candidate_safety(self):
        base = [promotion.DevEpisodeOutcome(r, "family", r, r != "E") for r in loop.REGIMES]
        trial = [replace(e, safe=True) for e in base]
        options = dict(b5=(), noncontact_failures={"E"}, support_ok=True, panel_complete=True)
        entry = loop._dev_gate(base, trial, base, **options)
        self.assertEqual(entry.vs_parent.wins, {"E"})
        self.assertFalse(entry.vs_b0.wins)
        self.assertTrue(all(e.safe for e in trial))
        # Reverting that trial is still a real parent loss. The noncontact
        # reference failure never created a protected native rescue to lose.
        reverted = loop._dev_gate(trial, base, base, **options)
        self.assertEqual(reverted.vs_parent.losses, {"E"})
        self.assertFalse(reverted.lost_protected_win_ids)

    def test_p1_03_legacy_overlay_is_diagnostic_even_when_qualified(self):
        panels, costs = {}, []
        for regime in loop.REGIMES:
            key = "0", regime, "exogenous"
            hit = ((4, 2),) if regime == "E" else ()
            base = dict(fx._arm([0]*12, *hit), legal=True)
            trial = dict(fx._arm([0] + [1]*11), legal=True)
            panels[key] = dict(B0=base, B0_emg=base, B5=trial, HEGEL_TREE=trial)
            costs.append(SimpleNamespace(episode_id="/".join(key), burden=0.))
        pairs = screen._direct_pairs(panels, set(panels), {*REFERENCES, loop.ARM})
        report = screen._overlay_report(panels, costs, pairs)
        self.assertEqual(report["status"], "QUALIFIED_STANDALONE_OVERLAY")
        self.assertEqual(report["authority"], "DIAGNOSTIC_ONLY_NOT_RELEASE_AUTHORITATIVE")

    def test_w06_late_divergence_tick7_after_contact_tick4_rejected(self):
        base = fx._arm([0]*12, (4, 2))
        late = fx._arm([0]*7 + [1]*5)
        result = matrix._couple(base, late.copy())
        self.assertEqual(result, EpisodeCouplingOutcome(
            False, False, None, 7, "pre_divergence_contact_mismatch"))
        # Index 1 here denotes decision frame 3. The change takes effect exactly at contact.
        clocks = dict(decision_rel_frames=[0, *range(3, 14)], applied_rel_frames=[1, *range(4, 15)])
        early = dict(fx._arm([0] + [1]*11), **clocks)
        receipt = matrix._couple(dict(base, **clocks), early.copy())
        self.assertEqual((receipt.first_divergence_tick, receipt.first_divergence_applied_frame), (3, 4))
        self.assertTrue(receipt.coupled_through_divergence and receipt.diverged)
        clocks["applied_rel_frames"][1] = 5
        self.assertFalse(matrix._couple(dict(base, **clocks), early).coupled_through_divergence)

        ref = fx._outcome("0/E", "E", (4, 2))
        trial = fx._outcome("0/E", "E")
        pair = cert.PairedEpisodeOutcome("0/E", "0", "E", False, True, False, receipt,
                                         rescue_eligible=True, ref_first_contact_tick=4)
        self.assertTrue(promotion._eligible_rescue(ref, trial, receipt))
        self.assertTrue(cert._verified_win(pair))
        for change in (dict(verified=False), dict(protected_harm=True)):
            self.assertFalse(promotion._eligible_rescue(ref, replace(trial, **change), receipt))
        self.assertFalse(promotion._eligible_rescue(replace(ref, verified=False), trial, receipt))
        legacy = replace(receipt, reason="POST_EMERGENCY_OUTCOME_EQUIVALENT")
        self.assertFalse(cert._verified_win(replace(pair, coupling=legacy)))
        for decision, applied in ((7, 8), (7, None), (4, 4), (3, 5)):
            forged = EpisodeCouplingOutcome(True, True, decision, None, "applied_divergence",
                                             first_divergence_applied_frame=applied)
            with self.subTest(decision=decision, applied=applied):
                self.assertFalse(promotion._eligible_rescue(ref, trial, forged))
                self.assertFalse(cert._verified_win(replace(pair, coupling=forged)))
                references = [ref] + [fx._outcome(r, r, legal=True) for r in ("E_R", "N", "R")]
                pairs = {edge: {row.episode_id: forged for row in references}
                         for edge in ("native_to_emergency", "native_to_candidate", "emergency_to_candidate")}
                result = promotion.qualify_standalone_overlay(
                    references, references, [trial, *references[1:]], pair_couplings=pairs)
                self.assertEqual(result.status, promotion.PromotionStatus.REJECTED)
                self.assertEqual(result.delta_e_vs_emg, 0.)
        for applied in (True, -1, 2, 3.0):
            with self.assertRaises(ValueError):
                replace(receipt, first_divergence_applied_frame=applied)
        with self.assertRaises(ValueError):
            EpisodeCouplingOutcome(True, False, None, None, "no_divergence", first_divergence_applied_frame=0)

    def test_w07_same_commands_different_contact_onset_unverified(self):
        base = fx._arm([0]*12, (4, 2))
        shifted = fx._arm([0]*12, (5, 2))
        self.assertEqual(matrix._couple(base, shifted),
                         EpisodeCouplingOutcome(False, False, None, 12, "outcome_mismatch"))
        duplicate = fx._arm([0]*12, (4, 2), (4, 2))
        self.assertEqual(matrix._couple(base, duplicate).reason, "no_divergence")
        # Additional occupied frames before the change matter, callback multiplicity does not.
        for second, expected in ((4, "applied_divergence"), (6, "pre_divergence_contact_mismatch"),
                                  (8, "applied_divergence")):
            trial = fx._arm([0]*7 + [1]*5, (4, 2), (second, 2))
            self.assertEqual(matrix._couple(base, trial).reason, expected)


class CertificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seal = PolicySeal("S", "d"*40, tuple((part, "a"*64) for part in PARTS))
        digest = cls.seal.digest()
        manifest = cohort.validate_cert_cohort_manifest(fx._synthetic_corridors())
        cls.assignment = cohort.build_cert_expected_assignment_map(manifest)
        cls.rows = {}
        # Freeze 120 emergency E failures, D_E=16 and D_ER=15. M and T
        # keep exactly the same nine E_R successes and fail on the other six.
        for episode, (family, _, root, _, regime, *_) in cls.assignment.items():
            i = int(root)
            native = not (regime == "E" and i < 120 or regime == "E_R" and i < 15)
            emg = native or regime == "E_R" and i < 9
            candidate = emg or regime == "E"
            b5 = native or regime == "E" and i < 16 or regime == "E_R"

            def pair(left, right, *, b5_rescued=False):
                return cert.PairedEpisodeOutcome(episode, root, regime, left, right, b5_rescued,
                                                 fx.DIVERGED, rescue_eligible=not left,
                                                 ref_first_contact_tick=None if left else 4)

            cls.rows[episode] = cert.DualReferenceEpisodeOutcome(
                pair(native, candidate), pair(emg, candidate), pair(native, b5, b5_rescued=not native and b5),
                not native and candidate, frozenset(), frozenset(), frozenset(), family, digest,
                emergency_native_pair=pair(native, emg), assignment_identity=cls.assignment[episode])

    def certify(self, rows=None, **options):
        options.setdefault("expected_assignment_map", self.assignment)
        return cert.certify_incremental_overlay_policy(
            self.seal, (self.rows if rows is None else rows).values(),
            delta_by_regime=dict.fromkeys(cert.REGIMES, .05), expected_episode_ids=self.assignment.keys(),
            require_emergency_native_pair=True, **options)

    def test_w08_119_eligible_plus_one_noncontact_fails_joint95(self):
        key = "119/E/exogenous"
        row = self.rows[key]
        raw = replace(row.emergency_pair, rescue_eligible=False, ref_first_contact_tick=None)
        result = self.certify({**self.rows, key: replace(row, emergency_pair=raw)})
        self.assertTrue(raw.win and raw.candidate_safe)
        self.assertFalse(cert._verified_win(raw))
        ref = promotion.DevEpisodeOutcome(key, "f29", "E", False, rescue_eligible=False,
                                          contact_profile=fx._profile())
        self.assertFalse(promotion._eligible_rescue(ref, replace(ref, safe=True), raw.coupling))
        panel = dict(B0=dict(fx._arm([0, 0]), safe=False),
                     B5=dict(fx._arm([0, 1]), coupling=fx.DIVERGED),
                     HEGEL_TREE=dict(fx._arm([0, 1]), coupling=fx.DIVERGED))
        projected = matrix._paired_outcome(("119", "E", "exogenous"), panel, "HEGEL_TREE")
        self.assertTrue(projected.candidate_safe and projected.win)
        self.assertFalse(projected.rescue_eligible or cert._verified_win(projected))
        self.assertFalse(result.approved)
        self.assertEqual(result.failed_gates, ("E:superiority",))
        stats = result.regime_reports["E"]
        self.assertEqual(len(stats.newly_protected), 119)
        self.assertNotIn(key, stats.newly_protected)
        self.assertLess(stats.delta_lower, 0.)

    def test_p0_02_missing_evidence_cannot_supply_the_120th_rescue(self):
        key = "119/E/exogenous"
        row = self.rows[key]
        for change, gate in (
                (dict(ref_first_contact_tick=None), "missing_causal_clock"),
                (dict(coupling=replace(fx.DIVERGED, first_divergence_applied_frame=None)), "missing_causal_clock"),
                (dict(rescue_eligible=None), "missing_rescue_eligibility")):
            with self.subTest(change=change):
                raw = replace(row.emergency_pair, **change)
                self.assertTrue(raw.win)
                self.assertFalse(cert._verified_win(raw))
                result = self.certify({**self.rows, key: replace(row, emergency_pair=raw)})
                self.assertFalse(result.approved)
                self.assertIn("E:superiority", result.failed_gates)
                self.assertIn(gate, result.failed_gates)
                self.assertEqual(len(result.regime_reports["E"].newly_protected), 119)
                self.assertNotIn(key, result.regime_reports["E"].newly_protected)
                self.assertIs(result.causal_clocks_verified, False)
                self.assertEqual(type(result).from_dict(result.to_dict()), result)

    def test_w09_120_eligible_passes_joint95(self):
        result = self.certify()
        self.assertTrue(result.approved, result.failed_gates)
        stats = result.regime_reports["E"]
        self.assertEqual((stats.n_roots, stats.n_episodes, len(stats.newly_protected)), (120, 480, 120))
        self.assertAlmostEqual(stats.harm_ucb, 1 - .005**(1/120))
        self.assertAlmostEqual(stats.delta_lower, .25 - .24795427851769825)
        self.assertGreater(stats.delta_lower, 0.)
        self.assertEqual(result.exposure_bound.joint_confidence, .95)
        key = "0/E/exogenous"
        row = self.rows[key]
        self.assertIs(row.emergency_native_rescue, False)
        with self.assertRaises(ValueError):
            replace(row, emergency_native_rescue=True)
        with self.assertRaises(ValueError):
            replace(row, emergency_native_pair=replace(row.emergency_native_pair, candidate_safe=True))
        for edge in (None, replace(row.emergency_native_pair, coupling=fx.FAILED)):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                self.certify({**self.rows, key: replace(row, emergency_native_pair=edge)})

    def test_w10_480_pseudo_replicated_families_rejected(self):
        self.assertEqual(len(self.assignment), 2400)
        self.assertEqual(len({r[0] for r in self.assignment.values()}), 120)
        remapped = {k: replace(row, family_uid="pseudo-" + row.native_pair.root_id)
                    for k, row in self.rows.items()}
        self.assertEqual(len({row.family_uid for row in remapped.values()}), 480)
        with self.assertRaises(ValueError):
            self.certify(remapped)
        false_map = {k: (remapped[k].family_uid, *entry[1:]) for k, entry in self.assignment.items()}
        with self.assertRaises(ValueError):
            self.certify(remapped, expected_assignment_map=false_map)
        key = "0/E/exogenous"
        for broken in (self.assignment[key][:-1], {"family_uid": "f0"}):
            with self.assertRaises(ValueError):
                self.certify(expected_assignment_map={**self.assignment, key: broken})
        swapped = {k: replace(row, family_uid={"f0": "f1", "f1": "f0"}.get(row.family_uid, row.family_uid))
                   for k, row in self.rows.items()}
        with self.assertRaises(ValueError):
            self.certify(swapped)
        keys = ("family_uid", "corridor_uid", "root_id", "mechanism", "regime",
                "timing", "criticality_stratum", "profile_digest")
        canonical = {k: dict(zip(keys, row)) for k, row in self.assignment.items()}
        self.assertTrue(self.certify(expected_assignment_map=canonical).approved)

    def test_p0_12_bind_every_cell_to_all_eight_fields_and_four_direct_edges(self):
        verdict = self.certify()
        self.assertIs(verdict.assignment_map_verified, True)
        self.assertIs(verdict.four_edges_verified, True)
        self.assertIs(verdict.causal_clocks_verified, True)
        self.assertEqual(verdict.assignment_map_digest, cert.assignment_map_digest(self.assignment))
        key = "0/E/exogenous"
        with self.assertRaises(ValueError):
            self.certify({**self.rows, key: replace(self.rows[key], assignment_identity=None)})
        mechanisms = list(critical.MECHANISMS)
        rotate = dict(zip(mechanisms, mechanisms[1:] + mechanisms[:1]))
        for field, altered in ((1, lambda x: "other-" + x), (3, rotate.get), (6, lambda _: "S0"),
                               (7, lambda _: "e"*64)):
            forged = {k: (*v[:field], altered(v[field]), *v[field+1:]) for k, v in self.assignment.items()}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.certify(expected_assignment_map=forged)
            if field == 6:
                with self.assertRaisesRegex(ValueError, "40 certification families"):
                    cert.assignment_map_digest(forged)
        with self.assertRaisesRegex(ValueError, "emergency_native_pair"):
            cert.certify_incremental_overlay_policy(
                self.seal, (replace(row, emergency_native_pair=None) for row in self.rows.values()),
                expected_assignment_map=self.assignment, delta_by_regime=dict.fromkeys(cert.REGIMES, .05))

    def test_p0_11_reconstruct_statistics_and_validate_assignment_pin(self):
        verdict = self.certify()
        payload = verdict.to_dict()
        pin = cert.assignment_map_digest(self.assignment)
        restore = type(verdict).from_dict
        self.assertEqual(restore(payload, expected_assignment_map_digest=pin), verdict)
        with self.assertRaises(ValueError):
            restore(payload, expected_assignment_map_digest="f"*64)
        for field, value in (
                ("regime_reports.E.newly_protected", []), ("regime_reports.E.delta_m", .5),
                ("regime_reports.E.delta_lower", .1), ("regime_reports.N.harm_ucb", 0.),
                ("regime_reports.E.b5_rescues", 17), ("regime_reports.E_R.retained_b5_rescues", 10),
                ("retention_report.failed_gates", ["b5_retention"]), ("exposure_bound.n_total", 1),
                ("exposure_bound.ucb_H_given_A", 0.), ("exposure_bound.ucb_harm", 0.),
                ("harm_confidence", .99), ("efficacy_confidence", .95), ("exposure_confidence", .99),
                ("assignment_digest", "f"*64), ("assignment_map_digest", "f"*64),
                ("assignment_map_verified", False), ("four_edges_verified", False),
                ("causal_clocks_verified", False), ("b5_retention", 0.), ("approved", False),
                ("failed_gates", ["E:superiority"])):
            forged = deepcopy(payload)
            *parts, leaf = field.split(".")
            section = forged
            for name in parts:
                section = section[name]
            section[leaf] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                restore(forged)

    def test_r3_p0_11_episode_schema_and_membership_for_wins_and_losses(self):
        verdict = self.certify()
        restore = type(verdict).from_dict
        payload = verdict.to_dict()
        self.assertEqual(restore(payload, expected_assignment_map=self.assignment), verdict)
        for invalid in ("0/E", "0/E/native", "480/E/exogenous", "00/E/exogenous", "-1/E/exogenous"):
            changed = deepcopy(payload)
            wins = changed["regime_reports"]["E"]["newly_protected"]
            wins[wins.index("119/E/exogenous")] = invalid
            wins.sort()
            for options in ({}, dict(expected_assignment_map=self.assignment)):
                with self.subTest(invalid=invalid, map=bool(options)), self.assertRaises(ValueError):
                    restore(changed, **options)

        loss_id = "0/E_R/exogenous"
        original = self.rows[loss_id]
        loss = replace(original, native_pair=replace(original.native_pair, candidate_safe=False),
                       emergency_pair=replace(original.emergency_pair, candidate_safe=False),
                       candidate_native_rescue=False)
        with_loss = self.certify({**self.rows, loss_id: loss})
        self.assertEqual(with_loss.regime_reports["E_R"].newly_lost, {loss_id})
        # Replace a whole root in a complete assignment, then copy the new
        # digest into the verdict. A digest-only comparison would pass.
        for result, root in ((verdict, "119"), (with_loss, "0")):
            altered = dict(self.assignment)
            for regime in cert.REGIMES:
                entry = altered.pop(f"{root}/{regime}/exogenous")
                altered[f"480/{regime}/exogenous"] = (*entry[:2], "480", *entry[3:])
            with self.assertRaises(ValueError):
                restore(result.to_dict(), expected_assignment_map=altered)
            pin = cert.assignment_map_digest(altered)
            forged = replace(result, assignment_digest=pin, assignment_map_digest=pin)
            with self.assertRaisesRegex(ValueError, "unassigned"):
                forged.validate_statistics(expected_assignment_map=altered)
            with self.assertRaises(ValueError):
                restore(forged.to_dict(), expected_assignment_map=altered)

    def test_r4_p0_11_retention_ids_must_be_assigned_and_consistent_with_wins(self):
        verdict = self.certify()
        restore = type(verdict).from_dict
        retention = verdict.retention_report
        for old, new, common in (("14/E_R/exogenous", "480/E_R/exogenous", False),
                                 ("0/E_R/exogenous", "480/E_R/exogenous", True),
                                 ("0/E_R/exogenous", "480/E_R/exogenous", False),
                                 ("14/E_R/exogenous", "479/E/exogenous", False)):
            def renamed(group):
                return {r: [new if key == old else key for key in keys] for r, keys in group.items()}

            emergency = renamed(retention.emergency_common_ids_by_regime)
            if not common and new in emergency["E_R"]:
                emergency["E_R"].remove(new)
            altered = promotion.compute_overlay_retention_report(
                denominator_ids_by_regime=renamed(retention.denominator_ids_by_regime),
                candidate_ids_by_regime=renamed(retention.retained_ids_by_regime),
                emergency_ids_by_regime=emergency)
            self.assertTrue(altered.incremental_B_pass)
            broken = replace(verdict, retention_report=altered)
            for mapping in (None, self.assignment):
                with self.subTest(old=old, new=new, common=common, mapped=bool(mapping)), self.assertRaises(ValueError):
                    restore(broken.to_dict(), expected_assignment_map=mapping)

        forged = verdict.to_dict()
        forged["retention_report"]["emergency_common_ids_by_regime"]["E"] = ["0/E/exogenous"]
        self.assertTrue(promotion.RetentionReport.from_dict(forged["retention_report"]).incremental_B_pass)
        with self.assertRaises(ValueError):
            restore(forged, expected_assignment_map=self.assignment,
                    expected_assignment_map_digest=verdict.assignment_map_digest)

    def test_r4_p0_11_exposure_and_cluster_se_follow_actual_winning_families(self):
        verdict = self.certify()
        restore = type(verdict).from_dict
        report = verdict.regime_reports["E"]
        self.assertGreater(report.cluster_se, 0.)
        # The original 120 wins cover 30 families. One per family instead
        # leaves efficacy unchanged, but now all 120 families must be exposed.
        spread = frozenset(f"{i}/E/exogenous" for i in range(0, 480, 4))
        uniform = replace(report, newly_protected=spread, cluster_se=0.)
        distributed = replace(verdict, regime_reports=dict(verdict.regime_reports, E=uniform))
        reduced = cert.exposure_factorized_harm_bound(120, 30, 0, 0)
        zero_se = replace(verdict, regime_reports=dict(verdict.regime_reports, E=replace(report, cluster_se=0.)))
        for mapping in (None, self.assignment):
            self.assertEqual(restore(distributed.to_dict(), expected_assignment_map=mapping), distributed)
            for broken in (replace(distributed, exposure_bound=reduced), zero_se):
                with self.subTest(mapped=bool(mapping), exposed=broken.exposure_bound.n_coupled_exposed):
                    with self.assertRaises(ValueError):
                        broken.validate_statistics(expected_assignment_map=mapping)
                    with self.assertRaises(ValueError):
                        restore(broken.to_dict(), expected_assignment_map=mapping)

        # Root 14 occurs only in retention here. A correctly formatted ID
        # must still belong to the independently supplied assignment map.
        altered = dict(self.assignment)
        for regime in cert.REGIMES:
            entry = altered.pop(f"14/{regime}/exogenous")
            altered[f"480/{regime}/exogenous"] = (*entry[:2], "480", *entry[3:])
        pin = cert.assignment_map_digest(altered)
        forged = replace(distributed, assignment_digest=pin, assignment_map_digest=pin)
        with self.assertRaisesRegex(ValueError, "unassigned"):
            forged.validate_statistics(expected_assignment_map=altered)

    @staticmethod
    def contradictory_verdicts(verdict):
        """Recompute each altered summary so its internal arithmetic still agrees."""
        reports = verdict.regime_reports
        for regime in ("N", "E_R"):
            ids = frozenset(key.replace("/E/", f"/{regime}/") for key in reports["E"].newly_protected)
            report = replace(reports["E"], newly_protected=ids)
            yield f"{regime} wins in E", replace(verdict, regime_reports=dict(reports, E=report))
        for exposed, harmed in ((120, 1), (1, 0), (29, 0)):
            bound = cert.exposure_factorized_harm_bound(120, exposed, harmed, 0)
            yield f"{exposed} exposed, {harmed} harmed", replace(verdict, exposure_bound=bound)
        for value in (-.01, 1 / 119**.5 + 1e-8, 100000.):
            report = replace(reports["E"], cluster_se=value)
            yield f"cluster_se {value}", replace(verdict, regime_reports=dict(reports, E=report))

    def test_p0_11_regime_exposure_and_cluster_statistics_must_agree(self):
        verdict = self.certify()
        pin = cert.assignment_map_digest(self.assignment)
        for name, broken in self.contradictory_verdicts(verdict):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    broken.validate_statistics(expected_assignment_map_digest=pin)
                with self.assertRaises(ValueError):
                    type(verdict).from_dict(broken.to_dict(), expected_assignment_map_digest=pin)
        # Exactly 30 families can supply 120 wins across four mechanisms.
        boundary = replace(verdict, exposure_bound=cert.exposure_factorized_harm_bound(120, 30, 0, 0))
        self.assertEqual(type(verdict).from_dict(boundary.to_dict()), boundary)

    def test_p0_11_wrong_regime_loss_and_excess_exposed_harm(self):
        key = "0/E_R/exogenous"
        row = self.rows[key]
        loss = replace(row, native_pair=replace(row.native_pair, candidate_safe=False),
                       emergency_pair=replace(row.emergency_pair, candidate_safe=False),
                       candidate_native_rescue=False)
        verdict = self.certify({**self.rows, key: loss})
        self.assertEqual(verdict.regime_reports["E_R"].newly_lost, {key})
        self.assertEqual(type(verdict).from_dict(verdict.to_dict()), verdict)
        wrong = verdict.to_dict()
        wrong["regime_reports"]["E_R"]["newly_lost"] = ["0/N/exogenous"]
        with self.assertRaises(ValueError):
            type(verdict).from_dict(wrong)
        excess = replace(verdict, exposure_bound=cert.exposure_factorized_harm_bound(120, 120, 2, 0))
        with self.assertRaises(ValueError):
            type(verdict).from_dict(excess.to_dict())

    def test_w11_nonempty_identical_native_and_inherited_atoms_round_trip(self):
        key = "0/R/exogenous"
        row = self.rows[key]
        atoms = frozenset({contact.HarmAtom(key, row.family_uid, "R", "safe", "safe_loss", 4),
                           contact.HarmAtom(key, row.family_uid, "R", "rear", "primary_role", 4)})
        changed = replace(row, native_pair=replace(row.native_pair, candidate_safe=False),
                          emergency_pair=replace(row.emergency_pair, parent_safe=False, candidate_safe=False,
                                                 rescue_eligible=True, ref_first_contact_tick=4),
                          emergency_native_pair=replace(row.emergency_native_pair, candidate_safe=False),
                          native_harm_atoms=atoms, m_native_harm_atoms=atoms)
        verdict = self.certify({**self.rows, key: changed})
        self.assertTrue(verdict.approved, verdict.failed_gates)
        encoded = cert.serialize_cert_verdict(verdict)
        self.assertEqual(encoded, verdict.to_dict())
        self.assertEqual(encoded["native_harm_atoms"], contact.serialize_harm_atoms(atoms))
        self.assertEqual(contact.deserialize_harm_atoms(encoded["native_harm_atoms"]), atoms)
        payload = json.loads(json.dumps(encoded, allow_nan=False, sort_keys=True))
        restored = cert.IncrementalOverlayCertificationVerdict.from_dict(payload)
        self.assertEqual(restored, verdict)
        self.assertEqual(restored.to_dict(), payload)
        self.assertEqual(restored.m_native_harm_atoms, atoms)
        self.assertEqual({a.onset_tick for a in restored.native_harm_atoms}, {4})
        self.assertFalse(restored.incremental_harm_atoms or restored.extra_native_harm_atoms)
        # P1-01. Exercise generic dataclass tooling with nonempty inherited atoms.
        for value in (verdict.retention_report, verdict):
            self.assertEqual(deepcopy(value), value)
            self.assertEqual(asdict(deepcopy(value)), asdict(value))
            json.dumps(asdict(value), default=sorted, allow_nan=False, sort_keys=True)
        with self.assertRaises(ValueError):
            cert.IncrementalOverlayCertificationVerdict.from_dict(dict(payload, m_native_harm_atoms=[]))

    def test_w12_16of16_E_and_9of15_ER_passes_option_B_fails_option_A(self):
        primary = self.certify()
        report = primary.retention_report
        self.assertTrue(primary.approved and report.incremental_B_pass)
        self.assertFalse(report.strict_A_pass)
        self.assertEqual(report.failed_gates, ())
        self.assertEqual(report.strict_A_failed_gates, ("E_R:b5_retention",))
        self.assertEqual(report.ratios_by_regime, {"E": 1., "E_R": 9/15})
        self.assertEqual((report.pooled_numerator, report.pooled_denominator, report.pooled_ratio), (25, 31, 25/31))
        self.assertEqual(report.rho_new_er, 0.)
        self.assertEqual(len(report.er_opportunity_ids), 6)
        self.assertEqual(report.retained_ids_by_regime["E_R"], report.emergency_common_ids_by_regime["E_R"])
        self.assertEqual(report, promotion.RetentionReport.from_dict(json.loads(json.dumps(report.to_dict()))))
        strict = self.certify(retention_contract="option_a")
        self.assertEqual(strict.retention_report, report)
        self.assertFalse(strict.approved)
        self.assertEqual(strict.failed_gates, report.strict_A_failed_gates)
        empty = promotion.compute_overlay_retention_report(
            denominator_ids_by_regime={"E": (), "E_R": ()}, candidate_ids_by_regime={"E": (), "E_R": ()},
            emergency_ids_by_regime={"E": (), "E_R": ()})
        self.assertFalse(empty.incremental_B_pass or empty.strict_A_pass)
        self.assertEqual((empty.d_e_status, empty.d_er_status),
                         ("INCONCLUSIVE_NO_PASS", "NA_NO_REAR_COVERAGE_CLAIM"))
        self.assertIn("d_E_zero", empty.failed_gates)
        self.assertIsNone(empty.rho_new_er)
        self.assertIsNone(empty.pooled_ratio)
        with self.assertRaises(TypeError):
            report.retained_ids_by_regime["E"] = ()
        for wins in (6, 7):
            boundary = promotion.compute_overlay_retention_report(
                denominator_ids_by_regime={"E": [str(i) for i in range(10)], "E_R": []},
                candidate_ids_by_regime={"E": [str(i) for i in range(wins)], "E_R": []},
                emergency_ids_by_regime={"E": [], "E_R": []})
            self.assertEqual(boundary.incremental_B_pass, wins == 7)
            self.assertEqual(boundary.strict_A_pass, wins == 7)
            self.assertEqual(boundary.d_er_status, "NA_NO_REAR_COVERAGE_CLAIM")

    def test_w13_lost_emergency_ER_b5_rescue_rejected_despite_pooled_pass(self):
        key = "0/E_R/exogenous"
        row = self.rows[key]
        self.assertTrue(row.emergency_native_rescue)
        loss = contact.HarmAtom(key, row.family_uid, "E_R", "safe", "safe_loss", 4)
        changed = replace(row, native_pair=replace(row.native_pair, candidate_safe=False),
                          emergency_pair=replace(row.emergency_pair, candidate_safe=False),
                          candidate_native_rescue=False, incremental_harm_atoms=frozenset({loss}))
        verdict = self.certify({**self.rows, key: changed})
        self.assertFalse(verdict.approved)
        report = verdict.retention_report
        self.assertEqual(report.pooled_ratio, 24/31)
        self.assertFalse(report.incremental_B_pass)
        self.assertEqual(report.lost_emergency_er_ids, (key,))
        self.assertEqual(report.failed_gates, ("emergency_er_b5_preservation",))
        self.assertIn("emergency_er_b5_preservation", verdict.failed_gates)

    def test_p0_13_cannot_erase_the_emergency_preservation_veto(self):
        key = "0/E_R/exogenous"
        row = replace(self.rows[key], candidate_native_rescue=False)
        result = self.certify({**self.rows, key: row})
        self.assertEqual(result.failed_gates, ("emergency_er_b5_preservation",))
        with self.assertRaisesRegex(ValueError, "inconsistent b5_rescued flag"):
            replace(row, b5_native_pair=replace(row.b5_native_pair, b5_rescued=False))
        for name in ("b5_native_pair", "emergency_native_pair"):
            for change in (dict(rescue_eligible=False), dict(ref_first_contact_tick=5)):
                with self.subTest(edge=name, change=change), self.assertRaisesRegex(ValueError, "native reference"):
                    replace(row, **{name: replace(getattr(row, name), **change)})

    def test_p0_13_late_wins_invalidate_each_direct_comparison(self):
        late = EpisodeCouplingOutcome(True, True, 7, None, "applied_divergence", 8)
        for edge in ("native_pair", "emergency_pair", "emergency_native_pair", "b5_native_pair"):
            with self.subTest(edge=edge):
                if edge in ("emergency_native_pair", "b5_native_pair"):
                    key = "0/E_R/exogenous"
                    row = replace(self.rows[key], candidate_native_rescue=False)
                else:
                    key = "0/E/exogenous"
                    row = self.rows[key]
                pair = replace(getattr(row, edge), coupling=late)
                self.assertTrue(pair.win)
                self.assertEqual(pair.ref_first_contact_tick, 4)
                if edge == "b5_native_pair":
                    pair = replace(pair, b5_rescued=False)
                changed = replace(row, **{edge: pair}, emergency_native_rescue=None)
                result = self.certify({**self.rows, key: changed})
                self.assertFalse(result.approved)
                self.assertFalse(result.causal_clocks_verified)
                self.assertFalse(result.four_edges_verified)
                self.assertIn("uncoupled_pairs", result.failed_gates)
                self.assertIn("late_divergence_comparison", result.failed_gates)
                self.assertEqual(type(result).from_dict(result.to_dict()), result)


class AdapterTests(unittest.TestCase):
    def test_r4_p0_14_shared_launch_and_continuous_upstream_clearance(self):
        data = fx._synthetic_corridors()
        first, other = (data["corridors"][i] for i in (1, 4))
        upstream = first["upstream_extension"]["route"]
        upstream[10][2] = 5.
        other["upstream_extension"] = deepcopy(first["upstream_extension"])
        self.assertNotEqual(first["route"][0], other["route"][0])
        profile = first["criticality_profile"]
        start = 5. * len(upstream) - profile["ego_speed_mps"] * profile["prehistory_s"]
        route = upstream + first["route"]
        launch = matrix._ego_station(route, start)[1][:2]
        self.assertEqual(cohort._ego_launch_xy(route, len(upstream), profile), launch)
        self.assertEqual(matrix._ego_station(upstream + other["route"], start)[1][:2], launch)
        with self.assertRaisesRegex(ValueError, "duplicate ego launch"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

        for i in (1, 130):
            data = fx._synthetic_corridors()
            upstream = data["corridors"][i]["upstream_extension"]["route"]
            previous_y = data["corridors"][i - 1]["upstream_extension"]["route"][0][1]
            upstream[0] = [-55., previous_y + 10., 0.]
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
            for offset in (9.999, -15.):
                upstream[0][1] = previous_y + offset
                with self.subTest(i=i, offset=offset), self.assertRaisesRegex(ValueError, "separation"):
                    cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

    def test_r4_p0_14_runnable_slots_require_firewalls_and_bound_geometry(self):
        data = fx._synthetic_cohort()
        rows = fx._synthetic_corridors()["corridors"]
        slots = data["primary_slots"] + data["reserves"]
        for slot, row in zip(slots, rows):
            for key in ("route", "upstream_extension", "rotations", "lane_widths", "sign",
                        "adjacent_m", "emergence_m", "firewall"):
                slot[key] = row[key]
        cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        for key in ("route", "upstream_extension", "firewall"):
            with (self.subTest(field=key), patch.dict(slots[0]["instances"][0], {key: {}}),
                  self.assertRaisesRegex(ValueError, "instance overrides")):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        del slots[-1]["firewall"]
        with self.assertRaisesRegex(ValueError, "firewall"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        for slot in slots[:-1]:
            del slot["firewall"]
        with self.assertRaisesRegex(ValueError, "firewall"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

    def test_r4_p0_14_excluded_dev_manifests_bind_identities_and_full_routes(self):
        discover = v4.design()
        crit = critical.build_manifest_criticality_v1(
            [v4.corridor(i, samples=42) for i in range(40, 43)], excluded_manifest=discover,
            n_dev=3, n_replication=0, official_xmls=v4.official_xmls())
        data = fx._disjoint_cohort(crit)
        cohort.validate_cert_cohort_manifest(data, discover_manifest=discover,
                                             dev_criticality_manifest=crit)
        target = data["corridors"][0]
        for manifest, options in ((discover, dict(discover_manifest=discover)),
                                  (crit, dict(dev_criticality_manifest=crit)),
                                  (discover, dict(dev_criticality_manifest=crit))):
            source = next(row for row in manifest["corridors"] if row["town"] == target["town"])
            upstream = deepcopy(target["upstream_extension"])
            upstream["route"][0] = source["upstream_extension"]["route"][0]
            for change, reason in ((dict(family_uid=source["family_uid"]), "excluded"),
                                   (dict(corridor_uid=source["corridor_uid"]), "excluded"),
                                   (dict(route=source["route"], upstream_extension=source["upstream_extension"]),
                                    "separation"),
                                   (dict(upstream_extension=upstream), "separation")):
                with (self.subTest(stage=source["partition"], fields=list(change)), patch.dict(target, change),
                      self.assertRaisesRegex(ValueError, reason)):
                    cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data), **options)
        data["excluded_dev_v2_sha256"] = "b"*64
        for options in (dict(discover_manifest=discover), dict(dev_criticality_manifest=crit)):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data), **options)

    def test_r3_p0_14_sixty_overlapping_pairs_and_continuous_route_clearance(self):
        data = fx._synthetic_corridors()
        rows = data["corridors"]
        for i in range(120):
            if i % 6 >= 3:
                continue
            a, b = rows[i], rows[i+3]
            self.assertEqual(a["criticality_stratum"], b["criticality_stratum"])
            b["route"] = deepcopy(a["route"])
            extension = b["upstream_extension"] = deepcopy(a["upstream_extension"])
            for field, points in extension.items():
                points.insert(0, [-65., 50.*i, 0.] if field == "route" else points[0])
        self.assertEqual(len({tuple(r["route"][0]) for r in rows[:120]}), 60)
        with self.assertRaisesRegex(ValueError, "duplicate physical corridor"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        for route, reason in (([[0., 0.], [10., 20.]], "launch"),
                              ([[-15., 12.], [30., 0.]], "separation"),
                              ([[12., -20.], [12., 20.]], "separation"),
                              ([[0., 9.999], [125., 9.999]], "separation")):
            data = fx._synthetic_corridors()
            data["corridors"][1]["route"] = route
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, reason):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        data["corridors"][1]["route"] = [[0., 10.], [125., 10.]]
        cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

    def test_r3_p0_15_archived_dev_retries_are_scoped_and_auditable(self):
        retries = [dict(attempt=0, reason="t=0 observation differed from frozen initial state", ticks=0, collisions=0),
                   dict(attempt=1, reason="retry", ticks=1, collisions=1, t0_observation_diff={"ego": 1})]
        row = dict(root_id=0, regime="E", timing="exogenous", arm="B0", status="FAIL", attempt_uid="final",
                   seal=dict(code_commit=PIN), run=dict(physx_t0_retries=2, discarded_retry_attempts=retries))
        for stage in ("discover", "dev_criticality"):
            row["root"] = dict(partition=stage, criticality_profile=critical.STRATA["S1"],
                               criticality_stratum="S1") if stage == "dev_criticality" else dict(partition=stage)
            attempts = []
            matrix._load_panels([[row]], iter_rows=iter, normalize_contacts=True, attempt_audit=attempts)
            self.assertEqual([a["attempt_uid"] for a in attempts],
                             ["final:legacy_retry_0", "final:legacy_retry_1", "final"])
            self.assertTrue(all(a["legacy_retry_schema"] for a in attempts[:2]))
            self.assertTrue(attempts[1]["prior_contact"])
            self.assertIsNone(attempts[0]["scene_contacts"])
            self.assertIsNone(attempts[0]["prior_contact"])
            self.assertNotIn("timestamp_utc", attempts[0])
            self.assertNotIn("attempt_uid", retries[0])
            for changed in (dict(row, seal=dict(code_commit="a"*40)),
                            dict(row, run=dict(row["run"], physx_t0_retries=1)),
                            dict(row, partition="selection")):
                with self.assertRaisesRegex(ValueError, "retry history"):
                    matrix._load_panels([[changed]], iter_rows=iter, normalize_contacts=True)
            for key, value in (("reason", " "), ("ticks", -1), ("collisions", False),
                               ("attempt_uid", "partially-upgraded"), ("scene_contacts", 0)):
                broken = deepcopy(row)
                broken["run"]["discarded_retry_attempts"][0][key] = value
                with self.subTest(stage=stage, key=key), self.assertRaisesRegex(ValueError, "retry history"):
                    matrix._load_panels([[broken]], iter_rows=iter, normalize_contacts=True)
        for stage in matrix.SEALED_STAGES:
            row["root"] = dict(partition=stage)
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "retry history"):
                matrix._load_panels([[row]], iter_rows=iter)

    def test_r3_p0_15_failed_attempt_and_explicit_retry_contact_counts_required(self):
        for stage in matrix.SEALED_STAGES:
            row = dict(root=dict(partition=stage), root_id=0, regime="E", timing="exogenous", arm="B0",
                       status="FAIL", run=dict(collisions=[{"frame": 123}]))
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "failed attempt UID"):
                matrix._load_panels([[row]], iter_rows=iter)
            row.update(attempt_uid="final")
            attempts = [matrix._discarded_retry_attempt(i, RuntimeError("retry"), {}) for i in range(2)]
            row["run"].update(physx_t0_retries=2, discarded_retry_attempts=attempts)
            for key, bad in (("reason", " "), ("collisions", False), ("scene_contacts", -1)):
                broken = deepcopy(row)
                last = broken["run"]["discarded_retry_attempts"][1]
                del last[key]
                for missing in (True, False):
                    if not missing:
                        last[key] = bad
                    with self.subTest(stage=stage, field=key, missing=missing), self.assertRaisesRegex(
                            ValueError, "incomplete discarded retry metadata"):
                        matrix._load_panels([[broken]], iter_rows=iter)

    def test_p0_14_road_ids_cannot_create_independent_geometry(self):
        data = fx._synthetic_corridors()
        first = data["corridors"][0]
        for row in data["corridors"][1:]:
            row["route"] = deepcopy(first["route"])
            row["upstream_extension"]["route"] = deepcopy(first["upstream_extension"]["route"])
        self.assertEqual(len({tuple(row["road_ids"]) for row in data["corridors"]}), 131)
        with self.assertRaisesRegex(ValueError, "duplicate physical corridor geometry"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

    def test_p0_14_matrix_replays_pinned_qc_against_original_cohort(self):
        with TemporaryDirectory() as folder:
            source_path, qc_path = (Path(folder) / name for name in ("original.json", "qc.json"))
            data = fx._synthetic_corridors()
            source_path.write_text(json.dumps(data))
            for source in (cohort.validate_cert_cohort_manifest(data), cohort.load_cert_cohort_manifest(source_path)):
                qc = cohort.apply_preoutcome_qc_replacements(source, {"f0": "floor_drop", "f121": "spawn_blocked"})
                self.assertEqual(qc["retired_reserve_orders"], [2])
                qc_path.write_text(json.dumps(qc))
                with self.assertRaisesRegex(ValueError, "--source-cert-cohort"):
                    matrix._load_cohort(qc_path, require_cert_manifest_sha256=qc["sha256"])
                valid = matrix._load_cohort(qc_path, require_cert_manifest_sha256=qc["sha256"],
                                            source_cert_cohort=source_path)
                self.assertEqual(valid["canonical_sha256"], qc["sha256"])

            # File-based QC records the original bytes, including whitespace.
            source_path.write_text(json.dumps(data) + "\n")
            with self.assertRaisesRegex(ValueError, "original unopened cohort"):
                matrix._load_cohort(qc_path, require_cert_manifest_sha256=qc["sha256"],
                                    source_cert_cohort=source_path)
            source_path.write_text(json.dumps(data))

            # Order 2 belonged to f121, even if a forged ledger swaps the
            # retired order too and passes its own internal consistency checks.
            qc["qc_replacements"][0]["reserve_order"] = 2
            with self.assertRaisesRegex(ValueError, "retired reserve"):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(qc))
            qc["retired_reserve_orders"] = [1]
            qc_path.write_text(json.dumps(fx._seal_synthetic(qc)))
            flags = ["--partition", "certification", "--manifest-cert-cohort", str(qc_path),
                     "--source-cert-cohort", str(source_path), "--require-cert-manifest-sha256", qc["sha256"],
                     "--aggregate-only", "--in-jsonl", "synthetic", "--summary-json", str(Path(folder) / "out.json")]
            args = matrix._matrix_parser().parse_args(flags)
            self.assertEqual(matrix._aggregation_options(args)["source_cert_cohort"], source_path)
            command = matrix._aggregation_command(args, args.in_jsonl)
            self.assertEqual(command[command.index("--source-cert-cohort") + 1], str(source_path))
            with (patch.object(matrix, "_load_panels") as panels,
                  self.assertRaisesRegex(ValueError, "original unopened cohort")):
                matrix.main(flags)
            panels.assert_not_called()

    def test_p0_14_independent_physical_slots_and_firewall_receipts(self):
        for index in (1, 130):
            data = fx._synthetic_corridors()
            original, duplicate = data["corridors"][0], data["corridors"][index]
            duplicate.update({key: deepcopy(original[key]) for key in ("route", "upstream_extension", "road_ids")})
            self.assertNotEqual(original["corridor_uid"], duplicate["corridor_uid"])
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "duplicate physical corridor geometry"):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))
        data = fx._synthetic_corridors()
        data["corridors"][-1]["firewall"].update(official_routes_sha256="?")
        with self.assertRaisesRegex(ValueError, "official_routes_sha256"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(data))

    def test_p0_14_resealed_qc_replacements_cannot_change_source_or_shrink_reserves(self):
        ten = fx._synthetic_corridors()
        ten["corridors"].pop()
        short = cohort.apply_preoutcome_qc_replacements(fx._seal_synthetic(ten), {"f0": "floor_drop"})
        for data in (ten, short):
            with self.assertRaisesRegex(ValueError, "reserves"):
                cohort.validate_cert_cohort_manifest(data, expected_reserve_count=11)
        source = cohort.validate_cert_cohort_manifest(fx._synthetic_corridors())
        qc = cohort.apply_preoutcome_qc_replacements(source, {"f0": "floor_drop", "f121": "spawn_blocked"})
        self.assertEqual(cohort.validate_cert_cohort_manifest(
            qc, expected_reserve_count=11, source_cohort=source), qc)
        for change in (dict(reserve_order=0), dict(reserve_order=500), dict(slot_index=-1),
                       dict(slot_index=120), dict(slot_index=1), dict(replacement_uid="nonexistent")):
            forged = deepcopy(qc)
            forged["qc_replacements"][0].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "QC replacement"):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(forged), expected_reserve_count=11)
        for still_active in ("f1", "f122"):
            forged = deepcopy(qc)
            forged["qc_replacements"][0]["family_uid"] = still_active
            forged["qc_failures"][still_active] = forged["qc_failures"].pop("f0")
            with self.subTest(still_active=still_active), self.assertRaisesRegex(ValueError, "failed QC family"):
                cohort.validate_cert_cohort_manifest(fx._seal_synthetic(forged), expected_reserve_count=11)
        # This order is in range and absent from the residual reserve list, but
        # the original cohort records that it belonged to a failed reserve.
        forged = deepcopy(qc)
        forged["qc_replacements"][0]["reserve_order"] = 2
        with self.assertRaisesRegex(ValueError, "original unopened cohort"):
            cohort.validate_cert_cohort_manifest(fx._seal_synthetic(forged), expected_reserve_count=11,
                                                 source_cohort=source)

    def test_p0_15_retry_uids_and_utc_timestamps_survive_shard_loading(self):
        from datetime import datetime, timedelta

        discarded = [matrix._discarded_retry_attempt(
            i, RuntimeError("retry"), dict(decisions=[{}], collisions=[{}]*i, scene_contacts=[{}]*(1-i)))
                     for i in range(2)]
        for root in (dict(partition="selection"), {}):
            row = dict(root=root, root_id=0, regime="E", timing="exogenous", arm="B0", status="FAIL",
                       attempt_uid="last", timestamp_utc="2026-01-01T00:00:00+00:00",
                       run=dict(discarded_retry_attempts=discarded, collisions=[], scene_contacts=[]))
            audit = []
            with TemporaryDirectory() as folder:
                shard = Path(folder) / "attempts.jsonl.gz"
                with shard.open("wb") as stream:
                    matrix._append_jsonl_row(stream, row, True)
                matrix._load_panels([shard], attempt_audit=audit)
            self.assertEqual(len(audit), 3)
            self.assertEqual(len({item["attempt_uid"] for item in audit}), 3)
            self.assertEqual(audit[-1]["attempt_uid"], "last")
            self.assertEqual(audit[-1]["timestamp_utc"], row["timestamp_utc"])
            for i, attempt in enumerate(discarded):
                self.assertTrue(attempt["attempt_uid"])
                self.assertEqual(datetime.fromisoformat(attempt["timestamp_utc"]).utcoffset(), timedelta(0))
                record = audit[i]
                self.assertEqual(record["discarded_retry_attempt"], attempt)
                self.assertEqual(record["attempt_uid"], attempt["attempt_uid"])
                self.assertEqual(record["timestamp_utc"], attempt["timestamp_utc"])
                self.assertEqual((record["collisions"], record["scene_contacts"]), (i, 1-i))
                self.assertTrue(record["prior_contact"])

    def test_r2_p0_15_require_complete_distinct_timestamped_retries_even_without_audit(self):
        history = [dict(attempt_uid=uid, timestamp_utc="2026-12-27T00:00:00Z",
                        reason="t0 mismatch", collisions=0, scene_contacts=0) for uid in ("first", "second")]
        for stage in ("selection", "unopened_confirmation", "discover"):
            row = dict(root=dict(partition=stage), root_id=0, regime="E", timing="exogenous", arm="B0",
                       status="FAIL", attempt_uid="final", run=dict(physx_t0_retries=2, collisions=[], scene_contacts=[]))
            for change in (None, [], history[:1], [history[0], history[0]],
                           *([history[0], dict(history[1], **update)] for update in (
                               dict(attempt_uid="final"), dict(attempt_uid=" "), dict(timestamp_utc=None),
                               dict(timestamp_utc="wrong"), dict(timestamp_utc="2026-01-01T10:00:00+01:00"))),
                           [history[0], dict(attempt_uid="second")],
                           [history[0], dict(timestamp_utc="2026-01-01T10:00:00Z")]):
                broken = deepcopy(row)
                if change is not None:
                    broken["run"]["discarded_retry_attempts"] = change
                with self.subTest(stage=stage, retries=change), self.assertRaisesRegex(ValueError, "retry history"):
                    matrix._load_panels([[broken]], iter_rows=iter, normalize_contacts=stage == "discover")
            row["run"]["discarded_retry_attempts"] = history
            audit = []
            matrix._load_panels([[row]], iter_rows=iter, normalize_contacts=stage == "discover", attempt_audit=audit)
            self.assertEqual([a["attempt_uid"] for a in audit], ["first", "second", "final"])
            reused = dict(row, attempt_uid="retry-final")
            with self.assertRaisesRegex(ValueError, "duplicate attempt UID"):
                matrix._load_panels([[row, reused]], iter_rows=iter, normalize_contacts=stage == "discover")

    def test_w14_eleven_eligible_reserves_pass(self):
        design = cohort.validate_cert_cohort_manifest(fx._synthetic_corridors())
        updated = cohort.apply_preoutcome_qc_replacements(design, {f"f{i}": "geometry_invalid" for i in range(11)})
        self.assertEqual(len(updated["primary_slots"]), 120)
        self.assertEqual(updated["reserves"], [])
        self.assertEqual(cohort.validate_cert_cohort_manifest(json.loads(json.dumps(updated))), updated)
        assignment = cohort.build_cert_expected_assignment_map(updated)
        self.assertEqual(len(assignment), 2400)
        for i in range(11):
            key = f"{i*4}/E/exogenous"
            self.assertEqual(assignment[key][:2], (f"f{i+120}", f"corridor-{i+120}"))
            self.assertEqual(assignment[key][-1], make_packet_digest(design["primary_slots"][i]["criticality_profile"]))

    def test_w15_twelfth_replacement_rejected_and_dual_digest_pin(self):
        data = fx._synthetic_corridors()
        with self.assertRaisesRegex(ValueError, "reserve_exhausted"):
            cohort.apply_preoutcome_qc_replacements(data, {f"f{i}": "geometry_invalid" for i in range(12)})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cohort.json"
            path.write_text(json.dumps(data, indent=1))
            file_pin, canonical = sha256(path.read_bytes()).hexdigest(), data["sha256"]
            self.assertNotEqual(file_pin, canonical)
            for actual, logical in ((file_pin, "0"*64), ("0"*64, canonical)):
                with self.assertRaisesRegex(ValueError, "sha256"):
                    cohort.load_cert_cohort_manifest(path, expected_file_sha256=actual,
                                                    expected_canonical_sha256=logical)
            result = cohort.load_cert_cohort_manifest(path, expected_file_sha256=file_pin.upper(),
                                                       expected_canonical_sha256=canonical.upper())
            self.assertEqual((result["canonical_sha256"], result["file_sha256"]), (canonical, file_pin))


def _synthetic_policy(folder, name, *, sparse=False, added_brake=0.):
    """Produce a genuine 157-decision worker trace, including actuator feedback."""
    arm = name if name in REFERENCES else "HEGEL_TREE"
    paths = (None, None)
    if arm == "HEGEL_TREE":
        dv = ("LIGHT", "FIRM", "ANY")[ENTRANTS.index(name)]
        leaf = dict(mode="PREP", dv=dv, lat="ZERO", duration="EARLY", gate="STANDARD")
        tree = dict(EMPTY_TREE, library_version="v3", root=dict(leaf=leaf))
        towns = {str(i): f"Town{i%2}" for i in range(3 if sparse else 4)}
        samples = [dict(root_id=r, category=("tree",), region_id="", point=(200.*int(r), 100.*int(r)))
                   for r in towns]
        support = loop._fit_support(tree, samples, towns, "v3")
        paths = (loop._write(folder / f"{name}.json", tree),
                 loop._write(folder / f"{name}_support.json", support))
    args = SimpleNamespace(tree_json=paths[0], leaf_support_json=paths[1], prior_model_json=None,
                           library_version="v2" if arm == "B5" else "v3", rear_mode="hard_stop_legacy",
                           clean_projection=False)
    config = matrix._policy_config(args, arm)
    seal = matrix.policy_seal(arm, config)
    worker = matrix._tree_worker() if arm == "HEGEL_TREE" else UnifiedPolicyWorkerServer()
    ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="synthetic"))
    ego = v4.logged_tick("B0")["observation"]["ego"]
    index = (*REFERENCES, "HEGEL_TREE").index(arm)
    start = 1000*(index+1)
    ticks = []
    for i in range(157):
        step = make_step(i*50_000_000, ego, [], [], [], [[10., 0.]], [])
        offer = worker.handle(step)
        # Each arm has a distinct first applied command. Entrants tie by default.
        brake = .2*index + added_brake if i == 0 else 0.
        receipt = worker.handle(dict(cmd="feedback", applied=v4.control(brake)))
        ticks.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"],
                          frame=start+i, applied_frame=start+i+1))
    run = dict(ack, config=config, decisions=ticks, actors=dict(ego=1, cross=2, rear=3),
               prehistory_s=3.5, follower_cohort="irreversible_legacy",
               versions=dict(client="0.9.15", server="0.9.15"))
    return run, seal, paths


def _registration(policies):
    entrants, comparator_seals = {}, {}
    for name, (run, seal, _) in policies.items():
        digest = matrix._recorded_seal(run["arm"], run, seal).digest()
        if name in REFERENCES:
            comparator_seals[name] = digest
        else:
            entrants[name] = dict(tree_sha256=run["tree_sha256"], leaf_support_sha256=run["support_digest"],
                                  original_policy_seal=digest)
    active = dict(comparator_seals, **{name: row["original_policy_seal"] for name, row in entrants.items()})
    return dict(schema="turn8-overlay-registration/1", entrants=entrants, comparator_seals=comparator_seals,
                active_seals=active, unchanged_acquisition_pin=PIN,
                preset="joint_95", **cert.JOINT_95_CERT_ALLOCATION, eps_n=.05, eps_r=.05,
                protocol_digest=promotion.OVERLAY_PROTOCOL_V2_DIGEST)


def _locked(reg, pins, evidence=None):
    if evidence is None:
        evidence = _dev_evidence(reg, pins)
    commit = reg["seal_migration"]["B0"]["new_commit"] if "seal_migration" in reg else PIN
    receipts = dict(wiring_commit=commit, final_protocol_sha256=promotion.OVERLAY_PROTOCOL_V2_DIGEST,
                    freeze_and_test_receipts_digest="1"*64, launcher_environment_and_observation_schema_digest="2"*64,
                    runtime_equivalence_and_DEV_readjudication_digest=canonical_digest(evidence),
                    synthetic_end_to_end_CLI_and_release_test_digest="4"*64,
                    predeclared_stage3_confirmation_and_replication_stop_rules_digest="5"*64,
                    stage_specific_manifest_digests=dict(pins),
                    new_seals_and_six_old_to_new_mappings_or_unchanged_acquisition_pin=(
                        canonical_digest(reg["seal_migration"]) if "seal_migration" in reg else PIN))
    return dict(reg, status="LOCKED_FOR_SELECTION", before_selection=receipts)


def _fixture_authority(reg):
    # Substitute only the independent constants for synthetic worker artifacts.
    # Exercise the same identity, attestation, registration and CLI checks as production.
    return patch.multiple(overlay, AUTHORITATIVE_5664036_ENTRANTS=deepcopy(reg["entrants"]),
                          AUTHORITATIVE_5664036_COMPARATORS=deepcopy(reg["comparator_seals"]))


@lru_cache(maxsize=1)
def _v2_families():
    rows = v4.design()["corridors"]
    return {stage: sorted(r["family_uid"] for r in rows if r["partition"] == stage)
            for stage in ("discover", "selection")}


def _dev_evidence(registration, pins=None):
    pins = pins or registration["before_selection"]["stage_specific_manifest_digests"]
    families = dict(discover=_v2_families()["discover"], dev_criticality=[f"crit-{i}" for i in range(21)])
    reports = {name: {stage: dict(fields, status="QUALIFIED_STANDALONE_OVERLAY", cells_per_arm=n,
                               manifest_sha256=pins["selection"] if stage == "discover" else pins["dev_criticality"],
                               family_uids=list(families[stage]),
                               active_policy_seal=registration.get("active_seals", {}).get(
                                   name, fields["original_policy_seal"]),
                               net_verified_E=1, net_verified_ER=0, delta_er_vs_emg=0.,
                               protocol_digest=promotion.OVERLAY_PROTOCOL_V2_DIGEST, failed_gates=[],
                               support_ok=True, panel_complete=True, missing_pairs=0, uncoupled_pairs=0,
                               root_count=n//4, family_count=n//16, direct_edge_count=n*4,
                               incremental_harm_atoms=[], extra_native_harm_atoms=[], legality_ok=True,
                               c_n=.02, c_r=.01, delta_e_vs_emg=1/(n//4))
                   for stage, n in (("dev_criticality", 336), ("discover", 192))}
            for name, fields in registration["entrants"].items()}
    return dict(status="READJUDICATED_DEV_PASS", dual_dev_evidence=reports,
                selection_family_uids=list(_v2_families()["selection"]))


def _hit(arm, regime, i, mode):
    if mode == "no_opportunity":
        return False
    if mode == "certification":
        if regime == "E":
            return i < 120 and (arm in ("B0", "B0_emg") or arm == "B5" and i >= 16)
        if regime == "E_R":
            return i < 15 and (arm == "B0" or arm in ("B0_emg", "HEGEL_TREE") and i >= 9)
        # Identical inherited and native harm exercises the CLI's explicit serializer.
        return i == 0 and regime == "R" and arm in ("B0_emg", "HEGEL_TREE")
    return regime in ("E", "E_R") and (arm in ("B0", "B0_emg") or mode == "no_winner" and arm == "HEGEL_TREE")


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.reg = _locked(dict(
            schema="turn8-overlay-registration/1", preset="joint_95", **cert.JOINT_95_CERT_ALLOCATION,
            eps_n=.05, eps_r=.05, protocol_digest=promotion.OVERLAY_PROTOCOL_V2_DIGEST,
            entrants={k: dict(v) for k, v in overlay.AUTHORITATIVE_5664036_ENTRANTS.items()},
            comparator_seals=dict(overlay.AUTHORITATIVE_5664036_COMPARATORS),
            unchanged_acquisition_pin=PIN), {"selection": "a"*64, "dev_criticality": "b"*64})

    def test_p0_05_original_six_identities_and_acquisition_proof(self):
        validated = screen.validate_overlay_registration(self.reg)
        self.assertEqual(validated["active_seals"]["B5"],
                         "dc3e428f0d17be21903316a20bf438b179eeb717af9551e334f6916791b4cee5")
        for attack in ("swap", "comparator", "no_proof", "wrong_pin"):
            forged = deepcopy(self.reg)
            entries = forged["entrants"]
            if attack == "swap":
                a, b = ENTRANTS[:2]
                entries[a], entries[b] = entries[b], entries[a]
            elif attack == "comparator":
                forged["comparator_seals"]["B5"] = "0"*64
            elif attack == "no_proof":
                del forged["unchanged_acquisition_pin"]
                forged["before_selection"][overlay._ACQUISITION] = "a"*64
            else:
                forged["unchanged_acquisition_pin"] = "0"*40
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                screen.validate_overlay_registration(forged)
            if attack in ("swap", "comparator"):
                screen.validate_overlay_registration(forged, allow_synthetic_identities=True)

    def test_p0_06_draft_null_receipts_and_unregistered_stage(self):
        with self.assertRaises(ValueError):
            screen.validate_overlay_registration(dict(self.reg, status="REVIEW_DRAFT_NOT_A_LAUNCH_AUTHORIZATION"))
        for field in self.reg["before_selection"]:
            for empty in (None, ""):
                reg = deepcopy(self.reg)
                reg["before_selection"][field] = empty
                with self.subTest(field=field, value=empty), self.assertRaises(ValueError):
                    screen.validate_overlay_registration(reg)
        with self.assertRaises(ValueError):
            overlay.check_stage_pin(self.reg, "unopened_confirmation", "a"*64)
        with self.assertRaises(ValueError):
            overlay.check_stage_pin(self.reg, "selection", "b"*64)
        self.reg["before_selection"]["stage_specific_manifest_digests"]["selection"] = "?"
        with self.assertRaises(ValueError):
            overlay.check_stage_pin(self.reg, "selection", "?")

    def test_r2_p0_05_strict_receipts_and_exact_unchanged_pin(self):
        for key in (*overlay._RECEIPT_DIGESTS, "wiring_commit", overlay._ACQUISITION, "stage_specific_manifest_digests"):
            for value in ("?", "g"*64, "0"*40):
                reg = deepcopy(self.reg)
                if key == "stage_specific_manifest_digests":
                    reg["before_selection"][key]["certification"] = value
                else:
                    reg["before_selection"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    screen.validate_overlay_registration(reg)


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.xmls = [cls.folder / "routes.xml", cls.folder / "val.xml"]
        for path, xml in zip(cls.xmls, v4.official_xmls()):
            path.write_text(xml.read())
        cls.dev_data = v4.design()
        cls.manifest = cls.folder / "dev.json"
        dev.save_manifest_v2(cls.manifest, cls.dev_data)
        cls.critical_data = critical.build_manifest_criticality_v1(
            [v4.corridor(i, samples=42) for i in range(40, 76)], excluded_manifest=cls.dev_data,
            n_dev=24, n_replication=12, official_xmls=cls.xmls)
        cls.critical_manifest = cls.folder / "criticality.json"
        critical.save_manifest_criticality_v1(cls.critical_manifest, cls.critical_data)
        cls.cert_manifest = cls.folder / "cohort.json"
        cls.cert_manifest.write_text(json.dumps(fx._disjoint_cohort(cls.critical_data), sort_keys=True))
        cls.policies = {name: _synthetic_policy(cls.folder, name) for name in (*REFERENCES, *ENTRANTS)}
        cls.pins = dict(selection=cls.dev_data["sha256"], unopened_confirmation=cls.dev_data["sha256"],
                        replication_sealed=cls.critical_data["sha256"], dev_criticality=cls.critical_data["sha256"],
                        excluded_family_uids=canonical_digest(["external-dev-family"]),
                        certification=sha256(cls.cert_manifest.read_bytes()).hexdigest())
        cls.registration = _locked(_registration(cls.policies), cls.pins)
        cls.dev_receipt = loop._write(cls.folder / "w17.json", _dev_evidence(cls.registration))
        cls.artifacts = {name: cls.policies[name][2] for name in ENTRANTS}
        cls.winner = min(ENTRANTS, key=lambda n: cls.registration["entrants"][n]["original_policy_seal"])

    def setUp(self):
        self.templates = self.policies.copy()
        authority = _fixture_authority(self.registration)
        authority.start()
        self.addCleanup(authority.stop)
        # _synthetic_policy runs in this interpreter with the in-process fixture authority.
        # The mocked Python 3.8 collector must still exercise its subprocess handoff.
        runtime = patch.object(matrix, "_same_worker_runtime", side_effect=lambda _: sys.version_info >= (3, 10))
        runtime.start()
        self.addCleanup(runtime.stop)
        self.roots, self.reads = {}, []
        # Each JSONL line indexes an immutable trajectory. Expand after the real
        # partition filter and JSON decoder so a 9,600-cell test needs no GB files.
        read, trace, seal = matrix.iter_jsonl, matrix._trace, matrix._recorded_seal
        traces, seals = {}, {}

        def expand(path, **options):
            self.reads.append(Path(path))
            for index in read(path, **options):
                yield index if "run" in index else self._expand(**index)

        def replay(decisions, *args, **kwargs):
            key = id(decisions), args, tuple(kwargs.items())
            if key not in traces:
                traces[key] = trace(decisions, *args, **kwargs)
            return traces[key]

        def bind(arm, run, manifest):
            key = arm, manifest["code_commit"], id(manifest["sources"]), run["settings_digest"]
            if key not in seals:
                seals[key] = seal(arm, run, manifest)
            return seals[key]

        for name, function in (("iter_jsonl", expand), ("_trace", replay), ("_recorded_seal", bind)):
            p = patch.object(matrix, name, function)
            p.start()
            self.addCleanup(p.stop)

    def _expand(self, partition, name, i, regime, mode):
        root = self.roots[partition][i]
        template, seal, _ = self.templates[name]
        arm = template["arm"]
        hit = _hit(arm, regime, i, mode)
        if mode == "ranking" and name == self.winner and regime == "E_R":
            hit = True
        start = self.policies[name][0]["decisions"][0]["frame"]
        timeline = dict(observation_start_frame=start, rear_response_delay_s=matrix.REAR_DELAYS.get(regime),
                        rear_speed_error_mps=0., rear_prebrake_error_mps=0.,
                        ego_brake_frame=None, rear_brake_frame=None)
        collision = dict(frame=start+75, actor_id=1, other_actor_id=2)
        run = dict(template, timeline=timeline, seed=matrix.fixtures.SEED + root["root_id"],
                   source_manifest_digest=root["source_manifest_digest"], collisions=[collision] if hit else [],
                   scene_contacts=[], **{k: root[k] for k in ("criticality_stratum", "criticality_profile")
                                         if k in root})
        metrics = dict(ticks=157, horizon_seconds=157*matrix.fixtures.DT, script_executed=True,
                       follower_tracking_ok=True, completed=True, legal=True, timeout=False)
        row = dict(status="PASS", arm=arm, root_id=root["root_id"], root=root, mechanism=root["mechanism"],
                   attempt_uid=f"{name}-{i}-{regime}-{mode}",
                   partition=partition, regime=regime, timing="exogenous", run=run, seal=seal, metrics=metrics,
                   safe=not hit)
        if mode == "fail":
            run.update(collisions=[collision])
            row.update(status="FAIL", attempt_uid="failed", error="synthetic failure", safe=False)
        if mode in ("retry_exhausted", "retry_exhaustion_warning") and i == 0 and regime == "E" and arm == "B0":
            run[mode] = True
            run["physx_t0_retries"] = 1
            run["discarded_retry_attempts"] = [dict(attempt=0, attempt_uid="discarded", collisions=0, reason="retry",
                                                     timestamp_utc="2026-12-27T00:00:00Z", scene_contacts=1)]
        if mode == "out_of_range":
            collision["frame"] = start + 99999
        if mode == "legacy_retry" and i == 0 and regime == "E":
            run.update(physx_t0_retries=1, discarded_retry_attempts=[
                dict(attempt=0, reason="t=0 observation differed from frozen initial state", ticks=0, collisions=0)])
        if mode == "certification" and i == 0 and regime == "E" and arm == "B0":
            run["physx_t0_retries"] = 1
            run["discarded_retry_attempts"] = [dict(attempt=0, attempt_uid="discarded", collisions=0, scene_contacts=1,
                                                     timestamp_utc="2026-12-27T00:00:00Z",
                                                     reason="synthetic discarded attempt")]
        return row

    def _shards(self, stage, *, manifest=None, names=ENTRANTS, mode="ordinary", skip_family=False,
                omit=(), selection_t=False):
        folder = self.folder / stage
        refs = folder / "references" / "refs.jsonl"
        refs.parent.mkdir(parents=True, exist_ok=True)
        self.roots[stage] = matrix._partition_roots(manifest or self.dev_data, stage)
        if stage == "dev_criticality":
            self.roots[stage] = [row for row in self.roots[stage] if row["root_id"] not in
                                 (*range(16, 20), *range(52, 56), *range(72, 76))]
        candidates = {name: [folder / f"{name}.jsonl"] for name in names}
        regimes = cert.REGIMES if selection_t or stage in ("unopened_confirmation", "certification") else loop.REGIMES
        for path, policies in [(refs, REFERENCES)] + [(paths[0], [name]) for name, paths in candidates.items()]:
            with path.open("w") as stream:
                for i, root in enumerate(self.roots[stage]):
                    if skip_family and root["family_uid"] == self.roots[stage][0]["family_uid"]:
                        continue
                    for regime in regimes:
                        for name in policies:
                            if name in omit:
                                continue
                            fields = dict(partition=stage, name=name, i=i, regime=regime)
                            if mode == "certification" and i == 0 and regime == "E" and name == "B0":
                                stream.write(matrix.encode_msg(dict(fields, mode="fail")))
                            stream.write(matrix.encode_msg(dict(fields, mode=mode)))
        return [refs], candidates

    def _select(self, *, registration=None, artifacts=None, evidence=None, shards=None,
                sealed_audit_sink=None, **options):
        reg = registration or self.registration
        return screen.evaluate_overlay_selection_only(
            reg, evidence if evidence is not None else _dev_evidence(reg), self.manifest,
            *(shards or self._shards("selection", **options)), official_xmls=self.xmls,
            tree_and_support_paths=artifacts if artifacts is not None else self.artifacts,
            sealed_audit_sink=sealed_audit_sink)

    def _confirm(self, lock, name):
        refs, candidate = self._shards("unopened_confirmation", names=[name])
        return screen.evaluate_locked_overlay_confirmation(
            self.registration, lock, self.manifest, refs, candidate[name], official_xmls=self.xmls,
            tree_and_support_paths=self.artifacts, expected_lock_digest=lock["selection_lock_digest"])

    def test_r3_p1_p0_08_live_selection_writer_resumes_own_shard_without_disclosure(self):
        out = self.folder / "own-live-shard.jsonl"
        tree, support = self.artifacts[self.winner]
        registration = loop._write(self.folder / "live-selection.json", self.registration)
        common = ["--manifest-v2", str(self.manifest), "--official-xmls", *map(str, self.xmls),
                  "--arms", "HEGEL_TREE", "--library-version", "v3", "--tree-json", str(tree),
                  "--leaf-support-json", str(support), "--roots", "0"]
        args = [*common, "--out-jsonl", str(out), "--partition", "selection",
                "--registration-json", str(registration), "--dual-dev-evidence-json", str(self.dev_receipt)]
        output = io.StringIO()
        with (patch.object(matrix, "_connect", return_value=(None, None, {})) as connect,
              patch.object(matrix, "_load_rollout_town", return_value=object()),
              patch.object(matrix, "_stabilize_largemap_origin"),
              patch.object(matrix, "_episode", side_effect=lambda *a, **kw: contextlib.nullcontext(object())),
              patch.object(matrix, "_rollout", return_value={}),
              patch.object(matrix, "_finalize_rollout", side_effect=[True, False]*4),
              contextlib.redirect_stdout(output)):
            self.assertEqual(matrix.main(args), 0)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["regime"] for r in rows}, set(loop.REGIMES))
            self.assertEqual({r["safe"] for r in rows}, {False, True})
            self.assertTrue(all("partition" not in r and r["root"]["partition"] == "selection"
                                and r["run"]["source_manifest_digest"] == self.pins["selection"] for r in rows))
            self.assertEqual(output.getvalue().splitlines(), [f'{r["run"]["name"]} PASS' for r in rows])
            original = out.read_bytes()
            self.assertEqual(matrix.main([*args, "--resume", "--preflight-only"]), 0)
            self.assertEqual(out.read_bytes(), original)
            connect.assert_called_once()
            self.assertNotIn("safe=", output.getvalue())
            self.assertEqual(matrix.main([*common, "--partition", "discover", "--out-jsonl",
                                          str(self.folder / "open-dev.jsonl")]), 0)
            self.assertIn("safe=True", output.getvalue())
            self.assertIn("safe=False", output.getvalue())

    def test_r3_p0_04_native_criticality_cli_rejects_frame_free_serialized_panel(self):
        from test_dev_criticality_v1 import synthetic_rows

        shard = self.folder / "unclocked-criticality.jsonl"
        output = self.folder / "unclocked-criticality-report.json"
        with shard.open("w") as stream:
            for arm in REFERENCES:
                for row in synthetic_rows(self.critical_data, arm):
                    if row["root_id"] != 0:
                        break
                    # The generator shares one clocked trace across regimes.
                    for decision in row["run"]["decisions"]:
                        decision.pop("frame", None)
                        decision.pop("applied_frame", None)
                    stream.write(matrix.encode_msg(row))
        with self.assertRaisesRegex(ValueError, "frame"):
            fx.critical.main(["--manifest-criticality-v1", str(self.critical_manifest), "--exclude-roots", "1-95",
                              "--b0-b5-emg-shards", str(shard), "--out-json", str(output)])
        self.assertFalse(output.exists())

    def test_r4_p0_15_sealed_pass_uids_and_explicit_failed_contact_lists(self):
        for stage in matrix.SEALED_STAGES:
            row = dict(root=dict(partition=stage), root_id=0, regime="E", timing="exogenous",
                       arm="B0", status="PASS", run=dict(collisions=[], scene_contacts=[]))
            for uid in (None, "", " ", 2, "bad\nuid"):
                bad = dict(row, attempt_uid=uid) if uid is not None else row
                with self.subTest(stage=stage, uid=uid), self.assertRaisesRegex(ValueError, "PASS attempt UID"):
                    matrix._load_panels([[bad]], iter_rows=iter)
            # A nested run UID cannot replace the missing attempt join key.
            with self.assertRaisesRegex(ValueError, "PASS attempt UID"):
                matrix._validate_retry_history(dict(row, run=dict(row["run"], attempt_uid="nested")), {})
            for field in ("collisions", "scene_contacts"):
                for value in (None, 0, {}, ()):
                    run = dict(row["run"])
                    if value is None:
                        del run[field]
                    else:
                        run[field] = value
                    failed = dict(row, status="FAIL", attempt_uid="prior", run=run)
                    audit = []
                    with self.subTest(stage=stage, field=field, value=value):
                        with self.assertRaisesRegex(ValueError, "collisions and scene_contacts"):
                            matrix._load_panels([[failed]], iter_rows=iter, attempt_audit=audit)
                        self.assertIsNone(audit[0]["prior_contact"])
                        self.assertIsNone(audit[0]["had_contact"])

    def test_r4_p0_15_incomplete_attempt_pair_cannot_lock_selection(self):
        shards = self._shards("selection")
        refs = shards[0][0]
        _, remaining = refs.read_text().split("\n", 1)
        for missing in ("attempt_uid", "contacts"):
            earlier = self._expand("selection", "B0", 0, "E", "fail")
            retained = self._expand("selection", "B0", 0, "E", "ordinary")
            if missing == "attempt_uid":
                del retained["attempt_uid"]
            else:
                del earlier["run"]["collisions"], earlier["run"]["scene_contacts"]
            refs.write_text(matrix.encode_msg(earlier) + matrix.encode_msg(retained) + remaining)
            sink = self.folder / f"missing-{missing}.json"
            with self.subTest(missing=missing):
                result = self._select(shards=shards, sealed_audit_sink=sink)
                self.assertEqual(result["status"], "STOP_INVALID_PANEL")
                self.assertNotIn("selection_lock", result)
                records = json.loads(sink.read_text())["all_attempt_records"]
                self.assertIs(records[0]["prior_contact"], True if missing == "attempt_uid" else None)

    def test_r3_p0_15_missing_forensics_stop_selection_before_a_later_pass(self):
        shards = self._shards("selection")
        refs = shards[0][0]
        complete = refs.read_text()
        first = self._expand("selection", "B0", 0, "E", "fail")
        del first["attempt_uid"]
        retries = self._expand("selection", "B0", 0, "E", "fail")
        retries["run"].update(physx_t0_retries=2, discarded_retry_attempts=[
            dict(attempt_uid=uid, timestamp_utc="2026-12-27T00:00:00Z") for uid in ("a", "b")])
        for index, bad in enumerate((first, retries)):
            refs.write_text(matrix.encode_msg(bad) + complete)
            sink = self.folder / f"bad-retries-{index}.json"
            result = self._select(shards=shards, sealed_audit_sink=sink)
            self.assertEqual(result["status"], "STOP_INVALID_PANEL")
            self.assertNotIn("selection_lock", result)
            self.assertNotIn("all_attempt_records", result)
            records = json.loads(sink.read_text())["all_attempt_records"]
            self.assertTrue(records[-1]["prior_contact"])
            for retry in records[:-1]:
                self.assertIsNone(retry["prior_contact"])

    def test_r4_p0_06_w17_reconciles_individually_sealed_dev_designs_before_replay(self):
        with patch.object(sys, "path", [str(Path(matrix.__file__).parent), *sys.path]):
            import readjudicate_dev_overlays as replay

        self._w17_historical_checkout(replay)
        other = dev._verify(v4.design(28))
        self.assertNotEqual(other["sha256"], self.critical_data["excluded_manifest_sha256"])
        candidates = {name: [] for name in ENTRANTS}
        with patch.object(replay, "_shards", side_effect=AssertionError("opened unrelated DEV shards")):
            result = replay.readjudicate_dev_overlays(
                dev_crit_manifest=self.critical_manifest, discover_manifest=other, crit_ref_dir=self.folder,
                discover_ref_dir=self.folder, crit_candidates=candidates, discover_candidates=candidates,
                tree_and_support_paths=self.artifacts, excluded_root_ids=overlay.FROZEN_CRITICALITY_EXCLUSIONS,
                workers=1)
        self.assertEqual(result["status"], "STOP_INVALID_PANEL")
        self.assertIn("Criticality exclusion", result["failed_gates"][0])
        self.assertEqual(result["all_attempt_records"], [])

    def test_r4_p0_06_resealed_dev_families_cannot_enter_selection_or_confirmation(self):
        shards = self._shards("selection")
        confirmation = sorted({r["family_uid"] for r in self.dev_data["scenarios"]
                               if r["partition"] == "unopened_confirmation"})
        for stage in ("discover", "dev_criticality"):
            for attack in ("selection", "confirmation", "exclusion_digest"):
                if stage == "discover" and attack == "exclusion_digest":
                    continue
                wrapper = _dev_evidence(self.registration)
                for pair in wrapper["dual_dev_evidence"].values():
                    if attack == "exclusion_digest":
                        pair[stage]["excluded_manifest_sha256"] = "a"*64
                    else:
                        pair[stage]["family_uids"][0] = (
                            wrapper["selection_family_uids"][0] if attack == "selection" else confirmation[0])
                with self.subTest(stage=stage, attack=attack):
                    reg = _locked(self.registration, self.pins, wrapper)
                    with self.assertRaisesRegex(ValueError, "overlaps|Criticality exclusion"):
                        overlay.validate_dual_dev_evidence(wrapper, reg, selection_manifest=self.manifest)
                    self.assertEqual(self._select(registration=reg, evidence=wrapper, shards=shards)["status"],
                                     "STOP_INVALID_PANEL")
                    # Replication and certification can receive just the pinned W17 summary.
                    wrapper["confirmation_family_uids"] = confirmation
                    with self.assertRaisesRegex(ValueError, "overlaps|Criticality exclusion"):
                        overlay.validate_dual_dev_evidence(wrapper, _locked(self.registration, self.pins, wrapper))
        self.assertEqual(self.reads, [])

    def test_r3_p0_06_discover_selection_identity_and_criticality_pin(self):
        shards = self._shards("selection")
        for attack in ("different_design", "overlap", "different_families", "criticality_pin"):
            wrapper = _dev_evidence(self.registration)
            for pair in wrapper["dual_dev_evidence"].values():
                if attack == "different_design":
                    pair["discover"]["manifest_sha256"] = "a"*64
                elif attack == "criticality_pin":
                    pair["dev_criticality"]["manifest_sha256"] = "a"*64
                else:
                    pair["discover"]["family_uids"][0] = (
                        wrapper["selection_family_uids"][0] if attack == "overlap" else "substituted")
            reg = _locked(self.registration, self.pins, wrapper)
            with self.subTest(attack=attack):
                with self.assertRaises(ValueError):
                    overlay.validate_dual_dev_evidence(wrapper, reg, selection_manifest=self.manifest)
                self.assertEqual(self._select(registration=reg, evidence=wrapper, shards=shards)["status"],
                                 "STOP_INVALID_PANEL")
        self.assertEqual(self.reads, [])

    def test_r3_p0_07_failed_or_unpinned_w17_cannot_dispatch(self):
        out = self.folder / "no-live-dispatch.jsonl"
        args = ["--partition", "selection", "--manifest-v2", str(self.manifest),
                "--official-xmls", *map(str, self.xmls), "--arms", "B5", "--library-version", "v2",
                "--out-jsonl", str(out)]
        passed = _dev_evidence(self.registration)
        failed = dict(passed, status="STOP_INVALID_PANEL")
        reg = _locked(self.registration, self.pins, failed)
        failed_path = loop._write(self.folder / "failed-w17.json", failed)
        failed_reg = loop._write(self.folder / "failed-reg.json", reg)
        normal_reg = loop._write(self.folder / "normal-reg.json", self.registration)
        with patch.object(matrix, "_connect", side_effect=AssertionError("unauthorized dispatch")) as connect:
            for stage in matrix.SEALED_STAGES:
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "DEV replay"):
                    matrix._preflight_seals([], stage, self.pins[stage], registration=reg,
                                            dual_dev_evidence_json=failed_path)
            for mode in ([], ["--preflight-only"]):
                for registration, evidence in ((normal_reg, None), (failed_reg, failed_path),
                                               (failed_reg, self.dev_receipt)):
                    options = [] if evidence is None else ["--dual-dev-evidence-json", str(evidence)]
                    with self.subTest(mode=mode, evidence=evidence), self.assertRaisesRegex(
                            ValueError, "dual-dev-evidence-json|DEV replay"):
                        matrix.main([*args, *mode, "--registration-json", str(registration), *options])
            connect.assert_not_called()
            self.assertFalse(out.exists())
        with (patch.object(matrix.sys, "version_info", (3, 8, 19)),
              patch.object(matrix.subprocess, "run") as worker,
              patch.object(matrix, "policy_seal", return_value=self.policies["B5"][1])):
            matrix.main([*args, "--preflight-only", "--registration-json", str(failed_reg),
                         "--dual-dev-evidence-json", str(failed_path)])
        request = matrix.decode_msg(worker.call_args.kwargs["input"])
        self.assertEqual(request["dual_dev_evidence_json"], str(failed_path))
        self.assertEqual(request["selection_manifest"], str(self.manifest))
        with self.assertRaisesRegex(ValueError, "DEV replay"):
            matrix._preflight_seals(**request)

    def test_p0_02_03_no_clock_substitution_or_unobserved_contact(self):
        for field in ("frame", "applied_frame"):
            run, seal, files = self.policies["B0"]
            steps = [{k: v for k, v in d.items() if k != field} for d in run["decisions"]]
            self.templates["B0"] = dict(run, decisions=steps), seal, files
            with self.subTest(field=field):
                stopped = self._select()
                self.assertEqual(stopped["status"], "STOP_INVALID_PANEL")
                self.assertIn("frame", stopped["failed_gates"][0])
        self.templates = self.policies.copy()
        stopped = self._select(mode="out_of_range")
        self.assertEqual(stopped["status"], "STOP_INVALID_PANEL")
        self.assertIn("collision frame exceeds observed trajectory horizon", stopped["failed_gates"][0])

    def test_p0_06_fabricated_dev_summaries_blocked_before_selection(self):
        shards = self._shards("selection")
        for stage in ("dev_criticality", "discover"):
            for key, value in (("protocol_digest", None), ("failed_gates", None), ("c_n", .051),
                               ("c_r", .051), ("delta_e_vs_emg", -1), ("direct_edge_count", 0),
                               ("root_count", 1), ("family_count", 1), ("support_ok", False),
                               ("missing_pairs", 1), ("uncoupled_pairs", 1), ("panel_complete", False),
                               ("incremental_harm_atoms", ["harm"]), ("extra_native_harm_atoms", ["harm"]),
                               ("tree_sha256", "a"*64), ("leaf_support_sha256", "b"*64)):
                evidence = _dev_evidence(self.registration)
                row = evidence["dual_dev_evidence"][ENTRANTS[-1]][stage]
                if value is None:
                    del row[key]
                else:
                    row[key] = value
                with self.subTest(stage=stage, key=key):
                    reg = _locked(self.registration, self.pins, evidence)
                    self.assertEqual(self._select(registration=reg, evidence=evidence, shards=shards)["status"],
                                     "STOP_INVALID_PANEL")
        self.assertEqual(self.reads, [])

    def test_r2_p0_06_require_pinned_passing_wrapper_and_both_qualified_panels(self):
        shards = self._shards("selection")
        wrapper = _dev_evidence(self.registration)
        for invalid in (dict(wrapper, status="STOP_INVALID_PANEL"), wrapper["dual_dev_evidence"]):
            reg = _locked(self.registration, self.pins, invalid)
            self.assertEqual(self._select(registration=reg, evidence=invalid, shards=shards)["status"],
                             "STOP_INVALID_PANEL")
        # Even an otherwise passing result cannot replace the registered replay.
        changed = dict(wrapper, excluded_root_ids=[])
        self.assertEqual(self._select(evidence=changed, shards=shards)["status"], "STOP_INVALID_PANEL")
        for name in ENTRANTS:
            for stage in ("dev_criticality", "discover"):
                for key, value in (("net_verified_E", -1), ("net_verified_E", 0), ("delta_er_vs_emg", None),
                                   ("original_policy_seal", "e"*64), ("active_policy_seal", "f"*64)):
                    evidence = deepcopy(wrapper)
                    evidence["dual_dev_evidence"][name][stage][key] = value
                    reg = _locked(self.registration, self.pins, evidence)
                    with self.subTest(name=name, stage=stage, key=key, value=value):
                        self.assertEqual(self._select(registration=reg, evidence=evidence, shards=shards)["status"],
                                         "STOP_INVALID_PANEL")
        self.assertEqual(self.reads, [])

    def test_p0_07_sealed_preflight_rejects_unregistered_partial_and_failed_mixed_resume(self):
        args = ["--preflight-only", "--manifest-v2", str(self.manifest), "--official-xmls", *map(str, self.xmls),
                "--arms", "B5", "--library-version", "v2"]
        registered = ["--registration-json", str(loop._write(self.folder / "sealed.json", self.registration)),
                      "--dual-dev-evidence-json", str(self.dev_receipt)]
        with (patch.object(matrix, "_connect", side_effect=AssertionError("CARLA used during preflight")),
              contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO())):
            for stage, options in (("selection", []), ("selection", [*registered, "--regimes", "E"]),
                                   ("unopened_confirmation", registered)):
                with self.subTest(stage=stage, options=options), self.assertRaises((SystemExit, ValueError)):
                    matrix.main([*args, "--partition", stage, *options])
            path = self.folder / "mixed_failed.jsonl"
            path.write_text(matrix.encode_msg(dict(partition="unopened_confirmation", name="B0", i=0,
                                                   regime="E", mode="fail")))
            self.roots["unopened_confirmation"] = matrix._partition_roots(self.dev_data, "unopened_confirmation")
            with self.assertRaisesRegex(ValueError, "mixed-stage row in resume shard"):
                matrix.main([*args, "--partition", "selection", *registered, "--out-jsonl", str(path), "--resume"])

    def test_p0_08_no_single_entrant_selection_or_unlocked_aggregation(self):
        refs, trials = self._shards("selection", names=[self.winner])
        with self.assertRaisesRegex(ValueError, "Selection-16 must be adjudicated"):
            matrix.aggregate_jsonl(refs + trials[self.winner], expected_manifest=self.manifest, partition="selection")
        with self.assertRaisesRegex(ValueError, "Selection-16 must be adjudicated"):
            matrix.main(["--aggregate-only", "--partition", "selection", "--manifest-v2", str(self.manifest),
                         "--summary-json", str(self.folder / "leak.json"), "--in-jsonl", *map(str, refs + trials[self.winner])])
        self.assertFalse((self.folder / "leak.json").exists())
        with self.assertRaisesRegex(ValueError, "Selection-16 must be adjudicated"):
            matrix.aggregate_jsonl(refs + trials[self.winner], expected_manifest=self.manifest, partition="selection",
                                   incremental_overlay=True, registration_json=self.registration)
        for partition in ("unopened_confirmation", "replication_sealed", "certification"):
            with self.subTest(partition=partition), self.assertRaisesRegex(ValueError, "Selection lock"):
                matrix.aggregate_jsonl([], partition=partition, incremental_overlay=True,
                                       registration_json=self.registration)
        self.assertEqual(self.reads, [])

    def test_r2_p0_07_live_and_preflight_authorization_and_every_resume_stamp(self):
        path = self.folder / "live.jsonl"
        args = ["--partition", "selection", "--manifest-v2", str(self.manifest), "--official-xmls", *map(str, self.xmls),
                "--out-jsonl", str(path), "--arms", "B5", "--library-version", "v2"]
        registered = ["--registration-json", str(loop._write(self.folder / "live-reg.json", self.registration)),
                      "--dual-dev-evidence-json", str(self.dev_receipt)]
        with (patch.object(matrix, "_connect", side_effect=AssertionError("unauthorized CARLA access")) as connect,
              contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO())):
            for mode in ([], ["--preflight-only"]):
                for bad in ([], ["--regimes", "E", "--library-version", "v3"], [*registered, "--regimes", "E"],
                            [*registered, "--timing-twins", "native"], [*registered, "--timing-twins"],
                            [*registered, "--library-version", "v3"]):
                    with self.subTest(mode=mode, bad=bad), self.assertRaises((SystemExit, ValueError)):
                        matrix.main([*args, *mode, *bad])
            path.touch()
            self.roots["selection"] = matrix._partition_roots(self.dev_data, "selection")
            for status in ("ordinary", "fail"):
                row = self._expand("selection", "B5", 0, "E", status)
                for bad in (dict(row, partition="unopened_confirmation"),
                            dict(row, partition=None), dict(row, run=dict(row["run"], partition="discover")),
                            dict(row, root=dict(row["root"], partition="unopened_confirmation")),
                            dict(row, run=dict(row["run"], source_manifest_digest="a"*64))):
                    path.write_text("nonempty")
                    with (self.subTest(status=status, bad=bad.get("partition")),
                          patch.object(matrix, "iter_jsonl", return_value=[bad]),
                          self.assertRaisesRegex(ValueError, "mixed-stage row")):
                        matrix.main([*args, *registered, "--resume"])
                for valid in (row, {k: v for k, v in row.items() if k != "partition"}):
                    with patch.object(matrix, "iter_jsonl", return_value=[valid]):
                        self.assertEqual(matrix.main([*args, *registered, "--resume", "--preflight-only"]), 0)
            connect.assert_not_called()

    def test_r2_p0_08_redact_two_finished_entrants_and_preserve_only_sealed_ledger(self):
        shards = self._shards("selection", omit=[ENTRANTS[-1]])
        sink = self.folder / "sealed" / "attempts.json"
        redacted = self._select(shards=shards)
        self.assertFalse(sink.exists())
        self.assertEqual(redacted, self._select(shards=shards, sealed_audit_sink=sink))
        self.assertEqual(redacted["status"], "STOP_INVALID_PANEL")
        self.assertEqual(set(redacted), {"status", "automatic_stage3", "failed_gates", "redacted_attempt_summary"})
        self.assertEqual(redacted["redacted_attempt_summary"]["HEGEL_TREE"], {"PASS": 128})
        for secret in (*ENTRANTS, "safe", "collision", "contact", "episode_id", "net_verified", "rescue"):
            self.assertNotIn(secret, json.dumps(redacted))
        audit = json.loads(sink.read_text())
        self.assertEqual(len(audit["all_attempt_records"]), 192 + 128)
        self.assertEqual({a["policy_name"] for a in audit["all_attempt_records"] if a["arm"] == "HEGEL_TREE"},
                         set(ENTRANTS[:2]))
        self.assertTrue(any(a["collisions"] for a in audit["all_attempt_records"]))
        self.assertEqual(sink.stat().st_mode & 0o077, 0)

    def test_p0_09_resealed_fabricated_winner_and_partial_ranking_rejected(self):
        lock = self._select()["selection_lock"]
        other = lock["ranking_table"][1]["name"]
        self.assertEqual(overlay.validate_selection_lock(lock, self.registration,
                         expected_lock_digest=lock["selection_lock_digest"]), self.winner)
        with self.assertRaises(ValueError):
            overlay.validate_selection_lock(lock, self.registration, expected_lock_digest="a"*64)
        for attack in ("single", "winner", "verdict", "delta", "burden", "comparator", "manifest"):
            forged = deepcopy(lock)
            if attack == "single":
                forged.update(overlay._winner(self.registration, other), ranking_table=forged["ranking_table"][1:2])
            elif attack == "winner":
                forged.update(overlay._winner(self.registration, other))
            elif attack == "verdict":
                del forged["entrant_verdicts"][other]
            elif attack == "delta":
                forged["entrant_verdicts"][other].update(delta_e_vs_emg=0., net_verified_E=0)
            elif attack == "burden":
                forged["entrant_verdicts"][other].update(c_n=.10, c_r=.10)
            elif attack == "comparator":
                del forged["comparator_trajectory_digests"]["B5"]
            else:
                forged["selection_manifest_sha256"] = "d"*64
            del forged["selection_lock_digest"]
            forged["selection_lock_digest"] = canonical_digest(forged)
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                overlay.validate_selection_lock(forged, self.registration,
                                                expected_lock_digest=forged["selection_lock_digest"])
            self.assertEqual(self._confirm(forged, other)["status"], "STOP_INVALID_PANEL")

    def test_r2_p0_09_consistent_replacement_winner_requires_independent_pin(self):
        lock = self._select()["selection_lock"]
        pin = lock["selection_lock_digest"]
        forged = deepcopy(lock)
        forged["entrant_verdicts"][self.winner].update(net_verified_E=15, delta_e_vs_emg=15/16)
        ranking = overlay._ranking(self.registration, forged["entrant_verdicts"])
        other = ranking[0]["name"]
        self.assertNotEqual(other, self.winner)
        forged.update(overlay._winner(self.registration, other), ranking_table=ranking)
        del forged["selection_lock_digest"]
        forged["selection_lock_digest"] = canonical_digest(forged)
        self.assertNotEqual(forged["selection_lock_digest"], pin)
        refs, candidates = self._shards("unopened_confirmation", names=[other])
        args = (self.registration, forged, self.manifest, refs, candidates)
        self.reads.clear()
        for bad in (None, "?", "0"*40, "g"*64):
            with self.subTest(pin=bad), self.assertRaises(ValueError):
                overlay.validate_selection_lock(forged, self.registration, expected_lock_digest=bad)
            with self.subTest(confirmation_pin=bad), self.assertRaises(ValueError):
                screen.evaluate_locked_overlay_confirmation(*args, expected_lock_digest=bad)
        with self.assertRaisesRegex(ValueError, "independent expected_lock_digest is required"):
            screen.evaluate_locked_overlay_confirmation(*args)
        stopped = screen.evaluate_locked_overlay_confirmation(*args, expected_lock_digest=pin,
                    official_xmls=self.xmls, tree_and_support_paths=self.artifacts)
        self.assertEqual(stopped["status"], "STOP_INVALID_PANEL")
        pinned = dict(self.registration, selection_lock_digest=pin)
        self.assertEqual(overlay.validate_selection_lock(lock, pinned), self.winner)
        with self.assertRaises(ValueError):
            overlay.validate_selection_lock(forged, pinned, expected_lock_digest=forged["selection_lock_digest"])
        self.assertFalse(self.reads)

    def test_p0_15_invalid_panels_retain_attempts_and_reject_retry_exhaustion(self):
        lock = self._select()["selection_lock"]
        for flag in ("retry_exhaustion_warning", "retry_exhausted"):
            refs, trials = self._shards("unopened_confirmation", mode=flag, names=[self.winner])
            confirmation = screen.evaluate_locked_overlay_confirmation(
                self.registration, lock, self.manifest, refs, trials, official_xmls=self.xmls,
                tree_and_support_paths=self.artifacts, expected_lock_digest=lock["selection_lock_digest"])
            sink = self.folder / (flag + ".audit")
            redacted = self._select(mode=flag, sealed_audit_sink=sink)
            self.assertEqual(redacted["status"], "STOP_INVALID_PANEL")
            self.assertNotIn("all_attempt_records", redacted)
            for stopped in (json.loads(sink.read_text()), confirmation):
                self.assertEqual(stopped["status"], "STOP_INVALID_PANEL")
                self.assertEqual(len(stopped["all_attempt_records"]), 2)
                self.assertEqual(stopped["prior_contact_attempts"][0]["attempt_uid"], "discarded")
                self.assertEqual(stopped["prior_contact_attempts"][0]["scene_contacts"], 1)

    def test_p0_16_truncated_gzip_stops_both_screens(self):
        refs, candidates = self._shards("selection")
        path = self.folder / "panel.jsonl.gz"
        complete = gzip.compress(refs[0].read_bytes())
        path.write_bytes(complete)
        lock = self._select(shards=([path], candidates))["selection_lock"]
        path.write_bytes(complete[:-2])
        sink = self.folder / "corrupt.audit"
        stopped = self._select(shards=([path], candidates), sealed_audit_sink=sink)
        refs, trials = self._shards("unopened_confirmation", names=[self.winner])
        path.write_bytes(gzip.compress(refs[0].read_bytes())[:-2])
        invalid = screen.evaluate_locked_overlay_confirmation(
            self.registration, lock, self.manifest, [path], trials, official_xmls=self.xmls,
            tree_and_support_paths=self.artifacts, expected_lock_digest=lock["selection_lock_digest"])
        for result in (stopped, invalid):
            self.assertEqual(result["status"], "STOP_INVALID_PANEL")
            self.assertIn("truncated or corrupt shard", result["failed_gates"][0])
            self.assertNotIn("ranking_table", result)
        self.assertNotIn("all_attempt_records", stopped)
        self.assertEqual(len(json.loads(sink.read_text())["all_attempt_records"]), 192)
        self.assertEqual(len(invalid["all_attempt_records"]), 720)

    def test_r2_p1_truncated_confirmation_matrix_writes_deterministic_stop_and_ledger(self):
        lock = self._select()["selection_lock"]
        refs, trials = self._shards("unopened_confirmation", names=[self.winner])
        path = self.folder / "broken-refs.jsonl.gz"
        path.write_bytes(gzip.compress(refs[0].read_bytes())[:-2])
        output = self.folder / "matrix-stop.json"
        tree, support = self.artifacts[self.winner]
        args = ["--aggregate-only", "--incremental-overlay", "--partition", "unopened_confirmation",
                "--manifest-v2", str(self.manifest), "--tree-json", str(tree), "--leaf-support-json", str(support),
                "--registration-json", str(loop._write(self.folder / "matrix-reg.json", self.registration)),
                "--selection-lock-json", str(loop._write(self.folder / "matrix-lock.json", lock)),
                "--expected-selection-lock-digest", lock["selection_lock_digest"], "--summary-json", str(output),
                "--in-jsonl", str(path), str(trials[self.winner][0])]
        self.assertEqual(matrix.main(args), 1)
        first = output.read_bytes()
        report = json.loads(first)
        self.assertEqual(report["status"], "STOP_INVALID_PANEL")
        self.assertIn("truncated or corrupt shard", report["error"])
        self.assertEqual(len(report["all_attempt_records"]), 720)
        self.assertEqual(matrix.main(args), 1)
        self.assertEqual(output.read_bytes(), first)
        self.assertNotIn(trials[self.winner][0], self.reads)

    def test_w01_three_standalone_policies_and_six_frozen_seals_selection(self):
        refs, candidates = self._shards("selection")
        registration = loop._write(self.folder / "selection_registration.json", self.registration)
        evidence = loop._write(self.folder / "dual_dev.json", _dev_evidence(self.registration))
        common = ["--registration-json", str(registration), "--manifest-v2", str(self.manifest),
                  "--official-xmls", *map(str, self.xmls)]
        selection = ["--dual-dev-evidence-json", str(evidence)]
        for name, (tree, support) in self.artifacts.items():
            common.extend(["--tree-support", f"{name}={tree}:{support}"])
            selection.extend(["--candidate-shard", f"{name}={candidates[name][0]}"])

        def run_stage(stage, references, *options):
            output = io.StringIO()
            with (patch.object(screen, "_admission", side_effect=AssertionError("native admission used")),
                  patch.object(sys, "path", [str(Path(screen.__file__).parent), *sys.path]),
                  contextlib.redirect_stdout(output)):
                code = screen.main([*common, "--stage", stage, "--reference-shard", *map(str, references), *options])
            result = json.loads(output.getvalue())
            self.assertEqual(code, 0, result.get("failed_gates"))
            return result

        report = run_stage("selection_only", refs, *selection)
        self.assertEqual(report["status"], "LOCKED_SINGLE_WINNER", report.get("failed_gates"))
        self.assertEqual(set(report["candidates"]), set(ENTRANTS))
        self.assertEqual(set(report["reference_trajectory_digests"]), set(REFERENCES))
        self.assertEqual(self.reads.count(refs[0]), 1)
        for name, result in report["candidates"].items():
            self.assertEqual(self.reads.count(candidates[name][0]), 1)
            self.assertEqual(result["status"], "QUALIFIED_STANDALONE_OVERLAY")
            self.assertTrue(result["panel_complete"] and result["support_ok"])
            self.assertEqual((result["cells_per_arm"], result["direct_edge_count"]), (64, 256))
            self.assertEqual((result["missing_pairs"], result["uncoupled_pairs"]), (0, 0))
            self.assertTrue(result["normalized_contact_timelines"] and result["full_horizon_burden"])
        lock = report["selection_lock"]
        self.assertFalse(lock["automatic_stage3"])
        self.assertEqual(lock["winner_name"], self.winner)
        self.assertEqual(len(lock["ranking_table"]), 3)
        self.assertEqual(lock["winner_original_policy_seal"],
                         self.registration["entrants"][self.winner]["original_policy_seal"])
        self.assertEqual(len(lock["selection_lock_digest"]), 64)
        expected = sorted(ENTRANTS, key=lambda n: self.registration["entrants"][n]["original_policy_seal"])
        self.assertEqual([r["name"] for r in lock["ranking_table"]], expected)
        self.assertNotIn("ADMITTED_FOR_DEV", json.dumps(report, sort_keys=True, allow_nan=False))
        saved_lock = loop._write(self.folder / "selection_lock.json", lock)
        confirm_refs, candidate = self._shards("unopened_confirmation", names=[self.winner])
        for pin in ([], ["--expected-selection-lock-digest", "0"*64]):
            output = io.StringIO()
            with (contextlib.redirect_stdout(output), patch.object(matrix, "iter_jsonl",
                  side_effect=AssertionError("opened Confirmation before validating the pinned lock"))):
                self.assertEqual(screen.main([*common, "--stage", "locked_confirmation",
                                              "--reference-shard", *map(str, confirm_refs),
                                              "--selection-lock-json", str(saved_lock), *pin,
                                              "--confirmation-shard", str(candidate[self.winner][0])]), 1)
            self.assertEqual(json.loads(output.getvalue())["status"], "STOP_INVALID_PANEL")
        confirmed = run_stage("locked_confirmation", confirm_refs, "--selection-lock-json", str(saved_lock),
                              "--expected-selection-lock-digest", lock["selection_lock_digest"],
                              "--confirmation-shard", str(candidate[self.winner][0]))
        self.assertEqual(confirmed["status"], "PASSED_OVERLAY_CONFIRMATION", confirmed.get("failed_gates"))
        self.assertEqual((confirmed["cells_per_arm"], confirmed["direct_edge_count"]), (240, 960))
        self.assertTrue(confirmed["retention_report"]["incremental_B_pass"])
        for options, status in ((dict(mode="no_opportunity"), "STOP_NO_OPPORTUNITY"),
                                (dict(mode="no_winner"), "STOP_NO_WINNER"),
                                (dict(omit=[ENTRANTS[0]]), "STOP_INVALID_PANEL")):
            with self.subTest(status=status):
                stopped = self._select(**options)
                self.assertEqual(stopped["status"], status)
                self.assertFalse(stopped.get("selection_lock"))
        # The first entrant now misses the rear rescues. The second and third
        # still tie on net wins, separated by less than 1e-9 burden.
        directory = self.folder / "ranking"
        directory.mkdir()
        self.templates[expected[1]] = _synthetic_policy(directory, expected[1], added_brake=1e-8)
        ranked = self._select(mode="ranking")
        table = ranked["ranking_table"]
        self.assertEqual([r["name"] for r in table], list(reversed(expected)))
        self.assertLess(0., table[1]["c_n"] - table[0]["c_n"])
        self.assertLess(table[1]["c_n"] - table[0]["c_n"], 1e-9)
        self.assertFalse(ranked["candidates"][self.winner]["retention_report"]["incremental_B_pass"])

    def test_w02_missing_or_mismatched_comparator_seal_rejected(self):
        for arm in REFERENCES:
            with self.subTest(arm=arm):
                reg = deepcopy(self.registration)
                del reg["comparator_seals"][arm]
                with self.assertRaises(ValueError):
                    screen.validate_overlay_registration(reg)
                reg["comparator_seals"][arm] = "a"*64
                self.assertEqual(self._select(registration=reg)["status"], "STOP_INVALID_PANEL")
        self.assertEqual(self._select(omit=["B5"])["status"], "STOP_INVALID_PANEL")
        lock = self._select()["selection_lock"]
        other = next(n for n in ENTRANTS if n != self.winner)
        self.assertEqual(self._confirm(lock, other)["status"], "STOP_INVALID_PANEL")
        self.assertEqual(self._confirm(dict(lock, winner_name=other), other)["status"], "STOP_INVALID_PANEL")

    def test_w03_missing_support_or_unsupported_active_leaf_rejected(self):
        self.assertEqual(self._select(artifacts={})["status"], "STOP_INVALID_PANEL")
        name = ENTRANTS[0]
        missing = {**self.artifacts, name: (self.artifacts[name][0], self.folder / "missing.json")}
        self.assertEqual(self._select(artifacts=missing)["status"], "STOP_INVALID_PANEL")
        evidence = _dev_evidence(self.registration)
        del evidence["dual_dev_evidence"][name]["dev_criticality"]
        self.assertEqual(self._select(evidence=evidence)["status"], "STOP_INVALID_PANEL")
        evidence = _dev_evidence(self.registration)
        evidence["dual_dev_evidence"][name]["discover"]["cells_per_arm"] = 191
        self.assertEqual(self._select(evidence=evidence)["status"], "STOP_INVALID_PANEL")
        directory = self.folder / "sparse"
        directory.mkdir(exist_ok=True)
        self.templates[name] = _synthetic_policy(directory, name, sparse=True)
        # Every seal and DEV summary matches. Only the physical support artifact
        # reveals that this PREP leaf has three independent families.
        reg = _locked(_registration(self.templates), self.pins)
        artifacts = {**self.artifacts, name: self.templates[name][2]}
        with _fixture_authority(reg):
            self.assertEqual(self._select(registration=reg, artifacts=artifacts)["status"], "STOP_INVALID_PANEL")

    def test_w04_absent_family_rejected(self):
        self.assertEqual(self._select(skip_family=True)["status"], "STOP_INVALID_PANEL")

    def test_w05_mixed_selection_confirmation_and_selection_T_and_no_sealed_autogen_rejected(self):
        refs, candidates = self._shards("selection")
        with refs[0].open("a") as file:
            file.write(matrix.encode_msg(dict(partition="unopened_confirmation")))
        self.assertEqual(self._select(shards=(refs, candidates))["status"], "STOP_INVALID_PANEL")
        self.assertEqual(self._select(selection_t=True)["status"], "STOP_INVALID_PANEL")
        absent = self.folder / "absent.json"
        registration = loop._write(self.folder / "preflight.json", self.registration)
        with (patch.object(matrix, "_connect", side_effect=AssertionError("CARLA connection attempted")),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            args = ["--preflight-only", "--partition", "selection", "--manifest-v2", str(self.manifest),
                    "--require-manifest-sha256", self.dev_data["sha256"], "--official-xmls", *map(str, self.xmls),
                    "--incremental-overlay", "--registration-json", str(registration),
                    "--dual-dev-evidence-json", str(self.dev_receipt)]
            for name, (run, _, paths) in self.policies.items():
                with self.subTest(name=name):
                    policy = ["--arms", run["arm"], "--library-version", run["config"]["library_version"]]
                    if name in ENTRANTS:
                        policy.extend(["--tree-json", str(paths[0]), "--leaf-support-json", str(paths[1])])
                    self.assertEqual(matrix.main(args + policy), 0)
            with self.assertRaises(ValueError):
                matrix.main(args + ["--arms", "B5", "--library-version", "v3"])
            with self.assertRaises(SystemExit):
                matrix.main(args + ["--regimes", "E,T"])
            with self.assertRaises((ValueError, SystemExit)):
                matrix.main(args + ["--require-manifest-sha256", "d"*64])
            for stage, extra in (("selection", ["--manifest-v2"]),
                                 ("unopened_confirmation", ["--manifest-v2"]),
                                 ("replication_sealed", ["--allow-sealed-replication", "--manifest-criticality-v1"]),
                                 ("certification", ["--require-cert-manifest-sha256", "e"*64, "--manifest-cert-cohort"])):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "auto-generation is disabled"):
                    matrix.main(["--partition", stage, "--arms", "B0", "--out-jsonl", str(self.folder / "unused.jsonl"),
                                 *extra, str(absent)])
            self.assertFalse(absent.exists())

    def test_w16_altered_confidence_preset_or_protocol_digest_rejected(self):
        screen.validate_overlay_registration(self.registration)
        for key, value in (("preset", "separate_99_95"), ("harm_confidence", .99),
                           ("efficacy_confidence", .95), ("exposure_confidence", .999),
                           ("eps_n", .051), ("eps_r", .051), ("protocol_digest", "d"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen.validate_overlay_registration(dict(self.registration, **{key: value}))

    def _w17_historical_checkout(self, replay):
        """Run the v2 archive checks against their real Git and on-disk inputs."""
        with self.assertRaisesRegex(ValueError, "^runtime dependency drift since evaluated pin$"):
            overlay.execution_equivalence(REPO)
        proof = overlay.execution_equivalence(REPO, new_commit=overlay.AUTHORITATIVE_V2_WIRING_COMMIT)
        self.assertEqual(proof["runtime_dependency_digest"],
                         "c63dd563abf48ef2a941ed2889d025aa088c7c1728182d958869ce11414a5051")
        checkout = self.folder / self._testMethodName
        overlay._git(REPO, "clone", "-q", "--shared", "--no-checkout", REPO, checkout)
        overlay._git(checkout, "update-ref", "--no-deref", "HEAD", proof["new_commit"])
        overlay._git(checkout, "checkout", "HEAD", "--", "Hegel Machine/src/hegel_contingency",
                     "Hegel Machine/scripts/hegel_contingency")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(sys, "path", sys.path.copy()))
        for module in (replay, overlay):
            stack.enter_context(patch.object(module, "PROJECT", checkout / "Hegel Machine"))
        # Historical v2 manifests predate native_backend.
        self.policies = {
            name: (run, dict(settings=seal["settings"], code_commit=proof["new_commit"],
                             sources=proof["new_sources"]), files)
            for name, (run, seal, files) in self.policies.items()}
        return proof

    def test_w17_synthetic_archived_dev_readjudication_and_seal_migration(self):
        with patch.object(sys, "path", [str(Path(matrix.__file__).parent), *sys.path]):
            import readjudicate_dev_overlays as replay

        proof = self._w17_historical_checkout(replay)
        archived_sources = replay.source_hashes_at(REPO, PIN)
        self.templates = {
            n: (run, dict(seal, code_commit=PIN, sources=archived_sources), files)
            for n, (run, seal, files) in self.policies.items()}
        archived = _registration(self.templates)
        authority = _fixture_authority(archived)
        authority.start()
        self.addCleanup(authority.stop)
        crit_refs, crit = self._shards("dev_criticality", manifest=self.critical_data)
        dev_refs, discover = self._shards("discover")
        self.assertEqual(len(matrix._partition_roots(self.critical_data, "dev_criticality")), 96)
        self.assertEqual(len(matrix._partition_roots(self.critical_data, "replication_sealed")), 48)
        self.assertEqual(len(self.roots["dev_criticality"]), 84)
        self.assertTrue(all(row["source_manifest_digest"] == self.critical_data["sha256"]
                            for row in self.roots["dev_criticality"]))
        for exclusions in ((), range(12), [*range(16, 20), *range(52, 56), *range(72, 75), 84]):
            with self.assertRaises(ValueError):
                overlay.OverlayPanel("dev_criticality", self.critical_data, excluded_root_ids=exclusions)
        output = self.folder / "readjudication.json"
        args = ["--dev-crit-manifest", str(self.critical_manifest), "--discover-manifest", str(self.manifest),
                "--crit-ref-dir", str(crit_refs[0].parent), "--discover-ref-dir", str(dev_refs[0].parent),
                "--crit-exclude-roots", "16-19,52-55,72-75", "--old-commit", PIN, "--out-json", str(output)]
        for name, (tree, support) in self.artifacts.items():
            for stage, paths in (("crit", crit), ("discover", discover)):
                # An incumbent and continuation outputs may share the loop directory.
                directory = paths[name][0].parent / "loops" / name
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "incumbent.jsonl").write_text("unrelated\n")
                lines = paths[name][0].read_text().splitlines(keepends=True)
                for i in range(2):
                    path = directory / f"candidate_{i}.jsonl"
                    path.write_text("".join(lines[i::2]))
                    args.extend([f"--{stage}-candidate", f"{name}={path}"])
            args.extend(["--tree-support", f"{name}={tree}:{support}"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(replay.main(args), 0)
        result = json.loads(output.read_text())
        self.assertEqual(len(result["all_attempt_records"]), (336 + 192) * 6)
        self.assertEqual(result["prior_contact_attempts"], [])
        # A ledger may bind the same scope, but changing archive labels must fail
        # even if the tree and its associated support are swapped together.
        wrong = list(args)
        ledger = loop._write(self.folder / "ledger.json", dict(manifest_sha256=self.critical_data["sha256"],
                            excluded_root_ids=result["excluded_root_ids"]))
        index = wrong.index("--crit-exclude-roots")
        wrong[index:index + 2] = ["--crit-ledger", str(ledger)]
        rejected = self.folder / "invalid_archive.json"
        wrong[wrong.index("--out-json") + 1] = str(rejected)
        a, b = ENTRANTS[:2]
        wrong = [b + item[len(a):] if item.startswith(a + "=") else
                 a + item[len(b):] if item.startswith(b + "=") else item for item in wrong]
        self.assertEqual(replay.main(wrong), 1)
        invalid = json.loads(rejected.read_text())
        self.assertEqual(invalid["status"], "STOP_INVALID_PANEL")
        self.assertIn("tree or support digest mismatch", invalid["failed_gates"][0])
        self.assertEqual((invalid["all_attempt_records"], invalid["prior_contact_attempts"]), ([], []))
        with self.assertRaises(ValueError):
            screen.validate_overlay_registration(result["registration"])
        self.assertEqual(result["status"], "READJUDICATED_DEV_PASS")
        self.assertEqual(result["confirmation_family_uids"], sorted({
            r["family_uid"] for r in self.dev_data["scenarios"] if r["partition"] == "unopened_confirmation"}))
        registered = _locked(result["registration"], self.pins, result)
        screen.validate_overlay_registration(registered)
        digest = replay.compute_runtime_dependency_digest(replay.PROJECT)
        self.assertEqual(result["runtime_dependency_digest"], digest)
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, proof["runtime_dependency_digest"])
        self.assertEqual(set(result["seal_migration"]), set(self.policies))
        for field, changed in (("runtime_dependency_digest", "0"*64), ("old_policy_seal", "f"*64)):
            invalid = deepcopy(registered)
            invalid["seal_migration"]["B0"][field] = changed
            invalid["before_selection"][overlay._ACQUISITION] = canonical_digest(invalid["seal_migration"])
            with self.assertRaises(ValueError):
                screen.validate_overlay_registration(invalid)
        for field in ("worker_reset", "settings"):
            invalid = deepcopy(registered)
            del invalid["seal_migration"]["B5"][field]
            invalid["before_selection"][overlay._ACQUISITION] = canonical_digest(invalid["seal_migration"])
            with self.assertRaises(ValueError):
                screen.validate_overlay_registration(invalid)
        invalid = deepcopy(registered)
        invalid["seal_migration"]["B5"]["new_policy_seal"] = invalid["active_seals"]["B5"] = "e"*64
        invalid["before_selection"][overlay._ACQUISITION] = canonical_digest(invalid["seal_migration"])
        with self.assertRaisesRegex(ValueError, "worker reset"):
            screen.validate_overlay_registration(invalid)
        for key, value in (("wiring_commit", "0"*40), ("wiring_commit", "f"*40),
                           (overlay._ACQUISITION, "?"), (overlay._ACQUISITION, PIN),
                           (overlay._ACQUISITION, "a"*64)):
            invalid = deepcopy(registered)
            invalid["before_selection"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                screen.validate_overlay_registration(invalid)
        for value in ("wrong", "b"*64):
            invalid = deepcopy(registered)
            for migration in invalid["seal_migration"].values():
                migration["observation_schema_digest"] = value
            invalid["before_selection"][overlay._ACQUISITION] = canonical_digest(invalid["seal_migration"])
            with self.subTest(schema=value), self.assertRaises(ValueError):
                screen.validate_overlay_registration(invalid)
        for name, migration in result["seal_migration"].items():
            run, seal, _ = self.policies[name]
            expected = matrix._recorded_seal(run["arm"], run, seal).digest()
            old = (archived["comparator_seals"][name] if name in REFERENCES
                   else archived["entrants"][name]["original_policy_seal"])
            self.assertEqual(migration["old_policy_seal"], old)
            self.assertEqual(migration["new_policy_seal"], expected)
            self.assertEqual(migration["runtime_dependency_digest"], digest)
            self.assertEqual(migration["old_commit"], PIN)
            self.assertEqual(migration["new_commit"], seal["code_commit"])
            self.assertNotEqual(old, expected)
            self.assertFalse(any(Path(path).name in ("tree_runtime.py", "lane_verifier.py", "contingency_arms.py")
                                 for path in migration["changed_source_files"]))
        evidence = result["dual_dev_evidence"]
        self.assertEqual(set(evidence), set(ENTRANTS))
        for name in ENTRANTS:
            for partition, count in (("dev_criticality", 336), ("discover", 192)):
                row = evidence[name][partition]
                self.assertEqual(row["status"], "QUALIFIED_STANDALONE_OVERLAY")
                self.assertEqual(row["cells_per_arm"], count)
                self.assertEqual(row["manifest_sha256"], self.pins[
                    "selection" if partition == "discover" else "dev_criticality"])
                self.assertEqual(row["family_uids"], sorted({r["family_uid"] for r in self.roots[partition]}))
                self.assertEqual(row["direct_edge_count"], count * 4)
                self.assertEqual(row["original_policy_seal"], result["seal_migration"][name]["old_policy_seal"])
                self.assertEqual(row["active_policy_seal"], result["seal_migration"][name]["new_policy_seal"])
                self.assertTrue(row["support_ok"] and row["panel_complete"])
                self.assertTrue(row["retention_report"]["incremental_B_pass"])
                self.assertTrue(row["full_horizon_burden"] and row["normalized_contact_timelines"])
                if partition == "dev_criticality":
                    self.assertEqual(row["excluded_manifest_sha256"], self.dev_data["sha256"])
                    self.assertEqual((row["family_count"], row["root_count"]), (21, 84))
                    self.assertIn("84/E/exogenous", row["normalized_contact_timelines"])
                    self.assertNotIn("16/E/exogenous", row["normalized_contact_timelines"])
                    self.assertEqual(row["manifest_sha256"], self.critical_data["sha256"])
        # Replay the migration in the next evaluator. Ordering must use the
        # original seal digests even though the shards now have active seals.
        self.templates = self.policies.copy()
        selected = self._select(registration=registered, evidence=output)
        self.assertEqual(selected["status"], "LOCKED_SINGLE_WINNER", selected.get("failed_gates"))
        expected = min(ENTRANTS, key=lambda n: result["seal_migration"][n]["old_policy_seal"])
        self.assertEqual(selected["selection_lock"]["winner_name"], expected)
        self.assertEqual(selected["selection_lock"]["winner_active_policy_seal"],
                         result["seal_migration"][expected]["new_policy_seal"])

    def test_r3_w17_parallel_archive_matches_serial_and_verifies_gitless_proof(self):
        with patch.object(sys, "path", [str(Path(matrix.__file__).parent), *sys.path]):
            import readjudicate_dev_overlays as replay

        proof = self._w17_historical_checkout(replay)
        self.templates = {name: (run, dict(seal, code_commit=PIN, sources=proof["old_sources"]), files)
                          for name, (run, seal, files) in self.policies.items()}
        self.assertEqual(replay.DEFAULT_WORKERS, min(4, replay.os.cpu_count() or 1))
        proof_file = loop._write(self.folder / "execution-proof.json", proof)
        common = ["--dev-crit-manifest", str(self.critical_manifest), "--discover-manifest", str(self.manifest),
                  "--crit-exclude-roots", "16-19,52-55,72-75", "--execution-equivalence-json", str(proof_file)]
        for stage, prefix, data in (("dev_criticality", "crit", self.critical_data),
                                    ("discover", "discover", self.dev_data)):
            refs, candidates = self._shards(stage, manifest=data, mode="legacy_retry")
            folder = self.folder / stage / "split"
            folder.mkdir()
            lines = refs[0].read_text().splitlines(keepends=True)
            for arm in REFERENCES:
                with gzip.open(folder / f"{arm}.jsonl.gz", "wt") as stream:
                    stream.writelines(line for line in lines if json.loads(line)["name"] == arm)
            common.extend([f"--{prefix}-ref-dir", str(folder)])
            for name, paths in candidates.items():
                common.extend([f"--{prefix}-candidate", f"{name}={paths[0]}"])
        for name, (tree, support) in self.artifacts.items():
            common.extend(["--tree-support", f"{name}={tree}:{support}"])
        with (_fixture_authority(_registration(self.templates)),
              patch.object(overlay, "_git", side_effect=AssertionError("Git used on remote worker"))):
            outputs = []
            for workers in (1, 4):
                output = self.folder / f"parallel-{workers}.json"
                self.assertEqual(replay.main([*common, "--workers", str(workers), "--out-json", str(output)]), 0)
                outputs.append(output.read_bytes())
            self.assertEqual(*outputs)
            attempts = json.loads(outputs[0])["all_attempt_records"]
            self.assertEqual(len(attempts), 3168 + 12)
            self.assertEqual(sum(a.get("legacy_retry_schema", False) for a in attempts), 12)
            for field in ("new_sources", "old_sources", "runtime_dependency_digest", "changed_source_files"):
                forged = deepcopy(proof)
                if field.endswith("_sources"):
                    forged[field]["run_carla_dev12_matrix.py"] = "a"*64
                else:
                    forged[field] = [] if field == "changed_source_files" else "a"*64
                proof_file.write_text(json.dumps(forged))
                output = self.folder / f"forged-{field}.json"
                with self.subTest(field=field):
                    self.assertEqual(replay.main([*common, "--workers", "2", "--out-json", str(output)]), 1)
                    rejected = json.loads(output.read_text())
                    self.assertEqual(rejected["status"], "STOP_INVALID_PANEL")
                    self.assertEqual(rejected["all_attempt_records"], [])

    def _certification_inputs(self):
        selected = self._select()
        confirmed = self._confirm(selected["selection_lock"], self.winner)
        self.assertEqual(confirmed["status"], "PASSED_OVERLAY_CONFIRMATION")
        manifest = self.cert_manifest
        data = cohort.load_cert_cohort_manifest(manifest)
        folder = self.folder / self._testMethodName
        folder.mkdir()
        registration = loop._write(folder / "registration.json", self.registration)
        confirmation = loop._write(folder / "confirmed.json", confirmed)
        lock_file = loop._write(folder / "cert_selection_lock.json", selected["selection_lock"])
        excluded = loop._write(folder / "excluded.json", ["external-dev-family"])
        tree, support = self.artifacts[self.winner]
        flags = {
            "--partition": "certification", "--manifest-cert-cohort": str(manifest),
            "--discover-manifest": str(self.manifest), "--dev-criticality-manifest": str(self.critical_manifest),
            "--dual-dev-evidence-json": str(self.dev_receipt),
            "--require-cert-manifest-sha256": data["canonical_sha256"],
            "--require-cert-file-sha256": data["file_sha256"],
            "--require-cert-canonical-sha256": data["canonical_sha256"],
            "--require-sampling-frame-digest": data["sampling_frame_digest"],
            "--excluded-dev-v2-sha256": data["excluded_dev_v2_sha256"],
            "--excluded-dev-crit-v1-sha256": data["excluded_dev_crit_v1_sha256"],
            "--excluded-family-uids-json": str(excluded), "--registration-json": str(registration),
            "--selection-lock-json": str(lock_file),
            "--expected-selection-lock-digest": selected["selection_lock"]["selection_lock_digest"],
            "--confirmation-report-json": str(confirmation),
            "--tree-json": str(tree), "--leaf-support-json": str(support), "--cert-allocation": "joint_95",
        }
        return selected, confirmed, data, flags

    def test_r4_p0_07_certification_requires_confirmation_and_full_exclusions_before_dispatch(self):
        selected, confirmed, data, flags = self._certification_inputs()
        lock = selected["selection_lock"]
        with self.assertRaisesRegex(ValueError, "confirmation-report-json"):
            matrix._preflight_seals([], "certification", data["file_sha256"], registration=self.registration,
                                    selection_lock=lock, expected_lock_digest=lock["selection_lock_digest"],
                                    dual_dev_evidence_json=self.dev_receipt)
        output = self.folder / "no-cert-dispatch.jsonl"
        common = ["--arms", "HEGEL_TREE", "--library-version", "v3", "--out-jsonl", str(output)]

        def args(options):
            return [*common, "--incremental-overlay", *(v for pair in options.items() for v in pair)]

        broken = deepcopy(confirmed)
        broken["direct_pair_couplings"]["unopened_confirmation"]["native_to_candidate"]["diverged"] = 0
        invalid = loop._write(self.folder / "invalid-confirmation.json", broken)
        with (patch.object(matrix, "_connect", side_effect=AssertionError("premature dispatch")) as connect,
              contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(matrix.main(["--preflight-only", *args(flags)]), 0)
            for mode in ([], ["--preflight-only"]):
                for missing in ("--confirmation-report-json", "--require-sampling-frame-digest",
                                "--require-cert-file-sha256", "--require-cert-canonical-sha256",
                                "--excluded-dev-v2-sha256", "--excluded-dev-crit-v1-sha256",
                                "--excluded-family-uids-json", "--dev-criticality-manifest"):
                    incomplete = {k: v for k, v in flags.items() if k != missing}
                    with self.subTest(missing=missing, mode=mode), self.assertRaises(ValueError):
                        matrix.main([*mode, *args(incomplete)])
                bypass = [v for v in args(flags) if v != "--incremental-overlay"]
                with self.assertRaises((ValueError, SystemExit)):
                    matrix.main([*mode, *bypass])
                with self.assertRaisesRegex(ValueError, "native direct-edge"):
                    matrix.main([*mode, *args({**flags, "--confirmation-report-json": str(invalid)})])
            connect.assert_not_called()
            self.assertFalse(output.exists())

    def test_r4_p0_14_matrix_checks_physical_exclusion_before_loading_certification_shards(self):
        data = json.loads(self.cert_manifest.read_bytes())
        target = data["corridors"][0]
        source = next(row for row in self.dev_data["corridors"]
                      if row["partition"] == "discover" and row["town"] == target["town"])
        self.assertNotEqual(source["family_uid"], target["family_uid"])
        self.assertNotEqual(source["corridor_uid"], target["corridor_uid"])
        target.update(route=source["route"], upstream_extension=source["upstream_extension"])
        manifest = loop._write(self.folder / "reused-corridor.json", fx._seal_synthetic(data))
        file_pin = sha256(manifest.read_bytes()).hexdigest()
        pins = dict(self.pins, certification=file_pin)
        registration = _locked(self.registration, pins)
        excluded = loop._write(self.folder / "physical-exclusions.json", ["external-dev-family"])
        with (patch.object(matrix, "_load_panels", side_effect=AssertionError("opened certification rows")),
              self.assertRaisesRegex(ValueError, "physical corridor separation")):
            matrix.aggregate_jsonl(
                [], expected_manifest=manifest, partition="certification", incremental_overlay=True,
                registration_json=registration, selection_lock_json="unread", confirmation_report_json="unread",
                require_cert_file_sha256=file_pin, require_cert_canonical_sha256=data["sha256"],
                require_sampling_frame_digest=data["sampling_frame_digest"], excluded_family_uids_json=excluded,
                excluded_dev_v2_sha256=pins["selection"], excluded_dev_crit_v1_sha256=pins["dev_criticality"],
                discover_manifest=self.manifest, dev_criticality_manifest=self.critical_manifest)
        self.assertEqual(self.reads, [])

    def test_w18_synthetic_120x4x5_integrated_cli_to_release_round_trip(self):
        selected, confirmed, data, flags = self._certification_inputs()
        manifest = self.cert_manifest
        refs, candidates = self._shards("certification", manifest=data, names=[self.winner], mode="certification")
        summary = self.folder / "summary.json"
        paths = refs + candidates[self.winner]
        flags["--summary-json"] = str(summary)
        options = ["--incremental-overlay", *(x for kv in flags.items() for x in kv)]
        with (patch.object(matrix, "_conflict_groups", side_effect=AssertionError("ranked sealed rows")),
              patch.object(matrix, "_connect", side_effect=AssertionError("CARLA used in aggregation")),
              contextlib.redirect_stdout(io.StringIO())):
            altered = loop._write(self.folder / "substituted-exclusions.json", ["other-family"])
            bad = list(options)
            bad[bad.index("--excluded-family-uids-json") + 1] = str(altered)
            with self.assertRaisesRegex(ValueError, "unregistered external DEV exclusion list"):
                matrix.main(["--aggregate-only", "--in-jsonl", *map(str, paths), *bad])
            self.assertFalse(summary.exists())
            stub = loop._write(self.folder / "stub.json", dict(status="PASSED_OVERLAY_CONFIRMATION",
                               winner_active_policy_seal=confirmed["winner_active_policy_seal"]))
            bad = list(options)
            bad[bad.index("--confirmation-report-json") + 1] = str(stub)
            with self.assertRaisesRegex(ValueError, "incomplete Confirmation"):
                matrix.main(["--aggregate-only", "--in-jsonl", *map(str, paths), *bad])
            self.assertFalse(summary.exists())
            self.assertEqual(matrix.main(["--aggregate-only", "--in-jsonl", *map(str, paths), *options]), 0)
            # The legacy matrix route must suppress discovery on every sealed
            # partition too. One completed B0 row is sufficient to exercise it.
            for stage, design, design_path in (("selection", self.dev_data, self.manifest),
                    ("unopened_confirmation", self.dev_data, self.manifest),
                    ("replication_sealed", self.critical_data, self.critical_manifest),
                    ("certification", data, manifest)):
                self.roots[stage] = matrix._partition_roots(design, stage)
                index = self.folder / f"{stage}_single.jsonl"
                index.write_text(matrix.encode_msg(dict(partition=stage, name="B0", i=0, regime="E",
                                                        mode="ordinary")))
                if stage == "selection":
                    with self.assertRaisesRegex(ValueError, "Selection-16"):
                        matrix.aggregate_jsonl([index], expected_manifest=design_path, partition=stage)
                    continue
                legacy = matrix.aggregate_jsonl(
                    [index], expected_manifest=design_path, partition=stage, allow_sealed_replication=True,
                    require_cert_manifest_sha256=data["canonical_sha256"] if stage == "certification" else None)
                self.assertEqual(legacy["conflicts"], [])
        result = json.loads(summary.read_text())
        self.assertEqual(result["direct_edge_count"], 9600)
        self.assertFalse(result["failed_runs"])
        self.assertEqual(len(result["all_attempt_records"]), 9602)
        self.assertEqual({r["status"] for r in result["prior_contact_attempts"]}, {"FAIL", "DISCARDED"})
        self.assertTrue(all(r["prior_contact"] for r in result["prior_contact_attempts"]))
        self.assertTrue(result["normalized_contact_timelines"] and result["full_horizon_burden"])
        self.assertEqual(result["cert_file_sha256"], data["file_sha256"])
        self.assertEqual(result["cert_canonical_sha256"], data["canonical_sha256"])
        self.assertEqual(result["sampling_frame_digest"], data["sampling_frame_digest"])
        self.assertEqual(result["cert_confidences"], cert.JOINT_95_CERT_ALLOCATION)
        self.assertEqual(result["conflicts"], [])
        payload = result["incremental_certification"]
        verdict = cert.IncrementalOverlayCertificationVerdict.from_dict(payload)
        self.assertTrue(verdict.approved, verdict.failed_gates)
        self.assertEqual(verdict.policy_digest, confirmed["winner_active_policy_seal"])
        self.assertEqual(verdict.regime_reports["E"].n_roots, 120)
        self.assertEqual(len(verdict.regime_reports["E"].newly_protected), 120)
        self.assertTrue(verdict.native_harm_atoms)
        self.assertEqual(verdict.native_harm_atoms, verdict.m_native_harm_atoms)
        self.assertTrue(verdict.retention_report.incremental_B_pass)
        self.assertFalse(verdict.retention_report.strict_A_pass)
        self.assertEqual(verdict.retention_report.pooled_ratio, 25/31)
        self.assertEqual(verdict.retention_report.to_dict(), result["retention_report"])
        self.assertEqual(payload, json.loads(json.dumps(verdict.to_dict(), allow_nan=False, sort_keys=True)))
        self.assertEqual(result["release"]["status"], "CERTIFIED_WITHIN_SCOPE", result["release"])

        def release(certificate=verdict, report=confirmed, **changes):
            kwargs = dict(registration=self.registration, burden_report=dict(c_n=.05, c_r=.05),
                          expected_lock_digest=selected["selection_lock"]["selection_lock_digest"],
                          legality_ok=True, support_ok=True)
            kwargs.update(changes)
            return screen.evaluate_incremental_overlay_release(report, certificate, **kwargs)

        self.assertEqual(release()["status"], "CERTIFIED_WITHIN_SCOPE")
        with self.assertRaisesRegex(ValueError, "independent expected_lock_digest is required"):
            release(expected_lock_digest=None)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            release(expected_lock_digest="bad")
        pinned = dict(self.registration, selection_lock_digest=selected["selection_lock"]["selection_lock_digest"])
        self.assertEqual(release(registration=pinned, expected_lock_digest=None)["status"], "CERTIFIED_WITHIN_SCOPE")
        # P0-10: evaluate every mandatory Confirmation claim again at release.
        stub = dict(status="PASSED_OVERLAY_CONFIRMATION", winner_active_policy_seal=verdict.policy_digest)
        self.assertEqual(release(report=stub)["status"], "REJECTED")
        for field in ("status", "protocol_digest", "registration_digest", "selection_lock", "winner_name",
                      "winner_active_policy_seal", "panel_complete", "support_ok", "legality_ok", "missing_pairs",
                      "uncoupled_pairs", "c_n", "c_r", "delta_e_vs_emg", "incremental_harm_atoms",
                      "extra_native_harm_atoms", "confirmation_cells", "expected_edges", "retention_report",
                      "direct_pair_couplings", "net_verified_ER", "delta_er_vs_emg", "native_harm_atoms",
                      "m_native_harm_atoms"):
            with self.subTest(removed=field):
                self.assertEqual(release(report={k: v for k, v in confirmed.items() if k != field})["status"], "REJECTED")
        for change in (dict(panel_complete=False), dict(support_ok=False), dict(legality_ok=False),
                       dict(protocol_digest="0"*64), dict(confirmation_cells=239), dict(expected_edges=959),
                       dict(retention_report=dict(confirmed["retention_report"], incremental_B_pass=False)),
                       dict(c_n=.10), dict(c_r=.10), dict(delta_e_vs_emg=0), dict(missing_pairs=1),
                       dict(uncoupled_pairs=1), dict(incremental_harm_atoms=[{}]), dict(extra_native_harm_atoms=[{}])):
            with self.subTest(contradiction=change):
                self.assertEqual(release(report=dict(confirmed, **change))["status"], "REJECTED")

        # P0-11/12: validate typed objects as strictly as the serialized transport.
        expected_map = cert.assignment_map_digest(cohort.build_cert_expected_assignment_map(data))
        for name, broken in CertificationTests.contradictory_verdicts(verdict):
            with self.subTest(statistic=name):
                self.assertEqual(release(certificate=broken, expected_assignment_map_digest=expected_map)["status"],
                                 "REJECTED")
        for change in (dict(delta_er_vs_emg=None), dict(delta_er_vs_emg=float("inf")),
                       dict(delta_er_vs_emg=float("nan")), dict(net_verified_ER=-1000),
                       dict(net_verified_ER=confirmed["net_verified_ER"] - 1),
                       dict(burden_report=dict(c_n=.99, c_r=.99)), dict(burden_report=dict(c_n=.04, c_r=.04)),
                       dict(native_harm_atoms=payload["native_harm_atoms"], extra_native_harm_atoms=[])):
            with self.subTest(contradictory_confirmation=change):
                self.assertEqual(release(report=dict(confirmed, **change), expected_assignment_map_digest=expected_map)
                                 ["status"], "REJECTED")
        edges = confirmed["direct_pair_couplings"]["unopened_confirmation"]
        for edge, field in (("native_to_b5", "pooled_denominator"), ("native_to_candidate", "pooled_numerator")):
            minimum = confirmed["retention_report"][field]
            self.assertEqual(minimum, 96)
            for count in (0, minimum - 1, minimum):
                forged = deepcopy(edges)
                forged[edge]["diverged"] = count
                altered = dict(confirmed, direct_pair_couplings=dict(unopened_confirmation=forged))
                with self.subTest(edge=edge, diverged=count):
                    result = release(report=altered, expected_assignment_map_digest=expected_map)
                    self.assertEqual(result["status"], "REJECTED" if count < minimum else "CERTIFIED_WITHIN_SCOPE")
        for count in (0, confirmed["net_verified_E"] + confirmed["net_verified_ER"] - 1, 241, True):
            forged = deepcopy(edges)
            forged["emergency_to_candidate"]["diverged"] = count
            altered = dict(confirmed, direct_pair_couplings=dict(unopened_confirmation=forged))
            with self.subTest(diverged=count):
                self.assertEqual(release(report=altered, expected_assignment_map_digest=expected_map)["status"],
                                 "REJECTED")
        negative = dict(confirmed, net_verified_ER=-1, delta_er_vs_emg=-1/48, incremental_harm_atoms=[])
        self.assertEqual(release(report=negative, expected_assignment_map_digest=expected_map)["status"], "REJECTED")
        assignment = cohort.build_cert_expected_assignment_map(data)
        self.assertEqual(release(expected_assignment_map=assignment)["status"], "CERTIFIED_WITHIN_SCOPE")
        for invalid in ("0/E", "0/E/native", "480/E/exogenous"):
            e = verdict.regime_reports["E"]
            wins = (e.newly_protected - {"119/E/exogenous"}) | {invalid}
            altered = replace(verdict, regime_reports=dict(verdict.regime_reports, E=replace(e, newly_protected=wins)))
            with self.subTest(unassigned=invalid):
                self.assertEqual(release(certificate=altered, expected_assignment_map=assignment,
                                         expected_assignment_map_digest=expected_map)["status"], "REJECTED")
        for name in edges:
            for change in (None, dict(expected=239), dict(coupled=239), dict(missing=["0/E"]),
                           dict(uncoupled={"0/E": {}})):
                forged = deepcopy(edges)
                if change is None:
                    del forged[name]
                else:
                    forged[name].update(change)
                altered = dict(confirmed, direct_pair_couplings=dict(unopened_confirmation=forged))
                with self.subTest(edge=name, change=change):
                    self.assertEqual(release(report=altered, expected_assignment_map_digest=expected_map)["status"],
                                     "REJECTED")
        self.assertEqual(release(expected_assignment_map_digest=expected_map)["status"], "CERTIFIED_WITHIN_SCOPE")
        self.assertEqual(release(expected_assignment_map_digest="a"*64)["status"], "REJECTED")
        tampered_e = replace(verdict.regime_reports["E"], newly_protected=())
        for change in (dict(regime_reports=dict(verdict.regime_reports, E=tampered_e)),
                       dict(exposure_bound=replace(verdict.exposure_bound, n_total=1)), dict(b5_retention=0.),
                       dict(assignment_map_digest="f"*64), dict(assignment_map_verified=False),
                       dict(four_edges_verified=False), dict(causal_clocks_verified=False)):
            with self.subTest(tampered=list(change)):
                self.assertEqual(release(certificate=replace(verdict, **change))["status"], "REJECTED")
        for override in (dict(certificate=object()), dict(legality_ok=False), dict(support_ok=False),
                         dict(certificate=replace(verdict, approved=False)),
                         dict(certificate=replace(verdict, failed_gates=("E:superiority",))),
                         dict(certificate=replace(verdict, protocol_digest="a"*64)),
                         dict(certificate=replace(verdict, harm_confidence=.99)),
                         dict(certificate=replace(verdict, retention_report=None)),
                         dict(report=dict(confirmed, status="REJECTED")),
                         dict(report=dict(confirmed, winner_active_policy_seal="a"*64)),
                         dict(burden_report=dict(c_n=.05, c_r=.05001)),
                         dict(certificate=replace(verdict, incremental_harm_atoms=verdict.native_harm_atoms)),
                         dict(certificate=replace(verdict, m_native_harm_atoms=frozenset())),
                         dict(certificate=replace(verdict, exposure_bound=replace(
                             verdict.exposure_bound, conditional_harm_unknown=True))),
                         dict(certificate=replace(verdict, exposure_bound=replace(
                             verdict.exposure_bound, n_coupling_failures=1)))):
            rejected = release(**override)
            self.assertEqual(rejected["status"], "REJECTED")
            self.assertTrue(rejected["failed_gates"])

        # Exercise the actual 3.8 collector dispatch without running CARLA.
        with (patch.object(matrix, "_run_matrix"), patch.object(matrix.sys, "version_info", (3, 8, 19)),
              patch.object(matrix.subprocess, "run") as worker):
            matrix.main(["--out-jsonl", str(paths[0]), *options])
        worker.assert_called_once()
        command = worker.call_args.args[0]
        self.assertIn("--aggregate-only", command)
        self.assertIn("--incremental-overlay", command)
        for flag, value in flags.items():
            with self.subTest(forwarded=flag):
                self.assertEqual(command.count(flag), 1)
                self.assertEqual(command[command.index(flag)+1], value)
        with (patch.object(matrix.sys, "version_info", (3, 8, 19)),
              patch.object(matrix.sys, "flags", SimpleNamespace(isolated=1)),
              patch.object(matrix.subprocess, "run") as worker, contextlib.redirect_stderr(io.StringIO())):
            matrix.main(["--aggregate-only", "--in-jsonl", *map(str, paths), *options])
            forwarded = worker.call_args.args[0]
            self.assertIn("--aggregation-worker", forwarded)
            with self.assertRaises(SystemExit):
                matrix.main(forwarded[forwarded.index("--aggregate-only"):])
            worker.assert_called_once()

    def test_r5_sealed_shared_prefix_prepublish_verify_and_disk_uid_enforcement(self):
        """In-memory _verify_shared_prefix accepts pre-publish reused rows while disk shards still require attempt_uid."""
        refs, _ = self._shards("selection", names=[self.winner])
        ref_rows = [r for path in refs for r in matrix.iter_jsonl(path)]
        b0_row = next(r for r in ref_rows if r["arm"] == "B0" and r["regime"] == "N")
        emg_row = deepcopy(next(
            r for r in ref_rows
            if r["arm"] == "B0_emg" and r["root_id"] == b0_row["root_id"] and r["regime"] == "N"
        ))
        emg_row.pop("attempt_uid", None)
        emg_row["run"].pop("attempt_uid", None)
        emg_row["run"]["timeline"] = deepcopy(b0_row["run"]["timeline"])
        for tick, ref_tick in zip(emg_row["run"]["decisions"], b0_row["run"]["decisions"]):
            tick["frame"] = ref_tick["frame"]
            tick["applied_frame"] = ref_tick["applied_frame"]
            tick["observation"] = deepcopy(ref_tick["observation"])
            tick["receipt"]["u_applied"] = deepcopy(ref_tick["receipt"]["u_applied"])
        emg_row["run"]["physx_t0_retries"] = 0
        emg_row["run"].pop("discarded_retry_attempts", None)
        emg_row["run"]["shared_prefix_execution"] = dict(
            schema="shared-prefix-reuse/1", reference_arm="B0",
            reference_seal_digest=matrix.make_packet_digest(b0_row["seal"]),
            verified_ticks=len(emg_row["run"]["decisions"]),
            first_divergence_tick=None, carla_rollout_reused=True,
        )
        from hegel_contingency.contracts import Command
        # 1. Pre-publish in-memory verification accepts emg_row without attempt_uid (assigned in finally:).
        with patch.object(matrix, "_trace", side_effect=lambda decs, *a, **kw: [
                SimpleNamespace(observation=d["observation"], receipt=SimpleNamespace(
                    u_applied=Command(**d["receipt"]["u_applied"])))
                for d in decs]), \
                patch.object(matrix, "_verify_ref_trajectory"):
            matrix._verify_shared_prefix([b0_row, emg_row], False, False,
                                         ref_arm="B0", cand_arm="B0_emg")
            # Missing attempt_uid on ref_row (path[0]) must STILL fail closed!
            bad_ref = deepcopy(b0_row)
            bad_ref.pop("attempt_uid", None)
            with self.assertRaisesRegex(ValueError, "missing or invalid PASS attempt UID"):
                matrix._verify_shared_prefix([bad_ref, emg_row], False, False,
                                             ref_arm="B0", cand_arm="B0_emg")
        # 2. Reading that exact same reused row without attempt_uid from disk MUST STILL fail closed!
        disk_shard = self.folder / "prepublish_disk_leak.jsonl"
        disk_shard.write_text(matrix.encode_msg(emg_row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing or invalid PASS attempt UID"):
            matrix._load_panels([disk_shard])


if __name__ == "__main__":
    unittest.main()
