"""Turn-7 synthetic regressions. No simulator, held-out data or network required."""
import contextlib
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency import cert_cohort_adapter as cohort
from hegel_contingency import certification as cert, dev_criticality_v1 as dev, tree_promotion as promotion
from hegel_contingency.contact_adjudication import (
    ContactProfile, HarmAtom, compare_contact_profiles, extract_contact_profile,
    extract_harm_atoms, extract_normalized_contact_episodes,
)
from hegel_contingency.contracts import Command, Observation, Packet
from hegel_contingency.ipc_protocol import make_packet_digest
from hegel_contingency.receipts import CommandReceipt, EpisodeCouplingOutcome, TickReceipt
from hegel_contingency.seal import PARTS, PolicySeal

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import evaluate_dev_criticality_v1 as critical
    import evaluate_v4_engineering_screen as screen
    import run_carla_dev12_matrix as matrix
    import run_v4_online_hegel_loop as loop

fixtures = matrix.fixtures
DIVERGED = EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", first_divergence_applied_frame=2)
FAILED = EpisodeCouplingOutcome(False, False, None, 2, "observation_mismatch")


def _contact_run(*hits):
    return dict(actors=dict(ego=1, cross=2, rear=3), timeline=dict(observation_start_frame=100),
                decisions=[{}] * 12, collisions=[dict(actor_id=1, other_actor_id=actor, frame=100 + tick)
                                                for tick, actor in hits])


def _profile(*hits):
    return extract_contact_profile(_contact_run(*hits))


def _arm(brakes, *hits, mismatch=None, preventive=None):
    trace = []
    for i, brake in enumerate(brakes):
        ns = i * 50_000_000
        packet = Packet("speed", ns, ns, ("a" if i == mismatch else "b") * 64)
        base, applied = Command(0., 0., 0.), Command(0., 0., float(brake))
        reason = "preventive_braking" if i == preventive else "visible_emergency" if brake else "base"
        receipt = CommandReceipt.create(base, applied, applied, applied, reason, "ACTIVE")
        trace.append(TickReceipt(Observation(ns, (packet,)), receipt, "c" * 64))
    profile = _profile(*hits)
    return dict(trace=trace, safe=not hits, contact_profile=profile, contacts=profile.all_roles,
                family_uid="synthetic", rescue_eligible=bool(hits))


class ContactAndCouplingTests(unittest.TestCase):
    def test_shared_role_onset_and_tolerance(self):
        ref, trial = _profile((3, 2), (8, 3)), _profile((3, 2), (4, 3))
        options = dict(ref_safe=False, cand_safe=False)
        cmp = compare_contact_profiles(ref, trial, **options)
        self.assertEqual(cmp.earlier_role_onsets, (("rear", 8, 4),))
        self.assertTrue(cmp.earlier_secondary and cmp.secondary_regression and cmp.full_horizon_regression)
        self.assertFalse(cmp.primary_regression or cmp.legacy_veto)
        self.assertFalse(compare_contact_profiles(ref, trial, onset_tolerance_ticks=4,
                                                  **options).full_horizon_regression)
        self.assertEqual(extract_harm_atoms("79/E", "f", "E", ref, trial, **options),
                         {HarmAtom("79/E", "f", "E", "rear", "earlier_secondary", 4)})
        earlier = compare_contact_profiles(ref, _profile((1, 2), (2, 3)), **options)
        self.assertTrue(earlier.first_earlier and earlier.earlier_secondary)
        for bad in (-1, True, .5):
            with self.assertRaises(ValueError):
                compare_contact_profiles(ref, trial, onset_tolerance_ticks=bad, **options)

    def test_contact_timelines_and_raw_receipts(self):
        run = _contact_run((8, 2), (2, 2), (2, 2), (3, 2), (9, 3))
        run["collisions"][0]["normal_impulse"] = [3., 4., 0.]
        run["collisions"][1]["impulse_norm"] = 3.
        run["scene_contacts"] = [dict(frame=105, actor_id=3, other_actor_id=2, actor_role="rear")]
        original = deepcopy(run)
        timelines = extract_normalized_contact_episodes(run)
        cross, rear = timelines.ego_episodes
        scene, = timelines.scene_episodes
        self.assertEqual(run, original)
        self.assertEqual((cross.actor_role, cross.other_role, cross.actor_id, cross.other_actor_id),
                         ("ego", "cross", 1, 2))
        self.assertEqual((cross.first_tick, cross.last_tick, cross.occupied_frames, cross.recontact_count,
                          cross.common_followup_ticks), (2, 8, 3, 1, 9))
        self.assertEqual((cross.peak_impulse, cross.accumulated_impulse, cross.missing_impulse), (5., 8., True))
        self.assertEqual((scene.actor_role, scene.other_role, scene.first_tick), ("rear", "cross", 5))
        self.assertIsNone(rear.peak_impulse)
        self.assertIsNone(scene.accumulated_impulse)
        self.assertEqual(extract_normalized_contact_episodes(run, separation_ticks=5)
                         .ego_episodes[0].recontact_count, 0)
        profile = extract_contact_profile(run)
        self.assertEqual(len(profile.raw_events), profile.event_count)
        legacy = profile.to_dict()
        del legacy["raw_events"]
        self.assertEqual(ContactProfile.from_dict(legacy).to_dict(), legacy)
        with self.assertRaises(ValueError):
            ContactProfile.from_dict(dict(profile.to_dict(), event_count=99))

    def test_f10_counts_are_descriptive_and_divergence_is_direct(self):
        base = _arm([0]*9, (4, 2))
        emergency = _arm([0] + [1]*8, (4, 2))
        trial = _arm([0, 1, 0] + [1]*6, (4, 2), (7, 2), mismatch=2)
        native = matrix._couple(base, trial.copy())
        direct = matrix._couple(emergency, trial.copy())
        self.assertEqual(native, replace(DIVERGED, first_divergence_applied_frame=2))
        self.assertEqual(direct, FAILED)
        self.assertTrue(loop._same_contact_semantics(emergency, trial))
        result, audit = loop._reconcile_post_emergency_physx_drift(
            base, emergency, trial, native, direct, regime="E_R")
        self.assertEqual(result, replace(FAILED, reason="POST_EMERGENCY_OUTCOME_EQUIVALENT"))
        self.assertFalse(audit["grants_admission_or_certification_authority"])
        self.assertEqual((audit["ref_contacts"]["event_count"], audit["trial_contacts"]["event_count"]), (1, 2))
        panel = {"B0": base, "B0_emg": emergency, loop.ARM: trial}
        key = "0", "E_R", "exogenous"
        with self.assertRaisesRegex(ValueError, "uncoupled B0_emg vs candidate"):
            screen._vs_emergency({key: panel}, staged=True)
        prevention = _arm([0, 1, .3] + [1]*6, (4, 2), preventive=2)
        self.assertEqual(matrix._couple(emergency, prevention.copy()),
                         replace(DIVERGED, first_divergence_tick=2, first_divergence_applied_frame=3))
        mismatched = _arm([0, 1, .3] + [1]*6, (4, 2), mismatch=2, preventive=2)
        self.assertEqual(loop._reconcile_post_emergency_physx_drift(
            base, emergency, mismatched, native, FAILED, regime="E_R"), (FAILED, None))

    def test_both_development_partitions_require_direct_emergency_pair(self):
        key = "0", "E", "exogenous"
        for partition in ("discover", "dev_criticality"):
            panel = object.__new__(loop.DiscoverPanel)
            panel.partition = partition
            panel.reference = {key: {"B0": _arm([0, 0, 0])}}
            panel.emergency_reference = {key: {"B0_emg": _arm([0, 1, 1])}}
            trials = {key: {loop.ARM: _arm([0, 1, 0], mismatch=2)}}
            panel._load = Mock(return_value=trials)
            with self.assertRaisesRegex(ValueError, "uncoupled B0_emg"):
                panel._verify_probe(trials)
            outcomes, _, _ = panel.evaluate("trial", None, None, None, replay_shard="synthetic")
            self.assertFalse(outcomes[0].verified)
            self.assertFalse(panel.emergency_coupling[loop._name(key)].coupled_through_divergence)

    def test_no_rescue_without_reference_attestation(self):
        hit, clean = _arm([0], (4, 2)), _arm([1])
        rows = {("0", "E", "exogenous"): {"B0": hit, "B0_emg": hit, "tree": clean}}
        for attestation in (None, [], {}, {"B0": True}, {"B0_emg": 1}, {"B0_emg": False}, {"B0_emg": True}):
            if attestation is not None:
                clean["diverged_vs_ref"] = attestation
            report = critical._comparison(rows, "tree", "B0_emg")
            self.assertEqual(report["r2_outcome_reversals"], 1)
            self.assertEqual(report["r2_rescues"], int(isinstance(attestation, dict)
                                                       and attestation.get("B0_emg") is True))

    def test_direct_edges_and_missing_cell_accounting(self):
        key = "0", "E", "exogenous"
        panel = {"B0": _arm([0, 0, 0]), "B0_emg": _arm([0, 1, 1]), "B5": _arm([1, 1, 1]),
                 "parent": _arm([0, 1, 1]), loop.ARM: _arm([0, 1, 0], mismatch=2)}
        pairs = screen._direct_pairs({key: panel}, [key, ("1", "E", "exogenous")], set(panel))
        audit = screen._pair_report({"selection": pairs})
        self.assertEqual(set(pairs), {"native_to_emergency", "native_to_candidate", "native_to_b5",
                                      "emergency_to_candidate", "parent_to_candidate"})
        self.assertEqual((audit["missing_pairs"], audit["uncoupled_pairs"]), (5, 2))
        self.assertTrue(all("trace" in row for row in panel.values()))
        self.assertEqual(pairs["emergency_to_candidate"]["0/E/exogenous"], FAILED)
        self.assertEqual(pairs["native_to_candidate"]["0/E/exogenous"],
                         replace(DIVERGED, first_divergence_applied_frame=2))


class CarlaStabilityTests(unittest.TestCase):
    @staticmethod
    def _episode(run):
        e = fixtures.Episode.__new__(fixtures.Episode)
        e.frame, e.run = 100, run
        run.update(origin_m=0., prior_sha256=None)
        point = SimpleNamespace(x=0., y=0., distance=lambda other: 0.)
        transform = SimpleNamespace(location=point, rotation=SimpleNamespace(yaw=0.))
        box = SimpleNamespace(extent=SimpleNamespace(x=2., y=1.), location=point, rotation=transform.rotation)
        e.path = [SimpleNamespace(transform=transform, lane_width=3.5)]
        e.ego = SimpleNamespace(get_transform=lambda: transform, bounding_box=box)
        e.position = lambda actor: (0., 0.)
        return e

    def test_exit_requires_observed_ego_collision(self):
        e = self._episode(dict(collisions=[], timeline=dict(observation_start_frame=90)))
        e.log = Mock()
        e.log.snapshot.return_value = [dict(frame=89)]
        with self.assertRaisesRegex(AssertionError, "ego left sampled route"):
            e.observe()
        self.assertNotIn("post_collision_route_exit", e.run)
        e.log.snapshot.return_value.append(dict(frame=99))
        with self.assertRaises(fixtures.PostCollisionRouteExit):
            e.observe()
        self.assertEqual(e.run["collisions"], [dict(frame=99)])
        self.assertTrue(e.run["post_collision_route_exit"])
        self.assertEqual(e.run["post_collision_route_exit_frame"], e.frame)

    def _spinout_row(self, arrival):
        root = dict(root_id=0, town="Town06", mechanism="lead_hard_brake")
        initial = dict(ego=dict(speed_mps=13., accel_mps2=0.))
        frozen = {(0, "N", "exogenous"): matrix.encode_msg(initial)}

        @contextlib.contextmanager
        def episode(api, client, world, args, root, run, **kw):
            e = self._episode(run)
            e.sensor, e.log = Mock(), fixtures.CollisionLog("synthetic")
            e.scene_sensors, e.scene_logs, e.actors = {}, {}, {}
            e.tm = e.worker = None
            e.log.drain = Mock()

            def deliver():
                if e.frame == 101 and not e.log.events:
                    e.log.events.append(dict(frame=e.frame, other_actor_id=2))

            if arrival == "observe":
                e.log.drain.side_effect = deliver
            elif arrival == "close":
                e.sensor.stop.side_effect = deliver
            elif arrival == "worker":
                e.worker = Mock()
                e.worker.close.side_effect = deliver

            def drive(step, target_velocities):
                e.frame += 1
                run["decisions"].append(dict(observation=step))
                return dict(u_applied=dict(brake=0.))

            e.drive = drive
            try:
                yield e
            finally:
                e.close()
                if e.frame == 101:
                    self.assertGreaterEqual(e.log.drain.call_count, 2)

        def observe(e):
            if e.run["physx_t0_retries"] == 0:
                return dict(ego=dict(initial["ego"], speed_mps=13.1)), {1, 2}
            return (initial, {1, 2}) if e.frame == 100 else e.observe()

        with (TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()),
              patch.object(matrix, "_connect", return_value=(None, None, {})),
              patch.object(matrix, "discover_firewalled_dev12_roots", return_value=[root]),
              patch.object(matrix, "_load_rollout_town"), patch.object(matrix, "_episode", side_effect=episode),
              patch.object(matrix, "_setup", return_value=(SimpleNamespace(id=1), SimpleNamespace(id=2))),
              patch.object(matrix, "_load_t0_reference", return_value=frozen),
              patch.object(matrix, "_corridor_observation", side_effect=observe),
              patch.object(matrix, "MAX_T0_RETRIES", 2)):
            out = Path(tmp) / "synthetic.jsonl"
            matrix.main(["--out-jsonl", str(out), "--arms", "B5", "--regimes", "N", "--roots", "0",
                         "--t0-reference-jsonl", str(Path(tmp) / "initial.jsonl")])
            row, = matrix.iter_jsonl(out)
            return row

    def test_mismatch_retries_then_spinout_is_pass_unsafe_incomplete(self):
        row = self._spinout_row("observe")
        self.assertEqual((row["status"], row["safe"], row["metrics"]["completed"]), ("PASS", False, False))
        self.assertEqual((row["metrics"]["ticks"], row["metrics"]["horizon_seconds"]), (1, .05))
        self.assertEqual(row["run"]["post_collision_route_exit_frame"], 101)
        self.assertEqual(row["run"]["collisions"], [dict(frame=101, other_actor_id=2)])
        receipt, = row["run"]["discarded_retry_attempts"]
        self.assertEqual(receipt["t0_observation_diff"], [dict(key="ego.speed_mps", expected=13., observed=13.1)])

    def test_route_exit_finalized_after_last_collision_callback(self):
        for arrival in ("close", "worker"):
            with self.subTest(arrival=arrival):
                row = self._spinout_row(arrival)
                self.assertEqual((row["status"], row["safe"], row["metrics"]["completed"]), ("PASS", False, False))
                self.assertEqual((row["metrics"]["ticks"], row["metrics"]["horizon_seconds"]), (1, .05))
                self.assertFalse(row["metrics"]["geometric_completed"] or row["metrics"]["timeout"])
                self.assertEqual(row["run"]["collisions"], [dict(frame=101, other_actor_id=2)])
                self.assertEqual(row["run"]["post_collision_route_exit_frame"], 101)
                self.assertNotIn("error", row)
        with self.assertRaisesRegex(AssertionError, "ego left sampled route"):
            self._spinout_row("none")

    def test_settle_drains_cached_overlap_before_retryable_timeout(self):
        for source in ("ego", "rear"):
            with self.subTest(source=source), patch.object(fixtures, "speed", return_value=.2):
                e = self._episode(dict(collisions=[]))
                e.actors, e.tick = {}, Mock()
                e.log = fixtures.CollisionLog("ego")
                rear = fixtures.CollisionLog("rear")
                e.scene_logs = {"rear": rear}
                e.log.drain, rear.drain = Mock(), Mock()
                log = e.log if source == "ego" else rear
                hit = dict(frame=e.frame, other_actor_id=2)
                log.drain.side_effect = lambda: log.events.append(hit)
                with self.assertRaisesRegex(RuntimeError, "pre-observation collision"):
                    e.settle()
                self.assertEqual(log.snapshot(), [hit])
                e.log.drain.assert_called_once()
                rear.drain.assert_called_once()

    def test_settle_grace_and_pre_observation_retry_only(self):
        e = self._episode(dict(collisions=[]))
        e.actors, e.tick, e.spawn = {}, Mock(), Mock()
        with patch.object(fixtures, "speed", side_effect=[.05] * 8 + [.049]):
            e.settle()
        self.assertEqual(e.tick.call_count, 32)
        for speed, ticks in ((.14, 32), (.15, 24)):
            e.tick.reset_mock()
            with patch.object(fixtures, "speed", return_value=speed), self.assertRaises(fixtures.EgoSettleTimeout):
                e.settle()
            self.assertEqual(e.tick.call_count, ticks)
        with patch.object(fixtures, "speed", return_value=.2):
            with self.assertRaises(matrix._PhysXT0Mismatch) as retry:
                matrix._setup(e, dict(mechanism="lead_hard_brake", adjacent_m=3.5), False)
            self.assertIsInstance(retry.exception.__cause__, fixtures.EgoSettleTimeout)
            for run in (dict(collisions=[dict(frame=99)]), dict(timeline=dict(observation_start_frame=0))):
                e.run = run
                with self.assertRaises(AssertionError) as error:
                    e.settle()
                self.assertIs(type(error.exception), AssertionError)

    def test_rpc_timeout_and_retry_environment(self):
        import runpy

        args = SimpleNamespace(host="localhost", port=2000)
        api = Mock()
        client = api.Client.return_value
        client.get_client_version.return_value = client.get_server_version.return_value = "0.9.15"
        client.get_world.side_effect = RuntimeError("stop before world access")
        with patch.dict(os.environ), patch.dict(sys.modules, carla=api), patch.object(sys, "path", sys.path.copy()):
            os.environ.pop("HC_CARLA_RPC_TIMEOUT_S", None)
            os.environ.pop("HC_MAX_T0_RETRIES", None)
            for timeout, retries in ((None, 10), (47., 2)):
                if timeout is not None:
                    os.environ.update(HC_CARLA_RPC_TIMEOUT_S=str(timeout), HC_MAX_T0_RETRIES=str(retries))
                self.assertEqual(runpy.run_path(matrix.__file__)["MAX_T0_RETRIES"], retries)
                with self.assertRaisesRegex(RuntimeError, "stop before world"):
                    fixtures.Harness(api, args, {})
                client.set_timeout.assert_called_with(timeout or 120.)
                matrix._connect(args)
                client.set_timeout.assert_called_with(timeout or 180.)

    def test_stage_defaults_and_illegal_regimes_precede_io(self):
        with patch.object(matrix, "_run_matrix") as collect, contextlib.redirect_stderr(io.StringIO()):
            for stage in matrix.ALLOWED_REGIMES:
                if stage in dev.PARTITIONS:
                    design = ["--manifest-criticality-v1", "fake", "--allow-sealed-replication"]
                elif stage == "certification":
                    design = ["--manifest-cert-cohort", "fake", "--require-cert-manifest-sha256", "a" * 64]
                else:
                    design = ["--manifest-v2", "fake"]
                cli = ["--out-jsonl", "unused", "--partition", stage, *design]
                matrix.main(cli)
                tail = stage in ("certification", "unopened_confirmation")
                self.assertEqual(collect.call_args.args[0].regimes, "E,N,R,E_R,T" if tail else "E,N,R,E_R")
                invalid = cli + ["--regimes", "E,unknown" if tail else "E,T"]
                with self.assertRaises(SystemExit):
                    matrix.main(invalid)
                with self.assertRaises(ValueError):
                    matrix._collect_matrix(matrix._matrix_parser().parse_args(invalid), [])
            for other in ("--manifest-v2", "--manifest-criticality-v1", "--roots-cache"):
                with self.assertRaises(SystemExit):
                    matrix.main(["--partition", "certification", "--manifest-cert-cohort", "fake",
                                 other, "other", "--out-jsonl", "unused"])
            self.assertEqual(collect.call_count, 6)

    def test_delayed_actuation_preserves_measured_feedback_and_trace(self):
        from dataclasses import asdict
        from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer

        profile = dict(dev.STRATA["S0"], actuation_delay_s=.1)
        root = dict(partition="certification", criticality_profile=profile, criticality_stratum="S0",
                    mechanism="lead_hard_brake")
        e = self._episode(dict(decisions=[], collisions=[]))
        server = UnifiedPolicyWorkerServer()
        server.handle(dict(cmd="reset", episode_id="test", mode="contingency", config=dict(arm="B0")))
        e.worker = SimpleNamespace(request=server.handle)
        e.api = SimpleNamespace(VehicleControl=Command)
        launch = e.ego.control = Command(.05, 0., 0.)
        e.ego.get_control = lambda: e.ego.control
        e.position = lambda actor: (78. if e.frame >= 104 else 0., 0.)
        state = dict(speed_mps=10., accel_mps2=0., yaw_rad=0., lateral_offset_m=0., speed_limit_mps=13.,
                     curvature_inv_m=0., red_light_stop_dist_m=None)
        e.observe = lambda: (fixtures.make_step((e.frame - 100) * 50000000, state, [], [], [], [[10., 0.]], []),
                             {1, 2})

        def tick(batch, targets):
            e.ego.control = batch[0][1]
            e.frame += 1

        e.tick = tick
        with patch.object(matrix, "_setup", return_value=(SimpleNamespace(id=1), SimpleNamespace(id=2))):
            matrix._rollout(e, root, "N", "exogenous")
        self.assertEqual(e.run["timeline"]["actuation_delay_ticks"], 2)
        receipts = [d["receipt"] for d in e.run["decisions"]]
        self.assertEqual([r["u_applied"] for r in receipts], [asdict(launch)] * 2 +
                         [r["u_selected"] for r in receipts[:2]])
        self.assertEqual(len(matrix._trace(e.run["decisions"], "B0")), 4)


class MatrixAggregationTests(unittest.TestCase):
    def test_manifest_free_discover_firewall_precedes_scoring(self):
        rows = [dict(root={}, regime=regime) for regime in ("T", "unknown")]
        for partition in ("selection", "unopened_confirmation", "replication_sealed", "certification"):
            rows.extend((dict(root={}, regime="E", partition=partition),
                         dict(root=dict(partition=partition), regime="N"),
                         dict(root={}, run=dict(partition=partition), regime="R")))
        with (TemporaryDirectory() as tmp, patch.object(matrix, "_trace") as trace,
              patch.object(matrix, "_conflict_groups") as rank, patch.object(matrix, "_paired_outcome") as score):
            summary = Path(tmp) / "summary.json"
            for row in rows:
                with (self.subTest(row=row), patch.object(matrix, "iter_jsonl", return_value=[row]),
                      self.assertRaisesRegex(ValueError, "manifest-free Discover")):
                    matrix.main(["--aggregate-only", "--in-jsonl", "synthetic", "--summary-json", str(summary)])
            trace.assert_not_called()
            score.assert_not_called()
            rank.assert_not_called()
            self.assertFalse(summary.exists())

    def test_certification_allocation_defaults_to_joint_95(self):
        seal = PolicySeal("S", "d"*40, tuple((part, "a"*64) for part in PARTS))
        seals = dict.fromkeys(("B0", "B5", "G6"), seal)
        data = _synthetic_cohort()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            manifest, summary = Path(tmp) / "synthetic.json", Path(tmp) / "summary.json"
            manifest.write_text(json.dumps(data))
            args = ["--aggregate-only", "--partition", "certification", "--manifest-cert-cohort", str(manifest),
                    "--require-cert-manifest-sha256", data["sha256"], "--in-jsonl", "synthetic",
                    "--summary-json", str(summary)]
            for wins, flags, allocation, approved in (
                    (108, [], cert.JOINT_95_CERT_ALLOCATION, False),
                    (119, [], cert.JOINT_95_CERT_ALLOCATION, False),
                    (120, [], cert.JOINT_95_CERT_ALLOCATION, True),
                    (108, ["--cert-allocation", "separate_99_95"], cert.SEPARATE_99_95_CERT_ALLOCATION, True)):
                panels = {}
                for i in range(480):
                    for regime in cert.REGIMES:
                        hit = regime == "E" and i < wins
                        base = dict(family_uid=f"f{i//4}", safe=not hit, rescue_eligible=hit,
                                    contact_profile=_profile((4, 2)) if hit else _profile(),
                                    contacts={"lead"} if hit else set())
                        trial = dict(safe=True, contacts=set(), coupling=DIVERGED)
                        panels[str(i), regime, "exogenous"] = dict(B0=base, B5=trial, G6=trial)
                with (self.subTest(wins=wins, flags=flags),
                      patch.object(matrix, "_load_panels", return_value=(panels, seals, {}, []))):
                    matrix.main(args + flags)
                    report = json.loads(summary.read_text())
                    self.assertEqual(report["cert_confidences"], allocation)
                    result = report["arms"]["G6"]["certification"]
                    self.assertIs(result["approved"], approved)
                    self.assertEqual(result["failed_gates"], [] if approved else ["E:superiority"])
                    stats = result["regime_reports"]["E"]
                    self.assertEqual((stats["n_roots"], stats["n_episodes"], stats["candidate_rescues"]),
                                     (120, 480, wins))
                    self.assertAlmostEqual(stats["harm_ucb"], 1 - (1 - allocation["harm_confidence"])**(1/120))
                    if not flags:
                        self.assertEqual(round(100 * stats["harm_ucb"], 4), 4.3192)


def _outcome(episode, regime, *hits, family="family", **fields):
    return promotion.DevEpisodeOutcome(episode, family, regime, not hits,
                                       contact_profile=_profile(*hits), **fields)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        hit = (3, 2)
        self.base = [_outcome("79/E", "E", hit), _outcome("79/E_R", "E_R", hit),
                     _outcome("79/N", "N"), _outcome("79/R", "R")]
        self.emergency = list(self.base)
        self.emergency[1] = _outcome("79/E_R", "E_R", hit, (8, 3))
        self.trial = [_outcome("79/E", "E", diverged=True, diverged_vs_emg=True), self.emergency[1],
                      replace(self.base[2], burden=.05, legal=True), replace(self.base[3], burden=.01, legal=True)]
        self.pairs = {name: {row.episode_id: DIVERGED for row in self.base}
                      for name in ("native_to_emergency", "native_to_candidate", "emergency_to_candidate")}

    def test_inherited_harm_keeps_native_veto_and_overlay_score(self):
        native = promotion.evaluate_dev_promotion(self.base, self.trial, self.base, b5_rescue_ids=(),
                                                 support_ok=True, panel_complete=True,
                                                 b0_emg_outcomes=self.emergency)
        self.assertEqual(native.safety_score(), -math.inf)
        self.assertIn("b0_protected_harm", native.failed_gates)
        overlay = promotion.qualify_standalone_overlay(self.base, self.emergency, self.trial,
                                                        pair_couplings=self.pairs)
        self.assertEqual(overlay.status, promotion.PromotionStatus.QUALIFIED_STANDALONE_OVERLAY)
        self.assertFalse(promotion.has_formal_admission(overlay))
        self.assertFalse(overlay.native_zero_harm_passed)
        self.assertEqual((overlay.native_harm_count, overlay.emg_native_harm_count), (1, 1))
        self.assertFalse(overlay.extra_native_harm_atoms)
        self.assertAlmostEqual(overlay.overlay_score, .44)
        self.assertEqual(overlay.protocol_version, "incremental-overlay-v1")
        self.assertEqual(len(overlay.protocol_digest), 64)
        json.dumps(overlay.to_dict(), allow_nan=False)

    def test_overlay_requires_direct_receipts_and_explicit_nr_legality(self):
        omitted = [replace(row, diverged_vs_emg=None, legal=None) for row in self.trial]
        verdict = promotion.qualify_standalone_overlay(self.base, self.emergency, omitted)
        self.assertEqual(verdict.status, promotion.PromotionStatus.REJECTED)
        self.assertEqual(verdict.overlay_score, -math.inf)
        self.assertEqual(set(verdict.failed_gates), {"legality", "missing_pairs", "delta_e_vs_emg"})
        # Generic verification and divergence flags do not bind the comparator.
        flagged = [replace(row, verified=True, diverged=True, diverged_vs_emg=True) for row in self.trial]
        for options in ({}, dict(pair_couplings={}), dict(pair_couplings=None, missing_pairs=0, uncoupled_pairs=0)):
            with self.subTest(options=options):
                verdict = promotion.qualify_standalone_overlay(self.base, self.emergency, flagged, **options)
                self.assertEqual(verdict.status, promotion.PromotionStatus.REJECTED)
                self.assertEqual(verdict.overlay_score, -math.inf)
                self.assertIn("missing_pairs", verdict.failed_gates)
                self.assertEqual(verdict.missing_pairs, 3 * len(self.base))
                self.assertEqual(verdict.delta_e_vs_emg, 0.)
        for edge in self.pairs:
            with self.subTest(edge=edge):
                pairs = {**self.pairs, edge: None}
                verdict = promotion.qualify_standalone_overlay(
                    self.base, self.emergency, flagged, pair_couplings=pairs)
                self.assertEqual(verdict.missing_pairs, len(self.base))
                self.assertEqual(verdict.overlay_score, -math.inf)
        for missing in ({"N"}, {"R"}, {"N", "R"}):
            with self.subTest(missing=missing):
                trial = [replace(row, legal=None) if row.regime in missing else row for row in self.trial]
                verdict = promotion.qualify_standalone_overlay(
                    self.base, self.emergency, trial, pair_couplings=self.pairs)
                self.assertEqual(verdict.status, promotion.PromotionStatus.REJECTED)
                self.assertEqual(verdict.overlay_score, -math.inf)
                self.assertEqual(verdict.failed_gates, ("legality",))

    def test_atom_identity_prevents_count_substitution(self):
        # Same inherited strike count, different affected episode.
        base = self.base + [_outcome("80/E", "E", (3, 2))]
        emergency = self.emergency + [base[-1]]
        trial = list(self.trial) + [_outcome("80/E", "E", (3, 2), (8, 3))]
        trial[1] = self.base[1]
        pairs = {name: {**rows, "80/E": DIVERGED} for name, rows in self.pairs.items()}
        result = promotion.qualify_standalone_overlay(base, emergency, trial, pair_couplings=pairs)
        self.assertEqual(result.native_harm_count, result.emg_native_harm_count)
        self.assertEqual({a.episode_id for a in result.extra_native_harm_atoms}, {"80/E"})
        self.assertIn("extra_native_harm_atoms", result.failed_gates)
        self.assertEqual(result.overlay_score, -math.inf)
        trial[1] = _outcome("79/E_R", "E_R", (3, 2), (4, 3))
        result = promotion.qualify_standalone_overlay(self.base, self.emergency, trial[:-1], pair_couplings=self.pairs)
        self.assertEqual(result.extra_native_harm_atoms, frozenset())
        self.assertIn("incremental_harm", result.failed_gates)
        self.assertEqual({a.actor_role for a in result.incremental_harm_atoms}, {"rear"})

    def test_each_overlay_veto_and_missing_evidence(self):
        for gate, options in (("support_ok", dict(support_ok=False)), ("incomplete_panel", dict(panel_complete=False)),
                              ("c_n", dict(eps_n=.049)), ("c_r", dict(eps_r=.009)),
                              ("missing_pairs", dict(missing_pairs=1)), ("uncoupled_pairs", dict(uncoupled_pairs=1)),
                              ("b5_native_retention", dict(min_b5_retention=.7))):
            with self.subTest(gate=gate):
                verdict = promotion.qualify_standalone_overlay(
                    self.base, self.emergency, self.trial, pair_couplings=self.pairs, **options)
                self.assertEqual(verdict.failed_gates, (gate,))
                self.assertEqual(verdict.to_dict()["overlay_score"], "-inf")
        for index, change, gate in ((1, dict(contact_profile=None), "missing_contact_clock"),
                                    (2, dict(legal=False), "legality"), (3, dict(verified=False), "incomplete_panel")):
            trial = list(self.trial)
            trial[index] = replace(trial[index], **change)
            result = promotion.qualify_standalone_overlay(self.base, self.emergency, trial, pair_couplings=self.pairs)
            self.assertEqual(result.failed_gates, (gate,))
        for receipt, gate in ((None, "missing_pairs"), (FAILED, "uncoupled_pairs"),
                              (EpisodeCouplingOutcome(True, False, None, None, "no_divergence"), "delta_e_vs_emg")):
            self.pairs["emergency_to_candidate"]["79/E"] = receipt
            result = promotion.qualify_standalone_overlay(self.base, self.emergency, self.trial,
                                                         pair_couplings=self.pairs)
            self.assertIn(gate, result.failed_gates)
            self.assertEqual(result.delta_e_vs_emg, 0.)

    def test_retention_uses_exact_native_denominator(self):
        extra = [_outcome(f"{i}/E", "E", (3, 2), rescue_eligible=i != 1) for i in range(4)]
        base = self.base + extra
        b5 = [_outcome(e.episode_id, e.regime, diverged=True, first_divergence_tick=1,
                       first_divergence_applied_frame=2) for e in base]
        b5[-2] = replace(b5[-2], diverged=False)
        b5[-1] = replace(b5[-1], verified=False)
        trial = [replace(row, first_divergence_tick=1, first_divergence_applied_frame=2)
                 if row.diverged else row for row in self.trial]
        result = promotion.compute_b5_native_retention(base, b5, trial)
        self.assertEqual(result["E"]["denominator_ids"], ["0/E", "79/E"])
        self.assertEqual(result["E"]["retained_ids"], ["79/E"])
        self.assertEqual(result["E"]["rho"], .5)
        self.assertEqual(result["E_R"]["rho"], 0.)
        pairs = dict(self.pairs, native_to_b5={row.episode_id: DIVERGED for row in self.base})
        verdict = promotion.qualify_standalone_overlay(self.base, self.emergency, self.trial,
                                                        b5_outcomes=b5[:4], pair_couplings=pairs,
                                                        min_b5_retention=.7)
        self.assertEqual(verdict.failed_gates, ("b5_native_retention",))
        self.assertEqual(verdict.b5_native_retention["E_R"]["denominator"], 1)

    def test_screen_rejects_unpaired_cells_before_confirmation(self):
        dev_rows = [_outcome(r, r, family="training") for r in loop.REGIMES]
        entry = promotion.evaluate_t0_qualification(dev_rows, dev_rows, support_ok=True, panel_complete=True)
        roots = [dict(root_id=i) for i in range(16)]
        panels = {(str(i), r, "exogenous"): {"B0": _arm([0, 0, 0]), "B0_emg": _arm([0, 1, 1]),
                                            loop.ARM: _arm([0, 1, 1])}
                  for i in range(16) for r in loop.REGIMES}
        panels["0", "E_R", "exogenous"][loop.ARM] = _arm([0, 1, 0], mismatch=2)
        ledger = dict(tree_sha256="tree", leaf_support_sha256="support", b0_seal_digest="B0")
        seals = {k: SimpleNamespace(digest=lambda v=k: v) for k in ("B0", "B0_emg", loop.ARM)}
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=(ledger, entry, loop.ARM)),
              patch.object(matrix, "_partition_roots", return_value=roots),
              patch.object(matrix, "_load_panels", return_value=(panels, seals, {}, [])) as load):
            for missing in (False, True):
                if missing:
                    del panels["1", "E", "exogenous"]
                report = screen.evaluate_locked_confirmation(None, None, None, [1], [2], ["synthetic"])
                self.assertEqual(report["status"], "REJECTED")
                self.assertEqual(report["missing_pairs"], 3 if missing else 0)
                self.assertEqual(report["uncoupled_pairs"], 1)
                self.assertIn("uncoupled_pairs", report["failed_gates"])
                self.assertEqual("missing_pairs" in report["failed_gates"], missing)
                self.assertTrue(load.call_args.kwargs["retain_traces"])
                summary = report["direct_pair_couplings"]["selection"]
                self.assertEqual(summary["emergency_to_candidate"]["uncoupled"]["0/E_R/exogenous"]
                                 ["coupling_failure_tick"], 2)
            self.assertEqual(load.call_count, 2)



class CertificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seal = PolicySeal("S", "d" * 40, tuple((part, "a" * 64) for part in PARTS))
        cls.limits = dict.fromkeys(cert.REGIMES, .05)
        cls.expected_ids = tuple(f"{i}/{regime}" for i in range(120) for regime in cert.REGIMES)
        cls.rows = []
        for i in range(120):
            for regime in cert.REGIMES:
                # M has already rescued every native E_R failure. Candidate
                # retention there must still be computed against native B0.
                key = f"{i}/{regime}", str(i), regime
                failure = regime in ("E", "E_R")
                native = cert.PairedEpisodeOutcome(*key, not failure, True, failure, DIVERGED,
                                                   rescue_eligible=True, ref_first_contact_tick=4)
                emergency = cert.PairedEpisodeOutcome(*key, regime != "E", True, False, DIVERGED,
                                                      rescue_eligible=True, ref_first_contact_tick=4)
                cls.rows.append(cert.DualReferenceEpisodeOutcome(
                    native, emergency, native, failure, frozenset(), frozenset(), frozenset(),
                    f"family-{i}", cls.seal.digest()))

    def test_split_confidences_and_legacy_defaults(self):
        native = [r.native_pair for r in self.rows]

        def certify(**kwargs):
            return cert.certify_composed_policy(self.seal, native, delta_by_regime=self.limits, **kwargs)

        self.assertEqual(certify(confidence=.98, joint_confidence=.91),
                         certify(harm_confidence=.98, efficacy_confidence=.98, exposure_confidence=.91))
        for preset, harm, efficacy, wins in ((cert.JOINT_95_CERT_ALLOCATION, .995, .975, 120),
                                              (cert.SEPARATE_99_95_CERT_ALLOCATION, .99, .95, 108)):
            verdict = certify(**preset)
            self.assertTrue(verdict.approved)
            report = verdict.regime_reports["E"]
            self.assertAlmostEqual(report.harm_ucb, 1 - (1 - harm)**(1/120))
            radius = math.sqrt(-2 * math.log1p(-efficacy) / 120)
            self.assertAlmostEqual(report.delta_lower, 1 - radius)
            self.assertEqual(math.floor(480 * radius) + 1, wins)
            self.assertEqual(verdict.exposure_bound.joint_confidence, .95)
        for field in cert.JOINT_95_CERT_ALLOCATION:
            with self.assertRaises(ValueError):
                certify(**{field: 1.})

    def certify(self, rows, **kwargs):
        kwargs.setdefault("expected_episode_ids", self.expected_ids)
        return cert.certify_incremental_overlay_policy(self.seal, rows, delta_by_regime=self.limits, **kwargs)

    def test_failed_f10_vetoes_native_incremental_and_release(self):
        f10 = replace(FAILED, reason="POST_EMERGENCY_OUTCOME_EQUIVALENT")
        native = [row.native_pair for row in self.rows]
        native[1] = replace(native[1], coupling=f10)
        screen_entry = promotion.EngineeringScreenEntry(
            promotion.PromotionStatus.PASSED_ENGINEERING_SCREEN, self.seal.digest())
        for guarantee in (False, True):
            verdict = cert.certify_composed_policy(
                self.seal, native, delta_by_regime=self.limits, coupling_guaranteed_by_design=guarantee)
            self.assertFalse(verdict.approved)
            self.assertEqual(verdict.failed_gates, ("uncoupled_pairs",))
            self.assertEqual(verdict.exposure_bound.n_coupling_failures, 1)
            # Even a historical verdict that failed to mark this gate is unusable.
            for result in (verdict, replace(verdict, approved=True, failed_gates=())):
                self.assertEqual(promotion.evaluate_release_certification(screen_entry, result),
                                 promotion.PromotionStatus.REJECTED)
        for field in ("native_pair", "emergency_pair", "b5_native_pair"):
            with self.subTest(field=field):
                rows = self.rows.copy()
                rows[1] = replace(rows[1], **{field: replace(getattr(rows[1], field), coupling=f10)})
                for guarantee in (False, True):
                    verdict = self.certify(rows, coupling_guaranteed_by_design=guarantee,
                                           design_proof_token="synthetic" if guarantee else None)
                    self.assertFalse(verdict.approved)
                    self.assertEqual(verdict.failed_gates, ("uncoupled_pairs",))

    def test_incremental_requires_preassigned_complete_episode_panel(self):
        dropped_family = [row for row in self.rows if row.family_uid != "family-0"]
        with self.assertRaisesRegex(ValueError, "expected episode"):
            cert.certify_incremental_overlay_policy(self.seal, dropped_family, delta_by_regime=self.limits)
        for expected in (None, (), self.expected_ids, self.expected_ids + self.expected_ids[:1]):
            with self.subTest(count=expected and len(expected)), self.assertRaisesRegex(ValueError, "expected episode"):
                self.certify(dropped_family, expected_episode_ids=expected)
        with self.assertRaisesRegex(ValueError, "expected episode"):
            self.certify(self.rows, expected_episode_ids=("unknown/E", *self.expected_ids[1:]))
        # Even exact ID coverage cannot compensate for an absent regime in a family.
        incomplete = self.certify(self.rows[1:], expected_episode_ids=self.expected_ids[1:])
        self.assertFalse(incomplete.approved)
        self.assertIn("panel_incomplete", incomplete.failed_gates)

    def test_incremental_gain_and_native_retention_have_distinct_references(self):
        verdict = self.certify(self.rows)
        self.assertTrue(verdict.approved, verdict.failed_gates)
        self.assertEqual(verdict.regime_reports["E"].delta_m, 1.)
        report = verdict.regime_reports["E_R"]
        self.assertEqual((report.delta_m, report.b5_rescues, report.retained_b5_rescues), (0., 120, 120))
        self.assertEqual(verdict.b5_retention, 1.)
        self.assertGreater(verdict.exposure_bound.ucb_coupling_failure, 0.)
        with self.assertRaisesRegex(ValueError, "proof"):
            self.certify(self.rows, coupling_guaranteed_by_design=True)
        proof = self.certify(self.rows, coupling_guaranteed_by_design=True, design_proof_token="synthetic-proof")
        self.assertEqual(proof.exposure_bound.ucb_coupling_failure, 0.)
        dropped = [replace(row, candidate_native_rescue=False) if row.native_pair.regime == "E_R" else row
                   for row in self.rows]
        self.assertEqual(self.certify(dropped).failed_gates, ("b5_retention",))
        self.assertEqual(self.certify(dropped, retention_contract="option_a").failed_gates,
                         ("E_R:b5_retention", "b5_retention"))
        no_gain = [replace(row, emergency_pair=replace(row.emergency_pair, parent_safe=True)) for row in self.rows]
        self.assertIn("E:superiority", self.certify(no_gain).failed_gates)

    def test_dual_atom_containment_and_incremental_harm(self):
        row = self.rows[1]
        self.assertEqual(row.native_pair.regime, "N")
        native = replace(row.native_pair, candidate_safe=False)
        emergency = replace(row.emergency_pair, parent_safe=False, candidate_safe=False)
        hit = HarmAtom("0/N", "family-0", "N", "rear", "secondary_role", 7)
        inherited = replace(row, native_pair=native, emergency_pair=emergency, native_harm_atoms=frozenset({hit}),
                            m_native_harm_atoms=frozenset({hit}))

        def check(changed):
            return self.certify([self.rows[0], changed, *self.rows[2:]])

        self.assertTrue(check(inherited).approved)
        swapped = check(replace(inherited, m_native_harm_atoms=frozenset({replace(hit, actor_role="cross")})))
        self.assertIn("native_harm_containment", swapped.failed_gates)
        self.assertEqual(swapped.extra_native_harm_atoms, {hit})
        self.assertIn("missing_native_harm_atoms", check(replace(inherited, native_harm_atoms=frozenset())).failed_gates)
        harmed = check(replace(inherited, incremental_harm_atoms=frozenset({hit})))
        self.assertIn("N:observed_harm", harmed.failed_gates)
        self.assertEqual(harmed.exposure_bound.n_exposed_harm, 1)

    def test_dual_receipts_require_seal_identity_and_complete_pairs(self):
        row = self.rows[0]
        with self.assertRaisesRegex(ValueError, "policy seal"):
            self.certify([replace(row, policy_seal_digest="b" * 64)])
        with self.assertRaisesRegex(ValueError, "expected episode"):
            self.certify(self.rows[1:])
        with self.assertRaises(ValueError):
            replace(row, b5_native_pair=replace(row.b5_native_pair, episode_id="other"))
        with self.assertRaises(ValueError):
            replace(row, native_pair=replace(row.native_pair, coupling=FAILED))
        historic = EpisodeCouplingOutcome(True, False, None, None, "coupled_through_visible_emergency_post_emg_physx_drift")
        with self.assertRaises(ValueError):
            replace(row, emergency_pair=replace(row.emergency_pair, parent_safe=True, coupling=historic))
        failed = replace(row, emergency_pair=replace(row.emergency_pair, coupling=FAILED))
        result = self.certify([failed, *self.rows[1:]])
        self.assertIn("uncoupled_pairs", result.failed_gates)
        self.assertEqual(result.exposure_bound.n_coupling_failures, 1)


def _seal_synthetic(data):
    data["sha256"] = make_packet_digest({k: v for k, v in data.items() if k != "sha256"})
    return data


def _synthetic_cohort():
    def slot(i):
        stratum = "S" + str(i % 3)
        return dict(family_uid=f"f{i}", corridor_uid=f"corridor-{i}", town="Town06",
                    criticality_stratum=stratum, instances=[
                        dict(mechanism=m, criticality_profile=dict(dev.STRATA[stratum], actuation_delay_s=.1))
                        for m in dev.MECHANISMS])

    return _seal_synthetic(dict(
        schema="cert-cohort-unopened/1", status="UNOPENED", protocol_seed_tag="synthetic",
        sampling_frame_digest="a"*64, excluded_dev_v2_sha256="b"*64, excluded_dev_crit_v1_sha256="c"*64,
        primary_slots=[slot(i) for i in range(120)],
        reserves=[dict(slot(120+i), reserve_order=i+1) for i in range(6)]))


def _synthetic_corridors():
    def samples(i, start, stop):
        n = stop - start
        return dict(route=[[5. * j, 50. * i, 0.] for j in range(start, stop)],
                    rotations=[[0., 0., 0.]] * n, lane_widths=[3.5] * n, road_ids=[i] * n)

    rows = []
    for i in range(131):
        row = dict(samples(i, 0, 26), upstream_extension=samples(i, -12, 0),
                   sign=1, adjacent_m=3.5, emergence_m=3.5, town="Town06",
                   firewall=dict(town="Town06", normalized_town="Town06", min_clearance_m=150.,
                                 official_routes_checked=1, passed=True),
                   family_uid=f"f{i}", corridor_uid=f"corridor-{i}")
        if i < 120:
            stratum = f"S{i % 3}"
            row.update(partition="certification_primary_sealed", selection_rank=i + 1,
                       criticality_stratum=stratum, criticality_profile=dict(dev.STRATA[stratum]))
        else:
            row.update(partition="certification_reserve_sealed", reserve_order=i - 119,
                       criticality_stratum=None, criticality_profile=None)
        rows.append(row)
    data = dict(schema="cert-cohort-unopened/1", status="100_PERCENT_UNOPENED_PROSPECTIVE_ONLY",
                protocol_seed_tag="synthetic", sampling_frame_digest="a"*64,
                excluded_dev_v2_sha256="b"*64, excluded_dev_crit_v1_sha256="c"*64, corridors=rows)
    return _seal_synthetic(data)


def _disjoint_cohort(criticality):
    data = _synthetic_corridors()
    data.update(excluded_dev_v2_sha256=criticality["excluded_manifest_sha256"],
                excluded_dev_crit_v1_sha256=criticality["sha256"])
    for row in data["corridors"]:
        for point in row["upstream_extension"]["route"] + row["route"]:
            point[0] += 500.
    return _seal_synthetic(data)


class CohortTests(unittest.TestCase):
    def test_certification_requires_pin_before_manifest_access(self):
        for mode in (["--out-jsonl", "unused"], ["--aggregate-only", "--in-jsonl", "unused",
                                                 "--summary-json", "unused_summary"]):
            with (self.subTest(mode=mode), patch.object(cohort, "load_cert_cohort_manifest") as load,
                  contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit)):
                matrix.main(["--partition", "certification", "--manifest-cert-cohort", "synthetic", *mode])
            self.assertIn("--require-cert-manifest-sha256", errors.getvalue())
            load.assert_not_called()

    def test_unsealed_or_ineligible_cohorts_rejected(self):
        data = _synthetic_cohort()
        del data["sha256"]
        with self.assertRaisesRegex(ValueError, "sha256"):
            cohort.validate_cert_cohort_manifest(data)
        for key in ("excluded_dev_v2_sha256", "excluded_dev_crit_v1_sha256"):
            for value in (None, "0"*63, "g"*64):
                data = _synthetic_cohort()
                if value is None:
                    del data[key]
                else:
                    data[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        data = _synthetic_cohort()
        data["reserves"].clear()
        with self.assertRaisesRegex(ValueError, "reserves"):
            cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        data = _synthetic_cohort()
        slot = data["primary_slots"][0]
        slot.update(criticality_stratum="S1", instances=deepcopy(data["primary_slots"][1]["instances"]))
        with self.assertRaisesRegex(ValueError, "40 primary"):
            cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        for kind in ("primary_slots", "reserves"):
            for flag in ("pre_inspected_smoke", "reopened_confirmation"):
                data = _synthetic_cohort()
                data[kind][0][flag] = True
                with self.subTest(kind=kind, flag=flag), self.assertRaisesRegex(ValueError, "unopened"):
                    cohort.validate_cert_cohort_manifest(_seal_synthetic(data))

    def test_certification_firewall_and_stratum_on_every_corridor(self):
        data = _synthetic_corridors()
        receipt = dict(official_routes_sha256="d"*64, min_clearance_m=150.)
        data["corridors"][0]["firewall"] = receipt
        cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        for index in (0, 130):
            for field, value in (("firewall", None), ("firewall", {}),
                                 ("firewall", dict(receipt, min_clearance_m=149.99)),
                                 ("firewall", dict(receipt, official_routes_sha256="")),
                                 ("firewall", dict(data["corridors"][1]["firewall"], passed=False)),
                                 ("firewall", dict(data["corridors"][1]["firewall"], official_routes_checked=0)),
                                 ("pre_inspected_smoke", True), ("reopened_confirmation", True)):
                with (self.subTest(index=index, field=field, value=value),
                      patch.dict(data["corridors"][index], {field: value}),
                      self.assertRaisesRegex(ValueError, "firewall|unopened")):
                    cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        data["corridors"][0]["criticality_profile"]["ego_speed_mps"] += .1
        with self.assertRaisesRegex(ValueError, "ego_speed_mps"):
            cohort.validate_cert_cohort_manifest(_seal_synthetic(data))

    def test_byte_pin_exclusions_and_all_480_explicit_profiles(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.json"
            raw = json.dumps(_synthetic_cohort()).encode()
            path.write_bytes(raw)
            pin = sha256(raw).hexdigest()
            manifest = cohort.load_cert_cohort_manifest(
                path, expected_sha256=pin, expected_sampling_frame_digest="a"*64,
                excluded_dev_digests=("b"*64, "c"*64), excluded_family_uids=["other"])
            roots = matrix._partition_roots(manifest, "certification")
            self.assertEqual([r["root_id"] for r in roots], list(range(480)))
            for r in roots:
                self.assertEqual(r["source_manifest_digest"], pin)
                physics = matrix._root_physics(r)
                self.assertEqual(physics["ego_speed_mps"], dev.STRATA[r["criticality_stratum"]]["ego_speed_mps"])
                self.assertEqual(physics["actuation_delay_s"], .1)
            for options in (dict(expected_sampling_frame_digest="d"*64),
                            dict(excluded_dev_digests=("d"*64, "c"*64)), dict(excluded_family_uids=["f0"]),
                            dict(excluded_family_uids=["f120"]),
                            dict(expected_sha256=make_packet_digest(_synthetic_cohort()))):
                with self.assertRaises(ValueError):
                    cohort.load_cert_cohort_manifest(path, **options)
            path.write_bytes(raw + b"\n")
            with patch.object(matrix, "_connect") as connect, self.assertRaisesRegex(ValueError, "sha256"):
                matrix.main(["--partition", "certification", "--manifest-cert-cohort", str(path),
                             "--require-cert-manifest-sha256", pin, "--out-jsonl", str(Path(tmp) / "unused")])
            connect.assert_not_called()

    def test_rejects_incomplete_or_ambiguous_cohort(self):
        for change in (lambda d: d.update(status="OPENED"), lambda d: d.update(schema="dev-criticality/1"),
                       lambda d: d.update(protocol_seed_tag=""), lambda d: d.update(sampling_frame_digest="bad"),
                       lambda d: d["primary_slots"].pop(), lambda d: d["primary_slots"][0]["instances"].pop(),
                       lambda d: d["reserves"].reverse(), lambda d: d["reserves"][0].update(family_uid="f0"),
                       lambda d: d["reserves"][0].update(family_uid="f121")):
            data = _synthetic_cohort()
            change(data)
            with self.assertRaises(ValueError):
                cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        for key in ("ego_speed_mps", "rear_speed_mps", "ped_speed_mps", "cross_speed_mps",
                    "lead_speed_mps", "obs_delay_s", "prehistory_s"):
            data = _synthetic_cohort()
            del data["primary_slots"][0]["instances"][0]["criticality_profile"][key]
            with self.assertRaisesRegex(ValueError, key):
                cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        with self.assertRaises(ValueError):
            matrix._root_physics(dict(partition="certification"))

    def test_required_physics_and_optional_actuation(self):
        profile = dev.STRATA["S1"]
        self.assertEqual(cohort.validate_cert_profile(profile, "S1"), profile)
        for value in (0., .05, .15):
            candidate = dict(profile, actuation_delay_s=value)
            self.assertEqual(cohort.validate_cert_profile(candidate, "S1"), candidate)
        with self.assertRaisesRegex(ValueError, "cut_in_speed_mps"):
            cohort.validate_cert_profile(dict(profile, cut_in_speed_mps=16.), "S1")
        for key in ("obs_delay_s", "prehistory_s", "ego_speed_mps", "rear_speed_mps",
                    "ped_speed_mps", "cross_speed_mps", "lead_speed_mps"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                cohort.validate_cert_profile(dict(profile, **{key: profile[key] + .05}), "S1")
        for key in ("obs_delay_s", "prehistory_s", "actuation_delay_s"):
            for value in (None, True, -.05, .051, math.inf, math.nan, 10**400):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    cohort.validate_cert_profile(dict(profile, **{key: value}), "S1")
        for key in ("ego_speed_mps", "rear_speed_mps", "ped_speed_mps", "cross_speed_mps", "lead_speed_mps"):
            for value in (False, 0., -1., math.inf, math.nan, 10**400):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    cohort.validate_cert_profile(dict(profile, **{key: value}), "S1")

    def test_builder_corridors_cross_all_mechanisms_at_matrix_preflight(self):
        import test_v4_carla_dev29_and_telemetry as v4
        from hegel_contingency.canonical import canonical_digest

        criticality = dev.build_manifest_criticality_v1(
            [v4.corridor(i, samples=42) for i in range(40, 43)], excluded_manifest=v4.design(),
            n_dev=3, n_replication=0, official_xmls=v4.official_xmls())
        data = _disjoint_cohort(criticality)
        raw = json.dumps(data, indent=2).encode()
        with (TemporaryDirectory() as tmp,
              patch.object(matrix, "_check_cert_geometry", wraps=matrix._check_cert_geometry) as check,
              patch.object(matrix, "_preflight_seals") as authorize,
              patch.object(matrix, "_connect", side_effect=RuntimeError("stop before CARLA")) as connect):
            path = Path(tmp) / "synthetic.json"
            path.write_bytes(raw)
            cli = ["--manifest-cert-cohort", str(path), "--partition", "certification",
                   "--require-cert-manifest-sha256", data["sha256"], "--arms", "B0",
                   "--out-jsonl", str(Path(tmp) / "unused.jsonl")]
            with self.assertRaisesRegex(ValueError, "registration"):
                matrix.main(cli)
            connect.assert_not_called()
            authorize.assert_not_called()
            self.assertEqual(check.call_count, 480)
            check.reset_mock()
            excluded = ["external-dev-family"]
            pins = dict(selection=data["excluded_dev_v2_sha256"], dev_criticality=criticality["sha256"],
                        excluded_family_uids=canonical_digest(excluded))
            registration = loop._write(Path(tmp) / "registered.json", dict(
                protocol_version="v2", before_selection=dict(stage_specific_manifest_digests=pins)))
            exclusions = loop._write(Path(tmp) / "excluded.json", excluded)
            critical_path = loop._write(Path(tmp) / "criticality.json", criticality)
            with self.assertRaisesRegex(RuntimeError, "stop before CARLA"):
                matrix.main([*cli, "--registration-json", str(registration), "--selection-lock-json", "lock.json",
                             "--incremental-overlay", "--confirmation-report-json", "confirmation.json",
                             "--dual-dev-evidence-json", "w17.json", "--dev-criticality-manifest", str(critical_path),
                             "--require-cert-file-sha256", sha256(raw).hexdigest(),
                             "--require-cert-canonical-sha256", data["sha256"],
                             "--require-sampling-frame-digest", data["sampling_frame_digest"],
                             "--excluded-dev-digests", pins["selection"], pins["dev_criticality"],
                             "--excluded-family-uids-json", str(exclusions),
                             "--expected-selection-lock-digest", "a"*64])
            authorize.assert_called_once()
            self.assertEqual(authorize.call_args.kwargs["manifest_digest"], sha256(raw).hexdigest())
            connect.assert_called_once()
        roots = [call.args[0] for call in check.call_args_list]
        self.assertEqual([r["root_id"] for r in roots], list(range(480)))
        self.assertEqual([r["mechanism"] for r in roots], list(dev.MECHANISMS) * 120)
        self.assertEqual({r["source_manifest_digest"] for r in roots}, {sha256(raw).hexdigest()})
        for key in ("variant_uid", "twin_uid"):
            self.assertEqual(len({r[key] for r in roots}), 480)
        for i, root in enumerate(roots):
            row = data["corridors"][i // 4]
            self.assertEqual(root["partition"], "certification")
            self.assertEqual(root["family_uid"], row["family_uid"])
            self.assertEqual(root["criticality_profile"], row["criticality_profile"])
            self.assertEqual(matrix._root_physics(root), dict(row["criticality_profile"], is_criticality=True))

    def test_canonical_seal_and_file_pin_are_independent(self):
        data = _synthetic_corridors()
        canonical = data["sha256"]
        raw = json.dumps(data).encode()
        file_pin = sha256(raw).hexdigest()
        self.assertNotEqual(canonical, file_pin)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.json"
            path.write_bytes(raw)
            for pin in (canonical, file_pin):
                design = cohort.load_cert_cohort_manifest(path, expected_sha256=pin, expected_file_sha256=file_pin)
                self.assertEqual((design["canonical_sha256"], design["file_sha256"]), (canonical, file_pin))
                self.assertEqual(cohort.apply_preoutcome_qc_replacements(design, {}), design)
            for options in (dict(expected_file_sha256=canonical), dict(expected_sha256="0"*64)):
                with self.assertRaisesRegex(ValueError, "sha256"):
                    cohort.load_cert_cohort_manifest(path, **options)
            path.write_bytes(raw + b"\n")
            cohort.load_cert_cohort_manifest(path, expected_sha256=canonical)
            with self.assertRaisesRegex(ValueError, "sha256"):
                cohort.load_cert_cohort_manifest(path, expected_sha256=canonical, expected_file_sha256=file_pin)
            data["corridors"][0]["town"] = "Town15"
            raw = json.dumps(data).encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "sha256"):
                cohort.load_cert_cohort_manifest(path, expected_sha256=sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "sha256"):
                cohort.validate_cert_cohort_manifest(data)

    def test_builder_rejects_invalid_assignments_even_with_a_seal(self):
        data = _synthetic_corridors()
        for index, fields in (
                (0, dict(selection_rank=True)), (0, dict(selection_rank=2)), (119, dict(selection_rank=121)),
                (0, dict(partition="certification")), (0, dict(town="")), (0, dict(criticality_profile=None)),
                (0, dict(criticality_stratum="S3")),
                (0, dict(criticality_stratum="S1", criticality_profile=dev.STRATA["S1"])),
                (1, dict(family_uid="f0")), (1, dict(corridor_uid="corridor-0")),
                (120, dict(reserve_order=2)), (120, dict(family_uid="f119")), (120, dict(corridor_uid="corridor-0")),
                (120, dict(criticality_profile=dev.STRATA["S1"])), (120, dict(criticality_stratum="S1")),
                (121, dict(family_uid="f120")), (121, dict(corridor_uid="corridor-120"))):
            with (self.subTest(index=index, fields=fields), patch.dict(data["corridors"][index], fields),
                  self.assertRaises(ValueError)):
                cohort.validate_cert_cohort_manifest(_seal_synthetic(data))
        for key in ("criticality_stratum", "criticality_profile", "reserve_order"):
            reserve = data["corridors"][120]
            with self.subTest(key=key), patch.dict(reserve), self.assertRaisesRegex(ValueError, key):
                del reserve[key]
                cohort.validate_cert_cohort_manifest(_seal_synthetic(data))

    def test_unassigned_reserves_inherit_only_after_physical_qc(self):
        data = _synthetic_corridors()
        # A slot-specific optional delay must survive inheritance as well.
        del data["sha256"]
        data["corridors"][2]["criticality_profile"]["actuation_delay_s"] = .1
        data["corridors"][2], data["corridors"][9] = data["corridors"][9], data["corridors"][2]
        data["sha256"] = make_packet_digest(data)
        design = cohort.validate_cert_cohort_manifest(data)
        self.assertEqual(len(design["corridors"]), 120)
        for reserve in design["reserves"]:
            self.assertIsNone(reserve["criticality_stratum"])
            self.assertIsNone(reserve["criticality_profile"])
            self.assertNotIn("instances", reserve)
        failures = {"f9": "floor_drop", "f121": "spawn_blocked", "f4": "visibility_invalid", "f2": "floor_drop"}
        corrected = cohort.apply_preoutcome_qc_replacements(design, failures)
        self.assertEqual(corrected, cohort.apply_preoutcome_qc_replacements(data, dict(reversed(failures.items()))))
        self.assertEqual([(r["slot_index"], r["reserve_order"]) for r in corrected["qc_replacements"]],
                         [(2, 1), (4, 3), (9, 4)])
        self.assertEqual([r["reserve_order"] for r in corrected["reserves"]], list(range(5, 12)))
        self.assertEqual(Counter(r["criticality_stratum"] for r in corrected["corridors"]),
                         {"S0": 40, "S1": 40, "S2": 40})
        roots = matrix._partition_roots(corrected, "certification")
        self.assertEqual([r["root_id"] for r in roots], list(range(480)))
        for i, uid in ((2, "f120"), (4, "f122"), (9, "f123")):
            old = design["primary_slots"][i]
            slot = corrected["primary_slots"][i]
            self.assertEqual(slot["selection_rank"], i + 1)
            self.assertEqual(slot["criticality_profile"], old["criticality_profile"])
            for j, mechanism in enumerate(dev.MECHANISMS):
                root = roots[4*i+j]
                self.assertEqual((root["family_uid"], root["mechanism"]), (uid, mechanism))
                self.assertEqual(root["criticality_stratum"], old["criticality_stratum"])
                self.assertEqual(root["criticality_profile"], old["criticality_profile"])
                for key in ("variant_uid", "twin_uid"):
                    self.assertNotEqual(root[key], old["instances"][j][key])
        self.assertIsNone(design["reserves"][0]["criticality_stratum"])
        with self.assertRaisesRegex(ValueError, "reserve_exhausted"):
            cohort.apply_preoutcome_qc_replacements(design, {f"f{i}": "floor_drop" for i in range(12)})
        corrected["primary_slots"][2]["criticality_profile"]["obs_delay_s"] = 0.
        with self.assertRaisesRegex(ValueError, "assignment"):
            cohort.apply_preoutcome_qc_replacements(corrected, {})

    def test_mixed_reserves_skip_ineligible_strata_and_consume_each_failure_once(self):
        data = _synthetic_corridors()
        data["corridors"][120].update(criticality_stratum="S1", criticality_profile=dict(dev.STRATA["S1"]))
        failures = {"f4": "floor_drop", "f0": "map_load_invalid", "f2": "geometry_invalid"}
        corrected = cohort.apply_preoutcome_qc_replacements(_seal_synthetic(data), failures)
        self.assertEqual([(r["slot_index"], r["reserve_order"]) for r in corrected["qc_replacements"]],
                         [(4, 1), (0, 2), (2, 3)])
        again = cohort.apply_preoutcome_qc_replacements(corrected, {"f121": "floor_drop"})
        self.assertEqual(again["primary_slots"][0]["family_uid"], "f123")
        self.assertEqual(again["scenarios"][0]["criticality_profile"], dev.STRATA["S0"])

    def test_qc_assignment_json_round_trip_preserves_provenance_and_seal(self):
        failures = {"f1": "floor_drop", "f122": "spawn_blocked"}
        for factory in (_synthetic_cohort, _synthetic_corridors):
            with self.subTest(factory=factory.__name__), TemporaryDirectory() as tmp:
                path = Path(tmp) / "synthetic.json"
                path.write_text(json.dumps(factory()))
                design = cohort.load_cert_cohort_manifest(path)
                corrected = cohort.apply_preoutcome_qc_replacements(design, failures)
                serialized = json.dumps(corrected, sort_keys=True)
                data = json.loads(serialized)
                self.assertEqual(data["sha256"], make_packet_digest({k: v for k, v in data.items() if k != "sha256"}))
                restored = cohort.validate_cert_cohort_manifest(data)
                self.assertEqual(restored, corrected)
                self.assertEqual(restored["source_sha256"], design["file_sha256"])
                self.assertEqual(restored["qc_failures"], failures)
                self.assertEqual(restored["qc_replacements"][0]["family_uid"], "f1")
                self.assertEqual(len(matrix._partition_roots(restored, "certification")), 480)
                path.write_text(serialized)
                loaded = cohort.load_cert_cohort_manifest(path, expected_sha256=corrected["sha256"])
                self.assertEqual(loaded["canonical_sha256"], restored["sha256"])
                again = cohort.apply_preoutcome_qc_replacements(loaded, {"f3": "geometry_invalid"})
                self.assertEqual(cohort.validate_cert_cohort_manifest(json.loads(json.dumps(again))), again)
                data["qc_failures"]["f1"] = "visibility_invalid"
                with self.assertRaisesRegex(ValueError, "sha256"):
                    cohort.validate_cert_cohort_manifest(data)
                restored["corridors"][0]["town"] = "Town15"
                with self.assertRaisesRegex(ValueError, "projection"):
                    cohort.validate_cert_cohort_manifest(_seal_synthetic(restored))

    def test_qc_preserves_quota_order_and_rejects_outcome_codes(self):
        design = cohort.validate_cert_cohort_manifest(_synthetic_cohort())
        failures = {"f3": "spawn_blocked", "f1": "floor_drop", "f0": "geometry_invalid"}
        corrected = cohort.apply_preoutcome_qc_replacements(design, failures)
        self.assertEqual(corrected, cohort.apply_preoutcome_qc_replacements(design, dict(reversed(failures.items()))))
        self.assertEqual([row["reserve_order"] for row in corrected["qc_replacements"]], [1, 2, 4])
        self.assertEqual([s["family_uid"] for s in corrected["primary_slots"][:4]], ["f120", "f121", "f2", "f123"])
        self.assertEqual([s["criticality_stratum"] for s in design["primary_slots"]],
                         [s["criticality_stratum"] for s in corrected["primary_slots"]])
        self.assertEqual(design["scenarios"][0]["family_uid"], "f0")
        self.assertEqual(corrected["scenarios"][0]["family_uid"], "f120")
        self.assertNotEqual(design["sha256"], corrected["sha256"])
        for code in ("collision", "score", "unsafe", "outcome", "safety", "policy_failure"):
            with self.assertRaises(ValueError):
                cohort.apply_preoutcome_qc_replacements(design, {"f0": code})
        with self.assertRaisesRegex(ValueError, "reserve_exhausted"):
            cohort.apply_preoutcome_qc_replacements(design, dict(failures, f6="visibility_invalid"))
        design["reserves"].reverse()
        with self.assertRaisesRegex(ValueError, "reserve_order"):
            cohort.apply_preoutcome_qc_replacements(design, failures)



class ScreenReceiptTests(unittest.TestCase):
    @staticmethod
    def _admission(with_emergency=False):
        rows = [promotion.DevEpisodeOutcome(r, "dev", r, True, contact_profile=_profile())
                for r in loop.REGIMES]
        return promotion.evaluate_t0_qualification(
            rows, rows, support_ok=True, panel_complete=True, b0_emg_outcomes=rows if with_emergency else None)

    def test_p0_3_mixed_selection_emergency_rejected_before_confirmation_decode(self):
        import gzip

        roots = [dict(root_id=i) for i in range(16)]
        ledger = dict(tree_sha256="tree", leaf_support_sha256="support")
        rows = [matrix.encode_msg(dict(arm="B0_emg", root=dict(partition=p)))
                for p in ("selection", "unopened_confirmation")]
        raw = "".join(rows).encode()
        disguised = rows[1].replace('"partition"', r'"p\u0061rtition"')
        disguised = disguised.replace('{"arm"', '{"partition":"selection","arm"')

        def load(paths, *, iter_rows, **options):
            list(iter_rows(paths[-1]))
            self.fail("mixed comparator shard reached the end of the stream")

        with (TemporaryDirectory() as tmp, patch.object(matrix, "_partition_roots", return_value=roots),
              patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=(ledger, self._admission(), "a"*64)),
              patch.object(matrix, "_load_panels", side_effect=load)):
            for suffix, data in ((".jsonl", raw), (".jsonl.gz", gzip.compress(raw)),
                                 (".escaped.jsonl", (rows[0] + disguised).encode())):
                shard = Path(tmp) / ("mixed" + suffix)
                shard.write_bytes(data)
                for locked in (False, True):
                    with (self.subTest(locked=locked, suffix=suffix),
                          patch.object(matrix, "decode_msg", wraps=matrix.decode_msg) as decode):
                        error = "^selection emergency shards must not contain confirmation rows$"
                        with self.assertRaisesRegex(ValueError, error):
                            if locked:
                                screen.evaluate_locked_confirmation(
                                    None, None, None, ["sel"], ["conf"], [shard],
                                    confirmation_b0_emg_shards=["conf_emg"])
                            else:
                                screen.evaluate_selection_only(None, None, None, ["sel"], [shard])
                        decode.assert_called_once_with(rows[0])

    def test_p0_3_locked_confirmation_comparator_opens_only_after_selection_passes(self):
        from test_sprint_b_geometry_verifier import StagedScreenTests

        seals = {"B0_emg": SimpleNamespace(digest=lambda: "emergency")}
        args = (None, None, None, ["selection"], ["confirmation"], ["selection_emg"])
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=({}, self._admission(), "a"*64)),
              patch.object(screen, "_partition") as read):
            def confirmation_shards():
                self.assertEqual(read.call_count, 1)
                yield "confirmation_emg"

            shards = confirmation_shards()
            read.side_effect = [(StagedScreenTests.panel(False, harm=True), seals)]
            rejected = screen.evaluate_locked_confirmation(*args, confirmation_b0_emg_shards=shards)
            self.assertEqual(rejected["status"], "REJECTED")
            read.assert_called_once()
            read.reset_mock()
            read.side_effect = [(StagedScreenTests.panel(False), seals)]
            with self.assertRaisesRegex(ValueError, "separate B0_emg"):
                screen.evaluate_locked_confirmation(*args)
            read.assert_called_once()
            read.reset_mock()
            read.side_effect = [(StagedScreenTests.panel(i), seals) for i in (False, True)]
            passed = screen.evaluate_locked_confirmation(*args, confirmation_b0_emg_shards=shards)
            self.assertEqual(passed["status"], "PASSED_ENGINEERING_SCREEN")
            self.assertEqual([c.args[5] for c in read.call_args_list], [("selection_emg",), ("confirmation_emg",)])

    def test_p0_4_full_screen_requires_discover_emergency_comparator(self):
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission") as admit, patch.object(screen, "_partition") as read):
            for ledger, entry, require in (({}, self._admission(True), False),
                                            ({"require_b0_emg": True}, self._admission(), False),
                                            ({}, SimpleNamespace(emergency={}), False),
                                            ({}, self._admission(), True)):
                admit.return_value = ledger, entry, "a"*64
                with self.assertRaisesRegex(ValueError, "^screening requires nonempty B0_emg shards$"):
                    screen.evaluate_screen(None, None, None, ["sel"], ["conf"], require_b0_emg=require)
            read.assert_not_called()

    def test_p1_3_loop_pins_parent_of_last_admission_for_screen_replay(self):
        from pytest import MonkeyPatch
        from test_v4_reaudit_ledger import _discover

        with TemporaryDirectory() as tmp, MonkeyPatch.context() as monkeypatch:
            folder, manifest, summary = _discover(Path(tmp), monkeypatch, 3)
            ledger, _, winner = screen._admission(folder, manifest)
            self.assertEqual((ledger["admitted_round"], winner), (2, "c"*64))
            self.assertEqual(summary["parent_seal_digest"], "b"*64)
            self.assertEqual(ledger["parent_seal_digest"], summary["parent_seal_digest"])
            for k, parent in enumerate("abb"):
                row = screen._read(folder / f"round_{k}.json")
                self.assertEqual(row["parent_seal_digest"], parent*64)
            (folder / "ledger.json").write_text(json.dumps(dict(ledger, parent_seal_digest=winner)))
            with self.assertRaisesRegex(ValueError, "parent PolicySeal"):
                screen._admission(folder, manifest)

    def test_empty_shards_and_parent_worker_binding(self):
        # Reuse the in-memory worker trajectories and mock XML generated by
        # the legacy offline screen tests. No files from an experiment enter.
        from test_v4_carla_dev29_and_telemetry import EngineeringScreenTests

        class Synthetic(EngineeringScreenTests):
            pass

        Synthetic.setUpClass()
        self.addCleanup(Synthetic.doClassCleanups)
        example = Synthetic()
        receipts = {}
        ledger = dict(example.ledger, parent_seal_digest=example.digest)
        with patch.object(matrix, "iter_jsonl", return_value=[]):
            report = screen.evaluate_screen(example.folder, example.manifest, example.xmls, ["empty"], [])
            self.assertEqual((report["status"], report["missing_pairs"]), ("REJECTED", 64))
            self.assertEqual(report["failed_gates"], ["missing_pairs"])
        rows = list(example.rows("selection", short=True))
        rows.extend([dict(row, arm="parent") for row in rows if row["arm"] == loop.ARM])
        # The synthetic trajectories are repeated by identity across all roots.
        cache, trace = {}, matrix._trace

        def replay(decisions, *args, **kwargs):
            key = id(decisions), args[0]
            if key not in cache:
                cache[key] = trace(decisions, *args, **kwargs)
            return cache[key]

        with patch.object(matrix, "iter_jsonl", return_value=rows), patch.object(matrix, "_trace", replay):
            panels, _ = screen._partition(["simulated"], example.data, "selection", ledger, example.digest,
                                          pair_couplings=receipts)
            self.assertEqual(len(receipts["parent_to_candidate"]), len(panels))
            self.assertTrue(all(r.reason == "no_divergence" for r in receipts["parent_to_candidate"].values()))
            with self.assertRaisesRegex(ValueError, "parent PolicySeal"):
                screen._partition(["simulated"], example.data, "selection", example.ledger, example.digest)
        # A legacy F10 receipt with a forged positive flag must never replay.
        path = example.folder / "round_0.json"
        winner = screen._read(path)
        pair = next(iter(winner["parent_coupling"].values()))
        pair.update(diverged=False, first_divergence_tick=None,
                    reason="coupled_through_visible_emergency_post_emg_physx_drift")
        path.write_text(json.dumps(winner))
        ledger["rounds"][0]["sha256"] = loop._digest(path)
        (example.folder / "ledger.json").write_text(json.dumps(ledger))
        with self.assertRaisesRegex(ValueError, "uncoupled Discover candidate and parent"):
            screen._admission(example.folder, example.data)

