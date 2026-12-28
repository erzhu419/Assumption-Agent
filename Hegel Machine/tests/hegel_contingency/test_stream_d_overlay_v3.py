"""Offline v3 ladder. Only generated maps, cohorts, clocks, keys and worker trajectories."""
from contextlib import ExitStack, redirect_stderr
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hegel_contingency import _ed25519_v3 as ed

from hegel_contingency import cert_cohort_adapter, overlay_screen as screen, overlay_v3 as successor
from hegel_contingency import selection_v3, tree_promotion
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import make_packet_digest
import test_selection_v3_geometry as geometry
import test_turn8_overlay_wiring as historical

matrix = historical.matrix
S, R, C, N = "selection_v3", "replication_sealed", "unopened_confirmation", "certification"
P, V = "empty_v3_T1", "V4.2"
ROSTER = ("B0", "B0_emg", "B5", P, V)


def _designs(folder):
    docs = geometry.source_documents()
    path = folder / "cert_cohort_n120_unopened_manifest.json"
    path.write_text(json.dumps(docs["cert_cohort_n120_v1"], sort_keys=True))
    fresh = geometry.build(excluded_manifests=geometry.exclusions(cert_path=path))
    designs = {S: fresh, R: docs["dev_criticality_v1"], C: docs["dev_manifest_v2"],
               N: cert_cohort_adapter.load_cert_cohort_manifest(path, expected_reserve_count=11)}
    return designs, screen.build_cross_manifest_exclusion_evidence_v3(fresh)


def _lane_step(ns, ego, *args):
    from hegel_contingency.ipc_protocol import make_step
    return make_step(ns, dict(ego, lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75,
                              relative_heading_rad=0., ego_half_length_m=2., ego_half_width_m=.9,
                              ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0.,
                              geometry_valid=True, geometry_source="map"), *args)


def _registration(policies, key, proof, cert):
    bindings, entrants, active, original = {}, {}, {}, {}
    old_sources = screen.source_hashes_at(screen.PROJECT, screen.PIN)
    for name, (run, seal, _) in policies.items():
        reset = {k: run[k] for k in (*matrix._TREE_AUTHORITY_FIELDS, "config", "prior_sha256", "native_backend",
                                    "tree_sha256", "tree_file_sha256", "support_digest") if k in run}
        bindings[name] = dict(settings=seal["settings"], worker_reset=reset, include_lane_geometry=True)
        active[name] = matrix._recorded_seal(run["arm"], run, seal).digest()
        if name != V:
            old = dict(code_commit=screen.PIN, sources=old_sources, settings=seal["settings"])
            original[name] = matrix._recorded_seal(run["arm"], run, old).digest()
        if name in (P, V):
            entrants[name] = dict(tree_sha256=run["tree_sha256"], leaf_support_sha256=run["support_digest"])
    entrants[P]["original_policy_seal"] = original.pop(P)
    public = ed.ed25519_public_key_from_seed(key)
    runtime = screen.compute_runtime_dependency_digest_v3(screen.PROJECT)
    pins = proof["stage_specific_manifest_digests"]
    qualification = dict(name=V, active_policy_seal=active[V], runtime_dependency_digest=runtime, stages={},
                         protocol_digest=tree_promotion.OVERLAY_PROTOCOL_V2_DIGEST)
    for stage, roots in (("discover", 48), ("dev_criticality", 84)):
        qualification["stages"][stage] = dict(
            status="QUALIFIED_STANDALONE_OVERLAY", failed_gates=[], manifest_sha256=proof["source_manifest_digests"][stage],
            active_policy_seal=active[V], runtime_dependency_digest=runtime, **entrants[V],
            protocol_digest=qualification["protocol_digest"],
            support_ok=True, legality_ok=True, panel_complete=True, missing_pairs=0, uncoupled_pairs=0,
            c_n=.01, c_r=.02, incremental_harm_atoms=[], extra_native_harm_atoms=[], root_count=roots,
            family_count=roots // 4, family_uids=proof["qualification_families"][stage].copy(),
            direct_edge_count=roots * 16, cells_per_arm=roots * 4,
            direct_pair_couplings={stage: {edge: dict(expected=roots * 4, coupled=roots * 4, diverged=1,
                                                      missing=[], uncoupled={})
                                           for edge in screen._DIRECT_PAIRS if edge != "parent_to_candidate"}},
            net_verified_E=1, net_verified_ER=0, delta_e_vs_emg=1/roots, delta_er_vs_emg=0.)
    return dict(schema="turn10-overlay-registration-v3/1", protocol_version="v3", roster=list(ROSTER),
                protocol_digest=screen.OVERLAY_PROTOCOL_V3_DIGEST, automatic_stage3=False,
                preset="joint_95", retention_contract="option_b", eps_n=.05, eps_r=.05,
                **screen.JOINT_95_CERT_ALLOCATION, executable_commit=seal["code_commit"],
                executable_digest=make_packet_digest(seal["sources"]), runtime_dependency_digest=runtime,
                native_backend=seal["native_backend"], selection_public_key=public.hex(),
                comparator_seals=original, active_seals=active, fallback_allowed=False,
                source_manifest_digests=proof["source_manifest_digests"], follower_cohort="continuous_gap_delayed",
                policy_bindings=bindings, entrants=entrants, qualification=qualification,
                qualification_digest=canonical_digest(qualification), stage_specific_manifest_digests=pins,
                cross_manifest_exclusion_evidence=proof, cross_manifest_exclusion_digest=canonical_digest(proof),
                cert_canonical_sha256=cert["canonical_sha256"], sampling_frame_digest=cert["sampling_frame_digest"],
                excluded_family_uids_digest=canonical_digest(["synthetic-external"]))


class StreamD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.folder = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, HC_NATIVE_CACHE_DIR=str(cls.folder / "native"),
                                       HC_LATTICE_BACKEND="c99_lattice_v1", HC_REQUIRE_NATIVE_BACKEND="1"))
        cls.key = bytes(range(32))
        cls.designs, proof = _designs(cls.folder)
        stack.enter_context(patch.object(historical, "make_step", _lane_step))
        cls.policies = {n: historical._synthetic_policy(cls.folder, n) for n in ROSTER[:-1]}
        config = matrix._policy_config
        with patch.object(matrix, "_policy_config", lambda args, arm: dict(
                config(args, arm), enable_owned_revision=True, revision_cost=0.)):
            cls.policies[V] = historical._synthetic_policy(cls.folder, "video_v3_cand0", added_brake=.1)
        cls.reg = _registration(cls.policies, cls.key, proof, cls.designs[N])
        # Replace only the archived constants with equivalent synthetic worker identities.
        stack.enter_context(patch.object(screen, "AUTHORITATIVE_5664036_COMPARATORS", cls.reg["comparator_seals"]))
        stack.enter_context(patch.object(screen, "AUTHORITATIVE_5664036_ENTRANTS", {P: cls.reg["entrants"][P]}))
        cls.artifacts = {n: cls.policies[n][2] for n in (P, V)}
        cls.roots = {k: matrix._partition_roots(m, k) for k, m in cls.designs.items()}
        cls.files = {}
        for stage, roots in cls.roots.items():
            regimes = screen.REGIMES if stage in (C, N) else ("E", "N", "R", "E_R")
            for name in ROSTER:
                if name == P and stage != S:
                    continue
                path = cls.files[stage, name] = cls.folder / (stage + "-" + name + ".jsonl")
                with path.open("w") as file:
                    for i in range(len(roots)):
                        for regime in regimes:
                            file.write(matrix.encode_msg(dict(partition=stage, name=name, i=i, regime=regime)))
        # Compact JSONL indexes expand to genuine 157-tick worker runs. Reuse
        # identical trace verification, never the pair coupling or adjudication.
        reader, trace, seal = matrix.iter_jsonl, matrix._trace, matrix._recorded_seal
        traces, seals = {}, {}

        def expand(path, **kwargs):
            for item in reader(path, **kwargs):
                yield cls._expand(**item)

        def replay(decisions, *args, **kwargs):
            k = id(decisions), args, tuple(kwargs.items())
            if k not in traces:
                traces[k] = trace(decisions, *args, **kwargs)
            return traces[k]

        def bind(arm, run, manifest):
            if not run.get("decisions"):
                return seal(arm, run, manifest)
            k = id(manifest), id(run["decisions"])
            if k not in seals:
                seals[k] = seal(arm, run, manifest)
            return seals[k]

        for name, function in (("iter_jsonl", expand), ("_trace", replay), ("_recorded_seal", bind)):
            stack.enter_context(patch.object(matrix, name, function))
        cls.lock = screen.evaluate_overlay_selection_v3(
            cls.reg, cls.designs[S], cls.refs(S), {n: cls.files[S, n] for n in (P, V)},
            tree_and_support_paths=cls.artifacts, signing_key=cls.key, official_xmls=geometry.xmls(),
            xodr_by_town={"Town12": geometry.xodr()})["selection_lock_v3"]
        cls.pin = cls.lock["selection_lock_digest"]
        cls.rep = screen.evaluate_locked_overlay_replication_v3(
            cls.reg, cls.lock, cls.designs[R], cls.refs(R), cls.files[R, V],
            expected_lock_digest=cls.pin, tree_and_support_paths=cls.artifacts[V], signing_key=cls.key.hex())
        cls.conf = screen.evaluate_locked_overlay_confirmation_v3(
            cls.reg, cls.lock, cls.designs[C], cls.refs(C), cls.files[C, V], replication_report=cls.rep,
            expected_lock_digest=cls.pin, tree_and_support_paths=cls.artifacts[V], signing_key=cls.key.hex())
        cls.cert = screen.aggregate_overlay_v3(
            [*cls.refs(N), cls.files[N, V]], cls.designs[N], N, tree_and_support_paths=cls.artifacts[V],
            signing_key=cls.key, **cls.prereqs(N))

    @classmethod
    def _expand(cls, partition, name, i, regime):
        root = cls.roots[partition][i]
        template, seal, _ = cls.policies[name]
        hit = regime == "E" and (name in ("B0", "B0_emg") or name == P and i >= 4)
        start = template["decisions"][0]["frame"]
        cohort = cls.reg["follower_cohort"]
        timeline = dict(observation_start_frame=start, follower_cohort=cohort,
                        rear_response_delay_s=matrix._response_delay(regime, cohort),
                        rear_speed_error_mps=0., rear_prebrake_error_mps=0., ego_brake_frame=None, rear_brake_frame=None)
        collision = dict(frame=start + 75, actor_id=1, other_actor_id=2)
        run = dict(template, timeline=timeline, include_lane_geometry=True, follower_cohort=cohort,
                   snapshots=[dict(frame=template["decisions"][-1]["applied_frame"])],
                   seed=matrix.fixtures.SEED + root["root_id"],
                   source_manifest_digest=root["source_manifest_digest"], collisions=[collision] if hit else [],
                   scene_contacts=[], **{k: root[k] for k in ("criticality_stratum", "criticality_profile")
                                         if k in root})
        if partition == R and i == 0 and name == "B0" and hit:
            # Two callbacks for the same actor and tick leave the endpoints unchanged.
            run["collisions"].append(dict(collision, normal_impulse=[3., 4., 0.]))
        metrics = dict(ticks=157, horizon_seconds=157 * matrix.fixtures.DT, script_executed=True,
                       follower_tracking_ok=True, completed=True, legal=True, timeout=False)
        return dict(status="PASS", arm=template["arm"], root_id=root["root_id"], root=root,
                    mechanism=root["mechanism"], attempt_uid=f"{name}-{i}-{regime}", partition=partition,
                    regime=regime, timing="exogenous", run=run, seal=seal, metrics=metrics, safe=not hit)

    @classmethod
    def refs(cls, stage):
        return [cls.files[stage, name] for name in ROSTER[:3]]

    @classmethod
    def prereqs(cls, stage):
        options = dict(registration=cls.reg, selection_lock=cls.lock, expected_lock_digest=cls.pin)
        if stage in (C, N):
            options.update(replication_report=cls.rep)
        if stage == N:
            options.update(confirmation_report=cls.conf)
        return options

    def release(self, **changes):
        options = dict(self.prereqs(N), certificate=self.cert)
        options.update(changes)
        return screen.evaluate_incremental_overlay_release_v3(**options)["status"]

    def test_source_pins_and_all_seven_assignment_projections(self):
        proof = self.reg["cross_manifest_exclusion_evidence"]
        sources = self.reg["source_manifest_digests"]
        pins = self.reg["stage_specific_manifest_digests"]
        self.assertEqual(len({sources[k] for k in (S, R, C, N)}), 4)
        self.assertEqual(len(set(pins.values())), 7)
        self.assertEqual(sources[C], sources["discover"])
        self.assertEqual(sources[C], sources["exhausted_selection_16"])
        self.assertEqual(sources[R], sources["dev_criticality"])
        self.assertEqual(set(self.conf["roots"]), set(map(str, range(64, 112))))
        self.assertEqual(set(self.rep["roots"]), set(map(str, range(96, 144))))
        self.assertEqual(len([k for k in self.conf["episodes"] if "/T/" in k]), 48)
        for stage in pins:
            document = next(m for m in self.designs.values() if m["sha256"] == sources[stage])
            assignment = canonical_digest(successor._assignments(document, stage))
            omitted = screen.FROZEN_CRITICALITY_EXCLUSIONS if stage == "dev_criticality" else ()
            self.assertEqual(pins[stage], screen.compute_stage_manifest_digest_v3(
                sources[stage], stage, assignment, omitted))
        self.assertEqual(proof["borrowed_cert_reserves"], 0)
        for change in (
            lambda p: p["cert_reserve_corridor_uids"].pop(),
            lambda p: p["cert_primary_corridor_uids"].__setitem__(0, p["cert_reserve_corridor_uids"][0]),
            lambda p: p["source_manifest_digests"].update({R: sources[C]}),
            lambda p: p["assignment_digests"].update({C: proof["assignment_digests"][R]}),
            lambda p: p["stage_specific_manifest_digests"].update({R: sources[R]}),
        ):
            reg = deepcopy(self.reg)
            changed = reg["cross_manifest_exclusion_evidence"]
            change(changed)
            reg["cross_manifest_exclusion_digest"] = canonical_digest(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                screen.validate_overlay_registration_v3(reg)

    def test_registration_rejects_unverifiable_cert_file_pin(self):
        loaded = deepcopy(self.designs[N])
        loaded.update(sha256="1"*64, file_sha256="1"*64)
        loaded["assignment_digest"] = cert_cohort_adapter._assignment_digest(loaded)
        sources = geometry.exclusions()
        sources[2] = selection_v3.load_exclusion_source_v3("cert_cohort_n120_v1", loaded)
        self.assertEqual(sources[2]["corridor_count"], 131)
        with self.assertRaisesRegex(ValueError, "requires original source bytes"):
            screen.build_cross_manifest_exclusion_evidence_v3(geometry.build(excluded_manifests=sources))

    def test_qualification_requires_exact_dev_identity_and_21_prescribed_families(self):
        for stage in ("discover", "dev_criticality"):
            for field, wrong in (("active_policy_seal", self.reg["active_seals"][P]),
                                 ("tree_sha256", "a"*64), ("leaf_support_sha256", "b"*64),
                                 ("protocol_digest", "c"*64), ("runtime_dependency_digest", "d"*64),
                                 ("manifest_sha256", self.reg["stage_specific_manifest_digests"][stage])):
                reg = deepcopy(self.reg)
                reg["qualification"]["stages"][stage][field] = wrong
                reg["qualification_digest"] = canonical_digest(reg["qualification"])
                with self.subTest(stage=stage, field=field), self.assertRaisesRegex(ValueError, "DEV qualification"):
                    screen.validate_overlay_registration_v3(reg)
        reg = deepcopy(self.reg)
        families = reg["qualification"]["stages"]["dev_criticality"]["family_uids"]
        omitted = {r["family_uid"] for r in self.designs[R]["scenarios"]
                   if r["root_id"] in screen.FROZEN_CRITICALITY_EXCLUSIONS}
        self.assertEqual(len(omitted), 3)
        self.assertTrue(omitted.isdisjoint(families))
        families[0] = min(omitted)
        reg["qualification_digest"] = canonical_digest(reg["qualification"])
        with self.assertRaisesRegex(ValueError, "DEV qualification"):
            screen.validate_overlay_registration_v3(reg)

    def test_confirmation_roots_accept_ten_samples_and_submillimetre_shortfall(self):
        self.assertEqual(len(self.roots[C]), 48)
        for root in self.roots[C]:
            extra = root["upstream_extension"]["route"]
            self.assertEqual(len(extra), 10)
            # The matrix starts 4.5 m past extended waypoint 9 for DEV-v2.
            approach = extra[9:] + root["route"][:10]
            length = math.fsum(math.dist(a, b) for a, b in zip(approach, approach[1:]))
            self.assertAlmostEqual(length - 4.5, 45.499897, places=6)
            successor._check_runnable(root)

    def test_runnable_geometry_and_uniform_observation_schema(self):
        for stage, roots in self.roots.items():
            for field in ("route", "rotations", "lane_widths", "upstream_extension", "sign", "adjacent_m",
                          "emergence_m"):
                altered = deepcopy(roots[0])
                altered[field] = 0 if field in ("sign", "adjacent_m", "emergence_m") else []
                if field == "upstream_extension":
                    altered[field] = {k: v[:1] for k, v in roots[0][field].items()}
                with self.subTest(stage=stage, field=field), self.assertRaises(ValueError):
                    successor._check_runnable(altered)
        root = deepcopy(self.roots[N][0])
        for part in (root, root["upstream_extension"]):
            part["road_ids"] = list(set(part["road_ids"]))
        with self.assertRaisesRegex(ValueError, "upstream"):
            successor._check_runnable(root)
        for arm in ROSTER:
            reg = deepcopy(self.reg)
            reg["policy_bindings"][arm]["include_lane_geometry"] = False
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "uniform lane geometry"):
                screen.validate_overlay_registration_v3(reg)
        with self.assertRaisesRegex(ValueError, "follower cohort"):
            screen.preflight_overlay_v3(S, registration=self.reg, follower_cohort="irreversible_legacy")
        row = self._expand(S, "B5", 0, "E")
        row["run"]["include_lane_geometry"] = False
        with patch.object(matrix, "iter_jsonl", return_value=[row]), self.assertRaisesRegex(ValueError, "lane geometry"):
            screen.OverlayPanelV3(S, self.designs[S], self.reg).load(self.files[S, "B5"], ["B5"])

        panel = screen.OverlayPanelV3(S, self.designs[S], self.reg)
        row = self._expand(S, "B5", 0, "E")
        end = row["run"]["decisions"][-1]["applied_frame"]
        row["run"]["scene_contacts"] = [dict(frame=end)]
        self.assertEqual(panel._observed_trajectory(row, "a"*64)["last_applied_frame"], end)
        for contacts in (None, [dict(frame=end + 1)]):
            row["run"]["scene_contacts"] = contacts
            with self.assertRaisesRegex(ValueError, "contact log"):
                panel._observed_trajectory(row, "a"*64)

    def _registration_for_invalid_cohort(self, cohort, bypass):
        # Model an older issuer that accepted the bad geometry. Generate ALL
        # dependent seals, without populating the verifier's source cache.
        sources = geometry.exclusions()
        cert = cert_cohort_adapter.validate_cert_cohort_manifest(geometry.reseal(cohort))
        with patch.object(selection_v3, bypass):
            sources[2] = selection_v3.load_exclusion_source_v3("cert_cohort_n120_v1", cohort)
            document = matrix.encode_msg(geometry.build(excluded_manifests=sources))
            proof = dict(successor._project_sources.__wrapped__(document), selection_manifest_json=document)
        return _registration(self.policies, self.key, proof, cert), cert

    def test_confirmation_geometry_in_renamed_cert_primary_rejected_at_registration_and_release(self):
        cohort = geometry.source_documents()["cert_cohort_n120_v1"]
        slot = cohort["corridors"][0]
        self.assertEqual(slot["selection_rank"], 1)
        other = self.roots[C][0]
        for key in ("town", "route", "rotations", "lane_widths", "firewall"):
            slot[key] = deepcopy(other[key])
        # Extend the copied DEV approach to the full 12 certification samples.
        approach = other["upstream_extension"]["route"]
        x, y, z = approach[0]
        slot["upstream_extension"]["route"] = [[x - 10., y, z], [x - 5., y, z], *deepcopy(approach)]
        slot["corridor_uid"] = "new-certification-corridor"
        self.assertNotEqual(other["road_ids"][0], slot["road_ids"][0])
        for road in (other["road_ids"][0], slot["road_ids"][0]):
            with self.subTest(road=road):
                for part in (slot, slot["upstream_extension"]):
                    part["road_ids"] = [road] * len(part["route"])
                reg, manifest = self._registration_for_invalid_cohort(cohort, "verify_certification_disjointness_v3")
                with self.assertRaisesRegex(ValueError, "10 m clearance"):
                    screen.validate_overlay_registration_v3(reg)
                with self.assertRaisesRegex(ValueError, "10 m clearance"):
                    successor._verify_manifest(reg, N, manifest)
                result = screen.evaluate_incremental_overlay_release_v3(
                    certificate=self.cert, **dict(self.prereqs(N), registration=reg))
                self.assertEqual(result["status"], "REJECTED")
                self.assertIn("10 m clearance", result["failed_gates"][0])

    def test_s2_collapsed_launch_rejected_at_manifest_verification(self):
        cohort = geometry.source_documents()["cert_cohort_n120_v1"]
        slot = next(row for row in cohort["corridors"] if row["criticality_stratum"] == "S2")
        slot["upstream_extension"]["route"] = [slot["route"][0]] * 12
        reg, manifest = self._registration_for_invalid_cohort(cohort, "validate_launch_geometry_v3")
        with self.assertRaisesRegex(ValueError, "41.0 m < 56.0 m"):
            successor._verify_manifest(reg, N, manifest)
        with self.assertRaisesRegex(ValueError, "41.0 m < 56.0 m"):
            screen.preflight_overlay_v3(N, manifest=manifest, **dict(self.prereqs(N), registration=reg))

    def test_parent_headroom_independent_of_emergency_rescues(self):
        def already_safe(i, r, arms):
            if r == "E" and i >= 8:
                arms["B0_emg"] = arms["B5"]
        result = self._replay_selection(already_safe)
        self.assertEqual(len(result["parent_headroom_families"]), 23)
        self.assertEqual(len(result["incremental_parent_families"]), 1)
        self.assertEqual(result["status"], "STOP_NO_WINNER")

    def test_insufficient_parent_headroom_is_inconclusive(self):
        def only_one(i, r, arms):
            if r == "E" and i >= 8:
                arms["parent"] = arms["B5"]
        result = self._replay_selection(only_one)
        self.assertEqual(len(result["parent_headroom_families"]), 1)
        self.assertEqual(result["status"], "INCONCLUSIVE_PARENT_HEADROOM")

    def test_signed_impossible_clock_and_stripped_events_rejected(self):
        def edit(report, mode):
            cell = report["episodes"]["97/E/exogenous"]
            arm = cell["arms"]["B0"]
            self.assertEqual(arm["n_ticks"], 157)
            profile = arm["contact_profile"]
            if mode == "clock":
                cell["edges"]["native_to_b5"].update(first_divergence_tick=999999,
                                                     first_divergence_applied_frame=1000000)
            elif mode == "stripped":
                del profile["raw_events"]
                profile["events"] = []
            elif mode == "zeroed":
                profile.update(raw_events_digest="0"*64, event_digest="0"*64)
            elif mode == "late":
                profile["raw_events"].append([arm["n_ticks"] + 1, "cross", 2, None])
                profile.update(raw_events_digest=make_packet_digest(profile["raw_events"]), event_count=2,
                               events=profile["raw_events"], n_events=2, event_digest=make_packet_digest(profile["raw_events"]))
            elif mode == "bounds":
                arm["last_applied_frame"] += 1
            elif mode == "attempt":
                arm["attempt_uid"] = ""
            self._rehash_arm(arm, update_source=mode == "late")

        for mode in ("clock", "stripped", "zeroed", "late", "bounds", "attempt"):
            bad = deepcopy(self.rep)
            edit(bad, mode)
            self.resign(bad)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "trajectory|contact|attempt"):
                screen.validate_replication_report_v3(
                    bad, self.reg, selection_lock=self.lock, expected_lock_digest=self.pin)

    @staticmethod
    def _rehash_arm(arm, *, update_source=True):
        if update_source:
            arm["trajectory_source_digest"] = successor._trajectory_source_digest(
                arm, arm["contact_profile"]["raw_events"])
        arm["trajectory_digest"] = make_packet_digest({k: v for k, v in arm.items() if k != "trajectory_digest"})

    def test_resigned_simulator_horizon_and_attempt_bounds(self):
        for n, uid in ((1, "ok"), (156, "ok"), (311, "ok"), (1000000, "ok"),
                       (157, " leading"), (157, "trailing "), (157, "bad\nuid")):
            bad = deepcopy(self.rep)
            cell = bad["episodes"]["96/N/exogenous"]
            for arm in cell["arms"].values():
                self.assertTrue(arm["safe"])
                arm.update(n_ticks=n, last_applied_frame=arm["first_decision_frame"] + n, attempt_uid=uid)
                self._rehash_arm(arm)
            if n == 1000000:
                for edge in cell["edges"].values():
                    edge.update(first_divergence_tick=n - 1, first_divergence_applied_frame=n)
            self.resign(bad)
            with self.subTest(ticks=n, uid=uid), self.assertRaisesRegex(ValueError, "trajectory bounds or attempt"):
                screen.validate_replication_report_v3(
                    bad, self.reg, selection_lock=self.lock, expected_lock_digest=self.pin)
        # Even an otherwise valid clock change must reconcile with the source.
        arm = deepcopy(self.rep["episodes"]["96/N/exogenous"]["arms"]["B5"])
        arm.update(n_ticks=310, last_applied_frame=arm["first_decision_frame"] + 310)
        self._rehash_arm(arm, update_source=False)
        with self.assertRaisesRegex(ValueError, "trajectory source digest"):
            successor._outcome("96/N/exogenous", "family", "N", arm)
        self._rehash_arm(arm)
        successor._outcome("96/N/exogenous", "family", "N", arm)

    @classmethod
    def _stage_shards(cls):
        return {stage: {name: file for (s, name), file in cls.files.items() if s == stage}
                for stage in cls.designs}

    def test_deleted_callback_fails_source_reconciliation_and_independent_shard_replay(self):
        bad = deepcopy(self.rep)
        arm = bad["episodes"]["96/E/exogenous"]["arms"]["B0"]
        profile = arm["contact_profile"]
        self.assertEqual(profile["raw_events"], [[75, "cross", 2, None], [75, "cross", 2, 5.]])
        kept = profile["raw_events"][:1]
        profile.update(raw_events=kept, events=kept, event_count=1, n_events=1,
                       raw_events_digest=make_packet_digest(kept), event_digest=make_packet_digest(kept))
        self._rehash_arm(arm, update_source=False)
        self.resign(bad)
        with self.assertRaisesRegex(ValueError, "trajectory source digest"):
            screen.validate_replication_report_v3(
                bad, self.reg, selection_lock=self.lock, expected_lock_digest=self.pin)
        # A signer can also rewrite the source commitment. Reload both original
        # callbacks and check the actual evidence before checking later stages.
        self._rehash_arm(arm)
        self.resign(bad)
        result = screen.evaluate_incremental_overlay_release_v3(
            certificate=self.cert, stage_shards=self._stage_shards(), **dict(self.prereqs(N), replication_report=bad))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["failed_gates"], [R + " trajectory evidence differs from raw shards"])

    def test_replay_raw_shard_bytes_and_all_stage_ledgers(self):
        shards = self._stage_shards()
        for receipt in (self.lock, self.rep, self.conf, self.cert):
            files = shards[receipt["partition"]].values()
            self.assertEqual(receipt["shard_evidence_digests"], sorted(sha256(p.read_bytes()).hexdigest() for p in files))
        self.assertEqual(self.release(stage_shards=shards), "CERTIFIED_WITHIN_SCOPE")
        self.assertEqual(self.release(stage_shards={S: shards[S]}), "REJECTED")
        changed = self.folder / "changed.jsonl"
        changed.write_bytes(shards[S]["B0"].read_bytes() + b"\n")
        shards[S]["B0"] = changed
        result = screen.evaluate_incremental_overlay_release_v3(
            certificate=self.cert, stage_shards=shards, **self.prereqs(N))
        self.assertEqual(result["status"], "REJECTED")
        self.assertEqual(result["failed_gates"], [S + " raw shard SHA-256 mismatch"])

    def test_unsigned_edits_to_every_downstream_receipt_fail_release(self):
        for field, original in (("replication_report", self.rep), ("confirmation_report", self.conf),
                                ("certificate", self.cert)):
            # Rehash a change which does not affect any score or causal comparison.
            bad = dict(original, episodes=dict(original["episodes"]))
            key = next(iter(bad["episodes"]))
            bad["episodes"][key] = deepcopy(bad["episodes"][key])
            arm = bad["episodes"][key]["arms"]["B0"]
            arm["attempt_uid"] += "-changed"
            arm["trajectory_digest"] = make_packet_digest({k: v for k, v in arm.items() if k != "trajectory_digest"})
            self.reseal(bad)
            with self.subTest(field=field):
                options = dict(self.prereqs(N), certificate=self.cert)
                options[field] = bad
                result = screen.evaluate_incremental_overlay_release_v3(**options)
                self.assertEqual(result["status"], "REJECTED")
                self.assertIn("signature", result["failed_gates"][0])

    def test_signing_key_forms_and_wrong_key(self):
        forms = [self.key, self.key.hex()]
        if ed._backend:
            forms.append(ed._backend.Ed25519PrivateKey.from_private_bytes(self.key))
        signatures = set()
        for key in forms:
            row = {"stage": R}
            successor._sign_receipt(self.reg, row, key)
            signatures.add(row["signature"])
        self.assertEqual(len(signatures), 1)
        with patch.object(ed, "_backend", None):
            successor._verify_signature(self.reg, row)
        for key in (None, b"x"*31, b"x"*32, "a"*63):
            with self.subTest(key=key), self.assertRaises(ValueError):
                successor._sign_receipt(self.reg, {}, key)

    def test_full_chain(self):
        self.assertEqual(self.lock["status"], "PASSED_SELECTION_V3")
        self.assertEqual(self.lock["lost_parent_episodes"], [])
        self.assertEqual(len(self.lock["incremental_parent_families"]), 23)
        self.assertEqual(self.rep["status"], "PASSED_OVERLAY_REPLICATION_V3")
        self.assertEqual(self.conf["status"], "PASSED_OVERLAY_CONFIRMATION_V3")
        self.assertEqual(self.conf["replication_report_digest"], self.rep["replication_report_digest"])
        for report, count in ((self.lock, 384), (self.rep, 192), (self.conf, 240), (self.cert, 2400)):
            self.assertEqual(report["cells_per_arm"], count)
            self.assertEqual(report["direct_edge_count"], count * 4)
            self.assertTrue(report["retention_report"]["incremental_B_pass"])
        self.assertEqual(self.cert["W_net"], 480)
        self.assertEqual(self.release(), "CERTIFIED_WITHIN_SCOPE")

    def _replay_selection(self, transform):
        ledger = deepcopy(self.lock["episodes"])
        for episode, cell in ledger.items():
            uid, regime, _ = episode.split("/")
            transform(int(uid), regime, cell["arms"])
        result = successor._score(self.reg, S, self.lock["roots"], ledger)
        return successor._issue(self.reg, S, {}, dict(result, roots=self.lock["roots"], episodes=ledger), self.key)

    def test_headroom_loss_and_one_physical_family_are_distinct(self):
        def headroom(i, r, arms):
            if r == "E" and i >= 8:
                arms["parent"] = arms["HEGEL_TREE"]

        def loss(i, r, arms):
            if r == "E" and i == 0:
                arms["HEGEL_TREE"] = arms["B0_emg"]

        def one_family(i, r, arms):
            if r == "E" and i >= 8:
                arms["HEGEL_TREE"] = arms["parent"]

        for transform, status, gate in (
            (headroom, "INCONCLUSIVE_PARENT_HEADROOM", "parent_family_gain"),
            (loss, "STOP_NO_WINNER", "lost_parent_safety"),
            (one_family, "STOP_NO_WINNER", "parent_family_gain"),
        ):
            with self.subTest(case=transform.__name__):
                lock = self._replay_selection(transform)
                self.assertEqual(lock["status"], status)
                self.assertIsNone(lock["winner_name"])
                self.assertIn(gate, lock["failed_gates"])
                self.assertGreater(lock["net_verified_E"], 0)
                if transform == one_family:
                    self.assertEqual(len(lock["incremental_parent_families"]), 1)
                    self.assertEqual(lock["net_verified_E"], 8)
                with self.assertRaises(ValueError):
                    screen.validate_selection_lock_v3(lock, self.reg, expected_lock_digest=lock["selection_lock_digest"])

    def test_selection_preserves_non_e_episodes_and_common_gates(self):
        ledger = deepcopy(self.lock["episodes"])
        for episode, cell in ledger.items():
            if "/N/" in episode:
                cell["burden"] = .051
        trial = ledger["0/R/exogenous"]["arms"]["HEGEL_TREE"]
        trial.update(safe=False, legal=False)
        trial["trajectory_digest"] = make_packet_digest({k: v for k, v in trial.items() if k != "trajectory_digest"})
        report = successor._score(self.reg, S, self.lock["roots"], ledger)
        self.assertEqual(report["lost_parent_episodes"], ["0/R/exogenous"])
        self.assertTrue({"c_n", "legality", "lost_parent_safety", "incremental_harm"} <= set(report["failed_gates"]))
        self.assertEqual(report["status"], "STOP_NO_WINNER")

    def test_registration_and_frozen_parent(self):
        for change in (
            lambda reg: reg.update(protocol_version="v2"), lambda reg: reg.update(eps_n=.051),
            lambda reg: reg.update(protocol_digest=tree_promotion.OVERLAY_PROTOCOL_V2_DIGEST),
            lambda reg: reg.update(runtime_dependency_digest="a"*64),
            lambda reg: reg.update(executable_digest="1"*64),
            lambda reg: reg["roster"].append("another_candidate"),
            lambda reg: reg["entrants"].update(other=reg["entrants"][V]),
            lambda reg: reg["entrants"][V].update(status="PASSED_SELECTION_V3"),
            lambda reg: reg["entrants"][P].update(tree_sha256="b"*64),
            lambda reg: reg["active_seals"].update({V: "f"*64}),
            lambda reg: reg["policy_bindings"][V]["settings"].update(enable_owned_revision=False),
            lambda reg: reg["policy_bindings"]["B0"]["worker_reset"].update(native_backend={}),
            lambda reg: reg["stage_specific_manifest_digests"].pop("exhausted_selection_16"),
            lambda reg: reg["stage_specific_manifest_digests"].update({C: self.designs[S]["sha256"]}),
            lambda reg: reg["qualification"]["stages"]["discover"].update(root_count=0),
            lambda reg: reg["qualification"]["stages"]["discover"].update(root_count=48.),
            lambda reg: reg.update(fallback_allowed=True),
            lambda reg: reg["qualification"]["stages"]["discover"].update(direct_pair_couplings={}),
            lambda reg: reg["qualification"]["stages"]["dev_criticality"].update(status="REJECTED"),
        ):
            reg = deepcopy(self.reg)
            change(reg)
            reg["qualification_digest"] = canonical_digest(reg["qualification"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                screen.validate_overlay_registration_v3(reg)

    def test_cross_manifest_relabel_and_overlaps_fail_after_rehash(self):
        for other in ("discover", "dev_criticality", "exhausted_selection_16", R, C, N):
            for overlap in ("family", "corridor"):
                reg = deepcopy(self.reg)
                proof = reg["cross_manifest_exclusion_evidence"]
                a, b = (proof["stage_families"][k] for k in (S, other))
                name, uid = a.popitem()
                other_name, other_uid = next(iter(b.items()))
                if overlap == "family":
                    a[other_name] = uid
                else:
                    a[name] = other_uid
                reg["cross_manifest_exclusion_digest"] = canonical_digest(proof)
                with self.subTest(other=other, overlap=overlap), self.assertRaises(ValueError):
                    screen.validate_overlay_registration_v3(reg)
        bad = deepcopy(self.designs[C])
        next(row for row in bad["scenarios"] if row["partition"] == C)["road_ids"] = [777777]
        geometry.reseal(bad)
        reg = deepcopy(self.reg)
        reg["source_manifest_digests"][C] = bad["sha256"]
        with self.assertRaisesRegex(ValueError, "invalid corridor or crossed"):
            successor._verify_manifest(reg, C, bad, None)

    def test_swapped_manifests_fail_before_shard_access(self):
        with patch.object(matrix, "iter_jsonl", side_effect=AssertionError("unexpected shard access")):
            for stage, other in ((R, S), (R, C), (C, S), (C, R), (N, C), (N, S)):
                with self.subTest(stage=stage, other=other), self.assertRaisesRegex(ValueError, "swapped"):
                    screen.aggregate_overlay_v3([], self.designs[other], stage, **self.prereqs(stage))

    def test_all_direct_edges_and_clocks_are_required(self):
        for edge in self.rep["episodes"]["96/E/exogenous"]["edges"]:
            for mode in ("missing", "uncoupled", "unclocked"):
                ledger = deepcopy(self.rep["episodes"])
                edges = ledger["96/E/exogenous"]["edges"]
                if mode == "missing":
                    del edges[edge]
                elif mode == "uncoupled":
                    edges[edge].update(coupled_through_divergence=False)
                else:
                    edges[edge].update(first_divergence_applied_frame=None)
                with self.subTest(edge=edge, mode=mode), self.assertRaises(ValueError):
                    successor._score(self.reg, R, self.rep["roots"], ledger)
        ledger = deepcopy(self.lock["episodes"])
        del ledger["4/E/exogenous"]["edges"]["parent_to_candidate"]
        with self.assertRaises(ValueError):
            successor._score(self.reg, S, self.lock["roots"], ledger)

    def test_empty_and_failed_option_b_denominators(self):
        for original in (self.rep, self.conf):
            stage = original["partition"]
            for mode in ("empty", "below_threshold"):
                ledger = deepcopy(original["episodes"])
                for episode, cell in ledger.items():
                    i, regime, _ = episode.split("/")
                    arms = cell["arms"]
                    if regime == "E":
                        if mode == "empty":
                            arms["B5"] = arms["B0"]
                        elif int(i) > min(map(int, original["roots"])):
                            arms["HEGEL_TREE"] = arms["B0"]
                scored = successor._score(self.reg, stage, original["roots"], ledger)
                with self.subTest(stage=stage, mode=mode):
                    self.assertGreater(scored["net_verified_E"], 0)
                    self.assertEqual(scored["status"], "REJECTED")
                    self.assertIs(scored["retention_report"]["incremental_B_pass"], False)
                    self.assertIn("option_b", scored["failed_gates"])
                    if mode == "empty":
                        self.assertEqual(scored["retention_report"]["pooled_denominator"], 0)
                        self.assertIn("d_E_zero", scored["failed_gates"])

    @staticmethod
    def reseal(row):
        key = successor._RECEIPTS[row["partition"]] + "_digest"
        del row[key]
        row[key] = canonical_digest(row)
        return row

    def resign(self, row):
        key = successor._RECEIPTS[row["partition"]] + "_digest"
        del row[key], row["signature"]
        successor._sign_receipt(self.reg, row, self.key)
        row[key] = canonical_digest(row)
        return row

    def test_self_consistent_digest_does_not_authorize_corrupt_report(self):
        for original in (self.rep, self.conf):
            stage = original["partition"]
            episode = f'{min(map(int, original["roots"]))}/E/exogenous'
            for change in (
                lambda r: r.update(net_verified_E=1),
                lambda r: r.update(delta_e_vs_emg=.3),
                lambda r: r.update(root_count=1),
                lambda r: r.update(support_ok=False),
                lambda r: r.update(active_policy_seal=self.reg["active_seals"][P]),
                lambda r: r.update(manifest_sha256=self.designs[S]["sha256"]),
                lambda r: r.pop("episodes"),
                lambda r: r["episodes"].pop(episode),
                lambda r: r["episodes"][episode].pop("edges"),
                lambda r: r["episodes"][episode]["edges"].pop("native_to_candidate"),
                lambda r: r["direct_pair_couplings"][stage]["emergency_to_candidate"].update(diverged=0),
                lambda r: r["retention_report"].update(incremental_B_pass=False),
                lambda r: r["retention_report"].update(pooled_denominator=0),
                lambda r: r["episodes"][episode]["edges"]["emergency_to_candidate"].update(
                    diverged=False, first_divergence_tick=None, first_divergence_applied_frame=None,
                    reason="no_divergence"),
            ):
                bad = deepcopy(original)
                change(bad)
                self.resign(bad)
                with self.subTest(stage=stage, change=change), self.assertRaises(ValueError):
                    if stage == R:
                        screen.validate_replication_report_v3(
                            bad, self.reg, selection_lock=self.lock, expected_lock_digest=self.pin)
                    else:
                        screen.validate_confirmation_report_v3(
                            bad, self.reg, selection_lock=self.lock, replication_report=self.rep,
                            expected_lock_digest=self.pin)

    def test_receipt_ancestry_and_signed_lock(self):
        with self.assertRaises(ValueError):
            screen.validate_selection_lock_v3(self.lock, self.reg)
        with self.assertRaises(ValueError):
            screen.validate_selection_lock_v3(self.lock, self.reg, expected_lock_digest="d"*64)
        bad = self.reseal(dict(self.lock, signature="a"*128))
        with self.assertRaisesRegex(ValueError, "signature"):
            screen.validate_selection_lock_v3(bad, self.reg, expected_lock_digest=bad["selection_lock_digest"])
        bad = self.reseal(dict(self.conf, replication_report_digest="0"*64))
        self.assertEqual(self.release(confirmation_report=bad), "REJECTED")
        for field in ("selection_lock", "replication_report", "confirmation_report", "certificate"):
            with self.subTest(field=field):
                self.assertEqual(self.release(**{field: None}), "REJECTED")

    def test_collection_aggregation_and_release_fail_closed(self):
        for stage in (R, C, N):
            for missing in ("selection_lock", "replication_report", "confirmation_report"):
                options = self.prereqs(stage)
                if missing not in options:
                    continue
                options.pop(missing)
                with self.subTest(stage=stage, missing=missing), self.assertRaises(ValueError):
                    screen.aggregate_overlay_v3([], self.designs[stage], stage, **options)
                with self.subTest(stage=stage, missing=missing), self.assertRaises(ValueError):
                    matrix._preflight_seals(None, stage, None, registration=self.reg, protocol_version="v3",
                                            expected_lock_digest=self.pin, selection_lock=options.get("selection_lock"),
                                            replication_report=options.get("replication_report"),
                                            confirmation=options.get("confirmation_report"))
        failed = deepcopy(self.rep)
        failed["retention_report"]["incremental_B_pass"] = False
        self.reseal(failed)
        for stage in (C, N):
            options = dict(self.prereqs(stage), replication_report=failed)
            with self.assertRaises(ValueError):
                screen.preflight_overlay_v3(stage, **options)
            with self.assertRaises(ValueError):
                screen.aggregate_overlay_v3([], self.designs[stage], stage, **options)
        self.assertEqual(self.release(replication_report=failed), "REJECTED")

    def test_native_attestation_at_all_boundaries(self):
        for field in ("compiled_binary_sha256", "native_source_sha256", "compiler_flags", "compiler_version",
                      "numpy_abi", "python_abi", "backend_id", "fallback_policy"):
            reg = deepcopy(self.reg)
            reg["native_backend"][field] = "stale"
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "native backend"):
                    matrix._preflight_seals(None, R, None, registration=reg, selection_lock=self.lock,
                                            expected_lock_digest=self.pin)
                with self.assertRaisesRegex(ValueError, "native backend"):
                    screen.aggregate_overlay_v3([], self.designs[R], R, **dict(self.prereqs(R), registration=reg))
                self.assertEqual(self.release(registration=reg), "REJECTED")
        bad = self.reseal(dict(self.cert, native_backend={}))
        self.assertEqual(self.release(certificate=bad), "REJECTED")

    def test_locked_candidate_only(self):
        parent, seal, paths = self.policies[P]
        for stage in (R, C, N):
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(ValueError, "substituted candidate"):
                    screen.preflight_overlay_v3(stage, manifest=self.designs[stage],
                                                plans=[("HEGEL_TREE", parent["config"], seal)], **self.prereqs(stage))
                with self.assertRaisesRegex(ValueError, "substitution"):
                    screen.aggregate_overlay_v3([], self.designs[stage], stage, tree_and_support_paths={P: paths},
                                                **self.prereqs(stage))
        changed = self.reseal(dict(self.cert, winner_name=P))
        self.assertEqual(self.release(certificate=changed), "REJECTED")

    def test_certificate_recomputed_at_release(self):
        for change in (
            lambda r: r.update(W_net=119),
            lambda r: r.update(cert_allocation="separate_99_95"),
            lambda r: r["incremental_certification"]["regime_reports"]["E"].update(n_episodes=479),
            lambda r: r["incremental_certification"]["regime_reports"]["R"].update(protected_harm_count=1),
            lambda r: r["incremental_certification"]["retention_report"].update(incremental_B_pass=False),
            lambda r: r["incremental_certification"].update(assignment_digest="1"*64),
        ):
            # Copy only the modified fields, retaining the immutable 2,400-cell ledger.
            bad = dict(self.cert, incremental_certification=deepcopy(self.cert["incremental_certification"]))
            change(bad)
            self.resign(bad)
            with self.subTest(change=change):
                self.assertEqual(self.release(certificate=bad), "REJECTED")

    def _json(self, name, data):
        path = self.folder / name
        path.write_text(json.dumps(data))
        return str(path)

    def test_cli_refuses_missing_receipts_before_access(self):
        reg = self._json("registration.json", self.reg)
        lock = self._json("lock.json", self.lock)
        rep = self._json("replication.json", self.rep)
        conf = self._json("confirmation.json", self.conf)
        prereq = {"--selection-lock-json": lock, "--expected-selection-lock-digest": self.pin,
                  "--replication-report-json": rep, "--confirmation-report-json": conf}
        for stage, n in ((R, 2), (C, 3), (N, 4)):
            flags = list(prereq)[:n]
            design = (["--manifest-cert-cohort", "unused", "--require-cert-manifest-sha256", "b"*64] if stage == N
                      else ["--manifest-v3", "unused"])
            for missing in flags:
                extra = [item for flag in flags if flag != missing for item in (flag, prereq[flag])]
                for mode in (["--out-jsonl", "unused"], ["--aggregate-only", "--in-jsonl", "unused",
                                                       "--summary-json", "unused-summary"]):
                    with (self.subTest(stage=stage, flag=missing, mode=mode), redirect_stderr(StringIO()),
                          patch.object(matrix, "_connect", side_effect=AssertionError("unexpected connection")),
                          patch.object(matrix, "aggregate_jsonl", side_effect=AssertionError("unexpected aggregation")),
                          self.assertRaises(SystemExit)):
                        matrix.main(["--registration-json", reg, "--partition", stage, "--incremental-overlay",
                                     "--protocol-version", "v3", *design, *extra, *mode])

    def _official_xmls(self):
        paths = []
        for i, source in enumerate(geometry.xmls()):
            path = self.folder / f"official{i}.xml"
            path.write_text(source.read())
            paths.append(str(path))
        return paths

    def test_cli_preflight_fresh_selection_and_replication(self):
        registration = self._json("reg.json", self.reg)
        base = ["--registration-json", registration, "--incremental-overlay", "--arms", "HEGEL_TREE",
                "--tree-json", str(self.artifacts[V][0]), "--leaf-support-json", str(self.artifacts[V][1]),
                "--enable-owned-revision", "--official-xmls", *self._official_xmls(), "--preflight-only"]
        (self.folder / "Town12.xodr").write_text(geometry.xodr())
        with (patch.object(matrix, "_same_worker_runtime", return_value=True),
              patch.object(matrix, "_connect", side_effect=AssertionError("unexpected connection"))):
            self.assertEqual(matrix.main([*base, "--partition", S, "--xodr-root", str(self.folder),
                                          "--manifest-v3", self._json("selection.json", self.designs[S])]), 0)
            self.assertEqual(matrix.main([*base, "--partition", R, "--allow-sealed-replication",
                                          "--manifest-criticality-v1", self._json("critical.json", self.designs[R]),
                                          "--selection-lock-json", self._json("lock.json", self.lock),
                                          "--expected-selection-lock-digest", self.pin]), 0)

    def test_cli_preflight_unopened_certification(self):
        cert = self.designs[N]
        args = ["--partition", N, "--registration-json", self._json("registration.json", self.reg),
                "--incremental-overlay", "--manifest-cert-cohort", str(self.folder / "cert_cohort_n120_unopened_manifest.json"),
                "--require-cert-file-sha256", cert["file_sha256"], "--require-cert-canonical-sha256", cert["canonical_sha256"],
                "--require-sampling-frame-digest", cert["sampling_frame_digest"],
                "--excluded-dev-digests", self.designs[C]["sha256"], self.designs[R]["sha256"],
                "--excluded-family-uids-json", self._json("excluded.json", ["synthetic-external"]),
                "--dev-criticality-manifest", self._json("critical.json", self.designs[R]),
                "--selection-lock-json", self._json("lock.json", self.lock),
                "--expected-selection-lock-digest", self.pin,
                "--replication-report-json", self._json("replication.json", self.rep),
                "--confirmation-report-json", self._json("confirmation.json", self.conf),
                "--arms", "HEGEL_TREE", "--enable-owned-revision",
                "--tree-json", str(self.artifacts[V][0]), "--leaf-support-json", str(self.artifacts[V][1])]
        with (patch.object(matrix, "_same_worker_runtime", return_value=True),
              patch.object(matrix, "_connect", side_effect=AssertionError("unexpected connection"))):
            self.assertEqual(matrix.main([*args, "--preflight-only"]), 0)

    def test_cli_confirmation_preflight_and_aggregate(self):
        reg = self._json("registration.json", self.reg)
        lock = self._json("selection-result.json", dict(
            status=self.lock["status"], automatic_stage3=False, selection_lock_v3=self.lock))
        rep = self._json("replication.json", self.rep)
        manifest = self._json("dev_manifest_v2.json", self.designs[C])
        key = self.folder / "key"
        key.write_bytes(self.key)
        official = self._official_xmls()
        args = ["--partition", C, "--official-xmls", *official,
                "--registration-json", reg, "--selection-lock-json", lock,
                "--expected-selection-lock-digest", self.pin, "--replication-report-json", rep, "--manifest-v2",
                manifest, "--incremental-overlay", "--arms", "HEGEL_TREE", "--enable-owned-revision",
                "--tree-json", str(self.artifacts[V][0]), "--leaf-support-json", str(self.artifacts[V][1])]
        with (patch.object(matrix, "_same_worker_runtime", return_value=True),
              patch.object(matrix, "_connect", side_effect=AssertionError("unexpected connection"))):
            self.assertEqual(matrix.main([*args, "--preflight-only"]), 0)
            summary = self.folder / "summary.json"
            self.assertEqual(matrix.main([*args, "--aggregate-only", "--in-jsonl", *map(str, self.refs(C)),
                                          str(self.files[C, V]), "--summary-json", str(summary),
                                          "--signing-key-file", str(key)]), 0)
            self.assertEqual(json.loads(summary.read_text()), self.conf)

    def test_v2_pin_is_unchanged(self):
        self.assertEqual(tree_promotion.OVERLAY_PROTOCOL_V2_DIGEST,
                         "a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c")
        self.assertNotEqual(tree_promotion.OVERLAY_PROTOCOL_V2_DIGEST, screen.OVERLAY_PROTOCOL_V3_DIGEST)
        self.assertEqual(tree_promotion.OVERLAY_PROTOCOL_V2_SPEC["retention"]["binding"],
                         ("unopened_confirmation", "certification"))
        proof = screen.execution_equivalence(screen.PROJECT, new_commit="693b47ce7c0f3561c8d59f8a45c72bae1812921e")
        self.assertEqual(proof["runtime_dependency_digest"],
                         "c63dd563abf48ef2a941ed2889d025aa088c7c1728182d958869ce11414a5051")
