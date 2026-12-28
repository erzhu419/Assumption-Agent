"""Offline parent/successor acquisition with real worker receipts and a scripted CARLA world."""
from copy import deepcopy
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hegel_contingency import overlay_screen, overlay_v3
from hegel_contingency.tree_compile import compile_tree
import test_turn8_determinism_and_shared_prefix as fixtures


matrix = fixtures.matrix
TREE, PARENT, SUCCESSOR = "HEGEL_TREE", "empty_v3_T1", "V4.2"
BASELINE, AGREE, DRIFT, CONTACT = 0, 17, 49, 50


def _tree_files(folder):
    tree = dict(schema="hegel-tree/1", library_version="v3",
                root=dict(leaf=matrix.bank.continuation_action("FULL_ADMISSIBLE")))
    compiled = compile_tree(tree, library_version="v3")
    leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_families=4, n_independent_roots=4,
                n_towns=2, n_distinct_towns=2, category=["tree"], dimensions=["heavy"],
                center=[1.], shrinkage=.2, covariance=[[.01]], enter_radius=2., exit_radius=4.)
    support = dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                   leaves={"": leaf})
    return (fixtures.loop._write(folder / "tree.json", tree),
            fixtures.loop._write(folder / "support.json", support))


def _observe(episode):
    run = episode.run
    tick = len(run["decisions"])
    root = episode.root_id
    # With an occluder both trees brake at 65. A pedestrian at 122 makes only the successor
    # take the protective handoff at 123, after the simulated PhysX drift.
    reveal = root in (DRIFT, CONTACT) and tick == 122
    occluded = root != BASELINE and (tick == 65 or 113 <= tick <= 124) and not reveal
    wobble = (root in (DRIFT, CONTACT) and tick == 116 and run["config"].get("enable_owned_revision")
              and not run["physx_t0_retries"])
    if wobble and root == CONTACT:
        run["collisions"].append(dict(frame=episode.frame, actor_id=1, other_actor_id=2))
    step = fixtures.step(tick, gap=25. if occluded else None, hazard=18. if reveal else None,
                         v=13.00000046 if wobble else 13.)
    step["ego"].update(fixtures.LANE)
    speed = next(p for p in step["packets"] if p["sensor"] == "speed")
    speed["digest"] = matrix.make_packet_digest(step["ego"])
    return step, {2}


class TestParentSharedPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        world = fixtures.MatrixCollectionTests()
        world.setUp()
        cls.addClassCleanup(world.doCleanups)
        cls.folder = world.folder
        env = patch.dict(os.environ, HC_NATIVE_CACHE_DIR=str(world.folder / "native"),
                         HC_LATTICE_BACKEND="c99_lattice_v1", HC_REQUIRE_NATIVE_BACKEND="1")
        env.start()
        cls.addClassCleanup(env.stop)
        tree, support = _tree_files(world.folder)
        # Deliberately put the successor and B5 before the frozen parent.
        names = (SUCCESSOR, "B5", PARENT, "B0_emg", "B0")
        cls.paths = {name: world.folder / (name + ".jsonl") for name in names}
        entries = []
        for name in names:
            entry = dict(label=name, arm=name, out_jsonl=str(cls.paths[name]),
                         library_version="v2" if name == "B5" else "v3")
            if name in (PARENT, SUCCESSOR):
                entry.update(arm=TREE, tree_json=str(tree), leaf_support_json=str(support))
            if name == SUCCESSOR:
                entry.update(enable_owned_revision=True, enable_protective_handoff=True)
            entries.append(entry)
        batch = fixtures.loop._write(world.folder / "batch.json", dict(schema="arm-batch/1", entries=entries))
        profile = matrix.criticality.STRATA["S0"]
        roots = (BASELINE, AGREE, DRIFT, CONTACT)
        scenarios = [dict(root_id=i, corridor_uid="c", family_uid="family", partition="selection_v3",
                          mechanism="adj_cut_in", prehistory_s=3.5, criticality_stratum="S0",
                          criticality_profile=profile) for i in roots]
        manifest = dict(sha256="a" * 64, corridors=[dict(corridor_uid="c", town="Town06")], scenarios=scenarios)
        design_path = fixtures.loop._write(world.folder / "manifest.json", manifest)
        reg = dict(schema="turn10-overlay-registration-v3/1", follower_cohort="continuous_gap_delayed",
                   policy_bindings={}, active_seals={})
        reg_path = fixtures.loop._write(world.folder / "reg.json", reg)

        def preflight(plans, registration, **kwargs):
            # Bind the synthetic registration to the isolated workers' reset receipts.
            for name, (arm, config, seal) in zip(names, plans or ()):
                script = matrix.__file__ if arm == TREE else matrix.WORKER_SCRIPT
                with matrix.WorkerProcessClient(sys.executable, script) as worker:
                    ack = worker.request(dict(cmd="reset", mode="contingency", episode_id="episode", config=config))
                reg["policy_bindings"][name] = dict(settings=seal["settings"])
                reg["active_seals"][name] = matrix._recorded_seal(arm, dict(ack, config=config), seal).digest()
            registration.update(reg)

        def setup(e):
            approach = profile["ego_speed_mps"] * profile["prehistory_s"]
            e.position = lambda actor: (approach + 56., 0.)
            e.run.update(reference_m=approach, criticality_stratum="S0", criticality_profile=profile,
                         include_lane_geometry=e.geometry)

        cls.rollouts, cls.replays = [], []
        rollout, replay = matrix._rollout, matrix._try_shared_prefix_reuse

        def live(e, root, *args, **kwargs):
            e.root_id = root["root_id"]
            config = e.run["config"]
            name = config["arm"]
            if name == TREE:
                name = SUCCESSOR if config.get("enable_owned_revision") else PARENT
            cls.rollouts.append((root["root_id"], name, [r[0] for r in kwargs.get("prefix_refs", ())]))
            return rollout(e, root, *args, **kwargs)

        def reuse(entry, root, name, regime, timing, plan, ref, *args, **kwargs):
            if plan.config.get("enable_owned_revision"):
                cls.replays.append((root["root_id"], ref["arm"]))
            return replay(entry, root, name, regime, timing, plan, ref, *args, **kwargs)

        # Run just E for these synthetic assignments. Keep the real rollout,
        # worker IPC, feedback, retry loop, publication and direct edge checks.
        with (world._scripted_world("E", on_setup=setup),
              patch.object(matrix, "_allowed_regimes", return_value={"E"}),
              patch.object(matrix, "_preflight_seals", preflight),
              patch.object(matrix, "_corridor_observation", _observe),
              patch.object(matrix, "_try_shared_prefix_reuse", reuse)):
            world._collect("--arm-batch-json", str(batch), "--partition", "selection_v3",
                           "--manifest-v3", str(design_path), "--registration-json", str(reg_path),
                           "--incremental-overlay", "--roots", ":", rollout=live)
        cls.rows = {name: {row["root_id"]: row for row in matrix.iter_jsonl(path)}
                    for name, path in cls.paths.items()}
        design = overlay_screen.OverlayPanelV3("selection_v3", manifest, reg)
        design.expected = {(str(i), "E", "exogenous") for i in roots}
        supports = {name: overlay_screen.verify_support(cls.rows[name][AGREE]["seal"]["settings"], (tree, support))
                    for name in (PARENT, SUCCESSOR)}
        refs = [cls.paths[name] for name in ("B0", "B0_emg", "B5")]
        panels = overlay_v3._selection_panels(design, refs, cls.paths, supports)
        cls.ledger = overlay_v3._episode_ledger(design, panels, support_ok=True)

    def test_verify_distinct_trees_and_reject_invalid_pairs(self):
        def verify(rows, ref_arm=TREE):
            matrix._verify_shared_prefix(rows, False, False, ref_arm, TREE)

        parent, candidate = (self.rows[name][AGREE] for name in (PARENT, SUCCESSOR))
        verify([parent, candidate])
        for rows in ([parent], [parent, parent], [parent, dict(candidate, seal=parent["seal"])],
                     [self.rows["B0_emg"][AGREE], candidate]):
            with self.assertRaisesRegex(ValueError, "distinct HEGEL_TREE"):
                verify(rows)
        with self.assertRaisesRegex(ValueError, "episode or sources"):
            verify([parent, dict(candidate, root_id=DRIFT)])
        with self.assertRaisesRegex(ValueError, "unsupported shared prefix pair"):
            verify([self.rows["B5"][AGREE], candidate], "B5")
        with self.assertRaisesRegex(ValueError, "failed direct HEGEL_TREE coupling"):
            verify([self.rows[PARENT][DRIFT], self.rows[SUCCESSOR][DRIFT]])
        changed = deepcopy(candidate)
        changed["run"]["decisions"][116]["observation"]["ego"]["speed_mps"] += 4.6e-7
        with self.assertRaises(ValueError):
            verify([parent, changed])

    def test_only_unpublished_candidate_can_lack_attempt_uid(self):
        parent, candidate = (dict(self.rows[name][AGREE]) for name in (PARENT, SUCCESSOR))
        candidate.pop("attempt_uid")
        matrix._verify_shared_prefix([parent, candidate], False, False, TREE, TREE)
        path = self.folder / "missing-uid.jsonl"
        path.write_text(matrix.encode_msg(candidate))
        with self.assertRaisesRegex(ValueError, "PASS attempt UID"):
            matrix._load_panels([path])
        parent.pop("attempt_uid")
        with self.assertRaisesRegex(ValueError, "PASS attempt UID"):
            matrix._verify_shared_prefix([parent, candidate], False, False, TREE, TREE)

    def test_worker_replay_and_isolated_verification(self):
        pool = matrix._WorkerPool()
        self.addCleanup(pool.close_all)
        candidate = self.rows[SUCCESSOR][AGREE]
        plan = SimpleNamespace(arm=TREE, seal=candidate["seal"], config=candidate["run"]["config"])
        digest = matrix._recorded_seal(TREE, candidate["run"], plan.seal).digest()
        entry = SimpleNamespace(worker_python=sys.executable, protocol_version="v3", include_lane_geometry=True,
                                follower_cohort=candidate["run"]["follower_cohort"],
                                v3_reset_pins={TREE: (plan.seal, digest)})

        def reuse(ref):
            return matrix._try_shared_prefix_reuse(
                entry, ref["root"], "candidate", "E", "exogenous", plan, ref, fixtures.VERSIONS,
                ref["run"]["source_manifest_digest"], pool)

        parent = self.rows[PARENT][AGREE]
        self.assertIsNone(reuse(candidate))
        self.assertIsNone(reuse(self.rows["B0_emg"][AGREE]))
        self.assertIsNone(reuse(self.rows[PARENT][DRIFT]))
        with patch.object(matrix, "sys", SimpleNamespace(version_info=(3, 8))):
            row = reuse(parent)
        shared = row["run"]["shared_prefix_execution"]
        self.assertEqual(shared["reference_arm"], TREE)
        self.assertEqual(shared["reference_seal_digest"], matrix.make_packet_digest(parent["seal"]))
        self.assertIs(shared["carla_rollout_reused"], True)
        self.assertEqual(shared["verified_ticks"], 157)
        self.assertEqual(row["seal"], plan.seal)
        self.assertNotEqual(row["run"]["settings_digest"], parent["run"]["settings_digest"])

    def _check_edges(self, root, divergence):
        episode = self.ledger[f"{root}/E/exogenous"]
        arms, edges = episode["arms"], episode["edges"]
        self.assertEqual(edges["emergency_to_candidate"]["first_divergence_tick"], 65)
        left, right = arms["parent"], arms[TREE]
        parent, candidate = (overlay_v3._outcome(f"{root}/E/exogenous", "family", "E", arm)
                             for arm in (left, right))
        direct = overlay_v3._edge(edges["parent_to_candidate"], parent, candidate, left, right)
        self.assertTrue(direct.coupled_through_divergence)
        self.assertEqual(direct.first_divergence_tick, divergence)

    def test_emergency_reuse_takes_priority_over_parent(self):
        self.assertEqual([arm for root, arm in self.replays if root == BASELINE], ["B0_emg"])
        for name in (PARENT, SUCCESSOR):
            shared = self.rows[name][BASELINE]["run"]["shared_prefix_execution"]
            self.assertEqual(shared["reference_arm"], "B0_emg")

    def test_parent_reuse_after_emergency_divergence(self):
        self.assertEqual([arm for root, arm in self.replays if root == AGREE], ["B0_emg", TREE])
        self.assertEqual([(name, refs) for root, name, refs in self.rollouts if root == AGREE],
                         [("B0", []), (PARENT, ["B0", "B0_emg"]), ("B5", ["B0"])])
        run = self.rows[SUCCESSOR][AGREE]["run"]
        self.assertEqual(run["shared_prefix_execution"]["reference_arm"], TREE)
        self.assertIs(run["shared_prefix_execution"]["carla_rollout_reused"], True)
        self._check_edges(AGREE, None)

    def test_parent_prefix_retries_contact_free_wobble(self):
        refs = ["B0", "B0_emg", "parent_HEGEL_TREE"]
        self.assertEqual([r for i, name, r in self.rollouts if i == DRIFT and name == SUCCESSOR], [refs, refs])
        retry = self.rows[SUCCESSOR][DRIFT]
        self.assertEqual((retry["status"], retry["run"]["physx_t0_retries"]), ("PASS", 1))
        attempt, = retry["run"]["discarded_retry_attempts"]
        self.assertEqual(attempt["reason"], "pre-divergence parent_HEGEL_TREE observation mismatch at tick 116")
        self.assertEqual((attempt["ticks"], attempt["collisions"], attempt["scene_contacts"]), (116, 0, 0))
        self._check_edges(DRIFT, 123)

    def test_collision_during_wobble_blocks_retry(self):
        self.assertEqual([r for i, name, r in self.rollouts if i == CONTACT and name == SUCCESSOR],
                         [["B0", "B0_emg", "parent_HEGEL_TREE"]])
        hit = self.rows[SUCCESSOR][CONTACT]
        self.assertEqual((hit["status"], hit["safe"], hit["run"]["physx_t0_retries"]), ("PASS", False, 0))
        self.assertEqual(len(hit["run"]["collisions"]), 1)
        self.assertNotIn("discarded_retry_attempts", hit["run"])
        self.assertEqual(self.ledger[f"{CONTACT}/E/exogenous"]["edges"]["parent_to_candidate"]["reason"],
                         "observation_mismatch")


if __name__ == "__main__":
    unittest.main()
