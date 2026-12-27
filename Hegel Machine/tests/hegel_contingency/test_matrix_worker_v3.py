"""Offline matrix regressions with real reset receipts and no CARLA server."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import run_carla_dev12_matrix as matrix


class MatrixWorkerV3Tests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        environment = patch.dict(os.environ, HC_NATIVE_CACHE_DIR=folder.name,
                                 HC_LATTICE_BACKEND="c99_lattice_v1", HC_REQUIRE_NATIVE_BACKEND="1")
        environment.start()
        self.addCleanup(environment.stop)
        self.reg = dict(schema="turn10-overlay-registration-v3/1", follower_cohort="continuous_gap_delayed")
        self.reg_path = self.write("reg.json", self.reg)

    def write(self, name, doc):
        path = self.folder / name
        path.write_text(matrix.encode_msg(doc))
        return path

    @staticmethod
    def policy(arm, *flags):
        config = matrix._policy_config(matrix._matrix_parser().parse_args(flags), arm)
        seal = matrix.policy_seal(arm, config)
        ack = UnifiedPolicyWorkerServer().handle(dict(cmd="reset", mode="contingency",
                                                      episode_id="test", config=config))
        digest = matrix._recorded_seal(arm, dict(ack, config=config), seal).digest()
        return config, seal, ack, digest

    def selection_flags(self):
        manifest = self.write("manifest.json", dict(
            sha256="a" * 64, corridors=[dict(corridor_uid="c", town="Town06")],
            scenarios=[dict(corridor_uid="c", partition="selection_v3", mechanism="occ_ped_dart", root_id=0)]))
        return ["--partition", "selection_v3", "--manifest-v3", str(manifest),
                "--registration-json", str(self.reg_path), "--incremental-overlay"]

    def test_post_preflight_reset_change_aborts_before_observation_and_emits_no_pass(self):
        config, seal, ack, digest = self.policy("B0")
        self.reg.update(policy_bindings={"B0": dict(settings=seal["settings"])}, active_seals={"B0": digest})
        self.write("reg.json", self.reg)
        worker = Mock()

        @contextmanager
        def episode(api, client, world, entry, root, run, **kwargs):
            self.assertTrue(matrix._include_lane_geometry(entry, run["config"]))
            self.assertEqual(entry.follower_cohort, self.reg["follower_cohort"])
            yield SimpleNamespace(run=run, worker_python=sys.executable, worker_pool=entry.worker_pool,
                                  policy_args=entry, frame=0, position=lambda ego: (0., 0.), ego=None)

        def setup(e, root, tight):
            matrix._Episode.policy(e, "contingency", e.run["config"])
            worker.request(dict(cmd="step"))
            self.fail("policy tick after invalid worker reset")

        wrong = dict(ack["native_backend"], backend_id="python_reference", fallback_policy="auto_fallback_python")
        missing = {k: v for k, v in ack.items() if k != "native_backend"}
        for i, changed in enumerate((missing, dict(ack, native_backend=wrong), dict(ack, settings_digest="f" * 64),
                                     dict(ack, native_backend=dict(ack["native_backend"], numpy_abi="wrong")))):
            worker.reset_mock()
            worker.request.return_value = changed
            shard = self.folder / ("run%d.jsonl" % i)
            with (self.subTest(case=i), redirect_stdout(StringIO()),
                  patch.object(matrix, "_preflight_seals") as preflight,
                  patch.object(matrix, "_plan_seals", return_value=({"B0": config}, {"B0": seal})),
                  patch.object(matrix, "_connect", return_value=(None, None, {})),
                  patch.object(matrix, "_load_rollout_town"),
                  patch.object(matrix._WorkerPool, "acquire", return_value=worker),
                  patch.object(matrix, "_episode", episode), patch.object(matrix, "_setup", setup),
                  self.assertRaisesRegex(ValueError, "native backend|settings_digest")):
                matrix.main([*self.selection_flags(), "--arms", "B0", "--out-jsonl", str(shard)])
            self.assertEqual(preflight.call_count, 2)
            self.assertEqual([c.args[0]["cmd"] for c in worker.request.call_args_list], ["reset"])
            self.assertEqual([r["status"] for r in matrix.iter_jsonl(shard)], ["FAIL"])

    def test_reset_must_acknowledge_registered_library_version(self):
        for arm, version in (("B0_emg", "v3"), ("B5", "v2"), ("HEGEL_TREE", "v3")):
            config, seal, ack, digest = self.policy(arm, "--library-version", version)
            args = SimpleNamespace(v3_reset_pins={arm: (seal, digest)})
            matrix._verify_v3_reset(args, config, ack)
            for changed in (dict(ack, library_version="v99"), {k: v for k, v in ack.items() if k != "library_version"}):
                with self.subTest(arm=arm, value=changed.get("library_version")), self.assertRaisesRegex(
                        ValueError, "library_version"):
                    matrix._verify_v3_reset(args, config, changed)

    def test_shared_prefix_rechecks_full_registered_seal_before_first_replayed_tick(self):
        config, seal, ack, digest = self.policy("B0_emg")
        plan = SimpleNamespace(arm="B0_emg", config=config, seal=seal)
        entry = SimpleNamespace(worker_python=sys.executable, protocol_version="v3", include_lane_geometry=True,
                                v3_reset_pins={"B0_emg": (seal, digest)})
        pool = Mock()
        worker = pool.acquire.return_value
        worker.request.return_value = ack
        run = {}
        matrix._reset_policy(worker, run, "contingency", config, args=entry)
        self.assertTrue(run["include_lane_geometry"])
        for receipt, expected in ((dict(ack, native_backend={}), digest), (ack, "0" * 64)):
            worker.reset_mock()
            worker.request.return_value = receipt
            entry.v3_reset_pins["B0_emg"] = seal, expected
            with (patch.object(matrix, "_prefix_decisions", return_value=[dict(observation={}, receipt={})]),
                  self.assertRaisesRegex(ValueError, "native backend|registered v3 policy seal")):
                matrix._try_shared_prefix_reuse(entry, {}, "test", "E", "exogenous", plan,
                                                dict(run={}, arm="B0"), {}, "a" * 64, pool)
            self.assertEqual([c.args[0]["cmd"] for c in worker.request.call_args_list], ["reset"])
            self.assertFalse(pool.release.call_args.kwargs["healthy"])

    def test_worker_python_controls_aggregation_and_does_not_recurse(self):
        flags = ["--partition", "unopened_confirmation", "--manifest-v2", "dev.json",
                 "--registration-json", str(self.reg_path), "--selection-lock-json", "lock.json",
                 "--expected-selection-lock-digest", "a" * 64, "--replication-report-json", "rep.json",
                 "--incremental-overlay", "--signing-key-file", "seed.bin", "--worker-python", "worker3.11",
                 "--aggregate-only", "--in-jsonl", "confirmation.jsonl", "--summary-json", "summary.json"]
        with patch.object(matrix.subprocess, "run") as launch, patch.object(matrix, "aggregate_jsonl") as aggregate:
            self.assertEqual(matrix.main(flags), 0)
            aggregate.assert_not_called()
            launch.assert_called_once()
            command = launch.call_args.args[0]
            self.assertEqual(command[:4], ["worker3.11", "-I", "-B", "-u"])
            self.assertEqual(command[command.index("--regimes") + 1], "E,N,R,E_R,T")
            self.assertEqual(command[command.index("--signing-key-file") + 1], "seed.bin")
            env = launch.call_args.kwargs["env"]
            self.assertEqual(env, dict(matrix.worker_environment(), HC_V3_AGG_IN_WORKER="1"))
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(matrix.main(command[5:]), 0)
            launch.assert_called_once()
            aggregate.assert_called_once()
            self.assertEqual(aggregate.call_args.kwargs["follower_cohort"], "continuous_gap_delayed")

    def test_batch_cannot_disable_v3_lane_geometry(self):
        batch = self.write("batch.json", dict(schema="arm-batch/1", entries=[
            dict(arm="B5", label="B5", out_jsonl=str(self.folder / "b5.jsonl"), include_lane_geometry=False)]))
        with patch.object(matrix, "_connect") as connect, self.assertRaisesRegex(ValueError, "include_lane_geometry"):
            matrix.main([*self.selection_flags(), "--arm-batch-json", str(batch), "--preflight-only"])
        connect.assert_not_called()

    def test_t0_rejects_all_sealed_development_references_and_mixed_policy_or_source(self):
        config, seal, ack, _ = self.policy("B0")
        root = dict(root_id=0, partition="discover", source_manifest_digest="a" * 64)
        run = dict(ack, config=config, source_manifest_digest="a" * 64, decisions=[dict(observation={})])
        row = dict(root=root, root_id=0, status="PASS", timing="exogenous", regime="E", arm="B0", run=run, seal=seal)
        options = dict(expected_roots={0: root}, expected_b0_seal=seal)
        self.assertTrue(matrix._load_t0_reference(self.write("ref.jsonl", row), **options))
        changed = dict(row, root=dict(root, source_manifest_digest="d"*64),
                       run=dict(run, source_manifest_digest="d"*64))
        with self.assertRaisesRegex(ValueError, "SEALED_WITNESS"):
            matrix._load_t0_reference([self.write("ref.jsonl", row), self.write("other.jsonl", changed)])
        self.assertIn("selection_v3", matrix.SEALED_PARTITIONS)
        for stage in matrix.SEALED_PARTITIONS:
            for location in (None, "root", "run"):
                changed = deepcopy(row)
                (changed[location] if location else changed)["partition"] = stage
                with self.subTest(stage=stage, location=location), self.assertRaisesRegex(ValueError, "SEALED_WITNESS"):
                    matrix._load_t0_reference(self.write("ref.jsonl", changed))
        for changed in (dict(row, partition="dev_criticality"), dict(row, run=dict(run, source_manifest_digest="x")),
                        dict(row, seal=dict(seal, code_commit="a" * 40)), dict(row, run=dict(run, config={"arm": "B5"}))):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS"):
                matrix._load_t0_reference(self.write("ref.jsonl", changed), **options)
