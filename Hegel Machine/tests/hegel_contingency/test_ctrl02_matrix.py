"""Offline CTRL-02 matrix configuration, reset and seal checks."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import run_carla_dev12_matrix as matrix


class TestRevisionYieldMatrix(unittest.TestCase):
    def test_cli_worker_and_recorded_seal(self):
        flags = ["--out-jsonl", "unused.jsonl", "--library-version", "v3",
                 "--arms", "B0_emg,HEGEL_TREE", "--enable-owned-revision"]
        digests = []
        for enabled in (False, True):
            with patch.object(matrix, "_collect_matrix") as collect:
                matrix.main(flags + (["--revision-yield-bank"] if enabled else []))
                (args, arms), = collect.call_args.args[1]
            self.assertEqual(arms, ["B0_emg", "HEGEL_TREE"])
            self.assertNotIn("revision_yield_bank", matrix._policy_config(args, "B0_emg"))
            config = matrix._policy_config(args, "HEGEL_TREE")
            self.assertIs(config.get("revision_yield_bank"), True if enabled else None)
            seal = matrix.policy_seal("HEGEL_TREE", config)
            worker = matrix._tree_worker()
            ack = worker.handle(dict(cmd="reset", episode_id="test", mode="contingency", config=config))
            self.assertIs(worker.executor.revision_yield_bank, enabled)
            self.assertEqual("revision_yield_bank" in worker.executor.settings, enabled)
            recorded = matrix._recorded_seal("HEGEL_TREE", dict(ack, config=config), seal)
            digests.append((ack["settings_digest"], recorded.digest()))
        for standard, extended in zip(*digests):
            self.assertNotEqual(standard, extended)

    def test_batch_per_arm_opt_in(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch.json"
            entries = [dict(label=label, arm="HEGEL_TREE", out_jsonl=str(Path(tmp) / (label + ".jsonl")),
                            enable_owned_revision=rev, enable_protective_handoff=hand, revision_yield_bank=extended)
                       for label, rev, hand, extended in (("C00", False, False, False), ("C01", False, True, False),
                                                          ("C10", True, False, False), ("C10_p2", True, False, True),
                                                          ("C11_p2", True, True, True))]
            path.write_text(json.dumps(dict(schema="arm-batch/1", entries=entries)))
            with patch.object(matrix, "_collect_matrix") as collect:
                matrix.main(["--arm-batch-json", str(path)])
            configs = [matrix._policy_config(entry, arm) for entry, (arm,) in collect.call_args.args[1]]
            self.assertEqual([c.get("revision_yield_bank") for c in configs], [None, None, None, True, True])
            self.assertEqual(configs[3], dict(configs[2], revision_yield_bank=True))
            self.assertEqual(configs[4], dict(configs[3], enable_protective_handoff=True))

    def test_invalid_yield_options_rejected_before_collection(self):
        with TemporaryDirectory() as tmp, patch.object(matrix, "_collect_matrix") as collect:
            for flags in (["--arms", "HEGEL_TREE"], ["--arms", "B5", "--enable-owned-revision"]):
                with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                    matrix.main(["--revision-yield-bank", "--out-jsonl", "unused.jsonl", *flags])
                self.assertIn("revision_yield_bank requires", error.getvalue())
            path = Path(tmp) / "batch.json"
            row = dict(label="bad", arm="HEGEL_TREE", out_jsonl=str(Path(tmp) / "bad.jsonl"),
                       revision_yield_bank=True, enable_owned_revision=True)
            for override in (dict(enable_owned_revision=False), dict(arm="B5"),
                             dict(revision_yield_bank=None), dict(revision_yield_bank=1),
                             dict(revision_yield_bank="true")):
                path.write_text(json.dumps(dict(schema="arm-batch/1", entries=[dict(row, **override)])))
                with self.subTest(override=override), self.assertRaisesRegex(ValueError, "revision_yield_bank"):
                    matrix.main(["--arm-batch-json", str(path)])
            collect.assert_not_called()
