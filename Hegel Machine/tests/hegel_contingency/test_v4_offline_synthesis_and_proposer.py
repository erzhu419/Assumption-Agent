"""Offline Stream A contracts using synthetic prefixes and a local model double."""
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency import offline_synthesis as synth, tree_proposer as dsl
from hegel_contingency.locus_features import (
    DetectionBox, FEATURE_INDEX, FrameDetections, extract_causal_locus_tensor,
)
from hegel_contingency.receipts import canonical_digest


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ("scene_mechanism", "t_critical", "bvid", "town", "regime")
EVIDENCE = canonical_digest({"fixture": "synthetic"})


def script(name):
    path = ROOT / "scripts/hegel_contingency" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(module)
    return module


def training_rows():
    rows = []
    for pair in range(12):
        for y in (1, 0):
            key = f"private-{pair}-{y}"
            box = DetectionBox(.4, .3, .55, .65 + pair / 100, "heavy_occluder" if y else "vehicle")
            rows.append(dict(split="train", y=y, pair_id=f"pair-{pair}", split_group="root-" + key,
                             event_id="event-" + key, record_id=key, t_decision=2.,
                             frames=[FrameDetections(i, [box]) for i in range(16)]))
    return rows


def split_patch(tree=dsl.EMPTY_TREE, target="", feature="heavy", ge=1):
    return dict(schema="tree-patch/1", parent=dsl.tree_digest(tree), evidence=EVIDENCE,
                op="SPLIT", target=target, test=dict(feature=feature, ge=ge),
                no=dict(mode="PASS"), yes=dict(mode="PREP", dv="LIGHT", lat="ZERO",
                                              duration="FULL", gate="STANDARD"))


class Gate0ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = script("run_bilibili_gate0a")

    def test_archived_gate_results(self):
        text = (ROOT / "docs/hegel_contingency/GATE0A_BILIBILI_REPORT.md").read_text(encoding="utf8")
        report = text.replace("**", "").replace("`", "")
        self.assertIn("5,751 evaluated pairs", report)
        for model, auroc in (("b3_only", "0.5820"), ("temporal_residual", "0.5684"), ("static_t15", "0.5396")):
            self.assertIn(f"{model} | {auroc} |", report)
        self.assertIn("physical_grid_survivors | 5 ", report)

    def panel(self, end, *options):
        records = [dict(record_id=str(i), event_id=str(i), split_group=str(i), episode=i,
                        ego_front_traffic=True, clean_start=.1, clean_end=end, event_peak_sec=peak,
                        context=dict(lighting_prefix="day", scene_mechanism=i, hud_speed=10 * i))
                   for i, peak in enumerate((3.6, .5))]
        with patch.object(Path, "rglob", return_value=[Path("g5a.jsonl")]), \
                patch.object(self.gate, "_records", return_value=records), \
                patch.object(self.gate, "write_json"):
            return self.gate.matched_panel(self.gate.parse_args(options))

    def test_prefix_matching_and_legacy_replay(self):
        self.assertTrue({"scene_mechanism", "hud_speed"}.isdisjoint(self.gate.MATCH_CONTEXT))
        case, quiet = self.panel(4.1)
        self.assertEqual(case["context"], {"lighting_prefix": "day"})
        self.assertEqual(case["context"], quiet["context"])
        self.assertRegex(case["proposer_id"], "^[a-f0-9]{64}$")
        with self.assertRaisesRegex(ValueError, "no N2 matches"):
            self.panel(4.1, "--legacy-match-context")

    def test_full_exclusion_followup_includes_exact_endpoint(self):
        self.assertEqual(self.panel(5.099)[1]["remaining"], 3.499)
        with self.assertRaisesRegex(ValueError, "no N2 matches"):
            self.panel(5.099, "--full-exclusion-followup")
        self.assertEqual(self.panel(5.1, "--full-exclusion-followup")[1]["remaining"], 3.5)

    def test_gate_exports_model_modes_and_lineage(self):
        rows = []
        for split in ("train", "dev", "holdout"):
            for r in training_rows()[:8]:
                row = dict(r, era=0, split=split, detection_key=split + r["record_id"])
                for key in ("event_id", "record_id", "split_group", "pair_id"):
                    row[key] = split + r[key]
                row["proposer_id"] = self.gate.opaque_proposer_id(row)
                rows.append(row)
        manifest = self.gate.split_components(rows)
        self.assertEqual(len(manifest["components"]), len(rows) // 2)
        self.assertCountEqual([r["detection_key"] for r in manifest["rows"]],
                              [r["detection_key"] for r in rows])
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            self.gate.split_components([rows[0], dict(rows[1], split="dev")])
        modes = {"b3_only": "b3_only", "static_t15": "static_t15", "b3_residual": "temporal_residual"}
        with TemporaryDirectory() as tmp, patch.object(self.gate.placebo_suite, "run_full_placebo_suite"):
            self.gate.fit_and_evaluate(rows, Path(tmp))
            for stem, mode in modes.items():
                model = self.gate.B3ResidualModel.load(Path(tmp) / f"{stem}_model.json")
                self.assertEqual(model.mode, mode)

    def test_cli_rejects_eval_paths_before_io(self):
        cli = script("run_offline_t0_synthesis")
        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
            cli.main(["--matched-panel", "absent", "--causal-dets", "absent",
                      "--g5b", "halos-366/ground.jsonl", "--out-dir", "absent"])

    def test_codex_backend_uses_isolated_read_only_sessions(self):
        cli = script("run_offline_t0_synthesis")
        answer = json.dumps(split_patch())
        event = {"type": "item.completed", "item": {"type": "agent_message", "text": answer}}
        with patch.object(cli.subprocess, "run") as run:
            run.return_value.stdout = json.dumps(event)
            self.assertEqual(cli._codex_cli("sanitized"), answer)
            command = run.call_args.args[0]
            self.assertEqual(command[:4], ["codex", "exec", "-m", "gpt-6.3-astra"])
            self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
            self.assertIn("--ephemeral", command)
            self.assertEqual(run.call_args.kwargs["input"], "sanitized")
            self.assertNotEqual(Path(run.call_args.kwargs["cwd"]), Path.cwd())
            event["item"]["type"] = "command_execution"
            run.return_value.stdout = json.dumps(event)
            with self.assertRaisesRegex(ValueError, "unexpected tool activity"):
                cli._codex_cli("sanitized")

    def test_cli_joins_evaluated_train_by_key_and_seals_artifacts(self):
        cli = script("run_offline_t0_synthesis")
        rows, cache = training_rows(), []
        for i, row in enumerate(rows):
            frames = row.pop("frames")
            row.update(status="evaluated", detection_key=f"d{i}", proposer_id=self.gate.opaque_proposer_id(row))
            if i >= 22:
                row["split"] = "holdout"
            elif i >= 20:
                row["status"] = "pts_rejected"
                del row["detection_key"]
            else:
                cache.append(json.dumps(dict(key=row["detection_key"], frames=[f.to_dict() for f in frames])))
        with TemporaryDirectory() as tmp:
            panel, dets, out = (Path(tmp) / name for name in ("panel.json", "dets.jsonl", "out"))
            panel.write_text(json.dumps({"rows": rows}), encoding="utf8")
            dets.write_text("\n".join(reversed(cache)), encoding="utf8")
            args = ["--matched-panel", str(panel), "--causal-dets", str(dets),
                    "--out-dir", str(out), "--min-group-support", "2"]
            for name, data in (("g5a", {"scene_mechanism": 7}), ("g5b", {"t_critical": 3.})):
                path = Path(tmp) / (name + ".jsonl")
                path.write_text(json.dumps(dict(data, record_id=rows[0]["record_id"])), encoding="utf8")
                args.extend(["--" + name, str(path)])
            with patch.object(cli, "_codex_cli") as model, patch("builtins.print"), \
                    patch.object(synth, "synthesize_t0_video", wraps=synth.synthesize_t0_video) as fit:
                cli.main(args)
                model.assert_not_called()
            joined = fit.call_args.args[0]
            self.assertEqual(len(joined), 20)
            self.assertEqual(set(joined[0]["source_evidence"]), {"g5a", "g5b"})
            self.assertTrue(all(synth.CausalPrefixView.from_row(r).front["heavy"] == r["y"] for r in joined))
            audit = json.loads((out / "t0_provenance.json").read_bytes())
            seal = audit.pop("seal_digest")
            self.assertEqual(seal, canonical_digest(audit))
            self.assertEqual(len(audit["components"]), 10)
            self.assertCountEqual(audit["artifact_sha256"], ["t0_video.json", "t0_permuted.json",
                                  "t0_text_only.json", "t0_empty.json", "t0_evidence_ledger.json"])
            for name, digest in audit["artifact_sha256"].items():
                self.assertEqual(sha256((out / name).read_bytes()).hexdigest(), digest)
            dets.write_text("\n".join(cache[:-1]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "missing train detection_key"):
                cli.main(args)


class SynthesisTests(unittest.TestCase):
    def test_source_metadata_cannot_affect_prefix_or_clustering(self):
        rows = training_rows()
        labeled = [dict(row, scene_mechanism=7, t_critical=5., bvid="BV1234567890",
                        town="Town06", regime="E") for row in rows]
        source = synth.SourceEvidenceView.from_row(labeled[0])
        causal = synth.CausalPrefixView.from_row(labeled[0])
        self.assertEqual(source.record["scene_mechanism"], 7)
        self.assertEqual(causal, synth.CausalPrefixView.from_frames(rows[0]["frames"]))
        self.assertEqual(causal.front["heavy"], 1)
        self.assertTrue(set(causal.front) <= dsl.FRONT)
        self.assertEqual(synth.cluster_source_prefixes(rows), synth.cluster_source_prefixes(labeled))
        model = Mock(return_value="malformed")
        synth.synthesize_t0_video(labeled, proposer=dsl.SchemeAProposer(model), min_group_support=2)
        self.assertTrue(model.called)
        for call in model.call_args_list:
            for key in (*PRIVATE, "private-", "BV1234567890", "Town06"):
                self.assertNotIn(key, call.args[0])
        for key in PRIVATE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                synth.assert_causal_prefix_clean({"nested": [{key: "private"}]})

    def test_absent_locus_and_unlinked_dynamics_stay_unknown(self):
        frames = [FrameDetections(i, []) for i in range(16)]
        self.assertFalse(synth.CausalPrefixView.from_frames(frames).front)
        frames[-1] = training_rows()[0]["frames"][-1]
        view = synth.CausalPrefixView.from_row({"tensor": extract_causal_locus_tensor(frames)})
        self.assertEqual(view.front["heavy"], 1)
        self.assertTrue({"expansion_milli", "closing_milli"}.isdisjoint(view.front))

    def test_last_locus_rounds_the_exact_edge_complement(self):
        x = extract_causal_locus_tensor(training_rows()[0]["frames"])
        for edge, cut in ((.15005, 8500), (.06505, 9350), (.02505, 9750)):
            x[-1, 0, FEATURE_INDEX["near_occluder_edge"]] = edge
            self.assertEqual(synth.CausalPrefixView.from_tensor(x).front["edge_proximity_bp"], cut)
        x[-1, 0, FEATURE_INDEX["is_heavy_occluder"]] = .8
        with self.assertRaises(ValueError):
            synth.CausalPrefixView.from_tensor(x)

    def test_reject_nontrain_rows_before_proposing(self):
        rows = training_rows()
        model = Mock()
        for split in ("dev", "holdout"):
            rows[-2]["split"] = rows[-1]["split"] = split
            with self.subTest(split=split), self.assertRaises(ValueError):
                synth.synthesize_t0_video(rows, proposer=dsl.SchemeAProposer(model), min_group_support=2)
        model.assert_not_called()
        with self.assertRaises(ValueError):
            synth.SourceEvidenceView.from_row(dict(split="train", source_evidence={
                "g5a": [{"split": "dev", "scene_mechanism": 7}]}))

    def test_reused_controls_and_reposts_stay_in_one_fold(self):
        rows = training_rows()
        rows[3] = dict(rows[1], pair_id=rows[2]["pair_id"])
        rows[4]["split_group"] = rows[2]["split_group"]
        ids = synth.build_connected_components(rows)
        self.assertEqual(len(set(ids[:6])), 1)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(ids[::-1], synth.build_connected_components(rows[::-1]))
        _, _, audit = synth.synthesize_t0_video(rows, min_group_support=2)
        self.assertCountEqual([r["component_id"] for r in audit["components"]], set(ids))
        self.assertEqual(len({r["fold"] for r in audit["components"]}), 5)
        heavy = next(c for c in audit["candidates"] if c["test"]["feature"] == "heavy")
        self.assertEqual((heavy["positive_groups"], heavy["control_groups"]), (10, 10))
        self.assertTrue(heavy["eligible"])
        self.assertEqual(heavy["consistent_folds"], 5)

    def test_support_requires_four_consistent_held_out_folds(self):
        rows = training_rows()
        ids = synth.build_connected_components(rows)
        _, _, audit = synth.synthesize_t0_video(rows, min_group_support=2)
        folds = {r["component_id"]: r["fold"] for r in audit["components"]}
        for count in (1, 2):
            flipped = [dict(row, y=1 - row["y"]) if folds[g] >= 5 - count else row
                       for row, g in zip(rows, ids)]
            tree, _, result = synth.synthesize_t0_video(flipped, min_group_support=2)
            heavy = next(c for c in result["candidates"] if c["test"]["feature"] == "heavy")
            self.assertGreater(min(heavy["positive_groups"], heavy["control_groups"]), 2)
            self.assertEqual(heavy["consistent_folds"], 5 - count)
            self.assertEqual(heavy["eligible"], count == 1)
            self.assertEqual(tree == dsl.EMPTY_TREE, count == 2)

    def test_insufficient_independent_support_leaves_pass(self):
        tree, ledger, audit = synth.synthesize_t0_video(training_rows())
        self.assertEqual(tree, dsl.EMPTY_TREE)
        self.assertEqual(len(ledger), 1)
        self.assertFalse(any(c["eligible"] for c in audit["candidates"]))

    def test_three_leaf_video_requires_supported_predicate_and_target(self):
        # Each component has two matched pairs. Only a heavy object inside the corridor is positive.
        rows = training_rows()
        outside = DetectionBox(.1, .3, .25, .65, "heavy_occluder")
        for i in range(0, len(rows), 4):
            rows[i + 2]["split_group"] = rows[i]["split_group"]
            rows[i + 3]["frames"] = [FrameDetections(t, [outside]) for t in range(16)]

        def respond(prompt):
            payload = json.loads(prompt.splitlines()[-1])
            candidate = payload["candidates"][0]
            proposal = dict(split_patch(), parent=payload["parent"], target=candidate["target"],
                            evidence=candidate["evidence"], test=candidate["test"])
            if model.call_count == 1:
                proposal["test"] = {"feature": "emerged", "ge": 1}
            if model.call_count == 3:
                proposal["target"] = "0"  # Valid path, unsupported by this evidence.
            return json.dumps(proposal)

        model = Mock(side_effect=respond)
        proposer = dsl.SchemeAProposer(model)
        video, ledger, _ = synth.synthesize_t0_video(rows, proposer, min_group_support=2)
        self.assertEqual([r["validation_status"] for r in proposer.provenance], ["REJECTED", "ACCEPTED"] * 2)
        self.assertEqual(len({entry.leaf_uid for entry in ledger}), 3)
        original = video["root"]
        shuffled = synth.synthesize_t0_permuted(video)["root"]
        self.assertNotEqual(original, shuffled)
        self.assertEqual(original["test"], shuffled["test"])
        self.assertEqual(original["yes"]["test"], shuffled["yes"]["test"])

        def leaves(node):
            return [node["no"]["leaf"], node["yes"]["no"]["leaf"], node["yes"]["yes"]["leaf"]]

        self.assertCountEqual(leaves(original), leaves(shuffled))

    def test_four_initial_trees_and_action_permutation(self):
        video, ledger, audit = synth.synthesize_t0_video(training_rows(), min_group_support=2)
        json.dumps(audit, allow_nan=False)
        self.assertEqual(video["root"]["test"], {"feature": "heavy", "ge": 1})
        permuted = synth.synthesize_t0_permuted(video, seed=0)
        text = synth.synthesize_t0_text_only(dsl.SchemeAProposer())
        empty = synth.synthesize_t0_empty()
        self.assertEqual(empty, dsl.EMPTY_TREE)
        self.assertNotEqual(text, empty)
        for tree in (video, permuted, text, empty):
            compiled = dsl.compile_tree(tree, offline=True)
            code = getattr(compiled, "bytecode", compiled)
            self.assertLessEqual(max(len(r[1]) for r in code), 2)
            self.assertLessEqual(sum(r[0] == "L" for r in code), 3)
            self.assertTrue(all(r[2] in dsl.FRONT for r in code if r[0] == "P"))
        self.assertEqual(len(ledger), 2)
        self.assertEqual({item.status for item in ledger}, {"UNVERIFIED_OFFLINE_PRIOR"})
        self.assertEqual(permuted["root"]["test"], video["root"]["test"])
        self.assertNotEqual(permuted, video)
        self.assertEqual(permuted["root"]["yes"]["leaf"], video["root"]["no"]["leaf"])
        self.assertEqual(permuted["root"]["no"]["leaf"], video["root"]["yes"]["leaf"])


class ProposerTests(unittest.TestCase):
    def test_closed_predicates_and_prompt_inputs(self):
        tree = dsl.EMPTY_TREE
        builder = dsl.ProposalPromptBuilder()
        witness = {"class": "A", "target": "", "count": 4}
        cluster = dict(digest=EVIDENCE, centroid=dict.fromkeys(dsl.SUMMARY_FIELDS, 0), positives=2, controls=2)
        for key in PRIVATE:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    dsl.apply_patch(tree, split_patch(feature=key), allowed_evidence={EVIDENCE})
                with self.assertRaises(ValueError):
                    builder.offline(tree, allowed_evidence={EVIDENCE}, clusters=[dict(cluster, **{key: 1})])
                with self.assertRaises(ValueError):
                    builder.online(tree, allowed_evidence={EVIDENCE}, witnesses=[dict(witness, **{key: 1})])
        for prompt in (builder.offline(tree, allowed_evidence={EVIDENCE}, clusters=[cluster]),
                       builder.online(tree, allowed_evidence={EVIDENCE}, witnesses=[witness])):
            for key in (*PRIVATE, "record_id", "event_id", "split_group", "pair_id"):
                self.assertNotIn(key, prompt.lower())

    def test_online_class_and_witness_constraints(self):
        @dataclass
        class Diagnosis:
            residual_class: str
            leaf_path: str = ""
            witness_world_ids: tuple = ("Town06-private-1", "Town06-private-2")
            best_split: object = None

        model = Mock(return_value=json.dumps(split_patch(feature="rear_ref_mm", ge=1000)))
        proposer = dsl.SchemeAProposer(model)

        def revise(witness):
            return proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}, witnesses=[witness])

        for kind in ("T", "C", "D"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                revise({"class": kind, "target": "", "count": 1})
        with self.assertRaises(ValueError):
            revise(Diagnosis("CLASS_A_REPLACE", witness_world_ids=("private/T/01",)))
        model.assert_not_called()
        self.assertIsNone(revise(Diagnosis("CLASS_A_REPLACE")))
        best = SimpleNamespace(predicate="rear_ref_mm>=1000")
        tree = revise(Diagnosis("CLASS_B_SPLIT", best_split=best))
        self.assertEqual(tree["root"]["test"], {"feature": "rear_ref_mm", "ge": 1000})
        self.assertNotIn("Town06", model.call_args.args[0])

    def test_offline_patch_caps_and_sensor_restrictions(self):
        def apply(tree, *args):
            return dsl.apply_patch(tree, split_patch(tree, *args), allowed_evidence={EVIDENCE}, offline=True)

        first = apply(dsl.EMPTY_TREE)
        second = apply(first, "0", "emerged")
        for tree, target, feature, cut in ((second, "00", "overlap_bp", 1000), (second, "1", "emerged", 1),
                                           (first, "1", "heavy", 1), (first, "1", "left_clear", 1)):
            with self.subTest(target=target, feature=feature), self.assertRaises(ValueError):
                apply(tree, target, feature, cut)

    def test_every_model_attempt_spends_budget_and_is_logged(self):
        valid = split_patch()
        raw = json.dumps(valid)
        responses = ["malformed", raw.replace('"ge": 1', '"ge": 1.0'),
                     raw.replace('"ge": 1', '"ge": 1, "ge": 1'), raw,
                     json.dumps(dict(valid, parent="0" * 64)), json.dumps(dict(valid, evidence="1" * 64)),
                     json.dumps(split_patch(feature="town")), raw] * 3
        model = Mock(side_effect=responses)
        proposer = dsl.SchemeAProposer(model, model_id="local-test")
        expected = dsl.apply_patch(dsl.EMPTY_TREE, valid, allowed_evidence={EVIDENCE})
        for i, response in enumerate(responses):
            result = proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE})
            self.assertEqual(result, expected if response == raw else None)
            self.assertEqual(len(proposer.provenance), i + 1)
            log = proposer.provenance[-1]
            self.assertEqual(log["validation_status"] == "ACCEPTED", response == raw)
            self.assertEqual(log["raw_response_sha256"], sha256(response.encode()).hexdigest())
            self.assertEqual(log["prompt_sha256"], sha256(model.call_args.args[0].encode()).hexdigest())
            self.assertEqual((log["round"], log["slot"], log["attempt"]),
                             (1 + i // 8, 1 + i // 4 % 2, 1 + i % 4))
        self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}))
        self.assertEqual(model.call_count, 24)
        self.assertEqual(dsl.ProposerBudget().max_total_patches, 24)

    def test_accepted_attempt_closes_slot(self):
        model = Mock(return_value=json.dumps(split_patch()))
        proposer = dsl.SchemeAProposer(model)
        for _ in range(6):
            self.assertIsNotNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}))
        self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}))
        self.assertEqual(model.call_count, 6)

    def test_oversize_nonfinite_nested_and_vacuous_responses(self):
        good = split_patch()
        responses = [" " * 16385 + json.dumps(good), '{"ge":NaN}', "[" * 2000 + "]" * 2000,
                     json.dumps(dict(good, yes=good["no"]))]
        proposer = dsl.SchemeAProposer(Mock(side_effect=responses))
        for response in responses:
            self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}))
            self.assertEqual(proposer.provenance[-1]["raw_response_sha256"],
                             sha256(response.encode()).hexdigest())
        self.assertEqual([r["validation_status"] for r in proposer.provenance],
                         ["MALFORMED"] * 3 + ["REJECTED"])
