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
    DetectionBox, FEATURE_INDEX, FrameDetections, extract_bound_front_snapshot,
    extract_causal_locus_tensor,
)
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.tree_revision import (
    ContinuationWorld, ResidualClass, diagnose_leaf_residuals,
)
from hegel_contingency.tree_runtime import quantize_snapshot, route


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


def discover_witness(kind="B", **fields):
    return {"class": kind, "target": "", "count": 4, "partition": "discover",
            "regimes": ["E", "N", "R", "E_R"], "evidence_digest": EVIDENCE, **fields}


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
        records = [dict(record_id=str(i), event_id=str(i), split_group=str(i), episode=i + 1,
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

    def test_holdout_peak_cannot_adjudicate_a_train_control(self):
        gate = self.gate
        args = gate.parse_args([])

        def event(group, episode, peak):
            return dict(record_id=group, split_group=group, event_id=group, episode=episode,
                        ego_front_traffic=True, bvid=f"BV{episode:010d}", event_peak_sec=peak,
                        clean_start=.1, clean_end=4.1)

        case, quiet, extra = event("case", 1, 3.6), event("donor", 2, .5), event("9", 2, 1.2)
        self.assertEqual([gate._split(e["split_group"]) for e in (case, quiet, extra)],
                         ["train", "train", "holdout"])

        def match(*events):
            with patch.object(Path, "rglob", return_value=[Path("1b.jsonl")]), \
                    patch.object(gate, "_records", return_value=events), patch.object(gate, "write_json"):
                return gate.matched_panel(args)

        baseline = match(case, quiet)
        self.assertEqual([r["video_key"] for r in baseline], [case["bvid"], quiet["bvid"]])
        self.assertEqual(baseline[1]["t_decision"], 1.6)
        # On a separate video a held-out peak cannot change any train match.
        with patch.object(gate, "_labeled_opportunities", wraps=gate._labeled_opportunities) as label:
            self.assertEqual(match(case, quiet, event("9", 6, 1.2)), baseline)
            self.assertCountEqual([{e["split"] for e in c.args[0]} for c in label.call_args_list],
                                  [{"train"}, {"holdout"}])
        # On the control's video both records remain in train. Only the
        # overlapping peak can veto the t=1.6 quiet window.
        for peak in (1.2, .4):
            with patch.object(gate, "_labeled_opportunities", wraps=gate._labeled_opportunities) as label:
                if peak == 1.2:
                    with self.assertRaisesRegex(ValueError, "no N2 matches"):
                        match(case, quiet, extra)
                else:
                    self.assertEqual(len(match(case, quiet, dict(extra, event_peak_sec=peak))), 2)
                self.assertEqual({e["record_id"]: e["split"] for call in label.call_args_list
                                  for e in call.args[0]},
                                 {"case": "train", "donor": "train", "9": "train"})
        with self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
            list(gate._labeled_opportunities([dict(quiet, split="train"), dict(extra, split="holdout")]))

    def test_gate_unions_reposts_and_aliases_before_event_deduplication(self):
        gate = self.gate
        events = [dict(record_id=str(i), split_group=root, event_id=eid, episode=ep,
                       ego_front_traffic=True, clean_start=0, clean_end=5, event_peak_sec=3.5)
                  for i, (root, eid, ep) in enumerate([("9", "x", 1), ("c", "x", 9),
                                                       ("donor", "y", 9), ("t", "z", 3)])]
        events[1]["is_canonical"] = False
        events[2]["repost_component"] = events[3]["repost_component_id"] = "reposted"
        # The lineage audit still links the whole chain. Only the duplicate
        # copies lose eligibility when the video hashes disagree.
        self.assertEqual(set(synth.lineage_roots(events)), {"9"})
        with patch.object(Path, "rglob", return_value=[Path("1b.jsonl")]), \
                patch.object(gate, "_records", return_value=events):
            canonical = gate.load_events("synthetic")
        self.assertEqual(sum(e.get("eligible_for_matching", True) for e in canonical), 3)
        for source in (canonical, reversed(canonical), events):
            frozen = gate.partition_events(source)
            self.assertTrue(all(e["partition_root"] == e["split_group"] for e in frozen))
            self.assertEqual({e["record_id"]: (e["split"], e["eligible_for_matching"]) for e in frozen},
                             {"0": ("train", True), "1": ("holdout", False),
                              "2": ("holdout", False), "3": ("train", True)})

    def test_episode_spellings_share_a_physical_window_and_bvid_takes_priority(self):
        gate = self.gate
        rows = [dict(episode=value, split_group=str(i), event_id=str(i), t_decision=2.)
                for i, value in enumerate(("ep_1", "0001", 1, "1", "ep0001.mp4"))]
        rows.extend([dict(rows[0], episode=None, filename="/data/0001.mp4"),
                     dict(rows[0], episode=None, media="ep_1.mp4")])
        self.assertEqual(synth.physical_video_keys(rows), ["ep:1"] * len(rows))
        self.assertEqual({r["split"] for r in gate.partition_events(rows)}, {"train"})
        self.assertEqual(len({gate.opaque_proposer_id(row) for row in rows}), 1)
        for check in (gate.assert_partition_disjoint, synth.lineage_components):
            with self.assertRaisesRegex(ValueError, "CROSS_PARTITION_VIDEO_LEAKAGE"):
                check([dict(rows[0], split="train"), dict(rows[1], split="holdout")])
        bvid = "BV12PLg65EPe"
        for field in ("bvid", "BVID", "clip_id", "episode", "record_id", "media", "filename"):
            with self.subTest(field=field):
                row = dict(rows[0], episode=" ")
                row[field] = f"/video/recording_{bvid}_clip4.mp4"
                self.assertEqual(synth.physical_video_keys([row]), [bvid])
        self.assertEqual(synth.physical_video_keys([dict(record_id="234")]), [None])
        records = [dict(record_id=str(i), episode="", filename=f"video_BV{i:010d}.mp4",
                        split_group=str(i), event_id=str(i), ego_front_traffic=True,
                        clean_start=.1, clean_end=4.1, event_peak_sec=peak)
                   for i, peak in ((1, 3.6), (2, .5))]
        with patch.object(Path, "rglob", return_value=[Path("1b.jsonl")]), \
                patch.object(gate, "_records", return_value=records), patch.object(gate, "write_json"):
            panel = gate.matched_panel(gate.parse_args([]))
        self.assertEqual([row["video_key"] for row in panel], ["BV0000000001", "BV0000000002"])
        self.assertEqual(gate.placebo_suite.probe_position_only(panel)["status"], "DIAGNOSTIC")

    def test_repeated_incident_on_one_upload_keeps_each_quiet_window_veto(self):
        gate = self.gate
        event = dict(record_id="a", split_group="a", event_id="a", episode="ep_1",
                     ego_front_traffic=True, clean_start=.1, clean_end=4.1, event_peak_sec=3.6)
        repeat = dict(event, record_id="b", episode="0001", clean_start=10.1, clean_end=14.1,
                      event_peak_sec=13.6)
        quiet = dict(repeat, record_id="c", split_group="c", event_id="c", event_peak_sec=10.5)
        with patch.object(Path, "rglob", return_value=[Path("1a.jsonl")]), \
                patch.object(gate, "_records", return_value=[event, repeat, quiet]):
            rows = gate.partition_events(gate.load_events("synthetic"))
        labels = [(e["record_id"], y) for e, _, _, y in gate._labeled_opportunities(rows)]
        self.assertEqual(labels, [("a", 1)])

    def test_cross_split_reposts_only_veto_local_quiet_windows(self):
        gate = self.gate

        def clip(rid, episode, peak, start=0):
            return dict(record_id=rid, split_group=rid, event_id=rid, episode=episode,
                        ego_front_traffic=True, clean_start=start + .1, clean_end=start + 4.1,
                        event_peak_sec=start + peak)

        for field in ("split_group", "event_id"):
            records = [clip("original", 1, 3.6), clip("train-quiet", 2, .5),
                       dict(clip("repost", 9, 3.6), **{field: "original"}),
                       clip("nearby", 9, .5), clip("second", 9, 3.6, 10),
                       clip("holdout-quiet", 18, .5, 10)]
            with self.subTest(field=field), TemporaryDirectory() as tmp:
                args = gate.parse_args(["--out-dir", tmp])
                with patch.object(Path, "rglob", return_value=[Path("1b.jsonl")]), \
                        patch.object(gate, "_records", return_value=records):
                    events = gate.load_events("synthetic")
                frozen = gate.partition_events(reversed(events))
                self.assertEqual([e["record_id"] for e in frozen if not e["eligible_for_matching"]],
                                 ["repost"])
                labels = {e["record_id"] for e, *_ in gate._labeled_opportunities(frozen)}
                self.assertEqual(labels, {"original", "train-quiet", "second", "holdout-quiet"})
                gate.matched_panel(args, events)
                rows = json.loads((Path(tmp) / "matched_panel.json").read_text())["rows"]
                self.assertEqual({r["record_id"]: r["split"] for r in rows},
                                 {"original": "train", "train-quiet": "train",
                                  "second": "holdout", "holdout-quiet": "holdout"})
                self.assertEqual({r[field] for r in rows if r["split"] == "train"}
                                 & {r[field] for r in rows if r["split"] == "holdout"}, set())
                with self.assertRaisesRegex(ValueError, "CROSS_PARTITION_VIDEO_LEAKAGE"):
                    gate.assert_partition_disjoint([rows[0], dict(rows[-1], **{field: rows[0][field]})])

    def test_controls_must_differ_by_video_and_group_with_reuse_per_group(self):
        gate = self.gate
        args = gate.parse_args([])

        def event(rid, ep, start, y):
            return dict(record_id=rid, event_id=rid, split_group=rid, ep=ep,
                        event_peak_sec=start + (3.5 if y else .5), clean_start=start,
                        clean_end=start + 4, era=0, source="s", camera="c", clock="t", clip_num=1)

        cases = [event(str(i), 1, i * 10, True) for i in range(5)]
        donors = [event("a", 2, 0, False), event("b", 2, 10, False)]
        with patch.object(gate, "write_json"):
            with self.assertRaisesRegex(ValueError, "no N2 matches"):
                gate.matched_panel(args, [cases[0], dict(donors[0], split_group="0"),
                                          event("same-video", 1, 10, False)])
            rows = gate.matched_panel(args, cases + donors)
        self.assertCountEqual([r["split_group"] for r in rows if not r["y"]], ["a", "a", "b", "b"])

    def test_duplicate_physical_windows_restore_one_legacy_cache_key(self):
        gate = self.gate
        first = dict(record_id="first", event_id="a", pair_id="p1", ep=1, clean_start=0.,
                     t_decision=2., video_key="BV1234567890", split="train")
        alias = dict(first, record_id="second", event_id="b", pair_id="p2")
        self.assertEqual(gate.opaque_proposer_id(first),
                         gate.opaque_proposer_id(dict(alias, t_decision=2.00001)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, weights = root / "0001_BV1234567890.mp4", root / "weights"
            video.touch()
            weights.write_bytes(b"weights")
            args = gate.parse_args(["--mp4-dir", tmp, "--cache-dir", tmp, "--yolo-weights", str(weights)])
            stat = video.stat()
            old = ("gate0a/1", sha256(weights.read_bytes()).hexdigest(), str(video.resolve()),
                   stat.st_size, stat.st_mtime_ns, "second", 2., 0.)
            legacy_key = sha256(json.dumps(old).encode()).hexdigest()
            entry = dict(key=legacy_key, frames=[FrameDetections(i, []).to_dict() for i in range(16)],
                         hud_border=[0., 0., 0., 0.])
            cache = root / "causal_dets.jsonl"
            cache.write_text(json.dumps(entry) + "\n", encoding="utf8")
            with patch.object(gate, "packet_times") as decode:
                self.assertEqual(gate.extract_detections([first, alias], args), [])
                decode.assert_not_called()
            self.assertEqual({first["detection_key"], alias["detection_key"]}, {legacy_key})
            self.assertIs(first["frames"], alias["frames"])
            cache.write_bytes(b"")
            with patch.object(gate, "packet_times", return_value=[]) as packets:
                self.assertEqual(gate.extract_detections([first, alias], args), ["p1", "p2"])
                packets.assert_called_once()
            self.assertNotEqual(first["detection_key"], legacy_key)
            self.assertEqual(first["detection_key"], alias["detection_key"])
            # A sub-tick difference that crosses a frame cannot borrow
            # evidence from the future, even if both cache keys round alike.
            earlier = dict(alias, t_decision=1.99999)
            with self.assertRaisesRegex(ValueError, "conflicting PTS grids"):
                gate._shared_grid([i / 30 for i in range(61)], first, [first, earlier])

    def test_gate_firewall_includes_weights_and_typed_prefix_context(self):
        with patch.object(self.gate, "load_events") as load:
            for flag in ("yolo-weights", "g5a-dir", "g5b-dir", "mp4-dir", "cache-dir", "out-dir"):
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                    self.gate.main(["--" + flag, "data/halos-366/weights.pt"])
            load.assert_not_called()
        match = self.gate._match_context
        for forbidden in ("t_critical", "BV1234567890", "scene_mechanism", "hud_speed"):
            for value in (forbidden, "lighting_prefix=" + forbidden):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    match({"context": ["day", value]}, False)
        self.assertEqual(match({"context": ["day", 4, "unknown=7", "lighting_prefix=day"]}, False),
                         {"lighting_prefix": "day"})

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
        with self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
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

    def test_legacy_g5a_split_is_discarded_only_after_train_lineage_check(self):
        cli = script("run_offline_t0_synthesis")
        row = training_rows()[0]
        prefix = synth.CausalPrefixView.from_row(row)
        identity = {k: row[k] for k in ("record_id", "split_group", "event_id")}
        item = dict(identity, split="holdout", scene_mechanism=7, observed_event_summary_zh="private")

        def attach(*records):
            with patch.object(cli, "_records", return_value=records):
                cli._attach_narratives([row], "g5a", Path("1b.jsonl"), "1b.jsonl")

        for field in ("split_group", "event_id"):
            for invalid in (dict(item, **{field: "other"}), {k: v for k, v in item.items() if k != field}):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    attach(invalid)
        attach(item, dict(item, record_id="outside-train", scene_mechanism=2))
        annotated = synth.SourceEvidenceView.from_row(row).record["source_evidence"]["g5a"]
        self.assertEqual(annotated, [{k: v for k, v in item.items() if k != "split"}])
        self.assertEqual(synth.CausalPrefixView.from_row(row), prefix)
        row["split"] = "dev"
        with self.assertRaises(ValueError):
            attach(item)

    def test_g5b_null_lineage_attaches_only_by_verified_train_record(self):
        cli = script("run_offline_t0_synthesis")
        row = training_rows()[0]
        item = dict(record_id=row["record_id"], split_group=None, event_id=None, t_critical=3.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ground.jsonl"
            path.write_text(json.dumps(item) + "\n" + json.dumps(dict(item, record_id="unknown")))
            cli._attach_narratives([row], "g5b", Path(tmp), path.name)
            self.assertEqual(row["source_evidence"]["g5b"], [item])
            for field in ("event_id", "split_group"):
                path.write_text(json.dumps(dict(item, **{field: "other"})))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    cli._attach_narratives([row], "g5b", Path(tmp), path.name)

    def test_cli_reused_video_window_keeps_both_pairs_and_one_vote(self):
        cli = script("run_offline_t0_synthesis")
        panel = training_rows()[:4]
        for i, row in enumerate(panel):
            row.update(video_key=i if row["y"] else 42, detection_key=str(i) if row["y"] else "quiet")
        panel[-1]["t_decision"] += .00001
        cache = [dict(key=r["detection_key"], video_key=r["video_key"], t_decision=r["t_decision"],
                      frames=[f.to_dict() for f in r["frames"]]) for r in panel[:-1]]
        args = SimpleNamespace(causal_dets=Path("cache.jsonl"), g5a=None, g5b=None)
        with patch.object(cli, "_records", return_value=cache):
            train = cli._train_rows(args, panel)
            self.assertEqual(len(train), 4)
            self.assertEqual(train[1]["video_key"], "ep:42")
            self.assertIs(train[1]["frames"], train[3]["frames"])
            _, _, audit = synth.synthesize_t0_video(train)
            # Reused quiet video ep:42 gets one vote (total 3, not 4) without
            # percolating unrelated physical videos across pair_id edges.
            self.assertEqual([r["windows"] for r in audit["components"]], [1, 1, 1])
            panel[-1]["detection_key"] = "old-quiet"
            cache.append(dict(cache[1], key="old-quiet"))
            legacy = cli._train_rows(args, panel)
            self.assertIs(legacy[1]["frames"], legacy[3]["frames"])
            self.assertEqual(synth.synthesize_t0_video(legacy)[2]["prefix_digest"], audit["prefix_digest"])
            cache[-1]["frames"] = cache[0]["frames"]
            with self.assertRaisesRegex(ValueError, "conflicting data"):
                cli._train_rows(args, panel)
            cache[1]["video_key"] = 17
            with self.assertRaisesRegex(ValueError, "causal cache"):
                cli._train_rows(args, panel)
            # An unparseable key must never alias a panel with no video metadata.
            del panel[0]["video_key"]
            cache[0]["video_key"] = "unrecognized.mp4"
            with self.assertRaisesRegex(ValueError, "invalid causal cache video_key"):
                cli._train_rows(args, panel)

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
                lineage = {k: rows[0][k] for k in ("record_id", "event_id", "split_group")}
                if name == "g5a":
                    data["split"] = "holdout"
                path.write_text(json.dumps(dict(data, **lineage)), encoding="utf8")
                args.extend(["--" + name, str(path)])
            with patch.object(cli, "_codex_cli") as model, patch("builtins.print"), \
                    patch.object(synth, "synthesize_t0_video", wraps=synth.synthesize_t0_video) as fit:
                cli.main(args)
                model.assert_not_called()
            joined = fit.call_args.args[0]
            self.assertEqual(len(joined), 20)
            self.assertEqual(set(joined[0]["source_evidence"]), {"g5a", "g5b"})
            self.assertNotIn("split", joined[0]["source_evidence"]["g5a"][0])
            self.assertTrue(all(synth.CausalPrefixView.from_row(r).front["heavy"] == r["y"] for r in joined))
            audit = json.loads((out / "t0_provenance.json").read_bytes())
            seal = audit.pop("seal_digest")
            self.assertEqual(seal, canonical_digest(audit))
            self.assertEqual(len(audit["components"]), 10)
            self.assertCountEqual(audit["artifact_sha256"], ["t0_video.json", "t0_permuted.json",
                                  "t0_text_only.json", "t0_empty.json", "t0_evidence_ledger.json"])
            for name, digest in audit["artifact_sha256"].items():
                self.assertEqual(sha256((out / name).read_bytes()).hexdigest(), digest)
            with patch("builtins.print"):
                cli.main([*args, "--library-version", "v2"])
            for arm in cli.ARMS:
                self.assertEqual(json.loads((out / f"t0_{arm}.json").read_bytes())["library_version"], "v2")
            dets.write_text("\n".join(cache[:-1]), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "missing train detection_key"):
                cli.main(args)


class SynthesisTests(unittest.TestCase):
    def test_same_bvid_with_independent_record_ids_cannot_cross_partitions(self):
        cli = script("run_offline_t0_synthesis")
        train = dict(split="train", split_group="a", event_id="ea", record_id="ra",
                     t_decision=2., bvid="BV1234567890", detection_key="old-a")
        held = dict(split="holdout", split_group="b", event_id="eb", record_id="rb",
                    t_decision=2., bvid=train["bvid"], detection_key="old-b")
        for delta in (0., 4.9999, 5., 100.):
            panel = [train, dict(held, t_decision=2. + delta)]
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
                synth.lineage_components(panel)
            with patch.object(cli, "_records") as read:
                with self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
                    cli._train_rows(SimpleNamespace(), panel)
                read.assert_not_called()

    def test_transitive_video_aliases_and_lineage_identifiers_are_indivisible(self):
        a, b, c = training_rows()[::2][:3]
        a.update(video_key="BV1234567890")
        b.update(episode="0007_BV1234567890")
        c.update(ep=7, t_decision=6.99)
        self.assertEqual(len(set(synth.lineage_components([a, b, c]))), 1)
        with self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
            synth.lineage_components([a, b, dict(c, split="dev")])
        for key in ("video_key", "episode", "split_group", "event_id", "pair_id", "control_id",
                    "record_id", "repost_component", "detection_key", "proposer_id"):
            first, second = training_rows()[::2][:2]
            first[key] = second[key] = "shared"
            second["split"] = "holdout"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "^CROSS_PARTITION_VIDEO_LEAKAGE$"):
                synth.lineage_components([first, second])

    def test_physical_window_dedup_precedes_cluster_support(self):
        row = dict(training_rows()[0], bvid="BV1234567890", proposer_id="a", detection_key="a")
        copy = dict(row, record_id="other", event_id="other", split_group="other",
                    t_decision=2.00004, proposer_id="b", detection_key="b")
        _, _, audit = synth.synthesize_t0_video([row, copy])
        self.assertEqual([c["windows"] for c in audit["components"]], [1])
        with self.assertRaisesRegex(ValueError, "conflicting data"):
            synth.synthesize_t0_video([row, dict(copy, y=0)])

    def test_source_metadata_cannot_affect_prefix_or_clustering(self):
        rows = training_rows()
        labeled = [dict(row, scene_mechanism=7, t_critical=5., bvid=f"BV{i:010d}",
                        town="Town06", regime="E") for i, row in enumerate(rows)]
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
            for key in (*PRIVATE, "private-", "BV000000", "Town06"):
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

    def test_two_box_edge_rounds_to_9350_and_overlap_uses_half_up(self):
        def repeated(left, right, edge):
            boxes = [DetectionBox(left, .25, right, .85, "vru"),
                     DetectionBox(.1, .3, edge, .7, "heavy_occluder")]
            return [FrameDetections(i, boxes) for i in range(16)]

        frames = repeated(.47, .53, .43495)
        tensor = extract_causal_locus_tensor(frames)
        edge = float(tensor[-1, 0, FEATURE_INDEX["near_occluder_edge"]])
        self.assertEqual(edge, .06505)
        expected = quantize_snapshot({"near_occluder_edge": edge})["edge_proximity_bp"]
        self.assertEqual(expected, 9350)
        # Moving both boxes together perturbs the last bit of the distance.
        # Exact rational subtraction used to give 9349 on the second fixture.
        for sample in (frames, repeated(.52, .58, .48495)):
            self.assertEqual(synth.CausalPrefixView.from_frames(sample).front["edge_proximity_bp"], expected)
        near = repeated(.47, .53, .43495000000000006)
        self.assertEqual(synth.CausalPrefixView.from_frames(near).front,
                         quantize_snapshot(extract_bound_front_snapshot(near)[0]))
        for value, rounded in ((1 / 32, 313), (-.01, 0), (1.01, 10000)):
            tensor[-1, 0, FEATURE_INDEX["in_corridor_overlap"]] = value
            self.assertEqual(synth.CausalPrefixView.from_tensor(tensor).front["overlap_bp"], rounded)

    def test_leaf_uid_uses_compiled_tree_digest_and_binary_path(self):
        for minimum in (2, 30):
            tree, ledger, _ = synth.synthesize_t0_video(training_rows(), min_group_support=minimum)
            compiled = dsl.compile_tree(tree, offline=True)
            self.assertEqual([entry.leaf_uid for entry in ledger], [
                sha256(f"hc-leaf-uid/1:{compiled.tree_sha256}:{path}".encode("utf-8")).hexdigest()
                for path in compiled.leaf_paths])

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
    def test_opaque_confirmation_episode_ids_are_blocked_before_prompt_or_edit(self):
        def episode_id(partition, regime, root):
            return canonical_digest(dict(partition=partition, regime=regime, root=root))

        def diagnose(partition, regime):
            worlds = []
            for i, policy in enumerate(("a", "b")):
                uid = episode_id(partition, regime, i)
                states = {p: "FEASIBLE" if p == policy else "INFEASIBLE" for p in ("a", "b")}
                worlds.append(ContinuationWorld(uid, str(i), "anchor", {policy: 0.}, frozenset({policy}),
                                                {}, states, features={"rear_ref_mm": 1000 * i},
                                                partition=partition, regime=regime))
            return diagnose_leaf_residuals("", worlds, policy_universe=frozenset(("a", "b")))

        for partition, regime in (("unopened_confirmation", "T"), ("unopened_confirmation", "E"),
                                  ("discover", "T")):
            with self.assertRaisesRegex(ValueError, "SEALED_WITNESS_VIOLATION"):
                diagnose(partition, regime)
        discover = diagnose("discover", "E")
        self.assertEqual(discover.residual_class, ResidualClass.CLASS_B_SPLIT)
        self.assertEqual(len(discover.witness_world_ids), 2)
        sealed_ids = tuple(episode_id("unopened_confirmation", "T", i) for i in range(2))
        for uid in sealed_ids:
            self.assertRegex(uid, "^[a-f0-9]{64}$")

        # Test the proposer independently, even if a caller bypasses diagnosis.
        @dataclass(frozen=True)
        class ExternalDiagnosis:
            partition: str
            regimes: tuple
            residual_class: ResidualClass = discover.residual_class
            leaf_path: str = ""
            witness_world_ids: tuple = sealed_ids
            best_split: object = discover.best_split
            evidence_digest: str = discover.evidence_digest

        allowed = {discover.evidence_digest}
        model = Mock(return_value=json.dumps(dict(split_patch(feature="rear_ref_mm", ge=1000),
                                                  evidence=discover.evidence_digest)))
        proposer = dsl.SchemeAProposer(model)
        with patch.object(dsl.ProposalPromptBuilder, "_prompt") as prompt, patch.object(dsl, "apply_patch") as edit:
            for witness in (ExternalDiagnosis(None, ()), ExternalDiagnosis("unopened_confirmation", ("T",)),
                            ExternalDiagnosis("discover", ("T",)), ExternalDiagnosis("unopened_confirmation", ("E",)),
                            ExternalDiagnosis("discover", ("R", "T"))):
                for method in (dsl.ProposalPromptBuilder.online, proposer.propose):
                    with self.assertRaises(ValueError):
                        method(dsl.EMPTY_TREE, allowed_evidence=allowed, witnesses=[witness])
            prompt.assert_not_called()
            model.assert_not_called()
            edit.assert_not_called()
            self.assertEqual(proposer.provenance, [])
        self.assertIsNotNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence=allowed, witnesses=[discover]))
        for uid in discover.witness_world_ids:
            self.assertNotIn(uid, model.call_args.args[0])

    def test_online_evidence_requires_exactly_the_discover_witness_digests(self):
        valid = discover_witness()
        other = canonical_digest("other")
        invalid = [{k: v for k, v in valid.items() if k != field}
                   for field in ("partition", "regimes", "evidence_digest")]
        invalid.extend(discover_witness(regimes=r) for r in ([], "E", ["T"], ["E", "T"], ["unknown"]))
        invalid.extend([discover_witness(partition="selection"), discover_witness(evidence_digest=""),
                        discover_witness(partition="unopened_confirmation", regimes=["T"])])
        model = Mock()
        proposer = dsl.SchemeAProposer(model)
        cases = [([valid, w], {EVIDENCE}) for w in invalid]
        cases.extend([((), {EVIDENCE}), ([valid], {other}), ([valid], {EVIDENCE, other})])
        for witnesses, allowed in cases:
            for method in (dsl.ProposalPromptBuilder.online, proposer.propose):
                with self.subTest(witnesses=witnesses, allowed=allowed), self.assertRaises(ValueError):
                    method(dsl.EMPTY_TREE, allowed_evidence=allowed, witnesses=witnesses)
        model.assert_not_called()
        # Both hashes are authorized, but only the first one backs 'heavy'.
        first = discover_witness(test={"feature": "heavy", "ge": 1})
        second = discover_witness(test={"feature": "emerged", "ge": 1}, evidence_digest=other)
        model.return_value = json.dumps(dict(split_patch(), evidence=other))
        self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE, other},
                                           witnesses=[first, second]))
        self.assertEqual(proposer.provenance[-1]["validation_status"], "REJECTED")

    def test_v2_tight_rear_heuristic_requests_pure_lateral_only(self):
        tree = synth.synthesize_t0_empty(library_version="v2")
        witness = discover_witness(test={"feature": "rear_ref_mm", "ge": 1000})
        options = dict(library_version="v2", allowed_evidence={EVIDENCE})
        for prompt in (dsl.ProposalPromptBuilder.offline(tree, **options, text_only=True),
                       dsl.ProposalPromptBuilder.online(tree, **options, witnesses=[witness])):
            self.assertIn('dv="ZERO"', prompt)
            self.assertIn('"library_version":"v2"', prompt)
        proposer = dsl.SchemeAProposer()
        revised = proposer.propose(tree, **options, witnesses=[witness])
        self.assertEqual(proposer.provenance[0]["patch"]["library_version"], "v2")
        self.assertEqual(revised["root"]["no"]["leaf"],
                         dict(mode="PREP", dv="ZERO", lat="AWAY", duration="EARLY", gate="STRICT"))
        compiled = dsl.compile_tree(revised, library_version="v2")
        for sign, mask in ((-1, 1 << 26), (0, 0), (1, 1 << 24)):
            self.assertEqual(route(compiled, {"rear_ref_mm": 999}, sign=sign).mask, mask)
        self.assertEqual(route(compiled, {"rear_ref_mm": 1000}).path, "1")

    def test_model_patch_must_match_the_explicit_library(self):
        v1, v2 = dsl.EMPTY_TREE, synth.synthesize_t0_empty(library_version="v2")
        lateral = dict(mode="PREP", dv="ZERO", lat="AWAY", duration="EARLY", gate="STRICT")
        args = dict(allowed_evidence={EVIDENCE}, witnesses=[discover_witness()])
        model = Mock()
        proposer = dsl.SchemeAProposer(model)
        for tree, version in ((v2, "v1"), (v1, "v2"), (v1, "v3")):
            with self.assertRaises(ValueError):
                proposer.propose(tree, library_version=version, **args)
            with self.assertRaises(ValueError):
                dsl.ProposalPromptBuilder.offline(tree, library_version=version, allowed_evidence={EVIDENCE})
        model.assert_not_called()
        for tree, version, proposal in (
                (v1, "v1", dict(split_patch(), yes=lateral)),
                (v1, "v1", dict(split_patch(), library_version="v2")),
                (v2, "v2", split_patch(v2)),
                (v2, "v2", dict(split_patch(v2), library_version="v1"))):
            model.return_value = json.dumps(proposal)
            self.assertIsNone(proposer.propose(tree, library_version=version, **args))
        model.return_value = json.dumps(dict(split_patch(v2), library_version="v2", yes=lateral))
        result = proposer.propose(v2, library_version="v2", **args)
        self.assertEqual(result["root"]["yes"]["leaf"], lateral)
        self.assertEqual(result["library_version"], "v2")

    def test_v2_synthesis_preserves_library_across_arms(self):
        video, _, audit = synth.synthesize_t0_video(training_rows(), min_group_support=2, library_version="v2")
        self.assertEqual(audit["library_version"], "v2")
        self.assertEqual(audit["video_proposals"][0]["patch"]["library_version"], "v2")
        for tree in (video, synth.synthesize_t0_permuted(video), synth.synthesize_t0_text_only(library_version="v2"),
                     synth.synthesize_t0_empty(library_version="v2")):
            self.assertEqual(tree["library_version"], "v2")
            dsl.compile_tree(tree, offline=True, library_version="v2")

    def test_closed_predicates_and_prompt_inputs(self):
        tree = dsl.EMPTY_TREE
        builder = dsl.ProposalPromptBuilder()
        witness = discover_witness("A")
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
            partition: str = "discover"
            regimes: tuple = ("E",)
            evidence_digest: str = EVIDENCE

        model = Mock(return_value=json.dumps(split_patch(feature="rear_ref_mm", ge=1000)))
        proposer = dsl.SchemeAProposer(model)

        def revise(witness):
            return proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}, witnesses=[witness])

        for kind in ("T", "C", "D"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                revise(discover_witness(kind))
        with self.assertRaises(ValueError):
            revise(Diagnosis("CLASS_A_REPLACE", regimes=("T",)))
        model.assert_not_called()
        self.assertIsNone(revise(Diagnosis("CLASS_A_REPLACE")))
        best = SimpleNamespace(predicate="rear_ref_mm>=1000")
        tree = revise(Diagnosis("CLASS_B_SPLIT", best_split=best, witness_world_ids=("private/T/01",)))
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
            result = proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE},
                                      witnesses=[discover_witness(test=valid["test"])])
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
            self.assertIsNotNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE},
                                                  witnesses=[discover_witness()]))
        self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE}))
        self.assertEqual(model.call_count, 6)

    def test_oversize_nonfinite_nested_and_vacuous_responses(self):
        good = split_patch()
        responses = [" " * 16385 + json.dumps(good), '{"ge":NaN}', "[" * 2000 + "]" * 2000,
                     json.dumps(dict(good, yes=good["no"]))]
        proposer = dsl.SchemeAProposer(Mock(side_effect=responses))
        for response in responses:
            self.assertIsNone(proposer.propose(dsl.EMPTY_TREE, allowed_evidence={EVIDENCE},
                                               witnesses=[discover_witness()]))
            self.assertEqual(proposer.provenance[-1]["raw_response_sha256"],
                             sha256(response.encode()).hexdigest())
        self.assertEqual([r["validation_status"] for r in proposer.provenance],
                         ["MALFORMED"] * 3 + ["REJECTED"])
