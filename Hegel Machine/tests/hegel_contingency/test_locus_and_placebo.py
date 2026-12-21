"""Offline Gate 0A contracts. No detector, GPU, network or external video."""
from collections import Counter
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import timeit
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import placebo_suite as probes
from hegel_contingency.locus_features import (
    B3ResidualModel, B3RuleSpec, DetectionBox, FEATURE_INDEX as F, FORBIDDEN_KEYS,
    FrameDetections, OFFSETS, b3_logit, extract_causal_locus_tensor,
    relative_emergence_phase, score_b3, static_features, track_s_history_to_frames,
)


def history(y, amplitude=.18):
    # Same multiset of detections, same emergence and last three frames. A VRU
    # beside a truck makes a brief corridor incursion, either early or late.
    truck = DetectionBox(.1, .3, .3, .72, "heavy_occluder")
    result = []
    for t in range(16):
        boxes = [truck]
        if t:
            x = .31 + amplitude * max(0, 1 - abs(t - (10 if y else 4)) / 3)
            boxes.append(DetectionBox(x - .02, .4, x + .02, .61, "vru", .9))
        result.append(FrameDetections(t, boxes))
    return result


def examples():
    for era, split in enumerate(("train", "dev", "holdout")):
        for i in range(20):
            for y in (0, 1):
                frames = history(y, .16 + (i % 5) * .006)
                yield dict(y=y, split=split, split_group=f"{split}/{i}/{y}", era=era,
                           source="front", camera="dashcam", hud_clk=1, ep=1, clip_num=3,
                           elapsed=2., remaining=4., pair_id=f"{split}/{i}", frames=frames,
                           tensor=extract_causal_locus_tensor(frames))


def training(rows, split="train"):
    return tuple([r[k] for r in rows if r["split"] == split] for k in ("tensor", "y", "split_group"))


class LocusTests(unittest.TestCase):
    def test_schema_grid_and_rejection(self):
        frames = history(1)
        self.assertEqual([f.offset_s for f in frames], [i / 10 for i in range(-15, 1)])
        self.assertEqual(FrameDetections.from_dict(frames[1].to_dict()), frames[1])
        for bad in (frames[1:], frames + frames[:1], frames[::-1],
                    [dict(frames[0].to_dict(), offset_s=-1.499)] + frames[1:]):
            with self.assertRaises(ValueError):
                extract_causal_locus_tensor(bad)
        for changes in (dict(class_group="truck"), dict(x2=.1), dict(x1=-.1), dict(y2=1.01),
                        dict(conf=2.), dict(y1=float("nan")), dict(conf=True)):
            with self.assertRaises(ValueError):
                DetectionBox.from_dict(dict(frames[0].boxes[0].to_dict(), **changes))

    def test_forbidden_nuisance_keys(self):
        fields = {"elapsed", "remaining", "clip_num", "episode", "record_id", "split_group",
                  "hud_clock", "hud_speed", "event_peak_sec", "outcome", "future_frames"}
        self.assertEqual(fields, FORBIDDEN_KEYS)
        for name in fields | {"pts", "video_index", "hud_clk"}:
            for level in ("box", "frame"):
                frames = [f.to_dict() for f in history(1)]
                obj = frames[2] if level == "frame" else frames[2]["boxes"][0]
                obj[name] = 0
                with self.subTest(field=name, level=level), self.assertRaises(ValueError):
                    extract_causal_locus_tensor(frames)

    def test_deterministic_causal_slots_and_suffix(self):
        frames = history(1)
        x = extract_causal_locus_tensor(frames)
        self.assertEqual(x.shape, (16, 6, len(F)))
        np.testing.assert_array_equal(x, extract_causal_locus_tensor(
            [FrameDetections(i, f.boxes[::-1]) for i, f in enumerate(frames)]))
        # Change the final winners, including a crowd larger than the slot budget.
        crowd = [DetectionBox(.1 + .07*i, .2, .2 + .07*i, .8, "vehicle") for i in range(9)]
        altered = extract_causal_locus_tensor(frames[:15] + [FrameDetections(15, crowd)])
        np.testing.assert_array_equal(x[:15], altered[:15])
        self.assertEqual(altered[-1, :, F["present"]].sum(), 6)
        np.testing.assert_array_equal(x, probes.prefix_tensor(
            dict(frames=frames + [object()], outcome=True, record_id="unseen")))

    def test_differences_occlusion_age_and_phase(self):
        frames = []
        for t in range(16):
            x, h = .35 + t * .01, .12 * math.exp(.001 * t**2)
            frames.append(FrameDetections(t, [DetectionBox(x - .05, .3, x + .05, .3 + h, "vehicle")]))
        a = extract_causal_locus_tensor(frames)[:, 0]
        for name, value in (("dxc_dt", .1), ("corridor_closing_rate", .1),
                            ("dlogh_dt", .29), ("accel_expansion", .2),
                            ("phi", 1.), ("track_age_within_window", 16)):
            self.assertAlmostEqual(a[-1, F[name]], value)
        self.assertEqual(a[1, F["accel_expansion"]], 0.)
        self.assertEqual(a[0, F["dlogh_dt"]], 0.)
        h = extract_causal_locus_tensor(history(1))
        vru = h[1][h[1, :, F["is_vru"]] == 1][0]
        self.assertEqual(vru[F["sudden_emergence_flag"]], 1.)
        self.assertAlmostEqual(vru[F["near_occluder_edge"]], .01)
        self.assertAlmostEqual(max(h[-1, :, F["phi"]]), 14/15)
        for scale in (.75, 1.25):
            self.assertAlmostEqual(relative_emergence_phase(np.array(OFFSETS) * scale, 1), 14/15)

    def test_static_slots_ignore_past_salience(self):
        def crowded(moving):
            frames = []
            for t in range(16):
                boxes = [DetectionBox(.01 + .14*k, .55 if k == moving and t < 15 else .5,
                                      .1 + .14*k, .7, "vehicle") for k in range(7)]
                frames.append(FrameDetections(t, boxes))
            return extract_causal_locus_tensor(frames)
        np.testing.assert_array_equal(static_features(crowded(0)), static_features(crowded(6)))

    def test_b3_digest_and_instantaneous_rule(self):
        spec = B3RuleSpec()
        self.assertEqual(spec, B3RuleSpec.from_json(spec.to_json()))
        self.assertEqual(spec.digest(), sha256(spec.to_json().encode()).hexdigest())
        self.assertNotEqual(spec.digest(), B3RuleSpec(expansion=1.).digest())
        x = extract_causal_locus_tensor(history(0))
        score = score_b3(x, spec)
        x[:-1] = 99
        self.assertEqual(score, score_b3(x, spec))
        x[-1, 0, F["dlogh_dt"]] = 1.5
        self.assertGreater(score_b3(x, spec), score)
        self.assertLessEqual(score_b3(x, spec), 1.)


class ModelAndProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(examples())
        cls.model = B3ResidualModel.fit(*training(cls.rows))

    def test_temporal_signal_and_same_static_baseline(self):
        X, y, roots = training(self.rows, "holdout")
        np.testing.assert_array_equal(static_features(X[0]), static_features(X[1]))
        self.assertEqual(b3_logit(X[0]), b3_logit(X[1]))
        models = [B3ResidualModel.fit(*training(self.rows), mode=m, dev=training(self.rows, "dev"))
                  for m in ("b3_only", "static_t15")]
        for model in models:
            self.assertEqual(model.selection, "dev")
            self.assertEqual(probes.auroc(y, [model.score(t) for t in X]), .5)
        self.assertEqual(self.model.selection, "train_grouped_5fold")
        scores = [self.model.score(t) for t in X]
        self.assertGreater(probes.auroc(y, scores), .95)
        self.assertGreater(probes.average_precision(y, scores), .95)
        with self.assertRaises(ValueError):
            B3ResidualModel.fit(X, y, roots, dev=(X, y, roots))

    def test_serialization_decomposition_and_latency(self):
        m = B3ResidualModel.from_json(self.model.to_json())
        self.assertEqual(m.to_json(), self.model.to_json())
        t = self.rows[1]["tensor"]
        self.assertEqual(m.logit(t), m.b3_scale * b3_logit(t, m.spec) + m.b3_bias + m.delta_theta(t))
        self.assertEqual(m.score(t), self.model.score(t))
        text = json.loads(m.to_json())
        text["spec"]["expansion"] = 1.
        with self.assertRaises(ValueError):
            B3ResidualModel.from_json(json.dumps(text))
        self.assertLess(min(timeit.repeat(lambda: m.score(t), number=100, repeat=3)) / 100, .001)

    def test_track_s_pinhole_and_front_only(self):
        history_s = [dict(decision_ns=100_000_000 * i,
                          visible_front_tracks=[dict(kind="vehicle", gap_m=10., lateral_m=1.),
                                                dict(kind="pedestrian", gap_m=18., lateral_m=-2.)],
                          front_cues=[dict(kind="occluder", score=.7)]) for i in range(16)]
        frames = track_s_history_to_frames(history_s)
        b, vru, cue = frames[0].boxes
        self.assertAlmostEqual((b.x1 + b.x2) / 2, .59)
        self.assertAlmostEqual(b.y2 - b.y1, .18)
        self.assertAlmostEqual(vru.y2 - vru.y1, 1.2 * 1.7 / 18)
        self.assertEqual((vru.class_group, cue.class_group, cue.conf), ("vru", "heavy_occluder", .7))
        altered = [dict(h, visible_rear_tracks=[dict(gap_m=0)], ego={}, episode=999) for h in history_s]
        self.assertEqual(frames, track_s_history_to_frames(altered))
        self.assertTrue(0 <= self.model.score(extract_causal_locus_tensor(frames)) <= 1)
        history_s[2]["decision_ns"] += 1
        with self.assertRaises(ValueError):
            track_s_history_to_frames(history_s)

    def test_suffix_replacement(self):
        p = probes.probe_suffix_replacement(self.rows, self.model, n_boot=20)
        self.assertEqual((p["status"], p["max_tensor_delta"], p["max_score_delta"]), ("PASS", 0., 0.))

    def test_source_only(self):
        rows = [dict(r, source=str(r["y"])) for r in self.rows]
        p = probes.probe_source_only(rows, n_boot=20)
        self.assertEqual(p["status"], "FAIL")
        self.assertEqual(p["auroc"], 1.)

    def test_position_only_and_root_bootstrap(self):
        p = probes.probe_position_only(self.rows, n_boot=20)
        self.assertEqual((p["status"], p["folds"], p["auroc"]), ("PASS", 5, .5))
        self.assertEqual(p["ci95"], [.5, .5])
        bad = [dict(r, elapsed=r["y"]) for r in self.rows]
        self.assertEqual(probes.probe_position_only(bad, n_boot=20)["status"], "FAIL")
        # Two roots, each having both classes. Resampling rows would produce
        # invalid single-class replicates, unlike this cluster bootstrap.
        args = ([0, 1, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"])
        stats = probes.evaluate_scores(*args, seed=9, n_boot=100)
        self.assertEqual(stats["n_boot_valid"], 100)
        self.assertEqual(stats["ci95"], [0., 1.])
        self.assertEqual(stats, probes.evaluate_scores(*args, seed=9, n_boot=100))

    def test_hud_only(self):
        bad = [dict(r, hud_border=[1 - r["y"]]) for r in self.rows]
        self.assertEqual(probes.probe_hud_only(bad, self.model, n_boot=20)["status"], "FAIL")

    def test_missingness_only(self):
        p = probes.probe_missingness_only(self.rows, self.model, n_boot=20)
        self.assertEqual(p["status"], "PASS")
        self.assertGreater(p["gain_check"]["margin"], 0.)
        empty = [FrameDetections(i, ()) for i in range(16)]
        bad = [dict(r, frames=empty, tensor=extract_causal_locus_tensor(empty)) if r["y"] else r
               for r in self.rows]
        self.assertEqual(probes.probe_missingness_only(bad, n_boot=20)["status"], "FAIL")

    def test_overlay_substitution(self):
        p = probes.probe_overlay_substitution(self.rows, self.model, n_boot=20)
        self.assertEqual(p["status"], "PASS")
        self.assertAlmostEqual(p["spearman"], 1.)
        self.assertEqual(p["top_decile_jaccard"], 1.)

    def test_time_order_destruction(self):
        p = probes.probe_time_order_destruction(self.rows, self.model, n_boot=20)
        self.assertEqual(p["status"], "PASS")
        self.assertGreater(p["delta_auroc_drop"], .2)
        self.assertLess(p["reverse_auroc"], p["auroc"])
        self.assertLess(p["shuffled_auroc"], p["auroc"])

    def test_order_probe_cannot_claim_static_gain(self):
        rows = []
        for row in self.rows:
            frames = [FrameDetections(t, []) for t in range(15)]
            kind = "vru" if row["y"] else "vehicle"
            frames.append(FrameDetections(15, [DetectionBox(.4, .4, .6, .6, kind)]))
            rows.append(dict(row, frames=frames, tensor=extract_causal_locus_tensor(frames)))
        model = B3ResidualModel.fit(*training(rows))
        p = probes.probe_time_order_destruction(rows, model, n_boot=20)
        self.assertEqual(p["auroc"], 1.)
        self.assertEqual(p["delta_auroc_drop"], 0.)
        self.assertEqual(p["status"], "FAIL")

    def test_playback_correction(self):
        p = probes.probe_playback_correction(self.rows, self.model, n_boot=20)
        self.assertEqual(p["status"], "PASS")
        self.assertEqual(p["factors"], [.75, 1.25])
        self.assertLess(p["max_phi_delta"], 1e-12)
        self.assertLess(p["max_time_delta"], 1e-12)

    def test_stratified_permutation(self):
        p = probes.probe_b3_stratified_residual_permutation(self.rows, self.model, n_boot=20)
        self.assertEqual(p["status"], "PASS")
        self.assertEqual(p["n_perm"], 200)
        self.assertLess(p["p_value"], .01)
        self.assertGreater(p["delta_auroc"], p["permuted_delta_auroc"])
        self.assertGreater(p["delta_ap"], p["permuted_delta_ap"])
        self.assertEqual(sum(p["stratum_sizes"]), 40)

    def test_repost_holdout(self):
        p = probes.probe_repost_component_holdout(self.rows, self.model, n_boot=20,
                                                 chronological_rows=self.rows,
                                                 chronological_model=self.model)
        self.assertEqual(p["status"], "PASS")
        self.assertGreater(p["chronological"]["delta_auroc"], 0)
        bad = self.rows + [dict(self.rows[0], split="holdout")]
        self.assertEqual(probes.probe_repost_component_holdout(bad, self.model)["status"], "FAIL")
        bad = [dict(r, chronological=True, era=1) for r in self.rows]
        self.assertEqual(probes.probe_repost_component_holdout(
            bad, self.model, n_boot=20)["chronological"]["status"], "FAIL")

    def test_full_suite(self):
        rows = [dict(r, chronological=r["split"] == "holdout") for r in self.rows]
        results = probes.run_full_placebo_suite(rows, self.model, n_boot=20)
        self.assertEqual(len(results), 10)
        self.assertEqual(json.loads(json.dumps(results, allow_nan=False)), results)
        for name, p in results.items():
            with self.subTest(probe=name):
                self.assertEqual(p["status"], "PASS")
                self.assertEqual(len(p["ci95"]), 2)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "scripts/hegel_contingency/run_bilibili_gate0a.py"
        spec = importlib.util.spec_from_file_location("gate0a", path)
        cls.cli = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(cls.cli)

    def test_canonical_matching_and_reuse(self):
        cli = self.cli
        args = cli.parse_args([])
        self.assertEqual((args.caliper, args.max_pairs, args.batch_size, args.device), (.35, 0, 64, "cuda:1"))
        records = [dict(record_id=str(i), event_id=str(i), split_group=str(i), episode=i,
                        clip_num=8, hud_clk=1, context=["bright"], ego_front_traffic=True,
                        is_intro=False, event_peak_sec=5 if i % 2 else 8, start=0., end=9.,
                        intervals=[[0., 4., "NORMAL_CANDIDATE"], [4., 9., "NORMAL_CANDIDATE"]])
                   for i in range(200)]
        records += [dict(records[0], record_id="intro", event_id="intro", is_intro=True),
                    dict(records[0], record_id="other", event_id="other", ego_front_traffic=False),
                    dict(records[0], record_id="repost")]
        with patch.object(Path, "rglob", return_value=[Path("test.jsonl")]), \
                patch.object(cli, "_records", return_value=records), patch.object(cli, "write_json"):
            events = cli.load_events(args.g5a_dir)
            panel = cli.matched_panel(args, events)
        self.assertEqual(len(events), 200)
        self.assertGreater(len(panel), 100)
        self.assertLessEqual(max(Counter(r["split_group"] for r in panel if not r["y"]).values()), 2)
        for case, quiet in zip(panel[::2], panel[1::2]):
            self.assertEqual(case["pair_id"], quiet["pair_id"])
            self.assertEqual(case["split"], quiet["split"])
            self.assertNotEqual(case["split_group"], quiet["split_group"])
            for field in ("elapsed", "remaining"):
                self.assertLessEqual(abs(case[field] - quiet[field]), .35)
            self.assertLessEqual(quiet["t_decision"] + 3, quiet["event_peak_sec"])
        self.assertEqual(len(cli.smoke_subset(panel, 5)), 10)
        self.assertEqual(probes.probe_position_only(panel, n_boot=10)["status"], "PASS")

    def test_pts_floor_and_cache_recovery(self):
        cli = self.cli
        pts = [i/30 for i in range(121)]
        self.assertEqual(cli.frame_indices(pts, 3.8), list(range(69, 115, 3)))
        self.assertIsNone(cli.frame_indices(pts, 1.49))
        self.assertIsNone(cli.frame_indices(pts[::4], 3.8))
        self.assertIsNone(cli.frame_indices(pts, 3.8, clean_start=2.31))
        self.assertEqual(cli.frame_indices(pts, 3.79999)[-1], 113)

        class Cache(BytesIO):
            def close(self):
                pass

            def fileno(self):
                return 0

        class Detector:
            def predict(self, images, **kwargs):
                data = np.array([[0., 10., 50., 70., .9, k] for k in (0, 1, 3, 2, 5, 7, 9)])
                boxes = SimpleNamespace(data=SimpleNamespace(cpu=lambda: data))
                return [SimpleNamespace(orig_shape=(100, 100), boxes=boxes)] * len(images)

        def batches(path, targets, size):
            self.assertEqual(max(targets), 114)
            image = np.zeros((100, 100, 3), dtype=np.uint8)
            yield [(i, image) for i in sorted(targets)]

        args = cli.parse_args([])
        cache = Cache()
        raw = [dict(ep=1, t_decision=t, record_id=str(j), pair_id="pair", clean_start=0.)
               for j, t in enumerate((3.8, 3.6))]
        rows = [dict(r) for r in raw]
        source = SimpleNamespace(st_size=100, st_mtime_ns=29)
        with patch.object(cli, "episode_paths", return_value={1: Path("a.mp4")}), \
                patch.object(cli, "packet_times", return_value=pts), \
                patch.object(cli, "_decode_batches", side_effect=batches) as decode, \
                patch.object(Path, "open", return_value=cache), patch.object(Path, "mkdir"), \
                patch.object(Path, "stat", return_value=source), patch.object(cli.os, "fsync"), \
                patch.object(Path, "read_bytes", return_value=b"weights"), \
                patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=lambda p: Detector())):
            self.assertEqual(cli.extract_detections(rows, args), [])
            self.assertEqual(len(rows[0]["frames"]), 16)
            self.assertEqual([b.class_group for b in rows[0]["frames"][0].boxes],
                             ["vru"]*3 + ["vehicle", "heavy_occluder", "heavy_occluder"])
            cache.write(b'{"interrupted":')
            self.assertEqual(cli.extract_detections(raw, args), [])
            self.assertEqual(raw, rows)
            self.assertEqual(len(cache.getvalue().splitlines()), 2)
            decode.assert_called_once()

    def test_hud_bounds_and_actual_grid(self):
        cli = self.cli
        self.assertEqual(cli._clock_seconds("12:11:10"), 43870)
        self.assertIsNone(cli._clock_seconds("12:60:00"))
        self.assertIsNone(cli._clock_fit([(0., 10), (2., 8)]))
        self.assertFalse(cli._clock_fit([(0., 10), (4., 14)])["rate_ok"])
        self.assertTrue(cli._clock_fit([(0., 86399), (110., 109)])["rate_ok"])
        readings = [dict(t=i+d, clock_sec=i) for i in range(7) for d in (0., .99)]
        event = dict(record_id="r", ep=1, split_group="g", event_peak_sec=5.5,
                     clean_start=0., clean_end=7.)
        events = [event, dict(event, record_id="speed")]
        data = [dict(record_id="r", frames=readings), dict(record_id="speed", t=2., speed_kmh=80)]
        with patch.object(Path, "glob", return_value=[Path("hud/a.jsonl")]), \
                patch.object(cli, "_records", return_value=data), \
                patch.object(cli, "episode_paths", return_value={1: Path("a.mp4")}), \
                patch.object(cli, "packet_times", side_effect=[[i/30 for i in range(211)], [1., 4.]]):
            good, sparse = [cli.audit_hud_clocks("g5b", events, "mp4") for _ in range(2)]
        self.assertEqual(good["rate_survivors"], 1)
        self.assertEqual(good["physical_grid_survivors"], 1)
        self.assertEqual(good["statuses"]["no_feasible_rate"], 1)
        self.assertEqual(sparse["rate_survivors"], 1)
        self.assertEqual(sparse["physical_grid_survivors"], 0)

    def test_cli_freeze_and_evaluation(self):
        cli = self.cli
        rows = list(examples())
        files = {}

        def write(path, text, **kwargs):
            files[path.name] = text

        with patch.object(cli, "load_events", return_value=[]), \
                patch.object(cli, "matched_panel", return_value=rows), \
                patch.object(cli, "extract_detections", return_value=[]), \
                patch.object(cli, "audit_hud_clocks", return_value={}), \
                patch.object(Path, "mkdir"), patch.object(Path, "write_text", autospec=True, side_effect=write), \
                patch.object(Path, "replace"), patch("builtins.print"):
            cli.main([])
        report = json.loads(files["gate0a_report.json.part"])
        self.assertEqual(set(report["holdout"]), {"b3_only", "static_t15", "temporal_residual"})
        self.assertEqual(report["holdout"]["temporal_residual"]["selection"], "dev")
        self.assertEqual(report["temporal_lift"]["static_t15"]["delta_auroc"], .5)
        self.assertEqual(report["temporal_lift"]["b3_only"]["ci95"], [.5, .5])
        self.assertEqual(report["b3_sha256"], sha256(files["b3_v1.json"].encode()).hexdigest())
        self.assertEqual(B3ResidualModel.from_json(files["b3_residual_model.json"]).mode,
                         "temporal_residual")
        self.assertEqual(len(report["probes"]), 10)
        self.assertEqual(report["probes"]["repost_component_holdout"]["status"], "PASS")

    def test_era_cut_preserves_disjoint_splits(self):
        rows = [dict(era=era, split=split) for era in range(10)
                for split in ("train", "dev", "holdout")]
        picked = self.cli._chronological_panel(rows)
        self.assertEqual([r["era"] for r in picked if r["split"] == "holdout"], [8, 9])
        self.assertTrue(all(r["era"] < 8 for r in picked if r["split"] != "holdout"))
        self.assertEqual(self.cli._chronological_panel([dict(r, era="unknown") for r in rows]), [])

    def test_position_gate_precedes_detector(self):
        cli = self.cli
        rows = [dict(r, clip_num=r["y"]) for r in examples()]
        with patch.object(cli, "load_events", return_value=[]), \
                patch.object(cli, "matched_panel", return_value=rows), \
                patch.object(cli, "extract_detections") as detect, patch.object(cli, "write_json"):
            with self.assertRaisesRegex(ValueError, "position-only gate"):
                cli.main([])
            detect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
