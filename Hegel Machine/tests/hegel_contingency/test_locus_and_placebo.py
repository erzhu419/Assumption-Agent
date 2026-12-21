"""Offline Gate 0A contracts. No detector, GPU, network or external video."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import importlib.util
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import sys
from threading import Barrier, Event, current_thread, main_thread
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

    def test_a6_tied_b3_permutation_keeps_duplicate_windows_together(self):
        roots = [r for r in self.rows if r["split"] == "holdout"][:4]
        self.assertEqual(len({r["split_group"] for r in roots}), 4)
        self.assertEqual([r["y"] for r in roots], [0, 1, 0, 1])
        self.assertEqual(len({b3_logit(r["tensor"]) for r in roots}), 1)
        for copies in (2, 1, 3):
            rows = [r for r in roots for _ in range(copies)]
            result = probes.probe_b3_stratified_residual_permutation(rows, self.model, n_boot=0)
            self.assertEqual(result["stratum_sizes"], [4])
            self.assertEqual(result["n_perm"], 24)
            self.assertEqual(result["p_value"], 1/6)
            self.assertEqual(result["p_value_ap"], 1/6)
            self.assertEqual(result["status"], "FAIL")

    def test_a6_deciles_weight_each_root_once(self):
        # Unequal numbers of windows, with B3 values spanning several bins per root.
        rows = [dict(split_group=str(i), y=i % 2, b3=i+offset)
                for i in range(20) for offset in ((-10, 10) if i % 2 else (-10, 0, 10))]
        b = np.array([r["b3"] for r in rows], float)
        delta = np.array([r["y"] for r in rows], float)
        with patch.object(probes, "_components", return_value=(b, b, delta)):
            result = probes.probe_b3_stratified_residual_permutation(rows, n_boot=0, n_perm=20)
        self.assertEqual(result["stratum_sizes"], [2] * 10)
        self.assertFalse(result["exact"])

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

    @staticmethod
    def record(i, episode, peak):
        return dict(record_id=str(i), event_id=str(i), split_group=str(i), episode=episode,
                    view_name="ego_front", traffic=1, is_intro_clip1=False, hud_clk=1,
                    clip_num=3, era=0, clean_start=0., clean_end=13., event_peak_sec=peak)

    def load(self, records):
        with patch.object(Path, "rglob", return_value=[Path("1a.jsonl")]), \
                patch.object(self.cli, "_records", return_value=records):
            return self.cli.load_events("g5a")

    def test_a1_identical_histories_on_one_causal_grid(self):
        cli = self.cli
        args = cli.parse_args([])
        records = [self.record(i, 2*i, (7.4, 7.6, 8.5, 8.5)[i % 4]) for i in range(400)]
        events = self.load(records)
        cases = Counter(t for _, _, t, y in cli._labeled_opportunities(events) if y)
        self.assertEqual(cases, {5.5: 200, 6.5: 200})
        # Every original peak lies in the closed exclusion interval at BOTH times.
        with patch.object(cli, "write_json"), self.assertRaisesRegex(ValueError, "no N2 matches"):
            cli.matched_panel(args, events)

        # Add eligible controls with the same 13 s history to measure held-out AUROC.
        donors = [self.record(400+i, 2*i+1, 10.5) for i in range(400)]
        with patch.object(cli, "write_json"):
            panel = cli.matched_panel(args, self.load(records + donors))
        self.assertEqual(len(panel), 800)
        self.assertEqual(probes.probe_position_only(panel, n_boot=0)["status"], "PASS")
        pts = [i/10 for i in range(131)]
        stream = []
        for t in pts:
            x = .48 if t == 4.7 else .32
            stream.append([DetectionBox(x - .02, .4, x + .02, .61, "vru", .9)])
        for row in panel:
            idx = cli.frame_indices(pts, row["t_decision"])
            frames = [FrameDetections(j, stream[k]) for j, k in enumerate(idx)]
            row["tensor"] = extract_causal_locus_tensor(frames)
        for case, quiet in zip(panel[::2], panel[1::2]):
            self.assertEqual(case["t_decision"], quiet["t_decision"])
        model = B3ResidualModel.fit(*training(panel), dev=training(panel, "dev"))
        x, y, _ = training(panel, "holdout")
        self.assertEqual(probes.auroc(y, [model.logit(t) for t in x]), .5)

    def test_a2_missing_lineage_cannot_create_independent_splits(self):
        records = [self.record(i, 1, 7.5) for i in (0, 9)]
        self.assertEqual([self.cli._split(r["record_id"]) for r in records], ["train", "holdout"])
        with self.assertRaisesRegex(ValueError, "lineage"):
            self.load([{k: v for k, v in r.items() if k not in ("split_group", "event_id")}
                       for r in records])
        for key in ("split_group", "event_id"):
            for value in (None, "", " \t", 9):
                broken = [dict(r, **{key: value}) for r in records]
                if value is None:
                    for r in broken:
                        del r[key]
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "lineage"):
                    self.load(broken)

    def test_a3_all_episode_peaks_exclude_quiet_windows(self):
        peaks = [(1, 7.5), (1, 8.5), (2, 7.5), (4, 8.5)]
        events = self.load([self.record(i, ep, p) for i, (ep, p) in enumerate(peaks)])
        labels = [(e["ep"], t, y) for e, _, t, y in self.cli._labeled_opportunities(events)]
        self.assertIn((1, 5.5, 1), labels)
        self.assertNotIn((1, 5.5, 0), labels)
        # The 8.5 s peak alone already excludes 5.5 s under the new guard.
        # A later event would supply this quiet window unless the first peak is indexed.
        later = dict(events[1], event_peak_sec=10.5)
        for siblings in ([later], [later, events[0]], [events[0], later]):
            quiet = [t for e, _, t, y in self.cli._labeled_opportunities(siblings)
                     if e is later and not y]
            self.assertEqual(5.5 in quiet, len(siblings) == 1)

    def test_grid_origin_followup_and_closed_quiet_guard(self):
        def windows(peak, end):
            event = dict(self.record(1, 1, peak), ep=1, clean_start=.17, clean_end=end)
            return [(float(t), y) for _, _, t, y in self.cli._labeled_opportunities([event])]

        self.assertEqual(windows(3.67, 4.17), [(1.67, 1)])
        self.assertEqual(windows(3.67, 4.169), [])
        self.assertEqual(windows(3.92, 4.67), [])  # Two equally close grid points.
        for peak in (1.17, 5.17):
            self.assertNotIn((1.67, 0), windows(peak, 6.17))
        for peak in (1.169, 5.171):
            self.assertIn((1.67, 0), windows(peak, 6.17))
        quiet = [t for t, y in windows(13.17, 13.17) if not y]
        self.assertEqual(len(set(quiet)), 8)
        self.assertTrue(all(round((t - 1.67) * 2, 9).is_integer() for t in quiet))

        # 4.1 - 1.6 rounds below 2.5 in binary floating point.
        events = self.load([dict(self.record(i, i + 1, p), clean_start=.1, clean_end=4.1)
                            for i, p in enumerate((3.6, .5))])
        with patch.object(self.cli, "write_json"):
            pair = self.cli.matched_panel(self.cli.parse_args([]), events)
        self.assertEqual([r["remaining"] for r in pair], [2.5, 2.5])

    def audit_clocks(self, events, readings, pts):
        with patch.object(Path, "glob", return_value=[Path("hud/a.jsonl")]), \
                patch.object(self.cli, "_records", return_value=readings), \
                patch.object(self.cli, "episode_paths", return_value={1: Path("0001.mp4")}), \
                patch.object(self.cli, "packet_times", return_value=pts):
            return self.cli.audit_hud_clocks("g5b", events, "mp4")

    def test_a4_outside_peak_never_clamped_to_last_ocr(self):
        bad = dict(self.record("bad", 1, 10.), clean_end=7., clip_end_sec=13.)
        clip = dict(self.record("clip", 1, 10.), clip_end_sec=7.)
        early = dict(self.record("early", 1, 1.), clean_start=2.)
        valid = dict(self.record("valid", 1, 7.), clean_end=7.)
        events = self.load([bad, clip, early, valid])
        self.assertEqual([e["record_id"] for e in events], ["valid"])
        frames = [dict(t=i+d, clock_sec=i) for i in range(7) for d in (0., .99)]
        frames.append(dict(t=7., clock_sec=7))
        readings = [dict(record_id=rid, frames=frames) for rid in ("bad", "valid")]
        audit = self.audit_clocks(events, readings, [i/30 for i in range(211)])
        self.assertNotIn("bad", audit["records"])
        self.assertEqual(audit["records"]["valid"]["status"], "grid_ok")
        near = self.load([dict(bad, event_peak_sec=7.0000005)])
        self.assertEqual(near[0]["event_peak_sec"], 7.0000005)

    def test_a5_exact_80_ms_ocr_matches_physical_grid(self):
        samples = [(0., 0), (7.16, 8), (16.16, 16)]
        events = self.load([dict(self.record("r", 1, 10.), clean_end=16.16)])
        readings = [dict(record_id="r", t=t, clock_sec=c) for t, c in samples]
        report = self.audit_clocks(events, readings, [i/50 for i in range(809)])
        row = report["records"]["r"]
        self.assertEqual(row["width_s"], .08)
        self.assertTrue(row["rate_ok"])
        self.assertEqual(row["status"], "grid_ok")
        self.assertFalse(self.cli._clock_fit([(0., 0), (7.161, 8), (16.161, 16)])["rate_ok"])

    def test_b1_all_gate0a_directories_checked_before_io(self):
        with patch.object(self.cli, "load_events") as load:
            for option in ("--g5a-dir", "--mp4-dir", "--g5b-dir", "--cache-dir", "--out-dir"):
                for marker in ("halos_eval_only", "bench2drive220"):
                    with self.subTest(option=option, marker=marker), \
                            self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                        self.cli.main([option, f"data/{marker}/nested"])
            load.assert_not_called()

    def test_episode_1899_bvid_resolution_and_separate_peak_tables(self):
        cli = self.cli
        a, b = "BV12PLg65EPe", "BV1BR7r6tEqK"
        files = [Path(f"1899_{v}.mp4") for v in (a, b)]
        with patch.object(Path, "glob", return_value=files):
            paths = cli.episode_paths("mp4")
        events = self.load([dict(self.record(1, 1899, 7.5), bvid=a),
                            self.record(2, f"1899_{b}", 10.5)])
        self.assertEqual([cli._resolve_video(paths, e) for e in events], files)
        self.assertEqual(cli._resolve_video(paths, dict(ep=1899, record_id=f"{b}_clip2")), files[1])
        with self.assertRaisesRegex(ValueError, "ambiguous episode"):
            cli._resolve_video(paths, dict(ep=1899))
        labels = [(e["bvid"], y) for e, _, t, y in cli._labeled_opportunities(events) if t == 5.5]
        self.assertCountEqual(labels, [(a, 1), (b, 0)])

        rows = [dict(e, t_decision=5.5, pair_id="pair") for e in events]
        stat = SimpleNamespace(st_size=100, st_mtime_ns=29)
        with patch.object(cli, "episode_paths", return_value=paths), \
                patch.object(cli, "packet_times", return_value=[]) as packets, \
                patch.object(Path, "open", return_value=BytesIO()), patch.object(Path, "mkdir"), \
                patch.object(Path, "stat", return_value=stat), patch.object(Path, "read_bytes", return_value=b""):
            self.assertEqual(cli.extract_detections(rows, cli.parse_args([])), ["pair"])
            self.assertCountEqual([c.args[0] for c in packets.call_args_list], files)

        frames = [dict(t=i+d, clock_sec=i) for i in range(12) for d in (0., .99)]
        readings = [dict(record_id=e["record_id"], frames=frames) for e in events]
        with patch.object(cli, "episode_paths", return_value=paths), \
                patch.object(Path, "glob", return_value=[Path("hud/a.jsonl")]), \
                patch.object(cli, "_records", return_value=readings), \
                patch.object(cli, "packet_times", return_value=[i/30 for i in range(361)]) as packets:
            report = cli.audit_hud_clocks("g5b", events, "mp4")
            self.assertEqual(report["physical_grid_survivors"], 2)
            self.assertEqual([c.args[0] for c in packets.call_args_list], files)

    def test_g5a_non_edit_peak_walk_and_edit_blocklist(self):
        normal = "NORMAL_CANDIDATE"
        spans = [(0, 1, normal), (1, 2, "JUMP_CUT"), (2, 4, normal), (4, 6, normal),
                 (6, 7, "EVENT_PEAK"), (7, 8, normal), (8, 9, "OTHER"), (9, 11, normal)]
        record = self.record("r", 1, 6.5)
        record["state_intervals"] = [dict(start_sec=a, end_sec=b, state=s) for a, b, s in spans]
        event, = self.load([record])
        self.assertEqual((event["clean_start"], event["clean_end"]), (2., 8.))
        for edit in ("JUMP_CUT", "INTERSTITIAL_CARD", "REPLAY", "FREEZE", "DIGITAL_ZOOM"):
            record["state_intervals"][4]["state"] = edit
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "no canonical"):
                self.load([record])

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
            t = quiet["t_decision"]
            self.assertFalse(t - .5 <= quiet["event_peak_sec"] <= t + 3.5)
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

    def test_packet_index_sorts_keyframes_with_pts_and_probes_once(self):
        cli = self.cli
        self.addCleanup(cli._packet_index.cache_clear)
        packets = [dict(pts=90, flags="K_"), dict(pts=30), dict(pts=60, flags="KD"),
                   dict(pts=0, flags="K_")]
        index = dict(streams=[dict(time_base="1/1000")], packets=packets)
        result = SimpleNamespace(stdout=json.dumps(index), stderr="")
        with patch.object(cli.subprocess, "run", return_value=result) as probe:
            times = cli.packet_times("reordered.mp4")
            pts, keys = cli._packet_index("reordered.mp4")
            self.assertIs(pts, times)
            np.testing.assert_array_equal(pts, [0., .03, .09])
            np.testing.assert_array_equal(keys, [0, 2])
            probe.assert_called_once()
            self.assertIn("stream=time_base:packet=pts,flags", probe.call_args.args[0])
            packets.append(dict(pts=30, flags="K_"))
            result.stdout = json.dumps(index)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                cli.packet_times("duplicate.mp4")

    def test_short_or_unindexed_video_uses_sequential_decoder(self):
        cli = self.cli
        path = Path(__file__)
        with patch.object(cli, "_decode_batches_sequential", return_value=["sequential"]) as slow, \
                patch.object(cli, "_packet_index", side_effect=[OSError(), (np.arange(200), [])]) as probe:
            self.assertEqual(list(cli._decode_batches(path, {180}, 1)), ["sequential"])
            probe.assert_not_called()
            for target in (181, 182):
                self.assertEqual(list(cli._decode_batches(path, {target}, 1)), ["sequential"])
                slow.assert_called_with(path, {target}, 1)
            self.assertEqual(probe.call_count, 2)

    def test_verified_keyframe_seek_and_cluster_fallback(self):
        cli = self.cli
        pts = np.arange(900) / 30 + (np.arange(900) // 11) * .003
        keys = np.array([0, 210, 390, 570, 801])
        dense = list(range(801, 819))
        targets = [211, 391, 590, 593, *dense]

        class Capture:
            def __init__(self, drift=0.):
                self.i = -1
                self.drift = drift
                self.seeks = []
                self.retrieved = []
                self.released = False

            def isOpened(self):
                return True

            def set(self, prop, ms):
                self.seeks.append((prop, ms))
                # A seek can land earlier than requested. Frame counting would be wrong.
                self.i = int(np.argmin(abs(pts * 1000 - ms))) - 3
                return True

            def grab(self):
                self.i += 1
                return self.i < len(pts)

            def get(self, prop):
                if self.drift == "stalled" and self.i == 818:
                    return pts[817] * 1000
                return pts[self.i] * 1000 + (self.drift if self.i == 818 else 0.)

            def retrieve(self):
                self.retrieved.append(self.i)
                return True, self.i

            def release(self):
                self.released = True

        for drift in (0., 3.9, 5., -5., "stalled"):
            fast, sequential = Capture(drift), Capture()
            captures = iter((fast, sequential))
            cv2 = SimpleNamespace(CAP_PROP_POS_MSEC=7, VideoCapture=lambda path: next(captures), error=RuntimeError)
            with self.subTest(drift=drift), patch.dict(sys.modules, cv2=cv2), \
                    patch.object(cli, "TemporaryFile", side_effect=BytesIO) as spool, \
                    patch.object(cli, "_packet_index", return_value=(pts, keys)):
                batches = list(cli._decode_batches(Path(__file__), set(targets), 2))
                spool.assert_called_once()
                self.assertEqual([x for batch in batches for x in batch], [(i, i) for i in targets])
                self.assertTrue(all(0 < len(batch) <= 2 for batch in batches))
                # The middle cluster's keyframe is only 179 frames ahead.
                self.assertEqual(fast.seeks, [(7, pts[i] * 1000) for i in (210, 801)])
                self.assertTrue(fast.released)
                failed = drift not in (0., 3.9)
                self.assertEqual(fast.retrieved, targets[:-1] if failed else targets)
                self.assertEqual(fast.i, 819 if drift == -5. else 818)
                # Even a full batch from the failed cluster must be discarded.
                self.assertEqual(sequential.retrieved, dense if failed else [])
                self.assertEqual(sequential.released, failed)

    @contextmanager
    def _mock_videos(self, decode, predict):
        cli = self.cli
        cache = BytesIO()
        paths = {i: Path(f"{i}.mp4") for i in (1, 2)}
        source = SimpleNamespace(st_size=100, st_mtime_ns=29)
        detector = SimpleNamespace(predict=predict)

        def fsync(fd):
            self.assertIs(current_thread(), main_thread())

        with patch.object(cli, "episode_paths", return_value=paths), \
                patch.object(cli, "packet_times", return_value=np.arange(121) / 30), \
                patch.object(cli, "_decode_batches", decode), patch.object(cli, "_boxes", return_value=()), \
                patch.object(Path, "open", return_value=nullcontext(cache)), patch.object(Path, "mkdir"), \
                patch.object(Path, "stat", return_value=source), patch.object(cache, "fileno", return_value=0), \
                patch.object(cli.os, "fsync", side_effect=fsync) as sync, \
                patch.object(Path, "read_bytes", return_value=b"weights"), \
                patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=lambda p: detector)):
            args = cli.parse_args(["--decode-workers", "2", "--batch-size", "2"])
            rows = [dict(ep=i, t_decision=3.8, record_id=str(i), pair_id="pair", clean_start=0.)
                    for i in paths]
            yield rows, args, cache, sync

    def test_parallel_decode_cache_recovery(self):
        cli = self.cli
        self.assertEqual(cli.parse_args([]).decode_workers, 6)
        with patch.object(sys, "stderr"), self.assertRaises(SystemExit):
            cli.parse_args(["--decode-workers", "0"])
        barrier = Barrier(2, timeout=5)

        def decode(path, targets, size):
            self.assertIsNot(current_thread(), main_thread())
            barrier.wait()
            image = np.full((8, 8, 3), 85 * int(path.stem), dtype=np.uint8)
            indices = sorted(targets)
            for i in range(0, len(indices), size):
                yield [(j, image) for j in indices[i:i+size]]

        def predict(images, **kwargs):
            self.assertIs(current_thread(), main_thread())
            self.assertEqual((kwargs["batch"], kwargs["device"]), (2, "cuda:1"))
            return [None] * len(images)

        with self._mock_videos(decode, predict) as (rows, args, cache, sync):
            rows.append(dict(rows[0], pair_id="reuse"))
            raw = [dict(r) for r in rows]
            self.assertEqual(cli.extract_detections(rows, args), [])
            for row in rows:
                self.assertEqual([f.frame_index for f in row["frames"]], list(range(16)))
                self.assertAlmostEqual(row["hud_border"][0], row["ep"] / 3)
            complete = cache.getvalue()
            self.assertEqual(len(complete.splitlines()), 2)
            cache.write(b'{"interrupted":')
            with patch.object(cli, "_decode_batches") as retry:
                self.assertEqual(cli.extract_detections(raw, args), [])
                retry.assert_not_called()
            self.assertEqual(raw, rows)
            self.assertEqual(cache.getvalue(), complete)
            self.assertEqual(sync.call_count, 2)

    def test_one_decode_worker_and_progress(self):
        cli = self.cli

        def decode(path, targets, size):
            self.assertIs(current_thread(), main_thread())
            for i in sorted(targets):
                yield [(i, np.zeros((8, 8, 3)))]

        with self._mock_videos(decode, lambda images, **kw: [None]) as (rows, args, cache, sync), \
                patch.object(cli, "monotonic", side_effect=[10., 12.]), \
                patch.object(sys, "stderr", StringIO()) as progress:
            args.decode_workers = 1
            rows = [dict(rows[i % 2], record_id=str(i)) for i in range(251)]
            self.assertEqual(cli.extract_detections(rows, args), [])
            self.assertEqual(sync.call_count, 251)
            self.assertEqual(progress.getvalue(), "[gate0a] cached 250/251 windows (125.0 win/s)\n")

    def test_parallel_worker_exception_propagates(self):
        barrier = Barrier(2, timeout=5)

        def decode(path, targets, size):
            barrier.wait()
            if path.stem == "1":
                raise OSError("truncated video")
            for i in sorted(targets):
                yield [(i, np.zeros((8, 8, 3)))]

        with self._mock_videos(decode, lambda images, **kw: [None] * len(images)) as (rows, args, cache, _):
            with self.assertRaisesRegex(OSError, "truncated video"):
                self.cli.extract_detections(rows, args)
            for line in cache.getvalue().splitlines():
                self.assertEqual(len(json.loads(line)["frames"]), 16)

    def test_parallel_detector_failure_unblocks_full_queue(self):
        full = Event()

        def decode(path, targets, size):
            if path.stem == "2":
                self.assertTrue(full.wait(timeout=5))
                return
            for j, i in enumerate(sorted(targets)):
                if j == 5:
                    full.set()
                yield [(i, None)]

        def predict(images, **kwargs):
            self.assertTrue(full.wait(timeout=5))
            raise RuntimeError("detector failed")

        with self._mock_videos(decode, predict) as (rows, args, cache, sync):
            with self.assertRaisesRegex(RuntimeError, "detector failed"):
                self.cli.extract_detections(rows, args)
            sync.assert_not_called()
            self.assertEqual(cache.getvalue(), b"")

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

    def test_episode_paths_allows_bvid_only_filenames(self):
        cli = self.cli
        files = [Path("0001_BV1Pb4y197kN.mp4"), Path("u_BV115411L7JA.mp4")]
        with patch.object(Path, "glob", return_value=files):
            indexed = cli.episode_paths("mp4")
        self.assertEqual(indexed[1], files[0])
        self.assertEqual(indexed["BV1Pb4y197kN"], files[0])
        self.assertEqual(indexed["BV115411L7JA"], files[1])
        self.assertEqual(cli._bvid({"clip_id": "BV12PLg65EPe:0001"}), "BV12PLg65EPe")
        with patch.object(Path, "glob", return_value=[Path("unrecognized_clip.mp4")]):
            with self.assertRaisesRegex(ValueError, "unrecognized episode"):
                cli.episode_paths("mp4")


if __name__ == "__main__":
    unittest.main()
