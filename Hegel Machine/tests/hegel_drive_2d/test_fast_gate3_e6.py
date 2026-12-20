"""E6 real-prefix smoke and synthetic one-shot integration controls."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from hegel_drive_2d.arena.world import generate
from hegel_drive_2d.bridges import ObservationState
from hegel_drive_2d.experiments import e6_reporting as reporting
from hegel_drive_2d.experiments.e6_bilibili import (
    DEV, TEST, Event, check_disjoint, extract, fork_time, header, load_bundle, prefix_check,
    split_clips, world_bank,
)
from hegel_drive_2d.experiments.e6_tabs import ablate, partitions, select_arm
from run_fast_gate3_e6_bilibili import main

BUNDLE = Path("/mnt/c/Users/erzhu/.gemini/antigravity/brain/"
              "cede71ac-2f96-4a41-a8bc-816b0a319ef9/scratch/e6_r2_v2_frozen_bundle.json.gz")


def _clip(i=1):
    frames, tracks, hud = [], [], []
    for j in range(9):
        t = j / 5
        frames.append(dict(t=t, segment_id=0, pose=dict(translation_metric=True),
                           c2w=[[0., 0., 1., 10*t], [-1., 0., 0., 0.], [0., -1., 0., 0.]],
                           plane=dict(d=1.5, covariance=[[0.] * 4 for _ in range(4)])))
        tracks.append(dict(t=t, track_id=5, label="car", source="bytetrack",
                           segment_id=0, surface_xy_m=[20.+8*t, 0.],
                           contact_type="WHEEL_GROUND", partial=False))
        hud.append(dict(t=t, speed_kmh=36.))
    return dict(episode=i, record_id=f"r{i}", event_id=f"ev{i}", split_group=f"g{i}",
                geometry=frames, tracks_offline=tracks, hud_backfill_frames=[],
                scenario=dict(event_peak_sec=1.1, scene_mechanism=0, hud_speed_series=hud),
                audit=dict(time_status="ANCHORED", rate_bounds=[1., 1.]),
                in_representative_500=i == 1, representative_500_meta=dict(ht_weight=2.))


def test_fit_evidence_and_prefix_are_causal():
    clip = _clip()
    fork = fork_time(clip)
    assert fork == .8 < clip["scenario"]["event_peak_sec"]
    pre = world_bank(clip, fork)
    retro = world_bank(clip, fork, retro=True)
    assert pre.obs.passed and retro.obs.passed
    assert pre.obs.fit_ids and pre.obs.held_ids and set(pre.obs.fit_ids).isdisjoint(pre.obs.held_ids)
    assert pre.roots[0].actor("ego").vx == 10.
    assert pre.roots[0].actor("lead").vx == pytest.approx(8.)
    assert pre.roots[0].actor("lead").x == pytest.approx(20 + 8*fork - 10*fork + 2)
    assert all(w.state_origin == "MEASURED" for w in pre.obs.theta_pre)
    assert all(w.state_origin == "RETROSPECTIVE_SMOOTHED" for w in retro.obs.theta_pre)
    clip["tracks_offline"][-1]["offline_surface_xy_m"] = [800., 4.]
    clip["scenario"]["hud_speed_series"][-1]["speed_kmh"] = 210.
    clip["geometry"][-1]["c2w"][0][3] = 900.
    assert pre == world_bank(clip, fork)
    assert not world_bank(clip, fork, retro=True).roots
    clip["tracks_offline"][4]["surface_xy_m"][0] += .01
    assert pre.roots == world_bank(clip, fork).roots
    clip["tracks_offline"][4]["surface_xy_m"] = [700., 9.]
    changed = world_bank(clip, fork)
    assert pre.obs.fitted == changed.obs.fitted
    assert not changed.roots and changed.obs.state == ObservationState.INFERENCE_BUDGET_EXHAUSTED


def test_missing_track_and_speed_are_not_filled():
    c = _clip()
    fork = fork_time(c)
    c["scenario"]["hud_speed_series"] = []
    bank = world_bank(c, fork)
    assert bank.roots and bank.evidence["state_origin"] == "FILTERED"
    assert not bank.obs.passed and bank.evidence["speed_source"] == "VO_MEDIA"
    c["geometry"][4]["pose"]["translation_metric"] = False
    assert world_bank(c, fork).evidence["reason"] == "MISSING_EGO_MOTION"
    c["hud_backfill_frames"] = [dict(t=t, speed_kmh=36.) for t in (.2, .4, .6, .8)]
    assert world_bank(c, fork).evidence["speed_source"] == "HUD"
    c["tracks_offline"][4]["surface_xy_m"] = None
    row = extract(c, DEV).row
    assert row["terminal_state"] == "INSUFFICIENT_OBSERVATION"
    assert row["release_decision"] == "HOLD" and row["theta_pre"] == 0
    c["scenario"]["event_peak_sec"] = fork
    assert fork_time(c) is None


def test_split_guards_and_crossing_partitions():
    clips = [_clip(i) for i in range(20)]
    for i, c in enumerate(clips):
        c["scenario"]["scene_mechanism"] = i % 2
    clips[1]["episode"] = clips[0]["episode"]
    dev, test = split_clips(clips)
    assert len({c["episode"] for c in dev}) == 8
    assert {c["record_id"] for c in dev} == {c["record_id"] for c in split_clips(clips[::-1])[0]}
    for field in ("event_id", "split_group", "episode"):
        with pytest.raises(ValueError, match="leakage"):
            check_disjoint(dev, [dict(test[0], **{field: dev[0][field]})])
    folds = list(partitions([header(c, DEV) for c in dev], [header(c, TEST) for c in test]))
    assert len(folds) == 4
    for name, train, held in folds:
        check_disjoint(train, held)
        if name.startswith("Cross-Mechanism"):
            assert {c["scene_mechanism"] for c in held}.isdisjoint(c["scene_mechanism"] for c in train)
        if name == "Cross-Time":
            assert max(r["episode"] for r in train) < min(r["episode"] for r in held)


def test_three_arms_and_no_retrospective_promotion():
    row = dict(header(_clip(), DEV), resolved=True, b_obs=True, b_do=True, b_exec=True,
               obs_state="COMPATIBLE_SET_AVAILABLE", safety_veto=False, prior_sensitive=False)
    event = Event(row, (generate("occluded_crossing", dt=.4),))
    result = ablate((event,), seed=42, quota=2)
    reports = result.report["arms"]
    assert {r["proposals"] for r in reports.values()} == {2}
    assert len({r["simulation_budget"] for r in reports.values()}) == 1
    for r in reports.values():
        assert r["accepted"] + sum(r["rejections"].values()) == r["proposals"]
        assert r["score_folds"][0]["training"] == 0
    with pytest.raises(ValueError, match="Dev-E6"):
        ablate((Event(dict(row, split=TEST), event.roots),), seed=42, quota=1)
    retro = Event(dict(row, resolved=False, retrospective=dict(resolved=True)), event.roots)
    empty = ablate((retro,), seed=42, quota=1)
    assert empty.report["status"] == "NO_RESOLVED_DONORS"
    assert all(r["Y_alias_per_simulation"] is None for r in empty.report["arms"].values())
    for scores, chosen in (((0, 1, 2), "C"), ((1, 0, 2), "C"), ((0, 2, 1), "B"),
                           ((0, 1, 1), "B"), ((2, 1, 2), "A"), ((0, 0, 0), "A")):
        assert select_arm(dict(zip("ABC", scores))) == chosen


def test_synthetic_one_shot_freezes_before_confirmation(monkeypatch, tmp_path):
    clips = tuple(_clip(i) for i in range(1, 9))
    meta = dict(n_r2_clips=8, n_r2_in_rep500=1, rep500_total_weight_sum=200., sha256="fixture")
    monkeypatch.setattr(reporting, "load_bundle", lambda _: (clips, meta))
    observed = []
    real = reporting.extract

    def guarded(clip, split):
        if split == TEST:
            assert (tmp_path / reporting.SEAL).is_file()
            observed.append(clip["record_id"])
        return real(clip, split)

    monkeypatch.setattr(reporting, "extract", guarded)
    args = dict(bundle="", mode="full", workers=1, seed=42, out_dir=tmp_path)
    summary = reporting.run(**args)
    assert len(observed) == len(set(observed)) == 5
    assert summary["kill_3b"]["r2"]["denominator"] == 8
    assert summary["kill_3b"]["r2_mass"]["rate"] == .01
    assert summary["kill_3b"]["prior_flip"]["unknown"] == 8
    for regime in summary["confirmation"]["Cross-Episode"]["regimes"].values():
        assert len(regime["all"]) == 7
        for values in regime["slices"].values():
            assert sum(m["M_11"]["denominator"] for m in values.values()) == 5
    with pytest.raises(ValueError, match="one-shot"):
        reporting.run(**args)
    assert len(observed) == 5


def test_frozen_bundle_hash_is_required(tmp_path):
    path = tmp_path / "bundle.gz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        load_bundle(path)


if BUNDLE.is_file():
    def test_real_prefix_and_worker_parity(tmp_path):
        clips, meta = load_bundle(BUNDLE)
        dev, test = split_clips(clips)
        assert len(clips) == 109 and len(dev) + len(test) == 109
        assert len({c["episode"] for c in clips}) == 104
        check_disjoint(dev, test)
        assert meta["rep500_total_weight_sum"] == 26973.
        original = next(c for c in dev if world_bank(c, fork_time(c)).roots)
        at = fork_time(original)
        bank = world_bank(original, at)
        changed = deepcopy(original)
        for stream in (changed["geometry"], changed["tracks_offline"], changed["hud_backfill_frames"],
                       changed["scenario"]["hud_speed_series"]):
            stream[:] = [r for r in stream if r["t"] <= at]
        changed["scenario"]["event_peak_sec"] += 100.
        assert world_bank(changed, fork_time(changed)) == bank
        assert all(prefix_check(r) and not r.rear_observed for r in bank.roots)
        for workers in ("1", "2"):
            main(["--bundle", str(BUNDLE), "--mode", "smoke", "--seed", "42",
                  "--workers", workers, "--out-dir", str(tmp_path / workers)])
        for name in (reporting.SUMMARY, reporting.LEDGER, reporting.SEAL):
            assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes()
        rows = [json.loads(s) for s in (tmp_path / "1" / reporting.LEDGER).read_text().splitlines()]
        assert len(rows) == 109
        assert all(r["support"] == "SEALED" for r in rows if r["split"] == TEST)
