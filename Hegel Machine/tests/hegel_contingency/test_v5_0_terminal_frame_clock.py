"""The final application is observable even though it has no decision of its own."""
import pytest

from hegel_contingency import overlay_v3
from hegel_contingency.contact_adjudication import extract_contact_profile
from hegel_contingency.ipc_protocol import _EGO_OPTIONAL, make_packet_digest
from hegel_contingency.overlay_screen import OverlayPanelV3


START, N = 1000, 157
END = START + N
COHORT = "continuous_gap_delayed"


@pytest.fixture
def panel():
    return OverlayPanelV3("selection_v3", dict(corridors=[], scenarios=[]), dict(follower_cohort=COHORT))


def _row(*hits, scene_ticks=()):
    decisions = [dict(frame=f, applied_frame=f + 1, observation=dict(ego=dict.fromkeys(_EGO_OPTIONAL, 0.)))
                 for f in range(START, END)]
    run = dict(timeline=dict(observation_start_frame=START), decisions=decisions,
               snapshots=[dict(frame=f) for f in range(START, END + 1)],
               include_lane_geometry=True, follower_cohort=COHORT, actors=dict(ego=1, cross=2, rear=3),
               collisions=[dict(frame=START + tick, actor_id=1, other_actor_id=actor) for tick, actor in hits],
               scene_contacts=[dict(frame=START + tick, actor_id=3, other_actor_id=2) for tick in scene_ticks])
    return dict(run=run, safe=not hits, attempt_uid="clock-test")


def _arm(panel, row):
    trajectory = panel._observed_trajectory(row, make_packet_digest(row))
    assert trajectory["n_ticks"] == N
    assert trajectory["last_applied_frame"] == END
    profile = extract_contact_profile(row["run"])
    return overlay_v3._arm_evidence(dict(trajectory=trajectory, contact_profile=profile, safe=row["safe"],
                                         legal=True, rescue_eligible=False))


def _outcome(arm):
    return overlay_v3._outcome("0/E/exogenous", "family", "E", arm)


@pytest.mark.parametrize("hits, scene_ticks, first, followup", [
    pytest.param((), (), None, 0, id="collision-free"),
    pytest.param(((75, 2), (N, 2)), (), 75, N - 75 - 1, id="ongoing-at-end"),
    pytest.param(((N, 2),), (), N, 0, id="first-at-end"),
    pytest.param(((75, 2), (N, 3)), (), 75, N - 75 - 1, id="secondary-at-end"),
    pytest.param(((N, 2), (N, 2)), (), N, 0, id="duplicate-at-end"),
    pytest.param((), (N,), None, 0, id="scene-only-at-end"),
    pytest.param(((0, 2),), (), 0, N - 1, id="at-origin"),
    pytest.param(((N - 1, 2),), (), N - 1, 0, id="last-decision"),
])
def test_contact_clock_round_trip(panel, hits, scene_ticks, first, followup):
    row = _row(*hits, scene_ticks=scene_ticks)
    arm = _arm(panel, row)
    outcome = _outcome(arm)
    profile = outcome.contact_profile
    assert outcome.safe is row["safe"]
    assert profile == extract_contact_profile(row["run"])
    assert (profile.first_tick, profile.followup_ticks) == (first, followup)
    assert arm["contact_profile"]["n_events"] == profile.event_count == len(hits)
    roles = {2: "cross", 3: "rear"}
    assert profile.raw_events == tuple((tick, roles[actor], actor, None) for tick, actor in hits)
    assert profile.primary_roles == {roles[actor] for tick, actor in hits if tick == first}
    assert profile.all_roles == {roles[actor] for _, actor in hits}
    if "rear" in profile.all_roles:
        assert dict(profile.first_tick_by_role)["rear"] == N


@pytest.mark.parametrize("tick", [-1, N + 1])
@pytest.mark.parametrize("sensor", ["collisions", "scene_contacts"])
def test_raw_callback_outside_observation(panel, tick, sensor):
    # Scene callbacks are validated here. Only ego callbacks enter the serialized profile.
    row = _row((tick, 2)) if sensor == "collisions" else _row(scene_ticks=(tick,))
    with pytest.raises(ValueError, match="frame|contact log"):
        panel._observed_trajectory(row, make_packet_digest(row))
    with pytest.raises(ValueError, match="frame"):
        extract_contact_profile(row["run"])


def _rehash(arm):
    # Keep both commitments current so a stale digest cannot mask a clock error.
    arm["trajectory_source_digest"] = overlay_v3._trajectory_source_digest(arm, arm["contact_profile"]["raw_events"])
    arm["trajectory_digest"] = make_packet_digest({k: v for k, v in arm.items() if k != "trajectory_digest"})


@pytest.mark.parametrize("hits, tick", [
    (((0, 2),), -1),
    (((N, 2),), N + 1),
    (((75, 2), (N, 2)), N + 1),
])
def test_reconstructed_callback_outside_observation(panel, hits, tick):
    arm = _arm(panel, _row(*hits))
    profile = arm["contact_profile"]
    events = profile["raw_events"]
    events[-1][0] = tick
    if len(events) == 1:
        profile.update(first_tick=tick, first_tick_by_role=[["cross", tick]], followup_ticks=max(0, N - tick - 1))
    digest = make_packet_digest(events)
    profile.update(events=events, event_digest=digest, raw_events_digest=digest)
    _rehash(arm)
    with pytest.raises(ValueError, match="contact"):
        _outcome(arm)


@pytest.mark.parametrize("tick", [75, N])
def test_collision_marked_safe(panel, tick):
    row = _row((tick, 2))
    arm = _arm(panel, row)
    row["safe"] = arm["safe"] = True
    with pytest.raises(ValueError, match="safe"):
        panel._observed_trajectory(row, make_packet_digest(row))
    _rehash(arm)
    with pytest.raises(ValueError, match="safe"):
        _outcome(arm)


def test_terminal_contact_cannot_claim_followup(panel):
    arm = _arm(panel, _row((N, 2)))
    arm["contact_profile"]["followup_ticks"] = 1
    _rehash(arm)
    with pytest.raises(ValueError, match="contact clock"):
        _outcome(arm)


@pytest.mark.parametrize("sensor", ["collisions", "scene_contacts"])
def test_non_list_contact_log(panel, sensor):
    row = _row()
    row["run"][sensor] = ()
    with pytest.raises(ValueError, match="contact log"):
        panel._observed_trajectory(row, make_packet_digest(row))


@pytest.mark.parametrize("snapshots", [None, [], [dict(frame=END - 1)], [dict(frame=END + 1)]])
def test_missing_or_misaligned_terminal_snapshot(panel, snapshots):
    row = _row((N, 2))
    if snapshots is None:
        del row["run"]["snapshots"]
    else:
        row["run"]["snapshots"] = snapshots
    with pytest.raises(ValueError, match="snapshot"):
        panel._observed_trajectory(row, make_packet_digest(row))
