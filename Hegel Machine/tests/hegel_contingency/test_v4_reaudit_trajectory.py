"""Adversarial rollout clock checks for Discover and the engineering screen."""
from pathlib import Path

import pytest

from hegel_contingency.tree_promotion import DevEpisodeOutcome
from test_contingency_arms_and_firewall import logged_step, step
from test_v4_carla_dev29_and_telemetry import screen

loop, matrix = screen.loop, screen.matrix


def _trajectory(count, *, completed=True, script_executed=True):
    run = dict(decisions=[dict(observation=dict(decision_ns=i * 50_000_000)) for i in range(count)],
               timeline={})
    metrics = dict(completed=completed, script_executed=script_executed,
                   ticks=count, horizon_seconds=count * matrix.fixtures.DT)
    return run, metrics


def test_p1_11_fractional_prehistory_requires_71_plus_87_decisions():
    root = dict(prehistory_s=3.51)
    with pytest.raises(ValueError, match="trajectory"):
        loop._verify_trajectory(root, *_trajectory(157), "selection")
    loop._verify_trajectory(root, *_trajectory(158), "selection")


@pytest.mark.parametrize("claim", ["script_executed", "rescue_eligible"])
def test_new_p1_03_first_post_prehistory_decision_is_required_for_credit(claim):
    root = dict(prehistory_s=3.51)
    run, metrics = _trajectory(71, completed=False, script_executed=False)
    loop._verify_trajectory(root, run, metrics, "Discover")
    metrics[claim] = True
    with pytest.raises(ValueError, match="trajectory"):
        loop._verify_trajectory(root, run, metrics, "Discover")
    run, metrics = _trajectory(72, completed=False, script_executed=False)
    metrics[claim] = True
    loop._verify_trajectory(root, run, metrics, "Discover")


@pytest.fixture(scope="module")
def replay(request):
    from test_v4_carla_dev29_and_telemetry import EngineeringScreenTests

    class Fixture(EngineeringScreenTests):
        pass

    request.addfinalizer(Fixture.doClassCleanups)
    Fixture.setUpClass()
    return Fixture()


def _panel(replay):
    root = matrix._partition_roots(replay.data, "discover")[0]
    panel = object.__new__(loop.DiscoverPanel)
    panel.manifest_digest = replay.data["sha256"]
    panel.roots = {str(root["root_id"]): root}
    panel.version = "v2"
    panel.stack = (replay.ledger["follower_cohort"], replay.ledger["carla_versions"])
    panel.execution_options = ("predictive_v1", True)
    return panel, root


def test_new_p1_03_two_tick_b0_collision_cannot_be_rescued(replay, monkeypatch):
    def forged_rows(partition):
        for row in replay.rows(partition):
            if row["regime"] == "E" and row["arm"] == "B0":
                assert row["run"]["collisions"] and not row["safe"] and row["metrics"]["script_executed"]
                row["run"]["decisions"] = row["run"]["decisions"][:2]
                row["metrics"].update(completed=False, ticks=2, horizon_seconds=.1)
            yield row

    monkeypatch.setattr(matrix, "iter_jsonl", forged_rows)
    with pytest.raises(ValueError, match="selection trajectory"):
        screen.evaluate_screen(replay.folder, replay.manifest, replay.xmls, ["selection"], ["unopened_confirmation"])

    panel, root = _panel(replay)
    row = next(r for r in forged_rows("selection") if r["regime"] == "E" and r["arm"] == "B0")
    row.update(root=root, root_id=root["root_id"], mechanism=root["mechanism"])
    row["run"]["seed"] = matrix.fixtures.SEED + root["root_id"]
    monkeypatch.setattr(matrix, "iter_jsonl", lambda _: iter([row]))
    with pytest.raises(ValueError, match="Discover trajectory"):
        panel._load("discover", {"B0"})


def test_p1_11_diagnose_rejects_completed_branches_truncated_at_anchor(replay, monkeypatch):
    panel, root = _panel(replay)
    config = replay.runs[loop.ARM]["config"]
    tree, support = Path(config["tree_json_path"]), Path(config["leaf_support_path"])
    world_id = f"{root['root_id']}/E/exogenous"
    parent = DevEpisodeOutcome(world_id, root["family_uid"], "E", False)
    anchor = 30

    def trace(**options):
        worker = matrix._tree_worker()
        worker.handle(dict(cmd="reset", mode="contingency", episode_id="branch", config=dict(config, **options)))
        return [logged_step(worker, step(i, gap=25. if i == anchor else None)) for i in range(anchor + 1)]

    prefix = trace()
    shared = dict(world_id=world_id, partition="discover", regime="E", timing="exogenous",
                  tree_sha256=replay.ledger["tree_sha256"], library_version="v2", anchor_tick=anchor)
    request = dict(shared, root_id=root["root_id"], anchor_trace_decisions=prefix)
    rows = []
    for policy in loop.bank.continuation_policies("v2"):
        branch = trace(continuation_policy=policy, continuation_anchor=anchor)
        assert len(matrix._trace(branch, loop.ARM, None, shared["tree_sha256"])) == 31
        digest = loop.bank.verify_common_prefix(prefix, branch, anchor)
        metrics = dict(script_executed=True, legal=True, completed=True, timeout=False,
                       follower_tracking_ok=True, ticks=31, horizon_seconds=1.55)
        outcome = matrix._continuation_outcome(True, metrics, [], anchor_receipt=branch[anchor]["receipt"])
        rows.append(dict(shared, root_id=parent.root_id, scenario_id=root["root_id"], policy=policy,
                         prefix_digest=digest, branch_trace=branch, source_manifest_digest=panel.manifest_digest,
                         follower_cohort=panel.stack[0], versions=panel.stack[1], timeline={},
                         safe=True, collisions=[], metrics=metrics, **outcome,
                         **matrix._continuation_telemetry(branch, anchor, "", outcome)))
    monkeypatch.setattr(panel, "run", lambda *args, **kwargs: "branches")
    monkeypatch.setattr(matrix, "iter_jsonl", lambda _: iter(rows))
    with pytest.raises(ValueError, match="Discover continuation trajectory"):
        panel.diagnose(0, tree, support, [parent], [request])
