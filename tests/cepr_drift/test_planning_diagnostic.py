from scripts.cepr_drift.planning_diagnostic import time_residual


def simple():
    return dict(height=3,width=5,agent=(1,0),box=(1,1),goal=(1,3),walls=[],special_tiles={})


def test_residual_is_at_first_delivery_not_end_of_tape():
    assert time_residual(simple(),["R","R","L","R"],(),4) == dict(arrived=True,delta=-2,trailing=2,passed=False)
    assert time_residual(simple(),["R"],(),4)["arrived"] is False


def test_motion_failure_is_not_late_delivery():
    grid = dict(simple(), special_tiles={"1,2":"="})
    result = time_residual(grid,["R","R"],(),2)
    assert not result["arrived"] and "delta" not in result


def test_reversible_staging_keeps_geometry_and_shifts_releases():
    from cepr_drift.arrival import staged
    from cepr_drift.sandbox import SandboxBundle
    prior = "def plan_box_trajectory(grid_spec):\n    return dict(actions=['R','R'], gate_release_steps=[0])"
    for cycles in (1,2,3):
        b = SandboxBundle({"macro_planner":staged(prior,cycles)})
        grid = dict(simple(), special_tiles={"1,2":"+"})
        result = b.call("macro_planner","plan_box_trajectory",grid)
        assert result["actions"][-2:]==["R","R"] and result["gate_release_steps"]==[cycles*2]
        assert time_residual(grid,result["actions"],result["gate_release_steps"],cycles*2+2)["delta"] == 0
    grid["walls"]=[(0,0),(2,0)]
    assert b.call("macro_planner","plan_box_trajectory",grid)["actions"]==["R","R"]


def test_only_consistent_early_training_drafts_are_revised():
    from types import SimpleNamespace
    from cepr_drift.arrival import fit_staging
    from cepr_drift.suites.op_plan import _bind_2b_public
    from cepr_drift.suites.op_policies import grid_sources
    from cepr_drift.suites.op_plan import _seed_and_native_2b
    program=dict(_seed_and_native_2b()[1],**grid_sources())
    def try_targets(targets):
        cases=tuple(dict(grid_spec=simple(),preferred_steps=y) for y in targets)
        view=SimpleNamespace(public_train_cases=cases,track_name="2B_interactive_plan_drift",
                             public_verifier=_bind_2b_public(cases))
        return fit_staging(view,program)
    assert try_targets([4,4])[1]["reason"]=="public_improvement"
    for y in ([],[2],[4,6],[5],[0]):
        assert try_targets(y)[0] is None


def test_missing_replay_answer_stops_instead_of_filling_a_draft():
    from types import SimpleNamespace
    import pytest
    from scripts.cepr_drift.arrival_forks import Fork
    with pytest.raises(ValueError,match="unrecorded proposal"):
        Fork([],True).propose(SimpleNamespace(target_components=(),budgeted_context="new"))


def test_motion_premise_is_measured_and_scoped_to_training_cases():
    from types import SimpleNamespace
    from cepr_drift.suites.op_plan import _bind_2b_public, _seed_and_native_2b
    from cepr_drift.arrival import MotionCalibration, motion_evidence
    from cepr_drift.suites.op_policies import grid_sources
    base = dict(_seed_and_native_2b()[1], **grid_sources())
    failed = dict(base,macro_planner="def plan_box_trajectory(grid_spec):\n    return dict(actions=['R'])")
    def make(cases):
        return SimpleNamespace(track_name="2B_interactive_plan_drift",public_train_cases=cases,
                               public_verifier=_bind_2b_public(cases))
    view=make((dict(grid_spec=simple(),preferred_steps=4),))
    assert motion_evidence(view,base) is None
    assert motion_evidence(make(()),failed) is None
    assert motion_evidence(view,failed)["motion_failures"] == ["macro_planner:goal_unreached"]
    policy=MotionCalibration()
    policy.prepare(SimpleNamespace(public_view=view,attempt_idx=0,active_components=failed))
    stale=SimpleNamespace(public_view=make((dict(grid_spec=simple(),preferred_steps=2),)),attempt_idx=1)
    assert policy.adapt(stale,object(),2)[1]["reason"] == "motion_revision_not_established"
    assert policy.evidence is None
