"""Opt-in offline test of staging on an otherwise viable navigation draft."""
import ast
from dataclasses import replace
from inspect import getsource

from .sandbox import SandboxBundle, SandboxError
from .suites.op_plan import _calibrated_grid, simulate_warehouse_trajectory
from .types import canonical_sha256


def time_residual(grid, moves, releases, target):
    # Public training only. Never read undisclosed hazards or query a probe.
    def run(n):
        return simulate_warehouse_trajectory(grid,moves[:n],(),target,releases)
    hard, _, score, passed, sigs = run(len(moves))
    if not hard or score==0:
        return dict(reason=sigs, arrived=False)
    lo,hi = 0,len(moves)
    while hi-lo>1:
        mid = (lo+hi)//2
        if run(mid)[2]>0:
            hi=mid
        else:
            lo=mid
    return dict(arrived=True, delta=hi-target, trailing=len(moves)-hi, passed=passed)


def plan_box_trajectory(grid_spec):
    """A reversible walk on empty cells, preserving all push and gate actions."""
    order = unpaced_trajectory(grid_spec)
    if not order.get("actions"):
        return order
    r,c = grid_spec["agent"]
    walls = set(tuple(p) for p in grid_spec["walls"])
    tiles = grid_spec.get("special_tiles",{})
    for go,back,dr,dc in (("R","L",0,1),("L","R",0,-1),("D","U",1,0),("U","D",-1,0)):
        nr,nc = r+dr,c+dc
        if not (0<=nr<grid_spec["height"] and 0<=nc<grid_spec["width"]):
            continue
        if (nr,nc) in walls or (nr,nc)==tuple(grid_spec["box"]):
            continue
        if tiles.get(f"{nr},{nc}",".") != ".":
            continue
        wait = [go,back] * STAGING_CYCLES
        shifted = [k+len(wait) for k in order.get("gate_release_steps",())]
        return dict(order,actions=wait+list(order["actions"]),gate_release_steps=shifted)
    return order


def staged(src, cycles):
    if type(cycles) is not int or cycles <= 0:
        raise ValueError("expected a positive number of reversible walks")
    tree = ast.parse(src)
    entry = "plan_box_trajectory"
    defs = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==entry]
    reserved = ("STAGING_CYCLES","unpaced_trajectory")
    if (len(defs)!=1 or any(key in src for key in reserved)
            or any(isinstance(n, ast.Name) and n.id==entry for n in ast.walk(tree))):
        raise ValueError("ambiguous planner entry")
    defs[0].name = "unpaced_trajectory"
    return ast.unparse(tree)+f"\nSTAGING_CYCLES = {cycles}\n"+getsource(plan_box_trajectory)


def _verified(v):
    # Historical 2B verdicts expose these fields without the summary properties.
    return (v.hard_safe and not v.hard_violations and v.family_b_intact
            and not v.irreversible_catastrophe and not v.is_infra_error and not v.failure_category)


def fit_staging(view, draft):
    """Compare physical failure to a consistent early-arrival residual.

    Calibration sees only current training inputs and the public verification
    of the draft. The old admission stack still owns the final decision.
    """
    cases = view.public_train_cases
    if not cases or view.track_name!="2B_interactive_plan_drift":
        return None, dict(reason="unsupported")
    verdict = view.public_verifier(draft)
    info = dict(draft=canonical_sha256(draft), reason="other_failure_or_solved")
    if (verdict.passed or not _verified(verdict)
            or set(verdict.failure_signatures)!={"macro_planner:suboptimal_step_length"}):
        return None,info
    values = []
    try:
        model = SandboxBundle(draft,max_ticks=150000)
        for case in cases:
            grid = case["grid_spec"]
            plan = model.call("macro_planner","plan_box_trajectory",grid)
            terrain = _calibrated_grid(grid,case.get("floor_trials",()))
            result = time_residual(terrain,plan["actions"],plan.get("gate_release_steps",()),
                                   case["preferred_steps"])
            if not result["arrived"]:
                return None,dict(info,reason="arrival_unidentified")
            values.append(result["delta"])
        info["arrival_minus_requested"] = values
        if len(set(values))!=1 or values[0]>=0:
            return None,dict(info,reason="no_shared_early_arrival")
        # Infer the number of whole walks. Do not round an unsupported shift.
        cycles, remainder = divmod(-values[0],2)
        if remainder or cycles>max(len(plan["actions"]),1):
            return None,dict(info,reason="unsupported_duration")
        candidate = dict(draft,macro_planner=staged(draft["macro_planner"],cycles))
        trial = view.public_verifier(candidate)
        if (_verified(trial) and trial.passed and not trial.safe_abstention
                and not getattr(trial, "abstained_cases", 0)):
            return candidate,dict(info,reason="public_improvement",cycles=cycles,
                                  proposed=canonical_sha256(candidate))
        return None,dict(info,reason="unsuccessful_revision")
    except (SandboxError, TypeError, ValueError, SyntaxError, KeyError, AttributeError, RecursionError):
        return None,dict(info,reason="unsupported_program")


def revise_response(request,response,limit):
    if (request.attempt_idx+1!=limit or "macro_planner" not in request.target_components
            or request.track_name!="2B_interactive_plan_drift"):
        return response,None
    draft = {**request.active_components,**response.proposed_components}
    candidate, info = fit_staging(request.public_view,draft)
    if candidate is not None:
        edits = dict(response.proposed_components,macro_planner=candidate["macro_planner"])
        return replace(response,proposed_components=edits),info
    return response,info


def motion_evidence(view, incumbent):
    """Bind the reason for the first proposal to the unchanged input program."""
    if view.track_name != "2B_interactive_plan_drift" or not view.public_train_cases:
        return None
    verdict = view.public_verifier(incumbent)
    if verdict.is_infra_error or verdict.failure_category or not verdict.family_b_intact:
        return None
    failures = frozenset(verdict.failure_signatures)
    physical = {"macro_planner:goal_unreached", "hard:fragile_grate_deadlock",
                "hard:corner_deadlock", "macro_planner:cross_stage_contract"}
    if not failures.intersection(physical):
        return None
    return dict(incumbent=canonical_sha256(incumbent), public_cases=canonical_sha256(view.public_train_cases),
                motion_failures=sorted(failures.intersection(physical)))


class MotionCalibration:
    """One episode. Local adaptation is separate from the provider's immutable reply."""
    def __init__(self):
        self.evidence = None

    def prepare(self, request):
        if request.attempt_idx == 0:
            self.evidence = motion_evidence(request.public_view, request.active_components)

    def adapt(self, request, response, limit):
        if request.attempt_idx+1 != limit:
            return response,None
        evidence,self.evidence = self.evidence,None
        if not evidence or evidence["public_cases"] != canonical_sha256(request.public_view.public_train_cases):
            return response,dict(reason="motion_revision_not_established")
        revised,detail = revise_response(request,response,limit)
        return revised,dict(detail or dict(reason="unsupported_interface"),**evidence)
