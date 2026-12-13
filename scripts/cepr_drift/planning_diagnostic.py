"""Saved-answer, read-only study. No provider. Keep private evaluation out of synthesis."""
from pathlib import Path
from collections import Counter
from time import perf_counter
import gzip
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.runner import SUITES, _new_agent, _evaluate
from cepr_drift.types import canonical_sha256
from cepr_drift.sandbox import SandboxBundle, SandboxError
from cepr_drift.suites.op_plan import _calibrated_grid
from cepr_drift.arrival import time_residual
from scripts.cepr_drift.replay_saved_blocks import SavedResponses, read_track, outcome


class Drafts(SavedResponses):
    def __init__(self, items):
        super().__init__(items, fixed=True)
        self.drafts = []

    def propose(self, request):
        response = super().propose(request)
        self.drafts.append((dict(request.active_components),
                            {**request.active_components, **response.proposed_components},
                            request.diagnostics, response.coupled_components))
        return response


def describe(view, program):
    verdict = view.public_verifier(program)
    result = dict(digest=canonical_sha256(program), public=verdict.completed,
                  signatures=verdict.failure_signatures, cases=[])
    try:
        bundle=SandboxBundle(program, max_ticks=150000)
        for case in view.public_train_cases:
            grid = case["grid_spec"]
            plan = bundle.call("macro_planner","plan_box_trajectory",grid)
            if not isinstance(plan,dict) or "actions" not in plan:
                result["cases"].append(dict(reason=["no_plan"]))
                continue
            calibrated = _calibrated_grid(grid,case.get("floor_trials",()))
            args=plan["actions"],plan.get("gate_release_steps",()),case["preferred_steps"]
            result["cases"].append(dict(loaded=time_residual(calibrated,*args),
                                        nominal=time_residual(grid,*args)))
    except (SandboxError, KeyError, ValueError, TypeError, AttributeError) as exc:
        result["error"]=type(exc).__name__
    if verdict.completed:
        result["validation"]=view.val_slice_verifier(program).completed if view.val_slice_verifier else None
        result["twin"]=view.twin_verifier(program).completed if view.twin_verifier else None
    return result


def examine(root, ref):
    start=perf_counter()
    with gzip.open(ref) as f:
        baseline=json.load(f)
    expected={(r["block"],r["arm"],r["step"]):r for r in baseline["rows"] if r["track"].startswith("2B")}
    results=[]
    for block in sorted(root.glob("*.jsonl.blocks")):
        if block.name in baseline["incomplete_blocks"]:
            continue
        for file in sorted(block.glob("*.jsonl")):
            meta,items=read_track(file)
            track=meta["block_track"]
            if not track.startswith("2B"):
                continue
            entries=iter(items)
            for arm in meta["arms"]:
                agent=_new_agent(arm)
                for batch in SUITES["op_plan"](seed=meta["seed"])[track]:
                    view=batch.public_view
                    entry=next(entries)
                    prior=expected.pop((block.name,arm,view.step_idx))
                    assert view.input_digest()==entry["row"]["input_sha256"] and prior["old"]==outcome(entry["row"])
                    archive=Drafts(entry["proposals"])
                    actual=_evaluate(batch,agent,archive,dict(suite_name="op_plan",track_name=track,arm_name=arm))
                    assert outcome(actual)==prior["replay"]
                    candidates={}
                    calls=[]
                    for old,new,diag,coalition in archive.drafts:
                        for p in (old,new):
                            sig=canonical_sha256(p)
                            if sig not in candidates:
                                candidates[sig]=describe(view,p)
                        calls.append(dict(old=canonical_sha256(old),new=canonical_sha256(new),
                                          diagnostic_keys=sorted(diag), coupled=coalition,
                                          edits=sorted(k for k in new if new[k]!=old[k])))
                    results.append(dict(block=block.name,arm=arm,step=view.step_idx,actual=outcome(actual),
                                        public=actual["public_verdict"]["failure_signatures"],
                                        candidates=candidates,calls=calls,changed=archive.changed))
            assert next(entries,None) is None
    assert not expected and len(results)==60
    return dict(seconds=perf_counter()-start, rows=results)


if __name__=="__main__":
    print(json.dumps(examine(*map(Path,sys.argv[1:]))))
