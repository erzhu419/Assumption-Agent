"""Two-arm single-decision forks. Keep all subsequent inputs on the original path."""
import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter,process_time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from cepr_drift.arrival import revise_response
from cepr_drift.engine import MAX_ATTEMPTS
from cepr_drift.runner import SUITES,_new_agent,_evaluate
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.replay_saved_blocks import SavedResponses,read_track,outcome


class Fork(SavedResponses):
    def __init__(self,items,enabled):
        super().__init__(items, fixed=True)
        self.enabled=enabled
        self.signatures=[]
        self.research=[]

    def propose(self, request):
        self.signatures.append(canonical_sha256([request.target_components,request.budgeted_context]))
        response=super().propose(request)
        if self.enabled:
            response,note=revise_response(request,response,MAX_ATTEMPTS)
            if note:
                self.research.append(note)
        return response


def blocks(root,ref):
    with gzip.open(ref) as f:
        expected=json.load(f)
    prior={(r["block"],r["arm"],r["step"]):r for r in expected["rows"] if r["track"].startswith("2B")}
    for block in sorted(root.glob("*.jsonl.blocks")):
        if block.name in expected["incomplete_blocks"]:
            continue
        for path in sorted(block.glob("*.jsonl")):
            config,items=read_track(path)
            track=config["block_track"]
            if not track.startswith("2B"):
                continue
            entries=iter(items)
            for arm in config["arms"]:
                labels=dict(suite_name="op_plan",arm_name=arm,track_name=track)
                baseline=SUITES["op_plan"](seed=config["seed"])[track]
                branch=SUITES["op_plan"](seed=config["seed"])[track]
                jobs=[]
                for original, paired in zip(baseline,branch,strict=True):
                    entry=next(entries)
                    key=block.name,arm,original.public_view.step_idx
                    expected_row=prior.pop(key)
                    assert expected_row["old"]==outcome(entry["row"])
                    assert (original.public_view.input_digest()==paired.public_view.input_digest()
                            ==entry["row"]["input_sha256"])
                    jobs.append((key,original,paired,entry["proposals"],expected_row["replay"]))
                yield labels,jobs
            assert next(entries,None) is None
    assert not prior


def run(root,ref):
    t=perf_counter()
    cpu=process_time()
    rows=[]
    for labels,jobs in blocks(root,ref):
        a=_new_agent(labels["arm_name"])
        for key,batch,paired,items,reference in jobs:
            branch=deepcopy(a)
            before,after=Fork(items,False),Fork(items,True)
            orig=_evaluate(batch,a,before,labels)
            revised=_evaluate(paired,branch,after,labels)
            assert outcome(orig)==reference
            assert before.signatures==after.signatures
            assert orig["probe_steps_used"]==revised["probe_steps_used"]
            for k in ("llm_calls","total_cost"):
                assert orig["cost_entry"][k]==revised["cost_entry"][k]
            rows.append(dict(key=key,before=outcome(orig),after=outcome(revised),
                             evidence=after.research,changed=after.changed,
                             signature=canonical_sha256(before.signatures),
                             calls=len(before.calls),before_cpu=orig["cost_entry"]["cpu_sec"],
                             after_cpu=revised["cost_entry"]["cpu_sec"],
                             public=revised["public_verdict"]["failure_signatures"]))
    assert len(rows)==60
    return dict(rows=rows,wall=perf_counter()-t,host_cpu=process_time()-cpu)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:]))))
