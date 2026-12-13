"""Withdraw a structural assumption from existing studies. Never re-grade a revised program."""
from collections import Counter
from itertools import product
import gzip
import json
from pathlib import Path
import sys
from time import process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cepr_drift.identification import RULES, WIRES, logical
from cepr_drift.inquiry import InquiryHegel, TRACK
from cepr_drift.procedure_credit import read_tape
from cepr_drift.sandbox import SandboxBundle
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256
from scripts.cepr_drift.replay_credit import frozen_pair
from scripts.cepr_drift.recursive_preflight import warm, write

EXCEPTION = tuple(sorted(set(RULES) | {r ^ (1 << m) for m in range(1, 8) for r in RULES}))
GENERAL = tuple(range(0, 256, 2))


def possible(tape, library, check=None):
    def agrees(r, wire):
        if check is not None and (r >> check[0]) & 1 != check[1]:
            return False
        return all(v == (wire[a-8] if a >= 8 else (r >> logical(a, wire)) & 1) for a,v in tape)
    return [(r, w) for r,w in product(library, WIRES) if agrees(r,w)]


def agreement(worlds):
    if not worlds:
        raise ValueError("empty evidence support")
    bits = 255
    for g,_ in worlds:
        bits &= ~(g ^ worlds[0][0])
    return bits


def example(worlds, incumbent):
    rule, wire = next((r,w) for r,w in worlds if r!=incumbent)
    diff = incumbent ^ rule
    m = (diff & -diff).bit_length()-1
    return dict(incumbent=incumbent, rival=rule, wiring=wire, logical_input=m,
                predictions=[(r>>m)&1 for r in (incumbent,rule)])


def archive(archive_dir):
    with (archive_dir/"choices.jsonl").open() as fp:
        chosen = {(s,t):row["mixture"]["method"] for s,t,row in map(json.loads,fp)}
    with gzip.open(archive_dir/"records.jsonl.gz") as fp:
        for row in map(json.loads,fp):
            key = row["stream"],row["step"]
            if row["arm"] != "flat" and row["trace"]["method"] == chosen.get(key):
                yield chosen.pop(key), row["trace"]
    assert not chosen


def confirmation(t, programs):
    order = t["check"]["input"]
    keys = tuple(k for k in order if k.startswith("attr_"))
    if len(keys)!=3:
        raise ValueError("lost anonymous coordinates")
    m = sum(1 << i for i,k in enumerate(keys) if order[k])
    outputs = [p.call("compliance_finalize", "quote_invoice", order) for p in programs]
    if outputs[0] == outputs[1]:
        raise ValueError("ambiguous check")
    expected = t["check"]["expected"]
    bit = outputs.index(expected)
    if bit != (t["rule"]>>m)&1:
        raise ValueError("saved confirmation contradicts selected rule")
    return m,bit


def recover_programs(frozen, destination):
    agent, bootstrap = warm(build_rule_repo_suite(seed=42)[TRACK], InquiryHegel)
    programs = {canonical_sha256(w.components):w.components for w in agent._history}
    write(destination/"program_bank.json", dict(programs=[programs[x] for x in frozen["bank"]], bills=bootstrap))


def run(root, frozen, dest):
    start = process_time()
    saved = json.loads((dest/"program_bank.json").read_text())
    assert list(map(canonical_sha256,saved["programs"]))==frozen["bank"]
    programs = [SandboxBundle(x) for x in saved["programs"]]
    methods = {m.digest:m for m in frozen_pair(frozen)}
    total = Counter()
    hist = {k:Counter() for k in ("monotone","one","free")}
    reports = []
    for m,t in archive(root):
        tape = read_tape(t, frozen["bank"], methods[m])
        admitted = t["status"]=="admitted"
        check = confirmation(t,programs) if admitted else None
        total["admitted" if admitted else "withheld"] += 1
        result = dict(scope=t["scope"],check=check,reads=len(tape))
        for key,rules in (("monotone",RULES),("one",EXCEPTION),("free",GENERAL)):
            prior = possible(tape,rules)
            after = possible(tape,rules,check)
            supported = agreement(after)
            assert (agreement(prior)&supported) == agreement(prior)
            if key=="monotone":
                assert sorted({r for r,_ in prior}) == t["surviving"]
                assert (supported==255) == admitted
            result[key] = dict(before=agreement(prior),after=supported,
                               explanations=len({r for r,_ in after}))
            if admitted:
                hist[key][supported.bit_count()] += 1
                if key!="monotone":
                    # Even an extra exception limited to one untested setting suffices.
                    true_rule = t["rule"]
                    wire = next(w for r,w in after if r == true_rule)
                    tested = {0,check[0]}|{logical(a,wire) for a,_ in tape if a<8}
                    rival = true_rule ^ (1 << min(set(range(8))-tested))
                    assert (rival,wire) in after
                    result[key]["witness"] = example([(rival,wire)],true_rule)
            total[key+"_known"] += supported.bit_count()
        reports.append(result)
    assert total["admitted"]==60 and total["withheld"]==12
    write(dest/"countermodels.json", reports)
    return dict(totals=total, known_distribution=hist, language_sizes=[len(RULES),len(EXCEPTION),len(GENERAL)],
                recovery=sum(b["total_cost"] for b in saved["bills"]), cpu_seconds=process_time()-start)


if __name__=="__main__":
    data, selection, out = map(Path,sys.argv[1:])
    f = json.loads(selection.read_text())
    if not (out/"program_bank.json").exists():
        recover_programs(f,out)
    print(json.dumps(run(data, f, out)))
