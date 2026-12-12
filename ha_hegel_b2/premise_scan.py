"""Finite premise probes, separate from the original proof-only score."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from .real_guards import R13, selected
from .spectrum import check, digest
from .validation_transfer import CACHE, LIMIT, eligible, lean, load_validation, prepare, split_target

BASE = ["simp_all", "norm_num at * <;> linarith", "omega", "aesop"]
MONO = ("have strict := Real.strictMonoOn_log (show (2:ℝ) ∈ Set.Ioi 0 by norm_num) "
        "(show (3:ℝ) ∈ Set.Ioi 0 by norm_num) (by norm_num)\n")
QUANTIFIED = re.compile(r"\(([a-zA-Z]\w*)\s*:\s*∀\s+(\w+(?:\s+\w+)*)\s*([:,])")
ERRORS = (RuntimeError, ValueError, subprocess.TimeoutExpired)


def templates(binders):
    candidates = QUANTIFIED.findall(binders)
    if not candidates:
        return []
    name, variables, _ = max(candidates, key=lambda x: len(x[1].split()))
    second = " 0" if len(variables.split()) > 1 else ""
    probes = []
    for i, j in ((0, 1), (2, 3)):
        prefix = (f"have boundaryLeft := {name} {i}{second}\n"
                  f"have boundaryRight := {name} {j}{second}\n"
                  "norm_num at boundaryLeft boundaryRight\n")
        probes.append(prefix + (MONO if i == 2 and "log" in binders else "") + "linarith")
    return probes


def schedule(row, index):
    base = dict(index=index, id=row["id"], header=digest(row["header"]),
                statement=digest(row["formal_statement"]))
    try:
        header = row["header"].strip()
        if not header.startswith("import Mathlib") or not all(
                not l.strip() or l.startswith("open ") for l in header.splitlines()[1:]):
            raise ValueError("header")
        binders, _ = split_target(row)
        if any(c in binders for c in ('#', '"', '--', '/-')):
            raise ValueError("unsupported binder syntax")
    except ValueError as err:
        return {**base, "skip": str(err)}
    if not binders:
        return {**base, "skip": "no explicit binders"}
    probes = templates(binders)
    policies = {"native": [0, 1, 2, 3], "specialize": [0, 1, 4, 5] if probes else [0, 1, 2, 3]}
    return {**base, "programs": BASE+probes, "policies": policies}


def freeze(dest):
    old = selected()
    pilot = prepare()[0]
    rows = eligible(load_validation(), pilot)
    if old != rows[:24] or len(rows) < 48:
        raise ValueError("R13 roster mismatch")
    control = {**old[7], "id": "positive_exponent_control",
               "formal_statement": old[7]["formal_statement"].replace(
                   "p.Prime →", "p.Prime → 0 < n →", 1)}
    cohort = [control, *rows[:48]]
    panel = [schedule(row, i-1) for i, row in enumerate(cohort)]
    data = dict(cache=CACHE, code=digest(Path(__file__).read_text()),
                r13=digest((R13/"selection.json").read_text()), panel=panel,
                remaining=len(rows)-48)
    file = dest/"scan_plan.json"
    serial = json.dumps(data, ensure_ascii=False, indent=2)
    if not file.exists():
        with file.open("x") as out:
            out.write(serial)
    elif file.read_text() != serial:
        raise ValueError("changed inputs or detector")
    return cohort, panel


def screen_source(header, binders, programs):
    s = header.strip()+"\nset_option linter.unusedTactic false\nset_option linter.unreachableTactic false\n"
    for j, tactic in enumerate(programs):
        s += f"""
set_option maxHeartbeats {LIMIT} in
example {binders} : True := by
  first
  | refine (fun (_ : False) => True.intro) ?_
    trace "HIT:{j}"
    {tactic.replace(chr(10), chr(10)+"    ")}
    done
  | trace "MISS:{j}"
    trivial
"""
    return s


def certify(row, binders, program):
    start = monotonic()
    prelude = row["header"].strip()+f"\nset_option maxHeartbeats {LIMIT} in\n"
    tactic = program.replace("\n", "\n  ")
    a = prelude+f"theorem impossible {binders} : False := by\n  {tactic}\n#print axioms impossible\n"
    proof = check(lean(a), ["impossible"])
    stmt = row["formal_statement"].strip().removesuffix("sorry")
    b = prelude+stmt+"by\n  exfalso\n  "+tactic+"\n#print axioms "+row["name"]+"\n"
    return dict(premise=proof, original=check(lean(b), [row["name"]]),
                seconds=monotonic()-start, contradiction=a, corollary=b)


def execute(row, plan):
    result = dict(index=plan["index"], verified={}, hits=[])
    if "skip" in plan:
        return {**result, "skip": plan["skip"]}
    start = monotonic()
    try:
        binders = split_target(row)[0]
        out = lean(screen_source(row["header"], binders, plan["programs"]))
        markers = re.findall(r"^(HIT|MISS):(\d+)$", out, re.M)
        if sorted(int(i) for _, i in markers) != list(range(len(plan["programs"]))):
            raise ValueError("invalid screen trace")
        result["hits"] = sorted(int(i) for hit, i in markers if hit == "HIT")
        for i in result["hits"]:
            result["verified"][str(i)] = certify(row, binders, plan["programs"][i])
    except ERRORS as exc:
        result["error"] = str(exc)[:1400]
    result["seconds"] = monotonic()-start
    return result


def summarize(results, panel):
    data = {}
    for group, interval in (("exposed", range(24)), ("additional", range(24, 48))):
        counts = Counter(total=0, screened=0, eligible=0, skip=0, error=0, native=0, specialize=0)
        for i in interval:
            r = results[i]
            p = panel[i+1]
            counts["total"] += 1
            counts["eligible"] += len(p.get("programs", [])) > 4
            counts["skip"] += "skip" in r
            counts["error"] += "error" in r
            counts["screened"] += not ("error" in r or "skip" in r)
            for k, attempts in p.get("policies", {}).items():
                counts[k] += any(str(j) in r["verified"] for j in attempts)
        data[group] = dict(counts)
    return data


def run(dest):
    rows, plans = freeze(dest)
    path = dest/"scan.jsonl"
    previous = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    results = {r["index"]: r for r in previous}
    if len(results) != len(previous) or not results.keys() <= set(range(-1, 48)):
        raise ValueError("corrupt checkpoint")
    start = monotonic()
    with path.open("a") as out, ThreadPoolExecutor(max_workers=3) as pool:
        for phase in ([0], range(1, 25), range(25, 49)):
            jobs = {i: pool.submit(execute, rows[i], plans[i]) for i in phase if i-1 not in results}
            for i, job in jobs.items():
                r = results[i-1] = job.result()
                print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
                print(i-1, r["hits"], r.get("skip", ""), r.get("error", "")[:40], flush=True)
            control = results[-1]
            if control["hits"] or "error" in control or "skip" in control:
                raise ValueError("positive exponent control")
    totals = summarize(results, plans)
    totals.update(seconds=monotonic()-start, resumed=len(previous))
    (dest/"scan_summary.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
