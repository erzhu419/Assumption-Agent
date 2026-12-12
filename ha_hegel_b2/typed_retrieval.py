"""A fixed, chronology-preserving check of the utility of a single theorem."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from time import monotonic

from .proof_dependencies import histories
from .spectrum import digest
from .temporal_lemma import lean, tactic
from .validation_transfer import closed, evaluate, outcomes

R17 = Path(__file__).resolve().parents[1]/"workflow/03_diagnosis/batch_017_named_transfer"
FILES = {"library": "16baec6c2b9498ccefaf572ab7fc9ab10942e560f7e3ee6e7415e6a7f5fd2850",
         "traces": "960fed0a3b88094c6c77640227d5ac2db980fb1d66f5c0ce527133625eda53ff"}
COMMAND = """
run_cmd do
  let env ← Lean.getEnv
  for key in #KEYS do
    let some info := env.find? key.toName | throwError "missing"
    let term := if key.startsWith "GoalFor" then info.value?.get! else info.type
    let body := term.consumeMData.getForallBody.consumeMData
    let head := body.getAppFn.constName?.getD Lean.Name.anonymous
    Lean.logInfo m!"SHAPE {key} {head} {body.getUsedConstants.toList}"
"""
STANDARD = ["simp_all", "exact?", "try simp only [even_iff_two_dvd] at *\nall_goals exact?", "aesop"]
ORDERS = {"native": [0, 1, 2, 3], "swap": [0, 1, 2, 4], "typed": [0, 1, 2, 5]}


def shapes(pilot, library):
    source = "import Mathlib\n"
    targets = []
    for i, (row, _) in enumerate(pilot, 1):
        key = f"GoalFor{i}"
        targets.append(key)
        header = row["header"].strip().removeprefix("import Mathlib")
        source += f"section\n{header}\ndef {key} : Prop := {closed(row)}\nend\n"
    names = sorted({name for ref in library.values() for name in ref["theorems"]})
    keys = names+targets
    out = lean(source+COMMAND.replace("KEYS", json.dumps(keys, ensure_ascii=False)))
    parsed = re.findall(r"^SHAPE (\S+) (\S+) \[([^\]]*)\]", out, re.M)
    if sorted(k for k, _, _ in parsed) != sorted(keys):
        raise ValueError("incomplete type extraction: "+out[:450])
    return {k: dict(head=head, constants=sorted(set(re.split(r",\s*", c))-{""}))
            for k, head, c in parsed}


def choose(bank, i, domains, table):
    goal = table[f"GoalFor{i}"]
    options = []
    for src, tags, name in bank:
        if src >= i:
            raise ValueError("source not in the past")
        info = table[name]
        if (not set(tags).intersection(domains) or info["head"] != goal["head"]
                or info["head"] == "[anonymous]"):
            continue
        left, right = set(goal["constants"]), set(info["constants"])
        score = len(left & right) / max(len(left | right), 1)
        options.append(dict(name=name, source=src, score=score))
    return min(options, key=lambda v: (-v["score"], -v["source"], v["name"]), default=None)


def plan(pilot, db, trace, table):
    bank, items = [], []
    for i, (row, receipt) in enumerate(pilot, 1):
        tags = row["domain_tags"]
        selected = choose(bank, i, tags, table)
        old = next(t["inserted"] for t in trace if (t["target"], t["turn"]) == (i, 1))
        if old and (old["source"] >= i or old["name"] not in db[str(old["source"])]["theorems"]):
            raise ValueError("unverified earlier source")
        # An empty slot falls back to the same native program.
        choices = STANDARD + [tactic(v["name"]) if v else STANDARD[3] for v in (old, selected)]
        items.append(dict(index=i, id=row["id"], typed=selected, swap=old,
                          choices=[(True, t) for t in choices]))
        if receipt["attempts"][-1]["verification"]["proved"]:
            for name in db[str(i)]["theorems"]:
                bank.append((i, tags, name))
    return items


def run(dest):
    texts = {k: (R17/f"{k}.json").read_text() for k in FILES}
    if {k: digest(s) for k, s in texts.items()} != FILES:
        raise ValueError("R17 artifact changed")
    db = json.loads(texts["library"])
    trace = json.loads(texts["traces"])["swap"]
    pilot = histories()
    path = dest/"schedule.json"
    if path.exists():
        table = json.loads(path.read_text())["shapes"]
    else:
        table = shapes(pilot, db)
    items = plan(pilot, db, trace, table)
    frozen = dict(inputs=FILES, shapes=table, items=items, orders=ORDERS,
                  code=digest(Path(__file__).read_text()))
    serial = json.dumps(frozen, ensure_ascii=False, indent=2)
    if not path.exists():
        with path.open("x") as f:
            f.write(serial)
    if path.read_text() != serial:
        raise ValueError("changed plan")
    print(digest(serial), [(r["index"], r["typed"]["name"]) for r in items if r["typed"]], flush=True)
    output = dest/"checks.jsonl"
    results = [json.loads(s) for s in output.read_text().splitlines()] if output.exists() else []
    done = {item["index"] for item in results}
    if len(done) != len(results) or not done <= set(range(1, 21)):
        raise ValueError("invalid previous checks")
    start = monotonic()
    with output.open("a") as f, ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [(item, pool.submit(evaluate, item, row)) for (row, _), item in zip(pilot, items)
                if item["index"] not in done]
        for item, job in jobs:
            result = job.result()
            result["arms"] = outcomes(item, result, ORDERS)
            results.append(result)
            print(json.dumps(result), file=f, flush=True)
            print(result["index"], result.get("hits"), result.get("error", "")[:55], flush=True)
    summary = dict(seconds=monotonic()-start, resumed=len(done), unique_programs=sum(
        len(set(r["attempts"])) for r in results), failed=[r["index"] for r in results
        if "error" in r or r.get("failed_recheck")])
    for arm, order in ORDERS.items():
        summary[arm] = dict(solved=[r["index"] for r in results if r["arms"][arm]["status"]=="positive"],
                            cost=sum(r["arms"][arm]["cost"] for r in results),
                            fourth_alone_passed=[r["index"] for r in results
                                    if str(r["attempts"][order[-1]]) in r["verified"]])
    (dest/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
