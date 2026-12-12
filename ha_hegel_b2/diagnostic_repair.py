"""Post-hoc local rewrite experiment. Never feed repairs back into the original arms."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import monotonic

from . import paired, pair_ceiling
from .checkpoint import digest, write_json
from .lean_preflight import ensure_verification
from .lean_verifier import mask_proof_text, verify_proof
from .pair_history import history
from .proof_dependencies import dependency_data
from .temporal_lemma import ARMS, PILOT, lean, prepare

UNKNOWN = re.compile(r"unknown (?:constant|identifier) '([A-Za-z_][.\w]*\.[\w]+)'")
ERROR_SHA = "e9cfb3ade495ead21600a370f683c83d34b72bfa2b64c5cdbd463dd796dd4920"
SCAN = """
import Mathlib
open Lean
set_option maxHeartbeats 2000000 in
run_cmd do
  let env ← getEnv
  let namespaces := #SPACES
  for (name, info) in env.constants do
    if namespaces.contains name.getPrefix.toString && info.isTheorem then
      logInfo m!"NAME {name}"
  for label in #BANK do
    let some c := env.find? label.toName | throwError "missing"
    let e := c.type.getForallBody.consumeMData
    if e.isAppOfArity ``Eq 3 then
      let args := e.getAppArgs
      let some l := args[1]!.getAppFn.constName? | continue
      let some r := args[2]!.getAppFn.constName? | continue
      if l != r then
        logInfo m!"BRIDGE {label} {l} {r}"
"""


def inspect(bank, spaces):
    names = sorted({n for _, _, n in bank})
    source = SCAN.replace("BANK", json.dumps(names, ensure_ascii=False))
    out = lean(source.replace("SPACES", json.dumps(sorted(spaces))))
    universe = sorted(set(re.findall(r"^NAME ([\w.']+)$", out, re.M)))
    bridges = re.findall(r"^BRIDGE (\S+) (\S+) (\S+)$", out, re.M)
    if not universe or not bridges:
        raise ValueError("Incomplete Lean catalogue")
    return universe, bridges


def archive():
    rows, _, _, hashes = prepare()
    if digest(hashes) != paired.load()[1]["pilot_receipts"]:
        raise ValueError("Receipt roster changed")
    counts, cases = Counter(), []
    for arm in ARMS:
        for i, row in enumerate(rows, 1):
            key = f"arm_{arm}/{i:03d}-{arm}.json"
            data = (PILOT/key).read_bytes()
            if sha256(data).hexdigest() != hashes[key]:
                raise ValueError("Receipt drift")
            for step in json.loads(data)["attempts"]:
                result = step["verification"]
                counts["attempts"] += 1
                if result["proved"]:
                    continue
                counts["failures"] += 1
                errors = result["errors"]
                counts["errors"] += len(errors)
                for err in errors:
                    counts["unknown"] += err["category"] == "unknown_ident"
                    counts["qualified"] += bool(UNKNOWN.match(err["message"]))
                    counts["mismatch"] += "type mismatch" in err["message"] and "has type" in err["message"]
                if not errors or not (match := UNKNOWN.match(errors[0]["message"])):
                    continue
                counts["leading_qualified"] += 1
                name = match.group(1)
                header = row["header"]+"\n\n"+row["formal_statement"].removesuffix("sorry")+"by\n"
                lineno = errors[0]["line"] - header.count("\n")
                body = step["proof_body"]
                line = mask_proof_text(body).splitlines()[lineno-1]
                if not re.match(r"^\s*rw\s*\[", line) or name not in line:
                    continue
                counts["rewrite"] += 1
                cases.append((dict(arm=arm, target=i, turn=step["turn"], line=lineno, missing=name,
                                   problem=digest(row), proof=digest(body)), row, body))
    return dict(counts), cases


def choose(missing, names):
    namespace, _, old = missing.rpartition(".")
    words = set(old.lower().split("_"))
    candidates = []
    for name in names:
        parent, _, bare = name.rpartition(".")
        terms = set(bare.lower().split("_"))
        if parent == namespace and words & terms and name != missing:
            candidates.append((-len(words & terms), len(terms-words), name))
    return min(candidates)[-1] if candidates else None


def proposals(case, tags, bank, universe):
    past = {n: i for i, ds, n in bank if i < case["target"] and set(ds) & set(tags)}
    old = case["missing"]
    top = choose(old, past)
    source = past.get(top)
    other = [n for i, ds, n in bank if i != source and i < case["target"] and set(ds) & set(tags)]
    return dict(history=top, withdrawal=choose(old, other), mathlib=choose(old, universe)), source


def bridge(diagnostic, table):
    # Match the first printed constant after each type header, allowing open namespaces.
    match = re.search(r"has type\s+([.\w]+).*?expected to have type\s+([.\w]+)", diagnostic, re.S)
    if not match:
        return []
    def matches(head, displayed):
        return head == displayed or head.endswith("."+displayed)
    return sorted(name for name, left, right in table if left != right and
                  matches(left, match[1]) and matches(right, match[2]))


def substitute(body, case, name, reverse):
    old = case["missing"]
    if not re.fullmatch(r"[\w.']+", name):
        raise ValueError("Unexpected candidate")
    lines = body.split("\n")
    i = case["line"]-1
    pattern = r"(?<![\w.'])"+re.escape(old)+r"(?![\w.'])"
    line = lines[i]
    if mask_proof_text(line) != line or not re.fullmatch(r"\s*rw\s*\[[^\]]+\].*", line):
        raise ValueError("Unexpected rewrite")
    head, tail = line.split("]", 1)
    fixed, count = re.subn(pattern, ("← " if reverse else "")+name, head)
    if not count:
        raise ValueError("No rewrite site")
    lines[i] = fixed+"]"+tail
    return "\n".join(lines)


def verify(row, body):
    start = monotonic()
    result = verify_proof(row["header"], row["formal_statement"], body)
    ensure_verification(result)
    report = dict(verified=result.proved, timed_out=result.timed_out, body=digest(body),
                  seconds=monotonic()-start, errors=[e["message"][:220] for e in result.errors])
    if result.proved:
        source = row["header"]+"\n\n"+row["formal_statement"].removesuffix("sorry")
        source += "by\n  "+body.replace("\n", "\n  ")+"\n"
        data = dependency_data(row["name"], source, body)
        report.update(axioms=data["axioms"], verified_names=data["verified"])
    return report


def run(dest):
    counts, cases = archive()
    _, bank = history()
    spaces = {c["missing"].rpartition(".")[0] for c, _, _ in cases}
    full, table = inspect(bank, spaces)
    for case, row, body in cases:
        case["options"], case["source"] = proposals(case, row["domain_tags"], bank, full)
    error = dest.parent/"batch_022_paired_ceiling/ceiling.json"
    if sha256(error.read_bytes()).hexdigest() != ERROR_SHA:
        raise ValueError("Changed diagnostic")
    diagnostic = json.loads(error.read_text())["bridges_16"]["withdrawn"]["error"]
    names = bridge(diagnostic, table)
    plan = dict(counts=counts, cases=[x[0] for x in cases], catalogue=digest(full),
                size=len(full), bridges=names, directions=["forward", "reverse"],
                code=sha256(Path(__file__).read_bytes()).hexdigest())
    path = dest/"selection.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Changed selection")
    else:
        write_json(path, plan)
    print(plan, flush=True)
    jobs = {}
    for case, row, body in cases:
        ident = case["arm"]+"/"+str(case["target"])+"/"+str(case["turn"])
        jobs[ident+"/original"] = row, body
        for name in sorted(set(case["options"].values())-{None}):
            for rev in (False, True):
                key = ident+"/"+name+"/"+plan["directions"][rev]
                jobs[key] = row, substitute(body, case, name, rev)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {key: pool.submit(verify, row, body) for key, (row, body) in jobs.items()}
        results = {key: job.result() for key, job in tasks.items()}
    control = None
    if len(names) == 1:
        row = paired.load()[0][15]
        control = pair_ceiling.positive(row, f"simpa only [{names[0]}] using Nat.card_congr e")
    write_json(dest/"results.json", dict(selection=digest(plan), results=results, control=control))
    print([(k, v["verified"], len(v["errors"]), v["timed_out"]) for k, v in results.items()])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
