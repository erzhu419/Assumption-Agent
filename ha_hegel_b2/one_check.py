"""At most one rewrite proposal per leading rw error, using local Mathlib only."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import monotonic

from . import diagnostic_repair as repair
from .checkpoint import write_json, digest
from .temporal_lemma import lean

CATALOGUE = """
import Mathlib
open Lean
set_option maxHeartbeats 2000000 in
run_cmd do
  let env ← getEnv
  let spaces := #SPACES
  for (key, info) in env.constants do
    if spaces.contains key.getPrefix.toString && info.isTheorem then
      logInfo m!"NAME {key}"
"""


def direction(missing, name):
    """True for reverse, False for forward, None for no decision."""
    parts = name.rpartition(".")[-1].split("_eq_")
    if len(parts) != 2:
        return None
    words = set(missing.rpartition(".")[-1].lower().split("_"))
    left, right = (len(words & set(p.lower().split("_"))) for p in parts)
    return None if left == right else right > left


def proposal(case, names):
    name = repair.choose(case["missing"], names)
    rev = direction(case["missing"], name) if name else None
    return None if rev is None else dict(name=name, reverse=rev)


def catalogue(spaces):
    if not spaces:
        return []
    out = lean(CATALOGUE.replace("SPACES", json.dumps(sorted(spaces))))
    return sorted(set(re.findall(r"^NAME ([\w.']+)$", out, re.M)))


def suffix(case):
    # Read later replies for accounting only, after all candidate checks finish.
    _, _, _, hashes = repair.prepare()
    arm = case["arm"]
    path = f"arm_{arm}/{case['target']:03d}-{arm}.json"
    raw = (repair.PILOT/path).read_bytes()
    if sha256(raw).hexdigest() != hashes[path]:
        raise ValueError("Archive drift")
    items = json.loads(raw)["attempts"][case["turn"]:]
    return [dict(turn=t["turn"], verified=t["verification"]["proved"],
                 usage=t["usage"], model_elapsed=t["elapsed_sec"]) for t in items]


def run(dest):
    counts, cases = repair.archive()
    start = monotonic()
    names = catalogue({case["missing"].rpartition(".")[0] for case, _, _ in cases})
    elapsed = monotonic() - start
    plan = dict(archive=counts, catalogue=digest(names), size=len(names),
                code=sha256(Path(__file__).read_bytes()).hexdigest(),
                proposals=[dict(case=case, edit=proposal(case, names)) for case, _, _ in cases])
    path = dest/"edits.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Plan drift")
    else:
        write_json(path, plan)
    reports = []
    for (case, row, body), choice in zip(cases, plan["proposals"], strict=True):
        edit = choice["edit"]
        if not edit:
            continue
        fixed = repair.substitute(body, case, **edit)
        start = monotonic()
        report = repair.verify(row, fixed)
        if report["verified"] and edit["name"] not in report["verified_names"]:
            raise ValueError("Selected theorem not in proof term")
        reports.append(dict(case=case, edit=edit, result=report,
                            including_confirmation=monotonic()-start))
    for r in reports:
        if r["result"]["verified"]:
            r["archived_later_turns"] = suffix(r["case"])
    write_json(dest/"checked.json", dict(selection=digest(plan), catalogue_seconds=elapsed,
                                         trials=reports, model_calls=0))
    print([(r["case"]["arm"], r["result"]["verified"], r["result"]["timed_out"]) for r in reports])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
