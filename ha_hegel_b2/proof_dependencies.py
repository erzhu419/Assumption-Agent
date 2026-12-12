"""Offline extraction from checked HA proof bodies, before any later target."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from time import monotonic

from .doctrine_tree import _QUALIFIED_API
from .lean_verifier import mask_proof_text, validate_proof_body
from .spectrum import check
from .temporal_lemma import PILOT, digest, lean, prepare

INSPECT = """
#print axioms TAG
run_cmd do
  let some info := (← Lean.getEnv).find? `TAG | throwError "missing"
  let some val := info.value? | throwError "missing proof"
  for c in val.getUsedConstants do
    Lean.logInfo m!"CONST {c}"
  for c in info.type.getUsedConstants do
    Lean.logInfo m!"TYPE {c}"
"""
CONTROL = """import Mathlib
theorem probe (n : ℕ) (h : n = 0) : n+0 = 0 := by
  first
  | exact Nat.sub_zero n
  | exact (Nat.add_zero n).trans h
  | exact Nat.mul_one n
"""


def mentions(body):
    masked = mask_proof_text(body)
    names = re.findall(r"(?<![\w.'])[a-zA-Z][\w']*(?:\.[\w']+)*", masked)
    return list(dict.fromkeys(n for n in names if "." in n or "_" in n))


def dependency_data(name, text, body):
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ValueError("invalid theorem identifier")
    start = monotonic()
    output = lean(text+INSPECT.replace("TAG", name))
    axes = check(output, [name])[name]
    consts = set(re.findall(r"^CONST (\S+)$", output, re.M))
    types = set(re.findall(r"^TYPE (\S+)$", output, re.M))
    raw = mentions(body)
    nested = list(dict.fromkeys(_QUALIFIED_API.findall(
        "\n".join(l.lstrip() for l in mask_proof_text(body).splitlines()))))
    keep = [n for n in raw if n in consts-types]
    return dict(seconds=monotonic()-start, axioms=axes, source=digest(text.encode()), raw=raw,
                nested=nested, verified=keep, direct=sorted(consts), signature=sorted(types))


def histories():
    rows, _, _, hashes = prepare()
    pilot = []
    for i, row in enumerate(rows, 1):
        path = f"arm_ha_hegel/{i:03d}-ha_hegel.json"
        data = (PILOT/path).read_bytes()
        if digest(data) != hashes[path]:
            raise ValueError("archive mismatch")
        pilot.append((row, json.loads(data)))
    return pilot


def extract(pair):
    row, receipt = pair
    last = receipt["attempts"][-1]
    body = last["proof_body"]
    validate_proof_body(body)
    script = row["header"].strip()+"\n"+row["formal_statement"].strip().removesuffix("sorry")
    script += "by\n  "+body.replace("\n", "\n  ")+"\n"
    return dependency_data(row["name"], script, body)


def run(dest):
    pilot = histories()
    keep = {i: pair for i, pair in enumerate(pilot, 1) if pair[1]["attempts"][-1]["verification"]["proved"]}
    probe = dependency_data("probe", CONTROL, CONTROL.split(":= by")[1])
    if probe["verified"] != ["Nat.add_zero"]:
        raise ValueError("negative control failure")
    (dest/"negative.json").write_text(json.dumps(probe, indent=2))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {i: pool.submit(extract, pair) for i, pair in keep.items()}
        for i, job in jobs.items():
            try:
                item = job.result()
            except Exception as exc:
                item = dict(error=str(exc))
            (dest/f"proof{i}.json").write_text(json.dumps(item, indent=2))
            print(i, item.get("verified", [])[:6], item.get("error", "")[:130], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
