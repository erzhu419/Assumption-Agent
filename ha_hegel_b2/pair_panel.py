"""Construct a disjoint, fixed validation panel before inspecting treatment coverage."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic

from .checkpoint import digest, write_json
from .cohort import CACHE_PATH, load_validation
from .lean_verifier import typecheck_statement
from .spectrum import digest as hash_text
from .temporal_lemma import prepare
from .validation_transfer import CACHE, eligible

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT/"workflow/03_diagnosis/batch_015_premise_scan/scan_plan.json"
SCAN_HASH = "4a56559912ff3f6af8d8bef3acabb05f63d69d4ed7e312a749fd04dd2da4e2f7"


def panel():
    if hash_text(CACHE_PATH.read_text()) != CACHE or hash_text(SCAN.read_text()) != SCAN_HASH:
        raise ValueError("Historical validation data changed")
    pilot, _, _, receipts = prepare()
    ordered = eligible(load_validation(), pilot)
    old = json.loads(SCAN.read_text())["panel"][1:]
    if [x["id"] for x in old] != [r["id"] for r in ordered[:48]]:
        raise ValueError("Prior cohort mismatch")
    rows = ordered[48:68]
    excluded = pilot + ordered[:48]
    for field in ("name", "id"):
        ids = {r[field] for r in rows}
        if len(ids) != 20 or ids.intersection(r[field] for r in excluded):
            raise ValueError("Repeated item")
    return rows, dict(cache=CACHE, prior_selection=SCAN_HASH, pilot_receipts=digest(receipts),
                      excluded=[r["id"] for r in excluded],
                      targets=[dict(id=r["id"], sha256=digest(r)) for r in rows])


def check(row):
    start = monotonic()
    result = typecheck_statement(row["header"], row["formal_statement"])
    return dict(id=row["id"], clean=result.proved, timeout=result.timed_out,
                errors=result.errors, seconds=monotonic()-start)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    rows, frozen = panel()
    path = dest/"roster.json"
    if path.exists():
        raise ValueError("Roster exists, do not repeat")
    write_json(path, frozen)
    print(hash_text(path.read_text()), flush=True)
    with (dest/"typechecks.jsonl").open("x") as f, ThreadPoolExecutor(max_workers=3) as pool:
        for r in pool.map(check, rows):
            print(json.dumps(r), file=f, flush=True)
