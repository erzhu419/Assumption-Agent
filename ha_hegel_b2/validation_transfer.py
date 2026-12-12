"""Prespecified local validation screen. No live inference or benchmark updates."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import monotonic

from .cohort import CACHE_PATH, load_validation
from .spectrum import check, digest
from .temporal_lemma import ARMS, PILOT, mask_proof_text, split_target, lean, prepare

CACHE = "d158e71e84427c3a61d0cd261d8eef00b1d674b3c418b57ad7ef4eee5a145dac"
COMMON = ["simp_all", "exact?"]
TAIL = ["aesop", "norm_num at * <;> linarith"]
ARMS_IDX = {"stop2": [0, 1], "native": [0, 1, 2, 3], "transfer": [0, 1, 4, 5],
            "boundary": [0, 1, 6, 7]}
LIMIT = 160000
SYMBOLS = {"ℕ": "nat", "ℂ": "complex", "ℝ": "real", "∑": "sum", "∈": "mem",
           "∣": "dvd", "•": "smul", "^": "pow", "‖": "norm", "⟪": "inner",
           "*": "mul", "+": "add", "/": "div", "⁻¹": "inv", "∪": "union"}


def features(text):
    terms = set(re.findall("[a-zA-Z]{2,}", text.lower()))
    return terms | {v for k, v in SYMBOLS.items() if k in text}


def eligible(rows, pilot):
    def signature(row):
        return "".join(row["formal_statement"].split()).removeprefix("theorem"+row["name"])

    names = {r["name"] for r in pilot}
    seen = {signature(r) for r in pilot}
    chosen = []
    for row in sorted(rows, key=lambda r: digest("B2-R13/"+r["id"])):
        if row["name"] in names or signature(row) in seen:
            continue
        names.add(row["name"])
        seen.add(signature(row))
        chosen.append(row)
    return chosen


def library(pilot):
    rules = defaultdict(set)
    pattern = r"\b(?:simp(?:_all)?|simpa|rw|rwa|norm_num)\s*(?:only\s*)?\[([^\[\]]*)\]"
    for arm in ARMS:
        for i, row in enumerate(pilot, 1):
            path = PILOT / f"arm_{arm}" / f"{i:03d}-{arm}.json"
            last = json.loads(path.read_text())["attempts"][-1]
            if not last["verification"]["proved"]:
                continue
            for args in re.findall(pattern, mask_proof_text(last["proof_body"])):
                for arg in args.split(","):
                    # Restrict candidates to apparent global constants.
                    name = arg.strip().lstrip("←").strip().split(" ")[0]
                    if re.fullmatch(r"(?:[A-Z]\w*\.)*[A-Za-z][\w']*", name) and (
                            "_" in name or "." in name) and not name.startswith("h"):
                        rules[name].add(i)
    return {k: sorted(v) for k, v in sorted(rules.items())}


def programs(header, binders, conclusion, rules):
    words = features(binders + " " + conclusion)
    score = {n: len(words & features(n)) for n in rules}
    prefix = sorted([n for n in rules if score[n]],
                    key=lambda n: (-score[n], -len(rules[n]), n))[:4]
    start = "try simp only [" + ", ".join(prefix) + "] at *\n" if prefix else ""
    # A term containing binders needs a witness. No reduced hypothesis is dropped.
    choices = [f"push_neg\nrefine ⟨{v}, ?_⟩\nnorm_num" for v in (0, 1)]
    return prefix, [(True, t) for t in COMMON+TAIL+[start+t for t in TAIL]] + [
        (False, t) for t in choices]


def freeze(dest):
    if not CACHE_PATH.is_file() or digest(CACHE_PATH.read_text()) != CACHE:
        raise ValueError("expected the local validation cache")
    pilot, _, totals, hashes = prepare()
    if {len(v) for v in totals.values()} != {14}:
        raise ValueError("original cohort changed")
    rules = library(pilot)
    chosen = eligible(load_validation(), pilot)[:24]
    if len(chosen) != 24:
        raise ValueError("insufficient validation rows")
    panel = []
    for i, row in enumerate(chosen):
        item = dict(index=i, id=row["id"], header_hash=digest(row["header"]),
                    statement_hash=digest(row["formal_statement"]))
        try:
            header = row["header"].strip()
            if not header.startswith("import Mathlib") or not all(
                    not l.strip() or l.startswith("open ") for l in header.splitlines()[1:]):
                raise ValueError("unsupported header")
            binders, goal = split_target(row)
            if not goal or any(c in binders+goal for c in ('#', '"', '--', '/-')):
                raise ValueError("unsupported syntax")
            prefix, choices = programs(header, binders, goal, rules)
            item.update(prefix=prefix, choices=choices)
        except ValueError as e:
            item["unsupported"] = str(e)
        panel.append(item)
    manifest = dict(cache=CACHE, source=digest(Path(__file__).read_text()), pilot_hashes=hashes,
                    pilot_ids=[r["id"] for r in pilot], rules=rules, panel=panel, arms=ARMS_IDX)
    file = dest/"selection.json"
    serial = json.dumps(manifest, indent=2, ensure_ascii=False)
    if file.exists():
        if file.read_text() != serial:
            raise ValueError("selection changed")
    else:
        with file.open("x") as f:
            f.write(serial)
    return panel, chosen


def closed(row):
    binders, goal = split_target(row)
    return f"(∀ {binders}, {goal})" if binders else f"({goal})"


def source(row, choices):
    header = row["header"].strip()
    text = header+"\nset_option linter.unusedTactic false\nset_option linter.unreachableTactic false\n"
    for i, (positive, body) in enumerate(choices):
        prop = ("" if positive else "¬ ") + closed(row)
        tactic = ("intros\n" if positive else "") + body
        text += f"""
set_option maxHeartbeats {LIMIT} in
example : True := by
  first
  | refine (fun (_ : {prop}) => True.intro) ?_
    trace "HIT:{i}"
    {tactic.replace(chr(10), chr(10)+"    ")}
    done
  | trace "MISS:{i}"
    trivial
"""
    return text


def certify(row, positive, body):
    # Names and original declaration return only in the independent confirmation.
    if positive:
        name = row["name"]
        stmt = row["formal_statement"].strip().removesuffix("sorry")
    else:
        name = "refutation"
        stmt = f"theorem {name} : ¬ {closed(row)} := "
    text = row["header"].strip()+f"\nset_option maxHeartbeats {LIMIT} in\n"
    text += stmt+"by\n  "+body.replace("\n", "\n  ")+f"\n#print axioms {name}\n"
    return check(lean(text), [name])[name]


def evaluate(item, row):
    result = dict(index=item["index"], attempts=[], verified={})
    if "unsupported" in item:
        return {**result, "error": item["unsupported"]}
    choices = list(dict.fromkeys(map(tuple, item["choices"])))
    result["attempts"] = [choices.index(tuple(c)) for c in item["choices"]]
    start = monotonic()
    try:
        out = lean(source(row, choices), start+45)
        markers = re.findall(r"^(HIT|MISS):(\d+)$", out, re.M)
        if sorted(int(i) for _, i in markers) != list(range(len(choices))):
            raise ValueError("incomplete trial log")
        result["hits"] = sorted(int(i) for flag, i in markers if flag == "HIT")
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result["error"] = str(exc)[:1400]
    result["seconds"] = monotonic()-start
    for i in result.get("hits", []):
        start = monotonic()
        try:
            axes = certify(row, *choices[i])
            result["verified"][str(i)] = dict(axioms=axes, seconds=monotonic()-start)
        except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result.setdefault("failed_recheck", {})[str(i)] = str(exc)[:900]
    return result


def outcomes(item, result, arms=ARMS_IDX):
    final = {}
    for arm, order in arms.items():
        status, turn = "unknown", len(order)
        if result.get("attempts"):
            for n, idx in enumerate(order, 1):
                if str(result["attempts"][idx]) in result["verified"]:
                    status = "positive" if item["choices"][idx][0] else "negative"
                    turn = n
                    break
        final[arm] = dict(status=status, cost=turn)
    return final


def main(dest):
    panel, chosen = freeze(dest)
    path = dest/"results.jsonl"
    results = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    done = {x["index"] for x in results}
    if len(done) != len(results) or not done <= set(range(len(panel))):
        raise ValueError("invalid prior checkpoint")
    start = monotonic()
    with path.open("a") as out, ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(evaluate, item, row) for item, row in zip(panel, chosen)
                if item["index"] not in done]
        for job in jobs:
            result = job.result()
            result["arms"] = outcomes(panel[result["index"]], result)
            results.append(result)
            print(json.dumps(result), file=out, flush=True)
            print(result["index"], result.get("hits"), result.get("error","")[:70], flush=True)
    costs = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = dict(seconds=monotonic()-start, child_cpu=costs.ru_utime+costs.ru_stime,
                   resumed=len(done), errors=sum("error" in r for r in results),
                   recheck_failures=sum(len(r.get("failed_recheck", {})) for r in results))
    for arm in ARMS_IDX:
        summary[arm] = dict(Counter(x["arms"][arm]["status"] for x in results),
                            trials=sum(x["arms"][arm]["cost"] for x in results))
    (dest/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
