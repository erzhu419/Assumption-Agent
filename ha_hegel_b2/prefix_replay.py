"""Four fixed prefix interventions on archived B2 answers. No generation.

Only handles the observed top-level Lean layout. Match the same header through
the first assignment delimiter, with two inferred types left unexpanded.
The caller supplies a fresh local output directory. No model is invoked.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
from time import monotonic

from . import paired
from .checkpoint import digest, write_json
from .lean_preflight import ensure_verification
from .lean_verifier import mask_proof_text, verify_proof
from .temporal_lemma import ARMS, PILOT, prepare


def inventory():
    rows, _, _, hashes = prepare()
    if digest(hashes) != paired.load()[1]["pilot_receipts"]:
        raise ValueError("Pilot roster drift")
    for arm in ARMS:
        for i, row in enumerate(rows, 1):
            rel = f"arm_{arm}/{i:03d}-{arm}.json"
            contents = (PILOT / rel).read_bytes()
            if hashlib.sha256(contents).hexdigest() != hashes[rel]:
                raise ValueError("Archive drift")
            attempts = json.loads(contents)["attempts"]
            for t, s in zip(attempts, attempts[1:]):
                old = t["verification"]["verified_prefix"]
                if not old:
                    continue
                if not t["proof_body"].startswith(old):
                    raise ValueError("Unbound prefix")
                yield arm, i, t["turn"], row, t, s


def parse(body):
    src = mask_proof_text(body)
    boundaries = [m.start() for m in re.finditer(r"(?m)^\S", src)] + [len(src)]
    if len(src) != len(body) or boundaries[0] != 0:
        raise ValueError("mapping")
    actions = []
    for i, j in zip(boundaries, boundaries[1:]):
        raw = body[i:j]
        key = None
        if re.match(r"have\s", src[i:j]):
            k = src.index(":=", i, j)
            key = body[i:k].strip()
        actions.append((key, raw))
    return actions


def describe(old, body):
    a = parse(old)
    b = parse(body)
    f = [(key, r) for key, r in a if key]
    pos = []
    for key, r in f:
        matches = [k for k, (h, _) in enumerate(b) if h == key]
        if len(matches) != 1:
            raise ValueError((key, matches))
        pos.extend(matches)
    if not pos or sorted(set(pos)) != pos:
        raise ValueError("Ambiguous header order")
    changed = [k for (_, r), k in zip(f, pos, strict=True) if r.rstrip() != b[k][1].rstrip()]
    insert = [k for k in range(pos[-1] + 1) if k not in pos and b[k][0]]
    return a, b, pos, changed, insert


def scripts(old, body, a, b, pos, insert):
    mapped = dict(zip(pos, [x.rstrip() for h, x in a if h], strict=True))
    current = [x for _, x in b]
    for k, replacement in mapped.items():
        raw = current[k]
        current[k] = replacement + raw[len(raw.rstrip()) :]
    split = pos[-1] + 1
    tail = "".join(x for _, x in b[split:])
    end = b[pos[-1]][1]
    sep = end[len(end.rstrip()) :]
    rigid = old + sep + tail
    extra = "".join(b[k][1] for k in insert)
    keep = old + "\n" + extra.rstrip() + sep + tail if extra else rigid
    choices = dict(observed=body, restore="".join(current), rigid=rigid, append=keep)
    if body.startswith(old):
        assert len(set(choices.values())) == 1
    assert all(s.endswith(tail) for s in choices.values())
    return choices


def freeze():
    tracks, jobs = [], {}
    for arm, i, j, row, t, s in inventory():
        old = t["verification"]["verified_prefix"]
        text = s["proof_body"]
        a, b, pos, edits, insert = describe(old, text)
        if len(pos) != t["verification"]["verified_have_count"]:
            raise ValueError("wrong header count")
        choices = scripts(old, text, a, b, pos, insert)
        ids = {}
        for method, code in choices.items():
            key = digest([row, code])
            ids[method] = key
            jobs[key] = (row, code)
        tracks.append(
            dict(
                arm=arm,
                i=i,
                after=j,
                id=row["id"],
                anchors=len(pos),
                verbatim=text.startswith(old),
                edits=len(edits),
                insertions=len(insert),
                passed=s["verification"]["proved"],
                programs=ids,
            )
        )
    if len(tracks) != 20 or sum(x["anchors"] for x in tracks) != 123:
        raise ValueError("Incomplete anchor roster")
    return (
        dict(
            cases=tracks,
            unique=len(jobs),
            verifier={
                name: hashlib.sha256(
                    Path(__file__).with_name(name + ".py").read_bytes()
                ).hexdigest()
                for name in ("lean_box", "lean_verifier", "lean_preflight")
            },
            script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        jobs,
    )


def check(key, job):
    row, body = job
    start = monotonic()
    r = verify_proof(row["header"], row["formal_statement"], body)
    ensure_verification(r)
    return dict(
        key=key,
        seconds=monotonic() - start,
        proved=r.proved,
        timed_out=r.timed_out,
        first=[(e["category"], e["message"][:180]) for e in r.errors[:2]],
    )


def run(dest):
    plan, jobs = freeze()
    schedule = dest / "transplants.json"
    if schedule.exists():
        if json.loads(schedule.read_text()) != plan:
            raise ValueError("Program drift")
    else:
        write_json(schedule, plan)
    print(plan["unique"], digest(plan), flush=True)
    output = dest / "transplants.jsonl"
    results = [json.loads(s) for s in output.read_text().splitlines()] if output.exists() else []
    completed = {r["key"] for r in results}
    if not completed <= jobs.keys() or len(completed) != len(results):
        raise ValueError("wrong replay")
    with output.open("a") as out, ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(check, k, j) for k, j in jobs.items() if k not in completed]
        for f in futures:
            print(json.dumps(f.result(), ensure_ascii=False), file=out, flush=True)
    print("done", flush=True)


def summarize(p):
    plan = json.loads((p / "transplants.json").read_text())
    raw = list(map(json.loads, (p / "transplants.jsonl").read_text().splitlines()))
    res = {e["key"]: e for e in raw}
    modes = ["observed", "restore", "rigid", "append"]
    cases = plan["cases"]
    assert len(raw) == len(res) == plan["unique"]
    assert set(res) == {v for c in cases for v in c["programs"].values()}

    def score(r):
        return "T" if r["timed_out"] else "Y" if r["proved"] else "N"

    for c in cases:
        c["verdicts"] = "".join(score(res[c["programs"][m]]) for m in modes)

    def summarize(xs):
        return {
            "n": len(xs),
            "literal": sum(x["verbatim"] for x in xs),
            "statements": sum(x["anchors"] for x in xs),
            "edited": sum(x["edits"] for x in xs),
            "added": sum(x["insertions"] for x in xs),
            "outcomes": dict(Counter(x["verdicts"] for x in xs)),
        }

    arms = ["flat", "human", "ha_hegel"]
    by_arm = {arm: [c for c in cases if c["arm"] == arm] for arm in arms}
    paired = set.intersection(*({(c["i"], c["after"]) for c in grp} for grp in by_arm.values()))
    info = dict(
        full=summarize(cases),
        arms={k: summarize(v) for k, v in by_arm.items()},
        paired=sorted(paired),
        matched={
            k: summarize([r for r in v if (r["i"], r["after"]) in paired])
            for k, v in by_arm.items()
        },
        changed=[
            (c["arm"], c["i"], c["after"], c["verdicts"], res[c["programs"]["rigid"]]["first"][:1])
            for c in cases
            if len(set(c["verdicts"])) > 1
        ],
        drift=[
            (c["arm"], c["i"], c["after"])
            for c in cases
            if c["passed"] != (c["verdicts"][0] == "Y")
        ],
        sum_lean_seconds=sum(r["seconds"] for r in raw),
        modes=modes,
    )
    write_json(p / "prefix_summary.json", info)
    return info


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=False)
    run(output)
    print(summarize(output))
