"""Exposed validation-only forward replay of earlier lemma names.

The bank contains syntactic references, including alternatives in successful
scripts. No guarantee that Lean used a particular branch in the source proof.
All target attempts start in Mathlib, without any pilot solution in scope.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .cohort import CACHE_PATH, load_validation
from .lean_verifier import LEAN_ENV, mask_proof_text

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "workflow/01_b2_pilot/valid20_medium"
ARMS = ("flat", "human", "ha_hegel")
CAP = 4
NATIVE = {"direct": "exact?", "normalized": "try simp only [even_iff_two_dvd] at *\nall_goals exact?"}
NAME = re.compile(r"\b(?:exact|apply) +([A-Za-z_][A-Za-z0-9_'.]*)")
LEAN = Path.home() / ".elan/toolchains/leanprover--lean4---v4.15.0/bin/lean"
TIMEOUT = 35
THREADS = 2
RECOVERY_SHA256 = "cedc65aa3cba7fe47d2efa12fcad182df19203972cc4f43089ff50290a0c0549"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def split_target(row):
    """Top-level conclusions only. Assumes the pinned 20 declaration forms."""
    text = mask_proof_text(row["formal_statement"]).strip()
    prefix = "theorem " + row["name"]
    if not text.startswith(prefix) or not text.endswith(":= sorry"):
        raise ValueError("unsupported declaration")
    text = text[len(prefix):-len(":= sorry")]
    depth = 0
    for j, ch in enumerate(text):
        if ch == ":" and not depth:
            return text[:j].strip(), text[j+1:].strip()
        depth += int(ch in "({[") - int(ch in ")}]")
    raise ValueError("no conclusion")


def symbols(script):
    # Prefer global-looking constants over bare local hypothesis names.
    names = NAME.findall(mask_proof_text(script))
    return [n for n in names if ("." in n or "_" in n) and n != "_" and not n.endswith(".")]


def tokens(text):
    return set(re.findall("[A-Za-z][A-Za-z0-9]*", text))


def select(bank, goal, rank=True, omit=()):
    sources = {}
    for idx, name in bank:
        if idx not in omit:
            sources.setdefault(name, set()).add(idx)
    recency = list(dict.fromkeys(n for i, n in reversed(bank) if i not in omit))
    if rank:
        words = tokens(goal)
        recency.sort(key=lambda n: (not n.startswith("exists_"), -len(words & tokens(n))))
    return [dict(name=n, sources=sorted(sources[n])) for n in recency[:CAP]]


def plan(bank, goal):
    ranked = select(bank, goal)
    removed = sorted({i for p in ranked for i in p["sources"]})
    return dict(ranked=ranked, recent=select(bank, goal, rank=False),
                withdrawn=select(bank, goal, omit=removed), removed=removed)


def tactic(name):
    if not re.fullmatch("[A-Za-z_][A-Za-z0-9_'.]*", name):
        raise ValueError("invalid candidate name")
    return "apply " + name + " <;> exact?"


def prepare():
    if not CACHE_PATH.is_file():
        raise FileNotFoundError("local validation cache required")
    rows = {r["id"]: r for r in load_validation()}
    receipt_hashes, schedules, totals = {}, {}, {}
    ids = None
    for arm in ARMS:
        folder = PILOT / ("arm_" + arm)
        summary = json.loads((folder / "summary.json").read_text())
        if ids is None:
            ids = summary["theorem_ids"]
        if (summary["theorem_ids"] != ids or len(ids) != 20 or len(set(ids)) != 20
                or summary["split"] != "validation" or summary["mode"] != "live"):
            raise ValueError("invalid pilot cohort")
        bank, successes = [], []
        for i, key in enumerate(ids, 1):
            row = rows[key]
            _, goal = split_target(row)
            if goal.startswith("∃"):
                schedules.setdefault(i, {})[arm] = plan(bank, goal)
            # Add this receipt only after the target's ranking is frozen.
            path = folder / f"{i:03d}-{arm}.json"
            data = path.read_bytes()
            receipt_hashes[str(path.relative_to(PILOT))] = digest(data)
            r = json.loads(data)
            if (r["arm"], r["mode"], r["theorem_id"]) != (arm, "live", key):
                raise ValueError("bad source identity")
            attempts = r["attempts"]
            if (not 1 <= len(attempts) <= 4 or any(a["verification"]["proved"] for a in attempts[:-1])
                    or any(t["turn"] != k for k, t in enumerate(attempts, 1))):
                raise ValueError("invalid timeline")
            last = attempts[-1]
            if last["verification"]["proved"]:
                successes.append(i)
                bank.extend((i, name) for name in symbols(last["proof_body"]))
            elif len(attempts) != 4:
                raise ValueError("incomplete pilot")
        if len(successes) != summary["arms"][arm]["final_pass"]:
            raise ValueError("pilot summary mismatch")
        totals[arm] = successes
    if list(schedules) != [1, 2, 5, 6, 18, 19]:
        raise ValueError("unexpected existential coverage")
    return [rows[k] for k in ids], schedules, totals, receipt_hashes


def lean(source, deadline=None):
    timeout = TIMEOUT if deadline is None else min(TIMEOUT, deadline - time.monotonic())
    if timeout <= 0:
        raise RuntimeError("replay deadline reached")
    libs = sorted((LEAN_ENV / ".lake/packages").glob("*/.lake/build/lib"))
    result = subprocess.run([str(LEAN), f"-j{THREADS}", "--stdin"], cwd=LEAN_ENV,
                            env={**os.environ, "LEAN_PATH": os.pathsep.join(map(str, libs))},
                            text=True, input=source, capture_output=True, timeout=timeout)
    out = result.stdout + result.stderr
    if result.returncode or re.search(r"error:|sorry|timed? out|timeout|heartbeats|panic", out, re.I):
        raise RuntimeError(out[:3000])
    return out


def screen(item):
    i, row, tactics, deadline = item
    start = time.monotonic()
    header = row["header"].strip()
    binders, goal = split_target(row)
    if not header.startswith("import Mathlib\n"):
        raise ValueError("unexpected header")

    # Examples prove True and never introduce searchable previous solutions.
    # A failed branch backtracks. Each hit must then pass a standalone kernel run.
    source = header + "\n"
    for k, body in enumerate(tactics):
        source += f"""
example {binders} : True := by
  first
  | have witness : {goal} := by
      {body.replace(chr(10), chr(10) + '      ')}
    trace "HIT:{k}"
    trivial
  | trace "MISS:{k}"
    trivial
"""
    out = lean(source, deadline)
    markers = re.findall(r"^(HIT|MISS):(\d+)$", out, re.M)
    if sorted(int(k) for _, k in markers) != list(range(len(tactics))):
        raise RuntimeError(f"bad markers for {i}: {markers}")
    return {tactics[int(k)] for mark, k in markers if mark == "HIT"}


def certify(row, body, deadline):
    i = row["id"]
    header = row["header"].strip()
    proof = header + "\n" + row["formal_statement"].strip().removesuffix("sorry")
    proof += "by\n  " + body.replace("\n", "\n  ") + "\n#print axioms " + row["name"] + "\n"
    checked = lean(proof, deadline)
    found = re.search("'" + re.escape(row["name"]) + r"' depends on axioms:\s*\[([^\]]*)\]", checked)
    if not found or set(found[1].split(", ")) - {"propext", "Quot.sound", "Classical.choice"}:
        raise RuntimeError(f"axiom mismatch {i}: {checked}")
    return found[1]


def summarize(rows, plans, totals, receipts, parts, started):
    results = {(part["index"], t): t in part["confirmed"]
               for part in parts if "error" not in part for t in part["tested"]}
    targets = []
    for i, arms in plans.items():
        flags = [results.get((i, prog)) for prog in NATIVE.values()]
        for methods in arms.values():
            for m in ("ranked", "recent", "withdrawn"):
                for c in methods[m]:
                    c["hit"] = results.get((i, tactic(c["name"])))
                    flags.append(c["hit"])
        targets.append(dict(index=i, id=rows[i-1]["id"], arms=arms, complete=None not in flags,
                            native={k: results.get((i, v)) for k, v in NATIVE.items()}))
    hits = {a: {m: [r["index"] for r in targets if any(c["hit"] for c in r["arms"][a][m])]
                for m in ("ranked", "recent", "withdrawn")} for a in ARMS}
    native = {m: [r["index"] for r in targets if r["native"][m]] for m in NATIVE}
    return dict(mode="exposed_validation_only", live_calls=0,
                interpretation="Chronological mentions from successful scripts, including alternatives. "
                               "Even normalization chosen after observing the pilot. Same goals shared across arms. "
                               "Null marks unconfirmed, not a miss. Empty candidates mean no earlier source.",
                cohort=[r["id"] for r in rows], historical_pass4=totals, targets=targets,
                hits=hits, native_hits=native, cap=CAP, native_programs=NATIVE,
                n_distinct_target_tactics=len(results), n_kernel_rechecks=sum(results.values()),
                engine=str(LEAN), timeout_seconds_per_process=TIMEOUT,
                failures=[p["index"] for p in parts if "error" in p], parts=parts,
                complete=all(t["complete"] for t in targets),
                hashes=dict(receipts=receipts, cache=digest(CACHE_PATH.read_bytes()),
                            code=digest(Path(__file__).read_bytes())),
                elapsed_seconds=round(time.monotonic() - started, 3))


def jobs_for(plans, previous):
    """Fail closed on mismatched coverage, overlap or re-use of completed checks."""
    expected = {}
    for i, methods in plans.items():
        candidates = (tactic(c["name"]) for arm in methods.values()
                      for m in ("ranked", "recent", "withdrawn") for c in arm[m])
        expected[i] = list(dict.fromkeys([*NATIVE.values(), *candidates]))
    if not previous:
        return [], expected
    old = [(p["index"], t) for p in previous["parts"] for t in p["tested"]]
    if sorted(old) != sorted((i, t) for i, group in expected.items() for t in group):
        raise ValueError("frozen tactics mismatch")
    kept = [p for p in previous["parts"] if "error" not in p]
    none = {(p["index"], t) for p in previous["parts"] if "error" in p for t in p["tested"]}
    pending = {i: [t for t in group if (i, t) in none] for i, group in expected.items()}
    if len(none) != 53 or len(old) != 94 or any(p["confirmed"] for p in kept):
        raise ValueError("unexpected recovery manifest")
    return kept, pending


def check_pack(row, i, tactics, phase, end):
    """A screen failure leaves all its outcomes unknown. Recheck each hit alone."""
    start = time.monotonic()
    deadline = min(end, start + TIMEOUT)
    part = dict(index=i, phase=phase, tested=tactics, confirmed={})
    hits = []
    try:
        if phase == "screen":
            hits = sorted(screen((i, row, tactics, deadline)))
            part["tested"] = [t for t in tactics if t not in hits]
            part["pending_recheck"] = hits
        else:
            part["confirmed"][tactics[0]] = certify(row, tactics[0], deadline)
    except (subprocess.TimeoutExpired, RuntimeError) as error:
        part["error"] = str(error)[:1200]
    part["seconds"] = round(time.monotonic() - start, 3)
    return part, hits


def replay(previous_path=None, checkpoint=None):
    started = time.monotonic()
    rows, plans, totals, receipts = prepare()
    previous = None
    if previous_path:
        if previous_path.resolve() == checkpoint.resolve() or checkpoint.exists():
            raise ValueError("independent output required")
        data = previous_path.read_bytes()
        if digest(data) != RECOVERY_SHA256:
            raise ValueError("unrecognized prior run")
        previous = json.loads(data)
        if (previous["hashes"]["receipts"] != receipts or
                previous["hashes"]["cache"] != digest(CACHE_PATH.read_bytes())):
            raise ValueError("changed cohort")
    parts, pending = jobs_for(plans, previous)
    carry_count = sum(len(p["tested"]) for p in parts)
    jobs = [(i, pending[i], "screen") for i in (19, 18, 5, 6, 1, 2) if pending[i]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = set()
        while jobs or active:
            while jobs and len(active) < 2:
                i, tactics, phase = jobs.pop(0)
                active.add(pool.submit(check_pack, rows[i-1], i, tactics, phase, started+217))
            future = next(as_completed(active))
            active.remove(future)
            part, hits = future.result()
            parts.append(part)
            jobs[:0] = [(part["index"], [t], "certify") for t in hits]
            report = summarize(rows, plans, totals, receipts, parts, started)
            report.update(previous_sha256=RECOVERY_SHA256 if previous else None,
                          carried_forward=carry_count, threads_per_process=THREADS,
                          fresh_screen_count=sum(map(len, pending.values())),
                          remaining_unknown=94-report["n_distinct_target_tactics"])
            if checkpoint:
                checkpoint.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--resume":
        report = replay(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 1:
        report = replay()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        sys.exit("usage: temporal_lemma [--resume prior.json output.json]")
    if not report["complete"]:
        sys.exit(1)
