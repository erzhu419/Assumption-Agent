"""Exposed validation replay. No model, download, or benchmark relabeling."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic

from .cohort import CACHE_PATH, load_validation
from .lean_verifier import LEAN_ENV, verify_proof

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "workflow/01_b2_pilot/valid20_medium"
SOURCE = HERE / "lean/Refutations.lean"
ARMS = ("flat", "human", "ha_hegel")
# These five witnesses were formalized by hand after inspecting the pilot.
WITNESSES = ("exercise_1_19b", "exercise_3_63b", "exercise_8_3_6a", "exercise_1_19", "exercise_1_13a")
TRIGGER = re.compile(r"^(?:the theorem is false\b|(?:there is )?no sound\b)", re.I)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def negated(row):
    """Close the *original* declaration over all binders, including typeclasses.

    Restricted to the pilot syntax. Lean must still typecheck the resulting
    target against the certificate in the declaration's own open namespaces.
    """
    statement = row["formal_statement"].strip()
    start = "theorem " + row["name"]
    if not statement.startswith(start) or not statement.endswith(":= sorry"):
        raise ValueError("unsupported theorem")
    signature = statement[len(start):-len(":= sorry")].strip()
    stack = []
    for pos, char in enumerate(signature):
        if char in "({[":
            stack.append(char)
        elif char in ")}]":
            if not stack or stack.pop() != {")": "(", "}": "{", "]": "["}[char]:
                raise ValueError("unbalanced declaration")
        elif char == ":" and not stack:
            binders, body = signature[:pos].strip(), signature[pos+1:].strip()
            if not binders or not body:
                break
            return f"¬ (∀ {binders}, {body})"
    raise ValueError("unsupported binder list")


def check_axioms(output, names):
    found = dict(re.findall(r"'(\w+)' depends on axioms:\s*\[([^\]]*)\]", output))
    if "sorryAx" in output or not set(names) <= found.keys():
        raise ValueError("missing or admitted certificate")
    for name in names:
        if set(found[name].split(", ")) - {"propext", "Classical.choice", "Quot.sound"}:
            raise ValueError(f"unexpected axiom for {name}")
    return {name: found[name] for name in names}


def search(witnesses):
    return "first " + " ".join("| exact refute_" + key for key in witnesses)


def bind_certificates(rows):
    source = SOURCE.read_text()
    names = ["reciprocal_boundary", "powers_converge", "partial_sums_at_zero"]
    for key in WITNESSES + ("exercise_4_5", "exercise_3_3-005"):
        row = rows[key]
        header = row["header"].removeprefix("import Mathlib").strip()
        if not all(line.startswith("open ") or not line for line in header.splitlines()):
            raise ValueError("unexpected header")
        name = "bound_" + key
        target = negated(row)
        # Falsification controls. For the five exposed cases, remove the
        # proposed witness. For the two controls, all five must miss.
        remaining = [k for k in WITNESSES if k != key]
        source += f"""
section
{header}
example : True := by
  fail_if_success
    have rejected : {target} := by {search(remaining)}
  trivial
"""
        if key in WITNESSES:
            names.append(name)
            source += f"""
theorem {name} : {target} := by
  {search(WITNESSES)}
#print axioms {name}
"""
        source += "end\n"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "Bound.lean"
        path.write_text(source)
        result = subprocess.run(["lake", "env", "lean", str(path)], cwd=LEAN_ENV,
                                capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return check_axioms(result.stdout, names)


def route(attempts, certified, retry=2):
    """Return proof status, and the historical tail exposed to the decision.

    An untrusted textual objection alone cannot stop a proof attempt.
    """
    if retry not in (1, 2):
        raise ValueError("expected one or two initial turns")
    proved = attempts[-1]["verification"]["proved"]
    if certified and proved:
        raise ValueError("contradictory certificates")
    triggered = bool(TRIGGER.match(attempts[0]["response"].strip()))
    if triggered and certified and len(attempts) >= retry:
        return "refuted", attempts[retry:]
    return ("proved" if proved else "open"), []


def raw(attempts):
    return sum(t["usage"]["input_tokens"] + t["usage"]["output_tokens"] for t in attempts)


def recheck(item):
    row, label, proof = item
    result = verify_proof(row["header"], row["formal_statement"], proof, timeout=60)
    if result.timed_out:
        raise RuntimeError(f"timeout: {label}")
    return {"id": row["id"], "condition": label, "proved": result.proved,
            "first_error": result.errors[0]["category"] if result.errors else None}


def replay():
    started = monotonic()
    if not CACHE_PATH.exists():
        raise FileNotFoundError("staged validation cache required")
    rows = {row["id"]: row for row in load_validation()}
    axioms = bind_certificates(rows)
    receipts, check, reports = {}, [], {}
    common = None
    for arm in ARMS:
        root = PILOT / ("arm_" + arm)
        summary = json.loads((root / "summary.json").read_text())
        ids = summary["theorem_ids"]
        if len(ids) != 20 or len(set(ids)) != 20 or (common and ids != common):
            raise ValueError("unpaired cohort")
        common = ids
        groups = {"proved": [], "refuted": [], "open": []}
        tails = {1: [], 2: []}
        triggers, prefixes, all_attempts = [], [], []
        for i, key in enumerate(ids, 1):
            path = root / f"{i:03d}-{arm}.json"
            receipts[str(path.relative_to(PILOT))] = digest(path)
            item = json.loads(path.read_text())
            run = item["attempts"]
            if (item["theorem_id"], item["arm"], item["mode"]) != (key, arm, "live"):
                raise ValueError("receipt identity mismatch")
            if ([a["turn"] for a in run] != list(range(1, len(run)+1)) or
                    not 1 <= len(run) <= 4 or any(a["verification"]["proved"] for a in run[:-1])
                    or (not run[-1]["verification"]["proved"] and len(run) != 4)):
                raise ValueError("incomplete run")
            all_attempts += run
            for retry in tails:
                status, tail = route(run, "bound_" + key in axioms, retry)
                tails[retry].extend(tail)
            groups[status].append(key)
            if TRIGGER.match(run[0]["response"].strip()):
                triggers.append(key)
                if status == "proved":
                    check.append((rows[key], "false_alarm_proof", run[-1]["proof_body"]))
            for a, b in zip(run, run[1:]):
                prefix = a["verification"]["verified_prefix"]
                if not prefix:
                    continue
                body = b["proof_body"]
                kept = body.startswith(prefix + "\n") or body == prefix
                # Hindsight ceiling only. Common lines depend on seeing the next output.
                common_lines = os.path.commonprefix([a["proof_body"], body]).rpartition("\n")[0].rstrip()
                prefixes.append(dict(id=key, after=a["turn"], retained=kept,
                                     hindsight_bytes=len(common_lines.encode()),
                                     prefix_bytes=len(prefix.encode()), body_bytes=len(body.encode()),
                                     next_proved=b["verification"]["proved"]))
                if arm == "ha_hegel" and kept and b["verification"]["proved"]:
                    suffix = body[len(prefix):]
                    check += [(rows[key], "restored", prefix + suffix),
                              (rows[key], "withdrawn", suffix)]
        if raw(all_attempts) != summary["arms"][arm]["tokens"]:
            raise ValueError("usage mismatch")
        reports[arm] = dict(groups=groups, triggers=triggers, attempts=len(all_attempts),
                            raw_tokens=raw(all_attempts), prefixes=prefixes,
                            exposed_tail={k: dict(calls=len(v), raw=raw(v),
                                cached_subset=sum(a["usage"]["cached_input_tokens"] for a in v))
                                          for k, v in tails.items()})
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified = list(pool.map(recheck, check))
    if any(not v["proved"] for v in verified if v["condition"] != "withdrawn"):
        raise ValueError(f"failed to recover original proof: {verified}")
    return dict(mode="exposed_validation_only", live_calls=0, manually_formalized=list(WITNESSES),
                axioms=axioms, removed_witness_search_failures=len(WITNESSES),
                all_witness_search_misses=["exercise_4_5", "exercise_3_3-005"], arms=reports,
                fresh_lean_checks=verified, sha256=dict(receipts=receipts, cache=digest(CACHE_PATH),
                lean=digest(SOURCE), replay=digest(Path(__file__))), seconds=round(monotonic()-started, 2))


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2))
