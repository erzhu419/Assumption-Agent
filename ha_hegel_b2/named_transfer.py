"""Reconstruct named-reference interventions without any new inference."""
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

from . import doctrine_tree as dt
from .exposure_audit import HEADER, kind, visible
from .proof_dependencies import histories
from .runner import _prompt
from .spectrum import digest
from .temporal_lemma import lean, tokens

INDENT = re.compile(dt._QUALIFIED_API.pattern.replace("^", r"^[ \t]*", 1))
LABEL = "Prior proof used "
MODES = ("historical", "indent", "swap", "spare")


def theorem_filter(names):
    if any(not re.fullmatch(r"[A-Za-z][\w'.]*", n) for n in names):
        raise ValueError("unexpected reference")
    code = """import Mathlib
run_cmd do
  let env ← Lean.getEnv
  for key in #NAMES do
    if let some (.thmInfo _) := env.find? key.toName then
      Lean.logInfo m!"THM {key}"
"""
    out = lean(code.replace("NAMES", json.dumps(sorted(names), ensure_ascii=False)))
    return set(re.findall(r"^THM (\S+)$", out, re.M))


def evidence(dest):
    records = {int(p.stem[5:]): json.loads(p.read_text()) for p in dest.glob("proof*.json")}
    if len(records) != 14 or any("error" in v for v in records.values()):
        raise ValueError("incomplete archive")
    names = {n for item in records.values() for n in item["verified"]}
    theorems = theorem_filter(names)
    for item in records.values():
        item["theorems"] = [n for n in item["verified"] if n in theorems]
    return records


def rank(bank, row, index):
    words = {w.lower() for w in tokens(row["formal_statement"].split(row["name"], 1)[-1])}
    tags = set(row["domain_tags"])
    selected = {}
    for src, domains, name in bank:
        if src >= index:
            raise ValueError("nonhistorical source")
        if not tags.intersection(domains):
            continue
        overlap = words & {w.lower() for w in tokens(name) if len(w) > 1}
        if overlap:
            selected[name] = (len(overlap), src)
    return [(name, score, i) for name, (score, i) in sorted(
        selected.items(), key=lambda p: (-p[1][0], -p[1][1], p[0]))]


def pack(doctrine, hints, ranked, ceiling, mode):
    # Keep even a clipped guard unchanged. Only a complete tactic may be replaced.
    if not hints or not ranked:
        return doctrine, None
    before, marker, text = doctrine.rpartition(HEADER)
    if not marker:
        raise ValueError("missing priors")
    complete, partial = visible(doctrine, hints)
    lines = text.split("\n")
    for name, score, src in ranked:
        line = LABEL+"\x60"+name+"\x60"
        replacement = None
        if mode == "spare":
            if partial or len(complete) != len(hints) or len(hints) == 8:
                continue
            proposed = text+"\n"+line
            limit = ceiling - len(marker.encode())
        elif mode == "swap":
            idx = next((k for k in reversed(range(len(complete))) if kind(complete[k]) == "tactic"
                        and lines[k] == complete[k] and len(line.encode()) <= len(lines[k].encode())), None)
            if idx is None:
                continue
            replacement = lines[idx]
            proposed = "\n".join(lines[:idx]+[line]+lines[idx+1:])
            limit = len(text.encode())
        else:
            raise ValueError("bad packing mode")
        if len(proposed.encode()) > limit:
            continue
        if any(kind(h) == "guard" and h not in proposed for h in complete):
            raise ValueError("guard displaced")
        return before+marker+proposed, dict(name=name, source=src, overlap=score, removed=replacement)
    return doctrine, None


def replay(pilot, records, mode):
    tree = dt.DoctrineTree()
    bank, trace = [], []
    for i, (row, receipt) in enumerate(pilot, 1):
        tags = row["domain_tags"]
        ranked = rank(bank, row, i)
        hints = dt.project_wormhole(tree, tags)
        if mode != "indent" and receipt["wormhole_priors"] != hints:
            raise ValueError("historical treatment changed")
        prefix, profile, prev = dt.VerifiedPrefix(), [], None
        for step in receipt["attempts"]:
            base = dt.render_aligned_hegel_state(tree, profile, prefix, hints)
            complete, _ = visible(base, hints)
            cap = 270 if (tree.current_cliffs or profile) else 480
            text, inserted = base, None
            if mode in ("swap", "spare"):
                text, inserted = pack(base, hints, ranked, cap, mode)
            if hints and len((HEADER+text.rpartition(HEADER)[2]).encode()) > cap:
                raise ValueError("byte cap")
            prompt = _prompt(row, text, prev)
            if prefix.body and prefix.body not in text:
                prompt += "\n\nFull retained Lean prefix:\n"+prefix.body
            named = [h.split("\x60")[1] for h in complete if kind(h) == "named_api"]
            if inserted:
                named.append(inserted["name"])
            trace.append(dict(target=i, turn=step["turn"], prompt=digest(prompt),
                              length=len(prompt.encode()), inserted=inserted, named=named,
                              guards=[h for h in complete if kind(h) == "guard"],
                              tactics=sum(kind(h) == "tactic" for h in complete)
                              - int(bool(inserted and inserted["removed"])),
                              rankable=len(ranked)))
            result = dt.LeanVerifyResult(**step["verification"])
            profile = dt.diagnose_lean_cliffs(tree, result, tags)
            prefix = dt.preserve_milestones(prefix, step["proof_body"], result)
            prev = step
        with patch.object(dt, "_QUALIFIED_API", INDENT if mode == "indent" else dt._QUALIFIED_API):
            dt.record_theorem_outcome(tree, tags, result, prev["proof_body"])
        if result.proved:
            for n in records[i]["theorems"]:
                bank.append((i, tags, n))
    return trace


def report(traces):
    reference = traces["historical"]
    summaries = {}
    for mode, attempts in traces.items():
        changes = [a["length"]-r["length"] for a, r in zip(attempts, reference, strict=True)]
        summaries[mode] = dict(prompts_with_names=sum(bool(a["named"]) for a in attempts),
           delivered=sum(len(a["named"]) for a in attempts),
           recipients=sorted({a["target"] for a in attempts if a["named"]}),
           guard_changes=sum(a["guards"] != r["guards"] for a,r in zip(attempts, reference)),
           first_with_names=sum(bool(a["named"]) and a["turn"] == 1 for a in attempts),
           complete_tactics=sum(a["tactics"] for a in attempts),
           unique_names=sorted({n for a in attempts for n in a["named"]}),
           delta_bytes=sum(changes), maximum_change=max(changes))
    return summaries


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    db = evidence(dest)
    pilot = histories()
    traces = {m: replay(pilot, db, m) for m in MODES}
    summary = report(traces)
    for name, data in [("traces", traces), ("library", db), ("delivery", summary)]:
        (dest/(name+".json")).write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(summary)
